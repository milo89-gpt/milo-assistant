"""Milo memory store: SQLite hot tier + Chroma cold tier with llama-server embeddings.

Phase 1 scaffolding only — no loop integration yet. Provides:
- embed(text, kind)     : nomic-embed-text via a llama-server on EMBED_URL, with the
                         task prefix the store's embed_version calls for
- get_hot_collection()  : Chroma collection mirroring SQLite (for embed-free demotion later)
- get_cold_collection() : Chroma collection for RAG recall
- store_hot / store_cold / fetch_hot_top / delete_* : Phase 1 primitives

Hot entries live in BOTH SQLite (score-sorted reads) and the hot Chroma collection (embeddings).

Requires a *second* llama-server instance launched with `--embeddings` and a nomic-embed-text
gguf, separate from the chat server on 8080. See `start-llama-embed.cmd`.
"""
from __future__ import annotations

import contextlib
import json
import sqlite3
from collections.abc import Iterator
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import chromadb
import requests
from chromadb.api.types import Documents, EmbeddingFunction, Embeddings

DATA_DIR = Path(r"C:\Users\Milo\milo\data")
CHROMA_DIR = DATA_DIR / "chroma"
SQLITE_PATH = DATA_DIR / "memory.db"

# Second llama-server instance, OpenAI-compatible embeddings endpoint.
# Chat llama-server lives on 8080; this one runs on 8081 with --embeddings.
EMBED_URL = "http://127.0.0.1:8081/v1/embeddings"

# Phase 2: score >= this auto-promotes from cold to hot.
PROMOTE_THRESHOLD = 0.75
# Every *new* memory is floored to this before writing, so it always clears
# PROMOTE_THRESHOLD and lands hot. Rationale: a memory just formed is by
# definition recent, and recent memories belong in the system prompt. Score is
# how long a memory stays hot, not where it ranks (fetch_hot_top orders by date):
# it survives (NEW_MEMORY_FLOOR - DEMOTE_THRESHOLD) / DECAY_PER_DAY ~= 7 days Milo
# runs before draining to cold, where `recall` can still pull it back.
NEW_MEMORY_FLOOR = PROMOTE_THRESHOLD
# Phase 3: score < this demotes from hot back to cold during the startup sweep.
DEMOTE_THRESHOLD = 0.4
# Phase 3: decay subtracted from each hot row once per day Milo runs
# (decay_if_new_day). Per startup aged memories by restarts, not by time.
DECAY_PER_DAY = 0.05
# Phase 4: score bump applied to a cold entry every time RAG recalls it.
RECALL_BUMP = 0.05

# How stored text and queries are turned into vectors. A store's form is
# stamped in meta.embed_version, and both sides of a search must use the same
# form, so a store is only ever all one form:
#   1 - raw text (every store before the prefix fix; also the default when
#       there's no stamp and the store already holds vectors)
#   2 - nomic-embed-text v1.5's task prefixes: "search_document: " on stored
#       text, "search_query: " on what's searched for. Without them a question
#       barely matches the statement that answers it.
# A store moves from 1 to 2 only through _reindex_embeddings.py, which rewrites
# every vector and sets the stamp last. A store with no vectors at all has
# nothing in the old form, so it starts at EMBED_VERSION.
EMBED_VERSION = 2
_EMBED_PREFIXES = {
    2: {"document": "search_document: ", "query": "search_query: "},
}

DATA_DIR.mkdir(parents=True, exist_ok=True)


def embed(text: str, kind: str = "document") -> list[float]:
    """One embedding vector for `text` via llama-server /v1/embeddings.

    `kind` is "document" for text being stored and "query" for text being
    searched for. Whether that adds a prefix depends on the store's stamp
    (see EMBED_VERSION), so callers never add one themselves."""
    return embed_as(text, kind, embed_version())


def embed_as(text: str, kind: str, version: int) -> list[float]:
    """embed() in a given form. Only the re-index script needs to pick the
    version itself (it writes the new form before the stamp says so)."""
    if kind not in ("document", "query"):
        raise ValueError(f"embed kind must be 'document' or 'query', not {kind!r}")
    prefix = _EMBED_PREFIXES.get(version, {}).get(kind, "")
    r = requests.post(
        EMBED_URL,
        json={"input": prefix + text},
        timeout=30,
    )
    r.raise_for_status()
    body = r.json()
    data = body.get("data") or []
    if not data or "embedding" not in data[0]:
        raise RuntimeError(f"llama-server returned no embedding: {str(body)[:200]}")
    return data[0]["embedding"]


class LlamaEmbed(EmbeddingFunction):
    """Chroma EmbeddingFunction adapter that routes through llama-server.

    Chroma only calls it for text being stored (add/upsert without vectors),
    so it embeds as a document. Searches pass their own query vector."""

    def __call__(self, input: Documents) -> Embeddings:
        return [embed(t) for t in input]

    @staticmethod
    def name() -> str:
        return "llama-server-nomic-embed-text"


_client: chromadb.api.ClientAPI | None = None


def _get_client() -> chromadb.api.ClientAPI:
    global _client
    if _client is None:
        _client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    return _client


def get_hot_collection():
    return _get_client().get_or_create_collection(
        name="hot_memories", embedding_function=LlamaEmbed()
    )


def get_cold_collection():
    return _get_client().get_or_create_collection(
        name="cold_memories", embedding_function=LlamaEmbed()
    )


_SCHEMA = """
CREATE TABLE IF NOT EXISTS hot_memories (
  id            TEXT PRIMARY KEY,
  content       TEXT NOT NULL,
  score         REAL NOT NULL,
  user          TEXT,
  topics        TEXT,
  instructions  TEXT,
  learnings     TEXT,
  date          TEXT NOT NULL,
  created_at    TEXT NOT NULL,
  last_recalled TEXT
);
CREATE INDEX IF NOT EXISTS idx_hot_score ON hot_memories(score DESC);
CREATE TABLE IF NOT EXISTS meta (
  key   TEXT PRIMARY KEY,
  value TEXT NOT NULL
);
"""

# meta.embed_version: which embedding form the store's vectors are in.
_EMBED_VERSION_KEY = "embed_version"


_SCHEMA_READY = False


def _init_schema() -> None:
    """Bootstrap the DB file once per process: enable WAL and create tables.

    WAL mode persists in the DB file, so this only needs to run on first open.
    The flag short-circuits later calls.
    """
    global _SCHEMA_READY
    if _SCHEMA_READY:
        return
    conn = sqlite3.connect(str(SQLITE_PATH))
    try:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.executescript(_SCHEMA)
        conn.commit()
    finally:
        conn.close()
    _SCHEMA_READY = True


@contextlib.contextmanager
def _get_db() -> Iterator[sqlite3.Connection]:
    """Yield a short-lived sqlite connection with safe pragmas.

    Wraps the connection in `with conn:` so the body's exception state still
    drives commit/rollback (same semantics as before), then *always* closes the
    connection in finally. The previous implementation never closed, which let
    journal files linger on abrupt shutdown — a known corruption vector.
    """
    _init_schema()
    conn = sqlite3.connect(str(SQLITE_PATH))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute("PRAGMA busy_timeout=5000")
    try:
        with conn:
            yield conn
    finally:
        conn.close()


def embed_version() -> int:
    """The embedding form this store's vectors are in (see EMBED_VERSION).

    No stamp: 1 if either collection holds vectors (they predate the stamp,
    so they are raw text), else stamp EMBED_VERSION now, since an empty store
    can't be mixed. Read every call (one small SQLite read) so a re-index or a
    test redirect is seen at once."""
    with _get_db() as conn:
        row = conn.execute("SELECT value FROM meta WHERE key = ?",
                           (_EMBED_VERSION_KEY,)).fetchone()
    if row is not None:
        try:
            return int(row["value"])
        except ValueError:
            return 1
    if get_hot_collection().count() or get_cold_collection().count():
        return 1
    set_embed_version(EMBED_VERSION)
    return EMBED_VERSION


def set_embed_version(version: int) -> None:
    with _get_db() as conn:
        conn.execute("INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)",
                     (_EMBED_VERSION_KEY, str(int(version))))


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def store_cold(mem_id: str, content: str, metadata: dict[str, Any]) -> None:
    """Embed (via Chroma's registered fn) and add to cold_memories."""
    col = get_cold_collection()
    col.add(ids=[mem_id], documents=[content], metadatas=[_chroma_meta(metadata)])


def store_hot(
    mem_id: str,
    content: str,
    score: float,
    metadata: dict[str, Any],
    *,
    embedding: list[float] | None = None,
) -> None:
    """Insert into SQLite *and* mirror to hot_memories Chroma with the same id.

    If `embedding` is provided, it's passed straight through to Chroma so it skips
    the auto-embed call (used by `promote()` to reuse the cold embedding).
    """
    user = metadata.get("user")
    date = metadata.get("date") or _now_iso()
    topics = json.dumps(metadata.get("topics", []))
    instructions = json.dumps(metadata.get("instructions", []))
    learnings = json.dumps(metadata.get("learnings", []))
    created_at = _now_iso()

    with _get_db() as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO hot_memories
              (id, content, score, user, topics, instructions, learnings, date, created_at, last_recalled)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, NULL)
            """,
            (mem_id, content, score, user, topics, instructions, learnings, date, created_at),
        )

    col = get_hot_collection()
    kwargs: dict[str, Any] = {
        "ids": [mem_id],
        "documents": [content],
        "metadatas": [_chroma_meta(metadata)],
    }
    if embedding is not None:
        kwargs["embeddings"] = [embedding]
    col.upsert(**kwargs)


def decay_all_hot(amount: float = DECAY_PER_DAY) -> int:
    """Subtract `amount` from every hot row's score, floored at 0. Returns row count.

    ROUND(..., 2) is load-bearing, not tidiness. Repeated `score - 0.05` in binary
    floating point drifts: rows that should all read 0.55 end up as a mix of 0.55
    and 0.5499999999999998, which (a) makes score ordering turn on 1e-16 noise
    instead of on recency, and (b) pushes a row across DEMOTE_THRESHOLD a whole
    session early (0.45 - 0.05 = 0.39999999999999986 < 0.4). Rounding to the
    2 decimals the scores are actually authored in keeps the ladder exact, without
    changing the decay rate.
    """
    with _get_db() as conn:
        cur = conn.execute(
            "UPDATE hot_memories SET score = ROUND(MAX(0.0, score - ?), 2)", (amount,)
        )
        return cur.rowcount


def decay_if_new_day() -> int:
    """One decay step the first time Milo starts on a new (local) day. Returns
    the rows decayed, 0 if today already had its step.

    The very first run only stamps today. No catch-up after a gap: a two-week
    break is one step, not fourteen, so coming back doesn't empty hot. Check,
    decay, and stamp share one transaction, so two processes starting together
    can't both decay.
    """
    today = datetime.now().strftime("%Y-%m-%d")   # local, like memory_writer's `date`
    with _get_db() as conn:
        row = conn.execute("SELECT value FROM meta WHERE key = 'last_decay'").fetchone()
        conn.execute("INSERT OR REPLACE INTO meta (key, value) VALUES ('last_decay', ?)", (today,))
        if row is None or row["value"] == today:
            return 0
        cur = conn.execute(
            "UPDATE hot_memories SET score = ROUND(MAX(0.0, score - ?), 2)", (DECAY_PER_DAY,))
        return cur.rowcount


def demote(mem_id: str) -> None:
    """Move a hot entry back to cold, reusing the hot Chroma embedding (no re-embed).

    No-op if the id isn't in hot.
    """
    hot = get_hot_collection()
    rec = hot.get(ids=[mem_id], include=["embeddings", "documents", "metadatas"])
    if not rec.get("ids"):
        return

    content = rec["documents"][0]
    chroma_meta = dict(rec["metadatas"][0] or {})
    embedding = list(rec["embeddings"][0])
    # The hot Chroma copy keeps the score from when it was stored; decay only
    # touches SQLite. Carrying the stale one into cold let a single recall bump
    # re-promote an old memory above every fresh one.
    with _get_db() as conn:
        row = conn.execute("SELECT score FROM hot_memories WHERE id = ?", (mem_id,)).fetchone()
    if row is not None:
        chroma_meta["score"] = round(float(row["score"]), 2)

    cold = get_cold_collection()
    cold.upsert(
        ids=[mem_id],
        documents=[content],
        metadatas=[chroma_meta],
        embeddings=[embedding],
    )

    with _get_db() as conn:
        conn.execute("DELETE FROM hot_memories WHERE id = ?", (mem_id,))
    hot.delete(ids=[mem_id])


def demote_below(threshold: float = DEMOTE_THRESHOLD) -> list[str]:
    """Demote every hot row with score < threshold. Returns the demoted ids."""
    with _get_db() as conn:
        rows = conn.execute(
            "SELECT id FROM hot_memories WHERE score < ?", (threshold,)
        ).fetchall()
    ids = [r["id"] for r in rows]
    for mid in ids:
        demote(mid)
    return ids


def promote(mem_id: str) -> None:
    """Move a cold entry to hot, reusing the existing embedding (no re-embed).

    No-op if the id isn't in cold.
    """
    cold = get_cold_collection()
    rec = cold.get(ids=[mem_id], include=["embeddings", "documents", "metadatas"])
    if not rec.get("ids"):
        return

    content = rec["documents"][0]
    chroma_meta = rec["metadatas"][0] or {}
    embedding = rec["embeddings"][0]

    # Rehydrate list fields that _chroma_meta flattened to JSON strings.
    rich_meta: dict[str, Any] = {}
    for k, v in chroma_meta.items():
        if k in ("topics", "instructions", "learnings") and isinstance(v, str):
            try:
                rich_meta[k] = json.loads(v)
            except json.JSONDecodeError:
                rich_meta[k] = v
        else:
            rich_meta[k] = v

    score = float(rich_meta.get("score", 0.0))
    store_hot(mem_id, content, score, rich_meta, embedding=list(embedding))
    cold.delete(ids=[mem_id])


def fmt_date(date: Any) -> str:
    """A memory's `date` (YYYY-MM-DD, when it was formed) as "Oct 18 2026".
    Empty when missing or unparseable, so callers just drop the prefix."""
    try:
        d = datetime.strptime(str(date or "")[:10], "%Y-%m-%d")
    except ValueError:
        return ""
    return f"{d:%b} {d.day} {d.year}"


def fetch_hot_top(n: int = 10) -> list[dict[str, Any]]:
    """Top-N hot rows, newest first.

    Keys:
      date       - when the memory was formed (YYYY-MM-DD, so lexicographic DESC
                   is chronological). Leading key: recent memories are what
                   belong in the prompt. Score used to lead, and a recalled May
                   memory carrying a stale 0.9 outranked everything formed today.
      ROUND(score, 2) - within a day, the higher-rubric memory first. Rounded so
                   float drift (0.55 vs 0.5499999999999998) doesn't decide.
      created_at - a same-day proxy only: promote() -> store_hot() resets it.
      rowid      - makes the order fully deterministic.
    """
    with _get_db() as conn:
        rows = conn.execute(
            "SELECT * FROM hot_memories "
            "ORDER BY created_at DESC "
            "LIMIT ?",
            (n,),
        ).fetchall()
    return [_row_to_dict(r) for r in rows]


def query_cold(text: str, n: int = 3) -> list[dict[str, Any]]:
    """Top-N cold matches by cosine similarity (Chroma's default).

    Returns a list of dicts with keys: id, content, metadata (list fields rehydrated
    from their JSON-flattened storage form), distance.
    """
    return _query(get_cold_collection(), text, n)


def query_hot(text: str, n: int = 3) -> list[dict[str, Any]]:
    """Same as query_cold, over hot. Only the newest few hot rows are injected,
    so without this the rest of hot couldn't be recalled at all. Note the
    metadata `score` here is the stored copy, not the live SQLite score."""
    return _query(get_hot_collection(), text, n)


def query_both(text: str, n: int = 3) -> list[dict[str, Any]]:
    """Top-N across hot and cold, nearest first. Each hit gets `tier`
    ("hot"/"cold") so recall bumps only cold ones."""
    hits = ([{**h, "tier": "hot"} for h in query_hot(text, n)]
            + [{**h, "tier": "cold"} for h in query_cold(text, n)])
    hits.sort(key=lambda h: h["distance"] if h.get("distance") is not None else float("inf"))
    return hits[:n]


def _query(col, text: str, n: int) -> list[dict[str, Any]]:
    count = col.count()
    if not count:
        return []
    # The query vector is made here, not by Chroma: Chroma's query_texts would
    # embed through LlamaEmbed, i.e. as a document.
    res = col.query(
        query_embeddings=[embed(text, kind="query")],
        n_results=min(n, count),
        include=["documents", "metadatas", "distances"],
    )
    ids = res["ids"][0] if res.get("ids") else []
    docs = res["documents"][0] if res.get("documents") else []
    metas = res["metadatas"][0] if res.get("metadatas") else []
    dists = res["distances"][0] if res.get("distances") else []

    out: list[dict[str, Any]] = []
    for i, mid in enumerate(ids):
        meta_raw = metas[i] if i < len(metas) else {}
        meta_rich: dict[str, Any] = {}
        for k, v in (meta_raw or {}).items():
            if k in ("topics", "instructions", "learnings") and isinstance(v, str):
                try:
                    meta_rich[k] = json.loads(v)
                except json.JSONDecodeError:
                    meta_rich[k] = v
            else:
                meta_rich[k] = v
        out.append({
            "id": mid,
            "content": docs[i] if i < len(docs) else "",
            "metadata": meta_rich,
            "distance": dists[i] if i < len(dists) else None,
        })
    return out


def bump_cold(mem_id: str, by: float = RECALL_BUMP) -> float | None:
    """Add `by` to a cold entry's score (capped at 1.0). Auto-promote on >= threshold.

    Returns the new score, or None if the id isn't in cold.
    """
    cold = get_cold_collection()
    rec = cold.get(ids=[mem_id], include=["metadatas"])
    if not rec.get("ids"):
        return None
    meta = dict(rec["metadatas"][0] or {})
    try:
        cur = float(meta.get("score", 0.0))
    except (TypeError, ValueError):
        cur = 0.0
    # round for the same reason decay_all_hot does: keep the score ladder exact
    # so repeated bumps don't drift a row off the shared rungs.
    new = round(min(1.0, cur + by), 2)
    meta["score"] = new
    cold.update(ids=[mem_id], metadatas=[_chroma_meta(meta)])
    if new >= PROMOTE_THRESHOLD:
        promote(mem_id)
    return new


def delete_hot(mem_id: str) -> None:
    with _get_db() as conn:
        conn.execute("DELETE FROM hot_memories WHERE id = ?", (mem_id,))
    try:
        get_hot_collection().delete(ids=[mem_id])
    except Exception:
        pass


def delete_cold(mem_id: str) -> None:
    try:
        get_cold_collection().delete(ids=[mem_id])
    except Exception:
        pass


def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
    d = dict(row)
    for k in ("topics", "instructions", "learnings"):
        if d.get(k):
            try:
                d[k] = json.loads(d[k])
            except json.JSONDecodeError:
                pass
    return d


def _chroma_meta(metadata: dict[str, Any]) -> dict[str, Any]:
    """Chroma metadata values must be primitives. Flatten lists to JSON strings."""
    out: dict[str, Any] = {}
    for k, v in metadata.items():
        if isinstance(v, (str, int, float, bool)) or v is None:
            out[k] = v
        else:
            out[k] = json.dumps(v)
    return out
