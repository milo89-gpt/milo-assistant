"""Smoke test for Milo's memory store: storage, question-shaped recall, and the
embedding re-index.

Run:
    apps\\milo-python\\.venv\\Scripts\\python.exe apps\\milo-python\\_smoke_memory.py

Every part runs in its own temp dir (memory.SQLITE_PATH / CHROMA_DIR
redirected, like _smoke_phase3.py), so Milo's real data/memory.db and
data/chroma/ are never touched.

Offline by default: the embed server is replaced by _FakeNomic below, which
answers the same HTTP call memory.embed() makes. Set MILO_SMOKE_REAL_EMBED=1 to
send everything to the real nomic-embed-text server on 127.0.0.1:8081 instead;
that is the check that proves the KittenTTS case on the real model.
"""
from __future__ import annotations

import hashlib
import math
import os
import re
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import memory

REAL = os.environ.get("MILO_SMOKE_REAL_EMBED") == "1"

_REAL_DB = memory.SQLITE_PATH
_REAL_DB_EXISTED = _REAL_DB.exists()
_REAL_DB_MTIME = _REAL_DB.stat().st_mtime if _REAL_DB_EXISTED else None


def _redirect(tag: str) -> Path:
    """Point memory at a fresh temp store. Same lines as _smoke_phase3.py,
    cached client and schema flag included, or the first call latches."""
    tmp = Path(tempfile.mkdtemp(prefix=f"smoke-mem-{tag}-"))
    memory.SQLITE_PATH = tmp / "memory.db"
    memory.CHROMA_DIR = tmp / "chroma"
    memory._SCHEMA_READY = False
    memory._client = None
    return tmp


_redirect("import")
import tools  # noqa: E402  (after the redirect, so nothing latches the real paths)


# --------------------------------------------------------------------------
# The fake embed server.
#
# A bag-of-words hash can't show what the task prefixes do: it embeds the
# words, and a question and its answer rarely share words. So the fake models
# the one behaviour of nomic-embed-text v1.5 that this fix is about, the
# asymmetry CLAUDE.md measured on Milo's real store:
#
#   * The text has a MEANING part: its content words, with a few synonyms
#     folded together ("text-to-speech", "KittenTTS", "voice" are one idea).
#   * With NO task prefix, the model also encodes the text's FORM, question or
#     statement, and that form outweighs the meaning. So a question lands near
#     other question-shaped text and far from the statement that answers it,
#     while a statement-shaped query still finds a matching statement. That is
#     the measured failure: "what does Milo use for text-to-speech?" missed the
#     KittenTTS memory, a statement-shaped query found it at rank 1.
#   * With the "search_query: " / "search_document: " prefixes, the model maps
#     both into one retrieval space where only the meaning counts, so a
#     question and its answer line up. That is what nomic trains the prefixes
#     for.
#
# It's a caricature of the real model, not a copy: the real-model check is
# MILO_SMOKE_REAL_EMBED=1 against the server on Will's box.
# --------------------------------------------------------------------------

_DIM = 256
_FORM_WEIGHT = 2.0          # form outweighs meaning when there's no prefix
_STOP = frozenset(
    "i me my we our you your it its a an the and or but to of in on at for with as "
    "is are was be do does did what who whom how when where which why should can "
    "use uses used keep keeps friend friend's open question".split())
_SYNONYMS = {"text-to-speech": "tts", "kittentts": "tts", "tts": "tts",
             "voice": "tts", "speech": "tts", "speak": "tts"}
_WH = ("what", "who", "how", "when", "where", "which", "why", "do", "does", "is", "can")
_PREFIXES = ("search_query: ", "search_document: ")


def _fake_nomic(text: str) -> list[float]:
    prefixed = text.startswith(_PREFIXES)
    body = text.split(": ", 1)[1] if prefixed else text
    v = [0.0] * (_DIM + 2)
    for w in re.findall(r"[a-z0-9][a-z0-9'.-]*", body.lower()):
        w = w.rstrip(".")
        if w in _STOP:
            continue
        w = _SYNONYMS.get(w, w)
        v[int(hashlib.md5(w.encode()).hexdigest(), 16) % _DIM] += 1.0
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    v = [x / n for x in v]
    if not prefixed:
        words = body.strip().lower().split()
        is_question = body.rstrip().endswith("?") or bool(words and words[0] in _WH)
        v[_DIM + (0 if is_question else 1)] = _FORM_WEIGHT
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


class _FakeNomic:
    """Stands in for `requests` inside memory.py: answers POST /v1/embeddings
    like llama-server, and records every input so tests can see the prefix."""

    def __init__(self) -> None:
        self.inputs: list[str] = []
        self.down = False

    def post(self, url, json=None, timeout=None, **_):
        if self.down:
            raise ConnectionError("fake embed server is down")
        text = json["input"]
        self.inputs.append(text)
        vec = _fake_nomic(text)
        return SimpleNamespace(raise_for_status=lambda: None,
                               json=lambda: {"data": [{"embedding": vec}]})


FAKE = _FakeNomic()
if REAL:
    print(f"[smoke] using the real embed server at {memory.EMBED_URL}")
else:
    memory.requests = FAKE      # memory.py only calls requests.post
    print("[smoke] using the fake nomic embed (MILO_SMOKE_REAL_EMBED=1 for the real one)")


# --------------------------------------------------------------------------
# 1. Storage round trip (the original phase-1 smoke, now in a temp store).
# --------------------------------------------------------------------------

SAMPLE_CONTENT = (
    "My friend is building me - I'm a voice-first local AI agent in Python. "
    "I use llama.cpp for the LLM, Whisper.cpp for STT, KittenTTS for TTS, "
    "and Silero VAD for voice activity detection."
)

SAMPLE_META = {
    "user": "Milo",
    "date": "2026-05-17",
    "topics": ["memory system", "stack"],
    "instructions": [],
    "learnings": ["Milo agent uses llama.cpp + KittenTTS"],
    "score": 0.9,
}

HOT_ID = "smoke-hot-1"
COLD_ID = "smoke-cold-1"


def check_storage() -> None:
    _redirect("storage")
    print(f"[smoke] embed url: {memory.EMBED_URL}")
    vec = memory.embed("hello world")
    assert isinstance(vec, list) and vec, "embed() returned empty/non-list"
    assert all(isinstance(x, float) for x in vec), "embed() must return list[float]"
    print(f"[smoke] embed dim: {len(vec)}")

    # --- hot tier ---
    memory.store_hot(HOT_ID, SAMPLE_CONTENT, score=0.9, metadata=SAMPLE_META)
    top = memory.fetch_hot_top(100_000)   # by id: date-first order puts this seed anywhere
    ids = [r["id"] for r in top]
    assert HOT_ID in ids, f"hot id {HOT_ID!r} not in SQLite hot rows"
    row = next(r for r in top if r["id"] == HOT_ID)
    assert row["score"] == 0.9
    assert row["user"] == "Milo"
    assert row["topics"] == ["memory system", "stack"]
    print(f"[smoke] SQLite hot row OK: score={row['score']} topics={row['topics']}")

    hot_col = memory.get_hot_collection()
    hot_get = hot_col.get(ids=[HOT_ID])
    assert HOT_ID in hot_get["ids"], "hot Chroma mirror missing the id"
    print("[smoke] hot Chroma mirror OK")

    # --- cold tier ---
    memory.store_cold(COLD_ID, SAMPLE_CONTENT, metadata=SAMPLE_META)
    cold_col = memory.get_cold_collection()
    got = cold_col.get(ids=[COLD_ID], include=["documents", "metadatas"])
    assert COLD_ID in got["ids"], f"cold store round-trip failed for {COLD_ID!r}"
    assert got["documents"][0] == SAMPLE_CONTENT, "cold document came back changed"
    print("[smoke] cold store round-trip OK")

    # Then semantic recall, with a query close to the document's own wording.
    q = cold_col.query(
        query_texts=["voice-first local AI agent in Python using llama.cpp, "
                     "Whisper.cpp for STT and KittenTTS"],
        n_results=5,
    )
    hit_ids = q["ids"][0] if q["ids"] else []
    assert hit_ids and hit_ids[0] == COLD_ID, (
        f"nearest neighbour should be {COLD_ID!r}, got {hit_ids}"
    )
    print(f"[smoke] cold semantic query OK (rank 1 of {cold_col.count()} cold rows)")

    memory.delete_hot(HOT_ID)
    memory.delete_cold(COLD_ID)
    assert HOT_ID not in [r["id"] for r in memory.fetch_hot_top(50)]
    assert not memory.get_cold_collection().get(ids=[COLD_ID])["ids"]
    print("[smoke] cleanup OK")


# --------------------------------------------------------------------------
# 2. A question finds the memory that answers it (#14's failing test).
# --------------------------------------------------------------------------

META = {"user": "Milo", "date": "2026-11-02", "topics": ["smoke-recall"], "instructions": []}
KITTEN = ("smoke-kitten", 0.40, "I use KittenTTS for my voice, with Jasper as the default")
OTHERS = [   # five unrelated memories, two of them question-shaped
    ("smoke-sister",  "cold", 0.40, "My friend's sister lives in Denver"),
    ("smoke-dinner",  "cold", 0.40, "Open question: what should we cook for dinner on Friday?"),
    ("smoke-desktop", "cold", 0.40, "I keep my documents in folders on the desktop"),
    ("smoke-piano",   "hot",  0.80, "Who taught my friend to play jazz piano?"),
    ("smoke-morning", "hot",  0.80, "My friend prefers short answers in the morning"),
]
QUESTION = "what do I use for text-to-speech?"


def _seed_recall_store() -> None:
    mid, score, fact = KITTEN
    memory.store_cold(mid, fact, metadata={**META, "learnings": [fact], "score": score})
    for mid, tier, score, fact in OTHERS:
        meta = {**META, "learnings": [fact], "score": score}
        if tier == "hot":
            memory.store_hot(mid, fact, score, metadata=meta)
        else:
            memory.store_cold(mid, fact, metadata=meta)


def _recall_lines(question: str) -> list[str]:
    out = tools.dispatch("recall", {"query": question})
    print(f"[smoke] recall {question!r}:\n{out}")
    return out.splitlines()


def check_question_finds_answer() -> None:
    """In a new store: save the KittenTTS memory and five unrelated ones; the
    question must return it first. Fails on raw-text embeddings."""
    _redirect("question")
    _seed_recall_store()
    first = _recall_lines(QUESTION)[0]
    assert "KittenTTS" in first, f"the question should return the KittenTTS memory first, got {first!r}"
    print("[smoke] question-shaped recall OK: KittenTTS memory is first")


# --------------------------------------------------------------------------
# 3. An old-form store, the re-index script, and /memory.
# --------------------------------------------------------------------------

STATEMENT = "I use KittenTTS for my voice"


def _store_state() -> dict:
    """Everything the re-index must keep, plus the vectors it may change."""
    state = {}
    for tier, col in (("hot", memory.get_hot_collection()), ("cold", memory.get_cold_collection())):
        rec = col.get(include=["documents", "metadatas", "embeddings"])
        rows = sorted(zip(rec["ids"], rec["documents"], rec["metadatas"], rec["embeddings"]))
        state[tier] = [(i, d, dict(m or {})) for i, d, m, _ in rows]
        state[tier + "_vec"] = [[round(float(x), 6) for x in e] for *_, e in rows]
    with memory._get_db() as conn:
        state["sqlite"] = [tuple(r) for r in conn.execute("SELECT * FROM hot_memories ORDER BY id")]
    return state


def _backups(tmp: Path) -> list[Path]:
    return sorted(tmp.glob("backup-reindex-*"))


def _cold_scores() -> dict:
    rec = memory.get_cold_collection().get(include=["metadatas"])
    return {i: (m or {}).get("score") for i, m in zip(rec["ids"], rec["metadatas"])}


def check_reindex() -> None:
    import _reindex_embeddings as reindex
    import loop

    tmp = _redirect("reindex")
    # A store from before the fix: stamped 1, everything embedded as raw text.
    memory.set_embed_version(1)
    FAKE.inputs.clear()
    _seed_recall_store()
    assert memory.embed_version() == 1
    if not REAL:
        assert FAKE.inputs and not any(t.startswith(_PREFIXES) for t in FAKE.inputs), \
            "an old-form store must keep embedding raw text"

    # Old form, old behaviour: a statement-shaped query finds the memory (the
    # measured rank 1), the question doesn't.
    hits = memory.query_both(STATEMENT, n=3)
    assert hits[0]["id"] == KITTEN[0], f"statement query on the old form: {[h['id'] for h in hits]}"
    if not REAL:
        assert not FAKE.inputs[-1].startswith(_PREFIXES), "old-form query must be raw text"
        assert memory.query_both(QUESTION, n=3)[0]["id"] != KITTEN[0], \
            "the fake should reproduce the measured miss on the old form"
    print("[smoke] old-form store keeps the old form (no prefixes, stamp 1)")

    # Embed server down: stops, changes nothing, makes no backup.
    if not REAL:
        state = _store_state()
        FAKE.down = True
        try:
            assert reindex.main(["--apply"]) == 1, "a down embed server must stop the re-index"
        finally:
            FAKE.down = False
        assert _store_state() == state and memory.embed_version() == 1 and not _backups(tmp), \
            "a failed re-index must change nothing"
        print("[smoke] re-index with the embed server down: stopped, nothing changed")

    # Dry run (the default): nothing changes.
    state = _store_state()
    assert reindex.main([]) == 0
    assert _store_state() == state, "the dry run changed the store"
    assert memory.embed_version() == 1 and not _backups(tmp), "the dry run stamped or backed up"
    print("[smoke] re-index dry run: nothing changed")

    # Apply: backup, new vectors, same rows, stamp last.
    assert reindex.main(["--apply"]) == 0
    after = _store_state()
    for key in ("hot", "cold", "sqlite"):
        assert after[key] == state[key], f"re-index changed {key} rows (ids, text, date, score...)"
    assert after["hot_vec"] != state["hot_vec"] and after["cold_vec"] != state["cold_vec"], \
        "re-index left vectors in the old form"
    assert memory.embed_version() == memory.EMBED_VERSION, "re-index did not set the stamp"
    (backup,) = _backups(tmp)
    assert (backup / memory.SQLITE_PATH.name).exists(), "no memory.db in the backup"
    print(f"[smoke] re-index apply: {len(after['hot'])} hot + {len(after['cold'])} cold rows "
          f"identical, vectors rewritten, stamp {memory.embed_version()}, backup {backup.name}")
    assert reindex.main(["--apply"]) == 0 and len(_backups(tmp)) == 1, "a second run must do nothing"

    # /memory <words> searches in the query form and bumps nothing.
    scores = _cold_scores()
    FAKE.inputs.clear()
    loop._slash_memory(QUESTION)
    if not REAL:
        assert FAKE.inputs and all(t == "search_query: " + QUESTION for t in FAKE.inputs), \
            f"/memory must search in the query form, sent {FAKE.inputs}"
    assert _cold_scores() == scores, "/memory must not bump scores"
    print("[smoke] /memory uses the query form, scores unchanged")

    # And now the question finds its answer in the re-indexed store.
    first = _recall_lines(QUESTION)[0]
    assert "KittenTTS" in first, f"after re-index the question should find KittenTTS, got {first!r}"
    print("[smoke] after re-index the question finds the KittenTTS memory first")


def main() -> int:
    check_storage()
    check_question_finds_answer()
    check_reindex()

    assert _REAL_DB.exists() == _REAL_DB_EXISTED, "the real memory.db was created"
    if _REAL_DB_EXISTED:
        assert _REAL_DB.stat().st_mtime == _REAL_DB_MTIME, "the real memory.db was written"
    print("[ok] memory smoke passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
