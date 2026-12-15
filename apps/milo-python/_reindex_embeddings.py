"""Re-index every memory's embedding into the current form (memory.EMBED_VERSION).

Version 2 adds nomic-embed-text's task prefixes ("search_document: " on stored
text, "search_query: " on searches). The vectors already in Chroma were made
from raw text, and a search only works when both sides use the same form, so
every vector, hot and cold, is rewritten once. Only the vectors change: each
row's id, text and metadata (date, score, topics, ...) stay as they are, and
the SQLite hot tier isn't written at all. The stamp meta.embed_version is set
last, after both collections are rewritten and checked, so until then Milo keeps
using the old form and a half-finished run can't make recall worse.

Run it with Milo stopped and the embed server (start-llama-embed.cmd) up.
Dry run by default: re-embeds everything in memory, prints the before and after
rank for a few sample questions, and changes nothing. `--apply` backs up
data/memory.db and data/chroma first, then writes.

    .venv\\Scripts\\python.exe _reindex_embeddings.py [--apply] [--ask "question::keyword" ...]

`--ask` replaces the sample questions: the rank shown is that of the first
memory whose text contains the keyword.
"""
from __future__ import annotations

import shutil
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import memory

SAMPLES = [
    ("what do I use for text-to-speech?", "KittenTTS"),
    ("what is my default voice?", "Jasper"),
    ("what is my email address?", "milobot89"),
]
_CHUNK = 100


def _say(line: str) -> None:
    print(line, flush=True)


def _snapshot(col) -> dict:
    rec = col.get(include=["documents", "metadatas", "embeddings"])
    embs = rec.get("embeddings")
    return {
        "ids": list(rec["ids"]),
        "documents": list(rec["documents"]),
        "metadatas": [dict(m or {}) for m in rec["metadatas"]],
        "embeddings": [list(map(float, e)) for e in (embs if embs is not None else [])],
    }


def _hot_rows() -> list[tuple]:
    with memory._get_db() as conn:
        return [tuple(r) for r in conn.execute("SELECT * FROM hot_memories ORDER BY id")]


def _rank(question: str, keyword: str, version: int, docs: list[str],
          vectors: list[list[float]]) -> str:
    """1-based rank of the first memory containing `keyword`, nearest first by
    squared L2 (Chroma's default distance), with the question in `version`'s form."""
    hits = [i for i, d in enumerate(docs) if keyword.lower() in (d or "").lower()]
    if not hits or not vectors:
        return "-"
    q = np.asarray(memory.embed_as(question, "query", version))
    m = np.asarray(vectors)
    order = np.argsort(((m - q) ** 2).sum(axis=1), kind="stable")
    pos = {int(i): r for r, i in enumerate(order, 1)}
    return str(min(pos[i] for i in hits))


def _print_ranks(samples, before_v: int, before: dict, after_v: int, after: dict) -> None:
    """`before` / `after`: {"documents": [...], "embeddings": [...]}, row for row."""
    n = len(before["documents"])
    _say(f"sample questions (rank of the memory that answers, of {n}; - = none mention it):")
    for question, keyword in samples:
        b = _rank(question, keyword, before_v, before["documents"], before["embeddings"])
        a = _rank(question, keyword, after_v, after["documents"], after["embeddings"])
        _say(f"  {question!r} [{keyword}]: before {b}, after {a}")


def _backup() -> Path:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    backup = memory.SQLITE_PATH.parent / f"backup-reindex-{stamp}"
    backup.mkdir()
    if memory.SQLITE_PATH.exists():
        shutil.copy2(memory.SQLITE_PATH, backup / memory.SQLITE_PATH.name)
    for side in ("-wal", "-shm"):
        p = memory.SQLITE_PATH.with_name(memory.SQLITE_PATH.name + side)
        if p.exists():
            shutil.copy2(p, backup / p.name)
    if memory.CHROMA_DIR.exists():
        shutil.copytree(memory.CHROMA_DIR, backup / memory.CHROMA_DIR.name)
    return backup


def _parse(argv: list[str]) -> tuple[bool, list[tuple[str, str]]]:
    apply = "--apply" in argv
    asks = [argv[i + 1] for i, a in enumerate(argv[:-1]) if a == "--ask"]
    samples = []
    for a in asks:
        q, sep, k = a.partition("::")
        if sep and q.strip() and k.strip():
            samples.append((q.strip(), k.strip()))
    return apply, samples or SAMPLES


def main(argv: list[str] | None = None) -> int:
    apply, samples = _parse(sys.argv[1:] if argv is None else argv)
    target = memory.EMBED_VERSION

    hot, cold = memory.get_hot_collection(), memory.get_cold_collection()
    current = memory.embed_version()
    _say(f"store: {memory.SQLITE_PATH.parent}")
    _say(f"embed form: version {current}, target {target}; "
         f"hot {hot.count()} vectors ({len(_hot_rows())} SQLite rows), cold {cold.count()} vectors")
    if current == target:
        _say("already in the current form - nothing to do.")
        return 0

    before = {"hot": _snapshot(hot), "cold": _snapshot(cold)}
    for tier, snap in before.items():
        missing = [i for i, d in zip(snap["ids"], snap["documents"]) if not d]
        if missing:
            _say(f"stopped: {len(missing)} {tier} rows have no stored text to re-embed "
                 f"(e.g. {missing[0]}); nothing changed.")
            return 1

    # Every new vector is made before anything is written, so a down or failing
    # embed server stops the run with the store untouched.
    try:
        new = {tier: [memory.embed_as(d, "document", target) for d in snap["documents"]]
               for tier, snap in before.items()}
    except Exception as e:
        _say(f"stopped: embed server on {memory.EMBED_URL} failed ({type(e).__name__}: {e}); "
             "nothing changed. Start start-llama-embed.cmd and run again.")
        return 1

    both = {k: before["hot"][k] + before["cold"][k] for k in ("documents", "embeddings")}
    _print_ranks(samples, current, both,
                 target, {"documents": both["documents"], "embeddings": new["hot"] + new["cold"]})

    if not apply:
        _say("dry run - nothing changed. Run with Milo stopped, then again with --apply.")
        return 0

    sqlite_before = _hot_rows()
    backup = _backup()
    _say(f"backed up to {backup}")

    # update() with vectors only: Chroma leaves each row's text and metadata
    # exactly as stored (no copying the stale hot `score` back in).
    for tier, col in (("hot", hot), ("cold", cold)):
        ids, vecs = before[tier]["ids"], new[tier]
        for i in range(0, len(ids), _CHUNK):
            col.update(ids=ids[i:i + _CHUNK], embeddings=vecs[i:i + _CHUNK])

    after = {"hot": _snapshot(memory.get_hot_collection()),
             "cold": _snapshot(memory.get_cold_collection())}
    problems = []
    for tier in ("hot", "cold"):
        b, a = before[tier], after[tier]
        if sorted(a["ids"]) != sorted(b["ids"]):
            problems.append(f"{tier} ids changed")
            continue
        at = {i: n for n, i in enumerate(a["ids"])}
        for key in ("documents", "metadatas"):
            if any(a[key][at[i]] != b[key][n] for n, i in enumerate(b["ids"])):
                problems.append(f"{tier} {key} changed")
        if not all(np.allclose(a["embeddings"][at[i]], new[tier][n])
                   for n, i in enumerate(b["ids"])):
            problems.append(f"{tier} vectors were not all rewritten")
    if _hot_rows() != sqlite_before:
        problems.append("SQLite hot rows changed")
    if problems:
        _say("stopped before stamping: " + "; ".join(problems) +
             f". The stamp is still {current}, so Milo keeps the old form. "
             f"Restore from {backup} if needed.")
        return 1

    memory.set_embed_version(target)
    _say(f"re-indexed {len(before['hot']['ids'])} hot and {len(before['cold']['ids'])} cold "
         f"memories; ids, text, metadata and SQLite rows unchanged; stamp is now {target}.")
    both_after = {k: after["hot"][k] + after["cold"][k] for k in ("documents", "embeddings")}
    _print_ranks(samples, current, both, target, both_after)
    return 0


if __name__ == "__main__":
    sys.exit(main())
