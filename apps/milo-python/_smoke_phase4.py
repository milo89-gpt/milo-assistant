"""Smoke for Milo's Phase 4 recall: the `recall` tool over hot and cold.

Run:
    apps\\milo-python\\.venv\\Scripts\\python.exe apps\\milo-python\\_smoke_phase4.py

Offline by default: `memory.embed` is swapped for a deterministic bag-of-words
fake (below), so no embed server is needed. Set MILO_SMOKE_REAL_EMBED=1 to use
the real nomic embed server on 127.0.0.1:8081 instead.

memory.SQLITE_PATH and CHROMA_DIR point at a temp dir, like _smoke_phase3.py,
so nothing here touches Milo's real data/memory.db or data/chroma/.

Seeds one hot row and three cold rows, calls tools.dispatch("recall", ...) and
reads the scores back from the store. Asserts what Phase 4 promises:
  - top 3 over hot and cold, nearest first
  - every cold hit is bumped by RECALL_BUMP; cold rows not returned are not
  - a bump that crosses PROMOTE_THRESHOLD moves the row to hot
  - hot hits are not bumped (their SQLite score stays put)
"""
from __future__ import annotations

import hashlib
import math
import os
import re
import sys
import tempfile
from pathlib import Path

import memory

_REAL_DB = memory.SQLITE_PATH
_REAL_DB_EXISTED = _REAL_DB.exists()
_REAL_DB_MTIME = _REAL_DB.stat().st_mtime if _REAL_DB_EXISTED else None

_TMP = Path(tempfile.mkdtemp(prefix="smoke4-"))
memory.SQLITE_PATH = _TMP / "memory.db"
memory.CHROMA_DIR = _TMP / "chroma"
memory._SCHEMA_READY = False
memory._client = None

import tools  # noqa: E402  (after the redirect, so nothing latches the real paths)

_DIM = 256


def _fake_embed(text: str, *_, **__) -> list[float]:
    """Bag-of-words hash vector, unit length. Same words -> same direction, so
    nearest-neighbour order follows shared words. Deterministic across runs
    (md5, not hash())."""
    v = [0.0] * _DIM
    for w in re.findall(r"[a-z0-9']+", text.lower()):
        v[int(hashlib.md5(w.encode()).hexdigest(), 16) % _DIM] += 1.0
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


def _use_embed() -> None:
    if os.environ.get("MILO_SMOKE_REAL_EMBED") == "1":
        try:
            memory.embed("ping")
        except Exception as e:
            print(f"[smoke4] embed server on {memory.EMBED_URL} is down "
                  f"({type(e).__name__}); start start-llama-embed.cmd or drop MILO_SMOKE_REAL_EMBED")
            sys.exit(1)
        print(f"[smoke4] using the real embed server at {memory.EMBED_URL}")
    else:
        memory.embed = _fake_embed
        print("[smoke4] using the fake bag-of-words embed (MILO_SMOKE_REAL_EMBED=1 for the real one)")


META = {"user": "Milo", "date": "2026-05-17", "topics": ["smoke-phase4"], "instructions": []}

HOT = ("smoke4-dog", 0.90, "My friend's dog is named Biscuit")
COLD = [
    ("smoke4-mom",   0.50, "My friend's mom's birthday is March 14"),
    ("smoke4-color", 0.71, "My friend's favorite color is teal"),
    ("smoke4-food",  0.30, "My friend's favorite food is ramen"),
]
COLD_IDS = [c[0] for c in COLD]


def _seed() -> None:
    mid, score, fact = HOT
    memory.store_hot(mid, fact, score, metadata={**META, "learnings": [fact], "score": score})
    for mid, score, fact in COLD:
        memory.store_cold(mid, fact, metadata={**META, "learnings": [fact], "score": score})


def _hot_score(mem_id: str) -> float | None:
    with memory._get_db() as conn:
        row = conn.execute("SELECT score FROM hot_memories WHERE id = ?", (mem_id,)).fetchone()
    return float(row["score"]) if row else None


def _cold_score(mem_id: str) -> float | None:
    got = memory.get_cold_collection().get(ids=[mem_id], include=["metadatas"])
    return float(got["metadatas"][0]["score"]) if got["ids"] else None


def _recall(query: str) -> list[str]:
    """Run the tool, and check the bump rules against what it returned.

    The expected hits come from query_both just before (it only reads), so the
    checks don't depend on how ties among unrelated rows fall."""
    expected = memory.query_both(query, n=3)
    cold_before = {mid: _cold_score(mid) for mid in COLD_IDS}
    hot_before = _hot_score(HOT[0])

    out = tools.dispatch("recall", {"query": query})
    print(f"\n[smoke4] recall {query!r}:\n{out}")
    lines = out.splitlines()

    # 4 rows in the store, so "top 3" has to leave one out.
    assert len(lines) == 3, f"top 3 expected, got {len(lines)} lines"
    for i, (line, hit) in enumerate(zip(lines, expected), 1):
        fact = hit["metadata"]["learnings"][0]
        assert line == f"{i}. May 17 2026: {fact}", f"line {i} wrong: {line!r}"

    hit_ids = {h["id"] for h in expected if h["tier"] == "cold"}
    for mid, before in cold_before.items():
        if before is None:
            continue                      # already promoted by an earlier turn
        if mid not in hit_ids:
            assert _cold_score(mid) == before, f"{mid} not returned but its score moved"
            continue
        want = round(min(1.0, before + memory.RECALL_BUMP), 2)
        if want >= memory.PROMOTE_THRESHOLD:
            assert _cold_score(mid) is None, f"{mid} crossed the threshold but stayed cold"
            assert _hot_score(mid) == want, f"{mid} promoted at {_hot_score(mid)}, expected {want}"
        else:
            assert _cold_score(mid) == want, f"{mid} bump wrong: {before} -> {_cold_score(mid)}"
    assert _hot_score(HOT[0]) == hot_before, "a hot hit must not be bumped"
    assert _cold_score(HOT[0]) is None, "a hot row must not be copied to cold"
    return lines


def main() -> int:
    _use_embed()
    _seed()

    # 1. Color first: the 0.71 row is the top hit, 0.71 + 0.05 = 0.76 crosses
    #    PROMOTE_THRESHOLD, so it moves to hot.
    lines = _recall("what is my friend's favorite color")
    assert "teal" in lines[0], "the color memory should be the top hit"
    assert _cold_score("smoke4-color") is None and _hot_score("smoke4-color") == 0.76, \
        "0.71 + RECALL_BUMP should promote the color memory to hot at 0.76"
    print("[smoke4] color memory promoted to hot at 0.76")

    # 2. Mom's birthday: a cold hit below the threshold is bumped and stays cold.
    before = _cold_score("smoke4-mom")
    lines = _recall("when is my mom's birthday")
    assert "March 14" in lines[0], "the birthday memory should be the top hit"
    assert _cold_score("smoke4-mom") == round(before + memory.RECALL_BUMP, 2), "birthday bump wrong"
    assert _hot_score("smoke4-mom") is None, "the birthday memory should still be cold"
    print(f"[smoke4] birthday memory bumped {before} -> {_cold_score('smoke4-mom')}, still cold")

    # 3. A hot hit: returned, never bumped.
    lines = _recall("what is my dog named")
    assert "Biscuit" in lines[0], "the hot dog memory should be the top hit"
    assert _hot_score(HOT[0]) == HOT[1], "hot score must not move"
    print("[smoke4] hot hit returned, score unchanged")

    assert tools.dispatch("recall", {"query": "  "}) == "No query provided."

    # The real store was never opened.
    assert _REAL_DB.exists() == _REAL_DB_EXISTED, "the real memory.db was created"
    if _REAL_DB_EXISTED:
        assert _REAL_DB.stat().st_mtime == _REAL_DB_MTIME, "the real memory.db was written"

    print("\n[ok] phase 4 smoke passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
