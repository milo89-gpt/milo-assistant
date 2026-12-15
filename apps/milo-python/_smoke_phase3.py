"""End-to-end smoke for Milo's Phase 3 startup sweep + memory injection.

Run:
    apps\\milo-python\\.venv\\Scripts\\python.exe apps\\milo-python\\_smoke_phase3.py

Seeds three hot rows at varying scores, runs the decay+demote sweep, asserts
the math + tier moves, builds the memory block, prints it. memory.SQLITE_PATH
and CHROMA_DIR point at a temp dir, so the decay and demote never touch Milo's
real memories. No LLM call needed
(seeding writes hot directly so the embed server isn't strictly required, but
having it up means the hot Chroma mirror also gets written).
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import memory

_TMP = Path(tempfile.mkdtemp(prefix="smoke3-"))
memory.SQLITE_PATH = _TMP / "memory.db"
memory.CHROMA_DIR = _TMP / "chroma"
memory._SCHEMA_READY = False
memory._client = None


SEEDS = [
    # (id, score, content, learnings, instructions)
    ("smoke3-keep-1",  0.90, "Mom's birthday is March 14",      ["My friend's mom's birthday is March 14"], []),
    ("smoke3-keep-2",  0.50, "Lives at 220 Sunset, apt 4B",     ["My friend lives at 220 Sunset, apt 4B"], []),
    ("smoke3-drop-1",  0.42, "Once liked plain oatmeal",        ["My friend ate plain oatmeal that one time"], []),
]


def _seed() -> None:
    for mid, score, content, learnings, instructions in SEEDS:
        memory.delete_hot(mid)
        memory.delete_cold(mid)
        memory.store_hot(
            mid, content, score,
            metadata={
                "user": "Milo",
                "date": "2026-05-17",
                "topics": ["smoke-phase3"],
                "instructions": instructions,
                "learnings": learnings,
                "score": score,
            },
        )


def _hot_score(mem_id: str) -> float | None:
    with memory._get_db() as conn:
        row = conn.execute("SELECT score FROM hot_memories WHERE id = ?", (mem_id,)).fetchone()
    return row["score"] if row else None


def _cold_score(mem_id: str) -> float | None:
    got = memory.get_cold_collection().get(ids=[mem_id], include=["metadatas"])
    return float(got["metadatas"][0]["score"]) if got["ids"] else None


def _in_cold(mem_id: str) -> bool:
    return bool(memory.get_cold_collection().get(ids=[mem_id])["ids"])


def main() -> int:
    _seed()

    # Pre-state.
    pre = {mid: _hot_score(mid) for mid, *_ in SEEDS}
    print(f"[smoke3] pre-scores: {pre}")
    for mid, score, *_ in SEEDS:
        assert pre[mid] == score, f"seed {mid} score mismatch: expected {score}, got {pre[mid]}"

    # Decay sweep.
    touched = memory.decay_all_hot(amount=0.05)
    print(f"[smoke3] decayed rows: {touched}")
    assert touched >= 3, "decay should touch at least our 3 seeded rows"

    # Demote sweep.
    demoted = memory.demote_below(threshold=memory.DEMOTE_THRESHOLD)
    print(f"[smoke3] demoted ids: {demoted}")

    # Post-state assertions.
    for mid, orig, _content, _l, _i in SEEDS:
        expected_after_decay = max(0.0, orig - 0.05)
        if expected_after_decay < memory.DEMOTE_THRESHOLD:
            # Should now be in cold, not hot.
            assert mid in demoted, f"{mid} should have been demoted (score {expected_after_decay} < {memory.DEMOTE_THRESHOLD})"
            assert _hot_score(mid) is None, f"{mid} still in hot after demote"
            assert _in_cold(mid), f"{mid} not in cold after demote"
            # The decayed score, not the stale one from when it was stored.
            assert abs(_cold_score(mid) - expected_after_decay) < 1e-6, (
                f"{mid} went cold at {_cold_score(mid)}, expected {expected_after_decay}")
            print(f"[smoke3] {mid} demoted as expected (score was {orig} -> {expected_after_decay:.2f})")
        else:
            assert _hot_score(mid) is not None, f"{mid} lost from hot unexpectedly"
            assert not _in_cold(mid), f"{mid} duplicated to cold (should be hot-only)"
            actual = _hot_score(mid)
            assert abs(actual - expected_after_decay) < 1e-6, (
                f"{mid} decay math wrong: expected {expected_after_decay}, got {actual}"
            )
            print(f"[smoke3] {mid} kept hot, score {orig} -> {actual:.2f}")

    # Daily decay: first run only stamps, same day again is a no-op, a new day
    # decays exactly one step.
    keep = "smoke3-keep-1"
    before = _hot_score(keep)
    assert memory.decay_if_new_day() == 0 and _hot_score(keep) == before, "first run must only stamp"
    assert memory.decay_if_new_day() == 0 and _hot_score(keep) == before, "same day must not decay"
    with memory._get_db() as conn:
        conn.execute("UPDATE meta SET value = '2000-01-01' WHERE key = 'last_decay'")
    assert memory.decay_if_new_day() > 0, "a new day must decay"
    assert abs(_hot_score(keep) - round(before - memory.DECAY_PER_DAY, 2)) < 1e-6, "one step only"
    assert memory.decay_if_new_day() == 0, "and only once that day"
    print(f"[smoke3] daily decay OK: {before} -> {_hot_score(keep)}")

    # Memory block.
    from loop import _build_memory_block
    block = _build_memory_block()
    print("\n[smoke3] memory block:")
    print(block if block else "(empty)")
    assert "Things I remember:" in block, "block header missing"
    # New format is first-person and nameless: "N. <fact>", no "Name: " prefix.
    assert "My friend's mom's birthday is March 14" in block, "seeded memory missing from block"
    assert "Milo: My friend" not in block and "Kieran: My friend" not in block, \
        "block should no longer prefix memories with a speaker name"

    # Cleanup.
    for mid, *_ in SEEDS:
        memory.delete_hot(mid)
        memory.delete_cold(mid)

    print("\n[ok] phase 3 smoke passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
