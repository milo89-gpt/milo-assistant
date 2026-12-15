"""End-to-end smoke for Milo's Phase 4 RAG recall.

Run:
    apps\\milo-python\\.venv\\Scripts\\python.exe apps\\milo-python\\_smoke_phase4.py

Requires the embed llama-server on 127.0.0.1:8081 (for query_cold + store_cold
auto-embedding). The chat server is NOT needed — Phase 4 doesn't summon the LLM.

Seeds two cold rows at different scores, drives `loop._recall_for_turn` over
several transcripts, and asserts: the block contents, the +0.05 bump, and the
auto-promote when a bump crosses 0.75.
"""
from __future__ import annotations

import sys

import memory
import loop


SEED_A = ("smoke4-mom",   0.50, "Mom's birthday memory",       ["My friend's mom's birthday is March 14"], [])
SEED_B = ("smoke4-color", 0.71, "Favorite color memory",       ["My friend's favorite color is teal"],     [])


def _seed() -> None:
    for mid, score, content, learnings, instructions in (SEED_A, SEED_B):
        memory.delete_hot(mid)
        memory.delete_cold(mid)
        memory.store_cold(
            mid, content,
            metadata={
                "user": "Milo",
                "date": "2026-05-17",
                "topics": ["smoke-phase4"],
                "instructions": instructions,
                "learnings": learnings,
                "score": score,
            },
        )


def _cold_score(mem_id: str) -> float | None:
    rec = memory.get_cold_collection().get(ids=[mem_id], include=["metadatas"])
    if not rec.get("ids"):
        return None
    return float((rec["metadatas"][0] or {}).get("score", 0.0))


def _in_hot(mem_id: str) -> bool:
    return any(r["id"] == mem_id for r in memory.fetch_hot_top(50))


def main() -> int:
    _seed()
    a_id, _, _, _, _ = SEED_A
    b_id, _, _, _, _ = SEED_B

    # ----- 1. trigger + similarity hit on mom's birthday -----
    print("\n[smoke4] turn 1: 'do you know my mom's birthday?'")
    block = loop._recall_for_turn("do you know my mom's birthday?")
    print(block or "(empty)")
    assert "You just recalled these earlier memories:" in block, "recall header missing"
    assert "mom's birthday" in block.lower(), "expected fact not in block"
    # Recall results are nameless now - no "Name: " label prefix on recalled memories.
    assert "Milo: My friend" not in block and "Kieran: My friend" not in block, \
        "recall block should no longer prefix memories with a speaker name"

    # cold-A should have been bumped 0.50 -> 0.55, still cold.
    sa = _cold_score(a_id)
    print(f"[smoke4] {a_id} cold score = {sa}")
    assert sa is not None and abs(sa - 0.55) < 1e-6, f"cold-A bump wrong: expected 0.55, got {sa}"
    assert not _in_hot(a_id), "cold-A should not have promoted yet"

    # ----- 2. trigger that bumps cold-B over the promote threshold -----
    print("\n[smoke4] turn 2: 'remember what color I love'")
    block2 = loop._recall_for_turn("remember what color I love")
    print(block2 or "(empty)")
    # cold-B was 0.71 → bump → 0.76 → auto-promoted. So:
    sb_cold = _cold_score(b_id)
    print(f"[smoke4] {b_id} cold score = {sb_cold}  in_hot = {_in_hot(b_id)}")
    assert sb_cold is None, f"cold-B should have been promoted out of cold (still has score {sb_cold})"
    assert _in_hot(b_id), "cold-B should have been auto-promoted to hot"

    # ----- 3. no trigger word: empty block -----
    print("\n[smoke4] turn 3: 'the weather is nice'")
    block3 = loop._recall_for_turn("the weather is nice")
    print(repr(block3))
    assert block3 == "", "non-trigger transcript should return empty block"

    # ----- 4. trigger but case-insensitive -----
    print("\n[smoke4] turn 4: 'Do You Know my mom's birthday?' (case-insensitive)")
    block4 = loop._recall_for_turn("Do You Know my mom's birthday?")
    assert "recalled" in block4.lower(), "case-insensitive trigger should still match"

    # cleanup
    for mid in (a_id, b_id):
        memory.delete_hot(mid)
        memory.delete_cold(mid)

    print("\n[ok] phase 4 smoke passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
