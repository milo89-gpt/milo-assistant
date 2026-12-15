"""End-to-end smoke for Milo's Phase 2 memory writer.

Run:
    apps\\milo-python\\.venv\\Scripts\\python.exe apps\\milo-python\\_smoke_writer.py

Requires:
    - a working chat endpoint (Groq by default - GROQ_API_KEY in .env)
    - embed llama-server on 127.0.0.1:8081 (nomic-embed-text)

Offline:
    _smoke_writer.py --offline runs only the save_memory tool block below, which
    needs neither: memory paths go to a temp dir and memory.embed is faked.

Covers:
    - the save_memory tool stores on the first call (no confirm gate), also when
      a stale confirmed=false is sent, and stores nothing when it's empty
    - two real LLM summaries (high-value and small talk), both of which must now
      land HOT, since every new memory is floored to memory.NEW_MEMORY_FLOOR
    - the floor arithmetic itself, with fixed scores and no LLM involved
    - the recency tiebreak in fetch_hot_top: newest first at equal score

Every row it writes is deleted again, so it leaves Milo's real store untouched.
"""
from __future__ import annotations

import hashlib
import sys
import tempfile
from pathlib import Path

import memory
import memory_writer


HIGH_HISTORY = [
    {"role": "user", "content": "Hey Milo, remind me that my mom's birthday is March 14. Don't forget."},
    {"role": "assistant", "content": "Got it. March 14, your mom's birthday. Locked in."},
    {"role": "user", "content": "Also I just moved to apartment 4B at 220 Sunset."},
    {"role": "assistant", "content": "220 Sunset, 4B. Noted."},
]

LOW_HISTORY = [
    {"role": "user", "content": "Hey Milo."},
    {"role": "assistant", "content": "What's up."},
    {"role": "user", "content": "Nothing much. Just bored."},
    {"role": "assistant", "content": "Same."},
]


def _hot_ids(n: int = 50) -> list[str]:
    return [r["id"] for r in memory.fetch_hot_top(n)]


def _in_cold(mem_id: str) -> bool:
    return bool(memory.get_cold_collection().get(ids=[mem_id])["ids"])


def _fake_embed(text: str) -> list[float]:
    """Deterministic bag-of-words hash vector, so no embed server is needed."""
    vec = [0.0] * 64
    for word in text.lower().split():
        vec[int(hashlib.md5(word.encode()).hexdigest(), 16) % 64] += 1.0
    return vec


def _check_save_memory_tool() -> None:
    """save_memory saves on the first call: no confirm gate (#16).

    Offline: memory paths point at a temp dir and memory.embed is faked, then
    both are put back so the live cases below still use the real store.
    """
    print("\n[smoke] -- save_memory tool (no LLM, temp dir) --")
    import tools

    saved = (memory.SQLITE_PATH, memory.CHROMA_DIR, memory._SCHEMA_READY,
             memory._client, memory.embed)
    tmp = Path(tempfile.mkdtemp(prefix="smokew-save-"))
    memory.SQLITE_PATH = tmp / "memory.db"
    memory.CHROMA_DIR = tmp / "chroma"
    memory._SCHEMA_READY = False
    memory._client = None
    memory.embed = _fake_embed
    try:
        def learned() -> list[str]:
            return [l for r in memory.fetch_hot_top(200) for l in r["learnings"]]

        # The failing-test-first case: no `confirmed` at all.
        out = tools.dispatch("save_memory", {"learnings": ["My friend prefers tea"]})
        print(f"[smoke] no confirmed -> {out!r}")
        assert out.startswith("Saved"), f"save_memory without confirmed should save, got {out!r}"
        assert "My friend prefers tea" in learned(), "memory not in the hot store"

        # A model still sending the old flag as false is not gated either.
        out = tools.dispatch("save_memory", {"learnings": ["My friend hates cilantro"],
                                             "confirmed": False})
        print(f"[smoke] confirmed=false -> {out!r}")
        assert out.startswith("Saved"), f"confirmed=false should still save, got {out!r}"
        assert "My friend hates cilantro" in learned(), "confirmed=false memory not stored"

        # Nothing to save still stores nothing.
        before = len(memory.fetch_hot_top(200))
        out = tools.dispatch("save_memory", {"learnings": [], "instructions": []})
        print(f"[smoke] empty -> {out!r}")
        assert out.startswith("Nothing worth saving"), f"empty save should refuse, got {out!r}"
        assert len(memory.fetch_hot_top(200)) == before, "empty save stored a row"

        # The parameter is gone from the schema.
        fn = next(t["function"] for t in tools.TOOLS_SCHEMA
                  if t["function"]["name"] == "save_memory")
        assert "confirmed" not in fn["parameters"]["properties"], "confirmed still in schema"
        assert "confirmed" not in fn["parameters"].get("required", []), "confirmed still required"
        print("[smoke] save_memory: no gate, stores on first call")
    finally:
        (memory.SQLITE_PATH, memory.CHROMA_DIR, memory._SCHEMA_READY,
         memory._client, memory.embed) = saved


def _run_case(label: str, history: list[dict[str, str]]) -> str:
    print(f"\n[smoke] -- {label} --")
    mem_id = memory_writer.summarize_and_store(history)
    assert mem_id, f"summarize_and_store returned None for {label}"
    print(f"[smoke] mem_id: {mem_id}")

    # Pull the row from whichever tier it landed in.
    in_hot = mem_id in _hot_ids()
    in_cold = _in_cold(mem_id)
    print(f"[smoke] in_hot={in_hot} in_cold={in_cold}")

    if in_hot:
        row = next(r for r in memory.fetch_hot_top(50) if r["id"] == mem_id)
        score = row["score"]
        topics = row["topics"]
        instructions = row["instructions"]
        learnings = row["learnings"]
    else:
        rec = memory.get_cold_collection().get(ids=[mem_id], include=["metadatas", "documents"])
        meta = rec["metadatas"][0]
        score = float(meta.get("score", 0.0))
        import json as _json
        topics = _json.loads(meta.get("topics", "[]"))
        instructions = _json.loads(meta.get("instructions", "[]"))
        learnings = _json.loads(meta.get("learnings", "[]"))

    print(f"[smoke] score={score}")
    print(f"[smoke] topics={topics}")
    print(f"[smoke] instructions={instructions}")
    print(f"[smoke] learnings={learnings}")

    # Every new memory is floored to NEW_MEMORY_FLOOR, so ALL of them start hot -
    # recent means top-of-mind. The rubric now only controls how many decay
    # sweeps it survives before draining to cold.
    assert in_hot and not in_cold, (
        f"every new memory should be hot-only, got in_hot={in_hot}, in_cold={in_cold}"
    )
    assert score >= memory.NEW_MEMORY_FLOOR, (
        f"score {score} was not floored to {memory.NEW_MEMORY_FLOOR}"
    )

    return mem_id


def _check_floor_math() -> None:
    """Exercise the max() floor with fixed scores.

    Kept separate from the LLM cases on purpose: asserting "the birthday case
    scores above 0.75" would be testing the model's judgment, which is allowed to
    return exactly 0.75 and make the suite flake. Here the input score is fixed,
    so the assertions are about our arithmetic only.
    """
    print("\n[smoke] -- floor math (no LLM) --")
    cases = [
        ("small talk 0.1 -> floored", 0.1, memory.NEW_MEMORY_FLOOR),
        ("useful 0.4 -> floored",     0.4, memory.NEW_MEMORY_FLOOR),
        ("at the floor 0.75 -> kept", memory.NEW_MEMORY_FLOOR, memory.NEW_MEMORY_FLOOR),
        ("critical 1.0 -> NOT clamped down", 1.0, 1.0),
    ]
    for label, given, expected in cases:
        mem_id = memory_writer.store_summary({
            "topics": ["smoke-floor"],
            "instructions": [],
            "learnings": [f"Floor probe at {given}"],
            "score": given,
        })
        assert mem_id, f"store_summary returned None for {label}"
        try:
            rows = [r for r in memory.fetch_hot_top(200) if r["id"] == mem_id]
            assert rows, f"{label}: not in hot - every new memory should start hot"
            got = rows[0]["score"]
            assert abs(got - expected) < 1e-6, f"{label}: expected {expected}, got {got}"
            assert not _in_cold(mem_id), f"{label}: duplicated into cold"
            print(f"[smoke] {label:36s} given={given} -> stored={got}")
        finally:
            memory.delete_hot(mem_id)
            memory.delete_cold(mem_id)


def _check_recency_tiebreak() -> None:
    """Newer date first, whatever the score.

    The regression guard on the original bug: memories dated May (carrying a
    stale high score) outranking memories formed today.
    """
    print("\n[smoke] -- recency tiebreak --")
    seeds = [
        ("smokew-old", "2020-01-01"),
        ("smokew-new", "2035-12-31"),
        ("smokew-mid", "2027-06-15"),
        ("smokew-oldhigh", "2020-01-01"),   # same old date, higher score
    ]
    for mid, date in seeds:
        memory.delete_hot(mid)
        memory.delete_cold(mid)
        s = 1.0 if mid == "smokew-oldhigh" else 0.5
        memory.store_hot(mid, f"tiebreak probe {date}", s, metadata={
            "user": "Milo", "date": date, "topics": [],
            "instructions": [], "learnings": [f"probe {date}"], "score": s,
        })
    try:
        top = [r["id"] for r in memory.fetch_hot_top(200) if r["id"].startswith("smokew-")]
        print(f"[smoke] order: {top}")
        assert top == ["smokew-new", "smokew-mid", "smokew-oldhigh", "smokew-old"], (
            f"expected newest first, score only within a date, got {top}"
        )
    finally:
        for mid, _ in seeds:
            memory.delete_hot(mid)
            memory.delete_cold(mid)


def main() -> int:
    _check_save_memory_tool()
    if "--offline" in sys.argv[1:]:
        print("\n[ok] writer smoke passed (offline block only)")
        return 0

    high_id = _run_case("HIGH (birthday + address)", HIGH_HISTORY)
    low_id = _run_case("LOW (small talk)", LOW_HISTORY)

    # cleanup
    memory.delete_hot(high_id)
    memory.delete_cold(high_id)
    memory.delete_hot(low_id)
    memory.delete_cold(low_id)

    _check_floor_math()
    _check_recency_tiebreak()

    print("\n[ok] writer smoke passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
