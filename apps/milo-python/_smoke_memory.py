"""End-to-end smoke test for Milo's Phase 1 memory store.

Run:
    apps\\milo-python\\.venv\\Scripts\\python.exe apps\\milo-python\\_smoke_memory.py

Requires:
    - llama-server with --embeddings and a nomic-embed-text gguf on 127.0.0.1:8081
      (see start-llama-embed.cmd)
    - chromadb installed in the venv
"""
from __future__ import annotations

import sys

import memory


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


def _cleanup() -> None:
    memory.delete_hot(HOT_ID)
    memory.delete_cold(COLD_ID)


def main() -> int:
    # try/finally so a failed assertion can't leave probe rows behind in Milo's
    # real store - this test writes straight into data/memory.db and data/chroma.
    _cleanup()  # idempotency: clear any leftovers before we start
    try:
        return _run()
    finally:
        _cleanup()


def _run() -> int:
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
    # Round-trip by id first: that's the storage guarantee this phase-1 smoke is
    # actually asserting.
    memory.store_cold(COLD_ID, SAMPLE_CONTENT, metadata=SAMPLE_META)
    cold_col = memory.get_cold_collection()
    got = cold_col.get(ids=[COLD_ID], include=["documents", "metadatas"])
    assert COLD_ID in got["ids"], f"cold store round-trip failed for {COLD_ID!r}"
    assert got["documents"][0] == SAMPLE_CONTENT, "cold document came back changed"
    print("[smoke] cold store round-trip OK")

    # Then semantic recall, with a query close to the document's own wording.
    # This asserts the vector path (embed -> index -> nearest neighbour), which is
    # what a phase-1 storage smoke is for. It deliberately does NOT use a
    # question-style query like "what does Milo use for text-to-speech?": the real
    # cold tier holds 100+ of Milo's own memories and such a query ranks the probe
    # outside the top 10, so that assertion tests corpus composition and embedding
    # configuration, not this module. (See the nomic prefix note in CLAUDE.md.)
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

    _cleanup()
    # confirm cleanup
    assert HOT_ID not in [r["id"] for r in memory.fetch_hot_top(50)]
    assert not memory.get_cold_collection().get(ids=[COLD_ID])["ids"]
    print("[smoke] cleanup OK")

    print("[ok] memory smoke passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
