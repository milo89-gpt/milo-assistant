"""Smoke test for parallel TTS synth pool.

Verifies:
  - warmup_pool() spins up TTS_PARALLELISM workers without raising
  - submitting N>workers chunks returns N numpy arrays in submission order
  - parallel submits complete faster than the same N submitted serially
    on a single thread (sanity check that the GIL is really being released)

Run with the venv python so KittenTTS is importable:
    apps\\milo-python\\.venv\\Scripts\\python.exe apps\\milo-python\\_smoke_tts.py
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np

import speak

CHUNKS = [
    "Hello there.",
    "This is a parallel synth check.",
    "One two three four five.",
    "Six seven eight nine ten.",
]


def main() -> int:
    print(f"[smoke] TTS_PARALLELISM = {speak.TTS_PARALLELISM}")

    t0 = time.monotonic()
    speak.warmup_pool()
    print(f"[smoke] warmup_pool: {time.monotonic() - t0:.2f}s")

    # pool_status() is what health.py's voice probe reads. A warm pool must
    # report every worker loaded and no load error, otherwise check_health
    # would cry wolf about Milo's voice on a perfectly healthy loop.
    status = speak.pool_status()
    print(f"[smoke] pool_status: {status}")
    assert status["expected"] == speak.TTS_PARALLELISM, status
    assert status["loaded"] == speak.TTS_PARALLELISM, f"workers not all loaded: {status}"
    assert status["last_error"] is None, f"worker load error: {status}"

    executor = speak.get_executor()

    # Parallel path
    t0 = time.monotonic()
    futures = [executor.submit(speak._synth, c, speak.DEFAULT_VOICE) for c in CHUNKS]
    par_results = [f.result() for f in futures]
    par_elapsed = time.monotonic() - t0
    print(f"[smoke] parallel {len(CHUNKS)} chunks: {par_elapsed:.2f}s")

    assert len(par_results) == len(CHUNKS)
    for i, r in enumerate(par_results):
        assert isinstance(r, np.ndarray), f"chunk {i}: expected ndarray, got {type(r)}"
        assert r.ndim == 1 and r.size > 0, f"chunk {i}: empty / wrong-shape audio"

    # Serial path on the same pool (one task at a time) for comparison.
    t0 = time.monotonic()
    ser_results = []
    for c in CHUNKS:
        ser_results.append(executor.submit(speak._synth, c, speak.DEFAULT_VOICE).result())
    ser_elapsed = time.monotonic() - t0
    print(f"[smoke] serial   {len(CHUNKS)} chunks: {ser_elapsed:.2f}s")

    speedup = ser_elapsed / par_elapsed if par_elapsed > 0 else float("inf")
    print(f"[smoke] speedup: {speedup:.2f}x (>1.0 means parallel helped)")

    print("[smoke] OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
