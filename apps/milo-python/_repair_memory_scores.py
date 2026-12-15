"""One-time repair: cold memories carrying a stale, too-high score.

Before the demote() fix, demoting a hot memory copied its *original* score
(the hot Chroma copy, which decay never touched) into cold. So cold filled up
with rows at 0.75-0.95, and one recall bump re-promoted any of them above every
fresh memory. A correct cold row is always below PROMOTE_THRESHOLD (it would
have been promoted otherwise), so every cold row at or above it is one of
these. They're set to REPAIRED_SCORE, just under DEMOTE_THRESHOLD, which is
where a correctly demoted row lands. Cold rows below the threshold (older
rubric scores) and all hot rows are left alone.

Dry run by default. `--apply` backs up data/memory.db and data/chroma first.

    .venv\\Scripts\\python.exe _repair_memory_scores.py [--apply]
"""
from __future__ import annotations

import shutil
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import memory

REPAIRED_SCORE = 0.35


def main() -> int:
    apply = "--apply" in sys.argv[1:]
    cold = memory.get_cold_collection()
    rec = cold.get(include=["metadatas"])
    bad = [(mid, dict(m or {})) for mid, m in zip(rec["ids"], rec["metadatas"])
           if float((m or {}).get("score", 0) or 0) >= memory.PROMOTE_THRESHOLD]
    print(f"cold rows: {len(rec['ids'])}, at or above {memory.PROMOTE_THRESHOLD}: {len(bad)}")
    if not bad or not apply:
        if bad:
            print("dry run - nothing changed. Re-run with --apply to set them to "
                  f"{REPAIRED_SCORE}.")
        return 0

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    backup = memory.DATA_DIR / f"backup-{stamp}"
    backup.mkdir()
    shutil.copy2(memory.SQLITE_PATH, backup / memory.SQLITE_PATH.name)
    for side in ("-wal", "-shm"):
        p = memory.SQLITE_PATH.with_name(memory.SQLITE_PATH.name + side)
        if p.exists():
            shutil.copy2(p, backup / p.name)
    shutil.copytree(memory.CHROMA_DIR, backup / memory.CHROMA_DIR.name)
    print(f"backed up to {backup}")

    for mid, meta in bad:
        meta["score"] = REPAIRED_SCORE
    for i in range(0, len(bad), 100):
        chunk = bad[i:i + 100]
        cold.update(ids=[m for m, _ in chunk], metadatas=[m for _, m in chunk])
    left = sum(1 for m in cold.get(include=["metadatas"])["metadatas"]
               if float((m or {}).get("score", 0) or 0) >= memory.PROMOTE_THRESHOLD)
    print(f"repaired {len(bad)}; cold rows still at or above the threshold: {left}")
    return 0 if left == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
