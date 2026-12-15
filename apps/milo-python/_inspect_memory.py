"""Quick read-only dump of what's in the memory stores."""
from __future__ import annotations

import memory


def main() -> int:
    hot = memory.fetch_hot_top(50)
    print(f"=== HOT ({len(hot)}) ===")
    for r in hot:
        print(f"  {r['id']}  score={r['score']}  user={r['user']}")
        if r.get("learnings"):
            print(f"      learnings: {r['learnings']}")
        if r.get("instructions"):
            print(f"      instructions: {r['instructions']}")
        if r.get("topics"):
            print(f"      topics: {r['topics']}")

    cold = memory.get_cold_collection()
    rec = cold.get(include=["metadatas", "documents"])
    print(f"\n=== COLD ({len(rec['ids'])}) ===")
    for mid, doc, meta in zip(rec["ids"], rec["documents"], rec["metadatas"]):
        meta = meta or {}
        print(f"  {mid}  score={meta.get('score')}  date={meta.get('date')}")
        print(f"      doc: {doc[:120]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
