"""
summarize.py — Convert annotations.json to human-readable timeline.txt
Usage: python summarize.py annotations.json timeline.txt
"""

import json
import sys
from collections import Counter, defaultdict


def mmss(s: float) -> str:
    m, s = divmod(int(s), 60)
    return f"{m:02d}:{s:02d}"


def main():
    ann_path = sys.argv[1] if len(sys.argv) > 1 else "annotations.json"
    out_path = sys.argv[2] if len(sys.argv) > 2 else "timeline.txt"

    with open(ann_path) as f:
        ann = json.load(f)

    tracks = sorted(ann["tracks"], key=lambda t: t["first_seen_s"])

    by_second = defaultdict(Counter)
    for t in tracks:
        cls   = t["class"]
        start = int(t["first_seen_s"])
        end   = int(t["last_seen_s"])
        for sec in range(start, end + 1):
            by_second[sec][cls] += 1

    lines = []
    lines.append(f"video: {ann['video']}")
    lines.append(f"duration: {mmss(ann['duration_s'])}  ({ann['duration_s']:.1f}s)")
    lines.append(f"total tracks: {len(tracks)}")
    lines.append("")
    lines.append("=== summary by class ===")

    class_totals = Counter(t["class"] for t in tracks)
    for cls, n in class_totals.most_common():
        lines.append(f"  {cls:20s} {n:4d} appearances")

    lines.append("")
    lines.append("=== timeline (per-second snapshot, only when scene changes) ===")
    lines.append("time   objects present")
    lines.append("-----  ----------------")

    prev = None
    for sec in sorted(by_second):
        present   = by_second[sec]
        signature = tuple(sorted(present.items()))
        if signature == prev:
            continue
        prev = signature
        desc = ", ".join(
            f"{n}x {cls}" if n > 1 else cls
            for cls, n in present.most_common()
        )
        lines.append(f"{mmss(sec)}  {desc}")

    lines.append("")
    lines.append("=== individual tracks (chronological) ===")
    for t in tracks:
        lines.append(
            f"{mmss(t['first_seen_s'])} - {mmss(t['last_seen_s'])}  "
            f"{t['class']:15s}  #id={t['track_id']}"
        )

    with open(out_path, "w") as f:
        f.write("\n".join(lines) + "\n")

    print(f"Wrote {out_path} ({len(lines)} lines)")


if __name__ == "__main__":
    main()
