"""
summarize_video.py — Generate a one-sentence AI summary of the whole video
Reads annotations.json, sends stats to Groq, writes summary.txt

Usage:
    python summarize_video.py                        # uses annotations.json
    python summarize_video.py annotations.json       # explicit input
    python summarize_video.py annotations.json summary.txt  # explicit output
"""

import json
import os
import sys
from collections import Counter
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain.schema import HumanMessage, SystemMessage

load_dotenv()

# ── helpers ───────────────────────────────────────────────────────────────────

def mmss(s: float) -> str:
    m, sec = divmod(int(s), 60)
    return f"{m:02d}:{sec:02d}"

def build_context(ann: dict) -> str:
    """Compress annotations into a tight stats block for the LLM."""
    tracks   = ann["tracks"]
    duration = ann["duration_s"]
    counts   = Counter(t["class"] for t in tracks)

    # Peak activity window — find the 10-second bucket with most tracks active
    buckets: dict[int, int] = {}
    for t in tracks:
        for sec in range(int(t["first_seen_s"]), int(t["last_seen_s"]) + 1):
            bucket = (sec // 10) * 10
            buckets[bucket] = buckets.get(bucket, 0) + 1
    peak_bucket = max(buckets, key=buckets.get) if buckets else 0
    peak_count  = buckets.get(peak_bucket, 0)

    # Longest-duration tracks (most prominent objects)
    top_tracks = sorted(
        tracks,
        key=lambda t: t["last_seen_s"] - t["first_seen_s"],
        reverse=True
    )[:5]

    lines = [
        f"Video file  : {ann['video']}",
        f"Duration    : {mmss(duration)} ({duration:.0f}s)",
        f"Total tracks: {len(tracks)}",
        "",
        "Object counts:",
    ]
    for cls, n in counts.most_common():
        lines.append(f"  {cls}: {n}")

    lines += [
        "",
        f"Peak activity: {mmss(peak_bucket)}–{mmss(peak_bucket + 10)} "
        f"({peak_count} objects active)",
        "",
        "Most prominent objects (longest on-screen):",
    ]
    for t in top_tracks:
        dur = t["last_seen_s"] - t["first_seen_s"]
        lines.append(
            f"  {t['class']} #{t['track_id']} — "
            f"{mmss(t['first_seen_s'])} to {mmss(t['last_seen_s'])} ({dur:.1f}s)"
        )

    return "\n".join(lines)

# ── prompt ────────────────────────────────────────────────────────────────────

SYSTEM = """You are a drone security analyst writing concise incident reports.
Given object-detection statistics from a surveillance video, write EXACTLY ONE sentence
that summarises what happened in the video.

Rules:
- One sentence only. No bullet points, no line breaks.
- Mention the most significant object types and their activity.
- Include a timestamp reference (e.g. "peaking at 00:20").
- Use plain, professional language — no speculation beyond the data.
- Do NOT start with "The video shows" or "This video". Start with the activity."""

# ── main ──────────────────────────────────────────────────────────────────────

def main():
    ann_path = sys.argv[1] if len(sys.argv) > 1 else "annotations.json"
    out_path = sys.argv[2] if len(sys.argv) > 2 else "summary.txt"

    print(f"Reading {ann_path} ...")
    with open(ann_path) as f:
        ann = json.load(f)

    context = build_context(ann)

    if os.getenv("GROQ_API_KEY"):
        print("Generating summary via Groq ...")
        llm = ChatGroq(
            model="llama-3.1-8b-instant",
            api_key=os.getenv("GROQ_API_KEY"),
            temperature=0.1,          # low temp = factual, consistent
            max_tokens=120,           # one sentence needs no more
        )
        response = llm.invoke([
            SystemMessage(content=SYSTEM),
            HumanMessage(content=context),
        ])
        summary = response.content.strip()
    else:
        # Fallback: rule-based summary (no API key needed)
        print("No GROQ_API_KEY found — using rule-based summary fallback ...")
        tracks   = ann["tracks"]
        duration = ann["duration_s"]
        counts   = Counter(t["class"] for t in tracks)
        top      = counts.most_common(3)
        parts    = [f"{n} {cls}{'s' if n > 1 else ''}" for cls, n in top]
        obj_str  = ", ".join(parts[:-1]) + (f" and {parts[-1]}" if len(parts) > 1 else parts[0])
        summary  = (
            f"Continuous surveillance over {mmss(duration)} captured {obj_str} "
            f"across {len(tracks)} tracked objects in the monitored area."
        )

    print(f"\nSummary:\n  {summary}\n")

    # Write plain text
    with open(out_path, "w") as f:
        f.write(summary + "\n")

    # Also append to alerts.txt if it exists (keeps all agent output together)
    if os.path.exists("alerts.txt"):
        with open("alerts.txt", "a") as f:
            f.write(f"\n--- VIDEO SUMMARY ---\n{summary}\n")
        print(f"Appended to alerts.txt")

    print(f"Wrote {out_path}")

if __name__ == "__main__":
    main()
