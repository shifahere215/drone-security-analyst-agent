import json
import sys
import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq          # pip install langchain-groq
from langchain.schema import HumanMessage, SystemMessage

load_dotenv()

SYSTEM_PROMPT = """You are a drone security analyst AI. 
You receive a timeline of detected objects from a surveillance drone.
Your job is to:
1. Identify any suspicious activity (loitering, unusual vehicles, late-night activity)
2. Generate concise security alerts in this format:
   ALERT: [severity: LOW/MEDIUM/HIGH] — [description] at [time]
3. Provide a one-sentence video summary at the end.
Be specific. Reference track IDs and timestamps. If you see extended loitering (> 5 seconds), you MUST flag it as MEDIUM or HIGH severity."""


def build_summary(ann: dict) -> str:
    tracks = sorted(ann["tracks"], key=lambda t: t["first_seen_s"])

    # Class-level summary
    from collections import Counter
    class_counts = Counter(t["class"] for t in tracks)

    def mmss(s):
        m, s2 = divmod(int(s), 60)
        return f"{m:02d}:{s2:02d}"

    lines = [
        f"Video: {ann['video']} | Duration: {mmss(ann['duration_s'])} ({ann['duration_s']}s)",
        f"Total unique tracks: {len(tracks)}",
        "",
        "=== Object counts ===",
    ]
    for cls, n in class_counts.most_common():
        lines.append(f"  {cls}: {n}")

    lines.append("")
    lines.append("=== Key events (first 60 tracks with real timestamps) ===")

    for t in tracks[:60]:
        duration = round(t["last_seen_s"] - t["first_seen_s"], 1)
        lines.append(
            f"  {t['class']} #{t['track_id']} — "
            f"{mmss(t['first_seen_s'])} to {mmss(t['last_seen_s'])} "
            f"({duration}s visible)"
        )

    return "\n".join(lines)


def main():
    ann_path = sys.argv[1] if len(sys.argv) > 1 else "annotations.json"

    with open(ann_path) as f:
        ann = json.load(f)

    summary = build_summary(ann)
    print("=== Sending to Security Agent ===\n")
    print(summary)
    print("\n=== Agent Analysis ===\n")

    llm = ChatGroq(
        model="llama-3.1-8b-instant",  # Updated to a supported Groq model
        api_key=os.getenv("GROQ_API_KEY"),
        temperature=0.2,
    )

    response = llm.invoke([
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=summary),
    ])

    print(response.content)


if __name__ == "__main__":
    main()