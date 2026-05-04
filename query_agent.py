"""
query_agent.py — Interactive follow-up Q&A chat about the surveillance video
Combines SQLite queries (fast, precise) with Groq LLM (natural language understanding)

Usage:
    python query_agent.py                          # uses annotations.json + frames.db
    python query_agent.py annotations.json frames.db
"""

import json
import os
import re
import sqlite3
import sys
from collections import Counter
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain.schema import HumanMessage, SystemMessage

load_dotenv()

# ── config ────────────────────────────────────────────────────────────────────

ANN_PATH = sys.argv[1] if len(sys.argv) > 1 else "annotations.json"
DB_PATH  = sys.argv[2] if len(sys.argv) > 2 else "frames.db"

# ── helpers ───────────────────────────────────────────────────────────────────

def mmss(s: float) -> str:
    m, sec = divmod(int(s), 60)
    return f"{m:02d}:{sec:02d}"

def get_db(path: str) -> sqlite3.Connection:
    con = sqlite3.connect(path)
    con.row_factory = sqlite3.Row
    return con

# ── structured query layer ────────────────────────────────────────────────────
# These run directly against SQLite — fast, deterministic, no LLM needed.
# The LLM decides WHICH function to call based on the user's question.

def query_class(con, cls: str) -> str:
    rows = con.execute(
        "SELECT * FROM frames WHERE class LIKE ? ORDER BY time_start",
        (f"%{cls}%",)
    ).fetchall()
    if not rows:
        return f"No '{cls}' objects were detected in this video."
    lines = [f"{len(rows)} '{cls}' track(s) detected:\n"]
    for r in rows:
        lines.append(
            f"  • {r['class']} #{r['track_id']} — "
            f"{mmss(r['time_start'])} to {mmss(r['time_end'])} "
            f"({r['duration']:.1f}s on screen, confidence {r['confidence']:.0%})"
        )
    return "\n".join(lines)


def query_time_window(con, t0: float, t1: float) -> str:
    rows = con.execute(
        """SELECT * FROM frames
           WHERE time_start <= ? AND time_end >= ?
           ORDER BY time_start""",
        (t1, t0)
    ).fetchall()
    if not rows:
        return f"Nothing detected between {mmss(t0)} and {mmss(t1)}."
    counts = Counter(r["class"] for r in rows)
    summary = ", ".join(f"{n} {cls}" for cls, n in counts.most_common())
    lines = [f"Between {mmss(t0)} and {mmss(t1)}: {summary}\n"]
    for r in rows:
        lines.append(
            f"  • {r['class']} #{r['track_id']} "
            f"({mmss(r['time_start'])}–{mmss(r['time_end'])})"
        )
    return "\n".join(lines)


def query_summary(con, ann: dict) -> str:
    rows = con.execute(
        """SELECT class, COUNT(*) as n,
                  ROUND(AVG(duration), 1) as avg_dur,
                  ROUND(MIN(time_start), 1) as first,
                  ROUND(MAX(time_end), 1) as last
           FROM frames GROUP BY class ORDER BY n DESC"""
    ).fetchall()
    duration = ann.get("duration_s", 0)
    lines = [
        f"Video: {ann.get('video', 'unknown')}",
        f"Duration: {mmss(duration)} | Total tracks: {len(ann.get('tracks', []))}\n",
        f"{'Object':<18} {'Count':>5}  {'Avg on-screen':>13}  {'First seen':>10}  {'Last seen':>9}",
        "─" * 62,
    ]
    for r in rows:
        lines.append(
            f"  {r['class']:<16} {r['n']:>5}  "
            f"{r['avg_dur']:>11.1f}s  "
            f"{mmss(r['first']):>10}  {mmss(r['last']):>9}"
        )
    return "\n".join(lines)


def query_longest(con, cls: str = "") -> str:
    clause = "WHERE class LIKE ?" if cls else ""
    params = (f"%{cls}%",) if cls else ()
    rows = con.execute(
        f"SELECT * FROM frames {clause} ORDER BY duration DESC LIMIT 10",
        params
    ).fetchall()
    label = f"longest-visible '{cls}'" if cls else "longest-visible objects"
    lines = [f"Top {len(rows)} {label}:\n"]
    for i, r in enumerate(rows, 1):
        lines.append(
            f"  {i:>2}. {r['class']} #{r['track_id']} — "
            f"{r['duration']:.1f}s  "
            f"({mmss(r['time_start'])}–{mmss(r['time_end'])})"
        )
    return "\n".join(lines)


def query_count(con, cls: str = "") -> str:
    if cls:
        n = con.execute(
            "SELECT COUNT(*) FROM frames WHERE class LIKE ?",
            (f"%{cls}%",)
        ).fetchone()[0]
        return f"'{cls}' appeared {n} time(s) in total."
    else:
        rows = con.execute(
            "SELECT class, COUNT(*) as n FROM frames GROUP BY class ORDER BY n DESC"
        ).fetchall()
        lines = ["Object counts across full video:\n"]
        for r in rows:
            bar = "█" * min(r["n"], 40)
            lines.append(f"  {r['class']:<18} {r['n']:>4}  {bar}")
        return "\n".join(lines)


def query_peak(con) -> str:
    rows = con.execute(
        """SELECT CAST(time_start / 10 AS INT) * 10 AS bucket,
                  COUNT(*) as n
           FROM frames
           GROUP BY bucket
           ORDER BY n DESC
           LIMIT 5"""
    ).fetchall()
    lines = ["Top 5 busiest 10-second windows:\n"]
    for i, r in enumerate(rows, 1):
        t0, t1 = r["bucket"], r["bucket"] + 10
        lines.append(f"  {i}. {mmss(t0)}–{mmss(t1)}  ({r['n']} objects active)")
    return "\n".join(lines)


# ── intent router (LLM decides which tool to call) ────────────────────────────

ROUTER_SYSTEM = """You are a query router for a drone surveillance system.
The user asks a natural-language question about a video. 
You must reply with ONLY a JSON object — no explanation, no markdown fences.

Choose one action from this list:
  class       → user asks to LIST/SHOW a specific object type (e.g. "show all trucks")
  time        → user asks what happened during a time window
  summary     → user wants an overview / "what happened"
  longest     → user asks what was visible the longest
  count       → user asks how many of something appeared
  peak        → user asks when activity was highest / busiest period
  freeform    → contextual follow-ups, descriptions, analysis, or anything else

IMPORTANT: Use freeform when:
  - The question is a follow-up referring to something mentioned earlier (e.g. "tell me more about that", "describe them", "what were they doing")
  - The question asks for analysis, description, or interpretation
  - The question uses pronouns like "that person", "them", "it" without specifying a class to list

JSON schema:
{
  "action": "<one of the actions above>",
  "class":  "<object class if relevant, else null>",
  "t0":     "<start time as seconds float if relevant, else null>",
  "t1":     "<end time as seconds float if relevant, else null>"
}

Examples:
  "show all trucks"              → {"action":"class","class":"truck","t0":null,"t1":null}
  "what happened at 00:20?"      → {"action":"time","class":null,"t0":20.0,"t1":30.0}
  "how many cars were seen"      → {"action":"count","class":"car","t0":null,"t1":null}
  "give me an overview"          → {"action":"summary","class":null,"t0":null,"t1":null}
  "what was there the most"      → {"action":"longest","class":null,"t0":null,"t1":null}
  "when was it busiest"          → {"action":"peak","class":null,"t0":null,"t1":null}
  "tell me more about that person" → {"action":"freeform","class":null,"t0":null,"t1":null}
  "describe the suspicious activity" → {"action":"freeform","class":null,"t0":null,"t1":null}
  "what was the person doing"    → {"action":"freeform","class":null,"t0":null,"t1":null}
"""

TIME_RE = re.compile(r"(\d{1,2}):(\d{2})")

def parse_time_from_text(text: str):
    """Extract up to two MM:SS timestamps from a string → (t0, t1) in seconds."""
    matches = TIME_RE.findall(text)
    times = [int(m)*60 + int(s) for m, s in matches]
    if len(times) >= 2:
        return float(times[0]), float(times[1])
    elif len(times) == 1:
        return float(times[0]), float(times[0]) + 10.0
    return None, None

def route(llm: ChatGroq, question: str) -> dict:
    """Ask the LLM to classify the intent, return parsed JSON."""
    resp = llm.invoke([
        SystemMessage(content=ROUTER_SYSTEM),
        HumanMessage(content=question),
    ])
    raw = resp.content.strip().strip("```json").strip("```").strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        # Fallback: detect time pattern in question directly
        t0, t1 = parse_time_from_text(question)
        if t0 is not None:
            return {"action": "time", "class": None, "t0": t0, "t1": t1}
        return {"action": "freeform", "class": None, "t0": None, "t1": None}


def freeform_answer(llm: ChatGroq, question: str, ann: dict, history: list) -> str:
    """Fallback — let the LLM answer from video context + chat history."""
    tracks  = ann.get("tracks", [])
    counts  = Counter(t["class"] for t in tracks)

    # Top 10 longest-visible tracks (most notable objects)
    top_tracks = sorted(tracks, key=lambda t: t["last_seen_s"] - t["first_seen_s"], reverse=True)[:10]
    top_lines = []
    for t in top_tracks:
        dur = round(t["last_seen_s"] - t["first_seen_s"], 1)
        top_lines.append(
            f"  {t['class']} #{t['track_id']} — visible {mmss(t['first_seen_s'])} to {mmss(t['last_seen_s'])} "
            f"({dur}s, conf {t['confidence']:.0%})"
        )

    # Loitering detections (visible > 5s)
    loiterers = [t for t in tracks if t["last_seen_s"] - t["first_seen_s"] > 5]
    loiter_lines = []
    for t in sorted(loiterers, key=lambda t: t["last_seen_s"] - t["first_seen_s"], reverse=True)[:5]:
        dur = round(t["last_seen_s"] - t["first_seen_s"], 1)
        loiter_lines.append(
            f"  {t['class']} #{t['track_id']} loitered for {dur}s at {mmss(t['first_seen_s'])}–{mmss(t['last_seen_s'])}"
        )

    context = (
        f"Video: {ann.get('video')} | Duration: {mmss(ann.get('duration_s', 0))}\n"
        f"Total tracks: {len(tracks)}\n"
        f"Object counts: { {c: n for c, n in counts.most_common(8)} }\n\n"
        f"Most notable objects (longest on-screen):\n" + "\n".join(top_lines) + "\n\n"
        f"Loitering detections (visible > 5s):\n" + ("\n".join(loiter_lines) if loiter_lines else "  None")
    )
    messages = [
        SystemMessage(content=(
            "You are a drone security analyst. Answer questions about the surveillance video "
            "based on the detection data below. Be specific — reference track IDs, timestamps, "
            "and durations from the data. When asked to describe a person or object, "
            "focus on the most notable ones (longest visible, loitering, suspicious). "
            "Be concise and professional.\n\n"
            f"{context}"
        )),
        *history,
        HumanMessage(content=question),
    ]
    return llm.invoke(messages).content.strip()


# ── dispatch ──────────────────────────────────────────────────────────────────

def dispatch(intent: dict, con: sqlite3.Connection, ann: dict,
             llm: ChatGroq, question: str, history: list) -> str:
    action = intent.get("action", "freeform")
    cls    = intent.get("class") or ""
    t0     = intent.get("t0")
    t1     = intent.get("t1")

    if action == "class":
        return query_class(con, cls)
    elif action == "time" and t0 is not None:
        return query_time_window(con, float(t0), float(t1 or t0 + 10))
    elif action == "summary":
        return query_summary(con, ann)
    elif action == "longest":
        return query_longest(con, cls)
    elif action == "count":
        return query_count(con, cls)
    elif action == "peak":
        return query_peak(con)
    else:
        return freeform_answer(llm, question, ann, history)


# ── REPL ──────────────────────────────────────────────────────────────────────

BANNER = """
╔══════════════════════════════════════════════════════╗
║       Drone Security Agent — Follow-up Q&A           ║
╚══════════════════════════════════════════════════════╝
Ask anything about the video. Type  help  or  quit  to exit.

Example questions:
  • What trucks appeared?
  • Show all persons
  • What happened between 00:10 and 00:40?
  • How many cars were there?
  • When was the busiest period?
  • Give me an overview of the video
  • What was visible the longest?
"""

HELP = """
Commands:
  <any question>        natural language query
  summary               full object count table
  peak                  busiest time windows
  quit / exit / q       leave

Direct class queries (no AI needed):
  truck / person / car / bicycle / motorcycle ...
"""

def main():
    print(BANNER)

    # Load data
    if not os.path.exists(ANN_PATH):
        print(f"ERROR: {ANN_PATH} not found. Run detect.py first.")
        sys.exit(1)
    if not os.path.exists(DB_PATH):
        print(f"ERROR: {DB_PATH} not found. Run: python index.py build")
        sys.exit(1)

    with open(ANN_PATH) as f:
        ann = json.load(f)

    con = get_db(DB_PATH)

    llm = ChatGroq(
        model="llama-3.1-8b-instant",
        api_key=os.getenv("GROQ_API_KEY"),
        temperature=0.1,
        max_tokens=512,
    )

    history = []   # keeps last N exchanges for context

    print(f"Loaded: {ann.get('video')} | "
          f"{mmss(ann.get('duration_s', 0))} | "
          f"{len(ann.get('tracks', []))} tracks\n")

    while True:
        try:
            question = input("you > ").strip()
        except (EOFError, KeyboardInterrupt):
            break

        if not question:
            continue
        if question.lower() in ("quit", "exit", "q"):
            break
        if question.lower() == "help":
            print(HELP)
            continue

        # Route → dispatch → answer
        intent = route(llm, question)

        if os.getenv("DEBUG"):
            print(f"  [intent: {intent}]")

        answer = dispatch(intent, con, ann, llm, question, history)
        print(f"\nagent > {answer}\n")

        # Keep last 6 messages as rolling context
        history.append(HumanMessage(content=question))
        history.append(HumanMessage(content=answer))   # assistant turn
        history = history[-6:]

    con.close()
    print("\nSession ended.")


if __name__ == "__main__":
    main()
