"""
app.py — Flask backend for the Drone Security Agent UI
Serves the frontend and exposes REST + streaming endpoints.

Usage:
    pip install flask flask-cors
    python app.py
    open http://localhost:5000
"""

import json
import os
import sqlite3
import threading
from collections import Counter
from pathlib import Path

from flask import Flask, Response, jsonify, request, send_from_directory
from flask_cors import CORS

# ── optional AI imports ───────────────────────────────────────────────────────
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

try:
    from langchain_groq import ChatGroq
    from langchain.schema import HumanMessage, SystemMessage
    GROQ_AVAILABLE = bool(os.getenv("GROQ_API_KEY"))
except ImportError:
    GROQ_AVAILABLE = False

# ── config ────────────────────────────────────────────────────────────────────

ANN_PATH = os.getenv("ANN_PATH", "annotations.json")
DB_PATH  = os.getenv("DB_PATH",  "frames.db")

app = Flask(__name__, static_folder="static")
CORS(app)

# ── helpers ───────────────────────────────────────────────────────────────────

def mmss(s: float) -> str:
    m, sec = divmod(int(s), 60)
    return f"{m:02d}:{sec:02d}"

def get_db():
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row
    return con

def load_ann():
    if not Path(ANN_PATH).exists():
        return None
    with open(ANN_PATH) as f:
        return json.load(f)

def get_llm():
    if not GROQ_AVAILABLE:
        return None
    return ChatGroq(
        model="llama-3.1-8b-instant",
        api_key=os.getenv("GROQ_API_KEY"),
        temperature=0.1,
        max_tokens=512,
    )

# ── routes: data endpoints ────────────────────────────────────────────────────

@app.route("/api/status")
def api_status():
    ann = load_ann()
    db_exists = Path(DB_PATH).exists()
    return jsonify({
        "annotations": Path(ANN_PATH).exists(),
        "database":    db_exists,
        "groq":        GROQ_AVAILABLE,
        "video":       ann.get("video") if ann else None,
        "duration_s":  ann.get("duration_s") if ann else None,
        "track_count": len(ann.get("tracks", [])) if ann else 0,
    })


@app.route("/api/summary")
def api_summary():
    """Overview stats for the dashboard header."""
    ann = load_ann()
    if not ann:
        return jsonify({"error": "annotations.json not found"}), 404

    tracks  = ann.get("tracks", [])
    counts  = Counter(t["class"] for t in tracks)

    # Peak 10-second window
    buckets: dict[int, int] = {}
    for t in tracks:
        for sec in range(int(t["first_seen_s"]), int(t["last_seen_s"]) + 1):
            b = (sec // 10) * 10
            buckets[b] = buckets.get(b, 0) + 1
    peak_bucket = max(buckets, key=buckets.get) if buckets else 0

    return jsonify({
        "video":       ann.get("video"),
        "duration_s":  ann.get("duration_s"),
        "duration_fmt": mmss(ann.get("duration_s", 0)),
        "total_tracks": len(tracks),
        "class_counts": dict(counts.most_common()),
        "peak_window":  f"{mmss(peak_bucket)}–{mmss(peak_bucket + 10)}",
        "peak_count":   buckets.get(peak_bucket, 0),
    })


@app.route("/api/tracks")
def api_tracks():
    """All tracks, optionally filtered by class."""
    cls = request.args.get("class", "").strip()
    t0  = request.args.get("t0", type=float)
    t1  = request.args.get("t1", type=float)

    if not Path(DB_PATH).exists():
        return jsonify({"error": "frames.db not found — run index.py build"}), 404

    con = get_db()
    query = "SELECT * FROM frames WHERE 1=1"
    params: list = []

    if cls:
        query += " AND class LIKE ?"
        params.append(f"%{cls}%")
    if t0 is not None and t1 is not None:
        query += " AND time_start <= ? AND time_end >= ?"
        params += [t1, t0]

    query += " ORDER BY time_start"
    rows = con.execute(query, params).fetchall()
    con.close()

    return jsonify([dict(r) for r in rows])


@app.route("/api/alerts")
def api_alerts():
    """Read alerts.txt if it exists."""
    alert_path = Path("alerts.txt")
    if not alert_path.exists():
        return jsonify({"alerts": [], "raw": ""})

    raw = alert_path.read_text()
    # Parse individual ALERT lines
    alerts = []
    for line in raw.splitlines():
        line = line.strip()
        if line.upper().startswith("ALERT:"):
            # e.g. "ALERT: HIGH — Person loitering at 00:17"
            severity = "LOW"
            for s in ("HIGH", "MEDIUM", "LOW"):
                if s in line.upper():
                    severity = s
                    break
            alerts.append({"severity": severity, "text": line})
    return jsonify({"alerts": alerts, "raw": raw})


@app.route("/api/timeline")
def api_timeline():
    """Return timeline.txt contents."""
    tl = Path("timeline.txt")
    if not tl.exists():
        return jsonify({"error": "timeline.txt not found — run summarize.py"}), 404
    return jsonify({"content": tl.read_text()})


@app.route("/api/video_summary")
def api_video_summary():
    """Return summary.txt."""
    s = Path("summary.txt")
    if not s.exists():
        return jsonify({"summary": None})
    return jsonify({"summary": s.read_text().strip()})


# ── route: Q&A chat ───────────────────────────────────────────────────────────

ROUTER_SYSTEM = """You are a query router for a drone surveillance system.
Reply with ONLY a JSON object — no explanation, no markdown fences.
Choose one action: class | time | summary | longest | count | peak | freeform

IMPORTANT:
- Use 'class' ONLY when user wants to LIST all objects of a type (e.g. "show all trucks")
- Use 'freeform' for: contextual follow-ups, descriptions, analysis, pronouns like "that person" or "them", or any question asking to describe/explain

JSON schema:
{"action":"<action>","class":"<cls or null>","t0":<seconds or null>,"t1":<seconds or null>}

Examples:
"show all trucks"              → {"action":"class","class":"truck","t0":null,"t1":null}
"what happened at 00:20?"      → {"action":"time","class":null,"t0":20.0,"t1":30.0}
"how many cars"                → {"action":"count","class":"car","t0":null,"t1":null}
"overview"                     → {"action":"summary","class":null,"t0":null,"t1":null}
"busiest time"                 → {"action":"peak","class":null,"t0":null,"t1":null}
"tell me more about that person" → {"action":"freeform","class":null,"t0":null,"t1":null}
"describe the suspicious activity" → {"action":"freeform","class":null,"t0":null,"t1":null}
"what was he wearing"          → {"action":"freeform","class":null,"t0":null,"t1":null}"""

def run_structured_query(intent: dict, ann: dict) -> str:
    action = intent.get("action", "freeform")
    cls    = intent.get("class") or ""
    t0     = intent.get("t0")
    t1     = intent.get("t1")

    con = get_db()

    if action == "class":
        rows = con.execute(
            "SELECT * FROM frames WHERE class LIKE ? ORDER BY time_start",
            (f"%{cls}%",)
        ).fetchall()
        con.close()
        if not rows:
            return f"No '{cls}' objects detected in this video."
        lines = [f"**{len(rows)} '{cls}' track(s) detected:**\n"]
        for r in rows:
            lines.append(
                f"• {r['class']} #{r['track_id']} — "
                f"{mmss(r['time_start'])} to {mmss(r['time_end'])} "
                f"({r['duration']:.1f}s, conf {r['confidence']:.0%})"
            )
        return "\n".join(lines)

    elif action == "time" and t0 is not None:
        t1 = t1 or (t0 + 10)
        rows = con.execute(
            "SELECT * FROM frames WHERE time_start <= ? AND time_end >= ? ORDER BY time_start",
            (t1, t0)
        ).fetchall()
        con.close()
        if not rows:
            return f"Nothing detected between {mmss(t0)} and {mmss(t1)}."
        counts = Counter(r["class"] for r in rows)
        summary = ", ".join(f"{n} {c}" for c, n in counts.most_common())
        lines = [f"**Between {mmss(t0)}–{mmss(t1)}: {summary}**\n"]
        for r in rows:
            lines.append(f"• {r['class']} #{r['track_id']} ({mmss(r['time_start'])}–{mmss(r['time_end'])})")
        return "\n".join(lines)

    elif action == "count":
        if cls:
            n = con.execute(
                "SELECT COUNT(*) FROM frames WHERE class LIKE ?", (f"%{cls}%",)
            ).fetchone()[0]
            con.close()
            return f"**'{cls}'** appeared **{n} time(s)** in the video."
        else:
            rows = con.execute(
                "SELECT class, COUNT(*) as n FROM frames GROUP BY class ORDER BY n DESC"
            ).fetchall()
            con.close()
            lines = ["**Object counts:**\n"]
            for r in rows:
                lines.append(f"• {r['class']}: {r['n']}")
            return "\n".join(lines)

    elif action == "summary":
        rows = con.execute(
            "SELECT class, COUNT(*) as n, ROUND(AVG(duration),1) as avg_dur FROM frames GROUP BY class ORDER BY n DESC"
        ).fetchall()
        con.close()
        duration = ann.get("duration_s", 0)
        lines = [
            f"**Video:** {ann.get('video')} | {mmss(duration)}\n",
            "**Detected objects:**\n"
        ]
        for r in rows:
            lines.append(f"• {r['class']}: {r['n']} appearances (avg {r['avg_dur']}s on screen)")
        return "\n".join(lines)

    elif action == "peak":
        rows = con.execute(
            """SELECT CAST(time_start/10 AS INT)*10 AS bucket, COUNT(*) as n
               FROM frames GROUP BY bucket ORDER BY n DESC LIMIT 5"""
        ).fetchall()
        con.close()
        lines = ["**Top 5 busiest 10-second windows:**\n"]
        for i, r in enumerate(rows, 1):
            lines.append(f"{i}. {mmss(r['bucket'])}–{mmss(r['bucket']+10)} — {r['n']} objects active")
        return "\n".join(lines)

    elif action == "longest":
        clause = "WHERE class LIKE ?" if cls else ""
        params = (f"%{cls}%",) if cls else ()
        rows = con.execute(
            f"SELECT * FROM frames {clause} ORDER BY duration DESC LIMIT 8", params
        ).fetchall()
        con.close()
        label = f"'{cls}'" if cls else "objects"
        lines = [f"**Longest-visible {label}:**\n"]
        for i, r in enumerate(rows, 1):
            lines.append(f"{i}. {r['class']} #{r['track_id']} — {r['duration']:.1f}s ({mmss(r['time_start'])}–{mmss(r['time_end'])})")
        return "\n".join(lines)

    else:
        con.close()
        return None  # signal freeform fallback


@app.route("/api/chat", methods=["POST"])
def api_chat():
    data     = request.json or {}
    question = data.get("question", "").strip()
    history  = data.get("history", [])

    if not question:
        return jsonify({"error": "empty question"}), 400

    ann = load_ann()
    if not ann:
        return jsonify({"answer": "annotations.json not found. Run detect.py first."})

    llm = get_llm()

    # Try structured query first
    if llm and Path(DB_PATH).exists():
        try:
            route_resp = llm.invoke([
                SystemMessage(content=ROUTER_SYSTEM),
                HumanMessage(content=question),
            ])
            raw = route_resp.content.strip().strip("```json").strip("```").strip()
            intent = json.loads(raw)
            answer = run_structured_query(intent, ann)
        except Exception:
            intent = {"action": "freeform"}
            answer = None
    else:
        intent = {"action": "freeform"}
        answer = None

    # Freeform fallback
    if answer is None and llm:
        tracks = ann.get("tracks", [])
        counts = Counter(t["class"] for t in tracks)

        # Top 10 longest-visible tracks
        top_tracks = sorted(tracks, key=lambda t: t["last_seen_s"] - t["first_seen_s"], reverse=True)[:10]
        top_lines = [
            f"  {t['class']} #{t['track_id']} — {mmss(t['first_seen_s'])} to {mmss(t['last_seen_s'])} "
            f"({round(t['last_seen_s']-t['first_seen_s'],1)}s, conf {t['confidence']:.0%})"
            for t in top_tracks
        ]
        # Loitering detections
        loiterers = sorted(
            [t for t in tracks if t["last_seen_s"] - t["first_seen_s"] > 5],
            key=lambda t: t["last_seen_s"] - t["first_seen_s"], reverse=True
        )[:5]
        loiter_lines = [
            f"  {t['class']} #{t['track_id']} loitered {round(t['last_seen_s']-t['first_seen_s'],1)}s "
            f"at {mmss(t['first_seen_s'])}–{mmss(t['last_seen_s'])}"
            for t in loiterers
        ]
        context = (
            f"Video: {ann.get('video')} | Duration: {mmss(ann.get('duration_s', 0))}\n"
            f"Total tracks: {len(tracks)}\n"
            f"Object counts: {dict(counts.most_common(8))}\n\n"
            f"Most notable objects (longest on-screen):\n" + "\n".join(top_lines) + "\n\n"
            f"Loitering detections (visible >5s):\n" + ("\n".join(loiter_lines) or "  None")
        )
        msgs = [SystemMessage(content=(
            "You are a drone security analyst reviewing bounding-box tracking data from a YOLO detector. "
            "You do NOT have access to raw video frames or pixel-level visual information (colours, clothing, faces). "
            "When asked about appearance, clearly state this limitation and instead describe what IS known: "
            "track ID, timestamps, duration on screen, bounding box position, and confidence. "
            "Focus analysis on the most notable detections — longest-visible objects and loitering events. "
            "Be specific, reference track IDs and timestamps.\n\n" + context
        ))]
        for h in history[-6:]:
            msgs.append(HumanMessage(content=h.get("content", "")))
        msgs.append(HumanMessage(content=question))
        try:
            answer = llm.invoke(msgs).content.strip()
        except Exception as e:
            answer = f"LLM error: {e}"
    elif answer is None:
        # No LLM available at all — rule-based fallback
        tracks  = ann.get("tracks", [])
        counts  = Counter(t["class"] for t in tracks)
        answer  = f"Detected: {dict(counts.most_common())}. Total tracks: {len(tracks)}."

    return jsonify({"answer": answer, "intent": intent})


# ── serve frontend ────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return send_from_directory("static", "index.html")


if __name__ == "__main__":
    print("\nDrone Security Agent UI")
    print(f"  annotations : {ANN_PATH}  ({'found' if Path(ANN_PATH).exists() else 'MISSING'})")
    print(f"  database    : {DB_PATH}   ({'found' if Path(DB_PATH).exists() else 'MISSING — run index.py build'})")
    print(f"  groq        : {'enabled' if GROQ_AVAILABLE else 'disabled (set GROQ_API_KEY)'}")
    print(f"\n  → http://localhost:5000\n")
    app.run(debug=True, port=5000)
