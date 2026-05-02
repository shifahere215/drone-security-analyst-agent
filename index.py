"""
index.py — Build a SQLite frame-by-frame index from annotations.json
Then query it interactively or via CLI.

Usage:
    python index.py build   annotations.json  [frames.db]   # ingest JSON → DB
    python index.py query   "truck"           [frames.db]   # query by class
    python index.py query   "00:00-00:30"     [frames.db]   # query by time range
    python index.py summary                   [frames.db]   # show all class counts
    python index.py shell                     [frames.db]   # interactive REPL
"""

import json
import re
import sqlite3
import sys
from pathlib import Path

# ── helpers ──────────────────────────────────────────────────────────────────

def mmss(s: float) -> str:
    m, sec = divmod(int(s), 60)
    return f"{m:02d}:{sec:02d}"

def parse_mmss(s: str) -> float:
    """'01:23' → 83.0"""
    parts = s.strip().split(":")
    return int(parts[0]) * 60 + int(parts[1])

def get_db(path: str) -> sqlite3.Connection:
    con = sqlite3.connect(path)
    con.row_factory = sqlite3.Row
    return con

# ── schema ───────────────────────────────────────────────────────────────────

SCHEMA = """
CREATE TABLE IF NOT EXISTS frames (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    track_id    INTEGER NOT NULL,
    class       TEXT    NOT NULL,
    confidence  REAL,
    time_start  REAL    NOT NULL,   -- seconds, first seen
    time_end    REAL    NOT NULL,   -- seconds, last seen
    duration    REAL    GENERATED ALWAYS AS (time_end - time_start) STORED,
    bbox_x1     REAL,
    bbox_y1     REAL,
    bbox_x2     REAL,
    bbox_y2     REAL,
    video       TEXT
);

CREATE INDEX IF NOT EXISTS idx_class      ON frames(class);
CREATE INDEX IF NOT EXISTS idx_time_start ON frames(time_start);
CREATE INDEX IF NOT EXISTS idx_track_id   ON frames(track_id);
"""

# ── build ─────────────────────────────────────────────────────────────────────

def cmd_build(ann_path: str, db_path: str):
    print(f"Reading {ann_path} ...")
    with open(ann_path) as f:
        ann = json.load(f)

    video = ann.get("video", "unknown")
    tracks = ann.get("tracks", [])

    con = get_db(db_path)
    con.executescript(SCHEMA)

    # Clear previous data for this video so re-runs are idempotent
    con.execute("DELETE FROM frames WHERE video = ?", (video,))

    rows = []
    for t in tracks:
        bbox = t["bboxes"][0] if t.get("bboxes") else [None, None, None, None]
        rows.append((
            t["track_id"],
            t["class"],
            t.get("confidence"),
            t["first_seen_s"],
            t["last_seen_s"],
            bbox[0], bbox[1], bbox[2], bbox[3],
            video,
        ))

    con.executemany("""
        INSERT INTO frames
            (track_id, class, confidence, time_start, time_end,
             bbox_x1, bbox_y1, bbox_x2, bbox_y2, video)
        VALUES (?,?,?,?,?,?,?,?,?,?)
    """, rows)

    con.commit()
    con.close()

    print(f"Indexed {len(rows)} tracks → {db_path}")
    print(f"Run:  python index.py summary {db_path}")


# ── query helpers ─────────────────────────────────────────────────────────────

def print_rows(rows, label=""):
    if label:
        print(f"\n{label}")
    if not rows:
        print("  (no results)")
        return
    print(f"  {'class':<15} {'track':>5}  {'start':>6}  {'end':>6}  {'duration':>8}  confidence")
    print("  " + "-" * 62)
    for r in rows:
        print(
            f"  {r['class']:<15} #{r['track_id']:>4}  "
            f"{mmss(r['time_start']):>6}  {mmss(r['time_end']):>6}  "
            f"{r['duration']:>7.1f}s  {r['confidence']:.2f}"
        )
    print(f"  → {len(rows)} result(s)")


def query_class(con, keyword: str):
    """Fuzzy class search, e.g. 'truck' matches 'truck' and 'fire truck'."""
    rows = con.execute(
        "SELECT * FROM frames WHERE class LIKE ? ORDER BY time_start",
        (f"%{keyword}%",)
    ).fetchall()
    print_rows(rows, label=f"Results for class ~ '{keyword}'")


def query_time_range(con, spec: str):
    """'00:10-00:40' → all tracks visible in that window."""
    parts = spec.split("-")
    t0 = parse_mmss(parts[0])
    t1 = parse_mmss(parts[1])
    rows = con.execute(
        """SELECT * FROM frames
           WHERE time_start <= ? AND time_end >= ?
           ORDER BY time_start""",
        (t1, t0)
    ).fetchall()
    print_rows(rows, label=f"Results for time window {spec}")


def query_summary(con):
    rows = con.execute(
        """SELECT class,
                  COUNT(*)              AS appearances,
                  ROUND(AVG(duration),1) AS avg_dur_s,
                  ROUND(MIN(time_start),1) AS first_seen,
                  ROUND(MAX(time_end),1)   AS last_seen
           FROM frames
           GROUP BY class
           ORDER BY appearances DESC"""
    ).fetchall()
    print(f"\n{'class':<20} {'count':>6}  {'avg dur':>8}  {'first':>6}  {'last':>6}")
    print("-" * 56)
    for r in rows:
        print(
            f"  {r['class']:<18} {r['appearances']:>6}  "
            f"{r['avg_dur_s']:>7.1f}s  "
            f"{mmss(r['first_seen']):>6}  {mmss(r['last_seen']):>6}"
        )


# ── CLI dispatch ──────────────────────────────────────────────────────────────

TIME_RE = re.compile(r"^\d{2}:\d{2}-\d{2}:\d{2}$")

def cmd_query(term: str, db_path: str):
    con = get_db(db_path)
    if TIME_RE.match(term):
        query_time_range(con, term)
    else:
        query_class(con, term)
    con.close()

def cmd_summary(db_path: str):
    con = get_db(db_path)
    query_summary(con)
    con.close()

def cmd_shell(db_path: str):
    """Interactive query REPL."""
    con = get_db(db_path)
    print("Frame index shell. Commands:")
    print("  <class name>          e.g.  truck   person   car")
    print("  <time range>          e.g.  00:10-00:40")
    print("  summary               class totals")
    print("  sql <raw SQL>         run any SELECT")
    print("  quit / exit           leave shell")
    print()
    while True:
        try:
            line = input("index> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not line:
            continue
        if line in ("quit", "exit", "q"):
            break
        elif line == "summary":
            query_summary(con)
        elif line.startswith("sql "):
            raw = line[4:].strip()
            try:
                rows = con.execute(raw).fetchall()
                for r in rows:
                    print(dict(r))
                print(f"  → {len(rows)} row(s)")
            except Exception as e:
                print(f"  Error: {e}")
        elif TIME_RE.match(line):
            query_time_range(con, line)
        else:
            query_class(con, line)
    con.close()
    print("bye.")


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    args = sys.argv[1:]

    if not args or args[0] in ("-h", "--help"):
        print(__doc__)
        return

    cmd = args[0]

    if cmd == "build":
        ann  = args[1] if len(args) > 1 else "annotations.json"
        db   = args[2] if len(args) > 2 else "frames.db"
        cmd_build(ann, db)

    elif cmd == "query":
        if len(args) < 2:
            print("Usage: python index.py query <term> [frames.db]")
            return
        term = args[1]
        db   = args[2] if len(args) > 2 else "frames.db"
        cmd_query(term, db)

    elif cmd == "summary":
        db = args[1] if len(args) > 1 else "frames.db"
        cmd_summary(db)

    elif cmd == "shell":
        db = args[1] if len(args) > 1 else "frames.db"
        cmd_shell(db)

    else:
        print(f"Unknown command: {cmd}")
        print(__doc__)


if __name__ == "__main__":
    main()
