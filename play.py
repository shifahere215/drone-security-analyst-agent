"""
play.py — Replay video with bounding boxes from annotations.json
Usage: python play.py sample.mp4 annotations.json
"""

import json
import sys
import cv2

COLORS = [
    (255, 0,   0),   (0, 255,   0),  (0,   0, 255),
    (255, 255,  0),  (0, 255, 255),  (255, 0, 255),
    (128, 0, 128),   (255, 128,  0),
]

def color_for(track_id: int):
    return COLORS[track_id % len(COLORS)]

def build_frame_index(ann: dict, fps: float):
    """Map frame_number -> list of active tracks at that frame."""
    index = {}
    for track in ann["tracks"]:
        start_f = int(track["first_seen_s"] * fps)
        end_f   = int(track["last_seen_s"]  * fps)
        for f in range(start_f, end_f + 1):
            index.setdefault(f, []).append(track)
    return index

def main():
    video_path = sys.argv[1] if len(sys.argv) > 1 else "sample.mp4"
    ann_path   = sys.argv[2] if len(sys.argv) > 2 else "annotations.json"

    with open(ann_path) as f:
        ann = json.load(f)

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    frame_index = build_frame_index(ann, fps)

    frame_num = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        for track in frame_index.get(frame_num, []):
            tid   = track["track_id"]
            cls   = track["class"]
            color = color_for(tid)

            # Use the first stored bbox as a static indicator (good enough for POC)
            if track["bboxes"]:
                x1, y1, x2, y2 = [int(v) for v in track["bboxes"][0]]
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(
                    frame,
                    f"{cls} #{tid}",
                    (x1, max(y1 - 8, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, color, 2,
                )

        # Timestamp overlay
        ts = frame_num / fps
        m, s = divmod(int(ts), 60)
        cv2.putText(
            frame, f"{m:02d}:{s:02d}",
            (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2,
        )

        cv2.imshow("Drone Security Agent — ESC to quit", frame)
        if cv2.waitKey(int(1000 / fps)) & 0xFF == 27:
            break

        frame_num += 1

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
