"""
detect.py — Run YOLO11 + ByteTrack on a video, write annotations.json
Usage: python detect.py sample.mp4
"""

import json
import sys
import cv2
from ultralytics import YOLO

def main():
    video_path = sys.argv[1] if len(sys.argv) > 1 else "sample.mp4"
    out_path    = sys.argv[2] if len(sys.argv) > 2 else "annotations.json"

    model = YOLO("yolo11n.pt")   # downloads ~6 MB on first run

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    total_frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    duration_s = total_frames / fps
    cap.release()

    print(f"Processing {video_path}  |  {fps:.1f} fps  |  {duration_s:.1f}s")

    # track_history[track_id] = {"class", "first_seen_s", "last_seen_s", "bboxes"}
    track_history = {}

    results = model.track(
        source=video_path,
        vid_stride=3,       # sample every 3rd frame
        stream=True,        # memory-efficient generator
        persist=True,       # keep track IDs stable across frames
        show=True,          # open live video window with bounding boxes
        verbose=False,
        # device="mps",    # uncomment on Apple Silicon
        # device="cuda",   # uncomment on NVIDIA GPU
    )

    
    frame_counter = 0  # add this BEFORE the loop

    for result in results:
        if result.boxes is None or result.boxes.id is None:
            frame_counter += 1
            continue

        # This is the fix — use your own counter, not result's attribute
        ts_s = round((frame_counter * 3) / fps, 2)   # *3 because vid_stride=3

        # Live progress display (every 10 frames)
        if frame_counter % 10 == 0:
            m, s = divmod(int(ts_s), 60)
            n_tracks = len(track_history)
            print(f"  [{m:02d}:{s:02d}]  frame {frame_counter:>4}  |  {len(result.boxes.id)} objects this frame  |  {n_tracks} unique tracks so far", flush=True)

        for box, track_id, cls_id, conf in zip(
            result.boxes.xyxy.tolist(),
            result.boxes.id.tolist(),
            result.boxes.cls.tolist(),
            result.boxes.conf.tolist(),
        ):
            tid  = int(track_id)
            cls  = model.names[int(cls_id)]
            bbox = [round(v, 1) for v in box]

            if tid not in track_history:
                track_history[tid] = {
                    "track_id":     tid,
                    "class":        cls,
                    "confidence":   round(float(conf), 3),
                    "first_seen_s": ts_s,
                    "last_seen_s":  ts_s,
                    "bboxes":       [bbox],
                }
            else:
                entry = track_history[tid]
                entry["last_seen_s"] = ts_s
                entry["bboxes"].append(bbox)

        frame_counter += 1   # increment at the end of each result

    tracks = list(track_history.values())
    output = {
        "video":      video_path,
        "duration_s": round(duration_s, 2),
        "fps":        round(fps, 2),
        "tracks":     tracks,
    }

    with open(out_path, "w") as f:
        json.dump(output, f, indent=2)

    print(f"Done. {len(tracks)} tracks written to {out_path}")

if __name__ == "__main__":
    main()
