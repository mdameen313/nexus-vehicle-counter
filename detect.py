"""
NEXUS — Vehicle Detection & Counter
====================================
Detects and counts vehicles from a video file using YOLOv8.

Usage:
    python detect.py --source traffic.mp4
    python detect.py --source traffic.mp4 --save          # saves output video
    python detect.py --source traffic.mp4 --no-display    # headless (no window)
    python detect.py --source 0                           # webcam
"""

import argparse
import cv2
import numpy as np
from collections import defaultdict
from ultralytics import YOLO

# ─────────────────────────────────────────────
# Vehicle classes from COCO dataset
# These are the only classes we care about
# ─────────────────────────────────────────────
VEHICLE_CLASSES = {
    2:  {"name": "Car",        "color": (0, 200, 255)},
    3:  {"name": "Motorcycle", "color": (0, 255, 100)},
    5:  {"name": "Bus",        "color": (255, 130, 0)},
    7:  {"name": "Truck",      "color": (255, 50, 50)},
}
CLASS_IDS = list(VEHICLE_CLASSES.keys())


# ─────────────────────────────────────────────
# Simple centroid tracker
# Gives each vehicle a unique ID across frames
# ─────────────────────────────────────────────
class CentroidTracker:
    def __init__(self, max_disappeared=30, max_distance=80):
        self.next_id = 0
        self.objects = {}       # id → (cx, cy)
        self.disappeared = {}   # id → frame count missing
        self.max_disappeared = max_disappeared
        self.max_distance = max_distance
        self.counted_ids = set()  # IDs we've already counted

    def update(self, detections):
        """
        detections: list of (cx, cy, class_id)
        Returns: dict { object_id: (cx, cy, class_id) }
        """
        if not detections:
            for oid in list(self.disappeared):
                self.disappeared[oid] += 1
                if self.disappeared[oid] > self.max_disappeared:
                    del self.objects[oid]
                    del self.disappeared[oid]
            return {}

        input_pts = np.array([(d[0], d[1]) for d in detections])
        input_cls = [d[2] for d in detections]

        if not self.objects:
            for i, (cx, cy) in enumerate(input_pts):
                self._register(cx, cy, input_cls[i])
        else:
            obj_ids = list(self.objects)
            obj_pts = np.array(list(self.objects.values()))

            # Euclidean distance matrix
            D = np.linalg.norm(obj_pts[:, None] - input_pts[None, :], axis=2)
            rows = D.min(axis=1).argsort()
            cols = D.argmin(axis=1)[rows]

            used_rows, used_cols = set(), set()
            for r, c in zip(rows, cols):
                if r in used_rows or c in used_cols:
                    continue
                if D[r, c] > self.max_distance:
                    continue
                oid = obj_ids[r]
                self.objects[oid] = (int(input_pts[c][0]), int(input_pts[c][1]))
                self.disappeared[oid] = 0
                used_rows.add(r)
                used_cols.add(c)

            for r in set(range(len(obj_ids))) - used_rows:
                oid = obj_ids[r]
                self.disappeared[oid] += 1
                if self.disappeared[oid] > self.max_disappeared:
                    del self.objects[oid]
                    del self.disappeared[oid]

            for c in set(range(len(input_pts))) - used_cols:
                self._register(int(input_pts[c][0]), int(input_pts[c][1]), input_cls[c])

        # Build result with class info
        result = {}
        for i, (oid, pos) in enumerate(self.objects.items()):
            # Find closest detection to recover class_id
            min_dist = float("inf")
            best_cls = 2  # default: car
            for d in detections:
                dist = np.hypot(pos[0] - d[0], pos[1] - d[1])
                if dist < min_dist:
                    min_dist = dist
                    best_cls = d[2]
            result[oid] = (*pos, best_cls)
        return result

    def _register(self, cx, cy, cls_id):
        self.objects[self.next_id] = (cx, cy)
        self.disappeared[self.next_id] = 0
        self.next_id += 1


# ─────────────────────────────────────────────
# Main detection + counting function
# ─────────────────────────────────────────────
def run(source, model_size="n", confidence=0.4, save=False, display=True):
    print(f"\n[NEXUS] Loading YOLOv8{model_size}...")
    model = YOLO(f"yolov8{model_size}.pt")
    print(f"[NEXUS] Model loaded ✓")

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video source: {source}")

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps_src = cap.get(cv2.CAP_PROP_FPS) or 30
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"[NEXUS] Video: {w}x{h} @ {fps_src:.1f}fps  |  {total_frames} frames")

    # Optional video writer
    writer = None
    if save:
        out_path = str(source).rsplit(".", 1)[0] + "_detected.mp4"
        writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps_src, (w, h))
        print(f"[NEXUS] Saving output to: {out_path}")

    tracker = CentroidTracker(max_disappeared=25, max_distance=80)

    # Counters
    total_count = defaultdict(int)   # vehicle type → unique count
    frame_count = 0

    # Counting line — horizontal line at 60% of frame height
    LINE_Y = int(h * 0.6)
    # Track which IDs have crossed the line
    crossed_ids = set()
    prev_positions = {}  # id → previous cy

    print("[NEXUS] Processing... Press Q to quit.\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1

        # ── YOLO inference ──
        results = model(
            frame,
            conf=confidence,
            classes=CLASS_IDS,
            verbose=False,
        )[0]

        # ── Parse detections ──
        detections = []
        raw_boxes = []

        for box in results.boxes:
            cls_id = int(box.cls[0])
            conf_val = float(box.conf[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2
            detections.append((cx, cy, cls_id))
            raw_boxes.append((x1, y1, x2, y2, cls_id, conf_val))

        # ── Update tracker ──
        tracked = tracker.update(detections)

        # ── Count vehicles crossing the line ──
        for obj_id, (cx, cy, cls_id) in tracked.items():
            prev_cy = prev_positions.get(obj_id, cy)

            # Vehicle crossed the line (top → bottom OR bottom → top)
            if obj_id not in crossed_ids:
                if (prev_cy < LINE_Y <= cy) or (prev_cy > LINE_Y >= cy):
                    crossed_ids.add(obj_id)
                    vname = VEHICLE_CLASSES.get(cls_id, {}).get("name", "Car")
                    total_count[vname] += 1

            prev_positions[obj_id] = cy

        # ── Draw bounding boxes ──
        for (x1, y1, x2, y2, cls_id, conf_val) in raw_boxes:
            cfg = VEHICLE_CLASSES.get(cls_id, {"name": "Vehicle", "color": (200, 200, 200)})
            color = cfg["color"]
            label = f"{cfg['name']} {conf_val:.0%}"

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            # Label background
            (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
            cv2.rectangle(frame, (x1, y1 - lh - 8), (x1 + lw + 6, y1), color, -1)
            cv2.putText(frame, label, (x1 + 3, y1 - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1)

        # ── Draw tracker IDs ──
        for obj_id, (cx, cy, cls_id) in tracked.items():
            cv2.circle(frame, (cx, cy), 4, (255, 255, 255), -1)
            cv2.putText(frame, f"#{obj_id}", (cx + 6, cy - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

        # ── Draw counting line ──
        cv2.line(frame, (0, LINE_Y), (w, LINE_Y), (0, 255, 255), 2)
        cv2.putText(frame, "COUNT LINE", (10, LINE_Y - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

        # ── Draw HUD (top-left stats box) ──
        frame = draw_hud(frame, total_count, frame_count, total_frames)

        # Show / save
        if display:
            cv2.imshow("NEXUS — Vehicle Counter  (Q to quit)", frame)
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                print("[NEXUS] Quit.")
                break

        if writer:
            writer.write(frame)

        # Print progress every 100 frames
        if frame_count % 100 == 0:
            summary = ", ".join(f"{k}: {v}" for k, v in total_count.items())
            print(f"  Frame {frame_count}/{total_frames} | Counts → {summary or 'none yet'}")

    # ── Final summary ──
    print("\n" + "=" * 45)
    print("  NEXUS — FINAL VEHICLE COUNT SUMMARY")
    print("=" * 45)
    grand_total = 0
    for vtype, count in total_count.items():
        print(f"  {vtype:<15}: {count}")
        grand_total += count
    print(f"  {'TOTAL':<15}: {grand_total}")
    print("=" * 45)

    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()

    return dict(total_count)


def draw_hud(frame, counts, frame_no, total_frames):
    lines = [
        ("NEXUS VEHICLE COUNTER", (0, 220, 255)),
        (f"Frame: {frame_no}/{total_frames}", (150, 200, 255)),
        ("─" * 22, (50, 80, 100)),
    ]
    for vtype, count in counts.items():
        color = VEHICLE_CLASSES.get(
            next((k for k, v in VEHICLE_CLASSES.items() if v["name"] == vtype), 2),
            {"color": (200, 200, 200)}
        )["color"]
        lines.append((f"{vtype:<14}: {count}", color))

    grand = sum(counts.values())
    lines.append(("─" * 22, (50, 80, 100)))
    lines.append((f"{'TOTAL':<14}: {grand}", (255, 255, 255)))

    padding = 10
    line_h = 22
    box_h = padding * 2 + len(lines) * line_h
    box_w = 220

    overlay = frame.copy()
    cv2.rectangle(overlay, (8, 8), (8 + box_w, 8 + box_h), (10, 10, 15), -1)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

    for i, (text, color) in enumerate(lines):
        y = 8 + padding + (i + 1) * line_h
        cv2.putText(frame, text, (16, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 1)
    return frame


# ─────────────────────────────────────────────
# CLI entry point
# ─────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="NEXUS Vehicle Counter")
    parser.add_argument("--source", default="0",
                        help="Video file path, webcam index (0), or RTSP URL")
    parser.add_argument("--model", default="n",
                        choices=["n", "s", "m", "l"],
                        help="YOLOv8 model size: n=fastest, l=most accurate")
    parser.add_argument("--conf", type=float, default=0.4,
                        help="Detection confidence threshold (0.0–1.0)")
    parser.add_argument("--save", action="store_true",
                        help="Save annotated output video")
    parser.add_argument("--no-display", action="store_true",
                        help="Run headless (no window, useful on servers)")
    args = parser.parse_args()

    # Convert source to int if it's a webcam index
    source = args.source
    try:
        source = int(source)
    except ValueError:
        pass

    run(
        source=source,
        model_size=args.model,
        confidence=args.conf,
        save=args.save,
        display=not args.no_display,
    )
