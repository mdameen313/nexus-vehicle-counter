# NEXUS — Vehicle Detection & Counter

Detects and counts vehicles (Cars, Motorcycles, Buses, Trucks) from a video input using YOLOv8.

## Files
```
nexus-vehicle-counter/
├── detect.py          ← Main script (run this)
├── requirements.txt
├── .gitignore
└── README.md
```

## Setup
```bash
pip install -r requirements.txt
```
That's it. YOLOv8 weights download automatically on first run (~6MB for nano model).

---

## Run

```bash
# From a video file
python detect.py --source traffic.mp4

# From webcam
python detect.py --source 0

# Save the annotated output video
python detect.py --source traffic.mp4 --save

# Headless (no window — for running on a server/Raspberry Pi)
python detect.py --source traffic.mp4 --no-display

# Use a more accurate (but slower) model
python detect.py --source traffic.mp4 --model s
```

## Model Size Options
| Flag | Model | Speed | Accuracy |
|------|-------|-------|----------|
| `--model n` | YOLOv8 Nano | ~30 FPS (CPU) | Good |
| `--model s` | YOLOv8 Small | ~20 FPS (CPU) | Better |
| `--model m` | YOLOv8 Medium | ~10 FPS (CPU) | Best for demo |

## Output
- Bounding boxes around each vehicle with type label + confidence
- Unique ID per vehicle (`#0`, `#1`, ...)
- Yellow **counting line** at 60% of frame height — counts each vehicle that crosses it
- Live count HUD (top-left corner)
- Final summary printed to terminal when video ends

---

## What the output looks like
```
=========================================
  NEXUS — FINAL VEHICLE COUNT SUMMARY
=========================================
  Car            : 47
  Motorcycle     : 83
  Bus            : 6
  Truck          : 12
  TOTAL          : 148
=========================================
```
