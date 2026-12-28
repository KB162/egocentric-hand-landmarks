# Egocentric Hand Landmarks

Hand-landmark detection and annotation for **egocentric (first-person) video**. Two pipelines are included:

- **`annotate_hands.py`** — MediaPipe HandLandmarker: fast, CPU-friendly, 21 landmarks per hand, up to 2 hands. Runs in VIDEO mode so landmark identity stays stable between frames.
- **`annotate_hands_wilor.py`** — WiLoR (MANO 3D hand reconstruction): 21 3D joints in metres, 2D reprojected joints, camera-space translation and the full 778-vertex MANO mesh. Handles occlusion and overlapping hands better, at roughly 50-100x the compute cost.

Both scripts write a silent skeleton-overlay video and per-frame annotations:

```
<stem>_hands.mp4     silent annotated video (H.264, no audio track)
<stem>_hands.jsonl   meta line + one JSON line per frame
<stem>_hands.csv     optional flat table (--csv)
```

## Demo

Annotated MediaPipe output on egocentric onion-cutting footage (52 s, 856x480 input, two hands tracked with LEFT/RIGHT labels):

- [`annotated/share/onion_cutting_hands_720p.mp4`](annotated/share/onion_cutting_hands_720p.mp4) — 1280x720
- [`annotated/share/onion_cutting_hands_480p.mp4`](annotated/share/onion_cutting_hands_480p.mp4) — 854x480

## Install

Python 3.10+ and `ffmpeg` on `PATH` (used for H.264 encoding/muxing).

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The MediaPipe model (`models/hand_landmarker.task`, ~7 MB) is downloaded automatically on the first run if it is missing.

## Usage — MediaPipe (`annotate_hands.py`)

```bash
# whole folder (searched recursively for videos) -> annotated/
python annotate_hands.py /path/to/egocentric

# single clip, only seconds 76-128, also write a CSV
python annotate_hands.py "onion cutting .MOV" --start 76 --end 128 --out annotated --csv
```

Useful options:

| flag | what it does |
|---|---|
| `--out DIR` | output directory (default: `<input>/annotated`) |
| `--start S` / `--end S` | trim start/end time in seconds |
| `--csv` | also write `<stem>_hands.csv` |
| `--ids` | draw landmark indices 0-20 on the video |
| `--names` | draw fingertip names |
| `--swap-handedness` | swap LEFT/RIGHT labels for mirrored/selfie footage (off by default) |
| `--min-score`, `--det-conf`, `--presence-conf`, `--track-conf` | MediaPipe thresholds |
| `--detect-scale` | scale factor for the palm detector (higher helps small hands) |
| `--crf` | x264 quality (default 18, lower = better) |
| `--max-frames N` | stop after N frames (testing) |
| `--show` | preview window (`q` to stop) |

### Annotation format

The JSONL file starts with a `meta` line (video, width, height, fps, frames, handedness swap flag, landmark order) followed by one line per frame:

```json
{
  "type": "frame",
  "frame": 120,
  "t_ms": 4000,
  "hands": [
    {
      "handedness": "left",
      "handedness_raw": "Left",
      "score": 0.98,
      "bbox": [x1, y1, x2, y2],
      "landmarks": [[x_norm, y_norm, z_norm, x_px, y_px], "... 21 points"],
      "world_landmarks": [[x_m, y_m, z_m], "... 21 points"]
    }
  ]
}
```

The CSV has one row per hand per landmark: `frame, t_ms, hand, handedness_raw, score, landmark, x_norm, y_norm, z_norm, x_px, y_px`.

## Usage — WiLoR (`annotate_hands_wilor.py`)

WiLoR needs Python 3.10 and is much slower, so a GPU is recommended.

```bash
conda create -n wilor python=3.10 -y && conda activate wilor
pip install torch torchvision
pip install git+https://github.com/warmshao/WiLoR-mini
pip install opencv-python

# WiLoR runs its own hand detector + MANO regressor
python annotate_hands_wilor.py clip.MOV --out annotated_wilor --mesh

# hybrid: reuse MediaPipe boxes/handedness and only run WiLoR's MANO stage
python annotate_hands_wilor.py "onion cutting .MOV" --start 76 --end 128 \
    --bbox-jsonl "annotated/onion cutting _hands.jsonl"
```

The first run downloads `MANO_RIGHT.pkl` and `wilor_final.ckpt` (~2.6 GB). Outputs are `<stem>_wilor.mp4`, `<stem>_wilor.jsonl` and (with `--mesh`) `<stem>_wilor_mesh/` containing OBJ meshes. Other flags: `--device auto|cuda|mps|cpu`, `--dtype float16|float32`, `--stride`, `--ids`, `--crf`.

## Notes

- **Handedness:** raw MediaPipe labels were verified correct on non-mirrored egocentric footage (knife hand -> Right), so labels are not swapped by default. Pass `--swap-handedness` only for mirrored/selfie video.
- **No audio:** annotated videos are written without an audio track.
- **Rotation:** iPhone `.mov` rotation metadata is detected with `ffprobe` and applied before annotation.
- Raw footage (`data/`), virtual environments, model weights and the large full-length annotated outputs are not committed. The short clips in `annotated/share/` are kept as demos.

## Repository layout

```
annotate_hands.py        MediaPipe 21-point hand landmark pipeline
annotate_hands_wilor.py  WiLoR MANO 3D hand reconstruction pipeline
requirements.txt         mediapipe, opencv-python, numpy
annotated/share/         demo clips (480p / 720p)
```
