#!/usr/bin/env python3
"""Hand-landmark annotation for egocentric video (MediaPipe HandLandmarker).

What it does
------------
video -> MediaPipe hand landmarks (21 points/hand, VIDEO mode, up to 2 hands)
      -> skeleton overlay video (H.264, NO audio track)
      -> frame-by-frame landmark annotations (JSONL + optional CSV)

Why VIDEO mode: it tracks hands between frames, so landmark identity stays
stable and jitter is lower than per-frame IMAGE mode.

Handedness: raw MediaPipe labels were verified correct on non-mirrored
egocentric footage (knife hand -> Right), so labels are NOT swapped by default.
Pass --swap-handedness only for mirrored/selfie video.

Usage
-----
    python annotate_hands.py egocentric
    python annotate_hands.py egocentric/onion_cutting.mov
    python annotate_hands.py "onion cutting .MOV" --start 76 --end 128 --out egocentric/annotated --csv

Outputs (per input video, in --out):
    <stem>_hands.mp4     silent annotated video
    <stem>_hands.jsonl   one JSON line per frame (meta line first)
    <stem>_hands.csv     optional flat table (--csv)
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np

import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
VIDEO_EXT = {".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm"}

# 21-point hand topology (wrist 0, thumb 1-4, index 5-8, middle 9-12,
# ring 13-16, pinky 17-20).
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]
FINGERTIPS = {4, 8, 12, 16, 20}
FINGER_NAMES = {4: "thumb", 8: "index", 12: "middle", 16: "ring", 20: "pinky"}
COLORS = {"left": (110, 220, 90), "right": (60, 170, 255), "unknown": (200, 200, 200)}
OUTLINE = (25, 25, 25)


# --------------------------------------------------------------------------- #
# model / ffmpeg helpers
# --------------------------------------------------------------------------- #
def ensure_model(path: Path) -> Path:
    if path.is_file() and path.stat().st_size > 1_000_000:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[model] downloading hand_landmarker.task -> {path}")
    tmp = path.with_suffix(path.suffix + ".part")
    urllib.request.urlretrieve(MODEL_URL, tmp)
    tmp.replace(path)
    return path


def probe_rotation(path: Path) -> int:
    """Display rotation stored in the container (iPhone .mov etc.)."""
    exe = shutil.which("ffprobe")
    if not exe:
        return 0
    try:
        out = subprocess.run(
            [exe, "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream_tags=rotate:stream_side_data=rotation",
             "-of", "json", str(path)],
            capture_output=True, text=True, timeout=30,
        ).stdout
        info = json.loads(out or "{}")
        stream = (info.get("streams") or [{}])[0]
        rot = (stream.get("tags") or {}).get("rotate")
        if rot is None:
            for sd in stream.get("side_data_list") or []:
                if "rotation" in sd:
                    rot = sd["rotation"]
                    break
        return int(round(float(rot))) % 360 if rot is not None else 0
    except Exception:
        return 0


def apply_rotation(frame: np.ndarray, rot: int) -> np.ndarray:
    if rot == 90:
        return cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
    if rot == 180:
        return cv2.rotate(frame, cv2.ROTATE_180)
    if rot == 270:
        return cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return frame


class FFmpegWriter:
    """Raw BGR frames -> H.264 mp4 with no audio stream (-an)."""

    def __init__(self, path: Path, width: int, height: int, fps: float, crf: int):
        cmd = [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "bgr24",
            "-s", f"{width}x{height}", "-r", f"{fps:.6f}", "-i", "-",
            "-an",                                   # <-- mute: no audio track
            "-c:v", "libx264", "-preset", "medium", "-crf", str(crf),
            "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
            str(path),
        ]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        self.path = path

    def write(self, frame: np.ndarray) -> None:
        self.proc.stdin.write(np.ascontiguousarray(frame).tobytes())

    def close(self) -> None:
        if self.proc is None:
            return
        self.proc.stdin.close()
        code = self.proc.wait()
        self.proc = None
        if code != 0:
            raise RuntimeError(f"ffmpeg exited with code {code}: {self.path}")


class CVWriter:
    """Fallback writer (still silent; mp4 has no audio stream)."""

    def __init__(self, path: Path, width: int, height: int, fps: float, crf: int):
        self.writer = None
        for tag in ("avc1", "mp4v"):
            w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*tag), fps, (width, height))
            if w.isOpened():
                self.writer = w
                break
            w.release()
        if self.writer is None:
            raise RuntimeError("OpenCV could not open a video writer (try ffmpeg)")
        self.path = path

    def write(self, frame: np.ndarray) -> None:
        self.writer.write(frame)

    def close(self) -> None:
        if self.writer is not None:
            self.writer.release()
            self.writer = None


def open_writer(kind: str, path: Path, w: int, h: int, fps: float, crf: int):
    if kind == "cv2" or (kind == "auto" and not shutil.which("ffmpeg")):
        return CVWriter(path, w, h, fps, crf)
    return FFmpegWriter(path, w, h, fps, crf)


# --------------------------------------------------------------------------- #
# drawing
# --------------------------------------------------------------------------- #
def draw_hand(img, landmarks, label, score, show_ids=False, show_names=False):
    h, w = img.shape[:2]
    unit = min(h, w)
    pts = [(int(round(p[3])), int(round(p[4]))) for p in landmarks]
    thick = max(2, int(round(unit / 380)))
    radius = max(3, int(round(unit / 300)))
    color = COLORS.get(label, COLORS["unknown"])

    for a, b in HAND_CONNECTIONS:
        cv2.line(img, pts[a], pts[b], OUTLINE, thick + 2, cv2.LINE_AA)
        cv2.line(img, pts[a], pts[b], color, thick, cv2.LINE_AA)

    for i, (x, y) in enumerate(pts):
        r = radius + (2 if i in FINGERTIPS else 0)
        cv2.circle(img, (x, y), r + 2, OUTLINE, -1, cv2.LINE_AA)
        cv2.circle(img, (x, y), r, color, -1, cv2.LINE_AA)
        if show_ids:
            cv2.putText(img, str(i), (x + r + 2, y - r - 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
        if show_names and i in FINGER_NAMES:
            cv2.putText(img, FINGER_NAMES[i], (x + r + 3, y + 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)

    text = f"{label.upper()} {score:.2f}"
    fs = max(0.5, unit / 1500)
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)
    x0 = min(max(4, pts[0][0] - 8), max(4, w - tw - 10))
    y0 = min(max(th + 8, pts[0][1] - 16), h - 6)
    cv2.rectangle(img, (x0 - 5, y0 - th - 5), (x0 + tw + 5, y0 + base), OUTLINE, -1)
    cv2.putText(img, text, (x0, y0), cv2.FONT_HERSHEY_SIMPLEX, fs, color, 1, cv2.LINE_AA)


def draw_hud(img, idx, total, n_hands, fps, proc_fps):
    h, w = img.shape[:2]
    fs = max(0.5, min(h, w) / 1500)
    text = f"frame {idx + 1}/{total or '?'}   hands {n_hands}   {fps:.1f} fps   proc {proc_fps:.0f} fps"
    cv2.putText(img, text, (12, int(28 * fs / 0.6 + 8)),
                cv2.FONT_HERSHEY_SIMPLEX, fs, OUTLINE, 3, cv2.LINE_AA)
    cv2.putText(img, text, (12, int(28 * fs / 0.6 + 8)),
                cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), 1, cv2.LINE_AA)


# --------------------------------------------------------------------------- #
# per-video processing
# --------------------------------------------------------------------------- #
def make_landmarker(model_path: Path, args) -> vision.HandLandmarker:
    options = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=args.det_conf,
        min_hand_presence_confidence=args.presence_conf,
        min_tracking_confidence=args.track_conf,
    )
    return vision.HandLandmarker.create_from_options(options)


def process_video(path: Path, out_dir: Path, model_path: Path, args) -> dict:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        print(f"[skip] cannot open {path}", file=sys.stderr)
        return {}

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or not math.isfinite(fps) or fps <= 0:
        fps = 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    rotation = probe_rotation(path)
    if rotation:
        print(f"[info] {path.name}: applying display rotation {rotation} deg")

    start_frame = max(0, int(round(args.start * fps)))
    end_frame = int(round(args.end * fps)) if args.end is not None else None
    if start_frame:
        for _ in range(start_frame):
            if not cap.grab():
                break
    ok, frame = cap.read()
    if not ok:
        print(f"[skip] no decodable frames in {path}", file=sys.stderr)
        cap.release()
        return {}
    frame = apply_rotation(frame, rotation)
    h, w = frame.shape[:2]

    out_dir.mkdir(parents=True, exist_ok=True)
    video_out = out_dir / f"{path.stem}_hands.mp4"
    jsonl_out = out_dir / f"{path.stem}_hands.jsonl"
    csv_out = out_dir / f"{path.stem}_hands.csv" if args.csv else None

    writer = open_writer(args.writer, video_out, w, h, fps, args.crf)
    jf = jsonl_out.open("w", encoding="utf-8")
    jf.write(json.dumps({
        "type": "meta",
        "video": str(path.resolve()),
        "width": w, "height": h, "fps": round(fps, 6),
        "frames": total, "frame_offset": start_frame,
        "rotation_applied": rotation,
        "handedness_swapped": bool(args.swap_handedness),
        "model": "mediapipe hand_landmarker float16/1",
        "landmark_order": ["x_norm", "y_norm", "z_norm", "x_px", "y_px"],
        "landmarks_per_hand": 21,
        "world_landmark_order": ["x_m", "y_m", "z_m"],
    }) + "\n")
    csv_f = csv_out.open("w", newline="", encoding="utf-8") if csv_out else None
    csv_w = None
    if csv_f:
        csv_w = csv.writer(csv_f)
        csv_w.writerow(["frame", "t_ms", "hand", "handedness_raw", "score",
                        "landmark", "x_norm", "y_norm", "z_norm", "x_px", "y_px"])

    landmarker = make_landmarker(model_path, args)
    show = args.show
    t_start = time.time()
    idx = 0
    frames_with_hands = 0
    hand_instances = 0
    last_ts = -1
    try:
        while ok:
            gf = start_frame + idx
            if args.max_frames and idx >= args.max_frames:
                break
            if end_frame is not None and gf >= end_frame:
                break

            if args.detect_scale != 1.0:
                infer = cv2.resize(frame, None, fx=args.detect_scale, fy=args.detect_scale,
                                   interpolation=cv2.INTER_CUBIC)
            else:
                infer = frame
            rgb = cv2.cvtColor(infer, cv2.COLOR_BGR2RGB)
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

            ts_infer = int(round(idx * 1000.0 / fps))
            if ts_infer <= last_ts:
                ts_infer = last_ts + 1
            last_ts = ts_infer
            result = landmarker.detect_for_video(mp_img, ts_infer)
            t_ms = int(round(gf * 1000.0 / fps))

            hands = []
            for i, lms in enumerate(result.hand_landmarks):
                raw = "unknown"
                score = 0.0
                if i < len(result.handedness) and result.handedness[i]:
                    cat = result.handedness[i][0]
                    raw = cat.category_name or "unknown"
                    score = float(cat.score)
                if score < args.min_score:
                    continue
                label = raw.lower()
                if args.swap_handedness:
                    label = {"left": "right", "right": "left"}.get(label, label)

                landmarks = [
                    [round(float(lm.x), 6), round(float(lm.y), 6), round(float(lm.z), 6),
                     round(float(lm.x) * w, 2), round(float(lm.y) * h, 2)]
                    for lm in lms
                ]
                world = []
                if i < len(result.hand_world_landmarks):
                    world = [[round(float(p.x), 6), round(float(p.y), 6), round(float(p.z), 6)]
                             for p in result.hand_world_landmarks[i]]

                xs = [p[3] for p in landmarks]
                ys = [p[4] for p in landmarks]
                bbox = [round(min(xs), 2), round(min(ys), 2), round(max(xs), 2), round(max(ys), 2)]
                hands.append({
                    "handedness": label, "handedness_raw": raw,
                    "score": round(score, 4), "bbox": bbox,
                    "landmarks": landmarks, "world_landmarks": world,
                })

            jf.write(json.dumps({"type": "frame", "frame": gf, "t_ms": t_ms, "hands": hands}) + "\n")
            if csv_w:
                for hand in hands:
                    for k, (xn, yn, zn, xp, yp) in enumerate(hand["landmarks"]):
                        csv_w.writerow([gf, t_ms, hand["handedness"], hand["handedness_raw"],
                                        hand["score"], k, xn, yn, zn, xp, yp])

            annotated = frame.copy()
            for hand in hands:
                draw_hand(annotated, hand["landmarks"], hand["handedness"], hand["score"],
                          show_ids=args.ids, show_names=args.names)
            elapsed = max(1e-6, time.time() - t_start)
            hud_total = (end_frame - start_frame) if end_frame else (total - start_frame if total else 0)
            draw_hud(annotated, idx, hud_total, len(hands), fps, (idx + 1) / elapsed)
            writer.write(annotated)

            if hands:
                frames_with_hands += 1
                hand_instances += len(hands)
            idx += 1

            if show:
                try:
                    cv2.imshow("hand landmarks (q to stop)", annotated)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
                except cv2.error:
                    show = False

            if args.log_every and idx % args.log_every == 0:
                print(f"[{path.name}] {idx} frames  "
                      f"({(idx) / max(1e-6, time.time() - t_start):.0f} fps)")

            ok, frame = cap.read()
            if ok:
                frame = apply_rotation(frame, rotation)
    finally:
        cap.release()
        landmarker.close()
        writer.close()
        jf.close()
        if csv_f:
            csv_f.close()
        if show:
            cv2.destroyAllWindows()

    elapsed = max(1e-6, time.time() - t_start)
    stats = {
        "video": str(path), "frames": idx, "fps": fps,
        "frames_with_hands": frames_with_hands,
        "hand_instances": hand_instances,
        "hand_rate": frames_with_hands / idx if idx else 0.0,
        "seconds": elapsed,
        "out_video": str(video_out), "out_jsonl": str(jsonl_out),
        "out_csv": str(csv_out) if csv_out else None,
    }
    print(f"[done] {path.name}: {idx} frames, hands in {frames_with_hands} "
          f"({stats['hand_rate'] * 100:.1f}%), {idx / elapsed:.0f} fps processing")
    print(f"       video : {video_out}")
    print(f"       labels: {jsonl_out}")
    if csv_out:
        print(f"       csv   : {csv_out}")
    return stats


def main() -> int:
    ap = argparse.ArgumentParser(description="Annotate hand landmarks on egocentric video")
    ap.add_argument("input", nargs="?", default="egocentric",
                    help="video file or folder (searched recursively). Default: egocentric")
    ap.add_argument("--out", default=None,
                    help="output folder (default: <input>/annotated)")
    ap.add_argument("--model", default=None,
                    help="path to hand_landmarker.task (downloaded if missing)")
    ap.add_argument("--detect-scale", type=float, default=1.0,
                    help="optional frame upscale before inference (e.g. 1.5 for very small hands)")
    ap.add_argument("--min-score", type=float, default=0.3,
                    help="drop hands with handedness score below this (default 0.3)")
    ap.add_argument("--det-conf", type=float, default=0.5)
    ap.add_argument("--presence-conf", type=float, default=0.5)
    ap.add_argument("--track-conf", type=float, default=0.5)
    ap.add_argument("--swap-handedness", action=argparse.BooleanOptionalAction, default=False,
                    help="swap L/R labels; ON only for mirrored/selfie video (default: off, "
                         "correct for non-mirrored egocentric cameras)")
    ap.add_argument("--start", type=float, default=0.0, help="start time in seconds (trim)")
    ap.add_argument("--end", type=float, default=None, help="end time in seconds (trim)")
    ap.add_argument("--ids", action="store_true", help="draw landmark indices 0-20")
    ap.add_argument("--names", action="store_true", help="draw fingertip names")
    ap.add_argument("--csv", action="store_true", help="also write a flat CSV")
    ap.add_argument("--show", action="store_true", help="preview window (q to stop)")
    ap.add_argument("--max-frames", type=int, default=0, help="stop after N frames (testing)")
    ap.add_argument("--crf", type=int, default=18, help="x264 quality, lower = better (default 18)")
    ap.add_argument("--writer", choices=["auto", "ffmpeg", "cv2"], default="auto")
    ap.add_argument("--log-every", type=int, default=100)
    args = ap.parse_args()

    src = Path(args.input).expanduser()
    if not src.exists():
        print(f"error: input not found: {src}", file=sys.stderr)
        return 2

    videos = ([src] if src.is_file()
              else sorted(p for p in src.rglob("*")
                          if p.is_file() and p.suffix.lower() in VIDEO_EXT))
    if not videos:
        print(f"error: no videos found under {src}", file=sys.stderr)
        return 2

    out_dir = Path(args.out).expanduser() if args.out else \
        (src if src.is_dir() else src.parent) / "annotated"
    model_path = Path(args.model).expanduser() if args.model else \
        Path(__file__).resolve().parent / "models" / "hand_landmarker.task"
    model_path = ensure_model(model_path)

    print(f"[info] {len(videos)} video(s), output -> {out_dir}")
    all_stats = []
    for video in videos:
        all_stats.append(process_video(video, out_dir, model_path, args))

    ok = [s for s in all_stats if s]
    if len(ok) > 1:
        frames = sum(s["frames"] for s in ok)
        hits = sum(s["frames_with_hands"] for s in ok)
        print(f"[total] {len(ok)} videos, {frames} frames, "
              f"hands in {hits} frames ({100 * hits / max(1, frames):.1f}%)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())