#!/usr/bin/env python3
"""WiLoR (MANO 3D hand reconstruction) annotation for egocentric video.

UNLIKE annotate_hands.py (MediaPipe, 21 keypoints, CPU-fast), this script uses
WiLoR (CVPR 2025) via the `WiLoR-mini` pip package: a YOLO hand detector +
ViT-H MANO regressor. It gives 21 3D joints in metres, 2D reprojected joints,
camera-space translation and the full 778-vertex MANO mesh (export optional).
It handles occlusion / overlapping hands better, at ~50-100x the compute cost.

Install (Python 3.10, as required by WiLoR-mini; GPU box recommended):
    conda create -n wilor python=3.10 -y && conda activate wilor
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
    pip install git+https://github.com/warmshao/WiLoR-mini
    pip install opencv-python
    # first run auto-downloads MANO_RIGHT.pkl + wilor_final.ckpt (~2.6 GB) from HF

Hybrid mode (best speed/consistency): run annotate_hands.py first, then
    python annotate_hands_wilor.py "onion cutting .MOV" --start 76 --end 128 \
        --bbox-jsonl "egocentric/annotated/onion cutting _hands.jsonl"
uses MediaPipe's per-frame bboxes/handedness and only runs WiLoR's MANO stage
(YOLO detector skipped). Without --bbox-jsonl WiLoR runs its own detector.

Outputs (per video, in --out):
    <stem>_wilor.mp4     silent annotated video (skeleton + L/R + depth)
    <stem>_wilor.jsonl   meta line + one line per processed frame
    <stem>_wilor_mesh/   optional OBJ meshes (--mesh)
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

VIDEO_EXT = {".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm"}
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]
FINGERTIPS = {4, 8, 12, 16, 20}
COLORS = {"left": (110, 220, 90), "right": (60, 170, 255), "unknown": (200, 200, 200)}
OUTLINE = (25, 25, 25)


# --------------------------------------------------------------------------- #
# video io helpers
# --------------------------------------------------------------------------- #
def probe_rotation(path: Path) -> int:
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
        stream = (json.loads(out or "{}").get("streams") or [{}])[0]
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
    return {90: lambda f: cv2.rotate(f, cv2.ROTATE_90_CLOCKWISE),
            180: lambda f: cv2.rotate(f, cv2.ROTATE_180),
            270: lambda f: cv2.rotate(f, cv2.ROTATE_90_COUNTERCLOCKWISE)} \
        .get(rot, lambda f: f)(frame)


class FFmpegWriter:
    """Raw BGR frames -> H.264 mp4 with no audio stream (-an)."""

    def __init__(self, path: Path, width: int, height: int, fps: float, crf: int):
        cmd = [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "bgr24",
            "-s", f"{width}x{height}", "-r", f"{fps:.6f}", "-i", "-",
            "-an",
            "-c:v", "libx264", "-preset", "medium", "-crf", str(crf),
            "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
            str(path),
        ]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    def write(self, frame: np.ndarray) -> None:
        self.proc.stdin.write(np.ascontiguousarray(frame).tobytes())

    def close(self) -> None:
        self.proc.stdin.close()
        if self.proc.wait() != 0:
            raise RuntimeError("ffmpeg failed (try --writer cv2)")


class CVWriter:
    def __init__(self, path: Path, width: int, height: int, fps: float, crf: int):
        self.writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"avc1"),
                                      fps, (width, height))
        if not self.writer.isOpened():
            self.writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"),
                                          fps, (width, height))
        if not self.writer.isOpened():
            raise RuntimeError("OpenCV could not open a video writer")

    def write(self, frame: np.ndarray) -> None:
        self.writer.write(frame)

    def close(self) -> None:
        self.writer.release()


# --------------------------------------------------------------------------- #
# drawing
# --------------------------------------------------------------------------- #
def draw_hand(img, kps, label, cam_z, show_ids=False):
    h, w = img.shape[:2]
    unit = min(h, w)
    pts = [(int(round(x)), int(round(y))) for x, y in kps]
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
    text = f"{label.upper()}  z={cam_z:.2f}m"
    fs = max(0.5, unit / 1500)
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)
    x0 = min(max(4, pts[0][0] - 8), max(4, w - tw - 10))
    y0 = min(max(th + 8, pts[0][1] - 16), h - 6)
    cv2.rectangle(img, (x0 - 5, y0 - th - 5), (x0 + tw + 5, y0 + base), OUTLINE, -1)
    cv2.putText(img, text, (x0, y0), cv2.FONT_HERSHEY_SIMPLEX, fs, color, 1, cv2.LINE_AA)


def draw_hud(img, idx, total, n_hands, fps, proc_fps):
    h, w = img.shape[:2]
    fs = max(0.5, min(h, w) / 1500)
    text = (f"frame {idx + 1}/{total or '?'}   hands {n_hands}   "
            f"{fps:.1f} fps   proc {proc_fps:.1f} fps")
    cv2.putText(img, text, (12, int(28 * fs / 0.6 + 8)),
                cv2.FONT_HERSHEY_SIMPLEX, fs, OUTLINE, 3, cv2.LINE_AA)
    cv2.putText(img, text, (12, int(28 * fs / 0.6 + 8)),
                cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), 1, cv2.LINE_AA)


def save_obj(path: Path, verts: np.ndarray, faces: np.ndarray) -> None:
    with path.open("w") as f:
        for v in verts:
            f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
        for tri in faces:
            f.write(f"f {int(tri[0]) + 1} {int(tri[1]) + 1} {int(tri[2]) + 1}\n")


# --------------------------------------------------------------------------- #
# WiLoR
# --------------------------------------------------------------------------- #
def load_pipeline(args):
    import torch
    from wilor_mini.pipelines.wilor_hand_pose3d_estimation_pipeline import (
        WiLorHandPose3dEstimationPipeline,
    )
    if args.device == "auto":
        dev = ("cuda" if torch.cuda.is_available()
               else "mps" if torch.backends.mps.is_available() else "cpu")
    else:
        dev = args.device
    dtype = torch.float16 if args.dtype == "float16" else torch.float32
    if dev == "cpu":
        dtype = torch.float32          # fp16 matmul is slow/unsupported on CPU
    print(f"[wilor] device={dev} dtype={dtype} (loading model; first run downloads ~2.6 GB)")
    pipe = WiLorHandPose3dEstimationPipeline(device=torch.device(dev), dtype=dtype, verbose=False)
    return pipe


def load_bbox_jsonl(path: Path) -> dict[int, list[dict]]:
    """MediaPipe JSONL -> {global_frame: [ {bbox, handedness}, ... ]}."""
    frames: dict[int, list[dict]] = {}
    with path.open() as f:
        for line in f:
            rec = json.loads(line)
            if rec.get("type") == "frame" and rec.get("hands"):
                frames[int(rec["frame"])] = [
                    {"bbox": h["bbox"], "handedness": h["handedness"]} for h in rec["hands"]
                ]
    return frames


def parse_wilor_outputs(outputs, swap: bool) -> list[dict]:
    hands = []
    for out in outputs:
        is_right = int(round(float(np.asarray(out["is_right"]).reshape(-1)[0])))
        label = "right" if is_right else "left"
        if swap:
            label = "left" if label == "right" else "right"
        preds = out["wilor_preds"]
        kp2 = np.asarray(preds["pred_keypoints_2d"])[0]          # [21,2] pixels
        kp3 = np.asarray(preds["pred_keypoints_3d"])[0]          # [21,3] metres (root frame)
        cam_t = np.asarray(preds["pred_cam_t_full"])[0]          # [3] metres, camera space
        verts = np.asarray(preds["pred_vertices"])[0]            # [778,3] metres
        hands.append({
            "handedness": label,
            "is_right": is_right,
            "bbox": [round(float(v), 2) for v in out["hand_bbox"][:4]],
            "scaled_focal_length": round(float(preds["scaled_focal_length"]), 3),
            "cam_t": [round(float(v), 4) for v in cam_t],
            "keypoints_2d": [[round(float(x), 2), round(float(y), 2)] for x, y in kp2],
            "keypoints_3d": [[round(float(v), 5) for v in p] for p in kp3],
            "_verts": verts,
        })
    return hands


def process_video(path: Path, out_dir: Path, pipe, args, mp_frames: dict) -> None:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        print(f"[skip] cannot open {path}", file=sys.stderr)
        return
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or not math.isfinite(fps) or fps <= 0:
        fps = 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    rotation = probe_rotation(path)
    start_frame = max(0, int(round(args.start * fps)))
    end_frame = int(round(args.end * fps)) if args.end is not None else None
    if start_frame:
        for _ in range(start_frame):
            if not cap.grab():
                break
    ok, frame = cap.read()
    if not ok:
        print(f"[skip] no frames in {path}", file=sys.stderr)
        cap.release()
        return
    frame = apply_rotation(frame, rotation)
    h, w = frame.shape[:2]

    out_dir.mkdir(parents=True, exist_ok=True)
    video_out = out_dir / f"{path.stem}_wilor.mp4"
    jsonl_out = out_dir / f"{path.stem}_wilor.jsonl"
    mesh_dir = out_dir / f"{path.stem}_wilor_mesh" if args.mesh else None
    if mesh_dir:
        mesh_dir.mkdir(parents=True, exist_ok=True)

    stride = max(1, args.stride)
    if args.writer == "cv2" or not shutil.which("ffmpeg"):
        writer = CVWriter(video_out, w, h, fps / stride, args.crf)
    else:
        writer = FFmpegWriter(video_out, w, h, fps / stride, args.crf)
    jf = jsonl_out.open("w", encoding="utf-8")
    jf.write(json.dumps({
        "type": "meta",
        "video": str(path.resolve()),
        "width": w, "height": h, "fps": round(fps, 6), "frames": total,
        "frame_offset": start_frame, "stride": stride,
        "rotation_applied": rotation,
        "handedness_swapped": bool(args.swap_handedness),
        "model": "WiLoR (WiLoR-mini, wilor_final.ckpt) + MANO",
        "bbox_source": "mediapipe-jsonl" if mp_frames else "wilor-yolo",
        "keypoints": "21 MANO joints; keypoints_3d is root-relative metres; "
                     "camera-space joint = keypoints_3d + cam_t; keypoints_2d in pixels",
    }) + "\n")

    faces = np.asarray(pipe.wilor_model.mano.faces)
    t0 = time.time()
    idx = 0
    n_done = 0
    n_hands_total = 0
    try:
        while ok:
            gf = start_frame + idx
            if end_frame is not None and gf >= end_frame:
                break
            if args.max_frames and n_done >= args.max_frames:
                break
            if gf % stride != 0:
                ok, frame = cap.read()
                if ok:
                    frame = apply_rotation(frame, rotation)
                idx += 1
                continue

            mp_list = mp_frames.get(gf) if mp_frames else None
            if mp_frames and not mp_list:
                outputs = []                       # hybrid mode: no MP hand this frame
            elif mp_list:
                bboxes = np.asarray([m["bbox"] for m in mp_list], dtype=np.float32)
                is_rights = [1 if m["handedness"] == "right" else 0 for m in mp_list]
                outputs = pipe.predict_with_bboxes(frame.copy(), bboxes, is_rights)
            else:
                outputs = pipe.predict(frame.copy())
            hands = parse_wilor_outputs(outputs, args.swap_handedness)

            record_hands = []
            for hand in hands:
                verts = hand.pop("_verts")
                if mesh_dir:
                    save_obj(mesh_dir / f"f{gf:06d}_{hand['handedness']}.obj", verts, faces)
                record_hands.append(hand)
            jf.write(json.dumps({
                "type": "frame", "frame": gf,
                "t_ms": int(round(gf * 1000.0 / fps)),
                "hands": record_hands,
            }) + "\n")

            annotated = frame.copy()
            for hand in record_hands:
                draw_hand(annotated, hand["keypoints_2d"], hand["handedness"],
                          hand["cam_t"][2], show_ids=args.ids)
            n_done += 1
            n_hands_total += len(record_hands)
            elapsed = max(1e-6, time.time() - t0)
            hud_total = (end_frame - start_frame) if end_frame else (total - start_frame if total else 0)
            draw_hud(annotated, idx, hud_total, len(record_hands), fps, n_done / elapsed)
            writer.write(annotated)

            if args.show:
                try:
                    cv2.imshow("WiLoR hands (q to stop)", annotated)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
                except cv2.error:
                    args.show = False
            if args.log_every and n_done % args.log_every == 0:
                print(f"[{path.name}] {n_done} processed "
                      f"({n_done / max(1e-6, time.time() - t0):.1f} fps)")

            ok, frame = cap.read()
            if ok:
                frame = apply_rotation(frame, rotation)
            idx += 1
    finally:
        cap.release()
        writer.close()
        jf.close()
        if args.show:
            try:
                cv2.destroyAllWindows()
            except cv2.error:
                pass

    elapsed = max(1e-6, time.time() - t0)
    print(f"[done] {path.name}: {n_done} frames processed ({n_hands_total} hands), "
          f"{n_done / elapsed:.2f} fps -> {video_out}")
    print(f"       labels: {jsonl_out}")


def main() -> int:
    ap = argparse.ArgumentParser(description="WiLoR 3D hand reconstruction annotation")
    ap.add_argument("input", nargs="?", default="egocentric")
    ap.add_argument("--out", default=None, help="output dir (default: <input>/annotated_wilor)")
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--end", type=float, default=None)
    ap.add_argument("--stride", type=int, default=1,
                    help="process every Nth frame (output video fps = source fps / stride)")
    ap.add_argument("--bbox-jsonl", default=None,
                    help="MediaPipe JSONL from annotate_hands.py -> hybrid mode (skip YOLO)")
    ap.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default="auto")
    ap.add_argument("--dtype", choices=["float16", "float32"], default="float16")
    ap.add_argument("--swap-handedness", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--mesh", action="store_true", help="also export MANO .obj per hand/frame")
    ap.add_argument("--ids", action="store_true", help="draw landmark indices 0-20")
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--crf", type=int, default=18)
    ap.add_argument("--writer", choices=["auto", "ffmpeg", "cv2"], default="auto")
    ap.add_argument("--log-every", type=int, default=10)
    args = ap.parse_args()

    src = Path(args.input).expanduser()
    if not src.exists():
        print(f"error: input not found: {src}", file=sys.stderr)
        return 2
    videos = ([src] if src.is_file()
              else sorted(p for p in src.rglob("*")
                          if p.is_file() and p.suffix.lower() in VIDEO_EXT))
    if not videos:
        print(f"error: no videos under {src}", file=sys.stderr)
        return 2
    out_dir = Path(args.out).expanduser() if args.out else \
        (src if src.is_dir() else src.parent) / "annotated_wilor"

    mp_frames = load_bbox_jsonl(Path(args.bbox_jsonl).expanduser()) if args.bbox_jsonl else {}
    pipe = load_pipeline(args)
    for video in videos:
        process_video(video, out_dir, pipe, args, mp_frames)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())