#!/usr/bin/env python3
"""Run DWPose on CSL mp4 videos, output frame_dim=385 skels.
Usage on GPUHub:
    python run_dwpose_csl.py --video_dir /path/to/csl_videos --output /root/gbai/csl-385 --max_samples 5
"""
import argparse, os, sys, numpy as np
from pathlib import Path
from PIL import Image
from easy_dwpose import DWposeDetector
import torch

try:
    import av
    def read_video_frames(video_path):
        container = av.open(str(video_path))
        stream = next(s for s in container.streams if s.type == "video")
        frames = []
        for packet in container.demux(stream):
            for frame in packet.decode():
                img = Image.frombytes("RGB", (frame.width, frame.height), frame.to_rgb().to_ndarray())
                frames.append(img)
        container.close()
        return frames
except ImportError:
    def read_video_frames(video_path):
        print("PyAV not installed. Install with: pip install av"); sys.exit(1)

def _pad1d(arr, target):
    arr = np.atleast_1d(arr)
    if arr.shape[0] >= target: return arr[:target]
    out = np.zeros(target, dtype=arr.dtype); out[:arr.shape[0]] = arr; return out

def _pad2d(arr, target):
    arr = np.atleast_2d(arr)
    if arr.shape[0] >= target: return arr[:target, :2]
    out = np.zeros((target, 2), dtype=arr.dtype); out[:arr.shape[0]] = arr; return out

def extract_pose(detector, frame, debug=False):
    pd = detector(frame, draw_pose=False, include_hands=True, include_face=True)
    if pd is None: return None
    if debug:
        print(f"    [DEBUG] type={type(pd).__name__}")
        if isinstance(pd, dict):
            for k, v in pd.items():
                if isinstance(v, np.ndarray): print(f"    [DEBUG]   {k}: {v.shape}")
                elif isinstance(v, dict):
                    for k2, v2 in v.items():
                        if isinstance(v2, np.ndarray): print(f"    [DEBUG]   {k}.{k2}: {v2.shape}")
                else: print(f"    [DEBUG]   {k}: {type(v).__name__}")

    for k in pd:
        if k.startswith("person_"):
            p = pd[k]
            if isinstance(p, dict):
                bk = _pad2d(np.array(p.get("body_keypoints", np.zeros((18,2)))), 18)
                bs = _pad1d(np.array(p.get("body_scores", np.ones(18))), 18)
                fk = _pad2d(np.array(p.get("face_keypoints", np.zeros((68,2)))), 68)
                fs = _pad1d(np.array(p.get("face_scores", np.ones(68))), 68)
                lh = _pad2d(np.array(p.get("left_hand_keypoints", np.zeros((21,2)))), 21)
                ls = _pad1d(np.array(p.get("left_hand_scores", np.ones(21))), 21)
                rh = _pad2d(np.array(p.get("right_hand_keypoints", np.zeros((21,2)))), 21)
                rs = _pad1d(np.array(p.get("right_hand_scores", np.ones(21))), 21)
                return _finalize(bk, bs, fk, fs, lh, ls, rh, rs)

    bodies = pd.get("bodies", None)
    if isinstance(bodies, dict):
        cand = bodies.get("candidate", np.array([]))
        if isinstance(cand, np.ndarray) and cand.size > 0:
            body = np.zeros((18, 3))
            for row in cand:
                if len(row) >= 4:
                    pid = int(row[3])
                    if 0 <= pid < 18: body[pid] = row[:3]
            bk, bs = body[:, :2], body[:, 2]
        else: bk, bs = np.zeros((18, 2)), np.zeros(18)
    elif isinstance(bodies, np.ndarray) and bodies.size > 0:
        bk = _pad2d(np.squeeze(bodies).reshape(-1, 2)[:18], 18)
        bs = _pad1d(np.squeeze(pd.get("body_scores", np.ones(18))).ravel()[:18], 18)
    else: bk, bs = np.zeros((18, 2)), np.zeros(18)

    f_raw = np.squeeze(pd.get("faces", np.zeros((68, 2))))
    fk = _pad2d(f_raw.reshape(-1, 2)[:68], 68)
    fs = _pad1d(np.squeeze(pd.get("faces_scores", np.ones(68))).ravel()[:68], 68)

    h_raw = np.squeeze(pd.get("hands", np.zeros((2, 21, 2))))
    if h_raw.ndim == 3 and h_raw.shape[0] >= 2:
        lh = _pad2d(h_raw[0].reshape(-1, 2)[:21], 21)
        rh = _pad2d(h_raw[1].reshape(-1, 2)[:21], 21)
    else:
        h = h_raw.reshape(-1, 2) if h_raw.size > 0 else np.zeros((42, 2))
        mid = h.shape[0] // 2
        lh, rh = _pad2d(h[:mid], 21), _pad2d(h[mid:], 21)

    hs_raw = np.squeeze(pd.get("hands_scores", np.ones((2, 21))))
    if hs_raw.ndim == 2 and hs_raw.shape[0] >= 2:
        ls = _pad1d(hs_raw[0].ravel()[:21], 21)
        rs = _pad1d(hs_raw[1].ravel()[:21], 21)
    else:
        hs = hs_raw.ravel() if hs_raw.size > 0 else np.ones(42)
        mid_s = len(hs) // 2
        ls = _pad1d(hs[:mid_s], 21) if mid_s >= 21 else _pad1d(hs, 21)
        rs = _pad1d(hs[mid_s:], 21) if len(hs) - mid_s >= 21 else np.ones(21)

    return _finalize(bk, bs, fk, fs, lh, ls, rh, rs)

def _finalize(bk, bs, fk, fs, lh, ls, rh, rs):
    bk, fk, lh, rh = bk - 0.5, fk - 0.5, lh - 0.5, rh - 0.5
    bs = np.clip(bs, 0, 1); fs = np.clip(fs, 0, 1)
    ls = np.clip(ls, 0, 1); rs = np.clip(rs, 0, 1)
    return {"body_kp": bk, "body_scores": bs, "face_kp": fk, "face_scores": fs,
            "lh_kp": lh, "lh_scores": ls, "rh_kp": rh, "rh_scores": rs}

def frame_to_line(kp, idx, total):
    p = []
    for k in _pad2d(kp["body_kp"], 18): p.extend([f"{k[0]:.8f}", f"{k[1]:.8f}"])
    for s in _pad1d(kp["body_scores"], 18): p.append(f"{s:.8f}")
    for k in _pad2d(kp["lh_kp"], 21): p.extend([f"{k[0]:.8f}", f"{k[1]:.8f}"])
    for k in _pad2d(kp["rh_kp"], 21): p.extend([f"{k[0]:.8f}", f"{k[1]:.8f}"])
    for s in _pad1d(kp["lh_scores"], 21): p.append(f"{s:.8f}")
    for s in _pad1d(kp["rh_scores"], 21): p.append(f"{s:.8f}")
    for k in _pad2d(kp["face_kp"], 68): p.extend([f"{k[0]:.8f}", f"{k[1]:.8f}"])
    for s in _pad1d(kp["face_scores"], 68): p.append(f"{s:.8f}")
    counter = idx / (total - 1) if total > 1 else 0.0
    p.append(f"{counter:.8f}")
    if len(p) != 385: return None
    return " ".join(p)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--video_dir", type=Path, required=True, help="Directory with mp4 videos")
    p.add_argument("--annot_dir", type=Path, default=None, help="Dir with .text/.gloss/.files (default: same as video_dir)")
    p.add_argument("--prefix", default="my_custom_dataset", help="Annotation file prefix")
    p.add_argument("--output", type=Path, default=Path("csl-385"))
    p.add_argument("--split", default="train")
    p.add_argument("--max_samples", type=int, default=0, help="0=all")
    p.add_argument("--debug", action="store_true")
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    dev = args.device if torch.cuda.is_available() else "cpu"
    print(f"Device: {dev}")

    # Find all mp4 files
    videos = sorted(args.video_dir.glob("*.mp4"))
    if not videos:
        print(f"No mp4 files found in {args.video_dir}"); sys.exit(1)

    # Read annotations if available
    annot_dir = args.annot_dir or args.video_dir
    text_map = {}; gloss_map = {}
    for ext, amap in [("text", text_map), ("gloss", gloss_map)]:
        apath = annot_dir / f"{args.prefix}.{ext}"
        if apath.exists():
            lines = apath.read_text(encoding="utf-8", errors="replace").splitlines()
            for i, line in enumerate(lines):
                amap[str(i)] = line.strip()

    n = min(args.max_samples, len(videos)) if args.max_samples > 0 else len(videos)
    videos = videos[:n]
    print(f"Processing {n}/{len(videos)} videos from {args.video_dir}")

    detector = DWposeDetector(device=dev)
    print("Detector ready")

    out_s, out_t, out_g, out_f = [], [], [], []
    for i, vpath in enumerate(videos):
        name = vpath.stem
        print(f"  [{i+1}/{n}] {name} ... ", end="", flush=True)
        try:
            frames = read_video_frames(vpath)
        except Exception as e:
            print(f"read error: {e}"); continue

        if not frames:
            print("no frames"); continue

        total = len(frames)
        print(f"{total} fr ... ", end="", flush=True)
        lines = []
        for idx, frame in enumerate(frames):
            kp = extract_pose(detector, frame, debug=(args.debug and idx == 0))
            if kp is None: continue
            line = frame_to_line(kp, idx, total)
            if line: lines.append(line)

        if not lines:
            print("no valid"); continue

        out_s.append(" ".join(lines))
        out_f.append(name)
        out_t.append(text_map.get(str(i), ""))
        out_g.append(gloss_map.get(str(i), ""))
        print("OK")

    for ext, data in [("skels", out_s), ("text", out_t), ("gloss", out_g), ("files", out_f)]:
        op = args.output / f"{args.split}.{ext}"
        op.write_text("\n".join(data) + ("\n" if data else ""), encoding="utf-8")
        print(f"Wrote {op} ({len(data)} lines)")
    print(f"Done: {len(out_s)} ok, {n - len(out_s)} failed")

if __name__ == "__main__":
    main()
