#!/usr/bin/env python3
import argparse, os, sys, numpy as np
from pathlib import Path
from PIL import Image
from easy_dwpose import DWposeDetector
import torch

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

    # Format 1: person_0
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

    # Format 2: DWPose direct arrays (bodies, hands, faces)
    # bodies: (18, 2), body_scores: (1, 18), hands: (2, 21, 2), faces: (1, 68, 2)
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

    # faces: (1, 68, 2) or (68, 2)
    f_raw = np.squeeze(pd.get("faces", np.zeros((68, 2))))
    fk = _pad2d(f_raw.reshape(-1, 2)[:68], 68)
    fs = _pad1d(np.squeeze(pd.get("faces_scores", np.ones(68))).ravel()[:68], 68)

    # hands: (2, 21, 2) -> [0]=left, [1]=right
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

def process(detector, frame_dir, name, debug=False):
    images = sorted(list(frame_dir.glob("images*.png")) + list(frame_dir.glob("*.png")) + list(frame_dir.glob("*.jpg")))
    if not images:
        print(f"no images"); return None
    total = len(images)
    print(f"{total} fr ... ", end="", flush=True)
    lines = []
    for idx, img_path in enumerate(images):
        frame = Image.open(img_path).convert("RGB")
        kp = extract_pose(detector, frame, debug=(debug and idx == 0))
        if kp is None: continue
        line = frame_to_line(kp, idx, total)
        if line: lines.append(line)
    if not lines:
        print("no valid"); return None
    print("OK"); return " ".join(lines)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--frames_root", type=Path, required=True)
    p.add_argument("--output", type=Path, default=Path("phoenix-385"))
    p.add_argument("--split", default="train")
    p.add_argument("--max_samples", type=int, default=20)
    p.add_argument("--debug", action="store_true")
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    dev = args.device if torch.cuda.is_available() else "cpu"
    print(f"Device: {dev}")

    # Find frames source
    src = args.frames_root / args.split
    if not src.exists(): src = args.frames_root
    names = sorted([d.name for d in src.iterdir() if d.is_dir() and not d.name.endswith(".zip")])
    n = min(args.max_samples, len(names))
    names = names[:n]
    print(f"Processing {n}/{len(names)} dirs from {src}")

    detector = DWposeDetector(device=dev)
    print("Detector ready")

    out_s, out_t, out_g, out_f = [], [], [], []
    for i, name in enumerate(names):
        fd = src / name
        if not fd.is_dir():
            print(f"  [{i+1}/{n}] {name}: not dir, skip"); continue
        print(f"  [{i+1}/{n}] {name} ... ", end="", flush=True)
        line = process(detector, fd, name, debug=args.debug)
        if line:
            text = text_map.get(name, "")
            gloss = gloss_map.get(name, "")
            out_s.append(line); out_t.append(text); out_g.append(gloss); out_f.append(name)
        else:
            print("FAILED")

    for ext, data in [("skels", out_s), ("text", out_t), ("gloss", out_g), ("files", out_f)]:
        op = args.output / f"{args.split}.{ext}"
        op.write_text("\n".join(data) + ("\n" if data else ""), encoding="utf-8")
        print(f"Wrote {op} ({len(data)} lines)")
    print(f"Done: {len(out_s)} ok, {n - len(out_s)} failed")

if __name__ == "__main__":
    main()
    p.add_argument("--annot_dir", type=Path, default=None, help="Dir with .text/.gloss/.files annotations (default: same as output)")
    p.add_argument("--split", default="train")
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    names = names[:n]
    print(f"Processing {n}/{len(names)} dirs from {src}")

    # Read annotations if available
    annot_dir = args.annot_dir or args.output
    text_map = {}; gloss_map = {}
    for ext, amap in [("text", text_map), ("gloss", gloss_map)]:
        apath = annot_dir / f"{args.split}.{ext}"
        if apath.exists():
            lines = apath.read_text(encoding="utf-8", errors="replace").splitlines()
            files_path = annot_dir / f"{args.split}.files"
            if files_path.exists():
                file_ids = files_path.read_text(encoding="utf-8", errors="replace").splitlines()
                for fid, line in zip(file_ids, lines):
                    amap[fid.strip()] = line.strip()
            else:
                for i, line in enumerate(lines):
                    amap[str(i)] = line.strip()
            print(f"Loaded {len(amap)} {ext} annotations from {apath}")
        else:
            print(f"WARNING: annotation file not found: {apath}")
