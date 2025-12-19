#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Offline BEV dump visualizer
- supports: .npy / .npz
- supports:
  1) bev_sem: HxW int (class id) or HxWxC one-hot
  2) bev_prob/logits: CxHxW or HxWxC float
  3) occ3d_sem: XxYxZ int -> reduce to BEV by max/any
Outputs:
- colored semantic BEV png
- optional probability heatmap for a chosen class
"""

from __future__ import annotations
import argparse
import os
import os.path as osp
import glob
import numpy as np

try:
    import cv2
except ImportError:
    raise SystemExit("Please install opencv-python: pip install opencv-python")

# -----------------------------
# You MUST match this with your dataset / repo class order
# If you don't know, still works (random colors), but semantic meaning may be off.
# -----------------------------
DEFAULT_CLASS_NAMES = [
    "others", "barrier", "bicycle", "bus", "car", "construction_vehicle",
    "motorcycle", "pedestrian", "traffic_cone", "trailer", "truck",
    "driveable_surface", "other_flat", "sidewalk", "terrain", "manmade",
    "vegetation", "free"
]

def make_colormap(num_classes: int) -> np.ndarray:
    # deterministic pseudo-colors
    rng = np.random.default_rng(12345)
    colors = rng.integers(0, 256, size=(num_classes, 3), dtype=np.uint8)
    colors[0] = np.array([0, 0, 0], np.uint8)  # class 0 black
    return colors

def load_array(path: str) -> dict[str, np.ndarray]:
    """Return dict of arrays. For npy: {'arr': array}. For npz: all keys."""
    if path.endswith(".npy"):
        return {"arr": np.load(path, allow_pickle=False)}
    if path.endswith(".npz"):
        z = np.load(path)
        return {k: z[k] for k in z.files}
    raise ValueError(f"Unsupported file: {path}")

def to_chw_prob(x: np.ndarray) -> np.ndarray:
    """
    Make prob/logits into shape (C,H,W)
    Accepts: (C,H,W) or (H,W,C)
    """
    if x.ndim != 3:
        raise ValueError(f"prob/logits must be 3D, got {x.shape}")
    # If last dim looks like class dim
    if x.shape[-1] <= 256 and x.shape[0] > x.shape[-1]:
        # likely HWC
        x = np.transpose(x, (2, 0, 1))
    return x

def sem_from_any(x: np.ndarray) -> np.ndarray:
    """
    Convert to semantic id map (H,W) int.
    Supports:
      - (H,W) int
      - (H,W,C) one-hot/prob
      - (C,H,W) prob
      - (X,Y,Z) int (occ3d) -> reduce to (X,Y) via max over Z
    """
    if x.ndim == 2:
        return x.astype(np.int32)

    if x.ndim == 3:
        # occ3d style: X,Y,Z ints
        if np.issubdtype(x.dtype, np.integer) and x.shape[-1] > 8 and x.shape[0] != x.shape[1]:
            # heuristic only; if you KNOW it's occ3d, use --mode occ3d
            pass

        # HWC onehot/prob
        if x.shape[-1] <= 256 and x.shape[0] > x.shape[-1]:
            return np.argmax(x, axis=-1).astype(np.int32)
        # CHW prob
        return np.argmax(x, axis=0).astype(np.int32)

    if x.ndim == 4:
        # (B, C, H, W) or (B, H, W, C)
        x0 = x[0]
        return sem_from_any(x0)

    raise ValueError(f"Unsupported semantic shape: {x.shape}")

def colorize_sem(sem: np.ndarray, colors: np.ndarray) -> np.ndarray:
    sem = sem.astype(np.int32)
    sem = np.clip(sem, 0, colors.shape[0] - 1)
    img = colors[sem]  # (H,W,3)
    return img

def save_image(path: str, img_bgr: np.ndarray) -> None:
    os.makedirs(osp.dirname(path), exist_ok=True)
    ok = cv2.imwrite(path, img_bgr)
    if not ok:
        raise RuntimeError(f"Failed to write: {path}")

def draw_legend(img: np.ndarray, class_names: list[str], colors: np.ndarray, max_items: int = 18) -> np.ndarray:
    """Draw a simple legend on the right side."""
    h, w = img.shape[:2]
    pad = 8
    line_h = 18
    box_w = 240
    out = np.zeros((h, w + box_w, 3), dtype=np.uint8)
    out[:, :w] = img

    y = pad
    for cid in range(min(len(class_names), max_items, colors.shape[0])):
        c = colors[cid].tolist()
        cv2.rectangle(out, (w + 10, y), (w + 30, y + 12), c, -1)
        cv2.putText(out, f"{cid:02d} {class_names[cid]}", (w + 40, y + 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 220, 220), 1, cv2.LINE_AA)
        y += line_h
        if y + line_h > h:
            break
    return out

def prob_heatmap(prob_chw: np.ndarray, class_id: int) -> np.ndarray:
    """Return BGR heatmap (H,W,3) for a given class prob/logit."""
    prob_chw = to_chw_prob(prob_chw)
    c, h, w = prob_chw.shape
    class_id = int(np.clip(class_id, 0, c - 1))
    p = prob_chw[class_id].astype(np.float32)

    # if logits, normalize by min/max for visualization
    p = p - np.nanmin(p)
    denom = np.nanmax(p)
    if denom > 1e-6:
        p = p / denom
    p = np.clip(p, 0, 1)
    p_u8 = (p * 255).astype(np.uint8)
    hm = cv2.applyColorMap(p_u8, cv2.COLORMAP_JET)  # BGR
    return hm

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="file or directory of .npy/.npz")
    ap.add_argument("--out-dir", required=True, help="output directory for pngs")
    ap.add_argument("--key", default=None, help="for .npz, which key to visualize (default: first key)")
    ap.add_argument("--mode", choices=["auto", "bev", "prob", "occ3d"], default="auto",
                    help="auto: infer; bev: semantic; prob: probability/logits; occ3d: reduce 3D -> BEV")
    ap.add_argument("--class-id", type=int, default=4, help="when mode=prob, which class heatmap to draw")
    ap.add_argument("--resize", type=float, default=1.0, help="scale output image (e.g., 2.0 for bigger)")
    ap.add_argument("--legend", action="store_true", help="draw legend")
    ap.add_argument("--max-files", type=int, default=50, help="max files to process")
    args = ap.parse_args()

    # gather files
    in_path = args.input
    if osp.isdir(in_path):
        files = sorted(glob.glob(osp.join(in_path, "*.npy")) + glob.glob(osp.join(in_path, "*.npz")))
    else:
        files = [in_path]
    files = files[: args.max_files]
    if not files:
        raise SystemExit(f"No npy/npz found in {in_path}")

    colors = make_colormap(len(DEFAULT_CLASS_NAMES))

    for fp in files:
        data = load_array(fp)
        key = args.key if args.key is not None else list(data.keys())[0]
        x = data[key]

        mode = args.mode
        if mode == "auto":
            # heuristic: float 3D => prob/logits; int 2D => bev sem; int 3D => occ3d
            if x.ndim == 3 and np.issubdtype(x.dtype, np.floating):
                mode = "prob"
            elif x.ndim == 2:
                mode = "bev"
            elif x.ndim == 3 and np.issubdtype(x.dtype, np.integer):
                mode = "occ3d"
            else:
                mode = "bev"

        base = osp.splitext(osp.basename(fp))[0]
        out_prefix = osp.join(args.out_dir, base)

        if mode in ("bev", "occ3d"):
            if mode == "occ3d":
                # reduce Z -> BEV by max (you can change to any/mean)
                # expect shape (X,Y,Z) or (Z,X,Y) - we try best
                if x.ndim != 3:
                    raise ValueError(f"occ3d mode expects 3D, got {x.shape}")
                # assume last is Z
                sem2d = np.max(x.astype(np.int32), axis=-1)
            else:
                sem2d = sem_from_any(x)

            img = colorize_sem(sem2d, colors)  # RGB
            img = img[:, :, ::-1]  # to BGR for cv2

            if args.legend:
                img = draw_legend(img, DEFAULT_CLASS_NAMES, colors)

            if args.resize != 1.0:
                h, w = img.shape[:2]
                img = cv2.resize(img, (int(w * args.resize), int(h * args.resize)), interpolation=cv2.INTER_NEAREST)

            save_image(out_prefix + f"_{mode}_{key}.png", img)

        elif mode == "prob":
            hm = prob_heatmap(x, args.class_id)
            if args.resize != 1.0:
                h, w = hm.shape[:2]
                hm = cv2.resize(hm, (int(w * args.resize), int(h * args.resize)), interpolation=cv2.INTER_NEAREST)
            save_image(out_prefix + f"_prob_c{args.class_id}_{key}.png", hm)

        else:
            raise ValueError(f"Unknown mode {mode}")

        print(f"[OK] {fp} -> {out_prefix}*png (mode={mode}, key={key}, shape={x.shape}, dtype={x.dtype})")

if __name__ == "__main__":
    main()
