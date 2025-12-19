#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations
import argparse
import numpy as np
import os.path as osp

def load_any(path: str, key: str | None):
    if path.endswith(".npy"):
        return np.load(path, allow_pickle=False), "arr"
    if path.endswith(".npz"):
        z = np.load(path)
        k = key if key is not None else z.files[0]
        return z[k], k
    raise ValueError(f"Unsupported: {path}")

def to_hwc(x: np.ndarray) -> np.ndarray:
    """
    Ensure shape (H,W,C).
    Accept (C,H,W) or (H,W,C).
    """
    if x.ndim != 3:
        raise ValueError(f"Need 3D tensor, got {x.shape}")
    # Heuristic: if first dim looks like channels and last two look like spatial
    if x.shape[0] <= 256 and x.shape[1] >= 64 and x.shape[2] >= 64:
        # CHW -> HWC
        return np.transpose(x, (1, 2, 0))
    # else assume already HWC
    return x

def maybe_softmax(v: np.ndarray) -> np.ndarray:
    v = v.astype(np.float64)
    v = v - np.max(v)  # stability
    ev = np.exp(v)
    s = ev.sum()
    return (ev / s) if s > 0 else ev

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="bev_prob/bev_logits npy/npz")
    ap.add_argument("--key", default=None, help="npz key")
    ap.add_argument("--x", type=int, required=True, help="grid x (0..W-1)")
    ap.add_argument("--y", type=int, required=True, help="grid y (0..H-1)")
    ap.add_argument("--topk", type=int, default=8)
    ap.add_argument("--softmax", action="store_true", help="apply softmax on the vector (for logits)")
    ap.add_argument("--class-names", default=None, help="optional txt file, one class name per line")
    args = ap.parse_args()

    x, key_used = load_any(args.input, args.key)
    x = np.asarray(x)

    print(f"[FILE] {args.input}")
    print(f"[KEY ] {key_used}")
    print(f"[SHAPE] {x.shape} dtype={x.dtype}")

    # Must be 3D: either (C,H,W) or (H,W,C)
    hwc = to_hwc(x)
    H, W, C = hwc.shape
    if not (0 <= args.y < H and 0 <= args.x < W):
        raise ValueError(f"(y,x)=({args.y},{args.x}) out of range H={H}, W={W}")

    vec = hwc[args.y, args.x, :]  # (C,)
    if np.issubdtype(vec.dtype, np.integer):
        vec = vec.astype(np.float32)

    if args.softmax:
        vec_show = maybe_softmax(vec)
        print("[NOTE] softmax applied (treat as logits)")
    else:
        vec_show = vec.astype(np.float64)
        # normalize to 0..1 only for display if it looks like logits
        # (optional: you can remove this if you want raw)
        # keep raw by default
        print("[NOTE] raw vector printed (no softmax)")

    # class names
    names = None
    if args.class_names is not None:
        with open(args.class_names, "r", encoding="utf-8") as f:
            names = [line.strip() for line in f if line.strip()]
        if len(names) < C:
            print(f"[WARN] class names only {len(names)} < C={C}, will fallback to id for missing")

    # print vector
    print(f"\n[Cell] (y,x)=({args.y},{args.x})  C={C}")
    print("vector:", np.array2string(vec_show, precision=6, suppress_small=False, max_line_width=200))

    # top-k
    order = np.argsort(-vec_show)
    k = min(args.topk, C)
    print(f"\nTop-{k}:")
    for i in range(k):
        cid = int(order[i])
        score = float(vec_show[cid])
        cname = names[cid] if (names is not None and cid < len(names)) else f"class_{cid}"
        print(f"  {i+1:02d}. id={cid:02d}  score={score:.6f}  name={cname}")

if __name__ == "__main__":
    main()
