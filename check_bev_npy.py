#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import os
import numpy as np
import cv2

# 與 eval.py 一致的 color map（0~17）
COLOR_MAP = np.array([
    [0,   0,   0],    # 0 others/unknown
    [255, 120, 50],   # 1 barrier
    [255, 192, 203],  # 2 bicycle
    [255, 255, 0],    # 3 bus
    [0,   150, 245],  # 4 car
    [0,   255, 255],  # 5 construction_vehicle
    [200, 180, 0],    # 6 motorcycle
    [255, 0,   0],    # 7 pedestrian
    [255, 240, 150],  # 8 traffic_cone
    [135, 60,  0],    # 9 trailer
    [160, 32,  240],  # 10 truck
    [255, 0,   255],  # 11 driveable_surface
    [175, 0,   75],   # 12 other_flat
    [75,  0,   75],   # 13 sidewalk
    [150, 240, 80],   # 14 terrain
    [230, 230, 250],  # 15 manmade
    [0,   175, 0],    # 16 vegetation
    [255, 255, 255],  # 17 free
], dtype=np.uint8)


def check_bev_npy(path: str, out_png: str, scale: int = 4):
    print(f"=== Checking BEV npy: {path} ===")
    bev = np.load(path)

    print(f"Shape      : {bev.shape}")
    print(f"Dtype      : {bev.dtype}")
    unique_vals = np.unique(bev)
    print(f"Unique vals: {unique_vals[:50]}")
    if unique_vals.size > 50:
        print(f"... (total {unique_vals.size} unique values)")

    # 檢查是否在 0~17 範圍內
    min_v, max_v = bev.min(), bev.max()
    print(f"Min / Max  : {min_v} / {max_v}")
    if min_v < 0 or max_v >= len(COLOR_MAP):
        print(f"[WARN] Label out of range [0, {len(COLOR_MAP)-1}]")

    # 轉成彩圖
    bev_clipped = np.clip(bev, 0, len(COLOR_MAP) - 1).astype(np.int32)
    rgb = COLOR_MAP[bev_clipped]  # (H,W,3)

    if scale != 1:
        H, W = rgb.shape[:2]
        rgb = cv2.resize(
            rgb,
            (W * scale, H * scale),
            interpolation=cv2.INTER_NEAREST
        )

    # OpenCV 用 BGR
    os.makedirs(os.path.dirname(out_png) or ".", exist_ok=True)
    cv2.imwrite(out_png, rgb[..., ::-1])
    print(f"Saved visualization to: {out_png}")
    print("=== Done ===")


def main():
    parser = argparse.ArgumentParser(
        description="Check BEV semantic .npy and visualize"
    )
    parser.add_argument(
        "--bev-npy",
        type=str,
        required=True,
        help="Path to *_bev_sem.npy (H,W)"
    )
    parser.add_argument(
        "--out-png",
        type=str,
        default="bev_check.png",
        help="Output PNG path"
    )
    parser.add_argument(
        "--scale",
        type=int,
        default=4,
        help="Upsample factor for visualization (nearest)"
    )
    args = parser.parse_args()

    check_bev_npy(args.bev_npy, args.out_png, args.scale)


if __name__ == "__main__":
    main()
