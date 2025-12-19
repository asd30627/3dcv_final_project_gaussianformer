#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import os
import numpy as np
import cv2

# 與前面一致的 color map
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


def load_3d_array(path: str, key: str = "") -> np.ndarray:
    """
    支援：
      - .npz: 從指定 key 或預設 ['prob', 'logits'] 讀
      - .npy: 直接 load
    回傳 ndarray, 期望 shape=(C,H,W,D)
    """
    print(f"=== Loading 3D array from: {path} ===")

    if path.endswith(".npz"):
        data = np.load(path)
        print(f"Keys in npz: {list(data.keys())}")
        if key:
            assert key in data, f"Key '{key}' not in npz!"
            arr = data[key]
            print(f"Using key='{key}'")
        else:
            # 自動猜 'prob' 或 'logits'
            for cand in ["prob", "logits"]:
                if cand in data:
                    arr = data[cand]
                    print(f"Using key='{cand}'")
                    break
            else:
                raise ValueError("No 'prob' or 'logits' found in npz, please specify --key")
    else:
        # assume .npy
        arr = np.load(path)

    print(f"Array shape: {arr.shape}")
    print(f"Array dtype : {arr.dtype}")
    return arr


def check_basic_stats(arr: np.ndarray):
    print("=== Basic Stats ===")
    print(f"Shape       : {arr.shape}")
    print(f"Dtype       : {arr.dtype}")
    print(f"Min / Max   : {arr.min()} / {arr.max()}")
    print(f"NaN exists  : {np.isnan(arr).any()}")
    print(f"Inf exists  : {np.isinf(arr).any()}")


def check_prob_normalization(arr: np.ndarray, sample_voxels: int = 10):
    """
    arr: (C,H,W,D) probability
    抽幾個 voxel 檢查 sum 是否接近 1
    """
    print("=== Checking probability normalization ===")
    C, H, W, D = arr.shape

    # 隨便抽 N 個點檢查
    rng = np.random.default_rng(0)
    for i in range(sample_voxels):
        h = rng.integers(0, H)
        w = rng.integers(0, W)
        d = rng.integers(0, D)
        vec = arr[:, h, w, d]
        s = vec.sum()
        print(f"voxel[{h},{w},{d}] sum={s:.6f}, max_class={vec.argmax()}, max_prob={vec.max():.4f}")


def project_to_bev_from_labels(
    labels_3d: np.ndarray,
    free_id: int = 17,
    direction: str = "low2high"
) -> np.ndarray:
    """
    labels_3d: (H,W,D) int label
    回傳: (H,W) BEV label
    FlashOcc 風格：從某一端 z 往另一端掃，遇到非 free 就蓋上去
    """
    assert labels_3d.ndim == 3
    H, W, D = labels_3d.shape

    bev = np.full((H, W), free_id, dtype=labels_3d.dtype)

    if direction == "low2high":
        zs = range(D)
    elif direction == "high2low":
        zs = reversed(range(D))
    else:
        raise ValueError("direction must be 'low2high' or 'high2low'")

    for z in zs:
        layer = labels_3d[:, :, z]
        non_free = (layer != free_id)
        bev[non_free] = layer[non_free]

    return bev


def bev_to_png(
    bev: np.ndarray,
    out_png: str,
    scale: int = 4
):
    bev_clipped = np.clip(bev, 0, len(COLOR_MAP) - 1).astype(np.int32)
    rgb = COLOR_MAP[bev_clipped]

    if scale != 1:
        H, W = rgb.shape[:2]
        rgb = cv2.resize(
            rgb,
            (W * scale, H * scale),
            interpolation=cv2.INTER_NEAREST
        )

    os.makedirs(os.path.dirname(out_png) or ".", exist_ok=True)
    cv2.imwrite(out_png, rgb[..., ::-1])
    print(f"Saved BEV visualization to: {out_png}")


def main():
    parser = argparse.ArgumentParser(
        description="Check 3D teacher prob/logits (C,H,W,D) and visualize BEV"
    )
    parser.add_argument(
        "--path",
        type=str,
        required=True,
        help="Path to 3D .npz or .npy"
    )
    parser.add_argument(
        "--key",
        type=str,
        default="",
        help="If .npz, specify key (e.g., prob/logits). If empty, auto-search."
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="prob",
        choices=["prob", "logits"],
        help="Interpretation of array: prob (softmax output) or logits"
    )
    parser.add_argument(
        "--free-id",
        type=int,
        default=17,
        help="Label id for free/empty"
    )
    parser.add_argument(
        "--bev-direction",
        type=str,
        default="low2high",
        choices=["low2high", "high2low"],
        help="Scan order along depth when projecting 3D->BEV"
    )
    parser.add_argument(
        "--out-bev-npy",
        type=str,
        default="bev_from_3d.npy",
        help="Where to save BEV label .npy"
    )
    parser.add_argument(
        "--out-bev-png",
        type=str,
        default="bev_from_3d.png",
        help="Where to save BEV visualization"
    )
    parser.add_argument(
        "--vis-scale",
        type=int,
        default=4,
        help="Upsample factor for BEV visualization"
    )
    parser.add_argument(
        "--check-prob-voxel",
        type=int,
        default=10,
        help="How many voxels to sample when checking prob normalization"
    )
    args = parser.parse_args()

    arr = load_3d_array(args.path, args.key)
    check_basic_stats(arr)

    if arr.ndim != 4:
        raise ValueError(f"Expect array.ndim == 4 (C,H,W,D), got {arr.ndim}")

    C, H, W, D = arr.shape
    print(f"(C,H,W,D) = ({C},{H},{W},{D})")

    if args.mode == "prob":
        # 檢查機率和
        check_prob_normalization(arr, sample_voxels=args.check_prob_voxel)
        labels_3d = arr.argmax(axis=0).astype(np.uint8)  # (H,W,D)
    else:
        # logits -> argmax
        labels_3d = arr.argmax(axis=0).astype(np.uint8)

    # 3D -> BEV
    bev = project_to_bev_from_labels(
        labels_3d,
        free_id=args.free_id,
        direction=args.bev_direction
    )
    print(f"BEV shape: {bev.shape}, dtype: {bev.dtype}, unique: {np.unique(bev)}")

    # 存 .npy + .png
    np.save(args.out_bev_npy, bev)
    print(f"Saved BEV labels to: {args.out_bev_npy}")
    bev_to_png(bev, args.out_bev_png, scale=args.vis_scale)

    print("=== Done ===")


if __name__ == "__main__":
    main()
