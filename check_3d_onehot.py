#!/usr/bin/env python3
import argparse
import numpy as np
import os

def main():
    parser = argparse.ArgumentParser(description="Check 3D ONE-HOT npy file")
    parser.add_argument("--npy", required=True, help="Path to onehot .npy file")
    parser.add_argument("--show-slice", type=int, default=None,
                        help="Optional: show statistics of a specific z slice")
    args = parser.parse_args()

    path = args.npy
    print(f"\n=== Checking 3D onehot npy: {path} ===")

    if not os.path.exists(path):
        print("ERROR: File does not exist.")
        return

    arr = np.load(path)
    print("Loaded dtype:", arr.dtype)
    print("Shape:", arr.shape)

    if arr.ndim != 4:
        print("ERROR: Expected shape (C,H,W,D). Found:", arr.shape)
        return

    C, H, W, D = arr.shape
    print(f"C={C}, H={H}, W={W}, D={D}")

    # check values
    unique_vals = np.unique(arr)
    print("Unique values:", unique_vals)

    # onehot check per voxel
    sums = arr.sum(axis=0)  # shape = (H,W,D)
    max_sum = sums.max()
    min_sum = sums.min()
    print(f"Onehot sum per voxel: min={min_sum}, max={max_sum}")

    if max_sum > 1.0 + 1e-3:
        print("WARNING: Some voxels have more than 1 active class!")

    if min_sum < 0.0 - 1e-3:
        print("WARNING: Negative values found. Something is wrong.")

    # Optional: check slice
    if args.show_slice is not None:
        z = args.show_slice
        if 0 <= z < D:
            print(f"\n--- Stats for slice z={z} ---")
            slice_sum = sums[:, :, z]
            unique_slice = np.unique(slice_sum)
            print("Unique sum values in this slice:", unique_slice)
        else:
            print("Slice index out of range.")

    print("\n=== Done ===\n")


if __name__ == "__main__":
    main()
