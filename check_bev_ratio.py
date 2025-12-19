import numpy as np
import os
from tqdm import tqdm

root = 'pseudo_bev/val'   # 換成你的 dump-bev-dir
files = [f for f in os.listdir(root) if f.endswith('.npy')]
files.sort()

ratios = []
for f in tqdm(files):
    m = np.load(os.path.join(root, f))  # (200, 200)
    occ_ratio = m.mean()  # 1 的比例
    ratios.append(occ_ratio)

ratios = np.array(ratios)
print("num samples:", len(ratios))
print("mean occupancy ratio:", ratios.mean())
print("min:", ratios.min(), "max:", ratios.max())

