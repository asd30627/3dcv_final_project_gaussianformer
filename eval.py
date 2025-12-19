# eval.py
# Dump full NuScenes (train+val) teacher outputs:
#   - Pred 3D voxel semantic (uint8, HxWxD)
#   - Pred BEV semantic (uint8, HxW) via z-scan overwrite
#   - Pred BEV prob distribution (fp16, CxHxW) (NEW) from 3D logits/prob
#   - GT  BEV semantic (uint8, HxW) + visualization (for alignment)
#
# Optional (VERY LARGE):
#   - 3D logits/prob (fp16) with npz compression

import os
import os.path as osp
import time
import argparse
import warnings
from typing import Optional, Tuple, Dict, Any

import numpy as np
import torch
import torch.distributed as dist

from mmengine import Config
from mmengine.runner import set_random_seed
from mmengine.logging import MMLogger
from mmseg.models import build_segmentor

warnings.filterwarnings("ignore")

# -------------------------
# BEV color map (id: 0..17, 17=free)
# -------------------------
OCC_CLASS_NAMES = [
    'others', 'barrier', 'bicycle', 'bus', 'car', 'construction_vehicle',
    'motorcycle', 'pedestrian', 'traffic_cone', 'trailer', 'truck',
    'driveable_surface', 'other_flat', 'sidewalk',
    'terrain', 'manmade', 'vegetation', 'free'
]

COLOR_MAP = np.array([
    [0,   0,   0,   255],   # 0 others/unknown
    [255, 120, 50,  255],   # 1 barrier
    [255, 192, 203, 255],   # 2 bicycle
    [255, 255, 0,   255],   # 3 bus
    [0,   150, 245, 255],   # 4 car
    [0,   255, 255, 255],   # 5 construction_vehicle
    [200, 180, 0,   255],   # 6 motorcycle
    [255, 0,   0,   255],   # 7 pedestrian
    [255, 240, 150, 255],   # 8 traffic_cone
    [135, 60,  0,   255],   # 9 trailer
    [160, 32,  240, 255],   # 10 truck
    [255, 0,   255, 255],   # 11 driveable_surface
    [175, 0,   75,  255],   # 12 other_flat
    [75,  0,   75,  255],   # 13 sidewalk
    [150, 240, 80,  255],   # 14 terrain
    [230, 230, 250, 255],   # 15 manmade
    [0,   175, 0,   255],   # 16 vegetation
    [255, 255, 255, 255],   # 17 free
], dtype=np.uint8)


def pass_print(*args, **kwargs):
    pass


def ensure_dir(p: str):
    if p:
        os.makedirs(p, exist_ok=True)


def parse_spatial_shape(s: str) -> Tuple[int, int, int]:
    parts = [int(x.strip()) for x in s.split(",")]
    assert len(parts) == 3
    return parts[0], parts[1], parts[2]


def get_sample_name(metas: Dict[str, Any], b_idx: int, i_iter: int) -> str:
    """
    Prefer stable id for filenames: sample_idx or token.
    """
    if 'sample_idx' in metas:
        try:
            sid = metas['sample_idx'][b_idx]
            if isinstance(sid, torch.Tensor):
                sid = sid.item()
            return f"{int(sid):06d}"
        except Exception:
            pass

    if 'token' in metas:
        try:
            tok = metas['token'][b_idx]
            if isinstance(tok, bytes):
                tok = tok.decode('utf-8')
            return str(tok)
        except Exception:
            pass

    return f"{i_iter:06d}_{b_idx}"


def apply_bev_transform(arr: np.ndarray, rotate_k: int = 0, flip_x: bool = False, flip_y: bool = False) -> np.ndarray:
    """
    Support:
      - (H,W)
      - (C,H,W)
    """
    out = arr
    k = rotate_k % 4

    if out.ndim == 2:
        if k != 0:
            out = np.rot90(out, k=k, axes=(0, 1))
        if flip_x:
            out = np.flip(out, axis=0)
        if flip_y:
            out = np.flip(out, axis=1)
        return out

    if out.ndim == 3:
        # (C,H,W)
        if k != 0:
            out = np.rot90(out, k=k, axes=(1, 2))
        if flip_x:
            out = np.flip(out, axis=1)
        if flip_y:
            out = np.flip(out, axis=2)
        return out

    raise ValueError(f"apply_bev_transform expects 2D or 3D array, got shape={out.shape}")


def bev_sem_to_rgb(bev_sem: np.ndarray) -> np.ndarray:
    bev = np.clip(bev_sem, 0, len(COLOR_MAP) - 1).astype(np.int32)
    rgb = COLOR_MAP[bev][:, :, :3].astype(np.uint8)
    return rgb


def project_3d_to_bev_sem(
    sem_3d: torch.Tensor,          # (H,W,D) long
    free_id: int = 17,
    direction: str = "low2high",   # "low2high" or "high2low"
) -> torch.Tensor:
    """
    Overwrite along Z:
    init bev=free, then scan z; where non-free => overwrite bev.
    """
    assert sem_3d.ndim == 3
    H, W, D = sem_3d.shape
    bev = torch.full((H, W), free_id, device=sem_3d.device, dtype=torch.long)

    if direction == "low2high":
        z_iter = range(D)
    elif direction == "high2low":
        z_iter = reversed(range(D))
    else:
        raise ValueError(f"Unknown direction: {direction}")

    for z in z_iter:
        layer = sem_3d[:, :, z]
        non_free = (layer != free_id)
        bev[non_free] = layer[non_free]
    return bev


def project_3d_to_bev_sem_any(sem_3d: torch.Tensor, free_id: int = 17) -> torch.Tensor:
    """
    ANY/OR 投影：只要 (x,y) 柱子內任一 z 非 free，就把 BEV 設為該柱子的「第一個非 free」(由低到高)。
    注意：這個版本不處理多類別衝突（同一柱子同時有 road + car 等），只是最簡單 OR。
    """
    assert sem_3d.ndim == 3
    H, W, D = sem_3d.shape
    flat = sem_3d.view(H * W, D)  # (HW, D)

    non_free = (flat != free_id)
    has_any = non_free.any(dim=1)

    bev_flat = torch.full((H * W,), free_id, device=sem_3d.device, dtype=torch.long)
    if has_any.any():
        # 找第一個 True 的位置（由低到高）：argmax 在有 True 時會回傳第一個 1 的 index
        idx = non_free.float().argmax(dim=1)  # (HW,)
        chosen = flat[torch.arange(H * W, device=sem_3d.device), idx]
        bev_flat[has_any] = chosen[has_any]

    return bev_flat.view(H, W)


def project_3d_to_bev_sem_priority_any(
    sem_3d: torch.Tensor,
    free_id: int,
    priority_ids: list,
    fallback_direction: str = "low2high",
) -> torch.Tensor:
    """
    priority_any：只要柱子內出現 priority 類別，就用該類別（按 priority_ids 順序）。
    若都沒有，fallback 用 overwrite(surface view) 投影。
    這比較符合「有車就車」的 footprint 需求，同時避免 vegetation 覆蓋 car。
    """
    assert sem_3d.ndim == 3
    H, W, D = sem_3d.shape
    flat = sem_3d.view(H * W, D)  # (HW, D)

    bev_flat = torch.full((H * W,), free_id, device=sem_3d.device, dtype=torch.long)
    remaining = torch.ones((H * W,), device=sem_3d.device, dtype=torch.bool)

    for cls_id in priority_ids:
        present = (flat == cls_id).any(dim=1)
        choose = present & remaining
        bev_flat[choose] = cls_id
        remaining = remaining & (~present)

    bev = bev_flat.view(H, W)

    # fallback：對 remaining 的柱子用 overwrite(surface) 投影
    if remaining.any():
        bev_fb = project_3d_to_bev_sem(sem_3d, free_id=free_id, direction=fallback_direction)
        bev.view(-1)[remaining] = bev_fb.view(-1)[remaining]

    return bev


def project_mask3d_to_bev(mask_3d: torch.Tensor) -> torch.Tensor:
    """
    (H,W,D) bool -> (H,W) bool：只要任一高度 valid，就視為該格 BEV valid
    """
    assert mask_3d.ndim == 3
    return mask_3d.any(dim=2)


def project_3d_prob_to_bev_prob(
    prob_chwd: torch.Tensor,       # (C,H,W,D), sum over C = 1
    free_id: int = 17,
    occ_thresh: float = 0.01,
    direction: str = "low2high",
) -> torch.Tensor:
    """
    Convert 3D class distribution into BEV per-cell distribution (C,H,W).

    Pick z* per (x,y):
      - occ_prob = 1 - P(free)
      - find topmost z where occ_prob > occ_thresh (low2high)
        (or bottommost for high2low)
      - gather prob[:,x,y,z*] -> BEV prob[:,x,y]
      - if no occupied height: set one-hot free
    """
    assert prob_chwd.ndim == 4
    C, H, W, D = prob_chwd.shape
    device = prob_chwd.device

    prob_free = prob_chwd[free_id]  # (H,W,D)
    occ_prob = 1.0 - prob_free
    mask = occ_prob > occ_thresh  # (H,W,D)

    z_idx = torch.arange(D, device=device).view(1, 1, D).expand(H, W, D)

    if direction == "low2high":
        z_masked = torch.where(mask, z_idx, torch.full_like(z_idx, -1))
        z_star = z_masked.max(dim=2).values  # (H,W), -1 means empty
        empty = (z_star < 0)
        z_star = z_star.clamp(min=0, max=D - 1)
    elif direction == "high2low":
        z_masked = torch.where(mask, z_idx, torch.full_like(z_idx, D))
        z_star = z_masked.min(dim=2).values  # (H,W), D means empty
        empty = (z_star >= D)
        z_star = z_star.clamp(min=0, max=D - 1)
    else:
        raise ValueError(f"Unknown direction: {direction}")

    # gather: (C,H,W,D) -> (C,H,W) at z_star
    prob_hw_d_c = prob_chwd.permute(1, 2, 3, 0).contiguous()  # (H,W,D,C)
    idx = z_star.view(H, W, 1, 1).expand(H, W, 1, C)
    sel = prob_hw_d_c.gather(dim=2, index=idx).squeeze(2)  # (H,W,C)
    bev_prob = sel.permute(2, 0, 1).contiguous()  # (C,H,W)

    if empty.any():
        bev_prob[:, empty] = 0.0
        bev_prob[free_id, empty] = 1.0

    return bev_prob


def try_extract_3d_logits_or_prob(
    result_dict: Dict[str, Any],
    spatial_shape: Tuple[int, int, int],
    num_classes: int,
    b_idx: int,
    prefer_key: str = "",
) -> Optional[torch.Tensor]:
    """
    Try to extract a 3D tensor and normalize to (C,H,W,D) for this sample.
    Return None if not found.
    """
    H, W, D = spatial_shape

    candidates = []
    if prefer_key:
        candidates.append(prefer_key)
    candidates += [
        # ✅ NEW: GaussianFormer 常見輸出（你的 log 已驗證）
        "pred_occ",
        # 原本 candidates
        "final_logits", "final_logit", "occ_logits", "occ_logit", "logits", "logit",
        "final_probs", "final_prob", "occ_probs", "occ_prob", "probs", "prob"
    ]

    found = None
    for k in candidates:
        if k in result_dict and isinstance(result_dict[k], torch.Tensor):
            found = result_dict[k]
            break
        if k in result_dict and isinstance(result_dict[k], (list, tuple)) and len(result_dict[k]) > 0:
            if isinstance(result_dict[k][0], torch.Tensor):
                found = result_dict[k]
                break

    if found is None:
        return None

    # ---------------------------
    # Handle list/tuple:
    #   Case A: per-sample list  (len == batch_size), each item is per-sample tensor
    #   Case B: multi-stage list (len small, e.g., [stage1, stage2...]), each item is batched tensor
    #
    # We try A first (as your original code intended), if fails, fallback to B.
    # ---------------------------
    if isinstance(found, (list, tuple)):
        # Try Case A: per-sample list (use found[b_idx])
        if len(found) > b_idx:
            tA = found[b_idx]
            if torch.is_tensor(tA):
                # per-sample shapes
                if tA.ndim == 4 and tA.shape[0] == num_classes and tA.shape[1:] == (H, W, D):
                    return tA
                if tA.ndim == 2 and tA.shape[0] == H * W * D and tA.shape[1] == num_classes:
                    return tA.transpose(0, 1).contiguous().view(num_classes, H, W, D)
                if tA.ndim == 2 and tA.shape[1] == H * W * D and tA.shape[0] == num_classes:
                    return tA.contiguous().view(num_classes, H, W, D)

        # Fallback Case B: multi-stage list -> pick last tensor and treat as batched
        t = found[-1]
        if not torch.is_tensor(t):
            return None
    else:
        t = found

    # ---------------------------
    # Batched tensors parsing
    # ---------------------------

    # 1) (B,C,H,W,D)
    if t.ndim == 5 and t.shape[0] > b_idx and t.shape[1] == num_classes and tuple(t.shape[2:]) == (H, W, D):
        return t[b_idx]

    # 2) (B,H,W,D,C)
    if t.ndim == 5 and t.shape[0] > b_idx and t.shape[-1] == num_classes and tuple(t.shape[1:4]) == (H, W, D):
        return t[b_idx].permute(3, 0, 1, 2).contiguous()

    # 3) (B,N,C)
    if t.ndim == 3 and t.shape[0] > b_idx and t.shape[-1] == num_classes:
        N = H * W * D
        if t.shape[1] == N:
            return t[b_idx].transpose(0, 1).contiguous().view(num_classes, H, W, D)

    # 4) (B,C,N)
    if t.ndim == 3 and t.shape[0] > b_idx and t.shape[1] == num_classes:
        N = H * W * D
        if t.shape[2] == N:
            return t[b_idx].contiguous().view(num_classes, H, W, D)

    return None


def save_bev_prob(path: str, bev_prob_chw_fp16: np.ndarray, fmt: str = "npz", compress: bool = True):
    ensure_dir(osp.dirname(path))
    if fmt == "npy":
        np.save(path, bev_prob_chw_fp16)
    elif fmt == "npz":
        if compress:
            np.savez_compressed(path, prob=bev_prob_chw_fp16)
        else:
            np.savez(path, prob=bev_prob_chw_fp16)
    else:
        raise ValueError(f"Unknown bev prob format: {fmt}")


@torch.no_grad()
def run_split(
    loader,
    split_name: str,
    my_model,
    logger,
    local_rank: int,
    distributed: bool,
    args,
    spatial_shape: Tuple[int, int, int],
):
    if loader is None:
        if local_rank == 0:
            logger.info(f"[SKIP] {split_name}: loader is None")
        return

    H, W, D = spatial_shape
    free_id = args.free_id
    num_classes = args.num_classes

    # split output dirs
    dump_bev_dir = osp.join(args.dump_bev_dir, split_name) if args.dump_bev_dir else ""
    dump_bev_vis_dir = osp.join(args.dump_bev_vis_dir, split_name) if args.dump_bev_vis_dir else ""
    dump_occ3d_dir = osp.join(args.dump_occ3d_dir, split_name) if args.dump_occ3d_dir else ""
    dump_3d_dir = osp.join(args.dump_3d_dir, split_name) if args.dump_3d_dir else ""
    dump_bev_prob_dir = osp.join(args.dump_bev_prob_dir, split_name) if args.dump_bev_prob_dir else ""

    # GT BEV outputs
    dump_gt_bev_dir = osp.join(args.dump_gt_bev_dir, split_name) if args.dump_gt_bev_dir else ""
    dump_gt_bev_vis_dir = osp.join(args.dump_gt_bev_vis_dir, split_name) if args.dump_gt_bev_vis_dir else ""
    dump_gt_bev_mask_vis_dir = osp.join(args.dump_gt_bev_mask_vis_dir, split_name) if args.dump_gt_bev_mask_vis_dir else ""

    # mkdir
    ensure_dir(dump_bev_dir)
    ensure_dir(dump_bev_vis_dir)
    ensure_dir(dump_occ3d_dir)
    ensure_dir(dump_3d_dir)
    ensure_dir(dump_bev_prob_dir)
    ensure_dir(dump_gt_bev_dir)
    ensure_dir(dump_gt_bev_vis_dir)
    ensure_dir(dump_gt_bev_mask_vis_dir)

    if local_rank == 0:
        try:
            ds_len = len(loader.dataset)
        except Exception:
            ds_len = -1
        logger.info(
            f"[RUN] split={split_name}, dataset_len={ds_len}, "
            f"pred_occ3d={dump_occ3d_dir}, pred_bev={dump_bev_dir}, pred_bev_prob={dump_bev_prob_dir}, "
            f"gt_bev={dump_gt_bev_dir}"
        )

    # metric (optional sanity)
    miou_metric = None
    if not args.no_metric:
        from misc.metric_util import MeanIoU
        miou_metric = MeanIoU(
            list(range(1, 17)),
            17,
            ['barrier', 'bicycle', 'bus', 'car', 'construction_vehicle',
             'motorcycle', 'pedestrian', 'traffic_cone', 'trailer', 'truck',
             'driveable_surface', 'other_flat', 'sidewalk', 'terrain', 'manmade',
             'vegetation'],
            True, 17, filter_minmax=False)
        miou_metric.reset()

    rotate_k = args.bev_rotate_k
    flip_x = args.bev_flip_x
    flip_y = args.bev_flip_y

    # pre-parse priority ids (for bev_sem_mode=priority_any)
    priority_ids = None
    if getattr(args, 'bev_sem_mode', 'overwrite') == 'priority_any':
        try:
            priority_ids = [int(x) for x in args.bev_priority_ids.split(',') if x.strip() != '']
        except Exception as e:
            raise ValueError(f'Invalid --bev-priority-ids: {args.bev_priority_ids}') from e

    my_model.eval()
    os.environ['eval'] = 'true'

    t0 = time.time()
    for i_iter, data in enumerate(loader):
        if args.max_samples > 0 and i_iter >= args.max_samples:
            break

        # move tensors to GPU
        for k in list(data.keys()):
            if isinstance(data[k], torch.Tensor):
                data[k] = data[k].cuda(non_blocking=True)

        input_imgs = data.pop('img')

        # forward
        if args.amp:
            with torch.cuda.amp.autocast(dtype=torch.float16):
                result_dict = my_model(imgs=input_imgs, metas=data)
        else:
            result_dict = my_model(imgs=input_imgs, metas=data)

        if args.debug_keys and local_rank == 0 and i_iter == 0:
            ks = list(result_dict.keys())
            logger.info(f"[DEBUG] result_dict.keys(): {ks}")
            for k in ks:
                v = result_dict[k]
                if torch.is_tensor(v):
                    logger.info(f"[DEBUG] {k}: tensor shape={tuple(v.shape)} dtype={v.dtype} device={v.device}")
                elif isinstance(v, (list, tuple)) and len(v) > 0 and torch.is_tensor(v[0]):
                    logger.info(f"[DEBUG] {k}: list[{len(v)}] of tensor, first shape={tuple(v[0].shape)} dtype={v[0].dtype}")

        if 'final_occ' not in result_dict:
            if local_rank == 0 and (i_iter % args.print_freq == 0):
                logger.info(f"[WARN] split={split_name} iter={i_iter}: no final_occ. keys={list(result_dict.keys())[:30]}")
            continue

        final_occ = result_dict['final_occ']
        batch_size = len(final_occ) if isinstance(final_occ, (list, tuple)) else (final_occ.shape[0] if torch.is_tensor(final_occ) else 0)

        for b_idx in range(batch_size):
            name = get_sample_name(data, b_idx, i_iter)

            # skip existing (based on pred BEV semantic)
            if args.skip_existing and dump_bev_dir:
                bev_path = osp.join(dump_bev_dir, f"{name}_bev_sem.npy")
                if osp.exists(bev_path):
                    continue

            pred_occ_1d = final_occ[b_idx].long() if isinstance(final_occ, (list, tuple)) else final_occ[b_idx].long()

            # reshape to (H,W,D)
            try:
                sem_3d = pred_occ_1d.view(H, W, D)
            except Exception:
                if local_rank == 0 and (i_iter % args.print_freq == 0):
                    logger.info(f"[WARN] split={split_name} iter={i_iter} b={b_idx}: cannot view final_occ into ({H},{W},{D}), numel={pred_occ_1d.numel()}")
                continue

            # occ mask: unobserved -> free
            if args.use_occ_mask and ('occ_mask' in result_dict):
                occ_mask = result_dict['occ_mask'][b_idx]
                try:
                    if occ_mask.numel() == H * W * D:
                        mask_3d = occ_mask.view(H, W, D).bool()
                    else:
                        mask_3d = occ_mask.flatten().view(H, W, D).bool()
                    sem_3d = torch.where(mask_3d, sem_3d, torch.full_like(sem_3d, free_id))
                except Exception:
                    pass

            # metric update (if GT exists)
            if miou_metric is not None and ('sampled_label' in result_dict) and ('occ_mask' in result_dict):
                gt_occ = result_dict['sampled_label'][b_idx]
                occ_mask_flat = result_dict['occ_mask'][b_idx].flatten()
                miou_metric._after_step(pred_occ_1d, gt_occ, occ_mask_flat)

            # -------------------------
            # (A) Dump Pred 3D voxel semantic (uint8 H,W,D)
            # -------------------------
            if dump_occ3d_dir:
                occ3d_np = sem_3d.detach().cpu().numpy().astype(np.uint8)
                np.save(osp.join(dump_occ3d_dir, f"{name}_occ3d_sem.npy"), occ3d_np)

            # -------------------------
            # (B) Pred BEV semantic (uint8 H,W)
            # -------------------------
            # BEV semantic projection (mode switch)
            if args.bev_sem_mode == "overwrite":
                bev_sem_t = project_3d_to_bev_sem(
                    sem_3d=sem_3d,
                    free_id=free_id,
                    direction=args.bev_scan_direction
                )
            elif args.bev_sem_mode == "any":
                bev_sem_t = project_3d_to_bev_sem_any(sem_3d=sem_3d, free_id=free_id)
            elif args.bev_sem_mode == "priority_any":
                bev_sem_t = project_3d_to_bev_sem_priority_any(
                    sem_3d=sem_3d,
                    free_id=free_id,
                    priority_ids=priority_ids if priority_ids is not None else [],
                    fallback_direction=args.bev_scan_direction
                )
            else:
                raise ValueError(f"Unknown --bev-sem-mode: {args.bev_sem_mode}")
            bev_sem_np = bev_sem_t.detach().cpu().numpy().astype(np.uint8)
            bev_sem_np = apply_bev_transform(bev_sem_np, rotate_k=rotate_k, flip_x=flip_x, flip_y=flip_y)

            if dump_bev_dir:
                np.save(osp.join(dump_bev_dir, f"{name}_bev_sem.npy"), bev_sem_np)

            if dump_bev_vis_dir:
                import cv2
                rgb = bev_sem_to_rgb(bev_sem_np)
                if args.vis_scale > 1:
                    rgb = cv2.resize(
                        rgb,
                        (rgb.shape[1] * args.vis_scale, rgb.shape[0] * args.vis_scale),
                        interpolation=cv2.INTER_NEAREST
                    )
                cv2.imwrite(osp.join(dump_bev_vis_dir, f"{name}_bev_sem.png"), rgb[..., ::-1])

            # -------------------------
            # (B-GT) GT BEV semantic (uint8 H,W) + optional png
            # -------------------------
            if (dump_gt_bev_dir or dump_gt_bev_vis_dir) and ('sampled_label' in result_dict):
                gt_1d = result_dict['sampled_label'][b_idx].long()

                try:
                    gt_3d = gt_1d.view(H, W, D)
                except Exception:
                    gt_3d = gt_1d.flatten()
                    if gt_3d.numel() == H * W * D:
                        gt_3d = gt_3d.view(H, W, D)
                    else:
                        gt_3d = None

                if gt_3d is not None:
                    # occ_mask: (optional) unobserved -> free, and (optional) dump GT valid coverage BEV
                    mask_3d = None
                    if 'occ_mask' in result_dict:
                        occ_mask = result_dict['occ_mask'][b_idx]
                        try:
                            if occ_mask.numel() == H * W * D:
                                mask_3d = occ_mask.view(H, W, D).bool()
                            else:
                                mask_3d = occ_mask.flatten().view(H, W, D).bool()
                        except Exception:
                            mask_3d = None

                    # dump GT valid mask BEV (png) for debugging BEV alignment / GT fragmentation
                    if dump_gt_bev_mask_vis_dir and (mask_3d is not None):
                        import cv2
                        bev_valid_t = project_mask3d_to_bev(mask_3d)  # (H,W) bool
                        bev_valid = bev_valid_t.detach().cpu().numpy().astype(np.uint8) * 255
                        bev_valid = apply_bev_transform(bev_valid, rotate_k=rotate_k, flip_x=flip_x, flip_y=flip_y)
                        outp = osp.join(dump_gt_bev_mask_vis_dir, f"{name}_gt_bev_valid.png")
                        cv2.imwrite(outp, bev_valid)

                    if args.use_occ_mask and (mask_3d is not None):
                        gt_3d = torch.where(mask_3d, gt_3d, torch.full_like(gt_3d, free_id))

                    # GT BEV semantic projection (same mode as pred; for alignment check)
                    if args.bev_sem_mode == "overwrite":
                        gt_bev_t = project_3d_to_bev_sem(
                            sem_3d=gt_3d,
                            free_id=free_id,
                            direction=args.bev_scan_direction
                        )
                    elif args.bev_sem_mode == "any":
                        gt_bev_t = project_3d_to_bev_sem_any(sem_3d=gt_3d, free_id=free_id)
                    elif args.bev_sem_mode == "priority_any":
                        gt_bev_t = project_3d_to_bev_sem_priority_any(
                            sem_3d=gt_3d,
                            free_id=free_id,
                            priority_ids=priority_ids if priority_ids is not None else [],
                            fallback_direction=args.bev_scan_direction
                        )
                    else:
                        raise ValueError(f"Unknown --bev-sem-mode: {args.bev_sem_mode}")

                    gt_bev_np = gt_bev_t.detach().cpu().numpy().astype(np.uint8)
                    gt_bev_np = apply_bev_transform(gt_bev_np, rotate_k=rotate_k, flip_x=flip_x, flip_y=flip_y)

                    if dump_gt_bev_dir:
                        np.save(osp.join(dump_gt_bev_dir, f"{name}_gt_bev_sem.npy"), gt_bev_np)

                    if dump_gt_bev_vis_dir:
                        import cv2
                        rgb = bev_sem_to_rgb(gt_bev_np)
                        if args.vis_scale > 1:
                            rgb = cv2.resize(
                                rgb,
                                (rgb.shape[1] * args.vis_scale, rgb.shape[0] * args.vis_scale),
                                interpolation=cv2.INTER_NEAREST
                            )
                        cv2.imwrite(osp.join(dump_gt_bev_vis_dir, f"{name}_gt_bev_sem.png"), rgb[..., ::-1])

            # -------------------------
            # (NEW) (B2) Pred BEV prob distribution (fp16 C,H,W)
            # -------------------------
            if dump_bev_prob_dir:
                # 1) try get 3D logits/prob
                t_chwd = try_extract_3d_logits_or_prob(
                    result_dict=result_dict,
                    spatial_shape=spatial_shape,
                    num_classes=num_classes,
                    b_idx=b_idx,
                    prefer_key=args.bev_prob_key if args.bev_prob_key else args.dump_3d_key
                )

                if t_chwd is None:
                    # fallback: one-hot from BEV semantic (NOT true soft)
                    onehot = torch.nn.functional.one_hot(
                        bev_sem_t.clamp(min=0, max=num_classes - 1).long(),
                        num_classes=num_classes
                    ).permute(2, 0, 1).contiguous().float()  # (C,H,W)
                    bev_prob_chw = onehot
                    if local_rank == 0 and (i_iter % args.print_freq == 0) and (b_idx == 0):
                        logger.info(f"[WARN] split={split_name} iter={i_iter}: cannot find 3D logits/prob for BEV prob. fallback=onehot(bev_sem).")
                else:
                    # 2) convert to prob (C,H,W,D)
                    if args.bev_prob_type == "logits":
                        prob_chwd = torch.softmax(t_chwd.float(), dim=0)
                    elif args.bev_prob_type == "prob":
                        prob_chwd = t_chwd.float()
                        s = prob_chwd.sum(dim=0, keepdim=True).clamp(min=1e-6)
                        prob_chwd = prob_chwd / s
                    else:
                        raise ValueError(f"Unknown --bev-prob-type: {args.bev_prob_type}")

                    # 3) project to BEV prob (C,H,W)
                    bev_prob_chw = project_3d_prob_to_bev_prob(
                        prob_chwd=prob_chwd,
                        free_id=free_id,
                        occ_thresh=args.bev_prob_occ_thresh,
                        direction=args.bev_scan_direction
                    )

                bev_prob_np = bev_prob_chw.detach().cpu().numpy().astype(np.float16)  # (C,H,W)
                bev_prob_np = apply_bev_transform(bev_prob_np, rotate_k=rotate_k, flip_x=flip_x, flip_y=flip_y)

                if args.bev_prob_format == "npy":
                    out_path = osp.join(dump_bev_prob_dir, f"{name}_bev_prob_fp16.npy")
                    save_bev_prob(out_path, bev_prob_np, fmt="npy", compress=False)
                else:
                    out_path = osp.join(dump_bev_prob_dir, f"{name}_bev_prob_fp16.npz")
                    save_bev_prob(out_path, bev_prob_np, fmt="npz", compress=args.bev_prob_compress)

            # -------------------------
            # (C) Optional: dump 3D distill targets (VERY LARGE)
            # -------------------------
            if dump_3d_dir:
                t_chwd = try_extract_3d_logits_or_prob(
                    result_dict=result_dict,
                    spatial_shape=spatial_shape,
                    num_classes=num_classes,
                    b_idx=b_idx,
                    prefer_key=args.dump_3d_key
                )

                if t_chwd is None:
                    if args.dump_3d_type == "hard_onehot":
                        onehot = torch.nn.functional.one_hot(
                            sem_3d.clamp(min=0, max=num_classes - 1).long(),
                            num_classes=num_classes
                        ).permute(3, 0, 1, 2).contiguous().float()  # (C,H,W,D)
                        arr = onehot.cpu().numpy().astype(np.float16)
                        np.save(osp.join(dump_3d_dir, f"{name}_3d_prob_hard_onehot.npy"), arr)
                    else:
                        if local_rank == 0 and (i_iter % args.print_freq == 0) and (b_idx == 0):
                            logger.info(
                                f"[WARN] split={split_name} iter={i_iter}: cannot find 3D logits/prob. "
                                f"keys={list(result_dict.keys())[:30]}. "
                                f"Use --dump-3d-type hard_onehot or --dump-3d-key."
                            )
                else:
                    if args.dump_3d_type == "logits":
                        arr = t_chwd.detach().cpu().numpy().astype(np.float16)
                        if args.dump_3d_compress:
                            np.savez_compressed(osp.join(dump_3d_dir, f"{name}_3d_logits_fp16.npz"), logits=arr)
                        else:
                            np.save(osp.join(dump_3d_dir, f"{name}_3d_logits_fp16.npy"), arr)

                    elif args.dump_3d_type == "prob":
                        prob = torch.softmax(t_chwd.float(), dim=0)
                        arr = prob.detach().cpu().numpy().astype(np.float16)
                        if args.dump_3d_compress:
                            np.savez_compressed(osp.join(dump_3d_dir, f"{name}_3d_prob_fp16.npz"), prob=arr)
                        else:
                            np.save(osp.join(dump_3d_dir, f"{name}_3d_prob_fp16.npy"), arr)

                    elif args.dump_3d_type == "hard_onehot":
                        hard = torch.argmax(t_chwd, dim=0).long()
                        onehot = torch.nn.functional.one_hot(
                            hard.clamp(min=0, max=num_classes - 1),
                            num_classes=num_classes
                        ).permute(3, 0, 1, 2).contiguous().float()
                        arr = onehot.detach().cpu().numpy().astype(np.float16)
                        np.save(osp.join(dump_3d_dir, f"{name}_3d_prob_hard_onehot.npy"), arr)
                    else:
                        raise ValueError(f"Unknown --dump-3d-type: {args.dump_3d_type}")

        if local_rank == 0 and (i_iter % args.print_freq == 0):
            dt = time.time() - t0
            logger.info(f"[{split_name}] iter={i_iter:06d} elapsed={dt/60:.1f}min")

    if miou_metric is not None:
        miou, iou2 = miou_metric._after_epoch()
        if local_rank == 0:
            logger.info(f"[{split_name}] mIoU={miou}, iou2={iou2}")


def main(local_rank, args):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA not available. This eval.py expects GPU for GaussianFormer inference.")

    set_random_seed(args.seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True

    cfg = Config.fromfile(args.py_config)
    cfg.work_dir = args.work_dir

    # (optional) force train loader no shuffle for deterministic dumps
    if args.force_no_shuffle:
        try:
            if isinstance(cfg.train_loader, dict) and 'shuffle' in cfg.train_loader:
                cfg.train_loader['shuffle'] = False
        except Exception:
            pass

    # init DDP
    if args.gpus > 1:
        distributed = True
        ip = os.environ.get("MASTER_ADDR", "127.0.0.1")
        port = os.environ.get("MASTER_PORT", "20507")
        hosts = int(os.environ.get("WORLD_SIZE", 1))
        rank = int(os.environ.get("RANK", 0))
        gpus = torch.cuda.device_count()

        dist.init_process_group(
            backend="nccl",
            init_method=f"tcp://{ip}:{port}",
            world_size=hosts * gpus,
            rank=rank * gpus + local_rank
        )

        world_size = dist.get_world_size()
        cfg.gpu_ids = range(world_size)
        torch.cuda.set_device(local_rank)

        if local_rank != 0:
            import builtins
            builtins.print = pass_print
    else:
        distributed = False

    # logger
    timestamp = time.strftime('%Y%m%d_%H%M%S', time.localtime())
    log_file = osp.join(args.work_dir, f'{timestamp}.log')
    logger = MMLogger('selfocc', log_file=log_file)
    MMLogger._instance_dict['selfocc'] = logger
    logger.info(f'Config:\n{cfg.pretty_text}')

    # output dirs root
    if local_rank == 0:
        ensure_dir(args.dump_bev_dir)
        ensure_dir(args.dump_bev_vis_dir)
        ensure_dir(args.dump_occ3d_dir)
        ensure_dir(args.dump_3d_dir)
        ensure_dir(args.dump_bev_prob_dir)
        ensure_dir(args.dump_gt_bev_dir)
        ensure_dir(args.dump_gt_bev_vis_dir)
        ensure_dir(args.dump_gt_bev_mask_vis_dir)

    # build model
    import model  # noqa: F401
    from dataset import get_dataloader

    my_model = build_segmentor(cfg.model)
    my_model.init_weights()

    if distributed:
        if cfg.get('syncBN', True):
            my_model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(my_model)
            logger.info('converted sync bn.')
        find_unused_parameters = cfg.get('find_unused_parameters', False)
        my_model = torch.nn.parallel.DistributedDataParallel(
            my_model.cuda(),
            device_ids=[torch.cuda.current_device()],
            broadcast_buffers=False,
            find_unused_parameters=find_unused_parameters
        )
        raw_model = my_model.module
    else:
        my_model = my_model.cuda()
        raw_model = my_model

    logger.info('done ddp model')

    # dataloader (IMPORTANT: val_only=False to get both)
    train_loader, val_loader = get_dataloader(
        cfg.train_dataset_config,
        cfg.val_dataset_config,
        cfg.train_loader,
        cfg.val_loader,
        dist=distributed,
        val_only=False
    )

    if local_rank == 0:
        try:
            logger.info(f"len(train_dataset)={len(train_loader.dataset) if train_loader else -1}")
            logger.info(f"len(val_dataset)={len(val_loader.dataset) if val_loader else -1}")
        except Exception:
            pass

    # load checkpoint
    cfg.resume_from = ''
    if osp.exists(osp.join(args.work_dir, 'latest.pth')):
        cfg.resume_from = osp.join(args.work_dir, 'latest.pth')
    if args.resume_from:
        cfg.resume_from = args.resume_from

    logger.info('resume from: ' + cfg.resume_from)

    if cfg.resume_from and osp.exists(cfg.resume_from):
        ckpt = torch.load(cfg.resume_from, map_location='cpu')
        raw_model.load_state_dict(ckpt.get("state_dict", ckpt), strict=True)
        logger.info('successfully resumed.')
    elif getattr(cfg, "load_from", None):
        ckpt = torch.load(cfg.load_from, map_location='cpu')
        state_dict = ckpt['state_dict'] if 'state_dict' in ckpt else ckpt
        try:
            logger.info(str(raw_model.load_state_dict(state_dict, strict=False)))
        except Exception:
            from misc.checkpoint_util import refine_load_from_sd
            logger.info(str(raw_model.load_state_dict(refine_load_from_sd(state_dict), strict=False)))
    else:
        raise RuntimeError("No checkpoint specified. Use --resume-from.")

    spatial_shape = parse_spatial_shape(args.spatial_shape)

    # run requested splits
    splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    for sp in splits:
        if sp == "train":
            run_split(train_loader, "train", my_model, logger, local_rank, distributed, args, spatial_shape)
        elif sp in ("val", "eval"):
            run_split(val_loader, "val", my_model, logger, local_rank, distributed, args, spatial_shape)
        else:
            if local_rank == 0:
                logger.info(f"[WARN] Unknown split={sp}, skip.")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Dump teacher outputs: pred 3D/BEV + pred BEV prob + GT BEV')

    parser.add_argument('--py-config', default='config/prob/nuscenes_gs25600.py')
    parser.add_argument('--work-dir', type=str, default='./out/dump_teacher')
    parser.add_argument('--resume-from', type=str, required=True)
    parser.add_argument('--seed', type=int, default=42)

    # splits
    parser.add_argument('--splits', type=str, default='train,val', help='comma-separated: train,val (val==eval)')

    # Spatial & label settings
    parser.add_argument('--spatial-shape', type=str, default='200,200,16', help='H,W,D for occupancy grid')
    parser.add_argument('--num-classes', type=int, default=18, help='semantic classes including free')
    parser.add_argument('--free-id', type=int, default=17, help='free/empty label id')
    parser.add_argument('--use-occ-mask', action='store_true', default=True, help='unobserved -> free before BEV projection')

    # BEV projection
    parser.add_argument('--bev-scan-direction', type=str, default='low2high', choices=['low2high', 'high2low'])

    parser.add_argument('--bev-sem-mode', type=str, default='overwrite', choices=['overwrite', 'any', 'priority_any'],
                        help='BEV semantic projection mode: overwrite(surface), any(OR), priority_any(footprint with priority)')
    parser.add_argument('--bev-priority-ids', type=str, default='4,10,3,9,5,6,2,7,8,1',
                        help='class id priority list for priority_any, comma-separated')

    # Output dirs (root; will auto create train/ val subfolders)
    parser.add_argument('--dump-occ3d-dir', type=str, default='', help='save pred 3D voxel semantic labels as .npy (uint8)')
    parser.add_argument('--dump-bev-dir', type=str, default='', help='save pred BEV semantic labels as .npy (uint8)')
    parser.add_argument('--dump-bev-vis-dir', type=str, default='', help='save pred BEV semantic visualization .png')
    parser.add_argument('--vis-scale', type=int, default=4, help='png upsample factor (nearest)')

    # GT BEV outputs (for alignment)
    parser.add_argument('--dump-gt-bev-dir', type=str, default='', help='save GT BEV semantic labels as .npy (uint8)')
    parser.add_argument('--dump-gt-bev-vis-dir', type=str, default='', help='save GT BEV semantic visualization .png')
    parser.add_argument('--dump-gt-bev-mask-vis-dir', type=str, default='', help='save GT occ_mask coverage BEV visualization .png (debug alignment)')

    # NEW: Pred BEV prob outputs
    parser.add_argument('--dump-bev-prob-dir', type=str, default='', help='save pred BEV prob distribution (C,H,W) fp16')
    parser.add_argument('--bev-prob-type', type=str, default='logits', choices=['logits', 'prob'], help='3D source tensor is logits or prob')
    parser.add_argument('--bev-prob-key', type=str, default='', help='force pick result_dict[key] as 3D logits/prob for BEV prob')
    parser.add_argument('--bev-prob-occ-thresh', type=float, default=0.01, help='occ_prob=1-P(free) threshold to pick z*')
    parser.add_argument('--bev-prob-format', type=str, default='npz', choices=['npy', 'npz'])
    parser.add_argument('--bev-prob-compress', action='store_true', default=True, help='npz compression')

    # optional BEV alignment transforms
    parser.add_argument('--bev-rotate-k', type=int, default=0, help='np.rot90 k times (0/1/2/3)')
    parser.add_argument('--bev-flip-x', action='store_true', default=False)
    parser.add_argument('--bev-flip-y', action='store_true', default=False)

    # Optional: dump 3D distill targets (VERY LARGE)
    parser.add_argument('--dump-3d-dir', type=str, default='', help='save 3D logits/prob for distillation (VERY LARGE)')
    parser.add_argument('--dump-3d-type', type=str, default='prob', choices=['logits', 'prob', 'hard_onehot'])
    parser.add_argument('--dump-3d-key', type=str, default='', help='force pick result_dict[key] as 3D logits/prob')
    parser.add_argument('--dump-3d-compress', action='store_true', default=True, help='use np.savez_compressed for 3D (recommended)')

    # Control
    parser.add_argument('--max-samples', type=int, default=-1, help='debug: limit iters per split, -1 means full')
    parser.add_argument('--skip-existing', action='store_true', default=False, help='skip if pred BEV semantic file already exists')
    parser.add_argument('--no-metric', action='store_true', default=False, help='disable mIoU computation')
    parser.add_argument('--print-freq', type=int, default=50)
    parser.add_argument('--amp', action='store_true', default=False, help='use fp16 autocast to reduce memory')
    parser.add_argument('--force-no-shuffle', action='store_true', default=True, help='try to disable train loader shuffle for deterministic dump')
    parser.add_argument('--debug-keys', action='store_true', default=False, help='print result_dict.keys() at first iter (rank0)')

    args = parser.parse_args()

    ngpus = torch.cuda.device_count()
    args.gpus = ngpus
    print(args)

    if ngpus > 1:
        torch.multiprocessing.spawn(main, args=(args,), nprocs=args.gpus)
    else:
        main(0, args)
