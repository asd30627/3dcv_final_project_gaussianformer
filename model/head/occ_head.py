# model/occ_head.py
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class MaskedCrossEntropyLoss(nn.Module):
    """
    簡化版 CE loss：
      - 支援 class_weights
      - 支援 mask (0/1 或 bool)，只對 mask=1 的 voxel 計算 loss
    """

    def __init__(self, class_weights=None):
        super().__init__()
        if class_weights is not None:
            class_weights = torch.as_tensor(class_weights, dtype=torch.float32)
            self.register_buffer("class_weights", class_weights)
        else:
            self.class_weights = None

    def forward(self, logits, target, mask=None):
        """
        Args:
            logits: (..., C)
            target: (...,)  int64
            mask:   (...,)  0/1 or bool，若為 None 則全用

        Returns:
            scalar loss
        """
        num_classes = logits.shape[-1]
        logits = logits.view(-1, num_classes)
        target = target.view(-1)

        if mask is not None:
            mask = mask.view(-1).bool()
            if mask.sum() == 0:
                # 沒有有效 voxel，避免 NaN
                return logits.new_tensor(0.0)
            logits = logits[mask]
            target = target[mask]

        weight = self.class_weights if hasattr(self, "class_weights") else None
        loss = F.cross_entropy(logits, target, weight=weight, reduction="mean")
        return loss

# 接續 model/occ_head.py 內

# 跟原始 FlashOcc 一樣的 class frequency，可用來做 class-balance
nusc_class_frequencies = np.array([
    944004,
    1897170,
    152386,
    2391677,
    16957802,
    724139,
    189027,
    2074468,
    413451,
    2384460,
    5916653,
    175883646,
    4275424,
    51393615,
    61411620,
    105975596,
    116424404,
    1892500630
])


class BEVOccHead2D(nn.Module):
    """
    純 PyTorch 版的 BEVOCCHead2D（2D BEV head，輸出 3D occupancy）

    Input:
        img_feats: [B, C_in=256, Dy, Dx]  # Dy=200, Dx=200

    Internal:
        final_conv: Conv2d(C_in -> out_dim)
        MLP per voxel: out_dim -> 2*out_dim -> Dz * num_classes

    Output:
        occ_pred: [B, Dx, Dy, Dz, num_classes]
    """

    def __init__(
        self,
        in_dim: int = 256,
        out_dim: int = 256,
        Dz: int = 16,
        num_classes: int = 18,
        use_predicter: bool = True,
        use_mask: bool = True,
        class_balance: bool = False,
        class_frequencies=None,
    ):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.Dz = Dz
        self.num_classes = num_classes
        self.use_predicter = use_predicter
        self.use_mask = use_mask
        self.class_balance = class_balance

        # Conv2d: [B, C_in, Dy, Dx] -> [B, out_channels, Dy, Dx]
        out_channels = out_dim if use_predicter else (num_classes * Dz)

        self.final_conv = nn.Conv2d(
            in_dim,
            out_channels,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=True,
        )

        # MLP per voxel: out_dim -> 2*out_dim -> Dz*num_classes
        if use_predicter:
            self.predicter = nn.Sequential(
                nn.Linear(out_dim, out_dim * 2),
                nn.Softplus(),
                nn.Linear(out_dim * 2, num_classes * Dz),
            )

        # class weights
        if class_balance:
            if class_frequencies is None:
                class_frequencies = nusc_class_frequencies[:num_classes]
            class_weights = 1.0 / np.log(class_frequencies + 0.001)
        else:
            class_weights = None

        self.ce_loss = MaskedCrossEntropyLoss(class_weights=class_weights)

    # -------- forward: 產生 occupancy logits --------
    def forward(self, img_feats: torch.Tensor) -> torch.Tensor:
        """
        Args:
            img_feats: [B, C_in, Dy, Dx]  (注意 FlashOcc 把 Dy 當 y, Dx 當 x)

        Returns:
            occ_pred: [B, Dx, Dy, Dz, num_classes]
        """
        B, C, Dy, Dx = img_feats.shape

        x = self.final_conv(img_feats)  # [B, out_channels, Dy, Dx]

        # 跟原始實作一樣： (B, C, Dy, Dx) -> (B, Dx, Dy, C)
        x = x.permute(0, 3, 2, 1).contiguous()  # [B, Dx, Dy, out_dim or Dz*n_cls]

        if self.use_predicter:
            # MLP per voxel
            # 先展成 [B*Dx*Dy, out_dim]
            x_flat = x.view(B * Dx * Dy, self.out_dim)
            x_flat = self.predicter(x_flat)  # [B*Dx*Dy, Dz*num_classes]
            x_flat = x_flat.view(B, Dx, Dy, self.Dz, self.num_classes)
            occ_pred = x_flat
        else:
            # 直接把 channel reshape 成 (Dz, num_classes)
            x = x.view(B, Dx, Dy, self.Dz, self.num_classes)
            occ_pred = x

        return occ_pred

    # -------- loss: voxel-wise CE + 可選 mask --------
    def loss(
        self,
        occ_pred: torch.Tensor,
        voxel_semantics: torch.Tensor,
        mask_camera: torch.Tensor = None,
    ):
        """
        Args:
            occ_pred:        [B, Dx, Dy, Dz, num_classes]
            voxel_semantics: [B, Dx, Dy, Dz]  (long)
            mask_camera:     [B, Dx, Dy, Dz]  (0/1 or bool), 若為 None 則全用

        Returns:
            dict(loss_occ=...)
        """
        voxel_semantics = voxel_semantics.long()

        B, Dx, Dy, Dz, C = occ_pred.shape
        assert Dz == self.Dz, f"Dz mismatch: head Dz={self.Dz}, got {Dz}"
        assert C == self.num_classes, f"num_classes mismatch: head={self.num_classes}, got {C}"

        logits = occ_pred.reshape(B * Dx * Dy * Dz, C)
        target = voxel_semantics.reshape(-1)

        if self.use_mask and (mask_camera is not None):
            mask = mask_camera.reshape(-1)
        else:
            mask = None

        loss_occ = self.ce_loss(logits, target, mask)
        return {"loss_occ": loss_occ}
