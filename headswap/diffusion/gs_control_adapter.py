"""37-Channel 3DGS-to-Diffusion Conditioning Adapter (`GSControlAdapter`).

Projects OMG-Avatar's 32-dimensional neural Gaussian feature field together with
its rendered 3D geometry buffers:
    `[gs_features_32d (32), alpha_3dgs (1), depth_3dgs (1), normal_3dgs (3)]` -> 37 channels
directly into multi-scale residual tensors matching Stable Diffusion 1.5 UNet's
12 `down_block_res_samples` + `mid_block_res_sample` ControlNet interface.

All output projection layers are zero-initialized (`zero_conv`) so an untrained
adapter starts as an exact identity (0 residual) and fine-tunes smoothly alongside LoRA.
"""

from __future__ import annotations

from typing import List, Tuple

import torch
import torch.nn as nn


GS_ADAPTER_IN_CHANNELS = 37  # 32D Gaussian features + 1D alpha + 1D depth + 3D normals


def pack_gs_adapter_inputs(
    gs_features_32d: torch.Tensor,
    alpha_3dgs: torch.Tensor,
    depth_3dgs: torch.Tensor,
    normal_3dgs: torch.Tensor,
) -> torch.Tensor:
    """Concatenate `[B, 32, H, W]`, `[B, 1, H, W]`, `[B, 1, H, W]`, `[B, 3, H, W]` -> `[B, 37, H, W]`."""
    return torch.cat([gs_features_32d, alpha_3dgs, depth_3dgs, normal_3dgs], dim=1)


def _zero_conv1x1(in_ch: int, out_ch: int) -> nn.Conv2d:
    layer = nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=1, padding=0)
    nn.init.zeros_(layer.weight)
    if layer.bias is not None:
        nn.init.zeros_(layer.bias)
    return layer


class _ResStage(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, downsample: bool = False) -> None:
        super().__init__()
        stride = 2 if downsample else 1
        self.proj = (
            nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False)
            if (in_ch != out_ch or downsample)
            else nn.Identity()
        )
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1),
            nn.GroupNorm(num_groups=min(16, out_ch), num_channels=out_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1),
            nn.GroupNorm(num_groups=min(16, out_ch), num_channels=out_ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x) + self.block(x)


class GSControlAdapter(nn.Module):
    """Lightweight (~1.6M params) ControlNet-compatible 3DGS neural feature adapter."""

    def __init__(
        self,
        in_channels: int = GS_ADAPTER_IN_CHANNELS,
        stem_widths: Tuple[int, int, int] = (64, 128, 192),
        stage_widths: Tuple[int, int, int, int] = (192, 256, 384, 384),
        unet_channels: Tuple[int, int, int, int] = (320, 640, 1280, 1280),
    ) -> None:
        super().__init__()
        # Downsample 512x512 -> 256x256 -> 128x128 -> 64x64 (SD 1.5 latent grid)
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, stem_widths[0], kernel_size=3, stride=2, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(stem_widths[0], stem_widths[1], kernel_size=3, stride=2, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(stem_widths[1], stem_widths[2], kernel_size=3, stride=2, padding=1),
            nn.SiLU(inplace=True),
        )

        # 4 spatial scales: 64x64, 32x32, 16x16, 8x8
        self.stage0 = _ResStage(stem_widths[2], stage_widths[0], downsample=False)  # 64x64
        self.down0 = _ResStage(stage_widths[0], stage_widths[0], downsample=True)   # 32x32
        self.stage1 = _ResStage(stage_widths[0], stage_widths[1], downsample=False) # 32x32
        self.down1 = _ResStage(stage_widths[1], stage_widths[1], downsample=True)   # 16x16
        self.stage2 = _ResStage(stage_widths[1], stage_widths[2], downsample=False) # 16x16
        self.down2 = _ResStage(stage_widths[2], stage_widths[2], downsample=True)   # 8x8
        self.stage3 = _ResStage(stage_widths[2], stage_widths[3], downsample=False) # 8x8

        # Exact 12 SD1.5 down_block_res_samples zero-conv heads + 1 mid_block head:
        # [0]: 320@64, [1]: 320@64, [2]: 320@64, [3]: 320@32,
        # [4]: 640@32, [5]: 640@32, [6]: 640@16,
        # [7]: 1280@16, [8]: 1280@16, [9]: 1280@8,
        # [10]: 1280@8, [11]: 1280@8
        c0, c1, c2, c3 = unet_channels
        w0, w1, w2, w3 = stage_widths
        self.zero_convs = nn.ModuleList(
            [
                _zero_conv1x1(w0, c0),  # 0: conv_in (64x64)
                _zero_conv1x1(w0, c0),  # 1: block0_0 (64x64)
                _zero_conv1x1(w0, c0),  # 2: block0_1 (64x64)
                _zero_conv1x1(w0, c0),  # 3: block0_down (32x32)
                _zero_conv1x1(w1, c1),  # 4: block1_0 (32x32)
                _zero_conv1x1(w1, c1),  # 5: block1_1 (32x32)
                _zero_conv1x1(w1, c1),  # 6: block1_down (16x16)
                _zero_conv1x1(w2, c2),  # 7: block2_0 (16x16)
                _zero_conv1x1(w2, c2),  # 8: block2_1 (16x16)
                _zero_conv1x1(w2, c2),  # 9: block2_down (8x8)
                _zero_conv1x1(w3, c3),  # 10: block3_0 (8x8)
                _zero_conv1x1(w3, c3),  # 11: block3_1 (8x8)
            ]
        )
        self.mid_zero_conv = _zero_conv1x1(w3, c3)  # mid_block (8x8)

    def forward(
        self,
        gs_cond_37ch: torch.Tensor,
        conditioning_scale: float = 1.0,
    ) -> Tuple[Tuple[torch.Tensor, ...], torch.Tensor]:
        h = self.stem(gs_cond_37ch)
        f0 = self.stage0(h)       # [B, w0, 64, 64]
        d0 = self.down0(f0)       # [B, w0, 32, 32]
        f1 = self.stage1(d0)      # [B, w1, 32, 32]
        d1 = self.down1(f1)       # [B, w1, 16, 16]
        f2 = self.stage2(d1)      # [B, w2, 16, 16]
        d2 = self.down2(f2)       # [B, w2, 8, 8]
        f3 = self.stage3(d2)      # [B, w3, 8, 8]

        feats = [f0, f0, f0, d0, f1, f1, d1, f2, f2, d2, f3, f3]
        down_res: List[torch.Tensor] = [
            zc(feat) * conditioning_scale for zc, feat in zip(self.zero_convs, feats)
        ]
        mid_res = self.mid_zero_conv(f3) * conditioning_scale
        return tuple(down_res), mid_res
