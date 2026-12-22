"""3D-Normal Spherical Harmonics Relighting & Temporal CIE-LAB Skin Harmonizer.

Bridges illumination and skin-albedo differences between the rendered 3DGS source
head and the target video environment prior to Diffusion blending, using temporal
EMA smoothing to prevent brightness/color flicker across frames.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn.functional as F


def evaluate_sh_basis_9(normals_chw: torch.Tensor) -> torch.Tensor:
    """Evaluate 2nd-order real Spherical Harmonics basis `[9, H, W]` from `[3, H, W]` normals."""
    nx, ny, nz = normals_chw[0], normals_chw[1], normals_chw[2]
    b0 = torch.full_like(nx, 0.282095)
    b1 = 0.488603 * ny
    b2 = 0.488603 * nz
    b3 = 0.488603 * nx
    b4 = 1.092548 * nx * ny
    b5 = 1.092548 * ny * nz
    b6 = 0.315392 * (3.0 * nz * nz - 1.0)
    b7 = 1.092548 * nx * nz
    b8 = 0.546274 * (nx * nx - ny * ny)
    return torch.stack([b0, b1, b2, b3, b4, b5, b6, b7, b8], dim=0)


def fit_sh_lighting(
    rgb_chw: torch.Tensor,
    normals_chw: torch.Tensor,
    mask_1hw: torch.Tensor,
    ridge: float = 0.08,
) -> Optional[torch.Tensor]:
    """Solve least-squares `[9, 3]` SH coefficients from masked surface pixels."""
    valid = (mask_1hw[0] > 0.5) & (normals_chw.norm(dim=0) > 0.25)
    n_pts = int(valid.sum().item())
    if n_pts < 64:
        return None

    basis = evaluate_sh_basis_9(normals_chw)[:, valid].T  # [N, 9]
    colors = rgb_chw[:, valid].T                          # [N, 3]
    gram = basis.T @ basis + ridge * n_pts * torch.eye(9, device=rgb_chw.device, dtype=rgb_chw.dtype)
    # Keep monopole ambient positive and higher-order bands conservative
    rhs = basis.T @ colors
    coeffs = torch.linalg.solve(gram, rhs)                # [9, 3]
    return coeffs


def _srgb_to_lab(rgb: torch.Tensor) -> torch.Tensor:
    """Differentiable sRGB `[..., 3, H, W]` in `[0, 1]` -> CIE-LAB."""
    rgb = rgb.clamp(0.0, 1.0)
    lin = torch.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055).pow(2.4))
    r, g, b = lin[..., 0:1, :, :], lin[..., 1:2, :, :], lin[..., 2:3, :, :]

    x = (0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / 0.95047
    y = 0.2126729 * r + 0.7151522 * g + 0.0721750 * b
    z = (0.0193339 * r + 0.1191920 * g + 0.9503041 * b) / 1.08883

    eps = 216.0 / 24389.0
    kappa = 24389.0 / 27.0

    def _f(t: torch.Tensor) -> torch.Tensor:
        return torch.where(t > eps, t.clamp_min(1e-8).pow(1.0 / 3.0), (kappa * t + 16.0) / 116.0)

    fx, fy, fz = _f(x), _f(y), _f(z)
    l_ch = 116.0 * fy - 16.0
    a_ch = 500.0 * (fx - fy)
    b_ch = 200.0 * (fy - fz)
    return torch.cat([l_ch, a_ch, b_ch], dim=-3)


def _lab_to_srgb(lab: torch.Tensor) -> torch.Tensor:
    """Differentiable CIE-LAB `[..., 3, H, W]` -> sRGB in `[0, 1]`."""
    l_ch, a_ch, b_ch = lab[..., 0:1, :, :], lab[..., 1:2, :, :], lab[..., 2:3, :, :]
    fy = (l_ch + 16.0) / 116.0
    fx = a_ch / 500.0 + fy
    fz = fy - b_ch / 200.0

    delta = 6.0 / 29.0

    def _finv(f: torch.Tensor) -> torch.Tensor:
        return torch.where(f > delta, f.pow(3.0), 3.0 * (delta ** 2) * (f - 4.0 / 29.0))

    x = 0.95047 * _finv(fx)
    y = 1.00000 * _finv(fy)
    z = 1.08883 * _finv(fz)

    r = 3.2404542 * x - 1.5371385 * y - 0.4985314 * z
    g = -0.9692660 * x + 1.8760108 * y + 0.0415560 * z
    b = 0.0556434 * x - 0.2040259 * y + 1.0572252 * z

    lin = torch.cat([r, g, b], dim=-3).clamp_min(0.0)
    srgb = torch.where(lin <= 0.0031308, 12.92 * lin, 1.055 * lin.clamp_min(1e-8).pow(1.0 / 2.4) - 0.055)
    return srgb.clamp(0.0, 1.0)


class IlluminationHarmonizer:
    """Stateful video illumination & skin-tone harmonizer with temporal EMA."""

    def __init__(
        self,
        enable_sh_relighting: bool = True,
        sh_blend_weight: float = 0.45,
        enable_lab_transfer: bool = True,
        lab_blend_weight: float = 0.65,
        temporal_ema_decay: float = 0.85,
    ) -> None:
        self.enable_sh_relighting = bool(enable_sh_relighting)
        self.sh_blend_weight = float(sh_blend_weight)
        self.enable_lab_transfer = bool(enable_lab_transfer)
        self.lab_blend_weight = float(lab_blend_weight)
        self.temporal_ema_decay = float(temporal_ema_decay)

        self._ema_sh_tgt: Optional[torch.Tensor] = None
        self._ema_lab_mean_tgt: Optional[torch.Tensor] = None
        self._ema_lab_std_tgt: Optional[torch.Tensor] = None

    def reset_temporal_state(self) -> None:
        self._ema_sh_tgt = None
        self._ema_lab_mean_tgt = None
        self._ema_lab_std_tgt = None

    def _update_ema(self, prev: Optional[torch.Tensor], cur: torch.Tensor) -> torch.Tensor:
        if prev is None:
            return cur.detach().clone()
        d = self.temporal_ema_decay
        return d * prev.to(cur.device) + (1.0 - d) * cur.detach()

    @torch.no_grad()
    def harmonize_frame(
        self,
        src_3dgs_rgb: torch.Tensor,
        alpha_3dgs: torch.Tensor,
        normal_3dgs: torch.Tensor,
        neck_weight_2d: torch.Tensor,
        target_crop_rgb: torch.Tensor,
        target_normal: torch.Tensor,
        target_skin_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Harmonize a single frame `[3, 512, 512]` of rendered 3DGS head to target scene."""
        out = src_3dgs_rgb.clone()
        src_skin = ((alpha_3dgs > 0.75) & (neck_weight_2d > 0.55)).float()

        # 1. 3D Normal-Guided Spherical Harmonics Relighting Ratio
        if self.enable_sh_relighting and self.sh_blend_weight > 0.0:
            sh_tgt = fit_sh_lighting(target_crop_rgb, target_normal, target_skin_mask)
            sh_src = fit_sh_lighting(out, normal_3dgs, src_skin)
            if sh_tgt is not None and sh_src is not None:
                self._ema_sh_tgt = self._update_ema(self._ema_sh_tgt, sh_tgt)
                basis_3dgs = evaluate_sh_basis_9(normal_3dgs)  # [9, H, W]
                irr_tgt = torch.einsum("bhw,bc->chw", basis_3dgs, self._ema_sh_tgt).clamp_min(0.05)
                irr_src = torch.einsum("bhw,bc->chw", basis_3dgs, sh_src).clamp_min(0.05)
                ratio = ((irr_tgt + 0.15) / (irr_src + 0.15)).clamp(0.68, 1.42)
                relit = (out * ratio).clamp(0.0, 1.0)
                w = self.sh_blend_weight * alpha_3dgs
                out = (1.0 - w) * out + w * relit

        # 2. Temporal CIE-LAB Skin Luminance & Chrominance Alignment
        if self.enable_lab_transfer and self.lab_blend_weight > 0.0:
            src_valid = src_skin[0] > 0.5
            tgt_valid = target_skin_mask[0] > 0.5
            if int(src_valid.sum()) >= 64 and int(tgt_valid.sum()) >= 64:
                lab_src = _srgb_to_lab(out)
                lab_tgt = _srgb_to_lab(target_crop_rgb)

                src_pts = lab_src[:, src_valid]
                tgt_pts = lab_tgt[:, tgt_valid]

                mu_src = src_pts.mean(dim=1, keepdim=True)
                std_src = src_pts.std(dim=1, keepdim=True).clamp_min(1.5)

                mu_tgt_raw = tgt_pts.mean(dim=1, keepdim=True)
                std_tgt_raw = tgt_pts.std(dim=1, keepdim=True).clamp_min(1.5)

                self._ema_lab_mean_tgt = self._update_ema(self._ema_lab_mean_tgt, mu_tgt_raw)
                self._ema_lab_std_tgt = self._update_ema(self._ema_lab_std_tgt, std_tgt_raw)

                gain = (self._ema_lab_std_tgt / std_src).clamp(0.75, 1.28)
                shifted = (lab_src - mu_src[:, :, None]) * gain[:, :, None] + self._ema_lab_mean_tgt[:, :, None]
                transferred_rgb = _lab_to_srgb(shifted)

                w_lab = self.lab_blend_weight * alpha_3dgs
                out = ((1.0 - w_lab) * out + w_lab * transferred_rgb).clamp(0.0, 1.0)

        return out
