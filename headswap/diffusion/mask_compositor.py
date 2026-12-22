"""4-Zone Spatial Mask Partitioner, Coarse 3DGS Compositor, and 3D Scene Depth Fuser.

Decomposes each 512x512 crop into four semantically distinct regions:
  1. `core_mask` (`M_core`): Inner 3DGS face (100% protected expression, gaze, lip-sync).
  2. `hair_mask` (`M_hair`): Outer 3DGS hair/ears (partial denoising `~0.35`).
  3. `seam_mask` (`M_seam`): 3D neck-to-collar transition & silhouette contour (`~0.90`).
  4. `disocc_mask` (`M_disocc`): Exposed region where target's old hair/head exceeded the
     new 3DGS silhouette, pre-filled via `TemporalBackgroundBank` + Navier-Stokes inpaint
     and denoised at full strength (`1.0`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from headswap.tracker.head_parser import ParsedHeadMasks


@dataclass
class CompositeFramePacket:
    """Prepared 512x512 composite, 4-zone masks, and fused 3D depth map for Diffusion."""

    coarse_composite_512: torch.Tensor   # [3, 512, 512] float32 in [0, 1]
    fused_depth_512: torch.Tensor        # [3, 512, 512] float32 in [0, 1] (ControlNet-Depth RGB hint)
    core_mask: torch.Tensor              # [1, 512, 512] float32 binary inner face protection
    hair_refine_mask: torch.Tensor       # [1, 512, 512] float32 outer hair/ears zone
    seam_mask: torch.Tensor              # [1, 512, 512] float32 neck-collar & boundary ring
    disocc_mask: torch.Tensor            # [1, 512, 512] float32 old-head disocclusion hole
    soft_denoise_map: torch.Tensor       # [1, 512, 512] float32 continuous schedule in [0, 1]
    inpaint_binary_mask: torch.Tensor    # [1, 512, 512] float32 binary mask for SD Inpaint UNet
    paste_back_mask: torch.Tensor        # [1, 512, 512] float32 mask for full-frame pyramid paste-back


def _morph(mask_1hw: torch.Tensor, op: str, radius: int) -> torch.Tensor:
    if radius <= 0:
        return mask_1hw.clone()
    arr = (mask_1hw[0].detach().cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
    k = 2 * radius + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    if op == "erode":
        res = cv2.erode(arr, kernel, iterations=1)
    elif op == "dilate":
        res = cv2.dilate(arr, kernel, iterations=1)
    else:
        raise ValueError(f"Unsupported morph op: {op}")
    return torch.from_numpy(res.astype(np.float32) / 255.0).unsqueeze(0).to(mask_1hw.device)


def _gaussian_blur_1hw(mask_1hw: torch.Tensor, sigma: float) -> torch.Tensor:
    if sigma <= 0.1:
        return mask_1hw
    arr = mask_1hw[0].detach().cpu().numpy().astype(np.float32)
    k = int(2 * round(2.5 * sigma) + 1)
    k = max(k, 3)
    if k % 2 == 0:
        k += 1
    blurred = cv2.GaussianBlur(arr, (k, k), sigmaX=sigma, sigmaY=sigma)
    return torch.from_numpy(np.clip(blurred, 0.0, 1.0)).unsqueeze(0).to(mask_1hw.device)


def _prefill_disocclusion_cv2(
    base_rgb_chw: torch.Tensor,
    hole_mask_1hw: torch.Tensor,
    bg_bank_rgb: Optional[torch.Tensor] = None,
    bg_bank_valid: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Erase old target hair/head in `hole_mask_1hw` using `TemporalBackgroundBank` + Telea inpaint."""
    work = base_rgb_chw.detach().cpu().clone()
    hole = (hole_mask_1hw[0].detach().cpu() > 0.25).float()

    if bg_bank_rgb is not None and bg_bank_valid is not None:
        use_bank = (hole > 0.5) & (bg_bank_valid[0].detach().cpu() > 0.5)
        use_bank_3 = use_bank.unsqueeze(0).expand(3, -1, -1)
        work = torch.where(use_bank_3, bg_bank_rgb.detach().cpu(), work)
        remaining_hole = (hole > 0.5) & (~use_bank)
    else:
        remaining_hole = hole > 0.5

    if bool(remaining_hole.any()):
        u8_img = (work.permute(1, 2, 0).numpy() * 255.0).clip(0, 255).astype(np.uint8)
        u8_mask = (remaining_hole.numpy().astype(np.uint8)) * 255
        inpainted = cv2.inpaint(u8_img, u8_mask, inpaintRadius=7, flags=cv2.INPAINT_TELEA)
        work = torch.from_numpy(inpainted.astype(np.float32) / 255.0).permute(2, 0, 1)

    return work.to(base_rgb_chw.device)


class MaskAndDepthCompositor:
    """Constructs 4-zone differential masks, coarse 3DGS composite, and fused 3D depth."""

    def __init__(
        self,
        core_alpha_thresh: float = 0.88,
        core_erode_px: int = 9,
        seam_dilate_px: int = 18,
        disocc_dilate_px: int = 10,
        hair_denoise_weight: float = 0.35,
        feather_sigma: float = 5.0,
    ) -> None:
        self.core_alpha_thresh = float(core_alpha_thresh)
        self.core_erode_px = int(core_erode_px)
        self.seam_dilate_px = int(seam_dilate_px)
        self.disocc_dilate_px = int(disocc_dilate_px)
        self.hair_denoise_weight = float(hair_denoise_weight)
        self.feather_sigma = float(feather_sigma)

    @torch.no_grad()
    def build(
        self,
        harmonized_3dgs_rgb: torch.Tensor,
        alpha_3dgs: torch.Tensor,
        depth_3dgs: torch.Tensor,
        neck_weight_2d: torch.Tensor,
        target_crop_rgb: torch.Tensor,
        target_masks: ParsedHeadMasks,
        target_scene_depth_1hw: Optional[torch.Tensor] = None,
        bg_bank_rgb: Optional[torch.Tensor] = None,
        bg_bank_valid: Optional[torch.Tensor] = None,
    ) -> CompositeFramePacket:
        dev = harmonized_3dgs_rgb.device
        tgt_head = target_masks.head_mask.to(dev)
        tgt_neck = target_masks.neck_mask.to(dev)
        tgt_torso = target_masks.torso_mask.to(dev)

        # Effective foreground alpha of new 3DGS head, yielding occluded priority to target collar at lower neck
        collar_guard = tgt_torso * (1.0 - (neck_weight_2d * 1.6).clamp(0.0, 1.0))
        eff_head_alpha = (alpha_3dgs * neck_weight_2d * (1.0 - collar_guard)).clamp(0.0, 1.0)
        head_fg_bin = (eff_head_alpha > 0.50).float()

        # 1. Core Protected Mask: inner rigid face & expression area (never distorted by Diffusion!)
        raw_core = ((alpha_3dgs > self.core_alpha_thresh) & (neck_weight_2d > 0.58)).float()
        core_mask = _morph(raw_core, "erode", self.core_erode_px)

        # 2. Disocclusion Mask: old target head/hair protruding outside new 3DGS head, protecting torso interior
        dilated_old_head = _morph(tgt_head, "dilate", self.disocc_dilate_px)
        protected_torso_inner = _morph(tgt_torso, "erode", 6)
        disocc_mask = (dilated_old_head * (1.0 - head_fg_bin) * (1.0 - protected_torso_inner) * (1.0 - core_mask)).clamp(0.0, 1.0)
        disocc_mask = (disocc_mask > 0.35).float()

        # 3. Neck-Torso & Silhouette Seam Mask
        neck_transition = ((alpha_3dgs > 0.08) & (neck_weight_2d < 0.78)).float()
        neck_collar_contact = _morph(neck_transition, "dilate", self.seam_dilate_px) * _morph(
            (tgt_neck + tgt_torso).clamp(0.0, 1.0), "dilate", self.seam_dilate_px // 2
        )
        silhouette_edge = _morph(head_fg_bin, "dilate", 5) - _morph(head_fg_bin, "erode", 5)
        seam_mask = ((neck_collar_contact + silhouette_edge.clamp(0.0, 1.0)) > 0.25).float()
        seam_mask = seam_mask * (1.0 - core_mask)

        # 4. Outer Hair/Ear Refinement Zone (inside 3DGS silhouette, outside core & seam)
        hair_refine_mask = ((alpha_3dgs > 0.15).float() * (1.0 - core_mask) * (1.0 - seam_mask)).clamp(0.0, 1.0)

        # Continuous soft differential denoising map (strictly 0 inside core_mask!)
        raw_soft = torch.maximum(
            torch.maximum(disocc_mask * 1.0, seam_mask * 0.92),
            hair_refine_mask * self.hair_denoise_weight,
        )
        soft_denoise_map = _gaussian_blur_1hw(raw_soft, sigma=self.feather_sigma)
        soft_denoise_map = soft_denoise_map * (1.0 - _gaussian_blur_1hw(core_mask, sigma=2.0))
        soft_denoise_map = soft_denoise_map.clamp(0.0, 1.0)
        inpaint_binary_mask = (soft_denoise_map > 0.10).float()

        # 5. Coarse Composite: pre-erase old hair in disocc_mask, then alpha-composite harmonized 3DGS head
        cleaned_bg_target = _prefill_disocclusion_cv2(
            target_crop_rgb,
            disocc_mask,
            bg_bank_rgb=bg_bank_rgb,
            bg_bank_valid=bg_bank_valid,
        )
        soft_alpha = _gaussian_blur_1hw(eff_head_alpha, sigma=1.2)
        coarse_composite_512 = (
            soft_alpha * harmonized_3dgs_rgb + (1.0 - soft_alpha) * cleaned_bg_target
        ).clamp(0.0, 1.0)

        # 6. Fused 3D Scene Depth Map for ControlNet-Depth
        if target_scene_depth_1hw is None:
            # Smooth vertical/torso heuristic depth fallback when monocular depth estimator is skipped
            yy = torch.linspace(0.25, 0.55, depth_3dgs.shape[-2], device=dev)[:, None].expand_as(depth_3dgs[0])
            base_depth = (yy * 0.4 + tgt_torso[0] * 0.45 + tgt_neck[0] * 0.50).unsqueeze(0).clamp(0.0, 1.0)
        else:
            base_depth = target_scene_depth_1hw.to(dev).clamp(0.0, 1.0)
            # Erase old target hair depth bulge inside disocclusion mask via Telea inpainting
            if bool((disocc_mask > 0.3).any()):
                d_u8 = (base_depth[0].detach().cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
                m_u8 = (disocc_mask[0].detach().cpu().numpy() > 0.3).astype(np.uint8) * 255
                d_inp = cv2.inpaint(d_u8, m_u8, inpaintRadius=7, flags=cv2.INPAINT_TELEA)
                base_depth = torch.from_numpy(d_inp.astype(np.float32) / 255.0).unsqueeze(0).to(dev)

        # Calibrate 3DGS head depth range onto target neck/upper-torso depth scale
        neck_overlap = (alpha_3dgs > 0.25) & (tgt_neck > 0.25)
        calibrated_3dgs_depth = depth_3dgs
        if int(neck_overlap.sum()) >= 25:
            med_tgt = base_depth[neck_overlap].median()
            med_src = depth_3dgs[neck_overlap].median()
            shift = (med_tgt - med_src).clamp(-0.35, 0.35)
            calibrated_3dgs_depth = (0.75 * depth_3dgs + 0.20 + shift).clamp(0.0, 1.0)
        else:
            calibrated_3dgs_depth = (0.65 * depth_3dgs + 0.30).clamp(0.0, 1.0)

        depth_alpha = _gaussian_blur_1hw((alpha_3dgs * (0.25 + 0.75 * neck_weight_2d)).clamp(0, 1), sigma=1.5)
        fused_d_1hw = (depth_alpha * calibrated_3dgs_depth + (1.0 - depth_alpha) * base_depth).clamp(0.0, 1.0)
        fused_depth_512 = fused_d_1hw.expand(3, -1, -1).contiguous()

        # 7. Full paste-back mask covering swapped head + healed disocclusions + neck seam
        raw_paste = ((eff_head_alpha > 0.05).float() + inpaint_binary_mask).clamp(0.0, 1.0)
        paste_back_mask = _gaussian_blur_1hw(_morph(raw_paste, "dilate", 4), sigma=3.5)

        return CompositeFramePacket(
            coarse_composite_512=coarse_composite_512,
            fused_depth_512=fused_depth_512,
            core_mask=core_mask,
            hair_refine_mask=hair_refine_mask,
            seam_mask=seam_mask,
            disocc_mask=disocc_mask,
            soft_denoise_map=soft_denoise_map,
            inpaint_binary_mask=inpaint_binary_mask,
            paste_back_mask=paste_back_mask,
        )
