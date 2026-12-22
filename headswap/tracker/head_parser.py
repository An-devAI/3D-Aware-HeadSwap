"""19-Class Semantic Head Parser and Temporal Background Bank (`cuda:0`).

Uses `jonathandinu/face-parsing` (CelebAMask-HQ SegFormer) to decompose portrait crops into:
  - `head_mask`: full head silhouette (face skin + eyes/brows/nose/mouth/ears + hair + hat/glasses)
  - `face_skin_mask`: exposed facial skin (for illumination & CIE-LAB skin statistics)
  - `hair_mask`: hair + hat
  - `neck_mask`: target neck + necklace
  - `torso_mask`: clothing / collar (protected target body structure)
  - `bg_mask`: unoccluded background

`TemporalBackgroundBank` accumulates clean background observations in full-frame
coordinates across time so disoccluded regions left behind when removing a larger
target hairstyle are pre-filled with real scene pixels before Diffusion refinement.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from headswap.utils.affine import warp_crop_from_full, warp_crop_to_full


# Standard 19-class CelebAMask-HQ label mapping in `jonathandinu/face-parsing`:
# 0: background, 1: skin, 2: nose, 3: eye_g, 4: l_eye, 5: r_eye, 6: l_brow, 7: r_brow,
# 8: l_ear, 9: r_ear, 10: mouth, 11: u_lip, 12: l_lip, 13: hair, 14: hat,
# 15: ear_r, 16: neck_l, 17: neck, 18: cloth
HEAD_CLASS_IDS = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15)
FACE_SKIN_CLASS_IDS = (1, 2, 6, 7)
HAIR_CLASS_IDS = (13, 14)
NECK_CLASS_IDS = (16, 17)
TORSO_CLASS_IDS = (18,)
BG_CLASS_IDS = (0,)


@dataclass
class ParsedHeadMasks:
    """Semantic segmentation masks at `512x512` (`float32` tensors in `[0, 1]`, shape `[1, H, W]`)."""

    label_map: torch.Tensor       # [H, W] int64 class IDs in 0..18
    head_mask: torch.Tensor       # [1, H, W] full head + hair + ears + accessories
    face_skin_mask: torch.Tensor  # [1, H, W] facial skin for color/SH estimation
    hair_mask: torch.Tensor       # [1, H, W] hair + hat
    neck_mask: torch.Tensor       # [1, H, W] biological neck
    torso_mask: torch.Tensor      # [1, H, W] clothes / collar
    bg_mask: torch.Tensor         # [1, H, W] background


def masks_from_celeba_labels(label_map: torch.Tensor) -> ParsedHeadMasks:
    """Convert `[H, W]` CelebAMask-HQ integer label map into `ParsedHeadMasks`."""
    def _isin(ids: Tuple[int, ...]) -> torch.Tensor:
        m = torch.zeros_like(label_map, dtype=torch.bool)
        for cid in ids:
            m |= label_map == cid
        return m.float().unsqueeze(0)

    return ParsedHeadMasks(
        label_map=label_map,
        head_mask=_isin(HEAD_CLASS_IDS),
        face_skin_mask=_isin(FACE_SKIN_CLASS_IDS),
        hair_mask=_isin(HAIR_CLASS_IDS),
        neck_mask=_isin(NECK_CLASS_IDS),
        torso_mask=_isin(TORSO_CLASS_IDS),
        bg_mask=_isin(BG_CLASS_IDS),
    )


class SemanticHeadParser:
    """19-class semantic head/neck/cloth parser running in FP16 on `cuda:0`."""

    def __init__(
        self,
        model_id: str = "jonathandinu/face-parsing",
        device: str = "cuda:0",
    ) -> None:
        self.model_id = model_id
        self.device = device
        self._processor = None
        self._model = None
        self._id_remap: Optional[Dict[int, int]] = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor

        dtype = torch.float16 if self.device.startswith("cuda") else torch.float32
        self._processor = SegformerImageProcessor.from_pretrained(self.model_id)
        self._model = SegformerForSemanticSegmentation.from_pretrained(
            self.model_id, torch_dtype=dtype
        ).to(self.device).eval()

        # Build explicit label-name remap in case model config permutes CelebAMask-HQ IDs
        canonical = {
            "background": 0, "skin": 1, "nose": 2, "eye_g": 3, "l_eye": 4, "r_eye": 5,
            "l_brow": 6, "r_brow": 7, "l_ear": 8, "r_ear": 9, "mouth": 10, "u_lip": 11,
            "l_lip": 12, "hair": 13, "hat": 14, "ear_r": 15, "neck_l": 16, "neck": 17, "cloth": 18,
        }
        id2label = getattr(self._model.config, "id2label", None) or {}
        remap: Dict[int, int] = {}
        for raw_id, name in id2label.items():
            key = str(name).lower().strip()
            if key in canonical:
                remap[int(raw_id)] = canonical[key]
        if len(remap) == 19 and any(k != v for k, v in remap.items()):
            self._id_remap = remap

    @torch.no_grad()
    def parse_batch(self, images_chw_01: torch.Tensor) -> List[ParsedHeadMasks]:
        """Parse batch `[B, 3, H, W]` in `[0, 1]` into list of `ParsedHeadMasks` on CPU."""
        self._ensure_loaded()
        b, _, h, w = images_chw_01.shape
        imgs_u8 = [
            (images_chw_01[i].detach().clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255.0).astype(np.uint8)
            for i in range(b)
        ]
        inputs = self._processor(images=imgs_u8, return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(
            device=self.device,
            dtype=next(self._model.parameters()).dtype,
        )
        logits = self._model(pixel_values=pixel_values).logits
        upsampled = F.interpolate(logits.float(), size=(h, w), mode="bilinear", align_corners=False)
        preds = upsampled.argmax(dim=1).cpu()

        if self._id_remap is not None:
            remapped = torch.zeros_like(preds)
            for src_id, dst_id in self._id_remap.items():
                remapped[preds == src_id] = dst_id
            preds = remapped

        return [masks_from_celeba_labels(preds[i]) for i in range(b)]

    @torch.no_grad()
    def parse(self, image_chw_01: torch.Tensor) -> ParsedHeadMasks:
        """Parse single image `[3, H, W]` in `[0, 1]`."""
        return self.parse_batch(image_chw_01.unsqueeze(0))[0]


class TemporalBackgroundBank:
    """Accumulates clean background pixels across video frames to pre-fill head disocclusions."""

    def __init__(
        self,
        full_hw: Tuple[int, int],
        safety_dilate_px: int = 14,
        ema_momentum: float = 0.15,
    ) -> None:
        self.full_h, self.full_w = full_hw
        self.safety_dilate_px = int(safety_dilate_px)
        self.ema_momentum = float(ema_momentum)
        self._bg_accum = np.zeros((self.full_h, self.full_w, 3), dtype=np.float32)
        self._bg_count = np.zeros((self.full_h, self.full_w, 1), dtype=np.float32)

    def update(
        self,
        full_rgb_u8: np.ndarray,
        parsed_crop: ParsedHeadMasks,
        inv_affine_2x3: np.ndarray,
    ) -> None:
        """Update background bank with non-person pixels from `full_rgb_u8`."""
        fg_crop = (
            (parsed_crop.head_mask + parsed_crop.neck_mask + parsed_crop.torso_mask)
            .squeeze(0)
            .clamp(0.0, 1.0)
            .numpy()
        )
        if self.safety_dilate_px > 0:
            k = 2 * self.safety_dilate_px + 1
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
            fg_crop = cv2.dilate(fg_crop, kernel, iterations=1)

        fg_full = warp_crop_to_full(
            fg_crop.astype(np.float32),
            inv_affine_2x3,
            (self.full_h, self.full_w),
            border_constant=0.0,
        )
        clean_bg = (fg_full < 0.15)[..., None].astype(np.float32)
        frame_01 = full_rgb_u8.astype(np.float32) / 255.0

        unseen = (self._bg_count < 0.5) & (clean_bg > 0.5)
        seen_update = (self._bg_count >= 0.5) & (clean_bg > 0.5)

        self._bg_accum = np.where(unseen, frame_01, self._bg_accum)
        self._bg_accum = np.where(
            seen_update,
            (1.0 - self.ema_momentum) * self._bg_accum + self.ema_momentum * frame_01,
            self._bg_accum,
        )
        self._bg_count += clean_bg

    def query_crop(
        self,
        affine_2x3: np.ndarray,
        crop_size: int = 512,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return `(bg_crop_chw_01 [3, 512, 512], bg_valid_1hw [1, 512, 512])`."""
        valid_full = (self._bg_count[..., 0] > 0.5).astype(np.float32)
        bg_crop = warp_crop_from_full(self._bg_accum, affine_2x3, crop_size=crop_size)
        valid_crop = warp_crop_from_full(valid_full, affine_2x3, crop_size=crop_size)
        bg_t = torch.from_numpy(np.clip(bg_crop, 0.0, 1.0)).permute(2, 0, 1).float()
        valid_t = torch.from_numpy((valid_crop > 0.5).astype(np.float32)).unsqueeze(0)
        return bg_t, valid_t
