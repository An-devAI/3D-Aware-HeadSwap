"""Exact 2D affine crop, zero-phase bbox smoothing, and multi-band Laplacian paste-back."""

from __future__ import annotations

from typing import Tuple

import numpy as np

try:
    import cv2
except ImportError:  # pragma: no cover - optional fallback for minimal environments
    cv2 = None


def bidirectional_ema_bboxes(bboxes: np.ndarray, alpha: float = 0.08) -> np.ndarray:
    """Zero-phase forward-backward EMA filter over `[T, 4]` `[xmin, ymin, xmax, ymax]` boxes.

    Eliminates per-frame detector jitter without introducing temporal phase lag
    during rapid head turns.
    """
    boxes = np.asarray(bboxes, dtype=np.float64)
    if boxes.ndim != 2 or boxes.shape[1] != 4:
        raise ValueError(f"Expected bboxes of shape [T, 4], got {boxes.shape}")
    if len(boxes) <= 1 or alpha >= 1.0:
        return boxes.astype(np.float32)

    fwd = np.empty_like(boxes)
    fwd[0] = boxes[0]
    for i in range(1, len(boxes)):
        fwd[i] = alpha * boxes[i] + (1.0 - alpha) * fwd[i - 1]

    bwd = np.empty_like(boxes)
    bwd[-1] = fwd[-1]
    for i in range(len(boxes) - 2, -1, -1):
        bwd[i] = alpha * fwd[i] + (1.0 - alpha) * bwd[i + 1]

    return bwd.astype(np.float32)


def compute_square_crop_affine(
    bbox_xyxy: np.ndarray,
    crop_scale: float = 1.65,
    crop_size: int = 512,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute forward & inverse `2x3` affine matrices matching GAGAvatar's `scale=1.65` square crop.

    Unlike integer slicing (`functional.crop`), affine warping handles out-of-frame
    head boundaries smoothly without distorting aspect ratio or shifting principal point.

    Returns:
        `affine_2x3`: maps full-frame `(x, y)` -> crop `(u, v)` in `[0, crop_size)`
        `inv_affine_2x3`: maps crop `(u, v)` -> full-frame `(x, y)`
        `expanded_bbox`: `[xmin, ymin, xmax, ymax]` in full-frame pixel coordinates
    """
    xmin, ymin, xmax, ymax = [float(v) for v in bbox_xyxy]
    cx = 0.5 * (xmin + xmax)
    cy = 0.5 * (ymin + ymax)
    box_area = max((ymax - ymin) * (xmax - xmin), 1.0)
    side = float(np.sqrt(box_area) * crop_scale)
    half = 0.5 * side

    x0 = cx - half
    y0 = cy - half
    expanded_bbox = np.array([x0, y0, cx + half, cy + half], dtype=np.float32)

    # Pixel-center consistent mapping: (x - x0) * (crop_size / side)
    s = float(crop_size) / max(side, 1e-6)
    affine_2x3 = np.array(
        [
            [s, 0.0, -x0 * s],
            [0.0, s, -y0 * s],
        ],
        dtype=np.float32,
    )
    inv_s = 1.0 / s
    inv_affine_2x3 = np.array(
        [
            [inv_s, 0.0, x0],
            [0.0, inv_s, y0],
        ],
        dtype=np.float32,
    )
    return affine_2x3, inv_affine_2x3, expanded_bbox


def _bilinear_warp_numpy(
    image: np.ndarray,
    affine_2x3: np.ndarray,
    out_w: int,
    out_h: int,
    border_reflect: bool = True,
) -> np.ndarray:
    """Pure-NumPy fallback bilinear affine warp when OpenCV is unavailable."""
    # affine_2x3 maps src -> dst; so dst -> src uses exact inverse
    a, b, tx = affine_2x3[0]
    c, d, ty = affine_2x3[1]
    det = a * d - b * c
    inv_a, inv_b = d / det, -b / det
    inv_c, inv_d = -c / det, a / det
    inv_tx = -(inv_a * tx + inv_b * ty)
    inv_ty = -(inv_c * tx + inv_d * ty)

    ys, xs = np.meshgrid(np.arange(out_h, dtype=np.float32), np.arange(out_w, dtype=np.float32), indexing="ij")
    src_x = inv_a * xs + inv_b * ys + inv_tx
    src_y = inv_c * xs + inv_d * ys + inv_ty

    h, w = image.shape[:2]
    if not border_reflect:
        valid = (src_x >= 0) & (src_x <= w - 1) & (src_y >= 0) & (src_y <= h - 1)

    def _coord_reflect(coord: np.ndarray, limit: int) -> np.ndarray:
        if limit <= 1:
            return np.zeros_like(coord, dtype=np.int32)
        if border_reflect:
            period = 2 * (limit - 1)
            mod = np.mod(coord, period)
            return np.where(mod < limit, mod, period - mod).astype(np.int32)
        return np.clip(coord, 0, limit - 1).astype(np.int32)

    x0 = np.floor(src_x).astype(np.int32)
    y0 = np.floor(src_y).astype(np.int32)
    wx = (src_x - x0)[..., None] if image.ndim == 3 else (src_x - x0)
    wy = (src_y - y0)[..., None] if image.ndim == 3 else (src_y - y0)

    x0c = _coord_reflect(x0, w)
    x1c = _coord_reflect(x0 + 1, w)
    y0c = _coord_reflect(y0, h)
    y1c = _coord_reflect(y0 + 1, h)

    i00 = image[y0c, x0c].astype(np.float32)
    i01 = image[y0c, x1c].astype(np.float32)
    i10 = image[y1c, x0c].astype(np.float32)
    i11 = image[y1c, x1c].astype(np.float32)

    out = (1 - wy) * ((1 - wx) * i00 + wx * i01) + wy * ((1 - wx) * i10 + wx * i11)
    if not border_reflect:
        mask = valid[..., None] if image.ndim == 3 else valid
        out = np.where(mask, out, 0.0)
    return out.astype(image.dtype)


def warp_crop_from_full(
    full_image: np.ndarray,
    affine_2x3: np.ndarray,
    crop_size: int = 512,
) -> np.ndarray:
    """Warp `full_image` (`[H, W, C]` or `[H, W]`) into `[crop_size, crop_size, ...]`."""
    if cv2 is not None:
        return cv2.warpAffine(
            full_image,
            affine_2x3,
            (crop_size, crop_size),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101,
        )
    return _bilinear_warp_numpy(full_image, affine_2x3, crop_size, crop_size, border_reflect=True)


def warp_crop_to_full(
    crop_image: np.ndarray,
    inv_affine_2x3: np.ndarray,
    full_hw: Tuple[int, int],
    border_constant: float = 0.0,
) -> np.ndarray:
    """Warp `[crop_size, crop_size, ...]` back into full-frame `[H, W, ...]`."""
    full_h, full_w = full_hw
    if cv2 is not None:
        return cv2.warpAffine(
            crop_image,
            inv_affine_2x3,
            (full_w, full_h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=border_constant,
        )
    out = _bilinear_warp_numpy(crop_image.astype(np.float32), inv_affine_2x3, full_w, full_h, border_reflect=False)
    return out.astype(crop_image.dtype)


def _downsample2x(arr: np.ndarray) -> np.ndarray:
    if cv2 is not None:
        return cv2.pyrDown(arr)
    # Separable 3-tap binomial smoothing + stride 2
    h, w = arr.shape[:2]
    pad_h = h % 2
    pad_w = w % 2
    if pad_h or pad_w:
        pad_spec = ((0, pad_h), (0, pad_w), (0, 0)) if arr.ndim == 3 else ((0, pad_h), (0, pad_w))
        arr = np.pad(arr, pad_spec, mode="edge")
    return 0.25 * (arr[0::2, 0::2] + arr[0::2, 1::2] + arr[1::2, 0::2] + arr[1::2, 1::2])


def _upsample2x(arr: np.ndarray, target_hw: Tuple[int, int]) -> np.ndarray:
    th, tw = target_hw
    if cv2 is not None:
        return cv2.pyrUp(arr, dstsize=(tw, th))
    up = np.repeat(np.repeat(arr, 2, axis=0), 2, axis=1)
    return up[:th, :tw]


def laplacian_pyramid_paste_back(
    full_frame_rgb: np.ndarray,
    swapped_crop_rgb: np.ndarray,
    paste_mask_crop: np.ndarray,
    inv_affine_2x3: np.ndarray,
    levels: int = 4,
) -> np.ndarray:
    """Multi-band Laplacian pyramid blend of `swapped_crop_rgb` back onto `full_frame_rgb`.

    Args:
        full_frame_rgb: `[H, W, 3]` float32 in `[0, 1]` or uint8 in `[0, 255]`.
        swapped_crop_rgb: `[C_h, C_w, 3]` matching range/dtype of `full_frame_rgb`.
        paste_mask_crop: `[C_h, C_w]` or `[C_h, C_w, 1]` float32 in `[0, 1]`.
        inv_affine_2x3: `2x3` inverse affine mapping crop -> full frame.
        levels: Number of pyramid bands (operates exclusively inside active ROI for speed).

    Returns:
        Composited full frame with exact original dtype and `[H, W, 3]` shape.
    """
    is_uint8 = full_frame_rgb.dtype == np.uint8
    bg_full = full_frame_rgb.astype(np.float32) / (255.0 if is_uint8 else 1.0)
    fg_crop = swapped_crop_rgb.astype(np.float32) / (255.0 if is_uint8 else 1.0)

    mask_crop = paste_mask_crop.astype(np.float32)
    if mask_crop.ndim == 3:
        mask_crop = mask_crop[..., 0]
    mask_crop = np.clip(mask_crop, 0.0, 1.0)

    # Taper outer 6px of crop mask to zero so square crop boundary can never leak
    border = 6
    if mask_crop.shape[0] > 4 * border and mask_crop.shape[1] > 4 * border:
        ramp = np.linspace(0.0, 1.0, border, dtype=np.float32)
        taper_y = np.ones(mask_crop.shape[0], dtype=np.float32)
        taper_x = np.ones(mask_crop.shape[1], dtype=np.float32)
        taper_y[:border] = ramp
        taper_y[-border:] = ramp[::-1]
        taper_x[:border] = ramp
        taper_x[-border:] = ramp[::-1]
        mask_crop = mask_crop * np.outer(taper_y, taper_x)

    full_h, full_w = bg_full.shape[:2]
    crop_h, crop_w = fg_crop.shape[:2]

    # Compute tight bounding ROI in full-frame space aligned to 2**levels
    corners = np.array([[0, 0, 1], [crop_w, 0, 1], [0, crop_h, 1], [crop_w, crop_h, 1]], dtype=np.float32)
    mapped = corners @ inv_affine_2x3.T
    align = 2 ** max(levels, 1)
    rx0 = max(int(np.floor(mapped[:, 0].min())) - align, 0)
    ry0 = max(int(np.floor(mapped[:, 1].min())) - align, 0)
    rx1 = min(int(np.ceil(mapped[:, 0].max())) + align, full_w)
    ry1 = min(int(np.ceil(mapped[:, 1].max())) + align, full_h)

    if rx1 - rx0 < align or ry1 - ry0 < align:
        return full_frame_rgb.copy()

    # Shift inverse affine into ROI coordinates
    roi_inv_affine = inv_affine_2x3.copy()
    roi_inv_affine[0, 2] -= rx0
    roi_inv_affine[1, 2] -= ry0
    roi_h, roi_w = ry1 - ry0, rx1 - rx0

    bg_roi = bg_full[ry0:ry1, rx0:rx1]
    fg_roi = warp_crop_to_full(fg_crop, roi_inv_affine, (roi_h, roi_w), border_constant=0.0)
    mask_roi = warp_crop_to_full(mask_crop, roi_inv_affine, (roi_h, roi_w), border_constant=0.0)
    mask_roi = np.clip(mask_roi, 0.0, 1.0)[..., None]

    # Replace empty warped background outside crop footprint with bg_roi so pyramid levels never bleed black
    valid_fg = warp_crop_to_full(
        np.ones((crop_h, crop_w), dtype=np.float32), roi_inv_affine, (roi_h, roi_w), border_constant=0.0
    )[..., None]
    fg_roi = np.where(valid_fg > 0.5, fg_roi, bg_roi)

    if levels <= 1 or min(roi_h, roi_w) < 32:
        blended_roi = fg_roi * mask_roi + bg_roi * (1.0 - mask_roi)
    else:
        g_fg = [fg_roi]
        g_bg = [bg_roi]
        g_m = [mask_roi]
        eff_levels = levels
        for lv in range(levels - 1):
            if min(g_fg[-1].shape[:2]) < 16:
                eff_levels = lv + 1
                break
            g_fg.append(_downsample2x(g_fg[-1]))
            g_bg.append(_downsample2x(g_bg[-1]))
            m_down = _downsample2x(g_m[-1])
            if m_down.ndim == 2:
                m_down = m_down[..., None]
            g_m.append(m_down)

        l_fg = [g_fg[i] - _upsample2x(g_fg[i + 1], g_fg[i].shape[:2]) for i in range(eff_levels - 1)]
        l_fg.append(g_fg[eff_levels - 1])

        l_bg = [g_bg[i] - _upsample2x(g_bg[i + 1], g_bg[i].shape[:2]) for i in range(eff_levels - 1)]
        l_bg.append(g_bg[eff_levels - 1])

        l_blend = [lf * gm + lb * (1.0 - gm) for lf, lb, gm in zip(l_fg, l_bg, g_m)]
        blended_roi = l_blend[-1]
        for i in range(eff_levels - 2, -1, -1):
            blended_roi = _upsample2x(blended_roi, l_blend[i].shape[:2]) + l_blend[i]

    out = bg_full.copy()
    out[ry0:ry1, rx0:rx1] = np.clip(blended_roi, 0.0, 1.0)
    if is_uint8:
        return np.round(out * 255.0).astype(np.uint8)
    return out
