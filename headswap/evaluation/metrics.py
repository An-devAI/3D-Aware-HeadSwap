"""Quantitative Evaluation Metrics for 3D-Aware Video Head Swapping.

Supports two standard experimental protocols:
1. Paired / Self-Reenactment Reconstruction (`--same_id`):
   - `PSNR` (dB, higher is better)
   - `SSIM` (higher is better)
   - `LPIPS` (lower is better)
2. Cross-Identity Video Head Swapping (arbitrary source ID -> target driving video):
   - `ID-Sim (CSIM)` (ArcFace cosine similarity to source image, higher is better)
   - `Exp-L1` (FLAME expression code L1 distance to driving video, lower is better)
   - `Pose-L1` (FLAME pose + rotation L1 distance to driving video, lower is better)
   - `AKD` (Normalized 2D facial landmark distance to driving video, lower is better)
   - `Warp-Err` (Motion-compensated optical-flow temporal warping error, lower = less flicker!)
   - `Seam-Grad` (Excess gradient discontinuity along neck-collar & head border, lower is better)
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from headswap.tracker.full_frame_tracker import FullFrameVideoTracker
from headswap.tracker.head_parser import SemanticHeadParser
from headswap.utils.affine import warp_crop_from_full
from headswap.utils.config import working_directory_with_assets
from headswap.utils.io_video import StreamingVideoReader


def compute_psnr(img_a_01: np.ndarray, img_b_01: np.ndarray) -> float:
    mse = float(np.mean((img_a_01.astype(np.float64) - img_b_01.astype(np.float64)) ** 2))
    if mse < 1e-10:
        return 100.0
    return 10.0 * math.log10(1.0 / mse)


def compute_ssim_simple(img_a_01: np.ndarray, img_b_01: np.ndarray) -> float:
    """Standard 11x11 Gaussian window SSIM over RGB `[H, W, 3]` in `[0, 1]`."""
    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    a = img_a_01.astype(np.float32)
    b = img_b_01.astype(np.float32)

    mu_a = cv2.GaussianBlur(a, (11, 11), 1.5)
    mu_b = cv2.GaussianBlur(b, (11, 11), 1.5)
    mu_a2 = mu_a * mu_a
    mu_b2 = mu_b * mu_b
    mu_ab = mu_a * mu_b

    sigma_a2 = cv2.GaussianBlur(a * a, (11, 11), 1.5) - mu_a2
    sigma_b2 = cv2.GaussianBlur(b * b, (11, 11), 1.5) - mu_b2
    sigma_ab = cv2.GaussianBlur(a * b, (11, 11), 1.5) - mu_ab

    num = (2.0 * mu_ab + c1) * (2.0 * sigma_ab + c2)
    den = (mu_a2 + mu_b2 + c1) * (sigma_a2 + sigma_b2 + c2)
    return float(np.mean(num / np.maximum(den, 1e-8)))


def compute_seam_gradient_jump(
    swapped_crop_01: np.ndarray,
    target_crop_01: np.ndarray,
    head_neck_mask_01: np.ndarray,
) -> float:
    """Excess gradient magnitude jump along the 11px head/neck transition contour."""
    m_u8 = (head_neck_mask_01 * 255.0).clip(0, 255).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    ring = (cv2.dilate(m_u8, kernel) - cv2.erode(m_u8, kernel)) > 32
    if not np.any(ring):
        return 0.0

    def _grad_mag(rgb: np.ndarray) -> np.ndarray:
        gray = np.mean(rgb.astype(np.float32), axis=-1)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        return np.hypot(gx, gy)

    g_swap = _grad_mag(swapped_crop_01)
    g_tgt = _grad_mag(target_crop_01)
    # Only penalize excess sharp edges introduced above natural target edge contrast
    excess = np.maximum(g_swap[ring] - g_tgt[ring], 0.0)
    return float(np.mean(excess))


def compute_temporal_warp_error(
    prev_swap_01: np.ndarray,
    cur_swap_01: np.ndarray,
    prev_tgt_01: np.ndarray,
    cur_tgt_01: np.ndarray,
) -> float:
    """Blind video temporal stability metric (`Warp-Err`, Lai et al. ECCV / CVPR standard).

    Computes optical flow on the driving target video `cur_tgt -> prev_tgt`, warps
    `prev_swap` into `cur_swap`, and weights pixel L1 error by non-occlusion confidence.
    """
    prev_g = cv2.cvtColor((prev_tgt_01 * 255.0).clip(0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    cur_g = cv2.cvtColor((cur_tgt_01 * 255.0).clip(0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    flow = cv2.calcOpticalFlowFarneback(prev_g, cur_g, None, 0.5, 3, 15, 3, 5, 1.2, 0)

    h, w = cur_g.shape
    yy, xx = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")
    map_x = xx - flow[..., 0]
    map_y = yy - flow[..., 1]

    warped_tgt = cv2.remap(prev_tgt_01, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    warped_swap = cv2.remap(prev_swap_01, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)

    occ_weight = np.exp(-35.0 * np.mean(np.abs(cur_tgt_01 - warped_tgt), axis=-1, keepdims=True))
    err = occ_weight * np.abs(cur_swap_01 - warped_swap)
    return float(np.mean(err))


class VideoHeadSwapEvaluator:
    """Runs full quantitative evaluation over a swapped output video."""

    def __init__(
        self,
        assets_dir: Path,
        device: str = "cuda:0",
        parser_model_id: str = "jonathandinu/face-parsing",
    ) -> None:
        self.assets_dir = Path(assets_dir).resolve()
        self.device = device
        self.tracker = FullFrameVideoTracker(assets_dir=self.assets_dir, device=device)
        self.parser = SemanticHeadParser(model_id=parser_model_id, device=device)
        self._lpips_fn = None
        self._fa = None

    def _get_lpips(self):
        if self._lpips_fn is None:
            import lpips

            self._lpips_fn = lpips.LPIPS(net="squeeze", verbose=False).to(self.device).eval()
        return self._lpips_fn

    def _get_face_alignment(self):
        if self._fa is None:
            import face_alignment

            try:
                ltype = face_alignment.LandmarksType.TWO_D
            except AttributeError:
                ltype = face_alignment.LandmarksType._2D
            self._fa = face_alignment.FaceAlignment(ltype, flip_input=False, device=self.device)
        return self._fa

    @torch.no_grad()
    def evaluate_video(
        self,
        source_image_path: str | Path,
        target_video_path: str | Path,
        swapped_video_path: str | Path,
        same_id: bool = False,
        max_frames: Optional[int] = 150,
        frame_stride: int = 2,
        cache_dir: Optional[Path] = None,
    ) -> Dict[str, float]:
        src_pkt = self.tracker.track_source_image(source_image_path)
        src_id_vec = src_pkt.arcface_emb  # [512]

        _, _, _, tgt_iter = self.tracker.iter_target_video(
            target_video_path, cache_dir=cache_dir, max_frames=max_frames
        )
        swap_reader = iter(StreamingVideoReader(swapped_video_path, max_frames=max_frames))

        engine = self.tracker._ensure_engine()
        lpips_fn = self._get_lpips()
        fa = self._get_face_alignment()

        id_sims: List[float] = []
        exp_errs: List[float] = []
        pose_errs: List[float] = []
        akd_errs: List[float] = []
        warp_errs: List[float] = []
        seam_grads: List[float] = []
        psnrs: List[float] = []
        ssims: List[float] = []
        lpips_vals: List[float] = []

        prev_swap_crop: Optional[np.ndarray] = None
        prev_tgt_crop: Optional[np.ndarray] = None

        for fidx, tgt_pkt in enumerate(tgt_iter):
            try:
                _, swap_full_u8 = next(swap_reader)
            except StopIteration:
                break

            # Resize swapped frame if dimensions differ by 1px due to H.264 even-dimension rounding
            th, tw = tgt_pkt.full_rgb_u8.shape[:2]
            if swap_full_u8.shape[:2] != (th, tw):
                swap_full_u8 = cv2.resize(swap_full_u8, (tw, th), interpolation=cv2.INTER_LINEAR)

            swap_crop_u8 = warp_crop_from_full(swap_full_u8, tgt_pkt.affine_2x3, crop_size=512)
            swap_crop_01 = swap_crop_u8.astype(np.float32) / 255.0
            tgt_crop_01 = tgt_pkt.raw_crop_512.permute(1, 2, 0).numpy()

            # Temporal Warp-Err on every consecutive frame!
            if prev_swap_crop is not None and prev_tgt_crop is not None:
                warp_errs.append(
                    compute_temporal_warp_error(prev_swap_crop, swap_crop_01, prev_tgt_crop, tgt_crop_01)
                )
            prev_swap_crop = swap_crop_01
            prev_tgt_crop = tgt_crop_01

            if fidx % max(frame_stride, 1) != 0:
                continue

            # 1. Paired reconstruction metrics (especially meaningful for self-reenactment)
            if same_id:
                psnrs.append(compute_psnr(swap_crop_01, tgt_crop_01))
                ssims.append(compute_ssim_simple(swap_crop_01, tgt_crop_01))
                ta = torch.from_numpy(swap_crop_01 * 2.0 - 1.0).permute(2, 0, 1).unsqueeze(0).to(self.device)
                tb = torch.from_numpy(tgt_crop_01 * 2.0 - 1.0).permute(2, 0, 1).unsqueeze(0).to(self.device)
                lpips_vals.append(float(lpips_fn(ta, tb).item()))

            # 2. ArcFace Identity Cosine Similarity
            swap_id_vec = self.tracker.extract_arcface_embedding(swap_crop_u8)
            if swap_id_vec.norm() > 0.1 and src_id_vec.norm() > 0.1:
                id_sims.append(float(F.cosine_similarity(src_id_vec.unsqueeze(0), swap_id_vec.unsqueeze(0)).item()))

            # 3. Re-estimate FLAME Expression & Pose on swapped crop via EMICA
            with working_directory_with_assets(self.assets_dir):
                swap_t255 = torch.from_numpy(swap_crop_u8).permute(2, 0, 1).float().to(self.device)
                emica_in = engine.emica_data_engine(swap_t255, f"eval_{fidx}")
                if emica_in is not None:
                    batch_in = {
                        k: v.unsqueeze(0).to(self.device) if isinstance(v, torch.Tensor) else v
                        for k, v in emica_in.items()
                    }
                    emica_out = engine.emica_encoder(batch_in)
                    pred_exp = emica_out["expcode"][0].cpu()
                    pred_jaw = emica_out["jawpose"][0].cpu()
                    exp_errs.append(float(F.l1_loss(pred_exp, tgt_pkt.t_exp).item()))
                    pose_errs.append(float(F.l1_loss(pred_jaw, tgt_pkt.t_pose[3:]).item()))

            # 4. Normalized 2D Landmark AKD
            lmk_tgt = fa.get_landmarks( (tgt_crop_01 * 255.0).astype(np.uint8) )
            lmk_swp = fa.get_landmarks(swap_crop_u8)
            if lmk_tgt and lmk_swp:
                lt, ls = lmk_tgt[0], lmk_swp[0]
                iod = float(np.linalg.norm(lt[36] - lt[45]))
                akd_errs.append(float(np.mean(np.linalg.norm(lt - ls, axis=-1)) / max(iod, 1.0)))

            # 5. Seam Gradient Discontinuity
            parsed = self.parser.parse(torch.from_numpy(swap_crop_01).permute(2, 0, 1))
            hn_mask = (parsed.head_mask + parsed.neck_mask).clamp(0, 1)[0].numpy()
            seam_grads.append(compute_seam_gradient_jump(swap_crop_01, tgt_crop_01, hn_mask))

        def _mean(xs: List[float]) -> float:
            return round(float(np.mean(xs)), 5) if xs else float("nan")

        results = {
            "ID-Sim_up": _mean(id_sims),
            "Exp-L1_down": _mean(exp_errs),
            "JawPose-L1_down": _mean(pose_errs),
            "AKD-Norm_down": _mean(akd_errs),
            "Warp-Err_down": _mean(warp_errs),
            "Seam-Grad_down": _mean(seam_grads),
        }
        if same_id:
            results.update(
                {
                    "PSNR_up": _mean(psnrs),
                    "SSIM_up": _mean(ssims),
                    "LPIPS_down": _mean(lpips_vals),
                }
            )
        return results
