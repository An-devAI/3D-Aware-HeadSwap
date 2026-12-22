"""Dual-GPU Asynchronous Producer-Consumer Video Head Swapping Pipeline.

Orchestrates:
  - Producer (`cuda:0`): `FullFrameVideoTracker` + `SemanticHeadParser` +
    `TemporalBackgroundBank` + `HeadOnlyOMGAvatar` (79,936 Multi-LOD Gaussians +
    32D geometric buffers) + `IlluminationHarmonizer`.
  - Consumer (`cuda:1`, FP16): Monocular scene depth fusion + `MaskAndDepthCompositor` +
    `DiffusionVideoHeadBlender` (ControlNet-Depth + `GSControlAdapter` + IP-Adapter +
    Cross-Frame Self-Attention + Differential Latent Masking) + Multi-Band Laplacian
    paste-back + streaming H.264 encode & audio muxing.

Supports 4 ablation modes out-of-the-box:
  - `omg_naive`: Upstream-style crop reenactment (no head-neck isolation or diffusion)
  - `3dgs_only`: Head-Only 3DGS + 3D neck alignment + pyramid paste-back (no harmonization/diffusion)
  - `3dgs_harmonized`: + 3D SH/LAB Illumination Harmonization + TemporalBackgroundBank pre-infill
  - `full`: Complete 3DGS + Harmonization + Temporal 3D-Guided Diffusion Blending
"""

from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
from tqdm import tqdm

from headswap.avatar3d.omg_wrapper import HeadOnlyOMGAvatar
from headswap.diffusion.gs_control_adapter import pack_gs_adapter_inputs
from headswap.diffusion.harmonizer import IlluminationHarmonizer
from headswap.diffusion.mask_compositor import MaskAndDepthCompositor
from headswap.diffusion.video_blender import DiffusionVideoHeadBlender
from headswap.tracker.full_frame_tracker import FullFrameVideoTracker, SourceIdentityPacket, TargetFramePacket
from headswap.tracker.head_parser import ParsedHeadMasks, SemanticHeadParser, TemporalBackgroundBank
from headswap.utils.affine import laplacian_pyramid_paste_back
from headswap.utils.config import AttrDict, resolve_devices, resolve_omg_environment
from headswap.utils.io_video import StreamingVideoWriter, make_ablation_quad_frame, mux_audio_from_source


VALID_MODES = ("full", "3dgs_harmonized", "3dgs_only", "omg_naive")


@dataclass
class _Stage0Item:
    """CPU/pinned-memory packet transferred from GPU 0 producer to GPU 1 consumer."""

    target: TargetFramePacket
    parsed_masks: ParsedHeadMasks
    harmonized_rgb: torch.Tensor      # [3, 512, 512]
    raw_3dgs_rgb: torch.Tensor        # [3, 512, 512]
    alpha_3dgs: torch.Tensor          # [1, 512, 512]
    depth_3dgs: torch.Tensor          # [1, 512, 512]
    normal_3dgs: torch.Tensor         # [3, 512, 512]
    neck_weight_2d: torch.Tensor      # [1, 512, 512]
    gs_features_32d: torch.Tensor     # [32, 512, 512]
    bg_bank_rgb: Optional[torch.Tensor]
    bg_bank_valid: Optional[torch.Tensor]


class DualGPUVideoHeadSwapPipeline:
    """End-to-end One-Shot 3D-Aware Video Head Swapping Coordinator."""

    def __init__(self, cfg: AttrDict, project_root: Optional[Path] = None) -> None:
        self.cfg = cfg
        self.project_root = (project_root or Path(__file__).resolve().parents[1]).resolve()
        self.omg_root, self.assets_dir, self.omg_ckpt = resolve_omg_environment(cfg, self.project_root)
        self.gpu_3dgs, self.gpu_diffusion = resolve_devices(cfg)

        self.tracker = FullFrameVideoTracker(
            assets_dir=self.assets_dir,
            device=self.gpu_3dgs,
            focal_length=float(cfg.tracker.get("focal_length", 12.0)),
            crop_scale=float(cfg.tracker.get("crop_scale", 1.65)),
            crop_size=int(cfg.tracker.get("crop_size", 512)),
            bbox_ema_alpha=float(cfg.tracker.get("bbox_ema_alpha", 0.08)),
        )
        self.parser = SemanticHeadParser(
            model_id=str(cfg.parser.get("model_id", "jonathandinu/face-parsing")),
            device=self.gpu_3dgs,
        )
        self.avatar = HeadOnlyOMGAvatar(
            ckpt_path=self.omg_ckpt,
            assets_dir=self.assets_dir,
            device=self.gpu_3dgs,
            subdivide_times=int(cfg.avatar3d.get("subdivide_times", 2)),
            deterministic_renderer=bool(cfg.avatar3d.get("deterministic_renderer", True)),
            align_neck_joint=bool(cfg.avatar3d.get("align_neck_joint", True)),
            scale_clamp=tuple(cfg.avatar3d.get("scale_clamp", [0.90, 1.10])),
            neck_taper_power=float(cfg.avatar3d.get("neck_taper_power", 1.5)),
        )
        self.harmonizer = IlluminationHarmonizer(
            enable_sh_relighting=bool(cfg.harmonizer.get("enable_sh_relighting", True)),
            sh_blend_weight=float(cfg.harmonizer.get("sh_blend_weight", 0.45)),
            enable_lab_transfer=bool(cfg.harmonizer.get("enable_lab_transfer", True)),
            lab_blend_weight=float(cfg.harmonizer.get("lab_blend_weight", 0.65)),
            temporal_ema_decay=float(cfg.harmonizer.get("temporal_ema_decay", 0.85)),
        )
        self.compositor = MaskAndDepthCompositor(
            core_alpha_thresh=float(cfg.compositor.get("core_alpha_thresh", 0.88)),
            core_erode_px=int(cfg.compositor.get("core_erode_px", 9)),
            seam_dilate_px=int(cfg.compositor.get("seam_dilate_px", 18)),
            disocc_dilate_px=int(cfg.compositor.get("disocc_dilate_px", 10)),
            hair_denoise_weight=float(cfg.compositor.get("hair_denoise_weight", 0.35)),
            feather_sigma=float(cfg.compositor.get("feather_sigma", 5.0)),
        )

        refiner_dir = cfg.paths.get("refiner_ckpt_dir")
        if refiner_dir:
            refiner_dir = (self.project_root / str(refiner_dir)).resolve()
        self.blender: Optional[DiffusionVideoHeadBlender] = None
        self._refiner_dir = refiner_dir

    def _ensure_blender(self) -> DiffusionVideoHeadBlender:
        if self.blender is None:
            diff_cfg = AttrDict(self.cfg.diffusion.to_dict())
            diff_cfg.dtype_diffusion = self.cfg.devices.get("dtype_diffusion", "float16")
            self.blender = DiffusionVideoHeadBlender(
                cfg_diffusion=diff_cfg,
                cfg_compositor=self.cfg.compositor,
                device=self.gpu_diffusion,
                refiner_ckpt_dir=self._refiner_dir,
            )
            self.blender.load()
        return self.blender

    def _produce_stage0_packet(
        self,
        source: SourceIdentityPacket,
        tgt_pkt: TargetFramePacket,
        bg_bank: Optional[TemporalBackgroundBank],
        mode: str,
    ) -> _Stage0Item:
        """Execute all GPU 0 (`cuda:0`) operations for a single frame."""
        parsed = self.parser.parse(tgt_pkt.raw_crop_512)
        if bg_bank is not None:
            bg_bank.update(tgt_pkt.full_rgb_u8, parsed, tgt_pkt.inv_affine_2x3)
            bg_rgb, bg_valid = bg_bank.query_crop(tgt_pkt.affine_2x3, crop_size=512)
        else:
            bg_rgb, bg_valid = None, None

        out_3d = self.avatar.render_frames(source, [tgt_pkt])
        raw_rgb = out_3d.rgb_512[0].cpu()
        alpha = out_3d.alpha_3dgs[0].cpu()
        depth = out_3d.depth_3dgs[0].cpu()
        normal = out_3d.normal_3dgs[0].cpu()
        tgt_normal = out_3d.target_normal_512[0].cpu()
        neck_w = out_3d.neck_weight_2d[0].cpu()
        gs_feat = out_3d.gs_features_32d[0].cpu()

        if mode in ("full", "3dgs_harmonized"):
            skin_mask = (parsed.face_skin_mask + parsed.neck_mask).clamp(0.0, 1.0)
            harm_rgb = self.harmonizer.harmonize_frame(
                src_3dgs_rgb=raw_rgb,
                alpha_3dgs=alpha,
                normal_3dgs=normal,
                neck_weight_2d=neck_w,
                target_crop_rgb=tgt_pkt.raw_crop_512,
                target_normal=tgt_normal,
                target_skin_mask=skin_mask,
            )
        else:
            harm_rgb = raw_rgb

        return _Stage0Item(
            target=tgt_pkt,
            parsed_masks=parsed,
            harmonized_rgb=harm_rgb,
            raw_3dgs_rgb=out_3d.raw_sr_rgb_512[0].cpu(),
            alpha_3dgs=alpha,
            depth_3dgs=depth,
            normal_3dgs=normal,
            neck_weight_2d=neck_w,
            gs_features_32d=gs_feat,
            bg_bank_rgb=bg_rgb,
            bg_bank_valid=bg_valid,
        )

    def run(
        self,
        source_image_path: str | Path,
        target_video_path: str | Path,
        output_video_path: str | Path,
        mode: str = "full",
        save_ablation_grid: bool = False,
        force_retrack: bool = False,
    ) -> Dict[str, object]:
        """Run end-to-end One-Shot Video Head Swapping and return execution statistics."""
        if mode not in VALID_MODES:
            raise ValueError(f"Invalid mode '{mode}'. Choose from {VALID_MODES}.")

        t_start = time.time()
        if torch.cuda.is_available():
            try:
                torch.cuda.init()
                for idx in range(torch.cuda.device_count()):
                    torch.cuda.reset_peak_memory_stats(f"cuda:{idx}")
            except Exception:
                pass

        self.harmonizer.reset_temporal_state()
        cache_dir = (self.project_root / str(self.cfg.paths.get("cache_dir", "./cache"))).resolve()
        max_frames = self.cfg.video.get("max_frames")

        print(f"[Stage 1] Tracking source identity on {self.gpu_3dgs}: {source_image_path}")
        source_pkt = self.tracker.track_source_image(source_image_path)
        self.avatar.reconstruct_source(source_pkt, force=True)

        print(f"[Stage 2] Tracking target video FLAME + smooth affine crops: {target_video_path}")
        fps_in, full_hw, total_frames, frame_iter = self.tracker.iter_target_video(
            target_video_path,
            cache_dir=cache_dir,
            max_frames=max_frames,
            force_retrack=force_retrack,
        )
        fps_out = float(self.cfg.video.get("output_fps") or fps_in)
        crf = int(self.cfg.video.get("crf", 18))

        bg_bank = (
            TemporalBackgroundBank(full_hw=full_hw)
            if bool(self.cfg.tracker.get("use_background_bank", True))
            else None
        )

        blender: Optional[DiffusionVideoHeadBlender] = None
        if mode == "full":
            print(f"[Stage 3] Loading Temporal 3D-Guided Diffusion Blender on {self.gpu_diffusion}...")
            blender = self._ensure_blender()
            blender.reset_video_state()

        out_path = Path(output_video_path).resolve()
        ablation_path = out_path.with_name(f"{out_path.stem}_ablation.mp4") if save_ablation_grid else None

        main_writer = StreamingVideoWriter(out_path, width=full_hw[1], height=full_hw[0], fps=fps_out, crf=crf)
        ablation_writer: Optional[StreamingVideoWriter] = None

        micro_bs = int(self.cfg.diffusion.get("micro_batch_size", 4)) if mode == "full" else 1
        dual_async = (self.gpu_3dgs != self.gpu_diffusion) and (mode == "full")
        q_size = int(self.cfg.devices.get("queue_max_size", 8))

        processed_frames = 0
        chunk_counter = 0

        def _consume_chunk(chunk: List[_Stage0Item], is_first: bool) -> None:
            nonlocal processed_frames, ablation_writer
            if not chunk:
                return

            # Compute coarse 3DGS-only paste-back frame for baseline / ablation grid
            coarse_full_frames: List[np.ndarray] = []
            for item in chunk:
                head_only_mask = (item.alpha_3dgs[0] * item.neck_weight_2d[0]).numpy()
                head_only_u8 = (item.raw_3dgs_rgb.permute(1, 2, 0).numpy() * 255.0).clip(0, 255).astype(np.uint8)
                coarse_full = laplacian_pyramid_paste_back(
                    full_frame_rgb=item.target.full_rgb_u8,
                    swapped_crop_rgb=head_only_u8,
                    paste_mask_crop=head_only_mask,
                    inv_affine_2x3=item.target.inv_affine_2x3,
                    levels=int(self.cfg.compositor.get("pyramid_levels", 4)),
                )
                coarse_full_frames.append(coarse_full)

            if mode == "omg_naive":
                for idx, item in enumerate(chunk):
                    naive_u8 = (item.raw_3dgs_rgb.permute(1, 2, 0).numpy() * 255.0).clip(0, 255).astype(np.uint8)
                    full_out = laplacian_pyramid_paste_back(
                        full_frame_rgb=item.target.full_rgb_u8,
                        swapped_crop_rgb=naive_u8,
                        paste_mask_crop=np.ones((512, 512), dtype=np.float32),
                        inv_affine_2x3=item.target.inv_affine_2x3,
                        levels=1,
                    )
                    main_writer.write(full_out)
                    processed_frames += 1
                return

            if mode == "3dgs_only":
                for idx, full_out in enumerate(coarse_full_frames):
                    main_writer.write(full_out)
                    processed_frames += 1
                return

            # Build 4-zone composite & fused 3D depth
            if mode == "full" and blender is not None:
                tgt_crops_b = torch.stack([it.target.raw_crop_512 for it in chunk], dim=0)
                scene_depths = blender.estimate_scene_depth_batch(tgt_crops_b)
            else:
                scene_depths = [None] * len(chunk)

            composites = [
                self.compositor.build(
                    harmonized_3dgs_rgb=it.harmonized_rgb,
                    alpha_3dgs=it.alpha_3dgs,
                    depth_3dgs=it.depth_3dgs,
                    neck_weight_2d=it.neck_weight_2d,
                    target_crop_rgb=it.target.raw_crop_512,
                    target_masks=it.parsed_masks,
                    target_scene_depth_1hw=scene_depths[i],
                    bg_bank_rgb=it.bg_bank_rgb,
                    bg_bank_valid=it.bg_bank_valid,
                )
                for i, it in enumerate(chunk)
            ]

            if mode == "3dgs_harmonized":
                refined_crops = [c.coarse_composite_512 for c in composites]
            else:
                assert blender is not None
                gs_inp = None
                if blender.gs_adapter is not None:
                    gs_inp = pack_gs_adapter_inputs(
                        gs_features_32d=torch.stack([it.gs_features_32d for it in chunk], dim=0),
                        alpha_3dgs=torch.stack([it.alpha_3dgs for it in chunk], dim=0),
                        depth_3dgs=torch.stack([it.depth_3dgs for it in chunk], dim=0),
                        normal_3dgs=torch.stack([it.normal_3dgs for it in chunk], dim=0),
                    )
                refined_crops = blender.refine_micro_batch(
                    source_crop_512=source_pkt.raw_crop_512,
                    composites=composites,
                    gs_adapter_inputs_b37hw=gs_inp,
                    is_first_chunk=is_first,
                )

            for i, it in enumerate(chunk):
                crop_u8 = (
                    refined_crops[i].detach().clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255.0
                ).round().astype(np.uint8)
                p_mask = composites[i].paste_back_mask[0].detach().clamp(0, 1).cpu().numpy()
                final_full = laplacian_pyramid_paste_back(
                    full_frame_rgb=it.target.full_rgb_u8,
                    swapped_crop_rgb=crop_u8,
                    paste_mask_crop=p_mask,
                    inv_affine_2x3=it.target.inv_affine_2x3,
                    levels=int(self.cfg.compositor.get("pyramid_levels", 4)),
                )
                main_writer.write(final_full)

                if save_ablation_grid and ablation_path is not None:
                    quad = make_ablation_quad_frame(
                        source_rgb=source_pkt.full_rgb_u8,
                        target_rgb=it.target.full_rgb_u8,
                        coarse_3dgs_rgb=coarse_full_frames[i],
                        final_swapped_rgb=final_full,
                        panel_height=min(full_hw[0], 512),
                    )
                    if ablation_writer is None:
                        ablation_writer = StreamingVideoWriter(
                            ablation_path,
                            width=quad.shape[1],
                            height=quad.shape[0],
                            fps=fps_out,
                            crf=crf,
                        )
                    ablation_writer.write(quad)

                processed_frames += 1

        try:
            pbar = tqdm(total=total_frames, desc=f"HeadSwap [{mode}] ({self.gpu_3dgs} -> {self.gpu_diffusion})")
            if dual_async:
                item_q: queue.Queue = queue.Queue(maxsize=q_size)
                prod_err: List[BaseException] = []
                sentinel = object()

                def _producer_worker() -> None:
                    try:
                        if self.gpu_3dgs.startswith("cuda"):
                            torch.cuda.set_device(torch.device(self.gpu_3dgs))
                        for tgt_pkt in frame_iter:
                            pkt0 = self._produce_stage0_packet(source_pkt, tgt_pkt, bg_bank, mode)
                            item_q.put(pkt0)
                    except BaseException as exc:
                        prod_err.append(exc)
                    finally:
                        item_q.put(sentinel)

                prod_thread = threading.Thread(target=_producer_worker, daemon=True)
                prod_thread.start()

                if self.gpu_diffusion.startswith("cuda"):
                    torch.cuda.set_device(torch.device(self.gpu_diffusion))

                buf: List[_Stage0Item] = []
                while True:
                    elem = item_q.get()
                    if elem is sentinel:
                        if buf:
                            _consume_chunk(buf, is_first=(chunk_counter == 0))
                            pbar.update(len(buf))
                            chunk_counter += 1
                            buf.clear()
                        break
                    buf.append(elem)
                    if len(buf) >= micro_bs:
                        _consume_chunk(buf, is_first=(chunk_counter == 0))
                        pbar.update(len(buf))
                        chunk_counter += 1
                        buf.clear()

                prod_thread.join()
                if prod_err:
                    raise prod_err[0]
            else:
                buf = []
                for tgt_pkt in frame_iter:
                    pkt0 = self._produce_stage0_packet(source_pkt, tgt_pkt, bg_bank, mode)
                    buf.append(pkt0)
                    if len(buf) >= micro_bs:
                        _consume_chunk(buf, is_first=(chunk_counter == 0))
                        pbar.update(len(buf))
                        chunk_counter += 1
                        buf.clear()
                if buf:
                    _consume_chunk(buf, is_first=(chunk_counter == 0))
                    pbar.update(len(buf))
                    chunk_counter += 1
                    buf.clear()
            pbar.close()
        finally:
            main_writer.close()
            if ablation_writer is not None:
                ablation_writer.close()

        if bool(self.cfg.video.get("keep_audio", True)) and Path(target_video_path).is_file():
            mux_audio_from_source(out_path, target_video_path, out_path)
            if ablation_path is not None and ablation_path.exists():
                mux_audio_from_source(ablation_path, target_video_path, ablation_path)

        elapsed = max(time.time() - t_start, 1e-4)
        vram_gb = {}
        if torch.cuda.is_available():
            for idx in range(torch.cuda.device_count()):
                try:
                    vram_gb[f"cuda:{idx}_peak_gb"] = round(
                        torch.cuda.max_memory_allocated(f"cuda:{idx}") / (1024 ** 3), 2
                    )
                except Exception:
                    pass

        stats = {
            "output_video": str(out_path),
            "ablation_video": str(ablation_path) if ablation_path and ablation_path.exists() else None,
            "mode": mode,
            "frames": processed_frames,
            "elapsed_sec": round(elapsed, 2),
            "avg_fps": round(processed_frames / elapsed, 2),
            **vram_gb,
        }
        print("[HeadSwap Summary]", stats)
        return stats
