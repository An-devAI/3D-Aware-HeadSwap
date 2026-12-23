#!/usr/bin/env python3
"""Self-Supervised Pseudo-Paired Fine-Tuning of `GSControlAdapter + UNet LoRA` on Kaggle Dual T4.

Training Paradigm (Self-Swapping Supervision with Synthetic Silhouette Disocclusion):
1. GPU 0 (`cuda:0`, frozen teacher):
   - Loads talking-head video clips (`--video_dir`, e.g. VFHQ / CelebV-HQ / HDTF or demo videos).
   - Samples distant frame pairs `(I_src = frame_{t0}, I_tgt = frame_{tk})` from the same clip.
   - Applies random photometric jitter (hue/brightness/contrast) to `I_src` to simulate
     cross-identity illumination mismatch.
   - Reconstructs Multi-LOD Head-Only 3DGS from `I_src` and renders at `I_tgt`'s pose/expression,
     producing `[gs_features_32d(32), alpha(1), depth(1), normal(3)]` (37 channels).
   - Perturbs `target_head_mask` with random morphological dilation to simulate disoccluded
     background holes from larger target hairstyles.
2. GPU 1 (`cuda:1`, trainable student in FP16 + 8-bit AdamW + gradient checkpointing):
   - Trains `GSControlAdapter` (~1.6M params) + `UNet LoRA` (`rank=16`) to reconstruct
     ground-truth `I_tgt` cleanly across the neck-collar seam, hair, and disocclusion ring.
   - Saves checkpoints directly compatible with `swap_video.py --refiner_ckpt <dir>`.
"""

from __future__ import annotations

import argparse
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from tqdm import tqdm

from headswap.avatar3d.omg_wrapper import HeadOnlyOMGAvatar
from headswap.diffusion.gs_control_adapter import GSControlAdapter, pack_gs_adapter_inputs
from headswap.diffusion.harmonizer import IlluminationHarmonizer
from headswap.diffusion.mask_compositor import MaskAndDepthCompositor
from headswap.tracker.full_frame_tracker import FullFrameVideoTracker, SourceIdentityPacket, TargetFramePacket
from headswap.tracker.head_parser import ParsedHeadMasks, SemanticHeadParser
from headswap.utils.config import load_config, resolve_devices, resolve_omg_environment


@dataclass
class _ClipCache:
    video_path: Path
    frames: List[TargetFramePacket]
    masks: List[ParsedHeadMasks]


def _photometric_jitter_source(img_chw_01: torch.Tensor, rng: random.Random) -> torch.Tensor:
    """Perturb source lighting/color so the refiner learns true seam & lighting harmonization."""
    x = img_chw_01.clone()
    x = TF.adjust_brightness(x, rng.uniform(0.84, 1.18))
    x = TF.adjust_contrast(x, rng.uniform(0.86, 1.16))
    x = TF.adjust_saturation(x, rng.uniform(0.88, 1.15))
    x = TF.adjust_hue(x, rng.uniform(-0.04, 0.04))
    return x.clamp(0.0, 1.0)


def _frame_to_source_packet(
    tracker: FullFrameVideoTracker,
    pkt: TargetFramePacket,
    head_masks: ParsedHeadMasks,
    rng: random.Random,
    clip_tag: str,
) -> SourceIdentityPacket:
    """Convert a tracked video frame into a photometrically jittered `SourceIdentityPacket`."""
    from core.data.loader_track import build_points_planes

    jittered_crop = _photometric_jitter_source(pkt.raw_crop_512, rng)
    fg_mask = (head_masks.head_mask + head_masks.neck_mask).clamp(0.0, 1.0)
    matted = jittered_crop * fg_mask
    f_img_518 = TF.resize(matted, [518, 518], antialias=True)
    f_planes = build_points_planes(tracker.point_plane_size, pkt.t_transform)
    return SourceIdentityPacket(
        name=f"{clip_tag}_{pkt.frame_idx}_{rng.randint(0, 999999)}",
        full_rgb_u8=pkt.full_rgb_u8,
        raw_crop_512=jittered_crop,
        matted_image_512=matted,
        f_image_518=f_img_518,
        f_shape=pkt.t_shape,
        f_exp=pkt.t_exp,
        f_pose=pkt.t_pose,
        f_eye=pkt.t_eye,
        f_transform=pkt.t_transform,
        f_planes=f_planes,
        arcface_emb=torch.zeros(512, dtype=torch.float32),
    )


def _dilate_mask_random(mask_1hw: torch.Tensor, max_radius: int, rng: random.Random) -> torch.Tensor:
    rad = rng.randint(4, max(4, max_radius))
    arr = (mask_1hw[0].numpy() * 255.0).clip(0, 255).astype(np.uint8)
    # Anisotropic ellipse simulates wide/long target hair protruding beyond source head
    rx = rad
    ry = max(3, int(rad * rng.uniform(0.6, 1.5)))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rx + 1, 2 * ry + 1))
    dil = cv2.dilate(arr, kernel, iterations=1)
    return torch.from_numpy(dil.astype(np.float32) / 255.0).unsqueeze(0)


def _sobel_grad(img_bchw: torch.Tensor) -> torch.Tensor:
    kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], device=img_bchw.device, dtype=img_bchw.dtype).view(1, 1, 3, 3)
    ky = kx.transpose(-1, -2)
    c = img_bchw.shape[1]
    gx = F.conv2d(img_bchw, kx.expand(c, 1, 3, 3), padding=1, groups=c)
    gy = F.conv2d(img_bchw, ky.expand(c, 1, 3, 3), padding=1, groups=c)
    return (gx.abs() + gy.abs())


def prepare_training_clips(
    video_dir: Path,
    tracker: FullFrameVideoTracker,
    parser: SemanticHeadParser,
    cache_dir: Path,
    frames_per_clip: int = 32,
    max_clips: int = 40,
) -> List[_ClipCache]:
    videos = sorted(p for p in video_dir.rglob("*.mp4") if "tracked" not in p.name and "ablation" not in p.name)
    if not videos:
        raise FileNotFoundError(f"No .mp4 training clips found in {video_dir}")
    videos = videos[:max_clips]

    clips: List[_ClipCache] = []
    for vpath in tqdm(videos, desc="Caching FLAME + Semantic Masks for Training Clips"):
        try:
            _, _, _, f_iter = tracker.iter_target_video(vpath, cache_dir=cache_dir, max_frames=frames_per_clip)
            frames = list(f_iter)
            if len(frames) < 4:
                continue
            crops_b = torch.stack([f.raw_crop_512 for f in frames], dim=0)
            masks: List[ParsedHeadMasks] = []
            for start in range(0, len(frames), 8):
                masks.extend(parser.parse_batch(crops_b[start : start + 8]))
            clips.append(_ClipCache(video_path=vpath, frames=frames, masks=masks))
        except Exception as exc:
            print(f"[WARN] Skipping clip {vpath.name}: {exc}")

    if not clips:
        raise RuntimeError("No valid clips with >= 4 tracked face frames could be prepared.")
    return clips


def save_refiner_checkpoint(
    out_dir: Path,
    gs_adapter: GSControlAdapter,
    unet,
    step: int,
) -> Path:
    from diffusers import StableDiffusionInpaintPipeline
    from diffusers.utils import convert_state_dict_to_diffusers
    from peft.utils import get_peft_model_state_dict

    ckpt_dir = out_dir / f"step_{step:06d}" if step >= 0 else out_dir / "final"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.save(gs_adapter.state_dict(), ckpt_dir / "gs_control_adapter.pt")
    lora_dir = ckpt_dir / "unet_lora"
    lora_dir.mkdir(parents=True, exist_ok=True)
    unet_lora_layers = convert_state_dict_to_diffusers(get_peft_model_state_dict(unet))
    StableDiffusionInpaintPipeline.save_lora_weights(
        save_directory=str(lora_dir),
        unet_lora_layers=unet_lora_layers,
        safe_serialization=True,
    )
    return ckpt_dir


def main() -> None:
    ap = argparse.ArgumentParser(description="Fine-tune GSControlAdapter + UNet LoRA on Kaggle Dual T4")
    ap.add_argument("--video_dir", required=True, type=str, help="Folder of talking-head .mp4 clips")
    ap.add_argument("--output_dir", default="ckpts/refiner_finetuned", type=str, help="Checkpoint output directory")
    ap.add_argument(
        "--config",
        default=str(Path(__file__).resolve().parent / "configs" / "default_dual_t4.yaml"),
        type=str,
    )
    ap.add_argument("--max_steps", default=None, type=int)
    ap.add_argument("--save_every", default=None, type=int)
    ap.add_argument("--frames_per_clip", default=32, type=int)
    ap.add_argument("--max_clips", default=40, type=int)
    ap.add_argument("--seed", default=42, type=int)
    ap.add_argument("--override", nargs="*", default=None)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    cfg = load_config(args.config, overrides=args.override)
    if args.max_steps is not None:
        cfg.train.max_steps = args.max_steps
    if args.save_every is not None:
        cfg.train.save_every = args.save_every

    project_root = Path(__file__).resolve().parent
    _, assets_dir, omg_ckpt = resolve_omg_environment(cfg, project_root)
    gpu_3dgs, gpu_diff = resolve_devices(cfg)
    cache_dir = (project_root / str(cfg.paths.get("cache_dir", "./cache"))).resolve()
    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[Dual-GPU Trainer] Teacher 3DGS={gpu_3dgs} | Student Diffusion={gpu_diff}")

    # 1. Initialize Frozen 3DGS Teacher on GPU 0
    tracker = FullFrameVideoTracker(assets_dir=assets_dir, device=gpu_3dgs)
    parser = SemanticHeadParser(model_id=str(cfg.parser.model_id), device=gpu_3dgs)
    clips = prepare_training_clips(
        Path(args.video_dir).resolve(),
        tracker=tracker,
        parser=parser,
        cache_dir=cache_dir,
        frames_per_clip=args.frames_per_clip,
        max_clips=args.max_clips,
    )

    avatar = HeadOnlyOMGAvatar(
        ckpt_path=omg_ckpt,
        assets_dir=assets_dir,
        device=gpu_3dgs,
        subdivide_times=int(cfg.avatar3d.get("subdivide_times", 2)),
        deterministic_renderer=True,
        align_neck_joint=True,
    )
    avatar.load()

    harmonizer = IlluminationHarmonizer(temporal_ema_decay=0.0)
    compositor = MaskAndDepthCompositor(
        core_erode_px=int(cfg.compositor.get("core_erode_px", 9)),
        seam_dilate_px=int(cfg.compositor.get("seam_dilate_px", 18)),
    )

    # 2. Initialize Trainable Student (`GSControlAdapter` + `UNet LoRA`) on GPU 1
    from diffusers import AutoencoderKL, ControlNetModel, DDPMScheduler, UNet2DConditionModel
    from peft import LoraConfig
    from transformers import CLIPTextModel, CLIPTokenizer

    dev_d = torch.device(gpu_diff)
    amp_dtype = torch.float16 if dev_d.type == "cuda" else torch.float32
    base_id = str(cfg.diffusion.base_model_id)
    cn_id = str(cfg.diffusion.controlnet_id)

    tokenizer = CLIPTokenizer.from_pretrained(base_id, subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(base_id, subfolder="text_encoder", torch_dtype=amp_dtype).to(dev_d).eval()
    vae = AutoencoderKL.from_pretrained(base_id, subfolder="vae", torch_dtype=amp_dtype).to(dev_d).eval()
    controlnet = ControlNetModel.from_pretrained(cn_id, torch_dtype=amp_dtype).to(dev_d).eval()
    unet_base = UNet2DConditionModel.from_pretrained(base_id, subfolder="unet", torch_dtype=torch.float32)
    noise_scheduler = DDPMScheduler.from_pretrained(base_id, subfolder="scheduler")

    text_encoder.requires_grad_(False)
    vae.requires_grad_(False)
    controlnet.requires_grad_(False)
    unet_base.requires_grad_(False)

    if bool(cfg.train.get("gradient_checkpointing", True)):
        unet_base.enable_gradient_checkpointing()

    lora_cfg = LoraConfig(
        r=int(cfg.train.get("lora_rank", 16)),
        lora_alpha=int(cfg.train.get("lora_alpha", 16)),
        lora_dropout=float(cfg.train.get("lora_dropout", 0.05)),
        init_lora_weights="gaussian",
        target_modules=["to_q", "to_k", "to_v", "to_out.0"],
    )
    unet = unet_base.to(dev_d)
    unet.add_adapter(lora_cfg)
    unet.train()

    gs_adapter = GSControlAdapter().to(dev_d, dtype=torch.float32)
    gs_adapter.train()

    # Optional LPIPS perceptual loss on GPU 1 for low-noise steps
    lpips_fn = None
    lam_lpips = float(cfg.train.get("lambda_lpips", 0.10))
    if lam_lpips > 0.0:
        try:
            import lpips

            lpips_fn = lpips.LPIPS(net="squeeze", verbose=False).to(dev_d).eval()
            lpips_fn.requires_grad_(False)
        except Exception as exc:
            print(f"[WARN] LPIPS unavailable ({exc}); training with weighted epsilon + seam gradient loss.")

    # Pre-compute fixed text prompt embedding
    with torch.no_grad():
        tok = tokenizer(
            [str(cfg.diffusion.prompt)],
            padding="max_length",
            max_length=tokenizer.model_max_length,
            truncation=True,
            return_tensors="pt",
        )
        base_prompt_emb = text_encoder(tok.input_ids.to(dev_d))[0]  # [1, 77, 768]

    # Optimizer (8-bit AdamW if bitsandbytes CUDA is active, else standard AdamW)
    lora_params = [p for p in unet.parameters() if p.requires_grad]
    adapter_params = list(gs_adapter.parameters())
    param_groups = [
        {"params": lora_params, "lr": float(cfg.train.get("lr_lora", 1e-4))},
        {"params": adapter_params, "lr": float(cfg.train.get("lr_gs_adapter", 2e-4))},
    ]

    optimizer = None
    if bool(cfg.train.get("use_8bit_adam", True)) and dev_d.type == "cuda":
        try:
            import bitsandbytes as bnb

            optimizer = bnb.optim.AdamW8bit(param_groups, weight_decay=float(cfg.train.get("weight_decay", 1e-2)))
        except Exception:
            optimizer = None
    if optimizer is None:
        optimizer = torch.optim.AdamW(param_groups, weight_decay=float(cfg.train.get("weight_decay", 1e-2)))

    max_steps = int(cfg.train.get("max_steps", 3000))
    batch_size = int(cfg.train.get("batch_size", 2))
    grad_accum = int(cfg.train.get("grad_accum_steps", 2))
    save_every = int(cfg.train.get("save_every", 500))
    log_every = int(cfg.train.get("log_every", 25))
    lam_seam = float(cfg.train.get("lambda_seam", 0.05))
    max_dilate = int(cfg.train.get("mask_jitter_max_dilate", 28))

    lr_sched = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_steps, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=(dev_d.type == "cuda"))

    def _sample_pseudo_paired_batch(bsz: int) -> Tuple[torch.Tensor, ...]:
        gt_list, coarse_list, mask_list, seam_list, depth_list, gs37_list = [], [], [], [], [], []
        for _ in range(bsz):
            clip = rng.choice(clips)
            n_f = len(clip.frames)
            idx_src = rng.randrange(n_f)
            candidates = [i for i in range(n_f) if abs(i - idx_src) >= max(2, n_f // 6)] or [
                (idx_src + 1) % n_f
            ]
            idx_tgt = rng.choice(candidates)

            src_pkt = _frame_to_source_packet(
                tracker, clip.frames[idx_src], clip.masks[idx_src], rng, clip.video_path.stem
            )
            tgt_pkt = clip.frames[idx_tgt]
            tgt_masks = clip.masks[idx_tgt]

            out_3d = avatar.render_frames(src_pkt, [tgt_pkt])
            raw_rgb = out_3d.rgb_512[0].cpu()
            alpha = out_3d.alpha_3dgs[0].cpu()
            depth = out_3d.depth_3dgs[0].cpu()
            normal = out_3d.normal_3dgs[0].cpu()
            tgt_normal = out_3d.target_normal_512[0].cpu()
            neck_w = out_3d.neck_weight_2d[0].cpu()
            gs_feat = out_3d.gs_features_32d[0].cpu()

            # Partial harmonization (random blend so refiner also learns residual lighting correction!)
            harm_rgb = harmonizer.harmonize_frame(
                src_3dgs_rgb=raw_rgb,
                alpha_3dgs=alpha,
                normal_3dgs=normal,
                neck_weight_2d=neck_w,
                target_crop_rgb=tgt_pkt.raw_crop_512,
                target_normal=tgt_normal,
                target_skin_mask=(tgt_masks.face_skin_mask + tgt_masks.neck_mask).clamp(0, 1),
            )
            if rng.random() < 0.4:
                harm_rgb = 0.5 * harm_rgb + 0.5 * raw_rgb

            # Perturb target head silhouette outward to synthesize realistic cross-ID hair disocclusion
            perturbed_masks = ParsedHeadMasks(
                label_map=tgt_masks.label_map,
                head_mask=_dilate_mask_random(tgt_masks.head_mask, max_dilate, rng),
                face_skin_mask=tgt_masks.face_skin_mask,
                hair_mask=tgt_masks.hair_mask,
                neck_mask=tgt_masks.neck_mask,
                torso_mask=tgt_masks.torso_mask,
                bg_mask=tgt_masks.bg_mask,
            )
            comp = compositor.build(
                harmonized_3dgs_rgb=harm_rgb,
                alpha_3dgs=alpha,
                depth_3dgs=depth,
                neck_weight_2d=neck_w,
                target_crop_rgb=tgt_pkt.raw_crop_512,
                target_masks=perturbed_masks,
            )

            gt_list.append(tgt_pkt.raw_crop_512)
            coarse_list.append(comp.coarse_composite_512)
            mask_list.append(comp.inpaint_binary_mask)
            seam_list.append((comp.seam_mask + comp.disocc_mask).clamp(0.0, 1.0))
            depth_list.append(comp.fused_depth_512)
            gs37_list.append(
                pack_gs_adapter_inputs(
                    gs_feat.unsqueeze(0), alpha.unsqueeze(0), depth.unsqueeze(0), normal.unsqueeze(0)
                )[0]
            )

        return (
            torch.stack(gt_list, dim=0),
            torch.stack(coarse_list, dim=0),
            torch.stack(mask_list, dim=0),
            torch.stack(seam_list, dim=0),
            torch.stack(depth_list, dim=0),
            torch.stack(gs37_list, dim=0),
        )

    print(
        f"Starting fine-tuning for {max_steps} steps | Trainable LoRA params={sum(p.numel() for p in lora_params):,} "
        f"| GSControlAdapter params={sum(p.numel() for p in adapter_params):,}"
    )

    vae_scale = vae.config.scaling_factor
    running_loss = 0.0
    t0 = time.time()
    optimizer.zero_grad(set_to_none=True)

    for step in range(1, max_steps + 1):
        gt_rgb, coarse_rgb, inp_mask, seam_ring, depth_cond, gs37 = _sample_pseudo_paired_batch(batch_size)

        gt_d = gt_rgb.to(dev_d, amp_dtype)
        coarse_d = coarse_rgb.to(dev_d, amp_dtype)
        mask_d = inp_mask.to(dev_d, amp_dtype)
        seam_d = seam_ring.to(dev_d, torch.float32)
        depth_d = depth_cond.to(dev_d, amp_dtype)
        gs37_d = gs37.to(dev_d, torch.float32)

        with torch.no_grad():
            gt_norm = gt_d * 2.0 - 1.0
            masked_coarse_norm = (coarse_d * 2.0 - 1.0) * (mask_d < 0.5).to(amp_dtype)
            latents_gt = vae.encode(gt_norm).latent_dist.sample() * vae_scale
            masked_latents = vae.encode(masked_coarse_norm).latent_dist.mean * vae_scale
            mask_64 = F.interpolate(mask_d, size=latents_gt.shape[-2:], mode="nearest")
            seam_64 = F.interpolate(seam_d, size=latents_gt.shape[-2:], mode="bilinear", align_corners=False)

        noise = torch.randn_like(latents_gt)
        timesteps = torch.randint(
            0, noise_scheduler.config.num_train_timesteps, (batch_size,), device=dev_d, dtype=torch.long
        )
        noisy_latents = noise_scheduler.add_noise(latents_gt, noise, timesteps)
        prompt_emb = base_prompt_emb.expand(batch_size, -1, -1)

        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(dev_d.type == "cuda")):
            with torch.no_grad():
                cn_down, cn_mid = controlnet(
                    noisy_latents,
                    timesteps,
                    encoder_hidden_states=prompt_emb,
                    controlnet_cond=depth_d,
                    conditioning_scale=float(cfg.diffusion.get("controlnet_conditioning_scale", 0.80)),
                    return_dict=False,
                )

            gs_down, gs_mid = gs_adapter(gs37_d)
            total_down = [c + g.to(c.dtype) for c, g in zip(cn_down, gs_down)]
            total_mid = cn_mid + gs_mid.to(cn_mid.dtype)

            unet_in = torch.cat([noisy_latents, mask_64, masked_latents], dim=1)
            noise_pred = unet(
                unet_in,
                timesteps,
                encoder_hidden_states=prompt_emb,
                down_block_additional_residuals=total_down,
                mid_block_additional_residual=total_mid,
                return_dict=False,
            )[0]

            # Upweight epsilon MSE inside neck seam & disocclusion ring (1.0 base + 1.5 seam focus)
            spatial_w = 1.0 + 1.5 * seam_64
            loss_eps = ((noise_pred.float() - noise.float()).pow(2) * spatial_w).mean()
            loss = loss_eps

            # Single-step x0 auxiliary perceptual + seam-gradient loss on low-noise samples (t < 400)
            low_t_mask = timesteps < 400
            if bool(low_t_mask.any()) and (lpips_fn is not None or lam_seam > 0.0):
                idx_low = torch.where(low_t_mask)[0][:1]  # Decode 1 sample to cap peak VRAM < 12 GB
                alphas_cumprod = noise_scheduler.alphas_cumprod.to(dev_d, dtype=torch.float32)
                a_bar = alphas_cumprod[timesteps[idx_low]].view(-1, 1, 1, 1)
                pred_z0 = (
                    noisy_latents[idx_low].float() - (1.0 - a_bar).sqrt() * noise_pred[idx_low].float()
                ) / a_bar.sqrt().clamp_min(1e-3)
                pred_z0 = pred_z0.clamp(-6.0, 6.0)
                pred_rgb = ((vae.decode((pred_z0 / vae_scale).to(amp_dtype), return_dict=False)[0].float() + 1.0) * 0.5).clamp(0.0, 1.0)
                gt_sub = gt_d[idx_low].float()

                if lpips_fn is not None and lam_lpips > 0.0:
                    pred_256 = F.interpolate(pred_rgb * 2.0 - 1.0, size=(256, 256), mode="bilinear", align_corners=False)
                    gt_256 = F.interpolate(gt_sub * 2.0 - 1.0, size=(256, 256), mode="bilinear", align_corners=False)
                    loss = loss + lam_lpips * lpips_fn(pred_256, gt_256).mean()

                if lam_seam > 0.0:
                    sm_sub = seam_d[idx_low]
                    grad_diff = (_sobel_grad(pred_rgb) - _sobel_grad(gt_sub)).abs() * sm_sub
                    loss = loss + lam_seam * grad_diff.mean()

            loss_scaled = loss / float(grad_accum)

        scaler.scale(loss_scaled).backward()
        running_loss += float(loss.detach().item())

        if step % grad_accum == 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(lora_params + adapter_params, max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            lr_sched.step()

        if step % log_every == 0:
            avg_l = running_loss / log_every
            running_loss = 0.0
            dt_s = time.time() - t0
            print(
                f"[Step {step:05d}/{max_steps}] loss={avg_l:.4f} | "
                f"lr_lora={optimizer.param_groups[0]['lr']:.2e} | elapsed={dt_s:.1f}s"
            )

        if step % save_every == 0:
            saved = save_refiner_checkpoint(out_dir, gs_adapter, unet, step)
            print(f"[Checkpoint Saved] {saved}")

    final_dir = save_refiner_checkpoint(out_dir, gs_adapter, unet, step=-1)
    print(f"Fine-tuning complete! Use `--refiner_ckpt {final_dir}` in swap_video.py.")


if __name__ == "__main__":
    main()
