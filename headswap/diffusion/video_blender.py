"""3D-Guided Temporal Diffusion Inpainting & Blending Engine (`cuda:1`, FP16).

Combines:
- Stable Diffusion 1.5 Inpainting UNet (`9-channel` latent conditioned)
- ControlNet-Depth (`lllyasviel/control_v11f1p_sd15_depth`) conditioned on fused 3D depth
- Optional `GSControlAdapter` (37-channel 32D Gaussian neural field + 3D geometry residuals)
- Optional `IP-Adapter` (`ip-adapter-plus-face_sd15.bin`) injecting source identity/hair tokens
- Optional `LCM-LoRA` (`6-8` fast steps) or `DDIM` (`20` steps)
- `CrossFrameAttnProcessor` + `WarpedNoiseGenerator` + Differential Multi-Zone Latent Masking
- Post-diffusion Optical-Flow Disocclusion Smoothing + Multi-Band Laplacian Paste-Back
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from headswap.diffusion.gs_control_adapter import GSControlAdapter, pack_gs_adapter_inputs
from headswap.diffusion.mask_compositor import CompositeFramePacket
from headswap.diffusion.temporal_attention import (
    TemporalAttentionState,
    WarpedNoiseGenerator,
    install_cross_frame_attention,
)
from headswap.utils.affine import laplacian_pyramid_paste_back


class DiffusionVideoHeadBlender:
    """Runs 3D-conditioned temporal diffusion blending on `cuda:1` (`torch.float16`)."""

    def __init__(
        self,
        cfg_diffusion,
        cfg_compositor,
        device: str = "cuda:1",
        refiner_ckpt_dir: Optional[str | Path] = None,
    ) -> None:
        self.cfg = cfg_diffusion
        self.cfg_comp = cfg_compositor
        self.device = torch.device(device)
        self.dtype = (
            torch.float16
            if (str(cfg_diffusion.get("dtype_diffusion", "float16")) == "float16" and self.device.type == "cuda")
            else torch.float32
        )
        self.refiner_ckpt_dir = Path(refiner_ckpt_dir).resolve() if refiner_ckpt_dir else None

        self.pipe = None
        self.gs_adapter: Optional[GSControlAdapter] = None
        self.depth_processor = None
        self.depth_model = None
        self.temporal_state: Optional[TemporalAttentionState] = None
        self.noise_gen = WarpedNoiseGenerator(
            sticky_weight=float(cfg_diffusion.get("noise_warp_sticky", 0.85)),
            device=str(self.device),
            dtype=self.dtype,
        )
        self._ip_adapter_loaded = False
        self._prev_refined_512: Optional[np.ndarray] = None
        self._prev_gray_512: Optional[np.ndarray] = None

    def load(self) -> None:
        """Load ControlNet + SD1.5 Inpainting + IP-Adapter + LCM/Refiner onto `cuda:1`."""
        if self.pipe is not None:
            return

        from diffusers import (
            ControlNetModel,
            DDIMScheduler,
            LCMScheduler,
            StableDiffusionControlNetInpaintPipeline,
        )

        controlnet = ControlNetModel.from_pretrained(
            self.cfg.controlnet_id,
            torch_dtype=self.dtype,
        )
        pipe = StableDiffusionControlNetInpaintPipeline.from_pretrained(
            self.cfg.base_model_id,
            controlnet=controlnet,
            torch_dtype=self.dtype,
            safety_checker=None,
            requires_safety_checker=False,
        )

        # 1. Optional IP-Adapter Face/Hair Appearance Conditioning (load BEFORE swapping attn1!)
        ip_repo = self.cfg.get("ip_adapter_repo")
        if ip_repo:
            try:
                pipe.load_ip_adapter(
                    ip_repo,
                    subfolder=str(self.cfg.get("ip_adapter_subfolder", "models")),
                    weight_name=str(self.cfg.get("ip_adapter_weight_name", "ip-adapter-plus-face_sd15.bin")),
                )
                pipe.set_ip_adapter_scale(float(self.cfg.get("ip_adapter_scale", 0.55)))
                self._ip_adapter_loaded = True
            except Exception as exc:
                # Fallback to standard ip-adapter_sd15.bin if plus-face weight is not cached
                try:
                    pipe.load_ip_adapter(
                        ip_repo,
                        subfolder="models",
                        weight_name="ip-adapter_sd15.bin",
                    )
                    pipe.set_ip_adapter_scale(float(self.cfg.get("ip_adapter_scale", 0.50)))
                    self._ip_adapter_loaded = True
                except Exception:
                    print(f"[WARN] IP-Adapter could not be loaded ({exc}); continuing with prompt+3DGS conditioning.")
                    self._ip_adapter_loaded = False

        # 2. Optional LCM-LoRA for 6-8 step high-speed video denoising on T4
        if bool(self.cfg.get("use_lcm", True)):
            pipe.scheduler = LCMScheduler.from_config(pipe.scheduler.config)
            lcm_id = self.cfg.get("lcm_lora_id", "latent-consistency/lcm-lora-sdv1-5")
            try:
                pipe.load_lora_weights(lcm_id, adapter_name="lcm")
            except Exception as exc:
                print(f"[WARN] Could not load LCM-LoRA ({exc}); falling back to DDIMScheduler.")
                pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
        else:
            pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)

        # 3. Optional Fine-Tuned Refiner (UNet LoRA + 37-ch GSControlAdapter)
        if self.refiner_ckpt_dir is not None and self.refiner_ckpt_dir.exists():
            self._load_finetuned_refiner(pipe, self.refiner_ckpt_dir)

        # 4. Install Cross-Frame Temporal Self-Attention on attn1 layers
        if bool(self.cfg.get("cross_frame_attn", True)):
            self.temporal_state = install_cross_frame_attention(pipe.unet)

        pipe.to(self.device)
        pipe.vae.enable_slicing()
        self.pipe = pipe

        # 5. Load lightweight monocular depth estimator for target torso/background depth
        depth_id = self.cfg.get("depth_estimator_id", "LiheYoung/depth-anything-small-hf")
        if depth_id:
            try:
                from transformers import AutoImageProcessor, AutoModelForDepthEstimation, DPTImageProcessor

                try:
                    self.depth_processor = AutoImageProcessor.from_pretrained(depth_id)
                except ValueError:
                    self.depth_processor = DPTImageProcessor.from_pretrained(depth_id)
                self.depth_model = (
                    AutoModelForDepthEstimation.from_pretrained(depth_id, torch_dtype=self.dtype)
                    .to(self.device)
                    .eval()
                )
            except Exception as exc:
                print(f"[WARN] Monocular depth estimator unavailable ({exc}); using geometric depth prior.")

    def _load_finetuned_refiner(self, pipe, ckpt_dir: Path) -> None:
        gs_path = ckpt_dir / "gs_control_adapter.pt"
        if gs_path.exists():
            adapter = GSControlAdapter().to(device=self.device, dtype=self.dtype)
            adapter.load_state_dict(torch.load(gs_path, map_location="cpu", weights_only=True))
            adapter.eval()
            self.gs_adapter = adapter
            print(f"[Loaded fine-tuned GSControlAdapter] {gs_path}")

        lora_dir = ckpt_dir / "unet_lora"
        if lora_dir.exists():
            try:
                from peft import PeftModel

                if hasattr(pipe.unet, "load_adapter"):
                    pipe.load_lora_weights(str(lora_dir), adapter_name="headswap_refiner")
                    adapters_fn = getattr(pipe, "get_list_adapters", None)
                    active_unet_adapters = adapters_fn().get("unet", []) if callable(adapters_fn) else []
                    if "lcm" in active_unet_adapters:
                        pipe.set_adapters(["lcm", "headswap_refiner"], adapter_weights=[1.0, 0.85])
                else:
                    pipe.unet = PeftModel.from_pretrained(pipe.unet, str(lora_dir))
                print(f"[Loaded fine-tuned UNet LoRA] {lora_dir}")
            except Exception as exc:
                print(f"[WARN] Could not merge fine-tuned UNet LoRA from {lora_dir}: {exc}")

    def reset_video_state(self) -> None:
        if self.temporal_state is not None:
            self.temporal_state.reset()
        self.noise_gen.reset()
        self._prev_refined_512 = None
        self._prev_gray_512 = None

    @torch.no_grad()
    def estimate_scene_depth_batch(self, target_crops_bchw: torch.Tensor) -> List[Optional[torch.Tensor]]:
        """Estimate normalized `[1, 512, 512]` scene depth (`1.0=near, 0.0=far`) for target crops."""
        self.load()
        if self.depth_model is None or self.depth_processor is None:
            return [None] * target_crops_bchw.shape[0]

        b, _, h, w = target_crops_bchw.shape
        pil_imgs = [
            Image.fromarray(
                (target_crops_bchw[i].detach().clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255.0).astype(np.uint8)
            )
            for i in range(b)
        ]
        inputs = self.depth_processor(images=pil_imgs, return_tensors="pt")
        pv = inputs["pixel_values"].to(device=self.device, dtype=self.dtype)
        pred = self.depth_model(pixel_values=pv).predicted_depth  # [B, H', W']
        pred = F.interpolate(pred.unsqueeze(1).float(), size=(h, w), mode="bilinear", align_corners=False)

        out: List[Optional[torch.Tensor]] = []
        for i in range(b):
            d = pred[i]
            d_min, d_max = d.min(), d.max()
            norm_d = ((d - d_min) / (d_max - d_min + 1e-6)).clamp(0.0, 1.0)
            out.append(norm_d.cpu())
        return out

    @torch.no_grad()
    def refine_micro_batch(
        self,
        source_crop_512: torch.Tensor,
        composites: List[CompositeFramePacket],
        gs_adapter_inputs_b37hw: Optional[torch.Tensor] = None,
        is_first_chunk: bool = False,
    ) -> List[torch.Tensor]:
        """Run 3D-guided differential latent diffusion on a micro-batch of `B` frames (`B <= 4`)."""
        self.load()
        pipe = self.pipe
        dev = self.device
        dt = self.dtype
        bsz = len(composites)

        coarse_b = torch.stack([c.coarse_composite_512 for c in composites], dim=0).to(dev, dt)
        depth_b = torch.stack([c.fused_depth_512 for c in composites], dim=0).to(dev, dt)
        inpaint_m_b = torch.stack([c.inpaint_binary_mask for c in composites], dim=0).to(dev, dt)
        soft_m_b = torch.stack([c.soft_denoise_map for c in composites], dim=0).to(dev, dt)
        core_m_b = torch.stack([c.core_mask for c in composites], dim=0).to(dev, dt)

        # If a frame has practically zero active mask (<0.1% pixels), return coarse directly
        if float(inpaint_m_b.mean().item()) < 1e-4:
            return [c.coarse_composite_512.cpu() for c in composites]

        # 1. Encode text + optional IP-Adapter source portrait tokens
        guidance_scale = float(self.cfg.get("guidance_scale", 2.0))
        do_cfg = guidance_scale > 1.05
        prompt = [str(self.cfg.get("prompt", "photorealistic portrait"))] * bsz
        neg_prompt = [str(self.cfg.get("negative_prompt", "blurry, seam, artifacts"))] * bsz

        prompt_embeds, neg_embeds = pipe.encode_prompt(
            prompt=prompt,
            device=dev,
            num_images_per_prompt=1,
            do_classifier_free_guidance=do_cfg,
            negative_prompt=neg_prompt,
        )
        cond_prompt_embeds = torch.cat([neg_embeds, prompt_embeds], dim=0) if do_cfg else prompt_embeds

        added_cond_kwargs = None
        if self._ip_adapter_loaded:
            src_pil = Image.fromarray(
                (source_crop_512.detach().clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255.0).astype(np.uint8)
            )
            image_embeds = pipe.prepare_ip_adapter_image_embeds(
                ip_adapter_image=src_pil,
                ip_adapter_image_embeds=None,
                device=dev,
                num_images_per_prompt=bsz,
                do_classifier_free_guidance=do_cfg,
            )
            expected_b = 2 * bsz if do_cfg else bsz
            fixed_embeds = []
            for emb in image_embeds:
                if emb.shape[0] != expected_b:
                    if do_cfg and emb.shape[0] == 2:
                        u_e, c_e = emb.chunk(2, dim=0)
                        emb = torch.cat(
                            [u_e.repeat(bsz, *([1] * (emb.ndim - 1))), c_e.repeat(bsz, *([1] * (emb.ndim - 1)))],
                            dim=0,
                        )
                    elif emb.shape[0] == 1:
                        emb = emb.repeat(expected_b, *([1] * (emb.ndim - 1)))
                fixed_embeds.append(emb)
            added_cond_kwargs = {"image_embeds": fixed_embeds}

        # 2. Encode clean & masked coarse composites into VAE latent space [B, 4, 64, 64]
        vae_scale = pipe.vae.config.scaling_factor
        coarse_norm = coarse_b * 2.0 - 1.0
        masked_norm = coarse_norm * (inpaint_m_b < 0.5).to(dt)

        clean_latents = pipe.vae.encode(coarse_norm).latent_dist.mean * vae_scale
        masked_latents = pipe.vae.encode(masked_norm).latent_dist.mean * vae_scale

        mask_64 = F.interpolate(inpaint_m_b, size=clean_latents.shape[-2:], mode="nearest")
        soft_64 = F.interpolate(soft_m_b, size=clean_latents.shape[-2:], mode="bilinear", align_corners=False)

        # 3. Prepare optical-flow-warped variance-preserving initial noise
        if bool(self.cfg.get("shared_warped_noise", True)):
            noises = [self.noise_gen.next_noise(c.coarse_composite_512) for c in composites]
            noise_latents = torch.cat(noises, dim=0)
        else:
            noise_latents = torch.randn_like(clean_latents)

        num_steps = int(self.cfg.get("num_inference_steps", 8))
        pipe.scheduler.set_timesteps(num_steps, device=dev)
        timesteps = pipe.scheduler.timesteps

        # Start from noisy coarse composite rather than pure random noise to preserve global lighting coherence
        latents = pipe.scheduler.add_noise(clean_latents, noise_latents, timesteps[0:1])

        # Precompute optional GSControlAdapter residuals once per micro-batch (time-independent geometry)
        gs_down_res, gs_mid_res = None, None
        if self.gs_adapter is not None and gs_adapter_inputs_b37hw is not None:
            gs_inp = gs_adapter_inputs_b37hw.to(dev, dt)
            if do_cfg:
                gs_inp = torch.cat([gs_inp, gs_inp], dim=0)
            gs_down_res, gs_mid_res = self.gs_adapter(
                gs_inp,
                conditioning_scale=float(self.cfg.get("gs_adapter_scale", 1.0)),
            )

        cn_scale = float(self.cfg.get("controlnet_conditioning_scale", 0.80))
        depth_cond_in = torch.cat([depth_b, depth_b], dim=0) if do_cfg else depth_b
        mask_64_in = torch.cat([mask_64, mask_64], dim=0) if do_cfg else mask_64
        masked_lat_in = torch.cat([masked_latents, masked_latents], dim=0) if do_cfg else masked_latents

        # 4. Differential Multi-Zone Temporal Denoising Loop
        for step_i, t in enumerate(timesteps):
            if self.temporal_state is not None:
                self.temporal_state.cfg_active = do_cfg
                self.temporal_state.step_idx = step_i
                self.temporal_state.is_first_chunk = is_first_chunk
                self.temporal_state.update_prev_cache = True

            lat_in = torch.cat([latents, latents], dim=0) if do_cfg else latents
            lat_in = pipe.scheduler.scale_model_input(lat_in, t)

            # ControlNet takes 4-channel noisy latents
            cn_down, cn_mid = pipe.controlnet(
                lat_in,
                t,
                encoder_hidden_states=cond_prompt_embeds,
                controlnet_cond=depth_cond_in,
                conditioning_scale=cn_scale,
                return_dict=False,
            )

            if gs_down_res is not None and gs_mid_res is not None:
                cn_down = [c + g for c, g in zip(cn_down, gs_down_res)]
                cn_mid = cn_mid + gs_mid_res

            # SD1.5 Inpainting UNet takes 9-channel [lat_in(4), mask_64(1), masked_latents(4)]
            if pipe.unet.config.in_channels == 9:
                unet_in = torch.cat([lat_in, mask_64_in, masked_lat_in], dim=1)
            else:
                unet_in = lat_in

            noise_pred = pipe.unet(
                unet_in,
                t,
                encoder_hidden_states=cond_prompt_embeds,
                down_block_additional_residuals=cn_down,
                mid_block_additional_residual=cn_mid,
                added_cond_kwargs=added_cond_kwargs,
                return_dict=False,
            )[0]

            if do_cfg:
                uncond, text_cond = noise_pred.chunk(2, dim=0)
                noise_pred = uncond + guidance_scale * (text_cond - uncond)

            latents = pipe.scheduler.step(noise_pred, t, latents, return_dict=False)[0]

            # Differential Latent Masking: smoothly unlock outer hair after seam/disocc structure forms
            if step_i < len(timesteps) - 1:
                next_t = timesteps[step_i + 1 : step_i + 2]
                noisy_clean = pipe.scheduler.add_noise(clean_latents, noise_latents, next_t)
                thresh = 1.0 - float(step_i + 1) / float(len(timesteps))
                active = ((soft_64 - thresh * 0.85) / 0.15).clamp(0.0, 1.0)
                latents = active * latents + (1.0 - active) * noisy_clean
            else:
                final_w = (soft_64 * 1.25).clamp(0.0, 1.0)
                latents = final_w * latents + (1.0 - final_w) * clean_latents

        # 5. Decode VAE & enforce strict pixel-level core protection + temporal disocclusion smoothing
        decoded = pipe.vae.decode(latents / vae_scale, return_dict=False)[0]
        refined_b = ((decoded.float() + 1.0) * 0.5).clamp(0.0, 1.0)

        # Guarantee 100% crisp OMG-Avatar facial expression & untouched outer torso/background
        pixel_blend = composites_blend = torch.stack([c.soft_denoise_map for c in composites], dim=0).to(
            dev, torch.float32
        )
        pixel_active = (pixel_blend * 2.2).clamp(0.0, 1.0) * (1.0 - core_m_b.float())
        coarse_f32 = coarse_b.float()
        merged_b = (pixel_active * refined_b + (1.0 - pixel_active) * coarse_f32).clamp(0.0, 1.0)

        flow_blend = float(self.cfg.get("flow_temporal_blend", 0.30))
        outputs_cpu: List[torch.Tensor] = []
        for idx in range(bsz):
            cur_np = merged_b[idx].permute(1, 2, 0).cpu().numpy()
            disocc_np = composites[idx].disocc_mask[0].cpu().numpy()[..., None]
            cur_gray = cv2.cvtColor((cur_np * 255.0).clip(0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)

            if flow_blend > 0.0 and self._prev_refined_512 is not None and self._prev_gray_512 is not None:
                flow = cv2.calcOpticalFlowFarneback(
                    self._prev_gray_512, cur_gray, None, 0.5, 3, 15, 3, 5, 1.2, 0
                )
                h, w = cur_gray.shape
                yy, xx = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")
                warped_prev = cv2.remap(
                    self._prev_refined_512,
                    xx - flow[..., 0],
                    yy - flow[..., 1],
                    interpolation=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REFLECT_101,
                )
                # Reject occluded/high-residual flow errors
                photometric_ok = (np.abs(warped_prev - cur_np).mean(axis=-1, keepdims=True) < 0.14).astype(np.float32)
                w_flow = flow_blend * disocc_np * photometric_ok
                cur_np = (1.0 - w_flow) * cur_np + w_flow * warped_prev

            self._prev_refined_512 = cur_np
            self._prev_gray_512 = cur_gray
            outputs_cpu.append(torch.from_numpy(cur_np).permute(2, 0, 1).float())

        return outputs_cpu

    def paste_back_to_full_frame(
        self,
        full_rgb_u8: np.ndarray,
        refined_crop_512_chw: torch.Tensor,
        paste_mask_1hw: torch.Tensor,
        inv_affine_2x3: np.ndarray,
    ) -> np.ndarray:
        """Multi-band Laplacian paste-back of `[3, 512, 512]` onto `[H, W, 3]` uint8 video frame."""
        crop_u8 = (refined_crop_512_chw.detach().clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8)
        mask_np = paste_mask_1hw[0].detach().clamp(0, 1).cpu().numpy()
        levels = int(self.cfg_comp.get("pyramid_levels", 4))
        return laplacian_pyramid_paste_back(
            full_frame_rgb=full_rgb_u8,
            swapped_crop_rgb=crop_u8,
            paste_mask_crop=mask_np,
            inv_affine_2x3=inv_affine_2x3,
            levels=levels,
        )
