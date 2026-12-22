"""Training-Free Video Temporal Consistency Modules for Diffusion Head Swapping.

1. `CrossFrameAttnProcessor`: Replaces spatial self-attention (`attn1` only, preserving
   IP-Adapter on `attn2`!) so every frame attends simultaneously to:
   - The persistent video anchor frame (`t = 0`, cached across micro-batches),
   - Its immediately preceding frame (`t - 1`), and
   - Its own spatial tokens (`t`).
2. `WarpedNoiseGenerator`: Propagates variance-preserving (`Var == 1.0`) optical-flow-warped
   initial latent noise `z_T` across consecutive video frames so synthesized background
   and hair textures move coherently instead of boiling.
"""

from __future__ import annotations

import math
from typing import Dict, Optional

import cv2
import numpy as np
import torch
import torch.nn.functional as F


class TemporalAttentionState:
    """Shared per-video anchor & previous-frame K/V cache across micro-batches."""

    def __init__(self) -> None:
        self.enabled: bool = True
        self.anchor_kv: Dict[str, Tuple_KV] = {}
        self.prev_kv: Dict[str, Tuple_KV] = {}

    def reset(self) -> None:
        self.anchor_kv.clear()
        self.prev_kv.clear()


Tuple_KV = tuple[torch.Tensor, torch.Tensor]


class CrossFrameAttnProcessor:
    """Diffusers-compatible self-attention processor attending to `(Anchor_0, Prev_{t-1}, Cur_t)`."""

    def __init__(self, layer_id: str, state: TemporalAttentionState) -> None:
        self.layer_id = layer_id
        self.state = state

    def __call__(
        self,
        attn,
        hidden_states: torch.Tensor,
        encoder_hidden_states: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        temb: Optional[torch.Tensor] = None,
        *args,
        **kwargs,
    ) -> torch.Tensor:
        residual = hidden_states
        if attn.spatial_norm is not None:
            hidden_states = attn.spatial_norm(hidden_states, temb)

        input_ndim = hidden_states.ndim
        if input_ndim == 4:
            bsz, ch, height, width = hidden_states.shape
            hidden_states = hidden_states.view(bsz, ch, height * width).transpose(1, 2)

        batch_size, sequence_length, _ = (
            hidden_states.shape if encoder_hidden_states is None else encoder_hidden_states.shape
        )

        if attention_mask is not None:
            attention_mask = attn.prepare_attention_mask(attention_mask, sequence_length, batch_size)
            attention_mask = attention_mask.view(batch_size, attn.heads, -1, attention_mask.shape[-1])

        if attn.group_norm is not None:
            hidden_states = attn.group_norm(hidden_states.transpose(1, 2)).transpose(1, 2)

        query = attn.to_q(hidden_states)
        is_self_attn = encoder_hidden_states is None
        enc_states = hidden_states if is_self_attn else encoder_hidden_states
        if not is_self_attn and attn.norm_cross:
            enc_states = attn.norm_encoder_hidden_states(enc_states)

        key = attn.to_k(enc_states)
        value = attn.to_v(enc_states)

        if is_self_attn and self.state.enabled:
            key, value = self._build_cross_frame_kv(key, value)

        inner_dim = key.shape[-1]
        head_dim = inner_dim // attn.heads

        q = query.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
        k = key.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
        v = value.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)

        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attention_mask, dropout_p=0.0, is_causal=False)
        out = out.transpose(1, 2).reshape(batch_size, -1, attn.heads * head_dim)
        out = out.to(query.dtype)

        out = attn.to_out[0](out)
        out = attn.to_out[1](out)

        if input_ndim == 4:
            out = out.transpose(-1, -2).reshape(bsz, ch, height, width)

        if attn.residual_connection:
            out = out + residual

        return out / attn.rescale_output_factor

    def _build_cross_frame_kv(
        self,
        key: torch.Tensor,
        value: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Concatenate `[K_anchor, K_prev, K_cur]` separately inside uncond & cond CFG halves."""
        total_b = key.shape[0]
        # Detect CFG doubling (2 * F) vs single-branch (F):
        # When CFG is enabled, total_b is even >= 2; when B_frames == 1 with CFG, total_b == 2 (2 halves of 1 frame).
        has_cfg = getattr(self.state, "cfg_active", False) and (total_b % 2 == 0)
        n_branches = 2 if has_cfg else 1
        f_count = total_b // n_branches

        k_chunks = key.chunk(n_branches, dim=0)
        v_chunks = value.chunk(n_branches, dim=0)

        # Anchor cache stores [n_branches, 1, seq_len, dim] for timestep-specific call
        # Note: since UNet calls each layer across multiple denoising steps, we index anchor by first frame in video
        # if `capture_anchor` is True for the current micro-batch; otherwise reuse stored anchor!
        step_key = f"{self.layer_id}_{getattr(self.state, 'step_idx', 0)}"

        if getattr(self.state, "is_first_chunk", True) and step_key not in self.state.anchor_kv:
            anc_k = torch.stack([kc[0:1].detach() for kc in k_chunks], dim=0)  # [n_branches, 1, L, D]
            anc_v = torch.stack([vc[0:1].detach() for vc in v_chunks], dim=0)
            self.state.anchor_kv[step_key] = (anc_k, anc_v)

        anc_pair = self.state.anchor_kv.get(step_key)
        prev_pair = self.state.prev_kv.get(step_key)

        out_k_branches = []
        out_v_branches = []
        next_prev_k = []
        next_prev_v = []

        for b_idx in range(n_branches):
            kc = k_chunks[b_idx]  # [F, L, D]
            vc = v_chunks[b_idx]  # [F, L, D]

            anc_kb = anc_pair[0][b_idx].to(kc.device, kc.dtype).expand(f_count, -1, -1) if anc_pair is not None else kc[0:1].expand(f_count, -1, -1)
            anc_vb = anc_pair[1][b_idx].to(vc.device, vc.dtype).expand(f_count, -1, -1) if anc_pair is not None else vc[0:1].expand(f_count, -1, -1)

            if f_count == 1:
                prv_kb = prev_pair[0][b_idx].to(kc.device, kc.dtype) if prev_pair is not None else kc[0:1]
                prv_vb = prev_pair[1][b_idx].to(vc.device, vc.dtype) if prev_pair is not None else vc[0:1]
            else:
                first_prev_k = prev_pair[0][b_idx].to(kc.device, kc.dtype) if prev_pair is not None else kc[0:1]
                first_prev_v = prev_pair[1][b_idx].to(vc.device, vc.dtype) if prev_pair is not None else vc[0:1]
                prv_kb = torch.cat([first_prev_k, kc[:-1]], dim=0)
                prv_vb = torch.cat([first_prev_v, vc[:-1]], dim=0)

            next_prev_k.append(kc[-1:].detach())
            next_prev_v.append(vc[-1:].detach())

            out_k_branches.append(torch.cat([anc_kb, prv_kb, kc], dim=1))
            out_v_branches.append(torch.cat([anc_vb, prv_vb, vc], dim=1))

        if getattr(self.state, "update_prev_cache", False):
            self.state.prev_kv[step_key] = (
                torch.stack(next_prev_k, dim=0),
                torch.stack(next_prev_v, dim=0),
            )

        return torch.cat(out_k_branches, dim=0), torch.cat(out_v_branches, dim=0)


def install_cross_frame_attention(unet, state: Optional[TemporalAttentionState] = None) -> TemporalAttentionState:
    """Install `CrossFrameAttnProcessor` strictly on self-attention (`attn1`) layers of `unet`."""
    if state is None:
        state = TemporalAttentionState()

    new_processors = {}
    for name, proc in unet.attn_processors.items():
        if name.endswith("attn1.processor"):
            new_processors[name] = CrossFrameAttnProcessor(layer_id=name, state=state)
        else:
            # Keep attn2 processor intact (critical for IP-Adapter compatibility!)
            new_processors[name] = proc
    unet.set_attn_processor(new_processors)
    return state


class WarpedNoiseGenerator:
    """Variance-preserving optical-flow-warped initial latent noise generator for video stability."""

    def __init__(
        self,
        latent_channels: int = 4,
        latent_hw: tuple[int, int] = (64, 64),
        sticky_weight: float = 0.85,
        seed: int = 42,
        device: str = "cuda:1",
        dtype: torch.dtype = torch.float16,
    ) -> None:
        self.latent_channels = int(latent_channels)
        self.latent_h, self.latent_w = int(latent_hw[0]), int(latent_hw[1])
        self.sticky_weight = float(min(max(sticky_weight, 0.0), 0.98))
        self.seed = int(seed)
        self.device = torch.device(device)
        self.dtype = dtype

        self._gen = torch.Generator(device="cpu").manual_seed(self.seed)
        self._prev_gray_64: Optional[np.ndarray] = None
        self._prev_noise: Optional[torch.Tensor] = None
        self._anchor_noise: Optional[torch.Tensor] = None

    def reset(self) -> None:
        self._gen = torch.Generator(device="cpu").manual_seed(self.seed)
        self._prev_gray_64 = None
        self._prev_noise = None
        self._anchor_noise = None

    def next_noise(self, rgb_crop_512_chw: torch.Tensor) -> torch.Tensor:
        """Return `[1, 4, 64, 64]` unit-variance noise aligned with optical motion of `rgb_crop_512_chw`."""
        fresh = torch.randn(
            (1, self.latent_channels, self.latent_h, self.latent_w),
            generator=self._gen,
            dtype=torch.float32,
        ).to(self.device)

        u8 = (rgb_crop_512_chw.detach().clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255.0).astype(np.uint8)
        gray = cv2.cvtColor(u8, cv2.COLOR_RGB2GRAY)
        gray_64 = cv2.resize(gray, (self.latent_w, self.latent_h), interpolation=cv2.INTER_AREA)

        if self._prev_noise is None or self._prev_gray_64 is None:
            self._prev_gray_64 = gray_64
            self._prev_noise = fresh
            self._anchor_noise = fresh.clone()
            return fresh.to(self.dtype)

        flow = cv2.calcOpticalFlowFarneback(
            self._prev_gray_64, gray_64, None, 0.5, 2, 9, 2, 5, 1.1, 0
        )  # [64, 64, 2]
        yy, xx = np.meshgrid(
            np.arange(self.latent_h, dtype=np.float32),
            np.arange(self.latent_w, dtype=np.float32),
            indexing="ij",
        )
        grid_x = ((xx - flow[..., 0]) / max(self.latent_w - 1, 1)) * 2.0 - 1.0
        grid_y = ((yy - flow[..., 1]) / max(self.latent_h - 1, 1)) * 2.0 - 1.0
        grid = torch.from_numpy(np.stack([grid_x, grid_y], axis=-1)).unsqueeze(0).to(self.device)

        warped_prev = F.grid_sample(
            self._prev_noise, grid, mode="nearest", padding_mode="reflection", align_corners=True
        )
        # Re-normalize local variance and blend with innovation noise so Var(z) == 1.0
        w = self.sticky_weight
        innov = math.sqrt(max(1.0 - w * w, 1e-6))
        combined = w * warped_prev + innov * fresh
        combined = (combined - combined.mean()) / combined.std().clamp_min(1e-5)

        self._prev_gray_64 = gray_64
        self._prev_noise = combined
        return combined.to(self.dtype)
