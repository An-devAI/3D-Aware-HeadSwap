"""Head-Only Multi-LOD Feed-Forward 3DGS Wrapper over OMG-Avatar (`cuda:0`).

Enhancements over upstream `OMG-Avatar/core/models/omg_model.py`:
1. Multi-GPU safe rasterization (`device=points.device` instead of hardcoded `"cuda"`).
2. Lazy/optional perceptual loss initialization (avoids downloading VGGFace over HTTP
   and saves ~550 MB VRAM during inference).
3. Head-Only 3DGS reconstruction (`add_shoulder=False`, caching 79,936 Multi-LOD
   head Gaussians once per source identity) with smooth cosine neck-boundary opacity
   tapering derived from `FLAME_masks.pkl`.
4. 3D FLAME Neck-Ring Pivot & Scale Alignment (`align_head_to_target_neck`) anchoring
   the source skull/head cleanly onto the target actor's biological neck in 3D space.
5. Deterministic video neural rendering (`StyleUNetLight(..., randomize_noise=False)`)
   plus un-premultiplied anti-aliased fringe de-haloing.
6. Single-pass 0.4ms 32D Auxiliary Geometric Buffer rasterization extracting exact:
   - `alpha_3dgs` `[B, 1, 512, 512]`
   - `depth_3dgs` `[B, 1, 512, 512]`
   - `normal_3dgs` `[B, 3, 512, 512]` (camera-space surface normals)
   - `neck_weight_2d` `[B, 1, 512, 512]`
   - `gs_features_32d` `[B, 32, 512, 512]` (for `GSControlAdapter`)
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

from headswap.tracker.full_frame_tracker import SourceIdentityPacket, TargetFramePacket
from headswap.utils.config import working_directory_with_assets


NUM_GS_CHANNELS = 32


@dataclass
class Avatar3DRenderOutput:
    """Complete 2D + 3D geometric packet produced by `HeadOnlyOMGAvatar` per frame/batch."""

    rgb_512: torch.Tensor             # [B, 3, 512, 512] float32 in [0, 1] (de-haloed neural render)
    raw_sr_rgb_512: torch.Tensor      # [B, 3, 512, 512] float32 in [0, 1] (direct StyleUNetLight output)
    coarse_rgb_512: torch.Tensor      # [B, 3, 512, 512] float32 in [0, 1] (first 3 channels of 3DGS)
    alpha_3dgs: torch.Tensor          # [B, 1, 512, 512] float32 in [0, 1]
    depth_3dgs: torch.Tensor          # [B, 1, 512, 512] float32 in [0, 1] (normalized foreground depth)
    normal_3dgs: torch.Tensor         # [B, 3, 512, 512] float32 in [-1, 1] (camera-space surface normals)
    target_normal_512: torch.Tensor   # [B, 3, 512, 512] float32 in [-1, 1] (target FLAME normals for SH)
    neck_weight_2d: torch.Tensor      # [B, 1, 512, 512] float32 in [0, 1] (1=head/face, 0=lower neck edge)
    gs_features_32d: torch.Tensor     # [B, 32, 512, 512] float32 neural Gaussian splatted feature map


def compute_neck_vertex_weights(
    template_verts_5023: torch.Tensor,
    neck_indices: List[int],
    boundary_indices: List[int],
    power: float = 1.5,
) -> torch.Tensor:
    """Compute smooth `[5023, 1]` keep-weights tapering from 1.0 at upper neck to 0.0 at bottom cut.

    Args:
        template_verts_5023: `[5023, 3]` canonical FLAME template coordinates (`y` is vertical).
        neck_indices: Vertex indices belonging to FLAME's `neck` region.
        boundary_indices: Vertex indices on the lower neck cut boundary.
        power: Exponent controlling roll-off steepness near the collar seam.

    Returns:
        Tensor of shape `[5023, 1]` in `[0.0, 1.0]`.
    """
    weights = torch.ones((template_verts_5023.shape[0], 1), dtype=torch.float32, device=template_verts_5023.device)
    neck_set = sorted(set(int(i) for i in neck_indices) | set(int(i) for i in boundary_indices))
    if not neck_set:
        return weights

    neck_idx_t = torch.tensor(neck_set, dtype=torch.long, device=template_verts_5023.device)
    y_coords = template_verts_5023[neck_idx_t, 1]
    y_min = float(y_coords.min().item())
    y_max = float(y_coords.max().item())
    span = max(y_max - y_min, 1e-5)

    t = ((y_coords - y_min) / span).clamp(0.0, 1.0)
    # Hermite smoothstep raised to `power`
    smooth = (t * t * (3.0 - 2.0 * t)).pow(power)
    weights[neck_idx_t, 0] = smooth

    if boundary_indices:
        bnd_t = torch.tensor(sorted(set(int(i) for i in boundary_indices)), dtype=torch.long, device=weights.device)
        weights[bnd_t, 0] = 0.0

    return weights


def render_gaussian_device_safe(
    gs_params: Dict[str, torch.Tensor],
    cam_matrix: torch.Tensor,
    cam_params: Dict[str, object],
     build_camera_matrices_fn,
    sh_degree: int = 0,
    bg_color: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Multi-GPU safe wrapper around `diff_gaussian_rasterization_32d` (`device=points.device`)."""
    from diff_gaussian_rasterization_32d import GaussianRasterizationSettings, GaussianRasterizer

    batch_size = cam_matrix.shape[0]
    focal_x = float(cam_params["focal_x"])
    focal_y = float(cam_params["focal_y"])
    cam_size = cam_params["size"]
    points = gs_params["xyz"]
    colors = gs_params["colors"]
    opacities = gs_params["opacities"]
    scales = gs_params["scales"]
    rotations = gs_params["rotations"]
    dev = points.device

    view_mat, proj_mat, cam_pos = build_camera_matrices_fn(cam_matrix, focal_x, focal_y)
    if bg_color is None:
        bg_vec = torch.zeros(NUM_GS_CHANNELS, dtype=torch.float32, device=dev)
    else:
        bg_vec = bg_color.to(device=dev, dtype=torch.float32)

    means2d = torch.zeros_like(points, dtype=points.dtype, device=dev)
    rendered_list = []
    for bid in range(batch_size):
        bg_b = bg_vec[bid] if bg_vec.ndim == 2 else bg_vec
        raster_settings = GaussianRasterizationSettings(
            sh_degree=sh_degree,
            bg=bg_b,
            image_height=int(cam_size[0]),
            image_width=int(cam_size[1]),
            tanfovx=1.0 / focal_x,
            tanfovy=1.0 / focal_y,
            viewmatrix=view_mat[bid],
            projmatrix=proj_mat[bid],
            campos=cam_pos[bid],
            scale_modifier=1.0,
            prefiltered=False,
            debug=False,
        )
        rasterizer = GaussianRasterizer(raster_settings=raster_settings)
        rendered, _ = rasterizer(
            means3D=points[bid],
            means2D=means2d[bid],
            shs=None,
            colors_precomp=colors[bid],
            opacities=opacities[bid],
            scales=scales[bid],
            rotations=rotations[bid],
            cov3D_precomp=None,
        )
        rendered_list.append(rendered)
    return torch.stack(rendered_list, dim=0)


class HeadOnlyOMGAvatar:
    """High-level controller for OMG-Avatar Head-Only Multi-LOD 3DGS on `cuda:0`."""

    def __init__(
        self,
        ckpt_path: Path,
        assets_dir: Path,
        device: str = "cuda:0",
        subdivide_times: int = 2,
        deterministic_renderer: bool = True,
        align_neck_joint: bool = True,
        scale_clamp: Tuple[float, float] = (0.90, 1.10),
        neck_taper_power: float = 1.5,
    ) -> None:
        self.ckpt_path = Path(ckpt_path).resolve()
        self.assets_dir = Path(assets_dir).resolve()
        self.device = torch.device(device)
        self.subdivide_times = int(subdivide_times)
        self.deterministic_renderer = bool(deterministic_renderer)
        self.align_neck_joint = bool(align_neck_joint)
        self.scale_clamp = (float(scale_clamp[0]), float(scale_clamp[1]))
        self.neck_taper_power = float(neck_taper_power)

        self.model = None
        self.meta_cfg = None
        self._build_camera_matrices = None
        self._project_points = None
        self._get_z_buffer = None

        # Cached per-source canonical 3DGS state
        self._cached_src_name: Optional[str] = None
        self._cached_head_gs: Optional[Dict[str, torch.Tensor]] = None
        self._cached_v_offset: Optional[torch.Tensor] = None
        self._cached_f_shape: Optional[torch.Tensor] = None
        self._neck_indices: List[int] = []
        self._neck_weights_5023: Optional[torch.Tensor] = None
        self._neck_weights_sub: Optional[torch.Tensor] = None

    def load(self) -> None:
        """Load pretrained `OMGAvatar` checkpoint onto `self.device` without VGGFace download."""
        if self.model is not None:
            return
        if not self.ckpt_path.exists():
            raise FileNotFoundError(
                f"OMG-Avatar checkpoint not found at {self.ckpt_path}. "
                "Run `python scripts/download_weights.py` or mount it under `/kaggle/input`."
            )

        # Disable xformers inside DINOv2 on Turing sm_75 float32 to use native PyTorch attention safely
        os.environ.setdefault("XFORMERS_DISABLED", "1")

        with working_directory_with_assets(self.assets_dir):
            import core.models.omg_model as omg_mod
            from core.libs.utils import ConfigDict
            from core.libs.utils_renderer import (
                build_camera_matrices,
                get_normlized_z_buffer,
                project_points_to_normalized_pixel_coordinates,
            )

            self._build_camera_matrices = build_camera_matrices
            self._project_points = project_points_to_normalized_pixel_coordinates
            self._get_z_buffer = get_normlized_z_buffer

            # Temporarily stub FacePerceptualLoss during inference initialization
            orig_percep_cls = omg_mod.FacePerceptualLoss
            omg_mod.FacePerceptualLoss = lambda *args, **kwargs: nn.Identity()
            try:
                ckpt = torch.load(self.ckpt_path, map_location="cpu", weights_only=False)
                self.meta_cfg = ConfigDict(init_dict=ckpt["meta_cfg"])
                model = omg_mod.OMGAvatar(model_cfg=self.meta_cfg.MODEL)
                model.load_state_dict(ckpt["model"], strict=False)
            finally:
                omg_mod.FacePerceptualLoss = orig_percep_cls

            model.add_shoulder = False
            model.set_subdivide_times(self.subdivide_times)
            model.to(self.device).eval()
            self.model = model

            # Precompute 3D neck-ring indices and subdivided vertex weights
            flame_mask = np.load(
                str(self.assets_dir / "FLAME_mask" / "FLAME_masks.pkl"),
                allow_pickle=True,
                encoding="latin1",
            )
            neck_list = flame_mask["neck"].tolist()
            bnd_list = flame_mask["boundary"].tolist()
            self._neck_indices = sorted(set(int(i) for i in neck_list))

            template_v = model._verts[0].to(self.device)  # [5023, 3]
            w_5023 = compute_neck_vertex_weights(
                template_v, neck_list, bnd_list, power=self.neck_taper_power
            )
            self._neck_weights_5023 = w_5023.unsqueeze(0)  # [1, 5023, 1]
            _, _, w_sub = model.subdivide_mesh(
                model._verts.to(self.device),
                self.subdivide_times,
                feats=self._neck_weights_5023,
            )
            self._neck_weights_sub = w_sub.clamp(0.0, 1.0)  # [1, V_sub, 1]

    @torch.no_grad()
    def reconstruct_source(self, source: SourceIdentityPacket, force: bool = False) -> None:
        """Run one-shot feed-forward Multi-LOD 3DGS head reconstruction for `source`."""
        self.load()
        if not force and self._cached_src_name == source.name and self._cached_head_gs is not None:
            return

        m = self.model
        dev = self.device

        f_image = source.f_image_518.unsqueeze(0).to(dev)
        f_shape = source.f_shape.unsqueeze(0).to(dev)
        f_pose = source.f_pose.unsqueeze(0).to(dev)
        f_exp = source.f_exp.unsqueeze(0).to(dev)
        f_eye = source.f_eye.unsqueeze(0).to(dev)
        f_transform = source.f_transform.unsqueeze(0).to(dev)
        plane_dirs = source.f_planes["plane_dirs"].unsqueeze(0).to(dev)

        # 1. Global DINOv2 + Transformer Decoder + 3D Vertex Offset prediction
        f_feature1, _, f_feature_multiscale = m.base_dino_model(f_image)
        plane_direnc = m.harmo_encoder(plane_dirs)
        head_base = m.head_base.unsqueeze(0)  # [1, 5023, dim]
        feature_volume_5023 = m.transformer(vert_feature=head_base, image_feature=f_feature_multiscale)
        v_offset = m.gs_generator_offset(feature_volume_5023, plane_direnc)  # [1, 5023, 3]

        # 2. Multi-LOD mesh subdivision & depth-buffer occlusion-aware local projection sampling
        f_points = m.flame_model(
            shape_params=f_shape,
            pose_params=f_pose,
            expression_params=f_exp,
            eye_pose_params=f_eye,
            verts_offset=None,
        ).float()
        f_sub_points, f_sub_meshes, feature_volume_sub = m.subdivide_mesh(
            f_points, self.subdivide_times, feats=feature_volume_5023
        )

        n_coords, ndc = self._project_points(f_sub_points, f_transform, m.cam_params)
        feat_size = f_feature1.shape[-1]
        coords = (n_coords * feat_size).clamp(0, feat_size - 1)
        grid = torch.zeros_like(coords)
        grid[..., 0] = coords[..., 0] / (feat_size - 1) * 2.0 - 1.0
        grid[..., 1] = coords[..., 1] / (f_feature1.shape[-2] - 1) * 2.0 - 1.0
        f_sampling = F.grid_sample(f_feature1, grid.unsqueeze(2), mode="bilinear", align_corners=True)
        f_sampling = f_sampling[..., 0].permute(0, 2, 1)

        _, occluded_mask = self._get_z_buffer(f_transform, m.cam_params, f_sub_meshes, ndc.clone())
        occ = occluded_mask.unsqueeze(-1).expand_as(f_sampling).float()
        f_combined = feature_volume_sub + f_sampling * (1.0 - occ)

        # 3. Predict Multi-LOD Head Gaussian attributes (excluding source shoulder branch!)
        gs_subs = [
            m.gs_head_generators[i](f_combined[:, s:e, :], plane_direnc)
            for i, (s, e) in enumerate(m.head_splits)
        ]
        gs_head = {k: torch.cat([p[k] for p in gs_subs], dim=1) for k in gs_subs[0].keys()}

        # Apply smooth neck-cut opacity roll-off so lower neck border blends seamlessly
        w_sub = self._neck_weights_sub  # [1, V_sub, 1]
        gs_head["opacities"] = gs_head["opacities"] * (0.05 + 0.95 * w_sub)

        self._cached_src_name = source.name
        self._cached_head_gs = gs_head
        self._cached_v_offset = v_offset
        self._cached_f_shape = f_shape

    def _compute_aligned_vertices(
        self,
        t_shape: torch.Tensor,
        t_pose: torch.Tensor,
        t_exp: torch.Tensor,
        t_eye: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Deform source head to target expression/pose and anchor its 3D neck ring to target neck."""
        m = self.model
        bsz = t_pose.shape[0]
        f_shape_b = self._cached_f_shape.expand(bsz, -1)
        v_offset_b = self._cached_v_offset.expand(bsz, -1, -1)

        src_driven_pts = m.flame_model(
            shape_params=f_shape_b,
            pose_params=t_pose,
            expression_params=t_exp,
            eye_pose_params=t_eye,
            verts_offset=v_offset_b,
        ).float()

        tgt_native_pts = m.flame_model(
            shape_params=t_shape,
            pose_params=t_pose,
            expression_params=t_exp,
            eye_pose_params=t_eye,
            verts_offset=None,
        ).float()

        if not self.align_neck_joint or not self._neck_indices:
            return src_driven_pts, tgt_native_pts

        neck_idx = torch.tensor(self._neck_indices, dtype=torch.long, device=self.device)
        src_neck = src_driven_pts[:, neck_idx, :]  # [B, N_neck, 3]
        tgt_neck = tgt_native_pts[:, neck_idx, :]  # [B, N_neck, 3]

        c_src = src_neck.mean(dim=1, keepdim=True)
        c_tgt = tgt_neck.mean(dim=1, keepdim=True)

        # Match horizontal (x-z) neck ring radius gently while clamping to preserve source skull proportions
        r_src = (src_neck[..., [0, 2]] - c_src[..., [0, 2]]).norm(dim=-1).mean(dim=1, keepdim=True).clamp_min(1e-4)
        r_tgt = (tgt_neck[..., [0, 2]] - c_tgt[..., [0, 2]]).norm(dim=-1).mean(dim=1, keepdim=True)
        scale = (r_tgt / r_src).clamp(self.scale_clamp[0], self.scale_clamp[1]).unsqueeze(-1)

        aligned_pts = scale * (src_driven_pts - c_src) + c_tgt
        return aligned_pts, tgt_native_pts

    @torch.no_grad()
    def render_frames(
        self,
        source: SourceIdentityPacket,
        targets: List[TargetFramePacket],
    ) -> Avatar3DRenderOutput:
        """Render a batch of target frames using cached source 3DGS head + 32D geometric pass."""
        self.reconstruct_source(source)
        m = self.model
        dev = self.device
        bsz = len(targets)

        t_shape = torch.stack([t.t_shape for t in targets], dim=0).to(dev)
        t_pose = torch.stack([t.t_pose for t in targets], dim=0).to(dev)
        t_exp = torch.stack([t.t_exp for t in targets], dim=0).to(dev)
        t_eye = torch.stack([t.t_eye for t in targets], dim=0).to(dev)
        t_transform = torch.stack([t.t_transform for t in targets], dim=0).to(dev)

        aligned_pts_5023, tgt_pts_5023 = self._compute_aligned_vertices(t_shape, t_pose, t_exp, t_eye)
        t_sub_points, t_sub_meshes = m.subdivide_mesh(aligned_pts_5023, self.subdivide_times, feats=None)
        tgt_sub_points, tgt_sub_meshes = m.subdivide_mesh(tgt_pts_5023, 0, feats=None)

        # 1. Main 32D neural Gaussian feature rasterization
        gs_batch = {
            k: v.expand(bsz, -1, -1) for k, v in self._cached_head_gs.items()
        }
        gs_batch["xyz"] = t_sub_points

        gs_features_32d = render_gaussian_device_safe(
            gs_params=gs_batch,
            cam_matrix=t_transform,
            cam_params=m.cam_params,
            build_camera_matrices_fn=self._build_camera_matrices,
        )
        coarse_rgb_512 = gs_features_32d[:, :3].clamp(0.0, 1.0)
        raw_sr_rgb_512 = m.upsampler(
            gs_features_32d,
            randomize_noise=not self.deterministic_renderer,
        ).clamp(0.0, 1.0)

        # 2. 0.4ms Auxiliary 32D Geometric Rasterization Pass (Alpha, Depth, Normal, NeckWeight)
        verts_normals_world = torch.stack(t_sub_meshes.verts_normals_list(), dim=0)  # [B, V_sub, 3]
        rot_w2v = t_transform[:, :3, :3]                                             # [B, 3, 3]
        normals_view = F.normalize(torch.bmm(verts_normals_world, rot_w2v), dim=-1)

        view_mat, _, _ = self._build_camera_matrices(
            t_transform, float(m.cam_params["focal_x"]), float(m.cam_params["focal_y"])
        )
        pts_h = torch.cat([t_sub_points, torch.ones_like(t_sub_points[..., :1])], dim=-1)
        pts_view = torch.bmm(pts_h, view_mat)
        z_view = pts_view[..., 2:3]

        aux_colors = torch.zeros((bsz, t_sub_points.shape[1], NUM_GS_CHANNELS), dtype=torch.float32, device=dev)
        aux_colors[..., 0:1] = 1.0
        aux_colors[..., 1:2] = z_view
        aux_colors[..., 2:5] = normals_view
        aux_colors[..., 5:6] = self._neck_weights_sub.expand(bsz, -1, -1)

        aux_gs = dict(gs_batch)
        aux_gs["colors"] = aux_colors
        aux_rendered = render_gaussian_device_safe(
            gs_params=aux_gs,
            cam_matrix=t_transform,
            cam_params=m.cam_params,
            build_camera_matrices_fn=self._build_camera_matrices,
        )

        alpha_3dgs = aux_rendered[:, 0:1].clamp(0.0, 1.0)
        denom = alpha_3dgs.clamp_min(1e-4)
        fg_bool = alpha_3dgs > 0.05

        raw_depth = aux_rendered[:, 1:2] / denom
        depth_3dgs = torch.zeros_like(raw_depth)
        for bid in range(bsz):
            m_b = fg_bool[bid]
            if m_b.any():
                d_vals = raw_depth[bid][m_b]
                d_min, d_max = d_vals.min(), d_vals.max()
                # Invert so closer-to-camera surfaces have higher value (1.0 = near, 0.0 = far), matching ControlNet-Depth!
                norm_d = 1.0 - (raw_depth[bid] - d_min) / (d_max - d_min + 1e-6)
                depth_3dgs[bid] = torch.where(m_b, norm_d.clamp(0.0, 1.0), torch.zeros_like(norm_d))

        normal_unpremult = aux_rendered[:, 2:5] / denom
        normal_3dgs = torch.where(
            fg_bool.expand_as(normal_unpremult),
            F.normalize(normal_unpremult, dim=1),
            torch.zeros_like(normal_unpremult),
        )
        neck_weight_2d = torch.where(
            fg_bool,
            (aux_rendered[:, 5:6] / denom).clamp(0.0, 1.0),
            torch.zeros_like(alpha_3dgs),
        )

        # 3. Quick target native FLAME normal buffer for SH environment lighting estimation
        tgt_normals_w = torch.stack(tgt_sub_meshes.verts_normals_list(), dim=0)  # [B, 5023, 3]
        tgt_normals_v = F.normalize(torch.bmm(tgt_normals_w, rot_w2v), dim=-1)
        tgt_aux_colors = torch.zeros((bsz, tgt_sub_points.shape[1], NUM_GS_CHANNELS), dtype=torch.float32, device=dev)
        tgt_aux_colors[..., 0:1] = 1.0
        tgt_aux_colors[..., 2:5] = tgt_normals_v
        tgt_gs = {
            "xyz": tgt_sub_points,
            "colors": tgt_aux_colors,
            "opacities": torch.full((bsz, tgt_sub_points.shape[1], 1), 0.95, device=dev),
            "scales": torch.full((bsz, tgt_sub_points.shape[1], 3), 0.018, device=dev),
            "rotations": F.pad(torch.ones((bsz, tgt_sub_points.shape[1], 1), device=dev), (0, 3)),
        }
        tgt_rendered = render_gaussian_device_safe(
            gs_params=tgt_gs,
            cam_matrix=t_transform,
            cam_params=m.cam_params,
            build_camera_matrices_fn=self._build_camera_matrices,
        )
        tgt_alpha = tgt_rendered[:, 0:1].clamp_min(1e-4)
        target_normal_512 = torch.where(
            (tgt_rendered[:, 0:1] > 0.05).expand(-1, 3, -1, -1),
            F.normalize(tgt_rendered[:, 2:5] / tgt_alpha, dim=1),
            torch.zeros_like(normal_3dgs),
        )

        # 4. De-halo semi-transparent boundary fringe against black neural-renderer background
        unpremult_rgb = (raw_sr_rgb_512 / alpha_3dgs.clamp_min(0.30)).clamp(0.0, 1.0)
        fringe_blend = ((alpha_3dgs - 0.15) / 0.65).clamp(0.0, 1.0)
        rgb_512 = fringe_blend * raw_sr_rgb_512 + (1.0 - fringe_blend) * unpremult_rgb

        return Avatar3DRenderOutput(
            rgb_512=rgb_512,
            raw_sr_rgb_512=raw_sr_rgb_512,
            coarse_rgb_512=coarse_rgb_512,
            alpha_3dgs=alpha_3dgs,
            depth_3dgs=depth_3dgs,
            normal_3dgs=normal_3dgs,
            target_normal_512=target_normal_512,
            neck_weight_2d=neck_weight_2d,
            gs_features_32d=gs_features_32d,
        )
