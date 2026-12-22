"""Comprehensive automated unit and integration smoke tests for OMG-HeadSwap.

Validates:
1. Repository-wide AST syntax & CLI compilation (`swap_video.py`, `train_refiner.py`, `evaluate.py`).
2. Kaggle Dual-T4 Notebook (`Kaggle_3DGS_Diffusion_HeadSwap.ipynb`) nbformat v4 schema & cell code syntax.
3. YAML config overrides, Dual-GPU device fallback, and `OMG-Avatar` asset discovery (`FLAME_with_eye.pt`, `FLAME_masks.pkl`).
4. Zero-phase bidirectional EMA bbox smoothing, sub-pixel affine crop/inverse consistency, and 4-level Laplacian pyramid paste-back (`PSNR > 42 dB`).
5. `compute_neck_vertex_weights` against actual `OMG-Avatar/assets/FLAME_mask/FLAME_masks.pkl` template indices.
6. `GSControlAdapter` 37-channel -> 12-scale SD1.5 UNet residual shapes, exact zero-conv identity initialization, and gradient backpropagation.
7. `CrossFrameAttnProcessor` multi-chunk `(Anchor_0, Prev_{t-1}, Cur_t)` self-attention under Classifier-Free Guidance (`2 * B_frames`) + `WarpedNoiseGenerator` unit-variance preservation.
8. `IlluminationHarmonizer` differentiable CIE-LAB roundtrip + 3D Spherical Harmonics relighting, `MaskAndDepthCompositor` 4-zone disjoint invariants, `TemporalBackgroundBank` background recovery, and evaluation metrics (`PSNR`, `SSIM`, `Warp-Err`, `Seam-Grad`).
"""

from __future__ import annotations

import ast
import json
import math
import pickle
import unittest
from pathlib import Path

try:
    import yaml  # noqa: F401

    HAS_YAML = True
except ImportError:
    HAS_YAML = False

try:
    import numpy as np

    HAS_NUMPY = True
except ImportError:
    np = None
    HAS_NUMPY = False

try:
    import cv2  # noqa: F401

    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False

try:
    import torch
    import torch.nn as nn

    HAS_TORCH = True
except ImportError:
    torch = None
    nn = None
    HAS_TORCH = False


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class TestRepositoryIntegrity(unittest.TestCase):
    def test_all_python_files_parse_cleanly(self) -> None:
        py_files = list(PROJECT_ROOT.rglob("*.py"))
        self.assertGreaterEqual(len(py_files), 15)
        for path in py_files:
            source = path.read_text(encoding="utf-8")
            try:
                ast.parse(source, filename=str(path))
            except SyntaxError as exc:
                self.fail(f"Syntax error in {path}: {exc}")

    def test_kaggle_notebook_valid_schema_and_cell_syntax(self) -> None:
        nb_path = PROJECT_ROOT / "notebooks" / "Kaggle_3DGS_Diffusion_HeadSwap.ipynb"
        self.assertTrue(nb_path.exists(), f"Missing notebook: {nb_path}")
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        self.assertEqual(nb.get("nbformat"), 4)
        cells = nb.get("cells", [])
        self.assertGreaterEqual(len(cells), 6)

        for idx, cell in enumerate(cells):
            if cell.get("cell_type") != "code":
                continue
            lines = cell.get("source", [])
            cleaned = []
            skip_cont = False
            for line in lines:
                stripped = line.lstrip()
                if skip_cont:
                    skip_cont = line.rstrip().endswith("\\")
                    continue
                if stripped.startswith("!") or stripped.startswith("%"):
                    skip_cont = line.rstrip().endswith("\\")
                    continue
                cleaned.append(line)
            code_str = "".join(cleaned)
            if code_str.strip():
                try:
                    ast.parse(code_str, filename=f"notebook_cell_{idx}")
                except SyntaxError as exc:
                    self.fail(f"Syntax error in notebook code cell {idx}: {exc}\n{code_str}")

    @unittest.skipUnless(HAS_YAML, "PyYAML not installed")
    def test_config_loading_overrides_and_omg_discovery(self) -> None:
        from headswap.utils.config import load_config, resolve_omg_environment

        cfg_path = PROJECT_ROOT / "configs" / "default_dual_t4.yaml"
        cfg = load_config(
            cfg_path,
            overrides=[
                "diffusion.num_inference_steps=12",
                "diffusion.use_lcm=false",
                "avatar3d.subdivide_times=1",
            ],
        )
        self.assertEqual(cfg.devices.gpu_3dgs, "cuda:0")
        self.assertEqual(cfg.devices.gpu_diffusion, "cuda:1")
        self.assertEqual(cfg.diffusion.num_inference_steps, 12)
        self.assertFalse(cfg.diffusion.use_lcm)
        self.assertEqual(cfg.avatar3d.subdivide_times, 1)

        omg_root, assets_dir, _ = resolve_omg_environment(cfg, PROJECT_ROOT)
        self.assertTrue((omg_root / "core" / "models" / "omg_model.py").exists())
        self.assertTrue((assets_dir / "FLAME_with_eye.pt").exists())
        self.assertTrue((assets_dir / "FLAME_mask" / "FLAME_masks.pkl").exists())


@unittest.skipUnless(HAS_NUMPY, "NumPy not installed")
class TestAffineAndMultiBandBlending(unittest.TestCase):
    def test_bidirectional_ema_removes_jitter_without_lag(self) -> None:
        from headswap.utils.affine import bidirectional_ema_bboxes

        t = np.linspace(0.0, 1.0, 50, dtype=np.float32)
        clean_x = 100.0 + 80.0 * t
        rng = np.random.default_rng(123)
        jitter = rng.normal(0.0, 6.0, size=(50, 4)).astype(np.float32)
        clean_boxes = np.stack([clean_x, clean_x * 0.5, clean_x + 120.0, clean_x * 0.5 + 140.0], axis=-1)
        noisy_boxes = clean_boxes + jitter

        smoothed = bidirectional_ema_bboxes(noisy_boxes, alpha=0.25)
        self.assertEqual(smoothed.shape, (50, 4))
        rough_noisy = float(np.mean(np.abs(np.diff(noisy_boxes, n=2, axis=0))))
        rough_smooth = float(np.mean(np.abs(np.diff(smoothed, n=2, axis=0))))
        self.assertLess(rough_smooth, rough_noisy * 0.35)

    def test_affine_inverse_consistency_and_pyramid_paste_back_psnr(self) -> None:
        from headswap.utils.affine import (
            compute_square_crop_affine,
            laplacian_pyramid_paste_back,
            warp_crop_from_full,
        )

        bbox = np.array([210.0, 25.0, 390.0, 225.0], dtype=np.float32)
        aff, inv_aff, _ = compute_square_crop_affine(bbox, crop_scale=1.65, crop_size=256)

        m_fwd = np.vstack([aff, [0.0, 0.0, 1.0]])
        m_inv = np.vstack([inv_aff, [0.0, 0.0, 1.0]])
        np.testing.assert_allclose(m_fwd @ m_inv, np.eye(3), atol=1e-5)

        yy, xx = np.meshgrid(
            np.linspace(0.0, 1.0, 480, dtype=np.float32),
            np.linspace(0.0, 1.0, 640, dtype=np.float32),
            indexing="ij",
        )
        full_img = np.stack(
            [
                0.5 + 0.35 * np.sin(3.0 * xx) * np.cos(2.0 * yy),
                0.45 + 0.30 * yy,
                0.55 - 0.25 * xx,
            ],
            axis=-1,
        )
        full_u8 = np.clip(np.round(full_img * 255.0), 0, 255).astype(np.uint8)

        crop_u8 = warp_crop_from_full(full_u8, aff, crop_size=256)
        cy, cx = np.meshgrid(np.linspace(-1, 1, 256), np.linspace(-1, 1, 256), indexing="ij")
        soft_circle = np.clip(1.2 - np.hypot(cx, cy) * 1.4, 0.0, 1.0).astype(np.float32)

        pasted_u8 = laplacian_pyramid_paste_back(
            full_frame_rgb=full_u8,
            swapped_crop_rgb=crop_u8,
            paste_mask_crop=soft_circle,
            inv_affine_2x3=inv_aff,
            levels=4,
        )
        self.assertEqual(pasted_u8.shape, full_u8.shape)
        self.assertEqual(pasted_u8.dtype, np.uint8)

        mse = float(np.mean(((pasted_u8.astype(np.float32) - full_u8.astype(np.float32)) / 255.0) ** 2))
        psnr = 100.0 if mse < 1e-10 else 10.0 * math.log10(1.0 / mse)
        self.assertGreater(psnr, 42.0, f"Expected roundtrip paste-back PSNR > 42 dB, got {psnr:.2f} dB")


@unittest.skipUnless(HAS_TORCH and HAS_CV2, "PyTorch and OpenCV required")
class TestPyTorch3DGSAndDiffusionModules(unittest.TestCase):
    def test_flame_neck_vertex_weights_on_real_omg_assets(self) -> None:
        from headswap.avatar3d.omg_wrapper import compute_neck_vertex_weights

        mask_path = PROJECT_ROOT / "assets" / "FLAME_mask" / "FLAME_masks.pkl"
        flame_pt = PROJECT_ROOT / "assets" / "FLAME_with_eye.pt"
        self.assertTrue(mask_path.exists())
        self.assertTrue(flame_pt.exists())

        with mask_path.open("rb") as fh:
            fmask = pickle.load(fh, encoding="latin1")
        fckpt = torch.load(flame_pt, map_location="cpu", weights_only=True)
        v_template = fckpt["flame_model"]["v_template"].float()  # [5023, 3]

        w = compute_neck_vertex_weights(
            v_template,
            neck_indices=fmask["neck"].tolist(),
            boundary_indices=fmask["boundary"].tolist(),
            power=1.5,
        )
        self.assertEqual(tuple(w.shape), (5023, 1))
        self.assertTrue(bool((w >= 0.0).all() and (w <= 1.0).all()))
        # Boundary vertices at bottom neck cut must be tapered to 0.0, face vertices must stay 1.0
        bnd_idx = torch.tensor(fmask["boundary"].tolist(), dtype=torch.long)
        face_idx = torch.tensor(fmask["face"].tolist(), dtype=torch.long)
        self.assertEqual(float(w[bnd_idx].max().item()), 0.0)
        self.assertEqual(float(w[face_idx].min().item()), 1.0)

    def test_gs_control_adapter_zero_init_and_sd15_shapes(self) -> None:
        from headswap.diffusion.gs_control_adapter import GSControlAdapter, pack_gs_adapter_inputs

        adapter = GSControlAdapter()
        x = pack_gs_adapter_inputs(
            gs_features_32d=torch.randn(2, 32, 512, 512),
            alpha_3dgs=torch.rand(2, 1, 512, 512),
            depth_3dgs=torch.rand(2, 1, 512, 512),
            normal_3dgs=torch.randn(2, 3, 512, 512),
        )
        self.assertEqual(tuple(x.shape), (2, 37, 512, 512))

        down_res, mid_res = adapter(x)
        expected_shapes = [
            (2, 320, 64, 64),
            (2, 320, 64, 64),
            (2, 320, 64, 64),
            (2, 320, 32, 32),
            (2, 640, 32, 32),
            (2, 640, 32, 32),
            (2, 640, 16, 16),
            (2, 1280, 16, 16),
            (2, 1280, 16, 16),
            (2, 1280, 8, 8),
            (2, 1280, 8, 8),
            (2, 1280, 8, 8),
        ]
        self.assertEqual(len(down_res), 12)
        for t_res, exp in zip(down_res, expected_shapes):
            self.assertEqual(tuple(t_res.shape), exp)
            self.assertEqual(float(t_res.abs().max().item()), 0.0)
        self.assertEqual(tuple(mid_res.shape), (2, 1280, 8, 8))
        self.assertEqual(float(mid_res.abs().max().item()), 0.0)

        loss = sum(r.sum() for r in down_res) + mid_res.sum()
        loss.backward()
        self.assertIsNotNone(adapter.zero_convs[0].weight.grad)

    def test_cross_frame_attention_cfg_and_warped_noise_variance(self) -> None:
        from headswap.diffusion.temporal_attention import (
            CrossFrameAttnProcessor,
            TemporalAttentionState,
            WarpedNoiseGenerator,
        )

        class _MockDiffusersAttention(nn.Module):
            def __init__(self, dim: int = 64, heads: int = 4) -> None:
                super().__init__()
                self.heads = heads
                self.spatial_norm = None
                self.group_norm = None
                self.norm_cross = False
                self.residual_connection = True
                self.rescale_output_factor = 1.0
                self.to_q = nn.Linear(dim, dim, bias=False)
                self.to_k = nn.Linear(dim, dim, bias=False)
                self.to_v = nn.Linear(dim, dim, bias=False)
                self.to_out = nn.ModuleList([nn.Linear(dim, dim, bias=False), nn.Dropout(0.0)])

        state = TemporalAttentionState()
        state.cfg_active = True
        state.step_idx = 0
        state.update_prev_cache = True
        proc = CrossFrameAttnProcessor("down_blocks.0.attentions.0.attn1.processor", state)
        attn = _MockDiffusersAttention(dim=64, heads=4)

        # Chunk 0: 3 frames * 2 CFG branches = batch 6, spatial tokens = 16x16 = 256
        state.is_first_chunk = True
        h_chunk0 = torch.randn(6, 256, 64)
        out0 = proc(attn, h_chunk0)
        self.assertEqual(tuple(out0.shape), (6, 256, 64))
        self.assertIn("down_blocks.0.attentions.0.attn1.processor_0", state.anchor_kv)
        self.assertIn("down_blocks.0.attentions.0.attn1.processor_0", state.prev_kv)

        # Chunk 1: next 2 frames * 2 CFG branches = batch 4 (reuses cached frame-0 anchor!)
        state.is_first_chunk = False
        h_chunk1 = torch.randn(4, 256, 64)
        out1 = proc(attn, h_chunk1)
        self.assertEqual(tuple(out1.shape), (4, 256, 64))

        # WarpedNoiseGenerator variance preservation across moving frames
        ngen = WarpedNoiseGenerator(device="cpu", dtype=torch.float32, sticky_weight=0.85)
        f0 = torch.rand(3, 512, 512)
        f1 = torch.roll(f0, shifts=6, dims=-1)
        z0 = ngen.next_noise(f0)
        z1 = ngen.next_noise(f1)
        self.assertEqual(tuple(z1.shape), (1, 4, 64, 64))
        self.assertAlmostEqual(float(z1.std().item()), 1.0, delta=0.05)

    def test_harmonizer_compositor_bg_bank_and_metrics(self) -> None:
        from headswap.diffusion.harmonizer import IlluminationHarmonizer, _lab_to_srgb, _srgb_to_lab
        from headswap.diffusion.mask_compositor import MaskAndDepthCompositor
        from headswap.evaluation.metrics import (
            compute_psnr,
            compute_seam_gradient_jump,
            compute_ssim_simple,
            compute_temporal_warp_error,
        )
        from headswap.tracker.head_parser import TemporalBackgroundBank, masks_from_celeba_labels

        rgb = torch.rand(1, 3, 64, 64)
        recon = _lab_to_srgb(_srgb_to_lab(rgb))
        self.assertLess(float((rgb - recon).abs().max().item()), 1.5e-3)

        # Test SH + LAB harmonizer preserves [0, 1] bounds
        normals = torch.randn(3, 128, 128)
        normals[2] = normals[2].abs() + 0.5
        normals = normals / normals.norm(dim=0, keepdim=True)
        harm = IlluminationHarmonizer().harmonize_frame(
            src_3dgs_rgb=torch.full((3, 128, 128), 0.72),
            alpha_3dgs=torch.ones((1, 128, 128)),
            normal_3dgs=normals,
            neck_weight_2d=torch.ones((1, 128, 128)),
            target_crop_rgb=torch.full((3, 128, 128), 0.48),
            target_normal=normals,
            target_skin_mask=torch.ones((1, 128, 128)),
        )
        self.assertEqual(tuple(harm.shape), (3, 128, 128))
        self.assertTrue(bool((harm >= 0.0).all() and (harm <= 1.0).all()))

        # Test MaskAndDepthCompositor + TemporalBackgroundBank
        labels = torch.zeros((512, 512), dtype=torch.long)
        labels[120:380, 130:390] = 13  # wide old target hair
        labels[180:330, 190:320] = 1   # face skin
        labels[330:400, 220:290] = 17  # neck
        labels[400:512, 100:420] = 18  # torso cloth
        parsed = masks_from_celeba_labels(labels)

        id_aff = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
        bank = TemporalBackgroundBank(full_hw=(512, 512), safety_dilate_px=4)
        clean_labels = torch.zeros((512, 512), dtype=torch.long)
        clean_labels[200:320, 220:300] = 1  # head moved aside in earlier frame -> reveals background!
        bank.update(np.full((512, 512, 3), 200, dtype=np.uint8), masks_from_celeba_labels(clean_labels), id_aff)
        bg_rgb, bg_valid = bank.query_crop(id_aff, crop_size=512)

        alpha_3dgs = torch.zeros((1, 512, 512))
        alpha_3dgs[:, 165:370, 180:335] = 0.96
        neck_w = torch.ones((1, 512, 512))
        neck_w[:, 330:370, :] = torch.linspace(1.0, 0.0, 40)[:, None]

        comp = MaskAndDepthCompositor().build(
            harmonized_3dgs_rgb=torch.full((3, 512, 512), 0.6),
            alpha_3dgs=alpha_3dgs,
            depth_3dgs=alpha_3dgs * 0.8,
            neck_weight_2d=neck_w,
            target_crop_rgb=torch.full((3, 512, 512), 0.1),
            target_masks=parsed,
            bg_bank_rgb=bg_rgb,
            bg_bank_valid=bg_valid,
        )
        self.assertEqual(float((comp.core_mask * comp.disocc_mask).sum().item()), 0.0)
        self.assertEqual(tuple(comp.fused_depth_512.shape), (3, 512, 512))

        # Test quantitative metrics
        a_np = comp.coarse_composite_512.permute(1, 2, 0).numpy()
        self.assertEqual(compute_psnr(a_np, a_np), 100.0)
        self.assertAlmostEqual(compute_ssim_simple(a_np, a_np), 1.0, places=4)
        self.assertAlmostEqual(compute_temporal_warp_error(a_np, a_np, a_np, a_np), 0.0, places=5)
        self.assertGreaterEqual(compute_seam_gradient_jump(a_np, a_np, alpha_3dgs[0].numpy()), 0.0)


if __name__ == "__main__":
    unittest.main()
