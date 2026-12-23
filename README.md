# 3D-Aware Video Head Swapping with Feed-Forward 3DGS & Temporal Diffusion

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.4%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![3DGS](https://img.shields.io/badge/3DGS-Multi--LOD%20Feed--Forward-00A86B)](https://github.com/JianqiangRen/OMG-Avatar)
[![Diffusion](https://img.shields.io/badge/Diffusion-ControlNet%20%2B%20IP--Adapter%20%2B%20LoRA-FF6F00)](https://huggingface.co/docs/diffusers)
[![Kaggle Dual T4](https://img.shields.io/badge/Kaggle-Dual%20T4%20(2x16GB)-20BEFF?logo=kaggle&logoColor=white)](notebooks/Kaggle_3DGS_Diffusion_HeadSwap.ipynb)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

An end-to-end **One-Shot 3D-Aware Video Head Swapping** framework that bridges **Feed-Forward Multi-LOD 3D Gaussian Splatting** ([OMG-Avatar, CVPR 2026](https://arxiv.org/abs/2603.01506)) with **3D-Guided Temporal Diffusion Models** to replace an actor's entire head (face, skull geometry, ears, and hair) from a single source portrait onto a driving target video while preserving the target actor's body, collar, background, 3D head motion, facial expressions, eye gaze, illumination, and temporal coherence.

Engineered as an asynchronous **Dual-GPU Producer-Consumer Pipeline** optimized for **Kaggle Dual Tesla T4 (`2 × 16 GB VRAM`, FP16)**, supporting both **Zero-Shot Inference** and **Self-Supervised Pseudo-Paired Fine-Tuning (`GSControlAdapter` + `UNet LoRA`)**.

---

## Qualitative Results (Measured on Kaggle Dual T4)

![3D-Aware Video Head Swapping Visual Ablation](docs/demo_ablation_frame.png)
*Left to right: (1) One-shot Source Identity, (2) Target Driving Video, (3) Head-Only 3DGS baseline (exhibits cool illumination mismatch and matte boundary halo), (4) **Ours (3DGS + 3D SH/LAB Harmonizer + 3D-Guided Temporal Diffusion)** — seamlessly harmonized lighting, halo-free hair/jawline, and coherent neck-to-collar blending while preserving exact 3D head pose, gaze, and lip-sync.*

### Quantitative 4-Way Ablation Study (Kaggle Dual T4, `leijun.jpg → obama.mp4`, 90 frames)

| Method / Variant | ID-Sim ↑ | Exp-L1 ↓ | JawPose-L1 ↓ | AKD-Norm ↓ | Warp-Err ↓ | Seam-Grad ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `1_OMG_Naive` (Baseline 1) | 0.8004 | **0.1996** | 0.0054 | 0.1212 | **0.0053** | **0.1376** |
| `2_3DGS_HeadOnly` | **0.8180** | 0.2059 | 0.0059 | 0.1207 | 0.0061 | 0.1887 |
| `3_3DGS_Harmonized` | 0.8002 | 0.2079 | 0.0051 | 0.1210 | 0.0060 | 0.2352 |
| **`4_Ours_ZeroShot` (3DGS + Temporal Diffusion)** | 0.7988 | 0.2036 | **0.0050** | **0.1206** | 0.0078 | 0.1850 |

> *Notes: `4_Ours_ZeroShot` achieves the best **JawPose-L1 (`0.0050`)** and **AKD-Norm (`0.1206`)**, reduces **Seam-Grad** from `0.2352` (`3_3DGS_Harmonized`) down to `0.1850`, and visually removes matte halos & lighting mismatch while preserving `~0.80` ArcFace identity similarity. `1_OMG_Naive` reports lower `Warp-Err` / `Seam-Grad` because it pastes the unblended square 512×512 crop without disocclusion inpainting or hair/collar harmonization.*

### Dual-T4 Runtime & Peak VRAM Profile (90 frames, 24 FPS)

| Variant / Mode | Peak `cuda:0` VRAM | Peak `cuda:1` VRAM | Elapsed (90 frames) | Throughput |
| :--- | :---: | :---: | :---: | :---: |
| `omg_naive` (Baseline 1) | 3.22 GB | 0.00 GB | 118.26 s | 0.76 FPS |
| `3dgs_only` (Head-Only 3DGS) | 2.51 GB | 0.00 GB | 33.93 s | 2.65 FPS |
| `3dgs_harmonized` (+ SH/LAB + BG Bank) | 2.51 GB | 0.00 GB | 60.42 s | 1.49 FPS |
| **`full` (Ours: 3DGS + Temporal Diffusion)** | **2.65 GB** | **6.26 GB** | **319.92 s** | **0.28 FPS** |

---

## System Architecture

```mermaid
flowchart LR
    subgraph GPU0["GPU 0 (cuda:0): 3D Tracking, Parsing & Feed-Forward 3DGS"]
        TRK["FullFrameVideoTracker (FLAME + Bidirectional EMA + Affine A_t)"]
        PRS["SemanticHeadParser (19-class SegFormer + TemporalBackgroundBank)"]
        OMG["HeadOnlyOMGAvatar (79,936 Head Gaussians + 3D Neck Alignment)"]
        AUX["0.4ms 32D Aux Rasterizer (Alpha, Depth D_3dgs, Normal N_3dgs, Neck W_neck)"]
        HRM["3D Normal SH Relighting + Temporal CIE-LAB Harmonizer"]
    end

    subgraph GPU1["GPU 1 (cuda:1, FP16): 3D-Guided Temporal Diffusion Compositor"]
        CMP["4-Zone Differential Masking (M_core, M_hair, M_seam, M_disocc) + Depth Fusion"]
        ADP["ControlNet-Depth + 37ch GSControlAdapter (32D 3DGS -> UNet)"]
        UNet["SD1.5-Inpainting + IP-Adapter + LCM-LoRA + CrossFrameAttn (Frame 0 & t-1)"]
        PST["Optical-Flow Disocclusion Smoothing + 4-Level Laplacian Paste-Back (A_t^-1)"]
    end

    TRK --> PRS
    TRK --> OMG
    OMG --> AUX
    AUX --> HRM
    PRS --> CMP
    HRM --> CMP
    CMP --> ADP
    ADP --> UNet
    UNet --> PST
```

---

## Key Technical Contributions

1. **Head-Only Multi-LOD 3DGS with 3D Neck-Ring Alignment & Zero-C++-Change 32D Geometric Buffers (`headswap/avatar3d/omg_wrapper.py`)**:
   - Decouples source head Gaussians (`79,936` Multi-LOD primitives, `add_shoulder=False`) from source shoulders, applies cosine Hermite opacity tapering along FLAME neck boundary vertices, and anchors the source skull onto the target actor's 3D FLAME neck pivot with scale clamping.
   - Extracts exact analytical **per-pixel 3DGS alpha ($\alpha_{3dgs}$), normalized depth ($D_{3dgs}$), camera-space surface normals ($N_{3dgs}$), and 2D neck transition weights ($W_{neck}$)** in a single `~0.4 ms` auxiliary pass of `diff_gaussian_rasterization_32d` without modifying CUDA kernels.
   - Eliminates neural-renderer high-frequency flicker by enforcing deterministic decoding (`randomize_noise=False`) in `StyleUNetLight` and un-premultiplied fringe de-haloing.

2. **Full-Frame Zero-Phase Tracking & Temporal Background Recovery (`headswap/tracker/`)**:
   - Upgrades `GAGAvatar_track` with zero-phase **bidirectional EMA** bounding-box smoothing and exact forward/inverse `2×3` affine transforms $(A_t, A_t^{-1})$, preserving full-resolution target frames and unmatted collar/scene pixels.
   - Accumulates unoccluded scene pixels across video frames via `TemporalBackgroundBank` to pre-fill disocclusion holes left behind when replacing a larger target hairstyle before Diffusion.

3. **3D-Normal Illumination Harmonization & 4-Zone Differential Temporal Diffusion (`headswap/diffusion/`)**:
   - Performs 2nd-order **Spherical Harmonics (9-basis) relighting** from 3D surface normals plus temporal-EMA **CIE-LAB skin alignment** before compositing.
   - Partitions each frame into four disjoint zones (`M_core`, `M_hair`, `M_seam`, `M_disocc`) so Diffusion heals disoccluded backgrounds, stitches neck-to-collar seams, and refines outer hair while strictly locking inner 3DGS facial expressions and lip-sync.
   - Ensures temporal video stability via **`CrossFrameAttnProcessor`** (`attn1` attending to persistent video anchor Frame `0` + previous Frame `t-1`, fully compatible with IP-Adapter on `attn2`) and variance-preserving **optical-flow-warped latent noise**.

4. **37-Channel `GSControlAdapter` & Self-Swapping LoRA Fine-Tuning (`train_refiner.py`)**:
   - Introduces a lightweight (`~1.6M` params) zero-conv residual adapter projecting OMG-Avatar's 32D Gaussian neural field + `[Alpha, Depth, Normal]` directly into Stable Diffusion 1.5 UNet's 12 multi-scale encoder blocks alongside `UNet LoRA (rank=16)`, trained via self-supervised cross-frame self-swapping with photometric jitter and synthetic hair-disocclusion perturbation.

---

## Repository Structure

```text
3D-Aware-HeadSwap/
├── configs/
│   └── default_dual_t4.yaml                 # Dual-T4 GPU split, 3DGS LOD, Diffusion & training config
├── headswap/
│   ├── avatar3d/omg_wrapper.py              # Head-Only Multi-LOD 3DGS + 3D neck alignment + 32D aux pass
│   ├── diffusion/
│   │   ├── gs_control_adapter.py            # 37-channel 3DGS-to-UNet zero-conv residual adapter
│   │   ├── harmonizer.py                    # 3D Normal SH relighting + temporal CIE-LAB harmonizer
│   │   ├── mask_compositor.py               # 4-zone differential mask & 3D scene depth fuser
│   │   ├── temporal_attention.py            # CrossFrameAttnProcessor & optical-flow warped noise
│   │   └── video_blender.py                 # Differential latent diffusion & Laplacian paste-back
│   ├── evaluation/metrics.py                # ID-Sim, Exp-L1, JawPose-L1, AKD, Warp-Err, Seam-Grad, PSNR/SSIM/LPIPS
│   ├── tracker/
│   │   ├── full_frame_tracker.py            # Full-frame FLAME tracker + Transformers 5.x & ONNXRuntime compat
│   │   └── head_parser.py                   # 19-class SegFormer parser + TemporalBackgroundBank
│   ├── utils/
│   │   ├── affine.py                        # Bidirectional EMA, exact affine warp & 4-level Laplacian pyramid
│   │   ├── config.py                        # YAML config loader, overrides & Dual-GPU device resolver
│   │   └── io_video.py                      # Streaming H.264 video IO, ffmpeg audio muxing, 4-panel ablation grid
│   └── pipeline.py                          # Async Producer (cuda:0) -> Consumer (cuda:1) coordinator
├── notebooks/
│   ├── Kaggle_3DGS_Diffusion_HeadSwap.ipynb # End-to-end Kaggle Dual-T4 notebook
│   └── kernel-metadata.json                 # Kaggle CLI push configuration (`NvidiaTeslaT4`)
├── scripts/
│   ├── kaggle_setup.sh                      # ABI-locked setup & sm_75 CUDA 13 build script
│   └── download_weights.py                  # Offline `/kaggle/input` symlinker & online weight fetcher
├── tests/test_smoke.py                      # Automated unit & module verification suite (9/9 passing)
├── swap_video.py                            # Video head-swapping CLI & 4-way ablation runner
├── train_refiner.py                         # Self-swapping Dual-T4 trainer for GSControlAdapter + LoRA
└── evaluate.py                              # Quantitative evaluator & Markdown/CSV table generator
```

---

## Quick Start

### 1. Environment Setup (Kaggle Dual T4 / Linux CUDA)
```bash
TORCH_CUDA_ARCH_LIST="7.5" MAX_JOBS=4 bash scripts/kaggle_setup.sh
python3 scripts/download_weights.py --prefetch_diffusion
python3 -m unittest discover -s tests -v
```

### 2. Zero-Shot One-Shot Video Head Swapping
```bash
python3 swap_video.py \
    --source path/to/source_portrait.jpg \
    --target path/to/target_video.mp4 \
    --output outputs/swapped.mp4 \
    --mode full \
    --save_ablation_grid
```

### 3. 4-Way Ablation Study & Quantitative Evaluation
```bash
python3 swap_video.py \
    --source path/to/source_portrait.jpg \
    --target path/to/target_video.mp4 \
    --output outputs/study \
    --max_frames 120 \
    --run_all_ablations

python3 evaluate.py \
    --source path/to/source_portrait.jpg \
    --target path/to/target_video.mp4 \
    --swapped \
        "1_OMG_Naive=outputs/study_omg_naive.mp4" \
        "2_3DGS_HeadOnly=outputs/study_3dgs_only.mp4" \
        "3_3DGS_Harmonized=outputs/study_3dgs_harmonized.mp4" \
        "4_Ours_ZeroShot=outputs/study_full.mp4" \
    --out_prefix outputs/ablation_metrics
```

### 4. Lightweight Self-Swapping Fine-Tuning (`GSControlAdapter + UNet LoRA`)
```bash
python3 train_refiner.py \
    --video_dir path/to/talking_head_clips \
    --output_dir ckpts/refiner_finetuned \
    --max_steps 3000

python3 swap_video.py \
    --source path/to/source_portrait.jpg \
    --target path/to/target_video.mp4 \
    --output outputs/swapped_finetuned.mp4 \
    --refiner_ckpt ckpts/refiner_finetuned/final
```

---

## Acknowledgements & Ethical Use

- Built upon [OMG-Avatar](https://github.com/JianqiangRen/OMG-Avatar) (CVPR 2026) and [GAGAvatar / GAGAvatar_track](https://github.com/xg-chu/GAGAvatar) (NeurIPS 2024).
- Intended strictly for academic research, computer graphics education, and portfolio demonstration. Unauthorized impersonation or non-consensual synthetic media generation is prohibited.
