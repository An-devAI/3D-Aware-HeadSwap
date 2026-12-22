#!/usr/bin/env python3
"""CLI entrypoint for One-Shot 3D-Aware Video Head Swapping (Local & Kaggle Dual T4)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from headswap.pipeline import VALID_MODES, DualGPUVideoHeadSwapPipeline
from headswap.utils.config import load_config


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="One-Shot 3D-Aware Video Head Swapping (OMG-Avatar 3DGS + Temporal Diffusion)"
    )
    parser.add_argument("--source", "-s", required=True, type=str, help="Path to source identity portrait image")
    parser.add_argument("--target", "-t", required=True, type=str, help="Path to target driving video (.mp4)")
    parser.add_argument("--output", "-o", default="outputs/swapped.mp4", type=str, help="Output video path")
    parser.add_argument(
        "--config",
        "-c",
        default=str(Path(__file__).resolve().parent / "configs" / "default_dual_t4.yaml"),
        type=str,
        help="Path to YAML configuration file",
    )
    parser.add_argument(
        "--mode",
        default="full",
        choices=list(VALID_MODES),
        help="Pipeline variant (`full`, `3dgs_harmonized`, `3dgs_only`, `omg_naive`)",
    )
    parser.add_argument(
        "--run_all_ablations",
        action="store_true",
        help="Run all 4 ablation modes sequentially and save separate videos + summary JSON",
    )
    parser.add_argument("--refiner_ckpt", default=None, type=str, help="Optional fine-tuned LoRA + GSControlAdapter dir")
    parser.add_argument("--max_frames", default=None, type=int, help="Limit number of video frames processed")
    parser.add_argument("--steps", default=None, type=int, help="Override diffusion denoising steps")
    parser.add_argument("--no_lcm", action="store_true", help="Use standard 20-step DDIM instead of LCM-LoRA")
    parser.add_argument("--save_ablation_grid", action="store_true", help="Export 4-panel visual comparison video")
    parser.add_argument("--force_retrack", action="store_true", help="Re-run target video FLAME tracking ignoring cache")
    parser.add_argument(
        "--override",
        nargs="*",
        default=None,
        help="Dot-notation config overrides, e.g. diffusion.guidance_scale=2.2 avatar3d.subdivide_times=2",
    )
    return parser


def main() -> None:
    args = build_argparser().parse_args()
    cfg = load_config(args.config, overrides=args.override)

    if args.refiner_ckpt is not None:
        cfg.paths.refiner_ckpt_dir = args.refiner_ckpt
    if args.max_frames is not None:
        cfg.video.max_frames = args.max_frames
    if args.no_lcm:
        cfg.diffusion.use_lcm = False
        if args.steps is None and int(cfg.diffusion.num_inference_steps) <= 10:
            cfg.diffusion.num_inference_steps = 20
        if float(cfg.diffusion.guidance_scale) < 4.0:
            cfg.diffusion.guidance_scale = 6.5
    if args.steps is not None:
        cfg.diffusion.num_inference_steps = args.steps

    torch_precision_set = False
    try:
        import torch

        torch.set_float32_matmul_precision("high")
        torch_precision_set = True
    except Exception:
        pass
    _ = torch_precision_set

    pipeline = DualGPUVideoHeadSwapPipeline(cfg)
    out_base = Path(args.output).resolve()

    if args.run_all_ablations:
        all_stats = {}
        for m in ("omg_naive", "3dgs_only", "3dgs_harmonized", "full"):
            m_out = out_base.with_name(f"{out_base.stem}_{m}.mp4")
            stats = pipeline.run(
                source_image_path=args.source,
                target_video_path=args.target,
                output_video_path=m_out,
                mode=m,
                save_ablation_grid=(m == "full" and args.save_ablation_grid),
                force_retrack=(args.force_retrack and m == "omg_naive"),
            )
            all_stats[m] = stats
        summary_path = out_base.with_name(f"{out_base.stem}_ablation_summary.json")
        summary_path.write_text(json.dumps(all_stats, indent=2), encoding="utf-8")
        print(f"Saved 4-way ablation summary to {summary_path}")
    else:
        pipeline.run(
            source_image_path=args.source,
            target_video_path=args.target,
            output_video_path=out_base,
            mode=args.mode,
            save_ablation_grid=args.save_ablation_grid,
            force_retrack=args.force_retrack,
        )


if __name__ == "__main__":
    main()
