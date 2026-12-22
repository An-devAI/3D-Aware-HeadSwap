#!/usr/bin/env python3
"""CLI Quantitative Evaluation & Markdown Ablation Table Generator for OMG-HeadSwap."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List

from headswap.evaluation.metrics import VideoHeadSwapEvaluator
from headswap.utils.config import load_config, resolve_devices, resolve_omg_environment


def format_markdown_table(rows: Dict[str, Dict[str, float]]) -> str:
    if not rows:
        return ""
    metric_keys = list(next(iter(rows.values())).keys())
    header = "| Method / Variant | " + " | ".join(metric_keys) + " |"
    sep = "| :--- | " + " | ".join([":---:" for _ in metric_keys]) + " |"
    lines = [header, sep]
    for name, metrics in rows.items():
        vals = [f"{metrics.get(k, float('nan')):.4f}" for k in metric_keys]
        lines.append(f"| **{name}** | " + " | ".join(vals) + " |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate 3D-Aware Video Head Swapping quality & temporal stability")
    ap.add_argument("--source", "-s", required=True, type=str, help="Source portrait image path")
    ap.add_argument("--target", "-t", required=True, type=str, help="Target driving video path")
    ap.add_argument(
        "--swapped",
        "-w",
        required=True,
        nargs="+",
        help="One or more swapped videos (`path.mp4` or `Label=path.mp4` for multi-method comparison)",
    )
    ap.add_argument(
        "--config",
        "-c",
        default=str(Path(__file__).resolve().parent / "configs" / "default_dual_t4.yaml"),
        type=str,
    )
    ap.add_argument("--same_id", action="store_true", help="Also compute paired PSNR / SSIM / LPIPS")
    ap.add_argument("--max_frames", default=150, type=int)
    ap.add_argument("--stride", default=2, type=int)
    ap.add_argument("--out_prefix", default="outputs/eval_report", type=str)
    args = ap.parse_args()

    cfg = load_config(args.config)
    project_root = Path(__file__).resolve().parent
    _, assets_dir, _ = resolve_omg_environment(cfg, project_root)
    gpu_3dgs, _ = resolve_devices(cfg)
    cache_dir = (project_root / str(cfg.paths.get("cache_dir", "./cache"))).resolve()

    evaluator = VideoHeadSwapEvaluator(
        assets_dir=assets_dir,
        device=gpu_3dgs,
        parser_model_id=str(cfg.parser.get("model_id", "jonathandinu/face-parsing")),
    )

    all_results: Dict[str, Dict[str, float]] = {}
    for spec in args.swapped:
        if "=" in spec:
            label, vpath = spec.split("=", 1)
        else:
            label = Path(spec).stem
            vpath = spec
        print(f"Evaluating [{label}] -> {vpath} ...")
        res = evaluator.evaluate_video(
            source_image_path=args.source,
            target_video_path=args.target,
            swapped_video_path=vpath,
            same_id=args.same_id,
            max_frames=args.max_frames,
            frame_stride=args.stride,
            cache_dir=cache_dir,
        )
        all_results[label] = res

    md_table = format_markdown_table(all_results)
    print("\n================ Quantitative Evaluation Report ================\n")
    print(md_table)
    print("\n================================================================\n")

    out_prefix = Path(args.out_prefix).resolve()
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    out_prefix.with_suffix(".json").write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    out_prefix.with_suffix(".md").write_text(md_table + "\n", encoding="utf-8")

    metric_cols: List[str] = list(next(iter(all_results.values())).keys())
    with out_prefix.with_suffix(".csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["method"] + metric_cols)
        for label, metrics in all_results.items():
            writer.writerow([label] + [metrics.get(k) for k in metric_cols])

    print(f"Saved evaluation reports: {out_prefix}.{{md,csv,json}}")


if __name__ == "__main__":
    main()
