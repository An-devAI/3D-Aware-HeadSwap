#!/usr/bin/env python3
"""Smart asset and checkpoint manager for OMG-HeadSwap (Local & Kaggle Dual T4).

Features:
1. Symlinks existing FLAME & watermark assets from sibling `../OMG-Avatar/assets`
   or `./third_party/OMG-Avatar/assets` without duplicating disk usage.
2. Scans `/kaggle/input` datasets automatically for offline/cached weights:
   - `omg_ckpt.pt`
   - `track_resources.tar` or pre-extracted `vgghead/`, `emica/`, `matting/`
   - FLAME assets (`FLAME_with_eye.pt`, `FLAME_mask/FLAME_masks.pkl`, etc.)
3. Downloads missing weights automatically when online:
   - `GAGAvatar_track` resources from HuggingFace (`xg-chu/GAGAvatar_track`)
   - `OMG-Avatar` checkpoint bundle via Google Drive (`1YS_Y0j3iiuJd-7fFhphTnsE8XbNXknYU`)
   - Optional HuggingFace Diffusion / Depth / Face-Parsing model prefetching
"""

from __future__ import annotations

import argparse
import os
import shutil
import tarfile
import urllib.request
from pathlib import Path
from typing import Iterable, Optional


TRACK_RESOURCES_URLS = [
    "https://huggingface.co/xg-chu/GAGAvatar_track/resolve/main/track_resources.tar",
    "https://hf-mirror.com/xg-chu/GAGAvatar_track/resolve/main/track_resources.tar",
]
OMG_GDRIVE_FILE_ID = "1YS_Y0j3iiuJd-7fFhphTnsE8XbNXknYU"

REQUIRED_TRACKER_RELPATHS = [
    "vgghead/vgg_heads_l.trcd",
    "vgghead/lmks_2d.pt",
    "emica/EMICA-CVT_flame2020_notexture.pt",
    "emica/ins_scrfd_10g_bnkps.onnx",
    "matting/stylematte_synth.pt",
]

REQUIRED_FLAME_RELPATHS = [
    "FLAME_with_eye.pt",
    "FLAME_mask/FLAME_masks.pkl",
    "human_parametric_models/flame_assets/flame/head_template_mesh.obj",
    "water_mark/water_mark.png",
]


def _symlink_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        if dst.is_symlink() and dst.resolve() == src.resolve():
            return
        if dst.exists() and not dst.is_symlink():
            return
        dst.unlink()
    try:
        os.symlink(src.resolve(), dst)
    except OSError:
        if src.is_dir():
            shutil.copytree(src, dst, dirs_exist_ok=True)
        else:
            shutil.copy2(src, dst)


def _scan_roots_for_file(roots: Iterable[Path], filename: str, max_depth: int = 5) -> Optional[Path]:
    for root in roots:
        if not root.exists():
            continue
        for dirpath, dirnames, filenames in os.walk(root):
            rel_depth = len(Path(dirpath).relative_to(root).parts)
            if rel_depth >= max_depth:
                dirnames[:] = []
            if filename in filenames:
                return Path(dirpath) / filename
    return None


def _extract_tar_safely(tar_path: Path, dest_dir: Path) -> None:
    dest_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path, "r:*") as tf:
        for member in tf.getmembers():
            member_path = (dest_dir / member.name).resolve()
            if not str(member_path).startswith(str(dest_dir.resolve())):
                raise RuntimeError(f"Unsafe tar member path detected: {member.name}")
        try:
            tf.extractall(dest_dir, filter="data")
        except TypeError:
            tf.extractall(dest_dir)


def link_local_and_kaggle_assets(project_root: Path) -> tuple[Path, Path]:
    assets_dir = project_root / "assets"
    ckpts_dir = project_root / "ckpts"
    assets_dir.mkdir(parents=True, exist_ok=True)
    ckpts_dir.mkdir(parents=True, exist_ok=True)

    candidate_omg_assets = [
        project_root.parent / "OMG-Avatar" / "assets",
        project_root / "third_party" / "OMG-Avatar" / "assets",
    ]
    kaggle_input = Path("/kaggle/input")
    search_roots = list(candidate_omg_assets)
    if kaggle_input.exists():
        search_roots.insert(0, kaggle_input)

    # 1. Link all items from sibling/third_party OMG-Avatar/assets
    for src_assets in candidate_omg_assets:
        if src_assets.exists():
            for child in src_assets.iterdir():
                _symlink_or_copy(child, assets_dir / child.name)

    # 2. Link required FLAME files from /kaggle/input if still missing
    for rel in REQUIRED_FLAME_RELPATHS:
        target = assets_dir / rel
        if not target.exists():
            found = _scan_roots_for_file(search_roots, Path(rel).name)
            if found is not None:
                _symlink_or_copy(found, target)
                print(f"[Linked FLAME asset] {rel} <- {found}")

    # 3. Link tracker weights or extract cached track_resources.tar from /kaggle/input
    missing_tracker = [r for r in REQUIRED_TRACKER_RELPATHS if not (assets_dir / r).exists()]
    if missing_tracker:
        cached_tar = _scan_roots_for_file(search_roots, "track_resources.tar")
        if cached_tar is not None:
            print(f"[Extracting cached track_resources.tar] {cached_tar}")
            _extract_tar_safely(cached_tar, assets_dir)

    for rel in REQUIRED_TRACKER_RELPATHS:
        target = assets_dir / rel
        if not target.exists():
            found = _scan_roots_for_file(search_roots, Path(rel).name)
            if found is not None:
                _symlink_or_copy(found, target)
                print(f"[Linked tracker weight] {rel} <- {found}")

    # 4. Link omg_ckpt.pt if present in sibling OMG-Avatar/ckpts or /kaggle/input
    omg_ckpt_dst = ckpts_dir / "omg_ckpt.pt"
    if not omg_ckpt_dst.exists():
        ckpt_roots = [
            project_root.parent / "OMG-Avatar" / "ckpts",
            project_root / "third_party" / "OMG-Avatar" / "ckpts",
        ]
        if kaggle_input.exists():
            ckpt_roots.insert(0, kaggle_input)
        found_ckpt = _scan_roots_for_file(ckpt_roots, "omg_ckpt.pt")
        if found_ckpt is not None:
            _symlink_or_copy(found_ckpt, omg_ckpt_dst)
            print(f"[Linked OMG-Avatar ckpt] omg_ckpt.pt <- {found_ckpt}")

    return assets_dir, ckpts_dir


def download_tracker_resources(assets_dir: Path) -> None:
    missing = [r for r in REQUIRED_TRACKER_RELPATHS if not (assets_dir / r).exists()]
    if not missing:
        print("[OK] All GAGAvatar_track resources are present.")
        return

    tar_dst = assets_dir / "track_resources.tar"
    last_err: Optional[Exception] = None
    for url in TRACK_RESOURCES_URLS:
        try:
            print(f"Downloading tracker resources from {url} ...")
            urllib.request.urlretrieve(url, tar_dst)
            _extract_tar_safely(tar_dst, assets_dir)
            tar_dst.unlink(missing_ok=True)
            # Some archives extract into assets/track_resources/...
            nested = assets_dir / "track_resources"
            if nested.is_dir():
                for child in nested.iterdir():
                    dst = assets_dir / child.name
                    if dst.exists():
                        if dst.is_dir():
                            shutil.copytree(child, dst, dirs_exist_ok=True)
                    else:
                        shutil.move(str(child), str(dst))
                shutil.rmtree(nested, ignore_errors=True)
            print("[OK] Extracted tracker resources into", assets_dir)
            return
        except Exception as exc:
            last_err = exc
            print(f"[WARN] Download failed from {url}: {exc}")
    raise RuntimeError(f"Failed to download track_resources.tar: {last_err}")


def download_omg_checkpoint(project_root: Path, assets_dir: Path, ckpts_dir: Path) -> None:
    omg_ckpt = ckpts_dir / "omg_ckpt.pt"
    if omg_ckpt.exists():
        print(f"[OK] OMG-Avatar checkpoint present: {omg_ckpt}")
        return

    import subprocess

    dl_dir = project_root / "cache" / "gdrive_omg"
    dl_dir.mkdir(parents=True, exist_ok=True)
    archive_out = dl_dir / "resources.tar.gz"
    direct_url = (
        f"https://drive.usercontent.google.com/download?id={OMG_GDRIVE_FILE_ID}&export=download&confirm=t"
    )
    print(f"Downloading OMG-Avatar resources.tar.gz ({OMG_GDRIVE_FILE_ID})...")
    downloaded_path: Optional[Path] = None

    if shutil.which("curl") is not None:
        res = subprocess.run(
            ["curl", "-fL", "--retry", "3", "-o", str(archive_out), direct_url],
            check=False,
        )
        if res.returncode == 0 and archive_out.exists() and archive_out.stat().st_size > 100_000_000:
            downloaded_path = archive_out

    if downloaded_path is None:
        import gdown

        url = f"https://drive.google.com/uc?id={OMG_GDRIVE_FILE_ID}"
        downloaded_path_str = gdown.download(url, str(archive_out), quiet=False, fuzzy=True)
        if not downloaded_path_str:
            raise RuntimeError(
                "Could not download OMG-Avatar checkpoint automatically. "
                "Upload omg_ckpt.pt as a Kaggle Dataset under /kaggle/input/ and re-run."
            )
        downloaded_path = Path(downloaded_path_str)

    if downloaded_path.name.endswith(".pt") and "omg" in downloaded_path.name.lower():
        shutil.move(str(downloaded_path), str(omg_ckpt))
    elif tarfile.is_tarfile(downloaded_path):
        print("Extracting resources.tar.gz...")
        _extract_tar_safely(downloaded_path, dl_dir)
        downloaded_path.unlink(missing_ok=True)
    elif downloaded_path.suffix.lower() == ".zip":
        shutil.unpack_archive(str(downloaded_path), str(dl_dir))
        downloaded_path.unlink(missing_ok=True)

    found_ckpt = _scan_roots_for_file([dl_dir], "omg_ckpt.pt")
    if found_ckpt is not None and not omg_ckpt.exists():
        shutil.move(str(found_ckpt), str(omg_ckpt))

    for rel in REQUIRED_FLAME_RELPATHS:
        target = assets_dir / rel
        if not target.exists():
            found = _scan_roots_for_file([dl_dir], Path(rel).name)
            if found is not None:
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(found), str(target))

    shutil.rmtree(dl_dir, ignore_errors=True)


def prefetch_huggingface_models(cache_dir: Optional[Path] = None) -> None:
    from huggingface_hub import snapshot_download
    from transformers import (
        AutoImageProcessor,
        AutoModelForDepthEstimation,
        DPTImageProcessor,
        SegformerForSemanticSegmentation,
        SegformerImageProcessor,
    )

    hf_kwargs = {"cache_dir": str(cache_dir)} if cache_dir else {}
    print("Prefetching SegFormer 19-class Face/Head Parser (jonathandinu/face-parsing)...")
    SegformerImageProcessor.from_pretrained("jonathandinu/face-parsing", **hf_kwargs)
    SegformerForSemanticSegmentation.from_pretrained("jonathandinu/face-parsing", **hf_kwargs)

    print("Prefetching Depth-Anything-Small for 3D scene depth fusion...")
    try:
        AutoImageProcessor.from_pretrained("LiheYoung/depth-anything-small-hf", **hf_kwargs)
    except ValueError:
        DPTImageProcessor.from_pretrained("LiheYoung/depth-anything-small-hf", **hf_kwargs)
    AutoModelForDepthEstimation.from_pretrained("LiheYoung/depth-anything-small-hf", **hf_kwargs)

    for repo_id in [
        "runwayml/stable-diffusion-inpainting",
        "lllyasviel/control_v11f1p_sd15_depth",
        "latent-consistency/lcm-lora-sdv1-5",
    ]:
        print(f"Prefetching {repo_id}...")
        snapshot_download(
            repo_id=repo_id,
            ignore_patterns=["*.ckpt", "*.onnx", "*non_ema*", "*.msgpack", "*.h5"],
            **hf_kwargs,
        )

    print("Prefetching IP-Adapter Face weights (h94/IP-Adapter)...")
    snapshot_download(
        repo_id="h94/IP-Adapter",
        allow_patterns=[
            "models/ip-adapter-plus-face_sd15.bin",
            "models/ip-adapter_sd15.bin",
            "models/image_encoder/*",
        ],
        **hf_kwargs,
    )
    print("[OK] HuggingFace Diffusion, ControlNet, IP-Adapter, Parser, and Depth models cached.")


def report_status(assets_dir: Path, ckpts_dir: Path) -> bool:
    print("\n================ Asset & Checkpoint Status ================")
    all_ok = True
    for rel in REQUIRED_FLAME_RELPATHS + REQUIRED_TRACKER_RELPATHS:
        exists = (assets_dir / rel).exists()
        all_ok = all_ok and exists
        status = "OK" if exists else "MISSING"
        print(f"  [{status:7s}] assets/{rel}")
    ckpt_ok = (ckpts_dir / "omg_ckpt.pt").exists()
    all_ok = all_ok and ckpt_ok
    print(f"  [{'OK' if ckpt_ok else 'MISSING':7s}] ckpts/omg_ckpt.pt")
    print("===========================================================\n")
    return all_ok


def main() -> None:
    parser = argparse.ArgumentParser(description="Setup weights & assets for OMG-HeadSwap")
    parser.add_argument("--project_root", type=str, default=str(Path(__file__).resolve().parents[1]))
    parser.add_argument("--offline", action="store_true", help="Only link local /kaggle/input assets without downloading")
    parser.add_argument("--skip_omg_gdrive", action="store_true", help="Skip Google Drive download of omg_ckpt.pt")
    parser.add_argument("--prefetch_diffusion", action="store_true", help="Also prefetch HuggingFace Diffusion/Parser weights")
    args = parser.parse_args()

    project_root = Path(args.project_root).resolve()
    assets_dir, ckpts_dir = link_local_and_kaggle_assets(project_root)

    if not args.offline:
        download_tracker_resources(assets_dir)
        if not args.skip_omg_gdrive:
            download_omg_checkpoint(project_root, assets_dir, ckpts_dir)
        if args.prefetch_diffusion:
            prefetch_huggingface_models()

    ok = report_status(assets_dir, ckpts_dir)
    if not ok and args.offline:
        print("[WARN] Some weights are still missing in offline mode. Mount them in /kaggle/input or run without --offline.")


if __name__ == "__main__":
    main()
