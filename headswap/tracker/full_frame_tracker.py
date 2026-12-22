"""Full-frame 3D FLAME & Camera tracker extending OMG-Avatar / GAGAvatar_track.

Key upgrades over upstream `OMG-Avatar/core/libs/GAGAvatar_track`:
1. Preserves full uncropped video resolution AND exact per-frame forward/inverse
   2D affine crop transforms (`A_t`, `A_t^-1`) with zero-phase bidirectional EMA
   bounding box smoothing.
2. Stores unmatted `raw_crop_512` alongside matted `matted_crop_512` so target
   collar/clothes, neck skin tone, and scene background remain intact for
   head swapping and illumination harmonization.
3. Extracts 512D ArcFace identity embeddings directly from MICA's ArcFace encoder
   with zero extra model overhead.
4. Supports disk caching (`track_cache.pkl`) so repeated experiments or ablation
   runs on the same target video skip tracking and start immediately.
"""

from __future__ import annotations

import hashlib
import os
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torchvision

from headswap.utils.affine import (
    bidirectional_ema_bboxes,
    compute_square_crop_affine,
    warp_crop_from_full,
)
from headswap.utils.config import working_directory_with_assets
from headswap.utils.io_video import StreamingVideoReader


@dataclass
class SourceIdentityPacket:
    """Tracked 3D FLAME identity, appearance crops, and ArcFace vector of source image."""

    name: str
    full_rgb_u8: np.ndarray            # [H_s, W_s, 3] uint8
    raw_crop_512: torch.Tensor         # [3, 512, 512] float32 in [0, 1] (with natural hair/skin)
    matted_image_512: torch.Tensor     # [3, 512, 512] float32 in [0, 1] (foreground matted on black)
    f_image_518: torch.Tensor          # [3, 518, 518] float32 in [0, 1] (DINOv2 input)
    f_shape: torch.Tensor              # [300]
    f_exp: torch.Tensor                # [100]
    f_pose: torch.Tensor               # [6]
    f_eye: torch.Tensor                # [6]
    f_transform: torch.Tensor          # [3, 4]
    f_planes: Dict[str, torch.Tensor]  # plane_points [87616, 3], plane_dirs [3]
    arcface_emb: torch.Tensor          # [512] L2-normalized identity vector


@dataclass
class TargetFramePacket:
    """Per-frame full-resolution target data, affine transforms, and smoothed FLAME drivers."""

    frame_idx: int
    frame_key: str
    full_rgb_u8: np.ndarray            # [H, W, 3] uint8 original frame
    raw_crop_512: torch.Tensor         # [3, 512, 512] float32 in [0, 1] (unmatted!)
    affine_2x3: np.ndarray             # [2, 3] float32 full -> 512 crop
    inv_affine_2x3: np.ndarray         # [2, 3] float32 512 crop -> full
    t_shape: torch.Tensor              # [300]
    t_exp: torch.Tensor                # [100]
    t_pose: torch.Tensor               # [6]
    t_eye: torch.Tensor                # [6]
    t_transform: torch.Tensor          # [3, 4]
    t_bbox: torch.Tensor               # [4] normalized head bbox inside 512 crop


class FullFrameVideoTracker:
    """Wraps `GAGAvatar_track` `CoreEngine` on `cuda:0` with full-frame inverse mapping."""

    def __init__(
        self,
        assets_dir: Path,
        device: str = "cuda:0",
        focal_length: float = 12.0,
        crop_scale: float = 1.65,
        crop_size: int = 512,
        bbox_ema_alpha: float = 0.08,
        point_plane_size: int = 296,
    ) -> None:
        self.assets_dir = Path(assets_dir).resolve()
        self.device = device
        self.focal_length = float(focal_length)
        self.crop_scale = float(crop_scale)
        self.crop_size = int(crop_size)
        self.bbox_ema_alpha = float(bbox_ema_alpha)
        self.point_plane_size = int(point_plane_size)
        self._engine = None

    def _ensure_engine(self):
        if self._engine is None:
            self._install_onnx2torch_ort_fallback()
            with working_directory_with_assets(self.assets_dir):
                from core.libs.GAGAvatar_track.engines import CoreEngine

                self._install_stylematte_transformers5_compat()
                self._engine = CoreEngine(focal_length=self.focal_length, device=self.device)
        return self._engine

    @staticmethod
    def _install_stylematte_transformers5_compat() -> None:
        """Remap Transformers 4.x `StyleMatte` Swin keys to Transformers 5.x naming."""
        from core.libs.GAGAvatar_track.engines.human_matting import matting_engine as me_mod

        if getattr(me_mod.StyleMatteEngine, "_transformers5_patched", False):
            return

        _SWIN_SUB_REPLACERS = (
            (".attention.self.query.", ".attention.q_proj."),
            (".attention.self.key.", ".attention.k_proj."),
            (".attention.self.value.", ".attention.v_proj."),
            (".attention.output.dense.", ".attention.o_proj."),
            (".attention.output.dense.", ".attention.out_proj."),
            (".attention.self.relative_position_bias_table", ".attention.relative_position_bias_table"),
            (".attention.self.relative_position_index", ".attention.relative_position_index"),
        )

        def _compat_init_models(self_me) -> None:
            ckpt_path = os.path.join("./assets/matting", "stylematte_synth.pt")
            raw_sd = torch.load(ckpt_path, map_location="cpu", weights_only=True)
            model = me_mod.StyleMatte()
            target_keys = set(model.state_dict().keys())

            remapped = {}
            for k, v in raw_sd.items():
                candidates = [k]
                if k.startswith("pixel_decoder.encoder."):
                    swin_k = k.replace("pixel_decoder.encoder.", "pixel_decoder.encoder.swin.", 1)
                    candidates.append(swin_k)
                    for old_sub, new_sub in _SWIN_SUB_REPLACERS:
                        if old_sub in swin_k:
                            candidates.append(swin_k.replace(old_sub, new_sub))
                        if old_sub in k:
                            candidates.append(k.replace(old_sub, new_sub))

                matched_k = next((c for c in candidates if c in target_keys), None)
                remapped[matched_k if matched_k is not None else k] = v

            missing, unexpected = model.load_state_dict(remapped, strict=False)
            real_missing = [
                mk for mk in missing
                if not mk.endswith("relative_position_index") and ".layernorm." not in mk
            ]
            print(
                f"[StyleMatte] Loaded {len(target_keys) - len(missing)}/{len(target_keys)} keys "
                f"(real_missing={len(real_missing)}, unexpected={len(unexpected)})"
            )
            self_me.model = model.to(self_me._device).eval()

        me_mod.StyleMatteEngine._init_models = _compat_init_models
        me_mod.StyleMatteEngine._transformers5_patched = True

    @staticmethod
    def _install_onnx2torch_ort_fallback() -> None:
        """Ensure `onnx2torch.convert` falls back cleanly to `onnxruntime` on PyTorch 2.10+/2.11+."""
        import sys
        import types

        class _ORTTorchWrapper(torch.nn.Module):
            def __init__(self, onnx_path: str) -> None:
                super().__init__()
                import onnxruntime as ort

                providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
                available = set(ort.get_available_providers())
                chosen = [p for p in providers if p in available] or ["CPUExecutionProvider"]
                self._sess = ort.InferenceSession(str(onnx_path), providers=chosen)
                self._inp_name = self._sess.get_inputs()[0].name

            def forward(self, x: torch.Tensor):
                arr = np.ascontiguousarray(x.detach().cpu().numpy())
                outs = self._sess.run(None, {self._inp_name: arr})
                return [torch.from_numpy(o).to(x.device) for o in outs]

        try:
            import onnx2torch

            orig_convert = onnx2torch.convert

            def _safe_convert(model_path, *args, **kwargs):
                try:
                    return orig_convert(model_path, *args, **kwargs)
                except Exception as exc:
                    print(f"[INFO] onnx2torch.convert fallback to ONNXRuntime ({exc})")
                    return _ORTTorchWrapper(str(model_path))

            onnx2torch.convert = _safe_convert
        except Exception:
            shim = types.ModuleType("onnx2torch")
            shim.convert = lambda model_path, *a, **kw: _ORTTorchWrapper(str(model_path))
            sys.modules["onnx2torch"] = shim

    @torch.no_grad()
    def extract_arcface_embedding(self, rgb_u8_or_chw: np.ndarray | torch.Tensor) -> torch.Tensor:
        """Compute L2-normalized 512D ArcFace vector via MICA's ArcFace backbone."""
        engine = self._ensure_engine()
        if isinstance(rgb_u8_or_chw, np.ndarray):
            img_t = torch.from_numpy(rgb_u8_or_chw).permute(2, 0, 1).float()
        else:
            img_t = rgb_u8_or_chw.detach().float()
            if img_t.max() <= 1.5:
                img_t = img_t * 255.0

        with working_directory_with_assets(self.assets_dir):
            emica_inp = engine.emica_data_engine(img_t.to(self.device), "arcface_query")
            if emica_inp is None:
                return torch.zeros(512, dtype=torch.float32)
            if not hasattr(engine.emica_encoder, "mica_encoder"):
                engine.emica_encoder._init_models()
            mica_img = emica_inp["mica_image"].unsqueeze(0).float().to(self.device)
            _, identity_code = engine.emica_encoder.mica_encoder.encode(mica_img)
            return torch.nn.functional.normalize(identity_code[0], dim=-1).cpu()

    def track_source_image(self, image_path: str | Path) -> SourceIdentityPacket:
        """Track a single source portrait image and package all 3DGS + IP-Adapter inputs."""
        engine = self._ensure_engine()
        path = Path(image_path).resolve()
        if not path.exists():
            raise FileNotFoundError(f"Source image not found: {path}")

        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise RuntimeError(f"Failed to read source image: {path}")
        full_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        img_chw_255 = torch.from_numpy(full_rgb).permute(2, 0, 1).float()

        with working_directory_with_assets(self.assets_dir):
            from core.data.loader_track import build_points_planes

            _, bbox, _ = engine.vgghead_encoder(img_chw_255, path.name, only_vgghead=True)
            if bbox is None:
                raise RuntimeError(f"No face/head detected in source image: {path}")

            affine_2x3, _, _ = compute_square_crop_affine(
                bbox.detach().cpu().numpy(),
                crop_scale=self.crop_scale,
                crop_size=self.crop_size,
            )
            raw_crop_u8 = warp_crop_from_full(full_rgb, affine_2x3, crop_size=self.crop_size)
            raw_crop_t = torch.from_numpy(raw_crop_u8).permute(2, 0, 1).float() / 255.0

            matted_t = engine.matting_engine.forward(
                raw_crop_t.to(self.device), return_type="matting", background_rgb=0.0
            ).clamp(0.0, 1.0).cpu()

            images_dict = {path.name: matted_t * 255.0}
            base_res = engine.track_base(images_dict, None)
            if not base_res or path.name not in base_res:
                raise RuntimeError(f"EMICA/VGGHead base tracking failed on source image: {path}")
            with torch.enable_grad():
                optim_res = engine.track_optim(base_res, None, None, share_id=False)
            rec = optim_res[path.name]

            f_transform = torch.tensor(rec["transform_matrix"], dtype=torch.float32)
            f_planes = build_points_planes(self.point_plane_size, f_transform)
            f_image_518 = torchvision.transforms.functional.resize(
                matted_t, (518, 518), antialias=True
            )
            arcface_emb = self.extract_arcface_embedding(raw_crop_u8)

        return SourceIdentityPacket(
            name=path.stem,
            full_rgb_u8=full_rgb,
            raw_crop_512=raw_crop_t,
            matted_image_512=matted_t,
            f_image_518=f_image_518,
            f_shape=torch.tensor(rec["shapecode"], dtype=torch.float32),
            f_exp=torch.tensor(rec["expcode"], dtype=torch.float32),
            f_pose=torch.tensor(rec["posecode"], dtype=torch.float32),
            f_eye=torch.tensor(rec["eyecode"], dtype=torch.float32),
            f_transform=f_transform,
            f_planes=f_planes,
            arcface_emb=arcface_emb,
        )

    @staticmethod
    def _smooth_flame_sequence(optim_records: Dict[str, dict], ordered_keys: List[str]) -> Dict[str, dict]:
        """Temporal smoothing of camera pose, eye gaze, and jaw/expression parameters."""
        from pytorch3d.transforms import matrix_to_rotation_6d, rotation_6d_to_matrix

        def _ema_1d(seq: np.ndarray, alpha: float) -> np.ndarray:
            if len(seq) <= 1:
                return seq
            out = np.empty_like(seq)
            out[0] = seq[0]
            for i in range(1, len(seq)):
                out[i] = alpha * seq[i] + (1.0 - alpha) * out[i - 1]
            return out

        rots, trans, eyes, exps, poses = [], [], [], [], []
        for k in ordered_keys:
            tm = optim_records[k]["transform_matrix"]
            rots.append(matrix_to_rotation_6d(torch.tensor(tm[:3, :3])).numpy())
            trans.append(tm[:3, 3])
            eyes.append(optim_records[k]["eyecode"])
            exps.append(optim_records[k]["expcode"])
            poses.append(optim_records[k]["posecode"])

        rots_s = _ema_1d(np.stack(rots), alpha=0.62)
        trans_s = _ema_1d(np.stack(trans), alpha=0.62)
        eyes_s = _ema_1d(np.stack(eyes), alpha=0.72)
        exps_s = _ema_1d(np.stack(exps), alpha=0.82)
        poses_s = _ema_1d(np.stack(poses), alpha=0.82)

        smoothed: Dict[str, dict] = {}
        for i, k in enumerate(ordered_keys):
            rec = dict(optim_records[k])
            rot_m = rotation_6d_to_matrix(torch.tensor(rots_s[i])).numpy()
            rec["transform_matrix"] = np.concatenate([rot_m, trans_s[i][:, None]], axis=-1).astype(np.float32)
            rec["eyecode"] = eyes_s[i].astype(np.float32)
            rec["expcode"] = exps_s[i].astype(np.float32)
            rec["posecode"] = poses_s[i].astype(np.float32)
            smoothed[k] = rec
        return smoothed

    def _compute_or_load_video_metadata(
        self,
        video_path: Path,
        cache_dir: Optional[Path] = None,
        max_frames: Optional[int] = None,
        force_retrack: bool = False,
    ) -> Tuple[dict, float, Tuple[int, int]]:
        """Run or load cached FLAME + affine crop metadata for `video_path`."""
        stat = video_path.stat()
        sig = hashlib.md5(
            f"{video_path.name}:{stat.st_size}:{max_frames}:{self.crop_scale}".encode("utf-8")
        ).hexdigest()[:10]
        cache_file: Optional[Path] = None
        if cache_dir is not None:
            cache_dir = Path(cache_dir).resolve()
            cache_dir.mkdir(parents=True, exist_ok=True)
            cache_file = cache_dir / f"track_{video_path.stem}_{sig}.pkl"
            if cache_file.exists() and not force_retrack:
                with cache_file.open("rb") as fh:
                    payload = pickle.load(fh)
                return payload["frames_meta"], payload["fps"], payload["hw"]

        engine = self._ensure_engine()
        reader = StreamingVideoReader(video_path, max_frames=max_frames)
        fps = reader.fps
        hw = (reader.height, reader.width)

        # Pass 1: Detect per-frame head bounding boxes (streaming, low RAM)
        raw_bboxes: List[Optional[np.ndarray]] = []
        with working_directory_with_assets(self.assets_dir):
            for fidx, rgb_u8 in reader:
                frame_t = torch.from_numpy(rgb_u8).permute(2, 0, 1).float()
                _, bbox, _ = engine.vgghead_encoder(frame_t, f"det_{fidx}", only_vgghead=True)
                raw_bboxes.append(bbox.detach().cpu().numpy() if bbox is not None else None)

        valid_indices = [i for i, b in enumerate(raw_bboxes) if b is not None]
        if not valid_indices:
            raise RuntimeError(f"No face/head detected in target video: {video_path}")

        # Linearly interpolate occasional missed detections so frame count & audio sync stay 1:1
        n_total = len(raw_bboxes)
        interp_bboxes = np.zeros((n_total, 4), dtype=np.float32)
        valid_arr = np.stack([raw_bboxes[i] for i in valid_indices], axis=0)
        for coord_i in range(4):
            interp_bboxes[:, coord_i] = np.interp(
                np.arange(n_total, dtype=np.float32),
                np.array(valid_indices, dtype=np.float32),
                valid_arr[:, coord_i],
            )

        smoothed_bboxes = bidirectional_ema_bboxes(interp_bboxes, alpha=self.bbox_ema_alpha)

        # Pass 2: Extract matted crops and run EMICA + VGGHead + Landmark Optimization
        affines: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        matted_dict: Dict[str, torch.Tensor] = {}
        ordered_keys: List[str] = []

        with working_directory_with_assets(self.assets_dir):
            for fidx, rgb_u8 in StreamingVideoReader(video_path, max_frames=max_frames):
                key = f"{video_path.stem}_{fidx:05d}"
                ordered_keys.append(key)
                aff, inv_aff, _ = compute_square_crop_affine(
                    smoothed_bboxes[fidx],
                    crop_scale=self.crop_scale,
                    crop_size=self.crop_size,
                )
                affines[key] = (aff, inv_aff)
                crop_u8 = warp_crop_from_full(rgb_u8, aff, crop_size=self.crop_size)
                crop_t = torch.from_numpy(crop_u8).permute(2, 0, 1).float() / 255.0
                matted = engine.matting_engine.forward(
                    crop_t.to(self.device), return_type="matting", background_rgb=0.0
                ).clamp(0.0, 1.0)
                matted_dict[key] = (matted * 255.0).cpu()

            base_results = engine.track_base(matted_dict, None)
            del matted_dict
            torch.cuda.empty_cache()

            if not base_results:
                raise RuntimeError(f"FLAME base tracking failed across all frames of {video_path}")

            with torch.enable_grad():
                optim_results = engine.track_optim(base_results, None, None, share_id=True)

        # Fill any rare frame skipped by EMICA/FAN using nearest tracked neighbor
        tracked_keys = [k for k in ordered_keys if k in optim_results]
        if not tracked_keys:
            raise RuntimeError(f"FLAME optimization yielded zero valid frames for {video_path}")

        tracked_idx_map = [ordered_keys.index(k) for k in tracked_keys]
        filled_optim: Dict[str, dict] = {}
        for idx, k in enumerate(ordered_keys):
            if k in optim_results:
                filled_optim[k] = optim_results[k]
            else:
                nearest_pos = int(np.argmin(np.abs(np.array(tracked_idx_map) - idx)))
                filled_optim[k] = dict(optim_results[tracked_keys[nearest_pos]])

        smoothed_optim = self._smooth_flame_sequence(filled_optim, ordered_keys)

        frames_meta: Dict[int, dict] = {}
        for fidx, k in enumerate(ordered_keys):
            aff, inv_aff = affines[k]
            rec = smoothed_optim[k]
            frames_meta[fidx] = {
                "frame_key": k,
                "affine_2x3": aff,
                "inv_affine_2x3": inv_aff,
                "shapecode": rec["shapecode"],
                "expcode": rec["expcode"],
                "posecode": rec["posecode"],
                "eyecode": rec["eyecode"],
                "transform_matrix": rec["transform_matrix"],
                "bbox": rec["bbox"],
            }

        if cache_file is not None:
            with cache_file.open("wb") as fh:
                pickle.dump({"frames_meta": frames_meta, "fps": fps, "hw": hw}, fh)

        return frames_meta, fps, hw

    def iter_target_video(
        self,
        video_path: str | Path,
        cache_dir: Optional[str | Path] = None,
        max_frames: Optional[int] = None,
        force_retrack: bool = False,
    ) -> Tuple[float, Tuple[int, int], int, Iterator[TargetFramePacket]]:
        """Track target video (or pre-tracked OMG-Avatar folder) and yield `TargetFramePacket`s."""
        path = Path(video_path).resolve()

        # Support pre-tracked OMG-Avatar directory (e.g., OMG-Avatar/data/videos/obama)
        if path.is_dir() and (path / "smoothed.pkl").exists():
            sibling_mp4 = path.with_suffix(".mp4")
            if sibling_mp4.exists():
                path = sibling_mp4
            else:
                return self._iter_pretracked_lmdb_folder(path, max_frames=max_frames)

        c_dir = Path(cache_dir) if cache_dir else None
        frames_meta, fps, hw = self._compute_or_load_video_metadata(
            path, cache_dir=c_dir, max_frames=max_frames, force_retrack=force_retrack
        )

        def _generator() -> Iterator[TargetFramePacket]:
            for fidx, rgb_u8 in StreamingVideoReader(path, max_frames=max_frames):
                if fidx not in frames_meta:
                    break
                meta = frames_meta[fidx]
                crop_u8 = warp_crop_from_full(rgb_u8, meta["affine_2x3"], crop_size=self.crop_size)
                crop_t = torch.from_numpy(crop_u8).permute(2, 0, 1).float() / 255.0
                yield TargetFramePacket(
                    frame_idx=fidx,
                    frame_key=meta["frame_key"],
                    full_rgb_u8=rgb_u8,
                    raw_crop_512=crop_t,
                    affine_2x3=meta["affine_2x3"],
                    inv_affine_2x3=meta["inv_affine_2x3"],
                    t_shape=torch.tensor(meta["shapecode"], dtype=torch.float32),
                    t_exp=torch.tensor(meta["expcode"], dtype=torch.float32),
                    t_pose=torch.tensor(meta["posecode"], dtype=torch.float32),
                    t_eye=torch.tensor(meta["eyecode"], dtype=torch.float32),
                    t_transform=torch.tensor(meta["transform_matrix"], dtype=torch.float32),
                    t_bbox=torch.tensor(meta["bbox"], dtype=torch.float32),
                )

        return fps, hw, len(frames_meta), _generator()

    def _iter_pretracked_lmdb_folder(
        self,
        folder_path: Path,
        max_frames: Optional[int] = None,
    ) -> Tuple[float, Tuple[int, int], int, Iterator[TargetFramePacket]]:
        """Fallback reader for pre-cropped OMG-Avatar LMDB directories without original MP4."""
        from core.libs.utils_lmdb import LMDBEngine

        with (folder_path / "smoothed.pkl").open("rb") as fh:
            records = pickle.load(fh)
        keys = sorted(records.keys(), key=lambda x: int(x.split("_")[-1]))
        if max_frames is not None:
            keys = keys[:max_frames]

        identity_aff = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)

        def _gen() -> Iterator[TargetFramePacket]:
            lmdb_eng = LMDBEngine(str(folder_path / "img_lmdb"), write=False)
            try:
                for fidx, k in enumerate(keys):
                    img_chw = lmdb_eng[k].float() / 255.0
                    rgb_u8 = (img_chw.permute(1, 2, 0).numpy() * 255.0).clip(0, 255).astype(np.uint8)
                    rec = records[k]
                    yield TargetFramePacket(
                        frame_idx=fidx,
                        frame_key=k,
                        full_rgb_u8=rgb_u8,
                        raw_crop_512=img_chw,
                        affine_2x3=identity_aff,
                        inv_affine_2x3=identity_aff,
                        t_shape=torch.tensor(rec["shapecode"], dtype=torch.float32),
                        t_exp=torch.tensor(rec["expcode"], dtype=torch.float32),
                        t_pose=torch.tensor(rec["posecode"], dtype=torch.float32),
                        t_eye=torch.tensor(rec["eyecode"], dtype=torch.float32),
                        t_transform=torch.tensor(rec["transform_matrix"], dtype=torch.float32),
                        t_bbox=torch.tensor(rec["bbox"], dtype=torch.float32),
                    )
            finally:
                lmdb_eng.close()

        return 25.0, (512, 512), len(keys), _gen()
