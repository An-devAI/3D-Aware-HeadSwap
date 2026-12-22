"""Configuration, device resolution, and OMG-Avatar path discovery utilities."""

from __future__ import annotations

import contextlib
import copy
import os
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, Optional, Tuple

import yaml


class AttrDict(dict):
    """Recursive dictionary supporting both `d['k']` and `d.k` access."""

    def __init__(self, mapping: Optional[Dict[str, Any]] = None, **kwargs: Any) -> None:
        super().__init__()
        data = dict(mapping or {})
        data.update(kwargs)
        for key, value in data.items():
            self[key] = self._wrap(value)

    @classmethod
    def _wrap(cls, value: Any) -> Any:
        if isinstance(value, dict) and not isinstance(value, AttrDict):
            return cls(value)
        if isinstance(value, list):
            return [cls._wrap(v) for v in value]
        return value

    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(f"'AttrDict' object has no attribute '{name}'") from exc

    def __setattr__(self, name: str, value: Any) -> None:
        self[name] = self._wrap(value)

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for k, v in self.items():
            if isinstance(v, AttrDict):
                out[k] = v.to_dict()
            elif isinstance(v, list):
                out[k] = [x.to_dict() if isinstance(x, AttrDict) else x for x in v]
            else:
                out[k] = v
        return out


def _parse_scalar(raw: str) -> Any:
    lowered = raw.lower()
    if lowered in ("null", "none"):
        return None
    if lowered == "true":
        return True
    if lowered == "false":
        return False
    try:
        return int(raw)
    except ValueError:
        pass
    try:
        return float(raw)
    except ValueError:
        pass
    return raw


def apply_overrides(cfg: AttrDict, overrides: Optional[Iterable[str]]) -> AttrDict:
    """Apply dot-notation overrides like `diffusion.num_inference_steps=20`."""
    if not overrides:
        return cfg
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"Override must be in key.subkey=value format, got: {item}")
        key_path, raw_val = item.split("=", 1)
        keys = key_path.strip().split(".")
        cursor: Dict[str, Any] = cfg
        for k in keys[:-1]:
            if k not in cursor or not isinstance(cursor[k], dict):
                cursor[k] = AttrDict()
            cursor = cursor[k]
        cursor[keys[-1]] = _parse_scalar(raw_val.strip())
    return cfg


def load_config(config_path: str | Path, overrides: Optional[Iterable[str]] = None) -> AttrDict:
    path = Path(config_path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    cfg = AttrDict(copy.deepcopy(raw))
    return apply_overrides(cfg, overrides)


def resolve_devices(cfg: AttrDict) -> Tuple[str, str]:
    """Resolve `(gpu_3dgs, gpu_diffusion)` safely for Dual-T4, Single-GPU, or CPU."""
    try:
        import torch

        if not torch.cuda.is_available():
            return "cpu", "cpu"
        n_gpus = torch.cuda.device_count()
    except ImportError:
        return "cpu", "cpu"

    req_3d = str(cfg.devices.get("gpu_3dgs", "cuda:0"))
    req_diff = str(cfg.devices.get("gpu_diffusion", "cuda:1"))
    if n_gpus >= 2:
        return req_3d, req_diff
    # Graceful fallback when user runs on 1 GPU instead of Dual T4
    return "cuda:0", "cuda:0"


def resolve_omg_environment(cfg: AttrDict, project_root: Optional[Path] = None) -> Tuple[Path, Path, Path]:
    """Locate OMG-Avatar root, assets dir, and checkpoint path, wiring `sys.path`.

    Returns:
        `(omg_root, assets_dir, omg_ckpt_path)`
    """
    root = (project_root or Path(__file__).resolve().parents[2]).resolve()

    candidates = [
        (root / str(cfg.paths.get("omg_avatar_root", "../OMG-Avatar"))).resolve(),
        (root.parent / "OMG-Avatar").resolve(),
        (root / "third_party" / "OMG-Avatar").resolve(),
        Path("/kaggle/working/OMG-Avatar"),
        Path("/kaggle/input/omg-avatar/OMG-Avatar"),
    ]
    omg_root: Optional[Path] = None
    for cand in candidates:
        if (cand / "core" / "models" / "omg_model.py").exists():
            omg_root = cand
            break
    if omg_root is None:
        raise FileNotFoundError(
            "Could not locate OMG-Avatar repository. Ensure `../OMG-Avatar` or "
            "`./third_party/OMG-Avatar` exists (run `bash scripts/kaggle_setup.sh`)."
        )

    for path_entry in [str(omg_root), str(omg_root / "core" / "libs" / "GAGAvatar_track")]:
        if path_entry not in sys.path:
            sys.path.insert(0, path_entry)

    # Resolve assets directory: prefer local `./assets` if populated, else sibling `OMG-Avatar/assets`
    cfg_assets = (root / str(cfg.paths.get("assets_dir", "./assets"))).resolve()
    omg_assets = (omg_root / "assets").resolve()
    if (cfg_assets / "FLAME_with_eye.pt").exists():
        assets_dir = cfg_assets
    elif (omg_assets / "FLAME_with_eye.pt").exists():
        assets_dir = omg_assets
    else:
        assets_dir = cfg_assets

    ckpt_candidates = [
        (root / str(cfg.paths.get("omg_ckpt_path", "./ckpts/omg_ckpt.pt"))).resolve(),
        (omg_root / "ckpts" / "omg_ckpt.pt").resolve(),
    ]
    kaggle_input = Path("/kaggle/input")
    if kaggle_input.exists():
        for dirpath, _, filenames in os.walk(kaggle_input):
            if "omg_ckpt.pt" in filenames:
                ckpt_candidates.append(Path(dirpath) / "omg_ckpt.pt")
                break

    omg_ckpt = ckpt_candidates[0]
    for cand in ckpt_candidates:
        if cand.exists():
            omg_ckpt = cand
            break

    return omg_root, assets_dir, omg_ckpt


@contextlib.contextmanager
def working_directory_with_assets(assets_dir: Path, work_parent: Optional[Path] = None) -> Iterator[Path]:
    """Context manager ensuring `./assets` resolves to `assets_dir`.

    Several upstream OMG-Avatar & GAGAvatar_track modules load `./assets/...`
    via relative CWD paths. Temporarily switching CWD to a directory whose
    `./assets` points to `assets_dir` avoids mutating upstream OMG-Avatar files.
    """
    assets_dir = assets_dir.resolve()
    if assets_dir.name == "assets" and assets_dir.parent.exists():
        target_cwd = assets_dir.parent
    else:
        target_cwd = (work_parent or assets_dir.parent) / ".omg_runtime_cwd"
        target_cwd.mkdir(parents=True, exist_ok=True)
        link = target_cwd / "assets"
        if not link.exists():
            os.symlink(assets_dir, link)

    prev_cwd = Path.cwd()
    os.chdir(target_cwd)
    try:
        yield target_cwd
    finally:
        os.chdir(prev_cwd)
