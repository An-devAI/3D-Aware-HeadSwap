"""Memory-efficient streaming video I/O, audio muxing, and ablation visualization."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Iterator, Optional, Tuple

import numpy as np

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None


class StreamingVideoReader:
    """Frame-by-frame RGB uint8 video reader avoiding full-video tensor allocation."""

    def __init__(self, video_path: str | Path, max_frames: Optional[int] = None) -> None:
        self.video_path = Path(video_path).resolve()
        if not self.video_path.exists():
            raise FileNotFoundError(f"Video not found: {self.video_path}")
        if cv2 is None:
            raise RuntimeError("opencv-python (`cv2`) is required for StreamingVideoReader.")

        cap = cv2.VideoCapture(str(self.video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video: {self.video_path}")
        self.fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
        self.width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        raw_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        cap.release()
        self.max_frames = max_frames
        self.total_frames = min(raw_count, max_frames) if (max_frames and raw_count > 0) else (max_frames or raw_count)

    def __len__(self) -> int:
        return self.total_frames

    def __iter__(self) -> Iterator[Tuple[int, np.ndarray]]:
        cap = cv2.VideoCapture(str(self.video_path))
        idx = 0
        try:
            while True:
                if self.max_frames is not None and idx >= self.max_frames:
                    break
                ok, bgr = cap.read()
                if not ok:
                    break
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                yield idx, rgb
                idx += 1
        finally:
            cap.release()


class StreamingVideoWriter:
    """Streaming H.264 / MP4 RGB frame writer using ffmpeg pipe or OpenCV fallback."""

    def __init__(
        self,
        output_path: str | Path,
        width: int,
        height: int,
        fps: float = 25.0,
        crf: int = 18,
    ) -> None:
        self.output_path = Path(output_path).resolve()
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        # Ensure even dimensions for YUV420p H.264 compatibility
        self.width = width - (width % 2)
        self.height = height - (height % 2)
        self.fps = float(fps)
        self.crf = int(crf)
        self._proc: Optional[subprocess.Popen] = None
        self._cv_writer = None

        ffmpeg_bin = shutil.which("ffmpeg")
        if ffmpeg_bin is not None:
            cmd = [
                ffmpeg_bin,
                "-y",
                "-f",
                "rawvideo",
                "-vcodec",
                "rawvideo",
                "-s",
                f"{self.width}x{self.height}",
                "-pix_fmt",
                "rgb24",
                "-r",
                f"{self.fps:.4f}",
                "-i",
                "-",
                "-an",
                "-vcodec",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-crf",
                str(self.crf),
                "-preset",
                "fast",
                str(self.output_path),
            ]
            self._proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
        elif cv2 is not None:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            self._cv_writer = cv2.VideoWriter(str(self.output_path), fourcc, self.fps, (self.width, self.height))
        else:
            raise RuntimeError("Neither ffmpeg nor OpenCV VideoWriter is available.")

    def write(self, rgb_frame: np.ndarray) -> None:
        frame = rgb_frame
        if frame.dtype != np.uint8:
            frame = np.clip(np.round(frame * 255.0), 0, 255).astype(np.uint8)
        frame = frame[: self.height, : self.width]
        if self._proc is not None and self._proc.stdin is not None:
            self._proc.stdin.write(np.ascontiguousarray(frame).tobytes())
        elif self._cv_writer is not None:
            self._cv_writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))

    def close(self) -> None:
        if self._proc is not None:
            if self._proc.stdin is not None:
                self._proc.stdin.close()
            self._proc.wait()
            self._proc = None
        if self._cv_writer is not None:
            self._cv_writer.release()
            self._cv_writer = None

    def __enter__(self) -> "StreamingVideoWriter":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


def mux_audio_from_source(
    silent_video_path: str | Path,
    audio_source_video_path: str | Path,
    final_output_path: Optional[str | Path] = None,
) -> Path:
    """Copy audio stream from `audio_source_video_path` into `silent_video_path`."""
    silent_path = Path(silent_video_path).resolve()
    audio_src = Path(audio_source_video_path).resolve()
    out_path = Path(final_output_path).resolve() if final_output_path else silent_path

    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is None or not audio_src.exists() or not audio_src.is_file():
        if out_path != silent_path:
            shutil.copy2(silent_path, out_path)
        return out_path

    tmp_mux = silent_path.with_name(f"{silent_path.stem}__mux_tmp.mp4")
    cmd = [
        ffmpeg_bin,
        "-y",
        "-i",
        str(silent_path),
        "-i",
        str(audio_src),
        "-map",
        "0:v:0",
        "-map",
        "1:a:0?",
        "-c:v",
        "copy",
        "-c:a",
        "aac",
        "-shortest",
        str(tmp_mux),
    ]
    res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
    if res.returncode == 0 and tmp_mux.exists() and tmp_mux.stat().st_size > 0:
        shutil.move(str(tmp_mux), str(out_path))
    else:
        tmp_mux.unlink(missing_ok=True)
        if out_path != silent_path:
            shutil.copy2(silent_path, out_path)
    return out_path


def make_ablation_quad_frame(
    source_rgb: np.ndarray,
    target_rgb: np.ndarray,
    coarse_3dgs_rgb: np.ndarray,
    final_swapped_rgb: np.ndarray,
    panel_height: int = 512,
) -> np.ndarray:
    """Create a labeled 4-column horizontal ablation strip `[Source | Target | 3DGS Coarse | Ours]`."""
    def _to_u8(img: np.ndarray) -> np.ndarray:
        if img.dtype == np.uint8:
            return img
        return np.clip(np.round(img * 255.0), 0, 255).astype(np.uint8)

    def _fit_height(img: np.ndarray, h: int) -> np.ndarray:
        u8 = _to_u8(img)
        ih, iw = u8.shape[:2]
        new_w = max(int(round(iw * (h / float(ih)))), 2)
        new_w -= new_w % 2
        if cv2 is not None:
            return cv2.resize(u8, (new_w, h), interpolation=cv2.INTER_AREA if ih > h else cv2.INTER_LINEAR)
        # Nearest fallback
        yi = np.linspace(0, ih - 1, h).astype(np.int32)
        xi = np.linspace(0, iw - 1, new_w).astype(np.int32)
        return u8[np.ix_(yi, xi)]

    panels = [
        ("1. Source ID", _fit_height(source_rgb, panel_height)),
        ("2. Target Video", _fit_height(target_rgb, panel_height)),
        ("3. 3DGS Head-Only", _fit_height(coarse_3dgs_rgb, panel_height)),
        ("4. Ours (3DGS+Diff)", _fit_height(final_swapped_rgb, panel_height)),
    ]

    titled = []
    for label, panel in panels:
        canvas = panel.copy()
        if cv2 is not None:
            cv2.rectangle(canvas, (0, 0), (min(235, canvas.shape[1]), 34), (16, 16, 16), -1)
            cv2.putText(
                canvas,
                label,
                (10, 24),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.62,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
        titled.append(canvas)

    return np.concatenate(titled, axis=1)
