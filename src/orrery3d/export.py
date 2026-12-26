"""Frame sequences and file export (PNG, GIF, MP4) for orrery3d."""

from __future__ import annotations

import math
import shutil
import subprocess
import tempfile
import time as _time
from collections.abc import Callable, Iterator
from pathlib import Path

from PIL import Image

from orrery3d.presets import get_preset
from orrery3d.render import SceneOptions, render_frame

FORMATS = ("png", "gif", "mp4")


def ffmpeg_available() -> bool:
    return shutil.which("ffmpeg") is not None


def _require_ffmpeg() -> None:
    if not ffmpeg_available():
        raise RuntimeError("ffmpeg was not found on PATH; install ffmpeg for GIF/MP4 export")


def infer_format(output: str | Path, fmt: str | None = None) -> str:
    if fmt:
        if fmt not in FORMATS:
            raise ValueError(f"unknown format {fmt!r}; choose from {', '.join(FORMATS)}")
        return fmt
    ext = Path(output).suffix.lower()
    if ext == ".png":
        return "png"
    if ext == ".gif":
        return "gif"
    if ext in (".mp4", ".m4v", ".mov"):
        return "mp4"
    raise ValueError(f"cannot infer format from {output!r}; pass --format png|gif|mp4")


def check_size(width: int, height: int) -> None:
    if width < 16 or height < 16 or width > 7680 or height > 4320:
        raise ValueError("resolution must be between 16x16 and 7680x4320")


def frame_count(duration: float, fps: float) -> int:
    if not math.isfinite(duration * fps) or duration <= 0 or fps <= 0:
        raise ValueError("duration and fps must be finite and positive")
    return max(1, int(round(duration * fps)))


def iter_frames(
    preset: str = "inner-solar",
    *,
    width: int = 1280,
    height: int = 720,
    duration: float = 6.0,
    fps: float = 24.0,
    progress: Callable[[int, int], None] | None = None,
    **options,
) -> Iterator:
    """Yield uint8 RGB frames of an animation."""
    check_size(width, height)
    get_preset(preset)
    n = frame_count(duration, fps)
    opts = SceneOptions(preset=preset, width=width, height=height, **options)
    for i in range(n):
        yield render_frame(opts, t=i / fps, duration=duration, still=False)
        if progress is not None:
            progress(i + 1, n)


def render_still(
    preset: str = "inner-solar", *, width: int = 1280, height: int = 720,
    snapshot_time: float | None = None, duration: float = 6.0, **options,
):
    """Render a configured still, or a snapshot from the animation timeline."""
    check_size(width, height)
    get_preset(preset)
    opts = SceneOptions(preset=preset, width=width, height=height, **options)
    if snapshot_time is None:
        return render_frame(opts)
    return render_frame(opts, t=snapshot_time, duration=duration, still=False)


def encode_mp4(seq_dir: Path, out: Path, fps: float) -> None:
    _require_ffmpeg()
    cmd = [
        "ffmpeg", "-v", "error", "-y", "-framerate", f"{fps}", "-i", str(seq_dir / "frame_%05d.png"),
        "-c:v", "libx264", "-preset", "slow", "-crf", "16", "-pix_fmt", "yuv420p",
        "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-movflags", "+faststart", str(out),
    ]
    subprocess.run(cmd, check=True, capture_output=True)


def encode_gif(seq_dir: Path, out: Path, fps: float) -> None:
    _require_ffmpeg()
    vf = ("split[a][b];[a]palettegen=max_colors=256:stats_mode=diff[p];"
          "[b][p]paletteuse=dither=sierra2_4a:diff_mode=rectangle")
    cmd = ["ffmpeg", "-v", "error", "-y", "-framerate", f"{fps}", "-i", str(seq_dir / "frame_%05d.png"),
           "-vf", vf, "-loop", "0", str(out)]
    subprocess.run(cmd, check=True, capture_output=True)


def render_to_file(
    output: str | Path,
    preset: str = "inner-solar",
    *,
    fmt: str | None = None,
    width: int = 1280,
    height: int = 720,
    duration: float = 6.0,
    fps: float = 24.0,
    progress: Callable[[int, int], None] | None = None,
    **options,
) -> dict:
    """Render a still or animation to ``output`` and return a small report dict."""
    out = Path(output)
    kind = infer_format(out, fmt)
    out.parent.mkdir(parents=True, exist_ok=True)
    started = _time.perf_counter()
    if kind == "png":
        img = render_still(preset, width=width, height=height, duration=duration, **options)
        Image.fromarray(img).save(out, format="PNG", optimize=True)
        frames = 1
    else:
        _require_ffmpeg()
        frames = 0
        with tempfile.TemporaryDirectory(prefix="orrery3d-") as tmp:
            seq = Path(tmp)
            for i, frame in enumerate(iter_frames(preset, width=width, height=height, duration=duration,
                                                  fps=fps, progress=progress, **options)):
                Image.fromarray(frame).save(seq / f"frame_{i:05d}.png", compress_level=1)
                frames += 1
            if kind == "mp4":
                encode_mp4(seq, out, fps)
            else:
                encode_gif(seq, out, fps)
    return {
        "preset": preset,
        "output": str(out),
        "format": kind,
        "frames": frames,
        "resolution": f"{width}x{height}",
        "seconds": round(_time.perf_counter() - started, 3),
    }
