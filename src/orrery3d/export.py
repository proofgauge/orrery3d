"""Frame sequences and file export (PNG, GIF, MP4) for orrery3d."""

from __future__ import annotations

import math
import shutil
import stat
import subprocess
import tempfile
import time as _time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from numbers import Integral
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


def frame_time(index: int, duration: float, fps: float) -> float:
    """Resolve a zero-based source frame using the same clock as iter_frames."""
    count = frame_count(duration, fps)
    if isinstance(index, bool) or not isinstance(index, Integral) or not 0 <= index < count:
        raise ValueError(f"frame must be an integer from 0 through {count - 1}")
    return int(index) / fps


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
    snapshot_time: float | None = None, snapshot_frame: int | None = None,
    duration: float = 6.0, fps: float = 24.0, **options,
):
    """Render a preset still or sample the timeline by seconds or zero-based frame."""
    check_size(width, height)
    get_preset(preset)
    if snapshot_frame is not None:
        if snapshot_time is not None:
            raise ValueError("Choose either snapshot_time or snapshot_frame")
        snapshot_time = frame_time(snapshot_frame, duration, fps)
    opts = SceneOptions(preset=preset, width=width, height=height, **options)
    if snapshot_time is None:
        return render_frame(opts)
    return render_frame(opts, t=snapshot_time, duration=duration, still=False)


def _output_state(out: Path) -> tuple[int, ...] | None:
    try:
        entry = out.lstat()
    except FileNotFoundError:
        return None
    if not stat.S_ISREG(entry.st_mode) or entry.st_nlink != 1:
        raise ValueError(f"output must be a regular file without links: {out}")
    return entry.st_dev, entry.st_ino, entry.st_size, entry.st_mtime_ns, entry.st_mode


@contextmanager
def staged_output(out: Path) -> Iterator[Path]:
    """Publish a completed file in one replace on its destination filesystem."""
    out.parent.mkdir(parents=True, exist_ok=True)
    out = out.parent.resolve(strict=True) / out.name
    before = _output_state(out)
    with tempfile.TemporaryDirectory(dir=out.parent, prefix=".orrery3d-") as tmp:
        staged = Path(tmp) / f"result{out.suffix}"
        yield staged
        if not staged.is_file() or staged.stat().st_size == 0:
            raise RuntimeError("export produced no data")
        if before is not None:
            staged.chmod(before[-1] & 0o777)
        if _output_state(out) != before:
            raise OSError(f"output changed during export: {out}")
        staged.replace(out)

def _encode(args: list[str], frames: Iterator | None = None) -> None:
    """Run FFmpeg, collecting diagnostics without blocking the input pipe."""
    _require_ffmpeg()
    cmd = ["ffmpeg", "-v", "error", "-xerror", "-nostdin", "-y", *args]
    pipe = subprocess.PIPE if frames is not None else subprocess.DEVNULL
    with tempfile.TemporaryFile() as log, subprocess.Popen(
        cmd, stdin=pipe, stdout=subprocess.DEVNULL, stderr=log,
    ) as process:
        if frames is not None:
            assert process.stdin is not None
            try:
                with process.stdin as stream:
                    for frame in frames:
                        stream.write(frame.tobytes())
            except BrokenPipeError:
                # Prefer an encoder diagnostic if the child rejected its input.
                if process.wait() == 0:
                    raise RuntimeError("ffmpeg closed the video stream early") from None
            except BaseException:
                process.kill()
                raise
        if process.wait():
            log.seek(0)
            message = log.read(2048).decode(errors="replace").strip()
            raise RuntimeError(f"ffmpeg failed ({process.returncode}): {message}")


def _mp4(inputs: list[str], out: Path, frames: Iterator | None = None) -> None:
    with staged_output(out) as staged:
        _encode([
            *inputs, "-c:v", "libx264", "-preset", "slow", "-crf", "16", "-pix_fmt", "yuv420p",
            "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-movflags", "+faststart",
            "-f", "mp4", str(staged),
        ], frames)


def _sequence(seq_dir: Path, fps: float) -> list[str]:
    # FFmpeg's image2 demuxer interprets percent signs in the entire path.
    directory = str(seq_dir.absolute()).replace("%", "%%")
    return ["-framerate", str(fps), "-i", str(Path(directory) / "frame_%05d.png")]


def encode_mp4(seq_dir: Path, out: Path, fps: float) -> None:
    """Convert an existing frame sequence. New renders stream directly to FFmpeg."""
    _mp4(_sequence(seq_dir, fps), out)


def check_gif_fps(fps: float) -> None:
    if not 100 / 65535 <= fps <= 100:
        raise ValueError("GIF fps must allow a delay of 1 to 65535 centiseconds per frame")


def encode_gif(seq_dir: Path, out: Path, fps: float, *, frames: int | None = None) -> None:
    check_gif_fps(fps)
    delay = -1
    if frames:
        # FFmpeg rounds presentation times to centiseconds, then reuses the
        # preceding delay by default. Close the last interval at the intended end.
        end = math.floor(100 * frames / fps + 0.5)
        last = math.floor(100 * (frames - 1) / fps + 0.5)
        delay = end - last
    # Separate passes avoid queuing the entire decoded movie behind palettegen.
    inputs = _sequence(seq_dir, fps)
    with staged_output(out) as staged:
        palette = staged.with_name("palette.png")
        _encode([
            *inputs, "-vf", "palettegen=max_colors=256:stats_mode=diff",
            "-frames:v", "1", "-update", "1", str(palette),
        ])
        _encode([
            *inputs, "-f", "image2", "-pattern_type", "none", "-i", str(palette),
            "-filter_complex",
            "[0:v][1:v]paletteuse=dither=sierra2_4a:diff_mode=rectangle",
            "-loop", "0", "-final_delay", str(delay), "-f", "gif", str(staged),
        ])


def render_to_file(
    output: str | Path,
    preset: str = "inner-solar",
    *,
    fmt: str | None = None,
    width: int = 1280,
    height: int = 720,
    duration: float = 6.0,
    fps: float = 24.0,
    snapshot_frame: int | None = None,
    snapshot_time: float | None = None,
    progress: Callable[[int, int], None] | None = None,
    **options,
) -> dict:
    """Render a still or animation to ``output`` and return a small report dict."""
    out = Path(output)
    kind = infer_format(out, fmt)
    started = _time.perf_counter()
    check_size(width, height)
    source = {}
    if kind == "png":
        with staged_output(out) as staged:
            img = render_still(
                preset, width=width, height=height, duration=duration, fps=fps,
                snapshot_frame=snapshot_frame, snapshot_time=snapshot_time, **options,
            )
            Image.fromarray(img).save(staged, format="PNG", optimize=True)
        frames = 1
        if snapshot_frame is not None:
            source = {
                "source_frame": int(snapshot_frame),
                "source_frames": frame_count(duration, fps),
                "source_fps": float(fps),
                "source_time": int(snapshot_frame) / fps,
            }
    else:
        if snapshot_frame is not None or snapshot_time is not None:
            raise ValueError("Snapshot frame and time apply only to PNG output")
        frames = frame_count(duration, fps)
        _require_ffmpeg()
        images = iter_frames(preset, width=width, height=height, duration=duration,
                             fps=fps, progress=progress, **options)
        if kind == "mp4":
            _mp4([
                "-f", "rawvideo", "-pixel_format", "rgb24", "-video_size", f"{width}x{height}",
                "-framerate", str(fps), "-i", "pipe:0",
            ], out, images)
            width += width % 2
            height += height % 2
        else:
            check_gif_fps(fps)
            with tempfile.TemporaryDirectory(prefix="orrery3d-") as tmp:
                seq = Path(tmp)
                for i, frame in enumerate(images):
                    Image.fromarray(frame).save(seq / f"frame_{i:05d}.png", compress_level=1)
                encode_gif(seq, out, fps, frames=frames)
    return {
        "preset": preset,
        "output": str(out),
        "format": kind,
        "frames": frames,
        "resolution": f"{width}x{height}",
        "seconds": round(_time.perf_counter() - started, 3),
        **source,
    }
