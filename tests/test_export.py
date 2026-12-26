"""Integration and failure cases for real renders and streamed encoding."""

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from orrery3d import export, sheet
from orrery3d.cli import main

ffmpeg = pytest.mark.skipif(not export.ffmpeg_available(), reason="ffmpeg required")


@ffmpeg
@pytest.mark.skipif(not shutil.which("ffprobe"), reason="ffprobe required")
@pytest.mark.parametrize(("fmt", "codec", "size"), [("mp4", "h264", (162, 92)), ("gif", "gif", (161, 91))])
def test_format_override_and_actual_geometry(tmp_path, capsys, fmt, codec, size):
    out = tmp_path / "override.png"
    out.write_bytes(b"old output")
    args = [
        "render", "--preset", "solar-eclipse", "-o", str(out), "-f", fmt,
        "--resolution", "161x91", "--duration", "0.5", "--fps", "6", "--json",
    ]
    assert main(args) == 0
    report = json.loads(capsys.readouterr().out)
    data = subprocess.check_output([
        "ffprobe", "-v", "error", "-count_frames", "-show_streams", "-of", "json", str(out),
    ])
    stream, = json.loads(data)["streams"]
    assert stream["codec_name"] == codec
    assert (stream["width"], stream["height"]) == size
    assert report["resolution"] == f"{size[0]}x{size[1]}"
    assert int(stream["nb_read_frames"]) == report["frames"] == 3
    assert float(stream["duration"]) == pytest.approx(0.5, abs=0.01)


@ffmpeg
def test_mp4_no_png_staging_and_interrupt_preserves_destination(tmp_path, monkeypatch):
    out = tmp_path / "old.mp4"
    out.write_bytes(b"existing")
    calls = []

    def progress(done, total):
        calls.append((done, total))
        if done == 2:
            raise RuntimeError("cancelled")

    def forbid_png(*args, **kwargs):
        pytest.fail("the MP4 path should stream RGB directly")

    monkeypatch.setattr(Image.Image, "save", forbid_png)
    with pytest.raises(RuntimeError, match="cancelled"):
        export.render_to_file(out, "solar-eclipse", width=180, height=100, duration=1, fps=4,
                              progress=progress)
    assert calls == [(1, 4), (2, 4)]
    assert out.read_bytes() == b"existing"
    assert list(tmp_path.iterdir()) == [out]


def test_png_save_failure_cleans_up_partial_file(tmp_path, monkeypatch, capsys):
    out = tmp_path / "existing.png"
    out.write_bytes(b"first")

    def fail(image, dest, *args, **kwargs):
        Path(dest).write_bytes(b"partial")
        raise OSError("no space left")

    monkeypatch.setattr(Image.Image, "save", fail)
    assert main(["render", "-o", str(out), "--resolution", "180x100"]) == 2
    assert "no space left" in capsys.readouterr().err
    assert out.read_bytes() == b"first"
    assert list(tmp_path.iterdir()) == [out]


@ffmpeg
@pytest.mark.parametrize("kind", ["gif", "mp4"])
def test_encoder_diagnostic_preserves_file(tmp_path, kind):
    out = tmp_path / ("result." + kind)
    out.write_bytes(b"first")
    encode = export.encode_mp4 if kind == "mp4" else export.encode_gif
    with pytest.raises(RuntimeError, match="ffmpeg failed"):
        encode(tmp_path, out, 12)  # no frames
    assert out.read_bytes() == b"first"
    assert list(tmp_path.iterdir()) == [out]


def test_demo_no_replay_after_fades(tmp_path, monkeypatch):
    draws = {"inner-solar": [], "solar-eclipse": []}
    encoded = []

    def sample(opts, t, duration, still):
        assert duration == 2.0
        index = round(t * 4)
        draws[opts.preset].append(index)
        return np.full((opts.height, opts.width, 3), index * 30, dtype=np.uint8)

    def encode(seq, out, fps, *, frames):
        assert frames == 12
        for path in sorted(seq.glob("frame_*.png")):
            with Image.open(path) as im:
                encoded.append(im.getpixel((0, 0))[0])

    monkeypatch.setattr(sheet, "render_frame", sample)
    monkeypatch.setattr(sheet, "encode_gif", encode)
    sheet.build_demo_gif(tmp_path / "demo.gif", width=64, fps=4,
                         seconds_per_preset=1.0, presets=tuple(draws))
    assert draws["inner-solar"] == [2, 3, 4, 5, 6, 7, 0, 1]
    assert draws["solar-eclipse"] == list(range(8))
    assert encoded == [60, 90, 120, 150, 120, 90] * 2


@ffmpeg
@pytest.mark.parametrize(("frames", "fps", "duration_ms"), [(8, 8, 1000), (24, 24, 1000), (1, 4, 250)])
def test_gif_end_time(tmp_path, frames, fps, duration_ms):
    for i in range(frames):
        Image.new("RGB", (20, 16), (10 * i, 0, 0)).save(tmp_path / f"frame_{i:05d}.png")
    out = tmp_path / "movie.gif"
    export.encode_gif(tmp_path, out, fps, frames=frames)
    with Image.open(out) as gif:
        assert gif.n_frames == frames
        total = 0
        for i in range(frames):
            gif.seek(i)
            total += gif.info["duration"]
        assert total == duration_ms


@pytest.mark.parametrize("fps", [101, 1e-5, np.nan, np.inf])
def test_gif_unrepresentable_rates_before_render(tmp_path, fps):
    with pytest.raises(ValueError, match="GIF fps"):
        sheet.build_demo_gif(tmp_path / "demo.gif", fps=fps)
    assert not list(tmp_path.iterdir())
