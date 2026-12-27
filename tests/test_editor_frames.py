"""Compare the actual source image with a PNG and a socket-free Studio request."""

import io
import json

import numpy as np
import pytest
from PIL import Image

from orrery3d import cli, export, studio
from orrery3d.canvas import Canvas


def _request(path, body=None):
    handler = object.__new__(studio.StudioHandler)
    handler.path = path
    results = []
    handler._send = lambda data, kind, status=200, **kw: results.append((status, kind, data))
    if body is None:
        handler.do_GET()
    else:
        data = json.dumps(body).encode()
        handler.headers = {"Content-Length": str(len(data))}
        handler.rfile = io.BytesIO(data)
        handler.do_POST()
    (response,) = results
    return response


def test_last_frame_agrees_across_movie_cli_and_studio(tmp_path, monkeypatch, capsys):
    settings = dict(
        preset="solar-eclipse", width=128, height=72, duration=1, fps=5, days=0, labels=False
    )
    first, *_, last = export.iter_frames(**settings)
    assert not np.array_equal(first, last)
    output = tmp_path / "frame.png"
    args = (
        "render -p solar-eclipse --days 0 --no-labels --resolution 128x72 "
        "--duration 1 --fps 5 --frame 4 --json -o"
    )
    assert cli.main([*args.split(), str(output)]) == 0
    info = json.loads(capsys.readouterr().out)
    assert (info["frames"], info["source_frame"], info["source_frames"]) == (1, 4, 5)
    assert info["source_time"] == 0.8
    with Image.open(output) as png:
        np.testing.assert_array_equal(np.asarray(png), last)

    monkeypatch.setattr(studio, "PREVIEW_W", settings["width"])
    monkeypatch.setattr(studio, "PREVIEW_H", settings["height"])
    query = "/api/frame?preset=solar-eclipse&days=0&labels=0&duration=1&fps=5"
    for index, reference in [(0, first), (4, last)]:
        encoded = io.BytesIO()
        Image.fromarray(reference).save(encoded, "JPEG", quality=90)
        assert _request(f"{query}&frame={index}") == (200, "image/jpeg", encoded.getvalue())
    body = dict(settings, format="png", snapshot_frame=4)
    assert _request("/api/export", body) == (200, "image/png", output.read_bytes())


def test_half_frame_tie_and_zero_do_not_use_the_preset_still(monkeypatch):
    monkeypatch.setattr(export, "render_frame", lambda opts, t=0, **kw: (t, kw.get("still", True)))
    settings = dict(preset="solar-eclipse", fps=7, duration=1.5)
    assert export.render_still(**settings) == (0, True)
    assert export.render_still(**settings, snapshot_frame=0) == (0, False)
    assert export.render_still(**settings, snapshot_frame=9) == (9 / 7, False)
    assert export.render_still(**settings, snapshot_time=0.3) == (0.3, False)
    with pytest.raises(ValueError, match="frame"):
        export.render_still(**settings, snapshot_frame=10)


@pytest.mark.parametrize("index", [-1, 5, 2.5, True])
def test_bad_index_preserves_previous_file(index, tmp_path):
    out = tmp_path / "source.png"
    out.write_bytes(b"previous")
    with pytest.raises(ValueError, match="frame"):
        export.render_to_file(out, width=48, height=32, duration=1, fps=5, snapshot_frame=index)
    assert out.read_bytes() == b"previous"
    assert list(tmp_path.iterdir()) == [out]


def test_reject_conflicting_selector_before_encoding(tmp_path):
    with pytest.raises(ValueError, match="PNG"):
        export.render_to_file(tmp_path / "movie.mp4", snapshot_frame=0)
    assert _request("/api/frame?frame=0&t=0.1")[0] == 400
    assert _request("/api/frame?frame=5&duration=1&fps=5")[0] == 400
    assert (
        _request("/api/export", {"format": "png", "snapshot_frame": 1, "snapshot_time": 1})[0]
        == 400
    )
    assert _request("/api/export", {"format": "png", "labels": "false"})[0] == 400


@pytest.mark.parametrize("preset", ["inner-solar", "ptolemaic-epicycles"])
def test_clean_plate_has_no_zodiac_text(monkeypatch, preset):
    def unexpected(*args, **kwargs):
        pytest.fail("Clean plate attempted to draw text")

    monkeypatch.setattr(Canvas, "text", unexpected)
    image = export.render_still(preset, width=128, height=72, labels=False)
    assert image.shape == (72, 128, 3)


def test_export_preserves_shared_paths(tmp_path):
    out = tmp_path / "frame.png"
    out.write_bytes(b"old")
    alias = tmp_path / "copy.png"
    try:
        alias.hardlink_to(out)
    except OSError:
        pytest.skip("Hard links unavailable")
    with pytest.raises(ValueError, match="regular file"), export.staged_output(out) as staged:
        staged.write_bytes(b"new")
    assert out.samefile(alias) and out.read_bytes() == b"old"


@pytest.mark.parametrize("prior", [False, True])
def test_newer_output_survives_staging(tmp_path, prior):
    out = tmp_path / "preview.png"
    if prior:
        out.write_bytes(b"previous")
    with (
        pytest.raises(OSError, match="changed during export"),
        export.staged_output(out) as staged,
    ):
        staged.write_bytes(b"staged")
        out.write_bytes(b"published during staging")
    assert out.read_bytes() == b"published during staging"
    assert list(tmp_path.iterdir()) == [out]


@pytest.mark.skipif(not export.ffmpeg_available(), reason="requires ffmpeg")
def test_percent_in_frame_directory_and_palette_path(tmp_path):
    folder = tmp_path / "50% done"
    folder.mkdir()
    for i in range(3):
        Image.new("RGB", (32, 24), (40 * i, 15 * i, 85 + i)).save(folder / f"frame_{i:05d}.png")
    path = folder / "preview.gif"
    export.encode_gif(folder, path, 5, frames=3)
    with Image.open(path) as gif:
        assert gif.n_frames == 3
        for i in range(3):
            gif.seek(i)
            assert gif.info["duration"] == 200
