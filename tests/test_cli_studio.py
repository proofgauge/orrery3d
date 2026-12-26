import json
import threading
import urllib.error
import urllib.request

import pytest
from PIL import Image

from orrery3d import __version__
from orrery3d.cli import main
from orrery3d.export import ffmpeg_available, infer_format
from orrery3d.sheet import build_proof_sheet
from orrery3d.studio import make_server


def test_version(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    assert __version__ in capsys.readouterr().out


def test_list(capsys):
    assert main(["list"]) == 0
    out = capsys.readouterr().out
    assert "halley-comet" in out and "ptolemaic-epicycles" in out


def test_render_png_cli(tmp_path, capsys):
    out = tmp_path / "a.png"
    assert main(["render", "-p", "inner-solar", "-o", str(out), "--resolution", "320x180", "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["frames"] == 1
    with Image.open(out) as im:
        assert im.size == (320, 180)


def test_render_with_options(tmp_path):
    out = tmp_path / "b.png"
    rc = main(["render", "-p", "mars-retrograde", "-o", str(out), "--resolution", "320x180", "--tilt", "40",
               "--azimuth", "10", "--trails", "0", "--days", "0.5", "--no-labels"])
    assert rc == 0 and out.exists()


def test_bad_resolution_cli():
    with pytest.raises(SystemExit):
        main(["render", "--resolution", "wide"])


def test_unknown_preset_cli():
    with pytest.raises(SystemExit):
        main(["render", "-p", "nope"])


def test_infer_format():
    assert infer_format("x.png") == "png"
    assert infer_format("x.gif") == "gif"
    assert infer_format("x.mp4") == "mp4"
    assert infer_format("x.bin", "gif") == "gif"
    with pytest.raises(ValueError):
        infer_format("x.bin")
    with pytest.raises(ValueError):
        infer_format("x.png", "avi")


needs_ffmpeg = pytest.mark.skipif(not ffmpeg_available(), reason="ffmpeg not installed")


@needs_ffmpeg
def test_render_gif_cli(tmp_path):
    out = tmp_path / "a.gif"
    assert main(["render", "-p", "solar-eclipse", "-o", str(out), "--resolution", "240x136", "--duration", "0.5",
                 "--fps", "6"]) == 0
    with Image.open(out) as im:
        assert im.size == (240, 136)
        assert getattr(im, "n_frames", 1) == 3


@needs_ffmpeg
def test_render_mp4_cli(tmp_path):
    out = tmp_path / "a.mp4"
    assert main(["render", "-p", "halley-comet", "-o", str(out), "--resolution", "240x136", "--duration", "0.4",
                 "--fps", "5"]) == 0
    assert out.stat().st_size > 500


def test_sheet_small(tmp_path):
    out = build_proof_sheet(tmp_path / "sheet.png", cell_width=200)
    with Image.open(out) as im:
        assert im.size[0] > 600 and im.size[1] > 300
    with pytest.raises(ValueError):
        build_proof_sheet(tmp_path / "bad.png", cell_width=50)


@pytest.fixture
def studio():
    server = make_server("127.0.0.1", 0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    thread.join()
    server.server_close()


def _read_local(request):
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            return response.read()
    except urllib.error.HTTPError as exc:
        exc.close()
        raise


def test_studio_index_and_meta(studio):
    html = _read_local(studio + "/").decode()
    assert "ORRERY3D" in html
    meta = json.loads(_read_local(studio + "/api/meta"))
    assert len(meta["names"]) == 6


def test_studio_frame(studio):
    data = _read_local(studio + "/api/frame?preset=outer-giants&tilt=40&animate=1&t=1")
    assert data[:3] == b"\xff\xd8\xff"
    with pytest.raises(urllib.error.HTTPError) as exc:
        _read_local(studio + "/api/frame?preset=bad")
    assert exc.value.code == 400
    with pytest.raises(urllib.error.HTTPError) as exc:
        _read_local(studio + "/missing")
    assert exc.value.code == 404


def test_studio_export_png(studio):
    body = json.dumps({"preset": "ptolemaic-epicycles", "format": "png", "width": 320, "height": 180}).encode()
    req = urllib.request.Request(studio + "/api/export", data=body, headers={"Content-Type": "application/json"})
    data = _read_local(req)
    assert data[:8] == b"\x89PNG\r\n\x1a\n"


def test_studio_export_bad(studio):
    body = json.dumps({"preset": "x", "format": "png"}).encode()
    req = urllib.request.Request(studio + "/api/export", data=body, headers={"Content-Type": "application/json"})
    with pytest.raises(urllib.error.HTTPError) as exc:
        _read_local(req)
    assert exc.value.code == 400


def test_studio_observation_tables_and_meta(studio):
    from orrery3d.observations import observation_table

    meta = json.loads(_read_local(studio + "/api/meta"))
    assert len(meta["mars_events"]) == 4
    assert meta["mars_events"] == json.loads(observation_table("json", events_only=True))["observations"]
    for fmt in ("csv", "json"):
        with urllib.request.urlopen(f"{studio}/api/mars.{fmt}") as response:
            assert response.headers.get_filename() == f"mars.{fmt}"
            assert response.read().decode() == observation_table(fmt)


def test_studio_snapshot_follows_scrubbed_preview(studio):
    from io import BytesIO

    import numpy as np

    from orrery3d.render import SceneOptions, render_frame

    options = dict(preset="mars-retrograde", width=220, height=124, days=0.25, speed=0.5, labels=False)
    body = json.dumps({**options, "format": "png", "snapshot_time": 2, "duration": 4}).encode()
    req = urllib.request.Request(studio + "/api/export", data=body, headers={"Content-Type": "application/json"})
    actual = np.asarray(Image.open(BytesIO(_read_local(req))))
    reference = render_frame(SceneOptions(**options), t=2, duration=4, still=False)
    assert np.array_equal(actual, reference)


@pytest.mark.parametrize("value", ["nan", "inf", "-1", "2"])
def test_mars_bad_epoch_is_not_silently_ignored(tmp_path, capsys, value):
    path = tmp_path / "invalid.png"
    assert main(["render", "-p", "mars-retrograde", "-o", str(path), "--days", value]) == 2
    assert "days" in capsys.readouterr().err
    assert not path.exists()


def test_cli_render_event_uses_exact_model_progress(tmp_path):
    import numpy as np

    from orrery3d import mars_observations
    from orrery3d.export import render_still

    path = tmp_path / "opposition.png"
    args = ["render", "-o", str(path), "--resolution", "240x136", "--event", "opposition"]
    assert main(args) == 2
    assert not path.exists()
    assert main([*args, "-p", "mars-retrograde"]) == 0
    event = next(r for r in mars_observations(events_only=True) if r.event == "opposition")
    reference = render_still("mars-retrograde", width=240, height=136, days=event.progress)
    with Image.open(path) as image:
        assert np.array_equal(np.asarray(image), reference)
    with pytest.raises(SystemExit):
        main([*args, "--days", "0.4"])
