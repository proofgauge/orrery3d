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
    assert Image.open(out).size == (320, 180)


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
    im = Image.open(out)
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
    im = Image.open(out)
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
    server.server_close()


def test_studio_index_and_meta(studio):
    html = urllib.request.urlopen(studio + "/").read().decode()
    assert "ORRERY3D" in html
    meta = json.loads(urllib.request.urlopen(studio + "/api/meta").read())
    assert len(meta["names"]) == 6


def test_studio_frame(studio):
    data = urllib.request.urlopen(studio + "/api/frame?preset=outer-giants&tilt=40&animate=1&t=1").read()
    assert data[:3] == b"\xff\xd8\xff"
    with pytest.raises(urllib.error.HTTPError) as exc:
        urllib.request.urlopen(studio + "/api/frame?preset=bad")
    assert exc.value.code == 400
    with pytest.raises(urllib.error.HTTPError) as exc:
        urllib.request.urlopen(studio + "/missing")
    assert exc.value.code == 404


def test_studio_export_png(studio):
    body = json.dumps({"preset": "ptolemaic-epicycles", "format": "png", "width": 320, "height": 180}).encode()
    req = urllib.request.Request(studio + "/api/export", data=body, headers={"Content-Type": "application/json"})
    data = urllib.request.urlopen(req).read()
    assert data[:8] == b"\x89PNG\r\n\x1a\n"


def test_studio_export_bad(studio):
    body = json.dumps({"preset": "x", "format": "png"}).encode()
    req = urllib.request.Request(studio + "/api/export", data=body, headers={"Content-Type": "application/json"})
    with pytest.raises(urllib.error.HTTPError) as exc:
        urllib.request.urlopen(req)
    assert exc.value.code == 400
