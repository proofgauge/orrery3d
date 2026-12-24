import numpy as np
import pytest

from orrery3d.camera import Camera
from orrery3d.presets import PRESET_NAMES, PRESETS, get_preset, with_overrides
from orrery3d.render import SceneOptions, render_frame
from orrery3d.scenes_extra import (
    RETRO_OPPOSITION,
    RETRO_STATION_1,
    RETRO_STATION_2,
    apparent_track,
    common_tangent_points,
    epicycle_curve,
)

SMALL = {"width": 320, "height": 180}


def test_six_presets():
    assert len(PRESET_NAMES) == 6
    assert set(PRESET_NAMES) == {
        "inner-solar", "outer-giants", "mars-retrograde", "solar-eclipse", "halley-comet", "ptolemaic-epicycles"
    }


def test_unknown_preset():
    with pytest.raises(ValueError):
        get_preset("pluto")


def test_overrides():
    p = with_overrides("inner-solar", tilt=30.0)
    assert p.tilt == 30.0
    assert PRESETS["inner-solar"].tilt != 30.0
    with pytest.raises(TypeError):
        with_overrides("inner-solar", bogus=1)


@pytest.mark.parametrize("name", PRESET_NAMES)
def test_each_preset_renders(name):
    img = render_frame(SceneOptions(preset=name, **SMALL))
    assert img.shape == (180, 320, 3)
    assert img.dtype == np.uint8
    assert img.std() > 5.0


def test_render_is_deterministic():
    a = render_frame(SceneOptions(preset="outer-giants", **SMALL))
    b = render_frame(SceneOptions(preset="outer-giants", **SMALL))
    assert np.array_equal(a, b)


def test_tilt_changes_image():
    a = render_frame(SceneOptions(preset="inner-solar", tilt=80, **SMALL))
    b = render_frame(SceneOptions(preset="inner-solar", tilt=30, **SMALL))
    assert not np.array_equal(a, b)


def test_azimuth_changes_image():
    a = render_frame(SceneOptions(preset="inner-solar", azimuth=0, **SMALL))
    b = render_frame(SceneOptions(preset="inner-solar", azimuth=90, **SMALL))
    assert not np.array_equal(a, b)


def test_trails_change_image():
    a = render_frame(SceneOptions(preset="inner-solar", trails=0.0, **SMALL))
    b = render_frame(SceneOptions(preset="inner-solar", trails=1.5, **SMALL))
    assert not np.array_equal(a, b)


def test_days_change_image():
    a = render_frame(SceneOptions(preset="inner-solar", days=0, **SMALL))
    b = render_frame(SceneOptions(preset="inner-solar", days=60, **SMALL))
    assert not np.array_equal(a, b)


def test_animation_frames_differ():
    opts = SceneOptions(preset="inner-solar", **SMALL)
    a = render_frame(opts, t=0.0, duration=4.0, still=False)
    b = render_frame(opts, t=2.0, duration=4.0, still=False)
    assert not np.array_equal(a, b)


def test_labels_toggle():
    a = render_frame(SceneOptions(preset="halley-comet", labels=True, **SMALL))
    b = render_frame(SceneOptions(preset="halley-comet", labels=False, **SMALL))
    assert not np.array_equal(a, b)


def test_invalid_resolution():
    with pytest.raises(ValueError):
        render_frame(SceneOptions(preset="inner-solar", width=8, height=8))


def test_negative_speed_and_trails():
    with pytest.raises(ValueError):
        render_frame(SceneOptions(preset="inner-solar", speed=-1, **SMALL))
    with pytest.raises(ValueError):
        render_frame(SceneOptions(preset="inner-solar", trails=-1, **SMALL))


def test_camera_projection_centre():
    cam = Camera(azimuth=10, tilt=50)
    cam.distance = 10
    xy, depth = cam.project(np.zeros((1, 3)), 800, 600)
    assert xy[0] == pytest.approx([400, 300], abs=1e-6)
    assert depth[0] > 0


def test_camera_fit_contains_points():
    cam = Camera(tilt=40)
    th = np.linspace(0, 2 * np.pi, 100)
    pts = np.stack([np.cos(th) * 3, np.sin(th) * 3, np.zeros_like(th)], axis=1)
    cam.fit(pts, 640, 360, margin=0.9)
    xy, _ = cam.project(pts, 640, 360)
    assert np.all(xy[:, 0] >= 0) and np.all(xy[:, 0] <= 640)
    assert np.all(xy[:, 1] >= 0) and np.all(xy[:, 1] <= 360)


def test_camera_invalid_fov():
    with pytest.raises(ValueError):
        Camera(fov=2.0)


def test_mars_retrograde_loop():
    ts, lon, lat = apparent_track(RETRO_STATION_1 - 60, RETRO_STATION_2 + 60, 500)
    dl = np.gradient(lon, ts)
    retro = (ts > RETRO_STATION_1 + 2) & (ts < RETRO_STATION_2 - 2)
    direct = (ts < RETRO_STATION_1 - 10) | (ts > RETRO_STATION_2 + 10)
    assert np.all(dl[retro] < 0)
    assert np.all(dl[direct] > 0)
    assert RETRO_STATION_1 < RETRO_OPPOSITION < RETRO_STATION_2


def test_common_tangents_touch_circles():
    c1, r1 = np.array([-5.0, 0.0]), 1.5
    c2, r2 = np.array([0.0, 0.0]), 0.6
    for internal in (False, True):
        for p1, p2 in common_tangent_points(c1, r1, c2, r2, internal):
            assert np.linalg.norm(p1 - c1) == pytest.approx(r1)
            assert np.linalg.norm(p2 - c2) == pytest.approx(r2)
            # tangent is perpendicular to radius at p1
            d = p2 - p1
            assert abs(np.dot(d, p1 - c1)) < 1e-9


def test_epicycle_curve_has_retrograde_loops():
    t = np.linspace(0, 2 * np.pi, 2000)
    path = epicycle_curve(t, 1.0, 0.42, 1.0, 5.0)
    lon = np.unwrap(np.arctan2(path[:, 1], path[:, 0]))
    assert np.any(np.diff(lon) < 0)
    assert np.allclose(path[0], path[-1])
