"""Independent geometry checks for the fixed-element model and its exported data."""

import csv
import io
import json

import numpy as np
import pytest

from orrery3d import mars_observations, observe_mars
from orrery3d.bodies import EARTH, HALLEY, MARS
from orrery3d.cli import main
from orrery3d.observations import (
    CLOSEST_APPROACH,
    RETRO_END,
    RETRO_OPPOSITION,
    RETRO_START,
    RETRO_STATION_1,
    RETRO_STATION_2,
    SPAN,
    apparent_track,
    geocentric_mars,
    observation_table,
)
from orrery3d.scenes_extra import common_tangent_points, eclipse_view, halley_state


@pytest.mark.parametrize("orbit", [EARTH.orbit, MARS.orbit, HALLEY])
def test_orbital_velocity_matches_central_differences(orbit):
    days = np.array([0.0, orbit.time_at_true_anomaly(0), 2137.0])
    dt = 0.001
    expected = (orbit.position(days + dt) - orbit.position(days - dt)) / (2 * dt)
    assert np.allclose(orbit.velocity(days), expected, atol=1e-9, rtol=1e-7)
    assert orbit.velocity(0.0).shape == (3,)
    assert orbit.velocity(0.0) == pytest.approx(orbit.velocity(orbit.period))


def test_stations_are_extrema_of_geocentric_longitude():
    for day, sign in [(RETRO_STATION_1, 1), (RETRO_STATION_2, -1)]:
        _, lon, _ = apparent_track(day - 0.05, day + 0.05, 3)
        assert sign * lon[1] > sign * lon[0]
        assert sign * lon[1] > sign * lon[2]
        obs = observe_mars((day - RETRO_START) / SPAN)
        assert abs(obs.longitude_rate_deg_day) < 1e-10
        assert obs.motion == "stationary"
    assert observe_mars(0).motion == observe_mars(1).motion == "direct"
    assert observe_mars(0.5).motion == "retrograde"


def test_opposition_and_closest_approach_are_distinct():
    # At longitude opposition, Mars and the Sun project in opposite directions.
    def unit_xy(vector):
        return vector[:2] / np.linalg.norm(vector[:2])

    sun = -EARTH.orbit.position(RETRO_OPPOSITION)
    mars = geocentric_mars(RETRO_OPPOSITION)
    assert np.allclose(unit_xy(sun), -unit_xy(mars), atol=1e-10, rtol=0)
    assert abs(mars[2]) > 1e-4
    assert RETRO_STATION_1 < CLOSEST_APPROACH < RETRO_OPPOSITION < RETRO_STATION_2
    assert pytest.approx(8.217, abs=0.001) == RETRO_OPPOSITION - CLOSEST_APPROACH
    distances = np.linalg.norm(geocentric_mars(CLOSEST_APPROACH + np.array([-0.05, 0, 0.05])), axis=1)
    assert distances[1] < min(distances[0], distances[2])


def test_measurements_reconstruct_the_geocentric_vector_and_rate():
    rows = mars_observations(samples=31)
    days = np.array([r.day_j2000 for r in rows])
    assert (days[0], days[-1]) == (RETRO_START, RETRO_END)
    assert np.all(np.diff(days) > 0)
    assert len(rows) == 35
    for row in rows:
        lon, lat = np.radians([row.longitude_deg, row.latitude_deg])
        direction = np.array([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])
        assert geocentric_mars(row.day_j2000) == pytest.approx(row.distance_au * direction)
        _, longitude, _ = apparent_track(row.day_j2000 - 0.001, row.day_j2000 + 0.001, 2)
        assert row.longitude_rate_deg_day == pytest.approx((longitude[1] - longitude[0]) / 0.002, abs=1e-8)
        assert row.progress == pytest.approx((row.day_j2000 - RETRO_START) / SPAN)


def test_model_events_are_independent_of_sample_count():
    events = mars_observations(events_only=True)
    assert events == [r for r in mars_observations(2) if r.event]
    assert events == [r for r in mars_observations(500) if r.event]
    assert [r.event for r in events] == ["station_1", "closest_approach", "opposition", "station_2"]
    assert abs(events[1].distance_rate_au_day) < 1e-10
    assert abs(events[2].opposition_offset_deg) < 1e-9
    assert [r.motion for r in events] == ["stationary", "retrograde", "retrograde", "stationary"]


@pytest.mark.parametrize("value", [-0.001, 1.001, np.nan, np.inf])
def test_invalid_progress(value):
    with pytest.raises(ValueError):
        observe_mars(value)
    with pytest.raises(ValueError):
        eclipse_view(value)


def test_observe_cli_csv_and_json_round_trip(tmp_path, capsys):
    assert main(["observe", "--samples", "3"]) == 0
    csv_rows = list(csv.DictReader(io.StringIO(capsys.readouterr().out)))
    table = tmp_path / "tables" / "mars.json"
    assert main(["observe", "--samples", "3", "-o", str(table)]) == 0
    doc = json.loads(table.read_text(encoding="utf-8"))
    assert "J2000" in doc["epoch"]
    assert len(doc["observations"]) == len(csv_rows) == 7
    for row, data in zip(csv_rows, doc["observations"], strict=True):
        assert row == {key: str(value) for key, value in data.items()}
    assert main(["observe", "-f", "json", "--events-only"]) == 0
    assert len(json.loads(capsys.readouterr().out)["observations"]) == 4
    assert observation_table("csv") == observation_table("csv")


@pytest.mark.parametrize("count", [1, -1, 10002])
def test_bad_sample_count_preserves_output(tmp_path, capsys, count):
    out = tmp_path / "table.csv"
    out.write_text("original", encoding="utf-8")
    assert main(["observe", "--samples", str(count), "-o", str(out)]) == 2
    assert "samples" in capsys.readouterr().err
    assert out.read_text(encoding="utf-8") == "original"


def test_perihelion_is_continuous_and_symmetric():
    times, anomalies = np.array([halley_state(f) for f in np.linspace(0, 1, 51)]).T
    assert np.all(np.diff(times) > 0)
    assert np.allclose(times - times[25], -(times[::-1] - times[25]), atol=1e-9)
    assert np.degrees(anomalies[[0, -1]]) == pytest.approx([-140, 140])
    assert HALLEY.radius(times[25]) == pytest.approx(HALLEY.perihelion)
    assert 317 < times[25] - times[0] < 318


def test_eclipse_progress_agrees_with_surface_observer_geometry():
    phases = [eclipse_view(t).phase for t in [0, 0.25, 0.5, 0.75, 1]]
    assert phases == ["before contact", "partial eclipse", "totality", "partial eclipse", "after contact"]
    for t in np.linspace(0, 1, 201):
        view = eclipse_view(t)
        if view.phase == "totality":
            assert view.moon_radius >= view.sun_radius + abs(view.offset)
        elif view.phase == "partial eclipse":
            assert abs(view.moon_radius - view.sun_radius) < abs(view.offset) < view.sun_radius + view.moon_radius
        else:
            assert abs(view.offset) >= view.sun_radius + view.moon_radius
        assert view.offset == pytest.approx(-eclipse_view(1 - t).offset)


@pytest.mark.parametrize(("separation", "internal"), [(0, False), (1, False), (2, True), (3, True)])
def test_impossible_tangent_pairs_raise(separation, internal):
    with pytest.raises(ValueError, match="tangents"):
        common_tangent_points(np.zeros(2), 2, np.array([separation, 0]), 1, internal)
