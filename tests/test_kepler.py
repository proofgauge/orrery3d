import numpy as np
import pytest

from orrery3d.bodies import EARTH, HALLEY, MARS, MERCURY
from orrery3d.kepler import Orbit, angular_separation, orbital_period, solve_kepler, true_anomaly


@pytest.mark.parametrize("e", [0.0, 0.0167, 0.2056, 0.5, 0.9, 0.967, 0.99])
def test_kepler_equation_residual(e):
    m = np.linspace(-3 * np.pi, 3 * np.pi, 201)
    ea = solve_kepler(m, e)
    mw = np.mod(m + np.pi, 2 * np.pi) - np.pi
    assert np.max(np.abs(ea - e * np.sin(ea) - mw)) < 1e-10


def test_kepler_scalar_returns_float():
    assert isinstance(solve_kepler(1.0, 0.3), float)


def test_kepler_rejects_bad_eccentricity():
    with pytest.raises(ValueError):
        solve_kepler(0.1, 1.0)
    with pytest.raises(ValueError):
        Orbit(1.0, -0.1)


def test_true_anomaly_limits():
    assert true_anomaly(0.0, 0.5) == pytest.approx(0.0)
    assert abs(true_anomaly(np.pi, 0.5)) == pytest.approx(np.pi)
    # for e = 0 true anomaly equals eccentric anomaly
    ea = np.linspace(-3, 3, 20)
    assert np.allclose(true_anomaly(ea, 0.0), ea)


def test_third_law_earth_year():
    assert orbital_period(1.0) == pytest.approx(365.256, rel=1e-4)
    assert orbital_period(4.0) / orbital_period(1.0) == pytest.approx(8.0)


def test_orbit_validation():
    with pytest.raises(ValueError):
        Orbit(0.0)
    with pytest.raises(ValueError):
        Orbit(1.0, period=-1)


def test_circular_orbit_radius_constant():
    o = Orbit(2.0, 0.0)
    r = o.radius(np.linspace(0, o.period, 50))
    assert np.allclose(r, 2.0)


def test_perihelion_and_aphelion():
    o = HALLEY
    t_peri = o.time_at_true_anomaly(0.0)
    assert o.radius(t_peri) == pytest.approx(o.perihelion, rel=1e-9)
    t_apo = o.time_at_true_anomaly(np.pi)
    assert o.radius(t_apo) == pytest.approx(o.aphelion, rel=1e-9)
    peri, apo = o.apsides()
    assert np.linalg.norm(peri) == pytest.approx(o.perihelion)
    assert np.linalg.norm(apo) == pytest.approx(o.aphelion)
    assert np.dot(peri, apo) < 0


def test_orbit_path_closed_and_on_ellipse():
    o = MERCURY.orbit
    path = o.path(360)
    assert path.shape == (361, 3)
    assert np.allclose(path[0], path[-1])
    r = np.linalg.norm(path, axis=1)
    assert r.min() >= o.perihelion - 1e-9
    assert r.max() <= o.aphelion + 1e-9


def test_position_periodic():
    o = EARTH.orbit
    assert np.allclose(o.position(12.3), o.position(12.3 + o.period))
    pts = o.position(np.linspace(0, 100, 7))
    assert pts.shape == (7, 3)


def test_inclination_moves_out_of_plane():
    flat = Orbit(1.0, 0.1, i=0.0)
    tilted = Orbit(1.0, 0.1, i=30.0)
    assert np.allclose(flat.path()[:, 2], 0.0)
    assert np.max(np.abs(tilted.path()[:, 2])) > 0.1


def test_sun_at_focus_of_ellipse():
    o = MARS.orbit
    peri, apo = o.apsides()
    # distance between apsides equals 2a
    assert np.linalg.norm(peri - apo) == pytest.approx(2 * o.a)


def test_angular_separation():
    a = np.array([[1.0, 0, 0]])
    b = np.array([[0, 1.0, 0]])
    assert angular_separation(a, b)[0] == pytest.approx(np.pi / 2)
    assert angular_separation(a, -a)[0] == pytest.approx(np.pi)
