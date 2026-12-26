"""Analytical Keplerian orbital mechanics.

Units are astronomical units (AU) and days. Angles are in radians unless a
function name says otherwise.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Gaussian gravitational constant squared: GM_sun in AU^3 / day^2.
GM_SUN = 0.01720209895**2

TWO_PI = 2.0 * np.pi


def solve_kepler(mean_anomaly, eccentricity: float, tol: float = 1e-13, max_iter: int = 60):
    """Solve Kepler's equation M = E - e sin E for the eccentric anomaly E.

    Newton-Raphson with a starter that stays safe for very eccentric orbits
    (Halley's comet, e ~ 0.97). Vectorised over ``mean_anomaly``.
    """
    e = float(eccentricity)
    if not 0.0 <= e < 1.0:
        raise ValueError("eccentricity must be in [0, 1)")
    m = np.mod(np.asarray(mean_anomaly, dtype=np.float64) + np.pi, TWO_PI) - np.pi
    scalar = m.ndim == 0
    m = np.atleast_1d(m)
    # Danby-style starter: E0 = M + 0.85 e sign(sin M) converges for all e < 1.
    ecc = m + 0.85 * e * np.sign(np.sin(m) + 1e-300)
    for _ in range(max_iter):
        f = ecc - e * np.sin(ecc) - m
        fp = 1.0 - e * np.cos(ecc)
        delta = f / fp
        ecc = ecc - delta
        if np.max(np.abs(delta)) < tol:
            break
    return float(ecc[0]) if scalar else ecc


def true_anomaly(ecc_anomaly, eccentricity: float):
    """True anomaly from eccentric anomaly."""
    e = float(eccentricity)
    ea = np.asarray(ecc_anomaly, dtype=np.float64)
    nu = 2.0 * np.arctan2(np.sqrt(1.0 + e) * np.sin(ea / 2.0), np.sqrt(1.0 - e) * np.cos(ea / 2.0))
    return float(nu) if nu.ndim == 0 else nu


def orbital_period(semi_major_axis: float, gm: float = GM_SUN) -> float:
    """Kepler's third law: T = 2 pi sqrt(a^3 / GM)."""
    return float(TWO_PI * np.sqrt(semi_major_axis**3 / gm))


@dataclass(frozen=True)
class Orbit:
    """Classical orbital elements of a body on an elliptical orbit.

    a: semi-major axis (AU)
    e: eccentricity
    i: inclination (deg)
    node: longitude of the ascending node (deg)
    peri: argument of periapsis (deg)
    m0: mean anomaly at epoch t = 0 (deg)
    period: orbital period in days; defaults to the Keplerian period around the Sun
    """

    a: float
    e: float = 0.0
    i: float = 0.0
    node: float = 0.0
    peri: float = 0.0
    m0: float = 0.0
    period: float | None = None

    def __post_init__(self) -> None:
        if self.a <= 0:
            raise ValueError("semi-major axis must be positive")
        if not 0.0 <= self.e < 1.0:
            raise ValueError("eccentricity must be in [0, 1)")
        if self.period is None:
            object.__setattr__(self, "period", orbital_period(self.a))
        elif self.period <= 0:
            raise ValueError("period must be positive")

    @property
    def b(self) -> float:
        """Semi-minor axis."""
        return self.a * np.sqrt(1.0 - self.e**2)

    @property
    def perihelion(self) -> float:
        return self.a * (1.0 - self.e)

    @property
    def aphelion(self) -> float:
        return self.a * (1.0 + self.e)

    def rotation(self) -> np.ndarray:
        """Perifocal -> reference frame rotation Rz(node) Rx(i) Rz(peri)."""
        om, inc, w = np.radians([self.node, self.i, self.peri])
        co, so = np.cos(om), np.sin(om)
        ci, si = np.cos(inc), np.sin(inc)
        cw, sw = np.cos(w), np.sin(w)
        rz_o = np.array([[co, -so, 0.0], [so, co, 0.0], [0.0, 0.0, 1.0]])
        rx_i = np.array([[1.0, 0.0, 0.0], [0.0, ci, -si], [0.0, si, ci]])
        rz_w = np.array([[cw, -sw, 0.0], [sw, cw, 0.0], [0.0, 0.0, 1.0]])
        return rz_o @ rx_i @ rz_w

    def perifocal(self, ecc_anomaly) -> np.ndarray:
        """Positions in the perifocal frame for given eccentric anomalies, shape (N, 3)."""
        ea = np.atleast_1d(np.asarray(ecc_anomaly, dtype=np.float64))
        x = self.a * (np.cos(ea) - self.e)
        y = self.b * np.sin(ea)
        return np.stack([x, y, np.zeros_like(x)], axis=-1)

    def path(self, samples: int = 720) -> np.ndarray:
        """Closed polyline of the orbit, shape (samples + 1, 3), focus at the origin."""
        ea = np.linspace(0.0, TWO_PI, samples + 1)
        return self.perifocal(ea) @ self.rotation().T

    def apsides(self) -> tuple[np.ndarray, np.ndarray]:
        """Periapsis and apoapsis positions."""
        pts = self.perifocal(np.array([0.0, np.pi])) @ self.rotation().T
        return pts[0], pts[1]

    def mean_anomaly(self, t):
        return np.radians(self.m0) + TWO_PI * np.asarray(t, dtype=np.float64) / self.period

    def position(self, t) -> np.ndarray:
        """Heliocentric position(s) at time t (days). Shape (3,) for scalar t, else (N, 3)."""
        m = self.mean_anomaly(t)
        scalar = np.ndim(m) == 0
        ea = solve_kepler(m, self.e)
        pts = self.perifocal(ea) @ self.rotation().T
        return pts[0] if scalar else pts

    def velocity(self, t) -> np.ndarray:
        """Heliocentric velocity in AU/day with the same shape as position(t)."""
        ea = self.eccentric_anomaly(t)
        # Differentiate M = E - e sin(E), then rotate the perifocal velocity.
        rate = (TWO_PI / self.period) / (1.0 - self.e * np.cos(ea))
        vx = -self.a * np.sin(ea) * rate
        vy = self.b * np.cos(ea) * rate
        return np.stack([vx, vy, np.zeros_like(vx)], axis=-1) @ self.rotation().T

    def eccentric_anomaly(self, t):
        return solve_kepler(self.mean_anomaly(t), self.e)

    def radius(self, t):
        return self.a * (1.0 - self.e * np.cos(self.eccentric_anomaly(t)))

    def time_at_true_anomaly(self, nu: float) -> float:
        """Time (days, within the first period after epoch) when the true anomaly equals ``nu``."""
        e = self.e
        ea = 2.0 * np.arctan2(np.sqrt(1.0 - e) * np.sin(nu / 2.0), np.sqrt(1.0 + e) * np.cos(nu / 2.0))
        m = ea - e * np.sin(ea)
        t = (m - np.radians(self.m0)) / TWO_PI * self.period
        return float(np.mod(t, self.period))


def angular_separation(v1: np.ndarray, v2: np.ndarray) -> np.ndarray:
    """Angle between vectors (radians), numerically stable."""
    a = v1 / np.linalg.norm(v1, axis=-1, keepdims=True)
    b = v2 / np.linalg.norm(v2, axis=-1, keepdims=True)
    cross = np.linalg.norm(np.cross(a, b), axis=-1)
    dot = np.sum(a * b, axis=-1)
    return np.arctan2(cross, dot)
