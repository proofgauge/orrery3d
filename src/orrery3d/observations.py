"""Geometric Earth-to-Mars observations in the fixed-element J2000 model.

The model omits perturbations, light travel time, aberration and precession.
All event searches are restricted to the single opposition in the teaching scene.
"""

from __future__ import annotations

import csv
import io
import json
from dataclasses import asdict, dataclass, fields

import numpy as np

from orrery3d.bodies import EARTH, MARS

RETRO_START = 2032.0
RETRO_END = 2242.0
SPAN = RETRO_END - RETRO_START


def geocentric_mars(t) -> np.ndarray:
    """Geometric line of sight in AU, from Earth to Mars."""
    return MARS.orbit.position(t) - EARTH.orbit.position(t)


def sky_coordinates(days) -> tuple[np.ndarray, np.ndarray]:
    """Continuous ecliptic longitude and latitude in degrees, in sample order."""
    g = geocentric_mars(days)
    lon = np.unwrap(np.arctan2(g[:, 1], g[:, 0]))
    lat = np.arctan2(g[:, 2], np.hypot(g[:, 0], g[:, 1]))
    return np.degrees(lon), np.degrees(lat)


def apparent_track(t0: float, t1: float, samples: int = 420) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ts = np.linspace(t0, t1, samples)
    return ts, *sky_coordinates(ts)


def _cross_xy(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _geometry(days):
    earth = EARTH.orbit.position(days)
    g = MARS.orbit.position(days) - earth
    velocity = MARS.orbit.velocity(days) - EARTH.orbit.velocity(days)
    distance = np.linalg.norm(g, axis=-1)
    # Differentiate atan2(y, x) and the geocentric distance.
    lon_rate = _cross_xy(g, velocity) / np.sum(g[..., :2] ** 2, axis=-1)
    radial_speed = np.sum(g * velocity, axis=-1) / distance
    # The antisolar direction is the heliocentric Earth vector, projected onto
    # the ecliptic. Mars can still have nonzero latitude at longitude opposition.
    offset = np.arctan2(_cross_xy(earth, g), np.sum(earth[..., :2] * g[..., :2], axis=-1))
    return g, distance, np.degrees(lon_rate), radial_speed, np.degrees(offset)


def _event_days() -> tuple[float, float, float, float]:
    """Bisect four sign changes together, independently of the plot sampling."""
    def residuals(days):
        _, _, rate, speed, offset = _geometry(days)
        return np.array([rate[0], speed[1], offset[2], rate[3]])

    middle = (RETRO_START + RETRO_END) / 2
    lo = np.array([RETRO_START, RETRO_START, RETRO_START, middle])
    hi = np.array([middle, RETRO_END, RETRO_END, RETRO_END])
    left = residuals(lo)
    if not np.all(left * residuals(hi) < 0):
        raise ValueError("Mars events are outside the expected opposition window")
    while np.max(hi - lo) > 1e-10:
        mid = (lo + hi) / 2
        same_side = left * residuals(mid) > 0
        lo = np.where(same_side, mid, lo)
        hi = np.where(same_side, hi, mid)
    return tuple(float(x) for x in (lo + hi) / 2)


RETRO_STATION_1, CLOSEST_APPROACH, RETRO_OPPOSITION, RETRO_STATION_2 = _event_days()
EVENTS = {
    RETRO_STATION_1: "station_1",
    CLOSEST_APPROACH: "closest_approach",
    RETRO_OPPOSITION: "opposition",
    RETRO_STATION_2: "station_2",
}


@dataclass(frozen=True)
class MarsObservation:
    day_j2000: float
    progress: float
    longitude_deg: float
    latitude_deg: float
    distance_au: float
    longitude_rate_deg_day: float
    distance_rate_au_day: float
    opposition_offset_deg: float
    motion: str
    event: str


def _observations(days: np.ndarray) -> list[MarsObservation]:
    g, distance, rate, speed, offset = _geometry(days)
    lon = np.degrees(np.arctan2(g[:, 1], g[:, 0])) % 360
    lat = np.degrees(np.arctan2(g[:, 2], np.hypot(g[:, 0], g[:, 1])))
    rows = []
    for i, day in enumerate(days):
        motion = "stationary" if abs(rate[i]) < 1e-10 else ("retrograde" if rate[i] < 0 else "direct")
        event = next((name for t, name in EVENTS.items() if abs(t - day) < 1e-9), "")
        rows.append(MarsObservation(
            float(day), float((day - RETRO_START) / SPAN), float(lon[i]), float(lat[i]),
            float(distance[i]), float(rate[i]), float(speed[i]), float(offset[i]), motion, event,
        ))
    return rows


def observe_mars(progress: float) -> MarsObservation:
    """Measurements at a scene fraction, including both endpoints."""
    if not 0 <= progress <= 1:
        raise ValueError("Mars progress must be between 0 and 1")
    return _observations(np.array([RETRO_START + SPAN * progress]))[0]


def mars_observations(samples: int = 211, *, events_only: bool = False) -> list[MarsObservation]:
    """Uniform samples plus the four model events, sorted by time."""
    if not isinstance(samples, int) or not 2 <= samples <= 10001:
        raise ValueError("samples must be an integer between 2 and 10001")
    days = np.array(list(EVENTS))
    if not events_only:
        days = np.union1d(days, np.linspace(RETRO_START, RETRO_END, samples))
    return _observations(days)


def observation_table(fmt: str, samples: int = 211, *, events_only: bool = False) -> str:
    """Serialize the same numeric observations for the CLI and the local studio."""
    rows = [asdict(row) for row in mars_observations(samples, events_only=events_only)]
    if fmt == "json":
        return json.dumps({
            "model": "Fixed J2000 Keplerian elements, geometric geocentric ecliptic coordinates",
            "epoch": "J2000.0 (JD 2451545.0 TT)",
            "start_day": RETRO_START, "end_day": RETRO_END, "observations": rows,
        }, indent=2, allow_nan=False) + "\n"
    if fmt != "csv":
        raise ValueError("observation format must be csv or json")
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=[f.name for f in fields(MarsObservation)], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue()
