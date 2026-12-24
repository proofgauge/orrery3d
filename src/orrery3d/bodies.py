"""Planetary data and procedural shaded planet / ring / Sun sprites."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from orrery3d.canvas import Color, fbm, hex_rgb, mix
from orrery3d.kepler import Orbit


@dataclass(frozen=True)
class Body:
    name: str
    orbit: Orbit
    radius: float  # display radius in scene units (not to scale, chosen for legibility)
    color: Color
    style: str = "rocky"  # rocky | earth | banded | ice | moon
    accent: Color = (1.0, 1.0, 1.0)
    moons: tuple[tuple[str, float, float, Color], ...] = field(default_factory=tuple)
    rings: bool = False


# Real mean orbital elements (J2000), radii are display sizes in scene units.
MERCURY = Body("Mercury", Orbit(0.38710, 0.20563, 7.005, 48.331, 29.124, 174.796), 0.030,
               hex_rgb("#a39b90"), "rocky")
VENUS = Body("Venus", Orbit(0.72333, 0.00677, 3.395, 76.680, 54.884, 50.115), 0.046,
             hex_rgb("#e8c98f"), "rocky", hex_rgb("#fff1cf"))
EARTH = Body("Earth", Orbit(1.00000, 0.01671, 0.000, 0.0, 102.937, 357.517), 0.050,
             hex_rgb("#2f6fc4"), "earth", hex_rgb("#4f8f4a"),
             moons=(("Moon", 0.125, 27.3217, hex_rgb("#c9c6bf")),))
MARS = Body("Mars", Orbit(1.52368, 0.09340, 1.850, 49.558, 286.502, 19.373), 0.038,
            hex_rgb("#c4603a"), "rocky", hex_rgb("#6e2e1e"))
JUPITER = Body("Jupiter", Orbit(5.20260, 0.04849, 1.303, 100.464, 273.867, 20.020), 1.5,
               hex_rgb("#d9b58a"), "banded", hex_rgb("#9c5a3c"))
SATURN = Body("Saturn", Orbit(9.55491, 0.05551, 2.489, 113.666, 339.392, 317.020), 1.25,
              hex_rgb("#e3cd97"), "banded", hex_rgb("#b89a66"), rings=True)
URANUS = Body("Uranus", Orbit(19.2184, 0.04630, 0.773, 74.006, 96.998, 142.238), 0.95,
              hex_rgb("#9fd6dc"), "ice", hex_rgb("#c8ecee"))
NEPTUNE = Body("Neptune", Orbit(30.1104, 0.00899, 1.770, 131.784, 273.187, 256.228), 0.92,
               hex_rgb("#3d63c9"), "ice", hex_rgb("#7f9be6"))

# 1P/Halley: retrograde (i > 90), e = 0.967, period ~75.3 years.
HALLEY = Orbit(17.834, 0.96714, 162.26, 58.42, 111.33, 38.38, period=27509.0)


def _sphere_coords(size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    yy, xx = np.mgrid[0:size, 0:size]
    c = (size - 1) / 2.0
    x = (xx - c) / c
    y = -(yy - c) / c
    r2 = x * x + y * y
    z = np.sqrt(np.clip(1.0 - r2, 0.0, 1.0))
    return x, y, z, r2


def planet_sprite(radius_px: float, body: Body, light: np.ndarray, seed: int = 0,
                  phase_detail: float = 0.0) -> np.ndarray:
    """Shaded sphere sprite (float RGBA).

    ``light`` is the direction toward the Sun in view space (x right, y up, z toward viewer).
    """
    r = max(1.2, float(radius_px))
    pad = 2.0
    size = int(np.ceil((r + pad) * 2)) + 1
    x, y, z, r2 = _sphere_coords(size)
    scale = (size - 1) / 2.0 / r  # sphere radius in normalised coords
    x, y = x * scale, y * scale
    r2 = x * x + y * y
    z = np.sqrt(np.clip(1.0 - r2, 0.0, 1.0))
    inside = r2 <= 1.0

    lx, ly, lz = (float(v) for v in light)
    ln = np.sqrt(lx * lx + ly * ly + lz * lz) or 1.0
    lx, ly, lz = lx / ln, ly / ln, lz / ln
    ndotl = x * lx + y * ly + z * lz
    # soft terminator and limb darkening
    lit = np.clip((ndotl + 0.06) / 0.22, 0.0, 1.0)
    lit = lit * lit * (3 - 2 * lit)
    ambient = 0.055
    shade = ambient + (1 - ambient) * lit * (0.35 + 0.65 * np.clip(ndotl, 0, 1) ** 0.6)
    limb = 0.55 + 0.45 * z**0.5

    base = np.asarray(body.color, dtype=np.float32)
    accent = np.asarray(body.accent, dtype=np.float32)
    albedo = np.ones((size, size, 3), dtype=np.float32) * base

    if body.style in ("rocky", "banded", "earth", "ice") and r >= 3:
        n = fbm(size, size, seed + 11, octaves=4, scale=max(4.0, r * 0.9))
    else:
        n = np.full((size, size), 0.5, dtype=np.float32)

    if body.style == "rocky":
        albedo = albedo * (0.82 + 0.36 * n[..., None])
        if body.name == "Mars":
            dark = np.clip((0.48 - n) * 4.0, 0, 1)
            albedo = albedo * (1 - 0.35 * dark[..., None]) + accent * (0.35 * dark[..., None])
            # polar cap
            cap = np.clip((y - 0.78) * 6.0, 0, 1) * inside
            albedo = albedo * (1 - cap[..., None]) + np.array([0.95, 0.93, 0.9]) * cap[..., None]
        if body.name == "Mercury":
            craters = np.clip((n - 0.55) * 3.0, 0, 1)
            albedo *= 1 - 0.18 * craters[..., None]
    elif body.style == "earth":
        land = np.clip((n - 0.53) * 7.0, 0, 1)
        albedo = base * (1 - land[..., None]) + accent * land[..., None]
        # cloud wisps
        cl = fbm(size, size, seed + 5, octaves=4, scale=max(3.0, r * 0.5))
        clouds = np.clip((cl - 0.56) * 5.0, 0, 1) * 0.75
        albedo = albedo * (1 - clouds[..., None]) + 0.97 * clouds[..., None]
    elif body.style == "banded":
        lat = y + 0.05 * (n - 0.5)
        freq = 11.0 if body.name == "Jupiter" else 8.0
        bands = 0.5 + 0.5 * np.sin(lat * freq * np.pi + 1.3 * np.sin(lat * 5.0))
        bands = bands * (0.7 + 0.6 * n)
        albedo = base * (1 - 0.55 * bands[..., None]) + accent * (0.55 * bands[..., None])
        if body.name == "Jupiter":
            # Great Red Spot
            gx, gy = 0.32, -0.28
            spot = np.exp(-(((x - gx) / 0.2) ** 2 + ((y - gy) / 0.11) ** 2) * 1.6)
            albedo = albedo * (1 - spot[..., None]) + np.array([0.78, 0.36, 0.26]) * spot[..., None]
        # polar shading
        albedo *= (1 - 0.18 * np.clip(np.abs(y) - 0.7, 0, 1)[..., None] * 3)
    elif body.style == "ice":
        bands = 0.5 + 0.5 * np.sin(y * 9.0)
        albedo = base * (0.92 + 0.08 * bands[..., None]) * (0.95 + 0.1 * n[..., None])
    elif body.style == "moon":
        albedo = albedo * (0.75 + 0.45 * n[..., None])
        maria = np.clip((0.45 - n) * 4.0, 0, 1)
        albedo *= 1 - 0.3 * maria[..., None]

    rgb = albedo * (shade * limb)[..., None]
    # specular sheen for cloudy/icy bodies
    if body.style in ("ice", "earth"):
        hx, hy, hz = lx, ly, lz + 1.0
        hn = np.sqrt(hx * hx + hy * hy + hz * hz)
        spec = np.clip((x * hx + y * hy + z * hz) / hn, 0, 1) ** 28 * lit
        rgb += spec[..., None] * 0.25
    # faint atmosphere rim on the lit side
    if body.style in ("earth", "ice") and r >= 4:
        rim = np.clip(1.0 - z, 0, 1) ** 3 * np.clip(ndotl + 0.2, 0, 1)
        atm = np.array([0.45, 0.7, 1.0]) if body.style == "earth" else accent
        rgb += rim[..., None] * atm * 0.35

    # anti-aliased coverage
    dist_px = (np.sqrt(r2) - 1.0) * r
    alpha = np.clip(0.5 - dist_px, 0.0, 1.0)
    out = np.zeros((size, size, 4), dtype=np.float32)
    out[..., :3] = np.clip(rgb, 0, 1.5)
    out[..., 3] = alpha
    return out


def sun_sprite(radius_px: float, brass: bool = False, seed: int = 1) -> np.ndarray:
    """Glowing Sun (or polished brass Sun sphere) sprite with corona, float RGBA."""
    r = max(2.0, float(radius_px))
    extent = r * 4.2
    size = int(np.ceil(extent * 2)) + 1
    yy, xx = np.mgrid[0:size, 0:size]
    c = (size - 1) / 2.0
    d = np.sqrt((xx - c) ** 2 + (yy - c) ** 2) / r
    out = np.zeros((size, size, 4), dtype=np.float32)
    disc = np.clip((1.0 - d) * r + 0.5, 0, 1)
    if brass:
        x = (xx - c) / r
        y = (yy - c) / r
        z = np.sqrt(np.clip(1 - x * x - y * y, 0, 1))
        ldir = np.array([-0.45, 0.5, 0.74])
        nd = np.clip(x * ldir[0] - y * ldir[1] + z * ldir[2], 0, 1)
        shade = 0.35 + 0.65 * nd
        spec = nd**24
        col = np.array([0.98, 0.78, 0.38]) * shade[..., None] + spec[..., None] * 0.6
        # granulation
        g = fbm(size, size, seed, octaves=3, scale=max(3.0, r * 0.35))
        col *= (0.94 + 0.12 * g[..., None])
    else:
        g = fbm(size, size, seed, octaves=4, scale=max(3.0, r * 0.25))
        limb = np.clip(1 - d * d, 0, 1) ** 0.35
        col = np.array([1.0, 0.86, 0.55]) * (0.75 + 0.35 * limb[..., None]) * (0.9 + 0.2 * g[..., None])
        col = col + 0.25
    out[..., :3] = col
    out[..., 3] = disc
    # corona
    corona = np.exp(-np.clip(d - 1.0, 0, None) * 1.9) * (d > 1.0) * (0.55 if not brass else 0.35)
    halo_col = np.array([1.0, 0.78, 0.42]) if not brass else np.array([1.0, 0.8, 0.45])
    a = np.maximum(disc, corona)
    rgb = np.where(disc[..., None] > 0.5, col, halo_col)
    out[..., :3] = rgb
    out[..., 3] = a
    return out


def ring_points(center: np.ndarray, radius: float, tilt_deg: float = 26.7, node_deg: float = 170.0,
                samples: int = 360) -> np.ndarray:
    """3D points of a ring around a planet (Saturn), tilted to its equator."""
    th = np.linspace(0, 2 * np.pi, samples + 1)
    pts = np.stack([np.cos(th) * radius, np.sin(th) * radius, np.zeros_like(th)], axis=-1)
    t, nd = np.radians(tilt_deg), np.radians(node_deg)
    rx = np.array([[1, 0, 0], [0, np.cos(t), -np.sin(t)], [0, np.sin(t), np.cos(t)]])
    rz = np.array([[np.cos(nd), -np.sin(nd), 0], [np.sin(nd), np.cos(nd), 0], [0, 0, 1]])
    return pts @ rx.T @ rz.T + np.asarray(center)


def shade_color(color: Color, k: float) -> Color:
    return mix((0.0, 0.0, 0.0), color, k) if k <= 1 else mix(color, (1.0, 1.0, 1.0), min(1.0, k - 1))
