"""Scene renderers for the six orrery presets."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from orrery3d.bodies import (
    EARTH,
    JUPITER,
    MARS,
    MERCURY,
    NEPTUNE,
    SATURN,
    URANUS,
    VENUS,
    Body,
    planet_sprite,
    ring_points,
    sun_sprite,
)
from orrery3d.camera import Camera
from orrery3d.canvas import Canvas, Color, fbm, hex_rgb, mix, starfield
from orrery3d.kepler import Orbit
from orrery3d.presets import Preset, with_overrides

TWO_PI = 2.0 * np.pi

BRASS = hex_rgb("#d8b36a")
BRASS_LIGHT = hex_rgb("#f4dfa6")
BRASS_DARK = hex_rgb("#7a5a2a")
OBSIDIAN = hex_rgb("#07080c")


@dataclass
class SceneOptions:
    preset: str = "inner-solar"
    width: int = 1280
    height: int = 720
    tilt: float | None = None
    azimuth: float | None = None
    trails: float = 1.0
    days: float | None = None
    speed: float = 1.0
    seed: int | None = None
    supersample: int = 2
    labels: bool = True


def _validate(opts: SceneOptions) -> None:
    if opts.width < 16 or opts.height < 16 or opts.width > 7680 or opts.height > 4320:
        raise ValueError("resolution must be between 16x16 and 7680x4320")
    for key in ("speed", "trails", "days", "tilt", "azimuth"):
        value = getattr(opts, key)
        if value is not None and not np.isfinite(value):
            raise ValueError(f"{key} must be finite")
    if opts.speed < 0:
        raise ValueError("speed must be non-negative")
    if opts.trails < 0:
        raise ValueError("trails must be non-negative")


# ---------------------------------------------------------------------------
# shared painting helpers
# ---------------------------------------------------------------------------


def space_background(c: Canvas, seed: int, tint: Color = (0.035, 0.04, 0.065), stars: float = 1.0,
                    nebula: float = 0.0) -> None:
    h, w = c.H, c.W
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    nx = (xx / w - 0.5) * 2
    ny = (yy / h - 0.5) * 2
    r = np.sqrt(nx * nx * 0.8 + ny * ny)
    base = np.asarray(tint, dtype=np.float32)
    grad = (1.0 - 0.75 * np.clip(r / 1.4, 0, 1) ** 1.3)[..., None]
    img = base * grad + np.array([0.004, 0.004, 0.008], dtype=np.float32)
    if nebula > 0:
        n = fbm(w, h, seed + 3, octaves=5, scale=w / 5)
        n2 = fbm(w, h, seed + 9, octaves=4, scale=w / 9)
        dust = np.clip(n - 0.45, 0, 1) ** 1.5
        col = np.stack([0.10 * n2, 0.08 * n, 0.20 * n2], axis=-1)
        img += dust[..., None] * col * nebula * 2.2
    sf = starfield(w, h, seed=seed, density=stars)
    img += sf * 0.9
    c.rgb[...] = img


def project(cam: Camera, pts: np.ndarray, c: Canvas) -> tuple[np.ndarray, np.ndarray]:
    xy, depth = cam.project(pts, c.W, c.H)
    return xy / c.ss, depth


def circle3d(radius: float, z: float = 0.0, samples: int = 360, center=(0.0, 0.0)) -> np.ndarray:
    th = np.linspace(0, TWO_PI, samples + 1)
    return np.stack([center[0] + radius * np.cos(th), center[1] + radius * np.sin(th),
                     np.full_like(th, z)], axis=-1)


def draw_orbit(c: Canvas, cam: Camera, orbit: Orbit, color: Color, width: float = 1.2,
               alpha: float = 0.85, glow: float = 0.0, samples: int = 900) -> None:
    xy, _ = project(cam, orbit.path(samples), c)
    if glow > 0:
        c.polyline(xy, color, width * 3.0, alpha * glow, additive=True)
    c.polyline(xy, color, width, alpha)


def draw_trail(c: Canvas, cam: Camera, positions: np.ndarray, color: Color, width: float,
               alpha: float = 0.9) -> None:
    if len(positions) < 2:
        return
    xy, _ = project(cam, positions, c)
    n = len(xy) - 1
    fade = np.linspace(0.0, 1.0, n) ** 1.6
    cols = np.tile(np.asarray(color), (n, 1))
    c.polyline(xy, color, width * 2.6, alpha * 0.25, additive=True, colors=cols, alphas=fade)
    c.polyline(xy, color, width, alpha, colors=cols, alphas=fade)


def trail_positions(orbit: Orbit, t: float, length_days: float, samples: int = 90) -> np.ndarray:
    ts = np.linspace(t - length_days, t, samples)
    return orbit.position(ts)


def px_per_unit(cam: Camera, c: Canvas, point) -> float:
    return cam.scale_at(np.asarray(point, dtype=np.float64), c.H) / c.ss


def draw_body(c: Canvas, cam: Camera, body: Body, pos: np.ndarray, radius_units: float,
              min_px: float = 3.0, seed: int = 0, ring_front: bool = True) -> tuple[float, float, float]:
    xy, depth = project(cam, pos.reshape(1, 3), c)
    x, y = float(xy[0, 0]), float(xy[0, 1])
    rpx = max(min_px, radius_units * px_per_unit(cam, c, pos)) * c.ss
    light = cam.light_direction_view(pos)
    if body.rings:
        _draw_saturn_rings(c, cam, pos, radius_units, back=True)
    sprite = planet_sprite(rpx, body, light, seed=seed)
    c.paste_rgba(sprite, x, y)
    if body.rings and ring_front:
        _draw_saturn_rings(c, cam, pos, radius_units, back=False)
    return x, y, rpx / c.ss


def _draw_saturn_rings(c: Canvas, cam: Camera, pos: np.ndarray, radius_units: float, back: bool) -> None:
    """Saturn's rings as filled annular bands, split into the halves behind/in front of the globe."""
    eye = cam.eye()
    to_cam = eye - pos
    to_cam /= np.linalg.norm(to_cam)
    bands = [(1.24, 1.53, 0.50, hex_rgb("#b9a276")), (1.53, 1.80, 0.92, hex_rgb("#efe0b6")),
             (1.80, 1.96, 0.85, hex_rgb("#dcc895")), (2.02, 2.28, 0.78, hex_rgb("#d3bd8a"))]
    samples = 180
    for r0, r1, a, col in bands:
        outer = ring_points(pos, radius_units * r1, samples=samples)
        inner = ring_points(pos, radius_units * r0, samples=samples)
        behind = (outer - pos) @ to_cam < 0
        oxy, _ = project(cam, outer, c)
        ixy, _ = project(cam, inner, c)
        i = 0
        while i < samples:
            if bool(behind[i]) != back:
                i += 1
                continue
            j = i
            while j < samples and bool(behind[j]) == back:
                j += 1
            idx = list(range(i, min(j + 1, samples + 1)))
            if len(idx) >= 2:
                poly = np.vstack([oxy[idx], ixy[idx][::-1]])
                c.polygon(poly, col, a)
            i = j


def draw_sun(c: Canvas, cam: Camera, radius_units: float, brass: bool, min_px: float = 8.0) -> tuple[float, float, float]:
    xy, _ = project(cam, np.zeros((1, 3)), c)
    x, y = float(xy[0, 0]), float(xy[0, 1])
    rpx = max(min_px, radius_units * px_per_unit(cam, c, np.zeros(3))) * c.ss
    c.radial_glow(x, y, rpx / c.ss * 7.0, (1.0, 0.62, 0.25), 0.22, power=2.6)
    c.radial_glow(x, y, rpx / c.ss * 2.6, (1.0, 0.8, 0.45), 0.55, power=2.0)
    c.paste_rgba(sun_sprite(rpx, brass=brass), x, y)
    return x, y, rpx / c.ss


def label(c: Canvas, x: float, y: float, text: str, size: float, color: Color = (0.93, 0.9, 0.82),
          anchor: str = "lm", tracking: float = 1.6, kind: str = "cinzel-regular") -> None:
    c.text(x, y, text.upper(), kind, size, color, anchor=anchor, tracking=tracking, shadow=1.0)


def radial_label(c: Canvas, cam: Camera, pos: np.ndarray, rpx: float, text: str, size: float,
                 color: Color, gap: float = 8.0, outward: bool = True, extra: float = 0.0) -> None:
    """Place a label beside a body, radially outward (or inward) from the Sun in screen space."""
    xy, _ = project(cam, np.stack([np.asarray(pos, dtype=float), np.zeros(3)]), c)
    d = xy[0] - xy[1]
    n = float(np.hypot(*d))
    if n < 1e-6:
        d = np.array([1.0, -0.4])
        n = float(np.hypot(*d))
    d = d / n
    if not outward:
        d = -d
    dist = rpx + gap + extra
    lx, ly = xy[0, 0] + d[0] * dist, xy[0, 1] + d[1] * dist
    if d[0] >= 0.25:
        anchor = "lm"
    elif d[0] <= -0.25:
        anchor = "rm"
    else:
        anchor = "mm"
        ly += (6.0 if d[1] > 0 else -6.0) * (c.height / 720.0)
    label(c, float(lx), float(ly), text, size, color, anchor=anchor)


def frame_caption(c: Canvas, p: Preset, color: Color = BRASS, sub_color: Color = (0.62, 0.64, 0.7)) -> None:
    s = c.height / 720.0
    label(c, 34 * s, 40 * s, p.title, 24 * s, color, anchor="lm", tracking=3.0 * s, kind="cinzel")
    c.text(34 * s, 68 * s, p.caption, "cormorant-italic", 19 * s, sub_color, anchor="lm")


def vignette(c: Canvas, strength: float = 0.45) -> None:
    h, w = c.H, c.W
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    nx = (xx / w - 0.5) * 2
    ny = (yy / h - 0.5) * 2
    r = np.sqrt(nx * nx + ny * ny)
    v = 1.0 - strength * np.clip((r - 0.55) / 0.9, 0, 1) ** 1.6
    c.rgb *= v[..., None]


# ---------------------------------------------------------------------------
# brass orrery plate
# ---------------------------------------------------------------------------

ZODIAC = ["Aries", "Taurus", "Gemini", "Cancer", "Leo", "Virgo", "Libra", "Scorpius",
          "Sagittarius", "Capricornus", "Aquarius", "Pisces"]


def brass_plate(c: Canvas, cam: Camera, radius: float, zodiac: bool = True, *, labels: bool = True) -> None:
    """Obsidian disc with engraved brass rings, degree ticks and a zodiac band."""
    s = c.height / 720.0
    outer = circle3d(radius, z=-0.012, samples=480)
    xy, _ = project(cam, outer, c)
    # drop shadow
    shadow = xy + np.array([0.0, 6.0])
    c.polygon(shadow, (0.0, 0.0, 0.0), 0.55)
    # obsidian face with subtle radial sheen
    c.polygon(xy, (0.045, 0.047, 0.06), 1.0)
    # brass rim
    for rr, w, col, a in ((radius, 5.0, BRASS_DARK, 1.0), (radius * 0.997, 3.2, BRASS, 1.0),
                          (radius * 0.992, 1.0, BRASS_LIGHT, 0.8)):
        p, _ = project(cam, circle3d(rr, z=-0.01, samples=480), c)
        c.polyline(p, col, w, a)
    rings = [0.965, 0.80] if zodiac else [0.965]
    for rr in rings:
        p, _ = project(cam, circle3d(radius * rr, z=-0.01, samples=480), c)
        c.polyline(p, BRASS, 1.3, 0.85)
    # degree ticks every 1°, longer every 5°, longest every 30° (batched in one layer)
    segs = []
    for deg in range(360):
        a = np.radians(deg)
        if deg % 30 == 0:
            inner, w, al = (0.80 if zodiac else 0.90), 1.6, 0.95
        elif deg % 5 == 0:
            inner, w, al = 0.925, 1.1, 0.85
        else:
            inner, w, al = (0.945 if zodiac else 0.95), 0.7, 0.6
        if zodiac and deg % 30 == 0:
            continue  # drawn as zodiac dividers below
        pts = np.array([[radius * inner * np.cos(a), radius * inner * np.sin(a), -0.01],
                        [radius * 0.965 * np.cos(a), radius * 0.965 * np.sin(a), -0.01]])
        q, _ = project(cam, pts, c)
        segs.append((q, BRASS, w * s, al))
    if zodiac:
        for k in range(12):
            a2 = np.radians(k * 30)
            seg = np.array([[radius * 0.80 * np.cos(a2), radius * 0.80 * np.sin(a2), -0.01],
                            [radius * 0.965 * np.cos(a2), radius * 0.965 * np.sin(a2), -0.01]])
            q, _ = project(cam, seg, c)
            segs.append((q, BRASS, 1.2 * s, 0.8))
    c.segments(segs)
    if zodiac and labels:
        for k, name in enumerate(ZODIAC):
            a = np.radians(k * 30 + 15)
            rr = radius * 0.882
            p, _ = project(cam, np.array([[rr * np.cos(a), rr * np.sin(a), -0.01]]), c)
            label(c, float(p[0, 0]), float(p[0, 1]), name, 12.5 * s, mix(BRASS, BRASS_LIGHT, 0.3),
                  anchor="mm", tracking=2.2 * s)


def brass_orbit(c: Canvas, cam: Camera, orbit: Orbit, width: float = 1.6, alpha: float = 0.95) -> None:
    xy, _ = project(cam, orbit.path(900), c)
    c.polyline(xy, BRASS_DARK, width + 1.4, alpha * 0.7)
    c.polyline(xy, BRASS_LIGHT, width, alpha)


def apsidal_line(c: Canvas, cam: Camera, orbit: Orbit, color: Color, alpha: float = 0.5) -> None:
    peri, apo = orbit.apsides()
    pts = np.linspace(peri, apo, 40)
    xy, _ = project(cam, pts, c)
    c.polyline(xy, color, 0.9, alpha, dash=(5.0, 4.0))
    for p in (peri, apo):
        q, _ = project(cam, p.reshape(1, 3), c)
        c.circle(float(q[0, 0]), float(q[0, 1]), 2.2, color, alpha + 0.2)


def moon_position(earth_pos: np.ndarray, t: float, radius: float, period: float = 27.3217,
                  incl_deg: float = 5.145, phase: float = 0.0) -> np.ndarray:
    a = TWO_PI * t / period + phase
    inc = np.radians(incl_deg)
    local = np.array([radius * np.cos(a), radius * np.sin(a) * np.cos(inc), radius * np.sin(a) * np.sin(inc)])
    return earth_pos + local


def draw_moon_orbit(c: Canvas, cam: Camera, earth_pos: np.ndarray, radius: float, color: Color,
                    alpha: float = 0.6) -> None:
    pts = np.stack([moon_position(earth_pos, d, radius) for d in np.linspace(0, 27.3217, 120)])
    xy, _ = project(cam, pts, c)
    c.polyline(xy, color, 0.8, alpha)


# ---------------------------------------------------------------------------
# presets
# ---------------------------------------------------------------------------


def _camera(p: Preset, fov: float = 30.0) -> Camera:
    return Camera(azimuth=p.azimuth, tilt=p.tilt, fov=fov)


def _time(p: Preset, opts: SceneOptions, t: float, duration: float | None, still: bool) -> float:
    base = p.still_days if opts.days is None else opts.days
    if still or duration is None:
        return base
    return base + t * opts.speed * (p.span_days / duration if duration > 0 else 0.0)


def scene_progress(p: Preset, opts: SceneOptions, t: float, duration: float | None, still: bool) -> float:
    """Map a diagram to [0, 1], retaining the exact endpoint and a frozen start."""
    if still or duration is None:
        return p.still_days if opts.days is None else opts.days
    start = 0.0 if opts.days is None else opts.days
    progress = start + t / duration * opts.speed
    return progress if progress <= 1 else progress % 1.0


def render_inner(c: Canvas, p: Preset, opts: SceneOptions, t: float, duration: float | None, still: bool) -> None:
    seed = 5 if opts.seed is None else opts.seed
    space_background(c, seed, tint=(0.03, 0.032, 0.05), stars=0.9)
    cam = _camera(p, fov=30.0)
    plate_r = 2.25
    cam.fit(circle3d(plate_r * 1.02, samples=180), c.W, c.H, margin=0.93)
    brass_plate(c, cam, plate_r, zodiac=True, labels=opts.labels)
    bodies = [MERCURY, VENUS, EARTH, MARS]
    scale = 1.0
    s = c.height / 720.0
    for b in bodies:
        brass_orbit(c, cam, b.orbit, width=1.5 * s)
    apsidal_line(c, cam, MERCURY.orbit, BRASS, 0.45)
    apsidal_line(c, cam, MARS.orbit, BRASS, 0.35)
    day = _time(p, opts, t, duration, still)
    # brass radial arms from the Sun to each planet (orrery rods)
    items = []
    for b in bodies:
        pos = b.orbit.position(day) * scale
        items.append((b, pos))
    for _b, pos in items:
        xy, _ = project(cam, np.stack([np.zeros(3), pos * np.array([1, 1, 0])]), c)
        c.polyline(xy, BRASS, 1.6 * s, 0.55)
    draw_sun(c, cam, 0.085, brass=True, min_px=12 * s)
    trail_len = 30.0 * opts.trails
    draw_items = []
    for b, pos in items:
        if trail_len > 0:
            trail = trail_positions(b.orbit, day, trail_len * (b.orbit.period / 365.25) ** 0.5)
            col = mix(b.color, (1, 1, 1), 0.35)
            draw_trail(c, cam, trail, col, 2.4 * s, 0.85)
        draw_items.append((float(cam.view(pos.reshape(1, 3))[0, 2]), b, pos))
    for _, b, pos in sorted(draw_items, key=lambda q: -q[0]):
        if b.moons:
            mr = b.moons[0][1]
            draw_moon_orbit(c, cam, pos, mr, (0.75, 0.75, 0.78), 0.55)
        x, y, rpx = draw_body(c, cam, b, pos, b.radius, min_px=4.0 * s, seed=len(b.name) * 7)
        if b.moons:
            mpos = moon_position(pos, day, b.moons[0][1])
            moon = Body("Moon", b.orbit, 0.016, b.moons[0][3], "moon")
            mx, my, _ = draw_body(c, cam, moon, mpos, moon.radius, min_px=2.0 * s)
        if opts.labels:
            radial_label(c, cam, pos, rpx, b.name, 15 * s, (0.95, 0.9, 0.78), gap=8 * s,
                         extra=(rpx * 0.9 if b.moons else 0.0))
    if opts.labels:
        sx, sy = project(cam, np.zeros((1, 3)), c)[0][0]
        label(c, sx, sy + 30 * s, "Sol", 13 * s, BRASS_LIGHT, anchor="mm", tracking=3 * s)
        frame_caption(c, p)
        c.text(c.width - 34 * s, c.height - 30 * s, f"day {day:,.0f}", "mono", 13 * s,
               (0.62, 0.58, 0.48), anchor="rm")
    vignette(c, 0.5)


def render_outer(c: Canvas, p: Preset, opts: SceneOptions, t: float, duration: float | None, still: bool) -> None:
    seed = 12 if opts.seed is None else opts.seed
    space_background(c, seed, tint=(0.025, 0.03, 0.055), stars=1.1, nebula=0.7)
    cam = _camera(p, fov=30.0)
    belt_outer = 46.0
    cam.fit(circle3d(belt_outer * 1.02, samples=180), c.W, c.H, margin=0.95)
    s = c.height / 720.0
    rng = np.random.default_rng(seed + 1)
    # Kuiper belt dust: particles between 34 and 46 AU, slowly orbiting
    day = _time(p, opts, t, duration, still)
    n = 5200
    rr = 34.0 + 12.0 * rng.random(n) ** 0.8
    ang = rng.uniform(0, TWO_PI, n)
    periods = 365.25 * rr**1.5
    ang = ang + TWO_PI * day / periods
    zz = rng.normal(0, 0.9, n) * (rr / 40.0)
    pts = np.stack([rr * np.cos(ang), rr * np.sin(ang), zz], axis=-1)
    xy, depth = project(cam, pts, c)
    bright = rng.power(2.0, n)
    cols = np.stack([mix((0.55, 0.62, 0.78), (0.9, 0.92, 1.0), float(b)) for b in bright])
    c.dots(xy, (0.5 + 1.1 * bright) * s, cols, 0.25 + 0.6 * bright, additive=True)
    for edge in (34.0, 46.0):
        q, _ = project(cam, circle3d(edge, samples=480), c)
        c.polyline(q, (0.45, 0.52, 0.7), 0.7 * s, 0.25, dash=(3, 6))
    bodies = [JUPITER, SATURN, URANUS, NEPTUNE]
    orbit_cols = {
        "Jupiter": hex_rgb("#d9b58a"),
        "Saturn": hex_rgb("#e6d3a0"),
        "Uranus": hex_rgb("#9fd6dc"),
        "Neptune": hex_rgb("#6f8fe0"),
    }
    for b in bodies:
        draw_orbit(c, cam, b.orbit, orbit_cols[b.name], 1.1 * s, 0.55, glow=0.25)
    draw_sun(c, cam, 0.9, brass=False, min_px=7 * s)
    items = []
    for b in bodies:
        pos = b.orbit.position(day)
        items.append((float(cam.view(pos.reshape(1, 3))[0, 2]), b, pos))
    for _, b, _pos in sorted(items, key=lambda q: -q[0]):
        if opts.trails > 0:
            trail = trail_positions(b.orbit, day, 0.10 * b.orbit.period * opts.trails)
            draw_trail(c, cam, trail, mix(orbit_cols[b.name], (1, 1, 1), 0.3), 2.6 * s, 0.9)
    for _, b, pos in sorted(items, key=lambda q: -q[0]):
        x, y, rpx = draw_body(c, cam, b, pos, b.radius, min_px=5 * s, seed=len(b.name))
        if opts.labels:
            radial_label(c, cam, pos, rpx, b.name, 15 * s, mix(orbit_cols[b.name], (1, 1, 1), 0.4), gap=8 * s,
                         extra=(rpx * 1.5 if b.rings else 0.0))
    if opts.labels:
        frame_caption(c, p, color=hex_rgb("#c9d6f2"))
        kp, _ = project(cam, np.array([[0.0, -40.0, 0.0]]), c)
        label(c, float(kp[0, 0]), float(kp[0, 1]), "Kuiper belt", 13 * s, (0.6, 0.66, 0.82), anchor="mm", tracking=3 * s)
        c.text(c.width - 34 * s, c.height - 30 * s, f"day {day:,.0f}", "mono", 13 * s,
               (0.55, 0.58, 0.68), anchor="rm")
    vignette(c, 0.5)


def _scenes() -> dict:
    from orrery3d import scenes_extra

    return {
        "inner": render_inner,
        "outer": render_outer,
        "retrograde": scenes_extra.render_retrograde,
        "eclipse": scenes_extra.render_eclipse,
        "halley": scenes_extra.render_halley,
        "ptolemaic": scenes_extra.render_ptolemaic,
    }


SCENES = _scenes()


def render_frame(opts: SceneOptions, t: float = 0.0, duration: float | None = None,
                 still: bool = True) -> np.ndarray:
    """Render one frame as uint8 RGB. ``t`` is animation time in seconds."""
    _validate(opts)
    p = with_overrides(opts.preset, tilt=opts.tilt, azimuth=opts.azimuth)
    if p.scene not in ("inner", "outer") and opts.days is not None and not 0 <= opts.days <= 1:
        raise ValueError(f"{p.name} uses progress between 0 and 1 for --days")
    if not np.isfinite(t) or t < 0 or (duration is not None and (not np.isfinite(duration) or duration <= 0)):
        raise ValueError("time must be finite and non-negative, duration finite and positive")
    c = Canvas(opts.width, opts.height, ss=opts.supersample)
    fn = SCENES[p.scene]
    fn(c, p, opts, t, duration, still)
    return c.finish()
