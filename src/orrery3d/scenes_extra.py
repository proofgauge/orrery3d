"""Retrograde, eclipse, comet and Ptolemaic scenes."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from orrery3d.bodies import EARTH, HALLEY, MARS, Body, planet_sprite
from orrery3d.canvas import Canvas, Color, fbm, hex_rgb, mix
from orrery3d.observations import (
    EVENTS,
    RETRO_END,
    RETRO_START,
    RETRO_STATION_1,
    RETRO_STATION_2,
    MarsObservation,
    mars_observations,
    observe_mars,
    sky_coordinates,
)
from orrery3d.observations import RETRO_OPPOSITION as RETRO_OPPOSITION
from orrery3d.observations import apparent_track as apparent_track
from orrery3d.observations import geocentric_mars as geocentric_mars
from orrery3d.presets import Preset
from orrery3d.render import (
    BRASS,
    BRASS_LIGHT,
    SceneOptions,
    _camera,
    circle3d,
    frame_caption,
    label,
    project,
    scene_progress,
    space_background,
    vignette,
)

TWO_PI = 2.0 * np.pi


def _s(c: Canvas) -> float:
    return c.height / 720.0


# ---------------------------------------------------------------------------
# Mars retrograde
# ---------------------------------------------------------------------------


def render_retrograde(c: Canvas, p: Preset, opts: SceneOptions, t: float, duration: float | None,
                      still: bool) -> None:
    seed = 21 if opts.seed is None else opts.seed
    space_background(c, seed, tint=(0.022, 0.026, 0.05), stars=1.2, nebula=0.5)
    s = _s(c)
    w, h = c.width, c.height

    now = observe_mars(scene_progress(p, opts, t, duration, still))
    day = now.day_j2000

    # ---- left: heliocentric view with sight lines ------------------------------
    left_w = int(w * 0.60)
    cam = _camera(p, fov=30.0)
    # fit to the left panel by temporarily projecting with panel size
    cam.fit(circle3d(MARS.orbit.aphelion * 1.08, samples=120), left_w * c.ss, c.H, margin=0.86)

    def proj(pts):
        xy, d = cam.project(np.atleast_2d(pts), left_w * c.ss, c.H)
        return xy / c.ss

    earth_col = hex_rgb("#6aa6ff")
    mars_col = hex_rgb("#e0764c")
    for orbit, col in ((EARTH.orbit, earth_col), (MARS.orbit, mars_col)):
        xy = proj(orbit.path(900))
        c.polyline(xy, col, 3.2 * s, 0.12, additive=True)
        c.polyline(xy, col, 1.2 * s, 0.8)
    from orrery3d.bodies import sun_sprite

    sxy = proj(np.zeros(3))
    sun_r = 8 * s
    c.radial_glow(float(sxy[0, 0]), float(sxy[0, 1]), sun_r * 7.0, (1.0, 0.62, 0.25), 0.22, power=2.6)
    c.radial_glow(float(sxy[0, 0]), float(sxy[0, 1]), sun_r * 2.6, (1.0, 0.8, 0.45), 0.55, power=2.0)
    c.paste_rgba(sun_sprite(sun_r * c.ss), float(sxy[0, 0]), float(sxy[0, 1]))

    # Historical sight lines and the current Earth-to-Mars direction.
    ts_lines = np.linspace(RETRO_START, RETRO_END, 17)
    for tl in [*ts_lines[ts_lines < day - 1e-8], day]:
        e = EARTH.orbit.position(tl)
        m = MARS.orbit.position(tl)
        end = m + 0.42 * (m - e) / np.linalg.norm(m - e)
        retro = RETRO_STATION_1 <= tl <= RETRO_STATION_2
        col = hex_rgb("#ffb25a") if retro else hex_rgb("#9fb4d8")
        live = tl == day
        c.polyline(proj(np.stack([e, end])), col, (2.1 if live else 0.9) * s, 1.0 if live else 0.48)
        x, y = proj(m)[0]
        c.circle(x, y, 2.0 * s, col, 0.9)

    # planet trails
    if opts.trails > 0:
        for orbit, col in ((EARTH.orbit, earth_col), (MARS.orbit, mars_col)):
            tt = np.linspace(max(RETRO_START, day - 45 * opts.trails), day, 60)
            xy = proj(orbit.position(tt))
            n = len(xy) - 1
            fade = np.linspace(0, 1, n) ** 1.5
            c.polyline(xy, mix(col, (1, 1, 1), 0.3), 2.6 * s, 0.9, alphas=fade)

    e_pos = EARTH.orbit.position(day)
    m_pos = MARS.orbit.position(day)
    earth_body = Body("Earth", EARTH.orbit, 0.055, EARTH.color, "earth", EARTH.accent)
    mars_body = Body("Mars", MARS.orbit, 0.05, MARS.color, "rocky", MARS.accent)
    for body, pos, name, col in ((mars_body, m_pos, "Mars", mars_col), (earth_body, e_pos, "Earth", earth_col)):
        xy = proj(pos)
        x, y = float(xy[0, 0]), float(xy[0, 1])
        rpx = max(5.0 * s, body.radius * cam.scale_at(pos, c.H) / c.ss)
        light = cam.light_direction_view(pos)
        c.paste_rgba(planet_sprite(rpx * c.ss, body, light, seed=3), x, y)
        if opts.labels:
            label(c, x + rpx + 8 * s, y - rpx - 4 * s, name, 15 * s, mix(col, (1, 1, 1), 0.4))
    if opts.labels:
        sxy = proj(np.zeros(3))
        label(c, float(sxy[0, 0]), float(sxy[0, 1]) + 26 * s, "Sun", 12 * s, hex_rgb("#ffd58a"), anchor="mm")

    # Show exactly the same measurement in the orbital diagram and the chart.
    _mars_chart(c, left_w, now, opts.labels)
    if opts.labels:
        frame_caption(c, p, color=hex_rgb("#f0c58a"))
        c.text(left_w / 2, h - 30 * s, f"J2000 + {day:.2f} d  ·  {now.motion.upper()}", "mono", 16 * s,
               (0.92, 0.83, 0.71), anchor="mm")
    vignette(c, 0.45)


def _mars_chart(c: Canvas, left_w: int, now: MarsObservation, labels: bool) -> None:
    """Equal-scale sky chart, including the exact day and all four event samples."""
    s = _s(c)
    x0, x1 = left_w + 6 * s, c.width - 26 * s
    width = x1 - x0
    u = min(s, width / 460)
    cx = (x0 + x1) / 2
    y0, y1 = 70 * s, 666 * s
    amber, neutral, muted = hex_rgb("#ffca81"), hex_rgb("#efe7d6"), hex_rgb("#aebbd0")
    c.polygon(np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]), (0.02, 0.025, 0.05),
              0.86, outline=(0.35, 0.32, 0.24), outline_width=s)

    ts = np.union1d(np.linspace(RETRO_START, RETRO_END, 420), [*EVENTS, now.day_j2000])
    lon, lat = sky_coordinates(ts)
    lon0, lat0 = (lon.min() + lon.max()) / 2, (lat.min() + lat.max()) / 2
    factor = np.cos(np.radians(lat0))
    scale = min(width * 0.84 / (np.ptp(lon) * factor), 105 * s / np.ptp(lat))
    px = cx - (lon - lon0) * factor * scale
    py = 287 * s - (lat - lat0) * scale
    sky = np.column_stack([px, py])
    grid = []
    for longitude in range(30, 66, 5):
        gx = cx - (longitude - lon0) * factor * scale
        if x0 + 16 * u < gx < x1 - 16 * u:
            grid.append((np.array([[gx, 184 * s], [gx, 390 * s]]), muted, 0.6 * s, 0.30))
            if labels:
                c.text(gx, 404 * s, f"{longitude}°", "mono", 13 * u, muted, anchor="mm")
    for latitude in range(-6, 7, 2):
        gy = 287 * s - (latitude - lat0) * scale
        if 185 * s < gy < 388 * s:
            grid.append((np.array([[x0 + 5 * u, gy], [x1 - 5 * u, gy]]), muted, 0.6 * s, 0.26))
    c.segments(grid)

    c.polyline(sky, muted, 1.5 * s, 0.6, dash=(4 * s, 4 * s))
    current = int(np.searchsorted(ts, now.day_j2000))
    if current:
        pts = sky[:current + 1]
        mid = (ts[:current] + ts[1:current + 1]) / 2
        retro = (mid >= RETRO_STATION_1) & (mid <= RETRO_STATION_2)
        colors = np.where(retro[:, None], hex_rgb("#ff954d"), neutral)
        c.polyline(pts, amber, 6.0 * s, 0.18, additive=True)
        c.polyline(pts, neutral, 2.4 * s, colors=colors)
    mx, my = sky[current]
    c.radial_glow(mx, my, 22 * s, (1.0, 0.55, 0.3), 0.65, power=2.0)
    c.circle(mx, my, 6.5 * s, MARS.color, outline=neutral, outline_width=1.4 * s)
    if not labels:
        return

    label(c, cx, 99 * s, "Mars from Earth", 18 * u, amber, anchor="mm", tracking=2.2 * u)
    c.text(cx, 132 * s, f"Lon {now.longitude_deg:.2f}°   Lat {now.latitude_deg:+.2f}°   {now.distance_au:.4f} AU",
           "mono", 16 * u, neutral, anchor="mm")
    rate = 0.0 if now.motion == "stationary" else now.longitude_rate_deg_day
    c.text(cx, 159 * s, f"Longitude rate {rate:+.3f}°/day",
           "mono", 15 * u, amber, anchor="mm")
    c.text(cx, 433 * s, "Ecliptic longitude  ·  east left, north up", "cormorant-italic", 18 * u,
           neutral, anchor="mm")
    c.polyline(np.array([[x0 + 20 * u, 458 * s], [x1 - 20 * u, 458 * s]]), amber, s, 0.4)
    cols = (x0 + 0.05 * width, x0 + 0.68 * width, x0 + 0.95 * width)

    def row(y, text, color):
        for x, value, anchor in zip(cols, text, ("lm", "rm", "rm"), strict=True):
            c.text(x, y * s, value, "mono", 16 * u, color, anchor=anchor)

    row(483, ("EVENT", "J2000 + d", "RANGE AU"), muted)
    names = ("Station I", "Closest approach", "Opposition", "Station II")
    for n, (event, name, side) in enumerate(zip(
            mars_observations(events_only=True), names, (1, 1, -1, -1), strict=True), 1):
        x, y = sky[np.searchsorted(ts, event.day_j2000)]
        color = amber if event.day_j2000 <= now.day_j2000 + 1e-9 else muted
        c.polyline(np.array([[x, y + side * 6 * s], [x, y + side * 35 * s]]), color, s, 0.75)
        c.circle(x, y, 4 * s, color, 0.0, outline=color, outline_width=s)
        c.text(x, y + side * 47 * s, str(n), "mono", 16 * u, color, anchor="mm")
        row(486 + 36 * n, (f"{n} {name}", f"{event.day_j2000:.2f}", f"{event.distance_au:.4f}"), color)


# ---------------------------------------------------------------------------
# Solar eclipse
# ---------------------------------------------------------------------------

# Deliberately exaggerated radii and compressed separations in display units.
ECL_SUN_X = -5.6
ECL_SUN_R = 1.55
ECL_MOON_R = 0.66
ECL_EARTH_X = 4.6
ECL_EARTH_R = 1.0
OBSERVER_X = ECL_EARTH_X - ECL_EARTH_R


@dataclass(frozen=True)
class EclipseView:
    """Schematic angular geometry in radians at a marked point on Earth's day side."""

    moon_y: float
    sun_radius: float
    moon_radius: float
    offset: float
    phase: str


def eclipse_view(progress: float) -> EclipseView:
    if not 0 <= progress <= 1:
        raise ValueError("eclipse progress must be between 0 and 1")
    moon_y = (0.5 - progress) * 3.2
    sun_radius = np.arcsin(ECL_SUN_R / (OBSERVER_X - ECL_SUN_X))
    moon_radius = np.arcsin(ECL_MOON_R / np.hypot(OBSERVER_X, moon_y))
    offset = np.arctan2(moon_y, OBSERVER_X)
    if abs(offset) >= sun_radius + moon_radius:
        phase = "before contact" if progress < 0.5 else "after contact"
    elif abs(offset) <= moon_radius - sun_radius:
        phase = "totality"
    elif abs(offset) <= sun_radius - moon_radius:
        phase = "annular eclipse"
    else:
        phase = "partial eclipse"
    return EclipseView(moon_y, sun_radius, moon_radius, offset, phase)


def common_tangent_points(c1: np.ndarray, r1: float, c2: np.ndarray, r2: float, internal: bool):
    """Common tangent points of two circles in 2D.

    Returns two pairs ((p1, p2), (q1, q2)). External tangents if ``internal`` is False,
    crossing (internal) tangents otherwise.
    """
    c1 = np.asarray(c1, dtype=float)
    c2 = np.asarray(c2, dtype=float)
    d = c2 - c1
    dist = float(np.linalg.norm(d))
    if not (r1 > 0 and r2 > 0 and np.isfinite([dist, r1, r2]).all()):
        raise ValueError("radii and center separation must be finite with positive radii")
    if dist <= (r1 + r2 if internal else abs(r1 - r2)):
        raise ValueError("the circles do not have two distinct common tangents of this kind")
    u = d / dist
    n = np.array([-u[1], u[0]])
    rr = r2 if not internal else -r2
    # tangent direction angle offset
    k = (r1 - rr) / dist
    k = float(np.clip(k, -1.0, 1.0))
    h = np.sqrt(max(0.0, 1.0 - k * k))
    pairs = []
    for sgn in (1.0, -1.0):
        normal = k * u + sgn * h * n
        p1 = c1 + r1 * normal
        p2 = c2 + rr * normal
        pairs.append((p1, p2))
    return pairs


def _line_intersect(p1, p2, p3, p4):
    d1 = p2 - p1
    d2 = p4 - p3
    den = d1[0] * d2[1] - d1[1] * d2[0]
    if abs(den) < 1e-12:
        return None
    t = ((p3[0] - p1[0]) * d2[1] - (p3[1] - p1[1]) * d2[0]) / den
    return p1 + t * d1


def render_eclipse(c: Canvas, p: Preset, opts: SceneOptions, t: float, duration: float | None,
                   still: bool) -> None:
    seed = 33 if opts.seed is None else opts.seed
    space_background(c, seed, tint=(0.018, 0.02, 0.04), stars=1.2, nebula=0.35)
    s = _s(c)
    w, h = c.width, c.height

    view = eclipse_view(scene_progress(p, opts, t, duration, still))

    # layout: geometry diagram on the left ~70%
    view_w = w * 0.70
    # world -> screen
    x_min, x_max = ECL_SUN_X - ECL_SUN_R * 1.35, ECL_EARTH_X + ECL_EARTH_R * 1.6
    # Keep a single scale on both axes so projected rays still touch the round limbs.
    scale = min(view_w * 0.90 / (x_max - x_min), h / 13)
    ox = view_w / 2 - (x_min + x_max) / 2 * scale
    oy = h * 0.55

    def scr(pt):
        pt = np.asarray(pt, dtype=float)
        x = ox + pt[..., 0] * scale
        y = oy - pt[..., 1] * scale
        return np.stack([x, y], axis=-1)

    sun_c = np.array([ECL_SUN_X, 0.0])
    moon_c = np.array([0.0, view.moon_y])
    earth_c = np.array([ECL_EARTH_X, 0.0])

    # axis line
    axis = scr(np.array([[ECL_SUN_X - ECL_SUN_R * 1.2, 0.0], [ECL_EARTH_X + ECL_EARTH_R * 1.5, 0.0]]))
    c.polyline(axis, (0.55, 0.5, 0.4), 0.8 * s, 0.45, dash=(6 * s, 5 * s))

    # Umbra boundaries are the external (non-crossing) tangents: they converge to the apex
    # behind the Moon. Penumbra boundaries are the crossing tangents, which diverge.
    pen_rays = common_tangent_points(sun_c, ECL_SUN_R, moon_c, ECL_MOON_R, internal=True)
    umb_rays = common_tangent_points(sun_c, ECL_SUN_R, moon_c, ECL_MOON_R, internal=False)
    far_x = ECL_EARTH_X + ECL_EARTH_R * 1.5

    def extend(p1, p2, x_to):
        d = p2 - p1
        if abs(d[0]) < 1e-9:
            return p2
        tt = (x_to - p1[0]) / d[0]
        return p1 + tt * d

    # orient each tangent so the second point is the one on the Moon
    pen_lines = [(a, extend(a, b, far_x)) for a, b in pen_rays]
    pen_moon = [b for a, b in pen_rays]
    umb_moon = [b for a, b in umb_rays]
    apex = _line_intersect(umb_rays[0][0], umb_rays[0][1], umb_rays[1][0], umb_rays[1][1])

    # penumbra: between the diverging boundaries, from the Moon to the far side, minus the umbra
    top_p = max(pen_lines, key=lambda q: q[1][1])
    bot_p = min(pen_lines, key=lambda q: q[1][1])
    pm = sorted(pen_moon, key=lambda q: -q[1])
    pe = [top_p[1], bot_p[1]]
    _gradient_quad(c, scr(np.array([pm[0], pe[0], pe[1], pm[1]])), hex_rgb("#9a7c46"), 0.36, 0.06)
    del top_p, bot_p
    umb_ext = [(a, extend(a, b, far_x)) for a, b in umb_rays]
    if apex is not None and apex[0] > moon_c[0]:
        # umbra cone from the Moon's limb to the apex
        c.polygon(scr(np.array([umb_moon[0], apex, umb_moon[1]])), (0.0, 0.0, 0.0), 0.88)
        if apex[0] < far_x:
            # antumbra: the diverging continuation beyond the apex
            a0, a1 = umb_ext
            ends = sorted([a0[1], a1[1]], key=lambda q: q[1])
            c.polygon(scr(np.array([apex, ends[1], ends[0]])), hex_rgb("#3a3020"), 0.35)
    else:
        c.polygon(scr(np.array([umb_moon[0], umb_ext[0][1], umb_ext[1][1], umb_moon[1]])), (0.0, 0.0, 0.0), 0.85)

    # light rays from the Sun limb: fan of rays
    for a, b in pen_lines:
        c.polyline(scr(np.array([a, b])), hex_rgb("#f2c46a"), 1.1 * s, 0.75)
    for a, b in umb_ext:
        c.polyline(scr(np.array([a, b])), hex_rgb("#e0aa58"), 0.9 * s, 0.6, dash=(5 * s, 4 * s))
    # sunlight rays emanating from Sun toward the left/up for atmosphere
    sc = scr(sun_c)
    sun_rpx = ECL_SUN_R * scale

    # Sun
    from orrery3d.bodies import sun_sprite

    c.radial_glow(float(sc[0]), float(sc[1]), sun_rpx * 2.8, (1.0, 0.6, 0.22), 0.35, power=2.4)
    c.paste_rgba(sun_sprite(sun_rpx * c.ss), float(sc[0]), float(sc[1]))

    # Moon (dark sphere lit from the left)
    mc = scr(moon_c)
    moon_rpx = ECL_MOON_R * scale
    moon_body = Body("Moon", EARTH.orbit, 1.0, hex_rgb("#8d8a84"), "moon")
    c.paste_rgba(planet_sprite(moon_rpx * c.ss, moon_body, np.array([-0.95, 0.1, 0.3])), float(mc[0]), float(mc[1]))

    # Earth and the surface observer used by the inset.
    ec = scr(earth_c)
    earth_rpx = ECL_EARTH_R * scale
    earth_body = Body("Earth", EARTH.orbit, 1.0, EARTH.color, "earth", EARTH.accent)
    sprite = planet_sprite(earth_rpx * c.ss, earth_body, np.array([-0.9, 0.15, 0.42]), seed=4)
    c.paste_rgba(sprite, float(ec[0]), float(ec[1]))

    observer = scr(np.array([OBSERVER_X, 0.0]))
    c.circle(*observer, 4.0 * s, hex_rgb("#ffc566"), outline=(1, 1, 1), outline_width=s)

    # Schematic vertical path through the solar axis.
    path = np.array([[0.0, 1.8], [0.0, -1.8]])
    c.polyline(scr(path), (0.6, 0.62, 0.7), 0.7 * s, 0.35, dash=(3 * s, 4 * s))
    for sgn in (1, -1):
        arr = np.array([[-0.08, sgn * 1.67], [0.0, sgn * 1.8], [0.08, sgn * 1.67]])
        c.polyline(scr(arr), (0.6, 0.62, 0.7), 0.8 * s, 0.45)

    if opts.labels:
        label(c, float(sc[0]), float(sc[1]) + sun_rpx + 58 * s, "Sun", 16 * s, hex_rgb("#ffd58a"),
              anchor="mm", tracking=3 * s)
        label(c, float(mc[0]) + moon_rpx + 10 * s, float(mc[1]) - moon_rpx - 4 * s, "Moon", 14 * s,
              (0.85, 0.85, 0.88), anchor="lm", tracking=2.5 * s)
        label(c, float(ec[0]), float(ec[1]) + earth_rpx + 26 * s, "Earth", 15 * s, hex_rgb("#9cc4ff"),
              anchor="mm", tracking=2.5 * s)
        um = scr(moon_c + 0.32 * (moon_c - sun_c))
        label(c, *um, "Umbra", 13 * s, hex_rgb("#dfd6bd"), anchor="mm", tracking=1.5 * s)
        # Place the penumbra label between the near and far tangent on the less crowded side.
        side = 1 if view.moon_y < 0 else -1
        rays = [sorted(extend(a, b, 2.15)[1] for a, b in pair) for pair in (umb_rays, pen_rays)]
        pen_y = sum(ray[1 if side == 1 else 0] for ray in rays) / 2
        label(c, *scr(np.array([2.15, pen_y])), "Penumbra", 13 * s, hex_rgb("#d9b878"), anchor="mm", tracking=s)
        c.text(view_w / 2, h - 32 * s, "Surface observer marked in gold", "mono", 15 * s, hex_rgb("#dfd6bd"), anchor="mm")
        frame_caption(c, p, color=hex_rgb("#f1d39a"))

    # ---- diamond ring inset --------------------------------------------------
    ir = min(w, h) * 0.20
    icx = w - ir - 40 * s
    icy = h * 0.40
    _eclipse_inset(c, icx, icy, ir, view, s)
    if opts.labels:
        label(c, icx, icy + ir * 1.18 + 32 * s, view.phase, 16 * s, hex_rgb("#f1d39a"), anchor="mm",
              tracking=1.7 * s)
        c.text(icx, icy + ir * 1.18 + 65 * s, "Observer's view", "cormorant-italic", 21 * s,
               hex_rgb("#d4d9e6"), anchor="mm")
    vignette(c, 0.5)


def _gradient_quad(c: Canvas, quad: np.ndarray, color: Color, a0: float, a1: float) -> None:
    """Fill a quad whose alpha fades linearly from edge quad[0]-quad[3] to edge quad[1]-quad[2]."""
    from PIL import Image, ImageDraw

    q = np.asarray(quad, dtype=float) * c.ss
    if not np.all(np.isfinite(q)):
        return
    mask = Image.new("L", (c.W, c.H), 0)
    ImageDraw.Draw(mask).polygon([tuple(v) for v in q], fill=255)
    m = np.asarray(mask, dtype=np.float32) / 255.0
    x0, x1 = float(q[[0, 3], 0].mean()), float(q[[1, 2], 0].mean())
    xs = np.arange(c.W, dtype=np.float32)
    f = np.clip((xs - x0) / max(x1 - x0, 1e-6), 0, 1)
    alpha = m * (a0 + (a1 - a0) * f)[None, :]
    c.rgb = c.rgb * (1 - alpha[..., None]) + np.asarray(color, dtype=np.float32) * alpha[..., None]


def _eclipse_inset(c: Canvas, cx: float, cy: float, r: float, view: EclipseView, s: float) -> None:
    """Use the same angular disk sizes and separation as the contact test."""
    ss = c.ss
    size = int((r * 1.25) * 2 * ss) + 2
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    cc = (size - 1) / 2.0
    x = (xx - cc) / (r * ss)
    y = (yy - cc) / (r * ss)
    d = np.sqrt(x * x + y * y)
    th = np.arctan2(y, x)
    sun_r = 0.50
    moon_r = sun_r * view.moon_radius / view.sun_radius
    moon_y = -sun_r * view.offset / view.sun_radius
    # corona: radial streamers
    streamers = (0.55 + 0.45 * np.sin(th * 7.0 + 0.6) * np.sin(th * 3.0 - 1.1))
    streamers += 0.25 * np.sin(th * 13.0 + 2.0)
    streamers = np.clip(streamers, 0.15, 1.3)
    base = np.clip((d - sun_r) / 0.7, 0, None)
    corona = np.exp(-base * (2.2 / streamers)) * (d > sun_r * 0.98)
    inner = np.exp(-base * 7.0) * (d > sun_r * 0.98)
    rgb = np.zeros((size, size, 3), dtype=np.float32)
    rgb += corona[..., None] * np.array([0.82, 0.86, 0.95], dtype=np.float32) * 0.75
    rgb += inner[..., None] * np.array([1.0, 0.97, 0.9], dtype=np.float32) * 0.9
    # The solar disk and corona stay fixed while the foreground Moon moves.
    rgb *= np.exp(-abs(moon_y) * 7.0)
    disk = np.clip((sun_r - d) * r * ss + 0.5, 0, 1)
    rgb += disk[..., None] * np.array([3.0, 1.6, 0.5])
    moon_distance = np.hypot(x, y - moon_y)
    moon = np.clip((moon_r - moon_distance) * r * ss + 0.5, 0, 1)
    rgb = rgb * (1 - moon[..., None]) + np.array([0.012, 0.012, 0.016]) * moon[..., None]
    # A stylized diamond ring appears briefly at the last exposed solar limb.
    ang = np.copysign(np.pi / 2, -moon_y)
    bx, by = sun_r * np.cos(ang), sun_r * np.sin(ang)
    bd = np.sqrt((x - bx) ** 2 + (y - by) ** 2)
    bead = np.exp(-(bd / 0.05) ** 2) * 2.2 + np.exp(-(bd / 0.22) ** 2) * 0.7
    spikes = (np.exp(-((x - bx) / 0.012) ** 2) + np.exp(-((y - by) / 0.012) ** 2)) * np.exp(-(bd / 0.35) ** 2) * 0.6
    gap = abs(moon_y) - (moon_r - sun_r)
    strength = np.exp(-(gap / 0.035) ** 2) if view.phase == "partial eclipse" else 0.0
    rgb += (bead + spikes)[..., None] * np.array([1.0, 0.97, 0.9]) * strength
    # Baily's beads: small beads along limb near the diamond
    for off, amp in ((0.22, 0.5), (-0.25, 0.4), (0.42, 0.25)):
        a2 = ang + off
        px, py = sun_r * np.cos(a2), sun_r * np.sin(a2)
        dd = np.sqrt((x - px) ** 2 + (y - py) ** 2)
        rgb += (np.exp(-(dd / 0.022) ** 2) * amp * strength)[..., None] * np.array([1.0, 0.95, 0.85])
    # circular mask with soft edge and thin brass ring frame
    frame_r = 1.18
    mask = np.clip((frame_r - d) * r * ss + 0.5, 0, 1)
    sprite = np.zeros((size, size, 4), dtype=np.float32)
    sprite[..., :3] = np.clip(rgb, 0, 4)
    sprite[..., 3] = mask
    # tone map highlights
    sprite[..., :3] = 1 - np.exp(-sprite[..., :3])
    c.paste_rgba(sprite, cx, cy)
    # brass bezel
    ring = []
    for a in np.linspace(0, TWO_PI, 240):
        ring.append([cx + frame_r * r * np.cos(a), cy + frame_r * r * np.sin(a)])
    ring = np.array(ring)
    c.polyline(ring, hex_rgb("#7a5a2a"), 5.0 * s, 1.0)
    c.polyline(ring, BRASS, 3.0 * s, 1.0)
    c.polyline(ring * 0 + ring, BRASS_LIGHT, 1.0 * s, 0.7)


# ---------------------------------------------------------------------------
# Halley's comet
# ---------------------------------------------------------------------------

HALLEY_VIEW_R = 6.2  # AU half-width of the comet view around the Sun


def _halley_time_for_nu(nu: float) -> float:
    # Choose the passage closest to the epoch for both halves of the same arc.
    t = HALLEY.time_at_true_anomaly(nu)
    return t - HALLEY.period if t > HALLEY.period / 2 else t


def halley_state(frac: float) -> tuple[float, float]:
    """Model time in days and true anomaly along the displayed -140° to +140° arc."""
    nu = np.radians(-140.0 + 280.0 * frac)
    return _halley_time_for_nu(nu), nu


def render_halley(c: Canvas, p: Preset, opts: SceneOptions, t: float, duration: float | None,
                  still: bool) -> None:
    from orrery3d.bodies import sun_sprite

    seed = 41 if opts.seed is None else opts.seed
    space_background(c, seed, tint=(0.018, 0.022, 0.045), stars=1.3, nebula=0.8)
    s = _s(c)
    cam = _camera(p, fov=30.0)
    # fit the visible portion of the orbit: sample orbit points within view radius
    path = HALLEY.path(2000)
    vis = path[np.linalg.norm(path[:, :2], axis=1) < HALLEY_VIEW_R * 1.0]
    cam.fit(np.vstack([vis, [[HALLEY_VIEW_R * 0.55, 0, 0], [-HALLEY_VIEW_R * 0.55, 0, 0]]]), c.W, c.H, margin=0.9)

    tc, nu = halley_state(scene_progress(p, opts, t, duration, still))
    pos = HALLEY.position(tc)
    r_now = float(np.linalg.norm(pos))

    # faint reference orbits of Earth & Mars for scale
    for a, _name in ((1.0, "Earth"), (1.524, "Mars")):
        xy, _ = project(cam, circle3d(a, samples=360), c)
        c.polyline(xy, (0.45, 0.55, 0.75), 0.8 * s, 0.45, dash=(3 * s, 4 * s))

    # comet orbit
    xy, _ = project(cam, path, c)
    c.polyline(xy, hex_rgb("#8fb4e8"), 3.0 * s, 0.10, additive=True)
    c.polyline(xy, hex_rgb("#a9c6f0"), 1.2 * s, 0.85)
    # apsidal line
    peri, apo = HALLEY.apsides()
    far = peri + (peri - apo) / np.linalg.norm(peri - apo) * 0.0
    ln, _ = project(cam, np.stack([peri * 1.0, peri - (peri / np.linalg.norm(peri)) * HALLEY_VIEW_R * 1.3]), c)
    c.polyline(ln, (0.6, 0.62, 0.7), 0.7 * s, 0.35, dash=(5 * s, 5 * s))
    del far

    # trail along orbit
    if opts.trails > 0:
        nus = np.linspace(nu - np.radians(70.0 * min(opts.trails, 2.0)), nu, 80)
        pts = np.stack([HALLEY.position(_halley_time_for_nu(v)) for v in nus])
        xy, _ = project(cam, pts, c)
        n = len(xy) - 1
        fade = np.linspace(0, 1, n) ** 1.5
        c.polyline(xy, hex_rgb("#d8ecff"), 2.4 * s, 0.8, alphas=fade)

    # tails
    sun_dir = pos / r_now  # away from Sun
    vel = HALLEY.velocity(tc)
    activity = float(np.clip(1.6 / r_now, 0.15, 1.0)) ** 0.8
    pxy, _ = project(cam, pos.reshape(1, 3), c)
    # ion tail: straight anti-sunward, narrow, blue
    ion_len = 3.2 * activity
    ion_pts = []
    for k in np.linspace(0, 1, 40):
        ion_pts.append(pos + sun_dir * ion_len * k)
    ixy, _ = project(cam, np.array(ion_pts), c)
    n = len(ixy) - 1
    fade = (1 - np.linspace(0, 1, n)) ** 1.3
    for wdt, al in ((14.0, 0.10), (7.0, 0.18), (2.6, 0.55), (1.0, 0.9)):
        c.polyline(ixy, hex_rgb("#6fb4ff"), wdt * s, al * activity, additive=True, alphas=fade)
    # ion tail streamers
    side = np.cross(sun_dir, [0, 0, 1.0])
    side /= np.linalg.norm(side) or 1.0
    for off in (-0.05, 0.05):
        pts = np.array([pos + sun_dir * ion_len * k + side * off * ion_len * k * 3 for k in np.linspace(0, 1, 30)])
        q, _ = project(cam, pts, c)
        f2 = (1 - np.linspace(0, 1, len(q) - 1)) ** 1.5
        c.polyline(q, hex_rgb("#8cc4ff"), 1.0 * s, 0.45 * activity, additive=True, alphas=f2)

    # dust tail: curved, lags behind, yellowish-white, broad
    vhat = vel / np.linalg.norm(vel)
    dust_len = 2.4 * activity
    rng = np.random.default_rng(seed + 2)
    dust_layers = []
    for _j in range(26):
        lag = 0.25 + 0.75 * rng.random()
        spread = rng.normal(0, 0.05)
        pts = []
        for k in np.linspace(0, 1, 30):
            pts.append(pos + sun_dir * dust_len * k * (1.0 - 0.35 * lag * k) - vhat * dust_len * 0.55 * lag * k**1.4
                       + side * spread * k * dust_len)
        dust_layers.append(np.array(pts))
    for pts in dust_layers:
        q, _ = project(cam, pts, c)
        f3 = (1 - np.linspace(0, 1, len(q) - 1)) ** 1.2
        c.polyline(q, hex_rgb("#f3e3b8"), 9.0 * s, 0.05 * activity, additive=True, alphas=f3)
        c.polyline(q, hex_rgb("#f6e8c4"), 3.0 * s, 0.07 * activity, additive=True, alphas=f3)

    # Sun
    sxy, _ = project(cam, np.zeros((1, 3)), c)
    sx, sy = float(sxy[0, 0]), float(sxy[0, 1])
    c.radial_glow(sx, sy, 70 * s, (1.0, 0.62, 0.25), 0.25, power=2.6)
    c.radial_glow(sx, sy, 26 * s, (1.0, 0.8, 0.45), 0.6, power=2.0)
    c.paste_rgba(sun_sprite(10 * s * c.ss), sx, sy)

    # nucleus & coma
    cx, cy = float(pxy[0, 0]), float(pxy[0, 1])
    c.radial_glow(cx, cy, 40 * s * activity, (0.75, 0.9, 1.0), 0.35, power=2.2)
    c.radial_glow(cx, cy, 14 * s, (1.0, 1.0, 0.95), 0.9, power=1.6)
    c.circle(cx, cy, 2.6 * s, (1.0, 1.0, 1.0), 1.0)

    if opts.labels:
        label(c, sx, sy + 28 * s, "Sun", 13 * s, hex_rgb("#ffd58a"), anchor="mm", tracking=2.5 * s)
        label(c, cx + 14 * s, cy + 16 * s, "1P/Halley", 15 * s, (0.95, 0.96, 1.0), tracking=2.0 * s)
        # tail labels at the ends
        ie, _ = project(cam, (pos + sun_dir * ion_len * 0.95).reshape(1, 3), c)
        label(c, float(ie[0, 0]) + 8 * s, float(ie[0, 1]), "Ion tail", 12 * s, hex_rgb("#8cc4ff"), tracking=2 * s)
        de = dust_layers[len(dust_layers) // 2][-1]
        dq, _ = project(cam, de.reshape(1, 3), c)
        label(c, float(dq[0, 0]) + 8 * s, float(dq[0, 1]) + 10 * s, "Dust tail", 12 * s, hex_rgb("#f3e3b8"),
              tracking=2 * s)
        pq, _ = project(cam, peri.reshape(1, 3), c)
        c.circle(float(pq[0, 0]), float(pq[0, 1]), 2.6 * s, hex_rgb("#a9c6f0"), 0, outline=hex_rgb("#a9c6f0"),
                 outline_width=1.0 * s)
        label(c, float(pq[0, 0]) - 8 * s, float(pq[0, 1]) + 14 * s, "Perihelion 0.59 AU", 11 * s,
              (0.7, 0.76, 0.88), anchor="rm", tracking=1.5 * s)
        eq, _ = project(cam, np.array([[1.0, 0.0, 0.0]]), c)
        label(c, float(eq[0, 0]) + 6 * s, float(eq[0, 1]) - 10 * s, "Earth orbit", 10.5 * s, (0.55, 0.62, 0.8),
              tracking=1.5 * s)
        frame_caption(c, p, color=hex_rgb("#bcd4f5"))
        days_pp = tc - _halley_time_for_nu(0.0)
        c.text(c.width - 34 * s, c.height - 30 * s,
               f"{days_pp:+,.0f} d from perihelion  ·  r = {r_now:.2f} AU", "mono", 13 * s,
               (0.58, 0.62, 0.72), anchor="rm")
    vignette(c, 0.5)


# ---------------------------------------------------------------------------
# Ptolemaic epicycles
# ---------------------------------------------------------------------------

INK = hex_rgb("#3b2614")
INK_SOFT = hex_rgb("#6a4a28")
GOLD = hex_rgb("#9a6f24")
RUBRIC = hex_rgb("#8e2a1c")


def parchment(c: Canvas, seed: int) -> None:
    h, w = c.H, c.W
    base = np.array(hex_rgb("#e9d6a8"), dtype=np.float32)
    n1 = fbm(w, h, seed, octaves=5, scale=w / 6)
    n2 = fbm(w, h, seed + 7, octaves=3, scale=w / 30)
    fibres = fbm(w, h, seed + 13, octaves=2, scale=3.0)
    img = base * (0.86 + 0.2 * n1[..., None])
    img *= (0.96 + 0.08 * fibres[..., None])
    # stains
    stain = np.clip(n2 - 0.62, 0, 1) ** 1.2
    img = img * (1 - 0.35 * stain[..., None]) + np.array(hex_rgb("#b48a52"), dtype=np.float32) * 0.35 * stain[..., None]
    # edge darkening (aged borders)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    edge = np.minimum(np.minimum(xx, w - 1 - xx) / (w * 0.08), np.minimum(yy, h - 1 - yy) / (h * 0.1))
    edge = np.clip(edge, 0, 1)
    img *= (0.62 + 0.38 * edge)[..., None]
    c.rgb[...] = img


def epicycle_curve(t, R: float, r: float, wd: float, we: float, phase: float = 0.0) -> np.ndarray:
    cx = R * np.cos(wd * t)
    cy = R * np.sin(wd * t)
    return np.stack([cx + r * np.cos(we * t + phase), cy + r * np.sin(we * t + phase)], axis=-1)


def render_ptolemaic(c: Canvas, p: Preset, opts: SceneOptions, t: float, duration: float | None,
                     still: bool) -> None:
    seed = 51 if opts.seed is None else opts.seed
    parchment(c, seed)
    s = _s(c)
    w, h = c.width, c.height

    frac = scene_progress(p, opts, t, duration, still)

    # layout in a square world centred slightly right of middle
    R = 1.0  # deferent radius
    cx0, cy0 = w * 0.50, h * 0.515
    scale = min(w * 0.25, h * 0.285)

    def scr(pts):
        pts = np.atleast_2d(np.asarray(pts, dtype=float))
        return np.stack([cx0 + pts[:, 0] * scale, cy0 - pts[:, 1] * scale], axis=-1)

    def circ(center, radius, n=360):
        a = np.linspace(0, TWO_PI, n + 1)
        return np.stack([center[0] + radius * np.cos(a), center[1] + radius * np.sin(a)], axis=-1)

    # decorative outer zodiac ring
    outer_r = 1.62
    c.polyline(scr(circ((0, 0), outer_r)), GOLD, 3.0 * s, 0.9)
    c.polyline(scr(circ((0, 0), outer_r * 0.985)), INK, 0.8 * s, 0.7)
    c.polyline(scr(circ((0, 0), outer_r * 0.90)), INK, 0.9 * s, 0.7)
    segs = []
    for k in range(360):
        a = np.radians(k)
        if k % 30 == 0:
            rr0, wdt = 0.90, 1.4
        elif k % 5 == 0:
            rr0, wdt = 0.955, 1.0
        else:
            rr0, wdt = 0.972, 0.6
        seg = np.array([[outer_r * rr0 * np.cos(a), outer_r * rr0 * np.sin(a)],
                        [outer_r * 0.985 * np.cos(a), outer_r * 0.985 * np.sin(a)]])
        segs.append((scr(seg), INK_SOFT, wdt * s, 0.8))
    for k in range(12):
        a = np.radians(k * 30)
        seg = np.array([[outer_r * 0.90 * np.cos(a), outer_r * 0.90 * np.sin(a)],
                        [outer_r * 0.985 * np.cos(a), outer_r * 0.985 * np.sin(a)]])
        segs.append((scr(seg), INK, 1.1 * s, 0.8))
    c.segments(segs)

    if opts.labels:
        from orrery3d.render import ZODIAC

        for k, name in enumerate(ZODIAC):
            a = np.radians(k * 30 + 15)
            q = scr([[outer_r * 0.943 * np.cos(a), outer_r * 0.943 * np.sin(a)]])
            c.text(float(q[0, 0]), float(q[0, 1]), name.upper(), "cinzel-regular", 11.5 * s, INK, anchor="mm",
                   tracking=1.8 * s)

    # deferent (eccentric: centre offset from Earth = equant style)
    defer_c = np.array([0.0, 0.0])
    c.polyline(scr(circ(defer_c, R)), INK, 1.6 * s, 0.9)

    # planet path over a long span showing loops
    wd = 1.0
    # Epicycle turns 5x per deferent revolution, producing four closed retrograde loops.
    k_epi = 5.0
    r_epi = 0.42
    span = TWO_PI * 1.0
    ts_path = np.linspace(0, span, 3000)
    path = epicycle_curve(ts_path, R, r_epi, wd, k_epi, 0.0)
    c.polyline(scr(path), RUBRIC, 1.3 * s, 0.75)

    # several epicycles around the deferent (engraving style)
    t_now = frac * span
    for k in range(8):
        tk = k * span / 8
        cen = np.array([R * np.cos(wd * tk), R * np.sin(wd * tk)])
        c.polyline(scr(circ(cen, r_epi, 120)), INK_SOFT, 0.8 * s, 0.55)
    # current epicycle highlighted
    cen = np.array([R * np.cos(wd * t_now), R * np.sin(wd * t_now)])
    c.polyline(scr(circ(cen, r_epi, 160)), GOLD, 1.8 * s, 0.95)
    planet = epicycle_curve(np.array([t_now]), R, r_epi, wd, k_epi, 0.0)[0]

    # radii
    c.polyline(scr(np.array([[0, 0], cen])), INK, 0.9 * s, 0.7, dash=(5 * s, 4 * s))
    c.polyline(scr(np.array([cen, planet])), INK, 1.0 * s, 0.85)
    # line of sight from Earth to planet extended to zodiac
    d = planet / np.linalg.norm(planet)
    c.polyline(scr(np.array([[0, 0], d * outer_r * 0.90])), RUBRIC, 0.9 * s, 0.6, dash=(2 * s, 3 * s))

    # trail of planet
    if opts.trails > 0:
        tt = np.linspace(t_now - 0.9 * min(opts.trails, 2.0), t_now, 120)
        tp = epicycle_curve(tt, R, r_epi, wd, k_epi, 0.0)
        q = scr(tp)
        n = len(q) - 1
        fade = np.linspace(0, 1, n) ** 1.4
        c.polyline(q, GOLD, 4.0 * s, 0.9, alphas=fade)

    # Earth at centre
    e = scr([[0, 0]])[0]
    er = 0.075 * scale
    c.circle(float(e[0]), float(e[1]), er, hex_rgb("#3d6f9e"), 1.0, outline=INK, outline_width=1.2 * s)
    # stylised T-O continents
    c.polyline(np.array([[e[0] - er * 0.8, e[1]], [e[0] + er * 0.8, e[1]]]), hex_rgb("#d9c28e"), 1.2 * s, 0.8)
    c.polyline(np.array([[e[0], e[1]], [e[0], e[1] + er * 0.85]]), hex_rgb("#d9c28e"), 1.2 * s, 0.8)

    # epicycle centre and planet
    ce = scr([cen])[0]
    c.circle(float(ce[0]), float(ce[1]), 3.0 * s, INK, 1.0)
    pp = scr([planet])[0]
    pr = 0.045 * scale
    c.circle(float(pp[0]), float(pp[1]), pr * 1.8, GOLD, 0.25)
    c.circle(float(pp[0]), float(pp[1]), pr, RUBRIC, 1.0, outline=INK, outline_width=1.0 * s)

    if opts.labels:
        label(c, float(e[0]), float(e[1]) + er + 16 * s, "Terra", 14 * s, INK, anchor="mm", tracking=2.5 * s)
        label(c, float(pp[0]) + pr + 8 * s, float(pp[1]) - pr - 8 * s, "Mars", 14 * s, RUBRIC, tracking=2.2 * s)
        dmid = scr([[0.62 * np.cos(np.radians(118.0)), 0.62 * np.sin(np.radians(118.0))]])[0]
        c.text(float(dmid[0]), float(dmid[1]), "deferens", "cormorant-italic", 20 * s, INK_SOFT, anchor="mm")
        side = np.array([-cen[1], cen[0]]) / np.linalg.norm(cen)
        if side[0] > 0:
            side = -side
        ep = scr([cen + side * r_epi * 0.42 - cen / np.linalg.norm(cen) * r_epi * 0.25])[0]
        c.text(float(ep[0]), float(ep[1]), "epicyclus", "cormorant-italic", 19 * s, INK_SOFT, anchor="mm")
        # title cartouche
        label(c, 40 * s, 40 * s, "Systema Ptolemaicum", 24 * s, INK, tracking=3.0 * s, kind="cinzel")
        c.text(40 * s, 68 * s, "Deferent & epicycle · retrograde loops",
               "cormorant-italic", 18 * s, INK_SOFT, anchor="lm")
        # corner ornaments
        m = 26 * s
        for (x, y, sx_, sy_) in ((m, m, 1, 1), (w - m, m, -1, 1), (m, h - m, 1, -1), (w - m, h - m, -1, -1)):
            c.polyline(np.array([[x, y + sy_ * 34 * s], [x, y], [x + sx_ * 34 * s, y]]), GOLD, 1.6 * s, 0.9)
        c.text(w - 40 * s, h - 30 * s, "Almagest · c. 150 AD", "cormorant-italic", 15 * s, INK_SOFT, anchor="rm")
