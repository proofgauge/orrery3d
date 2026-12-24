"""Retrograde, eclipse, comet and Ptolemaic scenes."""

from __future__ import annotations

import numpy as np

from orrery3d.bodies import EARTH, HALLEY, MARS, Body, planet_sprite
from orrery3d.canvas import Canvas, Color, fbm, hex_rgb, mix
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
    space_background,
    vignette,
)

TWO_PI = 2.0 * np.pi

# Mars 2025 opposition window (retrograde between days ~2100 and ~2169.5 of the epoch).
RETRO_START = 2032.0
RETRO_END = 2242.0
RETRO_STATION_1 = 2100.0
RETRO_STATION_2 = 2169.5
RETRO_OPPOSITION = 2137.0


def _s(c: Canvas) -> float:
    return c.height / 720.0


# ---------------------------------------------------------------------------
# Mars retrograde
# ---------------------------------------------------------------------------


def geocentric_mars(t) -> np.ndarray:
    return MARS.orbit.position(t) - EARTH.orbit.position(t)


def apparent_track(t0: float, t1: float, samples: int = 420) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ts = np.linspace(t0, t1, samples)
    g = geocentric_mars(ts)
    lon = np.unwrap(np.arctan2(g[:, 1], g[:, 0]))
    lat = np.arctan2(g[:, 2], np.hypot(g[:, 0], g[:, 1]))
    return ts, np.degrees(lon), np.degrees(lat)


def render_retrograde(c: Canvas, p: Preset, opts: SceneOptions, t: float, duration: float | None,
                      still: bool) -> None:
    seed = 21 if opts.seed is None else opts.seed
    space_background(c, seed, tint=(0.022, 0.026, 0.05), stars=1.2, nebula=0.5)
    s = _s(c)
    w, h = c.width, c.height

    # timeline fraction
    if still or duration is None:
        frac = 1.0 if opts.days is None else float(np.clip(opts.days / (RETRO_END - RETRO_START), 0, 1))
    else:
        frac = float(np.clip(t / duration * opts.speed, 0, 1)) if opts.speed <= 1 else float((t / duration * opts.speed) % 1.0)
        if frac == 0 and t > 0:
            frac = 1.0
    day = RETRO_START + frac * (RETRO_END - RETRO_START)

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

    # sight lines from Earth through Mars, extended onto a sky circle
    MARS.orbit.aphelion * 1.0 + 1.35
    n_lines = 17
    ts_lines = np.linspace(RETRO_START, RETRO_END, n_lines)
    visible = ts_lines <= day + 1e-6
    for k, tl in enumerate(ts_lines):
        if not visible[k] and not still:
            continue
        if still and tl > day + 1e-6:
            continue
        e = EARTH.orbit.position(tl)
        m = MARS.orbit.position(tl)
        d = m - e
        d = d / np.linalg.norm(d)
        # extend to sky circle radius around the Sun (approx)
        end = m + d * 0.42
        retro = RETRO_STATION_1 <= tl <= RETRO_STATION_2
        col = hex_rgb("#ffb25a") if retro else hex_rgb("#9fb4d8")
        xy = proj(np.stack([e, end]))
        c.polyline(xy, col, 0.9 * s, 0.55 if not retro else 0.8)
    # endpoints on the sky
    # numbered ticks on the Mars orbit at each sight-line epoch
    for tl in ts_lines:
        if tl > day + 1e-6:
            continue
        xy = proj(MARS.orbit.position(tl))
        retro = RETRO_STATION_1 <= tl <= RETRO_STATION_2
        c.circle(float(xy[0, 0]), float(xy[0, 1]), 2.0 * s, hex_rgb("#ffb25a") if retro else hex_rgb("#c8d4ea"), 0.9)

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

    # ---- right: apparent path on the sky ---------------------------------------
    panel_x0 = left_w + 6 * s
    panel_x1 = w - 26 * s
    panel_y0 = 96 * s
    panel_y1 = h - 60 * s
    c.polygon(np.array([[panel_x0, panel_y0], [panel_x1, panel_y0], [panel_x1, panel_y1], [panel_x0, panel_y1]]),
              (0.02, 0.025, 0.05), 0.72, outline=(0.35, 0.32, 0.24), outline_width=1.0 * s)
    ts, lon, lat = apparent_track(RETRO_START, RETRO_END)
    lon0 = lon.mean()
    lat0 = lat.mean()
    # sky chart: longitude increases to the left (east)
    xs = -(lon - lon0) * np.cos(np.radians(lat0))
    ys = lat - lat0
    span_x = xs.max() - xs.min()
    span_y = ys.max() - ys.min()
    pw, ph = panel_x1 - panel_x0, panel_y1 - panel_y0
    scale = min(pw * 0.80 / max(span_x, 1e-6), ph * 0.62 / max(span_y, 1e-6))
    cx = (panel_x0 + panel_x1) / 2 - (xs.max() + xs.min()) / 2 * scale
    cy = (panel_y0 + panel_y1) / 2 + (ys.max() + ys.min()) / 2 * scale + 10 * s
    px = cx + xs * scale
    py = cy - ys * scale

    # coordinate grid (ecliptic lon/lat every 5 deg / 1 deg)
    grid_col = (0.35, 0.4, 0.55)
    for L in np.arange(np.floor(lon.min() / 5) * 5, lon.max() + 5, 5):
        gx = cx - (L - lon0) * np.cos(np.radians(lat0)) * scale
        if panel_x0 + 2 < gx < panel_x1 - 2:
            c.polyline(np.array([[gx, panel_y0 + 30 * s], [gx, panel_y1 - 2 * s]]), grid_col, 0.6 * s, 0.35)
            c.text(gx, panel_y1 - 12 * s, f"{L % 360:.0f}°", "mono", 10 * s, (0.5, 0.55, 0.68), anchor="mm")
    for B in np.arange(np.floor(lat.min()) - 1, lat.max() + 2, 1):
        gy = cy - (B - lat0) * scale
        if panel_y0 + 30 * s < gy < panel_y1 - 20 * s:
            c.polyline(np.array([[panel_x0 + 2 * s, gy], [panel_x1 - 2 * s, gy]]), grid_col, 0.6 * s, 0.3)

    # full path faintly, then travelled portion bright
    c.polyline(np.stack([px, py], axis=-1), hex_rgb("#c9a36a"), 1.2 * s, 0.35, dash=(4 * s, 4 * s))
    shown = ts <= day + 1e-9
    if shown.sum() >= 2:
        pts = np.stack([px[shown], py[shown]], axis=-1)
        c.polyline(pts, hex_rgb("#ffcf8a"), 6.0 * s, 0.18, additive=True)
        seg_retro = (ts[shown][:-1] >= RETRO_STATION_1) & (ts[shown][:-1] <= RETRO_STATION_2)
        cols = np.array([hex_rgb("#ff9a4a") if r else hex_rgb("#ffe1b0") for r in seg_retro])
        c.polyline(pts, hex_rgb("#ffe1b0"), 2.4 * s, 1.0, colors=cols)
        # current position marker
        mx, my = pts[-1]
        c.radial_glow(mx, my, 16 * s, (1.0, 0.55, 0.3), 0.6, power=2.0)
        mars_now = Body("Mars", MARS.orbit, 0.05, MARS.color, "rocky", MARS.accent)
        c.paste_rgba(planet_sprite(6.5 * s * c.ss, mars_now, np.array([-0.5, 0.4, 0.75]), seed=3), mx, my)

    if opts.labels:
        # stationary points and opposition
        for tmark, name in ((RETRO_STATION_1, "stationary"), (RETRO_STATION_2, "stationary"),
                            (RETRO_OPPOSITION, "opposition")):
            if tmark > day + 1e-9:
                continue
            i = int(np.argmin(np.abs(ts - tmark)))
            c.circle(px[i], py[i], 4.0 * s, (0, 0, 0), 0.0, outline=hex_rgb("#ffd08a"), outline_width=1.2 * s)
            dy = -16 * s if name == "opposition" else 18 * s
            c.text(px[i], py[i] + dy, name, "cormorant-italic", 16 * s, hex_rgb("#e8cfa0"), anchor="mm")
        # dates along the path
        for tmark, _txt, _dx, _dy in ((RETRO_START + 6, "start", -10 * s, 18 * s),
                                  (RETRO_END - 4, "end", 12 * s, -14 * s)):
            if tmark > day + 1e-9:
                continue
            i = int(np.argmin(np.abs(ts - tmark)))
            c.circle(px[i], py[i], 2.5 * s, hex_rgb("#ffe1b0"), 1.0)
        label(c, (panel_x0 + panel_x1) / 2, panel_y0 + 18 * s, "Apparent path of Mars", 14 * s,
              hex_rgb("#e8cfa0"), anchor="mm", tracking=2.4 * s)
        c.text(panel_x1 - 10 * s, panel_y0 + 40 * s, "← east", "cormorant-italic", 15 * s,
               (0.6, 0.64, 0.76), anchor="rm")
        c.text(panel_x0 + (panel_x1 - panel_x0) / 2, panel_y1 + 16 * s, "ecliptic longitude", "cormorant-italic",
               14 * s, (0.55, 0.58, 0.7), anchor="mm")
        frame_caption(c, p, color=hex_rgb("#f0c58a"))
        phase = "retrograde" if RETRO_STATION_1 <= day <= RETRO_STATION_2 else "direct"
        c.text(left_w / 2, h - 30 * s, f"day {day:,.0f}  ·  {phase} motion", "mono", 13 * s,
               (0.62, 0.6, 0.56), anchor="mm")
    vignette(c, 0.45)


# ---------------------------------------------------------------------------
# Solar eclipse
# ---------------------------------------------------------------------------

# Schematic sizes (display units): Sun radius 1, Moon/Sun radius ratio as in reality (~0.273),
# but distances compressed so the whole Sun-Moon-Earth line fits a frame.
ECL_SUN_X = -5.6
ECL_SUN_R = 1.55
ECL_MOON_R = 0.66
ECL_EARTH_X = 4.6
ECL_EARTH_R = 1.0


def common_tangent_points(c1: np.ndarray, r1: float, c2: np.ndarray, r2: float, internal: bool):
    """Common tangent points of two circles in 2D.

    Returns two pairs ((p1, p2), (q1, q2)). External tangents if ``internal`` is False,
    crossing (internal) tangents otherwise.
    """
    c1 = np.asarray(c1, dtype=float)
    c2 = np.asarray(c2, dtype=float)
    d = c2 - c1
    dist = float(np.linalg.norm(d))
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

    if still or duration is None:
        phase = 0.5 if opts.days is None else float(np.clip(opts.days, 0, 1))
    else:
        phase = float((t / duration * opts.speed) % 1.0)
    # Moon passes in front of the Sun: vertical offset goes + -> 0 -> -
    moon_dy = (0.5 - phase) * 2.2
    closeness = float(np.exp(-(moon_dy / 0.42) ** 2))

    # layout: geometry diagram on the left ~70%
    view_w = w * 0.70
    # world -> screen
    x_min, x_max = ECL_SUN_X - ECL_SUN_R * 1.35, ECL_EARTH_X + ECL_EARTH_R * 1.6
    scale = view_w * 0.90 / (x_max - x_min)
    ox = view_w * 0.05 - x_min * scale
    oy = h * 0.55
    np.radians(90.0 - p.tilt)  # vertical compression for a slightly oblique view
    squash = 0.55 + 0.45 * np.sin(np.radians(p.tilt))

    def scr(pt):
        pt = np.asarray(pt, dtype=float)
        x = ox + pt[..., 0] * scale
        y = oy - pt[..., 1] * scale * squash
        return np.stack([x, y], axis=-1)

    sun_c = np.array([ECL_SUN_X, 0.0])
    moon_c = np.array([0.0, moon_dy])
    earth_c = np.array([ECL_EARTH_X, 0.0])

    # axis line
    axis = scr(np.array([[ECL_SUN_X - ECL_SUN_R * 1.2, 0.0], [ECL_EARTH_X + ECL_EARTH_R * 1.5, 0.0]]))
    c.polyline(axis, (0.55, 0.5, 0.4), 0.8 * s, 0.45, dash=(6 * s, 5 * s))

    # Umbra boundaries are the external (non-crossing) tangents: they converge to the apex
    # behind the Moon. Penumbra boundaries are the crossing tangents, which diverge.
    ext = common_tangent_points(sun_c, ECL_SUN_R, moon_c, ECL_MOON_R, internal=True)
    intern = common_tangent_points(sun_c, ECL_SUN_R, moon_c, ECL_MOON_R, internal=False)
    far_x = ECL_EARTH_X + ECL_EARTH_R * 1.5

    def extend(p1, p2, x_to):
        d = p2 - p1
        if abs(d[0]) < 1e-9:
            return p2
        tt = (x_to - p1[0]) / d[0]
        return p1 + tt * d

    # orient each tangent so the second point is the one on the Moon
    pen_lines = [(a, extend(a, b, far_x)) for a, b in ext]
    pen_moon = [b for a, b in ext]
    umb_lines = [(a, b) for a, b in intern]
    umb_moon = [b for a, b in intern]
    apex = _line_intersect(intern[0][0], intern[0][1], intern[1][0], intern[1][1])

    # penumbra: between the diverging boundaries, from the Moon to the far side, minus the umbra
    top_p = max(pen_lines, key=lambda q: q[1][1])
    bot_p = min(pen_lines, key=lambda q: q[1][1])
    pm = sorted(pen_moon, key=lambda q: -q[1])
    pe = [top_p[1], bot_p[1]]
    _gradient_quad(c, scr(np.array([pm[0], pe[0], pe[1], pm[1]])), hex_rgb("#9a7c46"), 0.36, 0.06)
    del top_p, bot_p
    umb_ext = [(a, extend(a, b, far_x)) for a, b in umb_lines]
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
    yy, xx = np.mgrid[0:64, 0:64]
    c.paste_rgba(planet_sprite(moon_rpx * c.ss, moon_body, np.array([-0.95, 0.1, 0.3])), float(mc[0]), float(mc[1]))
    del yy, xx

    # Earth: lit from the left, with the Moon's shadow falling on it near totality
    ec = scr(earth_c)
    earth_rpx = ECL_EARTH_R * scale
    earth_body = Body("Earth", EARTH.orbit, 1.0, EARTH.color, "earth", EARTH.accent)
    sprite = planet_sprite(earth_rpx * c.ss, earth_body, np.array([-0.9, 0.15, 0.42]), seed=4)
    c.paste_rgba(sprite, float(ec[0]), float(ec[1]))

    # Moon's orbital path past the Earth-Sun line (the Moon moves along it during the animation)
    path = np.array([[0.0, 1.25], [0.0, -1.25]])
    c.polyline(scr(path), (0.6, 0.62, 0.7), 0.7 * s, 0.35, dash=(3 * s, 4 * s))
    for sgn in (1, -1):
        arr = np.array([[-0.08, sgn * 1.12], [0.0, sgn * 1.25], [0.08, sgn * 1.12]])
        c.polyline(scr(arr), (0.6, 0.62, 0.7), 0.8 * s, 0.45)

    if opts.labels:
        label(c, float(sc[0]), float(sc[1]) + sun_rpx * squash + 58 * s, "Sun", 16 * s, hex_rgb("#ffd58a"),
              anchor="mm", tracking=3 * s)
        label(c, float(mc[0]) + moon_rpx + 10 * s, float(mc[1]) - moon_rpx - 4 * s, "Moon", 14 * s,
              (0.85, 0.85, 0.88), anchor="lm", tracking=2.5 * s)
        label(c, float(ec[0]), float(ec[1]) + earth_rpx * squash + 26 * s, "Earth", 15 * s, hex_rgb("#9cc4ff"),
              anchor="mm", tracking=2.5 * s)
        um = scr(moon_c + (earth_c - moon_c) * 0.42 + np.array([0.0, 0.0]))
        label(c, float(um[0]), float(um[1]), "Umbra", 12 * s, (0.82, 0.78, 0.70), anchor="mm", tracking=2.2 * s)
        scr(pen_lines[0][1] * 0.55 + moon_c * 0.45)
        label(c, float(ec[0]) - earth_rpx * 1.6, float(scr(pe[0])[1]) - 14 * s, "Penumbra", 13 * s,
              hex_rgb("#d9b878"), anchor="mm", tracking=2.2 * s)
        frame_caption(c, p, color=hex_rgb("#f1d39a"))

    # ---- diamond ring inset --------------------------------------------------
    ir = min(w, h) * 0.20
    icx = w - ir - 40 * s
    icy = h * 0.40
    _diamond_ring(c, icx, icy, ir, closeness, s)
    if opts.labels:
        label(c, icx, icy + ir * 1.18 + 26 * s, "Totality · diamond ring", 13 * s, hex_rgb("#f1d39a"), anchor="mm",
              tracking=2.2 * s)
        state = "totality" if closeness > 0.8 else ("partial eclipse" if closeness > 0.15 else "before contact")
        c.text(view_w / 2, h - 30 * s, state, "mono", 13 * s, (0.62, 0.6, 0.56), anchor="mm")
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


def _diamond_ring(c: Canvas, cx: float, cy: float, r: float, closeness: float, s: float) -> None:
    """Telescopic view of totality with corona and the diamond-ring bead."""
    ss = c.ss
    size = int((r * 1.25) * 2 * ss) + 2
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    cc = (size - 1) / 2.0
    x = (xx - cc) / (r * ss)
    y = (yy - cc) / (r * ss)
    d = np.sqrt(x * x + y * y)
    th = np.arctan2(y, x)
    moon_r = 0.50
    # corona: radial streamers
    streamers = (0.55 + 0.45 * np.sin(th * 7.0 + 0.6) * np.sin(th * 3.0 - 1.1))
    streamers += 0.25 * np.sin(th * 13.0 + 2.0)
    streamers = np.clip(streamers, 0.15, 1.3)
    base = np.clip((d - moon_r) / 0.7, 0, None)
    corona = np.exp(-base * (2.2 / streamers)) * (d > moon_r * 0.98)
    inner = np.exp(-base * 7.0) * (d > moon_r * 0.98)
    rgb = np.zeros((size, size, 3), dtype=np.float32)
    rgb += corona[..., None] * np.array([0.82, 0.86, 0.95], dtype=np.float32) * 0.75
    rgb += inner[..., None] * np.array([1.0, 0.97, 0.9], dtype=np.float32) * 0.9
    # moon disc
    moon = np.clip((moon_r - d) * r * ss + 0.5, 0, 1)
    rgb = rgb * (1 - moon[..., None]) + np.array([0.012, 0.012, 0.016]) * moon[..., None]
    # chromosphere ring
    chrom = np.exp(-((d - moon_r) / 0.012) ** 2) * 0.8
    rgb += chrom[..., None] * np.array([1.0, 0.35, 0.4]) * (1 - closeness * 0.0)
    # diamond bead at upper right limb, bright near totality
    ang = np.radians(-48.0)
    bx, by = moon_r * np.cos(ang), moon_r * np.sin(ang)
    bd = np.sqrt((x - bx) ** 2 + (y - by) ** 2)
    bead = np.exp(-(bd / 0.05) ** 2) * 2.2 + np.exp(-(bd / 0.22) ** 2) * 0.7
    spikes = (np.exp(-((x - bx) / 0.012) ** 2) + np.exp(-((y - by) / 0.012) ** 2)) * np.exp(-(bd / 0.35) ** 2) * 0.6
    strength = 0.25 + 0.75 * closeness
    rgb += (bead + spikes)[..., None] * np.array([1.0, 0.97, 0.9]) * strength
    # Baily's beads: small beads along limb near the diamond
    for off, amp in ((0.22, 0.5), (-0.25, 0.4), (0.42, 0.25)):
        a2 = ang + off
        px, py = moon_r * np.cos(a2), moon_r * np.sin(a2)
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


def halley_state(frac: float) -> tuple[float, float]:
    """Map loop fraction to (time, true anomaly). Sweeps nu from -150 to +150 deg."""
    nu = np.radians(-150.0 + 300.0 * frac)
    return HALLEY.time_at_true_anomaly(nu), nu


def _halley_time_for_nu(nu: float) -> float:
    # time_at_true_anomaly returns a time within one period; inbound arc (nu<0) precedes perihelion.
    t = HALLEY.time_at_true_anomaly(nu)
    if nu < 0 and t < HALLEY.period / 2:
        t -= HALLEY.period
    if nu >= 0 and t > HALLEY.period / 2:
        t -= HALLEY.period
    return t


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

    if still or duration is None:
        frac = 0.66 if opts.days is None else float(np.clip(opts.days / 300.0, 0, 1))
    else:
        frac = float((t / duration * opts.speed) % 1.0)
    nu = np.radians(-140.0 + 280.0 * frac)
    tc = _halley_time_for_nu(nu)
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
    dt = 0.5
    vel = (HALLEY.position(tc + dt) - HALLEY.position(tc - dt)) / (2 * dt)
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

    if still or duration is None:
        frac = 0.62 if opts.days is None else float(np.clip(opts.days / 360.0, 0, 1))
    else:
        frac = float((t / duration * opts.speed) % 1.0)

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
