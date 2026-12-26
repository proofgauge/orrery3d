"""Supersampled drawing canvas with additive glow compositing."""

from __future__ import annotations

import contextlib
import math
from functools import lru_cache
from importlib import resources

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

Color = tuple[float, float, float]


def hex_rgb(value: str) -> Color:
    value = value.lstrip("#")
    return tuple(int(value[i : i + 2], 16) / 255.0 for i in (0, 2, 4))  # type: ignore[return-value]


def mix(a: Color, b: Color, t: float) -> Color:
    return tuple(float(x + (y - x) * t) for x, y in zip(a, b, strict=True))  # type: ignore[return-value]


def _asset(name: str):
    return resources.files("orrery3d").joinpath("assets", name)


@lru_cache(maxsize=128)
def font(kind: str, size: int) -> ImageFont.FreeTypeFont:
    """Bundled OFL fonts: cinzel, cormorant, cormorant-italic, mono."""
    size = max(4, int(size))
    files = {
        "cinzel": ("Cinzel.ttf", 600),
        "cinzel-regular": ("Cinzel.ttf", 450),
        "cormorant": ("CormorantGaramond.ttf", 560),
        "cormorant-italic": ("CormorantGaramond-Italic.ttf", 520),
        "mono": ("IBMPlexMono-Regular.ttf", None),
    }
    name, weight = files[kind]
    with resources.as_file(_asset(name)) as path:
        fnt = ImageFont.truetype(str(path), size)
    if weight is not None:
        with contextlib.suppress(OSError, AttributeError):
            fnt.set_variation_by_axes([weight])
    return fnt


class Canvas:
    """Float RGB canvas rendered at ``ss`` times the output resolution."""

    def __init__(self, width: int, height: int, ss: int = 2, background=(0.0, 0.0, 0.0)) -> None:
        self.width = int(width)
        self.height = int(height)
        self.ss = int(ss)
        self.W = self.width * self.ss
        self.H = self.height * self.ss
        self.rgb = np.empty((self.H, self.W, 3), dtype=np.float32)
        self.rgb[...] = np.asarray(background, dtype=np.float32)

    # -- coordinate helpers --------------------------------------------------
    def s(self, pts: np.ndarray) -> np.ndarray:
        return np.asarray(pts, dtype=np.float64) * self.ss

    def u(self, value: float) -> float:
        """Output pixels -> supersampled pixels."""
        return value * self.ss

    # -- primitives ----------------------------------------------------------
    def _blend_layer(self, layer: Image.Image, additive: bool = False) -> None:
        # Most chart labels and markers occupy only a few pixels of the frame.
        box = layer.getbbox()
        if box is None:
            return
        x0, y0, x1, y1 = box
        dst = self.rgb[y0:y1, x0:x1]
        arr = np.asarray(layer.crop(box), dtype=np.float32) / 255.0
        alpha = arr[..., 3:4]
        if additive:
            dst += arr[..., :3] * alpha
        else:
            dst[:] = dst * (1.0 - alpha) + arr[..., :3] * alpha

    def polyline(self, pts: np.ndarray, color: Color, width: float = 1.0, alpha: float = 1.0,
                 additive: bool = False, dash: tuple[float, float] | None = None,
                 colors: np.ndarray | None = None, alphas: np.ndarray | None = None) -> None:
        """Draw a polyline through output-pixel points.

        ``colors``/``alphas`` may give a per-segment colour/alpha (shape (N-1, 3) / (N-1,)).
        """
        pts = np.asarray(pts, dtype=np.float64)
        if len(pts) < 2 or alpha <= 0:
            return
        finite = np.all(np.isfinite(pts), axis=1)
        if not finite.all():
            # draw contiguous finite runs separately
            start = None
            for i, ok in enumerate([*finite.tolist(), False]):
                if ok and start is None:
                    start = i
                elif not ok and start is not None:
                    if i - start >= 2:
                        seg_c = None if colors is None else colors[start : i - 1]
                        seg_a = None if alphas is None else alphas[start : i - 1]
                        self.polyline(pts[start:i], color, width, alpha, additive, dash, seg_c, seg_a)
                    start = None
            return
        p = pts * self.ss
        # Cull polylines entirely outside the canvas.
        if (p[:, 0].max() < -50 or p[:, 0].min() > self.W + 50 or p[:, 1].max() < -50
                or p[:, 1].min() > self.H + 50):
            return
        layer = Image.new("RGBA", (self.W, self.H), (0, 0, 0, 0))
        d = ImageDraw.Draw(layer)
        w = max(1, int(round(width * self.ss)))
        if dash is not None:
            self._dashed(d, p, color, w, alpha, dash)
        elif colors is None and alphas is None:
            rgba = (*(int(round(c * 255)) for c in color), int(round(np.clip(alpha, 0, 1) * 255)))
            d.line([tuple(q) for q in p], fill=rgba, width=w, joint="curve")
        else:
            n = len(p) - 1
            for i in range(n):
                c = color if colors is None else tuple(colors[i])
                a = alpha if alphas is None else alpha * float(alphas[i])
                if a <= 0.003:
                    continue
                rgba = (*(int(round(np.clip(v, 0, 1) * 255)) for v in c), int(round(np.clip(a, 0, 1) * 255)))
                d.line([tuple(p[i]), tuple(p[i + 1])], fill=rgba, width=w)
        self._blend_layer(layer, additive)

    def _dashed(self, d: ImageDraw.ImageDraw, p: np.ndarray, color: Color, w: int, alpha: float,
                dash: tuple[float, float]) -> None:
        on, off = dash[0] * self.ss, dash[1] * self.ss
        rgba = (*(int(round(c * 255)) for c in color), int(round(np.clip(alpha, 0, 1) * 255)))
        phase = 0.0
        drawing = True
        for i in range(len(p) - 1):
            a, b = p[i], p[i + 1]
            seg = float(np.hypot(*(b - a)))
            if seg < 1e-9:
                continue
            t = 0.0
            while t < seg:
                limit = on if drawing else off
                step = min(limit - phase, seg - t)
                if drawing:
                    q0 = a + (b - a) * (t / seg)
                    q1 = a + (b - a) * ((t + step) / seg)
                    d.line([tuple(q0), tuple(q1)], fill=rgba, width=w)
                t += step
                phase += step
                if phase >= limit - 1e-9:
                    phase = 0.0
                    drawing = not drawing

    def polygon(self, pts: np.ndarray, color: Color, alpha: float = 1.0, outline: Color | None = None,
                outline_width: float = 1.0) -> None:
        pts = np.asarray(pts, dtype=np.float64)
        pts = pts[np.all(np.isfinite(pts), axis=1)]
        if len(pts) < 3:
            return
        layer = Image.new("RGBA", (self.W, self.H), (0, 0, 0, 0))
        d = ImageDraw.Draw(layer)
        fill = (*(int(round(c * 255)) for c in color), int(round(np.clip(alpha, 0, 1) * 255)))
        ol = None if outline is None else (*(int(round(c * 255)) for c in outline), 255)
        d.polygon([tuple(q) for q in pts * self.ss], fill=fill, outline=ol,
                  width=max(1, int(round(outline_width * self.ss))))
        self._blend_layer(layer)

    def circle(self, x: float, y: float, r: float, color: Color, alpha: float = 1.0,
               outline: Color | None = None, outline_width: float = 1.0, additive: bool = False) -> None:
        if r <= 0 or not (np.isfinite(x) and np.isfinite(y)):
            return
        layer = Image.new("RGBA", (self.W, self.H), (0, 0, 0, 0))
        d = ImageDraw.Draw(layer)
        cx, cy, rr = x * self.ss, y * self.ss, r * self.ss
        fill = (*(int(round(c * 255)) for c in color), int(round(np.clip(alpha, 0, 1) * 255)))
        ol = None if outline is None else (*(int(round(c * 255)) for c in outline), 255)
        d.ellipse([cx - rr, cy - rr, cx + rr, cy + rr], fill=fill if alpha > 0 else None, outline=ol,
                  width=max(1, int(round(outline_width * self.ss))))
        self._blend_layer(layer, additive)

    def paste_rgba(self, sprite: np.ndarray, x: float, y: float, additive: bool = False) -> None:
        """Composite a float RGBA sprite centred at output pixel (x, y)."""
        if not (np.isfinite(x) and np.isfinite(y)):
            return
        h, w = sprite.shape[:2]
        x0 = int(round(x * self.ss - w / 2.0))
        y0 = int(round(y * self.ss - h / 2.0))
        sx0, sy0 = max(0, -x0), max(0, -y0)
        dx0, dy0 = max(0, x0), max(0, y0)
        dx1, dy1 = min(self.W, x0 + w), min(self.H, y0 + h)
        if dx1 <= dx0 or dy1 <= dy0:
            return
        sub = sprite[sy0 : sy0 + (dy1 - dy0), sx0 : sx0 + (dx1 - dx0)]
        alpha = sub[..., 3:4]
        dst = self.rgb[dy0:dy1, dx0:dx1]
        if additive:
            dst += sub[..., :3] * alpha
        else:
            dst *= 1.0 - alpha
            dst += sub[..., :3] * alpha

    def segments(self, segs: list[tuple[np.ndarray, Color, float, float]]) -> None:
        """Draw many independent polylines in one layer.

        Each item is (points, colour, width, alpha) with points in output pixels.
        """
        if not segs:
            return
        layer = Image.new("RGBA", (self.W, self.H), (0, 0, 0, 0))
        d = ImageDraw.Draw(layer)
        for pts, color, width, alpha in segs:
            pts = np.asarray(pts, dtype=np.float64)
            pts = pts[np.all(np.isfinite(pts), axis=1)]
            if len(pts) < 2 or alpha <= 0:
                continue
            rgba = (*(int(round(float(v) * 255)) for v in color), int(round(min(1.0, float(alpha)) * 255)))
            d.line([tuple(q) for q in pts * self.ss], fill=rgba, width=max(1, int(round(width * self.ss))),
                   joint="curve")
        self._blend_layer(layer)

    def dots(self, pts: np.ndarray, radii: np.ndarray, colors: np.ndarray, alphas: np.ndarray,
             additive: bool = True) -> None:
        """Draw many small filled dots in a single layer."""
        pts = np.asarray(pts, dtype=np.float64)
        if len(pts) == 0:
            return
        layer = Image.new("RGBA", (self.W, self.H), (0, 0, 0, 0))
        d = ImageDraw.Draw(layer)
        for (x, y), r, col, a in zip(pts, radii, colors, alphas, strict=True):
            if not (np.isfinite(x) and np.isfinite(y)) or a <= 0.01:
                continue
            cx, cy = x * self.ss, y * self.ss
            rr = max(0.5, float(r) * self.ss)
            if cx < -rr or cy < -rr or cx > self.W + rr or cy > self.H + rr:
                continue
            fill = (*(int(round(float(v) * 255)) for v in col), int(round(min(1.0, float(a)) * 255)))
            d.ellipse([cx - rr, cy - rr, cx + rr, cy + rr], fill=fill)
        self._blend_layer(layer, additive)

    # -- light ---------------------------------------------------------------
    def glow(self, mask: np.ndarray, color: Color, radius: float, strength: float = 1.0) -> None:
        """Add a blurred copy of a float mask (H, W at supersampled size) as light."""
        if strength <= 0:
            return
        img = Image.fromarray(np.clip(mask * 255.0, 0, 255).astype(np.uint8), "L")
        img = img.filter(ImageFilter.GaussianBlur(max(0.3, radius * self.ss)))
        blurred = np.asarray(img, dtype=np.float32) / 255.0
        self.rgb += blurred[..., None] * np.asarray(color, dtype=np.float32) * strength

    def radial_glow(self, x: float, y: float, radius: float, color: Color, strength: float = 1.0,
                    power: float = 2.0, aspect: float = 1.0) -> None:
        """Analytic radial glow centred at output pixel (x, y)."""
        if radius <= 0 or not (np.isfinite(x) and np.isfinite(y)):
            return
        cx, cy, rr = x * self.ss, y * self.ss, radius * self.ss
        x0, x1 = int(max(0, cx - rr * aspect)), int(min(self.W, cx + rr * aspect + 1))
        y0, y1 = int(max(0, cy - rr)), int(min(self.H, cy + rr + 1))
        if x1 <= x0 or y1 <= y0:
            return
        yy, xx = np.mgrid[y0:y1, x0:x1]
        dist = np.sqrt(((xx - cx) / aspect) ** 2 + (yy - cy) ** 2) / rr
        fall = np.clip(1.0 - dist, 0.0, 1.0) ** power
        self.rgb[y0:y1, x0:x1] += fall[..., None] * np.asarray(color, dtype=np.float32) * strength

    # -- text ----------------------------------------------------------------
    def text(self, x: float, y: float, text: str, kind: str, size: float, color: Color,
             anchor: str = "la", alpha: float = 1.0, tracking: float = 0.0,
             shadow: float = 0.0) -> float:
        """Draw text; ``tracking`` is extra letter spacing in output pixels. Returns width."""
        fnt = font(kind, int(round(size * self.ss)))
        layer = Image.new("RGBA", (self.W, self.H), (0, 0, 0, 0))
        d = ImageDraw.Draw(layer)
        track = tracking * self.ss
        widths = [d.textlength(ch, font=fnt) for ch in text]
        total = sum(widths) + track * max(0, len(text) - 1)
        horiz, vert = anchor[0], anchor[1]
        px = x * self.ss
        if horiz == "m":
            px -= total / 2.0
        elif horiz == "r":
            px -= total
        fill = (*(int(round(c * 255)) for c in color), int(round(np.clip(alpha, 0, 1) * 255)))
        if tracking:
            for ch, w in zip(text, widths, strict=True):
                if shadow > 0:
                    d.text((px + shadow * self.ss, y * self.ss + shadow * self.ss), ch, font=fnt,
                           fill=(0, 0, 0, int(160 * alpha)), anchor="l" + vert)
                d.text((px, y * self.ss), ch, font=fnt, fill=fill, anchor="l" + vert)
                px += w + track
        else:
            if shadow > 0:
                d.text((px + shadow * self.ss, y * self.ss + shadow * self.ss), text, font=fnt,
                       fill=(0, 0, 0, int(160 * alpha)), anchor="l" + vert)
            d.text((px, y * self.ss), text, font=fnt, fill=fill, anchor="l" + vert)
        self._blend_layer(layer)
        return total / self.ss

    def text_width(self, text: str, kind: str, size: float, tracking: float = 0.0) -> float:
        fnt = font(kind, int(round(size * self.ss)))
        w = sum(fnt.getlength(ch) for ch in text) + tracking * self.ss * max(0, len(text) - 1)
        return w / self.ss

    # -- output --------------------------------------------------------------
    def finish(self, dither: bool = True) -> np.ndarray:
        img = np.clip(self.rgb, 0.0, None)
        # soft highlight roll-off keeps glows from clipping harshly
        img = np.where(img > 0.8, 0.8 + 0.2 * (1.0 - np.exp(-(img - 0.8) / 0.2)), img)
        if self.ss != 1:
            out = np.zeros((self.height, self.width, 3), dtype=np.float32)
            for c in range(3):
                ch = Image.fromarray(img[..., c].astype(np.float32), mode="F")
                out[..., c] = np.asarray(ch.resize((self.width, self.height), Image.Resampling.BOX))
            img = out
        if dither:
            rng = np.random.default_rng(7)
            noise = rng.triangular(-1.0, 0.0, 1.0, size=img.shape[:2]).astype(np.float32) / 255.0
            img = img + noise[..., None]
        return (np.clip(img, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


def starfield(width: int, height: int, seed: int = 3, density: float = 1.0,
              brightness: float = 1.0) -> np.ndarray:
    """Small background stars as float RGB (height, width, 3) at output resolution."""
    rng = np.random.default_rng(seed)
    img = np.zeros((height, width, 3), dtype=np.float32)
    n = int(width * height / 1400 * density)
    xs = rng.uniform(0, width, n)
    ys = rng.uniform(0, height, n)
    mags = rng.power(3.0, n)
    tints = rng.uniform(0, 1, n)
    for x, y, m, t in zip(xs, ys, mags, tints, strict=True):
        b = (0.10 + 0.9 * m**2.2) * brightness
        col = np.array([0.78 + 0.22 * t, 0.84, 1.0 - 0.22 * t], dtype=np.float32)
        ix, iy = int(x), int(y)
        fx, fy = x - ix, y - iy
        for dx, wx in ((0, 1 - fx), (1, fx)):
            for dy, wy in ((0, 1 - fy), (1, fy)):
                px, py = ix + dx, iy + dy
                if 0 <= px < width and 0 <= py < height:
                    img[py, px] += col * b * wx * wy
    return img


def value_noise(width: int, height: int, scale: float, seed: int) -> np.ndarray:
    """Smooth value noise in [0, 1]."""
    rng = np.random.default_rng(seed)
    gw, gh = max(2, int(width / scale) + 2), max(2, int(height / scale) + 2)
    grid = rng.random((gh, gw)).astype(np.float32)
    img = Image.fromarray(grid, mode="F").resize((width, height), Image.Resampling.BICUBIC)
    arr = np.asarray(img, dtype=np.float32)
    lo, hi = arr.min(), arr.max()
    return (arr - lo) / max(hi - lo, 1e-6)


def fbm(width: int, height: int, seed: int, octaves: int = 5, scale: float = 128.0) -> np.ndarray:
    total = np.zeros((height, width), dtype=np.float32)
    amp, norm = 1.0, 0.0
    for o in range(octaves):
        total += amp * value_noise(width, height, max(1.5, scale / 2**o), seed + 17 * o)
        norm += amp
        amp *= 0.5
    return total / norm


def smoothstep(a: float, b: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def angle_lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def rot2(theta: float) -> np.ndarray:
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, -s], [s, c]])
