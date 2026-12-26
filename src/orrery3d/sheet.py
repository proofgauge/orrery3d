"""Proof sheet (3x2 showcase of the six presets) and the demo GIF montage."""

from __future__ import annotations

import contextlib
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from orrery3d.canvas import font as _unused  # noqa: F401  (kept for API symmetry)
from orrery3d.export import check_gif_fps, check_size, encode_gif, frame_count, staged_output
from orrery3d.presets import PRESET_NAMES, PRESETS
from orrery3d.render import SceneOptions, render_frame

BG = (6, 7, 12)
LINE = (48, 42, 30)
TEXT = (238, 232, 218)
MUTED = (150, 142, 126)
ACCENT = (216, 179, 106)


def _font(size: int, kind: str = "sans"):
    from importlib import resources

    from PIL import ImageFont

    files = {"cinzel": ("Cinzel.ttf", 600), "cormorant": ("CormorantGaramond.ttf", 560),
             "italic": ("CormorantGaramond-Italic.ttf", 520), "mono": ("IBMPlexMono-Regular.ttf", None)}
    name, weight = files[kind]
    with resources.as_file(resources.files("orrery3d").joinpath("assets", name)) as path:
        fnt = ImageFont.truetype(str(path), max(4, int(size)))
    if weight:
        with contextlib.suppress(OSError, AttributeError):
            fnt.set_variation_by_axes([weight])
    return fnt


def tracked(draw: ImageDraw.ImageDraw, xy, text: str, fnt, fill, spacing: float = 2.0) -> float:
    x, y = xy
    for ch in text:
        draw.text((x, y), ch, font=fnt, fill=fill)
        x += draw.textlength(ch, font=fnt) + spacing
    return x


def build_proof_sheet(output: str | Path, *, cell_width: int = 800, seed: int | None = None,
                      columns: int = 3) -> Path:
    """Render every preset and lay them out as a labelled 3x2 grid."""
    if cell_width < 160:
        raise ValueError("cell_width must be at least 160")
    cw = cell_width
    ch = round(cw * 9 / 16)
    cols = max(1, columns)
    names = list(PRESET_NAMES)
    rows = (len(names) + cols - 1) // cols
    pad = round(cw * 0.05)
    gap = round(cw * 0.03)
    cap_h = round(cw * 0.105)
    header_h = round(cw * 0.19)
    footer_h = round(cw * 0.05)
    width = pad * 2 + cols * cw + (cols - 1) * gap
    height = header_h + rows * (ch + cap_h) + (rows - 1) * gap + footer_h

    canvas = Image.new("RGB", (width, height), BG)
    d = ImageDraw.Draw(canvas)
    s = cw / 800.0
    tracked(d, (pad, pad * 0.55), "ORRERY3D  ·  PROOF SHEET  ·  v1.0.0", _font(round(20 * s), "cinzel"), ACCENT,
            3.0 * s)
    d.text((pad - 2, pad * 0.55 + 32 * s), "Six Keplerian orrery & eclipse views", font=_font(round(50 * s), "cormorant"),
           fill=TEXT)
    sub = ("Analytic Kepler orbits  ·  3D tilted perspective  ·  brass & obsidian orrery  ·  retrograde loops  ·  "
           "umbra & penumbra  ·  comet tails  ·  Ptolemaic epicycles")
    d.text((pad, header_h - 34 * s), sub, font=_font(round(18 * s), "cormorant"), fill=MUTED)
    d.line([(pad, header_h - 10 * s), (width - pad, header_h - 10 * s)], fill=LINE, width=1)

    f_idx = _font(round(14 * s), "cinzel")
    f_name = _font(round(27 * s), "cormorant")
    f_desc = _font(round(16 * s), "italic")
    for i, name in enumerate(names):
        r, c = divmod(i, cols)
        x = pad + c * (cw + gap)
        y = header_h + r * (ch + cap_h + gap)
        img = render_frame(SceneOptions(preset=name, width=cw, height=ch, seed=seed), still=True)
        canvas.paste(Image.fromarray(img), (x, y))
        d.rectangle([x, y, x + cw - 1, y + ch - 1], outline=LINE, width=1)
        p = PRESETS[name]
        cy = y + ch + 10 * s
        tracked(d, (x + 2, cy + 8 * s), f"{i + 1:02d}", f_idx, ACCENT, 1.5 * s)
        d.text((x + 36 * s, cy - 4 * s), p.title, font=f_name, fill=TEXT)
        d.text((x + 37 * s, cy + 32 * s), p.description, font=f_desc, fill=MUTED)

    foot = "proofgauge / orrery3d   ·   CPU-only Keplerian renderer   ·   MIT"
    d.text((pad, height - footer_h + 4 * s), foot, font=_font(round(14 * s), "cormorant"), fill=MUTED)
    out = Path(output)
    with staged_output(out) as staged:
        canvas.save(staged, optimize=True)
    return out


def build_demo_gif(output: str | Path, *, width: int = 480, fps: int = 12, seconds_per_preset: float = 2.5,
                   presets: tuple[str, ...] | None = None, seed: int | None = None) -> Path:
    """Animated montage: each preset plays briefly, cross-faded into the next."""
    names = list(presets or PRESET_NAMES)
    height = round(width * 9 / 16)
    check_size(width, height)
    check_gif_fps(fps)
    n = max(2, frame_count(seconds_per_preset, fps))
    fade = max(1, round(0.5 * fps))
    clips = [SceneOptions(preset=name, width=width, height=height, seed=seed) for name in names]
    duration = (n + 2 * fade) / fps

    def sample(scene: SceneOptions, index: int) -> np.ndarray:
        return render_frame(scene, t=index / fps, duration=duration, still=False)

    out = Path(output)
    with tempfile.TemporaryDirectory(prefix="orrery3d-demo-") as tmp:
        seq = Path(tmp)
        for ci, scene in enumerate(clips):
            nxt = clips[(ci + 1) % len(clips)]
            for i in range(n + fade):
                # Each scene's first fade frames belong to the previous transition.
                # Continue from that point without replaying its opening.
                img = sample(scene, i + fade)
                if i >= n:
                    j = i - n
                    a = (j + 1) / (fade + 1)
                    incoming = sample(nxt, j)
                    mix = img.astype(np.float32) * (1 - a) + incoming.astype(np.float32) * a
                    img = (mix + 0.5).astype(np.uint8)
                index = ci * (n + fade) + i
                Image.fromarray(img).save(seq / f"frame_{index:05d}.png", compress_level=1)
        encode_gif(seq, out, fps, frames=len(clips) * (n + fade))
    return out
