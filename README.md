# orrery3d

Procedural Keplerian solar-system orrery, Mars retrograde loop and solar eclipse simulator. CPU-only Python (NumPy + Pillow, ffmpeg for GIF/MP4).

![orrery3d demo](docs/demo.gif)

![orrery3d proof sheet](docs/proof-sheet.png)

## Features

- **Analytic orbital mechanics**: solves Kepler's equation `M = E − e·sin E` by Newton–Raphson (stable up to e ≈ 0.99) and places every body from real J2000 elements: semi-major axis, eccentricity, inclination, node and periapsis.
- **3D tilted perspective camera**: adjustable tilt and azimuth, depth-sorted planets, crisp anti-aliased orbital ellipses from 2× supersampling.
- **Brass-and-obsidian orrery**: engraved degree ring with 1°/5°/30° ticks, zodiac band, brass orbit rails and apsidal lines.
- **Shaded worlds**: lit spheres with the Sun as the light source, Earth clouds and continents, Jupiter's bands and Great Red Spot, Saturn's rings with the Cassini division split into back and front halves, and Earth's Moon.
- **Retrograde geometry**: Earth-to-Mars sightlines plus a geocentric sky chart of the apparent loop, with stationary points and opposition marked.
- **Eclipse geometry**: common tangents of the Sun and Moon give the umbra cone, its apex and the diverging penumbra, next to a telescopic diamond-ring totality view.
- **Comet tails**: Halley's ion tail points straight away from the Sun, and the dust tail curves and lags behind along the orbit.

## Presets

| Preset | Description |
| --- | --- |
| `inner-solar` | Mercury, Venus, Earth with its Moon and Mars on a precision brass-and-obsidian orrery |
| `outer-giants` | Jupiter, ringed Saturn, Uranus and Neptune inside a dusty Kuiper belt |
| `mars-retrograde` | Earth-to-Mars sightlines tracing the classic apparent retrograde loop |
| `solar-eclipse` | Sun–Moon–Earth umbra and penumbra cones with a diamond-ring totality inset |
| `halley-comet` | High-eccentricity orbit with ion and dust tails streaming away from the Sun |
| `ptolemaic-epicycles` | Antique geocentric parchment diagram of deferent, epicycle and retrograde loops |

## Install

```bash
pip install git+https://github.com/proofgauge/orrery3d
# ffmpeg is needed for GIF/MP4 export
```

## Quickstart

```bash
orrery3d list
orrery3d render -p inner-solar -o inner.png --resolution 1920x1080
orrery3d render -p mars-retrograde -o retro.mp4 --duration 8 --fps 24
orrery3d render -p halley-comet -o halley.gif --resolution 640x360 --fps 15 --tilt 35
orrery3d sheet -o proof-sheet.png
orrery3d studio --open
```

## CLI reference

```
orrery3d render [-p PRESET] [-o OUTPUT] [-f png|gif|mp4]
                [--tilt DEG] [--azimuth DEG] [--speed X] [--days D] [--trails X]
                [--seed N] [--no-labels]
                [--duration S] [--fps N] [--resolution WxH] [--progress] [--json]
orrery3d sheet  [-o proof-sheet.png] [--cell-width 800] [--seed N]
orrery3d demo   [-o demo.gif] [--width 480] [--fps 12]
orrery3d studio [--host 127.0.0.1] [--port 8765] [--open]
orrery3d list
```

- `--tilt` is the camera elevation above the ecliptic (90 = top-down). `--azimuth` rotates the view around it.
- `--speed` multiplies the preset pacing of animations.
- `--days` sets the epoch: simulated days for `inner-solar` and `outer-giants` (and the still's start time for animations). For the other presets it is the progress from 0 to 1, for example `--days 0.5` for mid-eclipse.
- `--trails` scales orbital trail length; `0` turns trails off.

## Python API

```python
from PIL import Image

from orrery3d import Orbit, render_frame, SceneOptions, solve_kepler
from orrery3d.export import render_to_file

E = solve_kepler(1.0, 0.5)                 # eccentric anomaly for M = 1 rad, e = 0.5
mars = Orbit(1.52368, 0.0934, 1.85, 49.558, 286.502, 19.373)
print(mars.position(100.0), mars.period)    # heliocentric AU, days

frame = render_frame(SceneOptions(preset="outer-giants", width=1280, height=720, tilt=35))
Image.fromarray(frame).save("giants.png")

render_to_file("eclipse.mp4", "solar-eclipse", width=1920, height=1080, duration=8, fps=30)
```

## orrery3d studio

`orrery3d studio` starts a local dark-mode web UI (standard-library `http.server`, no extra dependencies) at <http://127.0.0.1:8765/>. Pick a preset, move the tilt, azimuth, speed, trail and epoch sliders, scrub or play the timeline for a live preview, and export PNG, GIF or MP4 at the resolution you choose.

## Fonts

Cinzel, Cormorant Garamond and IBM Plex Mono are bundled under the SIL Open Font License 1.1 (see `src/orrery3d/assets/OFL.txt`).

## License

MIT © 2026 proofgauge
