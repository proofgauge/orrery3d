# orrery3d

Procedural Keplerian solar-system orrery, Mars retrograde loop and solar eclipse simulator. CPU-only Python (NumPy + Pillow, ffmpeg for GIF/MP4).

![Mars at model opposition, with a heliocentric view and an Earth-based sky chart](docs/mars-opposition.png)

**When is Mars closest to Earth?** In this model, closest approach occurs 8.22 days before opposition. The chart, local studio, CSV and JSON tables all use the same orbital calculations. Try the [Mars observation exercise](docs/observations.md) to reproduce the result.

This is a teaching model with fixed orbital elements, enlarged bodies and illustrative textures. Use a current astronomical ephemeris for real observing dates. The eclipse is a schematic cross-section.

## Features

- **Analytic orbital mechanics**: solves Kepler's equation `M = E − e·sin E` by Newton–Raphson (stable up to e ≈ 0.99) and uses approximate J2000 elements for the eight planets.
- **3D tilted perspective camera**: adjustable tilt and azimuth, depth-sorted planets, crisp anti-aliased orbital ellipses from 2× supersampling.
- **Brass-and-obsidian orrery**: engraved degree ring with 1°/5°/30° ticks, zodiac band, brass orbit rails and apsidal lines.
- **Shaded worlds**: lit spheres with the Sun as the light source, Earth clouds and continents, Jupiter's bands and Great Red Spot, Saturn's rings with the Cassini division split into back and front halves, and Earth's Moon.
- **Retrograde geometry**: Earth-to-Mars sightlines plus a geocentric sky chart of the apparent loop. The two stations, closest approach and longitude opposition are calculated independently of the plotted samples.
- **Eclipse geometry**: common tangents of the Sun and Moon give the umbra cone, its apex and the diverging penumbra, next to a changing view from a marked surface observer. Contact phases follow the two angular disk radii and their separation.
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
orrery3d observe --events-only
orrery3d observe -o observations/mars.csv
orrery3d render -p mars-retrograde --event opposition --resolution 960x540 -o opposition.png
orrery3d render -p inner-solar -o inner.png --resolution 1920x1080
orrery3d render -p mars-retrograde -o retro.mp4 --duration 8 --fps 24
orrery3d render -p halley-comet -o halley.gif --resolution 640x360 --fps 15 --tilt 35
orrery3d sheet -o proof-sheet.png
orrery3d studio --open
```

## CLI reference

```
orrery3d render [-p PRESET] [-o OUTPUT] [-f png|gif|mp4]
                [--tilt DEG] [--azimuth DEG] [--speed X] [--days D | --event EVENT] [--trails X]
                [--seed N] [--no-labels]
                [--duration S] [--fps N] [--resolution WxH] [--progress] [--json]
orrery3d observe [-o TABLE] [-f csv|json] [--samples N | --events-only]
orrery3d sheet  [-o proof-sheet.png] [--cell-width 800] [--seed N]
orrery3d demo   [-o demo.gif] [--width 480] [--fps 12]
orrery3d studio [--host 127.0.0.1] [--port 8765] [--open]
orrery3d list
```

- `--tilt` sets camera elevation above the ecliptic (90 = top-down). `--azimuth` rotates the view. The eclipse and Ptolemaic diagrams use fixed projections.
- `--days` sets a still's position or the animation's starting point. For `inner-solar` and `outer-giants`, supply model days from J2000.0. Other presets use progress from 0 to 1, for example `--days 0.5` for mid-eclipse or Halley's perihelion.
- `--event` selects `station_1`, `closest_approach`, `opposition` or `station_2` in `mars-retrograde`. The exact progress comes from the selected row in `observe --events-only`.
- `--speed` multiplies animation pacing. Zero freezes the starting point. Diagrams wrap after progress 1. `--trails 0` hides orbital trails.
- `observe` writes CSV to standard output by default or infers CSV/JSON from the output suffix. The default table has 211 daily samples and four additional event rows. `--samples` changes the uniform grid only.

## Export checks

`--format` selects the actual container even with an extensionless path.
MP4 sends RGB frames directly to FFmpeg with libx264. Odd dimensions are
padded to even dimensions for YUV 4:2:0. The JSON report gives the encoded
size. For example, the commands below should report six H.264 frames at
232 × 132 and a duration of one second.

```bash
orrery3d render -p mars-retrograde --event opposition --resolution 231x131 \
  --duration 1 --fps 6 --format mp4 --json -o mars-video
ffprobe -v error -show_entries stream=codec_name,width,height,nb_frames,duration mars-video
```

GIF export and the demo keep a temporary PNG sequence on disk. Separate
palette and encoding passes avoid holding the decoded animation in memory.
Allow temporary space for all frames. GIF delays have 10 ms precision.
The last delay closes the timeline at the nearest centisecond for the
rendered frame count. Use 10–30 fps for playback across common viewers.
Some viewers clamp very short delays.

`render`, `demo` and `sheet` write a temporary file beside the destination
and replace it only after success. Use a regular file path in a writable
directory. An interrupted render or encoder failure leaves the previous
file in place. A successful export replaces that file.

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

Select **Mars Retrograde** to jump to a model event or download the full CSV or JSON table. A PNG captures the current timeline position. GIF and MP4 exports begin at the configured start.

## Reproduce and test

From a checkout, install the development dependencies and run the suite.

```bash
python -m pip install -e ".[dev]"
python -m pytest
ruff check
```

The [original demo](docs/demo.gif) and [original proof sheet](docs/proof-sheet.png) illustrate the six presets in v1.0.0. Generate current examples with `orrery3d demo` and `orrery3d sheet`. The commands use only the bundled model, fonts and procedural graphics.

## Fonts

Cinzel, Cormorant Garamond and IBM Plex Mono are bundled under the SIL Open Font License 1.1 (see `src/orrery3d/assets/OFL.txt`).

## License

MIT © 2026 proofgauge

### Check keyboard access and preview sizing

The check verifies form labels and confirms that the preview and controls fit at eight window widths, including 320 px.

Start Studio on the loopback interface. With Node.js, Playwright and its Chromium
browser installed for testing, run this command in another terminal from the
repository root, substituting the local URL printed by Studio.

```sh
node tests/check-studio.cjs http://127.0.0.1:8000/
```

Set `STUDIO_BROWSER` to `firefox` or `webkit` to run the same test with the
corresponding installed Playwright browser.
