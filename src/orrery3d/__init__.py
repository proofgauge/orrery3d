"""orrery3d: procedural Keplerian solar-system orrery, retrograde loop and eclipse simulator."""

from orrery3d.kepler import Orbit, solve_kepler
from orrery3d.presets import PRESET_NAMES, PRESETS, Preset
from orrery3d.render import SceneOptions, render_frame

__version__ = "1.0.0"
__all__ = [
    "PRESETS",
    "PRESET_NAMES",
    "Orbit",
    "Preset",
    "SceneOptions",
    "__version__",
    "render_frame",
    "solve_kepler",
]
