"""orrery3d: procedural Keplerian solar-system orrery, retrograde loop and eclipse simulator."""

from orrery3d.kepler import Orbit, solve_kepler
from orrery3d.observations import MarsObservation, mars_observations, observe_mars
from orrery3d.presets import PRESET_NAMES, PRESETS, Preset
from orrery3d.render import SceneOptions, render_frame

__version__ = "1.0.0"
__all__ = [
    "PRESETS",
    "PRESET_NAMES",
    "MarsObservation",
    "Orbit",
    "Preset",
    "SceneOptions",
    "__version__",
    "mars_observations",
    "observe_mars",
    "render_frame",
    "solve_kepler",
]
