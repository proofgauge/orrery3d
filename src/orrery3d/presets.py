"""The six curated astronomical presets."""

from __future__ import annotations

from dataclasses import dataclass, field, replace


@dataclass(frozen=True)
class Preset:
    name: str
    title: str
    description: str
    scene: str
    tilt: float
    azimuth: float
    still_days: float  # J2000 days for inner/outer, otherwise normalized scene progress
    span_days: float  # actual model days where applicable
    trails: float = 1.0
    caption: str = ""
    extra: dict = field(default_factory=dict)


PRESETS: dict[str, Preset] = {
    p.name: p
    for p in [
        Preset(
            "inner-solar",
            "Inner Solar System",
            "Mercury, Venus, Earth with its Moon and Mars on a precision brass-and-obsidian orrery",
            "inner",
            tilt=52.0,
            azimuth=-24.0,
            still_days=40.0,
            span_days=176.0,
            caption="Heliocentric brass orrery · Keplerian ellipses",
        ),
        Preset(
            "outer-giants",
            "Outer Giants",
            "Jupiter, ringed Saturn, Uranus and Neptune inside a dusty Kuiper belt",
            "outer",
            tilt=46.0,
            azimuth=18.0,
            still_days=4200.0,
            span_days=11000.0,
            caption="Gas and ice giants · Kuiper dust ring",
        ),
        Preset(
            "mars-retrograde",
            "Mars Retrograde",
            "Earth-to-Mars sightlines tracing the classic apparent retrograde loop",
            "retrograde",
            tilt=58.0,
            azimuth=-15.0,
            still_days=1.0,
            span_days=210.0,
            caption="Earth overtakes Mars · fixed J2000 orbits",
        ),
        Preset(
            "solar-eclipse",
            "Solar Eclipse",
            "Sun-Moon-Earth umbra and penumbra cones with a diamond-ring totality inset",
            "eclipse",
            tilt=24.0,
            azimuth=-30.0,
            still_days=0.5,
            span_days=0.0,
            caption="Schematic geometry · sizes and distances exaggerated",
        ),
        Preset(
            "halley-comet",
            "Halley's Comet",
            "High-eccentricity orbit with ion and dust tails streaming away from the Sun",
            "halley",
            tilt=50.0,
            azimuth=-20.0,
            still_days=0.66,
            span_days=0.0,
            caption="1P/Halley · e = 0.967 · ion and dust tails",
        ),
        Preset(
            "ptolemaic-epicycles",
            "Ptolemaic Epicycles",
            "Antique geocentric parchment diagram of deferent, epicycle and retrograde loops",
            "ptolemaic",
            tilt=90.0,
            azimuth=0.0,
            still_days=0.62,
            span_days=0.0,
            caption="Deferent and epicycle · antique geocentric model",
        ),
    ]
}

PRESET_NAMES: tuple[str, ...] = tuple(PRESETS)


def get_preset(preset: str | Preset) -> Preset:
    if isinstance(preset, Preset):
        return preset
    try:
        return PRESETS[preset]
    except KeyError as exc:
        raise ValueError(f"unknown preset {preset!r}; choose from {', '.join(PRESET_NAMES)}") from exc


def with_overrides(preset: str | Preset, **overrides) -> Preset:
    base = get_preset(preset)
    clean = {k: v for k, v in overrides.items() if v is not None}
    unknown = set(clean) - {"tilt", "azimuth", "trails", "still_days"}
    if unknown:
        raise TypeError(f"unknown preset override(s): {', '.join(sorted(unknown))}")
    return replace(base, **clean) if clean else base
