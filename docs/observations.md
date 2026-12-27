# Mars observation exercise

This exercise uses the two-body model bundled with orrery3d. No web service, telescope or external data file is needed. The orbital elements in [bodies.py](../src/orrery3d/bodies.py) and the solver in [kepler.py](../src/orrery3d/kepler.py) define the experiment.

## 1. Find the four events

Run `orrery3d observe --events-only`. These are rounded values from the model.

| Event | Model day after J2000.0 | Ecliptic longitude | Earth–Mars distance (AU) |
| --- | ---: | ---: | ---: |
| Station I | 2100.49 | 53.34° | 0.5223 |
| Closest approach | 2128.67 | 47.87° | 0.4644 |
| Opposition | 2136.89 | 44.98° | 0.4704 |
| Station II | 2169.78 | 38.19° | 0.6092 |

Subtract the unrounded station times. Mars moves westward against the background for about 69.30 days. Closest approach precedes opposition by about 8.22 days. The two planets move on different ellipses, so the instant their projected directions line up need not minimize the distance between them.

## 2. Compare the geometry

```sh
orrery3d render -p mars-retrograde --event closest_approach -o nearest.png
orrery3d render -p mars-retrograde --event opposition -o opposition.png
orrery3d observe -o measurements/mars.csv
orrery3d observe --samples 421 -o measurements/mars.json
```

The left panel looks down on the orbits. A bright line runs from Earth through Mars. The right panel looks out from Earth, with east to the left and north up. Orange marks retrograde motion on the travelled track. The dashed line shows what comes next. The four numbered markers correspond to the event rows.

Graph `longitude_deg` against `day_j2000` in a spreadsheet. The slope changes sign at each station. Plot `distance_au` to see its minimum before opposition. For a uniform time step, filter out rows with a nonempty `event` first.

## 3. Reproduce the measurements in Python

```python
from orrery3d import mars_observations, observe_mars

first, nearest, opposition, second = mars_observations(events_only=True)
print(round(second.day_j2000 - first.day_j2000, 2))        # 69.30
print(round(opposition.day_j2000 - nearest.day_j2000, 2))  # 8.22
print(observe_mars(0.5).motion)                            # retrograde
```

Both table formats use the same rows. The JSON object also records the epoch, model and time bounds. Read its `observations` array. The CSV header contains the field names. The default grid includes both endpoints. Choose between 2 and 10001 regular samples. Additional event rows are inserted in chronological order.

| Field | Meaning |
| --- | --- |
| `day_j2000` | Model days after J2000.0, Julian date 2451545.0 TT |
| `progress` | Fraction of the scene from day 2032 through day 2242, suitable for `--days` |
| `longitude_deg`, `latitude_deg` | Geocentric ecliptic coordinates in degrees referenced to the fixed J2000 frame |
| `distance_au` | Geometric distance from Earth's center to Mars in astronomical units |
| `longitude_rate_deg_day` | Eastward longitude rate, negative during retrograde motion |
| `distance_rate_au_day` | Range rate in AU/day, positive when Mars is receding |
| `opposition_offset_deg` | Signed longitude difference from the direction opposite the Sun |
| `motion` | `direct`, `stationary` or `retrograde` |
| `event` | Event identifier, empty for ordinary samples |

## How the model works

Let `g = Mars − Earth` be the geocentric position and `v` its time derivative, both evaluated at the same model time. The longitude rate in radians per day is `(g.x * v.y − g.y * v.x) / (g.x² + g.y²)`. The range rate is `dot(g, v) / length(g)`. The solver bisects the zeros of those rates and of the signed offset from the antisolar longitude in this single opposition window. Increasing the table sample count leaves the event times unchanged.

Stationary refers to ecliptic longitude. Mars can still move in latitude. Likewise, opposition compares longitudes and permits nonzero latitude. The printed digits enable reproducible comparisons within this fixed-element model. It omits light travel time, perturbations, precession, aberration and observing-site corrections.

## Reading the other diagrams

- The eclipse uses a surface observer at the gold point on Earth's day side. The Moon crosses a schematic straight path. Contacts occur when the angular center separation crosses the sum or difference of the two angular radii. The corona and brief diamond ring are illustrative. Distances and radii are exaggerated, and progress carries no calendar or duration prediction.
- Halley's comet sweeps from −140° to +140° of true anomaly. The day counter follows one continuous passage through perihelion. Equal steps in this scene correspond to equal angle increments, with unequal elapsed times.
- The epicycle diagram illustrates a historical construction. Planet sizes, moon separation, star fields, belts and surface patterns are illustrative throughout the presets.
