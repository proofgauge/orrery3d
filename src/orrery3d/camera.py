"""Tilted 3D perspective camera for the orrery views."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Camera:
    """Perspective camera orbiting the target.

    azimuth: rotation around the vertical (ecliptic z) axis, degrees.
    tilt: camera elevation above the ecliptic plane, degrees (90 = top-down,
        small values = grazing view).
    fov: vertical field of view, degrees.
    """

    azimuth: float = -22.0
    tilt: float = 56.0
    fov: float = 32.0
    target: tuple[float, float, float] = (0.0, 0.0, 0.0)
    distance: float = 10.0
    roll: float = 0.0

    def __post_init__(self) -> None:
        self.tilt = float(np.clip(self.tilt, 3.0, 90.0))
        if not 5.0 <= self.fov <= 120.0:
            raise ValueError("fov must be between 5 and 120 degrees")

    # -- basis ---------------------------------------------------------------
    def eye(self) -> np.ndarray:
        az = np.radians(self.azimuth)
        el = np.radians(self.tilt)
        # Azimuth 0 places the camera on the -y axis looking toward +y.
        offset = np.array([np.sin(az) * np.cos(el), -np.cos(az) * np.cos(el), np.sin(el)])
        return np.asarray(self.target, dtype=np.float64) + self.distance * offset

    def basis(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        eye = self.eye()
        fwd = np.asarray(self.target, dtype=np.float64) - eye
        fwd /= np.linalg.norm(fwd)
        world_up = np.array([0.0, 0.0, 1.0])
        if abs(np.dot(fwd, world_up)) > 0.9999:
            world_up = np.array([0.0, 1.0, 0.0])
        right = np.cross(fwd, world_up)
        right /= np.linalg.norm(right)
        up = np.cross(right, fwd)
        if self.roll:
            r = np.radians(self.roll)
            right, up = right * np.cos(r) + up * np.sin(r), up * np.cos(r) - right * np.sin(r)
        return eye, right, up, fwd

    def view(self, points: np.ndarray) -> np.ndarray:
        """World -> camera coordinates (x right, y up, z forward depth)."""
        pts = np.atleast_2d(np.asarray(points, dtype=np.float64))
        eye, right, up, fwd = self.basis()
        rel = pts - eye
        return np.stack([rel @ right, rel @ up, rel @ fwd], axis=-1)

    def project(self, points: np.ndarray, width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
        """Project world points to pixel coordinates.

        Returns (xy, depth) where xy has shape (N, 2) and depth is the camera-space
        forward distance (larger = farther). Points behind the camera get NaN xy.
        """
        v = self.view(points)
        f = (height / 2.0) / np.tan(np.radians(self.fov) / 2.0)
        z = v[:, 2]
        safe = np.where(z > 1e-6, z, np.nan)
        x = width / 2.0 + f * v[:, 0] / safe
        y = height / 2.0 - f * v[:, 1] / safe
        return np.stack([x, y], axis=-1), z

    def scale_at(self, point: np.ndarray, height: int) -> float:
        """Pixels per world unit at the depth of ``point`` (for sizing spheres)."""
        z = self.view(np.asarray(point, dtype=np.float64).reshape(1, 3))[0, 2]
        f = (height / 2.0) / np.tan(np.radians(self.fov) / 2.0)
        return float(f / max(z, 1e-6))

    def fit(self, points: np.ndarray, width: int, height: int, margin: float = 0.9,
            iterations: int = 40) -> Camera:
        """Move the camera along its view axis until ``points`` fill the frame."""
        pts = np.atleast_2d(np.asarray(points, dtype=np.float64))
        lo, hi = 1e-3, 1e5
        best = self.distance
        for _ in range(iterations):
            mid = np.sqrt(lo * hi)
            self.distance = mid
            xy, depth = self.project(pts, width, height)
            ok = np.all(depth > 1e-6) and np.all(np.isfinite(xy))
            if ok:
                ext_x = np.max(np.abs(xy[:, 0] - width / 2.0)) / (width / 2.0)
                ext_y = np.max(np.abs(xy[:, 1] - height / 2.0)) / (height / 2.0)
                ok = max(ext_x, ext_y) <= margin
            if ok:
                best = mid
                hi = mid
            else:
                lo = mid
        self.distance = best
        return self

    def light_direction_view(self, point: np.ndarray, light: np.ndarray | None = None) -> np.ndarray:
        """Direction from ``point`` toward the light (default origin) in view space."""
        light = np.zeros(3) if light is None else np.asarray(light, dtype=np.float64)
        d = light - np.asarray(point, dtype=np.float64)
        n = np.linalg.norm(d)
        if n < 1e-12:
            return np.array([0.0, 0.0, -1.0])
        d = d / n
        _, right, up, fwd = self.basis()
        return np.array([d @ right, d @ up, -(d @ fwd)])
