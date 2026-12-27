"""Pitch calibration and pixel-to-pitch geometry helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np

PITCH_LENGTH_M = 20.1168
PITCH_WIDTH_M = 3.05
STUMP_WIDTH_M = 0.2286
STUMP_HEIGHT_M = 0.711


@dataclass(frozen=True)
class PitchCalibration:
    """Maps image pixels to a top-down pitch coordinate system in meters."""

    image_points: np.ndarray
    pitch_width_m: float = PITCH_WIDTH_M
    pitch_length_m: float = PITCH_LENGTH_M

    @property
    def world_points(self) -> np.ndarray:
        half_width = self.pitch_width_m / 2.0
        return np.array(
            [
                [-half_width, self.pitch_length_m],
                [half_width, self.pitch_length_m],
                [-half_width, 0.0],
                [half_width, 0.0],
            ],
            dtype=np.float32,
        )

    @property
    def matrix(self) -> np.ndarray:
        return homography(self.image_points, self.world_points)


def default_pitch_corners(width: int, height: int) -> np.ndarray:
    """Return a conservative behind-the-umpire pitch trapezoid."""

    return np.array(
        [
            [width * 0.43, height * 0.20],
            [width * 0.57, height * 0.20],
            [width * 0.22, height * 0.90],
            [width * 0.78, height * 0.90],
        ],
        dtype=np.float32,
    )


def order_pitch_points(points: Sequence[Sequence[float]]) -> np.ndarray:
    """Order points as top-left, top-right, bottom-left, bottom-right."""

    pts = np.asarray(points, dtype=np.float32).reshape(4, 2)
    by_y = pts[np.argsort(pts[:, 1])]
    top = by_y[:2][np.argsort(by_y[:2, 0])]
    bottom = by_y[2:][np.argsort(by_y[2:, 0])]
    return np.vstack([top[0], top[1], bottom[0], bottom[1]]).astype(np.float32)


def homography(src: Sequence[Sequence[float]], dst: Sequence[Sequence[float]]) -> np.ndarray:
    """Compute a 3x3 projective transform with a NumPy DLT fallback."""

    src_arr = np.asarray(src, dtype=np.float64).reshape(4, 2)
    dst_arr = np.asarray(dst, dtype=np.float64).reshape(4, 2)

    try:
        import cv2  # type: ignore

        matrix = cv2.getPerspectiveTransform(src_arr.astype(np.float32), dst_arr.astype(np.float32))
        return matrix.astype(np.float64)
    except Exception:
        rows: list[list[float]] = []
        for (x, y), (u, v) in zip(src_arr, dst_arr):
            rows.append([-x, -y, -1, 0, 0, 0, u * x, u * y, u])
            rows.append([0, 0, 0, -x, -y, -1, v * x, v * y, v])
        _, _, vt = np.linalg.svd(np.asarray(rows, dtype=np.float64))
        h = vt[-1].reshape(3, 3)
        return h / h[2, 2]


def transform_points(points: Iterable[Sequence[float]], matrix: np.ndarray) -> np.ndarray:
    pts = np.asarray(list(points), dtype=np.float64).reshape(-1, 2)
    if len(pts) == 0:
        return np.empty((0, 2), dtype=np.float64)
    homo = np.c_[pts, np.ones(len(pts))]
    mapped = homo @ matrix.T
    mapped[:, 0] /= mapped[:, 2]
    mapped[:, 1] /= mapped[:, 2]
    return mapped[:, :2]


def polygon_from_corners(points: Sequence[Sequence[float]]) -> list[tuple[int, int]]:
    ordered = order_pitch_points(points)
    return [(int(x), int(y)) for x, y in [ordered[0], ordered[1], ordered[3], ordered[2]]]


def classify_length(distance_from_batter_m: float) -> str:
    """Classify a bounce/impact point using common cricket length bands."""

    if distance_from_batter_m < 2.0:
        return "Yorker"
    if distance_from_batter_m < 5.0:
        return "Full"
    if distance_from_batter_m < 8.0:
        return "Good Length"
    if distance_from_batter_m < 12.0:
        return "Back of Length"
    return "Short"
