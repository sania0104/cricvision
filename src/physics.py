"""Trajectory fitting, prediction, and LBW decision logic."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .geometry import PITCH_LENGTH_M, STUMP_HEIGHT_M, STUMP_WIDTH_M, classify_length


@dataclass(frozen=True)
class TrajectoryModel:
    observed: np.ndarray
    predicted: np.ndarray
    speed_kph: float
    swing_degrees: float
    pitch_point: str
    impact_point: tuple[float, float, float]
    verdict: str
    verdict_reason: str
    # --- stump-end view fields ---
    stump_x: float          # lateral (m) where ball crosses stump plane
    stump_h: float          # height (m) at stump plane
    impact_height: float    # estimated height at pad contact
    hit_zone: str           # "hitting" | "missing_leg" | "missing_off" | "over_stumps"
    confidence: int         # 0-100 broadcast-style confidence %


def _poly_predict(t: np.ndarray, values: np.ndarray, future_t: np.ndarray, degree: int = 2) -> np.ndarray:
    degree = min(degree, max(1, len(values) - 1))
    coeffs = np.polyfit(t, values, degree)
    return np.polyval(coeffs, future_t)


def build_trajectory(world_xy: np.ndarray, frames: np.ndarray, fps: float) -> TrajectoryModel:
    """Fit a smooth 3D trajectory and extrapolate it to the stump plane."""

    if len(world_xy) < 3:
        raise ValueError("At least three tracked points are needed for trajectory fitting.")

    order = np.argsort(frames)
    frames = np.asarray(frames, dtype=np.float64)[order]
    world_xy = np.asarray(world_xy, dtype=np.float64)[order]

    t = (frames - frames[0]) / max(fps, 1.0)
    if np.allclose(t, t[0]):
        t = np.linspace(0, max(len(world_xy) - 1, 1) / max(fps, 1.0), len(world_xy))

    x = world_xy[:, 0]
    y = np.clip(world_xy[:, 1], 0.0, PITCH_LENGTH_M)
    progress = (y - np.nanmin(y)) / max(np.nanmax(y) - np.nanmin(y), 1e-6)
    height = np.maximum(0.04, 1.65 * 4.0 * progress * (1.0 - progress) + 0.08)

    observed = np.column_stack([x, y, height])

    target_y = PITCH_LENGTH_M
    if len(y) >= 2 and abs(y[-1] - y[-2]) > 1e-6:
        seconds_to_stumps = (target_y - y[-1]) / ((y[-1] - y[-2]) / max(t[-1] - t[-2], 1e-6))
        end_t = max(t[-1] + 0.15, t[-1] + min(max(seconds_to_stumps, 0.2), 1.5))
    else:
        end_t = t[-1] + 1.0

    future_t = np.linspace(t[0], end_t, max(40, len(t) * 2))
    pred_x = _poly_predict(t, x, future_t, degree=2)
    pred_y = np.clip(_poly_predict(t, y, future_t, degree=2), 0.0, PITCH_LENGTH_M + 1.0)
    pred_h = np.clip(_poly_predict(t, height, future_t, degree=2), 0.0, 3.0)
    predicted = np.column_stack([pred_x, pred_y, pred_h])

    if len(observed) > 1:
        distance_m = np.linalg.norm(observed[-1] - observed[0])
        duration_s = max(t[-1] - t[0], 1e-6)
        speed_kph = float(distance_m / duration_s * 3.6)
    else:
        speed_kph = 0.0

    lateral_drift = x[-1] - x[0]
    forward = max(y[-1] - y[0], 1e-6)
    swing_degrees = float(np.degrees(np.arctan2(lateral_drift, forward)))

    impact_idx = int(np.argmax(y))
    impact = tuple(float(v) for v in observed[impact_idx])
    distance_from_batter = max(PITCH_LENGTH_M - impact[1], 0.0)
    pitch_point = classify_length(distance_from_batter)

    # --- Stump-plane crossing ---
    stump_idx = int(np.argmin(np.abs(predicted[:, 1] - PITCH_LENGTH_M)))
    stump_x = float(predicted[stump_idx, 0])
    stump_h = float(predicted[stump_idx, 2])

    # Height at pad impact (where pitch_m is highest observed)
    impact_height = float(observed[impact_idx, 2])

    half_w = STUMP_WIDTH_M / 2.0
    in_line = abs(impact[0]) <= STUMP_WIDTH_M * 1.5

    # Classify hit zone
    hits_lateral = abs(stump_x) <= half_w
    hits_vertical = 0.0 <= stump_h <= STUMP_HEIGHT_M
    if hits_lateral and hits_vertical:
        hit_zone = "hitting"
    elif stump_x < -half_w:
        hit_zone = "missing_leg"
    elif stump_x > half_w:
        hit_zone = "missing_off"
    else:
        hit_zone = "over_stumps"

    # Confidence: higher when margins are large
    lateral_margin = max(0.0, half_w - abs(stump_x))   # 0 → edge of stumps
    height_margin = max(0.0, STUMP_HEIGHT_M - stump_h) if stump_h >= 0 else 0.0
    if hit_zone == "hitting":
        confidence = int(min(99, 70 + lateral_margin / half_w * 20 + height_margin / STUMP_HEIGHT_M * 9))
    else:
        edge_dist = max(abs(stump_x) - half_w, max(stump_h - STUMP_HEIGHT_M, 0.0))
        confidence = int(min(99, 60 + min(edge_dist * 40, 35)))

    if in_line and hit_zone == "hitting":
        verdict = "LBW: OUT"
        reason = "Impact is in line and the extrapolated path intersects the stumps."
    elif not in_line:
        verdict = "MISSING LINE"
        reason = "Impact is outside the stump line."
    elif hit_zone in ("missing_leg", "missing_off"):
        verdict = "MISSING LEG/OFF"
        reason = "The projected ball path passes outside stump width."
    else:
        verdict = "BOUNCING OVER"
        reason = "The projected ball path is above stump height."

    return TrajectoryModel(
        observed=observed,
        predicted=predicted,
        speed_kph=speed_kph,
        swing_degrees=swing_degrees,
        pitch_point=pitch_point,
        impact_point=impact,
        verdict=verdict,
        verdict_reason=reason,
        stump_x=stump_x,
        stump_h=stump_h,
        impact_height=impact_height,
        hit_zone=hit_zone,
        confidence=confidence,
    )
