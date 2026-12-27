"""OpenCV-based cricket ball tracking and replay overlay rendering."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class Detection:
    frame: int
    x: float
    y: float
    area: float


@dataclass(frozen=True)
class VideoMetadata:
    width: int
    height: int
    fps: float
    frame_count: int


def _cv2():
    try:
        import cv2  # type: ignore

        return cv2
    except Exception as exc:
        raise RuntimeError(
            "OpenCV is required for video tracking. Install dependencies with `pip install -r requirements.txt`."
        ) from exc


def video_metadata(video_path: str | Path) -> VideoMetadata:
    cv2 = _cv2()
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {video_path}")
    meta = VideoMetadata(
        width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        fps=float(cap.get(cv2.CAP_PROP_FPS) or 30.0),
        frame_count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
    )
    cap.release()
    return meta


def first_frame(video_path: str | Path) -> np.ndarray:
    cv2 = _cv2()
    cap = cv2.VideoCapture(str(video_path))
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise ValueError(f"Could not read the first frame from {video_path}")
    return frame


def track_ball(
    video_path: str | Path,
    roi: tuple[int, int, int, int] | None = None,
    min_area: float = 25.0,
    max_area: float = 750.0,
    brightness_floor: float = 55.0,
    max_frames: int | None = None,
) -> list[Detection]:
    """Track likely ball centers with background subtraction and continuity scoring."""

    cv2 = _cv2()
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {video_path}")

    subtractor = cv2.createBackgroundSubtractorMOG2(history=100, varThreshold=20, detectShadows=False)
    kernel = np.ones((3, 3), np.uint8)
    detections: list[Detection] = []
    last_center: np.ndarray | None = None
    frame_id = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_id += 1
        if max_frames and frame_id > max_frames:
            break

        offset_x = 0
        offset_y = 0
        working = frame
        if roi is not None:
            x0, y0, x1, y1 = roi
            x0, y0 = max(0, x0), max(0, y0)
            x1, y1 = min(frame.shape[1], x1), min(frame.shape[0], y1)
            working = frame[y0:y1, x0:x1]
            offset_x, offset_y = x0, y0

        mask = subtractor.apply(working)
        _, mask = cv2.threshold(mask, 245, 255, cv2.THRESH_BINARY)
        mask = cv2.erode(mask, kernel, iterations=1)
        mask = cv2.dilate(mask, kernel, iterations=2)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        candidates: list[tuple[float, Detection]] = []
        for cnt in contours:
            area = float(cv2.contourArea(cnt))
            if not (min_area <= area <= max_area):
                continue
            x, y, w, h = cv2.boundingRect(cnt)
            if h == 0:
                continue
            aspect = w / h
            if not (0.35 <= aspect <= 2.8):
                continue
            patch = working[y : y + h, x : x + w]
            if patch.size == 0:
                continue
            gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
            if float(np.mean(gray)) < brightness_floor:
                continue
            center = np.array([offset_x + x + w / 2.0, offset_y + y + h / 2.0])
            continuity = 0.0 if last_center is None else np.linalg.norm(center - last_center)
            score = area - continuity * 0.8
            candidates.append((score, Detection(frame_id, float(center[0]), float(center[1]), area)))

        if candidates:
            detection = max(candidates, key=lambda item: item[0])[1]
            detections.append(detection)
            center_arr = np.array([detection.x, detection.y])
            last_center = center_arr if last_center is None else last_center * 0.25 + center_arr * 0.75

    cap.release()
    return detections


def smooth_detections(detections: Sequence[Detection], window: int = 5) -> list[Detection]:
    if not detections:
        return []
    window = max(1, window)
    xs = np.array([d.x for d in detections], dtype=np.float64)
    ys = np.array([d.y for d in detections], dtype=np.float64)
    areas = np.array([d.area for d in detections], dtype=np.float64)
    kernel = np.ones(window) / window
    pad = window // 2
    sx = np.convolve(np.pad(xs, pad, mode="edge"), kernel, mode="valid")[: len(xs)]
    sy = np.convolve(np.pad(ys, pad, mode="edge"), kernel, mode="valid")[: len(ys)]
    return [Detection(d.frame, float(sx[i]), float(sy[i]), float(areas[i])) for i, d in enumerate(detections)]


def render_overlay_video(
    source_path: str | Path,
    output_path: str | Path,
    actual_points: Sequence[Sequence[float]],
    predicted_points: Sequence[Sequence[float]],
    impact_point: Sequence[float] | None = None,
) -> Path:
    """Create an MP4 replay with actual and predicted 2D paths overlaid."""

    cv2 = _cv2()
    cap = cv2.VideoCapture(str(source_path))
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {source_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))

    actual = np.asarray(actual_points, dtype=np.int32).reshape(-1, 2)
    predicted = np.asarray(predicted_points, dtype=np.int32).reshape(-1, 2)
    impact = None if impact_point is None else tuple(np.asarray(impact_point, dtype=np.int32).reshape(2))

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if len(actual) > 1:
            cv2.polylines(frame, [actual], False, (0, 220, 60), 4, cv2.LINE_AA)
        if len(predicted) > 1:
            for i in range(1, len(predicted)):
                if i % 2 == 0:
                    cv2.line(frame, tuple(predicted[i - 1]), tuple(predicted[i]), (30, 30, 255), 3, cv2.LINE_AA)
        if impact is not None:
            x, y = impact
            cv2.line(frame, (x - 14, y - 14), (x + 14, y + 14), (0, 0, 255), 4, cv2.LINE_AA)
            cv2.line(frame, (x + 14, y - 14), (x - 14, y + 14), (0, 0, 255), 4, cv2.LINE_AA)
        writer.write(frame)

    cap.release()
    writer.release()
    return Path(output_path)
