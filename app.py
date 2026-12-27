from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np

try:
    import cv2
    import pandas as pd
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    import streamlit as st
except ModuleNotFoundError as exc:  # pragma: no cover
    missing = exc.name or "a required package"
    raise SystemExit(
        f"{missing} is not installed. Install project dependencies with: pip install -r requirements.txt"
    ) from exc

from src.geometry import (
    PITCH_LENGTH_M,
    PITCH_WIDTH_M,
    STUMP_HEIGHT_M,
    STUMP_WIDTH_M,
    PitchCalibration,
    default_pitch_corners,
    order_pitch_points,
    polygon_from_corners,
    transform_points,
)
from src.physics import TrajectoryModel, build_trajectory
from src.tracker import Detection, first_frame, render_overlay_video, smooth_detections, track_ball, video_metadata


ROOT = Path(__file__).resolve().parent
ASSET_DIR = ROOT / "assets"

# ──────────────────────────────────────────────────────────────────────────────
# Stump constants (real-world dimensions in metres)
# ──────────────────────────────────────────────────────────────────────────────
_STUMP_POSITIONS = [-STUMP_WIDTH_M, 0.0, STUMP_WIDTH_M]   # lateral centres of 3 stumps
_STUMP_RADIUS = 0.0175                                      # 35mm diameter / 2
_BAIL_HEIGHT = STUMP_HEIGHT_M + 0.028                       # bails sit just above stump tops


st.set_page_config(page_title="CricVision", layout="wide")


# ──────────────────────────────────────────────────────────────────────────────
# Video helpers
# ──────────────────────────────────────────────────────────────────────────────

def _sample_videos() -> list[Path]:
    return sorted(ASSET_DIR.glob("*.mp4"))


def _save_upload(uploaded_file) -> Path:
    suffix = Path(uploaded_file.name).suffix or ".mp4"
    handle = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    handle.write(uploaded_file.getbuffer())
    handle.close()
    return Path(handle.name)


def _frame_to_png_bytes(frame: np.ndarray, corners: np.ndarray | None = None) -> bytes:
    preview = frame.copy()
    if corners is not None:
        polygon = np.asarray(polygon_from_corners(corners), dtype=np.int32)
        overlay = preview.copy()
        cv2.fillPoly(overlay, [polygon], (60, 190, 90))
        preview = cv2.addWeighted(overlay, 0.28, preview, 0.72, 0)
        cv2.polylines(preview, [polygon], True, (40, 230, 80), 3, cv2.LINE_AA)
        for idx, (x, y) in enumerate(order_pitch_points(corners), start=1):
            cv2.circle(preview, (int(x), int(y)), 8, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.putText(preview, str(idx), (int(x) + 10, int(y) - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (20, 20, 20), 2)
    ok, encoded = cv2.imencode(".png", preview)
    if not ok:
        raise RuntimeError("Could not encode calibration preview.")
    return encoded.tobytes()


def _calibration_controls(frame: np.ndarray) -> np.ndarray:
    height, width = frame.shape[:2]
    defaults = default_pitch_corners(width, height)
    labels = ["Top left", "Top right", "Bottom left", "Bottom right"]
    points: list[list[float]] = []
    for i, label in enumerate(labels):
        cols = st.sidebar.columns(2)
        x = cols[0].number_input(f"{label} X", min_value=0, max_value=width, value=int(defaults[i, 0]), step=1)
        y = cols[1].number_input(f"{label} Y", min_value=0, max_value=height, value=int(defaults[i, 1]), step=1)
        points.append([float(x), float(y)])
    return order_pitch_points(points)


def _roi_from_corners(corners: np.ndarray, width: int, height: int, padding: int = 60) -> tuple[int, int, int, int]:
    x0 = max(int(np.min(corners[:, 0])) - padding, 0)
    y0 = max(int(np.min(corners[:, 1])) - padding, 0)
    x1 = min(int(np.max(corners[:, 0])) + padding, width)
    y1 = min(int(np.max(corners[:, 1])) + padding, height)
    return x0, y0, x1, y1


def _detections_to_dataframe(detections: list[Detection], calibration: PitchCalibration) -> pd.DataFrame:
    pixels = np.array([[d.x, d.y] for d in detections], dtype=np.float64)
    world = transform_points(pixels, calibration.matrix)
    return pd.DataFrame(
        {
            "frame": [d.frame for d in detections],
            "x_px": pixels[:, 0],
            "y_px": pixels[:, 1],
            "area": [d.area for d in detections],
            "lateral_m": world[:, 0],
            "pitch_m": world[:, 1],
        }
    )


# ──────────────────────────────────────────────────────────────────────────────
# TV-style Hawk-Eye LBW visualisations
# ──────────────────────────────────────────────────────────────────────────────

def _zone_color(hit_zone: str) -> tuple[str, str, str]:
    """Return (fill_rgba, border_hex, label_hex) for impact circle."""
    if hit_zone == "hitting":
        return "rgba(220,38,38,0.85)", "#dc2626", "#ffffff"
    elif hit_zone in ("missing_leg", "missing_off"):
        return "rgba(245,158,11,0.85)", "#f59e0b", "#ffffff"
    else:  # over_stumps
        return "rgba(22,163,74,0.85)", "#16a347", "#ffffff"


def _add_stumps_stump_view(fig: go.Figure) -> None:
    """Draw three stumps + two bails as broadcast-style diagram."""
    half = STUMP_WIDTH_M / 2.0

    # Ground line
    fig.add_shape(type="line", x0=-half - 0.04, x1=half + 0.04, y0=0, y1=0,
                  line=dict(color="#7c5c2e", width=3))

    # Stumps – thick vertical bars
    stump_color = "#d4a847"
    for sx in _STUMP_POSITIONS:
        fig.add_shape(type="rect",
                      x0=sx - _STUMP_RADIUS, x1=sx + _STUMP_RADIUS,
                      y0=0, y1=STUMP_HEIGHT_M,
                      fillcolor=stump_color, line=dict(color="#a07820", width=1))

    # Bail caps (small rounded rectangles across top of each pair of stumps)
    bail_col = "#c89030"
    # left bail: between stump[0] and stump[1]
    fig.add_shape(type="rect",
                  x0=_STUMP_POSITIONS[0] - _STUMP_RADIUS,
                  x1=_STUMP_POSITIONS[1] + _STUMP_RADIUS,
                  y0=STUMP_HEIGHT_M, y1=_BAIL_HEIGHT,
                  fillcolor=bail_col, line=dict(color="#805010", width=1))
    # right bail
    fig.add_shape(type="rect",
                  x0=_STUMP_POSITIONS[1] - _STUMP_RADIUS,
                  x1=_STUMP_POSITIONS[2] + _STUMP_RADIUS,
                  y0=STUMP_HEIGHT_M, y1=_BAIL_HEIGHT,
                  fillcolor=bail_col, line=dict(color="#805010", width=1))

    # Stump-width reference lines (off / leg)
    for sx, label in [(-half, "Off"), (half, "Leg")]:
        fig.add_shape(type="line",
                      x0=sx, x1=sx, y0=0, y1=STUMP_HEIGHT_M * 1.35,
                      line=dict(color="rgba(255,255,255,0.25)", width=1, dash="dot"))


def _plot_stump_view(model: TrajectoryModel) -> go.Figure:
    """
    End-on stump view exactly like TV DRS broadcasts.

    X-axis = lateral metres (0 = middle stump)
    Y-axis = height metres (0 = ground)
    """
    fill_rgba, border_hex, _ = _zone_color(model.hit_zone)

    # Viewport
    view_x = 0.55   # metres either side of middle stump
    view_y_max = 1.20

    fig = go.Figure()

    # ── Background gradient rects (sky / pitch) ──────────────────────────────
    # Dark sky section
    fig.add_shape(type="rect", x0=-view_x, x1=view_x, y0=STUMP_HEIGHT_M * 0.55, y1=view_y_max,
                  fillcolor="rgba(12,20,40,0.95)", line_width=0, layer="below")
    # Pitch turf section
    fig.add_shape(type="rect", x0=-view_x, x1=view_x, y0=0, y1=STUMP_HEIGHT_M * 0.55,
                  fillcolor="rgba(20,60,20,0.90)", line_width=0, layer="below")

    # ── Draw stumps ──────────────────────────────────────────────────────────
    _add_stumps_stump_view(fig)

    # ── Ball trajectory tube ─────────────────────────────────────────────────
    # Project the predicted path onto the stump-end plane:
    # Use predicted X and H arrays (ignoring Y, treating it as depth)
    pred_x = model.predicted[:, 0]
    pred_h = np.clip(model.predicted[:, 2], 0.0, 3.0)

    # Number of points in the tube
    n = len(pred_x)
    tube_r = 0.037  # ball radius in metres for the tube width

    if n >= 2:
        # Colour gradient: green (bowler end) → yellow → red (stump end)
        def _lerp_color(t: float) -> str:
            """Linear interpolate green → yellow → red."""
            if t < 0.5:
                r = int(22 + t * 2 * (245 - 22))
                g = int(163 + t * 2 * (180 - 163))
                b = int(74 + t * 2 * (0 - 74))
            else:
                s = (t - 0.5) * 2
                r = int(245 + s * (220 - 245))
                g = int(180 + s * (38 - 180))
                b = 0
            return f"rgb({r},{g},{b})"

        # Draw the path as overlapping filled circles for a "tube" look
        num_circles = min(n, 35)
        idxs = np.linspace(0, n - 1, num_circles, dtype=int)
        for k, i in enumerate(idxs):
            t_norm = k / max(num_circles - 1, 1)
            color = _lerp_color(t_norm)
            cx, cy = float(pred_x[i]), float(pred_h[i])
            # Outer glow
            fig.add_shape(type="circle",
                          x0=cx - tube_r * 1.5, y0=cy - tube_r * 1.5,
                          x1=cx + tube_r * 1.5, y1=cy + tube_r * 1.5,
                          fillcolor=color.replace("rgb", "rgba").replace(")", ",0.18)"),
                          line_width=0, layer="above")
            # Main ball
            fig.add_shape(type="circle",
                          x0=cx - tube_r, y0=cy - tube_r,
                          x1=cx + tube_r, y1=cy + tube_r,
                          fillcolor=color, line=dict(color="rgba(0,0,0,0.4)", width=0.5),
                          layer="above")

        # Connecting line for the path
        fig.add_trace(go.Scatter(
            x=pred_x, y=pred_h,
            mode="lines",
            line=dict(color="rgba(255,200,60,0.6)", width=3),
            showlegend=False,
            hoverinfo="skip",
        ))

    # ── Impact circle at stump plane ─────────────────────────────────────────
    impact_r = 0.055  # slightly larger than ball
    sx, sh = model.stump_x, model.stump_h
    # Outer ring
    fig.add_shape(type="circle",
                  x0=sx - impact_r * 1.6, y0=sh - impact_r * 1.6,
                  x1=sx + impact_r * 1.6, y1=sh + impact_r * 1.6,
                  fillcolor=fill_rgba.replace("0.85", "0.25"),
                  line=dict(color=border_hex, width=2),
                  layer="above")
    # Inner dot
    fig.add_shape(type="circle",
                  x0=sx - impact_r, y0=sh - impact_r,
                  x1=sx + impact_r, y1=sh + impact_r,
                  fillcolor=fill_rgba,
                  line=dict(color=border_hex, width=2),
                  layer="above")

    # ── Legend / annotation labels ────────────────────────────────────────────
    zone_label = {
        "hitting": "HITTING STUMPS",
        "missing_leg": "MISSING LEG",
        "missing_off": "MISSING OFF",
        "over_stumps": "OVER STUMPS",
    }.get(model.hit_zone, model.hit_zone.upper())

    fig.add_annotation(
        x=sx, y=sh + impact_r * 2.4,
        text=f"<b>{zone_label}</b>",
        font=dict(size=11, color=border_hex, family="monospace"),
        showarrow=False,
        bgcolor="rgba(0,0,0,0.65)",
        bordercolor=border_hex,
        borderwidth=1,
        borderpad=4,
    )

    # Height reference line at stump top
    fig.add_shape(type="line", x0=-view_x, x1=view_x, y0=STUMP_HEIGHT_M, y1=STUMP_HEIGHT_M,
                  line=dict(color="rgba(255,220,60,0.45)", width=1, dash="dot"))
    fig.add_annotation(x=view_x - 0.02, y=STUMP_HEIGHT_M,
                       text="<b>Top of stumps</b>",
                       font=dict(size=9, color="rgba(255,220,60,0.9)"),
                       showarrow=False, xanchor="right",
                       bgcolor="rgba(0,0,0,0.0)")

    fig.update_layout(
        height=440,
        margin=dict(l=10, r=10, t=30, b=10),
        plot_bgcolor="rgba(12,20,40,0.95)",
        paper_bgcolor="rgba(8,14,30,1.0)",
        font=dict(color="#e2e8f0"),
        title=dict(text="<b>STUMP-END VIEW</b>", font=dict(size=13, color="#94a3b8"), x=0.5, xanchor="center"),
        xaxis=dict(
            range=[-view_x, view_x],
            zeroline=False,
            showgrid=False,
            tickfont=dict(size=10),
            title="Lateral (m)  ← Off   Leg →",
        ),
        yaxis=dict(
            range=[0, view_y_max],
            zeroline=False,
            showgrid=False,
            tickfont=dict(size=10),
            title="Height (m)",
        ),
        showlegend=False,
    )
    return fig


def _plot_side_view(model: TrajectoryModel) -> go.Figure:
    """
    Side-on trajectory view — height vs pitch distance — matching broadcast style.
    """
    pred_y = model.predicted[:, 1]
    pred_h = model.predicted[:, 2]
    obs_y = model.observed[:, 1]
    obs_h = model.observed[:, 2]

    fig = go.Figure()

    # ── Pitch surface ─────────────────────────────────────────────────────────
    fig.add_trace(go.Scatter(
        x=[0, PITCH_LENGTH_M + 0.5],
        y=[0, 0],
        mode="lines",
        line=dict(color="#4a7c30", width=4),
        showlegend=False,
        hoverinfo="skip",
    ))
    # Turf fill
    fig.add_shape(type="rect",
                  x0=0, x1=PITCH_LENGTH_M + 0.5,
                  y0=-0.05, y1=0,
                  fillcolor="rgba(34,85,34,0.9)", line_width=0)

    # ── Stump height band at the batting end ──────────────────────────────────
    fig.add_shape(type="rect",
                  x0=PITCH_LENGTH_M - 0.06, x1=PITCH_LENGTH_M + 0.06,
                  y0=0, y1=STUMP_HEIGHT_M,
                  fillcolor="rgba(212,168,71,0.85)",
                  line=dict(color="#a07820", width=1.5))
    # Stumps label
    fig.add_annotation(x=PITCH_LENGTH_M, y=STUMP_HEIGHT_M + 0.06,
                       text="<b>Stumps</b>",
                       font=dict(size=10, color="#f59e0b"),
                       showarrow=False)
    # Stump-top dashed reference
    fig.add_shape(type="line",
                  x0=0, x1=PITCH_LENGTH_M + 0.5,
                  y0=STUMP_HEIGHT_M, y1=STUMP_HEIGHT_M,
                  line=dict(color="rgba(245,158,11,0.35)", width=1, dash="dot"))

    # ── Bounce point marker ───────────────────────────────────────────────────
    bounce_idx = int(np.argmin(obs_h[obs_h > 0.02])) if np.any(obs_h > 0.02) else 0
    bounce_y = float(obs_y[bounce_idx])
    fig.add_shape(type="line",
                  x0=bounce_y, x1=bounce_y, y0=0, y1=0.12,
                  line=dict(color="rgba(255,255,255,0.5)", width=1, dash="dot"))
    fig.add_annotation(x=bounce_y, y=0.14,
                       text="Pitch",
                       font=dict(size=9, color="rgba(255,255,255,0.6)"),
                       showarrow=False)

    # ── Observed (actual) path ────────────────────────────────────────────────
    fig.add_trace(go.Scatter(
        x=obs_y, y=obs_h,
        mode="lines+markers",
        name="Tracked",
        line=dict(color="#22c55e", width=3),
        marker=dict(size=5, color="#22c55e", symbol="circle"),
    ))

    # ── Predicted extension ───────────────────────────────────────────────────
    # Colour gradient line from observed end to stumps
    n = len(pred_y)
    if n >= 2:
        # Build coloured segments
        for i in range(1, n):
            t = i / max(n - 1, 1)
            r = int(34 + t * (220 - 34))
            g = int(197 + t * (38 - 197))
            b = int(94 + t * (38 - 94))
            col = f"rgb({r},{g},{b})"
            fig.add_shape(type="line",
                          x0=float(pred_y[i - 1]), y0=float(pred_h[i - 1]),
                          x1=float(pred_y[i]), y1=float(pred_h[i]),
                          line=dict(color=col, width=3))

    # Ghost trace for legend only
    fig.add_trace(go.Scatter(
        x=[None], y=[None],
        mode="lines",
        name="Predicted",
        line=dict(color="#f97316", width=3, dash="dash"),
    ))

    # ── Impact cross marker ───────────────────────────────────────────────────
    ix, iy, iz = model.impact_point
    fig.add_trace(go.Scatter(
        x=[iy], y=[iz],
        mode="markers",
        name="Pad impact",
        marker=dict(size=14, color="#ef4444", symbol="x", line=dict(width=2.5, color="#ef4444")),
    ))

    fig.update_layout(
        height=440,
        margin=dict(l=10, r=10, t=30, b=10),
        plot_bgcolor="rgba(10,18,35,0.97)",
        paper_bgcolor="rgba(8,14,30,1.0)",
        font=dict(color="#e2e8f0"),
        title=dict(text="<b>SIDE VIEW</b>", font=dict(size=13, color="#94a3b8"), x=0.5, xanchor="center"),
        xaxis=dict(
            range=[0, PITCH_LENGTH_M + 0.6],
            zeroline=False,
            showgrid=True,
            gridcolor="rgba(255,255,255,0.06)",
            title="Pitch distance (m) →",
            tickfont=dict(size=10),
        ),
        yaxis=dict(
            range=[-0.05, 1.8],
            zeroline=False,
            showgrid=True,
            gridcolor="rgba(255,255,255,0.06)",
            title="Height (m)",
            tickfont=dict(size=10),
        ),
        legend=dict(orientation="h", yanchor="top", y=1.12, x=0, font=dict(size=11)),
    )
    return fig


def _verdict_card(model: TrajectoryModel) -> None:
    """Render a full-width broadcast-style DRS verdict banner."""
    is_out = "OUT" in model.verdict

    if model.hit_zone == "hitting":
        bg = "linear-gradient(135deg, #7f1d1d 0%, #dc2626 60%, #7f1d1d 100%)"
        accent = "#fca5a5"
        icon = "🔴"
    elif "MISSING" in model.verdict:
        bg = "linear-gradient(135deg, #78350f 0%, #d97706 60%, #78350f 100%)"
        accent = "#fde68a"
        icon = "🟡"
    else:
        bg = "linear-gradient(135deg, #14532d 0%, #16a34a 60%, #14532d 100%)"
        accent = "#86efac"
        icon = "🟢"

    verdict_clean = model.verdict.replace("LBW: ", "")

    st.markdown(
        f"""
        <div style="
            background: {bg};
            border-radius: 12px;
            padding: 1.4rem 2rem;
            display: flex;
            align-items: center;
            justify-content: space-between;
            box-shadow: 0 4px 24px rgba(0,0,0,0.55);
            margin-bottom: 1rem;
            font-family: 'Courier New', monospace;
        ">
          <div>
            <div style="font-size:0.72rem; color:{accent}; letter-spacing:0.18em; text-transform:uppercase; margin-bottom:4px;">
              Ball-Tracking Decision
            </div>
            <div style="font-size:2.0rem; font-weight:900; color:#ffffff; letter-spacing:0.04em;">
              {icon}&nbsp;&nbsp;{verdict_clean}
            </div>
            <div style="font-size:0.82rem; color:{accent}; margin-top:6px;">
              {model.verdict_reason}
            </div>
          </div>
          <div style="text-align:right; min-width:110px;">
            <div style="font-size:0.65rem; color:{accent}; letter-spacing:0.12em; text-transform:uppercase;">Confidence</div>
            <div style="font-size:2.2rem; font-weight:900; color:#ffffff;">{model.confidence}%</div>
            <div style="font-size:0.68rem; color:{accent}; margin-top:2px;">
              Stump X: {model.stump_x:+.3f}&thinsp;m &nbsp;|&nbsp; H: {model.stump_h:.3f}&thinsp;m
            </div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _metric_cards(model: TrajectoryModel) -> None:
    cols = st.columns(4)
    cols[0].metric("Speed", f"{model.speed_kph:.1f} KPH")
    cols[1].metric("Swing", f"{model.swing_degrees:+.2f} deg")
    cols[2].metric("Pitch Point", model.pitch_point)
    cols[3].metric("Impact H", f"{model.impact_height:.2f} m")


def _style() -> None:
    st.markdown(
        """
        <style>
        .block-container { padding-top: 1.5rem; }
        [data-testid="stMetric"] {
            background: #0f172a;
            border: 1px solid #1e293b;
            border-radius: 8px;
            padding: 0.85rem 1rem;
            color: #e2e8f0;
        }
        [data-testid="stMetricLabel"] { color: #94a3b8 !important; }
        [data-testid="stMetricValue"] { color: #f1f5f9 !important; }
        </style>
        """,
        unsafe_allow_html=True,
    )


# ──────────────────────────────────────────────────────────────────────────────
# Main app
# ──────────────────────────────────────────────────────────────────────────────

def main() -> None:
    _style()
    st.title("CricVision")
    st.caption("Pocket Hawk-Eye for mobile cricket footage")

    samples = _sample_videos()
    source_mode = st.sidebar.radio("Video source", ["Sample video", "Upload video"], horizontal=True)
    video_path: Path | None = None

    if source_mode == "Sample video":
        if not samples:
            st.sidebar.warning("No sample videos found in assets.")
        else:
            selected = st.sidebar.selectbox("Sample", samples, format_func=lambda p: p.name)
            video_path = selected
    else:
        uploaded = st.sidebar.file_uploader("Upload bowling video", type=["mp4", "mov", "avi", "mkv"])
        if uploaded is not None:
            video_path = _save_upload(uploaded)

    if video_path is None:
        st.info("Choose a sample video or upload a clip to begin.")
        return

    meta = video_metadata(video_path)
    frame = first_frame(video_path)
    st.sidebar.subheader("Calibration")
    corners = _calibration_controls(frame)
    st.sidebar.image(_frame_to_png_bytes(frame, corners), caption="Perspective lock preview", use_container_width=True)

    st.sidebar.subheader("Tracking")
    min_area = st.sidebar.slider("Minimum ball area", 10, 250, 25, 5)
    max_area = st.sidebar.slider("Maximum ball area", 100, 1500, 750, 25)
    max_frames = st.sidebar.slider("Frames to process", 30, max(30, meta.frame_count), min(meta.frame_count, 220), 10)

    process = st.sidebar.button("Analyze Delivery", type="primary", use_container_width=True)

    left, right = st.columns([1.05, 0.95])
    with left:
        st.video(str(video_path))
    with right:
        st.image(_frame_to_png_bytes(frame, corners), caption=f"{meta.width}x{meta.height} - {meta.fps:.1f} FPS")

    if not process:
        st.stop()

    calibration = PitchCalibration(corners)
    roi = _roi_from_corners(corners, meta.width, meta.height)
    with st.status("Analyzing delivery", expanded=True) as status:
        st.write("Tracking ball candidates")
        detections = smooth_detections(
            track_ball(video_path, roi=roi, min_area=float(min_area), max_area=float(max_area), max_frames=max_frames)
        )
        if len(detections) < 3:
            status.update(label="Tracking failed", state="error")
            st.error("Not enough ball points were found. Try widening the pitch corners or adjusting area thresholds.")
            return

        st.write("Mapping pixels to pitch metres")
        df = _detections_to_dataframe(detections, calibration)
        model = build_trajectory(df[["lateral_m", "pitch_m"]].to_numpy(), df["frame"].to_numpy(), meta.fps)

        st.write("Rendering augmented replay")
        inverse = np.linalg.inv(calibration.matrix)
        actual_pixels = df[["x_px", "y_px"]].to_numpy()
        predicted_pixels = transform_points(model.predicted[:, :2], inverse)
        impact_pixel = actual_pixels[int(np.argmax(df["pitch_m"].to_numpy()))]
        overlay_path = Path(tempfile.NamedTemporaryFile(delete=False, suffix=".mp4").name)
        render_overlay_video(video_path, overlay_path, actual_pixels, predicted_pixels, impact_pixel)
        status.update(label="Analysis complete", state="complete")

    # ── Metrics bar ───────────────────────────────────────────────────────────
    _metric_cards(model)

    # ── Verdict banner ────────────────────────────────────────────────────────
    _verdict_card(model)

    # ── Hawk-Eye LBW panels ───────────────────────────────────────────────────
    stump_col, side_col = st.columns([1, 1])
    with stump_col:
        st.plotly_chart(_plot_stump_view(model), use_container_width=True)
    with side_col:
        st.plotly_chart(_plot_side_view(model), use_container_width=True)

    # ── Replay + data ─────────────────────────────────────────────────────────
    replay_col, data_col = st.columns([1, 1])
    with replay_col:
        st.subheader("Replay")
        st.video(str(overlay_path))
        st.download_button(
            "Download tracked coordinates",
            df.to_csv(index=False),
            file_name="cricvision_ball_track.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with data_col:
        st.subheader("Tracked Data")
        with st.expander("Raw detections table", expanded=False):
            st.dataframe(df, use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
