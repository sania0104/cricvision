# CricVision

CricVision is a Streamlit "Pocket Hawk-Eye" dashboard for cricket bowling clips. It tracks the ball from a stationary phone video, maps the delivery onto a calibrated pitch, estimates a 3D trajectory, predicts the path toward the stumps, and reports LBW telemetry.

## Features

- Sample video picker for clips in `assets/`
- Upload support for MP4/MOV/AVI/MKV clips
- Four-corner pitch calibration with a live perspective preview
- OpenCV moving-ball tracker with smoothing
- Pixel-to-meter homography for top-down pitch coordinates
- Polynomial trajectory extrapolation and LBW verdict logic
- Augmented replay with actual path, predicted path, and impact marker
- Plotly 3D trajectory simulation
- CSV export of tracked ball coordinates

## Run

```powershell
pip install -r requirements.txt
streamlit run app.py
```

For best results, use a stationary camera behind the umpire or bowler and tune the ball-area sliders if the tracker catches background motion.


## Scope and limitations

Personal project by Sania Hassan Khan. This is an educational prototype, not an officiating system. The current height curve is heuristic, not reconstructed depth. Speed, confidence, and LBW verdicts are illustrative and have not been validated against ground truth. Upload a stationary-camera clip through the dashboard; personal sample videos are not bundled.

## Architecture

`src/tracker.py` detects moving ball candidates; `src/geometry.py` maps pitch coordinates; `src/physics.py` builds the illustrative trajectory; `app.py` provides calibration and visualization.
