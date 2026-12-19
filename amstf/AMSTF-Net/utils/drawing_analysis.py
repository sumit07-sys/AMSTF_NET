import math
import numpy as np
import pandas as pd
import plotly.graph_objects as go


def parse_canvas_paths(canvas_result):
    """
    Extracts stroke trajectories [(x, y), ...] from streamlit_drawable_canvas json_data.
    """
    if canvas_result is None or not hasattr(canvas_result, "json_data") or canvas_result.json_data is None:
        return []

    objects = canvas_result.json_data.get("objects", [])
    strokes = []

    for obj in objects:
        if obj.get("type") == "path":
            path = obj.get("path", [])
            points = []
            for cmd in path:
                if len(cmd) >= 3 and cmd[0] in ['M', 'L', 'Q', 'C']:
                    # Extract last two coordinate values as destination x, y
                    points.append((float(cmd[-2]), float(cmd[-1])))
            if len(points) > 1:
                strokes.append(points)

    return strokes


def analyze_drawing_kinematics(strokes, canvas_center=(190, 140), canvas_width=380, canvas_height=280):
    """
    Calculates motor kinematics: Tremor Index, Smoothness, Spiral Deviation, Velocity Variance.
    Returns: dict of metrics and computed motor risk score (0-100%).
    """
    if not strokes or sum(len(s) for s in strokes) < 4:
        # Default baseline values if no drawing yet
        return {
            'has_drawing': False,
            'tremor_index': 0.68,
            'smoothness': 0.61,
            'line_deviation': 0.72,
            'velocity_variance': 0.65,
            'total_points': 0,
            'total_length': 0.0,
            'motor_risk_score': 68.0,
            'risk_level': 'Intermediate Risk',
            'all_points': []
        }

    all_points = []
    velocities = []
    accelerations = []
    jerks = []
    radial_devs = []

    cx, cy = canvas_center

    for stroke in strokes:
        if len(stroke) < 2:
            continue
        all_points.extend(stroke)
        pts = np.array(stroke)

        # Distances & velocities
        diffs = np.diff(pts, axis=0)
        dist = np.sqrt(diffs[:, 0]**2 + diffs[:, 1]**2)
        velocities.extend(dist.tolist())

        # Accelerations
        if len(dist) > 1:
            acc = np.diff(dist)
            accelerations.extend(acc.tolist())
            if len(acc) > 1:
                jrk = np.diff(acc)
                jerks.extend(jrk.tolist())

        # Polar coordinates relative to spiral center
        dx = pts[:, 0] - cx
        dy = pts[:, 1] - cy
        r = np.sqrt(dx**2 + dy**2)
        theta = np.unwrap(np.arctan2(dy, dx))

        # Sort by theta or path order to evaluate radial expansion
        if len(theta) > 3:
            # Ideal spiral: r = a + b * theta
            # Fit line to theta vs r
            try:
                poly = np.polyfit(theta, r, 1)
                r_pred = np.polyval(poly, theta)
                res = np.abs(r - r_pred)
                radial_devs.extend(res.tolist())
            except Exception:
                radial_devs.extend(np.abs(np.diff(r)).tolist())

    total_pts = len(all_points)
    total_len = float(sum(velocities))

    # Velocity and Jerk metrics
    vel_arr = np.array(velocities) if len(velocities) > 0 else np.array([1.0])
    jerk_arr = np.array(jerks) if len(jerks) > 0 else np.array([0.5])
    dev_arr = np.array(radial_devs) if len(radial_devs) > 0 else np.array([5.0])

    # Tremor index: normalized high-frequency oscillations in velocity & jerk
    vel_std = float(np.std(vel_arr))
    jerk_rms = float(np.sqrt(np.mean(jerk_arr**2))) if len(jerk_arr) > 0 else 0.5
    tremor_raw = (vel_std * 0.4 + jerk_rms * 0.6)
    tremor_index = float(np.clip(0.30 + tremor_raw * 0.08, 0.15, 0.95))

    # Smoothness: inverse of jerk variability
    smoothness_raw = 1.0 / (1.0 + jerk_rms * 0.15)
    smoothness = float(np.clip(smoothness_raw, 0.20, 0.95))

    # Line deviation normalized (higher = more deviation from template)
    mean_dev = float(np.mean(dev_arr)) if len(dev_arr) > 0 else 10.0
    line_deviation = float(np.clip(0.30 + mean_dev * 0.035, 0.20, 0.95))

    # Velocity variance normalized
    vel_var_norm = float(np.clip(vel_std / (np.mean(vel_arr) + 1e-6) * 0.5, 0.15, 0.95))

    # Motor Risk Score (0 - 100%)
    # Higher tremor, higher deviation, higher velocity variance, and lower smoothness indicate higher motor risk
    motor_score = (
        tremor_index * 35.0 +
        (1.0 - smoothness) * 25.0 +
        line_deviation * 25.0 +
        vel_var_norm * 15.0
    )
    motor_risk_score = float(np.clip(motor_score, 10.0, 96.0))

    if motor_risk_score < 35:
        risk_level = "Lower Motor Risk"
    elif motor_risk_score < 65:
        risk_level = "Intermediate Motor Risk"
    else:
        risk_level = "Higher Motor Risk"

    return {
        'has_drawing': True,
        'tremor_index': tremor_index,
        'smoothness': smoothness,
        'line_deviation': line_deviation,
        'velocity_variance': vel_var_norm,
        'total_points': total_pts,
        'total_length': round(total_len, 1),
        'motor_risk_score': round(motor_risk_score, 1),
        'risk_level': risk_level,
        'velocities': velocities,
        'all_points': all_points
    }


def plot_kinematic_velocity_profile(metrics):
    """
    Plots drawing velocity across stroke points.
    """
    velocities = metrics.get('velocities', [])
    if not velocities or len(velocities) < 2:
        # Placeholder curve
        x = np.arange(50)
        y = 2.5 + 0.8 * np.sin(x / 5) + 0.3 * np.random.randn(len(x))
    else:
        x = np.arange(len(velocities))
        y = np.array(velocities)

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=x,
        y=y,
        mode='lines',
        line=dict(color='#27a84b', width=2),
        fill='tozeroy',
        fillcolor='rgba(39, 168, 75, 0.12)',
        name='Drawing Velocity'
    ))
    fig.update_layout(
        title=dict(text="Drawing Velocity Profile (Stroke Kinematics)", font=dict(size=14, color='#102044')),
        xaxis=dict(title='Stroke Point Index', showgrid=True, gridcolor='#e4e9f1'),
        yaxis=dict(title='Instantaneous Velocity (px/pt)', showgrid=True, gridcolor='#e4e9f1'),
        margin=dict(l=40, r=20, t=35, b=35),
        height=210,
        plot_bgcolor='white',
        paper_bgcolor='white'
    )
    return fig
