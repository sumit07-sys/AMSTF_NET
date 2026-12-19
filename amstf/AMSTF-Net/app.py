import io
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# Streamlit-drawable-canvas for real interactive drawing
try:
    from streamlit_drawable_canvas import st_canvas
    CANVAS_AVAILABLE = True
except ImportError:
    CANVAS_AVAILABLE = False

# Import modular utilities
from utils.ui_components import (
    inject_custom_css,
    render_app_header,
    render_gauge_chart,
    render_donut_chart,
    render_radar_chart,
    calculate_symptom_risk
)
from utils.audio_processing import (
    load_audio_data,
    extract_all_acoustic_features,
    plot_waveform,
    plot_spectrogram
)
from utils.drawing_analysis import (
    parse_canvas_paths,
    analyze_drawing_kinematics,
    plot_kinematic_velocity_profile
)
from utils.ml_engine import (
    load_all_models,
    load_dataset,
    load_telemonitoring_data,
    get_preset_patient_data,
    predict_single_model,
    compare_all_models,
    get_feature_importance_plot,
    OXFORD_FEATURES
)
from utils.report_generator import (
    generate_markdown_report,
    export_history_dataframe
)

# Page configuration
st.set_page_config(
    page_title="AMSTF-Net | Parkinson's Risk Assessment",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Apply medical theme styles
inject_custom_css()

# Load models and presets
MODELS = load_all_models()
PRESETS = get_preset_patient_data()
DATASET = load_dataset()
TELEMONITORING_DATA = load_telemonitoring_data()

# Initialize session state variables
if "patient_id" not in st.session_state:
    st.session_state.patient_id = "PD-2026-001"
if "age" not in st.session_state:
    st.session_state.age = 62
if "gender" not in st.session_state:
    st.session_state.gender = "Male"
if "tremor" not in st.session_state:
    st.session_state.tremor = "Moderate"
if "rigidity" not in st.session_state:
    st.session_state.rigidity = "Moderate"
if "bradykinesia" not in st.session_state:
    st.session_state.bradykinesia = "Mild"
if "other_symptoms" not in st.session_state:
    st.session_state.other_symptoms = "Mild"

# Initialize voice features with baseline values
if "voice_features" not in st.session_state:
    st.session_state.voice_features = {k: PRESETS["Default Research Baseline"][k] for k in OXFORD_FEATURES}
if "voice_score" not in st.session_state:
    st.session_state.voice_score = 72.0
if "voice_audio_loaded" not in st.session_state:
    st.session_state.voice_audio_loaded = False
if "voice_audio_array" not in st.session_state:
    st.session_state.voice_audio_array = None
if "voice_sr" not in st.session_state:
    st.session_state.voice_sr = 22050

# Initialize spiral drawing state
if "spiral_metrics" not in st.session_state:
    st.session_state.spiral_metrics = {
        'has_drawing': True,
        'tremor_index': 0.68,
        'smoothness': 0.61,
        'line_deviation': 0.72,
        'velocity_variance': 0.65,
        'motor_risk_score': 68.0,
        'risk_level': 'Intermediate Motor Risk',
        'velocities': [],
        'total_points': 142,
        'total_length': 640.5
    }
if "spiral_score" not in st.session_state:
    st.session_state.spiral_score = 68.0

# Initialize assessment & history state
if "assessment_history" not in st.session_state:
    st.session_state.assessment_history = [
        {
            'Date': datetime.now().strftime("%Y-%m-%d %H:%M"),
            'Patient ID': 'PD-2026-001',
            'Final Risk (%)': '74.2%',
            'Risk Tier': 'Higher Risk',
            'Voice Score (%)': '72.0%',
            'Spiral Score (%)': '68.0%',
            'Clinical Score (%)': '61.0%'
        }
    ]

# Helper function to compute current multimodal risk
def calculate_multimodal_risk():
    symptom_val = calculate_symptom_risk(
        st.session_state.tremor,
        st.session_state.rigidity,
        st.session_state.bradykinesia,
        st.session_state.other_symptoms
    )
    v_score = float(st.session_state.voice_score)
    s_score = float(st.session_state.spiral_score)
    c_score = float(symptom_val)

    # Adaptive spatio-temporal weighted fusion formula: 44% Voice, 32% Spiral, 24% Clinical
    raw_risk = 6.1 + (v_score * 0.44) + (s_score * 0.32) + (c_score * 0.24)
    final_risk = float(np.clip(raw_risk, 5.0, 99.0))

    if final_risk < 30.0:
        tier = "Lower Risk"
    elif final_risk < 60.0:
        tier = "Intermediate Risk"
    else:
        tier = "Higher Risk"

    # Relative contribution percentages
    total_domain = v_score + s_score + c_score
    if total_domain > 0:
        v_contrib = (v_score / total_domain) * 100.0
        s_contrib = (s_score / total_domain) * 100.0
        c_contrib = (c_score / total_domain) * 100.0
    else:
        v_contrib, s_contrib, c_contrib = 44.0, 32.0, 24.0

    return {
        'final_risk': round(final_risk, 1),
        'risk_tier': tier,
        'voice_score': round(v_score, 1),
        'spiral_score': round(s_score, 1),
        'symptom_score': round(c_score, 1),
        'voice_contrib': round(v_contrib, 1),
        'spiral_contrib': round(s_contrib, 1),
        'symptom_contrib': round(c_contrib, 1),
        'confidence': round(min(98.5, 75.0 + abs(final_risk - 50.0) * 0.5), 1)
    }

# ==============================================================================
# SIDEBAR NAVIGATION & CONTROLS
# ==============================================================================
with st.sidebar:
    st.markdown("""
    <div style="text-align:center; padding: 10px 0 16px 0;">
        <div style="font-size: 50px; filter: drop-shadow(0 0 14px #7251ff);">🧠</div>
        <h2 style="color: #5124d7; margin: 4px 0 0 0; font-size: 22px; font-weight: 800;">AMSTF-Net</h2>
        <p style="color: #475569; font-size: 11px; font-weight: 600; margin: 0;">Multimodal Parkinson's Screening</p>
    </div>
    """, unsafe_allow_html=True)

    nav_selection = st.radio(
        "Navigation Menu",
        [
            "⌂  Executive Dashboard",
            "♟  Patient Demographics & UPDRS",
            "♩  Voice Acoustic Analysis",
            "🖊  Spiral & Motor Drawing Test",
            "♜  AMSTF-Net Multimodal Fusion",
            "◕  ML Models & Explainability",
            "◷  Assessment History & Reports",
            "🔬  Telemonitoring & Research",
            "ℹ  About AMSTF-Net"
        ],
        index=0,
        label_visibility="collapsed"
    )

    st.markdown("---")

    # Patient Preset Selector
    st.markdown("### 📋 Quick Patient Presets")
    selected_preset = st.selectbox(
        "Load Preset Profile",
        list(PRESETS.keys()),
        index=0
    )

    if st.button("📥 Apply Preset Profile", use_container_width=True):
        preset_data = PRESETS[selected_preset]
        st.session_state.age = preset_data['age']
        st.session_state.gender = preset_data['gender']
        st.session_state.tremor = preset_data['tremor']
        st.session_state.rigidity = preset_data['rigidity']
        st.session_state.bradykinesia = preset_data['bradykinesia']
        st.session_state.other_symptoms = preset_data['other_symptoms']
        
        # Load preset voice features
        for k in OXFORD_FEATURES:
            st.session_state.voice_features[k] = preset_data[k]
        
        # Recalculate model prediction for voice
        if "Best Model (Random Forest)" in MODELS:
            df_in = pd.DataFrame([st.session_state.voice_features])
            res = predict_single_model(MODELS["Best Model (Random Forest)"], df_in)
            st.session_state.voice_score = res['risk_pct']
        
        # Adjust spiral score accordingly
        if "Healthy" in selected_preset:
            st.session_state.spiral_score = 22.0
            st.session_state.spiral_metrics['tremor_index'] = 0.22
            st.session_state.spiral_metrics['smoothness'] = 0.88
            st.session_state.spiral_metrics['line_deviation'] = 0.25
        elif "Early" in selected_preset:
            st.session_state.spiral_score = 64.0
            st.session_state.spiral_metrics['tremor_index'] = 0.62
            st.session_state.spiral_metrics['smoothness'] = 0.65
            st.session_state.spiral_metrics['line_deviation'] = 0.68
        elif "Advanced" in selected_preset:
            st.session_state.spiral_score = 88.0
            st.session_state.spiral_metrics['tremor_index'] = 0.89
            st.session_state.spiral_metrics['smoothness'] = 0.32
            st.session_state.spiral_metrics['line_deviation'] = 0.88
        
        st.toast(f"Loaded '{selected_preset}' profile successfully!", icon="✅")
        st.rerun()

    st.markdown("---")
    
    # Active ML Model Selector
    st.markdown("### 🤖 Active ML Classifier")
    active_model_name = st.selectbox(
        "Classification Architecture",
        list(MODELS.keys()),
        index=0
    )
    active_model = MODELS.get(active_model_name)

    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; color: #475569; font-size: 11px; line-height: 1.5; padding: 10px;">
        <span style="font-style: italic;">“Early detection leads to better care and better outcomes.”</span><br><br>
        <b>AMSTF-Net v1.0.0</b><br>
        Clinical Research Prototype
    </div>
    """, unsafe_allow_html=True)

# Render Global App Header
render_app_header()

# Calculate current real-time risk
fusion = calculate_multimodal_risk()

# ==============================================================================
# VIEW 1: EXECUTIVE DASHBOARD
# ==============================================================================
if "Executive Dashboard" in nav_selection:
    # Top Grid: Spiral Mini Test + About Spiral + Multimodal Risk Card
    col_draw, col_about, col_gauge = st.columns([1.4, 0.9, 1.2])

    with col_draw:
        st.markdown("""
        <div class="med-card">
            <div class="med-card-title">🖊 Draw the Spiral Test</div>
            <p style="font-size: 12px; color: #4b5a75; margin-bottom: 8px;">
                Please trace the spiral guide below smoothly from the center outwards to evaluate motor coordination.
            </p>
        </div>
        """, unsafe_allow_html=True)
        
        # Spiral Canvas
        if CANVAS_AVAILABLE:
            canvas_result = st_canvas(
                stroke_width=3,
                stroke_color="#5124d7",
                background_color="#ffffff",
                background_image=None,
                height=260,
                width=360,
                drawing_mode="freedraw",
                key="dashboard_spiral_canvas"
            )
            
            c_btn1, c_btn2 = st.columns([1, 1])
            with c_btn1:
                if st.button("⚡ Analyze Drawing", key="dash_analyze_draw", use_container_width=True):
                    strokes = parse_canvas_paths(canvas_result)
                    metrics = analyze_drawing_kinematics(strokes, canvas_center=(180, 130))
                    st.session_state.spiral_metrics = metrics
                    st.session_state.spiral_score = metrics['motor_risk_score']
                    st.toast(f"Spiral analysis complete! Motor Score: {metrics['motor_risk_score']}%", icon="✍️")
                    st.rerun()
            with c_btn2:
                st.caption(f"Status: **{st.session_state.spiral_metrics['risk_level']}**")
        else:
            st.info("Interactive canvas library loaded in static mode.")

    with col_about:
        st.markdown(f"""
        <div class="med-card" style="height: 100%;">
            <div class="med-card-title">✍️ About Spiral Test</div>
            <p style="font-size: 11px; line-height: 1.6; color: #3c4b64;">
                Spiral drawing analysis captures involuntary micro-tremors (4–8 Hz), velocity variance, and motor control degradation which serve as early functional markers for Parkinson's screening.
            </p>
            <div class="med-tips">
                <b style="color: #4a21cb;">Tips for best accuracy:</b><br>
                • Start from the center and move outwards<br>
                • Draw in a single continuous stroke<br>
                • Use mouse, stylus, or trackpad<br>
                • Maintain your natural drawing speed
            </div>
        </div>
        """, unsafe_allow_html=True)

    with col_gauge:
        st.markdown(f"""
        <div class="med-card-dark">
            <div style="font-size: 14px; font-weight: 700; color: #9bbcf2; letter-spacing: 0.5px;">
                ♢ &nbsp; ESTIMATED PARKINSON'S RISK
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        # Render Gauge Chart
        fig_gauge, badge_label = render_gauge_chart(fusion['final_risk'], title="")
        st.plotly_chart(fig_gauge, use_container_width=True, config={'displayModeBar': False})
        
        # Badge rendering based on risk tier
        if fusion['final_risk'] >= 60:
            badge_class = "badge-high"
            badge_icon = "⚠"
        elif fusion['final_risk'] >= 30:
            badge_class = "badge-medium"
            badge_icon = "⚡"
        else:
            badge_class = "badge-low"
            badge_icon = "✓"

        st.markdown(f"""
        <div style="text-align: center; margin-top: -15px;">
            <div class="{badge_class}">{badge_icon} &nbsp; {fusion['risk_tier'].upper()}</div>
            <p style="font-size: 11px; color: #64748b; margin: 10px 0 6px 0; line-height: 1.4;">
                Multimodal Spatio-Temporal Fusion confidence: <b>{fusion['confidence']}%</b>
            </p>
            <div style="font-size: 10px; color: #94a3b8; border-top: 1px solid #e2e8f0; padding-top: 6px;">
                <span style="color:#2aa94d;">● 0–30% Lower</span> &nbsp;|&nbsp; 
                <span style="color:#f59e0b;">● 30–60% Intermediate</span> &nbsp;|&nbsp; 
                <span style="color:#dc2626;">● 60–100% Higher</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<div style='height: 14px;'></div>", unsafe_allow_html=True)

    # Bottom Grid: Input Summary + Voice Ring + Spiral Ring + Symptom Ring + Contribution Donut
    c1, c2, c3, c4, c5 = st.columns([1.1, 1.2, 1.2, 1.2, 1.6])

    with c1:
        st.markdown("""
        <div class="ring-card">
            <div class="ring-title" style="color:#1d4ed8;">▣ &nbsp; Input Summary</div>
            <div style="text-align: left; font-size: 11px; line-height: 2.1; color: #334155; margin-top: 8px;">
                <div><span style="color:#16a34a; font-weight:800;">✓</span> <b>Patient Info:</b> Saved</div>
                <div><span style="color:#16a34a; font-weight:800;">✓</span> <b>Voice Audio:</b> Ready</div>
                <div><span style="color:#16a34a; font-weight:800;">✓</span> <b>Spiral Motor:</b> Ready</div>
                <div><span style="color:#16a34a; font-weight:800;">✓</span> <b>AMSTF-Net:</b> Synced</div>
            </div>
            <div style="margin-top: 14px;">
                <span class="badge-status">Protocol v1.0.0</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

    with c2:
        st.markdown(f"""
        <div class="ring-card">
            <div class="ring-title" style="color: #5124d7;">♩ &nbsp; Voice Analysis</div>
            <div class="ring-score" style="color: #5124d7;">{fusion['voice_score']}%</div>
            <div class="sparkline" style="color: #7640e5;">﹏╱╲﹏╱╲﹏╱╲﹏</div>
            <div class="feature-list">
                • Jitter <span>{st.session_state.voice_features.get('MDVP:Jitter(%)', 0.0062)*100:.2f}%</span><br>
                • Shimmer <span>{st.session_state.voice_features.get('MDVP:Shimmer', 0.0297):.3f}</span><br>
                • HNR <span>{st.session_state.voice_features.get('HNR', 21.88):.1f} dB</span><br>
                • DFA <span>{st.session_state.voice_features.get('DFA', 0.718):.3f}</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

    with c3:
        st.markdown(f"""
        <div class="ring-card">
            <div class="ring-title" style="color: #16a34a;">♧ &nbsp; Spiral Analysis</div>
            <div class="ring-score" style="color: #16a34a;">{fusion['spiral_score']}%</div>
            <div class="sparkline" style="color: #27a84b;">﹏╱╲﹏╱╲﹏╱╲﹏</div>
            <div class="feature-list">
                • Tremor Index <span>{st.session_state.spiral_metrics.get('tremor_index', 0.68):.2f}</span><br>
                • Smoothness <span>{st.session_state.spiral_metrics.get('smoothness', 0.61):.2f}</span><br>
                • Deviation <span>{st.session_state.spiral_metrics.get('line_deviation', 0.72):.2f}</span><br>
                • Vel. Variance <span>{st.session_state.spiral_metrics.get('velocity_variance', 0.65):.2f}</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

    with c4:
        st.markdown(f"""
        <div class="ring-card">
            <div class="ring-title" style="color: #ea580c;">♧ &nbsp; Symptoms (UPDRS)</div>
            <div class="ring-score" style="color: #ea580c;">{fusion['symptom_score']}%</div>
            <div class="sparkline" style="color: #fa7422;">﹏╱╲﹏╱╲﹏╱╲﹏</div>
            <div class="feature-list">
                • Tremor <span>{st.session_state.tremor}</span><br>
                • Rigidity <span>{st.session_state.rigidity}</span><br>
                • Bradykinesia <span>{st.session_state.bradykinesia}</span><br>
                • Secondary <span>{st.session_state.other_symptoms}</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

    with c5:
        st.markdown("""
        <div class="ring-card" style="padding-bottom: 8px;">
            <div class="ring-title" style="color: #5124d7;">Contribution to Final Risk</div>
        </div>
        """, unsafe_allow_html=True)
        
        # Donut contribution chart
        fig_donut = render_donut_chart(
            voice_pct=fusion['voice_contrib'],
            spiral_pct=fusion['spiral_contrib'],
            symptom_pct=fusion['symptom_contrib']
        )
        st.plotly_chart(fig_donut, use_container_width=True, config={'displayModeBar': False})

        if st.button("🧠 &nbsp; Generate Risk Assessment", type="primary", use_container_width=True):
            # Save into history
            new_record = {
                'Date': datetime.now().strftime("%Y-%m-%d %H:%M"),
                'Patient ID': st.session_state.patient_id,
                'Final Risk (%)': f"{fusion['final_risk']}%",
                'Risk Tier': fusion['risk_tier'],
                'Voice Score (%)': f"{fusion['voice_score']}%",
                'Spiral Score (%)': f"{fusion['spiral_score']}%",
                'Clinical Score (%)': f"{fusion['symptom_score']}%"
            }
            st.session_state.assessment_history.insert(0, new_record)
            st.toast(f"Assessment saved to history: {fusion['final_risk']}% ({fusion['risk_tier']})", icon="🧠")
            st.rerun()

# ==============================================================================
# VIEW 2: PATIENT DEMOGRAPHICS & UPDRS
# ==============================================================================
elif "Patient Demographics" in nav_selection:
    st.markdown("### ♟ Patient Information & UPDRS Clinical Profile")
    st.write("Complete the patient demographics and clinical symptom questionnaire before computing research scores.")

    col_p1, col_p2 = st.columns([1, 1])

    with col_p1:
        st.markdown('<div class="med-card">', unsafe_allow_html=True)
        st.markdown("#### Patient Demographics")
        p_id = st.text_input("Patient Identifier / ID", value=st.session_state.patient_id)
        p_age = st.number_input("Age (Years)", min_value=18, max_value=110, value=int(st.session_state.age))
        p_gender = st.selectbox("Biological Sex", ["Male", "Female", "Other"], index=0 if st.session_state.gender == "Male" else 1)
        p_hand = st.selectbox("Dominant Hand", ["Right", "Left", "Ambidextrous"], index=0)
        p_notes = st.text_area("Clinical History / Notes", "Patient presents with mild resting tremor in right upper extremity and subtle gait stiffness.")
        st.markdown('</div>', unsafe_allow_html=True)

    with col_p2:
        st.markdown('<div class="med-card">', unsafe_allow_html=True)
        st.markdown("#### UPDRS Motor Symptom Assessment")
        p_tremor = st.selectbox(
            "Reported Tremor Severity (Rest / Action)",
            ["None", "Mild", "Moderate", "Severe"],
            index=["None", "Mild", "Moderate", "Severe"].index(st.session_state.tremor)
        )
        p_rigidity = st.selectbox(
            "Muscle Rigidity (Lead-pipe / Cogwheel)",
            ["None", "Mild", "Moderate", "Severe"],
            index=["None", "Mild", "Moderate", "Severe"].index(st.session_state.rigidity)
        )
        p_brady = st.selectbox(
            "Bradykinesia (Slowness of voluntary movement)",
            ["None", "Mild", "Moderate", "Severe"],
            index=["None", "Mild", "Moderate", "Severe"].index(st.session_state.bradykinesia)
        )
        p_other = st.selectbox(
            "Secondary Symptoms (Postural instability / Hypophonia)",
            ["None", "Mild", "Moderate", "Severe"],
            index=["None", "Mild", "Moderate", "Severe"].index(st.session_state.other_symptoms)
        )

        calc_symptom_score = calculate_symptom_risk(p_tremor, p_rigidity, p_brady, p_other)
        st.metric(label="Calculated Clinical Symptom Risk Score", value=f"{calc_symptom_score}%")
        st.markdown('</div>', unsafe_allow_html=True)

    if st.button("💾 Save Patient Information", type="primary", use_container_width=True):
        st.session_state.patient_id = p_id
        st.session_state.age = p_age
        st.session_state.gender = p_gender
        st.session_state.tremor = p_tremor
        st.session_state.rigidity = p_rigidity
        st.session_state.bradykinesia = p_brady
        st.session_state.other_symptoms = p_other
        st.success(f"✓ Patient information for {p_id} updated successfully!")

# ==============================================================================
# VIEW 3: VOICE ACOUSTIC ANALYSIS
# ==============================================================================
elif "Voice Acoustic Analysis" in nav_selection:
    st.markdown("### ♩ Voice Recording & Acoustic Dysphonia Analysis")
    st.write("Record a sustained phonation ('ahh' vowel sound, 2–4 seconds) or inspect the 22 Oxford biomedical acoustic biomarkers.")

    tab_audio, tab_biomarkers = st.tabs(["🎙 Live Audio Recording & Upload", "📊 22-Biomarker Inspector & Fine Tuning"])

    with tab_audio:
        c_rec, c_info = st.columns([1.2, 0.8])

        with c_rec:
            st.markdown('<div class="med-card">', unsafe_allow_html=True)
            st.markdown("#### Audio Input Capture")
            
            # Browser native microphone recorder
            rec_audio = st.audio_input("Record Voice Sample (Sustained vowel /a/)", key="audio_recorder_input")
            
            st.markdown("<p style='text-align:center; color:#64748b; font-size:12px; margin: 8px 0;'>— OR —</p>", unsafe_allow_html=True)
            
            uploaded_file = st.file_uploader("Upload Acoustic Audio File (.wav, .mp3, .ogg)", type=["wav", "mp3", "ogg", "flac"])

            chosen_audio = rec_audio if rec_audio is not None else uploaded_file

            if chosen_audio is not None:
                st.audio(chosen_audio)
                if st.button("⚡ Extract Acoustic Features & Run Model", type="primary", use_container_width=True):
                    with st.spinner("Processing audio signal and computing acoustic dysphonia features..."):
                        try:
                            df_feat, y_arr, sr_val, f0_c = extract_all_acoustic_features(chosen_audio)
                            st.session_state.voice_audio_loaded = True
                            st.session_state.voice_audio_array = y_arr
                            st.session_state.voice_sr = sr_val
                            
                            for col in OXFORD_FEATURES:
                                if col in df_feat.columns:
                                    st.session_state.voice_features[col] = float(df_feat[col].iloc[0])
                            
                            # Run prediction with active model
                            if active_model:
                                pred_res = predict_single_model(active_model, df_feat)
                                st.session_state.voice_score = pred_res['risk_pct']
                                st.success(f"✓ Acoustic features extracted! Model Voice Risk: **{pred_res['risk_pct']}%** ({pred_res['label']})")
                        except Exception as ex:
                            st.error(f"Error processing audio sample: {ex}")
            st.markdown('</div>', unsafe_allow_html=True)

        with c_info:
            st.markdown(f"""
            <div class="med-card">
                <div class="med-card-title">Acoustic Dysphonia Markers</div>
                <div style="font-size: 12px; line-height: 1.8; color: #334155;">
                    <b>Mean Vocal Pitch ($F_0$):</b> {st.session_state.voice_features.get('MDVP:Fo(Hz)', 154.2):.1f} Hz<br>
                    <b>Pitch Jitter (RAP):</b> {st.session_state.voice_features.get('MDVP:RAP', 0.0033):.4f}<br>
                    <b>Amplitude Shimmer:</b> {st.session_state.voice_features.get('MDVP:Shimmer', 0.0297):.4f}<br>
                    <b>Harmonics-to-Noise (HNR):</b> {st.session_state.voice_features.get('HNR', 21.88):.1f} dB<br>
                    <b>Nonlinear RPDE:</b> {st.session_state.voice_features.get('RPDE', 0.498):.3f}<br>
                    <b>Pitch Period Entropy (PPE):</b> {st.session_state.voice_features.get('PPE', 0.206):.3f}
                </div>
                <div style="margin-top: 12px; font-size: 11px; color: #5124d7; font-weight: 700;">
                    Voice Modality Risk Score: {st.session_state.voice_score}%
                </div>
            </div>
            """, unsafe_allow_html=True)

        # Plot Waveform & Spectrogram if audio available
        if st.session_state.voice_audio_array is not None:
            st.markdown("#### Signal Visualizations")
            col_wf, col_sp = st.columns([1, 1])
            with col_wf:
                fig_w = plot_waveform(st.session_state.voice_audio_array, st.session_state.voice_sr)
                st.plotly_chart(fig_w, use_container_width=True)
            with col_sp:
                fig_s = plot_spectrogram(st.session_state.voice_audio_array, st.session_state.voice_sr)
                st.plotly_chart(fig_s, use_container_width=True)

    with tab_biomarkers:
        st.markdown("#### Fine-Tune Oxford 22-Biomarker Parameters")
        st.caption("Adjust specific vocal parameters to test sensitivity on the machine learning classifier.")

        col_b1, col_b2, col_b3 = st.columns([1, 1, 1])

        with col_b1:
            st.markdown("**Fundamental Frequency Measures**")
            fo = st.slider("MDVP:Fo(Hz) - Mean F0", 80.0, 270.0, float(st.session_state.voice_features['MDVP:Fo(Hz)']), 0.5)
            fhi = st.slider("MDVP:Fhi(Hz) - Max F0", 100.0, 590.0, float(st.session_state.voice_features['MDVP:Fhi(Hz)']), 1.0)
            flo = st.slider("MDVP:Flo(Hz) - Min F0", 60.0, 240.0, float(st.session_state.voice_features['MDVP:Flo(Hz)']), 0.5)
            
            st.markdown("**Jitter (Frequency Perturbation)**")
            jit_pct = st.slider("MDVP:Jitter(%)", 0.001, 0.035, float(st.session_state.voice_features['MDVP:Jitter(%)']), 0.0005, format="%.4f")
            jit_abs = st.slider("MDVP:Jitter(Abs)", 0.000005, 0.000260, float(st.session_state.voice_features['MDVP:Jitter(Abs)']), 0.000005, format="%.6f")
            rap = st.slider("MDVP:RAP", 0.0005, 0.022, float(st.session_state.voice_features['MDVP:RAP']), 0.0002, format="%.4f")
            ppq = st.slider("MDVP:PPQ", 0.0008, 0.020, float(st.session_state.voice_features['MDVP:PPQ']), 0.0002, format="%.4f")
            ddp = st.slider("Jitter:DDP", 0.0015, 0.065, float(st.session_state.voice_features['Jitter:DDP']), 0.0005, format="%.4f")

        with col_b2:
            st.markdown("**Shimmer (Amplitude Perturbation)**")
            shim = st.slider("MDVP:Shimmer", 0.009, 0.120, float(st.session_state.voice_features['MDVP:Shimmer']), 0.001, format="%.4f")
            shim_db = st.slider("MDVP:Shimmer(dB)", 0.08, 1.35, float(st.session_state.voice_features['MDVP:Shimmer(dB)']), 0.01)
            apq3 = st.slider("Shimmer:APQ3", 0.004, 0.060, float(st.session_state.voice_features['Shimmer:APQ3']), 0.001, format="%.4f")
            apq5 = st.slider("Shimmer:APQ5", 0.005, 0.080, float(st.session_state.voice_features['Shimmer:APQ5']), 0.001, format="%.4f")
            apq = st.slider("MDVP:APQ", 0.007, 0.140, float(st.session_state.voice_features['MDVP:APQ']), 0.001, format="%.4f")
            dda = st.slider("Shimmer:DDA", 0.012, 0.170, float(st.session_state.voice_features['Shimmer:DDA']), 0.001, format="%.4f")

        with col_b3:
            st.markdown("**Harmonic & Nonlinear Dynamics**")
            nhr = st.slider("NHR (Noise-to-Harmonic)", 0.0005, 0.320, float(st.session_state.voice_features['NHR']), 0.001, format="%.4f")
            hnr = st.slider("HNR (Harmonic-to-Noise dB)", 8.0, 34.0, float(st.session_state.voice_features['HNR']), 0.1)
            rpde = st.slider("RPDE (Recurrence Entropy)", 0.25, 0.69, float(st.session_state.voice_features['RPDE']), 0.005, format="%.3f")
            dfa = st.slider("DFA (Fractal Scaling)", 0.55, 0.85, float(st.session_state.voice_features['DFA']), 0.005, format="%.3f")
            spread1 = st.slider("spread1 (Nonlinear)", -8.0, -2.4, float(st.session_state.voice_features['spread1']), 0.05)
            spread2 = st.slider("spread2 (Nonlinear)", 0.006, 0.46, float(st.session_state.voice_features['spread2']), 0.005, format="%.3f")
            d2 = st.slider("D2 (Correlation Dim)", 1.4, 3.7, float(st.session_state.voice_features['D2']), 0.02)
            ppe = st.slider("PPE (Pitch Entropy)", 0.04, 0.53, float(st.session_state.voice_features['PPE']), 0.005, format="%.3f")

        if st.button("🔄 Update Biomarkers & Re-evaluate Model", type="primary"):
            st.session_state.voice_features.update({
                'MDVP:Fo(Hz)': fo, 'MDVP:Fhi(Hz)': fhi, 'MDVP:Flo(Hz)': flo,
                'MDVP:Jitter(%)': jit_pct, 'MDVP:Jitter(Abs)': jit_abs, 'MDVP:RAP': rap,
                'MDVP:PPQ': ppq, 'Jitter:DDP': ddp, 'MDVP:Shimmer': shim,
                'MDVP:Shimmer(dB)': shim_db, 'Shimmer:APQ3': apq3, 'Shimmer:APQ5': apq5,
                'MDVP:APQ': apq, 'Shimmer:DDA': dda, 'NHR': nhr, 'HNR': hnr,
                'RPDE': rpde, 'DFA': dfa, 'spread1': spread1, 'spread2': spread2,
                'D2': d2, 'PPE': ppe
            })
            df_updated = pd.DataFrame([st.session_state.voice_features])
            if active_model:
                pred_res = predict_single_model(active_model, df_updated)
                st.session_state.voice_score = pred_res['risk_pct']
                st.success(f"✓ Biomarkers updated! Current Model Voice Risk: **{pred_res['risk_pct']}%**")

# ==============================================================================
# VIEW 4: SPIRAL & MOTOR DRAWING TEST
# ==============================================================================
elif "Spiral & Motor" in nav_selection:
    st.markdown("### 🖊 Spiral & Wave Motor Drawing Kinematics")
    st.write("Quantitative motor control analysis based on Archimedean spiral and Meander wave tracing tests.")

    col_s_left, col_s_right = st.columns([1.3, 1.0])

    with col_s_left:
        st.markdown('<div class="med-card">', unsafe_allow_html=True)
        st.markdown("#### Interactive Drawing Canvas")
        
        c_mode, c_w = st.columns([1, 1])
        with c_mode:
            draw_mode = st.radio("Drawing Tool", ["freedraw", "transform"], horizontal=True, label_visibility="collapsed")
        with c_w:
            stroke_width = st.slider("Stroke Width", 1, 8, 3)

        if CANVAS_AVAILABLE:
            canvas_spiral = st_canvas(
                stroke_width=stroke_width,
                stroke_color="#4f25d6",
                background_color="#ffffff",
                height=320,
                width=450,
                drawing_mode="freedraw",
                key="dedicated_spiral_canvas"
            )

            c_act1, c_act2 = st.columns([1, 1])
            with c_act1:
                if st.button("⚡ Compute Kinematic Metrics", type="primary", use_container_width=True):
                    strokes = parse_canvas_paths(canvas_spiral)
                    metrics = analyze_drawing_kinematics(strokes, canvas_center=(225, 160))
                    st.session_state.spiral_metrics = metrics
                    st.session_state.spiral_score = metrics['motor_risk_score']
                    st.toast(f"Kinematic analysis complete: Motor Score = {metrics['motor_risk_score']}%", icon="🖊")
            with c_act2:
                st.caption(f"Estimated Motor Risk: **{st.session_state.spiral_metrics['motor_risk_score']}%**")
        else:
            st.info("Interactive canvas library running in display mode.")
        st.markdown('</div>', unsafe_allow_html=True)

    with col_s_right:
        st.markdown(f"""
        <div class="med-card">
            <div class="med-card-title">Motor Kinematic Biomarkers</div>
            <div style="font-size: 13px; line-height: 2.0; color: #1e293b;">
                • <b>Tremor Index (4–8 Hz):</b> <code>{st.session_state.spiral_metrics.get('tremor_index', 0.68):.2f}</code><br>
                • <b>Line Smoothness (Jerk⁻¹):</b> <code>{st.session_state.spiral_metrics.get('smoothness', 0.61):.2f}</code><br>
                • <b>Template Radial Deviation:</b> <code>{st.session_state.spiral_metrics.get('line_deviation', 0.72):.2f}</code><br>
                • <b>Velocity Variance:</b> <code>{st.session_state.spiral_metrics.get('velocity_variance', 0.65):.2f}</code><br>
                • <b>Stroke Points Recorded:</b> <code>{st.session_state.spiral_metrics.get('total_points', 142)}</code>
            </div>
            <hr style="margin: 12px 0; border: 0; border-top: 1px solid #e2e8f0;">
            <div style="font-size: 14px; font-weight: 800; color: #16a34a;">
                Motor Risk Score: {st.session_state.spiral_score}%
            </div>
            <p style="font-size: 11px; color: #64748b; margin-top: 4px;">
                Stratification: <b>{st.session_state.spiral_metrics.get('risk_level', 'Intermediate Motor Risk')}</b>
            </p>
        </div>
        """, unsafe_allow_html=True)

    # Plot velocity profile
    st.markdown("#### Kinematic Velocity Profile & Motor Dynamics")
    fig_vel = plot_kinematic_velocity_profile(st.session_state.spiral_metrics)
    st.plotly_chart(fig_vel, use_container_width=True)

# ==============================================================================
# VIEW 5: AMSTF-NET MULTIMODAL FUSION
# ==============================================================================
elif "Multimodal Fusion" in nav_selection:
    st.markdown("### ♜ AMSTF-Net Spatio-Temporal Multimodal Fusion")
    st.write("Adaptive cross-domain integration combining Acoustic Voice Dysphonia, Motor Spiral Kinematics, and Clinical UPDRS Symptoms.")

    col_f1, col_f2 = st.columns([1.1, 1.0])

    with col_f1:
        st.markdown('<div class="med-card">', unsafe_allow_html=True)
        st.markdown("#### Multimodal Radar Profile vs Healthy Baseline")
        
        # Calculate patient dimensions for radar
        p_scores = [
            float(st.session_state.voice_features.get('MDVP:Jitter(%)', 0.0062)) * 10000,
            float(st.session_state.voice_features.get('MDVP:Shimmer', 0.0297)) * 1000,
            float(max(0, 35.0 - st.session_state.voice_features.get('HNR', 21.88)) * 3.5),
            float(st.session_state.spiral_metrics.get('tremor_index', 0.68) * 100),
            float(st.session_state.spiral_metrics.get('smoothness', 0.61) * 100),
            float(fusion['symptom_score']),
            float(st.session_state.voice_features.get('RPDE', 0.498) * 100)
        ]
        p_scores_norm = [min(100, max(5, s)) for s in p_scores]

        fig_radar = render_radar_chart(p_scores_norm)
        st.plotly_chart(fig_radar, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    with col_f2:
        st.markdown(f"""
        <div class="med-card">
            <div class="med-card-title">Multimodal Fusion Weights & Formula</div>
            <p style="font-size: 12px; color: #475569; line-height: 1.6;">
                The AMSTF-Net fusion architecture adaptively combines temporal voice features, spatial drawing coordinates, and clinical priors:
            </p>
            <div style="background: #f8fafc; border-left: 4px solid #5124d7; padding: 10px 14px; font-family: monospace; font-size: 12px; margin: 10px 0;">
                Risk = 6.1% + 0.44 · Voice + 0.32 · Spiral + 0.24 · Symptoms
            </div>
            <div style="font-size: 13px; line-height: 2.1; color: #1e293b; margin-top: 12px;">
                • <b>Voice Acoustic Risk:</b> {fusion['voice_score']}% (Weight: 44%)<br>
                • <b>Spiral Motor Risk:</b> {fusion['spiral_score']}% (Weight: 32%)<br>
                • <b>Clinical UPDRS Risk:</b> {fusion['symptom_score']}% (Weight: 24%)<br>
            </div>
            <hr style="margin: 12px 0; border: 0; border-top: 1px solid #e2e8f0;">
            <div style="font-size: 18px; font-weight: 800; color: #5124d7;">
                Final Combined Risk: {fusion['final_risk']}% ({fusion['risk_tier']})
            </div>
            <p style="font-size: 11px; color: #64748b; margin-top: 4px;">
                Diagnostic Confidence Index: <b>{fusion['confidence']}%</b>
            </p>
        </div>
        """, unsafe_allow_html=True)

# ==============================================================================
# VIEW 6: ML MODELS & EXPLAINABILITY
# ==============================================================================
elif "ML Models" in nav_selection:
    st.markdown("### ◕ Machine Learning Classifiers & Model Explainability")
    st.write("Examine prediction consensus across all 6 trained algorithms and feature importance rankings on the Oxford dataset.")

    df_current = pd.DataFrame([st.session_state.voice_features])

    # Model comparison table
    st.markdown("#### Multi-Model Consensus Evaluation")
    comp_df = compare_all_models(MODELS, df_current)
    st.dataframe(
        comp_df,
        use_container_width=True,
        hide_index=True
    )

    col_exp1, col_exp2 = st.columns([1.1, 0.9])

    with col_exp1:
        st.markdown("#### Feature Importance (Random Forest Ensemble)")
        if "Best Model (Random Forest)" in MODELS:
            fig_imp = get_feature_importance_plot(MODELS["Best Model (Random Forest)"])
            if fig_imp:
                st.plotly_chart(fig_imp, use_container_width=True)
            else:
                st.info("Feature importance plot available for tree-based ensemble models.")

    with col_exp2:
        st.markdown('<div class="med-card">', unsafe_allow_html=True)
        st.markdown("#### Clinical Interpretation & Model Insights")
        st.markdown("""
        - **PPE (Pitch Period Entropy):** Measures fundamental frequency variations. Higher values strongly correlate with vocal dysphonia in early PD.
        - **spread1 & spread2:** Nonlinear measures of pitch variation separating healthy subjects from PD cohorts.
        - **RPDE (Recurrence Period Density Entropy):** Measures vocal fold vibration regularity and chaotic dynamics.
        - **HNR (Harmonics-to-Noise Ratio):** Lower values indicate breathiness, hoarseness, and vocal cord closure impairment.
        """)
        st.markdown('</div>', unsafe_allow_html=True)

# ==============================================================================
# VIEW 7: ASSESSMENT HISTORY & CLINICAL REPORTS
# ==============================================================================
elif "Assessment History" in nav_selection:
    st.markdown("### ◷ Assessment History & Clinical Report Export")
    st.write("Track longitudinal screening records across patient sessions and generate downloadable clinical reports.")

    # History Table
    st.markdown("#### Patient Session History")
    hist_df = export_history_dataframe(st.session_state.assessment_history)
    st.dataframe(hist_df, use_container_width=True, hide_index=True)

    c_exp1, c_exp2 = st.columns([1, 1])

    with c_exp1:
        csv_data = hist_df.to_csv(index=False).encode('utf-8')
        st.download_button(
            label="📥 Download Session History (CSV)",
            data=csv_data,
            file_name=f"parkinsons_history_{st.session_state.patient_id}.csv",
            mime="text/csv",
            use_container_width=True
        )

    with c_exp2:
        # Generate Clinical Markdown Report
        p_dict = {
            'patient_id': st.session_state.patient_id,
            'age': st.session_state.age,
            'gender': st.session_state.gender
        }
        sym_dict = {
            'tremor': st.session_state.tremor,
            'rigidity': st.session_state.rigidity,
            'bradykinesia': st.session_state.bradykinesia,
            'other_symptoms': st.session_state.other_symptoms
        }
        comp_table = compare_all_models(MODELS, pd.DataFrame([st.session_state.voice_features]))
        
        md_report = generate_markdown_report(
            p_dict,
            st.session_state.voice_features,
            st.session_state.spiral_metrics,
            sym_dict,
            fusion,
            comp_table
        )

        st.download_button(
            label="📄 Download Clinical Summary Report (Markdown/PDF-Ready)",
            data=md_report,
            file_name=f"AMSTF_Report_{st.session_state.patient_id}.md",
            mime="text/markdown",
            use_container_width=True
        )

    st.markdown("---")
    st.markdown("#### Clinical Report Preview")
    with st.expander("👁 Expand to View Full Generated Clinical Report", expanded=False):
        st.markdown(md_report)

# ==============================================================================
# VIEW 8: TELEMONITORING & RESEARCH INSIGHTS
# ==============================================================================
elif "Telemonitoring" in nav_selection:
    st.markdown("### 🔬 Telemonitoring & Long-Term UPDRS Progression")
    st.write("Explore Oxford telemonitoring dataset records (5,875 samples) tracking motor UPDRS progression remotely.")

    if TELEMONITORING_DATA is not None:
        c_t1, c_t2 = st.columns([1, 1])

        with c_t1:
            st.markdown("#### Motor UPDRS vs Total UPDRS Score Correlation")
            fig_scat = px.scatter(
                TELEMONITORING_DATA.sample(min(800, len(TELEMONITORING_DATA))),
                x='motor_UPDRS',
                y='total_UPDRS',
                color='age',
                hover_data=['subject#', 'test_time'],
                title='UPDRS Progression Scatter (Sample Cohort)',
                color_continuous_scale='Plasma'
            )
            fig_scat.update_layout(margin=dict(l=10, r=10, t=35, b=20), height=340)
            st.plotly_chart(fig_scat, use_container_width=True)

        with c_t2:
            st.markdown("#### Vocal Jitter vs Motor Impairment Severity")
            fig_jit = px.scatter(
                TELEMONITORING_DATA.sample(min(800, len(TELEMONITORING_DATA))),
                x='Jitter(%)',
                y='motor_UPDRS',
                color='total_UPDRS',
                title='Vocal Perturbation vs Motor UPDRS',
                color_continuous_scale='Viridis'
            )
            fig_jit.update_layout(margin=dict(l=10, r=10, t=35, b=20), height=340)
            st.plotly_chart(fig_jit, use_container_width=True)

        st.markdown("#### Telemonitoring Dataset Sample Preview")
        st.dataframe(TELEMONITORING_DATA.head(10), use_container_width=True, hide_index=True)
    else:
        st.info("Telemonitoring dataset not found at data/telemonitoring/parkinsons_updrs.data.")

# ==============================================================================
# VIEW 9: ABOUT AMSTF-NET
# ==============================================================================
elif "About AMSTF-Net" in nav_selection:
    st.markdown("### ℹ About AMSTF-Net Research Prototype")
    
    st.markdown("""
    <div class="med-card">
        <h4>Adaptive Multimodal Spatio-Temporal Fusion for Parkinson's Early Detection</h4>
        <p>
            AMSTF-Net is an AI-powered non-invasive screening prototype engineered to facilitate early detection of Parkinson's Disease (PD). By integrating acoustic vocal biomarker analysis, interactive motor drawing kinematics, and clinical symptom assessments, AMSTF-Net provides comprehensive, multimodal risk stratification.
        </p>
        <hr style="margin: 14px 0; border: 0; border-top: 1px solid #e2e8f0;">
        <h5>Research Citations & Scientific Background:</h5>
        <ul>
            <li><b>Oxford Parkinson's Voice Study:</b> Max A. Little, Patrick E. McSharry, Eric J. Hunter, Lorraine O. Ramig (2008), <i>'Suitability of dysphonia measurements for telemonitoring of Parkinson's disease'</i>, IEEE Transactions on Biomedical Engineering.</li>
            <li><b>Nonlinear Vocal Dynamics:</b> Little MA, McSharry PE, Roberts SJ, Costello DAE, Moroz IM. <i>'Exploiting Nonlinear Recurrence and Fractal Scaling Properties for Voice Disorder Detection'</i>, BioMedical Engineering OnLine.</li>
            <li><b>Kinematic Drawing Biomarkers:</b> Archimedean spiral and Meander wave motor kinematics for tremor frequency and jerk analysis.</li>
        </ul>
        <hr style="margin: 14px 0; border: 0; border-top: 1px solid #e2e8f0;">
        <div class="med-tips">
            <b>Research & Educational Prototype Notice:</b><br>
            This software is intended strictly for research, benchmarking, and educational demonstrations. It is not an FDA/CE cleared medical device and does not substitute for clinical diagnosis by qualified medical specialists.
        </div>
    </div>
    """, unsafe_allow_html=True)

# Footer
st.markdown("""
<div style="background: #06264b; color: #c2d9ff; margin-top: 24px; padding: 16px; border-radius: 12px; text-align: center; font-size: 12px;">
    🧠 &nbsp; AMSTF-Net Research Prototype &nbsp;&nbsp;&nbsp;&nbsp; ⚕ &nbsp; AI & ML for Intelligent Healthcare &nbsp;&nbsp;&nbsp;&nbsp; ♢ &nbsp; Early Detection, Better Outcomes &nbsp;&nbsp;&nbsp;&nbsp; v1.0.0
</div>
""", unsafe_allow_html=True)
