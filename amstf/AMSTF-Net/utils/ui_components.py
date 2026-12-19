import plotly.graph_objects as go
import streamlit as st


def inject_custom_css():
    """
    Injects custom CSS styling for medical dashboard aesthetic.
    """
    st.markdown("""
    <style>
        /* Global typography & base styling */
        @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');
        
        html, body, [class*="css"] {
            font-family: 'Plus Jakarta Sans', sans-serif;
            color: #102044;
        }

        /* Top header bar */
        .main-header {
            background: linear-gradient(135deg, #ffffff 0%, #f8faff 100%);
            border: 1px solid #dce4ef;
            border-radius: 16px;
            padding: 16px 24px;
            margin-bottom: 20px;
            box-shadow: 0 4px 14px rgba(18, 38, 80, 0.06);
            display: flex;
            align-items: center;
            justify-content: space-between;
        }
        
        .header-brand {
            display: flex;
            align-items: center;
            gap: 14px;
        }
        
        .brand-icon {
            font-size: 38px;
            filter: drop-shadow(0 2px 8px rgba(80, 48, 214, 0.3));
        }
        
        .brand-title {
            font-size: 24px;
            font-weight: 800;
            color: #4a21cb;
            margin: 0;
            letter-spacing: -0.5px;
        }
        
        .brand-sub {
            font-size: 11px;
            color: #4b5a75;
            font-weight: 600;
            margin: 0;
        }
        
        .header-center {
            text-align: center;
        }
        
        .header-center h2 {
            margin: 0;
            font-size: 20px;
            font-weight: 800;
            color: #0f1c3f;
        }
        
        .header-center p {
            margin: 2px 0 0 0;
            font-size: 12px;
            color: #5124d7;
            font-weight: 700;
        }
        
        .header-lab {
            text-align: right;
            font-size: 13px;
            color: #12387c;
            line-height: 1.3;
        }

        /* Glassmorphic card styling */
        .med-card {
            background: #ffffff;
            border: 1px solid #dce4ef;
            border-radius: 14px;
            padding: 20px;
            box-shadow: 0 3px 12px rgba(16, 32, 68, 0.05);
            margin-bottom: 16px;
            transition: transform 0.2s ease, box-shadow 0.2s ease;
        }
        
        .med-card:hover {
            box-shadow: 0 6px 18px rgba(16, 32, 68, 0.08);
        }
        
        .med-card-dark {
            background: radial-gradient(circle at 50% 30%, #163b68 0%, #041426 80%);
            color: #ffffff;
            border: 1px solid #234575;
            border-radius: 14px;
            padding: 22px;
            box-shadow: 0 4px 16px rgba(4, 20, 38, 0.25);
            text-align: center;
            margin-bottom: 16px;
        }
        
        .med-card-title {
            font-size: 16px;
            font-weight: 700;
            margin-bottom: 12px;
            display: flex;
            align-items: center;
            gap: 8px;
        }
        
        /* Metric Badges */
        .badge-high {
            background: linear-gradient(100deg, #bf1939, #86132b);
            color: white;
            font-weight: 800;
            padding: 6px 14px;
            border-radius: 8px;
            display: inline-block;
            font-size: 12px;
            letter-spacing: 0.5px;
        }
        
        .badge-medium {
            background: linear-gradient(100deg, #d98218, #9e5b08);
            color: white;
            font-weight: 800;
            padding: 6px 14px;
            border-radius: 8px;
            display: inline-block;
            font-size: 12px;
            letter-spacing: 0.5px;
        }
        
        .badge-low {
            background: linear-gradient(100deg, #189e49, #0e6b30);
            color: white;
            font-weight: 800;
            padding: 6px 14px;
            border-radius: 8px;
            display: inline-block;
            font-size: 12px;
            letter-spacing: 0.5px;
        }
        
        .badge-status {
            background: #eef2ff;
            color: #3b28cc;
            font-weight: 700;
            padding: 4px 10px;
            border-radius: 6px;
            font-size: 11px;
            display: inline-block;
        }
        
        /* Ring metrics container */
        .ring-card {
            background: #ffffff;
            border: 1px solid #dce4ef;
            border-radius: 12px;
            padding: 16px;
            text-align: center;
            box-shadow: 0 2px 8px rgba(16, 32, 68, 0.04);
            height: 100%;
        }
        
        .ring-title {
            font-size: 13px;
            font-weight: 700;
            margin-bottom: 10px;
            border-bottom: 1px solid #edf2f7;
            padding-bottom: 8px;
        }
        
        .ring-score {
            font-size: 28px;
            font-weight: 800;
            margin: 8px 0;
        }
        
        .sparkline {
            color: #7640e5;
            letter-spacing: -2px;
            font-size: 14px;
            margin: 4px 0 10px;
        }
        
        .feature-list {
            font-size: 11px;
            line-height: 1.8;
            text-align: left;
            color: #3c4b64;
        }
        
        .feature-list span {
            float: right;
            font-weight: 700;
            color: #102044;
        }

        /* Tips and callout styling */
        .med-tips {
            background: #f7f3ff;
            border: 1px solid #cbb5ff;
            border-radius: 10px;
            padding: 14px;
            font-size: 12px;
            line-height: 1.6;
            margin-top: 12px;
        }

        /* Streamlit button custom styles */
        .stButton>button {
            border-radius: 8px;
            font-weight: 700;
            padding: 8px 18px;
            transition: all 0.2s ease;
        }
    </style>
    """, unsafe_allow_html=True)


def render_app_header():
    """
    Renders top medical research banner.
    """
    st.markdown("""
    <div class="main-header">
        <div class="header-brand">
            <div class="brand-icon">🧠</div>
            <div>
                <h1 class="brand-title">AMSTF-Net</h1>
                <p class="brand-sub">Adaptive Multimodal Spatio-Temporal Fusion for Parkinson's Detection</p>
            </div>
        </div>
        <div class="header-center">
            <h2>Parkinson’s Risk Assessment</h2>
            <p>AI-Powered Early Screening & Clinical Research Prototype</p>
        </div>
        <div class="header-lab">
            ⚕ <b>AI & ML Research Lab</b><br>
            <span style="font-size:11px; color:#50658b;">Precision Healthcare & Neuro-Analytics</span>
        </div>
    </div>
    """, unsafe_allow_html=True)


def render_gauge_chart(score, title="Parkinson's Risk"):
    """
    Renders a gauge chart using Plotly with 3 color-coded clinical zones.
    """
    # Color logic
    if score < 30:
        bar_color = "#2aa94d"
        badge_text = "LOWER RISK"
    elif score < 60:
        bar_color = "#f59e0b"
        badge_text = "INTERMEDIATE RISK"
    else:
        bar_color = "#dc2626"
        badge_text = "HIGHER RISK"

    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=score,
        number={'suffix': "%", 'font': {'size': 38, 'color': '#ffffff', 'family': 'Plus Jakarta Sans'}},
        title={'text': title, 'font': {'size': 15, 'color': '#c2d9ff'}},
        gauge={
            'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': "#728eb7", 'tickvals': [0, 30, 60, 100], 'tickfont': {'color': '#9cb8dc', 'size': 10}},
            'bar': {'color': bar_color, 'thickness': 0.25},
            'bgcolor': "rgba(255, 255, 255, 0.05)",
            'borderwidth': 1,
            'bordercolor': "#234575",
            'steps': [
                {'range': [0, 30], 'color': 'rgba(42, 169, 77, 0.22)'},
                {'range': [30, 60], 'color': 'rgba(245, 158, 11, 0.22)'},
                {'range': [60, 100], 'color': 'rgba(220, 38, 38, 0.25)'}
            ],
            'threshold': {
                'line': {'color': "#ffffff", 'width': 3},
                'thickness': 0.8,
                'value': score
            }
        }
    ))

    fig.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        margin=dict(l=25, r=25, t=35, b=20),
        height=200
    )
    return fig, badge_text


def render_donut_chart(voice_pct=44.0, spiral_pct=32.0, symptom_pct=24.0):
    """
    Renders multimodal contribution donut chart.
    """
    total = voice_pct + spiral_pct + symptom_pct
    if total > 0:
        v_norm = round(voice_pct / total * 100, 1)
        s_norm = round(spiral_pct / total * 100, 1)
        c_norm = round(symptom_pct / total * 100, 1)
    else:
        v_norm, s_norm, c_norm = 44.0, 32.0, 24.0

    fig = go.Figure(data=[go.Pie(
        labels=['Voice Acoustics', 'Spiral Drawing', 'Clinical Symptoms'],
        values=[v_norm, s_norm, c_norm],
        hole=.55,
        marker=dict(colors=['#7440db', '#2aa94d', '#f97316']),
        textinfo='percent',
        textfont=dict(size=12, color='white', family='Plus Jakarta Sans'),
        hovertemplate='<b>%{label}</b><br>Contribution: %{value}%<extra></extra>'
    )])

    fig.update_layout(
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=-0.25, xanchor="center", x=0.5, font=dict(size=10)),
        margin=dict(l=10, r=10, t=10, b=10),
        height=200,
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)'
    )
    return fig


def render_radar_chart(patient_scores, baseline_scores=None):
    """
    Renders multimodal comparative radar chart.
    """
    categories = ['Voice Jitter', 'Voice Shimmer', 'Noise/HNR', 'Spiral Tremor', 'Spiral Smoothness', 'Motor Symptoms', 'Vocal Complexity']

    if baseline_scores is None:
        baseline_scores = [25, 20, 15, 20, 85, 10, 30]

    fig = go.Figure()

    fig.add_trace(go.Scatterpolar(
        r=baseline_scores,
        theta=categories,
        fill='toself',
        fillcolor='rgba(42, 169, 77, 0.15)',
        line=dict(color='#2aa94d', width=2),
        name='Healthy Baseline Range'
    ))

    fig.add_trace(go.Scatterpolar(
        r=patient_scores,
        theta=categories,
        fill='toself',
        fillcolor='rgba(116, 64, 219, 0.25)',
        line=dict(color='#7440db', width=2.5),
        name='Current Patient Profile'
    ))

    fig.update_layout(
        polar=dict(
            radialaxis=dict(
                visible=True,
                range=[0, 100],
                showticklabels=False,
                linecolor='#dce4ef',
                gridcolor='#edf2f7'
            )
        ),
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=-0.2, xanchor="center", x=0.5),
        margin=dict(l=35, r=35, t=25, b=25),
        height=320,
        paper_bgcolor='white'
    )
    return fig


def calculate_symptom_risk(tremor_level, rigidity_level, bradykinesia_level, other_level):
    """
    Calculates numerical clinical score from qualitative symptom reports.
    """
    weights = {'None': 15.0, 'Mild': 45.0, 'Moderate': 72.0, 'Severe': 94.0}
    t = weights.get(tremor_level, 45.0)
    r = weights.get(rigidity_level, 45.0)
    b = weights.get(bradykinesia_level, 45.0)
    o = weights.get(other_level, 45.0)

    # Weighted motor symptoms
    score = t * 0.32 + r * 0.28 + b * 0.28 + o * 0.12
    return round(score, 1)
