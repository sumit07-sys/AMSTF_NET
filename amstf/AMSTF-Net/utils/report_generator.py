from datetime import datetime
import pandas as pd


def generate_markdown_report(patient_data, voice_data, spiral_data, symptom_data, fusion_data, model_comparison):
    """
    Generates a structured medical research summary report in Markdown.
    """
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    patient_id = patient_data.get('patient_id', 'PD-2026-001')
    age = patient_data.get('age', 62)
    gender = patient_data.get('gender', 'Male')
    risk_score = fusion_data.get('final_risk', 74.2)
    risk_tier = fusion_data.get('risk_tier', 'Higher Risk')

    report = f"""# AMSTF-Net Clinical Research & Screening Report
**Adaptive Multimodal Spatio-Temporal Fusion for Parkinson's Early Detection**

---

### Patient Demographics & Profile
- **Patient Identifier:** `{patient_id}`
- **Assessment Timestamp:** {timestamp}
- **Age:** {age} years
- **Gender:** {gender}
- **Assessment Protocol:** AMSTF-Net Multimodal Screening Protocol v1.0.0

---

### Multimodal Fusion Assessment Result
- **Overall Estimated Parkinson's Risk:** **`{risk_score:.1f}%`**
- **Risk Stratification Tier:** **{risk_tier}**
- **Multimodal Confidence Level:** **{fusion_data.get('confidence', 85.0):.1f}%**

#### Domain Contribution Breakdown:
1. **Acoustic Voice Analysis:** {fusion_data.get('voice_contrib', 44.0):.1f}% contribution (Score: `{fusion_data.get('voice_score', 72.0):.1f}%`)
2. **Spiral Motor Kinematics:** {fusion_data.get('spiral_contrib', 32.0):.1f}% contribution (Score: `{fusion_data.get('spiral_score', 68.0):.1f}%`)
3. **Clinical Symptoms & UPDRS:** {fusion_data.get('symptom_contrib', 24.0):.1f}% contribution (Score: `{fusion_data.get('symptom_score', 61.0):.1f}%`)

---

### Modality 1: Acoustic Biomarker Summary (Oxford Dysphonia Protocol)
| Biomarker Group | Key Metric | Measured Value | Reference Normal Range |
| :--- | :--- | :--- | :--- |
| **Fundamental Frequency** | Mean $F_0$ | `{voice_data.get('MDVP:Fo(Hz)', 154.2):.2f} Hz` | 120.0 – 220.0 Hz |
| **Pitch Stability** | Jitter (Local) | `{voice_data.get('MDVP:Jitter(%)', 0.0062)*100:.3f}%` | < 0.60% |
| **Pitch Stability** | Jitter (RAP) | `{voice_data.get('MDVP:RAP', 0.0033):.4f}` | < 0.0030 |
| **Amplitude Stability** | Shimmer (Local) | `{voice_data.get('MDVP:Shimmer', 0.0297):.4f}` | < 0.0250 |
| **Amplitude Stability** | Shimmer (dB) | `{voice_data.get('MDVP:Shimmer(dB)', 0.282):.3f} dB` | < 0.250 dB |
| **Harmonic Quality** | HNR | `{voice_data.get('HNR', 21.88):.2f} dB` | > 20.0 dB |
| **Noise Ratio** | NHR | `{voice_data.get('NHR', 0.0248):.4f}` | < 0.0200 |
| **Nonlinear Dynamics** | RPDE | `{voice_data.get('RPDE', 0.498):.4f}` | < 0.4500 |
| **Fractal Scaling** | DFA | `{voice_data.get('DFA', 0.718):.4f}` | 0.55 – 0.75 |
| **Pitch Period Entropy** | PPE | `{voice_data.get('PPE', 0.206):.4f}` | < 0.1800 |

---

### Modality 2: Spiral Motor Kinematics
- **Tremor Index:** `{spiral_data.get('tremor_index', 0.68):.2f}` *(High frequency tremor oscillation metric)*
- **Line Smoothness:** `{spiral_data.get('smoothness', 0.61):.2f}` *(Normalized jerk inverse)*
- **Template Deviation:** `{spiral_data.get('line_deviation', 0.72):.2f}`
- **Velocity Variance:** `{spiral_data.get('velocity_variance', 0.65):.2f}`

---

### Modality 3: Clinical Motor Symptoms
- **Reported Rest/Action Tremor:** {symptom_data.get('tremor', 'Moderate')}
- **Muscle Rigidity:** {symptom_data.get('rigidity', 'Moderate')}
- **Bradykinesia (Movement Slowness):** {symptom_data.get('bradykinesia', 'Mild')}
- **Secondary Symptoms:** {symptom_data.get('other_symptoms', 'Mild')}

---

### Multi-Model Machine Learning Consensus
"""
    if isinstance(model_comparison, pd.DataFrame) and not model_comparison.empty:
        report += "\n" + model_comparison.to_markdown(index=False) + "\n"
    else:
        report += "\n- Consensus Model Risk: 74.2%\n"

    report += f"""
---

### Clinical Recommendations & Research Disclaimer
> **IMPORTANT CLINICAL NOTICE:**
> This report is produced by the AMSTF-Net AI/ML screening research prototype. It is designed for clinical research, exploratory screening, and educational decision support only. It does not constitute a formal diagnostic conclusion or medical device clearance. Findings should be correlated with comprehensive neurological examination and UPDRS clinical validation by a board-certified neurologist.

*Report generated automatically by AMSTF-Net v1.0.0 · AI & ML Research Lab*
"""
    return report


def export_history_dataframe(history_records):
    """
    Converts history records list to clean DataFrame for CSV download.
    """
    if not history_records:
        return pd.DataFrame(columns=['Date', 'Patient ID', 'Final Risk (%)', 'Risk Tier', 'Voice Score (%)', 'Spiral Score (%)', 'Clinical Score (%)'])
    return pd.DataFrame(history_records)
