# AMSTF-Net
WEB PAGE LINK:-https://amstf-net-acgw5r4mqwgj3cndcvxjrk.streamlit.app/
**Adaptive Multimodal Spatio-Temporal Fusion for Parkinson's Early Detection**

AMSTF-Net is an AI/ML healthcare research prototype that estimates Parkinson's disease risk by combining three complementary inputs:

- **Voice acoustics** — analysis of an uploaded or recorded voice sample
- **Spiral drawing kinematics** — motor-control and tremor analysis from an interactive drawing test
- **Clinical symptoms** — UPDRS-inspired inputs for tremor, rigidity, bradykinesia, and related symptoms

The application presents the results in an interactive Streamlit dashboard with risk visualizations, multi-model comparisons, feature importance, assessment history, and downloadable research reports.

> **Medical disclaimer:** AMSTF-Net is for research, educational, and exploratory screening purposes only. It is not a medical device, does not provide a diagnosis, and must not replace assessment by a qualified healthcare professional.

## Key Features

- Extracts 22 Oxford Parkinson's voice biomarkers, including pitch, jitter, shimmer, HNR/NHR, RPDE, DFA, and PPE.
- Supports voice-file analysis with waveform and spectrogram visualizations.
- Provides an interactive spiral canvas and evaluates tremor index, smoothness, line deviation, and velocity variance.
- Combines voice, motor, and symptom scores using adaptive multimodal weighted fusion.
- Runs inference and comparisons across Random Forest, XGBoost, SVM, MLP, and Logistic Regression models.
- Displays model confidence, feature importance, risk gauges, radar charts, and contribution charts.
- Includes preset patient profiles, assessment history, CSV export, and Markdown research-report generation.
- Uses the Oxford Parkinson's dataset and Parkinson's telemonitoring/UPDRS data included in the repository.

## Technology Stack

- **Application:** Python, Streamlit
- **Machine learning:** scikit-learn, XGBoost, Joblib
- **Data & scientific computing:** Pandas, NumPy, SciPy
- **Audio processing:** Librosa, SoundFile
- **Visualization:** Plotly
- **Interactive drawing:** streamlit-drawable-canvas

## Project Structure

```text
.
├── app.py                         # Main Streamlit application
├── requirements.txt               # Python dependencies
├── dashboard.html                 # Standalone dashboard prototype
├── data/
│   ├── parkinsons.csv             # Oxford Parkinson's voice dataset
│   └── telemonitoring/            # UPDRS telemonitoring data
├── models/                        # Pre-trained model artifacts
└── utils/
    ├── audio_processing.py        # Acoustic feature extraction and plots
    ├── drawing_analysis.py        # Spiral path and kinematic analysis
    ├── ml_engine.py               # Model loading, inference, comparison
    ├── report_generator.py        # Research-report and history export tools
    └── ui_components.py           # Dashboard styling and reusable charts
```

## Getting Started

### 1. Clone the repository

```bash
git clone <repository-url>
cd new_project18
```

### 2. Create and activate a virtual environment

```bash
python -m venv .venv
```

On Windows:

```powershell
.\.venv\Scripts\Activate.ps1
```

On macOS/Linux:

```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Start the application

```bash
streamlit run app.py
```

Streamlit will open the dashboard in your default browser.

## How It Works

1. Enter patient demographics and symptom severity, or choose a preset profile.
2. Upload a voice recording or provide a voice sample for acoustic analysis.
3. Draw a spiral in the interactive canvas and analyze its motor kinematics.
4. Select a classifier to review voice-based prediction results.
5. Generate a fused multimodal risk assessment and review the model comparison.
6. Save the assessment to history or export a research summary.

### Multimodal Risk Fusion

The prototype derives an estimated risk score from the following weighted domains:

| Domain | Default weight |
| --- | ---: |
| Voice acoustic analysis | 44% |
| Spiral motor analysis | 32% |
| Clinical symptom analysis | 24% |

The resulting score is categorized as lower, intermediate, or higher research risk. These thresholds are application-level screening indicators, not clinical diagnostic thresholds.

## Data and Models

- The project contains the Oxford Parkinson's voice dataset and a Parkinson's telemonitoring dataset.
- Pre-trained model files are stored under `models/` and loaded by the application at startup.
- Model predictions depend on the 22-feature Oxford acoustic feature schema defined in `utils/ml_engine.py`.

## Optional Standalone Prototype

`dashboard.html` is a browser-based interface prototype that demonstrates the dashboard workflow. The Streamlit application in `app.py` is the main implementation and includes the Python-based audio, drawing, and ML functionality.

## Limitations

- This is not clinically validated diagnostic software.
- Risk values and confidence indicators are prototype outputs and should not be interpreted as medical conclusions.
- Audio quality, microphone type, recording environment, and drawing device can affect extracted features.
- Any real-world clinical use requires appropriate validation, governance, privacy controls, and regulatory review.

## License

No license has been specified for this project. Add a license file before distributing or reusing the code publicly.
