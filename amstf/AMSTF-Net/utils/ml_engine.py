import os
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# Feature list expected by all trained models in exact order
OXFORD_FEATURES = [
    'MDVP:Fo(Hz)', 'MDVP:Fhi(Hz)', 'MDVP:Flo(Hz)', 'MDVP:Jitter(%)',
    'MDVP:Jitter(Abs)', 'MDVP:RAP', 'MDVP:PPQ', 'Jitter:DDP', 'MDVP:Shimmer',
    'MDVP:Shimmer(dB)', 'Shimmer:APQ3', 'Shimmer:APQ5', 'MDVP:APQ', 'Shimmer:DDA',
    'NHR', 'HNR', 'RPDE', 'DFA', 'spread1', 'spread2', 'D2', 'PPE'
]

MODEL_FILES = {
    'Best Model (Random Forest)': 'best_model.joblib',
    'XGBoost Classifier': 'xgboost.joblib',
    'Random Forest': 'random_forest.joblib',
    'Support Vector Machine (SVM)': 'svm.joblib',
    'Multi-Layer Perceptron (MLP)': 'mlp.joblib',
    'Logistic Regression': 'logistic_regression.joblib'
}


@st.cache_resource
def load_all_models(models_dir=None):
    """
    Loads and caches all trained ML model artifacts.
    """
    if models_dir is None:
        models_dir = Path(__file__).parent.parent / "models"
    else:
        models_dir = Path(models_dir)

    loaded_models = {}
    for name, filename in MODEL_FILES.items():
        filepath = models_dir / filename
        if filepath.exists():
            try:
                loaded_models[name] = joblib.load(filepath)
            except Exception as e:
                print(f"Error loading model {filename}: {e}")
    return loaded_models


@st.cache_data
def load_dataset(data_dir=None):
    """
    Loads Oxford Parkinson's dataset.
    """
    if data_dir is None:
        data_dir = Path(__file__).parent.parent / "data"
    else:
        data_dir = Path(data_dir)

    csv_path = data_dir / "parkinsons.csv"
    if csv_path.exists():
        return pd.read_csv(csv_path)
    return None


@st.cache_data
def load_telemonitoring_data(data_dir=None):
    """
    Loads telemonitoring UPDRS dataset.
    """
    if data_dir is None:
        data_dir = Path(__file__).parent.parent / "data" / "telemonitoring"
    else:
        data_dir = Path(data_dir)

    updrs_path = data_dir / "parkinsons_updrs.data"
    if updrs_path.exists():
        return pd.read_csv(updrs_path)
    return None


def get_preset_patient_data():
    """
    Provides clinically distinct sample profiles for quick testing.
    """
    presets = {
        "Default Research Baseline": {
            'MDVP:Fo(Hz)': 154.2, 'MDVP:Fhi(Hz)': 197.1, 'MDVP:Flo(Hz)': 116.3,
            'MDVP:Jitter(%)': 0.0062, 'MDVP:Jitter(Abs)': 0.000044, 'MDVP:RAP': 0.0033,
            'MDVP:PPQ': 0.0034, 'Jitter:DDP': 0.0099, 'MDVP:Shimmer': 0.0297,
            'MDVP:Shimmer(dB)': 0.282, 'Shimmer:APQ3': 0.0156, 'Shimmer:APQ5': 0.0178,
            'MDVP:APQ': 0.0240, 'Shimmer:DDA': 0.0469, 'NHR': 0.0248, 'HNR': 21.88,
            'RPDE': 0.498, 'DFA': 0.718, 'spread1': -5.68, 'spread2': 0.226,
            'D2': 2.38, 'PPE': 0.206,
            'age': 62, 'gender': 'Male', 'tremor': 'Moderate', 'rigidity': 'Moderate',
            'bradykinesia': 'Mild', 'other_symptoms': 'Mild'
        },
        "Healthy Control (Negative Screen)": {
            'MDVP:Fo(Hz)': 197.076, 'MDVP:Fhi(Hz)': 206.896, 'MDVP:Flo(Hz)': 192.055,
            'MDVP:Jitter(%)': 0.00289, 'MDVP:Jitter(Abs)': 0.000010, 'MDVP:RAP': 0.00166,
            'MDVP:PPQ': 0.00168, 'Jitter:DDP': 0.00498, 'MDVP:Shimmer': 0.01098,
            'MDVP:Shimmer(dB)': 0.097, 'Shimmer:APQ3': 0.00563, 'Shimmer:APQ5': 0.00680,
            'MDVP:APQ': 0.00802, 'Shimmer:DDA': 0.01689, 'NHR': 0.00339, 'HNR': 26.775,
            'RPDE': 0.422229, 'DFA': 0.741367, 'spread1': -7.348300, 'spread2': 0.177551,
            'D2': 1.743867, 'PPE': 0.085569,
            'age': 48, 'gender': 'Female', 'tremor': 'None', 'rigidity': 'None',
            'bradykinesia': 'None', 'other_symptoms': 'None'
        },
        "Early-Stage Parkinson's": {
            'MDVP:Fo(Hz)': 119.992, 'MDVP:Fhi(Hz)': 157.302, 'MDVP:Flo(Hz)': 74.997,
            'MDVP:Jitter(%)': 0.00784, 'MDVP:Jitter(Abs)': 0.000070, 'MDVP:RAP': 0.00370,
            'MDVP:PPQ': 0.00554, 'Jitter:DDP': 0.01109, 'MDVP:Shimmer': 0.04374,
            'MDVP:Shimmer(dB)': 0.426, 'Shimmer:APQ3': 0.02182, 'Shimmer:APQ5': 0.03130,
            'MDVP:APQ': 0.02971, 'Shimmer:DDA': 0.06545, 'NHR': 0.02211, 'HNR': 21.033,
            'RPDE': 0.414783, 'DFA': 0.815285, 'spread1': -4.813031, 'spread2': 0.266482,
            'D2': 2.301442, 'PPE': 0.284654,
            'age': 65, 'gender': 'Male', 'tremor': 'Mild', 'rigidity': 'Mild',
            'bradykinesia': 'Moderate', 'other_symptoms': 'Mild'
        },
        "Moderate-Advanced Parkinson's": {
            'MDVP:Fo(Hz)': 152.845, 'MDVP:Fhi(Hz)': 163.305, 'MDVP:Flo(Hz)': 89.441,
            'MDVP:Jitter(%)': 0.01467, 'MDVP:Jitter(Abs)': 0.000100, 'MDVP:RAP': 0.00865,
            'MDVP:PPQ': 0.00899, 'Jitter:DDP': 0.02596, 'MDVP:Shimmer': 0.07590,
            'MDVP:Shimmer(dB)': 0.720, 'Shimmer:APQ3': 0.04185, 'Shimmer:APQ5': 0.04899,
            'MDVP:APQ': 0.06240, 'Shimmer:DDA': 0.12555, 'NHR': 0.04780, 'HNR': 16.540,
            'RPDE': 0.618400, 'DFA': 0.789200, 'spread1': -3.456000, 'spread2': 0.389000,
            'D2': 2.890000, 'PPE': 0.421000,
            'age': 73, 'gender': 'Male', 'tremor': 'Severe', 'rigidity': 'Severe',
            'bradykinesia': 'Moderate', 'other_symptoms': 'Moderate'
        }
    }
    return presets


def predict_single_model(model, features_df):
    """
    Executes prediction with a single model.
    """
    # Ensure columns match expected list
    input_data = features_df[OXFORD_FEATURES]

    # Prediction
    pred = int(model.predict(input_data)[0])

    # Probability
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(input_data)[0]
        prob_pd = float(probs[1]) if len(probs) > 1 else float(probs[0])
    elif hasattr(model, "decision_function"):
        df_val = float(model.decision_function(input_data)[0])
        prob_pd = float(1.0 / (1.0 + np.exp(-df_val)))
    else:
        prob_pd = float(pred)

    return {
        'prediction': pred,
        'label': 'Parkinson\'s Pattern' if pred == 1 else 'Healthy / Negative',
        'probability': prob_pd,
        'risk_pct': round(prob_pd * 100.0, 1),
        'confidence': round(abs(prob_pd - 0.5) * 200.0, 1)
    }


def compare_all_models(models_dict, features_df):
    """
    Runs inference across all models and summarizes comparative results.
    """
    rows = []
    for name, model in models_dict.items():
        try:
            res = predict_single_model(model, features_df)
            rows.append({
                'Model Architecture': name,
                'Classification': res['label'],
                'PD Risk (%)': f"{res['risk_pct']}%",
                'Confidence': f"{res['confidence']}%",
                'Raw Probability': res['probability']
            })
        except Exception as e:
            rows.append({
                'Model Architecture': name,
                'Classification': 'Error',
                'PD Risk (%)': 'N/A',
                'Confidence': 'N/A',
                'Raw Probability': 0.5
            })

    return pd.DataFrame(rows)


def get_feature_importance_plot(model):
    """
    Generates feature importance bar chart if supported by model.
    """
    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
        df_imp = pd.DataFrame({
            'Feature': OXFORD_FEATURES,
            'Importance': importances
        }).sort_values('Importance', ascending=True)

        fig = px.bar(
            df_imp,
            x='Importance',
            y='Feature',
            orientation='h',
            title='Random Forest / Ensemble Feature Importance',
            color='Importance',
            color_continuous_scale='Purples'
        )
        fig.update_layout(
            margin=dict(l=10, r=10, t=35, b=20),
            height=450,
            plot_bgcolor='white',
            paper_bgcolor='white'
        )
        return fig
    return None
