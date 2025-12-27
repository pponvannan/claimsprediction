import pandas as pd
import joblib
import os

# Professional Color Palette
COLORS = {
    'primary': '#1f77b4',
    'secondary': '#ff7f0e', 
    'success': '#2ca02c',
    'danger': '#d62728',
    'medical': '#9467bd',
    'indemnity': '#e377c2',
    'background': '#f0f2f6'
}

def load_data(filepath):
    """
    Load dataset from CSV.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Dataset not found at {filepath}")
    return pd.read_csv(filepath)

def load_models(filepath):
    """
    Load trained models from pickle/joblib file.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Models file not found at {filepath}")
    return joblib.load(filepath)
