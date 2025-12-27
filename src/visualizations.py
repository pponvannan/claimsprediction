import plotly.express as px
import plotly.graph_objects as go
import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from sklearn.metrics import confusion_matrix, roc_curve, auc
from .utils import COLORS

def plot_class_balance(df):
    """Pie chart for Severity distribution."""
    fig = px.pie(df, names='severity', title='Claim Severity Distribution',
                 color='severity',
                 color_discrete_map={'Medical Only': COLORS['medical'], 'Indemnity': COLORS['indemnity']},
                 hole=0.4)
    fig.update_layout(font_family="Arial", title_font_size=20)
    return fig

def plot_roc_curves(models_dict, X_test, y_test):
    """Interactive ROC Curve comparison."""
    fig = go.Figure()
    fig.add_shape(type='line', line=dict(dash='dash', color='gray'), x0=0, x1=1, y0=0, y1=1)

    for name, model in models_dict.items():
        if hasattr(model, "predict_proba"):
            y_prob = model.predict_proba(X_test)[:, 1]
            fpr, tpr, _ = roc_curve(y_test, y_prob)
            roc_auc = auc(fpr, tpr)
            fig.add_trace(go.Scatter(x=fpr, y=tpr, name=f"{name} (AUC={roc_auc:.2f})", mode='lines'))
    
    fig.update_layout(title="ROC Curves Comparison", xaxis_title="False Positive Rate", 
                      yaxis_title="True Positive Rate", template="plotly_white",
                      legend=dict(y=0.01, x=0.99, xanchor='right', yanchor='bottom'))
    return fig

def plot_confusion_matrix_heatmap(model, X_test, y_test, model_name):
    """Seaborn heatmap for Confusion Matrix."""
    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)
    
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False,
                xticklabels=['Medical', 'Indemnity'],
                yticklabels=['Medical', 'Indemnity'], ax=ax)
    ax.set_title(f'Confusion Matrix: {model_name}', fontsize=14)
    ax.set_ylabel('Actual')
    ax.set_xlabel('Predicted')
    return fig

def plot_feature_importance(model, feature_names, top_n=10):
    """Horizontal bar chart for feature importance."""
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1]
    
    top_indices = indices[:top_n]
    top_features = [feature_names[i] for i in top_indices]
    top_importances = importances[top_indices]
    
    fig = px.bar(x=top_importances, y=top_features, orientation='h',
                 title=f'Top {top_n} Key Drivers of Severity',
                 labels={'x': 'Importance Score', 'y': 'Feature'},
                 color=top_importances, color_continuous_scale='Blues')
    fig.update_layout(yaxis={'categoryorder':'total ascending'}, showlegend=False)
    return fig

def plot_gauge_chart(probability):
    """Gauge chart for Indemnity probability."""
    fig = go.Figure(go.Indicator(
        mode = "gauge+number",
        value = probability * 100,
        domain = {'x': [0, 1], 'y': [0, 1]},
        title = {'text': "Indemnity Risk Score", 'font': {'size': 24}},
        gauge = {
            'axis': {'range': [None, 100], 'tickwidth': 1, 'tickcolor': "darkblue"},
            'bar': {'color': COLORS['indemnity']},
            'bgcolor': "white",
            'borderwidth': 2,
            'bordercolor': "gray",
            'steps': [
                {'range': [0, 50], 'color': COLORS['success']}, # Low risk
                {'range': [50, 75], 'color': COLORS['secondary']}, # Medium
                {'range': [75, 100], 'color': COLORS['danger']}], # High
            'threshold': {
                'line': {'color': "red", 'width': 4},
                'thickness': 0.75,
                'value': 80}}))
    return fig
