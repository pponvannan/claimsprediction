# Workers Compensation Claim Severity Classifier

## Overview
AI-powered system to classify workers' compensation claims as "Medical Only" or "Indemnity" (Lost Time). 
Built for insurance professionals to identify high-severity claims early.

## System Architecture
```
workers_comp_classifier/
├── data/               # Dataset storage
├── models/             # Serialized models and artifacts
├── src/                # Core logic
│   ├── data_generator.py   # Synthetic data engine
│   ├── model_training.py   # ML pipeline
│   ├── visualizations.py   # Plotting library
│   └── utils.py            # Helpers & Config
├── app.py              # Streamlit Interface
└── requirements.txt    # Dependencies
```

## Setup & Running
1.  **Install Dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

2.  **Generate Data**:
    ```bash
    python src/data_generator.py
    ```

3.  **Train Models**:
    ```bash
    python src/model_training.py
    ```

4.  **Launch Dashboard**:
    ```bash
    streamlit run app.py
    ```

## Deployment (Streamlit Cloud)
The easiest way to host this app is using **Streamlit Community Cloud**.

1.  **GitHub**:
    - Create a new repository on GitHub.
    - Push this code to the repository.
    ```bash
    git init
    git add .
    git commit -m "Initial commit"
    git branch -M main
    git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPO.git
    git push -u origin main
    ```

2.  **Streamlit Cloud**:
    - Go to [share.streamlit.io](https://share.streamlit.io/).
    - Connect your GitHub account.
    - Click "New app" > Select your repository.
    - Set Main file path to `app.py`.
    - Click **Deploy**!

## Model Performance
The system evaluates 6 algorithms. 
- **Best Performer**: Typically **Logistic Regression** or **Gradient Boosting** (F1 ~0.80+).
- **Key Features**: Surgery, Attorney Involvement, Injury Type.

## Dashboard Pages
1.  **Executive Dashboard**: High-level KPIs and business insights.
2.  **Model Diagnostics**: ROC Curves, Confusion Matrices, and Feature Importance.
3.  **Interactive Predictor**: Real-time severity scoring with "Indemnity Risk Gauge".
4.  **Data Explorer**: Deep dive into correlations and distributions.
