import pandas as pd
import numpy as np
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

def train_models(data_path='data/workers_comp_claims.csv', models_path='models/trained_models.pkl'):
    """
    Trains multiple models and saves the artifacts.
    """
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Data file not found at {data_path}")
        
    df = pd.read_csv(data_path)
    
    # Setup X and y
    X = df.drop(['claim_id', 'severity'], axis=1)
    y = df['severity']
    
    # Encoders
    le = LabelEncoder()
    y_encoded = le.fit_transform(y) # Medical=0, Indemnity=1 (Check mapping)
    # Ensure Indemnity is Positive (1) for business logic if needed. 
    # Usually Alphabetical: Indemnity(0), Medical Only(1).
    # Let's force mapping: Medical Only(0), Indemnity(1)
    y_mapped = y.map({'Medical Only': 0, 'Indemnity': 1})
    
    # Preprocessing
    cat_features = ['gender', 'occupation', 'injury_type', 'body_part', 'state', 'medical_treatment_type', 'attorney_involved']
    num_features = ['age', 'days_to_report', 'prior_claims', 'weekly_wage']
    
    preprocessor = ColumnTransformer(transformers=[
        ('num', StandardScaler(), num_features),
        ('cat', OneHotEncoder(drop='first', handle_unknown='ignore'), cat_features)
    ])
    
    X_train, X_test, y_train, y_test = train_test_split(X, y_mapped, test_size=0.2, random_state=42)
    
    # Models
    models = {
        'Logistic Regression': LogisticRegression(max_iter=1000),
        'Random Forest': RandomForestClassifier(random_state=42),
        'Gradient Boosting': GradientBoostingClassifier(random_state=42),
        'XGBoost': XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42),
        'SVM': SVC(probability=True, random_state=42),
        'KNN': KNeighborsClassifier()
    }
    
    results = {}
    best_score = 0
    best_model_name = ""
    
    trained_pipelines = {}
    
    print("Training models...")
    for name, model in models.items():
        pipeline = Pipeline(steps=[('preprocessor', preprocessor), ('classifier', model)])
        pipeline.fit(X_train, y_train)
        
        y_pred = pipeline.predict(X_test)
        f1 = f1_score(y_test, y_pred)
        
        train_score = pipeline.score(X_train, y_train)
        test_score = pipeline.score(X_test, y_test)
        
        results[name] = {
            'Accuracy': accuracy_score(y_test, y_pred),
            'F1 Score': f1,
            'ROC AUC': roc_auc_score(y_test, pipeline.predict_proba(X_test)[:,1]) if hasattr(pipeline, "predict_proba") else 0
        }
        trained_pipelines[name] = pipeline
        
        if f1 > best_score:
            best_score = f1
            best_model_name = name
            
    print(f"Best Model: {best_model_name} (F1: {best_score:.3f})")
    
    # Save Artifacts
    os.makedirs(os.path.dirname(models_path), exist_ok=True)
    
    artifacts = {
        'models': trained_pipelines,
        'best_model_name': best_model_name,
        'metrics': pd.DataFrame(results).T,
        'X_test': X_test,
        'y_test': y_test, # For ROC plotting
        'features': num_features + cat_features # simplified tracking
    }
    
    joblib.dump(artifacts, models_path)
    print(f"Models saved to {models_path}")

if __name__ == "__main__":
    train_models()
