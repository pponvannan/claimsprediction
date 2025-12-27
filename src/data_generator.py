import pandas as pd
import numpy as np
import os

def generate_dataset(n_records=1000, output_path='data/workers_comp_claims.csv'):
    """
    Generates a synthetic workers' compensation dataset based on business rules.
    
    Args:
        n_records (int): Number of records to generate.
        output_path (str): Path to save the CSV file.
    """
    np.random.seed(42)
    
    # ensure directory exists
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # 1. Generate basic features
    claim_ids = [f"WC{i+1:04d}" for i in range(n_records)]
    ages = np.random.randint(18, 71, n_records)
    genders = np.random.choice(['M', 'F'], n_records, p=[0.6, 0.4])
    occupations = np.random.choice(
        ['Construction', 'Manufacturing', 'Retail', 'Healthcare', 'Office', 'Transportation', 'Hospitality', 'Warehouse'],
        n_records, p=[0.25, 0.20, 0.12, 0.10, 0.10, 0.08, 0.08, 0.07])
    injury_types = np.random.choice(
        ['Fracture', 'Sprain', 'Laceration', 'Burn', 'Contusion', 'Strain', 'Crush', 'Amputation', 'Concussion'],
        n_records, p=[0.15, 0.20, 0.15, 0.08, 0.12, 0.15, 0.05, 0.02, 0.08])
    body_parts = np.random.choice(
        ['Back', 'Knee', 'Shoulder', 'Hand', 'Wrist', 'Ankle', 'Neck', 'Leg', 'Arm', 'Finger', 'Eye', 'Head'],
        n_records)
    states = np.random.choice(['CA', 'TX', 'NY', 'FL', 'IL', 'PA', 'OH', 'GA', 'NC', 'MI'], n_records)
    days_to_report = np.random.exponential(5, n_records).astype(int) # Skewed dist
    prior_claims = np.random.poisson(0.5, n_records)
    weekly_wages = np.random.normal(1100, 400, n_records).astype(int)
    weekly_wages = np.maximum(weekly_wages, 300) # Floor
    medical_treatment = np.random.choice(
        ['Emergency', 'Urgent Care', 'Doctor Visit', 'Physical Therapy', 'Surgery'],
        n_records, p=[0.25, 0.20, 0.30, 0.20, 0.05])
    attorney_involved = np.random.choice(['Yes', 'No'], n_records, p=[0.2, 0.8])
    
    # 2. Assign Target Variable (Severity) based on rules
    severities = []
    
    for i in range(n_records):
        prob_indemnity = 0.2 # Base probability
        
        # Rule multipliers
        if injury_types[i] in ['Fracture', 'Amputation', 'Burn', 'Crush']: prob_indemnity += 0.4
        if occupations[i] in ['Construction', 'Manufacturing']: prob_indemnity += 0.1
        if ages[i] > 50: prob_indemnity += 0.1
        if body_parts[i] in ['Back', 'Knee', 'Shoulder']: prob_indemnity += 0.15
        if attorney_involved[i] == 'Yes': prob_indemnity += 0.4
        if medical_treatment[i] == 'Surgery': prob_indemnity += 0.5
        if days_to_report[i] > 10: prob_indemnity += 0.1
        
        # Cap at 0.95
        prob_indemnity = min(prob_indemnity, 0.95)
        
        severity = 'Indemnity' if np.random.random() < prob_indemnity else 'Medical Only'
        severities.append(severity)
        
    df = pd.DataFrame({
        'claim_id': claim_ids, 'age': ages, 'gender': genders, 'occupation': occupations,
        'injury_type': injury_types, 'body_part': body_parts, 'state': states,
        'days_to_report': days_to_report, 'prior_claims': prior_claims, 'weekly_wage': weekly_wages,
        'medical_treatment_type': medical_treatment, 'attorney_involved': attorney_involved,
        'severity': severities
    })
    
    df.to_csv(output_path, index=False)
    print(f"Dataset generated at {output_path}")

if __name__ == "__main__":
    generate_dataset()
