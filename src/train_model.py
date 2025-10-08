# src/train_model.py
"""
Model Training Script for Injury Predictor
Author: Gabriel
Date: 2024
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import joblib
import warnings
warnings.filterwarnings('ignore')

def main():
    print("⚽ Training Injury Prediction Model...")
    
    # Create synthetic dataset for demo
    np.random.seed(42)
    n_samples = 1000
    
    data = {
        'age': np.random.randint(18, 38, n_samples),
        'previous_injuries': np.random.poisson(2, n_samples),
        'minutes_last_30_days': np.random.randint(0, 1200, n_samples),
        'fatigue_level': np.random.randint(1, 11, n_samples),
        'recovery_index': np.random.randint(3, 11, n_samples),
    }
    
    df = pd.DataFrame(data)
    
    # Create target variable
    risk_score = (
        df['age'] / 40 + 
        df['previous_injuries'] / 10 +
        df['minutes_last_30_days'] / 1200 +
        df['fatigue_level'] / 10 -
        df['recovery_index'] / 10
    )
    
    df['injury_risk'] = 1 / (1 + np.exp(-risk_score))
    df['injury_target'] = (df['injury_risk'] > df['injury_risk'].median()).astype(int)
    
    # Prepare features
    features = ['age', 'previous_injuries', 'minutes_last_30_days', 'fatigue_level', 'recovery_index']
    X = df[features]
    y = df['injury_target']
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Train model
    model = RandomForestClassifier(
        n_estimators=150,
        max_depth=12,
        min_samples_split=15,
        min_samples_leaf=8,
        random_state=42,
        class_weight='balanced'
    )
    
    model.fit(X_train, y_train)
    
    # Evaluate
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    
    print(f"✅ Model trained successfully!")
    print(f"📊 Accuracy: {accuracy:.3f}")
    print(f"🎯 Precision: {precision:.3f}")
    print(f"🔍 Recall: {recall:.3f}")
    print(f"📈 F1-Score: {f1:.3f}")
    
    # Save model and features
    joblib.dump(model, '../models/injury_predictor_model.pkl')
    joblib.dump(features, '../models/model_features.pkl')
    
    print("💾 Model saved to models/ directory")

if __name__ == "__main__":
    main()
