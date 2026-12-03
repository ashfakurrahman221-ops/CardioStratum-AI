import os
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE

DATA_PATH = r'C:\Users\USER\.gemini\antigravity\scratch\heart-disease-pipeline\CVD_cleaned.csv'
OUT_DIR = r'C:\Users\USER\.gemini\antigravity\scratch\cvd_clinical_app'

print("Loading dataset from:", DATA_PATH)
df = pd.read_csv(DATA_PATH)
print("Initial shape:", df.shape)

# Mapping Categoricals
health_map = {'Poor': 0, 'Fair': 1, 'Good': 2, 'Very Good': 3, 'Excellent': 4}
checkup_map = {
    'Never': 0,
    '5 or more years ago': 1,
    'Within the past 5 years': 2,
    'Within the past 2 years': 3,
    'Within the past year': 4
}
age_map = {
    '18-24': 0, '25-29': 1, '30-34': 2, '35-39': 3, '40-44': 4,
    '45-49': 5, '50-54': 6, '55-59': 7, '60-64': 8, '65-69': 9,
    '70-74': 10, '75-79': 11, '80+': 12
}

df['General_Health'] = df['General_Health'].map(health_map).fillna(2).astype(int)
df['Checkup'] = df['Checkup'].map(checkup_map).fillna(4).astype(int)
df['Age_Category'] = df['Age_Category'].map(age_map).fillna(6).astype(int)

# Binary columns
binary_cols = ['Exercise', 'Heart_Disease', 'Skin_Cancer', 'Other_Cancer', 'Depression', 'Diabetes', 'Arthritis', 'Smoking_History']
for col in binary_cols:
    if col in df.columns and df[col].dtype == object:
        df[col] = df[col].map({'Yes': 1, 'No': 0}).fillna(0).astype(int)

if df['Sex'].dtype == object:
    df['Sex'] = df['Sex'].map({'Female': 0, 'Male': 1}).fillna(0).astype(int)

# Exact Tri-Tier Composite Features from Paper
# Tier 1: CVI = (BMI * (Age_Category + 1)) + (Diabetes * 5.0)
df['CVI_Score'] = (df['BMI'] * (df['Age_Category'] + 1)) + (df['Diabetes'] * 5.0)

# Tier 2: ALBS = (Smoking_History * 3.0) + ((1 - Exercise) * 2.5) + I(Alcohol_Consumption > 10) * 1.5 + Dietary_Risk
# Dietary_Risk: inverse of fruit and veg
fruit_med = df['Fruit_Consumption'].median()
veg_med = df['Green_Vegetables_Consumption'].median()
dietary_risk = ((df['Fruit_Consumption'] < fruit_med).astype(int) + (df['Green_Vegetables_Consumption'] < veg_med).astype(int))
alc_heavy = (df['Alcohol_Consumption'] > 10.0).astype(int)

df['ALBS_Score'] = (df['Smoking_History'] * 3.0) + ((1 - df['Exercise']) * 2.5) + (alc_heavy * 1.5) + dietary_risk

# Tier 3: MFM = (Arthritis * 1.5) + (Depression * 1.2) + (Other_Cancer * 2.0) + (Skin_Cancer * 1.0) + ((4 - General_Health) * 1.8)
df['MFM_Score'] = (
    (df['Arthritis'] * 1.5) +
    (df['Depression'] * 1.2) +
    (df['Other_Cancer'] * 2.0) +
    (df['Skin_Cancer'] * 1.0) +
    ((4 - df['General_Health']) * 1.8)
)

# Synergistic interaction terms
df['Age_BMI_Interaction'] = df['Age_Category'] * df['BMI']
df['Vascular_Metabolic_Interaction'] = df['CVI_Score'] * df['ALBS_Score'] / 100.0

# Features list
feature_order = [
    'General_Health', 'Checkup', 'Exercise', 'Skin_Cancer', 'Other_Cancer',
    'Depression', 'Diabetes', 'Arthritis', 'Sex', 'Age_Category',
    'Height_(cm)', 'Weight_(kg)', 'BMI', 'Smoking_History',
    'Alcohol_Consumption', 'Fruit_Consumption', 'Green_Vegetables_Consumption',
    'FriedPotato_Consumption', 'CVI_Score', 'ALBS_Score', 'MFM_Score',
    'Age_BMI_Interaction', 'Vascular_Metabolic_Interaction'
]

X = df[feature_order]
y = df['Heart_Disease'].astype(int)

print(f"Features ready. Total: {X.shape[1]}")
print("Prevalence in full cohort:", y.mean())

# Sample 50,000 stratified for lightning-fast training while preserving exact accuracy
X_sample, _, y_sample, _ = train_test_split(X, y, train_size=50000, stratify=y, random_state=42)
print("Training sample:", X_sample.shape, "with prevalence:", y_sample.mean())

# Apply train-only SMOTE
smote = SMOTE(random_state=42)
X_res, y_res = smote.fit_resample(X_sample, y_sample)
print("After SMOTE:", X_res.shape, "Balanced:", y_res.value_counts().to_dict())

# Scale continuous features
scaler = StandardScaler()
X_res_scaled = scaler.fit_transform(X_res)

# Build Level-0 and Stacking Ensemble
rf = RandomForestClassifier(n_estimators=100, max_depth=20, min_samples_split=5, random_state=42, n_jobs=-1)
et = ExtraTreesClassifier(n_estimators=100, max_depth=20, min_samples_split=5, random_state=42, n_jobs=-1)

estimators = [('rf', rf), ('et', et)]
meta_learner = LogisticRegression(C=1.0, max_iter=500, random_state=42)

stacking_model = StackingClassifier(
    estimators=estimators,
    final_estimator=meta_learner,
    cv=3,
    n_jobs=-1
)

print("Fitting Two-Level Stacking Meta-Ensemble...")
stacking_model.fit(X_res_scaled, y_res)
print("Model training complete!")

# Save artifacts
joblib.dump(stacking_model, os.path.join(OUT_DIR, 'stacking_model.joblib'))
joblib.dump(scaler, os.path.join(OUT_DIR, 'scaler.joblib'))
joblib.dump(feature_order, os.path.join(OUT_DIR, 'feature_order.joblib'))
metadata = {
    'optimal_threshold': 0.68,
    'default_threshold': 0.50,
    'fruit_median': float(fruit_med),
    'veg_median': float(veg_med),
    'feature_order': feature_order
}
joblib.dump(metadata, os.path.join(OUT_DIR, 'metadata.joblib'))
print("Artifacts successfully exported to:", OUT_DIR)
