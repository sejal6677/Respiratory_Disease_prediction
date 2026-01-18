# # =========================
# # 2_model_training.py
# # =========================
# import pandas as pd
# import joblib
# from sklearn.model_selection import train_test_split
# from sklearn.preprocessing import LabelEncoder, StandardScaler
# from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
# from sklearn.metrics import accuracy_score

# # --- Load dataset ---
# data_path = "../respiratory_features.csv"
# data = pd.read_csv(data_path)
# print("✅ Data loaded successfully!")
# print(f"Shape: {data.shape}")
# print(f"Columns: {list(data.columns)}")

# # --- Drop non-numeric columns ---
# X = data.drop(columns=["label", "filename"], errors="ignore")
# y = data["label"]

# # --- Encode labels ---
# encoder = LabelEncoder()
# y_encoded = encoder.fit_transform(y)

# # --- Feature scaling ---
# scaler = StandardScaler()
# X_scaled = scaler.fit_transform(X)

# # --- Check class counts ---
# class_counts = pd.Series(y_encoded).value_counts()
# print("\n📊 Class distribution:")
# print(class_counts)

# # --- Safe stratified split ---
# if (class_counts < 2).any():
#     print("\n⚠️ Some classes have fewer than 2 samples. Using non-stratified split.")
#     stratify_option = None
# else:
#     stratify_option = y_encoded

# X_train, X_test, y_train, y_test = train_test_split(
#     X_scaled, y_encoded, test_size=0.2, random_state=42, stratify=stratify_option
# )

# # --- Define models ---
# rf = RandomForestClassifier(n_estimators=100, random_state=42)
# gb = GradientBoostingClassifier(n_estimators=100, random_state=42)

# # --- Ensemble model ---
# ensemble = VotingClassifier(estimators=[('rf', rf), ('gb', gb)], voting='soft')
# ensemble.fit(X_train, y_train)

# # --- Evaluate ---
# y_pred = ensemble.predict(X_test)
# acc = accuracy_score(y_test, y_pred)
# print(f"\n✅ Model trained successfully! Accuracy: {acc:.2f}")

# # --- Save models and encoders ---
# joblib.dump(ensemble, "../models/ensemble_model.pkl")
# joblib.dump(encoder, "../models/label_encoder.pkl")
# joblib.dump(scaler, "../models/scaler.pkl")

# print("\n📦 Models saved successfully in '../models/'")















# ============================================================
# 2_model_training.py — Train ML Models for Respiratory Disease Detection
# ============================================================

import pandas as pd
import numpy as np
import joblib
import warnings
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

warnings.filterwarnings("ignore")

print("🔹 Loading feature dataset...")

# ============================================================
#  STEP 1: Load Feature Data
# ============================================================
data_path = "../respiratory_features.csv"

try:
    data = pd.read_csv(data_path)
    print(f"✅ Data loaded successfully! Shape: {data.shape}")
except FileNotFoundError:
    print("❌ ERROR: features.csv not found in '../data/' folder!")
    exit()

# ============================================================
#  STEP 2: Preprocessing (Remove non-numeric columns, Encode labels, Scale features)
# ============================================================
non_numeric_cols = [col for col in data.columns if data[col].dtype == 'object' and col != 'label']
X = data.drop(columns=["label"] + non_numeric_cols, errors='ignore')
y = data["label"]

print(f"🧾 Dropped non-numeric columns: {non_numeric_cols}")

# Encode target labels
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

# Save encoder for later use in prediction/app
joblib.dump(label_encoder, "../models/label_encoder.pkl")

# Scale numeric features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
joblib.dump(scaler, "../models/scaler.pkl")
print("✅ Feature scaling completed and saved!")

# ============================================================
#  STEP 3: Split Data into Train/Test Sets
# ============================================================
# ============================================================
#  STEP 3: Split Data into Train/Test Sets (Handle small classes)
# ============================================================
try:
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
    )
    print(f"✅ Stratified dataset split into Train ({len(X_train)}) and Test ({len(X_test)}) samples")
except ValueError:
    print("⚠️ Some classes have too few samples — using random split instead.")
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y_encoded, test_size=0.2, random_state=42
    )
    print(f"✅ Random dataset split into Train ({len(X_train)}) and Test ({len(X_test)}) samples")

# ============================================================
#  STEP 4: Model Training
# ============================================================

# Random Forest Model
rf_model = RandomForestClassifier(n_estimators=200, random_state=42)
rf_model.fit(X_train, y_train)
print("🌲 Random Forest trained successfully!")

# XGBoost Model
xgb_model = XGBClassifier(
    n_estimators=200,
    learning_rate=0.05,
    max_depth=5,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42
)
xgb_model.fit(X_train, y_train)
print("⚡ XGBoost model trained successfully!")

# Gradient Boosting (optional, adds more diversity)
gb_model = GradientBoostingClassifier(n_estimators=150, learning_rate=0.1, random_state=42)
gb_model.fit(X_train, y_train)
print("🌿 Gradient Boosting trained successfully!")

# Ensemble Voting Classifier (combine all 3 models)
ensemble = VotingClassifier(
    estimators=[('rf', rf_model), ('xgb', xgb_model), ('gb', gb_model)],
    voting='soft'
)
ensemble.fit(X_train, y_train)
print("🤝 Ensemble (RF + XGB + GB) trained successfully!")

# ============================================================
#  STEP 5: Evaluation
# ============================================================
y_pred = ensemble.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print("\n✅ Model Evaluation Results:")
print(f"🎯 Accuracy: {acc:.2f}")
print("\n📊 Classification Report:\n", classification_report(y_test, y_pred, zero_division=0))
print("\n📉 Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

# ============================================================
#  STEP 6: Save Models
# ============================================================
joblib.dump(rf_model, "../models/random_forest_model.pkl")
joblib.dump(xgb_model, "../models/xgboost_model.pkl")
joblib.dump(ensemble, "../models/ensemble_model.pkl")

print("\n💾 All models saved successfully in '../models/' folder!")
print("🎉 Training pipeline completed successfully!")
