# # 3_model_evaluation.py
# import os
# import pandas as pd
# import joblib
# from sklearn.model_selection import train_test_split
# from sklearn.preprocessing import StandardScaler
# from sklearn.metrics import classification_report, accuracy_score, confusion_matrix

# # ----------------------------
# # ✅ Paths
# # ----------------------------
# base_dir = os.path.dirname(__file__)
# data_path = os.path.join(base_dir, "../respiratory_features.csv")
# model_path = os.path.join(base_dir, "../models/ensemble_model.pkl")
# label_encoder_path = os.path.join(base_dir, "../label_encoder.pkl")

# # ----------------------------
# # ✅ Load Data
# # ----------------------------
# print("🔹 Loading dataset...")
# data = pd.read_csv(data_path)
# print(f"✅ Data loaded successfully! Shape: {data.shape}\n")

# # Drop filename if present
# if "filename" in data.columns:
#     data = data.drop(columns=["filename"])

# # Separate features and labels
# X = data.drop(columns=["label"])
# y = data["label"]

# # ----------------------------
# # ✅ Load Label Encoder
# # ----------------------------
# label_encoder = None
# if os.path.exists(label_encoder_path):
#     label_encoder = joblib.load(label_encoder_path)
#     print("🔹 Label encoder loaded successfully.")
# else:
#     print("⚠️ No label encoder found — continuing without it.")

# # ----------------------------
# # ✅ Split Dataset
# # ----------------------------
# try:
#     X_train, X_test, y_train, y_test = train_test_split(
#         X, y, test_size=0.2, stratify=y, random_state=42
#     )
# except ValueError:
#     print("⚠️ Some classes too small for stratified split — using random split.")
#     X_train, X_test, y_train, y_test = train_test_split(
#         X, y, test_size=0.2, random_state=42
#     )

# # ----------------------------
# # ✅ Scaling
# # ----------------------------
# scaler = StandardScaler()
# X_train_scaled = scaler.fit_transform(X_train)
# X_test_scaled = scaler.transform(X_test)

# # ----------------------------
# # ✅ Load Trained Model
# # ----------------------------
# if not os.path.exists(model_path):
#     raise FileNotFoundError(f"❌ Model not found at {model_path}")

# model = joblib.load(model_path)
# print(f"✅ Model loaded successfully from {model_path}")

# # ----------------------------
# # ✅ Evaluation
# # ----------------------------
# print("\n🔹 Evaluating model...")
# y_pred = model.predict(X_test_scaled)

# # Convert both y_test and y_pred consistently
# if label_encoder:
#     try:
#         # Convert all to integers first
#         if y_test.dtype == "object":
#             y_test_encoded = label_encoder.transform(y_test)
#         else:
#             y_test_encoded = y_test

#         y_pred_encoded = y_pred
#         if isinstance(y_pred[0], str):
#             # If model outputs strings, encode them
#             y_pred_encoded = label_encoder.transform(y_pred)

#         # Decode to human-readable labels for report
#         y_test_labels = label_encoder.inverse_transform(y_test_encoded)
#         y_pred_labels = label_encoder.inverse_transform(y_pred_encoded)
#     except Exception as e:
#         print(f"⚠️ Encoding sync issue: {e}")
#         y_test_labels, y_pred_labels = y_test, y_pred
# else:
#     y_test_labels, y_pred_labels = y_test, y_pred

# # ----------------------------
# # ✅ Results
# # ----------------------------
# accuracy = accuracy_score(y_test_labels, y_pred_labels)
# print("\n✅ Model Evaluation Results:")
# print(f"Accuracy: {accuracy:.2f}\n")

# print("📊 Classification Report:")
# print(classification_report(y_test_labels, y_pred_labels, zero_division=0))

# print("📉 Confusion Matrix:")
# print(confusion_matrix(y_test_labels, y_pred_labels))








import os
import pandas as pd
import joblib
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

# ================================
# Paths (based on your folder structure)
# ================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "../respiratory_features.csv")
LABEL_ENCODER_PATH = os.path.join(BASE_DIR, "../models/label_encoder.pkl")
RF_MODEL_PATH = os.path.join(BASE_DIR, "rf_model.pkl")          # Optional (if saved separately)
XGB_MODEL_PATH = os.path.join(BASE_DIR, "xgb_model.pkl")        # Optional (if saved separately)
ENSEMBLE_MODEL_PATH = os.path.join(BASE_DIR, "ensemble_model.pkl")
SCALER_PATH = os.path.join(BASE_DIR, "scaler.pkl")              # Optional if you saved a scaler

# ================================
# Load Dataset
# ================================
print("🔹 Loading dataset...")
data = pd.read_csv(DATA_PATH)
print(f"✅ Data loaded successfully! Shape: {data.shape}")

# Drop non-numeric column if present
if 'filename' in data.columns:
    data = data.drop(columns=['filename'])
    print("🧾 Dropped non-numeric column: 'filename'")

# Split features and labels
X = data.drop(columns=['label'])
y = data['label']

# ================================
# Load Label Encoder and Scaler
# ================================
print("🔹 Loading label encoder and scaler...")
le = joblib.load(LABEL_ENCODER_PATH)
print("✅ Label encoder and scaler loaded successfully.")

# Encode labels (ensure y is numeric)
if y.dtype == 'O':
    y = le.transform(y)

# ================================
# Train-Test Split
# ================================
try:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
except ValueError:
    print("⚠️ Some classes too small for stratified split — using random split.")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

# ================================
# Load Models
# ================================
print("🔹 Loading models...")
rf_model, xgb_model, ensemble_model = None, None, None

if os.path.exists(RF_MODEL_PATH):
    rf_model = joblib.load(RF_MODEL_PATH)
    print("✅ Random Forest model loaded successfully!")

if os.path.exists(XGB_MODEL_PATH):
    xgb_model = joblib.load(XGB_MODEL_PATH)
    print("✅ XGBoost model loaded successfully!")

if os.path.exists(ENSEMBLE_MODEL_PATH):
    ensemble_model = joblib.load(ENSEMBLE_MODEL_PATH)
    print("✅ Ensemble model loaded successfully!")

# ================================
# Evaluation Function
# ================================
def evaluate_model(model, name):
    print("\n" + "=" * 70)
    print(f"📊 Evaluating: {name}")
    print("=" * 70)

    y_pred = model.predict(X_test)
    
    acc = accuracy_score(y_test, y_pred)
    print(f"✅ Accuracy: {acc:.2f}\n")

    # Decode labels for readable output
    y_true_labels = le.inverse_transform(y_test)
    y_pred_labels = le.inverse_transform(y_pred)

    print("Classification Report:")
    print(classification_report(y_true_labels, y_pred_labels, zero_division=0))

    # Confusion Matrix
    cm = confusion_matrix(y_true_labels, y_pred_labels, labels=le.classes_)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=le.classes_)
    disp.plot(cmap='Blues', xticks_rotation=45)
    plt.title(f"{name} - Confusion Matrix")
    plt.tight_layout()
    plt.show()


# ================================
# Evaluate All Available Models
# ================================
if rf_model:
    evaluate_model(rf_model, "Random Forest")

if xgb_model:
    evaluate_model(xgb_model, "XGBoost")

if ensemble_model:
    evaluate_model(ensemble_model, "Ensemble Model")

print("\n🏁 Evaluation completed successfully!")
