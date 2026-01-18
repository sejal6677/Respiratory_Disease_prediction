# ============================================================
# File: 4_train_cnn_lstm.py
# Description: Train a hybrid CNN + LSTM model for respiratory
#              disease detection using extracted MFCC features.
# ============================================================

import os
import numpy as np
import pandas as pd
import joblib
import warnings
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Conv1D, MaxPooling1D, LSTM, Dense, Dropout, Flatten
)
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.optimizers import Adam

warnings.filterwarnings("ignore")

# ------------------------------------------------------------
# 1️⃣ Load the preprocessed dataset
# ------------------------------------------------------------
print("🔹 Loading dataset...")

dataset_path = "../respiratory_features.csv"   # adjust if your CSV path differs
df = pd.read_csv(dataset_path)

print(f"✅ Data loaded successfully! Shape: {df.shape}")

# Drop filename column if present
if 'filename' in df.columns:
    df.drop('filename', axis=1, inplace=True)
    print("🧾 Dropped non-numeric column: 'filename'")

# ------------------------------------------------------------
# 2️⃣ Encode target labels and scale numerical features
# ------------------------------------------------------------
print("🔹 Encoding labels and scaling features...")

X = df.drop('label', axis=1)
y = df['label']

# Encode labels
le = LabelEncoder()
y_encoded = le.fit_transform(y)

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Save encoder and scaler for app usage
joblib.dump(le, "../models/label_encoder.pkl")
joblib.dump(scaler, "../models/scaler.pkl")
print("✅ Label encoder and scaler saved!")

# ------------------------------------------------------------
# 3️⃣ Train-test split (handle imbalance errors)
# ------------------------------------------------------------
try:
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y_encoded, test_size=0.2, stratify=y_encoded, random_state=42
    )
except ValueError:
    print("⚠️ Some classes too small for stratified split — using random split.")
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y_encoded, test_size=0.2, random_state=42
    )

# ------------------------------------------------------------
# 4️⃣ Reshape input for CNN + LSTM
# ------------------------------------------------------------
X_train = X_train.reshape((X_train.shape[0], X_train.shape[1], 1))
X_test = X_test.reshape((X_test.shape[0], X_test.shape[1], 1))

print(f"✅ Data reshaped for CNN-LSTM: {X_train.shape}")

# ------------------------------------------------------------
# 5️⃣ Build CNN + LSTM Model
# ------------------------------------------------------------
print("🔹 Building CNN + LSTM model...")

model = Sequential([
    Conv1D(64, kernel_size=3, activation='relu', input_shape=(X_train.shape[1], 1)),
    MaxPooling1D(pool_size=2),
    Dropout(0.3),

    Conv1D(128, kernel_size=3, activation='relu'),
    MaxPooling1D(pool_size=2),
    Dropout(0.3),

    LSTM(64, return_sequences=False),
    Dropout(0.3),

    Dense(64, activation='relu'),
    Dropout(0.2),

    Dense(len(np.unique(y_encoded)), activation='softmax')
])

model.compile(
    optimizer=Adam(learning_rate=0.001),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

# ------------------------------------------------------------
# 6️⃣ Train the Model
# ------------------------------------------------------------
print("🔹 Training model...")

early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)

history = model.fit(
    X_train, y_train,
    epochs=50,
    batch_size=32,
    validation_data=(X_test, y_test),
    callbacks=[early_stop],
    verbose=1
)

# ------------------------------------------------------------
# 7️⃣ Save Model
# ------------------------------------------------------------
os.makedirs("../models", exist_ok=True)
model.save("../models/cnn_lstm_model.h5")   # preferred format
print("✅ CNN + LSTM model saved successfully as cnn_lstm_model.keras")

# ------------------------------------------------------------
# 8️⃣ Evaluate Model
# ------------------------------------------------------------
print("🔹 Evaluating model...")
loss, accuracy = model.evaluate(X_test, y_test)
print(f"🏁 Test Accuracy: {accuracy * 100:.2f}% | Test Loss: {loss:.4f}")

print("🎉 Training and evaluation completed successfully!")
