import os
import librosa
import numpy as np
import pandas as pd
from tqdm import tqdm

# ============================================================
# Step 1: Load patient diagnosis mapping
# ============================================================

# Path to diagnosis CSV (adjust if needed)
labels_path = "../dataset/patient_diagnosis.csv"

# Force proper column names
labels_df = pd.read_csv(labels_path, header=None)
labels_df.columns = ["Patient Number", "Diagnosis"]

print("✅ Loaded diagnosis data:")
print(labels_df.head())

# ============================================================
# Step 2: Define function to get label for each audio file
# ============================================================

def get_label_from_id(file_name):
    """
    Extracts patient ID from filename (e.g., 101_1b1_Al_sc_Meditron.wav)
    and returns the corresponding diagnosis label.
    """
    pid = int(file_name.split('_')[0])
    diagnosis = labels_df.loc[labels_df["Patient Number"] == pid, "Diagnosis"]
    if not diagnosis.empty:
        return diagnosis.values[0]
    else:
        return None

# ============================================================
# Step 3: Feature extraction from all .wav files
# ============================================================

audio_folder = "../dataset/audio_and_txt_files"  # Folder containing audio files
audio_files = [f for f in os.listdir(audio_folder) if f.endswith(".wav")]
print(f"🔍 Found {len(audio_files)} audio files.")

features = []

for file in tqdm(audio_files, desc="Extracting features"):
    try:
        file_path = os.path.join(audio_folder, file)

        # Load audio
        y, sr = librosa.load(file_path, sr=None)

        # Extract MFCC features (20 coefficients)
        mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)
        mfccs_mean = np.mean(mfccs, axis=1)

        # Get label
        label = get_label_from_id(file)

        if label is not None:
            features.append([file] + mfccs_mean.tolist() + [label])
    except Exception as e:
        print(f"⚠️ Skipping {file}: {e}")

# ============================================================
# Step 4: Save features to CSV
# ============================================================

if len(features) == 0:
    print("❌ No features extracted. Please check dataset paths and filenames.")
else:
    columns = ["filename"] + [f"mfcc_{i}" for i in range(1, 21)] + ["label"]
    df = pd.DataFrame(features, columns=columns)
    df.to_csv("../respiratory_features.csv", index=False)
    print(f"🎉 respiratory_features.csv created successfully with {len(df)} entries!")
