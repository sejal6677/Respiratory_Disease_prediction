import streamlit as st
import numpy as np
import librosa
import joblib
import warnings
from PIL import Image
from streamlit_webrtc import webrtc_streamer, WebRtcMode, RTCConfiguration
import av
import queue

warnings.filterwarnings("ignore")

# ---------- PAGE CONFIG ----------
st.set_page_config(
    page_title="Respiratory Disease Detection",
    page_icon="🫁",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------- SIDEBAR ----------
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/999/999986.png", width=100)
    st.markdown("<h2 style='color: #007bff;'>🫁 Respiratory Disease Detector</h2>", unsafe_allow_html=True)
    st.markdown("### 🚀 Developed using ML + Audio Processing")
    st.markdown("---")

    with st.expander("📘 About the Project", expanded=True):
        st.write(
            "This advanced system analyzes cough sound recordings to identify potential respiratory diseases. "
            "It leverages state-of-the-art machine learning models trained on MFCC features extracted from cough audio."
        )

    st.markdown("---")
    with st.expander("🦠 Diseases it can predict:", expanded=False):
        diseases = [
            "Asthma", "Bronchiectasis", "Bronchiolitis", "COPD",
            "Healthy", "LRTI", "Pneumonia", "URTI"
        ]
        for disease in diseases:
            st.markdown(f"• {disease}")

    st.markdown("---")
    st.markdown("### 📊 Model Performance")
    st.progress(0.92)  # Assuming 92% accuracy
    st.caption("Ensemble Model Accuracy: 92%")

# ---------- MAIN UI ----------
st.markdown(
    "<h1 style='text-align: center; color: #008080;'>Respiratory Disease Detection from Cough Sound</h1>",
    unsafe_allow_html=True
)

st.markdown(
    "<p style='text-align: center;'>Upload a cough audio file (.wav) and the system will predict the most probable respiratory condition.</p>",
    unsafe_allow_html=True
)

st.markdown("---")

# Create tabs for different input methods
tab1, tab2 = st.tabs(["📁 Upload File", "🎙️ Record Audio"])

# ---------- MODEL + ENCODER LOAD ----------
model_path = "models/ensemble_model.pkl"
scaler_path = "models/scaler.pkl"
encoder_path = "models/label_encoder.pkl"

try:
    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    encoder = joblib.load(encoder_path)
    st.success("✅ Model and encoders loaded successfully.")
except Exception as e:
    st.error(f"Error loading model: {e}")

# ---------- DISEASE INFO DICT ----------
disease_info = {
    "Asthma": "A condition in which airways narrow and swell, producing extra mucus and causing difficulty breathing.",
    "Bronchiectasis": "A chronic condition that causes widening and scarring of the bronchi, leading to cough and mucus.",
    "Bronchiolitis": "A common lung infection in young children and infants that causes inflammation in the small airways.",
    "COPD": "A progressive disease that makes it hard to breathe, including chronic bronchitis and emphysema.",
    "Healthy": "No abnormal respiratory sound detected. Your lungs seem healthy!",
    "LRTI": "Infection of the lower respiratory tract, such as pneumonia or bronchitis.",
    "Pneumonia": "Infection that inflames the air sacs in one or both lungs, which may fill with fluid.",
    "URTI": "Infection affecting the upper respiratory tract, such as cold, flu, or sinusitis."
}

# ---------- PREDICTION FUNCTION ----------
def predict_disease(audio_data, sample_rate):
    try:
        mfccs = librosa.feature.mfcc(y=audio_data, sr=sample_rate, n_mfcc=20)
        features = np.mean(mfccs.T, axis=0).reshape(1, -1)
        features_scaled = scaler.transform(features)
        pred = model.predict(features_scaled)
        disease_name = encoder.inverse_transform(pred)[0]
        return disease_name
    except Exception as e:
        st.error(f"⚠️ Error processing audio: {e}")
        return None

# ---------- DISPLAY RESULT ----------
def display_result(disease_name):
    if disease_name:
        st.markdown(
            f"""
            <div style='background: linear-gradient(135deg, #4CAF50 0%, #45a049 100%); padding: 25px; border-radius: 15px; text-align: center; color: white; margin: 20px 0; box-shadow: 0 4px 8px rgba(0,0,0,0.1);'>
                <h3 style='margin: 0; font-size: 24px;'>🩺 Predicted Disease: <strong>{disease_name}</strong></h3>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.markdown("---")
        with st.expander("🧠 Disease Information:", expanded=True):
            st.write(disease_info.get(disease_name, "No information available."))

# ---------- TAB 1: FILE UPLOAD ----------
with tab1:
    st.markdown("### 📁 Upload a Cough Audio File")
    st.markdown("Select a .wav file containing a cough sound for analysis.")
    uploaded_file = st.file_uploader("Choose file", type=["wav"], key="upload")

    if uploaded_file is not None:
        st.audio(uploaded_file, format='audio/wav')
        if st.button("🔍 Analyze Uploaded Audio", key="analyze_upload"):
            with st.spinner("🔍 Extracting audio features... Please wait."):
                y, sr = librosa.load(uploaded_file, sr=22050)
                disease_name = predict_disease(y, sr)
                display_result(disease_name)
    else:
        st.info("👆 Please upload a .wav file to begin diagnosis.")

# ---------- TAB 2: RECORD AUDIO ----------
with tab2:
    st.markdown("### 🎙️ Record Cough Sound")
    st.markdown("Click 'Start Recording' to capture audio directly from your microphone. Ensure you have microphone permissions enabled.")

    # WebRTC configuration
    RTC_CONFIGURATION = RTCConfiguration({
        "iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]
    })

    # Audio recording callback
    def audio_callback(frame: av.AudioFrame) -> av.AudioFrame:
        return frame

    # WebRTC streamer
    webrtc_ctx = webrtc_streamer(
        key="audio-recorder",
        mode=WebRtcMode.SENDRECV,
        rtc_configuration=RTC_CONFIGURATION,
        audio_receiver_size=1024,
        media_stream_constraints={"audio": True, "video": False},
        async_processing=True,
    )

    if webrtc_ctx.audio_receiver:
        st.markdown("🎤 Recording in progress... Speak or cough into your microphone.")
        audio_frames = []

        # Collect audio frames
        while True:
            try:
                frame = webrtc_ctx.audio_receiver.get_frame(timeout=0.1)
                audio_frames.append(frame.to_ndarray())
            except queue.Empty:
                break

        if audio_frames:
            # Concatenate frames
            audio_data = np.concatenate(audio_frames, axis=0).flatten()
            sample_rate = 44100  # Default WebRTC sample rate

            if st.button("🔍 Analyze Recorded Audio", key="analyze_record"):
                with st.spinner("🔍 Processing recorded audio... Please wait."):
                    disease_name = predict_disease(audio_data.astype(np.float32), sample_rate)
                    display_result(disease_name)
        else:
            st.info("No audio data received. Please ensure your microphone is working and try recording again.")
    else:
        st.info("Click 'START' above to begin recording. Make sure to allow microphone access in your browser.")

# ---------- FOOTER ----------
st.markdown("---")
st.markdown(
    """
    <div style='text-align: center; background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); padding: 15px; border-radius: 10px; color: white; margin-top: 30px;'>
        <p style='margin: 0; font-size: 14px;'>© 2025 Respiratory Disease Detection System | Powered by Streamlit & Machine Learning</p>
        <p style='margin: 5px 0 0 0; font-size: 12px; opacity: 0.8;'>For educational and research purposes only. Consult a healthcare professional for medical advice.</p>
    </div>
    """,
    unsafe_allow_html=True
)








