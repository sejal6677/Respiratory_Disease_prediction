# TODO: Enhance Respiratory Disease Detection UI and Add Microphone Access

## Step 1: Update requirements.txt
- Add `streamlit-webrtc` to requirements.txt for audio recording functionality.

## Step 2: Modify src/app.py - Remove Theme Selector
- Remove the theme selector from the sidebar.

## Step 3: Modify src/app.py - Enhance UI Structure
- Add a professional header with logo/image.
- Organize main content into tabs: "Upload File" and "Record Audio".
- Improve overall styling: responsive design, medical/healthcare theme colors and fonts, icons.

## Step 4: Modify src/app.py - Integrate Microphone Recording
- Add webrtc_streamer for browser-based audio recording.
- Allow users to record cough sounds directly.
- Process recorded audio: extract features, predict disease, display results similarly to file upload.

## Step 5: Followup - Install Dependencies
- Run `pip install -r requirements.txt` to install updated dependencies.

## Step 6: Followup - Test the App
- Run `streamlit run src/app.py`.
- Test file upload functionality.
- Test microphone recording in browser (ensure mic permissions).
- Verify predictions for both methods.
