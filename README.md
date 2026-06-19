# Sign Language Translator

This project recognizes ASL hand signs from a webcam using MediaPipe hand landmarks and a TensorFlow classifier, now wrapped in a neat desktop UI designed for demos and project evaluation.

## What was fixed
- Training and live prediction now use the same landmark normalization.
- Class labels are loaded consistently, including `del`, `space`, and `nothing`.
- The live app stabilizes predictions across multiple frames before adding text.
- Model metadata is saved so inference uses the exact label order used during training.
- The translator now opens in a polished desktop app with a live camera panel, transcript card, and prediction insights.
- The launch flow now includes a branded splash screen and transcript export for a more complete final-year-project feel.

## Setup
1. Install dependencies:
   `pip install -r requirements.txt`
2. If needed, download the dataset:
   `python3 download_dataset.py`
3. Convert images into hand-landmark samples:
   `python3 preprocess.py`
4. Train the classifier:
   `python3 train_model.py`
5. Start live translation:
   `python3 main.py`

## Controls
- `Pause Camera`: freeze the live feed during presentation or explanation
- `Clear Text`: reset the translated output
- `Export Transcript`: save the translated output as a `.txt` file
- `Quit`: close the application cleanly

## Notes
- The live translator is much more reliable after retraining the model with the updated `train_model.py`.
- `space`, `del`, and `nothing` are treated as control gestures when building translated text.
- If the interface looks blurry on a very high-resolution display, try running the app at standard display scaling.
