# Emotion Music Generator

Generate music that matches your mood — just describe how you feel.

## How it works

```
Your text → Emotion classifier → Emotion vector → LSTM → MIDI music
```

1. **Text Analysis**: DistilRoBERTa detects 7 emotions (joy, sadness, anger, etc.)
2. **Emotion Mapping**: Emotions map to Valence-Arousal quadrants (Happy, Relaxed, Sad, Tense)
3. **Music Generation**: An LSTM neural network generates a MIDI piano melody conditioned on the detected emotion
4. **Playback**: Listen in your browser or download as MIDI/WAV

## Quick start

```bash
pip install -r requirements.txt

# Run the app (uses fallback template generator until you train a model)
streamlit run app.py
```

## Training a model

```bash
# Download MAESTRO MIDI and preprocess into labeled segments
python -c "from data.preprocess import preprocess; preprocess(force_reprocess=True)"

# Train the LSTM
python -m model.train
```

## Project structure

```
emotion-music/
├── app.py                      # Streamlit web app (English UI)
├── config.py                   # Central configuration
├── requirements.txt
├── data/
│   ├── download_maestro.py     # Download MAESTRO MIDI dataset
│   ├── midi_to_pianoroll.py    # MIDI → pianoroll conversion
│   ├── slice_segments.py       # Slice into fixed-length segments
│   ├── heuristic_labeler.py    # Auto-label emotion via heuristics
│   └── preprocess.py           # Full preprocessing pipeline
├── emotion/
│   ├── text_classifier.py      # HuggingFace emotion classifier
│   └── emotion_mapping.py      # Map emotions to VA quadrants
├── model/
│   ├── lstm_model.py           # PyTorch LSTM model definition
│   ├── dataset.py              # PyTorch Dataset/DataLoader
│   ├── train.py                # Training loop
│   └── generate.py             # Text-to-music generation pipeline
├── audio/
│   └── midi_to_wav.py          # MIDI → WAV synthesis
├── saved_models/               # Trained checkpoints
└── output/                     # Generated files
```

## Technical details

- **Model**: 3-layer LSTM with 512 hidden units, emotion conditioning via learned projection
- **Emotion**: DistilRoBERTa → 7 emotions → 4 Valence-Arousal quadrants
- **Data**: MAESTRO v2.0 MIDI subset, auto-labeled with tempo/mode heuristics
- **Fallback**: Template-based generator works without any trained model
