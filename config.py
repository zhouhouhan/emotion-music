"""Central configuration for the Emotion Music Generator."""

import os

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_DIR = os.path.join(BASE_DIR, "saved_models")
OUTPUT_DIR = os.path.join(BASE_DIR, "output")
SOUNDFONT_DIR = os.path.join(BASE_DIR, "audio", "soundfonts")

# MIDI processing
FS = 50  # pianoroll sampling frequency (50 Hz = 20ms per step)
SEGMENT_LENGTH = 64  # frames per segment (~1.28s)
HOP_LENGTH = 16  # overlap between consecutive segments
N_PITCHES = 128  # full MIDI range

# MAESTRO dataset
MAESTRO_SUBSET_SIZE = 50  # files to download for MVP
MAESTRO_URL = "https://storage.googleapis.com/magentadata/datasets/maestro/v2.0.0/maestro-v2.0.0-midi.zip"

# Model hyperparameters
LSTM_HIDDEN = 512
N_LSTM_LAYERS = 3
EMOTION_DIM = 4
EMOTION_PROJ_DIM = 64
DROPOUT = 0.3 if N_LSTM_LAYERS > 1 else 0.0

# Training
BATCH_SIZE = 64
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-5
EPOCHS = 50
TRAIN_SPLIT = 0.85
EARLY_STOP_PATIENCE = 7
GRAD_CLIP_NORM = 1.0

# Generation
MAX_GEN_STEPS = 320  # ~6.4s at 50 Hz
DEFAULT_TEMPERATURE = 1.0
MIN_TEMPERATURE = 0.5
MAX_TEMPERATURE = 1.5

# Synthesis
SOUNDFONT_FILENAME = "GeneralUser.sf2"
DEFAULT_VELOCITY = 80
SAMPLE_RATE = 44100

# Emotion classifier
EMOTION_MODEL_NAME = "j-hartmann/emotion-english-distilroberta-base"

# Derived
SOUNDFONT_PATH = os.path.join(SOUNDFONT_DIR, SOUNDFONT_FILENAME)
SEED_PATTERNS_PATH = os.path.join(MODEL_DIR, "seed_patterns.npy")
MODEL_CHECKPOINT_PATH = os.path.join(MODEL_DIR, "emotion_lstm_best.pt")
MODEL_FINAL_PATH = os.path.join(MODEL_DIR, "emotion_lstm_final.pt")
PREPROCESSED_DATA_PATH = os.path.join(DATA_DIR, "preprocessed.npz")
