"""Central configuration for Edge Acoustic Sensing pipeline."""

from pathlib import Path

# Paths
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = ROOT_DIR / "models"
RESULTS_DIR = ROOT_DIR / "results"
FIRMWARE_DIR = ROOT_DIR / "firmware" / "esp32_acoustic_sensing"

# Audio & Spectrogram Parameters (aligned with ESP32 INMP441 I2S)
SAMPLE_RATE = 16000
WINDOW_SEC = 1.0
WINDOW_SAMPLES = int(SAMPLE_RATE * WINDOW_SEC)
TRAIN_HOP_SEC = 0.5  # 50% overlap for training windows
EVAL_HOP_SEC = 1.0   # Non-overlapping for val/test

HIGHPASS_CUTOFF_HZ = 100.0
N_MELS = 40
N_FFT = 512
HOP_LENGTH = 512
FMIN = 100.0
FMAX = 8000.0
DB_MIN = -80.0
DB_MAX = 0.0

# Expected spectrogram tensor shape: (n_mels, n_frames, 1) -> (40, 32, 1)
N_FRAMES = 1 + (WINDOW_SAMPLES - N_FFT) // HOP_LENGTH  # (16000 - 512)//512 + 1 = 31 -> pad/trim to 32
TARGET_FRAMES = 32
SPEC_SHAPE = (N_MELS, TARGET_FRAMES, 1)

# Default target classes (InsectSound1000 agricultural/stored-product subset + Background)
DEFAULT_CLASSES = [
    "background",
    "tribolium_castaneum",     # Red Flour Beetle (stored-grain pest)
    "acanthoscelides_obtectus", # Bean Weevil (stored-product pest)
    "aphid",                    # Aphid (crop pest)
]

# Training Hyperparameters
RANDOM_SEED = 42
TEST_SIZE = 0.15
VAL_SIZE = 0.15
BATCH_SIZE = 32
EPOCHS = 40
LEARNING_RATE = 1e-3
ALERT_CONFIDENCE_THRESHOLD = 0.75
