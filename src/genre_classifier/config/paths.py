from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = PROJECT_ROOT / "data"
SPECTROGRAMS_DIR = DATA_DIR / "spectrograms"
CNN_BASED_SPECTROGRAMS_DIR = SPECTROGRAMS_DIR / "cnn_based"
AST_BASED_SPECTROGRAMS_DIR = SPECTROGRAMS_DIR / "ast_based"

METADATA_PATH = DATA_DIR / "fma_metadata" / "tracks.csv"
AUDIO_DIR_PATH = DATA_DIR / "fma_small"
LABELS_PATH = DATA_DIR / "labels.csv"

AUDIOSET_MODEL_PATH = PROJECT_ROOT / "pretrained_models" / "audioset_10_10_0.4593.pth"
