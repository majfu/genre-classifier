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

TRAINING_RUNS_DIR = PROJECT_ROOT / "runs"
STATS_FILE_NAME = "stats.pt"
MODEL_FILE_NAME = "best_model.pt"
VAL_METRICS_FILE_NAME = "validation_metrics.json"
GPU_REPORT_FILE_NAME = "gpu_report.json"
LOSS_JSON_FILE_NAME = "loss_history.json"
LOSS_PLOT_FILE_NAME = "loss_history.jpg"
CONFIG_JSON_FILE_NAME = "config.json"

TEST_METRICS_FILE_NAME = "test_metrics.json"
MEAN_METRICS_FILE_NAME = "mean_metrics.json"
STD_METRICS_FILE_NAME = "std_metrics.json"
CONFUSION_MATRIX_FILE_NAME = "confusion_matrix.jpg"
