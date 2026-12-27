from dataclasses import dataclass, replace
from enum import StrEnum, auto
from pathlib import Path

from genre_classifier.config.paths import TRAINING_RUNS_DIR

AST_FRAGMENT_LEN = 1024


class ModelChoice(StrEnum):
    CNN_THREE_LAYER = auto()
    CNN_FIVE_LAYER = auto()
    AST_NO_PRETRAIN = auto()
    AST_IMG = auto()
    AST_AUDIO = auto()

    @property
    def is_cnn(self) -> bool:
        return self in (ModelChoice.CNN_THREE_LAYER, ModelChoice.CNN_FIVE_LAYER)


class SpectrogramType(StrEnum):
    CNN = auto()
    AST = auto()


class SchedulerChoice(StrEnum):
    CONSTANT = auto()
    STEP_DECAY = auto()


@dataclass(frozen=True)
class TrainConfig:
    model: ModelChoice
    spectrogram_type: SpectrogramType
    num_epochs: int
    lr: float
    weight_decay: float
    output_dir: Path

    seed: int = 0
    fragment_len: int | None = None

    batch_size: int = 32
    num_workers: int = 10

    warmup_ratio: float = 0.0
    scheduler: SchedulerChoice = SchedulerChoice.CONSTANT
    decay_start_epoch: int = 5
    decay_rate: float = 0.85
    early_stopping_patience: int = 10


def get_experiment_config(name: str, seed: int) -> TrainConfig:
    cfg = EXPERIMENTS[name]
    return replace(cfg, seed=seed, output_dir=cfg.output_dir / f"seed_{seed}")


EXPERIMENTS = {
    "e1_lr_1e-3": TrainConfig(
        model=ModelChoice.CNN_THREE_LAYER,
        spectrogram_type=SpectrogramType.CNN,
        num_epochs=50,
        lr=1e-3,
        weight_decay=1e-4,
        output_dir=TRAINING_RUNS_DIR / "e1_lr_1e-3",
    ),
    "e2_lr_3e-4": TrainConfig(
        model=ModelChoice.CNN_THREE_LAYER,
        spectrogram_type=SpectrogramType.CNN,
        num_epochs=50,
        lr=3e-4,
        weight_decay=1e-4,
        output_dir=TRAINING_RUNS_DIR / "e2_lr_3e-4",
    ),
    "e3_lr_1e-4": TrainConfig(
        model=ModelChoice.CNN_THREE_LAYER,
        spectrogram_type=SpectrogramType.CNN,
        num_epochs=50,
        lr=1e-4,
        weight_decay=1e-4,
        output_dir=TRAINING_RUNS_DIR / "e3_lr_1e-4",
    ),
    "e4_cnn_3_layer_ast_data": TrainConfig(
        model=ModelChoice.CNN_THREE_LAYER,
        spectrogram_type=SpectrogramType.AST,
        num_epochs=50,
        lr=1e-3,
        weight_decay=1e-4,
        output_dir=TRAINING_RUNS_DIR / "e4_cnn_3_layer_ast_data",
    ),
    "e5_cnn_5_layer_cnn_data": TrainConfig(
        model=ModelChoice.CNN_FIVE_LAYER,
        spectrogram_type=SpectrogramType.CNN,
        num_epochs=50,
        lr=1e-3,
        weight_decay=1e-4,
        output_dir=TRAINING_RUNS_DIR / "e5_cnn_5_layer_cnn_data",
    ),
    "e6_cnn_5_layer_ast_data": TrainConfig(
        model=ModelChoice.CNN_FIVE_LAYER,
        spectrogram_type=SpectrogramType.AST,
        num_epochs=50,
        lr=1e-3,
        weight_decay=1e-4,
        output_dir=TRAINING_RUNS_DIR / "e6_cnn_5_layer_ast_data",
    ),
    "e7_cnn_5_layer_ast_data_fragments": TrainConfig(
        model=ModelChoice.CNN_FIVE_LAYER,
        spectrogram_type=SpectrogramType.AST,
        num_epochs=50,
        lr=1e-3,
        weight_decay=1e-4,
        output_dir=TRAINING_RUNS_DIR / "e7_cnn_5_layer_ast_data_fragments",
        fragment_len=1024,
    ),
    "e8_ast_no_pretrain": TrainConfig(
        model=ModelChoice.AST_NO_PRETRAIN,
        spectrogram_type=SpectrogramType.AST,
        num_epochs=50,
        lr=1e-4,
        weight_decay=5e-7,
        output_dir=TRAINING_RUNS_DIR / "e8_ast_no_pretrain",
        fragment_len=AST_FRAGMENT_LEN,
        warmup_ratio=0.1,
    ),
    "e9_ast_img": TrainConfig(
        model=ModelChoice.AST_IMG,
        spectrogram_type=SpectrogramType.AST,
        num_epochs=50,
        lr=5e-5,
        weight_decay=5e-7,
        output_dir=TRAINING_RUNS_DIR / "e9_ast_img",
        fragment_len=AST_FRAGMENT_LEN,
        scheduler=SchedulerChoice.STEP_DECAY,
    ),
    "e10_ast_audio": TrainConfig(
        model=ModelChoice.AST_AUDIO,
        spectrogram_type=SpectrogramType.AST,
        num_epochs=50,
        lr=1e-5,
        weight_decay=5e-7,
        output_dir=TRAINING_RUNS_DIR / "e10_ast_audio",
        fragment_len=AST_FRAGMENT_LEN,
        scheduler=SchedulerChoice.STEP_DECAY,
    ),
}
