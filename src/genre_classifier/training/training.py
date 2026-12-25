from pathlib import Path

import torch
from torch.utils.data import DataLoader

from genre_classifier.config.paths import (
    AST_BASED_SPECTROGRAMS_DIR,
    CNN_BASED_SPECTROGRAMS_DIR,
    CONFIG_JSON_FILE_NAME,
    GPU_REPORT_FILE_NAME,
    LABELS_PATH,
    LOSS_JSON_FILE_NAME,
    LOSS_PLOT_FILE_NAME,
    STATS_FILE_NAME,
)
from genre_classifier.config.training import (
    SpectrogramType,
    TrainConfig,
)
from genre_classifier.data.dataset import (
    Compose,
    ExtractFragment,
    SpectrogramDataset,
    SplitName,
    Standardize,
)
from genre_classifier.data.stats import calculate_ds_stats
from genre_classifier.models.factory import get_model
from genre_classifier.training.loop import fit_model
from genre_classifier.training.reporting import (
    save_gpu_report,
    save_loss_history,
    save_loss_history_plot,
    save_train_cfg,
)


def get_train_dl(
    cfg: TrainConfig, mean: torch.Tensor, std: torch.Tensor, data_dir: Path
) -> DataLoader:
    standardize = Standardize(mean, std)
    data_transform = (
        standardize
        if cfg.fragment_len is None
        else Compose([standardize, ExtractFragment(cfg.fragment_len)])
    )

    train_ds = SpectrogramDataset(
        LABELS_PATH, data_dir, SplitName.TRAIN, transform=data_transform
    )
    return DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
        shuffle=True,
        drop_last=True,
        pin_memory=True,
    )


def train(cfg: TrainConfig) -> None:
    torch.manual_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg.output_dir.mkdir(parents=True, exist_ok=True)

    data_dir = (
        CNN_BASED_SPECTROGRAMS_DIR
        if cfg.spectrogram_type == SpectrogramType.CNN
        else AST_BASED_SPECTROGRAMS_DIR
    )
    mean, std = calculate_ds_stats(LABELS_PATH, data_dir)
    torch.save({"mean": mean, "std": std}, cfg.output_dir / STATS_FILE_NAME)

    train_dl = get_train_dl(cfg, mean, std, data_dir)
    model = get_model(cfg.model, cfg.fragment_len).to(device)
    training_history = fit_model(model, train_dl, cfg, mean, std)

    save_loss_history(
        training_history.train_loss,
        training_history.val_loss,
        training_history.best_epoch,
        cfg.output_dir / LOSS_JSON_FILE_NAME,
    )
    save_loss_history_plot(
        training_history.train_loss,
        training_history.val_loss,
        training_history.best_epoch,
        cfg.output_dir / LOSS_PLOT_FILE_NAME,
    )
    save_train_cfg(cfg, cfg.output_dir / CONFIG_JSON_FILE_NAME)

    if torch.cuda.is_available():
        save_gpu_report(
            training_history.train_time_s,
            training_history.val_time_s,
            len(training_history.train_loss),
            cfg.output_dir / GPU_REPORT_FILE_NAME,
        )
