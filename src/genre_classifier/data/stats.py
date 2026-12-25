from pathlib import Path

import torch

from genre_classifier.data.dataset import SpectrogramDataset, SplitName


def calculate_ds_stats(
    labels_path: Path, spectrograms_dir: Path
) -> tuple[torch.Tensor, torch.Tensor]:
    train_split = SpectrogramDataset(
        labels_path, spectrograms_dir, split=SplitName.TRAIN
    )
    num_samples = len(train_split)
    if num_samples == 0:
        raise ValueError("The dataset cannot be empty.")

    total = torch.zeros(1, 1, dtype=torch.float64)
    squares_total = torch.zeros(1, 1, dtype=torch.float64)
    num_values = 0

    for spec_f16, _ in train_split:
        spec = spec_f16.double()
        total += spec.sum()
        squares_total += (spec**2).sum()
        num_values += spec.numel()

    mean = total / num_values
    std = (squares_total / num_values - mean**2).sqrt()
    return mean.float(), std.float()
