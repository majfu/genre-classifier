from collections.abc import Callable
from enum import StrEnum
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


class SplitName(StrEnum):
    TRAIN = "training"
    VAL = "validation"
    TEST = "test"


class SpectrogramDataset(Dataset):
    def __init__(
        self,
        labels_path: Path,
        spectrograms_dir: Path,
        split: SplitName | None = None,
        transform: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> None:
        self.spectrograms_dir = spectrograms_dir
        self.transform = transform

        df = pd.read_csv(labels_path)
        self.classes = sorted(df["genre"].unique())
        self.class_to_idx = {genre: idx for idx, genre in enumerate(self.classes)}

        if split is not None:
            df = df[df["split"] == split]

        self.track_ids = df["track_id"].to_numpy()
        self.labels = torch.as_tensor(
            df["genre"].map(self.class_to_idx).to_numpy(dtype="int64")
        )

    def __len__(self) -> int:
        return len(self.track_ids)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        item_path = self.spectrograms_dir / f"{self.track_ids[index]}.npy"
        item = torch.from_numpy(np.load(item_path))
        if self.transform is not None:
            item = self.transform(item)

        return item, self.labels[index]


class Standardize:
    def __init__(
        self, mean: torch.Tensor, std: torch.Tensor, epsilon: float = 1.19e-07
    ) -> None:
        self.mean = mean
        self.std = std + epsilon

    def __call__(self, sample: torch.Tensor) -> torch.Tensor:
        return (sample - self.mean) / (2 * self.std)


class ExtractFragment:
    def __init__(self, length: int) -> None:
        self.length = length

    def __call__(self, sample: torch.Tensor) -> torch.Tensor:
        num_frames = sample.shape[-1]
        if num_frames < self.length:
            raise ValueError("Fragment length must be less than the number of frames.")

        start = int(torch.randint(0, num_frames - self.length + 1, (1,)).item())
        return sample[..., start : start + self.length]


class Compose:
    def __init__(self, transforms: list[Callable]) -> None:
        self.transforms = transforms

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        for t in self.transforms:
            x = t(x)
        return x
