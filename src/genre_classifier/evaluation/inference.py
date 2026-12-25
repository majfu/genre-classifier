import torch
from torch import nn
from torch.utils.data import DataLoader

from genre_classifier.config.dataset import NUM_CLASSES
from genre_classifier.config.paths import (
    AST_BASED_SPECTROGRAMS_DIR,
    CNN_BASED_SPECTROGRAMS_DIR,
    LABELS_PATH,
)
from genre_classifier.config.training import SpectrogramType, TrainConfig
from genre_classifier.data.dataset import SpectrogramDataset, SplitName, Standardize
from genre_classifier.evaluation.metrics import PerClassMetrics, SplitMetrics


def split_into_fragments(
    x_batch: torch.Tensor, len_fragment: int
) -> list[torch.Tensor]:
    fragments = list(x_batch.split(len_fragment, dim=-1))

    last_len = fragments[-1].shape[-1]
    if last_len < len_fragment:
        fragments[-1] = x_batch[..., -len_fragment:]

    return fragments


def get_logits(
    model: nn.Module, x_batch: torch.Tensor, fragment_len: int | None
) -> torch.Tensor:
    if fragment_len is None:
        return model(x_batch)

    fragments = split_into_fragments(x_batch, fragment_len)
    logits = [model(frag) for frag in fragments]
    return torch.stack(logits).mean(dim=0)


def compute_metrics(
    confusion: torch.Tensor, total_loss: float, classes: list[str], num_samples: int
) -> tuple[SplitMetrics, PerClassMetrics]:
    tp = confusion.diag()
    fp = confusion.sum(dim=0) - tp
    fn = confusion.sum(dim=1) - tp

    precision = tp / (tp + fp).clamp(min=1)
    recall = tp / (tp + fn).clamp(min=1)
    f1 = 2 * precision * recall / (precision + recall).clamp(min=1e-12)

    split_metrics = SplitMetrics(
        loss=total_loss / num_samples,
        accuracy=(tp.sum() / num_samples).item(),
        precision=precision.mean().item(),
        recall=recall.mean().item(),
        f1=f1.mean().item(),
    )
    per_class_metrics = PerClassMetrics(
        class_names=[str(name) for name in classes],
        precision=precision,
        recall=recall,
        f1=f1,
        confusion_matrix=confusion,
    )
    return split_metrics, per_class_metrics


@torch.inference_mode()
def evaluate_split(
    model: nn.Module,
    cfg: TrainConfig,
    mean: torch.Tensor,
    std: torch.Tensor,
    split: SplitName = SplitName.VAL,
) -> tuple[SplitMetrics, PerClassMetrics]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data_dir = (
        CNN_BASED_SPECTROGRAMS_DIR
        if cfg.spectrogram_type == SpectrogramType.CNN
        else AST_BASED_SPECTROGRAMS_DIR
    )
    standardize = Standardize(mean, std)
    ds = SpectrogramDataset(LABELS_PATH, data_dir, split, transform=standardize)
    dl = DataLoader(ds, batch_size=cfg.batch_size, num_workers=cfg.num_workers)
    criterion = nn.CrossEntropyLoss(reduction="sum")

    model.eval()

    loss = 0.0
    confusion = torch.zeros(NUM_CLASSES, NUM_CLASSES, dtype=torch.int32)

    for x_batch, y_batch in dl:
        x = x_batch.to(device, non_blocking=True)
        y = y_batch.to(device, non_blocking=True)

        logits = get_logits(model, x, cfg.fragment_len)
        loss += criterion(logits, y).item()

        predictions = logits.argmax(dim=1).cpu()
        flat_idxs = y_batch * NUM_CLASSES + predictions
        confusion += torch.bincount(flat_idxs, minlength=NUM_CLASSES**2).view(
            NUM_CLASSES, NUM_CLASSES
        )

    return compute_metrics(confusion, loss, ds.classes, len(ds))
