import pandas as pd

from genre_classifier.config.dataset import CORRUPTED_FILES_IDS, SUBSET
from genre_classifier.config.paths import LABELS_PATH, METADATA_PATH


def extract_subset_metadata() -> pd.DataFrame:
    tracks = pd.read_csv(METADATA_PATH, header=[0, 1], low_memory=False, index_col=0)
    small_fma = tracks[tracks[("set", "subset")] == SUBSET]

    subset_metadata = pd.DataFrame(
        {
            "genre": small_fma[("track", "genre_top")],
            "split": small_fma[("set", "split")],
        }
    )

    return subset_metadata.drop(index=CORRUPTED_FILES_IDS)


def create_labels_file() -> None:
    subset = extract_subset_metadata()
    subset.index.name = "track_id"
    subset.to_csv(LABELS_PATH)
