import numpy as np

from genre_classifier.features import CORRUPTED_FILES_IDS, create_spectrogram
from genre_classifier.path_config import (
    AST_BASED_SPECTROGRAMS_DIR,
    AUDIO_DIR_PATH,
    CNN_BASED_SPECTROGRAMS_DIR,
)
from genre_classifier.spectrogram_config import (
    AST_EXTRACTION_CONFIG,
    CNN_EXTRACTION_CONFIG,
)


def main() -> None:
    CNN_BASED_SPECTROGRAMS_DIR.mkdir(parents=True, exist_ok=True)
    AST_BASED_SPECTROGRAMS_DIR.mkdir(parents=True, exist_ok=True)

    for mp3_file in AUDIO_DIR_PATH.rglob("*.mp3"):
        track_id = int(mp3_file.stem)
        if track_id in CORRUPTED_FILES_IDS:
            continue

        cnn_spectrogram = create_spectrogram(mp3_file, CNN_EXTRACTION_CONFIG)
        cnn_out_path = CNN_BASED_SPECTROGRAMS_DIR / f"{track_id}.npy"
        np.save(cnn_out_path, cnn_spectrogram.astype(np.float16))

        ast_spectrogram = create_spectrogram(mp3_file, AST_EXTRACTION_CONFIG)
        ast_out_path = AST_BASED_SPECTROGRAMS_DIR / f"{track_id}.npy"
        np.save(ast_out_path, ast_spectrogram.astype(np.float16))


if __name__ == "__main__":
    main()
