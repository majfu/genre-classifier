from pathlib import Path

import librosa
import numpy as np
import pandas as pd
from numpy import ndarray

from genre_classifier.path_config import LABELS_PATH, METADATA_PATH
from genre_classifier.spectrogram_config import (
    FeatureExtractionConfig,
    LogTransformType,
)

CORRUPTED_FILES_IDS = [133297, 98565, 98567, 98569, 99134, 108925]
SUBSET = "small"
PREEMPHASIS_COEFFICIENT = 0.97
LOWEST_FREQUENCY_HZ = 20
LN_TRANSFORM_EPSILON = 1.1920928955078125e-07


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


def get_waveform(audio_path: Path, sr_hz: int, audio_len_samples: int) -> ndarray:
    audio_signal, _ = librosa.load(audio_path, sr=sr_hz)
    return librosa.util.fix_length(audio_signal, size=audio_len_samples)


def apply_preemphasis(frames: ndarray) -> ndarray:
    previous_sample_filter = np.concatenate([frames[:, :1], frames[:, :-1]], axis=1)
    return frames - PREEMPHASIS_COEFFICIENT * previous_sample_filter


def frame_audio(
    waveform: ndarray, frame_len_samples: int, hop_len_samples: int
) -> ndarray:
    return librosa.util.frame(
        waveform, frame_length=frame_len_samples, hop_length=hop_len_samples, axis=0
    )


def apply_window(frames: ndarray, frame_len_samples: int) -> ndarray:
    window = librosa.filters.get_window("hann", frame_len_samples)
    return frames * window


def pad_before_stft(windowed: ndarray, frame_len_samples: int, n_fft: int):
    if n_fft < frame_len_samples:
        raise ValueError("FFT size cannot be smaller than the frame length.")
    return librosa.util.fix_length(windowed, size=n_fft, axis=1)


def apply_log_transformation(
    mel_spectrogram: ndarray, log_transform_type: str
) -> ndarray:
    match log_transform_type:
        case LogTransformType.DB_TRANSFORM:
            return librosa.power_to_db(mel_spectrogram)
        case LogTransformType.LN_TRANSFORM:
            return np.log(np.maximum(mel_spectrogram, LN_TRANSFORM_EPSILON))
    raise ValueError("Unknown log transformation type.")


def create_spectrogram(audio_path: Path, config: FeatureExtractionConfig) -> ndarray:
    audio = config.audio_config
    framing = config.framing_config
    spectrogram = config.spectrogram_config

    target_len_samples = audio.sr_hz * audio.audio_len_s
    waveform = get_waveform(audio_path, audio.sr_hz, target_len_samples)

    frames = frame_audio(waveform, framing.frame_len_samples, framing.hop_len_samples)
    if framing.should_use_preemphasis:
        frames = apply_preemphasis(frames)

    windowed = apply_window(frames, framing.frame_len_samples)

    windowed = pad_before_stft(windowed, framing.frame_len_samples, spectrogram.n_fft)
    stft = np.fft.rfft(windowed)

    periodogram = np.abs(stft) ** 2
    if spectrogram.should_normalize_periodogram:
        periodogram = periodogram / framing.frame_len_samples

    norm = "slaney" if spectrogram.should_normalize_filter_banks else None
    mel_spectrogram = librosa.feature.melspectrogram(
        S=periodogram.T,
        sr=audio.sr_hz,
        n_fft=spectrogram.n_fft,
        n_mels=spectrogram.n_mel_bins,
        fmin=LOWEST_FREQUENCY_HZ,
        htk=True,
        norm=norm,
    )

    return apply_log_transformation(mel_spectrogram, spectrogram.log_transform_type)
