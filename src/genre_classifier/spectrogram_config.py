from dataclasses import dataclass
from enum import StrEnum, auto


class LogTransformType(StrEnum):
    DB_TRANSFORM = auto()
    LN_TRANSFORM = auto()


@dataclass(frozen=True)
class AudioConfig:
    sr_hz: int
    audio_len_s: int


@dataclass(frozen=True)
class FramingConfig:
    should_use_preemphasis: bool
    frame_len_samples: int
    hop_len_samples: int


@dataclass(frozen=True)
class MelSpectrogramConfig:
    n_fft: int
    should_normalize_periodogram: bool
    n_mel_bins: int
    should_normalize_filter_banks: bool
    log_transform_type: LogTransformType


@dataclass(frozen=True)
class FeatureExtractionConfig:
    audio_config: AudioConfig
    framing_config: FramingConfig
    spectrogram_config: MelSpectrogramConfig


CNN_EXTRACTION_CONFIG = FeatureExtractionConfig(
    audio_config=AudioConfig(sr_hz=22050, audio_len_s=30),
    framing_config=FramingConfig(
        should_use_preemphasis=False, frame_len_samples=2048, hop_len_samples=512
    ),
    spectrogram_config=MelSpectrogramConfig(
        n_fft=2048,
        should_normalize_periodogram=True,
        n_mel_bins=128,
        should_normalize_filter_banks=True,
        log_transform_type=LogTransformType.DB_TRANSFORM,
    ),
)

AST_EXTRACTION_CONFIG = FeatureExtractionConfig(
    audio_config=AudioConfig(sr_hz=16000, audio_len_s=30),
    framing_config=FramingConfig(
        should_use_preemphasis=True, frame_len_samples=400, hop_len_samples=160
    ),
    spectrogram_config=MelSpectrogramConfig(
        n_fft=512,
        should_normalize_periodogram=False,
        n_mel_bins=128,
        should_normalize_filter_banks=False,
        log_transform_type=LogTransformType.LN_TRANSFORM,
    ),
)
