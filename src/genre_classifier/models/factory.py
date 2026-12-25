from genre_classifier.config.dataset import NUM_CLASSES
from genre_classifier.config.training import ModelChoice
from genre_classifier.models.ast import MusicGenreAST
from genre_classifier.models.cnn import (
    ConvolutionalLayersNumber,
    MusicGenreCNN,
)


def get_model(
    model: ModelChoice, fragment_len: int | None
) -> MusicGenreCNN | MusicGenreAST:
    if not model.is_cnn and fragment_len is None:
        raise ValueError("For the AST models fragment_len must be specified.")

    match model:
        case ModelChoice.CNN_THREE_LAYER:
            return MusicGenreCNN(ConvolutionalLayersNumber.THREE)
        case ModelChoice.CNN_FIVE_LAYER:
            return MusicGenreCNN(ConvolutionalLayersNumber.FIVE)
        case ModelChoice.AST_NO_PRETRAIN:
            return MusicGenreAST(
                label_dim=NUM_CLASSES,
                imagenet_pretrain=False,
                audioset_pretrain=False,
                input_tdim=fragment_len,
            )
        case ModelChoice.AST_IMG:
            return MusicGenreAST(
                label_dim=NUM_CLASSES,
                imagenet_pretrain=True,
                audioset_pretrain=False,
                input_tdim=fragment_len,
            )
        case ModelChoice.AST_AUDIO:
            return MusicGenreAST(
                label_dim=NUM_CLASSES,
                imagenet_pretrain=True,
                audioset_pretrain=True,
                input_tdim=fragment_len,
            )
    raise ValueError("Unrecognized model name.")
