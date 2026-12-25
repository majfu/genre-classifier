from enum import IntEnum

import torch
from torch import nn

from genre_classifier.config.dataset import NUM_CLASSES

CONSECUTIVE_CONV_CHANNELS = [1, 32, 64, 128, 256, 512]
DROPOUT_RATE = 0.2
KERNEL_SIZE = 3
PADDING_TYPE = "same"
STRIDE = 1
HIDDEN_SIZE = 128


class ConvolutionalLayersNumber(IntEnum):
    THREE = 3
    FIVE = 5


class MusicGenreCNN(nn.Module):
    def __init__(self, num_conv_layers: ConvolutionalLayersNumber) -> None:
        super().__init__()
        feature_layers = []

        for i in range(num_conv_layers):
            conv_channels_in = CONSECUTIVE_CONV_CHANNELS[i]
            conv_channels_out = CONSECUTIVE_CONV_CHANNELS[i + 1]

            conv_layer = nn.Conv2d(
                conv_channels_in,
                conv_channels_out,
                kernel_size=KERNEL_SIZE,
                padding=PADDING_TYPE,
                stride=STRIDE,
            )

            if i > 0:
                feature_layers.append(nn.Dropout(DROPOUT_RATE))

            feature_layers.extend(
                [
                    conv_layer,
                    nn.BatchNorm2d(conv_channels_out),
                    nn.ReLU(),
                    nn.MaxPool2d(2),
                ]
            )
        feature_layers.append(nn.AdaptiveAvgPool2d(1))
        self.feature_extractor = nn.Sequential(*feature_layers)

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(DROPOUT_RATE),
            nn.Linear(CONSECUTIVE_CONV_CHANNELS[num_conv_layers], HIDDEN_SIZE),
            nn.ReLU(),
            nn.Dropout(DROPOUT_RATE),
            nn.Linear(HIDDEN_SIZE, NUM_CLASSES),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.feature_extractor(x.unsqueeze(1)))
