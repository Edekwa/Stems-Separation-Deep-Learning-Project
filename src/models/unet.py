from typing import Sequence

import torch
from torch import Tensor, nn


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size=15, stride=1, padding=7),
            nn.BatchNorm1d(out_channels),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv1d(out_channels, out_channels, kernel_size=15, stride=1, padding=7),
            nn.BatchNorm1d(out_channels),
            nn.LeakyReLU(0.2, inplace=True),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.block(x)


class WaveUNet(nn.Module):
    """One-dimensional U-Net for waveform music source separation.

    The mixture waveform is encoded by strided convolutions, decoded by
    transposed convolutions, and the encoder features are restored through
    skip connections. One output channel is produced for each stem.
    """

    def __init__(
        self,
        n_sources: int = 4,
        n_channels: int = 2,
        base_channels: int = 24,
        depth: int = 6,
    ) -> None:
        super().__init__()
        if depth < 1:
            raise ValueError("depth must be at least 1")

        channels: Sequence[int] = tuple(base_channels * (2**i) for i in range(depth))
        self.depth = depth
        self.encoders = nn.ModuleList()
        self.downsamples = nn.ModuleList()

        in_channels = n_channels
        for out_channels in channels:
            self.encoders.append(ConvBlock(in_channels, out_channels))
            self.downsamples.append(nn.Conv1d(out_channels, out_channels, kernel_size=4, stride=2, padding=1))
            in_channels = out_channels

        bottleneck_channels = channels[-1] * 2
        self.bottleneck = ConvBlock(channels[-1], bottleneck_channels)

        self.decoders = nn.ModuleList()
        self.upsamples = nn.ModuleList()
        decoder_channels = bottleneck_channels
        for skip_channels in reversed(channels):
            out_channels = skip_channels
            self.upsamples.append(
                nn.ConvTranspose1d(decoder_channels, out_channels, kernel_size=4, stride=2, padding=1)
            )
            self.decoders.append(ConvBlock(out_channels * 2, out_channels))
            decoder_channels = out_channels

        self.output = nn.Conv1d(channels[0], n_sources * n_channels, kernel_size=1)
        self.n_sources = n_sources
        self.n_channels = n_channels

    def forward(self, mixture: Tensor) -> Tensor:
        if mixture.ndim != 3:
            raise ValueError("Expected mixture shaped [batch, channels, samples]")

        skips = []
        x = mixture
        for encoder, downsample in zip(self.encoders, self.downsamples):
            features = encoder(x)
            skips.append(features)
            x = downsample(features)

        x = self.bottleneck(x)

        for upsample, decoder, skip in zip(self.upsamples, self.decoders, reversed(skips)):
            x = upsample(x)
            if x.shape[-1] != skip.shape[-1]:
                x = nn.functional.pad(x, (0, skip.shape[-1] - x.shape[-1]))
            x = torch.cat((x, skip), dim=1)
            x = decoder(x)

        x = self.output(x)
        if x.shape[-1] != mixture.shape[-1]:
            x = nn.functional.pad(x, (0, mixture.shape[-1] - x.shape[-1]))
        return x.reshape(mixture.shape[0], self.n_sources, self.n_channels, mixture.shape[-1])