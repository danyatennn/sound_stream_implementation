import torch
import torch.nn as nn
import torch.nn.functional
from torch.nn.utils import weight_norm

LEAKY_SLOPE = 0.2


def WNConv1d(*args, **kwargs):
    return weight_norm(nn.Conv1d(*args, **kwargs))


def WNConv2d(*args, **kwargs):
    return weight_norm(nn.Conv2d(*args, **kwargs))


class WaveDiscriminator(nn.Module):
    def __init__(self, ndf=16, n_layers=4, downsampling_factor=4, max_channels=1024):
        super().__init__()
        self.layers = nn.ModuleList()
        self.layers.append(
            nn.Sequential(
                WNConv1d(1, ndf, kernel_size=15, padding=7),
                nn.LeakyReLU(LEAKY_SLOPE, inplace=True),
            )
        )
        nf = ndf
        for _ in range(n_layers):
            nf_prev = nf
            nf = min(nf * downsampling_factor, max_channels)
            self.layers.append(
                nn.Sequential(
                    WNConv1d(
                        nf_prev,
                        nf,
                        kernel_size=downsampling_factor * 10 + 1,
                        stride=downsampling_factor,
                        padding=downsampling_factor * 5,
                        groups=nf_prev // 4 if nf_prev >= 4 else 1,
                    ),
                    nn.LeakyReLU(LEAKY_SLOPE, inplace=True),
                )
            )
        nf_prev = nf
        nf = min(nf * 2, max_channels)
        self.layers.append(
            nn.Sequential(
                WNConv1d(nf_prev, nf, kernel_size=5, padding=2),
                nn.LeakyReLU(LEAKY_SLOPE, inplace=True),
            )
        )
        self.layers.append(WNConv1d(nf, 1, kernel_size=3, padding=1))

    def forward(self, x):
        features = []
        for layer in self.layers:
            x = layer(x)
            features.append(x)
        return features[-1], features[:-1]


class MultiScaleDiscriminator(nn.Module):
    def __init__(self, num_scales=3):
        super().__init__()
        self.discriminators = nn.ModuleList(
            [WaveDiscriminator() for _ in range(num_scales)]
        )
        self.downsample = nn.AvgPool1d(
            kernel_size=4, stride=2, padding=1, count_include_pad=False
        )

    def forward(self, x):
        outputs = []
        features = []
        for i, disc in enumerate(self.discriminators):
            out, feats = disc(x)
            outputs.append(out)
            features.append(feats)
            if i < len(self.discriminators) - 1:
                x = self.downsample(x)
        return outputs, features


class STFTDiscriminatorBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride):
        super().__init__()
        self.conv1 = WNConv2d(in_channels, in_channels, kernel_size=3, padding=1)
        kernel = (3, 4) if stride == (1, 2) else (4, 4)
        pad = (1, 1)
        self.conv2 = WNConv2d(
            in_channels,
            out_channels,
            kernel_size=kernel,
            stride=stride,
            padding=pad,
        )

    def forward(self, x):
        y = torch.nn.functional.leaky_relu(self.conv1(x), LEAKY_SLOPE)
        y = torch.nn.functional.leaky_relu(self.conv2(y), LEAKY_SLOPE)
        return y


class STFTDiscriminator(nn.Module):
    def __init__(self, n_fft=1024, hop_length=256, win_length=1024, channels=32):
        super().__init__()
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length
        self.register_buffer("window", torch.hann_window(win_length))
        self.first_conv = WNConv2d(2, channels, kernel_size=7, padding=3)
        strides = [(1, 2), (2, 2), (1, 2), (2, 2), (2, 2)]
        chs = [
            channels,
            2 * channels,
            2 * channels,
            4 * channels,
            4 * channels,
            8 * channels,
        ]
        self.blocks = nn.ModuleList(
            [
                STFTDiscriminatorBlock(chs[i], chs[i + 1], strides[i])
                for i in range(len(strides))
            ]
        )
        freq_bins = (n_fft // 2) // 8
        self.last_conv = WNConv2d(chs[-1], 1, kernel_size=(freq_bins, 1))

    def stft(self, x):
        x = x.squeeze(1)
        spec = torch.stft(
            x,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=self.window,
            return_complex=True,
            center=True,
            pad_mode="reflect",
        )
        spec = spec[:, : self.n_fft // 2, :]
        real = spec.real
        imag = spec.imag
        return torch.stack([real, imag], dim=1)

    def forward(self, x):
        spec = self.stft(x)
        features = []
        h = torch.nn.functional.leaky_relu(self.first_conv(spec), LEAKY_SLOPE)
        features.append(h)
        for block in self.blocks:
            h = block(h)
            features.append(h)
        out = self.last_conv(h)
        out = out.squeeze(2)
        return out, features


class Discriminator(nn.Module):
    def __init__(self, n_fft=1024, hop_length=256, win_length=1024):
        super().__init__()
        self.wave = MultiScaleDiscriminator(num_scales=3)
        self.stft = STFTDiscriminator(
            n_fft=n_fft, hop_length=hop_length, win_length=win_length
        )

    def forward(self, x):
        wave_outputs, wave_features = self.wave(x)
        stft_output, stft_features = self.stft(x)
        outputs = wave_outputs + [stft_output]
        features = wave_features + [stft_features]
        return outputs, features
