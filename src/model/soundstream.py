import torch
import torch.nn as nn
import torch.nn.functional
from torch.nn.utils import weight_norm


def WNConv1d(*args, **kwargs):
    return weight_norm(nn.Conv1d(*args, **kwargs))


def WNConvTranspose1d(*args, **kwargs):
    return weight_norm(nn.ConvTranspose1d(*args, **kwargs))


class ResidualUnit(nn.Module):
    def __init__(self, channels, dilation):
        super().__init__()
        self.conv1 = WNConv1d(
            channels, channels, kernel_size=7, dilation=dilation, padding=3 * dilation
        )
        self.conv2 = WNConv1d(channels, channels, kernel_size=1)

    def forward(self, x):
        y = torch.nn.functional.elu(self.conv1(x))
        y = self.conv2(y)
        return x + y


class EncoderBlock(nn.Module):
    def __init__(self, out_channels, stride):
        super().__init__()
        in_channels = out_channels // 2
        self.stride = stride
        self.residuals = nn.Sequential(
            ResidualUnit(in_channels, dilation=1),
            ResidualUnit(in_channels, dilation=3),
            ResidualUnit(in_channels, dilation=9),
        )
        self.down = WNConv1d(
            in_channels, out_channels, kernel_size=2 * stride, stride=stride, padding=0
        )

    def forward(self, x):
        x = self.residuals(x)
        pad = self.stride
        left = pad // 2
        r = pad - left
        x = torch.nn.functional.pad(x, (left, r))
        x = torch.nn.functional.elu(self.down(x))
        return x


class DecoderBlock(nn.Module):
    def __init__(self, out_channels, stride):
        super().__init__()
        in_channels = 2 * out_channels
        self.stride = stride
        padding = (stride + 1) // 2
        output_padding = 2 * padding - stride
        self.up = WNConvTranspose1d(
            in_channels,
            out_channels,
            kernel_size=2 * stride,
            stride=stride,
            padding=padding,
            output_padding=output_padding,
        )

        self.residuals = nn.Sequential(
            ResidualUnit(out_channels, dilation=1),
            ResidualUnit(out_channels, dilation=3),
            ResidualUnit(out_channels, dilation=9),
        )

    def forward(self, x):
        x = torch.nn.functional.elu(self.up(x))
        x = self.residuals(x)
        return x


class Encoder(nn.Module):
    def __init__(self, channels=32, strides=(2, 4, 5, 5), embedding_dim=128):
        super().__init__()
        self.first_conv = WNConv1d(1, channels, kernel_size=7, padding=3)
        blocks = []
        mult = 1
        for stride in strides:
            mult *= 2
            blocks.append(EncoderBlock(out_channels=channels * mult, stride=stride))
        self.blocks = nn.Sequential(*blocks)
        self.last_conv = WNConv1d(
            channels * mult, embedding_dim, kernel_size=3, padding=1
        )

    def forward(self, x):
        x = torch.nn.functional.elu(self.first_conv(x))
        x = self.blocks(x)
        x = self.last_conv(x)
        return x


class Decoder(nn.Module):
    def __init__(self, channels=32, strides=(2, 4, 5, 5), embedding_dim=128):
        super().__init__()
        mult = 2 ** len(strides)
        self.first_conv = WNConv1d(
            embedding_dim, channels * mult, kernel_size=7, padding=3
        )
        blocks = []
        for stride in reversed(strides):
            mult //= 2
            blocks.append(DecoderBlock(out_channels=channels * mult, stride=stride))
        self.blocks = nn.Sequential(*blocks)
        self.last_conv = WNConv1d(channels * mult, 1, kernel_size=7, padding=3)

    def forward(self, x):
        x = self.first_conv(x)
        x = self.blocks(x)
        x = self.last_conv(x)
        return x


class VectorQuantizer(nn.Module):
    def __init__(self, dim, codebook_size, decay=0.99, eps=1e-5, dead_threshold=2.0):
        super().__init__()
        self.dim = dim
        self.codebook_size = codebook_size
        self.decay = decay
        self.eps = eps
        self.dead_threshold = dead_threshold
        self.register_buffer("inited", torch.tensor(False))
        self.register_buffer("codebook", torch.randn(codebook_size, dim))
        self.register_buffer("cluster_size", torch.zeros(codebook_size))
        self.register_buffer("embed_avg", torch.zeros(codebook_size, dim))

    def _init_codebook(self, flat):
        n = flat.shape[0]
        idx = torch.randint(0, n, (self.codebook_size,), device=flat.device)
        if n >= self.codebook_size:
            idx = torch.randperm(n, device=flat.device)[: self.codebook_size]
        selected = flat[idx]
        self.codebook.data.copy_(selected)
        self.embed_avg.data.copy_(selected)
        self.cluster_size.data.fill_(1.0)
        self.inited.fill_(True)

    def _find_codes(self, flat):
        dist = (
            flat.pow(2).sum(1, keepdim=True)
            - 2 * flat @ self.codebook.t()
            + self.codebook.pow(2).sum(1)
        )
        return dist.argmin(-1)

    def forward(self, x):
        b, d, t = x.shape
        flat = x.permute(0, 2, 1).reshape(-1, d)
        if self.training and not self.inited.item():
            self._init_codebook(flat.detach())
        idx = self._find_codes(flat.detach())
        onehot = torch.nn.functional.one_hot(idx, self.codebook_size).type_as(flat)
        q = self.codebook[idx].view(b, t, d).permute(0, 2, 1)

        if self.training:
            with torch.no_grad():
                cluster_size = onehot.sum(0)
                embed_sum = onehot.t() @ flat.detach()
                self.cluster_size.data.mul_(self.decay).add_(
                    cluster_size, alpha=1 - self.decay
                )
                self.embed_avg.data.mul_(self.decay).add_(
                    embed_sum, alpha=1 - self.decay
                )
                n = self.cluster_size.sum()
                cs_norm = (
                    (self.cluster_size + self.eps)
                    / (n + self.codebook_size * self.eps)
                    * n
                )
                self.codebook.data.copy_(self.embed_avg / cs_norm.unsqueeze(1))

                dead = self.cluster_size < self.dead_threshold
                if dead.any():
                    n_dead = int(dead.sum().item())
                    rand_idx = torch.randint(
                        0, flat.shape[0], (n_dead,), device=flat.device
                    )
                    self.codebook.data[dead] = flat.detach()[rand_idx]

        return q, idx.view(b, t), onehot.sum(0)


class ResidualVectorQuantizer(nn.Module):
    def __init__(self, num_quantizers=8, dim=128, codebook_size=1024):
        super().__init__()
        self.num_quantizers = num_quantizers
        self.codebook_size = codebook_size
        self.layers = nn.ModuleList(
            [VectorQuantizer(dim, codebook_size) for _ in range(num_quantizers)]
        )

    def forward(self, x):
        residual = x
        q_sum = torch.zeros_like(x)
        all_indices = []
        all_counts = []

        for layer in self.layers:
            q, idx, counts = layer(residual)
            q_sum = q_sum + q
            residual = residual - q.detach()
            all_indices.append(idx)
            all_counts.append(counts)

        com_loss = torch.nn.functional.mse_loss(x, q_sum.detach())
        q_st = x + (q_sum - x).detach()
        indices = torch.stack(all_indices, dim=1)
        counts = torch.stack(all_counts, dim=0)
        return q_st, indices, counts, com_loss


class SoundStream(nn.Module):
    def __init__(
        self,
        channels=32,
        strides=(2, 4, 5, 5),
        embedding_dim=128,
        num_quantizers=8,
        codebook_size=1024,
    ):
        super().__init__()
        self.encoder = Encoder(
            channels=channels, strides=strides, embedding_dim=embedding_dim
        )
        self.quantizer = ResidualVectorQuantizer(
            num_quantizers=num_quantizers,
            dim=embedding_dim,
            codebook_size=codebook_size,
        )
        self.decoder = Decoder(
            channels=channels, strides=strides, embedding_dim=embedding_dim
        )
        self.hop_length = 1
        for s in strides:
            self.hop_length *= s

    def pad_for_hop(self, x):
        t = x.shape[-1]
        pad = (self.hop_length - t % self.hop_length) % self.hop_length
        if pad > 0:
            x = torch.nn.functional.pad(x, (0, pad))
        return x, pad

    def forward(self, audio, **batch):
        x, pad = self.pad_for_hop(audio)
        z = self.encoder(x)
        z_q, indices, counts, commitment_loss = self.quantizer(z)
        recon = self.decoder(z_q)
        if pad > 0:
            recon = recon[..., :-pad]
        return {
            "recon": recon,
            "encoder_output": z,
            "quantized": z_q,
            "code_indices": indices,
            "code_counts": counts,
            "commitment_loss": commitment_loss,
        }

    def __str__(self):
        all_parameters = sum(p.numel() for p in self.parameters())
        trainable_parameters = sum(
            p.numel() for p in self.parameters() if p.requires_grad
        )
        result_info = super().__str__()
        result_info = result_info + f"\nAll parameters: {all_parameters}"
        result_info = result_info + f"\nTrainable parameters: {trainable_parameters}"
        return result_info
