import torch
import torch.nn as nn
import torch.nn.functional
import torchaudio


class MultiScaleMelLoss(nn.Module):
    def __init__(
        self, sample_rate=16000, n_mels=64, scales=(64, 128, 256, 512, 1024, 2048)
    ):
        super().__init__()
        self.sample_rate = sample_rate
        self.scales = scales
        self.mels = nn.ModuleList(
            [
                torchaudio.transforms.MelSpectrogram(
                    sample_rate=sample_rate,
                    n_fft=max(s, 512),
                    win_length=s,
                    hop_length=s // 4,
                    n_mels=n_mels,
                    power=1.0,
                    center=True,
                    pad_mode="reflect",
                    normalized=False,
                )
                for s in scales
            ]
        )

    def forward(self, recon, audio):
        recon = recon.squeeze(1)
        audio = audio.squeeze(1)
        loss = recon.new_zeros(())
        for s, mel in zip(self.scales, self.mels):
            mel_recon = mel(recon)
            mel_audio = mel(audio)
            l1 = torch.nn.functional.l1_loss(mel_recon, mel_audio)
            log_recon = torch.log(mel_recon.clamp(min=1e-5))
            log_audio = torch.log(mel_audio.clamp(min=1e-5))
            l2 = torch.nn.functional.mse_loss(log_recon, log_audio)
            alpha = (s / 2) ** 0.5
            loss = loss + l1 + alpha * l2
        return loss


def adversarial_loss_generator(fake_outputs):
    loss = fake_outputs[0].new_zeros(())
    for out in fake_outputs:
        loss = loss + torch.mean(torch.nn.functional.relu(1 - out))
    return loss / len(fake_outputs)


def adversarial_loss_discriminator(real_outputs, fake_outputs):
    loss = real_outputs[0].new_zeros(())
    for real, fake in zip(real_outputs, fake_outputs):
        loss = (
            loss
            + torch.mean(torch.nn.functional.relu(1 - real))
            + torch.mean(torch.nn.functional.relu(1 + fake))
        )
    return loss / len(real_outputs)


def feature_matching_loss(real_features, fake_features):
    loss = real_features[0][0].new_zeros(())
    n = 0
    for r_feats, f_feats in zip(real_features, fake_features):
        for r, f in zip(r_feats, f_feats):
            loss = loss + torch.nn.functional.l1_loss(f, r.detach())
            n += 1
    return loss / max(n, 1)


class SoundStreamLoss(nn.Module):
    def __init__(
        self,
        sample_rate=16000,
        lambda_adv=1.0,
        lambda_feat=100.0,
        lambda_rec=1.0,
        lambda_commit=1.0,
    ):
        super().__init__()
        self.spectral = MultiScaleMelLoss(sample_rate=sample_rate)
        self.lambda_adv = lambda_adv
        self.lambda_feat = lambda_feat
        self.lambda_rec = lambda_rec
        self.lambda_commit = lambda_commit

    def generator_loss(
        self,
        audio,
        recon,
        real_outputs,
        fake_outputs,
        real_features,
        fake_features,
        commitment_loss,
    ):
        adv = adversarial_loss_generator(fake_outputs)
        feat = feature_matching_loss(real_features, fake_features)
        rec = self.spectral(recon, audio)
        total = (
            self.lambda_adv * adv
            + self.lambda_feat * feat
            + self.lambda_rec * rec
            + self.lambda_commit * commitment_loss
        )
        return {
            "loss": total,
            "loss_gen_adv": adv,
            "loss_gen_feat": feat,
            "loss_gen_rec": rec,
            "loss_commit": commitment_loss,
        }

    def discriminator_loss(self, real_outputs, fake_outputs):
        disc = adversarial_loss_discriminator(real_outputs, fake_outputs)
        return {"loss_disc": disc}
