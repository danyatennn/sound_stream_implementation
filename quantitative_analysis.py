import argparse
import glob
import os

import numpy as np
import pandas as pd
import torch
import torchaudio
from scipy.stats import kurtosis as scipy_kurtosis

from src.model.soundstream import SoundStream


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--sample_rate", type=int, default=16000)
    parser.add_argument("--max_duration", type=float, default=10.0)
    parser.add_argument("--output_csv", default="quantitative_results.csv")
    return parser.parse_args()


def load_audio(path, sample_rate):
    wav, sr = torchaudio.load(path)
    if wav.shape[0] > 1:
        wav = wav.mean(0, keepdim=True)
    if sr != sample_rate:
        wav = torchaudio.functional.resample(wav, sr, sample_rate)
    return wav


def magnitude_spectrum(x, n_fft=1024, hop=256):
    t = torch.from_numpy(x).float()
    spec = torch.stft(
        t,
        n_fft=n_fft,
        hop_length=hop,
        win_length=n_fft,
        window=torch.hann_window(n_fft),
        return_complex=True,
    )
    return spec.abs().numpy()


def rms(x):
    return float(np.sqrt(np.mean(x**2)))


def spectral_centroid(x, sr):
    mag = magnitude_spectrum(x)
    freqs = np.linspace(0, sr / 2, mag.shape[0])
    centroid = (freqs[:, None] * mag).sum(0) / (mag.sum(0) + 1e-8)
    return float(centroid.mean())


def band_energy(x, sr, lo, hi):
    mag = magnitude_spectrum(x)
    power = mag**2
    freqs = np.linspace(0, sr / 2, mag.shape[0])
    mask = (freqs >= lo) & (freqs < hi)
    return float(power[mask].sum(0).mean())


def zcr(x):
    return float(np.mean(np.abs(np.diff(np.sign(x))) > 0))


def kurtosis_val(x):
    return float(scipy_kurtosis(x))


def mcd(ref, deg, sr, n_mfcc=13):
    mfcc = torchaudio.transforms.MFCC(
        sample_rate=sr,
        n_mfcc=n_mfcc,
        melkwargs={"n_fft": 1024, "hop_length": 256, "n_mels": 80},
    )
    r = mfcc(torch.from_numpy(ref).float().unsqueeze(0))[0, 1:].T.numpy()
    d = mfcc(torch.from_numpy(deg).float().unsqueeze(0))[0, 1:].T.numpy()
    length = min(r.shape[0], d.shape[0])
    diff = r[:length] - d[:length]
    return float((10.0 / np.log(10)) * np.mean(np.sqrt(2 * np.sum(diff**2, axis=-1))))


def compute_signal_metrics(x, sr):
    return {
        "RMS": rms(x),
        "Спектральный центроид": spectral_centroid(x, sr),
        "Энергия 0-4 кГц": band_energy(x, sr, 0, 4000),
        "Энергия 4-8 кГц": band_energy(x, sr, 4000, 8000),
        "ZCR": zcr(x),
        "Кэртозис": kurtosis_val(x),
    }


def setup_comet():
    if not os.environ.get("COMET_API_KEY"):
        print("COMET_API_KEY not set")
        return None
    try:
        import comet_ml

        comet_ml.login()
        return comet_ml.Experiment(project_name="soundstream")
    except Exception as e:
        print(f"comet_ml not available: {e}")
        return None


def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = SoundStream()
    model.load_state_dict(checkpoint["state_dict"])
    model.eval().to(device)

    files = sorted(
        glob.glob(os.path.join(args.data_dir, "**", "*.flac"), recursive=True)
    )
    if not files:
        files = sorted(
            glob.glob(os.path.join(args.data_dir, "**", "*.wav"), recursive=True)
        )
    if not files:
        print(f"No .flac or .wav files found under {args.data_dir}")
        return

    exp = setup_comet()

    orig_rows = []
    recon_rows = []
    mcd_values = []

    for i, path in enumerate(files):
        print(f"[{i+1}/{len(files)}] {os.path.basename(path)}")

        wav = load_audio(path, args.sample_rate)
        max_samples = int(args.max_duration * args.sample_rate)
        wav = wav[..., :max_samples]
        audio_in = wav.unsqueeze(0).to(device)

        with torch.no_grad():
            out = model(audio=audio_in)
            recon = out["recon"].squeeze(0).cpu().clamp(-1.0, 1.0)

        ref = wav[0].numpy()
        deg = recon[0].numpy()

        orig_rows.append(compute_signal_metrics(ref, args.sample_rate))
        recon_rows.append(compute_signal_metrics(deg, args.sample_rate))
        mcd_values.append(mcd(ref, deg, args.sample_rate))

    orig_mean = pd.DataFrame(orig_rows).mean()
    recon_mean = pd.DataFrame(recon_rows).mean()
    mcd_mean = float(np.mean(mcd_values))

    rows = []
    for name in orig_mean.index:
        o = float(orig_mean[name])
        r = float(recon_mean[name])
        rows.append(
            {
                "Metric": name,
                "Original": o,
                "Reconstructed": r,
                "Delta": r - o,
            }
        )
    rows.append(
        {
            "Metric": "MCD",
            "Original": float("nan"),
            "Reconstructed": float("nan"),
            "Delta": mcd_mean,
        }
    )

    df = pd.DataFrame(rows)
    df.to_csv(args.output_csv, index=False)
    print(f"\nResults saved to {args.output_csv}")
    print(df.to_string(index=False))

    if exp is not None:
        exp.log_table(
            filename="quantitative_results.csv", tabular_data=df, headers=True
        )
        for _, row in df.iterrows():
            exp.log_metric(f"delta_{row['Metric']}", row["Delta"])
        print("logged to comet_ml")


if __name__ == "__main__":
    main()
