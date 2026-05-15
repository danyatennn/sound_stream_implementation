import argparse
import glob
import os

import matplotlib.pyplot as plt
import numpy as np
import torch
import torchaudio

from src.model.soundstream import SoundStream


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, help="Path to model checkpoint")
    parser.add_argument(
        "--data_dir", required=True, help="Path to folder with audio files"
    )
    parser.add_argument("--n_samples", type=int, default=3)
    parser.add_argument("--output_dir", default="qualitative_output")
    parser.add_argument("--sample_rate", type=int, default=16000)
    parser.add_argument(
        "--max_duration", type=float, default=10.0, help="Max duration in seconds"
    )
    return parser.parse_args()


def load_audio(path, sample_rate):
    wav, sr = torchaudio.load(path)
    if wav.shape[0] > 1:
        wav = wav.mean(0, keepdim=True)
    if sr != sample_rate:
        wav = torchaudio.functional.resample(wav, sr, sample_rate)
    return wav


def compute_stft(audio_np):
    tensor = torch.tensor(audio_np)
    spec = torch.stft(
        tensor,
        n_fft=1024,
        hop_length=256,
        win_length=1024,
        window=torch.hann_window(1024),
        return_complex=True,
    )
    return spec.abs().log1p().numpy()


def plot_comparison(orig_np, recon_np, sample_rate, output_path):
    t = np.linspace(0, len(orig_np) / sample_rate, len(orig_np))

    fig, axes = plt.subplots(2, 2, figsize=(12, 6))

    axes[0, 0].plot(t, orig_np)
    axes[0, 0].set_title("Original Waveform")
    axes[0, 0].set_xlabel("Time (s)")
    axes[0, 0].set_ylabel("Amplitude")

    axes[0, 1].plot(t, recon_np, color="orange")
    axes[0, 1].set_title("Reconstructed Waveform")
    axes[0, 1].set_xlabel("Time (s)")
    axes[0, 1].set_ylabel("Amplitude")

    orig_spec = compute_stft(orig_np)
    recon_spec = compute_stft(recon_np)
    vmin = min(orig_spec.min(), recon_spec.min())
    vmax = max(orig_spec.max(), recon_spec.max())

    axes[1, 0].imshow(
        orig_spec,
        aspect="auto",
        origin="lower",
        vmin=vmin,
        vmax=vmax,
        extent=[0, len(orig_np) / sample_rate, 0, sample_rate / 2 / 1000],
    )
    axes[1, 0].set_title("Original STFT Spectrogram")
    axes[1, 0].set_xlabel("Time (s)")
    axes[1, 0].set_ylabel("Frequency (kHz)")

    axes[1, 1].imshow(
        recon_spec,
        aspect="auto",
        origin="lower",
        vmin=vmin,
        vmax=vmax,
        extent=[0, len(recon_np) / sample_rate, 0, sample_rate / 2 / 1000],
    )
    axes[1, 1].set_title("Reconstructed STFT Spectrogram")
    axes[1, 1].set_xlabel("Time (s)")
    axes[1, 1].set_ylabel("Frequency (kHz)")

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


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
    os.makedirs(args.output_dir, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = SoundStream()
    model.load_state_dict(checkpoint["state_dict"])
    model.eval().to(device)

    files = sorted(
        glob.glob(os.path.join(args.data_dir, "**", "*.flac"), recursive=True)
    )
    if not files:
        wav_files = sorted(
            glob.glob(os.path.join(args.data_dir, "**", "*.wav"), recursive=True)
        )
        if wav_files:
            wav_files = wav_files[: args.n_samples]
            print(f"Found .wav files, converting {len(wav_files)} to .flac...")
            os.makedirs(os.path.join(args.output_dir, "converted"), exist_ok=True)
            for wav_path in wav_files:
                flac_path = os.path.join(
                    args.output_dir,
                    "converted",
                    os.path.splitext(os.path.basename(wav_path))[0] + ".flac",
                )
                wav, sr = torchaudio.load(wav_path)
                torchaudio.save(flac_path, wav, sr, format="flac")
                files.append(flac_path)
            files = sorted(files)

    if not files:
        print(f"No .flac or .wav files found under {args.data_dir}")
        return

    files = files[: args.n_samples]

    exp = setup_comet()

    for i, path in enumerate(files):
        print(f"[{i+1}/{len(files)}] {os.path.basename(path)}")

        wav = load_audio(path, args.sample_rate)
        max_samples = int(args.max_duration * args.sample_rate)
        wav = wav[..., :max_samples]
        audio_in = wav.unsqueeze(0).to(device)

        with torch.no_grad():
            out = model(audio=audio_in)
            recon = out["recon"].squeeze(0).cpu().clamp(-1.0, 1.0)

        orig_np = wav[0].numpy()
        recon_np = recon[0].numpy()

        plot_path = os.path.join(args.output_dir, f"sample_{i}.png")
        plot_comparison(orig_np, recon_np, args.sample_rate, plot_path)
        print(f"  plot  -> {plot_path}")

        if exp is not None:
            import soundfile as sf

            real_wav_path = os.path.join(args.output_dir, f"real_{i}.wav")
            recon_wav_path = os.path.join(args.output_dir, f"recon_{i}.wav")
            sf.write(real_wav_path, orig_np.astype(np.float32), args.sample_rate)
            sf.write(recon_wav_path, recon_np.astype(np.float32), args.sample_rate)
            exp.log_audio(real_wav_path, file_name=f"real_{i}")
            exp.log_audio(recon_wav_path, file_name=f"recon_{i}")
            exp.log_image(plot_path, name=f"comparison_{i}")
            print("  logged to comet_ml")

    print(f"\nDone. Results saved to: {args.output_dir}/")


if __name__ == "__main__":
    main()
