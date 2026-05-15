import argparse
import os

import numpy as np
import torch
import torchaudio
from tqdm import tqdm
from transformers import AutoFeatureExtractor, XcodecModel


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--ljspeech_dir", required=True)
    p.add_argument("--out_dir", default="bonus/codes")
    p.add_argument("--codec", default="hf-audio/xcodec-hubert-librispeech")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--max_seconds", type=float, default=12.0)
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    feat = AutoFeatureExtractor.from_pretrained(args.codec)
    codec = XcodecModel.from_pretrained(args.codec).to(args.device).eval()
    sr = feat.sampling_rate

    meta_path = os.path.join(args.ljspeech_dir, "metadata.csv")
    wav_dir = os.path.join(args.ljspeech_dir, "wavs")

    with open(meta_path, "r", encoding="utf-8") as f:
        lines = [ln.strip() for ln in f if ln.strip()]

    for ln in tqdm(lines):
        parts = ln.split("|")
        sid = parts[0]
        out_path = os.path.join(args.out_dir, sid + ".npy")
        if os.path.exists(out_path):
            continue
        wav_path = os.path.join(wav_dir, sid + ".wav")
        if not os.path.exists(wav_path):
            continue
        wav, wsr = torchaudio.load(wav_path)
        if wav.shape[0] > 1:
            wav = wav.mean(0, keepdim=True)
        if wsr != sr:
            wav = torchaudio.functional.resample(wav, wsr, sr)
        max_samples = int(args.max_seconds * sr)
        if wav.shape[-1] > max_samples:
            wav = wav[..., :max_samples]
        inputs = feat(wav.squeeze(0).numpy(), sampling_rate=sr, return_tensors="pt")
        with torch.no_grad():
            out = codec.encode(inputs["input_values"].to(args.device))
        codes = out.audio_codes
        if codes.dim() == 4:
            codes = codes[0, 0, 0, :].cpu().numpy().astype(np.int32)
        elif codes.dim() == 3:
            codes = codes[0, 0, :].cpu().numpy().astype(np.int32)
        else:
            codes = codes[0, :].cpu().numpy().astype(np.int32)
        np.save(out_path, codes)


if __name__ == "__main__":
    main()
