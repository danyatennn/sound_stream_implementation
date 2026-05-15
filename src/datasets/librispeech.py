import random
from pathlib import Path

import torch
import torch.nn.functional
import torchaudio


class LibriSpeechDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        root,
        partition="train-clean-100",
        sample_rate=16000,
        crop_length=8000,
        random_crop=True,
        limit=None,
    ):
        self.root = Path(root)
        self.partition = partition
        self.sample_rate = sample_rate
        self.crop_length = crop_length
        self.random_crop = random_crop

        data_dir = self._find_partition_dir()
        self.files = sorted(str(p) for p in data_dir.rglob("*.flac"))
        if not self.files:
            self.files = sorted(str(p) for p in data_dir.rglob("*.wav"))
        if limit is not None:
            self.files = self.files[:limit]
        if len(self.files) == 0:
            raise FileNotFoundError(f"No audio files found in {data_dir}")

    def _find_partition_dir(self):
        candidates = [
            self.root / self.partition,
            self.root / "LibriSpeech" / self.partition,
        ]
        for c in candidates:
            if c.exists() and c.is_dir():
                return c
        for sub in self.root.rglob(self.partition):
            if sub.is_dir():
                return sub
        raise FileNotFoundError(f"Could not find {self.partition} under {self.root}")

    def __len__(self):
        return len(self.files)

    def _load_audio(self, path):
        wav, sr = torchaudio.load(path)
        if wav.shape[0] > 1:
            wav = wav.mean(dim=0, keepdim=True)
        if sr != self.sample_rate:
            wav = torchaudio.functional.resample(wav, sr, self.sample_rate)
        return wav

    def __getitem__(self, index):
        path = self.files[index]
        wav = self._load_audio(path)

        if self.random_crop:
            if wav.shape[-1] < self.crop_length:
                pad = self.crop_length - wav.shape[-1]
                wav = torch.nn.functional.pad(wav, (0, pad), mode="replicate")
            elif wav.shape[-1] > self.crop_length:
                start = random.randint(0, wav.shape[-1] - self.crop_length)
                wav = wav[..., start : start + self.crop_length]

        return {"audio": wav, "path": path}
