from pathlib import Path

import torch
import torchaudio


class AudioFolderDataset(torch.utils.data.Dataset):
    """
    dataset that recursively scans a folder for audio files
    """

    def __init__(
        self, root, sample_rate=16000, extensions=(".flac", ".wav"), limit=None
    ):
        self.root = Path(root)
        self.sample_rate = sample_rate

        self.files = []
        for ext in extensions:
            self.files.extend(str(p) for p in self.root.rglob(f"*{ext}"))
        self.files = sorted(self.files)

        if limit is not None:
            self.files = self.files[:limit]
        if len(self.files) == 0:
            raise FileNotFoundError(
                f"No audio files ({', '.join(extensions)}) found in {self.root}"
            )

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        path = self.files[index]
        wav, sr = torchaudio.load(path)
        if wav.shape[0] > 1:
            wav = wav.mean(dim=0, keepdim=True)
        if sr != self.sample_rate:
            wav = torchaudio.functional.resample(wav, sr, self.sample_rate)
        return {"audio": wav, "path": path}
