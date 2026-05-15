import os

import numpy as np
import torch
from torch.utils.data import Dataset


def load_meta_rows(meta_path):
    rows = []
    with open(meta_path, "r", encoding="utf-8") as f:
        for ln in f:
            ln = ln.strip()
            if not ln:
                continue
            parts = ln.split("|")
            sid = parts[0]
            text = parts[-1] if len(parts) > 1 else ""
            rows.append((sid, text))
    return rows


def split_rows(rows, val_size=500, seed=0):
    rng = np.random.default_rng(seed)
    idx = np.arange(len(rows))
    rng.shuffle(idx)
    val_idx = set(idx[:val_size].tolist())
    train = [r for i, r in enumerate(rows) if i not in val_idx]
    val = [r for i, r in enumerate(rows) if i in val_idx]
    return train, val


class TTSDataset(Dataset):
    def __init__(
        self,
        rows,
        codes_dir,
        tokenizer,
        audio_vocab,
        max_text_len=128,
        max_audio_len=600,
    ):
        self.rows = rows
        self.codes_dir = codes_dir
        self.tokenizer = tokenizer
        self.audio_vocab = audio_vocab
        self.boa = audio_vocab
        self.eoa = audio_vocab + 1
        self.pad = audio_vocab + 2
        self.max_text_len = max_text_len
        self.max_audio_len = max_audio_len
        self.rows = [
            r
            for r in self.rows
            if os.path.exists(os.path.join(codes_dir, r[0] + ".npy"))
        ]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        sid, text = self.rows[i]
        codes = np.load(os.path.join(self.codes_dir, sid + ".npy")).astype(np.int64)
        codes = codes[: self.max_audio_len - 2]
        audio_ids = np.concatenate([[self.boa], codes, [self.eoa]])
        enc = self.tokenizer(
            text,
            max_length=self.max_text_len,
            truncation=True,
            return_tensors="pt",
            add_special_tokens=True,
        )
        text_ids = enc["input_ids"][0]
        return {
            "sid": sid,
            "text": text,
            "text_ids": text_ids,
            "audio_ids": torch.from_numpy(audio_ids),
        }


def collate_fn(batch, text_pad_id, audio_pad_id):
    max_t = max(b["text_ids"].size(0) for b in batch)
    max_a = max(b["audio_ids"].size(0) for b in batch)
    text_ids, text_mask, audio_ids, audio_mask = [], [], [], []
    for b in batch:
        t = b["text_ids"]
        a = b["audio_ids"]
        pad_t = max_t - t.size(0)
        pad_a = max_a - a.size(0)
        text_ids.append(
            torch.cat([t, torch.full((pad_t,), text_pad_id, dtype=t.dtype)])
        )
        text_mask.append(torch.cat([torch.ones(t.size(0)), torch.zeros(pad_t)]))
        audio_ids.append(
            torch.cat([a, torch.full((pad_a,), audio_pad_id, dtype=a.dtype)])
        )
        audio_mask.append(torch.cat([torch.ones(a.size(0)), torch.zeros(pad_a)]))
    return {
        "sid": [b["sid"] for b in batch],
        "text": [b["text"] for b in batch],
        "text_ids": torch.stack(text_ids),
        "text_mask": torch.stack(text_mask),
        "audio_ids": torch.stack(audio_ids),
        "audio_mask": torch.stack(audio_mask),
    }
