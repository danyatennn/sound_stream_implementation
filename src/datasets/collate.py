import torch
import torch.nn.functional as F


def collate_fn(dataset_items: list[dict]):
    audios = [item["audio"] for item in dataset_items]
    paths = [item.get("path", "") for item in dataset_items]
    max_len = max(a.shape[-1] for a in audios)
    padded = []
    for a in audios:
        if a.shape[-1] < max_len:
            a = F.pad(a, (0, max_len - a.shape[-1]))
        padded.append(a)
    audio = torch.stack(padded, dim=0)
    return {"audio": audio, "path": paths}
