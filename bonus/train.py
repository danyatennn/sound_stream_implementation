import argparse
import os
import sys
import tempfile
from functools import partial

import comet_ml
import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
import torchaudio
from pystoi import stoi as stoi_fn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoFeatureExtractor, AutoTokenizer, XcodecModel

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bonus.dataset import (  # noqa: E402
    TTSDataset,
    collate_fn,
    load_meta_rows,
    split_rows,
)
from bonus.generate import synthesize  # noqa: E402
from bonus.model import TTSModel  # noqa: E402
from src.metrics.audio_metrics import NISQAMetric  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--meta_path", required=True)
    p.add_argument("--ljspeech_dir", required=True)
    p.add_argument("--codes_dir", default="bonus/codes")
    p.add_argument("--lm_name", default="HuggingFaceTB/SmolLM2-135M")
    p.add_argument("--codec", default="hf-audio/xcodec-hubert-librispeech")
    p.add_argument("--audio_vocab", type=int, default=1024)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--max_text_len", type=int, default=128)
    p.add_argument("--max_audio_len", type=int, default=600)
    p.add_argument("--save_dir", default="bonus/checkpoints")
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--log_every", type=int, default=20)
    p.add_argument("--run_name", default="bonus_tts_lora")
    p.add_argument("--val_size", type=int, default=500)
    p.add_argument("--val_seed", type=int, default=0)
    p.add_argument("--val_synth_samples", type=int, default=20)
    p.add_argument("--eval_max_len", type=int, default=600)
    p.add_argument("--eval_temperature", type=float, default=0.9)
    p.add_argument("--eval_top_k", type=int, default=50)
    p.add_argument("--no_lora", action="store_true")
    p.add_argument("--lora_r", type=int, default=16)
    p.add_argument("--lora_alpha", type=int, default=32)
    p.add_argument("--lora_dropout", type=float, default=0.05)
    return p.parse_args()


def setup_comet(args):
    if not os.environ.get("COMET_API_KEY"):
        print("COMET_API_KEY not set, skipping comet_ml")
        return None
    try:
        exp = comet_ml.Experiment(project_name="bonus-tts-lora")
        exp.set_name(args.run_name)
        exp.log_parameters(vars(args))
        return exp
    except Exception as e:
        print(f"comet_ml not available: {e}")
        return None


def load_reference(ljspeech_dir, sid, target_sr):
    path = os.path.join(ljspeech_dir, "wavs", sid + ".wav")
    if not os.path.exists(path):
        return None
    wav, sr = torchaudio.load(path)
    if wav.shape[0] > 1:
        wav = wav.mean(0, keepdim=True)
    if sr != target_sr:
        wav = torchaudio.functional.resample(wav, sr, target_sr)
    return wav.squeeze(0).numpy()


def compute_stoi(ref, pred, sr):
    n = min(len(ref), len(pred))
    if n < sr // 2:
        return float("nan")
    try:
        return float(stoi_fn(ref[:n], pred[:n], sr, extended=False))
    except Exception:
        return float("nan")


def train_one_epoch(model, loader, optim, sched, device, pad_id, comet, epoch, args):
    model.train()
    total = 0.0
    n = 0
    pbar = tqdm(loader, desc=f"epoch {epoch} train")
    for step, batch in enumerate(pbar):
        text_ids = batch["text_ids"].to(device)
        text_mask = batch["text_mask"].to(device).float()
        audio_ids = batch["audio_ids"].to(device)
        audio_mask = batch["audio_mask"].to(device).float()

        inp_audio = audio_ids[:, :-1]
        tgt_audio = audio_ids[:, 1:]
        inp_audio_mask = audio_mask[:, :-1]
        tgt_audio_mask = audio_mask[:, 1:]

        logits = model(text_ids, inp_audio, text_mask, inp_audio_mask)
        loss = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            tgt_audio.reshape(-1),
            ignore_index=pad_id,
            reduction="none",
        )
        mask_flat = tgt_audio_mask.reshape(-1)
        loss = (loss * mask_flat).sum() / mask_flat.sum().clamp(min=1.0)

        optim.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad], args.grad_clip
        )
        optim.step()
        sched.step()

        total += loss.item()
        n += 1
        pbar.set_postfix(loss=f"{loss.item():.4f}")
        if comet is not None and step % args.log_every == 0:
            comet.log_metric("train/loss", loss.item(), step=epoch * len(loader) + step)
            comet.log_metric(
                "train/lr", sched.get_last_lr()[0], step=epoch * len(loader) + step
            )
    return total / max(n, 1)


def validate(model, codec, tokenizer, val_rows, device, args, sr, nisqa, comet, epoch):
    model.eval()
    stois, nisqas = [], []
    samples_logged = 0
    rng = np.random.default_rng(epoch)
    pick = rng.choice(
        len(val_rows), size=min(args.val_synth_samples, len(val_rows)), replace=False
    )
    for k, idx in enumerate(pick):
        sid, text = val_rows[int(idx)]
        try:
            audio = synthesize(
                model,
                codec,
                tokenizer,
                text,
                device,
                max_new_tokens=args.eval_max_len,
                temperature=args.eval_temperature,
                top_k=args.eval_top_k,
                max_text_len=args.max_text_len,
            )
        except Exception as e:
            print(f"synthesize failed for {sid}: {e}")
            continue
        if audio is None or not np.isfinite(audio).all() or len(audio) < sr // 2:
            continue
        ref = load_reference(args.ljspeech_dir, sid, sr)
        if ref is not None:
            stois.append(compute_stoi(ref, audio, sr))
        with tempfile.TemporaryDirectory() as tmp:
            wav_path = os.path.join(tmp, f"{sid}.wav")
            sf.write(wav_path, audio.astype(np.float32), sr)
            score = nisqa._predict_file(wav_path) if nisqa._model is not None else None
            if score is not None:
                nisqas.append(score)
            if comet is not None and samples_logged < 3:
                try:
                    comet.log_audio(
                        wav_path,
                        sample_rate=sr,
                        file_name=f"epoch{epoch}_{sid}.wav",
                        metadata={"text": text, "sid": sid},
                        step=epoch,
                    )
                    comet.log_text(
                        text, step=epoch, metadata={"sid": sid, "epoch": epoch}
                    )
                    samples_logged += 1
                except Exception as e:
                    print(f"comet log_audio failed: {e}")

    stoi_mean = float(np.nanmean(stois)) if stois else float("nan")
    nisqa_mean = float(np.nanmean(nisqas)) if nisqas else float("nan")
    print(f"epoch {epoch} STOI={stoi_mean:.3f} NISQA={nisqa_mean:.3f}")
    if comet is not None:
        if not np.isnan(stoi_mean):
            comet.log_metric("val/stoi", stoi_mean, epoch=epoch)
        if not np.isnan(nisqa_mean):
            comet.log_metric("val/nisqa", nisqa_mean, epoch=epoch)
    return stoi_mean, nisqa_mean


def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.save_dir, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.lm_name)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    feat = AutoFeatureExtractor.from_pretrained(args.codec)
    codec = XcodecModel.from_pretrained(args.codec).to(device).eval()
    for p in codec.parameters():
        p.requires_grad = False
    sr = feat.sampling_rate

    rows = load_meta_rows(args.meta_path)
    train_rows, val_rows = split_rows(rows, val_size=args.val_size, seed=args.val_seed)

    train_ds = TTSDataset(
        train_rows,
        args.codes_dir,
        tokenizer,
        args.audio_vocab,
        max_text_len=args.max_text_len,
        max_audio_len=args.max_audio_len,
    )
    val_ds = TTSDataset(
        val_rows,
        args.codes_dir,
        tokenizer,
        args.audio_vocab,
        max_text_len=args.max_text_len,
        max_audio_len=args.max_audio_len,
    )
    print(f"train={len(train_ds)} val={len(val_ds)}")

    collate = partial(
        collate_fn, text_pad_id=tokenizer.pad_token_id, audio_pad_id=train_ds.pad
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate,
        pin_memory=True,
    )

    model = TTSModel(
        lm_name=args.lm_name,
        audio_vocab=args.audio_vocab,
        use_lora=not args.no_lora,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
    ).to(device)

    trainable = [p for p in model.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in trainable)
    n_total = sum(p.numel() for p in model.parameters())
    print(f"trainable params: {n_trainable / 1e6:.2f}M / {n_total / 1e6:.2f}M")

    optim = AdamW(trainable, lr=args.lr, weight_decay=0.01)
    sched = CosineAnnealingLR(
        optim, T_max=args.epochs * len(train_loader), eta_min=args.lr * 0.1
    )

    nisqa = NISQAMetric(sample_rate=sr)
    comet = setup_comet(args)

    best = -1.0
    for epoch in range(args.epochs):
        loss = train_one_epoch(
            model,
            train_loader,
            optim,
            sched,
            device,
            train_ds.pad,
            comet,
            epoch,
            args,
        )
        print(f"epoch {epoch} train_loss={loss:.4f}")
        stoi_v, nisqa_v = validate(
            model, codec, tokenizer, val_ds.rows, device, args, sr, nisqa, comet, epoch
        )
        score = nisqa_v if not np.isnan(nisqa_v) else -loss
        ckpt = {
            "model": model.state_dict(),
            "args": vars(args),
            "epoch": epoch,
            "stoi": stoi_v,
            "nisqa": nisqa_v,
        }
        torch.save(ckpt, os.path.join(args.save_dir, "last.pt"))
        if score > best:
            best = score
            torch.save(ckpt, os.path.join(args.save_dir, "best.pt"))

    if comet is not None:
        comet.end()


if __name__ == "__main__":
    main()
