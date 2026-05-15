# SoundStream — Neural Audio Codec

PyTorch implementation of [SoundStream: An End-to-End Neural Audio Codec](https://arxiv.org/abs/2107.03312) trained on LibriSpeech at 16 kHz / 6 kbps

The project also contains:

- a small **codec language model TTS** that conditions [SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M) on text and autoregressively generates the first [XCodec](https://huggingface.co/hf-audio/xcodec-hubert-librispeech) codebook on LJSpeech. See [`bonus/README.md`](bonus/README.md).

A ready-to-run Colab demo is in [`demo.ipynb`](demo.ipynb)

---

## Table of Contents

- [Installation](#installation)
- [Demo](#demo)
- [How to Reproduce the Model](#how-to-reproduce-the-model)
- [Inference](#inference)
- [Quantitative / Qualitative Analysis](#quantitative--qualitative-analysis)
- [Bonus Tasks](#bonus-tasks)
- [What Worked and What Didn't](#what-worked-and-what-didnt)
- [Major Challenges](#major-challenges)
- [Credits](#credits)

---

## Installation

```bash
# clone
git clone https://github.com/danyatennn/sound_stream.git
cd sound_stream

# create env
python3 -m venv .venv && source .venv/bin/activate

# install
pip install -r requirements.txt
```

## Demo

The fastest way to see the codec in action is the Colab notebook [`demo.ipynb`](demo.ipynb). It:

1. clones this repo
2. installs the dependencies
3. downloads the pretrained checkpoint
4. takes any URL pointing to a `.wav` / `.flac` file (you can add your audio), runs it through the codec, and plays the original and reconstructed audio side by side

A user only needs to paste a URL and run the cells

---

## How to Reproduce the Model

The released checkpoint `saved/soundstream-16k-6kbps/model_best.pth` was trained using the LibriSpeech `train-clean-100` partition.

### 1. Get the data

The training script expects LibriSpeech to be available locally.

**Local download.** Get [LibriSpeech](https://www.openslr.org/12/) `train-clean-100` and `test-clean`. Point `librispeech_root` at the parent folder (which should contain `train-clean-100/`, `test-clean/`).

```bash
export LIBRISPEECH_ROOT=/path/to/LibriSpeech
```
### 2. Launch training

The full SoundStream training:

```bash
export COMET_API_KEY="your-key-here"
python train.py \
  librispeech_root=$LIBRISPEECH_ROOT \
  trainer.n_epochs=5 \
  trainer.epoch_len=10000
```

- **logging**: metrics, NISQA + STOI on val, audio samples every 500 steps to Comet ML (`writer: cometml`). Set `COMET_API_KEY` to enable.

### 3. Checkpoints

Checkpoints go to `saved/<run-name>/`. The best model (by `val_STOI`) is kept as `model_best.pth` 

Restart from a checkpoint with `trainer.resume_from=saved/.../model_best.pth`.

---

## Inference

After training (or after downloading the checkpoint via the demo notebook):

```bash
python inference.py \
  dataset_root=/path/to/your/audio/folder \
  inferencer.from_pretrained=saved/soundstream-16k-6kbps/model_best.pth
```

The script recursively scans `dataset_root` for `.wav` and `.flac` files, reports STOI and NISQA aggregates.

---

## Quantitative / Qualitative Analysis

- `quantitative_analysis.py` — computes signal-level statistics (RMS, Spectral Centroid, Energy 0–4 kHz, Energy 4–8 kHz, ZCR, Kurtosis, MCD) on every reconstructed file vs the reference, creates a CSV and optionally logs the table to Comet ML
- `qualitative_analysis.py` — produces spectrogram comparisons for inspection

Run them after `inference.py` populates `data/saved/...`.

---

## Codec LM TTS

See [`bonus/README.md`](bonus/README.md) for the full pipeline:

1. `extract_codes.py` — encode LJSpeech with XCodec, save first-codebook indices
2. `train.py` — fine-tune SmolLM2-135M with a new audio embedding + LM head over the codebook vocabulary backbone is frozen
3. `generate.py` / `demo.py` — synthesize and decode back through Encodec
4. `evaluate.py` — STOI + NISQA on a held-out slice


## Credits

Based on the [pytorch_project_template](https://github.com/Blinorot/pytorch_project_template) by Blinorot.
SoundStream architecture from [Zeghidour et al., 2021](https://arxiv.org/abs/2107.03312).
XCodec checkpoint: [`hf-audio/xcodec-hubert-librispeech`](https://huggingface.co/hf-audio/xcodec-hubert-librispeech).
SmolLM2 backbone: [`HuggingFaceTB/SmolLM2-135M`](https://huggingface.co/HuggingFaceTB/SmolLM2-135M).

## License

[![License](https://img.shields.io/badge/license-MIT-blue.svg)](/LICENSE)
