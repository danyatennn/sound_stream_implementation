import os
import tempfile

import numpy as np

from src.metrics.base_metric import BaseMetric


class STOIMetric(BaseMetric):
    def __init__(self, sample_rate=16000, extended=False, *args, **kwargs):
        super().__init__(*args, **kwargs)
        from pystoi import stoi as stoi_fn

        self.stoi_fn = stoi_fn
        self.sample_rate = sample_rate
        self.extended = extended

    def __call__(self, audio, recon, **batch):
        ref = audio.detach().cpu().numpy()
        deg = recon.detach().cpu().numpy()
        if ref.ndim == 3:
            ref = ref[:, 0, :]
            deg = deg[:, 0, :]
        scores = []
        for r, d in zip(ref, deg):
            length = min(len(r), len(d))
            r = r[:length]
            d = d[:length]
            try:
                score = self.stoi_fn(r, d, self.sample_rate, extended=self.extended)
                scores.append(float(score))
            except Exception:
                continue
        if not scores:
            return 0.0
        return float(np.mean(scores))


class NISQAMetric(BaseMetric):
    _MODEL_URL = "https://github.com/gabrielmittag/NISQA/raw/master/weights/nisqa.tar"
    _MODEL_CACHE = os.path.join(os.path.expanduser("~"), ".cache", "nisqa", "nisqa.tar")

    def __init__(
        self, sample_rate=16000, model_path=None, every_n_calls=1, *args, **kwargs
    ):
        super().__init__(*args, **kwargs)
        self.sample_rate = sample_rate
        self.every_n_calls = every_n_calls
        self.call_count = 0
        self._model = None
        self.model_path = model_path or self._ensure_model()
        self._init_model()

    def _ensure_model(self):
        if os.path.exists(self._MODEL_CACHE):
            return self._MODEL_CACHE
        try:
            import urllib.request

            os.makedirs(os.path.dirname(self._MODEL_CACHE), exist_ok=True)
            print(f"Downloading NISQA model weights to {self._MODEL_CACHE} ...")
            urllib.request.urlretrieve(self._MODEL_URL, self._MODEL_CACHE)
            print(f"NISQA model saved to {self._MODEL_CACHE}")
            return self._MODEL_CACHE
        except Exception as e:
            print(
                f"NISQA: failed to download model ({e}), metric will not be computed."
            )
            return None

    def _init_model(self):
        if self.model_path is None:
            return
        try:
            import soundfile as sf
            from nisqa.NISQA_model import nisqaModel

            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
                dummy_path = f.name
            sf.write(
                dummy_path,
                np.zeros(self.sample_rate, dtype=np.float32),
                self.sample_rate,
            )
            args = {
                "mode": "predict_file",
                "pretrained_model": self.model_path,
                "deg": dummy_path,
                "data_dir": None,
                "output_dir": None,
                "csv_file": None,
                "csv_deg": None,
                "num_workers": 0,
                "bs": 1,
                "ms_channel": None,
                "tr_bs_val": 1,
                "tr_num_workers": 0,
            }
            self._model = nisqaModel(args)
            os.unlink(dummy_path)
            print("NISQA model initialized successfully.")
        except Exception as e:
            import traceback

            print(f"Failed to initialize NISQA model: {e}")
            traceback.print_exc()
            self._model = None

    def _predict_file(self, path):
        if self._model is None:
            return None
        try:
            self._model.args["deg"] = path
            self._model._loadDatasetsFile()
            df = self._model.predict()
            if df is None or len(df) == 0:
                return None
            return float(df["mos_pred"].values[0])
        except Exception as e:
            import traceback

            print(f"NISQA _predict_file failed: {e}")
            traceback.print_exc()
            return None

    def __call__(self, recon, **batch):
        self.call_count += 1
        if self.call_count % self.every_n_calls != 0:
            return float("nan")
        if self._model is None:
            return float("nan")

        import soundfile as sf

        audio = recon.detach().cpu().clamp(-1.0, 1.0).numpy()
        if audio.ndim == 3:
            audio = audio[:, 0, :]
        if not np.isfinite(audio).all():
            return float("nan")
        scores = []
        with tempfile.TemporaryDirectory() as tmp:
            for i, a in enumerate(audio):
                path = os.path.join(tmp, f"out_{i}.wav")
                sf.write(path, a.astype(np.float32), self.sample_rate)
                score = self._predict_file(path)
                if score is not None:
                    scores.append(score)
        if not scores:
            return float("nan")
        return float(np.mean(scores))


class CodebookPerplexity(BaseMetric):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def __call__(self, code_counts, **batch):
        counts = code_counts.detach().float()
        total = counts.sum(dim=-1, keepdim=True).clamp(min=1.0)
        probs = counts / total
        probs = probs.clamp(min=1e-10)
        entropy = -(probs * probs.log()).sum(dim=-1)
        perplexity = entropy.exp()
        return float(perplexity.mean().item())
