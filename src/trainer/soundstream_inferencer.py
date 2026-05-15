import math

import torch
from tqdm.auto import tqdm

from src.metrics.tracker import MetricTracker


class SoundStreamInferencer:
    def __init__(
        self,
        model,
        config,
        device,
        dataloaders,
        save_path=None,
        metrics=None,
        batch_transforms=None,
        skip_model_load=False,
        writer=None,
    ):
        assert (
            skip_model_load or config.inferencer.get("from_pretrained") is not None
        ), "Provide checkpoint or set skip_model_load=True"

        self.config = config
        self.cfg_trainer = self.config.inferencer
        self.device = device
        self.model = model
        self.batch_transforms = batch_transforms
        self.evaluation_dataloaders = {k: v for k, v in dataloaders.items()}
        self.save_path = save_path
        self.metrics = metrics
        self.writer = writer
        self.sample_rate = config.inferencer.get("sample_rate", 16000)
        self.audio_log_count = config.inferencer.get("audio_log_count", 10)

        if self.metrics is not None:
            self.evaluation_metrics = MetricTracker(
                *[m.name for m in self.metrics["inference"]], writer=None
            )
        else:
            self.evaluation_metrics = None

        if not skip_model_load:
            self._from_pretrained(config.inferencer.from_pretrained)

    def _from_pretrained(self, path):
        path = str(path)
        print(f"Loading pretrained weights: {path}")
        checkpoint = torch.load(path, self.device, weights_only=False)
        if "state_dict" in checkpoint:
            self.model.load_state_dict(checkpoint["state_dict"])
        else:
            self.model.load_state_dict(checkpoint)

    def move_batch_to_device(self, batch):
        for tensor_name in self.cfg_trainer.device_tensors:
            if tensor_name in batch and torch.is_tensor(batch[tensor_name]):
                batch[tensor_name] = batch[tensor_name].to(self.device)
        return batch

    def transform_batch(self, batch):
        if self.batch_transforms is None:
            return batch
        transforms = self.batch_transforms.get("inference")
        if transforms is not None:
            for name in transforms.keys():
                batch[name] = transforms[name](batch[name])
        return batch

    def run_inference(self):
        results = {}
        for part, dataloader in self.evaluation_dataloaders.items():
            results[part] = self._inference_part(part, dataloader)
        return results

    def _inference_part(self, part, dataloader):
        self.model.eval()
        if self.evaluation_metrics is not None:
            self.evaluation_metrics.reset()

        if self.save_path is not None:
            (self.save_path / part).mkdir(exist_ok=True, parents=True)

        with torch.no_grad():
            for batch_idx, batch in tqdm(
                enumerate(dataloader), desc=part, total=len(dataloader)
            ):
                batch = self.move_batch_to_device(batch)
                batch = self.transform_batch(batch)
                outputs = self.model(**batch)
                batch.update(outputs)

                if self.evaluation_metrics is not None:
                    for met in self.metrics["inference"]:
                        try:
                            value = met(**batch)
                            if value is not None and not math.isnan(float(value)):
                                self.evaluation_metrics.update(met.name, float(value))
                        except Exception as e:
                            print(f"Metric {met.name} failed: {e}")

                if self.writer is not None and batch_idx < self.audio_log_count:
                    self.writer.set_step(batch_idx, mode=part)
                    audio = batch["audio"][0].detach().cpu()
                    recon = batch["recon"][0].detach().cpu().clamp(-1.0, 1.0)
                    self.writer.add_audio(
                        f"audio_real_{batch_idx}", audio, sample_rate=self.sample_rate
                    )
                    self.writer.add_audio(
                        f"audio_recon_{batch_idx}", recon, sample_rate=self.sample_rate
                    )

                if self.save_path is not None:
                    self._save_outputs(batch, batch_idx, part)

        if self.evaluation_metrics is None:
            return {}
        return self.evaluation_metrics.result()

    def _save_outputs(self, batch, batch_idx, part):
        import soundfile as sf

        recon = batch["recon"].detach().cpu().clamp(-1.0, 1.0).numpy()
        for i in range(recon.shape[0]):
            path = self.save_path / part / f"recon_{batch_idx:06d}_{i}.wav"
            sf.write(str(path), recon[i, 0], self.config.inferencer.sample_rate)
