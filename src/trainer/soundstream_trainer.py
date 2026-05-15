import math

import torch
from numpy import inf
from torch.nn.utils import clip_grad_norm_
from tqdm.auto import tqdm

from src.datasets.data_utils import inf_loop
from src.metrics.tracker import MetricTracker
from src.utils.io_utils import ROOT_PATH


class SoundStreamTrainer:
    def __init__(
        self,
        model,
        discriminator,
        criterion,
        metrics,
        gen_optimizer,
        disc_optimizer,
        gen_scheduler,
        disc_scheduler,
        config,
        device,
        dataloaders,
        logger,
        writer,
        epoch_len=None,
        skip_oom=True,
        batch_transforms=None,
    ):
        self.is_train = True
        self.config = config
        self.cfg_trainer = self.config.trainer
        self.device = device
        self.skip_oom = skip_oom
        self.logger = logger
        self.log_step = config.trainer.get("log_step", 50)
        self.audio_log_step = config.trainer.get("audio_log_step", 500)
        self.val_log_step = config.trainer.get("val_log_step", None)
        self.val_nisqa_step = config.trainer.get("val_nisqa_step", None)
        self.sample_rate = config.trainer.get("sample_rate", 16000)

        self.model = model
        self.discriminator = discriminator
        self.criterion = criterion
        self.gen_optimizer = gen_optimizer
        self.disc_optimizer = disc_optimizer
        self.gen_scheduler = gen_scheduler
        self.disc_scheduler = disc_scheduler
        self.batch_transforms = batch_transforms

        self.train_dataloader = dataloaders["train"]
        if epoch_len is None:
            self.epoch_len = len(self.train_dataloader)
        else:
            self.train_dataloader = inf_loop(self.train_dataloader)
            self.epoch_len = epoch_len

        self.evaluation_dataloaders = {
            k: v for k, v in dataloaders.items() if k != "train"
        }

        self._last_epoch = 0
        self.start_epoch = 1
        self.epochs = self.cfg_trainer.n_epochs

        self.save_period = self.cfg_trainer.save_period
        self.monitor = self.cfg_trainer.get("monitor", "off")
        if self.monitor == "off":
            self.mnt_mode = "off"
            self.mnt_best = 0
        else:
            self.mnt_mode, self.mnt_metric = self.monitor.split()
            assert self.mnt_mode in ["min", "max"]
            self.mnt_best = inf if self.mnt_mode == "min" else -inf
            self.early_stop = self.cfg_trainer.get("early_stop", inf)
            if self.early_stop <= 0:
                self.early_stop = inf

        self.writer = writer
        self.metrics = metrics

        loss_names = list(self.config.writer.loss_names)
        self.train_metrics = MetricTracker(
            *loss_names,
            "grad_norm_gen",
            "grad_norm_disc",
            *[m.name for m in self.metrics["train"]],
            writer=self.writer,
        )
        self.evaluation_metrics = MetricTracker(
            *loss_names,
            *[m.name for m in self.metrics["inference"]],
            writer=self.writer,
        )

        self.checkpoint_dir = (
            ROOT_PATH / config.trainer.save_dir / config.writer.run_name
        )

        if config.trainer.get("resume_from") is not None:
            resume_path = self.checkpoint_dir / config.trainer.resume_from
            self._resume_checkpoint(resume_path)
        if config.trainer.get("from_pretrained") is not None:
            self._from_pretrained(config.trainer.get("from_pretrained"))

    def train(self):
        try:
            self._train_process()
        except KeyboardInterrupt as e:
            self.logger.info("Saving model on keyboard interrupt")
            self._save_checkpoint(self._last_epoch, save_best=False)
            raise e

    def _train_process(self):
        not_improved_count = 0
        for epoch in range(self.start_epoch, self.epochs + 1):
            self._last_epoch = epoch
            result = self._train_epoch(epoch)
            logs = {"epoch": epoch}
            logs.update(result)
            for key, value in logs.items():
                self.logger.info(f"    {key:25s}: {value}")
            best, stop_process, not_improved_count = self._monitor_performance(
                logs, not_improved_count
            )
            if epoch % self.save_period == 0 or best:
                self._save_checkpoint(epoch, save_best=best, only_best=False)
            if stop_process:
                break

    def _train_epoch(self, epoch):
        self.is_train = True
        self.model.train()
        self.discriminator.train()
        self.train_metrics.reset()
        self.writer.set_step((epoch - 1) * self.epoch_len)
        self.writer.add_scalar("epoch", epoch)
        last_train_metrics = {}
        for batch_idx, batch in enumerate(
            tqdm(self.train_dataloader, desc="train", total=self.epoch_len)
        ):
            try:
                batch = self.process_batch(batch, metrics=self.train_metrics)
            except torch.cuda.OutOfMemoryError as e:
                if self.skip_oom:
                    self.logger.warning("OOM on batch. Skipping.")
                    torch.cuda.empty_cache()
                    continue
                else:
                    raise e

            if batch_idx % self.log_step == 0:
                step = (epoch - 1) * self.epoch_len + batch_idx
                self.writer.set_step(step)
                self.logger.debug(
                    "Train Epoch: {} [{}/{}] loss: {:.4f}".format(
                        epoch, batch_idx, self.epoch_len, batch["loss"].item()
                    )
                )
                self.writer.add_scalar(
                    "learning rate gen", self.gen_optimizer.param_groups[0]["lr"]
                )
                self.writer.add_scalar(
                    "learning rate disc", self.disc_optimizer.param_groups[0]["lr"]
                )
                self._log_scalars(self.train_metrics)
                last_train_metrics = self.train_metrics.result()
                self.train_metrics.reset()

            if batch_idx % self.audio_log_step == 0:
                self._log_audio_batch(batch, mode="train")

            step = (epoch - 1) * self.epoch_len + batch_idx + 1
            if (
                self.val_log_step is not None
                and batch_idx + 1 < self.epoch_len
                and step % self.val_log_step == 0
            ):
                include_nisqa = (
                    self.val_nisqa_step is not None and step % self.val_nisqa_step == 0
                )
                self._quick_val_pass(step, include_nisqa=include_nisqa)
                self.model.train()
                self.discriminator.train()
                self.is_train = True

            if batch_idx + 1 >= self.epoch_len:
                break

        logs = last_train_metrics

        for part, dataloader in self.evaluation_dataloaders.items():
            val_logs = self._evaluation_epoch(epoch, part, dataloader)
            logs.update(**{f"{part}_{name}": value for name, value in val_logs.items()})

        return logs

    def _evaluation_epoch(self, epoch, part, dataloader):
        self.is_train = False
        self.model.eval()
        self.discriminator.eval()
        self.evaluation_metrics.reset()
        last_batch = None
        with torch.no_grad():
            for batch_idx, batch in tqdm(
                enumerate(dataloader), desc=part, total=len(dataloader)
            ):
                batch = self.process_batch(batch, metrics=self.evaluation_metrics)
                last_batch = batch
            self.writer.set_step(epoch * self.epoch_len, part)
            self._log_scalars(self.evaluation_metrics)
            if last_batch is not None:
                self._log_audio_batch(last_batch, mode=part)
        return self.evaluation_metrics.result()

    @torch.no_grad()
    def _quick_val_pass(self, global_step, include_nisqa):
        val_dataloader = self.evaluation_dataloaders.get("val")
        if val_dataloader is None:
            return

        metric_funcs = [
            m for m in self.metrics["inference"] if include_nisqa or m.name != "NISQA"
        ]
        if not metric_funcs:
            return

        self.is_train = False
        self.model.eval()
        self.discriminator.eval()

        sums = {m.name: 0.0 for m in metric_funcs}
        counts = {m.name: 0 for m in metric_funcs}

        for batch in val_dataloader:
            batch = self.move_batch_to_device(batch)
            batch = self.transform_batch(batch)
            outputs = self.model(**batch)
            batch.update(outputs)
            for met in metric_funcs:
                try:
                    value = met(**batch)
                    if value is not None and not math.isnan(float(value)):
                        sums[met.name] += float(value)
                        counts[met.name] += 1
                except Exception as e:
                    self.logger.warning(f"Metric {met.name} failed in quick val: {e}")

        self.writer.set_step(global_step, "val")
        for name, count in counts.items():
            if count > 0:
                self.writer.add_scalar(name, sums[name] / count)

    def process_batch(self, batch, metrics: MetricTracker):
        batch = self.move_batch_to_device(batch)
        batch = self.transform_batch(batch)
        audio = batch["audio"]

        if self.is_train:
            outputs = self.model(**batch)
            batch.update(outputs)
            recon = batch["recon"]

            real_outputs, _ = self.discriminator(audio)
            fake_outputs_d, _ = self.discriminator(recon.detach())
            disc_losses = self.criterion.discriminator_loss(
                real_outputs, fake_outputs_d
            )

            self.disc_optimizer.zero_grad()
            disc_losses["loss_disc"].backward()
            grad_norm_disc = self._get_grad_norm(self.discriminator.parameters())
            self._clip_grad_norm(self.discriminator.parameters())
            self.disc_optimizer.step()
            if self.disc_scheduler is not None:
                self.disc_scheduler.step()

            real_outputs_g, real_features_g = self.discriminator(audio)
            fake_outputs_g, fake_features_g = self.discriminator(recon)
            gen_losses = self.criterion.generator_loss(
                audio=audio,
                recon=recon,
                real_outputs=real_outputs_g,
                fake_outputs=fake_outputs_g,
                real_features=real_features_g,
                fake_features=fake_features_g,
                commitment_loss=batch["commitment_loss"],
            )

            self.gen_optimizer.zero_grad()
            gen_losses["loss"].backward()
            grad_norm_gen = self._get_grad_norm(self.model.parameters())
            self._clip_grad_norm(self.model.parameters())
            self.gen_optimizer.step()
            if self.gen_scheduler is not None:
                self.gen_scheduler.step()

            batch.update(gen_losses)
            batch.update(disc_losses)
            metric_funcs = self.metrics["train"]

            metrics.update("grad_norm_gen", grad_norm_gen)
            metrics.update("grad_norm_disc", grad_norm_disc)
        else:
            outputs = self.model(**batch)
            batch.update(outputs)
            recon = batch["recon"]

            real_outputs_g, real_features_g = self.discriminator(audio)
            fake_outputs_g, fake_features_g = self.discriminator(recon)
            gen_losses = self.criterion.generator_loss(
                audio=audio,
                recon=recon,
                real_outputs=real_outputs_g,
                fake_outputs=fake_outputs_g,
                real_features=real_features_g,
                fake_features=fake_features_g,
                commitment_loss=batch["commitment_loss"],
            )
            disc_losses = self.criterion.discriminator_loss(
                real_outputs_g, fake_outputs_g
            )
            batch.update(gen_losses)
            batch.update(disc_losses)
            metric_funcs = self.metrics["inference"]

        for loss_name in self.config.writer.loss_names:
            if loss_name in batch and torch.is_tensor(batch[loss_name]):
                metrics.update(loss_name, batch[loss_name].item())

        for met in metric_funcs:
            try:
                value = met(**batch)
                if value is not None and not math.isnan(float(value)):
                    metrics.update(met.name, float(value))
            except Exception as e:
                self.logger.warning(f"Metric {met.name} failed: {e}")

        return batch

    def _log_audio_batch(self, batch, mode="train"):
        if self.writer is None:
            return
        audio = batch["audio"][0].detach().cpu()
        recon = batch["recon"][0].detach().cpu().clamp(-1.0, 1.0)
        self.writer.add_audio(f"audio_real_{mode}", audio, sample_rate=self.sample_rate)
        self.writer.add_audio(
            f"audio_recon_{mode}", recon, sample_rate=self.sample_rate
        )

    def _monitor_performance(self, logs, not_improved_count):
        best = False
        stop_process = False
        if self.mnt_mode != "off":
            try:
                if self.mnt_mode == "min":
                    improved = logs[self.mnt_metric] <= self.mnt_best
                elif self.mnt_mode == "max":
                    improved = logs[self.mnt_metric] >= self.mnt_best
                else:
                    improved = False
            except KeyError:
                self.logger.warning(
                    f"Metric '{self.mnt_metric}' not found, monitoring disabled."
                )
                self.mnt_mode = "off"
                improved = False
            if improved:
                self.mnt_best = logs[self.mnt_metric]
                not_improved_count = 0
                best = True
            else:
                not_improved_count += 1
            if not_improved_count >= self.early_stop:
                self.logger.info("Early stopping.")
                stop_process = True
        return best, stop_process, not_improved_count

    def move_batch_to_device(self, batch):
        for tensor_name in self.cfg_trainer.device_tensors:
            if tensor_name in batch and torch.is_tensor(batch[tensor_name]):
                batch[tensor_name] = batch[tensor_name].to(self.device)
        return batch

    def transform_batch(self, batch):
        transform_type = "train" if self.is_train else "inference"
        if self.batch_transforms is None:
            return batch
        transforms = self.batch_transforms.get(transform_type)
        if transforms is not None:
            for name in transforms.keys():
                batch[name] = transforms[name](batch[name])
        return batch

    def _clip_grad_norm(self, parameters):
        max_norm = self.config["trainer"].get("max_grad_norm", None)
        if max_norm is not None:
            clip_grad_norm_(parameters, max_norm)

    @torch.no_grad()
    def _get_grad_norm(self, parameters, norm_type=2):
        parameters = [p for p in parameters if p.grad is not None]
        if not parameters:
            return 0.0
        total = torch.norm(
            torch.stack([torch.norm(p.grad.detach(), norm_type) for p in parameters]),
            norm_type,
        )
        return total.item()

    def _log_scalars(self, metric_tracker: MetricTracker):
        if self.writer is None:
            return
        for metric_name in metric_tracker.keys():
            self.writer.add_scalar(metric_name, metric_tracker.avg(metric_name))

    def _save_checkpoint(self, epoch, save_best=False, only_best=False):
        state = {
            "arch": type(self.model).__name__,
            "epoch": epoch,
            "state_dict": self.model.state_dict(),
            "disc_state_dict": self.discriminator.state_dict(),
            "gen_optimizer": self.gen_optimizer.state_dict(),
            "disc_optimizer": self.disc_optimizer.state_dict(),
            "gen_scheduler": self.gen_scheduler.state_dict()
            if self.gen_scheduler is not None
            else None,
            "disc_scheduler": self.disc_scheduler.state_dict()
            if self.disc_scheduler is not None
            else None,
            "monitor_best": self.mnt_best,
            "config": self.config,
        }
        filename = str(self.checkpoint_dir / f"checkpoint-epoch{epoch}.pth")
        if not (only_best and save_best):
            torch.save(state, filename)
            if self.config.writer.log_checkpoints:
                self.writer.add_checkpoint(filename, str(self.checkpoint_dir.parent))
            self.logger.info(f"Saving checkpoint: {filename}")
        if save_best:
            best_path = str(self.checkpoint_dir / "model_best.pth")
            torch.save(state, best_path)
            if self.config.writer.log_checkpoints:
                self.writer.add_checkpoint(best_path, str(self.checkpoint_dir.parent))
            self.logger.info("Saving best model.")

    def _resume_checkpoint(self, resume_path):
        resume_path = str(resume_path)
        self.logger.info(f"Loading checkpoint: {resume_path}")
        checkpoint = torch.load(resume_path, self.device, weights_only=False)
        self.start_epoch = checkpoint["epoch"] + 1
        self.mnt_best = checkpoint["monitor_best"]
        self.model.load_state_dict(checkpoint["state_dict"])
        self.discriminator.load_state_dict(checkpoint["disc_state_dict"])
        self.gen_optimizer.load_state_dict(checkpoint["gen_optimizer"])
        self.disc_optimizer.load_state_dict(checkpoint["disc_optimizer"])
        if (
            checkpoint.get("gen_scheduler") is not None
            and self.gen_scheduler is not None
        ):
            self.gen_scheduler.load_state_dict(checkpoint["gen_scheduler"])
        if (
            checkpoint.get("disc_scheduler") is not None
            and self.disc_scheduler is not None
        ):
            self.disc_scheduler.load_state_dict(checkpoint["disc_scheduler"])

    def _from_pretrained(self, pretrained_path):
        pretrained_path = str(pretrained_path)
        self.logger.info(f"Loading pretrained weights: {pretrained_path}")
        checkpoint = torch.load(pretrained_path, self.device, weights_only=False)
        if "state_dict" in checkpoint:
            self.model.load_state_dict(checkpoint["state_dict"])
            if "disc_state_dict" in checkpoint:
                self.discriminator.load_state_dict(checkpoint["disc_state_dict"])
        else:
            self.model.load_state_dict(checkpoint)
