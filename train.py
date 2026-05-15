import warnings

import hydra
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf, open_dict
from torch.utils.data import DataLoader

from src.datasets.collate import collate_fn
from src.datasets.data_utils import move_batch_transforms_to_device
from src.trainer import SoundStreamTrainer
from src.utils.init_utils import (
    set_random_seed,
    set_worker_seed,
    setup_saving_and_logging,
)

warnings.filterwarnings("ignore", category=UserWarning)


def maybe_download_kaggle_dataset(config):
    if not config.get("use_kagglehub", False):
        return config
    from pathlib import Path

    import kagglehub

    dataset_id = config.get("kagglehub_dataset", "a24998667/librispeech")
    partitions = list(config.get("kagglehub_partitions", []))

    if partitions:
        root = None
        for partition in partitions:
            print(f"Downloading {dataset_id}/{partition}")
            part_path = kagglehub.dataset_download(dataset_id, path=partition)
            print(f"  -> {part_path}")
            # root is the parent of the downloaded partition folder
            if root is None:
                root = str(Path(part_path).parent)
    else:
        print(f"Downloading Kaggle dataset: {dataset_id}")
        root = kagglehub.dataset_download(dataset_id)
        print(f"Path to dataset files: {root}")

    with open_dict(config):
        config.librispeech_root = root
    return config


def build_dataloaders(config, device):
    batch_transforms = instantiate(config.transforms.batch_transforms)
    if batch_transforms is not None:
        move_batch_transforms_to_device(batch_transforms, device)

    datasets = instantiate(config.datasets)
    dataloaders = {}
    for partition in config.datasets.keys():
        dataset = datasets[partition]
        batch_size = config.dataloader.batch_size if partition == "train" else 1
        dataloaders[partition] = DataLoader(
            dataset=dataset,
            batch_size=batch_size,
            num_workers=config.dataloader.get("num_workers", 0),
            pin_memory=config.dataloader.get("pin_memory", False),
            collate_fn=collate_fn,
            drop_last=(partition == "train"),
            shuffle=(partition == "train"),
            worker_init_fn=set_worker_seed,
        )
    return dataloaders, batch_transforms


@hydra.main(version_base=None, config_path="src/configs", config_name="soundstream")
def main(config):
    set_random_seed(config.trainer.seed)

    config = maybe_download_kaggle_dataset(config)

    project_config = OmegaConf.to_container(config, resolve=True)
    logger = setup_saving_and_logging(config)
    writer = instantiate(config.writer, logger, project_config)

    if config.trainer.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = config.trainer.device

    dataloaders, batch_transforms = build_dataloaders(config, device)

    model = instantiate(config.model).to(device)
    discriminator = instantiate(config.discriminator).to(device)
    logger.info(model)
    logger.info(discriminator)

    criterion = instantiate(config.loss_function).to(device)
    metrics = instantiate(config.metrics)

    gen_params = [p for p in model.parameters() if p.requires_grad]
    disc_params = [p for p in discriminator.parameters() if p.requires_grad]
    gen_optimizer = instantiate(config.gen_optimizer, params=gen_params)
    disc_optimizer = instantiate(config.disc_optimizer, params=disc_params)

    gen_scheduler = instantiate(config.gen_scheduler, optimizer=gen_optimizer)
    disc_scheduler = instantiate(config.disc_scheduler, optimizer=disc_optimizer)

    epoch_len = config.trainer.get("epoch_len")

    trainer = SoundStreamTrainer(
        model=model,
        discriminator=discriminator,
        criterion=criterion,
        metrics=metrics,
        gen_optimizer=gen_optimizer,
        disc_optimizer=disc_optimizer,
        gen_scheduler=gen_scheduler,
        disc_scheduler=disc_scheduler,
        config=config,
        device=device,
        dataloaders=dataloaders,
        epoch_len=epoch_len,
        logger=logger,
        writer=writer,
        batch_transforms=batch_transforms,
        skip_oom=config.trainer.get("skip_oom", True),
    )

    trainer.train()


if __name__ == "__main__":
    main()
