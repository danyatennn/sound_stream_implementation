import logging
import warnings

import hydra
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf, open_dict
from torch.utils.data import DataLoader

from src.datasets.collate import collate_fn
from src.trainer import SoundStreamInferencer
from src.utils.init_utils import generate_id, set_random_seed, set_worker_seed
from src.utils.io_utils import ROOT_PATH

warnings.filterwarnings("ignore", category=UserWarning)


def build_dataloaders(config):
    datasets = instantiate(config.datasets)
    dataloaders = {}
    for partition in config.datasets.keys():
        dataset = datasets[partition]
        dataloaders[partition] = DataLoader(
            dataset=dataset,
            batch_size=1,
            num_workers=config.dataloader.get("num_workers", 0),
            pin_memory=config.dataloader.get("pin_memory", False),
            collate_fn=collate_fn,
            shuffle=False,
            worker_init_fn=set_worker_seed,
        )
    return dataloaders


@hydra.main(
    version_base=None, config_path="src/configs", config_name="inference_soundstream"
)
def main(config):
    set_random_seed(config.inferencer.seed)

    if config.inferencer.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = config.inferencer.device

    dataloaders = build_dataloaders(config)

    model = instantiate(config.model).to(device)
    print(model)

    metrics = instantiate(config.metrics)

    save_path = ROOT_PATH / "data" / "saved" / config.inferencer.save_path
    save_path.mkdir(exist_ok=True, parents=True)

    writer = None
    if config.get("writer") is not None:
        with open_dict(config):
            config.writer.run_id = generate_id(length=config.writer.get("id_length", 8))
        project_config = OmegaConf.to_container(config, resolve=True)
        logger = logging.getLogger("inference")
        logger.setLevel(logging.INFO)
        writer = instantiate(config.writer, logger, project_config)

    inferencer = SoundStreamInferencer(
        model=model,
        config=config,
        device=device,
        dataloaders=dataloaders,
        batch_transforms=None,
        save_path=save_path,
        metrics=metrics,
        skip_model_load=False,
        writer=writer,
    )

    logs = inferencer.run_inference()
    for part in logs.keys():
        if writer is not None:
            writer.set_step(0, mode=part)
        for key, value in logs[part].items():
            print(f"    {part}_{key:25s}: {value}")
            if writer is not None:
                writer.add_scalar(key, value)

    print(f"\nReconstructed audio saved to: {save_path}")


if __name__ == "__main__":
    main()
