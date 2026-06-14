""" Configuration used for the model """
from dataclasses import dataclass
from pathlib import Path
import torch.optim as optim
import torch.nn as nn

cwd = Path(__file__).resolve().parent
@dataclass
class Config:
    # training
    threads: int | None = 4  # None to disable
    cudnn_bench: bool = False
    lr: float = 1e-4
    weight_decay: float = 1e-2
    optimizer = optim.AdamW
    criterion = nn.CrossEntropyLoss
    scheduler = None # None to disable it
    grad_clip: float = 1.0
    num_epochs: int = 100
    batch_size: int = 64
    num_workers: int = 4 # if 0 will disable prefetch factor
    prefetch_factor: int = 4
    device: str = "cuda"
    half_p: bool = False

    batch_norm: bool = True
    hydra: bool = True

    # wandb
    wb: bool = True
    project_name: str = "Hydra"

    # others
    dataset_name: str = ["cifar100", "stanford_dogs"][0]
    cwd: Path = cwd
    modelDir: Path = cwd / "weights"

config = Config()

if __name__ == "__main__":
    from pprint import pprint
    pprint(config.__dict__)