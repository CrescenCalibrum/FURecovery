from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset, random_split
from torchvision import datasets, transforms

from fulbase.data.partition import dirichlet_partition, iid_partition, label_histogram, shard_partition
from fulbase.utils.io import as_bool


class IndexTargetDataset(Dataset):
    """包装 Dataset，使其返回 (x, y, original_index)。

    后续做成员推断、遗忘请求、客户端级统计时可以追踪原始样本 ID。
    """

    def __init__(self, base: Dataset):
        self.base = base
        self.targets = getattr(base, "targets", None)

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, index: int):
        x, y = self.base[index]
        return x, int(y), int(index)


@lru_cache(maxsize=8)
def _load_cifar10(data_root: str, train: bool, download: bool) -> IndexTargetDataset:
    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
        ]
    )
    ds = datasets.CIFAR10(root=data_root, train=train, download=download, transform=transform)
    return IndexTargetDataset(ds)


@lru_cache(maxsize=32)
def _partition_indices_cached(
    dataset: str,
    data_root: str,
    download: bool,
    num_partitions: int,
    partitioner: str,
    alpha: float,
    seed: int,
    num_classes: int,
) -> tuple[tuple[int, ...], ...]:
    if dataset.lower() != "cifar10":
        raise ValueError("Only cifar10 is implemented in this base. Add your dataset in fulbase/data/datasets.py")
    train_ds = _load_cifar10(data_root, train=True, download=download)
    labels = train_ds.targets
    if labels is None:
        raise RuntimeError("Dataset does not expose targets")

    if partitioner == "iid":
        parts = iid_partition(labels, num_partitions, seed)
    elif partitioner == "dirichlet":
        parts = dirichlet_partition(labels, num_partitions, alpha, seed)
    elif partitioner == "shard":
        parts = shard_partition(labels, num_partitions, shards_per_client=2, seed=seed)
    else:
        raise ValueError(f"Unknown partitioner: {partitioner}")
    return tuple(tuple(p) for p in parts)


def load_partition_data(partition_id: int, num_partitions: int, cfg: dict[str, Any]):
    dataset_name = str(cfg["dataset"]).lower()
    data_root = str(cfg["data-root"])
    download = as_bool(cfg.get("download", True))
    batch_size = int(cfg["batch-size"])
    seed = int(cfg["seed"])
    val_ratio = float(cfg["val-ratio"])
    num_classes = int(cfg["num-classes"])
    partitioner = str(cfg["partitioner"])
    alpha = float(cfg["dirichlet-alpha"])

    if dataset_name != "cifar10":
        raise ValueError("Only cifar10 is implemented in this base.")
    full_train = _load_cifar10(data_root, train=True, download=download)
    parts = _partition_indices_cached(
        dataset_name, data_root, download, num_partitions, partitioner, alpha, seed, num_classes
    )
    indices = list(parts[partition_id])
    subset = Subset(full_train, indices)

    val_len = int(len(subset) * val_ratio)
    train_len = len(subset) - val_len
    generator = torch.Generator().manual_seed(seed + partition_id)
    train_subset, val_subset = random_split(subset, [train_len, val_len], generator=generator)
    trainloader = DataLoader(train_subset, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True)
    valloader = DataLoader(val_subset, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)
    hist = label_histogram(full_train.targets, indices, num_classes)
    return trainloader, valloader, {"num_examples": len(indices), "label_hist": hist}


def load_centralized_test(cfg: dict[str, Any]) -> DataLoader:
    dataset_name = str(cfg["dataset"]).lower()
    if dataset_name != "cifar10":
        raise ValueError("Only cifar10 is implemented in this base.")
    ds = _load_cifar10(str(cfg["data-root"]), train=False, download=as_bool(cfg.get("download", True)))
    return DataLoader(ds, batch_size=int(cfg.get("batch-size", 128)), shuffle=False, num_workers=2, pin_memory=True)
