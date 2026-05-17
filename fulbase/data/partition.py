from __future__ import annotations

from collections import defaultdict
from typing import Sequence

import numpy as np


def iid_partition(labels: Sequence[int], num_clients: int, seed: int) -> list[list[int]]:
    rng = np.random.default_rng(seed)
    indices = np.arange(len(labels))
    rng.shuffle(indices)
    splits = np.array_split(indices, num_clients)
    return [split.astype(int).tolist() for split in splits]


def shard_partition(labels: Sequence[int], num_clients: int, shards_per_client: int, seed: int) -> list[list[int]]:
    """经典 pathological non-IID：按标签排序后切 shard，再分配给客户端。"""
    rng = np.random.default_rng(seed)
    labels_arr = np.asarray(labels)
    sorted_indices = np.argsort(labels_arr)
    total_shards = num_clients * shards_per_client
    shards = np.array_split(sorted_indices, total_shards)
    shard_ids = np.arange(total_shards)
    rng.shuffle(shard_ids)
    parts: list[list[int]] = [[] for _ in range(num_clients)]
    for cid in range(num_clients):
        chosen = shard_ids[cid * shards_per_client : (cid + 1) * shards_per_client]
        for sid in chosen:
            parts[cid].extend(shards[sid].astype(int).tolist())
    return parts


def dirichlet_partition(
    labels: Sequence[int],
    num_clients: int,
    alpha: float,
    seed: int,
    min_size: int = 10,
) -> list[list[int]]:
    """按类别做 Dirichlet non-IID 划分。

    alpha 越小，客户端标签分布越偏。
    """
    rng = np.random.default_rng(seed)
    labels_arr = np.asarray(labels)
    num_classes = int(labels_arr.max()) + 1

    for _ in range(100):
        parts = [[] for _ in range(num_clients)]
        for c in range(num_classes):
            idx_c = np.where(labels_arr == c)[0]
            rng.shuffle(idx_c)
            proportions = rng.dirichlet(np.repeat(alpha, num_clients))
            # 避免某些客户端长期过空
            proportions = np.array(
                [p * (len(parts[i]) < len(labels_arr) / num_clients * 2) for i, p in enumerate(proportions)]
            )
            proportions = proportions / proportions.sum()
            split_points = (np.cumsum(proportions)[:-1] * len(idx_c)).astype(int)
            for i, split in enumerate(np.split(idx_c, split_points)):
                parts[i].extend(split.astype(int).tolist())
        sizes = [len(p) for p in parts]
        if min(sizes) >= min_size:
            for p in parts:
                rng.shuffle(p)
            return parts
    raise RuntimeError("Failed to create Dirichlet partitions with sufficient min_size")


def label_histogram(labels: Sequence[int], indices: Sequence[int], num_classes: int) -> list[int]:
    hist = [0 for _ in range(num_classes)]
    for idx in indices:
        hist[int(labels[idx])] += 1
    return hist
