from __future__ import annotations

from typing import Any

import torch
from torch.utils.data import DataLoader

from fulbase.utils.io import as_bool


def _clip_features(features: torch.Tensor, clip_norm: float) -> torch.Tensor:
    norms = features.norm(p=2, dim=1, keepdim=True).clamp_min(1e-12)
    factors = torch.clamp(clip_norm / norms, max=1.0)
    return features * factors


@torch.no_grad()
def collect_class_prototypes(
    model: torch.nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    cfg: dict[str, Any],
) -> dict[str, torch.Tensor] | None:
    """采集客户端本地类级特征统计。

    返回 counts/sums/sumsq。每个客户端本地可裁剪并加噪，服务器端只聚合统计量。
    后续你的 DP 类原型恢复方法可直接读取 results/.../prototypes/prototypes_round_*.pt。
    """
    if not as_bool(cfg.get("collect-prototypes", False)):
        return None
    if not hasattr(model, "forward_features"):
        raise AttributeError("Model must implement forward_features(x) for prototype collection")

    num_classes = int(cfg["num-classes"])
    feature_dim = int(cfg["feature-dim"])
    clip_norm = float(cfg.get("prototype-clip-norm", 10.0))
    noise_multiplier = float(cfg.get("prototype-noise-multiplier", 0.0))

    counts = torch.zeros(num_classes, dtype=torch.float32, device=device)
    sums = torch.zeros(num_classes, feature_dim, dtype=torch.float32, device=device)
    sumsq = torch.zeros(num_classes, feature_dim, dtype=torch.float32, device=device)

    model.eval()
    for images, labels, _indices in dataloader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        feats = model.forward_features(images)
        feats = _clip_features(feats, clip_norm)
        for c in labels.unique():
            mask = labels == c
            c_int = int(c.item())
            f = feats[mask]
            counts[c_int] += f.shape[0]
            sums[c_int] += f.sum(dim=0)
            sumsq[c_int] += (f * f).sum(dim=0)

    if noise_multiplier > 0:
        # 本地高斯机制：这里是研究骨架，精确敏感度需在论文实验中按统计量定义严格推导。
        sigma = noise_multiplier * clip_norm
        sums += torch.randn_like(sums) * sigma
        sumsq += torch.randn_like(sumsq) * (sigma ** 2)
        counts += torch.randn_like(counts) * noise_multiplier
        counts = counts.clamp_min(0.0)

    return {
        "counts": counts.detach().cpu(),
        "sums": sums.detach().cpu(),
        "sumsq": sumsq.detach().cpu(),
    }


def aggregate_prototype_dicts(proto_dicts: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor] | None:
    if not proto_dicts:
        return None
    keys = ["counts", "sums", "sumsq"]
    return {k: torch.stack([p[k].float() for p in proto_dicts], dim=0).sum(dim=0) for k in keys}


def prototype_params_from_stats(stats: dict[str, torch.Tensor], min_count: int = 1) -> dict[str, torch.Tensor]:
    counts = stats["counts"].float().clamp_min(float(min_count))
    means = stats["sums"].float() / counts[:, None]
    second = stats["sumsq"].float() / counts[:, None]
    var = (second - means * means).clamp_min(1e-6)
    priors = counts / counts.sum().clamp_min(1.0)
    return {"counts": counts, "means": means, "vars": var, "priors": priors}
