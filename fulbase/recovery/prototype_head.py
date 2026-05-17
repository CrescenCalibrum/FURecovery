from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn


def load_latest_prototypes(run_dir: str | Path) -> dict[str, Any]:
    proto_dir = Path(run_dir) / "prototypes"
    files = sorted(proto_dir.glob("prototypes_round_*.pt"))
    if not files:
        raise FileNotFoundError(f"No prototype files found in {proto_dir}")
    return torch.load(files[-1], map_location="cpu")


def build_lda_head_from_prototypes(proto_obj: dict[str, Any], eps: float = 1e-4) -> nn.Linear:
    """基于聚合类原型构造 LDA 分类头。

    这是后续“DP 类原型驱动恢复”的落点。当前函数已经可用：
    - proto_obj 可直接来自 results/.../prototypes/prototypes_round_XXX.pt；
    - 返回 nn.Linear，后续可以替换 model.classifier。
    """
    params = proto_obj["params"]
    means = params["means"].float()
    vars_ = params["vars"].float()
    priors = params["priors"].float().clamp_min(1e-12)
    shared_var = vars_.mean(dim=0).clamp_min(eps)
    inv_var = 1.0 / shared_var

    weights = means * inv_var[None, :]
    bias = -0.5 * (means * means * inv_var[None, :]).sum(dim=1) + torch.log(priors)
    head = nn.Linear(means.shape[1], means.shape[0])
    with torch.no_grad():
        head.weight.copy_(weights)
        head.bias.copy_(bias)
    return head
