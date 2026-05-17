from __future__ import annotations

from typing import Any

import torch

from fulbase.utils.io import as_bool


def marker_regularization_loss(model, device: torch.device, client_id: int, cfg: dict[str, Any]) -> torch.Tensor:
    """结构化标记损失预留接口。

    当前统一底座默认返回 0，不影响 FedAvg。后续你可以在这里实现：
    1. 输入空间 trigger marker；
    2. 特征空间 center marker；
    3. 组内 margin loss 和组间 center distance loss。
    """
    if not as_bool(cfg.get("marker-enable", False)) or float(cfg.get("marker-weight", 0.0)) <= 0:
        return torch.tensor(0.0, device=device)
    # TODO: 在 verification/marker_bank.py 中生成 marker，再在这里计算约束项。
    return torch.tensor(0.0, device=device)
