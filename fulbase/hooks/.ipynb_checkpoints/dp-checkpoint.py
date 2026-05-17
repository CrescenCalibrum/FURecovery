from __future__ import annotations

from typing import Any

from fulbase.utils.io import as_bool


def make_private_if_needed(model, optimizer, trainloader, cfg: dict[str, Any]):
    """可选 DP-SGD 钩子。

    默认关闭。开启方式：
      flwr run . --run-config "dp-sgd-enable=true dp-noise-multiplier=1.0 dp-max-grad-norm=1.0"

    注意：这是客户端本地 DP-SGD 的接口预留。严格论文实验中，需要进一步统一
    采样率、轮次级隐私会计和多轮客户端参与频率。
    """
    if not as_bool(cfg.get("dp-sgd-enable", False)):
        return model, optimizer, trainloader, None
    try:
        from opacus import PrivacyEngine
    except ImportError as exc:
        raise ImportError("dp-sgd-enable=true requires opacus. Install with `pip install opacus`.") from exc

    privacy_engine = PrivacyEngine()
    model, optimizer, trainloader = privacy_engine.make_private(
        module=model,
        optimizer=optimizer,
        data_loader=trainloader,
        noise_multiplier=float(cfg["dp-noise-multiplier"]),
        max_grad_norm=float(cfg["dp-max-grad-norm"]),
    )
    return model, optimizer, trainloader, privacy_engine


def safe_get_epsilon(privacy_engine, target_delta: float) -> float:
    if privacy_engine is None:
        return -1.0
    try:
        return float(privacy_engine.get_epsilon(delta=target_delta))
    except Exception:
        return -1.0
