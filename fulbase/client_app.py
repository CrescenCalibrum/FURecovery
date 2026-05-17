from __future__ import annotations

from typing import Any

import torch
from flwr.app import ArrayRecord, Context, Message, MetricRecord, RecordDict
from flwr.clientapp import ClientApp

from fulbase.core.train_eval import evaluate as eval_fn
from fulbase.core.train_eval import train_one_client
from fulbase.data.datasets import load_partition_data
from fulbase.hooks.prototype import collect_class_prototypes
from fulbase.models.cifar_cnn import build_model
from fulbase.utils.io import get_device, set_global_seed

app = ClientApp()


def _cfg_from_context(context: Context) -> dict[str, Any]:
    return dict(context.run_config)


def _build_model_from_cfg(cfg: dict[str, Any]) -> torch.nn.Module:
    return build_model(
        name=str(cfg["model"]),
        num_classes=int(cfg["num-classes"]),
        feature_dim=int(cfg["feature-dim"]),
    )


@app.train()
def train(msg: Message, context: Context) -> Message:
    """客户端本地训练入口。

    返回：
    - arrays: 更新后的模型参数，供 FedAvg 聚合；
    - metrics: train_loss/train_acc/num-examples 等；
    - proto_arrays: 可选类原型统计，ResearchFedAvg 会额外聚合并保存。
    """
    cfg = _cfg_from_context(context)
    partition_id = int(context.node_config["partition-id"])
    num_partitions = int(context.node_config["num-partitions"])
    set_global_seed(int(cfg["seed"]) + partition_id)

    device = get_device(str(cfg.get("client-device", "auto")))
    model = _build_model_from_cfg(cfg)
    model.load_state_dict(msg.content["arrays"].to_torch_state_dict(), strict=True)
    model.to(device)

    trainloader, _valloader, info = load_partition_data(partition_id, num_partitions, cfg)
    metrics = train_one_client(model, trainloader, device, cfg, client_id=partition_id)
    metrics.update(
        {
            "num-examples": len(trainloader.dataset),
            "client_id": partition_id,
            "label_hist_entropy": _hist_entropy(info["label_hist"]),
        }
    )

    content = RecordDict(
        {
            "arrays": ArrayRecord(model.state_dict()),
            "metrics": MetricRecord(metrics),
        }
    )

    proto = collect_class_prototypes(model, trainloader, device, cfg)
    if proto is not None:
        content["proto_arrays"] = ArrayRecord(proto)

    return Message(content=content, reply_to=msg)


@app.evaluate()
def evaluate(msg: Message, context: Context) -> Message:
    cfg = _cfg_from_context(context)
    partition_id = int(context.node_config["partition-id"])
    num_partitions = int(context.node_config["num-partitions"])
    set_global_seed(int(cfg["seed"]) + partition_id)

    device = get_device(str(cfg.get("client-device", "auto")))
    model = _build_model_from_cfg(cfg)
    model.load_state_dict(msg.content["arrays"].to_torch_state_dict(), strict=True)
    model.to(device)

    _trainloader, valloader, info = load_partition_data(partition_id, num_partitions, cfg)
    metrics = eval_fn(model, valloader, device)
    metrics = {
        "eval_loss": metrics["loss"],
        "eval_acc": metrics["accuracy"],
        "num-examples": len(valloader.dataset),
        "client_id": partition_id,
        "label_hist_entropy": _hist_entropy(info["label_hist"]),
    }
    return Message(content=RecordDict({"metrics": MetricRecord(metrics)}), reply_to=msg)


def _hist_entropy(hist: list[int]) -> float:
    import math

    total = sum(hist)
    if total <= 0:
        return 0.0
    ent = 0.0
    for v in hist:
        if v > 0:
            p = v / total
            ent -= p * math.log(p + 1e-12)
    return float(ent)
