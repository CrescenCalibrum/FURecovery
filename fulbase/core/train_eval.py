from __future__ import annotations

from typing import Any

import torch
from torch import nn

from fulbase.hooks.dp import make_private_if_needed, safe_get_epsilon
from fulbase.hooks.marker import marker_regularization_loss


def train_one_client(
    model: nn.Module,
    trainloader,
    device: torch.device,
    cfg: dict[str, Any],
    client_id: int,
) -> dict[str, float]:
    model.to(device)
    criterion = nn.CrossEntropyLoss().to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=float(cfg["learning-rate"]), momentum=0.9, weight_decay=5e-4)
    model, optimizer, trainloader, privacy_engine = make_private_if_needed(model, optimizer, trainloader, cfg)
    epochs = int(cfg["local-epochs"])

    model.train()
    total_loss = 0.0
    total_correct = 0
    total_seen = 0
    for _ in range(epochs):
        for images, labels, _indices in trainloader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            loss = loss + float(cfg.get("marker-weight", 0.0)) * marker_regularization_loss(model, device, client_id, cfg)
            loss.backward()
            optimizer.step()

            total_loss += float(loss.item()) * labels.size(0)
            total_correct += int((logits.argmax(dim=1) == labels).sum().item())
            total_seen += int(labels.size(0))

    epsilon = safe_get_epsilon(privacy_engine, float(cfg.get("dp-target-delta", 1e-5)))
    return {
        "train_loss": total_loss / max(total_seen, 1),
        "train_acc": total_correct / max(total_seen, 1),
        "epsilon": epsilon,
    }


@torch.no_grad()
def evaluate(model: nn.Module, dataloader, device: torch.device) -> dict[str, float]:
    model.to(device)
    model.eval()
    criterion = nn.CrossEntropyLoss().to(device)
    total_loss = 0.0
    total_correct = 0
    total_seen = 0
    for images, labels, _indices in dataloader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        logits = model(images)
        loss = criterion(logits, labels)
        total_loss += float(loss.item()) * labels.size(0)
        total_correct += int((logits.argmax(dim=1) == labels).sum().item())
        total_seen += int(labels.size(0))
    return {
        "loss": total_loss / max(total_seen, 1),
        "accuracy": total_correct / max(total_seen, 1),
    }
