from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import torch


class UnlearningOperator(ABC):
    """联邦遗忘算子统一接口。

    后续你可以实现：
    - RetrainOperator：删除目标客户端/类别后重训，作为 gold reference；
    - FineTuneOperator：保留客户端短轮微调；
    - FedEraserStyleOperator：历史更新校正；
    - YourOperator：你自己的遗忘算子。
    """

    name: str = "base"

    @abstractmethod
    def run(self, checkpoint_path: Path, request: dict[str, Any], cfg: dict[str, Any]) -> Path:
        """输入原模型 checkpoint 和遗忘请求，输出遗忘后模型路径。"""


class IdentityUnlearning(UnlearningOperator):
    name = "none"

    def run(self, checkpoint_path: Path, request: dict[str, Any], cfg: dict[str, Any]) -> Path:
        return checkpoint_path


def build_unlearning_operator(name: str) -> UnlearningOperator:
    name = name.lower()
    if name in {"none", "identity"}:
        return IdentityUnlearning()
    raise NotImplementedError(f"Unlearning operator '{name}' is not implemented yet.")
