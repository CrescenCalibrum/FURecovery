from __future__ import annotations

import json
import os
import random
import shutil
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y", "on"}
    return False


def get_device(device_str: str | None) -> torch.device:
    if device_str and device_str.startswith("cuda") and torch.cuda.is_available():
        return torch.device(device_str)
    if torch.cuda.is_available() and (device_str is None or device_str == "auto"):
        return torch.device("cuda:0")
    return torch.device("cpu")


def create_run_dir(results_root: str, run_name: str, config: Mapping[str, Any]) -> tuple[Path, str]:
    root = Path(results_root).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir_name = f"{timestamp}_{run_name}"
    run_dir = root / run_dir_name
    (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    (run_dir / "prototypes").mkdir(parents=True, exist_ok=True)
    (run_dir / "metrics").mkdir(parents=True, exist_ok=True)
    (run_dir / "audit").mkdir(parents=True, exist_ok=True)
    (run_dir / "logs").mkdir(parents=True, exist_ok=True)

    save_json(run_dir / "config.json", dict(config))
    latest = root / "latest"
    try:
        if latest.is_symlink() or latest.exists():
            if latest.is_dir() and not latest.is_symlink():
                shutil.rmtree(latest)
            else:
                latest.unlink()
        os.symlink(run_dir, latest)
    except OSError:
        # 某些文件系统不支持软链接，退化为写 latest.txt
        (root / "latest.txt").write_text(str(run_dir), encoding="utf-8")
    return run_dir, run_dir_name


def save_json(path: str | Path, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=str)


def append_jsonl(path: str | Path, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False, default=str) + "\n")


def now_time() -> float:
    return time.time()
