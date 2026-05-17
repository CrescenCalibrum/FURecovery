from __future__ import annotations

from typing import Any, Callable

import torch
from flwr.app import ArrayRecord, ConfigRecord, Context, MetricRecord
from flwr.serverapp import Grid, ServerApp

from fulbase.core.train_eval import evaluate as eval_fn
from fulbase.data.datasets import load_centralized_test
from fulbase.models.cifar_cnn import build_model
from fulbase.strategies.research_fedavg import ResearchFedAvg
from fulbase.utils.io import create_run_dir, get_device, save_json, set_global_seed

app = ServerApp()


def _build_model_from_cfg(cfg: dict[str, Any]) -> torch.nn.Module:
    return build_model(
        name=str(cfg["model"]),
        num_classes=int(cfg["num-classes"]),
        feature_dim=int(cfg["feature-dim"]),
    )


@app.main()
def main(grid: Grid, context: Context) -> None:
    cfg = dict(context.run_config)
    set_global_seed(int(cfg["seed"]))

    run_dir, run_dir_name = create_run_dir(
        results_root=str(cfg["results-root"]),
        run_name=str(cfg["run-name"]),
        config=cfg,
    )
    print(f"\n[FUL-BASE] Run directory: {run_dir}\n")

    model = _build_model_from_cfg(cfg)
    arrays = ArrayRecord(model.state_dict())

    strategy = ResearchFedAvg(
        fraction_train=float(cfg["fraction-train"]),
        fraction_evaluate=float(cfg["fraction-evaluate"]),
    )
    strategy.set_experiment_context(run_dir, cfg)

    result = strategy.start(
        grid=grid,
        initial_arrays=arrays,
        train_config=ConfigRecord({"lr": float(cfg["learning-rate"])}),
        num_rounds=int(cfg["num-server-rounds"]),
        evaluate_fn=get_global_evaluate_fn(cfg),
    )

    final_path = run_dir / "checkpoints" / "global_final.pt"
    torch.save(result.arrays.to_torch_state_dict(), final_path)
    save_json(run_dir / "metrics" / "final_result_summary.json", {"run_dir": str(run_dir), "best_acc": strategy.best_acc})
    print(f"\n[FUL-BASE] Final model saved to: {final_path}")
    print(f"[FUL-BASE] Metrics CSV: {run_dir / 'metrics' / 'round_metrics.csv'}")
    print(f"[FUL-BASE] Prototype dir: {run_dir / 'prototypes'}\n")


def get_global_evaluate_fn(cfg: dict[str, Any]) -> Callable[[int, ArrayRecord], MetricRecord]:
    device = get_device(str(cfg.get("server-device", "auto")))
    testloader = load_centralized_test(cfg)

    def global_evaluate(server_round: int, arrays: ArrayRecord) -> MetricRecord:
        model = _build_model_from_cfg(cfg)
        model.load_state_dict(arrays.to_torch_state_dict(), strict=True)
        metrics = eval_fn(model, testloader, device)
        return MetricRecord({"accuracy": metrics["accuracy"], "loss": metrics["loss"]})

    return global_evaluate
