from __future__ import annotations

import csv
import io
import time
from logging import INFO
from pathlib import Path
from typing import Callable, Iterable, Optional

import torch
from flwr.app import ArrayRecord, ConfigRecord, Message, MetricRecord, RecordDict
from flwr.common import log
from flwr.serverapp import Grid
from flwr.serverapp.strategy import FedAvg, Result
from flwr.serverapp.strategy.strategy_utils import aggregate_arrayrecords
from flwr.serverapp.strategy.strategy_utils import log_strategy_start_info

from fulbase.hooks.prototype import aggregate_prototype_dicts, prototype_params_from_stats
from fulbase.utils.io import append_jsonl, as_bool, save_json


class ResearchFedAvg(FedAvg):
    """面向实验研究的 FedAvg。

    相比内置 FedAvg 增加：
    1. 每轮保存全局 checkpoint；
    2. 每轮保存 client/server 聚合指标到 metrics.jsonl 和 metrics.csv；
    3. 额外聚合客户端上传的 proto_arrays，保存 DP 类原型统计；
    4. 为后续遗忘算子替换保留接口。
    """

    def set_experiment_context(self, save_path: Path, run_config: dict) -> None:
        self.save_path = Path(save_path)
        self.run_config = dict(run_config)
        self.best_acc = -1.0
        self.metrics_csv = self.save_path / "metrics" / "round_metrics.csv"
        if not self.metrics_csv.exists():
            with self.metrics_csv.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(
                    f,
                    fieldnames=[
                        "round",
                        "train_loss",
                        "train_acc",
                        "eval_loss_client",
                        "eval_acc_client",
                        "server_loss",
                        "server_acc",
                        "epsilon",
                        "elapsed_sec",
                    ],
                )
                writer.writeheader()

    def aggregate_train(self, server_round: int, replies: Iterable[Message]):
        """Aggregate model arrays/metrics while allowing extra prototype records.

        Flower built-in FedAvg validates that each training reply contains exactly
        one ArrayRecord. Our clients optionally return a second ArrayRecord named
        ``proto_arrays`` for class-prototype statistics, so calling
        ``super().aggregate_train`` directly would fail validation.

        We therefore validate/filter manually for FedAvg aggregation and aggregate
        ``proto_arrays`` separately.
        """
        replies = list(replies)

        # Do the normal error filtering/logging, but disable the built-in
        # "exactly one ArrayRecord" validation because we intentionally carry
        # an extra ArrayRecord named proto_arrays.
        valid_replies, _ = self._check_and_log_replies(
            replies, is_train=True, validate=False
        )

        fedavg_contents = []
        for msg in valid_replies:
            if self.arrayrecord_key not in msg.content or "metrics" not in msg.content:
                continue
            fedavg_contents.append(
                RecordDict(
                    {
                        self.arrayrecord_key: msg.content[self.arrayrecord_key],
                        "metrics": msg.content["metrics"],
                    }
                )
            )

        agg_arrays, agg_train_metrics = None, None
        if fedavg_contents:
            agg_arrays = aggregate_arrayrecords(fedavg_contents, self.weighted_by_key)
            agg_train_metrics = self.train_metrics_aggr_fn(
                fedavg_contents, self.weighted_by_key
            )

        # Keep prototype aggregation separate from FedAvg model aggregation.
        self._aggregate_and_save_prototypes(server_round, valid_replies)
        return agg_arrays, agg_train_metrics

    def _aggregate_and_save_prototypes(self, server_round: int, replies: list[Message]) -> None:
        if not as_bool(self.run_config.get("collect-prototypes", False)):
            return
        proto_dicts = []
        for msg in replies:
            if "proto_arrays" not in msg.content:
                continue
            proto_dicts.append(msg.content["proto_arrays"].to_torch_state_dict())
        stats = aggregate_prototype_dicts(proto_dicts)
        if stats is None:
            return
        params = prototype_params_from_stats(stats, min_count=int(self.run_config.get("prototype-min-count", 1)))
        path = self.save_path / "prototypes" / f"prototypes_round_{server_round:03d}.pt"
        torch.save({"stats": stats, "params": params, "round": server_round, "config": self.run_config}, path)
        log(INFO, "\t└──> Saved aggregated prototypes: %s", path)

    def _save_checkpoint(self, server_round: int, arrays: ArrayRecord, server_acc: float | None) -> None:
        if as_bool(self.run_config.get("save-every-round", True)):
            path = self.save_path / "checkpoints" / f"global_round_{server_round:03d}.pt"
            torch.save(arrays.to_torch_state_dict(), path)
        if as_bool(self.run_config.get("save-best", True)) and server_acc is not None and server_acc > self.best_acc:
            self.best_acc = server_acc
            path = self.save_path / "checkpoints" / "global_best.pt"
            torch.save(arrays.to_torch_state_dict(), path)
            log(INFO, "\t└──> New best checkpoint saved: %s", path)

    def _write_round_metrics(
        self,
        server_round: int,
        train_metrics: MetricRecord | None,
        eval_client_metrics: MetricRecord | None,
        eval_server_metrics: MetricRecord | None,
        elapsed_sec: float,
    ) -> None:
        row = {
            "round": server_round,
            "train_loss": _metric(train_metrics, "train_loss"),
            "train_acc": _metric(train_metrics, "train_acc"),
            "eval_loss_client": _metric(eval_client_metrics, "eval_loss"),
            "eval_acc_client": _metric(eval_client_metrics, "eval_acc"),
            "server_loss": _metric(eval_server_metrics, "loss"),
            "server_acc": _metric(eval_server_metrics, "accuracy"),
            "epsilon": _metric(train_metrics, "epsilon"),
            "elapsed_sec": elapsed_sec,
        }
        append_jsonl(self.save_path / "metrics" / "round_metrics.jsonl", row)
        with self.metrics_csv.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(row.keys()))
            writer.writerow(row)

    def start(
        self,
        grid: Grid,
        initial_arrays: ArrayRecord,
        num_rounds: int = 3,
        timeout: float = 3600,
        train_config: Optional[ConfigRecord] = None,
        evaluate_config: Optional[ConfigRecord] = None,
        evaluate_fn: Optional[Callable[[int, ArrayRecord], Optional[MetricRecord]]] = None,
    ) -> Result:
        log(INFO, "Starting %s strategy:", self.__class__.__name__)
        log_strategy_start_info(num_rounds, initial_arrays, train_config, evaluate_config)
        self.summary()
        log(INFO, "")

        train_config = ConfigRecord() if train_config is None else train_config
        evaluate_config = ConfigRecord() if evaluate_config is None else evaluate_config
        result = Result()
        t_start = time.time()

        arrays = initial_arrays
        if evaluate_fn:
            res = evaluate_fn(0, arrays)
            if res is not None:
                result.evaluate_metrics_serverapp[0] = res
                self._save_checkpoint(0, arrays, _metric(res, "accuracy"))
                save_json(self.save_path / "metrics" / "initial_server_eval.json", dict(res))

        for current_round in range(1, num_rounds + 1):
            round_t0 = time.time()
            log(INFO, "")
            log(INFO, "[ROUND %s/%s]", current_round, num_rounds)

            train_replies = grid.send_and_receive(
                messages=self.configure_train(current_round, arrays, train_config, grid),
                timeout=timeout,
            )
            agg_arrays, agg_train_metrics = self.aggregate_train(current_round, train_replies)
            if agg_arrays is not None:
                arrays = agg_arrays
                result.arrays = agg_arrays
            if agg_train_metrics is not None:
                log(INFO, "\t└──> Aggregated train metrics: %s", agg_train_metrics)
                result.train_metrics_clientapp[current_round] = agg_train_metrics

            evaluate_replies = grid.send_and_receive(
                messages=self.configure_evaluate(current_round, arrays, evaluate_config, grid),
                timeout=timeout,
            )
            agg_eval_metrics = self.aggregate_evaluate(current_round, evaluate_replies)
            if agg_eval_metrics is not None:
                log(INFO, "\t└──> Aggregated client eval metrics: %s", agg_eval_metrics)
                result.evaluate_metrics_clientapp[current_round] = agg_eval_metrics

            server_metrics = None
            if evaluate_fn:
                server_metrics = evaluate_fn(current_round, arrays)
                if server_metrics is not None:
                    log(INFO, "\t└──> Server eval metrics: %s", server_metrics)
                    result.evaluate_metrics_serverapp[current_round] = server_metrics

            self._save_checkpoint(current_round, arrays, _metric(server_metrics, "accuracy"))
            self._write_round_metrics(
                current_round,
                agg_train_metrics,
                agg_eval_metrics,
                server_metrics,
                time.time() - round_t0,
            )

        log(INFO, "")
        log(INFO, "Strategy execution finished in %.2fs", time.time() - t_start)
        log(INFO, "Final results:")
        for line in io.StringIO(str(result)):
            log(INFO, "\t%s", line.strip("\n"))
        return result


def _metric(record: MetricRecord | None, key: str) -> float | None:
    if record is None:
        return None
    try:
        v = record[key]
    except Exception:
        return None
    if isinstance(v, (int, float)):
        return float(v)
    return None
