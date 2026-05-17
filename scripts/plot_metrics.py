from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=str, default="results/latest")
    args = parser.parse_args()
    run_dir = Path(args.run_dir).resolve()
    df = pd.read_csv(run_dir / "metrics" / "round_metrics.csv")

    out_dir = run_dir / "metrics"
    out_dir.mkdir(parents=True, exist_ok=True)

    for col in ["server_acc", "eval_acc_client", "train_loss", "server_loss"]:
        if col not in df.columns or df[col].isna().all():
            continue
        plt.figure()
        plt.plot(df["round"], df[col], marker="o")
        plt.xlabel("Round")
        plt.ylabel(col)
        plt.title(col)
        plt.grid(True, alpha=0.3)
        path = out_dir / f"{col}.png"
        plt.savefig(path, dpi=160, bbox_inches="tight")
        print(f"Saved {path}")
        plt.close()


if __name__ == "__main__":
    main()
