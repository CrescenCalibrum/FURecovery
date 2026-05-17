from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=str, default="results/latest")
    args = parser.parse_args()

    run_dir = Path(args.run_dir).resolve()
    csv_path = run_dir / "metrics" / "round_metrics.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Cannot find {csv_path}")
    df = pd.read_csv(csv_path)
    print(f"Run dir: {run_dir}")
    print("\nLast rounds:")
    print(df.tail().to_string(index=False))
    if "server_acc" in df:
        best = df.loc[df["server_acc"].idxmax()]
        print("\nBest server_acc:")
        print(best.to_string())

    proto_dir = run_dir / "prototypes"
    protos = sorted(proto_dir.glob("*.pt"))
    print(f"\nPrototype files: {len(protos)}")
    if protos:
        print(f"Latest prototype: {protos[-1]}")


if __name__ == "__main__":
    main()
