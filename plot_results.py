from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import pandas as pd


REQUIRED_COLUMNS = ["global_steps", "episode_reward", "average_reward_last_5"]

Y_LABELS = {
    "episode_reward": "Score per Episode",
    "average_reward_last_5": "Average Reward of Last 5 Episodes",
}


def load_runs(run_specs: List[str]) -> Dict[str, pd.DataFrame]:
    runs: Dict[str, pd.DataFrame] = {}

    for spec in run_specs:
        if "=" not in spec:
            raise ValueError(f"Invalid run spec '{spec}'. Expected label=path_to_csv")

        label, path_str = spec.split("=", 1)
        path = Path(path_str)

        if not path.exists():
            raise FileNotFoundError(f"CSV file not found: {path}")

        df = pd.read_csv(path)

        missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
        if missing:
            raise ValueError(f"CSV '{path}' is missing columns: {missing}")

        runs[label] = df

    return runs


def plot_metric(
    runs: Dict[str, pd.DataFrame],
    metric: str,
    title: str,
    output_path: Path,
) -> None:
    plt.figure(figsize=(10, 6))

    for label, df in runs.items():
        plt.plot(df["global_steps"], df[metric], label=label)

    plt.xlabel("Number of Steps")
    plt.ylabel(Y_LABELS.get(metric, metric.replace("_", " ").title()))
    plt.title(title)

    if len(runs) > 1:
        plt.legend()

    plt.grid(True, alpha=0.3)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot training metrics for RL Assignment 3")
    parser.add_argument(
        "--runs",
        nargs="+",
        required=True,
        help="Run specs like batch8=outputs/batch8.csv batch16=outputs/batch16.csv",
    )
    parser.add_argument("--title-prefix", type=str, default="Experiment")
    parser.add_argument("--output-dir", type=str, default="plots")
    args = parser.parse_args()

    runs = load_runs(args.runs)
    output_dir = Path(args.output_dir)

    plot_metric(
        runs,
        metric="episode_reward",
        title=f"{args.title_prefix}: Score per Episode vs Number of Steps",
        output_path=output_dir / "score_per_episode.png",
    )

    plot_metric(
        runs,
        metric="average_reward_last_5",
        title=f"{args.title_prefix}: Average Cumulative Reward of Last 5 Episodes vs Number of Steps",
        output_path=output_dir / "avg_reward_last_5.png",
    )

    print(f"Saved plots to {output_dir.resolve()}")


if __name__ == "__main__":
    main()