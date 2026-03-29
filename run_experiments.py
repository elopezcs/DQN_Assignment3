from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
TRAIN_SCRIPT = ROOT / "dqn_pong_full.py"
PLOT_SCRIPT = ROOT / "plot_results.py"


EXPERIMENTS = {
    "batch_size": [
        {"label": "batch_8", "batch_size": 8, "target_update_episodes": 10},
        {"label": "batch_16", "batch_size": 16, "target_update_episodes": 10},
    ],
    "target_update": [
        {"label": "target_10", "batch_size": 8, "target_update_episodes": 10},
        {"label": "target_3", "batch_size": 8, "target_update_episodes": 3},
    ],
}


TITLE_PREFIX = {
    "batch_size": "Batch Size Comparison",
    "target_update": "Target Update Comparison",
}


def run_training(base_output_dir: Path, experiment_name: str, spec: dict, num_episodes: int) -> Path:
    run_dir = base_output_dir / experiment_name / spec["label"]
    run_name = spec["label"]

    cmd = [
        sys.executable,
        str(TRAIN_SCRIPT),
        "--save-dir",
        str(run_dir),
        "--run-name",
        run_name,
        "--num-episodes",
        str(num_episodes),
        "--batch-size",
        str(spec["batch_size"]),
        "--target-update-episodes",
        str(spec["target_update_episodes"]),
        "--skip-eval",
    ]

    print("Running:", " ".join(cmd))
    subprocess.run(cmd, check=True)

    csv_path = run_dir / f"{run_name}_training_log.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Expected training log not found: {csv_path}")

    return csv_path


def plot_experiment(experiment_name: str, csv_paths: dict[str, Path], output_dir: Path) -> None:
    title_prefix = TITLE_PREFIX.get(experiment_name, experiment_name)

    cmd = [
        sys.executable,
        str(PLOT_SCRIPT),
        "--title-prefix",
        title_prefix,
        "--output-dir",
        str(output_dir),
    ]

    run_args = [f"{label}={path}" for label, path in csv_paths.items()]
    cmd.extend(["--runs", *run_args])

    print("Plotting:", " ".join(cmd))
    subprocess.run(cmd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run assignment experiments and generate plots")
    parser.add_argument(
        "--experiment",
        choices=["batch_size", "target_update", "all"],
        default="all",
        help="Which experiment set to run",
    )
    parser.add_argument("--output-dir", type=str, default="outputs/experiments")
    parser.add_argument(
        "--num-episodes",
        type=int,
        default=600,
        help="Training episodes per run. Increase to 1000+ for stronger comparisons.",
    )
    args = parser.parse_args()

    base_output_dir = ROOT / args.output_dir
    experiments_to_run = list(EXPERIMENTS.keys()) if args.experiment == "all" else [args.experiment]

    for experiment_name in experiments_to_run:
        csv_paths: dict[str, Path] = {}

        for spec in EXPERIMENTS[experiment_name]:
            csv_path = run_training(base_output_dir, experiment_name, spec, args.num_episodes)
            csv_paths[spec["label"]] = csv_path

        plot_dir = base_output_dir / experiment_name / "plots"
        plot_dir.mkdir(parents=True, exist_ok=True)
        plot_experiment(experiment_name, csv_paths, plot_dir)


if __name__ == "__main__":
    main()