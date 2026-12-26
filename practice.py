"""Generate the combined public practice result required for submission."""

import argparse
import copy
import json
import os
import subprocess
import sys
from pathlib import Path


def load_run(results_dir, label):
    path = results_dir / f"run_{label}.json"
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()

    if args.trials != 3:
        raise ValueError("Practice artifact requires exactly three trials per workload")

    args.results.mkdir(parents=True, exist_ok=True)
    base_env = os.environ.copy()
    base_env["BATCH"] = "0"
    base_env["SAMELEN"] = "1"
    base_env["PREFILL_CHUNK"] = "128"

    baseline_command = [
        sys.executable,
        "replay.py",
        "--module",
        "submission",
        "--variant",
        "ablation",
        "--label",
        "practice_baseline",
        "--trials",
        str(args.trials),
    ]
    subprocess.run(baseline_command, check=True, env=base_env)

    optimized_command = [
        sys.executable,
        "replay.py",
        "--module",
        "submission",
        "--variant",
        "optimized",
        "--label",
        "practice_optimized",
        "--trials",
        str(args.trials),
    ]
    optimized_env = base_env.copy()
    optimized_env["BATCH"] = "1"
    optimized_env["SAMELEN"] = "1"
    subprocess.run(optimized_command, check=True, env=optimized_env)

    baseline_run = load_run(args.results, "practice_baseline")
    optimized_run = load_run(args.results, "practice_optimized")
    practice = {
        "environment": baseline_run["environment"],
        "workloads": {},
    }
    for workload in ("burst", "pressure"):
        baseline_trials = baseline_run["workloads"][workload]
        optimized_trials = optimized_run["workloads"][workload]
        practice["workloads"][workload] = {
            "baseline": {"trials": copy.deepcopy(baseline_trials)},
            "optimized": {"trials": copy.deepcopy(optimized_trials)},
            "ablation": {"trials": copy.deepcopy(baseline_trials)},
        }

    output = args.results / "practice.json"
    with output.open("w", encoding="utf-8") as handle:
        json.dump(practice, handle)
    print(f"saved {output}")


if __name__ == "__main__":
    main()
