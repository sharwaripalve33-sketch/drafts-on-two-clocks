"""Generate the combined public practice result required for submission."""

import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path


ENVIRONMENT_FIELDS = ("gpu", "torch", "transformers", "target_revision")
TRIAL_FIELDS = (
    "peak_allocated_mib",
    "token_ids",
    "scheduled_arrival_ms",
    "commit_ms",
)
VARIANTS = {
    "baseline": {
        "module": "submission_baseline_v1",
        "variant": "ablation",
        "settings": {
            "BATCH": "0",
            "SAMELEN": "0",
            "PREFILL_CHUNK": "128",
            "MARGIN_FALLBACK": "1",
        },
    },
    "optimized": {
        "module": "submission",
        "variant": "optimized",
        "settings": {
            "BATCH": "1",
            "SAMELEN": "0",
            "PREFILL_CHUNK": "128",
            "MARGIN_FALLBACK": "1",
        },
    },
    "ablation": {
        "module": "submission",
        "variant": "optimized",
        "settings": {
            "BATCH": "0",
            "SAMELEN": "0",
            "PREFILL_CHUNK": "128",
            "MARGIN_FALLBACK": "1",
        },
    },
}


def load_run(results_dir, label):
    path = results_dir / f"run_{label}.json"
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def require_fields(value, fields, context):
    if not isinstance(value, dict):
        raise ValueError(f"{context} must be an object")
    missing = [field for field in fields if field not in value]
    if missing:
        raise ValueError(f"{context} is missing required field(s): {', '.join(missing)}")


def is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def validate_practice(practice, trials=3):
    require_fields(practice, ("environment", "workloads"), "practice")
    environment = practice["environment"]
    require_fields(environment, ENVIRONMENT_FIELDS, "environment")
    for field in ENVIRONMENT_FIELDS:
        if not isinstance(environment[field], str) or not environment[field]:
            raise ValueError(f"environment.{field} must be a non-empty string")

    workloads = practice["workloads"]
    require_fields(workloads, ("burst", "pressure"), "workloads")
    for workload_name in ("burst", "pressure"):
        workload = workloads[workload_name]
        require_fields(workload, tuple(VARIANTS), f"workloads.{workload_name}")
        expected_request_ids = None
        for variant_name in VARIANTS:
            variant = workload[variant_name]
            require_fields(variant, ("trials",), f"workloads.{workload_name}.{variant_name}")
            variant_trials = variant["trials"]
            if not isinstance(variant_trials, list) or len(variant_trials) != trials:
                raise ValueError(
                    f"workloads.{workload_name}.{variant_name}.trials "
                    f"must contain exactly {trials} records"
                )
            for trial_index, trial in enumerate(variant_trials):
                context = f"workloads.{workload_name}.{variant_name}.trials[{trial_index}]"
                require_fields(trial, TRIAL_FIELDS, context)
                if not is_number(trial["peak_allocated_mib"]):
                    raise ValueError(f"{context}.peak_allocated_mib must be a finite number")

                token_ids = trial["token_ids"]
                scheduled = trial["scheduled_arrival_ms"]
                commits = trial["commit_ms"]
                for field, mapping in (
                    ("token_ids", token_ids),
                    ("scheduled_arrival_ms", scheduled),
                    ("commit_ms", commits),
                ):
                    if not isinstance(mapping, dict):
                        raise ValueError(f"{context}.{field} must be an object keyed by request ID")
                request_ids = set(token_ids)
                if request_ids != set(scheduled) or request_ids != set(commits):
                    raise ValueError(f"{context} request IDs differ between token and timing fields")
                if expected_request_ids is None:
                    expected_request_ids = request_ids
                elif request_ids != expected_request_ids:
                    raise ValueError(f"{context} request IDs differ from other trials")

                for request_id in request_ids:
                    tokens = token_ids[request_id]
                    request_commits = commits[request_id]
                    if not isinstance(tokens, list) or any(type(token) is not int for token in tokens):
                        raise ValueError(f"{context}.token_ids[{request_id!r}] must be a list of integers")
                    if not is_number(scheduled[request_id]):
                        raise ValueError(
                            f"{context}.scheduled_arrival_ms[{request_id!r}] must be a finite number"
                        )
                    if (
                        not isinstance(request_commits, list)
                        or any(not is_number(timestamp) for timestamp in request_commits)
                    ):
                        raise ValueError(
                            f"{context}.commit_ms[{request_id!r}] must be a list of finite numbers"
                        )
                    if len(tokens) != len(request_commits):
                        raise ValueError(
                            f"{context} has different token and commit counts for {request_id!r}"
                        )


def run_variant(args, variant_name):
    config = VARIANTS[variant_name]
    label = f"practice_{variant_name}"
    env = os.environ.copy()
    env.update(config["settings"])
    command = [
        sys.executable,
        "replay.py",
        "--module",
        config["module"],
        "--variant",
        config["variant"],
        "--label",
        label,
        "--trials",
        str(args.trials),
        "--results",
        str(args.results),
    ]
    subprocess.run(command, check=True, env=env)
    run = load_run(args.results, label)

    expected_settings = {
        "batch": config["settings"]["BATCH"],
        "samelen": config["settings"]["SAMELEN"],
        "prefill_chunk": config["settings"]["PREFILL_CHUNK"],
        "margin_fallback": config["settings"]["MARGIN_FALLBACK"],
    }
    for field, expected in expected_settings.items():
        actual = run["run_config"].get(field)
        if actual != expected:
            raise ValueError(
                f"{label} recorded {field}={actual!r}; expected {expected!r}"
            )
    return run


def require_t4():
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("Practice measurements require a CUDA-enabled T4 runtime")
    gpu = torch.cuda.get_device_name(0)
    if gpu.split()[-1] != "T4":
        raise RuntimeError(f"Practice measurements require a T4, got {gpu!r}")


def build_practice(runs, trials=3):
    environment = runs["baseline"]["environment"]
    for variant, run in runs.items():
        if run["environment"] != environment:
            raise ValueError(f"{variant} was recorded in a different environment")

    practice = {
        "environment": environment,
        "workloads": {},
    }
    for workload in ("burst", "pressure"):
        practice["workloads"][workload] = {}
        for variant in VARIANTS:
            trials_data = runs[variant]["workloads"][workload]
            if len(trials_data) != trials:
                raise ValueError(
                    f"{variant}/{workload} returned {len(trials_data)} trials; "
                    f"expected {trials}"
                )
            practice["workloads"][workload][variant] = {
                "trials": [
                    {field: trial[field] for field in TRIAL_FIELDS}
                    for trial in trials_data
                ],
            }

    validate_practice(practice, trials)
    return practice


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()

    if args.trials != 3:
        raise ValueError("Practice artifact requires exactly three trials per workload")

    require_t4()
    args.results.mkdir(parents=True, exist_ok=True)
    runs = {variant: run_variant(args, variant) for variant in VARIANTS}
    practice = build_practice(runs, args.trials)

    output = args.results / "practice.json"
    with output.open("w", encoding="utf-8") as handle:
        json.dump(practice, handle, indent=2)
        handle.write("\n")
    print(f"saved {output}")


if __name__ == "__main__":
    main()
