"""Compare saved replay trials for exact tokens and the latency eligibility guards."""

import argparse
import json
import math
import statistics
from pathlib import Path


def load_run(results_dir, label):
    path = results_dir / f"run_{label}.json"
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def nearest_rank_p95(values):
    ordered = sorted(values)
    if not ordered:
        raise ValueError("Cannot calculate p95 for an empty list")
    return ordered[math.ceil(0.95 * len(ordered)) - 1]


def makespan(trial):
    latest_commit = max(max(times) for times in trial["commit_ms"].values())
    earliest_arrival = min(trial["scheduled_arrival_ms"].values())
    return latest_commit - earliest_arrival


def pressure_p95_ttft(trial):
    ttfts = [
        times[0] - trial["scheduled_arrival_ms"][request_id]
        for request_id, times in trial["commit_ms"].items()
    ]
    return nearest_rank_p95(ttfts)


def burst_p95_ttft(trial):
    ttfts = [
        times[0] - trial["scheduled_arrival_ms"][request_id]
        for request_id, times in trial["commit_ms"].items()
    ]
    return nearest_rank_p95(ttfts)


def pressure_p95_worst_gap(trial):
    gap_values = []
    for request_id in ("s0", "s1", "s2", "s3"):
        commits = trial["commit_ms"][request_id]
        gap_values.append(max(
            (later - earlier for earlier, later in zip(commits, commits[1:])),
            default=0.0,
        ))
    return nearest_rank_p95(gap_values)


def median_metric(run, workload, metric):
    return statistics.median(metric(trial) for trial in run["workloads"][workload])


def outputs_match(reference_trial, candidate_trial):
    reference = reference_trial["token_ids"]
    candidate = candidate_trial["token_ids"]
    return reference.keys() == candidate.keys() and all(
        reference[request_id] == candidate[request_id]
        for request_id in reference
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--baseline", default="baseline_fixed128")
    parser.add_argument(
        "--candidates",
        nargs="+",
        default=["batch_same128", "nobatch_same128"],
    )
    args = parser.parse_args()

    baseline = load_run(args.results, args.baseline)
    if baseline["run_config"]["variant"] != "ablation":
        raise ValueError("Baseline result must have run_config.variant='ablation'")
    if baseline["run_config"]["small_model"]:
        raise ValueError("Cannot use a small-model run as the scored baseline")
    if baseline["run_config"]["prefill_chunk"] != "128":
        raise ValueError("Baseline result must use PREFILL_CHUNK=128")
    if baseline["environment"]["gpu"].split()[-1] != "T4":
        raise ValueError("Baseline result was not recorded on a T4")
    if len(baseline["workloads"]["burst"]) != 3 or len(baseline["workloads"]["pressure"]) != 3:
        raise ValueError("Baseline must contain exactly three trials per workload")

    baseline_burst = median_metric(baseline, "burst", makespan)
    baseline_pressure_span = median_metric(baseline, "pressure", makespan)
    baseline_pressure_ttft = median_metric(baseline, "pressure", pressure_p95_ttft)

    expected_settings = {
        "batch_same128": ("1", "1"),
        "nobatch_same128": ("0", "1"),
        "batch_mixed128": ("1", "0"),
        "phase4_batch_same128_diag": ("1", "1"),
    }
    all_passed = True
    for label in args.candidates:
        candidate = load_run(args.results, label)
        config = candidate["run_config"]
        if label not in expected_settings:
            raise ValueError(f"Unknown candidate label {label!r}; expected one of "
                             f"{', '.join(expected_settings)}")
        if config["small_model"]:
            raise ValueError(f"{label} uses the small model")
        if config["variant"] != "optimized":
            raise ValueError(f"{label} must use variant='optimized'")
        if candidate["environment"]["gpu"].split()[-1] != "T4":
            raise ValueError(f"{label} was not recorded on a T4")
        if candidate["environment"]["target_revision"] != baseline["environment"]["target_revision"]:
            raise ValueError(f"{label} target checkpoint differs from baseline")
        if config["prefill_chunk"] != "128":
            raise ValueError(f"{label} must use PREFILL_CHUNK=128, got {config['prefill_chunk']!r}")
        expected_batch, expected_samelen = expected_settings[label]
        if config["batch"] != expected_batch:
            raise ValueError(f"{label} must use BATCH={expected_batch}, got {config['batch']!r}")
        if config["samelen"] != expected_samelen:
            raise ValueError(f"{label} must use SAMELEN={expected_samelen}, "
                             f"got {config['samelen']!r}")
        if len(candidate["workloads"]["burst"]) != 3 or len(candidate["workloads"]["pressure"]) != 3:
            raise ValueError(f"{label} must contain exactly three trials per workload")

        exact = {}
        for workload in ("burst", "pressure"):
            ref_trials = baseline["workloads"][workload]
            got_trials = candidate["workloads"][workload]
            if len(ref_trials) != len(got_trials):
                raise ValueError(f"{label}/{workload} trial count differs from baseline")
            exact[workload] = [
                outputs_match(ref, got) for ref, got in zip(ref_trials, got_trials)
            ]

        workload_metrics = {}
        for workload, metric in (
            ("burst", burst_p95_ttft),
            ("pressure", pressure_p95_worst_gap),
        ):
            baseline_value = median_metric(baseline, workload, metric)
            candidate_value = median_metric(candidate, workload, metric)
            ratio = candidate_value / baseline_value
            normalized_score = 20 * min(1, baseline_value / (
                2 * max(0.001, candidate_value)
            ))
            workload_metrics[workload] = (
                baseline_value,
                candidate_value,
                ratio,
                normalized_score,
            )

        ratios = {
            "burst_makespan": median_metric(candidate, "burst", makespan) / baseline_burst,
            "pressure_makespan": median_metric(candidate, "pressure", makespan) / baseline_pressure_span,
            "pressure_p95_ttft": median_metric(candidate, "pressure", pressure_p95_ttft) / baseline_pressure_ttft,
        }
        exact_pass = all(all(values) for values in exact.values())
        guards_pass = all(ratio <= 1.25 for ratio in ratios.values())
        all_passed = all_passed and exact_pass and guards_pass

        print(f"{label}: variant={config['variant']} BATCH={config['batch']} "
              f"SAMELEN={config['samelen']} PREFILL_CHUNK={config['prefill_chunk']}")
        print(f"  exact tokens: burst={exact['burst']} pressure={exact['pressure']}")
        baseline_burst_ttft, candidate_burst_ttft, burst_ttft_ratio, burst_score = workload_metrics["burst"]
        print("  burst median p95 TTFT: "
              f"baseline={baseline_burst_ttft:.3f} ms candidate={candidate_burst_ttft:.3f} ms "
              f"ratio={burst_ttft_ratio:.3f} normalized_score={burst_score:.3f}")
        baseline_pressure_gap, candidate_pressure_gap, pressure_gap_ratio, pressure_score = workload_metrics["pressure"]
        print("  pressure median p95 worst gap: "
              f"baseline={baseline_pressure_gap:.3f} ms candidate={candidate_pressure_gap:.3f} ms "
              f"ratio={pressure_gap_ratio:.3f} normalized_score={pressure_score:.3f}")
        print("  guard ratios (must each be <= 1.25): "
              + ", ".join(f"{name}={ratio:.3f}" for name, ratio in ratios.items()))
        print(f"  result: {'PASS' if exact_pass and guards_pass else 'FAIL'}")

    if not all_passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
