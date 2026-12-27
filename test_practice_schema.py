import copy
import unittest

from practice import build_practice, validate_practice


def valid_artifact():
    trial = {
        "peak_allocated_mib": 100.0,
        "token_ids": {"r0": [1, 2]},
        "scheduled_arrival_ms": {"r0": 0.0},
        "commit_ms": {"r0": [1.0, 2.0]},
    }
    return {
        "environment": {
            "gpu": "Tesla T4",
            "torch": "2.12.0+cu126",
            "transformers": "5.15.1",
            "target_revision": "revision",
        },
        "workloads": {
            workload: {
                variant: {"trials": [copy.deepcopy(trial) for _ in range(3)]}
                for variant in ("baseline", "optimized", "ablation")
            }
            for workload in ("burst", "pressure")
        },
    }


def replay_runs():
    environment = {
        "gpu": "Tesla T4",
        "torch": "2.12.0+cu126",
        "transformers": "5.15.1",
        "target_revision": "revision",
    }
    runs = {}
    for variant_index, variant in enumerate(("baseline", "optimized", "ablation")):
        trial = {
            "peak_allocated_mib": 100.0 + variant_index,
            "token_ids": {"r0": [variant_index]},
            "scheduled_arrival_ms": {"r0": 0.0},
            "commit_ms": {"r0": [1.0]},
            "debug_metrics": {"margin_fallbacks": variant_index},
        }
        runs[variant] = {
            "environment": environment,
            "workloads": {
                workload: [copy.deepcopy(trial) for _ in range(3)]
                for workload in ("burst", "pressure")
            },
        }
    return runs


class PracticeSchemaTests(unittest.TestCase):
    def test_valid_artifact_passes(self):
        validate_practice(valid_artifact())

    def test_missing_environment_field_fails(self):
        artifact = valid_artifact()
        del artifact["environment"]["torch"]
        with self.assertRaisesRegex(ValueError, "environment.*torch"):
            validate_practice(artifact)

    def test_missing_trial_field_fails(self):
        artifact = valid_artifact()
        del artifact["workloads"]["burst"]["optimized"]["trials"][0]["commit_ms"]
        with self.assertRaisesRegex(ValueError, "commit_ms"):
            validate_practice(artifact)

    def test_wrong_trial_count_fails(self):
        artifact = valid_artifact()
        artifact["workloads"]["pressure"]["ablation"]["trials"].pop()
        with self.assertRaisesRegex(ValueError, "exactly 3"):
            validate_practice(artifact)

    def test_build_keeps_variants_separate_and_strips_replay_metadata(self):
        practice = build_practice(replay_runs())
        burst = practice["workloads"]["burst"]
        self.assertEqual(burst["baseline"]["trials"][0]["token_ids"]["r0"], [0])
        self.assertEqual(burst["optimized"]["trials"][0]["token_ids"]["r0"], [1])
        self.assertEqual(burst["ablation"]["trials"][0]["token_ids"]["r0"], [2])
        self.assertNotIn("debug_metrics", burst["optimized"]["trials"][0])


if __name__ == "__main__":
    unittest.main()
