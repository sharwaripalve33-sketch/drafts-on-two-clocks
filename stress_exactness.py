"""Generate and check a fixed-seed stress workload against the independent oracle."""

import argparse
import importlib
import os
import random
from types import SimpleNamespace

import torch
from transformers import AutoModelForCausalLM

from test_exactness import first_mismatch, reference_tokens


TARGET = "Qwen/Qwen2.5-1.5B"
TARGET_REVISION = "8faed761d45a263340a0528343f099c05c9a4323"
CHUNK_SIZE = 128


def generate_requests(seed, vocab_size):
    rng = random.Random(seed)
    requests = []
    for index in range(30):
        requests.append({
            "request_id": f"stress-{index:02d}",
            "arrival_ms": rng.randint(0, 300),
            "prompt_ids": [
                rng.randint(0, vocab_size - 1)
                for _ in range(rng.randint(1, 768))
            ],
            "output_tokens": rng.randint(1, 64),
        })
    return requests


def run_engine(module, model, requests):
    context = SimpleNamespace(
        target=model,
        device="cuda",
        eos_id=None,
        max_active=8,
    )
    engine = module.make_engine(context, "optimized")
    expected_counts = {
        request["request_id"]: request["output_tokens"]
        for request in requests
    }
    actual = {request_id: [] for request_id in expected_counts}
    pending = sorted(requests, key=lambda request: request["arrival_ms"])
    counts_by_step = {}

    def checked_emit(request_id, token_id):
        if request_id not in actual:
            raise AssertionError(f"Engine emitted unknown request ID {request_id!r}")
        if type(token_id) is not int:
            raise AssertionError(
                f"{request_id}: emitted token must be a Python int, "
                f"got {type(token_id).__name__}"
            )
        if len(actual[request_id]) >= expected_counts[request_id]:
            raise AssertionError(
                f"{request_id}: emitted more than its requested token count"
            )
        actual[request_id].append(token_id)
        counts_by_step[request_id] = counts_by_step.get(request_id, 0) + 1
        if counts_by_step[request_id] > 8:
            raise AssertionError(
                f"{request_id}: more than eight tokens committed in one step"
            )

    for step_index in range(10000):
        counts_by_step.clear()
        due = []
        while pending and pending[0]["arrival_ms"] <= step_index:
            due.append(pending.pop(0))
        engine.step(due, checked_emit)
        if not pending and all(
            len(actual[request_id]) == expected_counts[request_id]
            for request_id in expected_counts
        ):
            return actual
    raise AssertionError("Engine failed to finish within 10000 steps")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "seed",
        nargs="?",
        type=int,
        default=0,
        help="Seed for the 30 generated random requests",
    )
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; run this stress test on the required T4 runtime.")
    gpu_name = torch.cuda.get_device_name(0)
    if gpu_name.split()[-1] != "T4":
        raise RuntimeError(f"Expected a Tesla T4, found {gpu_name}")

    os.environ["BATCH"] = "1"
    os.environ["SAMELEN"] = "0"
    os.environ["PREFILL_CHUNK"] = str(CHUNK_SIZE)
    module = importlib.import_module("submission")

    print(
        f"Adapter settings: BATCH=1 SAMELEN=0 PREFILL_CHUNK={CHUNK_SIZE}; "
        f"seed={args.seed}"
    )
    model = AutoModelForCausalLM.from_pretrained(
        TARGET,
        revision=TARGET_REVISION,
        dtype=torch.float16,
    ).to("cuda").eval()

    requests = generate_requests(args.seed, model.config.vocab_size)
    references = {
        request["request_id"]: reference_tokens(
            model,
            "cuda",
            request["prompt_ids"],
            request["output_tokens"],
        )
        for request in requests
    }
    actual = run_engine(module, model, requests)

    all_passed = True
    for request in requests:
        request_id = request["request_id"]
        expected = references[request_id]
        got = actual[request_id]
        mismatch = first_mismatch(expected, got)
        if mismatch is None:
            print(f"{request_id}: PASS ({len(got)} tokens)")
        else:
            all_passed = False
            expected_token = expected[mismatch] if mismatch < len(expected) else "<missing>"
            actual_token = got[mismatch] if mismatch < len(got) else "<missing>"
            print(
                f"{request_id}: mismatch at zero-based position {mismatch}; "
                f"expected token {expected_token}, actual token {actual_token}"
            )

    if not all_passed:
        raise SystemExit(1)
    print("ALL 30 STRESS EXACTNESS CHECKS PASSED")


if __name__ == "__main__":
    main()
