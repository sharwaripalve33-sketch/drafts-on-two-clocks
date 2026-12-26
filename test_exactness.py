"""Check adapter output against an independent, single-request greedy oracle."""

import argparse
import importlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import torch
from transformers import AutoModelForCausalLM


TARGET = "Qwen/Qwen2.5-1.5B"
TARGET_REVISION = "8faed761d45a263340a0528343f099c05c9a4323"
CHUNK_SIZE = 128


def lowest_argmax(logits):
    flat = logits.reshape(-1)
    maximum = flat.max()
    return int(torch.nonzero(flat == maximum, as_tuple=False)[0, 0].item())


@torch.inference_mode()
def reference_tokens(model, device, prompt_ids, output_count):
    cache = None
    next_token = None

    for start in range(0, len(prompt_ids), CHUNK_SIZE):
        end = min(start + CHUNK_SIZE, len(prompt_ids))
        input_ids = torch.tensor([prompt_ids[start:end]], dtype=torch.long, device=device)
        output = model(input_ids=input_ids, past_key_values=cache, use_cache=True)
        cache = output.past_key_values
        if end == len(prompt_ids):
            next_token = lowest_argmax(output.logits[0, -1])

    tokens = [next_token]
    while len(tokens) < output_count:
        input_ids = torch.tensor([[tokens[-1]]], dtype=torch.long, device=device)
        output = model(input_ids=input_ids, past_key_values=cache, use_cache=True)
        cache = output.past_key_values
        tokens.append(lowest_argmax(output.logits[0, -1]))
    return tokens


class CanaryCache:
    def __init__(self, next_row):
        self.next_row = next_row


class CanaryModel:
    def __init__(self, rows):
        self.rows = rows

    def __call__(self, input_ids, past_key_values=None, use_cache=True, **kwargs):
        row = 0 if past_key_values is None else past_key_values.next_row
        if row >= len(self.rows):
            raise AssertionError("Synthetic canary requested more logits rows than supplied")
        logits = torch.zeros(
            (1, input_ids.shape[1], len(self.rows[row])),
            dtype=torch.float32,
            device=input_ids.device,
        )
        logits[0, -1] = torch.tensor(self.rows[row], device=input_ids.device)
        return SimpleNamespace(logits=logits, past_key_values=CanaryCache(row + 1))


def check_canary(module, path):
    fixture = json.loads(path.read_text(encoding="utf-8"))
    expected = fixture["expected_token_ids"]
    row_tokens = [lowest_argmax(torch.tensor(row)) for row in fixture["next_token_logits"]]
    if row_tokens != expected:
        raise AssertionError(f"Canary's declared expected tokens disagree with its logits: {row_tokens}")

    context = SimpleNamespace(
        target=CanaryModel(fixture["next_token_logits"]),
        device="cpu",
        eos_id=fixture["eos_id"],
        max_active=8,
    )
    engine = module.make_engine(context, "ablation")
    request = fixture["request"]
    emitted = []

    def emit(request_id, token_id):
        if request_id != request["request_id"] or type(token_id) is not int:
            raise AssertionError("Canary adapter emitted an invalid callback")
        emitted.append(token_id)

    engine.step([request], emit)
    for _ in range(request["output_tokens"] + 2):
        if len(emitted) >= request["output_tokens"]:
            break
        engine.step([], emit)

    if emitted != expected:
        raise AssertionError(f"Canary mismatch at token {first_mismatch(expected, emitted)}: "
                             f"expected {expected}, got {emitted}")
    print(f"CANARY PASS: {len(expected)} tokens, including tokens after EOS")


def first_mismatch(expected, actual):
    for index, (expected_token, actual_token) in enumerate(zip(expected, actual)):
        if expected_token != actual_token:
            return index
    if len(expected) != len(actual):
        return min(len(expected), len(actual))
    return None


def normalize_request(raw):
    return {
        "request_id": raw["request_id"],
        "arrival_ms": 0,
        "prompt_ids": raw["prompt_ids"],
        "output_tokens": raw["output_tokens"],
    }


def run_engine(module, model, device, requests, variant):
    context = SimpleNamespace(
        target=model,
        device=str(device),
        eos_id=None,
        max_active=8,
    )
    engine = module.make_engine(context, variant)
    expected_counts = {r["request_id"]: r["output_tokens"] for r in requests}
    actual = {request_id: [] for request_id in expected_counts}

    def emit(request_id, token_id):
        if request_id not in actual:
            raise AssertionError(f"Engine emitted unknown request ID {request_id!r}")
        if type(token_id) is not int:
            raise AssertionError(f"{request_id}: emitted token must be a Python int, got {type(token_id).__name__}")
        if len(actual[request_id]) >= expected_counts[request_id]:
            raise AssertionError(f"{request_id}: emitted more than its requested token count")
        actual[request_id].append(token_id)

    arrivals = list(requests)
    for step_index in range(10000):
        counts_this_step = {}

        def checked_emit(request_id, token_id):
            emit(request_id, token_id)
            counts_this_step[request_id] = counts_this_step.get(request_id, 0) + 1
            if counts_this_step[request_id] > 8:
                raise AssertionError(f"{request_id}: more than eight tokens committed in one step")

        engine.step(arrivals, checked_emit)
        arrivals = []
        if all(len(actual[rid]) == expected_counts[rid] for rid in actual):
            return actual, step_index + 1
    unfinished = [rid for rid, tokens in actual.items() if len(tokens) != expected_counts[rid]]
    raise AssertionError(f"Engine failed to finish within 10000 steps: {unfinished}")


def compare_workload(name, requests, references, actual, variant):
    failed = False
    for request in requests:
        request_id = request["request_id"]
        expected = references[request_id]
        got = actual[request_id]
        mismatch = first_mismatch(expected, got)
        if mismatch is None:
            print(f"{variant} {name} {request_id}: PASS ({len(got)} tokens)")
        else: 
            failed = True
            expected_token = expected[mismatch] if mismatch < len(expected) else "<missing>"
            actual_token = got[mismatch] if mismatch < len(got) else "<missing>"
            print(f"{variant} {name} {request_id}: FAIL first mismatch at zero-based token "
                  f"position {mismatch} "
                  f"(expected {expected_token}, got {actual_token}; "
                  f"expected length {len(expected)}, actual length {len(got)})")
    return not failed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("public-inputs.json"))
    parser.add_argument(
        "--canary",
        type=Path,
        default=Path(__file__).with_name("adapter-canary.json"),
    )
    parser.add_argument("--module", default="submission")
    parser.add_argument(
        "--variants",
        nargs="+",
        choices=("ablation", "optimized"),
        default=["ablation", "optimized"],
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch", choices=("0", "1"), default="1")
    parser.add_argument("--samelen", choices=("0", "1"), default="1")
    args = parser.parse_args()

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; run this exactness test on the required T4 runtime.")
    if args.device == "cuda" and torch.cuda.get_device_name(0).split()[-1] != "T4":
        raise RuntimeError(f"Expected a Tesla T4, found {torch.cuda.get_device_name(0)}")
    if not args.input.is_file():
        raise FileNotFoundError(f"Tokenized public inputs not found: {args.input}")
    if not args.canary.is_file():
        raise FileNotFoundError(f"Synthetic adapter canary not found: {args.canary}")

    os.environ["BATCH"] = args.batch
    os.environ["SAMELEN"] = args.samelen
    os.environ["PREFILL_CHUNK"] = str(CHUNK_SIZE)
    module = importlib.import_module(args.module)
    print(f"Adapter settings: BATCH={args.batch} SAMELEN={args.samelen} "
          f"PREFILL_CHUNK={CHUNK_SIZE}")
    check_canary(module, args.canary)

    workloads = json.loads(args.input.read_text(encoding="utf-8"))
    requests_by_workload = {
        name: [normalize_request(r) for r in workloads[name]]
        for name in ("burst", "pressure")
    }
    all_requests = [request for group in requests_by_workload.values() for request in group]
    if not all_requests:
        raise ValueError("Public workloads contain no requests")
    if any(not r["prompt_ids"] or len(r["prompt_ids"]) > 768 for r in all_requests):
        raise ValueError("Every test request must have between 1 and 768 prompt tokens")
    if any(not 1 <= r["output_tokens"] <= 64 for r in all_requests):
        raise ValueError("Every test request must request between 1 and 64 output tokens")
    if len({r["request_id"] for r in all_requests}) != len(all_requests):
        raise ValueError("Request IDs must be unique across the test workloads")

    print(f"Loading {TARGET} at pinned revision {TARGET_REVISION} on {args.device}")
    model = AutoModelForCausalLM.from_pretrained(
        TARGET,
        revision=TARGET_REVISION,
        dtype=torch.float16,
    ).to(args.device).eval()

    references = {
        request["request_id"]: reference_tokens(
            model, args.device, request["prompt_ids"], request["output_tokens"]
        )
        for request in all_requests
    }
    print(f"Independent reference generated {len(references)} complete request outputs.")

    all_passed = True
    for variant in args.variants:
        for name, requests in requests_by_workload.items():
            actual, steps = run_engine(module, model, args.device, requests, variant)
            print(f"{variant} {name}: ran in {steps} engine steps")
            all_passed = compare_workload(name, requests, references, actual, variant) and all_passed

    if not all_passed:
        raise SystemExit(1)
    print("ALL EXACTNESS CHECKS PASSED")


if __name__ == "__main__":
    main()
