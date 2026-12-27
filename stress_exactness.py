"""Generate and check a fixed-seed stress workload against the independent oracle."""

import argparse
import importlib
import os
import random
from types import SimpleNamespace

import torch
from transformers import AutoModelForCausalLM

from test_exactness import first_mismatch, lowest_argmax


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


def top_two(logits):
    values, token_ids = torch.topk(logits.float(), k=2)
    values = values.tolist()
    token_ids = token_ids.tolist()
    return {
        "token_ids": token_ids,
        "logits": values,
        "gap": values[0] - values[1],
    }


@torch.inference_mode()
def reference_trace(model, prompt_ids, output_count):
    cache = None
    tokens = []
    trace = []
    for start in range(0, len(prompt_ids), CHUNK_SIZE):
        end = min(start + CHUNK_SIZE, len(prompt_ids))
        input_ids = torch.tensor(
            [prompt_ids[start:end]], dtype=torch.long, device="cuda"
        )
        output = model(input_ids=input_ids, past_key_values=cache, use_cache=True)
        cache = output.past_key_values
        if end == len(prompt_ids):
            logits = output.logits[0, -1]
            tokens.append(lowest_argmax(logits))
            trace.append(top_two(logits))

    while len(tokens) < output_count:
        input_ids = torch.tensor([[tokens[-1]]], dtype=torch.long, device="cuda")
        output = model(input_ids=input_ids, past_key_values=cache, use_cache=True)
        cache = output.past_key_values
        logits = output.logits[0, -1]
        tokens.append(lowest_argmax(logits))
        trace.append(top_two(logits))
    return tokens, trace


def run_engine(module, model, requests, trace_request_id):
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
    batch_trace = []
    current_batch = [None]
    current_step = [None]
    original_forward = model.forward
    original_batched_decode = engine._batched_decode

    def traced_forward(*args, **kwargs):
        output = original_forward(*args, **kwargs)
        record = current_batch[0]
        if (
            record is not None
            and "top2" not in record
            and output.logits.shape[0] == len(record["members"])
        ):
            record["top2"] = [
                top_two(row) for row in output.logits[:, -1, :]
            ]
        return output

    def traced_batched_decode(reqs):
        members = [request.id for request in reqs]
        lens = [request.cache.layers[0].keys.shape[2] for request in reqs]
        record = {
            "engine_step": current_step[0],
            "members": members,
            "cache_lengths": lens,
            "output_positions": [request.emitted for request in reqs],
        }
        if trace_request_id in members:
            current_batch[0] = record
        try:
            tokens = original_batched_decode(reqs)
        finally:
            current_batch[0] = None
        if trace_request_id in members:
            batch_trace.append(record)
        return tokens

    model.forward = traced_forward
    engine._batched_decode = traced_batched_decode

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

    try:
        for step_index in range(10000):
            current_step[0] = step_index
            counts_by_step.clear()
            due = []
            while pending and pending[0]["arrival_ms"] <= step_index:
                due.append(pending.pop(0))
            engine.step(due, checked_emit)
            if not pending and all(
                len(actual[request_id]) == expected_counts[request_id]
                for request_id in expected_counts
            ):
                return actual, batch_trace, engine.diagnostics
        raise AssertionError("Engine failed to finish within 10000 steps")
    finally:
        model.forward = original_forward


def parse_only(value):
    if value.startswith("stress-"):
        value = value.removeprefix("stress-")
    try:
        index = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "Use a request number such as 17 or an ID such as stress-17"
        ) from exc
    if not 0 <= index < 30:
        raise argparse.ArgumentTypeError("Request number must be between 0 and 29")
    return index


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "seed",
        nargs="?",
        type=int,
        default=0,
        help="Seed for the 30 generated random requests",
    )
    parser.add_argument(
        "--only",
        type=parse_only,
        help="Run only one generated request, e.g. --only 17 or --only stress-17",
    )
    parser.add_argument(
        "--batch",
        choices=("0", "1"),
        default=os.environ.get("BATCH", "1"),
        help="Override BATCH (default: environment variable, then 1)",
    )
    parser.add_argument(
        "--samelen",
        choices=("0", "1"),
        default=os.environ.get("SAMELEN", "0"),
        help="Override SAMELEN (default: environment variable, then 0)",
    )
    parser.add_argument(
        "--chunk",
        type=int,
        default=int(os.environ.get("PREFILL_CHUNK", "128")),
        help="Override PREFILL_CHUNK for the adapter; reference always uses 128",
    )
    parser.add_argument(
        "--margin-fallback",
        choices=("0", "1"),
        default=os.environ.get("MARGIN_FALLBACK", "1"),
        help="Enable ambiguous-logit single-request fallback (default: 1)",
    )
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; run this stress test on the required T4 runtime.")
    gpu_name = torch.cuda.get_device_name(0)
    if gpu_name.split()[-1] != "T4":
        raise RuntimeError(f"Expected a Tesla T4, found {gpu_name}")

    os.environ["BATCH"] = args.batch
    os.environ["SAMELEN"] = args.samelen
    os.environ["PREFILL_CHUNK"] = str(args.chunk)
    os.environ["MARGIN_FALLBACK"] = args.margin_fallback
    module = importlib.import_module("submission")

    print(
        f"Adapter settings: BATCH={module.BATCH} SAMELEN={module.SAMELEN} "
        f"PREFILL_CHUNK={module.PREFILL_CHUNK} "
        f"MARGIN_FALLBACK={module.MARGIN_FALLBACK} "
        f"MARGIN_THRESHOLD={module.MARGIN_THRESHOLD}; seed={args.seed}"
    )
    if args.chunk < getattr(module, "MIN_CHUNK", 64):
        print(
            f"WARNING: requested chunk {args.chunk} is clamped by the optimized "
            f"engine to at least {module.MIN_CHUNK}; it is not a true "
            f"{args.chunk}-token chunk test."
        )
    model = AutoModelForCausalLM.from_pretrained(
        TARGET,
        revision=TARGET_REVISION,
        dtype=torch.float16,
    ).to("cuda").eval()

    requests = generate_requests(args.seed, model.config.vocab_size)
    if args.only is not None:
        requests = [requests[args.only]]
    focus = next(
        (request for request in requests if request["request_id"] == "stress-17"),
        None,
    )
    if focus is not None:
        print(
            f"stress-17 prompt length: {len(focus['prompt_ids'])} tokens; "
            f"output budget: {focus['output_tokens']} tokens"
        )

    references = {}
    reference_traces = {}
    for request in requests:
        references[request["request_id"]], reference_traces[request["request_id"]] = (
            reference_trace(
                model, request["prompt_ids"], request["output_tokens"]
            )
        )
    actual, batch_trace, diagnostics = run_engine(
        module, model, requests, trace_request_id="stress-17"
    )

    if focus is not None:
        relevant_batches = [
            record for record in batch_trace if "stress-17" in record["members"]
        ]
        if relevant_batches:
            for record in relevant_batches:
                others = [
                    request_id for request_id in record["members"]
                    if request_id != "stress-17"
                ]
                print(
                    f"stress-17 batch at engine step {record['engine_step']}, "
                    f"output position "
                    f"{record['output_positions'][record['members'].index('stress-17')]}: "
                    f"members={record['members']}, cache_lengths={record['cache_lengths']}, "
                    f"batched with={others}"
                )
        elif args.only is not None:
            print("stress-17 batched with: none (isolated single-request run)")
        else:
            print("stress-17 was not included in a batched decode forward.")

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
            if request_id == "stress-17":
                print(
                    f"stress-17 prompt length: {len(request['prompt_ids'])} tokens"
                )
                print(
                    f"reference top-2 at output position {mismatch}: "
                    f"{reference_traces[request_id][mismatch]}"
                )
                matching_batch = next(
                    (
                        record for record in batch_trace
                        if request_id in record["members"]
                        and record["output_positions"][
                            record["members"].index(request_id)
                        ] == mismatch
                        and "top2" in record
                    ),
                    None,
                )
                if matching_batch is None:
                    print(
                        "No captured batched logits for that output position; "
                        "the mismatch occurred outside a batched forward or before "
                        "the trace hook could record logits."
                    )
                else:
                    batch_index = matching_batch["members"].index(request_id)
                    print(
                        f"batched forward at engine step "
                        f"{matching_batch['engine_step']}; batched with: "
                        f"{[rid for rid in matching_batch['members'] if rid != request_id]}"
                    )
                    print(
                        f"batched top-2 at output position {mismatch}: "
                        f"{matching_batch['top2'][batch_index]}"
                    )

    print(f"Margin fallbacks: {diagnostics['margin_fallbacks']}")
    if not all_passed:
        raise SystemExit(1)
    print(f"ALL {len(requests)} STRESS EXACTNESS CHECKS PASSED")


if __name__ == "__main__":
    main()
