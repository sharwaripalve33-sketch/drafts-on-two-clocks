# Drafts on Two Clocks · Participant kit

Start with the [participant problem statement](problem-statement.pdf) and the [scoring rules](evaluation.pdf). The [public workload](public-workloads.json) defines the prompts and arrivals. The [Colab notebook](colab.ipynb) prepares tokenized inputs and checks the T4 setup. Start your adapter from [submission.py](submission.py) and check the worked [synthetic token example](adapter-canary.json).

## Prepare the public inputs

Tokenization needs only a CPU. Run these commands from the extracted kit, or use the notebook.

```bash
python -m pip install -r benchmark/requirements.txt
python benchmark/prepare_inputs.py --out public-inputs.json
```

For GPU experiments, select one hosted Colab NVIDIA T4 and run:

```bash
python benchmark/setup_t4.py
```

This script removes Colab’s potentially incompatible TorchAudio package (not required for text inference), installs the pinned requirements including TorchVision, and verifies the Qwen2 import and a CUDA tensor operation. The Colab notebook runs the same setup script. If the check fails, stop before collecting GPU timings. Implement your own target-only baseline and practice replay around the published driver contract. Choose the internal layout and tools for your engine.

## Controlled replay comparison

For a like-for-like comparison, use a fixed 128-token prefill chunk in all variants. The baseline uses 128-token chunks by definition; set `PREFILL_CHUNK=128` for the optimized runs to disable adaptive chunk sizing. `replay.py` stores the module, variant, label, model size, trial count, and relevant environment settings in each result JSON.

On the T4, run three trials per workload:

```bash
python replay.py --module submission --variant ablation --label baseline_fixed128 --trials 3
BATCH=1 SAMELEN=1 PREFILL_CHUNK=128 python replay.py --module submission --variant optimized --label batch_same128 --trials 3
BATCH=0 SAMELEN=1 PREFILL_CHUNK=128 python replay.py --module submission --variant optimized --label nobatch_same128 --trials 3
python compare_runs.py --baseline baseline_fixed128 --candidates batch_same128 nobatch_same128
```

`compare_runs.py` checks complete token sequences against the baseline for each trial, then reports whether Burst makespan, Pressure makespan, and Pressure p95 TTFT stay within the 1.25x eligibility limits. This practice comparison is not a substitute for the private judge suite.

Each replay trial also stores a `debug_metrics` object. `forwards_per_step` lists the number of model calls in each `step`; `tokens_per_forward` gives the total input-token count for each call, grouped by step (a batched call counts one input token per stream). `queue_wait_ms` records time from when a request enters the engine's waiting queue until it is admitted as active. `stream_max_gap_ms` records each request's largest gap between consecutive token commits, or `0.0` if it emitted fewer than two tokens. Warmup and measured trials use separate fresh engines, so warmup counters are not included in timed-trial diagnostics.

## Independent exactness test

Before trusting timing results, run the adapter against a request-by-request reference on the pinned target and T4:

```bash
python test_exactness.py --input public-inputs.json --variants ablation optimized --batch 1 --samelen 1
```

The test computes each reference sequence independently, using 128-token prompt chunks, lowest-ID greedy tie-breaking, and the full requested output count even after EOS. It prints each request's first mismatch position and exits nonzero if any sequence differs. It also checks `adapter-canary.json` against a synthetic model to exercise tie handling and continuing after EOS. Passing these public tests is useful evidence, not a guarantee of matching the hidden judge suite.

## Diagnose fixed-seed stress mismatches

`stress_exactness.py` accepts CLI overrides, which are applied before importing `submission.py` (the adapter reads its environment settings at import time):

```bash
python stress_exactness.py 2 --batch 1 --samelen 0 --chunk 128
python stress_exactness.py 2 --only 17 --batch 1 --samelen 0 --chunk 128
python stress_exactness.py 2 --only 17 --batch 1 --samelen 0 --chunk 64
```

`--only` accepts either a request number or full ID, such as `17` or `stress-17`. For the full run, the diagnostic prints the focus request's co-batched streams and cache lengths; on mismatch it prints the reference and batched top-two token scores and margins at the first differing output position. Environment variables `BATCH`, `SAMELEN`, and `PREFILL_CHUNK` are used as defaults when their CLI arguments are omitted. The optimized engine currently clamps chunks to `MIN_CHUNK=64`, so `--chunk 32` is reported as a request but executes with a 64-token minimum; it is not a true 32-token experiment.

Optimized batched decoding uses `MARGIN_FALLBACK=1` by default. When the batched top-two logit gap is below `MARGIN_THRESHOLD` (currently `0.05`), only that request is decoded again alone using its original pre-batch KV cache. Set `MARGIN_FALLBACK=0` or pass `--margin-fallback 0` to `stress_exactness.py` to disable the mechanism for a controlled ablation. Replay JSON records the fallback count and threshold; stress-test output prints the count as well. This fallback is a safeguard that must still be checked against the exactness oracle and timed on the T4.

## Evaluation scope

The supplied pair is for practice. Official judging uses four private traces per benchmark family, with varied valid inputs and arrivals, with a scoring split of 70 numerical / 20 report / 10 live points. Read the evaluation envelope in the problem statement and aggregation rules in the scoring document. You do not need private fixtures to prepare a valid submission.

## Submit

Make your repository public before the submission deadline. Provide the GitHub URL and commit SHA as described in the event announcement. Include the hand-typed `report.pdf`, your raw `results/practice.json` measured on a Colab T4, and a documented command to rerun the experiment.

Generate the required combined public practice artifact on a T4 with this one command, after running the T4 setup and preparing `public-inputs.json`:

```bash
python practice.py --trials 3 --results results
```

The runner measures the supplied target-only reference as `baseline`, the batched engine with `BATCH=1 SAMELEN=0 PREFILL_CHUNK=128 MARGIN_FALLBACK=1` as `optimized`, and that same optimized engine with only `BATCH=0` as `ablation`. Each workload and variant gets three independently warmed trials; peak GPU memory is reset after each two-request warmup and before its timed replay. The runner validates required fields and trial counts before writing `results/practice.json`.

## References

- [Google Colab availability and usage limits](https://research.google.com/colaboratory/faq.html)
- [Pinned Qwen2.5-1.5B target](https://huggingface.co/Qwen/Qwen2.5-1.5B/tree/8faed761d45a263340a0528343f099c05c9a4323)
- [Pinned Qwen2.5-0.5B optional draft](https://huggingface.co/Qwen/Qwen2.5-0.5B/tree/060db6499f32faf8b98477b0a26969ef7d8b9987)
