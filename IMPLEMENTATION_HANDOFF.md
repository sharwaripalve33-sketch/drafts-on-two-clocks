# Drafts on Two Clocks — implementation handoff

This document summarizes the project goal, work already present in the workspace, user-reported Colab evidence, unresolved tests, and a safe next-step sequence. It is intended to be given to another AI or developer as project context. Verify the current workspace before changing files; do not assume that a result mentioned in chat is saved locally.

## Project goal and scoring constraints

The project is an inference-engine hackathon adapter for the pinned Qwen2.5-1.5B target, evaluated on one NVIDIA T4. The adapter exports `make_engine(context, variant)` from `submission.py`.

The engine must:

- Emit exactly the requested number of tokens for each request, including tokens after EOS.
- Match the reference greedy token at every position; lowest token ID wins exact-logit ties.
- Handle up to eight active requests, valid prompt lengths of 1–768 target-token IDs, output lengths of 1–64, and varied arrivals.
- Call the emit callback during `step`, without delaying commits or inferring workload identity.

Numerical points are 30 for exact greedy output, 20 for Burst p95 time-to-first-token, and 20 for Streaming Pressure p95 worst inter-token gap. Latency points for a trace are zero if any request is inexact in any of its three optimized trials or if the relevant eligibility guards fail. The speedup reward saturates at 2x. Pressure eligibility requires both median makespan and median p95 TTFT to be within 1.25x baseline; Burst eligibility requires median makespan within 1.25x baseline.

The report/reproducibility component is 20 points and the live check is 10 points. The report must be the team’s own technical narrative and disclose AI assistance where applicable.

## Current workspace and what is present

### Engine and controlled-run support

- `submission.py` has both `BaselineEngine` and `OptimizedEngine`.
- Optimized prefill supports `PREFILL_CHUNK=128` for controlled experiments and retains `PREFILL_CHUNK=adaptive` as its default.
- Decode batching is controlled by `BATCH`; equal-cache-length grouping is controlled by `SAMELEN`.
- Batching remains a numerical-risk area: same-length grouping avoids padding unlike cache lengths, but does not guarantee bit-identical batched arithmetic.
- `replay.py` runs one selected variant at a time, records labels and environment settings in newer run output, and writes `results/run_<label>.json`.
- `compare_runs.py` compares candidate token streams against a baseline and checks the public-run latency guards. It recognizes:
  - `batch_same128` → `BATCH=1`, `SAMELEN=1`
  - `nobatch_same128` → `BATCH=0`, `SAMELEN=1`
  - `batch_mixed128` → `BATCH=1`, `SAMELEN=0`
  It also requires fixed-128 metadata on the baseline and candidates.

### Independent exactness test

- `test_exactness.py` independently generates per-request references using 128-token prompt chunks, lowest-index argmax tie handling, and the complete requested output count after EOS.
- It checks the public Burst and Pressure prompts and reports the first mismatch per request at a zero-based token position.
- It checks `adapter-canary.json`, a synthetic tied-logit/EOS fixture. The canary tests the adapter contract but is not a replacement for the real target-model test.
- Local syntax and canary checks were reported as passing in the development session; the actual target-model check must be run on the T4.

### Notebook and kit

- The current notebook is `AI_PS1_ColabFile.ipynb` (not the earlier filename `AI_PS1_(1).ipynb`).
- Notebook cells 0–9 are the Step 1 setup, fixed-128 runs, and comparison. In the saved notebook, those cells have execution counts. The Step 2 independent test and Step 3 mixed-length cells are present but have no saved execution output in the workspace copy.
- The Step 3 cells were added to:
  1. Check mixed-length exactness with `BATCH=1`, `SAMELEN=0`, `PREFILL_CHUNK=128`.
  2. Require the exactness cell to pass in the same notebook session before running timing.
  3. Run three replay trials with label `batch_mixed128`.
  4. Compare the result against `baseline_fixed128`.
- `kit.zip` was refreshed to contain `compare_runs.py`, `test_exactness.py`, and `adapter-canary.json` along with the kit’s benchmark scripts and adapter. Upload the current ZIP with the current notebook; rerun the notebook’s unzip/setup cell if the Colab runtime might still have an older extracted kit.

### Evidence: distinguish user-reported from locally saved

1. The user reports that the Step 1 Colab cells completed and the checker returned successfully. The notebook copy has completed Step 1 cells, but it does not preserve the checker’s full printed ratios in the saved output.
2. The user supplied a Colab screenshot ending with `ALL EXACTNESS CHECKS PASSED` and showing optimized public-request checks. Treat this as evidence that the pictured Step 2 run passed, but the current notebook copy does not save that output.
3. The current local `results/` folder contains only `run_baseline.json` and `run_baseline_small.json`. They have no `run_config` metadata, so do not treat them as trusted current fixed-128 comparison inputs. The small-model result is from an RTX 3050 laptop and is not T4 timing evidence.
4. No local `run_baseline_fixed128.json`, `run_batch_same128.json`, `run_nobatch_same128.json`, or `run_batch_mixed128.json` was found at handoff inspection. Colab’s `/content/kit/results` may still contain the relevant files if the same runtime/session is alive; confirm them there.
5. The mixed-length (`SAMELEN=0`) exactness and timing experiment is still pending. Do not call Step 3 complete until the T4 run passes exactness and the checker reports acceptable guards.

## Work plan

### Phase 1 — Recover and verify trusted T4 artifacts

**Goal:** Make sure comparisons use files from the intended model, device, and settings.

1. In Colab, use the current `AI_PS1_ColabFile.ipynb` and current `kit.zip`.
2. Ensure the current kit is extracted into `/content/kit`; rerun the setup/input-preparation cell if the runtime restarted or may have an old extraction.
3. Inspect `results/run_*.json` metadata. Trust a result only when its `run_config`, model revision, GPU, and trial counts match its filename and intended configuration.
4. If `baseline_fixed128` is absent or not verifiable, rerun the Step 1 baseline (`variant=ablation`, label `baseline_fixed128`, fixed chunk 128). Re-run the same-length and no-batch comparisons if their result artifacts are missing.
5. Preserve raw JSON and copy/download it before the Colab runtime is lost.

**Exit check:** baseline is an ablation run on the pinned target and T4, with fixed-128 prefill and three trials for both public workloads; candidate files record their true variants and settings.

### Phase 2 — Establish fixed-128 batching control results

**Goal:** Separate decode batching from adaptive prefill.

Use the fixed-128 baseline and compare:

- `nobatch_same128`: optimized variant, `BATCH=0`, `SAMELEN=1`, `PREFILL_CHUNK=128`.
- `batch_same128`: optimized variant, `BATCH=1`, `SAMELEN=1`, `PREFILL_CHUNK=128`.

Compare all output tokens on every trial, then calculate the Burst makespan, Pressure makespan, and Pressure p95 TTFT ratios. Each required ratio must be at most 1.25 for latency eligibility. This pair isolates the benefit/risk of batching streams with equal cache lengths; it does not prove that batched math always matches single-stream math.

**Exit check:** all expected run metadata is correct; exactness has been checked across all three trials; every applicable guard is reported; retain failures as evidence rather than hiding them.

### Phase 3 — Test mixed cache lengths (current next action)

**Goal:** Determine whether allowing streams with different cache lengths to share a padded batch changes exactness or timing.

1. Run the new Step 3 exactness cell with `BATCH=1`, `SAMELEN=0`, and fixed prefill 128.
2. If the oracle comparison reports any mismatch, stop before the timing cell. Record request ID, zero-based position, expected token, and actual token.
3. If exactness passes, run the three-trial replay under `batch_mixed128`.
4. Run its comparison against the trusted fixed-128 baseline. Require exact tokens and all guard ratios ≤1.25 before calling it an eligible candidate.
5. Save/download the JSON and full output.

**Exit check:** the independent exactness cell passes, the replay contains three trials for each public workload, and the comparison reports exact tokens and eligible guards. A synthetic/local checker pass alone is not sufficient.

### Phase 4 — Diagnose and address any mismatch (only if observed)

Do not add a guessed `MARGIN` threshold before obtaining a reproducible mismatch.

1. Reproduce the mismatch with the independent oracle under the same target revision, T4, and fixed-128 prefill.
2. Find the first differing token; inspect that request’s prompt/cache length, decode step, logits, and top-two margin in both single and batched execution.
3. Check tie semantics explicitly. Do not let `topk` choose the committed token on ties; use a deterministic lowest-token-ID argmax.
4. If trying a margin-triggered single-request fallback, preserve each request’s original cache until the fallback decision. The standalone recomputation must use that original per-request cache, not a cache already modified by the batched forward.
5. Treat the margin as a heuristic, not a proof. Reset diagnostic counters after warmup and before each timed replay. Run the full independent exactness test for the fallback candidate on all public requests, then run all three replay trials and guards.
6. If batching remains inexact, keep the exact no-batching configuration as the safe fallback; report the failed experiment honestly.

**Exit check:** every emitted sequence and count matches the independent oracle for all public requests under the exact candidate settings. No latency score should be claimed for an inexact trace.

### Phase 5 — Reintroduce adaptive prefill as a separate variable

Only after fixed-128 batching is exact:

1. Change only `PREFILL_CHUNK` from fixed 128 to `adaptive`, keeping the chosen batching setting fixed.
2. Run the exactness oracle first. Adaptive chunk shapes can alter floating-point results even when the concatenated prompt tokens are the same.
3. If exact, take three fresh T4 trials per workload, compare against the appropriate baseline, and check guard eligibility.
4. Keep adaptive prefill only if correctness and required latency guards pass. Otherwise retain fixed-128 chunks.

**Exit check:** an adaptive candidate is independently exact and all timing eligibility checks pass; otherwise record it as a tested regression and retain the known-safe configuration.

### Phase 6 — Final public practice artifact and report

The current `replay.py` writes one variant and one labeled JSON file. The required submission has a combined `results/practice.json` structure:

- `environment`: `gpu`, `torch`, `transformers`, and `target_revision`.
- `workloads.burst` and `workloads.pressure`.
- For each workload, `baseline`, `optimized`, and `ablation`, each with three `trials`.
- Each trial includes `peak_allocated_mib`, `token_ids`, `scheduled_arrival_ms`, and `commit_ms`.

Implement or adapt a final experiment runner to produce this exact structure, without replacing the useful diagnostic `replay.py` format. Ensure memory counters reset after warmup before every fresh timed replay. Provide one README command that recreates the required practice JSON. The report must include the hypothesis, engine/cache design, exactness and timing results, peak memory, a measured mechanism or counter, limitations/failures, contributions, reused code, and AI-assisted coding disclosure. The team must write the technical narrative itself.

**Exit check:** rerunning the documented command from a clean checkout creates the required file and schema; raw run data supports every report number.

### Phase 7 — Submission readiness

1. Run the final public exactness and practice workflow on the intended T4 environment.
2. Check all required paths: `README.md`, `submission.py`, `requirements.txt` (empty is acceptable if no extra dependencies), `report.pdf`, and `results/practice.json`.
3. Make the repository public and submit its URL and full commit SHA using the event instructions.
4. Prepare to explain one scheduler/cache decision and the measured timestamp or counter that supports the explanation.

## Guidance for the next AI

- First inspect the current files and Colab artifacts; do not assume prior chat output equals saved evidence.
- The immediate pending experiment is the T4 `batch_mixed128` exactness test, then replay/guards only if exact.
- Do not alter adaptive behavior while testing fixed-128 batching.
- Do not implement the margin fallback unless there is a measured, reproducible mismatch.
- Do not use the RTX 3050 or small model to claim T4 timing or official-model exactness.
- Do not claim that public tests guarantee private-trace performance.
- Report results and limitations honestly; preserve failing runs for analysis.
