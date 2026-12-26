ī# Project rules: Drafts on Two Clocks
- Python inference engine for Qwen2.5-1.5B FP16 on one T4. Entry: submission.py make_engine(context, variant).
- Exact greedy output is top priority: per-position argmax, lowest token ID wins ties, exactly output_tokens tokens per request (EOS is an ordinary token). Never trade exactness for speed.
- One mechanism per change, behind an env flag, with the safe behavior as default.
- Never infer workload from request_id, read future arrivals, buffer ready tokens, or reuse prompt state across timed trials.
- Call emit(request_id, token_id) inside step as soon as a token is ready, max 8 commits per request per step.
- You cannot run the T4. Give me the Colab cell to run, then wait for my output.
- Never claim T4 timings. Keep failed runs and their JSON.
- Counters must not change tokens, and must reset after warmup.
- Inspect the actual files before editing. Ask if anything is unclear.