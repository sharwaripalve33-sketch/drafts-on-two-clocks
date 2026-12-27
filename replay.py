import argparse, importlib, json, os, time, torch, transformers
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForCausalLM

ap = argparse.ArgumentParser()
ap.add_argument("--small", action="store_true")      # laptop test with the 0.5B model
ap.add_argument("--module", default="submission")    # which file holds make_engine
ap.add_argument("--variant", default="optimized")    # passed to make_engine
ap.add_argument("--label", default="baseline")       # name used in the results file
ap.add_argument("--trials", type=int, default=3)
ap.add_argument("--results", type=Path, default=Path("results"))
args = ap.parse_args()

mod = importlib.import_module(args.module)
make_engine = mod.make_engine
if args.small:
    name, rev = "Qwen/Qwen2.5-0.5B", None
else:
    name, rev = "Qwen/Qwen2.5-1.5B", "8faed761d45a263340a0528343f099c05c9a4323"
tok = AutoTokenizer.from_pretrained(name, revision=rev)
model = AutoModelForCausalLM.from_pretrained(name, revision=rev, dtype=torch.float16).to("cuda").eval()

class Ctx: pass
ctx = Ctx(); ctx.target = model; ctx.device = "cuda"
ctx.eos_id = tok.eos_token_id; ctx.max_active = 8

def run(reqs, ctx, steady_ids=(), delayed=()):
    reqs = sorted(reqs, key=lambda r: r["arrival_ms"])
    eng = make_engine(ctx, args.variant)
    everyone = list(reqs) + list(delayed)
    out = {r["request_id"]: [] for r in everyone}
    times = {r["request_id"]: [] for r in everyone}
    sched = {r["request_id"]: r["arrival_ms"] for r in reqs}
    t0 = time.perf_counter()
    now = lambda: (time.perf_counter() - t0) * 1000
    pending, released = list(reqs), []
    state = {"trigger": None}

    def emit(rid, token):
        out[rid].append(token)
        times[rid].append(now())
        if state["trigger"] is None and rid in steady_ids and len(out[rid]) == 4:
            state["trigger"] = now()
            for r in delayed:
                when = state["trigger"] + r["arrival_ms"]
                sched[r["request_id"]] = when
                pending.append({**r, "arrival_ms": when})
            pending.sort(key=lambda r: r["arrival_ms"])

    while True:
        due = []
        while pending and pending[0]["arrival_ms"] <= now():
            r = pending.pop(0); due.append(r); released.append(r)
        busy = any(len(out[r["request_id"]]) < r["output_tokens"] for r in released)
        if not due and not busy:
            if not pending: break
            time.sleep(max(0, pending[0]["arrival_ms"] - now()) / 1000)
            continue
        eng.step(due, emit)
    return out, times, sched, getattr(eng, "diagnostics", {})

data = json.load(open("public-inputs.json"))
warm = [{"request_id": "w0", "arrival_ms": 0, "prompt_ids": [17] * 32, "output_tokens": 3},
        {"request_id": "w1", "arrival_ms": 0, "prompt_ids": [21] * 160, "output_tokens": 3}]

def timed_run(reqs, steady_ids=(), delayed=()):
    run(warm, ctx)                                    # warmup uses a separate fresh engine
    torch.cuda.reset_peak_memory_stats()
    out, times, sched, diagnostics = run(reqs, ctx, steady_ids, delayed)
    peak = torch.cuda.max_memory_allocated() / 2**20
    stream_max_gap_ms = {
        request_id: max(
            (later - earlier for earlier, later in zip(commits, commits[1:])),
            default=0.0,
        )
        for request_id, commits in times.items()
    }
    return {"peak_allocated_mib": peak, "token_ids": out,
            "scheduled_arrival_ms": sched, "commit_ms": times,
            "debug_metrics": {
                **diagnostics,
                "stream_max_gap_ms": stream_max_gap_ms,
            }}

steady = [r for r in data["pressure"] if r["steady"]]
rest = [r for r in data["pressure"] if not r["steady"]]
sids = {r["request_id"] for r in steady}

results = {"burst": [], "pressure": []}
for trial in range(args.trials):
    b = timed_run(data["burst"])
    ttft = sorted(b["commit_ms"][r["request_id"]][0] - r["arrival_ms"] for r in data["burst"])
    p = timed_run(steady, sids, rest)
    gaps = sorted(max(y - x for x, y in zip(t, t[1:])) for t in (p["commit_ms"][i] for i in sids))
    print(f"trial {trial}: burst p95 TTFT {ttft[11]:.0f} ms | pressure p95 worst gap {gaps[3]:.0f} ms")
    for label, run_data in (("burst", b), ("pressure", p)):
        metrics = run_data["debug_metrics"]
        steps = metrics.get("forwards_per_step", [])
        mean_forwards = sum(steps) / len(steps) if steps else 0.0
        max_queue_wait = max(metrics.get("queue_wait_ms", {}).values(), default=0.0)
        print(f"  {label} debug: {len(steps)} steps, "
              f"{mean_forwards:.2f} forwards/step, "
              f"max queue wait {max_queue_wait:.3f} ms, "
              f"margin fallbacks {metrics.get('margin_fallbacks', 0)}")
    results["burst"].append(b); results["pressure"].append(p)

args.results.mkdir(parents=True, exist_ok=True)
env = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
       "transformers": transformers.__version__, "target_revision": rev}
run_config = {
    "module": args.module,
    "variant": args.variant,
    "label": args.label,
    "small_model": args.small,
    "trials": args.trials,
    "batch": os.environ.get("BATCH", "1"),
    "samelen": os.environ.get("SAMELEN", "0"),
    "budget_ms": os.environ.get("BUDGET_MS", "250"),
    "prefill_chunk": os.environ.get("PREFILL_CHUNK", "adaptive"),
    "margin_fallback": os.environ.get("MARGIN_FALLBACK", "1"),
    "margin_threshold": getattr(mod, "MARGIN_THRESHOLD", None),
}
fn = args.results / f"run_{args.label}{'_small' if args.small else ''}.json"
with open(fn, "w", encoding="utf-8") as f:
    json.dump({"environment": env, "run_config": run_config, "workloads": results}, f)
print("saved", fn)