import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from submission import make_engine

name = "Qwen/Qwen2.5-0.5B"
tok = AutoTokenizer.from_pretrained(name)
model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float16).to("cuda").eval()

class Ctx: pass
ctx = Ctx()
ctx.target = model
ctx.device = "cuda"
ctx.eos_id = tok.eos_token_id
ctx.max_active = 8

# ---- build 12 requests: mixed prompt lengths and output sizes ----
topics = ["Cats sleep a lot.", "The sea is deep.", "Trains run on tracks.", "Bread needs yeast.",
          "Stars are far away.", "Rain falls from clouds.", "Birds can fly.", "Coffee is brewed hot.",
          "Mountains are tall.", "Books hold stories.", "Rivers flow to the sea.", "Clocks measure time."]
lengths = [20, 130, 300]      # prompt lengths, cycled
outputs = [5, 10, 24]         # output sizes, cycled

reqs = []
for i in range(12):
    text = topics[i] + " " + ("The quick brown fox jumps over the lazy dog. " * 60)
    ids = tok(text).input_ids[: lengths[i % 3]]
    reqs.append({"request_id": f"r{i}", "arrival_ms": 0, "prompt_ids": ids,
                 "output_tokens": outputs[i % 3]})

# ---- arrivals: 2 requests per step, so they trickle in ----
schedule = {}
for i, r in enumerate(reqs):
    schedule.setdefault(i // 2, []).append(r)

out = {r["request_id"]: [] for r in reqs}

def emit(rid, token):
    assert isinstance(token, int), "token must be a Python int"
    out[rid].append(token)

# ---- run the engine ----
eng = make_engine(ctx, "optimized")
max_active = 0
for step in range(5000):
    eng.step(schedule.get(step, []), emit)
    max_active = max(max_active, len(eng.active))
    assert len(eng.active) <= 8, "more than 8 active!"
    if all(len(out[r["request_id"]]) == r["output_tokens"] for r in reqs):
        break
print("finished in", step + 1, "steps, max active =", max_active)

# ---- compare with HuggingFace generate ----
all_ok = True
for r in reqs:
    ids, n = r["prompt_ids"], r["output_tokens"]
    inp = torch.tensor([ids]).cuda()
    ref = model.generate(inp, attention_mask=torch.ones_like(inp),
                         max_new_tokens=n, do_sample=False)[0][len(ids):].tolist()
    if len(ref) < n:
        print(r["request_id"], "reference stopped early at EOS, skipped")
        continue
    ok = out[r["request_id"]] == ref
    all_ok = all_ok and ok
    print(r["request_id"], "prompt", len(ids), "out", n, "->", ok)
print("ALL OK" if all_ok else "SOME MISMATCH")