import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

name = "Qwen/Qwen2.5-0.5B"
tok = AutoTokenizer.from_pretrained(name)
model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float16).to("cuda").eval()

@torch.no_grad()#decorator to disable gradient calculation cause we don't need it for training, which saves memory and speeds up computations
def prefill(model, prompt_ids):
    out = model(input_ids=prompt_ids, use_cache=True)
    cache = out.past_key_values
    first_token = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
    return cache, first_token

@torch.no_grad()
def decode_one(model, token, cache):
    out = model(input_ids=token, past_key_values=cache, use_cache=True)
    cache = out.past_key_values
    next_token = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
    return next_token, cache

# test
ids = tok("The capital of France is", return_tensors="pt").input_ids.to("cuda") #tokenizer : text->tokenIDs
cache, t = prefill(model, ids)
result = [t.item()]
for _ in range(9): # number instead of EOS(end of sequence)
    t, cache = decode_one(model, t, cache)
    result.append(t.item())
print(tok.decode(result))

@torch.no_grad()
def prefill_chunked(model, prompt_ids, chunk=128):
    cache = None
    T = prompt_ids.shape[1]
    for start in range(0, T, chunk):
        piece = prompt_ids[:, start: start + chunk]        # end of this piece
        out = model(input_ids=piece, past_key_values= cache, use_cache=True)
        cache = out.past_key_values #this is KV cache for the next chunk, which is used in the next iteration of the loop
    first_token = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
    return cache, first_token

long_ids = tok("hello world " * 100, return_tensors="pt").input_ids.to("cuda")
_, a = prefill(model, long_ids)
_, b = prefill_chunked(model, long_ids, chunk=64)
print(a.item(), b.item(), a.item() == b.item())

import time

def timed(fn):
    torch.cuda.synchronize()          # wait for the GPU to finish earlier work
    t0 = time.perf_counter()
    fn()
    torch.cuda.synchronize()          # wait for this work to finish
    return (time.perf_counter() - t0) * 1000   # milliseconds

ids768 = tok("hello world " * 400, return_tensors="pt").input_ids[:, :768].to("cuda")
cache, tok1 = prefill(model, ids768)

print("one decode step:", timed(lambda: decode_one(model, tok1, cache)), "ms")
for c in [64, 128, 256, 768]:
    ms = timed(lambda: prefill_chunked(model, ids768, chunk=c))
    print("chunk", c, "->", ms, "ms total")