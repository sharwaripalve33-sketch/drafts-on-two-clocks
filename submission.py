from __future__ import annotations

import os
import time

import torch
import torch.nn.functional as F
from transformers import DynamicCache

from typing import TYPE_CHECKING, Callable, Literal, Protocol, TypedDict

if TYPE_CHECKING:
    from transformers import Qwen2ForCausalLM

BATCH = os.environ.get("BATCH", "1") == "1"
SAMELEN = os.environ.get("SAMELEN", "0") == "1"
MARGIN_FALLBACK = os.environ.get("MARGIN_FALLBACK", "1") == "1"
MARGIN_THRESHOLD = 0.05
PREFILL_CHUNK = os.environ.get("PREFILL_CHUNK", "128")
if PREFILL_CHUNK != "adaptive":
    PREFILL_CHUNK = int(PREFILL_CHUNK)
    if PREFILL_CHUNK <= 0:
        raise ValueError("PREFILL_CHUNK must be a positive integer or 'adaptive'")

class Request(TypedDict): # input format
    request_id: str
    arrival_ms: float
    prompt_ids: list[int]
    output_tokens: int


class Engine(Protocol):
    def step(self, arrivals: list[Request], emit: Callable[[str, int], None]) -> None: ...


class Context(Protocol): #checklist for the object passed into the engine
    target: Qwen2ForCausalLM
    device: str
    eos_id: int 
    max_active: int #maximum number of requests the engine can work on at once.

class Req:  # so this just shows the veryyy first request that comes in, and then the engine will handle it so KV cache and pos and emitted tokens are everything 0 now they will get stored here for new requests comes next
    def __init__(self, r):
        self.id = r["request_id"]
        self.prompt = r["prompt_ids"]
        self.out_n = r["output_tokens"]
        self.cache = None
        self.pos = 0          # prompt tokens already prefilled
        self.emitted = 0
        self.last = None      # last emitted token
        self.queued_at = time.perf_counter()

class BaselineEngine: #simple version of the request processor. It keeps track of the model, its device, a waiting queue, and active requests
    def __init__(self, context):
        self.model = context.target
        self.dev = context.device
        self.max_active = context.max_active
        self.waiting = []
        self.active = []
        self.diagnostics = {
            "forwards_per_step": [],
            "tokens_per_forward": [],
            "queue_wait_ms": {},
            "margin_fallbacks": 0,
        }
        self._current_tokens_per_forward = None

    def _begin_step(self):
        self._current_tokens_per_forward = []

    def _record_forward(self, input_tokens):
        self._current_tokens_per_forward.append(input_tokens)

    def _end_step(self):
        self.diagnostics["forwards_per_step"].append(
            len(self._current_tokens_per_forward)
        )
        self.diagnostics["tokens_per_forward"].append(
            self._current_tokens_per_forward
        )
        self._current_tokens_per_forward = None

    @torch.no_grad()
    def step(self, arrivals, emit):
        self._begin_step()
        # 1. add new arrivals to the waiting line
        for r in arrivals:
            self.waiting.append(Req(r))

        # 2. admit from waiting to active (FIFO, max 8)
        while len(self.active) < self.max_active and self.waiting:
            req = self.waiting.pop(0)
            self.diagnostics["queue_wait_ms"][req.id] = (
                time.perf_counter() - req.queued_at
            ) * 1000
            self.active.append(req)

        # 3. decode: one token for every request whose prompt is fully read
        for req in self.active: # a prompt is fully processed/read when prefill has read all its tokens into model's KV cache.
            if req.pos == len(req.prompt) and req.emitted < req.out_n:
                token = torch.tensor([[req.last]], device=self.dev)
                self._record_forward(token.numel())
                out = self.model(input_ids=token, past_key_values=req.cache, use_cache=True)
                req.cache = out.past_key_values
                nxt = out.logits[:, -1, :].argmax(dim=-1).item()
                req.last = nxt
                req.emitted += 1
                emit(req.id, nxt)

        # 4. prefill: ONE 128-token chunk for the oldest request still reading its prompt
        for req in self.active:
            if req.pos < len(req.prompt):
                end = min(req.pos + 128, len(req.prompt))
                piece = torch.tensor([req.prompt[req.pos:end]], device=self.dev)
                self._record_forward(piece.numel())
                out = self.model(input_ids=piece, past_key_values=req.cache, use_cache=True)
                req.cache = out.past_key_values
                req.pos = end
                if end == len(req.prompt):          # last chunk: first answer token
                    first = out.logits[:, -1, :].argmax(dim=-1).item()
                    req.last = first
                    req.emitted += 1
                    emit(req.id, first)
                break                                # only one chunk per step

        # 5. drop requests that have emitted all their tokens
        self.active = [r for r in self.active if r.emitted < r.out_n]
        self._end_step()

BUDGET_MS = float(os.environ.get("BUDGET_MS", 250))   # target length of one step
MIN_CHUNK, MAX_CHUNK = 64, 1024

class OptimizedEngine(BaselineEngine):  #optimized engine still generates tokens one at a time for each request
    def __init__(self, context):  
        super().__init__(context)
        self.ms_tok = 0.3      # learned: ms per prefill token
        self.ms_dec = 40.0     # learned: ms for one whole decode round

    def _now(self):
        if str(self.dev).startswith("cuda") and torch.cuda.is_available():
            torch.cuda.synchronize()
        return time.perf_counter()

    def _forward(self, req, ids):
        input_ids = torch.tensor([ids], device=self.dev)
        self._record_forward(input_ids.numel())
        out = self.model(input_ids=input_ids,
                         past_key_values=req.cache, use_cache=True)
        req.cache = out.past_key_values
        return out.logits[:, -1, :].argmax(dim=-1).item()

    def _batched_decode(self, reqs):
        original_caches = [r.cache for r in reqs]
        lens = [r.cache.layers[0].keys.shape[2] for r in reqs]   # tokens cached per request
        L, B = max(lens), len(reqs)
        data = []
        for i in range(len(reqs[0].cache.layers)):               # stack caches, left-padded
            ks, vs = [], []
            for r, n in zip(reqs, lens):
                k, v = r.cache.layers[i].keys, r.cache.layers[i].values
                if L > n:
                    k = F.pad(k, (0, 0, L - n, 0))
                    v = F.pad(v, (0, 0, L - n, 0))
                ks.append(k); vs.append(v)
            data.append((torch.cat(ks, 0), torch.cat(vs, 0)))
        mask = torch.zeros(B, L + 1, dtype=torch.long, device=self.dev)
        for b, n in enumerate(lens):
            mask[b, L - n:] = 1                                  # 1 = real token, 0 = padding
        ids = torch.tensor([[r.last] for r in reqs], device=self.dev)
        pos = torch.tensor([[n] for n in lens], device=self.dev)  # true position of new token
        self._record_forward(ids.numel())
        out = self.model(input_ids=ids, attention_mask=mask, position_ids=pos,
                         past_key_values=DynamicCache(ddp_cache_data=data), use_cache=True)
        logits = out.logits[:, -1, :]
        tokens = logits.argmax(dim=-1).tolist()
        gaps = None
        if MARGIN_FALLBACK:
            top2 = torch.topk(logits, k=2, dim=-1).values.float()
            gaps = top2[:, 0] - top2[:, 1]

        for b, (r, n) in enumerate(zip(reqs, lens)):             # give each request its cache back
            if gaps is not None and gaps[b].item() < MARGIN_THRESHOLD:
                r.cache = original_caches[b]
                tokens[b] = self._forward(r, [r.last])
                self.diagnostics["margin_fallbacks"] += 1
            else:
                r.cache = DynamicCache(ddp_cache_data=[
                    (lay.keys[b:b + 1, :, L - n:, :].contiguous(),
                     lay.values[b:b + 1, :, L - n:, :].contiguous())
                    for lay in out.past_key_values.layers])
        return tokens

    @torch.no_grad()
    def step(self, arrivals, emit):  #request handeling
        self._begin_step()
        for r in arrivals:
            self.waiting.append(Req(r))
        while len(self.active) < self.max_active and self.waiting:
            req = self.waiting.pop(0)
            self.diagnostics["queue_wait_ms"][req.id] = (
                time.perf_counter() - req.queued_at
            ) * 1000
            self.active.append(req)
#if three requests are ready to generate their next token, the optimized engine can pass them through the model together (decode batching)
        # decode all ready streams in ONE forward
        ready = [r for r in self.active if r.pos == len(r.prompt) and r.emitted < r.out_n]
        n_dec = len(ready)
        if ready:
            t0 = self._now()
            groups = {}
            for r in ready:
                key = r.cache.layers[0].keys.shape[2] if SAMELEN else 0
                groups.setdefault(key, []).append(r)
            for grp in groups.values():
                if BATCH and len(grp) > 1:
                    toks = self._batched_decode(grp)
                else:
                    toks = [self._forward(r, [r.last]) for r in grp]
                for r, t in zip(grp, toks):
                    r.last = t; r.emitted += 1; emit(r.id, t)
            self.ms_dec = 0.8 * self.ms_dec + 0.2 * (self._now() - t0) * 1000

        # prefill: shortest remaining prompt first, chunk sized to the time budget
        todo = [r for r in self.active if r.pos < len(r.prompt)]
        if todo:
            req = min(todo, key=lambda r: len(r.prompt) - r.pos)
            if PREFILL_CHUNK != "adaptive":
                chunk = PREFILL_CHUNK
            elif n_dec == 0:
                chunk = MAX_CHUNK
            else:
                chunk = int((BUDGET_MS - self.ms_dec) / self.ms_tok)
            chunk = max(MIN_CHUNK, min(MAX_CHUNK, chunk))
            end = min(req.pos + chunk, len(req.prompt))
            t1 = self._now()
            tok = self._forward(req, req.prompt[req.pos:end])
            self.ms_tok = 0.8 * self.ms_tok + 0.2 * (self._now() - t1) * 1000 / (end - req.pos)
            req.pos = end
            if end == len(req.prompt):
                req.last = tok; req.emitted += 1; emit(req.id, tok)

        self.active = [r for r in self.active if r.emitted < r.out_n]
        self._end_step()
        
        
def make_engine(context: Context, variant: Literal["optimized", "ablation"]) -> Engine:
    if variant == "ablation":
        return BaselineEngine(context)
    return OptimizedEngine(context)



