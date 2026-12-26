from __future__ import annotations
import torch

from typing import TYPE_CHECKING, Callable, Literal, Protocol, TypedDict

if TYPE_CHECKING:
    from transformers import Qwen2ForCausalLM

class Request(TypedDict):
    request_id: str
    arrival_ms: float
    prompt_ids: list[int]
    output_tokens: int


class Engine(Protocol):
    def step(self, arrivals: list[Request], emit: Callable[[str, int], None]) -> None: ...


class Context(Protocol):
    target: Qwen2ForCausalLM
    device: str
    eos_id: int
    max_active: int

class Req:
    def __init__(self, r):
        self.id = r["request_id"]
        self.prompt = r["prompt_ids"]
        self.out_n = r["output_tokens"]
        self.cache = None
        self.pos = 0          # prompt tokens already prefilled
        self.emitted = 0
        self.last = None      # last emitted token

class BaselineEngine:
    def __init__(self, context):
        self.model = context.target
        self.dev = context.device
        self.max_active = context.max_active
        self.waiting = []
        self.active = []

    @torch.no_grad()
    def step(self, arrivals, emit):
        # 1. add new arrivals to the waiting line
        for r in arrivals:
            self.waiting.append(Req(r))

        # 2. admit from waiting to active (FIFO, max 8)
        while len(self.active) < self.max_active and self.waiting:
            self.active.append(self.waiting.pop(0))

        # 3. decode: one token for every request whose prompt is fully read
        for req in self.active:
            if req.pos == len(req.prompt) and req.emitted < req.out_n:
                token = torch.tensor([[req.last]], device=self.dev)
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

def make_engine(context: Context, variant: Literal["optimized", "ablation"]) -> Engine:
    """Use context.target, context.device, context.eos_id and context.max_active."""
    return BaselineEngine(context)


