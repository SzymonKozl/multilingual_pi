"""Minimal HF transformers helpers shared by the agent and the translator."""
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def pick_device(device: str = "auto") -> str:
    return ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device


def load_hf(model_id: str, device: str = "auto", dtype: str = "bfloat16"):
    device = pick_device(device)
    if device == "cpu":  # optional Qwen3.5 kernels are CUDA-only but get picked whenever installed -> torch fallback
        for pkg in ("causal_conv1d", "fla"):
            sys.modules.setdefault(pkg, None)
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=getattr(torch, dtype), device_map=device
    ).eval()
    return tok, model


def sampling_kwargs(temperature: float, top_p: float = 1.0, top_k: int = 0, **extra) -> dict:
    if temperature <= 0:
        return {"do_sample": False, **extra}
    return {"do_sample": True, "temperature": temperature, "top_p": top_p, "top_k": top_k, **extra}


@torch.inference_mode()
def generate(tok, model, prompt: str, max_new_tokens: int, **gen) -> str:
    """Generate a continuation of an already chat-templated prompt."""
    ids = tok(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
    # some checkpoints lack generation_config.json -> eos falls back to <|endoftext|>; also stop at end-of-turn
    eos = model.generation_config.eos_token_id
    eos = sorted({*(eos if isinstance(eos, list) else [eos] if eos is not None else []), tok.eos_token_id})
    out = model.generate(**ids, max_new_tokens=max_new_tokens, pad_token_id=tok.pad_token_id,
                         eos_token_id=eos, **gen)
    return tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True)
