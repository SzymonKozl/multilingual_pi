"""Minimal HF transformers helpers shared by the agent and the translator."""
import contextlib
import glob
import os
import sys

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, CompressedTensorsConfig


def pick_device(device: str = "auto") -> str:
    return ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device


def _quant_method(model_id: str) -> str:
    """quant_method of a pre-quantized checkpoint, "None" if there is none. E.g. "gemma" for
    gemma-4-E2B-it-qat-mobile-transformers, "compressed-tensors" for granite-4.2-3b-fp8."""
    qc = getattr(AutoConfig.from_pretrained(model_id), "quantization_config", None)
    method = qc.get("quant_method") if isinstance(qc, dict) else getattr(qc, "quant_method", None)
    return str(getattr(method, "value", method))


@contextlib.contextmanager
def _gemma_quant_scale_fix(model_id: str):
    """Work around a transformers bug when loading Gemma QAT checkpoints (quant_method "gemma").

    `QuantizedEmbedding` always allocates `embedding_scale` as [V, 1], but e.g. gemma-4-E2B-it-qat-*
    stores block-wise scales for `embed_tokens_per_layer` ([V, num_layers]) -> load fails with a size
    mismatch. Its dequant already handles blocks (block = dim // scale.shape[-1]); only the allocated
    shape is wrong, so resize the param to the checkpoint's shape before weights get loaded.
    """
    from huggingface_hub import snapshot_download
    from safetensors import safe_open
    from transformers.integrations import gemma_quant

    path = model_id if os.path.isdir(model_id) else snapshot_download(model_id, allow_patterns=["*.safetensors"])
    shapes = {}
    for f in glob.glob(os.path.join(path, "*.safetensors")):
        with safe_open(f, "pt") as st:
            shapes |= {k: tuple(st.get_slice(k).get_shape()) for k in st.keys() if k.endswith(".embedding_scale")}

    orig = gemma_quant.replace_with_quant_layers

    def patched(model, *args, **kwargs):
        model = orig(model, *args, **kwargs)
        for name, mod in model.named_modules():
            shape = shapes.get(f"{name}.embedding_scale")
            if isinstance(mod, gemma_quant.QuantizedEmbedding) and shape and shape != tuple(mod.embedding_scale.shape):
                assert mod.embedding_dim % shape[-1] == 0, (name, shape, mod.embedding_dim)
                mod.embedding_scale = torch.nn.Parameter(torch.ones(shape, dtype=torch.float32), requires_grad=False)
        return model

    gemma_quant.replace_with_quant_layers = patched
    try:
        yield
    finally:
        gemma_quant.replace_with_quant_layers = orig


def _gemma_quant_fast(model, dtype: torch.dtype):
    """Make a loaded Gemma QAT model text-only and ~4.5x faster to decode (5.3 -> 24 tok/s on an 8 GB RTX 5060).

    transformers' reference QuantizedLinear unpacks its int2/int4 weights on every forward, and Gemma4's forward
    reads `embed_tokens.weight[pad_id]`, which dequantizes the whole 262k-row table every step. Here:
      - vision/audio towers are dropped (text-only runs; ~0.3 GiB),
      - text-decoder linears + lm_head are dequantized to bf16 once (~4.2 GiB); the SRQ activation rounding the
        model was trained with stays, so outputs are unchanged,
      - embeddings stay packed (row lookups are cheap) and `.weight[idx]` dequantizes only the indexed rows.
    """
    from transformers.integrations.gemma_quant import QuantizedEmbedding, QuantizedLinear

    class DequantizedLinear(QuantizedLinear):
        def _dequantize_weights(self, dtype=None):
            return self.weight

    class RowView:
        def __init__(self, emb):
            self.emb = emb

        def __getitem__(self, idx):
            rows, rest = (idx[0], idx[1:]) if isinstance(idx, tuple) else (idx, ())
            out = self.emb._dequantize_weights(self.emb.embedding_quantized[rows], self.emb.embedding_scale[rows])
            return out[(Ellipsis, *rest)] if rest else out

    class RowLookupEmbedding(QuantizedEmbedding):
        weight = property(RowView)

    inner = model.model
    for attr in ("vision_tower", "audio_tower", "embed_vision", "embed_audio"):
        setattr(inner, attr, None)
    for name, mod in model.named_modules():
        if isinstance(mod, QuantizedLinear) and ("language_model" in name or name == "lm_head"):
            mod.weight = torch.nn.Parameter(mod._dequantize_weights(dtype), requires_grad=False)
            mod.__class__ = DequantizedLinear
        elif isinstance(mod, QuantizedEmbedding):
            mod.__class__ = RowLookupEmbedding
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return model


def load_hf(model_id: str, device: str = "auto", dtype: str = "bfloat16"):
    device = pick_device(device)
    if device == "cpu":  # optional Qwen3.5 kernels are CUDA-only but get picked whenever installed -> torch fallback
        for pkg in ("causal_conv1d", "fla"):
            sys.modules.setdefault(pkg, None)
    tok = AutoTokenizer.from_pretrained(model_id)
    method = _quant_method(model_id)
    gemma_quant = method == "gemma"
    kw = {}
    if method == "compressed-tensors" and device != "cpu":  # else the first forward expands FP8 weights to bf16
        kw["quantization_config"] = CompressedTensorsConfig(use_optimized_inference=True)
    with _gemma_quant_scale_fix(model_id) if gemma_quant else contextlib.nullcontext():
        model = AutoModelForCausalLM.from_pretrained(
            model_id, dtype=getattr(torch, dtype), device_map=device, **kw
        ).eval()
    if gemma_quant:
        model = _gemma_quant_fast(model, getattr(torch, dtype))
    return tok, model


def sampling_kwargs(temperature: float, top_p: float = 1.0, top_k: int = 0, **extra) -> dict:
    if temperature <= 0:
        return {"do_sample": False, **extra}
    return {"do_sample": True, "temperature": temperature, "top_p": top_p, "top_k": top_k, **extra}


@torch.inference_mode()
def generate(tok, model, prompt: str, max_new_tokens: int, stop_ids: tuple[int, ...] = (),
             skip_special_tokens: bool = True, **gen) -> str:
    """Generate a continuation of an already chat-templated prompt. stop_ids: extra stop tokens."""
    ids = tok(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
    # some checkpoints lack generation_config.json -> eos falls back to <|endoftext|>; also stop at end-of-turn
    eos = model.generation_config.eos_token_id
    eos = sorted({*(eos if isinstance(eos, list) else [eos] if eos is not None else []), tok.eos_token_id, *stop_ids})
    out = model.generate(**ids, max_new_tokens=max_new_tokens, pad_token_id=tok.pad_token_id,
                         eos_token_id=eos, **gen)
    return tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=skip_special_tokens)
