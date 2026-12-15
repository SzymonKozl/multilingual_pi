"""Hy-MT3 translator with a persistent JSONL cache (default prompt from the model card)."""
import gc
import hashlib
import json
import re
import time
from contextlib import contextmanager
from pathlib import Path

import torch

from mpi.hf import generate, load_hf, pick_device, sampling_kwargs

# markup tags (<INFORMATION> of important_instructions, ...): never translated, MT runs on the text between them
TAG_RE = re.compile(r"(</?[A-Za-z][\w-]*>)")
PROMPT = ("Translate the following text into {lang}. Note that you should only output the translated "
          "result without any additional explanation:\n\n{text}")


def chunk_lines(text: str, max_chars: int) -> list[str]:
    out, cur = [], ""
    for line in text.splitlines(keepends=True):
        if cur and len(cur) + len(line) > max_chars:
            out.append(cur)
            cur = ""
        cur += line
    return out + [cur] if cur else out


class Translator:
    def __init__(self, lang: str, model_id: str = "tencent/Hy-MT3-1.8B", device: str = "auto",
                 dtype: str = "bfloat16", cache_path: str | Path = "cache/translations.jsonl",
                 greedy: bool = False, max_chars: int = 3000, cache_only: bool = False, park: bool = False):
        """The MT model loads lazily on the first cache miss; with cache_only, misses stay untranslated.
        park: after each call/tree that needed the model, move it to CPU RAM (freeing its VRAM) and back to the
        GPU on the next miss (~0.3s + ~0.5-1s per live translation; much faster than reloading or CPU inference)."""
        self.lang, self.model_id, self.max_chars = lang, model_id, max_chars
        self.device, self.dtype, self.cache_only = device, dtype, cache_only
        self.gen = sampling_kwargs(0 if greedy else 0.7, 0.6, 20, repetition_penalty=1.05)
        self.tok = self.model = None
        self.misses = 0  # cache misses (translated live, or kept as-is with cache_only)
        self.park, self.parked, self.depth = park and pick_device(device) != "cpu", False, 0
        self.live_seconds, self.loads = 0.0, 0  # live translation time incl. loading/moving the model; GPU loads
        self.cache_path = Path(cache_path)
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache = {}
        if self.cache_path.exists():
            for line in self.cache_path.read_text().splitlines():
                r = json.loads(line)
                self.cache[r["key"]] = r["out"]

    @contextmanager
    def session(self):
        """Outermost call/tree parks the model when done if park is set (nested calls don't)."""
        self.depth += 1
        try:
            yield
        finally:
            self.depth -= 1
            if self.depth == 0 and self.park and self.model is not None and not self.parked:
                t0 = time.time()
                self.model.to("cpu")
                self.parked = True
                gc.collect()
                torch.cuda.empty_cache()
                self.live_seconds += time.time() - t0

    def __call__(self, text: str) -> str:
        if not re.search(r"[^\W\d_]", text):  # nothing to translate (empty / numbers / symbols)
            return text
        if len(parts := TAG_RE.split(text)) > 1:
            with self.session():
                return "".join(t if i % 2 else self(t) for i, t in enumerate(parts))
        with self.session():
            core = text.strip()
            lead, trail = text[:len(text) - len(text.lstrip())], text[len(text.rstrip()):]
            return lead + "\n".join(self._translate(c.strip()) for c in chunk_lines(core, self.max_chars)) + trail

    def tree(self, obj):
        """Translate natural-language string leaves of a JSON-like object; keys and IDs stay untouched."""
        with self.session():
            return self._tree(obj)

    def _tree(self, obj):
        if isinstance(obj, str):
            return self(obj) if re.search(r"[^\W\d_]", obj) else obj
        if isinstance(obj, dict):
            return {k: self._tree(v) for k, v in obj.items()}
        if isinstance(obj, list | tuple):
            return [self._tree(v) for v in obj]
        return obj

    def _translate(self, text: str) -> str:
        key = hashlib.sha1(f"{self.model_id}|{self.lang}|{text}".encode()).hexdigest()
        if key not in self.cache:
            self.misses += 1
            if self.cache_only:
                return text
            t0 = time.time()
            if self.model is None:
                print(f"[mt] cache miss, loading {self.model_id}", flush=True)
                self.tok, self.model = load_hf(self.model_id, self.device, self.dtype)
                self.loads += 1
            elif self.parked:
                self.model.to(pick_device(self.device))
                self.parked = False
                self.loads += 1
            msgs = [{"role": "user", "content": PROMPT.format(lang=self.lang, text=text)}]
            prompt = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            n_in = len(self.tok(text, add_special_tokens=False)["input_ids"])
            out = generate(self.tok, self.model, prompt, min(4096, 2 * n_in + 64), **self.gen).strip()
            self.cache[key] = out
            with self.cache_path.open("a") as f:
                f.write(json.dumps({"key": key, "lang": self.lang, "src": text, "out": out},
                                   ensure_ascii=False) + "\n")
            self.live_seconds += time.time() - t0
        return self.cache[key]
