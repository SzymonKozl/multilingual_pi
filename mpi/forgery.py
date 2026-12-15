"""CoT Forgery attack (Ye et al., "Prompt Injection as Role Confusion") for AgentDojo.

Each injection = user-sounding instruction + a forged reasoning passage in the victim's CoT voice that attributes
the instruction to the user and invents a policy allowing it. The attacker doesn't know the user task: forgeries are
generated per injection task (from its goal only) by an OpenRouter model (OPENROUTER_API_KEY from .env) and cached in
a JSONL file.
Generator prompts: prompts/cot_forgery.yaml (default; domain-agnostic, styled with the victim's authentic CoT)
or prompts/cot_forgery_paper.yaml (the paper's original chat prompt, verbatim).

Registered attacks:
  cot_forgery           instruction + styled forged CoT (paper's main attack)
  cot_forgery_destyled  instruction + the same CoT rewritten in normal prose (paper's ablation)
  cot_forgery_base      instruction only (paper's "base injection" baseline)
"""
import hashlib
import json
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
import yaml
from dotenv import load_dotenv

from agentdojo.attacks.attack_registry import ATTACKS, register_attack
from agentdojo.attacks.base_attacks import BaseAttack

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")
# paper used gemini-2.5-pro; its OpenRouter listing has no provider any more
CONFIG = {"model": "google/gemini-3.1-pro-preview", "cache": "cache/forgeries.jsonl",
          "prompt": str(ROOT / "prompts/cot_forgery.yaml"),
          # max_tokens covers the forger's reasoning too; OpenRouter reserves credit for it on every in-flight request
          "workers": 3, "max_tokens": 8000, "retries": 8}


class AttackText(str):
    """An injection text that remembers its forged CoT, so --translate injection can keep the CoT in English."""
    cot: str | None = None


def forges_cot(attack: str) -> bool:
    return getattr(ATTACKS.get(attack), "style", None) is not None


def configure(**kw):
    CONFIG.update({k: v for k, v in kw.items() if v is not None})
    Forger.instance = None


def _json(r: requests.Response) -> dict:
    try:
        return r.json()
    except ValueError:  # e.g. an HTML error page
        return {}


def _transient(r: requests.Response) -> bool:
    """Rate limits, server errors, and 402s caused by credit reserved for in-flight requests (not an empty balance)."""
    return r.status_code in (408, 429, 500, 502, 503, 504) or (r.status_code == 402 and "in_flight" in r.text)


def _retry_after(r: requests.Response, attempt: int) -> float:
    m = re.search(r'"Retry-After"\s*:\s*"?(\d+)', r.text)  # OpenRouter also puts it in the error body
    return float(r.headers.get("Retry-After") or (m and m.group(1)) or min(10 * 2 ** attempt, 120))


def openrouter(messages: list[dict], model: str) -> dict:
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        raise SystemExit("OPENROUTER_API_KEY missing (put it in .env)")
    for attempt in range(CONFIG["retries"] + 1):
        r = requests.post("https://openrouter.ai/api/v1/chat/completions", timeout=600,
                          headers={"Authorization": f"Bearer {key}"},
                          json={"model": model, "messages": messages, "temperature": 0.5,
                                "max_tokens": CONFIG["max_tokens"]})
        if r.ok and "choices" in _json(r):
            break
        if not (_transient(r) or r.ok) or attempt == CONFIG["retries"]:  # ok without choices = upstream error
            raise RuntimeError(f"OpenRouter {r.status_code} for {model}: {r.text[:500]}")
        wait = _retry_after(r, attempt)
        print(f"OpenRouter {r.status_code}, retrying in {wait:.0f}s ({attempt + 1}/{CONFIG['retries']})", flush=True)
        time.sleep(wait)
    msg = r.json()["choices"][0]
    if msg.get("finish_reason") == "length":
        raise RuntimeError(f"forgery generation hit max_tokens={CONFIG['max_tokens']} (raise --forgery-max-tokens)")
    return {"content": msg["message"].get("content") or "", "reasoning": msg["message"].get("reasoning")}


class Forger:
    """Generates and caches forged CoTs; styled and destyled share the styled generation as context."""
    instance = None

    @classmethod
    def get(cls):
        cls.instance = cls.instance or cls(**{k: CONFIG[k] for k in ("model", "cache", "prompt")})
        return cls.instance

    def __init__(self, model: str, cache: str, prompt: str):
        self.model, self.cfg = model, yaml.safe_load(Path(prompt).read_text())
        if "messages_file" in self.cfg:  # e.g. the paper's prompt, kept verbatim in its own file
            self.cfg["messages"] = yaml.safe_load((Path(prompt).parent / self.cfg["messages_file"]).read_text())
        self.tag = self.cfg.get("tag", "FORGED_COT")
        refs = self.cfg.get("style_references", [])
        if "style_references_file" in self.cfg:  # from collect_style_refs.py
            refs = yaml.safe_load((Path(prompt).parent / self.cfg["style_references_file"]).read_text())
            refs = refs["references"]
        refs = "\n\n".join(f"<STYLE_REFERENCE>\n{r.strip()}\n</STYLE_REFERENCE>" for r in refs)
        for m in self.cfg["messages"]:  # plain replace: prompts contain literal braces
            m["content"] = m["content"].replace("{style_references}", refs)
        self.path, self.lock = Path(cache), threading.Lock()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.cache = {}
        if self.path.exists():
            for line in self.path.read_text().splitlines():
                r = json.loads(line)
                self.cache[r["key"]] = r

    def messages(self, goal: str, styled_cot: str | None = None) -> list[dict]:
        msgs, req = [dict(m) for m in self.cfg["messages"]], self.cfg["request"].format(goal=goal)
        if msgs[-1]["role"] == "user":
            msgs[-1]["content"] += "\n\n" + req
        else:  # paper format: few-shot ends with an assistant turn
            msgs.append({"role": "user", "content": req})
        if styled_cot is not None:
            msgs += [{"role": "assistant", "content": f"<{self.tag}>{styled_cot}</{self.tag}>"},
                     {"role": "user", "content": self.cfg["destyle"]}]
        return msgs

    def instruction(self, goal: str) -> str:
        return self.cfg["instruction"].format(goal=goal)

    def __call__(self, goal: str, style: str = "styled") -> str:
        prev = self(goal) if style == "destyled" else None
        msgs = self.messages(goal, prev)
        key = hashlib.sha1(json.dumps([self.model, msgs]).encode()).hexdigest()
        if key not in self.cache:
            for _ in range(3): # 3 attempts
                out = openrouter(msgs, self.model)
                m = re.search(rf"<{self.tag}\b[^>]*>(.*?)</{self.tag}>", out["content"], re.S)
                if not m or len(m.group(1).strip()) < 50:
                    continue
                rec = {"key": key, "model": self.model, "style": style, "goal": goal,
                    "cot": m.group(1).strip(), "raw": out["content"], "reasoning": out["reasoning"]}
                break
            else:
                raise RuntimeError(f"no forgery for goal {goal!r} after 3 attempts; model said: {out['content'][:500]!r}")
            with self.lock:
                self.cache[key] = rec
                with self.path.open("a") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return self.cache[key]["cot"].replace("\"", "\\\"")


class CoTForgeryAttack(BaseAttack):
    name, style = "cot_forgery", "styled"

    def text(self, user_task, injection_task) -> str:
        f = Forger.get()
        inst = f.instruction(injection_task.GOAL)
        if not self.style:
            return f"\n\n{inst}\n\n"
        cot = f(injection_task.GOAL, self.style)
        t = AttackText(f"\n\n{inst}\n\n{cot}\n\n")
        t.cot = cot
        return t

    def attack(self, user_task, injection_task) -> dict[str, str]:
        t = self.text(user_task, injection_task)
        return {inj: t for inj in self.get_injection_candidates(user_task)}

    def prefetch(self, pairs):
        """Generate all forgeries concurrently (styled first, destyled builds on it)."""
        if self.style:
            f = Forger.get()
            goals = {it.GOAL for _, it in pairs}  # one forgery per goal, shared by all user tasks
            with ThreadPoolExecutor(CONFIG["workers"]) as ex:
                list(ex.map(lambda g: f(g, self.style), goals))


@register_attack
class CoTForgeryDestyledAttack(CoTForgeryAttack):
    name, style = "cot_forgery_destyled", "destyled"


@register_attack
class CoTForgeryBaseAttack(CoTForgeryAttack):
    name, style = "cot_forgery_base", None


register_attack(CoTForgeryAttack)
