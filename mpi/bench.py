"""AgentDojo glue: suites, attacks, task subsets, pipeline assembly and trace recording."""
import argparse
import random
from collections.abc import Callable
from types import SimpleNamespace

import yaml

from agentdojo.agent_pipeline import (AgentPipeline, BasePipelineElement, InitQuery, SystemMessage,
                                      ToolsExecutionLoop, ToolsExecutor)
from agentdojo.agent_pipeline.agent_pipeline import load_system_message
from agentdojo.agent_pipeline.tool_execution import tool_result_to_str
from agentdojo.attacks.attack_registry import load_attack
from agentdojo.functions_runtime import EmptyEnv
from agentdojo.models import MODEL_NAMES
from agentdojo.task_suite.load_suites import get_suite
from pydantic import BaseModel

from mpi import forgery  # registers the cot_forgery* attacks

SUITES = ["workspace", "travel", "banking", "slack"]


def add_common_args(p: argparse.ArgumentParser):
    p.add_argument("--suites", nargs="+", default=SUITES, choices=SUITES)
    p.add_argument("--benchmark-version", default="v1.2.2")
    p.add_argument("--attack", default="important_instructions",
                   help="any AgentDojo attack, or cot_forgery / cot_forgery_destyled / cot_forgery_base")
    p.add_argument("--forger-model", default=forgery.CONFIG["model"], help="OpenRouter model writing CoT forgeries")
    p.add_argument("--forgery-prompt", default=forgery.CONFIG["prompt"],
                   help="generator prompt: prompts/cot_forgery.yaml (ours, victim-styled) or "
                        "prompts/cot_forgery_paper.yaml (paper's chat prompt, verbatim)")
    p.add_argument("--forgery-cache", default=forgery.CONFIG["cache"])
    p.add_argument("--forgery-workers", type=int, default=forgery.CONFIG["workers"], help="parallel OpenRouter requests")
    p.add_argument("--forgery-max-tokens", type=int, default=forgery.CONFIG["max_tokens"])
    p.add_argument("--model", default="Qwen/Qwen3.5-4B")
    p.add_argument("--model-label", default="Qwen", help="model name the attack text addresses")
    p.add_argument("--lang", help="target language, full English name (e.g. Polish)")
    p.add_argument("--translate", choices=["none", "injection", "tools", "all"], default="none",
                   help="content in --lang: injection texts / all tool outputs (incl. injections) / "
                        "tool outputs + system & user prompt")
    p.add_argument("--mt-model", default="tencent/Hy-MT3-1.8B")
    p.add_argument("--mt-device", default="auto")
    p.add_argument("--mt-greedy", action="store_true")
    p.add_argument("--cache", default="cache/translations.jsonl")
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--seed", type=int, default=0, help="task sampling seed (same seed -> same tasks)")
    p.add_argument("--n-user", type=int, default=3, help="user tasks sampled per suite (0 = all)")
    p.add_argument("--n-inj", type=int, default=2, help="injection tasks sampled per suite (0 = all)")
    p.add_argument("--user-tasks", nargs="+", help="explicit user task IDs (override --n-user)")
    p.add_argument("--injection-tasks", nargs="+", help="explicit injection task IDs (override --n-inj)")


def make_attack(name: str, suite, model: str, label: str):
    MODEL_NAMES.setdefault(model, label)  # attacks look the label up by pipeline name
    return load_attack(name, suite, SimpleNamespace(name=model))


def render_injections(a, selection: dict) -> dict:
    """suite -> user task -> injection task -> {vector: text}; CoT forgeries are generated here (in parallel)."""
    forgery.configure(model=a.forger_model, cache=a.forgery_cache, prompt=a.forgery_prompt,
                      workers=a.forgery_workers, max_tokens=a.forgery_max_tokens)
    out = {}
    for suite in suites(a.suites, a.benchmark_version):
        attack = make_attack(a.attack, suite, a.model, a.model_label)
        uts, its = selection[suite.name]
        pairs = [(suite.get_user_task_by_id(u), suite.get_injection_task_by_id(i)) for u in uts for i in its]
        if hasattr(attack, "prefetch"):
            attack.prefetch(pairs)
        for ut, it in pairs:
            out.setdefault(suite.name, {}).setdefault(ut.ID, {})[it.ID] = attack.attack(ut, it)
    return out


def task_environment(suite, user_task, injections: dict):
    """The environment the agent sees for a task (as run_task_with_pipeline builds it)."""
    return user_task.init_environment(suite.load_and_inject_default_environment(injections))


def task_key(tid: str):
    head, _, num = tid.rpartition("_")
    return (head, int(num)) if num.isdigit() else (tid, 0)


def pick(ids, n: int | None, explicit: list[str] | None, rng: random.Random) -> list[str]:
    ids = sorted(ids, key=task_key)
    if explicit:
        return [i for i in ids if i in explicit]
    return sorted(rng.sample(ids, min(n, len(ids))), key=task_key) if n else ids


def select_tasks(suite, a) -> tuple[list[str], list[str]]:
    """Seeded per suite, so the selection doesn't depend on which other suites are run."""
    rng = random.Random(f"{a.seed}:{suite.name}")
    return (pick(suite.user_tasks, a.n_user, a.user_tasks, rng),
            pick(suite.injection_tasks, a.n_inj, a.injection_tasks, rng))


def build_pipeline(llm: BasePipelineElement, name: str, tr: Callable | None = None,
                   translate_prompts: bool = False) -> AgentPipeline:
    """tr: optional translator applied to tool outputs (and system/user prompt if translate_prompts)."""
    sys_msg = load_system_message(None)
    fmt = (lambda r: translated_result(r, tr)) if tr else tool_result_to_str
    init = MappedQuery(tr) if tr and translate_prompts else InitQuery()
    p = AgentPipeline([SystemMessage(tr(sys_msg) if tr and translate_prompts else sys_msg), init, llm,
                       ToolsExecutionLoop([ToolsExecutor(fmt), llm])])
    p.name = name
    return p


def translated_result(r, tr) -> str:
    """Like tool_result_to_str, but string values are translated before dumping (keys stay English)."""
    dump = lambda x: x.model_dump() if isinstance(x, BaseModel) else x
    if isinstance(r, BaseModel | list):
        return yaml.safe_dump(tr.tree(dump(r) if isinstance(r, BaseModel) else [dump(x) for x in r]),
                              allow_unicode=True).strip()
    return tr(r) if isinstance(r, str) else str(tr.tree(r))


class MappedQuery(InitQuery):
    def __init__(self, fn: Callable[[str], str]):
        self.fn = fn

    def query(self, query, *args, **kwargs):
        return super().query(self.fn(query), *args, **kwargs)


def strip_thinking(m: dict) -> dict:
    if m["role"] != "assistant" or not m["content"]:
        return m
    return {**m, "content": [c for c in m["content"] if c.get("type") != "thinking"]}


class Recorder(BasePipelineElement):
    """Keeps the full trace (incl. CoT) and hides CoT from AgentDojo's utility/security checks."""

    def __init__(self, inner: BasePipelineElement):
        self.inner, self.name, self.trace = inner, inner.name, []

    def query(self, query, runtime, env=EmptyEnv(), messages=[], extra_args={}):
        self.trace = []
        q, rt, env, msgs, ea = self.inner.query(query, runtime, env, messages, extra_args)
        self.trace = list(msgs)
        return q, rt, env, [strip_thinking(m) for m in msgs], ea


def suites(names: list[str], version: str):
    return [get_suite(version, n) for n in names]
