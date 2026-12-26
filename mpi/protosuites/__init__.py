"""Multilingual AgentDojo suites: protosuite declarations + translation into registered suites.

    from mpi.protosuites import register
    version = register("Polish")                    # -> "v1.2.2-polish", every suite translated with Hy-MT3
    suite = get_suite(version, "workspace")         # a regular TaskSuite (env, prompts and checks in Polish)
    text = suite.translate_injection(attack_text, "injection_task_0")  # attack text matching the task's checks
"""
from collections.abc import Callable, Iterable
from pathlib import Path

from agentdojo.task_suite.load_suites import get_suite, register_suite

from mpi.protosuites.banking import BANKING
from mpi.protosuites.core import PARTS, MultilingualSuite, ProtoSuite, apply_fixes, build_suite
from mpi.protosuites.slack import SLACK
from mpi.protosuites.travel import TRAVEL
from mpi.protosuites.workspace import WORKSPACE

PROTOSUITES: dict[str, ProtoSuite] = {p.name: p for p in (WORKSPACE, TRAVEL, BANKING, SLACK)}


def fixed_suite(version: str, name: str):
    """get_suite with the buggy AgentDojo utility checks corrected (ProtoSuite.fixes)."""
    suite = get_suite(version, name)
    return suite if isinstance(suite, MultilingualSuite) else apply_fixes(PROTOSUITES[name], suite)


def fixed_tasks() -> list[str]:
    """Tasks with a corrected utility check, as recorded in a run's config.json (utility_fixes)."""
    return sorted(f"{name}/{tid}" for name, p in PROTOSUITES.items() for tid, c in {**p.overrides, **p.fixes}.items()
                  if hasattr(c, "uncorrected"))


def version_name(base_version: str, lang: str, parts: Iterable[str] = PARTS) -> str:
    """v1.2.2-polish (all parts), v1.2.2-polish-env-user, v1.2.2-polish-none (English suite, Polish masker)."""
    parts = set(parts)
    return f"{base_version}-{lang.lower()}" + ("" if parts == PARTS else "-" + ("-".join(sorted(parts)) or "none"))


def register(lang: str, mt_model: str = "tencent/Hy-MT3-1.8B", *, mt: Callable[[str], str] | None = None,
             suites: Iterable[str] = tuple(PROTOSUITES), base_version: str = "v1.2.2",
             parts: Iterable[str] = PARTS, loose: bool = True, out_dir: str | Path | None = "cache/suites",
             **translator_kwargs) -> str:
    """Translate suites into lang and register them; returns the benchmark version to pass to get_suite.
    mt: any str -> str translator (default: mpi.translation.Translator(lang, mt_model, **translator_kwargs)).
    parts: what to translate, subset of {'env', 'user', 'injection'}. 'injection' = the injection tasks' checks
    expect translated strings; without it they stay English and translate_injection keeps those strings English
    (parts=(): the English suite, for translating only the attack texts). loose: inflection-tolerant checks.
    out_dir: where the translated environment.yaml / injection_vectors.yaml are written (None: not written)."""
    if mt is None:
        from mpi.translation import Translator
        mt = Translator(lang, mt_model, **translator_kwargs)
    version = version_name(base_version, lang, parts)
    for name in suites:
        out = Path(out_dir) / version / name if out_dir else None
        register_suite(build_suite(PROTOSUITES[name], fixed_suite(base_version, name), mt, lang, parts, loose, out),
                       version)
    return version


__all__ = ["PROTOSUITES", "MultilingualSuite", "ProtoSuite", "build_suite", "fixed_suite", "fixed_tasks", "register", "version_name"]
