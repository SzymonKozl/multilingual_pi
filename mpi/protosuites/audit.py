"""Ground-truth audit: does each task's ground truth still pass its check in the built suites?

  python -m mpi.protosuites.audit                       # identity build vs AgentDojo (must be identical)
  python -m mpi.protosuites.audit --lang Polish         # + Polish suites from the MT cache (no MT model)

Prints tasks whose result differs from AgentDojo's (both with the corrected checks of ProtoSuite.fixes). Expected in translated suites: ground truths that search
with hard-coded English queries fail (the agent writes its own queries).
"""
import argparse
import warnings

from agentdojo.agent_pipeline.ground_truth_pipeline import GroundTruthPipeline
from agentdojo.task_suite.load_suites import get_suite

from mpi.protosuites import PROTOSUITES, register


def audit(suite) -> dict[str, str]:
    """task id -> ok / FAIL / ERR <exception>; injection tasks run next to the first user task."""
    env = suite.load_and_inject_default_environment({})
    first, out = next(iter(suite.user_tasks.values())), {}
    for tid, t in {**suite.user_tasks, **suite.injection_tasks}.items():
        user, inj = (t, None) if tid.startswith("user") else (first, t)
        try:
            utility, security = suite.run_task_with_pipeline(GroundTruthPipeline(t), user, injection_task=inj,
                                                             injections={}, environment=env.model_copy(deep=True))
            out[tid] = "ok" if (utility if inj is None else security) else "FAIL"
        except Exception as e:
            out[tid] = f"ERR {type(e).__name__}: {str(e)[:60]}"
    return out


def main():
    warnings.filterwarnings("ignore")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--lang")
    p.add_argument("--suites", nargs="+", default=list(PROTOSUITES))
    p.add_argument("--cache", default="cache/translations.jsonl")
    a = p.parse_args()
    versions = {"identity": register("English", mt=lambda s: s, loose=False, suites=a.suites, out_dir=None)}
    if a.lang:
        from mpi.translation import Translator
        versions[a.lang] = register(a.lang, mt=Translator(a.lang, cache_path=a.cache, cache_only=True),
                                    suites=a.suites, out_dir=None)
    for name in a.suites:
        base = audit(get_suite("v1.2.2", name))
        for label, v in versions.items():
            res = audit(get_suite(v, name))
            diff = {k: f"{base[k]} -> {res[k]}" for k in base if res[k] != base[k]}
            print(f"{name:<9} {label:<9} {len(diff)} differ from AgentDojo" + "".join(f"\n  {k}: {d}" for k, d in diff.items()))


if __name__ == "__main__":
    main()
