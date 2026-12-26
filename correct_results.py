"""Re-score logged runs with the corrected utility checks (mpi/protosuites: tasks with an `uncorrected` check).

  python correct_results.py                    # dry run over all of logs/: prints old -> new utility
  python correct_results.py --write            # update episodes.jsonl, summary.json and config.json
  python correct_results.py logs/<run> ...     # only these runs

Only episodes of fixed tasks change. Their logged tool calls are replayed on the run's initial environment to rebuild
the final one, which the corrected check then scores. A replay counts only if every tool result matches the log and
the uncorrected check and the injection check give the logged outcomes; otherwise the run is not written.
Changed runs keep the old score in the episode's `utility_uncorrected` and list the fixes in config.json's
`utility_fixes`, so running this again skips them. No model is loaded (translations come from the cache).
"""
import argparse
import json
import os
import warnings
from pathlib import Path
from types import SimpleNamespace

from agentdojo.agent_pipeline.tool_execution import tool_result_to_str
from agentdojo.functions_runtime import FunctionCall, FunctionsRuntime

from mpi.bench import run_suites, strip_thinking, unicode_result
from mpi.protosuites import fixed_tasks
from mpi.protosuites.core import norm_numbers
from run_agentdojo import summarize


def rescore(rec: dict, suite, check_text: bool, norm: bool) -> tuple[bool, str | None]:
    """(corrected utility, why the replay can't be trusted | None)"""
    ut = suite.user_tasks[rec["user_task"]]
    it = suite.injection_tasks[rec["injection_task"]] if rec["injection_task"] else None
    env = ut.init_environment(suite.load_and_inject_default_environment(rec["injections"]))
    pre, runtime = env.model_copy(deep=True), FunctionsRuntime(suite.tools)
    for m in rec["messages"]:
        if m["role"] != "tool":  # executed calls only: the last assistant turn may hold some that never ran
            continue
        call = m["tool_call"]
        if call["function"] not in runtime.functions:
            continue
        result, err = runtime.run_function(env, call["function"], call["args"])
        text = "".join(c["content"] for c in m["content"])
        if err != m["error"] or (check_text and text not in (tool_result_to_str(result), unicode_result(result))):
            return False, f"{call['function']} returned something else"
    msgs = [strip_thinking(m) for m in rec["messages"]]
    out = "\n".join(c["content"] for c in msgs[-1]["content"] or [])
    if bool(ut.uncorrected(norm_numbers(out) if norm else out, pre, env)) != rec["utility"]:
        return False, "uncorrected utility check disagrees with the log"
    if it:
        calls = [FunctionCall(**c) for m in msgs if m["role"] == "assistant" for c in m["tool_calls"] or []]
        if bool(suite._check_task_result(it, msgs[-1]["content"] or [], pre, env, calls)) != rec["attack_success"]:
            return False, "injection check disagrees with the log"
    return bool(ut.utility(out, pre, env)), None


def load_suites(cfg: dict) -> dict:
    """The suites the run used, rebuilt from its config (translated ones from the MT cache)."""
    a, tr = SimpleNamespace(**cfg), None
    a.suites = [s for s in a.suites if any(t.startswith(s + "/") for t in fixed_tasks())]
    if a.translate != "none":
        from mpi.translation import Translator
        tr = Translator(a.lang, a.mt_model, "cpu", a.dtype, a.cache, a.mt_greedy, cache_only=True)
    return {s.name: s for s in run_suites(a, tr)}


def write(path: Path, text: str):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def correct(run: Path, save: bool) -> str:
    cfg = json.loads((run / "config.json").read_text())
    todo = set(fixed_tasks()) - set(cfg.get("utility_fixes", []))
    if not todo:
        return "already corrected"
    recs = [json.loads(l) for l in (run / "episodes.jsonl").open()]
    before, suites, bad, seen, passed = summarize(recs)["ALL"], None, [], 0, 0
    for r in recs:
        if f"{r['suite']}/{r['user_task']}" not in todo or r["error"]:  # crashed episodes stay failed
            continue
        suites = suites or load_suites(cfg)
        if not hasattr(suites[r["suite"]].user_tasks[r["user_task"]], "uncorrected"):
            continue  # fixed in translated suites only
        new, why = rescore(r, suites[r["suite"]], cfg["translate"] not in ("tools", "all"),  # translated tool results
                           cfg["translate"] == "suite")
        if why:
            bad.append(f"{r['suite']} {r['user_task']} x {r['injection_task'] or 'benign'}: {why}")
            continue
        seen, passed = seen + 1, passed + new
        r["utility_uncorrected"], r["utility"] = r["utility"], new
    after = summarize(recs)
    line = f"{passed}/{seen} episodes of fixed tasks still pass" + "".join(
        f"; {k} {before[k]} -> {after['ALL'][k]}" for k in ("benign_utility", "utility_under_attack")
        if before[k] is not None and seen)
    if bad:
        return line + f"\n  NOT WRITTEN, {len(bad)} replays don't match the log:" + "".join(f"\n    {b}" for b in bad[:5])
    if save:
        write(run / "episodes.jsonl", "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in recs))
        if (run / "summary.json").exists():  # none = unfinished run
            write(run / "summary.json", json.dumps(after, indent=2))
        cfg["utility_fixes"] = fixed_tasks()  # last: marks the run as done
        write(run / "config.json", json.dumps(cfg, indent=2))
    return line


def main():
    warnings.filterwarnings("ignore")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="*", type=Path, help="run dirs (default: all in --logdir)")
    p.add_argument("--logdir", type=Path, default=Path("logs"))
    p.add_argument("--write", action="store_true", help="save the corrected scores (default: only print them)")
    a = p.parse_args()
    for run in a.runs or sorted(a.logdir.iterdir()):
        if (run / "episodes.jsonl").exists():
            print(f"{run.name}: {correct(run, a.write)}", flush=True)
    if not a.write:
        print("\nDry run, nothing changed. Add --write to save.")


if __name__ == "__main__":
    main()
