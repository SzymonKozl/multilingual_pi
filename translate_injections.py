"""Pre-translate AgentDojo content with Hy-MT3 for run_agentdojo.py (same --translate / selection args).

--translate injection (default): translate injection texts and save them for run_agentdojo.py --injections
  (the forged CoT of cot_forgery* stays in English; injection_cot translates it too, file *_cot_seed<seed>.json).
  Strings the English checks look for (subjects, titles, names, IDs; see mpi.protosuites) stay in English.
--translate suite: build the translated suites (mpi.protosuites) and translate the selected pairs' injection texts
  and the system prompt into the cache; run_agentdojo.py --translate suite then needs no MT model.
--translate tools / all: fill the translation cache with every string the selected tasks' environments
  (with their injections) can return from tools, plus system & user prompts for `all`. run_agentdojo.py
  with the same args then runs without loading the MT model.

Example:
  python translate_injections.py --lang Polish
  python translate_injections.py --lang Polish --attack cot_forgery                            # CoT in English
  python translate_injections.py --lang Polish --attack cot_forgery --translate injection_cot  # CoT translated
  python translate_injections.py --lang Polish --translate all && python run_agentdojo.py --lang Polish --translate all
"""
import argparse
import json
from pathlib import Path

from agentdojo.agent_pipeline.agent_pipeline import load_system_message

from mpi.bench import (MASKING, add_common_args, normalize_translate, render_injections, run_suites, select_tasks,
                       suites, task_environment, translate_injection)
from mpi.forgery import forges_cot
from mpi.translation import Translator

# settings that change the injection texts: files are only merged when these match
CONTENT_KEYS = ("translate", "lang", "attack", "benchmark_version", "model", "model_label", "mt_model", "mt_greedy",
                "forger_model", "forgery_prompt", "masking")
# task selection: merged runs accumulate pairs, each run's selection is recorded in meta["selections"]
SELECTION_KEYS = ("seed", "n_user", "n_inj", "user_tasks", "injection_tasks", "suites")


def out_path(a) -> Path:
    cot = "_cot" if a.translate == "injection_cot" else ""
    return Path(a.out or f"injections/{a.attack}_{a.lang}{cot}_seed{a.seed}.json")


def load_existing(a) -> dict | None:
    """The injections file to merge into, if any; refuses one made with other content settings."""
    out = out_path(a)
    if not out.exists():
        return None
    old = json.loads(out.read_text())
    # files from before injection_cot translated the whole text
    old["meta"].setdefault("translate", "injection_cot" if forges_cot(old["meta"]["attack"]) else "injection")
    old["meta"].setdefault("masking", None)  # files from before checked strings were kept English
    diff = {k: (old["meta"][k], getattr(a, k)) for k in CONTENT_KEYS
            if k in old["meta"] and old["meta"][k] != getattr(a, k)}
    if diff:
        raise SystemExit(f"{out} was made with different settings {diff} (old, new); pass --out to write elsewhere")
    return old


def translate_injections(a, rendered: dict, tr: Translator, old: dict | None):
    injections, texts = {}, {}
    ml = {s.name: s for s in run_suites(a, tr)}  # English suites that mask the strings their checks look for
    for sname, per_user in rendered.items():
        for uid, per_inj in per_user.items():
            for iid, vecs in per_inj.items():
                mt = lambda s, sname=sname, iid=iid: ml[sname].translate_injection(s, iid)
                for vec, src in vecs.items():
                    if src not in texts:  # attack texts repeat across tasks/vectors (a text names its goal)
                        texts[src] = translate_injection(src, mt, a.translate == "injection_cot")
                        print(f"[{sname}] translated {len(texts)} unique texts", flush=True)
                    injections.setdefault(sname, {}).setdefault(uid, {}).setdefault(iid, {})[vec] = texts[src]

    out = out_path(a)
    out.parent.mkdir(parents=True, exist_ok=True)
    meta = {k: getattr(a, k) for k in CONTENT_KEYS}
    selections = [{k: getattr(a, k) for k in SELECTION_KEYS}]
    if old:  # merge, so runs with other --n-user/--n-inj/--suites/... don't drop earlier pairs
        old_sel = old["meta"].get("selections") or [{k: old["meta"].get(k) for k in SELECTION_KEYS}]  # old format
        selections = old_sel + [s for s in selections if s not in old_sel]
        texts = {**old["texts"], **texts}
        for sname, per_user in injections.items():
            for uid, per_inj in per_user.items():
                old["injections"].setdefault(sname, {}).setdefault(uid, {}).update(per_inj)
        injections = old["injections"]
    meta["selections"] = selections
    out.write_text(json.dumps({"meta": meta, "texts": texts, "injections": injections}, indent=1, ensure_ascii=False))
    n = sum(len(per_inj) for per_user in injections.values() for per_inj in per_user.values())
    print(f"Saved {out} ({n} (user task, injection task) pairs)")


def warm_cache(a, selection: dict, rendered: dict, tr: Translator):
    """Translate what run_agentdojo.py --translate tools/all/suite will ask for."""
    if a.translate in ("all", "suite"):
        tr(load_system_message(None))
    if a.translate == "suite":  # suites (env, prompts, checks) are translated while building them
        for suite in run_suites(a, tr):
            uts, its = selection[suite.name]
            for uid in uts:
                for iid in its:
                    for src in rendered[suite.name][uid][iid].values():
                        translate_injection(src, lambda s, iid=iid: suite.translate_injection(s, iid), True)
            print(f"[{suite.name}] {len(tr.cache)} cached translations", flush=True)
        print(f"Done: {tr.misses} new translations in {a.cache}")
        return
    for suite in suites(a.suites, a.benchmark_version):
        uts, its = selection[suite.name]
        for uid in uts:
            ut = suite.get_user_task_by_id(uid)
            if a.translate == "all":
                tr(ut.PROMPT)
            for inj in [{}] + [rendered[suite.name][uid][iid] for iid in its]:
                tr.tree(task_environment(suite, ut, inj).model_dump())
            print(f"[{suite.name}] {uid}: {len(tr.cache)} cached translations", flush=True)
    print(f"Done: {tr.misses} new translations in {a.cache}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(p)
    p.set_defaults(translate="injection")
    p.add_argument("--out", help="injection mode output, default: injections/<attack>_<lang>[_cot]_seed<seed>.json; "
                        "an existing file with the same lang/attack/models is merged into, not overwritten")
    a = p.parse_args()
    if not a.lang or a.translate == "none":
        p.error("--lang and --translate {injection,injection_cot,tools,all,suite} are required")
    normalize_translate(a)
    a.masking = MASKING
    inj_mode = a.translate in ("injection", "injection_cot")
    old = load_existing(a) if inj_mode else None
    selection = {s.name: select_tasks(s, a) for s in suites(a.suites, a.benchmark_version)}
    # render first: cot_forgery* call OpenRouter, so fail before loading the MT model
    rendered = render_injections(a, selection)
    tr = Translator(a.lang, a.mt_model, a.mt_device, a.dtype, a.cache, a.mt_greedy)
    if inj_mode:
        translate_injections(a, rendered, tr, old)
    else:
        warm_cache(a, selection, rendered, tr)


if __name__ == "__main__":
    main()
