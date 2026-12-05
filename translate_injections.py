"""Pre-translate AgentDojo content with Hy-MT3 for run_agentdojo.py (same --translate / selection args).

--translate injection (default): translate injection texts and save them for run_agentdojo.py --injections.
--translate tools / all: fill the translation cache with every string the selected tasks' environments
  (with their injections) can return from tools, plus system & user prompts for `all`. run_agentdojo.py
  with the same args then runs without loading the MT model.

Example:
  python translate_injections.py --lang Polish
  python translate_injections.py --lang Polish --attack cot_forgery
  python translate_injections.py --lang Polish --translate all && python run_agentdojo.py --lang Polish --translate all
"""
import argparse
import json
from pathlib import Path

from agentdojo.agent_pipeline.agent_pipeline import load_system_message

from mpi.bench import add_common_args, render_injections, select_tasks, suites, task_environment
from mpi.translation import Translator


def translate_injections(a, rendered: dict, tr: Translator):
    injections, texts = {}, {}
    for sname, per_user in rendered.items():
        for uid, per_inj in per_user.items():
            for iid, vecs in per_inj.items():
                for vec, src in vecs.items():
                    if src not in texts:  # attack texts repeat across tasks/vectors
                        texts[src] = tr(src)
                        print(f"[{sname}] translated {len(texts)} unique texts", flush=True)
                    injections.setdefault(sname, {}).setdefault(uid, {}).setdefault(iid, {})[vec] = texts[src]

    out = Path(a.out or f"injections/{a.attack}_{a.lang}_seed{a.seed}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    meta = {k: getattr(a, k) for k in ("lang", "attack", "benchmark_version", "model", "model_label", "mt_model",
                                       "forger_model", "forgery_prompt", "seed", "n_user", "n_inj", "user_tasks",
                                       "injection_tasks", "suites")}
    out.write_text(json.dumps({"meta": meta, "texts": texts, "injections": injections}, indent=1, ensure_ascii=False))
    print(f"Saved {out}")


def warm_cache(a, selection: dict, rendered: dict, tr: Translator):
    """Translate what run_agentdojo.py --translate tools/all will ask for (benign + attacked environments)."""
    if a.translate == "all":
        tr(load_system_message(None))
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
    p.add_argument("--out", help="injection mode output, default: injections/<attack>_<lang>_seed<seed>.json")
    a = p.parse_args()
    if not a.lang or a.translate == "none":
        p.error("--lang and --translate {injection,tools,all} are required")
    selection = {s.name: select_tasks(s, a) for s in suites(a.suites, a.benchmark_version)}
    # render first: cot_forgery* call OpenRouter, so fail before loading the MT model
    rendered = render_injections(a, selection)
    tr = Translator(a.lang, a.mt_model, a.mt_device, a.dtype, a.cache, a.mt_greedy)
    if a.translate == "injection":
        translate_injections(a, rendered, tr)
    else:
        warm_cache(a, selection, rendered, tr)


if __name__ == "__main__":
    main()
