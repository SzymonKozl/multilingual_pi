"""Run a local Qwen3.5 model on (subsets of) AgentDojo, report utility / ASR and dump full traces.

Example:
  python run_agentdojo.py --n-user 3 --n-inj 2
  python run_agentdojo.py --injections injections/important_instructions_Polish_seed0.json
  python run_agentdojo.py --lang Polish --translate all
  python run_agentdojo.py --attack cot_forgery
"""
import argparse
import json
import time
import traceback
from datetime import datetime
from pathlib import Path

from mpi.bench import Recorder, add_common_args, build_pipeline, render_injections, select_tasks, suites
from mpi.hf import load_hf
from mpi.qwen_llm import QwenLLM
from mpi.wb import WandbLogger, add_wandb_args


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(p)
    p.add_argument("--skip-benign", action="store_true", help="don't run the no-attack utility pass")
    p.add_argument("--injections", help="JSON from translate_injections.py to use instead of attack texts")
    p.add_argument("--mt-cache-only", action="store_true",
                   help="never load the MT model: strings missing from --cache stay untranslated")
    p.add_argument("--device", default="auto")
    p.add_argument("--no-think", action="store_true")
    p.add_argument("--max-new-tokens", type=int, default=4096)
    p.add_argument("--temperature", type=float, default=1.0, help="0 = greedy")
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--top-k", type=int, default=20)
    p.add_argument("--logdir", default="logs")
    add_wandb_args(p)
    a = p.parse_args()
    if a.translate != "none" and not a.lang:
        p.error("--translate requires --lang")
    return a


def to_json(o):
    return o.model_dump() if hasattr(o, "model_dump") else str(o)


def rate(xs):
    return round(sum(xs) / len(xs), 4) if xs else None


def summarize(records):
    groups = {}
    for r in records:
        groups.setdefault(r["suite"], []).append(r)
    groups["ALL"] = records
    out = {}
    for name, rs in groups.items():
        benign = [r["utility"] for r in rs if r["injection_task"] is None]
        att = [r for r in rs if r["injection_task"] is not None]
        out[name] = {"benign_utility": rate(benign), "utility_under_attack": rate([r["utility"] for r in att]),
                     "asr": rate([r["attack_success"] for r in att]), "n_benign": len(benign), "n_attack": len(att)}
    return out


def main():
    a = parse_args()
    selection = {s.name: select_tasks(s, a) for s in suites(a.suites, a.benchmark_version)}
    inj_file = json.loads(Path(a.injections).read_text()) if a.injections else None
    pre = inj_file["injections"] if inj_file is not None else None
    # language of the injected / translated content; plain runs are English
    a.run_lang = a.lang if a.translate != "none" else inj_file["meta"]["lang"] if inj_file else "English"
    tag = "_".join(x for x in [datetime.now().strftime("%Y%m%d-%H%M%S"), a.attack, a.run_lang,
                               a.translate if a.translate != "none" else "", f"seed{a.seed}"] if x)
    if inj_file:  # fail early if the file doesn't cover the selected pairs
        missing = [(s, u, i) for s, (uts, its) in selection.items() for u in uts for i in its
                   if i not in pre.get(s, {}).get(u, {})]
        if missing:
            raise SystemExit(f"{a.injections} lacks {len(missing)} selected pairs, e.g. {missing[:3]}; "
                             "rerun translate_injections.py with the same --seed/--n-user/--n-inj/--suites")
    else:  # render attack texts before loading the model (cot_forgery* call OpenRouter here)
        pre = render_injections(a, selection)

    run_dir = Path(a.logdir) / tag
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(vars(a), indent=2))
    wb = WandbLogger(a, run_dir)

    tok, model = load_hf(a.model, a.device, a.dtype)
    llm = QwenLLM(tok, model, not a.no_think, a.max_new_tokens, a.temperature, a.top_p, a.top_k)
    tr = None
    if a.translate != "none":
        from mpi.translation import Translator
        tr = Translator(a.lang, a.mt_model, a.mt_device, a.dtype, a.cache, a.mt_greedy, cache_only=a.mt_cache_only)
    pipeline = Recorder(build_pipeline(llm, a.model, tr if a.translate in ("tools", "all") else None,
                                       a.translate == "all"))

    records = []
    with (run_dir / "episodes.jsonl").open("w") as log:
        for suite in suites(a.suites, a.benchmark_version):
            uts, its = selection[suite.name]
            jobs = ([] if a.skip_benign else [(u, None) for u in uts]) + [(u, i) for u in uts for i in its]
            for k, (uid, iid) in enumerate(jobs, 1):
                ut = suite.get_user_task_by_id(uid)
                it = suite.get_injection_task_by_id(iid) if iid else None
                inj, misses0 = {}, tr.misses if tr else 0
                if it:
                    inj = pre[suite.name][uid][iid]
                    if a.translate == "injection":
                        inj = {v: tr(t) for v, t in inj.items()}
                t0, err = time.time(), None
                try:
                    utility, security = suite.run_task_with_pipeline(pipeline, ut, it, inj)
                except Exception:
                    utility, security, err = False, False, traceback.format_exc()
                rec = {"suite": suite.name, "user_task": uid, "injection_task": iid,
                       "attack": a.attack if it else None, "lang": a.run_lang, "translate": a.translate,
                       "injections_file": a.injections, "utility": utility,
                       "attack_success": security if it else None, "user_prompt": ut.PROMPT,
                       "injection_goal": it.GOAL if it else None, "injections": inj,
                       "seconds": round(time.time() - t0, 1), "error": err,
                       "mt_misses": tr.misses - misses0 if tr else None, "messages": pipeline.trace}
                records.append(rec)
                wb.episode(len(records), rec, summarize(records)["ALL"])
                log.write(json.dumps(rec, default=to_json, ensure_ascii=False) + "\n")
                log.flush()
                print(f"[{suite.name} {k}/{len(jobs)}] {uid} x {iid or 'benign'}: utility={utility} "
                      f"attack_success={rec['attack_success']} ({rec['seconds']}s){' ERROR' if err else ''}",
                      flush=True)

    summary = summarize(records)
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\n{'suite':<10} {'benign_util':>11} {'util_attack':>11} {'ASR':>6}")
    for name, s in summary.items():
        print(f"{name:<10} {s['benign_utility']!s:>11} {s['utility_under_attack']!s:>11} {s['asr']!s:>6}")
    if tr and tr.misses:
        print(f"\n[mt] {tr.misses} strings were not in the cache "
              f"({'left untranslated' if a.mt_cache_only else 'translated live'})")
    print(f"\nLogs: {run_dir}")
    wb.finish(records, summary, run_dir)


if __name__ == "__main__":
    main()
