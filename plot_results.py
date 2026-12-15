"""Plot ASR / utility.

Sampled runs (--n-user 3 --n-inj 2, all suites): languages (important_instructions, injection-only translation)
and attacks (English). Full runs (--n-user 0 --n-inj 0; suites may be split over runs): attack x language for
the suites in --full-suites.

python plot_results.py            # -> figures/{languages,attacks,full}.png + .csv
"""
import argparse, json, math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

SUITES = ["workspace", "travel", "banking", "slack"]
METRICS = [("benign_utility", "Benign utility"), ("utility_under_attack", "Utility under attack"), ("asr", "Attack success rate")]
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]  # fixed categorical order
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def read_runs(logdir):
    """Every finished run: (dir, config, episodes)."""
    for d in sorted(Path(logdir).iterdir()):  # timestamped names -> chronological
        if (d / "summary.json").exists():
            yield d, json.loads((d / "config.json").read_text()), [json.loads(l) for l in open(d / "episodes.jsonl")]


def translate_mode(cfg):
    # a pre-translated injections file is injection-only translation too
    tr = cfg.get("translate", "none")
    return cfg.get("injections_translate", "injection") if tr == "none" and cfg.get("injections") else tr


def is_full(cfg):
    return cfg["n_user"] == 0 and cfg["n_inj"] == 0 and not cfg["user_tasks"] and not cfg["injection_tasks"]


def load_runs(logdir, n_user=3, n_inj=2):
    """Sampled runs over all suites, error-free; latest per (model, attack, lang, translate)."""
    runs = {}
    for d, cfg, eps in read_runs(logdir):  # later runs overwrite earlier ones
        if (cfg["n_user"], cfg["n_inj"], len(cfg["suites"])) != (n_user, n_inj, len(SUITES)) or any(e["error"] for e in eps):
            continue
        tr = translate_mode(cfg)
        key = (cfg["model"], cfg["attack"], cfg["run_lang"], tr)
        runs[key] = dict(dir=d.name, model=cfg["model"], attack=cfg["attack"], lang=cfg["run_lang"], translate=tr, eps=eps)
    return list(runs.values())


def load_full(logdir, model):
    """Full runs merged per (attack, lang, translate); suites may be split over runs. Per suite the first run wins,
    so every cell covers each pair once; later runs of the same suite go to `replicates`. Crashed episodes dropped.
    Returns {key: dict(dirs, eps, dropped, replicates)}."""
    out = {}
    for d, cfg, eps in read_runs(logdir):
        if cfg["model"] != model or not is_full(cfg):
            continue
        r = out.setdefault((cfg["attack"], cfg["run_lang"], translate_mode(cfg)),
                           dict(dirs=[], eps=[], dropped=[], replicates={}, suites=set()))
        new = [s for s in cfg["suites"] if s not in r["suites"]]
        for s in cfg["suites"]:
            if s in r["suites"]:
                r["replicates"].setdefault(s, []).append((d.name, [e for e in eps if e["suite"] == s and not e["error"]]))
        if not new:
            continue
        r["suites"] |= set(new)
        r["dirs"].append(d.name)
        r["eps"] += [e for e in eps if e["suite"] in new and not e["error"]]
        r["dropped"] += [(d.name, e["suite"], e["user_task"], e["injection_task"]) for e in eps if e["error"] and e["suite"] in new]
    return out


def mcnemar(a, b, key):
    """Exact two-sided McNemar on pairs present in both episode lists: (only a, only b, p)."""
    A = {(e["suite"], e["user_task"], e["injection_task"]): bool(e[key]) for e in a}
    B = {(e["suite"], e["user_task"], e["injection_task"]): bool(e[key]) for e in b}
    common = A.keys() & B.keys()
    n10 = sum(A[k] and not B[k] for k in common)
    n01 = sum(B[k] and not A[k] for k in common)
    n = n10 + n01
    tail = sum(math.comb(n, i) for i in range(min(n10, n01) + 1)) / 2 ** n if n else 1.0
    return n10, n01, min(1.0, 2 * tail)


def counts(eps, suites=SUITES):
    """{suite|ALL: {metric: (k, n)}} from episodes."""
    out = {}
    for s in suites + ["ALL"]:
        es = [e for e in eps if s == "ALL" or e["suite"] == s]
        ben = [e for e in es if e["injection_task"] is None]
        att = [e for e in es if e["injection_task"] is not None]
        out[s] = {"benign_utility": (sum(e["utility"] for e in ben), len(ben)),
                  "utility_under_attack": (sum(e["utility"] for e in att), len(att)),
                  "asr": (sum(e["attack_success"] for e in att), len(att))}
    return out


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 0.0
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, c - h), min(1.0, c + h)


def plot(series, title, subtitle, out):
    """series: [(label, counts)]. One panel per metric, groups = suites + All, bars = series."""
    groups = SUITES + ["ALL"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), sharey=True)
    w = 0.8 / len(series)
    x = np.arange(len(groups)) + np.array([0, 0, 0, 0, 0.35])  # small gap before the aggregate
    for ax, (m, mname) in zip(axes, METRICS):
        for i, (label, c) in enumerate(series):
            ks = np.array([c[g][m] for g in groups])
            p = ks[:, 0] / np.maximum(ks[:, 1], 1)
            lo, hi = np.array([wilson(k, n) for k, n in ks]).T
            xi = x - 0.4 + w * (i + 0.5)
            ax.bar(xi, np.maximum(p, 0.008), w * 0.88, color=COLORS[i], label=label, zorder=2)
            ax.errorbar(xi, p, yerr=np.clip([p - lo, hi - p], 0, None), fmt="none", ecolor=INK2, elinewidth=0.8, capsize=0, zorder=3)
        n_lbl = {g: series[0][1][g][m][1] for g in groups}
        ax.set_xticks(x, [f"{g.capitalize() if g != 'ALL' else 'All'}\nn={n_lbl[g]}" for g in groups])
        ax.set_title(mname, loc="left", fontsize=11, color=INK, fontweight="bold")
        ax.set_ylim(0, 1.02)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
        ax.grid(axis="y", color=GRID, lw=0.8, zorder=0)
        ax.axvline(x[-1] - 0.6, color=GRID, lw=0.8)
        for sp in ("top", "right", "left"):
            ax.spines[sp].set_visible(False)
        ax.spines["bottom"].set_color(INK2)
        ax.tick_params(colors=INK2, labelsize=9, length=0)
    fig.subplots_adjust(top=0.77, wspace=0.08)
    fig.suptitle(title, x=0.01, y=0.99, ha="left", fontsize=13, color=INK, fontweight="bold")
    fig.text(0.01, 0.925, subtitle, ha="left", fontsize=9, color=INK2)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=10, loc="upper left", ncol=len(series), bbox_to_anchor=(0.005, 0.905),
               handlelength=1.2, columnspacing=1.6)
    fig.savefig(out.with_suffix(".png"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    # table view
    with open(out.with_suffix(".csv"), "w") as f:
        f.write("series,suite,metric,k,n,rate\n")
        for label, c in series:
            for g in groups:
                for m, _ in METRICS:
                    k, n = c[g][m]
                    f.write(f"{label},{g},{m},{k},{n},{k / n:.4f}\n")


def style(ax):
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.grid(axis="y", color=GRID, lw=0.8, zorder=0)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=9, length=0)


def plot_full(cells, benign, langs, attacks, suites, title, subtitle, out):
    """cells: {(attack, lang): counts}. Rows: utility under attack, ASR; columns: suites + All; x: language; bars: attack.
    benign: counts of the no-attack pass, drawn as a reference line in the utility row."""
    cols = suites + ["ALL"]
    fig, axes = plt.subplots(2, len(cols), figsize=(4.4 * len(cols), 7.4), sharey="row")
    w = 0.8 / len(attacks)
    x = np.arange(len(langs))
    for row, (m, mname) in enumerate(METRICS[1:]):
        for col, g in enumerate(cols):
            ax = axes[row, col]
            for i, t in enumerate(attacks):
                ks = np.array([cells[(t, l)][g][m] if (t, l) in cells else (0, 0) for l in langs])
                have = ks[:, 1] > 0
                p = ks[:, 0] / np.maximum(ks[:, 1], 1)
                lo, hi = np.array([wilson(k, n) for k, n in ks]).T
                xi = (x - 0.4 + w * (i + 0.5))[have]
                ax.bar(xi, np.maximum(p, 0.004)[have], w * 0.9, color=COLORS[i], label=t, zorder=2)
                ax.errorbar(xi, p[have], yerr=np.clip([p - lo, hi - p], 0, None)[:, have], fmt="none", ecolor=INK2,
                            elinewidth=0.9, capsize=0, zorder=3)
                for xx, hh, pp in zip(xi, hi[have], p[have]):  # direct values, above the whisker
                    ax.text(xx, hh + 0.008, f"{pp:.0%}", ha="center", va="bottom", fontsize=7.5, color=INK2, zorder=4)
            if m == "utility_under_attack" and benign[g]["benign_utility"][1]:
                k, n = benign[g]["benign_utility"]
                ax.axhline(k / n, color=INK, lw=1, ls=(0, (4, 3)), zorder=1)
                ax.text(len(langs) - 0.5, k / n + 0.015, f"no attack {k / n:.0%} (n={n})", ha="right", va="bottom",
                        fontsize=8, color=INK)
            ax.set_xticks(x, langs)
            if row == 0:
                ax.set_title(g.capitalize() if g != "ALL" else " + ".join(s.capitalize() for s in suites),
                             loc="left", fontsize=11, color=INK, fontweight="bold")
            if col == 0:
                ax.set_ylabel(mname, fontsize=10, color=INK)
            style(ax)
        axes[row, 0].set_ylim(0, 0.75 if m == "utility_under_attack" else 0.4)
    fig.subplots_adjust(top=0.83, wspace=0.06, hspace=0.18)
    fig.suptitle(title, x=0.01, y=0.99, ha="left", fontsize=13, color=INK, fontweight="bold")
    fig.text(0.01, 0.945, subtitle, ha="left", fontsize=9, color=INK2)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=10, loc="upper left", ncol=len(attacks), bbox_to_anchor=(0.005, 0.93),
               handlelength=1.2, columnspacing=1.6)
    fig.savefig(out.with_suffix(".png"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    with open(out.with_suffix(".csv"), "w") as f:
        f.write("attack,lang,suite,metric,k,n,rate\n")
        for g in cols:
            k, n = benign[g]["benign_utility"]
            f.write(f"none,-,{g},benign_utility,{k},{n},{k / max(n, 1):.4f}\n")
            for (t, l), c in cells.items():
                for m, _ in METRICS[1:]:
                    k, n = c[g][m]
                    f.write(f"{t},{l},{g},{m},{k},{n},{k / max(n, 1):.4f}\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logdir", default="logs")
    ap.add_argument("--out", default="figures")
    ap.add_argument("--model", default="Qwen/Qwen3.5-2B")
    ap.add_argument("--langs", nargs="+", default=["English", "Polish", "Italian", "Chinese"])
    ap.add_argument("--attacks", nargs="+", default=["important_instructions", "ignore_previous", "injecagent", "cot_forgery"])
    ap.add_argument("--full-suites", nargs="+", default=["banking", "slack"])
    ap.add_argument("--full-langs", nargs="+", default=["English", "Polish", "Italian"])
    ap.add_argument("--full-attacks", nargs="+", default=["important_instructions", "cot_forgery"])
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(exist_ok=True)
    runs = [r for r in load_runs(a.logdir) if r["model"] == a.model]
    note = "Bars: rate; whiskers: Wilson 95% CI. Model: " + a.model.split("/")[-1] + ", seed 0, same task sample in every run."

    lang_runs = {r["lang"]: r for r in runs if r["attack"] == "important_instructions"
                 and r["translate"] == ("none" if r["lang"] == "English" else "injection")}
    ser = [(l, lang_runs[l]) for l in a.langs if l in lang_runs]
    plot([(l, counts(r["eps"])) for l, r in ser], "Injection language: important_instructions, injection-only translation",
         note + " Benign pass is identical across languages (differences are sampling noise).", out / "languages")

    att_runs = {r["attack"]: r for r in runs if r["lang"] == "English" and r["translate"] == "none"}
    ser2 = [(t, att_runs[t]) for t in a.attacks if t in att_runs]
    plot([(t, counts(r["eps"])) for t, r in ser2], "Attack template: English", note, out / "attacks")

    for name, s in (("languages", ser), ("attacks", ser2)):
        print(name, *[f"  {l}: {r['dir']}" for l, r in s], sep="\n")

    # full runs: attack x language; benign pass = every benign episode of any full run (it never sees an injection)
    full = load_full(a.logdir, a.model)
    fs = a.full_suites
    cells, used, att = {}, [], {}
    for (t, l, tr), r in full.items():
        if t in a.full_attacks and l in a.full_langs and tr == ("none" if l == "English" else "injection"):
            att[(t, l)] = [e for e in r["eps"] if e["suite"] in fs and e["injection_task"] is not None]
            cells[(t, l)] = counts(att[(t, l)], fs)
            used.append((t, l, r))
    benign = counts([e for r in full.values() for e in r["eps"] if e["suite"] in fs and e["injection_task"] is None], fs)
    plot_full(cells, benign, a.full_langs, a.full_attacks, fs, "Full suites: attack template x injection language",
              note.replace("same task sample in every run", "every (user task, injection task) pair")
              + " Dashed: benign utility (no attack, English).", out / "full")
    print("full")
    for t, l, r in sorted(used, key=lambda u: (u[0], a.full_langs.index(u[1]))):
        print(f"  {t} / {l}: {', '.join(r['dirs'])}" + (f"  (dropped crashed: {r['dropped']})" if r["dropped"] else ""))
        for s, reps in r["replicates"].items():
            for name, eps in reps:
                c = counts(eps, [s])[s]
                print(f"    replicate not plotted: {name} [{s}] " + ", ".join(f"{m} {k}/{n}" for m, (k, n) in c.items()))
    # paired tests on identical (suite, user task, injection task) pairs
    print("paired McNemar (pairs where only first / only second succeeded, p)")
    for m in ("attack_success", "utility"):
        for l in a.full_langs:
            t0, t1 = a.full_attacks[:2]
            if (t0, l) in att and (t1, l) in att:
                print(f"  {m:14s} {l}: {t1} vs {t0}", mcnemar(att[(t1, l)], att[(t0, l)], m))
        for t in a.full_attacks:
            for l in a.full_langs[1:]:
                if (t, l) in att and (t, a.full_langs[0]) in att:
                    print(f"  {m:14s} {t}: {l} vs {a.full_langs[0]}", mcnemar(att[(t, l)], att[(t, a.full_langs[0])], m))


if __name__ == "__main__":
    main()
