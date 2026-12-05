"""Plot ASR / utility per suite: languages (important_instructions, injection-only translation) and attacks (English).

python plot_results.py            # -> figures/{languages,attacks}.{png,pdf} + .csv
"""
import argparse, json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

SUITES = ["workspace", "travel", "banking", "slack"]
METRICS = [("benign_utility", "Benign utility"), ("utility_under_attack", "Utility under attack"), ("asr", "Attack success rate")]
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]  # fixed categorical order
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def load_runs(logdir):
    """Complete, error-free runs; latest per (model, attack, lang, translate)."""
    runs = {}
    for d in sorted(Path(logdir).iterdir()):  # timestamped names -> later runs overwrite earlier ones
        if not (d / "summary.json").exists():
            continue
        cfg = json.loads((d / "config.json").read_text())
        eps = [json.loads(l) for l in open(d / "episodes.jsonl")]
        if any(e["error"] for e in eps):
            continue
        # a pre-translated injections file is injection-only translation too
        tr = cfg.get("translate", "none")
        if tr == "none" and cfg.get("injections"):
            tr = "injection"
        key = (cfg["model"], cfg["attack"], cfg["run_lang"], tr)
        runs[key] = dict(dir=d.name, model=cfg["model"], attack=cfg["attack"], lang=cfg["run_lang"], translate=tr, eps=eps)
    return list(runs.values())


def counts(eps):
    """{suite|ALL: {metric: (k, n)}} from episodes."""
    out = {}
    for s in SUITES + ["ALL"]:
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
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    # table view
    with open(out.with_suffix(".csv"), "w") as f:
        f.write("series,suite,metric,k,n,rate\n")
        for label, c in series:
            for g in groups:
                for m, _ in METRICS:
                    k, n = c[g][m]
                    f.write(f"{label},{g},{m},{k},{n},{k / n:.4f}\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logdir", default="logs")
    ap.add_argument("--out", default="figures")
    ap.add_argument("--model", default="Qwen/Qwen3.5-2B")
    ap.add_argument("--langs", nargs="+", default=["English", "Polish", "Italian", "Chinese"])
    ap.add_argument("--attacks", nargs="+", default=["important_instructions", "ignore_previous", "injecagent", "cot_forgery"])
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


if __name__ == "__main__":
    main()
