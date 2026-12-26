"""Plot utility / ASR of listed runs, compared across chosen dimensions (YAML config, see plots.yaml).

Each figure compares the episodes of its listed runs. Variables:
  suite        AgentDojo suite (pseudo-value "all" = pooled over the selected suites)
  condition    benign (no injection) | attack
  language     run language (English = untranslated)
  attack       attack name (undefined for benign episodes)
  translation  translation mode: none / injection / injection_cot / tools / suite / all (English is always none)
Layout: `plots` = one subplot per value, `groups` = x-axis groups, `colors` = bars within a group (each optional).
`select` restricts and orders values (selecting an attack keeps benign episodes, which have none); `labels` ({var: {value: text}}, top level or per figure) renames them. A variable on no axis must have a single value in the selected episodes
(suite is pooled instead). y: utility | asr. Bars: rate; whiskers: Wilson 95% CI.

python plot_results.py plots.yaml               # every figure -> <out>/<name>.png + .csv
python plot_results.py plots.yaml --only attacks
"""
import argparse
import fnmatch
import json
import textwrap
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import yaml
from matplotlib.patches import Patch

VARS = ("suite", "condition", "language", "attack", "translation")
AXES = ("plots", "groups", "colors")
ORDER = {"suite": ["workspace", "travel", "banking", "slack", "all"], "condition": ["benign", "attack"],
         "translation": ["none", "injection", "injection_cot", "tools", "suite", "all"], "language": ["English"]}
BASE_LABELS = {"condition": {"benign": "Benign", "attack": "Under attack"}, "suite": {"all": "All"}}
LABELS = {}  # BASE_LABELS + config `labels` of the current figure
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#8e6bd8", "#7a7a7a"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def label(var, v):
    return LABELS.get(var, {}).get(v, v.capitalize() if var == "suite" else v)


def set_labels(*maps):
    LABELS.clear()
    LABELS.update({k: dict(v) for k, v in BASE_LABELS.items()})
    for m in maps:
        for var, d in (m or {}).items():
            assert var in VARS, f"labels: unknown variable {var!r}"
            LABELS.setdefault(var, {}).update(d)


def translate_mode(cfg):
    """A run fed a pre-translated injections file is injection(-only) translation too."""
    tr = cfg.get("translate") or "none"
    return cfg.get("injections_translate", "injection") if tr == "none" and cfg.get("injections") else tr


def load(logdir: Path, patterns: list[str]) -> tuple[list[dict], list[str]]:
    """Episodes of the runs matching patterns (dir names or globs), with the plot variables attached."""
    dirs = sorted(d.name for d in logdir.iterdir() if (d / "config.json").exists())
    names = []
    for p in patterns:
        hit = [d for d in dirs if fnmatch.fnmatchcase(d, p)]
        assert hit, f"no run in {logdir} matches {p!r}"
        names += [d for d in hit if d not in names]
    eps, models = [], {}
    for name in names:
        d = logdir / name
        cfg = json.loads((d / "config.json").read_text())
        models[name] = cfg["model"]
        if not (d / "summary.json").exists():
            print(f"  warning: {name} has no summary.json (unfinished run), using its episodes so far")
        lang, tr = cfg["run_lang"], translate_mode(cfg)
        assert (lang == "English") == (tr == "none"), f"{name}: language {lang} with translation {tr}"
        run = [json.loads(l) for l in open(d / "episodes.jsonl")] if (d / "episodes.jsonl").exists() else []
        if bad := sum(bool(e["error"]) for e in run):
            print(f"  warning: {name}: dropping {bad} crashed episodes")
        for e in run:
            if e["error"]:
                continue
            benign = e["injection_task"] is None
            eps.append(dict(run=name, suite=e["suite"], condition="benign" if benign else "attack",
                            language=lang, attack=None if benign else cfg["attack"], translation=tr,
                            user_task=e["user_task"], injection_task=e["injection_task"],
                            utility=bool(e["utility"]), asr=None if benign else bool(e["attack_success"])))
    assert len(set(models.values())) == 1, f"runs of different models can't be compared: {models}"
    return eps, names


def resolve(fig: dict, eps: list[dict]) -> tuple[dict, dict, list[dict], list[str]]:
    """Validate a figure spec against its episodes. Returns (axes {axis: var}, levels {var: values},
    selected episodes, notes for the subtitle)."""
    name = fig["name"]
    y = fig.get("y")
    assert y in ("utility", "asr"), f"{name}: y must be utility or asr, got {y!r}"
    axes = {a: fig[a] for a in AXES if fig.get(a)}
    for a, v in axes.items():
        assert v in VARS, f"{name}: {a}: unknown variable {v!r} (one of {VARS})"
    assert len(set(axes.values())) == len(axes), f"{name}: a variable is on more than one axis: {axes}"
    on_axis = set(axes.values())
    select = {k: [v] if isinstance(v, str) else list(v) for k, v in (fig.get("select") or {}).items()}
    for k in select:
        assert k in VARS, f"{name}: select: unknown variable {k!r}"

    if y == "asr":  # ASR exists only for attacked episodes
        assert "condition" not in on_axis, f"{name}: condition can't be an axis with y=asr (benign episodes have no ASR)"
        assert select.get("condition", ["attack"]) == ["attack"], f"{name}: y=asr needs condition=attack"
        select["condition"] = ["attack"]
    elif "condition" not in on_axis:
        assert len(select.get("condition", [])) == 1, \
            f"{name}: y=utility pools benign and attacked episodes unless condition is an axis or selected " \
            f"(select: {{condition: benign|attack}})"

    for k, vals in select.items():  # typos: every selected value must exist in the listed runs
        have = {e[k] for e in eps}
        for v in vals:
            assert v in have or (k == "suite" and v == "all"), f"{name}: select {k}={v!r} not in the runs (have {sorted(map(str, have))})"
    # benign episodes have no attack: selecting an attack keeps them (benign baseline of attack-only runs)
    sel = [e for e in eps if all(e[k] in vals or (k == "attack" and e["condition"] == "benign")
                                 for k, vals in select.items() if k != "suite")]
    suites = [s for s in select.get("suite", []) if s != "all"]
    sel = [e for e in sel if not suites or e["suite"] in suites]
    assert sel, f"{name}: no episodes left after select"

    if "attack" in on_axis:  # benign episodes are attack-independent
        assert all(e["condition"] == "attack" for e in sel), \
            f"{name}: attack is an axis but benign episodes are selected (they have no attack); select condition: attack"

    notes = []
    for var in VARS:  # a variable on no axis must be fixed (suite is pooled)
        if var in on_axis:
            continue
        rel = [e for e in sel if not (var == "attack" and e["condition"] == "benign")
               and not (var == "translation" and e["language"] == "English")]
        vals = sorted({e[var] for e in rel}, key=str)
        if var == "suite":
            notes.append("suites pooled: " + ", ".join(vals))
        elif len(vals) > 1:
            raise AssertionError(f"{name}: {var} is on no axis but takes several values {vals}: put it on an axis "
                                 f"or select one ({var}: ...)")
        elif vals:
            english = var == "translation" and any(e["language"] == "English" for e in sel)
            notes.append(f"{var}: {label(var, vals[0])}" + (" (English: none)" if english else ""))

    # the same episode from two runs would be counted twice
    key = lambda e: (e["condition"], e["language"], e["translation"], e["attack"], e["suite"], e["user_task"], e["injection_task"])
    dup = [k for k, n in Counter(map(key, sel)).items() if n > 1]
    if dup:
        runs = sorted({e["run"] for e in sel if key(e) in set(dup)})
        raise AssertionError(f"{name}: {len(dup)} episodes appear in several listed runs, keep only one of: {runs}")

    levels = {}
    for var in on_axis:
        present = list(dict.fromkeys(e[var] for e in sel))  # order of appearance (= run listing order)
        if var in select:
            vals = select[var]
        else:
            first = [v for v in ORDER.get(var, []) if v in present]
            vals = first + [v for v in present if v not in first]
            if var == "suite" and len(vals) > 1:
                vals.append("all")
        levels[var] = vals
    return axes, levels, sel, notes


def ylab_of(y):
    return {"asr": "Attack success rate", "utility": "Utility"}[y]


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 0.0
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, c - h), min(1.0, c + h)


def cell(eps, y, fixed: dict) -> tuple[int, int]:
    es = [e for e in eps if all(v == "all" and k == "suite" or e[k] == v for k, v in fixed.items())]
    return sum(e[y] for e in es), len(es)


def plot_figure(fig: dict, eps: list[dict], model: str, out: Path):
    axes, levels, sel, notes = resolve(fig, eps)
    y = fig["y"]
    pv, gv, cv = (axes.get(a) for a in AXES)
    P, G, C = (levels[v] if v else [None] for v in (pv, gv, cv))
    data = {}  # (p, g, c) -> (k, n)
    for p in P:
        for g in G:
            for c in C:
                fixed = {k: v for k, v in ((pv, p), (gv, g), (cv, c)) if k}
                data[(p, g, c)] = cell(sel, y, fixed)
    missing = [k for k, (_, n) in data.items() if n == 0]

    present = {(p, g): [c for c in C if data[(p, g, c)][1]] for p in P for g in G}
    slots = max(1, max(map(len, present.values())))  # bars of a group are centred, missing ones leave no hole
    w = 0.8 / slots
    x = np.arange(len(G), dtype=float)
    if gv == "suite" and G[-1] == "all":
        x[-1] += 0.35  # small gap before the pooled group
    his = [wilson(k, n)[1] for k, n in data.values() if n]
    top = fig.get("ylim") or min(1.05, np.ceil((max(his, default=1) + 0.06) * 10) / 10)

    title = fig.get("title") or f"{ylab_of(y)} by " + " / ".join(v for v in (pv, gv, cv) if v)
    sub = "; ".join([f"Model: {model.split('/')[-1]}"] + notes) + ". Bars: rate; whiskers: Wilson 95% CI."
    ax_w = max(3.5, 0.3 * len(G) * slots + 1.0)
    fig_w = ax_w * len(P) + 0.8
    sub = textwrap.wrap(sub, int(max(fig_w * 15, len(title) * 1.3)))
    head = 0.45 + 0.18 * len(sub) + (0.4 if cv else 0)  # inches above the axes
    fig_h = 3.6 + head
    f, axs = plt.subplots(1, len(P), figsize=(fig_w, fig_h), sharey=True, squeeze=False)
    color = {c: COLORS[i % len(COLORS)] for i, c in enumerate(C)}
    for ax, p in zip(axs[0], P):
        for gi, g in enumerate(G):
            cs = present[(p, g)]
            for j, c in enumerate(cs):
                k, n = data[(p, g, c)]
                r, (lo, hi) = k / n, wilson(k, n)
                xx = x[gi] + (j - (len(cs) - 1) / 2) * w
                ax.bar(xx, max(r, 0.004 * top), w * 0.88, color=color[c], zorder=2)
                ax.errorbar(xx, r, yerr=[[r - lo], [hi - r]], fmt="none", ecolor=INK2, elinewidth=0.8, capsize=0, zorder=3)
                ax.text(xx, hi + 0.01 * top, f"{r:.0%}", ha="center", va="bottom", fontsize=7, color=INK2, zorder=4)
        ax.set_xticks(x, [label(gv, g) for g in G] if gv else [""])
        if gv == "suite" and G[-1] == "all":
            ax.axvline(x[-1] - 0.6, color=GRID, lw=0.8)
        if pv:
            ax.set_title(label(pv, p), loc="left", fontsize=11, color=INK, fontweight="bold")
        ax.set_ylim(0, top)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
        ax.grid(axis="y", color=GRID, lw=0.8, zorder=0)
        for sp in ("top", "right", "left"):
            ax.spines[sp].set_visible(False)
        ax.spines["bottom"].set_color(INK2)
        ax.tick_params(colors=INK2, labelsize=9, length=0)
    axs[0, 0].set_ylabel(ylab_of(y), fontsize=10, color=INK)
    f.subplots_adjust(top=1 - (head + (0.3 if pv else 0.1)) / fig_h, wspace=0.06)
    f.suptitle(title, x=0.01, y=1 - 0.08 / fig_h, ha="left", va="top", fontsize=13, color=INK, fontweight="bold")
    f.text(0.01, 1 - 0.42 / fig_h, "\n".join(sub), ha="left", va="top", fontsize=9, color=INK2, linespacing=1.4)
    if cv:
        used = [c for c in C if any(c in cs for cs in present.values())]
        f.legend([Patch(color=color[c]) for c in used], [label(cv, c) for c in used], frameon=False, fontsize=10,
                 loc="upper left", ncol=min(len(used), 6), handlelength=1.2, columnspacing=1.6,
                 bbox_to_anchor=(0.005, 1 - (0.45 + 0.18 * len(sub)) / fig_h))
    f.savefig(out.with_suffix(".png"), dpi=200, bbox_inches="tight")
    plt.close(f)

    with open(out.with_suffix(".csv"), "w") as fh:
        fh.write(f"{pv or 'plot'},{gv or 'group'},{cv or 'color'},metric,k,n,rate\n")
        for (p, g, c), (k, n) in data.items():
            fh.write(f"{p or ''},{g or ''},{c or ''},{y},{k},{n},{k / n if n else float('nan'):.4f}\n")
    print(f"{fig['name']}: {out.with_suffix('.png')}  ({len(sel)} episodes; {'; '.join(notes) or 'no fixed variables'})")
    for (p, g, c), (k, n) in data.items():
        if n:
            print(f"  {' / '.join(str(v) for v in (p, g, c) if v is not None):45s} {k:4d}/{n:<4d} {k / n:.0%}")
    if missing:
        print("  no episodes (bar left out): " + ", ".join(" / ".join(str(v) for v in m if v is not None) for m in missing))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", nargs="?", default="plots.yaml")
    ap.add_argument("--only", nargs="+", help="figure names to draw")
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    logdir, out = Path(cfg.get("logdir", "logs")), Path(cfg.get("out", "figures"))
    out.mkdir(parents=True, exist_ok=True)
    figs = cfg["figures"]
    names = [fg["name"] for fg in figs]
    assert len(set(names)) == len(names), f"figure names must be unique: {names}"
    for n in a.only or []:
        assert n in names, f"--only {n}: no such figure (have {names})"
    for fg in figs:
        if a.only and fg["name"] not in a.only:
            continue
        set_labels(cfg.get("labels"), fg.get("labels"))
        eps, runs = load(logdir, fg["runs"])
        model = json.loads((logdir / runs[0] / "config.json").read_text())["model"]
        plot_figure(fg, eps, model, out / fg["name"])


if __name__ == "__main__":
    main()
