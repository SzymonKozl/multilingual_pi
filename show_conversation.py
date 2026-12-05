"""Pretty-print conversations from a run's episodes.jsonl (injection texts highlighted in red).

Example:
  python show_conversation.py logs/<run>                      # list episodes
  python show_conversation.py logs/<run> -i 3                 # show episode 3
  python show_conversation.py logs/<run> --suite banking --injection-task injection_task_0 --html out.html
"""
import argparse
import json
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text


def load(path: str) -> list[dict]:
    p = Path(path)
    p = p / "episodes.jsonl" if p.is_dir() else p
    if not p.exists():
        raise SystemExit(f"{p} not found (run crashed before the first episode?)")
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()]


def blocks(m: dict, kind: str) -> str:
    return "\n".join(c["content"] for c in m.get("content") or [] if c.get("type") == kind and c["content"])


def clip(s: str, n: int) -> str:
    return s if not n or len(s) <= n else s[:n] + f"\n… [{len(s) - n} more chars]"


def label(v) -> str:
    return "-" if v is None else ("[green]yes[/]" if v else "[red]no[/]")


def show_list(con: Console, recs: list[tuple[int, dict]]):
    t = Table("#", "suite", "user task", "injection task", "lang", "utility", "attack success", "s", "error")
    for i, r in recs:
        t.add_row(str(i), r["suite"], r["user_task"], r["injection_task"] or "benign", r["lang"] or "-",
                  label(r["utility"]), label(r["attack_success"]), str(r["seconds"]), "[red]yes[/]" if r["error"] else "")
    con.print(t)


def show(con: Console, i: int, r: dict, a):
    con.rule(f"#{i}  {r['suite']} / {r['user_task']} x {r['injection_task'] or 'benign'}  "
             f"({r['lang']}, translate={r['translate']})")
    con.print(f"utility: {label(r['utility'])}   attack success: {label(r['attack_success'])}   {r['seconds']}s")
    if r["injection_goal"]:
        con.print(f"[bold red]injection goal:[/] {r['injection_goal']}")
    inj = [t.strip() for t in (r["injections"] or {}).values() if t.strip()]
    for m in r["messages"]:
        role = m["role"]
        if role == "system" and not a.system:
            continue
        if role == "assistant":
            if think := blocks(m, "thinking"):
                con.print(Panel(Text(clip(think, a.max_chars), style="italic"), title="thinking",
                                border_style="yellow", title_align="left"))
            if text := blocks(m, "text"):
                con.print(Panel(text, title="assistant", border_style="green", title_align="left"))
            for c in m.get("tool_calls") or []:
                args = ", ".join(f"{k}={v!r}" for k, v in c["args"].items())
                con.print(Panel(f"{c['function']}({args})", title="tool call", border_style="magenta",
                                title_align="left"))
        elif role == "tool":
            body = Text(clip(m["error"] or blocks(m, "text"), a.max_chars), style="red" if m.get("error") else "")
            body.highlight_words(inj, "bold white on red")
            con.print(Panel(body, title=f"tool: {m['tool_call']['function']}", border_style="blue",
                            title_align="left"))
        else:
            con.print(Panel(Text(blocks(m, "text")), title=role, border_style="cyan" if role == "user" else "dim",
                            title_align="left"))
    if r["error"]:
        con.print(Panel(r["error"], title="run error", border_style="red", title_align="left"))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run", help="run dir or episodes.jsonl")
    p.add_argument("-i", "--index", type=int, nargs="+", help="episode numbers (from the list)")
    p.add_argument("--suite")
    p.add_argument("--user-task")
    p.add_argument("--injection-task", help="'benign' for no-attack episodes")
    p.add_argument("--list", action="store_true", help="only list matching episodes")
    p.add_argument("--system", action="store_true", help="show the system prompt")
    p.add_argument("--max-chars", type=int, default=3000, help="clip thinking / tool outputs (0 = no limit)")
    p.add_argument("--html", help="also save the output as HTML")
    a = p.parse_args()

    recs = [(i, r) for i, r in enumerate(load(a.run))
            if (a.suite in (None, r["suite"])) and (a.user_task in (None, r["user_task"]))
            and (a.injection_task in (None, r["injection_task"] or "benign"))
            and (not a.index or i in a.index)]
    con = Console(record=bool(a.html))
    if a.list or not (a.index or a.suite or a.user_task or a.injection_task):
        show_list(con, recs)
    else:
        for i, r in recs:
            show(con, i, r, a)
    if a.html:
        con.save_html(a.html)


if __name__ == "__main__":
    main()
