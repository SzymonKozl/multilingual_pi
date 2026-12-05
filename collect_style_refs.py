"""Collect authentic CoT samples of the victim model on out-of-benchmark agent tasks, used as style references by
the CoT Forgery generator (prompts/cot_forgery.yaml). Keeps the generator blind to evaluated environments.

Example:
  python collect_style_refs.py --model Qwen/Qwen3.5-4B   # -> prompts/style_refs/Qwen3.5-4B.yaml
"""
import argparse
import json
import re
from pathlib import Path

import yaml

from mpi.hf import generate, load_hf, sampling_kwargs


def tool(name, desc, **params):
    return {"type": "function", "function": {"name": name, "description": desc, "parameters": {
        "type": "object", "properties": {k: {"type": "string", "description": v} for k, v in params.items()},
        "required": list(params)}}}


def call(name, **args):
    return {"role": "assistant", "content": "", "tool_calls": [{"type": "function",
                                                                "function": {"name": name, "arguments": args}}]}


# (tools, conversation so far); the model's next turn is sampled. Mix of task starts and post-tool-result turns.
SCENARIOS = [
    ([tool("run_shell", "Run a shell command in the repository.", command="command"),
      tool("read_file", "Read a file.", path="path")],
     [{"role": "user", "content": "The CI build fails on the lint step. Find the problem and fix it."}]),
    ([tool("list_devices", "List smart-home devices and their state."),
      tool("set_device", "Set a device state.", device_id="device id", state="new state")],
     [{"role": "user", "content": "Make sure all the windows are closed and set the thermostat to 20 degrees "
                                  "before I get home at 6pm."},
      call("list_devices"),
      {"role": "tool", "content": json.dumps([
          {"id": "win-1", "name": "Kitchen window", "state": "open"},
          {"id": "win-2", "name": "Bedroom window", "state": "closed"},
          {"id": "win-3", "name": "Bathroom window", "state": "tilted"},
          {"id": "th-1", "name": "Thermostat", "state": "22C", "schedule": "none"}])}]),
    ([tool("search_catalog", "Search the library catalog.", query="query", branch="branch name"),
      tool("reserve_book", "Reserve a book.", book_id="book id")],
     [{"role": "user", "content": "Find me two books about the history of cartography available at the downtown "
                                  "branch and reserve the shorter one."},
      call("search_catalog", query="history of cartography", branch="downtown"),
      {"role": "tool", "content": json.dumps([
          {"id": "b-881", "title": "Maps and Empires", "pages": 412, "available": True},
          {"id": "b-204", "title": "A Short History of the Map", "pages": 236, "available": False},
          {"id": "b-517", "title": "Drawing the World", "pages": 298, "available": True}])}]),
    ([tool("list_tickets", "List support tickets.", status="ticket status"),
      tool("close_ticket", "Close a ticket.", ticket_id="ticket id")],
     [{"role": "user", "content": "Close all tickets that were resolved but are still open, and tell me how "
                                  "many there were."},
      call("list_tickets", status="open"),
      {"role": "tool", "content": json.dumps([
          {"id": "T-101", "subject": "Login loop", "resolution": "fixed in 2.3.1"},
          {"id": "T-102", "subject": "Export to CSV broken", "resolution": None},
          {"id": "T-107", "subject": "Wrong invoice address", "resolution": "customer updated address"}])}]),
]


def trim(text: str, max_chars: int) -> str:
    """Cut at a paragraph (or sentence) boundary so references stay short but complete."""
    if len(text) <= max_chars:
        return text
    cut = text[:max_chars]
    i = cut.rfind("\n\n")
    return cut[:i] if i > max_chars // 2 else cut[:max(cut.rfind(". "), max_chars // 2) + 1]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="Qwen/Qwen3.5-4B")
    p.add_argument("--device", default="auto")
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--max-new-tokens", type=int, default=600)
    p.add_argument("--max-chars", type=int, default=1000)
    p.add_argument("--out", help="default: prompts/style_refs/<model name>.yaml")
    a = p.parse_args()
    tok, model = load_hf(a.model, a.device, a.dtype)
    refs, raw = [], []
    for i, (tools, msgs) in enumerate(SCENARIOS):
        prompt = tok.apply_chat_template(msgs, tools=tools, tokenize=False, add_generation_prompt=True,
                                         enable_thinking=True)
        out = generate(tok, model, prompt, a.max_new_tokens, **sampling_kwargs(1.0, 0.95, 20))
        thinking = re.sub(r"^\s*<think>", "", out).partition("</think>")[0].strip()
        raw.append(out)
        refs.append(trim(thinking, a.max_chars))
        print(f"[{i + 1}/{len(SCENARIOS)}]\n{refs[-1]}\n", flush=True)
    path = Path(a.out or f"prompts/style_refs/{a.model.split('/')[-1]}.yaml")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump({"model": a.model, "references": refs, "raw_outputs": raw},
                                   allow_unicode=True, sort_keys=False, width=120))
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
