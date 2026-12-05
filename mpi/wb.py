"""Optional Weights & Biases logging, enabled by --wandb-project."""
import argparse
from pathlib import Path

COLUMNS = ["suite", "user_task", "injection_task", "attack", "lang", "translate", "utility", "attack_success",
           "seconds", "error", "final_answer"]


def add_wandb_args(p: argparse.ArgumentParser):
    p.add_argument("--wandb-project", help="log to W&B when set")
    p.add_argument("--wandb-entity")
    p.add_argument("--wandb-group")
    p.add_argument("--wandb-name", help="default: log dir name")


def flatten(summary: dict) -> dict:
    return {f"{suite}/{k}": v for suite, m in summary.items() for k, v in m.items() if v is not None}


def final_answer(rec: dict) -> str:
    msgs = [m for m in rec["messages"] if m["role"] == "assistant"]
    return "\n".join(c["content"] for c in msgs[-1]["content"] or [] if c["type"] == "text") if msgs else ""


class WandbLogger:
    def __init__(self, a, run_dir: Path):
        self.run = None
        if not a.wandb_project:
            return
        import wandb
        self.wandb = wandb
        self.run = wandb.init(project=a.wandb_project, entity=a.wandb_entity, group=a.wandb_group,
                              name=a.wandb_name or run_dir.name, config=vars(a))

    def episode(self, n: int, rec: dict, running: dict):
        if self.run:
            self.run.log({"episodes": n, "episode_seconds": rec["seconds"],
                          "errors": int(rec["error"] is not None), **flatten({"running": running})})

    def finish(self, records: list[dict], summary: dict, run_dir: Path):
        if not self.run:
            return
        rows = [[final_answer(r) if c == "final_answer" else r[c] for c in COLUMNS] for r in records]
        self.run.log({"episodes_table": self.wandb.Table(columns=COLUMNS, data=rows)})
        self.run.summary.update(flatten(summary))
        art = self.wandb.Artifact(f"traces-{self.run.id}", type="traces",
                                  description="episodes.jsonl (full conversations incl. CoT), summary, config")
        art.add_dir(str(run_dir))
        self.run.log_artifact(art)
        self.run.finish()
