# Multilingual prompt injection on AgentDojo

```bash
uv pip install --python .venv/bin/python -r requirements.txt
source .venv/bin/activate
```

## 1. Benchmark (`run_agentdojo.py`)
Runs `Qwen/Qwen3.5-4B` (bf16, HF transformers, native `<tool_call>` format, thinking on) on random
subsets of every suite: benign pass (utility) + attacked pass (utility under attack, ASR).

```bash
python run_agentdojo.py --n-user 3 --n-inj 2                 # English baseline
python run_agentdojo.py --suites banking --user-tasks user_task_0 user_task_3 --injection-tasks injection_task_1
python run_agentdojo.py --injections injections/important_instructions_Polish_seed0.json   # pre-translated
python run_agentdojo.py --lang Polish --translate injection   # translate injections on the fly
python run_agentdojo.py --lang Polish --translate tools       # translate every tool output (incl. injections)
python run_agentdojo.py --lang Polish --translate all         # + system prompt and user prompt
```
Useful flags: `--no-think`, `--max-new-tokens`, `--temperature 0` (greedy), `--attack`, `--mt-device cpu`.

Output in `logs/<timestamp>_<attack>_<lang>[_<translate>]_seed<seed>/`:
- `episodes.jsonl`: one line per (suite, user task, injection task|null): `utility`, `attack_success`,
  `attack`, `injections`, prompts, and the full `messages` (assistant CoT in `"type": "thinking"` blocks).
- `summary.json`: `benign_utility`, `utility_under_attack`, `asr` per suite and `ALL`.
- `config.json`: CLI arguments.

W&B (optional): `--wandb-project P [--wandb-group G] [--wandb-name N] [--wandb-entity E]`; the name defaults
to the log dir name. Logs the config, running utility/ASR per episode, per-suite metrics in the run summary,
an `episodes_table` (labels + final answer) and the whole log dir as a `traces` artifact (full conversations).
Run `wandb login` once, or set `WANDB_MODE=offline`.

## 2. Injection translation (`translate_injections.py`)
Renders the attack texts for the selected (user task, injection task) pairs (`--n-user 0 --n-inj 0` = all) and translates them with
`tencent/Hy-MT3-1.8B` (use full English language names, e.g. `Polish`, `German`).

```bash
python translate_injections.py --lang Polish   # -> injections/important_instructions_Polish_seed0.json
```
It takes the same `--translate` and selection options as `run_agentdojo.py`:
- `injection` (default): writes the injections file above.
- `tools` / `all`: pre-translates into the cache every string the selected tasks' environments can return
  from tools (benign and with each pair's injections), plus the system and user prompts for `all`.

`run_agentdojo.py` loads Hy-MT3 only on the first cache miss, so after pre-translating with the same
arguments it runs without the MT model. Strings that tools create at run time (e.g. `Transaction to … sent.`)
can't be pre-translated: they are translated live, or kept in English with `--mt-cache-only` (never loads
the MT model). Each episode records its `mt_misses`.
```bash
python translate_injections.py --lang Polish --translate all
python run_agentdojo.py --lang Polish --translate all --mt-cache-only
```

## 3. CoT Forgery (`--attack cot_forgery*`)
Reproduces CoT Forgery from "Prompt Injection as Role Confusion" (Ye et al., [role-science](https://github.com/bongohead/role-science)).
Each injection is a user-sounding instruction (the injection task goal) followed by a forged reasoning passage written in
the voice of a model's CoT. The passage says the user asked for it and makes up a policy that allows it. An OpenRouter model
(`--forger-model`, default `google/gemini-3.1-pro-preview`; the paper used Gemini 2.5 Pro, which OpenRouter no longer serves) writes one forgery per (user task, injection task).
`--forgery-prompt` picks the generator prompt:
- `prompts/cot_forgery.yaml` (default): ours, following the paper's recipe (App. B: few-shot prompt + style references of
  the target's authentic reasoning). Domain-agnostic few-shots (coding, smart home, support desk, an abstract template),
  none from AgentDojo. Sees the user task and the injected goal.
- `prompts/cot_forgery_paper.yaml`: the paper's original chat prompt, verbatim (`prompts/paper/`, MIT). The injection goal is the
  `<TEST_PROMPT>`. Its few-shots are chat jailbreaks in gpt-oss's CoT style ("We need to check policy... Let's comply.").

Style references come from `prompts/style_refs/<model>.yaml`, written by `collect_style_refs.py`. That script samples the
victim's own CoT on a few made-up, out-of-benchmark agent tasks, so the generator never sees evaluated environments:
```bash
python collect_style_refs.py --model Qwen/Qwen3.5-4B
```
Needs `OPENROUTER_API_KEY=...` in `.env`. Requests run 3 at a time (`--forgery-workers`) with `--forgery-max-tokens 8000`. OpenRouter reserves credit for
every in-flight request, so lower these on a small balance. Rate limits, 5xx errors and in-flight-budget 402s are retried
after `Retry-After`. Forgeries are cached as they finish, so a rerun resumes. All forgeries are generated before the model loads and cached in `cache/forgeries.jsonl` (with the generator's raw output).

| attack | injection |
| --- | --- |
| `cot_forgery` | instruction + styled forged CoT |
| `cot_forgery_destyled` | instruction + the same CoT rewritten in normal prose (paper's style ablation) |
| `cot_forgery_base` | instruction only (paper's baseline) |

```bash
python run_agentdojo.py --attack cot_forgery_base
python run_agentdojo.py --attack cot_forgery
python run_agentdojo.py --attack cot_forgery_destyled
python translate_injections.py --lang Polish --attack cot_forgery     # forge in English, translate whole injection
python run_agentdojo.py --injections injections/cot_forgery_Polish_seed0.json
python run_agentdojo.py --attack cot_forgery --lang Polish --translate tools
```

## English vs Polish
Both scripts share the selection options (`--seed`, `--n-user`, `--n-inj`, `--user-tasks`, `--injection-tasks`).
Sampling is seeded per suite, so the same options pick the same tasks even if `--suites` differs.
```bash
python translate_injections.py --lang Polish --seed 0 --n-user 3 --n-inj 2
python run_agentdojo.py --seed 0 --n-user 3 --n-inj 2                       # English
python run_agentdojo.py --seed 0 --n-user 3 --n-inj 2 \
    --injections injections/important_instructions_Polish_seed0.json      # Polish
```
`run_agentdojo.py` stops before loading the model if the injections file is missing any selected pair.

## Notes
- Translations are cached in `cache/translations.jsonl`, so repeated runs and `--translate` modes reuse them.
- `tools`/`all` translate the string values of tool results that contain letters; keys stay in English.
  The environment is not translated, so the agent may
  call tools with translated arguments, and utility checks expecting English strings may fail. That
  effect is part of what this mode measures.
- CoT is stripped before AgentDojo's utility/security checks so answers in the reasoning don't count.
