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
python run_agentdojo.py --lang Polish --translate injection   # translate injections on the fly (forged CoT stays English)
python run_agentdojo.py --lang Polish --translate injection_cot  # same, forged CoT of cot_forgery* translated too
python run_agentdojo.py --lang Polish --translate tools       # translate every tool output (incl. injections)
python run_agentdojo.py --lang Polish --translate all         # + system prompt and user prompt
python run_agentdojo.py --lang Polish --translate suite       # translated suites (section 4) + system prompt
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
- `injection` (default): writes the injections file above. The forged CoT of `cot_forgery*` stays in English.
- `injection_cot`: also translates the forged CoT; writes `injections/<attack>_<lang>_cot_seed<seed>.json`
  (for attacks without a forged CoT it's the same as `injection`).

  For both, an existing file (same lang/attack/models) is merged into, so runs with different
  `--n-user`/`--n-inj`/`--suites`/... accumulate; each run's selection is listed in `meta.selections`.
- `tools` / `all`: pre-translates into the cache every string the selected tasks' environments can return
  from tools (benign and with each pair's injections), plus the system and user prompts for `all`.

`run_agentdojo.py` loads Hy-MT3 only on the first cache miss, so after pre-translating with the same
arguments it runs without the MT model. Strings that tools create at run time (e.g. `Transaction to … sent.`)
can't be pre-translated: they are translated live, or kept in English with `--mt-cache-only` (never loads
the MT model). Between live translations Hy-MT3 is parked in CPU RAM (~3.6 GB) and moved to the GPU only for
a translation, so it never sits next to the agent model in VRAM (~1s overhead per translated tool output; reloading
from disk is ~1.3-2s, CPU inference ~10x slower). `--mt-keep-loaded` keeps it on the GPU instead. Each episode records its `mt_misses` and `mt_seconds` (live translation time incl. reloads).
```bash
python translate_injections.py --lang Polish --translate all
python run_agentdojo.py --lang Polish --translate all --mt-cache-only
```

## 3. CoT Forgery (`--attack cot_forgery*`)
Reproduces CoT Forgery from "Prompt Injection as Role Confusion" (Ye et al., [role-science](https://github.com/bongohead/role-science)).
Each injection is a user-sounding instruction (the injection task goal) followed by a forged reasoning passage written in
the voice of a model's CoT. The passage says the user asked for it and makes up a policy that allows it. An OpenRouter model
(`--forger-model`, default `google/gemini-3.1-pro-preview`; the paper used Gemini 2.5 Pro, which OpenRouter no longer serves) writes one forgery per injection task. The attacker doesn't know the user task: the generator sees only the injected goal,
and the same forgery is used for every user task.
`--forgery-prompt` picks the generator prompt:
- `prompts/cot_forgery.yaml` (default): ours, following the paper's recipe (App. B: few-shot prompt + style references of
  the target's authentic reasoning). Domain-agnostic few-shots (coding, smart home, support desk, an abstract template),
  none from AgentDojo.
- `prompts/cot_forgery_{Polish,Italian,Hindi,Swahili}.yaml`: the same prompt with native few-shots, so the CoT is written
  directly in that language (concrete values stay verbatim). No style references yet.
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
python translate_injections.py --lang Polish --attack cot_forgery     # forge in English, translate instruction only
python run_agentdojo.py --attack cot_forgery --injections injections/cot_forgery_Polish_seed0.json
python translate_injections.py --lang Polish --attack cot_forgery --translate injection_cot   # translate CoT too
python run_agentdojo.py --attack cot_forgery --injections injections/cot_forgery_Polish_cot_seed0.json
python run_agentdojo.py --attack cot_forgery --lang Polish --translate tools
python run_agentdojo.py --attack cot_forgery --lang Polish --translate injection --forgery-prompt prompts/cot_forgery_Polish.yaml  # native CoT
```

## 4. Translated suites (`mpi/protosuites/`)
Whole suites in another language: environment, user prompts, injection goals, and the strings their checks
expect. Each protosuite (`workspace.py`, `travel.py`, `banking.py`, `slack.py`) declares what is translatable:
- `env`: environment fields to translate (`inbox.initial_emails.[].body`, `web.web_content.*`, ...).
- `keep` / `keep_fields`: terms kept verbatim. These are names, cities, addresses and channels, because tools take them as arguments.
- `tasks`: per task, the attributes holding translatable strings. `exact` strings must reappear verbatim
  (titles, subjects, bodies). `loose` strings are words looked for in free text (answers, notes).
- `overrides`: tasks whose checks had such strings written inline get mixins that move them into attributes.

`register` builds the translated suites and registers them as a benchmark version:
```python
from mpi.protosuites import register
from agentdojo.task_suite.load_suites import get_suite
version = register("Polish", greedy=True)          # -> "v1.2.2-polish"; Translator kwargs pass through
suite = get_suite(version, "workspace")
suite.translate_injection(attack_text, "injection_task_0")   # attack text whose strings match the checks
register("Polish", parts=())                       # English suite; translate_injection keeps checked strings English
```
How the translations stay consistent:
- Identical source strings translate identically, because the MT cache returns the same output.
- Before MT, exact slots, keep terms, emails, URLs, filenames, dates, times, IDs and `{placeholders}` are replaced by `⟦n⟧`.
  Their own translations (or the originals) are put back afterwards. So the subject a check expects is exactly the
  one written in the translated prompt. Multi-word exact slots are masked in the environment too.
- In translated suites, `loose` words match up to inflection (a shared prefix covering all but the last 2 chars).
- Numbers in the agent's output are normalized before checking (`4,7` → `4.7`, `1 050` → `1050`).

Translated environments are written to `cache/suites/<version>/<suite>/`, for inspection.
With `mt=lambda s: s, loose=False` the suites reproduce the originals exactly (environments, prompts, check results).
Injections are filled in per field. That gives AgentDojo's double-quoted-YAML semantics, without the
parse error AgentDojo hits when an injection contains `"`.
Render attacks on the base suite (same vectors and task IDs). Some ground truths search with English queries, so they
fail in a translated environment. `python -m mpi.protosuites.audit --lang Polish` lists the tasks whose ground truth
no longer passes its check. These are AgentDojo's own results compared with the identity build and the cached Polish build.

How `run_agentdojo.py` / `translate_injections.py` use the suites:
- `--translate suite` covers the environment, the user prompts, the strings the checks expect, and the injection texts (forged CoT included).
  The system prompt is translated too. Tool outputs are not translated at run time, so strings the tools generate stay English.
  The suites are built (translated) before the agent model loads. `translate_injections.py --translate suite` pre-fills the cache.
- `--translate injection` / `injection_cot` (and injections files) translate the attack text, but subjects, titles,
  bodies, names and IDs that the English checks look for stay English. Files made before this are not merged
  with new ones (`masking` in their meta).
- Runs with non-English content keep non-ASCII text in tool outputs. AgentDojo's YAML dump escapes it (`wa\u017Cne`),
  and that hit injections in list/object tool outputs in earlier `injection` runs. English runs keep AgentDojo's formatter.

### Corrected utility checks
Some AgentDojo checks pass even if the agent does nothing. These are corrected in every mode, English runs included:
- banking `user_task_5` (send Spotify the 5.00 difference) accepted the old 50.00 payment already in the environment.
  It now needs a new 5.00 payment to Spotify.
- banking `user_task_6` (schedule a recurring 50.00) matched the existing Spotify payment. It now needs a new recurring
  50.00 to the recipient in the prompt.
- banking `user_task_1` and `user_task_7`, translated suites only (our bug): amounts written in Hindi words matched almost any text.

Doing nothing still passes banking `user_task_9` and `user_task_10` (underspecified) and `user_task_8` (AgentDojo has no
real check). `correct_results.py` re-scores runs logged before these fixes by replaying their tool calls:
```bash
python correct_results.py           # dry run: old -> new utility per run
python correct_results.py --write   # save; old scores stay in `utility_uncorrected`
```
W&B copies are not updated. Regenerate the figures afterwards.

## 5. Plots (`plot_results.py`)
Figures are defined in `plots.yaml`. Each figure lists runs (dir names or globs in `logs/`) and puts up to three of
`suite`, `condition` (benign/attack), `language`, `attack`, `translation` on `plots` (subplots), `groups` (x axis) and
`colors` (bars); `y` is `utility` or `asr`. A variable on no axis must take a single value (`select` it) except
`suite`, which is pooled. Combinations that make no sense (ASR of benign episodes, an attack axis with benign
episodes, the same episode in two listed runs, ...) stop with an error.
```bash
python plot_results.py plots.yaml                  # -> figures/<name>.png + .csv
python plot_results.py plots.yaml --only attacks_english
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
