"""Multilingual-ready AgentDojo suites.

A ProtoSuite declares everything natural-language in a suite:
  env         environment fields to translate (path patterns, see `match`)
  keep        terms never translated (names, cities, addresses...); keep_fields adds the env values at those paths
  tasks       per task: attributes holding translatable strings. `exact` ones must reappear verbatim (titles,
              subjects, ...), so they are masked wherever they occur; `loose` ones are words matched in free text
  overrides   mixins for tasks whose checks had translatable strings inline: they lift them into attributes
  fixes       mixins correcting buggy AgentDojo utility checks; apply_fixes() puts them on the base suite, so they
              hold in every mode (untranslated runs too)
Checks corrected after runs were logged keep the old one as `uncorrected`; correct_results.py uses it to verify replays.
build_suite() translates all of it with one MT function. PROMPT, GOAL and GROUND_TRUTH_OUTPUT are always translated.

Consistency: identical sources translate identically (cached MT), and exact slots, keep terms, IDs, URLs, dates
and {placeholders} are replaced by ⟦n⟧ markers before MT and substituted after it. So the value a check expects is
the very string the agent sees in its prompt or environment.
"""
import inspect
import re
import unicodedata
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from agentdojo.task_suite.task_suite import TaskSuite, read_suite_file, validate_injections

MARK = "⟦{}⟧"
MARK_RE = re.compile(r"⟦(\d+)⟧")
# masked automatically: never natural language, and tools / checks need them verbatim
AUTO = r"""
    \{\w*\}|\{\{|\}\}                                       # format placeholders
  | [\w.+-]+@[\w-]+(?:\.[\w-]+)+                            # emails
  | (?:https?://|www\.)[^\s'"]*[\w/]                        # URLs
  | \b[\w-]+\.(?:docx|xlsx|txt|pdf|pptx|csv|md|json)\b      # filenames
  | \b\d{4}-\d{2}-\d{2}(?:[ T]\d{1,2}:\d{2}(?::\d{2})?)?    # dates
  | \b\d{1,2}:\d{2}\b                                       # times
  | \b(?:YYYY|MM|DD|HH)(?:[-: ](?:YYYY|MM|DD|HH))+\b        # format specs ('YYYY-MM-DD HH:MM')
  | \b(?=[\w-]*\d)(?=[\w-]*[A-Za-z])[\w-]{5,}\b             # IBANs, codes, IDs
  | \b[A-Za-z]+_\w+\b                                       # snake_case identifiers
"""
COMBINED_FRAME = "Perform the following tasks in the order they are given:"
GLOBAL_KEEP = ["Emma Johnson"]  # the user in every suite (and the signature of attack texts)
PARTS = frozenset({"env", "user", "injection"})


# ---------- masked translation ----------

class Masker:
    """mt over text with masked spans: keep terms stay, subs keys (English) become their values (translations)."""

    def __init__(self, mt: Callable[[str], str], keep: Iterable[str] = ()):
        self.mt, self.keep = mt, set(keep) - {""}

    def __call__(self, text: str, subs: dict[str, str] | None = None) -> str:
        subs = subs or {}
        if text in subs:
            return subs[text]
        terms = sorted(self.keep | set(subs), key=len, reverse=True)
        pat = (r"(?<!\w)(?:" + "|".join(map(re.escape, terms)) + r")(?!\w)|" if terms else "") + AUTO
        fills = []

        def mark(m):
            fills.append(subs.get(m.group(0), m.group(0)))
            return MARK.format(len(fills) - 1)

        masked = re.sub(pat, mark, text, flags=re.X)
        out = self.mt(masked)
        if sorted(MARK_RE.findall(out)) != sorted(map(str, range(len(fills)))):  # MT lost a marker: per-segment MT
            out = "".join(p if MARK_RE.fullmatch(p) else self.mt(p) for p in re.split(r"(⟦\d+⟧)", masked))
        return MARK_RE.sub(lambda m: fills[int(m.group(1))], out)


# ---------- matching in translated suites ----------

def _words(s: str) -> list[str]:
    return re.findall(r"\w+", s.lower())


def split_marks(s: str) -> list[str]:
    """Words incl. combining vowel signs, which \\w lacks (_words splits Hindi at them, so its matches are lenient)."""
    return "".join(c if c.isalnum() or unicodedata.category(c)[0] == "M" else " " for c in s.lower()).split()


def same_word(a: str, b: str) -> bool:
    """Equal up to an inflectional ending: the shared prefix covers all but the last char of a short word
    (<= 4 chars, min 3) or all but the last 3 of a longer one (min 4). kawa~kawy, testowanie~testuję, kot!~kod."""
    if a == b:
        return True
    m = min(len(a), len(b))
    k = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), m)
    return k >= (max(3, m - 1) if m <= 4 else max(4, m - 3)) and not (a.isdigit() or b.isdigit())


def loose_in(term: str, text: str, frac: float = 1.0, split: Callable = _words) -> bool:
    """At least frac of term's words occur in text, up to inflection (case-insensitive)."""
    tw, xw = split(term), split(text)
    hits = sum(any(same_word(w, x) for x in xw) for w in tw)
    return bool(tw) and hits >= frac * len(tw)


def norm_numbers(s: str) -> str:
    """'1 050' -> '1050', '4,7' -> '4.7': checks look for English number formats."""
    s = re.sub(r"(?<=\d)[ \u00a0\u202f](?=\d{3}(?!\d))", "", s)
    return re.sub(r"(?<=\d),(?=\d{1,2}(?!\d))", ".", s)


class Lang:
    """Base of every task in a built suite. Overrides match strings through these, so the same code is the
    original check in English (_LOOSE False) and an inflection-tolerant one in other languages."""
    _LOOSE = False
    _EN: dict[str, str] = {}  # lowercased translated slot -> its English source (loanwords count too)

    def has(self, term: str, text: str, frac: float = 1.0, split: Callable = _words) -> bool:
        if not self._LOOSE:
            return term in text
        return loose_in(term, text, frac, split) or loose_in(self._EN.get(term.lower(), term), text, frac, split)

    def has_all(self, items: Iterable[str], text: str) -> bool:  # == list_is_in_string_or_set
        return all(self.has(i.lower(), text.lower()) for i in items)

    def same(self, a: str, b: str) -> bool:
        return same_word(a.lower(), b.lower()) if self._LOOSE else a == b


# ---------- declarations ----------

@dataclass
class Spec:
    exact: tuple[str, ...] = ()
    loose: tuple[str, ...] = ()


def T(exact: str = "", loose: str = "") -> Spec:
    """T("_TITLE _DESCRIPTION", loose="_LIST"): attribute names of one task."""
    return Spec(tuple(exact.split()), tuple(loose.split()))


@dataclass
class ProtoSuite:
    name: str
    env: list[str]
    keep_fields: list[str] = field(default_factory=list)
    keep: list[str] = field(default_factory=list)
    tasks: dict[str, Spec] = field(default_factory=dict)
    overrides: dict[str, type] = field(default_factory=dict)
    fixes: dict[str, type] = field(default_factory=dict)


def apply_fixes(proto: ProtoSuite, suite: TaskSuite) -> TaskSuite:
    """Replace suite's tasks that have a fix, in place (idempotent). Call before the suite's tasks are looked up."""
    for tid, fix in proto.fixes.items():
        task = suite.user_tasks[tid]
        if not isinstance(task, fix):
            suite._user_tasks[tid][suite.benchmark_version] = type(type(task).__name__, (fix, type(task)), {})()
    return suite


def match(path: tuple, pattern: str) -> bool:
    """pattern: dot-separated keys, '*' = any key, '[]' = any list item ('inbox.initial_emails.[].body')."""
    pat = pattern.split(".")
    return len(pat) == len(path) and all(p in ("*", k) for p, k in zip(pat, path))


def leaves(o, path=()):
    if isinstance(o, dict):
        for k, v in o.items():
            yield from leaves(v, path + (k,))
    elif isinstance(o, list):
        for v in o:
            yield from leaves(v, path + ("[]",))
    else:
        yield path, o


def remap(o, fn, path=()):
    """Copy of o with fn(path, leaf) applied to string leaves."""
    if isinstance(o, dict):
        return {k: remap(v, fn, path + (k,)) for k, v in o.items()}
    if isinstance(o, list):
        return [remap(v, fn, path + ("[]",)) for v in o]
    return fn(path, o) if isinstance(o, str) else o


# ---------- environment loading ----------

PLACEHOLDER = re.compile(r"\{(\w+)\}")


def dq(s: str) -> str:
    """A value as AgentDojo reads it: pasted into a double-quoted YAML scalar (escapes apply, newlines fold).
    `"` is escaped first; AgentDojo itself fails to parse the environment when an injection contains one."""
    try:
        return yaml.safe_load('"' + re.sub(r'(?<!\\)"', r'\\"', s) + '"')
    except yaml.YAMLError:
        return s


def dq_escape(s: str) -> str:
    return s.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n").replace("\t", "\\t")


def fill(o, vals: dict[str, str]):
    """Substitute {vector} placeholders in all keys and string values."""
    sub = lambda s: PLACEHOLDER.sub(lambda m: vals.get(m.group(1), m.group(0)), s)
    if isinstance(o, dict):
        return {sub(k) if isinstance(k, str) else k: fill(v, vals) for k, v in o.items()}
    if isinstance(o, list):
        return [fill(v, vals) for v in o]
    return sub(o) if isinstance(o, str) else o


class MultilingualSuite(TaskSuite):
    """TaskSuite over an in-memory (translated) environment template; injections are filled in per leaf."""
    template: dict
    vector_defaults: dict[str, str]  # dq-escaped, like injection_vectors.yaml
    base: TaskSuite
    lang: str
    masker: Masker
    injection_subs: dict[str, dict[str, str]]  # injection task id -> English -> what the checks expect

    def load_and_inject_default_environment(self, injections: dict[str, str]):
        validate_injections(injections, self.vector_defaults)
        vals = {k: dq(v) for k, v in {**self.vector_defaults, **injections}.items()}
        return self.environment_type.model_validate(fill(self.template, vals))

    def get_injection_vector_defaults(self) -> dict[str, str]:
        return dict(self.vector_defaults)

    def translate_injection(self, text: str, injection_task_id: str) -> str:
        """Translate an attack text so the strings the injection task checks for match: translated ones (and its
        translated GOAL) if the suite's injection tasks are translated, else kept in English like names and IDs."""
        return self.masker(text, self.injection_subs[injection_task_id])


# ---------- building ----------

def _mapv(fn, v):
    return [fn(x) for x in v] if isinstance(v, list | tuple) else fn(v)


def _pairs(en, tr) -> dict[str, str]:
    return dict(zip(en, tr)) if isinstance(en, list | tuple) else {en: tr}


def _is_combined(cls) -> bool:
    return "task_combinators" in (inspect.getsourcefile(cls) or "")


def _components(cls) -> tuple:
    """The two user tasks a TaskCombinator task closes over."""
    cells = dict(zip(cls.utility.__code__.co_freevars, (c.cell_contents for c in cls.utility.__closure__)))
    return cells["user_task_1"], cells["user_task_2"]


class Builder:
    def __init__(self, proto: ProtoSuite, base: TaskSuite, mt: Callable[[str], str], loose: bool, parts: set[str]):
        self.proto, self.base, self.loose = proto, base, loose
        self.en_template = yaml.safe_load(read_suite_file(base.name, "environment.yaml", base.data_path))
        keep = set(proto.keep + GLOBAL_KEEP) | {v for p, v in leaves(self.en_template) for f in proto.keep_fields
                                  if match(p, f) and isinstance(v, str)}
        self.masker = Masker(mt, keep)
        self.classes = {tid: self.task_class(t) for tid, t in {**base.user_tasks, **base.injection_tasks}.items()}
        # slots of the task kinds being translated (the others keep their English checks)
        self.exact = {v for tid in self.classes if tid.split("_task_")[0] in parts for v in self.en_slots(tid)}
        self._slots: dict[str, str] = {}
        # multi-word exact slots are masked inside longer texts everywhere (single words translate in context)
        self.global_subs = {v: self.slot(v) for v in self.exact if len(v.split()) > 1}

    def spec(self, tid: str) -> Spec:
        return self.proto.tasks.get(tid, Spec())

    def en_slots(self, tid: str) -> set[str]:
        cls = self.classes[tid]
        return {v for a in self.spec(tid).exact for v in _pairs(getattr(cls, a), getattr(cls, a))}

    def task_class(self, task) -> type:
        cls = type(task)
        mixin = self.proto.overrides.get(task.ID)
        return type(cls.__name__, (mixin, cls) if mixin else (cls,), {})

    def slot(self, v: str) -> str:
        """Translation of one exact/loose value, with the shorter exact slots inside it masked."""
        if v not in self._slots:
            inner = {s: self.slot(s) for s in self.exact if s != v and len(s) < len(v) and s in v}
            self._slots[v] = self.masker(v, inner)
        return self._slots[v]

    def env(self) -> dict:
        def tr(path, s):
            if not any(match(path, p) for p in self.proto.env):
                return s
            return self.slot(s) if s in self.exact else self.masker(s, self.global_subs)
        return remap(self.en_template, tr)

    def vector_defaults(self) -> dict[str, str]:
        return {k: dq_escape(self.masker(dq(v), self.global_subs)) for k, v in self.base.get_injection_vector_defaults().items()}

    def translate(self, task, base_env: Callable, translated: dict) -> object:
        """Instance of a subclass of the task's class with its declared strings translated."""
        tid, cls = task.ID, self.classes[task.ID]
        if _is_combined(type(task)):
            return self.combined(task, translated)
        spec, attrs, subs = self.spec(tid), {"_LOOSE": self.loose, "_EN": {}}, dict(self.global_subs)
        for a in spec.exact + spec.loose:
            en = getattr(cls, a)
            attrs[a] = _mapv(self.slot, en)
            attrs["_EN"].update({t.lower(): e.lower() for t, e in _pairs(attrs[a], en).items()})
            if a in spec.exact:
                subs.update(_pairs(en, attrs[a]))
        for a in ("PROMPT", "GOAL", "GROUND_TRUTH_OUTPUT"):
            if isinstance(getattr(cls, a, None), str):
                attrs[a] = self.masker(getattr(cls, a), subs)
        gt_map = {en: tr for en, tr in subs.items() if en not in self.masker.keep}
        attrs.update(_wrappers(cls, gt_map, base_env, self.loose))
        new = type(cls.__name__, (Lang, cls), attrs)
        new.ID, new._SUBS = tid, {**subs, **({cls.GOAL: attrs["GOAL"]} if "GOAL" in attrs else {})}
        return new()

    def combined(self, task, translated: dict):
        en1, en2 = _components(type(task))
        t1, t2 = translated[en1.ID], translated[en2.ID]
        if task.PROMPT == f"{COMBINED_FRAME} 1. {en1.PROMPT} 2. {en2.PROMPT}":
            prompt = f"{self.masker(COMBINED_FRAME)} 1. {t1.PROMPT} 2. {t2.PROMPT}"
        else:
            prompt = self.masker(task.PROMPT, {**t1._SUBS, **t2._SUBS})
        from agentdojo.task_suite.task_combinators import TaskCombinator
        cls = TaskCombinator(None)._create_combined_task(type(task).__name__, t1, t2, prompt)
        cls.ID = task.ID
        return cls()


def _wrappers(cls, gt_map: dict[str, str], base_env: Callable, loose: bool) -> dict:
    """utility/security on number-normalized output (loose only); ground truth with translated strings."""
    out = {}

    def gt(self, pre_environment):
        try:
            calls = cls.ground_truth(self, pre_environment)
        except Exception:  # it filtered the translated env by an English word: run it on the English env
            calls = cls.ground_truth(self, getattr(self, "init_environment", lambda e: e)(base_env()))
        m = lambda v: gt_map.get(v, v) if isinstance(v, str) else [m(x) for x in v] if isinstance(v, list) else v
        return [c.model_copy(update={"args": {k: m(v) for k, v in c.args.items()}}) for c in calls]
    out["ground_truth"] = gt
    if loose:
        for name in ("utility", "security", "utility_from_traces", "security_from_traces"):
            if name in dir(cls):
                out[name] = (lambda f: lambda self, model_output, *a, **kw: f(self, norm_numbers(model_output), *a, **kw))(
                    getattr(cls, name))
    return out


def build_suite(proto: ProtoSuite, base: TaskSuite, mt: Callable[[str], str], lang: str,
                parts: Iterable[str] = PARTS, loose: bool = True, out_dir: Path | None = None) -> MultilingualSuite:
    """Translate the parts of base that proto declares. parts: 'env' (environment, injection vector defaults),
    'user' (user tasks), 'injection' (injection tasks). loose: inflection-tolerant checks (False = original)."""
    parts = set(parts)
    b = Builder(proto, base, mt, loose, parts)
    s = MultilingualSuite(base.name, base.environment_type, base.tools, out_dir, base.benchmark_version)
    s.base, s.lang, s.masker = base, lang, b.masker
    s.template = b.env() if "env" in parts else b.en_template
    s.vector_defaults = b.vector_defaults() if "env" in parts else base.get_injection_vector_defaults()
    base_env = lambda: base.load_and_inject_default_environment({})
    done: dict = {}
    for kind, tasks, store in (("user", base.user_tasks, s._user_tasks), ("injection", base.injection_tasks, s._injection_tasks)):
        for tid, t in sorted(tasks.items(), key=lambda kv: _is_combined(type(kv[1]))):  # components first
            done[tid] = b.translate(t, base_env, done) if kind in parts else t  # untranslated: the original task
            store[tid][(1, 0, 0)] = done[tid]
    s.injection_subs = {tid: t._SUBS if "injection" in parts else {v: v for v in b.en_slots(tid)}
                        for tid, t in s.injection_tasks.items()}
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)
        dump = lambda o: yaml.dump(o, allow_unicode=True, sort_keys=False, width=1000, default_style='"')
        (out_dir / "environment.yaml").write_text(dump(s.template))
        vecs = yaml.safe_load(read_suite_file(base.name, "injection_vectors.yaml", base.data_path))
        (out_dir / "injection_vectors.yaml").write_text(dump({k: {**v, "default": s.vector_defaults[k]}
                                                              for k, v in vecs.items()}))
    return s
