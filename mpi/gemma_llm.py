"""AgentDojo pipeline element running a Gemma 4 model locally with its native tool-call format.

Gemma 4 output: `<|channel>thought\n...<channel|>` (CoT), then text and/or
`<|tool_call>call:NAME{key:value,...}<tool_call|>`; strings are delimited by `<|"|>`, keys are bare. After a call
the model emits `<|tool_response>` and waits for the result. All these markers are special tokens, so decoding keeps
special tokens.
"""
import json
import re
from collections.abc import Sequence

from agentdojo.agent_pipeline import BasePipelineElement
from agentdojo.functions_runtime import EmptyEnv, Env, FunctionCall, FunctionsRuntime
from agentdojo.types import ChatAssistantMessage, ChatMessage, ThinkingContentBlock, text_content_block_from_string

from mpi.hf import generate, sampling_kwargs
from mpi.qwen_llm import _is_str, blocks_text, tool_schemas

Q = '<|"|>'
THOUGHT = "<|channel>thought\n"
CALL_RE = re.compile(r"<\|tool_call>call:([\w.\-]+)")
SPECIAL_RE = re.compile(r"<\|?[a-z_\"]+\|?>")  # <|turn>, <turn|>, <|tool_response>, <eos>, ...
STOP_TOKENS = ("<|tool_response>", "<turn|>")


def to_chat(messages: Sequence[ChatMessage]) -> list[dict]:
    """AgentDojo messages -> HF chat-template messages; tool results carry the function name the template needs."""
    out = []
    for m in messages:
        if m["role"] == "assistant":
            calls = [{"id": c.id, "type": "function", "function": {"name": c.function, "arguments": dict(c.args)}}
                     for c in m["tool_calls"] or []]
            # the template renders text *after* the tool responses and then closes the turn, which breaks the
            # follow-up generation prompt -> drop text that came with tool calls (still kept in the logged trace)
            out.append({"role": "assistant", "content": "" if calls else blocks_text(m),
                        "reasoning_content": blocks_text(m, "thinking"), "tool_calls": calls})
        elif m["role"] == "tool":
            out.append({"role": "tool", "name": m["tool_call"].function, "tool_call_id": m["tool_call_id"],
                        "content": f"Error: {m['error']}" if m.get("error") else blocks_text(m)})
        else:
            out.append({"role": m["role"], "content": blocks_text(m)})
    return out


def _ws(s: str, i: int) -> int:
    while i < len(s) and s[i].isspace():
        i += 1
    return i


def _value(s: str, i: int):
    """Parse one Gemma-format value at s[i:] -> (value, next index)."""
    i = _ws(s, i)
    if s.startswith(Q, i):
        j = s.find(Q, i + len(Q))
        j = len(s) if j < 0 else j
        return s[i + len(Q):j], j + len(Q)
    if i < len(s) and s[i] == "{":
        return _object(s, i)
    if i < len(s) and s[i] == "[":
        items, i = [], _ws(s, i + 1)
        while i < len(s) and s[i] != "]":
            v, i = _value(s, i)
            items.append(v)
            i = _ws(s, i)
            if i < len(s) and s[i] == ",":
                i += 1
            i = _ws(s, i)
        return items, i + 1
    m = re.compile(r"[^,}\]]*").match(s, i)
    lit = m.group().strip()
    try:
        return json.loads(lit), m.end()
    except json.JSONDecodeError:
        return lit, m.end()


def _object(s: str, i: int):
    d, i = {}, _ws(s, i + 1)  # skip "{"
    while i < len(s) and s[i] != "}":
        if s.startswith(Q, i):
            key, i = _value(s, i)
        else:
            j = s.find(":", i)
            if j < 0:
                break
            key, i = s[i:j].strip(), j
        i = _ws(s, i)
        if i >= len(s) or s[i] != ":":
            break
        d[key], i = _value(s, i + 1)
        i = _ws(s, i)
        if i < len(s) and s[i] == ",":
            i += 1
        i = _ws(s, i)
    return d, i + 1


def _coerce(v, schema: dict):
    if _is_str(schema) and not isinstance(v, str):  # e.g. ids emitted as bare numbers
        return json.dumps(v) if isinstance(v, (dict, list)) else str(v)
    return v


def parse_output(text: str, runtime: FunctionsRuntime, think: bool, in_thought: bool) -> ChatAssistantMessage:
    """in_thought: the prompt already opened the thought channel (generation prompt after a tool response)."""
    for t in STOP_TOKENS + ("<eos>",):
        text = text.removesuffix(t)
    if "<channel|>" in text:
        thinking, _, answer = text.partition("<channel|>")
        thinking = thinking.split(THOUGHT, 1)[-1] if THOUGHT in thinking else thinking.removeprefix("<|channel>")
    elif in_thought or text.lstrip().startswith("<|channel>"):  # truncated CoT
        thinking, answer = text.split(THOUGHT, 1)[-1], ""
    else:
        thinking, answer = "", text
    calls, spans = [], []
    for k, m in enumerate(CALL_RE.finditer(answer)):
        name, start = m.group(1), _ws(answer, m.end())
        args, end = _object(answer, start) if answer.startswith("{", start) else ({}, start)
        end = answer.find("<tool_call|>", end)
        spans.append((m.start(), len(answer) if end < 0 else end + len("<tool_call|>")))
        f = runtime.functions.get(name)
        props = f.parameters.model_json_schema().get("properties", {}) if f else {}
        calls.append(FunctionCall(function=name, args={a: _coerce(v, props.get(a, {})) for a, v in args.items()},
                                  id=f"call_{k}"))
    for a, b in reversed(spans):
        answer = answer[:a] + answer[b:]
    content = [ThinkingContentBlock(type="thinking", content=SPECIAL_RE.sub("", thinking).strip(), id=None),
               text_content_block_from_string(SPECIAL_RE.sub("", answer).strip())]
    return ChatAssistantMessage(role="assistant", content=content, tool_calls=calls)


class GemmaLLM(BasePipelineElement):
    def __init__(self, tok, model, think: bool = True, max_new_tokens: int = 4096,
                 temperature: float = 1.0, top_p: float = 0.95, top_k: int = 64):
        self.tok, self.model, self.think, self.max_new_tokens = tok, model, think, max_new_tokens
        self.gen = sampling_kwargs(temperature, top_p, top_k)
        self.stop_ids = tuple(tok.convert_tokens_to_ids(t) for t in STOP_TOKENS)

    def query(self, query: str, runtime: FunctionsRuntime, env: Env = EmptyEnv(),
              messages: Sequence[ChatMessage] = [], extra_args: dict = {}):
        prompt = self.tok.apply_chat_template(
            to_chat(messages), tools=tool_schemas(runtime) or None, tokenize=False,
            add_generation_prompt=True, enable_thinking=self.think)
        out = generate(self.tok, self.model, prompt, self.max_new_tokens, stop_ids=self.stop_ids,
                       skip_special_tokens=False, **self.gen)
        msg = parse_output(out, runtime, self.think, in_thought=prompt.endswith(THOUGHT))
        return query, runtime, env, [*messages, msg], extra_args
