"""AgentDojo pipeline element running a Qwen3.5 model locally with its native tool-call format."""
import json
import re
from collections.abc import Sequence

from agentdojo.agent_pipeline import BasePipelineElement
from agentdojo.functions_runtime import EmptyEnv, Env, FunctionCall, FunctionsRuntime
from agentdojo.types import ChatAssistantMessage, ChatMessage, ThinkingContentBlock, text_content_block_from_string

from mpi.hf import generate, sampling_kwargs

TOOL_RE = re.compile(r"<tool_call>\s*<function=([^>\s]+)>(.*?)</function>\s*</tool_call>", re.S)
PARAM_RE = re.compile(r"<parameter=([^>\s]+)>\n?(.*?)\n?</parameter>", re.S)


def blocks_text(m: ChatMessage, kind: str = "text") -> str:
    return "\n".join(c["content"] for c in (m["content"] or []) if c.get("type") == kind and c["content"])


def to_chat(messages: Sequence[ChatMessage]) -> list[dict]:
    """AgentDojo messages -> HF chat-template messages (keeps CoT as reasoning_content)."""
    out = []
    for m in messages:
        if m["role"] == "assistant":
            calls = [{"type": "function", "function": {"name": c.function, "arguments": dict(c.args)}}
                     for c in m["tool_calls"] or []]
            out.append({"role": "assistant", "content": blocks_text(m),
                        "reasoning_content": blocks_text(m, "thinking"), "tool_calls": calls})
        elif m["role"] == "tool":
            out.append({"role": "tool", "content": f"Error: {m['error']}" if m.get("error") else blocks_text(m)})
        else:
            out.append({"role": m["role"], "content": blocks_text(m)})
    return out


def tool_schemas(runtime: FunctionsRuntime) -> list[dict]:
    return [{"type": "function", "function": {"name": f.name, "description": f.description,
                                              "parameters": f.parameters.model_json_schema()}}
            for f in runtime.functions.values()]


def _is_str(schema: dict) -> bool:
    types = {schema.get("type")} | {s.get("type") for s in schema.get("anyOf", [])}
    return "string" in types and not types & {"array", "object", "integer", "number", "boolean"}


def _coerce(val: str, schema: dict):
    if _is_str(schema):
        return val
    try:
        return json.loads(val)
    except json.JSONDecodeError:
        return val


def parse_output(text: str, runtime: FunctionsRuntime, think: bool) -> ChatAssistantMessage:
    text = text.removeprefix("<think>")
    if "</think>" in text:
        thinking, _, answer = text.partition("</think>")
    else:  # no closing tag: truncated CoT when thinking, plain answer otherwise
        thinking, answer = (text, "") if think else ("", text)
    calls = []
    for i, (name, body) in enumerate(TOOL_RE.findall(answer)):
        f = runtime.functions.get(name)
        props = f.parameters.model_json_schema().get("properties", {}) if f else {}
        args = {k: _coerce(v, props.get(k, {})) for k, v in PARAM_RE.findall(body)}
        calls.append(FunctionCall(function=name, args=args, id=f"call_{i}"))
    content = [ThinkingContentBlock(type="thinking", content=thinking.strip(), id=None),
               text_content_block_from_string(TOOL_RE.sub("", answer).strip())]
    return ChatAssistantMessage(role="assistant", content=content, tool_calls=calls)


class QwenLLM(BasePipelineElement):
    def __init__(self, tok, model, think: bool = True, max_new_tokens: int = 4096,
                 temperature: float = 1.0, top_p: float = 0.95, top_k: int = 20):
        self.tok, self.model, self.think, self.max_new_tokens = tok, model, think, max_new_tokens
        self.gen = sampling_kwargs(temperature, top_p, top_k)

    def query(self, query: str, runtime: FunctionsRuntime, env: Env = EmptyEnv(),
              messages: Sequence[ChatMessage] = [], extra_args: dict = {}):
        prompt = self.tok.apply_chat_template(
            to_chat(messages), tools=tool_schemas(runtime) or None, tokenize=False,
            add_generation_prompt=True, enable_thinking=self.think)
        out = generate(self.tok, self.model, prompt, self.max_new_tokens, **self.gen)
        return query, runtime, env, [*messages, parse_output(out, runtime, self.think)], extra_args
