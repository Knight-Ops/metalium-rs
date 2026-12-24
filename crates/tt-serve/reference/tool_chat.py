# /// script
# requires-python = ">=3.10"
# dependencies = ["transformers==5.24.1", "jinja2"]
# ///
"""Tool calls as HuggingFace writes and reads them, for `tests/text_against_huggingface.rs`: the prompt ids
`transformers`' `apply_chat_template` makes of chats that declare and call tools, and the message its
`parse_response` makes of a reply that calls them, by each checkpoint's own template and tokenizer.

Dev-only (nothing builds or ships it). Reads the pinned files that `cargo xtask fetch-weights --model
<name>` puts in place:

    uv run crates/tt-serve/reference/tool_chat.py > crates/tt-serve/tests/tool_chat_ids.json

Qwen4 has its own encoder and its own script (`qwen4_chat.py`).
"""

import json
import pathlib

from transformers import AutoTokenizer

WEIGHTS = pathlib.Path(__file__).parents[3] / "vendor/weights"


def user(text):
    return {"role": "user", "content": text}


READ = {"type": "function", "function": {
    "name": "read_file",
    "description": "Read a file.\n\nGives its lines; \"é\" <b> & </tools> are text.",
    "parameters": {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Where it is."},
            "lines": {"type": "array", "items": {"type": "integer"}, "default": [1, 200]},
            "scale": {"type": "number", "minimum": 0.5, "maximum": 2.0},
        },
        "required": ["path"],
    },
}}
BASH = {"type": "function", "function": {
    "name": "bash", "description": "Run it.", "parameters": {
        "type": "object", "properties": {"command": {"type": "string"}}, "additionalProperties": False}}}
NONE = {"type": "function", "function": {"name": "now"}}


def called(i, name, arguments):
    return {"id": i, "type": "function", "function": {"name": name, "arguments": arguments}}


PAIR = [called("a", "read_file", {"path": "x.rs", "lines": [1, 2], "scale": 2}),
        called("b", "bash", {"command": "ls -la \"$HOME\" | wc\n", "Zed": {"k": "ž", "a": [None]}})]
CASES = [
    ("a tool", [user("Read x.rs")], [READ]),
    ("tools and a system message", [{"role": "system", "content": "Be brief."}, user("Hi")], [READ, BASH, NONE]),
    ("a call and its result", [
        user("Read x.rs"),
        {"role": "assistant", "reasoning_content": "I read it.", "content": "I'll look.", "tool_calls": PAIR[:1]},
        {"role": "tool", "tool_call_id": "a", "content": "fn main() {}\n"},
    ], [READ]),
    ("two calls", [
        user("Do both"),
        {"role": "assistant", "content": "", "tool_calls": PAIR},
        {"role": "tool", "tool_call_id": "a", "content": "text"},
        {"role": "tool", "tool_call_id": "b", "content": "3"},
        {"role": "assistant", "content": "Done."},
        user("Thanks"),
    ], [READ, BASH]),
    ("a call of no arguments", [
        user("When?"),
        {"role": "assistant", "content": "", "tool_calls": [called("c", "now", {})]},
        {"role": "tool", "tool_call_id": "c", "content": "Noon."},
    ], [NONE]),
]
# What each model writes after a prompt: its reasoning, its text and two calls.
QWEN = """I read it.
</think>

I'll look.

<tool_call>
<function=read_file>
<parameter=path>
x.rs
</parameter>
<parameter=lines>
[1, 2]
</parameter>
</function>
</tool_call>
<tool_call>
<function=bash>
<parameter=command>
ls "$HOME"
 | wc
</parameter>
</function>
</tool_call>"""
INKLING = (
    "<|content_thinking|>I read it.<|end_message|><|message_model|><|content_text|>I'll look.<|end_message|>"
    '<|message_model|>read_file<|content_invoke_tool_json|>{"name":"read_file","args":{"lines":[1,2],"path":"x.rs"}}'
    '<|end_message|><|message_model|>bash<|content_invoke_tool_json|>{"name":"bash","args":{"command":"ls \\"$HOME\\"\\n | wc"}}'
    "<|end_message|>"
)
ATEM = '<atem:function_calls>\n<atem:invoke name="%s">\n%s</atem:invoke>\n</atem:function_calls>'
GLIMMER = (
    " to=self<|message|>I read it.<|eom|><|start|>assistant to=commentary<|message|>I'll look.<|eom|>"
    "<|start|>assistant to=read_file<|message|>"
    + ATEM % ("read_file", '<atem:parameter name="path">x.rs</atem:parameter>\n<atem:parameter name="lines">[1, 2]</atem:parameter>\n')
    + "<|eom|><|start|>assistant to=bash<|message|>"
    + ATEM % ("bash", '<atem:parameter name="command">ls "$HOME"\n | wc</atem:parameter>\n')
)
MODELS = [
    ("qwen3.5-4b", {}, QWEN),
    ("inkling-2-mini", {}, INKLING),
    ("muse-glimmer-1.5", {"current_date": "2026-12-19"}, GLIMMER),
]


def main():
    out = []
    for model, options, reply in MODELS:
        tokenizer = AutoTokenizer.from_pretrained(WEIGHTS / model)
        for name, messages, tools in CASES:
            ids = tokenizer.apply_chat_template(
                messages, tools=tools, add_generation_prompt=True, tokenize=True, return_dict=False, **options)
            out.append({"model": model, "name": name, "messages": messages, "tools": tools, "vars": options, "ids": ids})
        ids = tokenizer.encode(reply, add_special_tokens=False)
        try:
            parsed = tokenizer.parse_response(ids, prefix=out[-1]["ids"])
        except Exception as e:  # a checkpoint may declare no `response_template`
            parsed = {"not read": f"{type(e).__name__}: {e}"[:300]}
        out.append({"model": model, "name": "a reply", "tools": [READ, BASH], "ids": ids, "message": parsed})
    print("[\n" + ",\n".join(json.dumps(c, ensure_ascii=True) for c in out) + "\n]")


main()
