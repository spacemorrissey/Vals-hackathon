"""Compare what the model sees through Tinker's OpenAI-compatible endpoint (the official harness's
path) with what our local renderer builds, for the same conversation.

    python scripts/probe_oai.py <tinker://.../sampler_weights/...> [--multi]

Prints prompt token counts from both paths (a mismatch means the leaderboard prompt differs) and
one sampled reply from the endpoint.
"""

import argparse
import json
import os
import sys
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tinker_cookbook import renderers  # noqa: E402
from tinker_cookbook.renderers import ToolCall  # noqa: E402
from tinker_cookbook.tokenizer_utils import get_tokenizer  # noqa: E402

from cp_env import INSTRUCTIONS_PROMPT, SERVED_TOOL_SPECS, initial_messages  # noqa: E402

URL = "https://tinker.thinkingmachines.dev/services/tinker-prod/oai/api/v1/chat/completions"
CODE = '#include <bits/stdc++.h>\nint main(){int a,b;std::cin>>a>>b;std::cout<<a+b<<"\\n";}\n'
TOOL_OUT = '{"exit_code": 0, "stdout": "3\\n", "stderr": ""}'


def call(ckpt, messages, max_tokens, temperature):
    body = {"model": ckpt, "messages": messages, "max_tokens": max_tokens,
            "tools": [{"type": "function", "function": {**s["function"], "strict": False}} for s in SERVED_TOOL_SPECS],
            "reasoning_effort": False, "separate_reasoning": True}
    if temperature is not None:
        body["temperature"] = temperature
    r = httpx.post(URL, json=body, timeout=600,
                   headers={"Authorization": f"Bearer {os.environ['TINKER_API_KEY']}"})
    r.raise_for_status()
    return r.json()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--multi", action="store_true", help="add one assistant tool call + tool result")
    ap.add_argument("--sample", type=int, default=0, help="also sample a reply with this many max tokens")
    ap.add_argument("--temperature", type=float, default=0.6)
    args = ap.parse_args()

    task = json.loads(open(ROOT / "data" / "val40.jsonl", encoding="utf-8").readline())
    model = "Qwen/Qwen3.5-9B"
    tok = get_tokenizer(model)
    renderer = renderers.get_renderer("qwen3_5_disable_thinking", tok, model_name=model)

    user = INSTRUCTIONS_PROMPT.format(question=task["statement"])
    oai = [{"role": "user", "content": user}]
    local = initial_messages(task, renderer)
    if args.multi:
        args_json = json.dumps({"cpp_code": CODE, "stdin": "1 2\n"})
        oai += [{"role": "assistant", "content": "Let me test.",
                 "tool_calls": [{"id": "call_0", "type": "function",
                                 "function": {"name": "cpp_executor", "arguments": args_json}}]},
                {"role": "tool", "tool_call_id": "call_0", "content": TOOL_OUT}]
        local += [{"role": "assistant", "content": "Let me test.",
                   "tool_calls": [ToolCall(function=ToolCall.FunctionBody(name="cpp_executor", arguments=args_json),
                                           id="call_0")]},
                  {"role": "tool", "content": TOOL_OUT, "tool_call_id": "call_0", "name": "cpp_executor"}]

    prompt = renderer.build_generation_prompt(local)
    n_local = prompt.length
    text_local = tok.decode(prompt.to_ints())
    out = call(args.ckpt, oai, max(1, args.sample), args.temperature)
    n_oai = out["usage"]["prompt_tokens"]
    print(f"prompt tokens: local renderer {n_local} | Tinker endpoint {n_oai} | diff {n_oai - n_local}")
    print("--- local prompt tail ---")
    print(text_local[-700:])
    if args.sample:
        msg = out["choices"][0]
        print("--- endpoint reply --- finish:", msg.get("finish_reason"))
        print(json.dumps(msg["message"], indent=1)[:3000])


if __name__ == "__main__":
    main()
