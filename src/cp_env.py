"""Local replica of the official Vals post-training harness.

Mirrors github.com/vals-ai/hackathon-post-training-agent (published Nov 14, 2026):
  - no system prompt; one user message = INSTRUCTIONS_PROMPT with the statement
  - tool `cpp_executor(cpp_code, stdin)`: compile (g++ -std=c++20 -O2) + run once, 10 s limit,
    returns JSON {"exit_code", "stdout", "stderr"} (each clipped to 4000 chars)
  - tool `submission(cpp_code)`: compile, save, run the samples; returns JSON
    {"saved": true, "samples": {name: verdict}, "submissions_remaining": n}
  - code is taken from the LAST ``` block in cpp_code, or the raw text if there is none
  - at most 50 submissions and 100 turns; the last submission that compiles is graded
  - the episode ends when the model replies with no tool call (the harness stops on 'EXIT')
  - graded on hidden tests with partial credit per test passed; ties broken by fewer turns

The official harness talks to Tinker through its OpenAI-compatible endpoint, so the chat
template is the base model's (thinking off -> qwen3_5_disable_thinking renderer).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

import tinker
from tinker_cookbook.renderers import Renderer
from tinker_cookbook.renderers.base import get_text_content
from tinker_cookbook.rl import types
from tinker_cookbook.rl.message_env import EnvFromMessageEnv, MessageStepResult
from tinker_cookbook.rl.rollout_limits import ParseErrorPolicy
from tinker_cookbook.tool_use import simple_tool_result
from tinker_cookbook.tool_use.agent_tool_message_env import AgentToolMessageEnv
from tinker_cookbook.tool_use.types import ToolResult

from cpp_judge import JudgePool

MAX_SUBMISSIONS = 50
MAX_TURNS = 100
RUN_TIMEOUT = 10.0
OUTPUT_LIMIT = 4000

INSTRUCTIONS_PROMPT = """
You will solve a competitive programming problem.

Write your solution as a complete C++20 program that reads standard input and writes standard output. Enclose code in three backticks, for example:

```
[your code here]
```

You have two tools. cpp_executor compiles a program and runs it on stdin you choose, for experiments, brute forces and stress tests. submission saves a solution as your answer and runs it on the sample tests from the statement. Your last submission that compiles is graded on hidden tests, under the time limit, with partial credit for each test it passes.

You may make at most 50 submissions in at most 100 turns. When you are done and do not want to submit again, respond with 'EXIT'.

The problem statement follows:
{question}
"""

CPP_EXECUTOR_SPEC = {
    "name": "cpp_executor",
    "description": (
        "Compile a C++20 program (g++ -O2) and run it once with the given stdin. "
        f"Returns stdout, stderr and the exit code. Runs are killed after {int(RUN_TIMEOUT)} seconds. "
        "Use it for experiments, brute-force checkers and generators."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "cpp_code": {"type": "string", "description": "The C++20 program, optionally inside a code block."},
            "stdin": {"type": "string", "description": "Text passed to the program on standard input."},
        },
        "required": ["cpp_code"],
    },
}
SUBMISSION_SPEC = {
    "name": "submission",
    "description": (
        "Submit a complete C++20 solution. It is compiled, run on the sample tests from the statement, and "
        "saved as your final answer; your last submission that compiles is the one graded on the hidden tests. "
        "Only sample results are reported, never hidden test results."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "cpp_code": {"type": "string", "description": "The full C++20 solution, optionally inside a code block."},
        },
        "required": ["cpp_code"],
    },
}
TOOL_SPECS = [CPP_EXECUTOR_SPEC, SUBMISSION_SPEC]


def _as_served(spec: dict) -> dict:
    """The tool exactly as the leaderboard's model sees it. model_library sends
    {"type": "function", "function": {..., "parameters": {..., "additionalProperties": false}, "strict": false}};
    Tinker's endpoint drops "strict" and renders the rest with the chat template (verified by
    prompt-token counts against the endpoint, Nov 15)."""
    p = spec["parameters"]
    return {"type": "function", "function": {
        "name": spec["name"], "description": spec["description"],
        "parameters": {"type": "object", "properties": p["properties"], "required": p["required"],
                       "additionalProperties": False}}}


SERVED_TOOL_SPECS = [_as_served(s) for s in TOOL_SPECS]

# The official harness compiles <tmpdir>/main.cpp; our judge uses /workspace/<hash>.cpp.
_SRC_PATH = re.compile(r"/workspace/[0-9a-f]{16}\.cpp")


def clip(text: str) -> str:
    return text if len(text) <= OUTPUT_LIMIT else text[:OUTPUT_LIMIT] + f"\n... [{len(text) - OUTPUT_LIMIT} more chars]"


def compile_error_text(detail: str) -> str:
    return "Compilation failed:\n" + clip(_SRC_PATH.sub("/tmp/tmpq8v1k2x0/main.cpp", detail))


def extract_code(text: str) -> str:
    """Official simple_extract_code: last ``` block, else the raw text."""
    lines = text.split("\n")
    idx = [i for i, line in enumerate(lines) if "```" in line]
    if len(idx) < 2:
        return text
    return "\n".join(lines[idx[-2] + 1: idx[-1]])


def executor_output(exit_code: int, stdout: str, stderr: str) -> str:
    return json.dumps({"exit_code": exit_code, "stdout": clip(stdout), "stderr": clip(stderr)})


def submission_output(samples: dict[str, str], remaining: int) -> str:
    return json.dumps({"saved": True, "samples": samples, "submissions_remaining": remaining})


def submission_ce_output(detail: str, remaining: int) -> str:
    return f"{compile_error_text(detail)}\nNot saved; your previous submission stands. Submissions remaining: {remaining}"


def sample_verdict(t: dict) -> str:
    v = t.get("v")
    if v == "AC":
        return "passed"
    if v == "TLE":
        return "time limit exceeded"
    if v == "RE":
        return f"runtime error (exit code {t.get('rc', 1)}): {clip(t.get('err', ''))}"
    return f"wrong answer, got:\n{clip(t.get('out', ''))}"


@dataclass
class EpisodeStats:
    turns: int = 0
    runs: int = 0
    submissions: int = 0
    last_good_code: str | None = None
    score: float = 0.0  # 1.0 only if every hidden test passes
    small_frac: float = 0.0
    large_frac: float = 0.0
    test_frac: float = 0.0  # partial credit: fraction of all hidden tests passed
    finished: bool = False
    extra: dict = field(default_factory=dict)


class _SpecTool:
    """Minimal Tool implementation (to_spec + run) with a fixed official schema."""

    def __init__(self, spec: dict, fn):
        self.spec, self.fn = spec, fn
        self.name = spec["name"]
        self.description = spec["description"]
        self.parameters_schema = spec["parameters"]

    def to_spec(self) -> dict:
        return dict(self.spec)

    async def run(self, input) -> ToolResult:  # tinker_cookbook ToolInput -> ToolResult
        args = input.arguments if isinstance(input.arguments, dict) else {}
        try:
            result = await self.fn(args)
        except Exception as e:  # infra failure; surfaced like the cookbook's FunctionTool does
            result = simple_tool_result(json.dumps({"error": f"Tool execution failed: {e}"}))
        for msg in result.messages:
            if not msg.get("tool_call_id") and input.call_id:
                msg["tool_call_id"] = input.call_id
            if not msg.get("name"):
                msg["name"] = self.name
        return result


class CPTools:
    """Per-episode tool state."""

    def __init__(self, task: dict, pool: JudgePool | None, stats: EpisodeStats):
        self.task = task
        self.pool = pool
        self.stats = stats
        self.tl = float(task.get("time_limit", 2.0))
        self.cpp_executor = _SpecTool(CPP_EXECUTOR_SPEC, self._cpp_executor)
        self.submission = _SpecTool(SUBMISSION_SPEC, self._submission)

    def tools(self) -> list:
        return [self.cpp_executor, self.submission]

    async def _cpp_executor(self, args: dict) -> ToolResult:
        self.stats.runs += 1
        code = extract_code(str(args.get("cpp_code", "")))
        if not code.strip():
            return simple_tool_result("No C++ code found in the input")
        r = await self.pool.get().run(code, str(args.get("stdin", "")), RUN_TIMEOUT)
        if r.verdict == "CE":
            return simple_tool_result(compile_error_text(r.detail))
        t = (r.per_test or [{}])[0]
        if t.get("v") == "TLE":
            return simple_tool_result(f"Execution timed out after {int(RUN_TIMEOUT)} seconds")
        rc = t.get("rc", 0) if t.get("v") == "RE" else 0
        return simple_tool_result(executor_output(rc, t.get("out", ""), t.get("err", "")))

    async def _submission(self, args: dict) -> ToolResult:
        if self.stats.submissions >= MAX_SUBMISSIONS:
            return simple_tool_result(
                f"Submission limit of {MAX_SUBMISSIONS} reached; your last accepted submission stands.",
                should_stop=True)
        code = extract_code(str(args.get("cpp_code", "")))
        if not code.strip():
            return simple_tool_result("No C++ code found in the input")
        self.stats.submissions += 1
        left = MAX_SUBMISSIONS - self.stats.submissions
        r = await self.pool.get().judge(code, self.task["samples"], self.tl)
        if r.verdict == "CE":
            return simple_tool_result(submission_ce_output(r.detail, left), should_stop=left <= 0)
        self.stats.last_good_code = code
        samples = {str(i): sample_verdict(t) for i, t in enumerate(r.per_test or [], 1)}
        return simple_tool_result(submission_output(samples, left), should_stop=left <= 0)


async def grade(task: dict, pool: JudgePool, code: str | None) -> tuple[float, float, float, float]:
    """Return (all-pass score in {0,1}, small pass frac, large pass frac, overall test frac)."""
    if not code:
        return 0.0, 0.0, 0.0, 0.0
    tl = float(task.get("time_limit", 2.0))
    small = await pool.get().judge(code, task["small"], tl) if task["small"] else None
    large = await pool.get().judge(code, task["large"], tl) if task["large"] else None
    sf = small.frac if small else 1.0
    lf = large.frac if large else 1.0
    passed = (small.passed if small else 0) + (large.passed if large else 0)
    total = (small.total if small else 0) + (large.total if large else 0)
    tf = passed / total if total else 0.0
    score = 1.0 if (sf == 1.0 and lf == 1.0) else 0.0
    return score, sf, lf, tf


def initial_messages(task: dict, renderer: Renderer, tool_specs: list[dict] | None = None,
                     extra_instruction: str = "") -> list:
    """Tool prefix (no system prompt) + the official instructions/statement user message.

    extra_instruction (data collection only, never at eval/training time) is inserted just
    before the statement, for prompt distillation: collect with it, train without it."""
    import os
    default = TOOL_SPECS if os.environ.get("CP_OLD_TOOL_FORMAT") else SERVED_TOOL_SPECS
    prefix = renderer.create_conversation_prefix_with_tools(tool_specs or default, system_prompt="")
    prompt = INSTRUCTIONS_PROMPT
    if extra_instruction:
        prompt = prompt.replace("\nThe problem statement follows:",
                                f"\n{extra_instruction}\n\nThe problem statement follows:")
    return prefix + [{"role": "user", "content": prompt.format(question=task["statement"])}]


MALFORMED_TOOL_CALL_PROMPT = "Your last tool call was malformed and could not be parsed. Retry it with valid arguments."
MAX_PARSE_FAILURES = 3
CONTEXT_WINDOW = 65536
_EXIT = re.compile(r"\bEXIT\b", re.IGNORECASE)


class _PendingRender:
    def __init__(self, adapter, env):
        self.adapter, self.env = adapter, env


class _PendingGrade(_PendingRender):
    pass


class OfficialMessageEnv(AgentToolMessageEnv):
    """Episode rules of the official harness (model_library Agent + post-training hooks):

    - a reply with no tool calls ends the run only if it contains the word EXIT;
      otherwise the model simply gets another turn (no extra message is injected)
    - a reply cut off by the output cap is kept in the history and counts as a turn
    - every turn counts toward MAX_TURNS
    - a malformed reply is not kept; the model gets MALFORMED_TOOL_CALL_PROMPT, and the run
      stops after MAX_PARSE_FAILURES in a row (the last saved submission is still graded)
    """

    n_parse_errors: int = 0

    def _content_parse_error_step(self, *args, **kwargs):
        self.n_parse_errors += 1
        result = super()._content_parse_error_step(*args, **kwargs)
        # the cookbook requires a {details} placeholder; the official prompt has no details,
        # and the official harness does not keep the malformed reply in the history
        if not result.episode_done and self.history and self.history[-1].get("role") == "user":
            self.history[-1] = {"role": "user", "content": MALFORMED_TOOL_CALL_PROMPT}
            if len(self.history) >= 2 and self.history[-2].get("role") == "assistant":
                del self.history[-2]
        return result

    async def observe_truncated_response(self, message):
        message = {**message, "truncated": True}  # lets SFT export drop cut-off turns
        self._turn_count += 1
        self.history.append(message)
        return self.history

    async def step(self, message) -> MessageStepResult:
        if message.get("tool_calls") or message.get("unparsed_tool_calls"):
            return await super().step(message)
        self._turn_count += 1
        self._consecutive_parse_errors = 0
        self.history.append(message)
        exit_ = bool(_EXIT.search(get_text_content(message) or ""))
        max_turns_reached = self._turn_count >= self.max_turns
        if not exit_ and not max_turns_reached:
            return MessageStepResult(reward=0.0, episode_done=False, next_messages=self.history,
                                     metrics={}, logs={"no_tool_call_no_exit": "continuing"})
        stop = types.StopReason.COMPLETED if exit_ else types.StopReason.MAX_TURNS
        reward, metrics = await self._grade()
        metrics[f"{types.STOP_METRIC_PREFIX}{stop}"] = 1.0
        return MessageStepResult(reward=reward, episode_done=True, next_messages=self.history,
                                 metrics=metrics, logs={})


class OfficialEnv(EnvFromMessageEnv):
    """Official-rules adapter: counts truncated turns toward the turn budget, and retries
    structurally broken replies (e.g. an unclosed <tool_call>) with the malformed-call prompt
    instead of ending the run (the cookbook never retries those)."""

    def _structural_parse_error_step(self, assistant_message, termination):
        env = self.message_env
        env.n_parse_errors += 1
        env._turn_count += 1
        env._consecutive_parse_errors += 1
        if env._consecutive_parse_errors < MAX_PARSE_FAILURES and env._turn_count < env.max_turns:
            env.history.append({"role": "user", "content": MALFORMED_TOOL_CALL_PROMPT})
            return _PendingRender(self, env)
        return _PendingGrade(self, env)

    async def step(self, action, *, extra=None):
        result = await super().step(action, extra=extra)
        if isinstance(result, _PendingRender):
            obs = await self._render_in_thread(result.env.history)
            if self._exceeds_context_limit(obs.length):
                return await self._finish(result.env, types.StopReason.CONTEXT_OVERFLOW)
            return types.StepResult(reward=0.0, episode_done=False, next_observation=obs,
                                    next_stop_condition=self._base_stop_condition,
                                    metrics={"parse_error": 1.0}, logs={"parse_error_retry": "structural"})
        if isinstance(result, _PendingGrade):
            return await self._finish(result.env, types.StopReason.PARSE_ERROR)
        return result

    async def _finish(self, env, stop):
        reward, metrics = await env._grade()
        metrics[f"{types.STOP_METRIC_PREFIX}{stop}"] = 1.0
        return types.StepResult(reward=reward, episode_done=True, next_observation=tinker.ModelInput.empty(),
                                next_stop_condition=self._base_stop_condition, metrics=metrics)

    async def _continue_after_truncation(self, action):
        result = await super()._continue_after_truncation(action)
        env = self.message_env
        if result is not None and not result.episode_done and env._turn_count >= env.max_turns:
            reward, metrics = await env._grade()
            metrics[f"{types.STOP_METRIC_PREFIX}{types.StopReason.MAX_TURNS}"] = 1.0
            return types.StepResult(reward=reward, episode_done=True, next_observation=tinker.ModelInput.empty(),
                                    next_stop_condition=self._base_stop_condition, metrics=metrics)
        return result


def make_env(task: dict, pool: JudgePool, renderer: Renderer, *, max_turns: int = MAX_TURNS,
             max_generation_tokens: int | None = None, official_rules: bool = True,
             context_window: int = CONTEXT_WINDOW, extra_instruction: str = ""):
    """Build one episode env. Returns (env, stats); stats fills in as the episode runs.

    official_rules=True mirrors the real harness (truncated turns continue, only EXIT ends,
    malformed tool calls get a retry prompt). The run also ends if the conversation outgrows
    `context_window` (the official harness drops old turns instead); call `finalize` after the
    rollout so the last saved submission is graded however the run ended.
    """
    stats = EpisodeStats()
    tools = CPTools(task, pool, stats)
    messages = initial_messages(task, renderer, extra_instruction=extra_instruction)

    async def reward_fn(history):
        stats.turns = sum(1 for m in history if m["role"] == "assistant")
        stats.finished = True
        score, sf, lf, tf = await grade(task, pool, stats.last_good_code)
        stats.score, stats.small_frac, stats.large_frac, stats.test_frac = score, sf, lf, tf
        return tf, {"score": score, "test_frac": tf, "small_frac": sf, "large_frac": lf,
                    "turns": float(stats.turns), "submissions": float(stats.submissions)}

    policy = None
    if official_rules:
        policy = ParseErrorPolicy(max_consecutive=MAX_PARSE_FAILURES - 1,
                                  retry_message_template=MALFORMED_TOOL_CALL_PROMPT + "{details}",
                                  penalty_per_error=0.0, terminal_reward=0.0)
    cls = OfficialMessageEnv if official_rules else AgentToolMessageEnv
    msg_env = cls(tools=tools.tools(), initial_messages=messages, max_turns=max_turns, reward_fn=reward_fn,
                  terminate_on_parse_error=True, parse_error_policy=policy)
    env_cls = OfficialEnv if official_rules else EnvFromMessageEnv
    env = env_cls(renderer=renderer, message_env=msg_env, terminate_on_parse_error=True,
                  max_trajectory_tokens=context_window if official_rules else None,
                  max_generation_tokens=max_generation_tokens,
                  terminate_on_length=not official_rules, parse_error_policy=policy)
    return env, stats


async def finalize(task: dict, pool: JudgePool, stats: EpisodeStats) -> None:
    """Grade the last saved submission if the episode ended without calling reward_fn."""
    if not stats.finished:
        stats.score, stats.small_frac, stats.large_frac, stats.test_frac = await grade(
            task, pool, stats.last_good_code)
        stats.finished = True
