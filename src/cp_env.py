"""Local replica of the Vals Tinker-track harness.

Mirrors the published rules:
  - tool `run`:    compile + run C++20 on any stdin, see stdout/stderr/time
  - tool `submit`: submit a solution, get results on the sample tests
  - up to 50 submissions; the LAST submission that compiles is graded on hidden tests
  - the episode ends when the model replies without a tool call (e.g. "EXIT"),
    runs out of turns, or makes malformed tool calls
  - score: small hidden tests 40 pts, large 60 pts (subtask style: all tests in a group must pass)

Tool names, prompt wording and the exact score rule are OUR GUESSES; swap them
once the organizers publish the real ones.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Annotated

from tinker_cookbook.renderers import Renderer
from tinker_cookbook.tool_use import build_agent_tool_env, simple_tool_result, tool
from tinker_cookbook.tool_use.types import ToolResult

from cpp_judge import JudgePool

MAX_SUBMISSIONS = 50
OUT_CAP = 2000

SYSTEM_PROMPT = """You are an expert competitive programmer. Solve the problem in C++20.

You have two tools:
- run(code, input): compile your C++ code and run it on the given stdin. Returns stdout, stderr, exit status and time. Use it to test ideas, check edge cases, compare against a brute force, and measure speed on large inputs.
- submit(code): submit a full solution. You get the verdict on the sample tests. You may submit up to 50 times; your LAST submission that compiles is graded on hidden tests (small tests: 40 points, large tests: 60 points).

Limits per test: {time_limit} seconds, 1 GiB memory. Hidden tests include maximum-size inputs, so your solution must meet the constraints efficiently.

Think carefully, test before submitting, and be efficient with turns. When you are done, reply with EXIT and no tool call."""


@dataclass
class EpisodeStats:
    turns: int = 0
    runs: int = 0
    submissions: int = 0
    last_good_code: str | None = None
    score: float = 0.0
    small_frac: float = 0.0
    large_frac: float = 0.0
    finished: bool = False
    extra: dict = field(default_factory=dict)


class CPTools:
    """Per-episode tool state."""

    def __init__(self, task: dict, pool: JudgePool, stats: EpisodeStats):
        self.task = task
        self.pool = pool
        self.stats = stats
        self.tl = float(task.get("time_limit", 2.0))

    @tool
    async def run(
        self,
        code: Annotated[str, "Complete C++20 source code"],
        input: Annotated[str, "Text to feed on stdin"] = "",
    ) -> ToolResult:
        """Compile the C++20 code and run it on the given input."""
        self.stats.runs += 1
        r = await self.pool.get().run(code, input, self.tl)
        if r.verdict == "CE":
            return simple_tool_result(f"Compilation error:\n{r.detail[:OUT_CAP]}")
        t = (r.per_test or [{}])[0]
        status = {"TLE": f"Time limit exceeded ({self.tl}s)", "RE": "Runtime error (nonzero exit)"}.get(
            t.get("v", ""), "OK"
        )
        msg = f"Status: {status}\nTime: {t.get('t', '?')}s\nStdout:\n{t.get('out', '')[:OUT_CAP]}"
        if t.get("err"):
            msg += f"\nStderr:\n{t['err'][:OUT_CAP]}"
        return simple_tool_result(msg)

    @tool
    async def submit(self, code: Annotated[str, "Complete C++20 solution"]) -> ToolResult:
        """Submit a solution. Reports results on the sample tests. The last submission that compiles is graded."""
        self.stats.submissions += 1
        r = await self.pool.get().judge(code, self.task["samples"], self.tl)
        if r.verdict == "CE":
            msg = f"Compilation error (this submission will not be graded):\n{r.detail[:OUT_CAP]}"
        else:
            self.stats.last_good_code = code
            lines = [f"Sample {i}: {t['v']} ({t.get('t', '?')}s)" for i, t in enumerate(r.per_test or [], 1)]
            msg = f"Passed {r.passed}/{r.total} sample tests.\n" + "\n".join(lines)
        left = MAX_SUBMISSIONS - self.stats.submissions
        msg += f"\nSubmissions left: {left}"
        return simple_tool_result(msg, should_stop=left <= 0)


async def grade(task: dict, pool: JudgePool, code: str | None) -> tuple[float, float, float]:
    """Return (score in [0,1], small pass frac, large pass frac)."""
    if not code:
        return 0.0, 0.0, 0.0
    tl = float(task.get("time_limit", 2.0))
    small = await pool.get().judge(code, task["small"], tl) if task["small"] else None
    large = await pool.get().judge(code, task["large"], tl) if task["large"] else None
    sf = small.frac if small else 1.0
    lf = large.frac if large else 1.0
    score = 0.4 * (sf == 1.0) + 0.6 * (lf == 1.0)
    return score, sf, lf


def initial_messages(task: dict, renderer: Renderer, tool_list: list) -> list:
    """System prompt + tool specs + problem, rendered the way this model expects."""
    prefix = renderer.create_conversation_prefix_with_tools(
        [t.to_spec() for t in tool_list],
        system_prompt=SYSTEM_PROMPT.format(time_limit=task.get("time_limit", 2.0)),
    )
    return prefix + [{"role": "user", "content": task["statement"]}]


def make_env(task: dict, pool: JudgePool, renderer: Renderer, *, max_turns: int = 40,
             max_generation_tokens: int | None = None):
    """Build one episode env. Returns (env, stats); stats fills in as the episode runs."""
    stats = EpisodeStats()
    tools = CPTools(task, pool, stats)
    tool_list = [tools.run, tools.submit]
    messages = initial_messages(task, renderer, tool_list)

    async def reward_fn(history):
        stats.turns = sum(1 for m in history if m["role"] == "assistant")
        stats.finished = True
        score, sf, lf = await grade(task, pool, stats.last_good_code)
        stats.score, stats.small_frac, stats.large_frac = score, sf, lf
        return score, {"score": score, "small_frac": sf, "large_frac": lf,
                       "turns": float(stats.turns), "submissions": float(stats.submissions)}

    env = build_agent_tool_env(
        renderer=renderer,
        tools=tool_list,
        initial_messages=messages,
        reward_fn=reward_fn,
        max_turns=max_turns,
        max_generation_tokens=max_generation_tokens,
        terminate_on_parse_error=True,
    )
    return env, stats
