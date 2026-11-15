"""C++ judge on Modal sandboxes.

- run(code, stdin): compile + run on one input (the model's "run" tool)
- judge(code, tests): compile + run against stdin/stdout tests (submit tool, grading, RL reward)

Binaries are cached by source hash inside the sandbox, so re-running the same
code doesn't recompile. A JudgePool spreads work over several sandboxes.
"""

from __future__ import annotations

import asyncio
import hashlib
import itertools
import json
import re
from dataclasses import dataclass

import modal
from tinker_cookbook.sandbox.modal_sandbox import ModalSandbox

CPP_IMAGE = modal.Image.debian_slim().apt_install("g++")
CXX = "g++ -std=gnu++20 -O2 -pipe"
MEM_KB = 1024 * 1024  # 1 GiB, matching the event harness

# Runs every test inside the sandbox in one exec call (fewer round trips).
RUNNER = r"""
import json, resource, subprocess, sys, time
tests = json.load(open(sys.argv[3])); tl = float(sys.argv[2]); mem = int(sys.argv[4]) * 1024
def lim(): resource.setrlimit(resource.RLIMIT_AS, (mem, mem))
out = []
for t in tests:
    t0 = time.time()
    try:
        p = subprocess.run([sys.argv[1]], input=t["input"].encode(), capture_output=True, timeout=tl, preexec_fn=lim)
        dt = round(time.time() - t0, 3)
        so = p.stdout.decode(errors="replace")
        if p.returncode != 0:
            out.append({"v": "RE", "t": dt, "rc": p.returncode, "out": so[:5000], "err": p.stderr.decode(errors="replace")[:5000]}); continue
        ok = so.split() == t.get("output", "").split()
        out.append({"v": "AC" if ok else "WA", "t": dt, "out": so[:5000], "err": p.stderr.decode(errors="replace")[:5000]})
    except subprocess.TimeoutExpired:
        out.append({"v": "TLE", "t": tl})
print(json.dumps(out))
"""


@dataclass
class JudgeResult:
    verdict: str  # AC / WA / TLE / RE / CE / NO_CODE
    passed: int
    total: int
    detail: str = ""
    per_test: list[dict] | None = None

    @property
    def frac(self) -> float:
        return self.passed / self.total if self.total else 0.0


def extract_cpp(text: str) -> str | None:
    """Return the last ```cpp / ```c++ code block in a model response."""
    blocks = re.findall(r"```(?:cpp|c\+\+|cc|cxx)?\s*\n(.*?)```", text, re.DOTALL)
    return blocks[-1] if blocks else None


class CppJudge:
    def __init__(self, sandbox: ModalSandbox):
        self.sb = sandbox
        self._lock = asyncio.Lock()  # one sandbox = one job at a time
        self._n = itertools.count()
        self._compiled: dict[str, str | None] = {}  # hash -> compile error (None = ok)

    @classmethod
    async def create(cls, timeout: int = 6 * 3600) -> "CppJudge":  # Modal kills a sandbox at its timeout
        sb = await ModalSandbox.create(app_name="vals-cpp-judge", image=CPP_IMAGE, timeout=timeout)
        j = cls(sb)
        await sb.write_file("/workspace/run.py", RUNNER)
        return j

    async def _compile(self, code: str) -> tuple[str, str | None]:
        h = hashlib.sha1(code.encode()).hexdigest()[:16]
        if h not in self._compiled:
            await self.sb.write_file(f"/workspace/{h}.cpp", code)
            c = await self.sb.run_command(
                f"{CXX} -o /workspace/{h} /workspace/{h}.cpp 2>&1 | head -c 4000; test -x /workspace/{h}",
                timeout=60,
            )
            self._compiled[h] = None if c.exit_code == 0 else (c.stdout or c.stderr)[-3000:]
        return f"/workspace/{h}", self._compiled[h]

    async def judge(
        self, code: str | None, tests: list[dict], time_limit: float = 2.0
    ) -> JudgeResult:
        if not code:
            return JudgeResult("NO_CODE", 0, len(tests))
        async with self._lock:
            binary, err = await self._compile(code)
            if err is not None:
                return JudgeResult("CE", 0, len(tests), err)
            tf = f"/workspace/t{next(self._n)}.json"
            await self.sb.write_file(tf, json.dumps(tests))
            r = await self.sb.run_command(
                f"python3 /workspace/run.py {binary} {time_limit} {tf} {MEM_KB}; rm -f {tf}",
                timeout=int(time_limit * len(tests) + 60),
                max_output_bytes=4 * 1024 * 1024,
            )
        try:
            per = json.loads(r.stdout)
        except Exception:
            return JudgeResult("RE", 0, len(tests), (r.stderr or r.stdout)[-2000:])
        vs = [x["v"] for x in per]
        first_bad = next((v for v in vs if v != "AC"), "AC")
        return JudgeResult(first_bad, vs.count("AC"), len(tests), per_test=per)

    async def run(self, code: str, stdin: str, time_limit: float = 2.0) -> JudgeResult:
        """Compile + run once on stdin (no expected output)."""
        return await self.judge(code, [{"input": stdin, "output": ""}], time_limit)

    async def close(self) -> None:
        await self.sb.cleanup()


class JudgePool:
    """Round-robin over N sandboxes (each serializes its own jobs)."""

    def __init__(self, judges: list[CppJudge]):
        self.judges = judges
        self._rr = itertools.cycle(judges)

    @classmethod
    async def create(cls, n: int = 8) -> "JudgePool":
        return cls(list(await asyncio.gather(*(CppJudge.create() for _ in range(n)))))

    def get(self) -> CppJudge:
        return next(self._rr)

    async def close(self) -> None:
        await asyncio.gather(*(j.close() for j in self.judges), return_exceptions=True)
