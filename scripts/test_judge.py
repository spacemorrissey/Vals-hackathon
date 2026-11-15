"""Sanity-check the Modal C++ judge with known-good and known-bad solutions."""

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cpp_judge import CppJudge  # noqa: E402

GOOD = r"""#include <bits/stdc++.h>
int main(){long long n,x,c,b;std::cin>>n>>x;c=b=x;for(int i=1;i<n;i++){std::cin>>x;c=std::max(x,c+x);b=std::max(b,c);}std::cout<<b<<"\n";}"""
WRONG = GOOD.replace("std::max(x,c+x)", "c+x")
SLOW = r"""#include <bits/stdc++.h>
int main(){volatile long long s=0;for(long long i=0;i<(1LL<<40);i++)s+=i;}"""
BROKEN = "int main( { return 0; }"

TESTS = [
    {"input": "5\n-2 1 -3 4 -1\n", "output": "4\n"},
    {"input": "3\n-5 -2 -9\n", "output": "-2\n"},
    {"input": "3\n1 2 3\n", "output": "6\n"},
]


async def main() -> None:
    j = await CppJudge.create()
    try:
        for name, code in [("good", GOOD), ("wrong", WRONG), ("slow", SLOW), ("broken", BROKEN)]:
            r = await j.judge(code, TESTS, time_limit=1.0)
            print(f"{name:7} -> {r.verdict:4} {r.passed}/{r.total}")
    finally:
        await j.close()


asyncio.run(main())
