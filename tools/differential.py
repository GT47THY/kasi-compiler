"""Differential harness: compare KASI's native output against CPython.

Each case is a small, self-contained program. The harness compiles it with the
KASI toolchain, runs the resulting executable, runs the same source through the
interpreter that launched this script, and compares stdout and exit status.

Run it directly from the repository root::

    python tools/differential.py
    python tools/differential.py --filter slicing

The same cases back ``tests/test_differential.py`` so pytest and CI use one
source of truth.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
import uuid
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


CASES: dict[str, str] = {
    "arithmetic": (
        "print(2 + 3 * 4, 7 // 2, 7 % 2, 2 ** 10)\n"
        "print(10 / 4, 1 + 2.5)\n"
    ),
    "strings": (
        "text = '  Hello World  '\n"
        "print(text.strip().lower().split())\n"
        "print('-'.join(['a', 'b']), 'abc'.upper(), 'abc'.startswith('a'))\n"
        "print('banana'.count('a'), 'banana'.find('na'), 'abc'.replace('b', 'X'))\n"
    ),
    "list_methods": (
        "xs = [3, 1, 2]\n"
        "xs.append(4)\n"
        "xs.sort()\n"
        "print(xs)\n"
        "xs.reverse()\n"
        "print(xs)\n"
        "print(xs.pop(), xs.index(3), xs.count(3))\n"
        "print(xs)\n"
    ),
    "dict_order": (
        "d = {}\n"
        "d['b'] = 2\n"
        "d['a'] = 1\n"
        "d['c'] = 3\n"
        "print(d)\n"
        "print(d['a'])\n"
        "d['a'] = 10\n"
        "print(d)\n"
        "d.pop('b')\n"
        "print(d)\n"
        "print(d.get('missing', 'fallback'))\n"
    ),
    "slicing": (
        "xs = [1, 2, 3, 4, 5]\n"
        "print(xs[1:4], xs[::-1], xs[-1], xs[-3:], xs[::2])\n"
        "print('abcdef'[1:5], 'abcdef'[::-2], 'abcdef'[-2])\n"
    ),
    "builtins": (
        "xs = [1, 2, 3]\n"
        "print(min(xs), max(xs), sum(xs), sorted(xs, reverse=True))\n"
        "print(any(xs), all(xs), list(reversed(xs)))\n"
        "print(abs(-7), round(2.6), divmod(7, 2)[0], divmod(7, 2)[1], chr(65), ord('A'), repr('x'))\n"
    ),
    "scope": (
        "count = 0\n"
        "def bump():\n"
        "    global count\n"
        "    count += 1\n"
        "\n"
        "def outer():\n"
        "    total = 0\n"
        "    def add(n):\n"
        "        nonlocal total\n"
        "        total += n\n"
        "        return total\n"
        "    return add\n"
        "\n"
        "bump()\n"
        "bump()\n"
        "f = outer()\n"
        "assert f(3) == 3\n"
        "if (n := f(4)) == 7:\n"
        "    print(count, n)\n"
    ),
    "math": (
        "import math\n"
        "from math import sqrt, pi\n"
        "print(math.floor(3.9), math.ceil(3.1), round(sqrt(16)))\n"
        "print(math.gcd(12, 18), math.factorial(5), math.isqrt(17))\n"
        "print(round(pi, 2))\n"
    ),
    "json": (
        "import json\n"
        "text = json.dumps({'a': [1, 2], 'b': True})\n"
        "print(text)\n"
        "data = json.loads(text)\n"
        "print(data['a'][1], data['b'])\n"
    ),
    "loops": (
        "total = 0\n"
        "for i in range(5):\n"
        "    total += i\n"
        "print(total)\n"
        "nums = [i * i for i in range(6) if i % 2 == 0]\n"
        "print(nums)\n"
    ),
}


@dataclass
class Run:
    stdout: str
    stderr: str
    returncode: int


class NativeUnavailable(RuntimeError):
    """Raised when the platform refuses to execute freshly built binaries."""


def run_python(source: str) -> Run:
    completed = subprocess.run(
        [sys.executable, "-c", source],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    return Run(completed.stdout, completed.stderr, completed.returncode)


def run_native(source: str, workdir: Path, name: str) -> Run:
    from kasi.driver import compile_file, find_compiler

    find_compiler()  # raises RuntimeError when no C toolchain is available
    source_path = workdir / f"{name}.py"
    source_path.write_text(source, encoding="utf-8")
    blocked: object = "unknown"
    for _ in range(4):
        output = workdir / f"{name}_{uuid.uuid4().hex[:8]}.exe"
        if os.name != "nt":
            output = output.with_suffix(".out")
        compile_file(source_path, output=output)
        try:
            completed = subprocess.run(
                [str(output)],
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
        except OSError as exc:
            blocked = exc
            continue
        if completed.returncode == 4551 or "Device Guard" in completed.stderr:
            blocked = completed.stderr.strip() or "Device Guard blocked the binary"
            continue
        return Run(completed.stdout, completed.stderr, completed.returncode)
    raise NativeUnavailable(str(blocked))


def check_case(name: str, source: str, workdir: Path) -> tuple[bool, str]:
    expected = run_python(source)
    actual = run_native(source, workdir, name)
    problems: list[str] = []
    if actual.returncode != expected.returncode:
        problems.append(
            f"exit status: KASI={actual.returncode} CPython={expected.returncode}"
        )
    if actual.stdout != expected.stdout:
        problems.append(
            "stdout:\n"
            f"  KASI:    {actual.stdout!r}\n"
            f"  CPython: {expected.stdout!r}"
        )
    if actual.returncode != 0 and actual.stderr:
        problems.append(f"KASI stderr: {actual.stderr.strip()}")
    return (not problems), "\n".join(problems)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--filter",
        default="",
        help="only run cases whose name contains this text",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="print each case name as it runs",
    )
    args = parser.parse_args(argv)

    selected = {
        name: source
        for name, source in CASES.items()
        if args.filter in name
    }
    if not selected:
        print(f"no cases matched {args.filter!r}", file=sys.stderr)
        return 2

    failures = 0
    unavailable: str | None = None
    with tempfile.TemporaryDirectory(prefix="kasi_diff_") as directory:
        workdir = Path(directory)
        for name, source in selected.items():
            if args.verbose:
                print(f"running {name} ...", flush=True)
            try:
                ok, detail = check_case(name, source, workdir)
            except NativeUnavailable as exc:
                unavailable = str(exc)
                break
            if ok:
                print(f"PASS {name}")
            else:
                failures += 1
                print(f"FAIL {name}\n{detail}")

    if unavailable is not None:
        print(
            f"\nnative execution unavailable on this machine: {unavailable}",
            file=sys.stderr,
        )
        return 3
    print(f"\n{len(selected) - failures}/{len(selected)} cases matched CPython")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
