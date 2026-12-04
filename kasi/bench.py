"""Compare CPython and KASI-native execution on the same source.

End-to-end numbers include process startup, which dominates very short
programs. The compute-only estimate subtracts a measured empty-process
baseline so tight native loops can be compared on execution speed alone.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from .driver import compile_file

LOOP_SOURCE = """\
total = 0
for i in range(20000000):
    total += i
print(total)
"""

STARTUP_SOURCE = "pass\n"


def run(command: list[str], repeats: int = 3) -> tuple[float, str]:
    best = float("inf")
    output = ""
    # Discard one warm-up run. On Windows, Application Control scans a fresh
    # executable on first launch and would otherwise dominate the measurement.
    subprocess.run(command, capture_output=True, text=True, check=False)
    for _ in range(repeats):
        start = time.perf_counter()
        completed = subprocess.run(command, capture_output=True, text=True, check=False)
        elapsed = time.perf_counter() - start
        if completed.returncode != 0:
            detail = completed.stderr.strip() or f"exit code {completed.returncode}"
            raise RuntimeError(detail)
        best = min(best, elapsed)
        output = completed.stdout
    return best, output


def measure_startup(repeats: int = 3) -> tuple[float, float] | None:
    """Return (native startup, CPython startup) in seconds, if measurable."""
    native = float("inf")
    last_error: OSError | RuntimeError | None = None
    for attempt in range(6):
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            source = work / "startup.py"
            source.write_text(STARTUP_SOURCE, encoding="utf-8")
            try:
                executable = compile_file(
                    source,
                    output=work / f"startup_{attempt}_{time.time_ns()}.exe",
                )
                native, _ = run([str(executable.executable)], repeats)
                break
            except (OSError, RuntimeError) as exc:
                last_error = exc
    if native == float("inf"):
        print(f"startup baseline unavailable: {last_error}")
        return None
    python, _ = run([sys.executable, "-c", ""], repeats)
    return native, python


def benchmark(
    source: Path,
    repeats: int = 3,
    startup: tuple[float, float] | None = None,
) -> None:
    if os.environ.get("KASI_SKIP_NATIVE_RUN") == "1":
        print(f"{source.name}: native run disabled by KASI_SKIP_NATIVE_RUN")
        return

    native_time = float("inf")
    native_out = ""
    last_error: OSError | RuntimeError | None = None

    # Device Guard can intermittently block a freshly linked executable.
    # Recompiling under a fresh name usually gets a runnable binary.
    for attempt in range(6):
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            name = f"{source.stem}_{attempt}_{time.time_ns()}.exe"
            try:
                executable = compile_file(source, output=work / name)
                native_time, native_out = run([str(executable.executable)], repeats)
                break
            except (OSError, RuntimeError) as exc:
                last_error = exc

    if last_error is not None and native_time == float("inf"):
        print(f"{source.name}: native run unavailable: {last_error}")
        return

    py_time, py_out = run([sys.executable, str(source)], repeats)

    print(f"{source.name}:")
    print(f"  CPython: {py_time * 1000:9.2f} ms")
    print(f"  KASI:    {native_time * 1000:9.2f} ms")
    if startup is not None:
        native_start, python_start = startup
        py_compute = py_time - python_start
        native_compute = native_time - native_start
        print(
            f"  startup: CPython ~{python_start * 1000:.1f} ms | "
            f"KASI ~{native_start * 1000:.1f} ms"
        )
        if py_compute > 0.001 and native_compute > 0.001:
            ratio = py_compute / native_compute
            compute = f"{ratio:.1f}x" if ratio < 1000 else ">1000x"
            print(
                f"  speedup: {py_time / native_time:.1f}x end-to-end | "
                f"{compute} compute-only"
            )
        else:
            print(
                f"  speedup: {py_time / native_time:.1f}x end-to-end | "
                "compute-only below timer resolution"
            )
    else:
        print(f"  speedup: {py_time / native_time:.1f}x end-to-end")
    print(f"  outputs match: {py_out == native_out} ({py_out.strip()!r})")


def main(repeats: int = 3) -> None:
    startup = None if os.environ.get("KASI_SKIP_NATIVE_RUN") == "1" else measure_startup(repeats)
    examples = Path(__file__).resolve().parents[1] / "examples"
    for name in ("fib.py", "lists.py"):
        benchmark(examples / name, repeats, startup)
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "loop.py"
        path.write_text(LOOP_SOURCE, encoding="utf-8")
        benchmark(path, repeats, startup)


if __name__ == "__main__":
    main()
