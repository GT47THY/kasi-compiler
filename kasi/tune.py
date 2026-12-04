"""Self-benchmarking compiler: keep the fastest native variant for this machine.

``kasi tune`` compiles several variants of the same source, runs each one on
the user's input, and installs the winner. It is the compiler that benchmarks
itself, so speed tuning does not require the user to understand compiler flags.
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from .driver import _is_windows_target, _write_launcher, compile_file


@dataclass
class Variant:
    """A named set of compiler settings to try."""

    name: str
    opt: int
    extra_flags: list[str] = field(default_factory=list)


DEFAULT_VARIANTS: tuple[Variant, ...] = (
    Variant("O3_native", 3, ["-mcpu", "native"]),
    Variant("O3", 3),
    Variant("O2", 2),
    Variant("ReleaseSafe", 1),
)


@dataclass
class TuneResult:
    executable: Path
    launcher: Path
    best: Variant
    timings: dict[str, float] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)


def _measure(
    executable: Path, reps: int, args: list[str], stdin_data: bytes = b""
) -> tuple[Optional[float], Optional[str]]:
    times: list[float] = []
    for _ in range(max(1, reps)):
        start = time.perf_counter()
        try:
            completed = subprocess.run(
                [str(executable), *args],
                input=stdin_data,
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
        except OSError as exc:
            return None, f"native run unavailable: {exc}"
        elapsed = time.perf_counter() - start
        if completed.returncode == 4551 or "Device Guard" in completed.stderr:
            return None, "native run blocked by Device Guard policy"
        if completed.returncode != 0:
            return None, f"variant exited with code {completed.returncode}"
        times.append(elapsed)
    return min(times), None


def tune(
    source: Path | str,
    output: Optional[Path | str] = None,
    reps: int = 3,
    compiler: Optional[str] = None,
    variants: tuple[Variant, ...] | list[Variant] = DEFAULT_VARIANTS,
    args: Optional[list[str]] = None,
    target: Optional[str] = None,
    input_path: Optional[Path | str] = None,
    verbose: bool = False,
) -> TuneResult:
    """Compile every variant, benchmark it, and install the fastest binary."""
    source = Path(source).resolve()
    output = Path(output) if output else source.with_suffix(".exe")
    output = output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)

    stdin_data = Path(input_path).read_bytes() if input_path else b""
    work = Path(tempfile.mkdtemp(prefix="kasi_tune_"))
    timings: dict[str, float] = {}
    notes: list[str] = []
    candidates: list[tuple[float, Variant, Path]] = []

    try:
        for variant in variants:
            candidate = work / f"{variant.name}.exe"
            try:
                compile_file(
                    source,
                    output=candidate,
                    opt=variant.opt,
                    compiler=compiler,
                    target=target,
                    extra_flags=list(variant.extra_flags),
                    repro=True,
                )
            except Exception as exc:  # keep tuning even if one variant fails
                notes.append(f"{variant.name}: compile failed ({exc})")
                continue

            elapsed, error = _measure(candidate, reps, args or [], stdin_data)
            if error:
                notes.append(f"{variant.name}: {error}")
                # A binary that cannot run here is still a valid fallback.
                candidates.append((float("inf"), variant, candidate))
                continue

            timings[variant.name] = elapsed
            candidates.append((elapsed, variant, candidate))
            if verbose:
                print(f"{variant.name}: {elapsed:.4f}s", file=__import__("sys").stderr)

        if not candidates:
            raise RuntimeError("no variant could be built")

        candidates.sort(key=lambda item: item[0])
        best_time, best_variant, best_binary = candidates[0]
        shutil.copy2(best_binary, output)

        windows = _is_windows_target(target)
        launcher = output.with_suffix(".bat" if windows else ".sh")
        _write_launcher(launcher, output.name, windows)
        if best_time == float("inf"):
            notes.append("native run unavailable; kept the default -O3 variant")

        return TuneResult(
            executable=output,
            launcher=launcher,
            best=best_variant,
            timings=timings,
            notes=notes,
        )
    finally:
        shutil.rmtree(work, ignore_errors=True)
