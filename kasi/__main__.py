"""Command line interface for KASI."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from .driver import (
    analyze_source,
    compile_file,
    find_compiler,
    read_metadata,
    train_profile,
)
from .version import __version__


def _compile(*args, **kwargs):
    try:
        return compile_file(*args, **kwargs)
    except RuntimeError as exc:
        print(f"kasi: error: {exc}", file=sys.stderr)
        raise SystemExit(2) from None
    except subprocess.CalledProcessError as exc:
        print(f"kasi: compiler failed (exit {exc.returncode})", file=sys.stderr)
        raise SystemExit(2) from None


def _analysis(path: Path, *, comptime: bool = True):
    try:
        return analyze_source(path, comptime=comptime)
    except SyntaxError as exc:
        print(f"kasi: error: {exc.msg} (line {exc.lineno})", file=sys.stderr)
        raise SystemExit(2) from None
    except OSError as exc:
        print(f"kasi: error: {exc}", file=sys.stderr)
        raise SystemExit(2) from None


def _parse_size(value: str) -> int:
    text = value.strip().lower()
    multiplier = 1
    for suffix, factor in (("k", 1024), ("m", 1024 * 1024), ("g", 1024 * 1024 * 1024)):
        if text.endswith(suffix):
            multiplier = factor
            text = text[:-1]
            break
    try:
        return int(text) * multiplier
    except ValueError:
        raise argparse.ArgumentTypeError(f"invalid size: {value}") from None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="kasi",
        description="KASI Compiler: compile Python to a native executable.",
    )
    parser.add_argument("--version", action="version", version=f"kasi {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    compile_cmd = sub.add_parser("compile", help="compile a .py file to a native executable")
    compile_cmd.add_argument("source", type=Path)
    compile_cmd.add_argument("-o", "--output", type=Path)
    compile_cmd.add_argument("--emit-c", type=Path, help="save the generated C source")
    compile_cmd.add_argument("--emit-llvm", type=Path, help="save LLVM IR (requires Zig/Clang)")
    compile_cmd.add_argument("-O", type=int, choices=range(0, 4), default=3)
    compile_cmd.add_argument("--compiler", help="path to zig or a C compiler")
    compile_cmd.add_argument(
        "--target",
        help="Zig target triple, e.g. x86_64-linux-musl, wasm32-wasi, thumbv7m-none-eabi",
    )
    compile_cmd.add_argument("--explain", type=Path, help="write an HTML speed map")
    compile_cmd.add_argument("--guards", action="store_true", help="emit guarded dual entry points")
    compile_cmd.add_argument(
        "--train", nargs="?", const="", default=None, metavar="INPUT",
        help="collect a type profile from an instrumented run, then rebuild",
    )
    compile_cmd.add_argument("--profile", type=Path, help="apply a saved .kprofile")
    compile_cmd.add_argument("--deterministic", action="store_true", help="reject dynamic fallbacks")
    compile_cmd.add_argument(
        "--no-parallel", action="store_true", help="disable automatic parallel reductions"
    )
    compile_cmd.add_argument("--arena-size", type=_parse_size, help="arena size, e.g. 64M")
    compile_cmd.add_argument("--emit-lib", choices=("static", "shared"), help="build a library instead")
    compile_cmd.add_argument("--repro", action="store_true", help="reproducible build")
    compile_cmd.add_argument("--no-comptime", action="store_true", help="disable compile-time execution")
    compile_cmd.add_argument("--include-dir", action="append", default=[], help="native header search path")
    compile_cmd.add_argument("-D", "--define", action="append", default=[], help="pass -D to the C compiler")
    compile_cmd.add_argument("-W", "--Wall", action="store_true", help="print compile-time diagnostics")
    compile_cmd.add_argument("-v", "--verbose", action="store_true")
    compile_cmd.add_argument("-q", "--quiet", action="store_true")

    run_cmd = sub.add_parser("run", help="compile and immediately run a Python file")
    run_cmd.add_argument("source", type=Path)
    run_cmd.add_argument("-O", type=int, choices=range(0, 4), default=3)
    run_cmd.add_argument("--compiler")
    run_cmd.add_argument("args", nargs=argparse.REMAINDER)

    sub.add_parser("compiler", help="show which native compiler KASI will use")
    bench_cmd = sub.add_parser("bench", help="compare CPython and KASI native execution")
    bench_cmd.add_argument("--repeats", type=int, default=3, help="runs per program")

    types_cmd = sub.add_parser("types", help="print inferred types with their rules")
    types_cmd.add_argument("source", type=Path)
    types_cmd.add_argument("--json", action="store_true", help="emit JSON")
    types_cmd.add_argument("--no-comptime", action="store_true")

    explain_cmd = sub.add_parser("explain", help="write an HTML speed map")
    explain_cmd.add_argument("source", type=Path)
    explain_cmd.add_argument("-o", "--output", type=Path)
    explain_cmd.add_argument("--no-comptime", action="store_true")

    lint_cmd = sub.add_parser("lint", help="run compile-time diagnostics")
    lint_cmd.add_argument("source", type=Path)
    lint_cmd.add_argument("--no-comptime", action="store_true")

    transpile_cmd = sub.add_parser("transpile", help="print readable, commented C")
    transpile_cmd.add_argument("source", type=Path)
    transpile_cmd.add_argument("-o", "--output", type=Path)
    transpile_cmd.add_argument("--no-comptime", action="store_true")

    info_cmd = sub.add_parser("info", help="show provenance embedded in a KASI binary")
    info_cmd.add_argument("binary", type=Path)

    tune_cmd = sub.add_parser("tune", help="benchmark compiler variants and keep the fastest")
    tune_cmd.add_argument("source", type=Path)
    tune_cmd.add_argument("-o", "--output", type=Path)
    tune_cmd.add_argument("--reps", type=int, default=3, help="runs per variant")
    tune_cmd.add_argument("--compiler")
    tune_cmd.add_argument("--target")
    tune_cmd.add_argument("--input", type=Path, help="stdin data for benchmark runs")
    tune_cmd.add_argument("-v", "--verbose", action="store_true")

    args = parser.parse_args(argv)

    if args.command == "compiler":
        try:
            path, kind = find_compiler(getattr(args, "compiler", None))
        except RuntimeError as exc:
            print(f"kasi: error: {exc}", file=sys.stderr)
            return 2
        print(f"{kind}: {path}")
        return 0

    if args.command == "bench":
        from .bench import main as bench_main

        bench_main(args.repeats)
        return 0

    if args.command == "run":
        result = _compile(args.source, opt=args.O, compiler=args.compiler)
        try:
            return subprocess.run([str(result.executable), *args.args]).returncode
        except OSError as exc:
            print(f"kasi: error: {exc}", file=sys.stderr)
            return 2

    if args.command == "info":
        metadata = read_metadata(args.binary)
        if metadata is None:
            print("kasi: error: not a KASI binary", file=sys.stderr)
            return 2
        for key in ("version", "source", "sha256", "target", "flags"):
            if key in metadata:
                print(f"{key}: {metadata[key]}")
        return 0

    if args.command == "tune":
        from .tune import tune as tune_file

        try:
            result = tune_file(
                args.source,
                output=args.output,
                reps=args.reps,
                compiler=args.compiler,
                target=args.target,
                input_path=args.input,
                verbose=args.verbose,
            )
        except RuntimeError as exc:
            print(f"kasi: error: {exc}", file=sys.stderr)
            return 2
        except subprocess.CalledProcessError as exc:
            print(f"kasi: compiler failed (exit {exc.returncode})", file=sys.stderr)
            return 2
        print(f"best: {result.best.name}")
        for name, seconds in result.timings.items():
            print(f"  {name}: {seconds:.4f}s")
        for note in result.notes:
            print(f"note: {note}", file=sys.stderr)
        print(f"native executable: {result.executable}")
        return 0

    if args.command == "types":
        from .explain import json_report, text_report

        analysis = _analysis(args.source, comptime=not args.no_comptime)
        print(
            json_report(analysis.infos)
            if args.json
            else text_report(analysis.source, analysis.infos),
            end="",
        )
        return 0

    if args.command == "explain":
        from .explain import html_report

        analysis = _analysis(args.source, comptime=not args.no_comptime)
        document = html_report(analysis.source, analysis.infos, analysis.warnings)
        if args.output:
            path = args.output.resolve()
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(document, encoding="utf-8")
            print(f"speed map: {path}")
        else:
            print(document, end="")
        return 0

    if args.command == "lint":
        analysis = _analysis(args.source, comptime=not args.no_comptime)
        for diagnostic in analysis.diagnostics:
            print(diagnostic)
        return 1 if analysis.diagnostics else 0

    if args.command == "transpile":
        from .codegen import CodeGen

        analysis = _analysis(args.source, comptime=not args.no_comptime)
        code = CodeGen(
            analysis.funcs, analysis.warnings, analysis.inferencer,
            transpile=True, source_text=analysis.source,
            modules=analysis.modules,
        ).generate(analysis.tree)
        if args.output:
            path = args.output.resolve()
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(code, encoding="utf-8")
            print(f"C source: {path}")
        else:
            print(code, end="")
        return 0

    profile = None
    if args.profile:
        from .profile import Profile

        try:
            profile = Profile.load(args.profile)
        except (OSError, ValueError) as exc:
            print(f"kasi: error: {exc}", file=sys.stderr)
            return 2

    try:
        if args.train is not None:
            result = train_profile(
                args.source,
                output=args.output,
                input_path=(Path(args.train) if args.train else None),
                compiler=args.compiler,
                opt=args.O,
                target=args.target,
            )
        else:
            result = _compile(
                args.source,
                output=args.output,
                emit_c=args.emit_c,
                opt=args.O,
                compiler=args.compiler,
                emit_llvm=args.emit_llvm,
                target=args.target,
                verbose=args.verbose,
                guards=args.guards,
                profile=profile,
                deterministic=args.deterministic,
                arena_size=args.arena_size,
                emit_lib=args.emit_lib,
                repro=args.repro,
                extra_flags=[f"-D{item}" for item in args.define],
                comptime=not args.no_comptime,
                include_dirs=args.include_dir,
                parallel=not args.no_parallel,
            )
    except RuntimeError as exc:
        print(f"kasi: error: {exc}", file=sys.stderr)
        return 2
    except subprocess.CalledProcessError as exc:
        print(f"kasi: compiler failed (exit {exc.returncode})", file=sys.stderr)
        return 2

    if args.explain:
        from .explain import html_report

        path = args.explain.resolve()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            html_report(Path(args.source).read_text(encoding="utf-8"), result.infos, result.warnings),
            encoding="utf-8",
        )
        print(f"speed map: {path}")

    if not args.quiet:
        if args.Wall:
            for diagnostic in result.diagnostics:
                print(diagnostic, file=sys.stderr)
        for warning in result.warnings:
            print(f"warning: {warning}", file=sys.stderr)
        if result.folded:
            print(f"comptime: folded {result.folded} constant expression(s)")
        if result.comptime_calls:
            print(f"comptime: inlined {result.comptime_calls} call(s)")
        if result.profile:
            print(f"type profile: {result.profile}")
        if result.launcher:
            print(f"launcher: {result.launcher}")
        print(f"native executable: {result.executable}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
