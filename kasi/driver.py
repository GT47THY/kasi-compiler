"""Pipeline driver: parse -> infer -> emit C -> native compile.

Also hosts the analysis helpers used by ``kasi types``, ``kasi explain``,
``kasi lint`` and ``kasi transpile`` so every subcommand sees exactly the same
types as the compiler.
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from .codegen import CodeGen
from .infer import Inferencer
from .modules import ModuleInfo, resolve_modules
from .version import __version__

RUNTIME_DIR = Path(__file__).parent / "runtime"
META_MARKER = "KASI_META:"


def _normalize_target(target: Optional[str]) -> Optional[str]:
    """Accept familiar Rust-style triples and map them to Zig's names."""
    if not target:
        return None
    aliases = {
        "wasm32-unknown-unknown": "wasm32-freestanding",
        "wasm32-unknown-wasi": "wasm32-wasi",
        "thumbv6m-none-eabi": "thumb-freestanding",
        "thumbv7m-none-eabi": "thumb-freestanding",
        "thumbv7em-none-eabi": "thumb-freestanding",
        "x86_64-unknown-linux-musl": "x86_64-linux-musl",
        "x86_64-unknown-linux-gnu": "x86_64-linux-gnu",
        "aarch64-unknown-linux-musl": "aarch64-linux-musl",
        "aarch64-apple-darwin": "aarch64-macos",
        "x86_64-apple-darwin": "x86_64-macos",
        "x86_64-pc-windows-gnu": "x86_64-windows-gnu",
    }
    return aliases.get(target.lower(), target)


def _is_windows_target(target: Optional[str]) -> bool:
    if target:
        lowered = target.lower()
        return "windows" in lowered or ("mingw" in lowered and "linux" not in lowered)
    return os.name == "nt"


def _needs_libc(target: Optional[str]) -> bool:
    if target:
        lowered = target.lower()
        if "wasi" in lowered:
            return True
        if "wasm" in lowered or "thumb" in lowered or "freestanding" in lowered or "none-eabi" in lowered:
            return False
        return not _is_windows_target(target) and "linux" not in lowered
    return os.name != "nt" and sys.platform == "darwin"


def _supports_posix_threads(target: Optional[str]) -> bool:
    """Whether a POSIX pthread runtime can be linked for this target."""
    if target:
        lowered = target.lower()
        if (
            "windows" in lowered
            or "wasm" in lowered
            or "wasi" in lowered
            or "freestanding" in lowered
            or "thumb" in lowered
            or "none-eabi" in lowered
        ):
            return False
        return True
    return os.name != "nt"


def _launcher_path(executable: Path, windows: bool) -> Path:
    suffix = ".bat" if windows else ".sh"
    if executable.suffix:
        return executable.with_suffix(suffix)
    return executable.with_name(executable.name + suffix)


def _write_launcher(path: Path, binary_name: str, windows: bool, target: Optional[str] = None) -> None:
    wasm = bool(target and "wasm" in target.lower())
    if windows:
        if wasm:
            text = (
                "@echo off\r\n"
                "for %%R in (wasmtime wasmer wasmedge) do if exist \"%%~$PATH:R\" (\r\n"
                f'  "%%~$PATH:R" "%~dp0{binary_name}" %*\r\n'
                "  exit /b %ERRORLEVEL%\r\n"
                ")\r\n"
                "echo kasi: no WASM runtime found ^(install wasmtime^) 1>&2\r\n"
                "exit /b 1\r\n"
            )
        else:
            text = (
                "@echo off\r\n"
                f'"%~dp0{binary_name}" %*\r\n'
                "exit /b %ERRORLEVEL%\r\n"
            )
    else:
        if wasm:
            text = (
                "#!/bin/sh\n"
                "for runner in wasmtime wasmer wasmedge; do\n"
                '  if command -v "$runner" >/dev/null 2>&1; then\n'
                f'    exec "$runner" "$(dirname "$0")/{binary_name}" "$@"\n'
                "  fi\n"
                "done\n"
                'echo "kasi: no WASM runtime found (install wasmtime)" >&2\n'
                "exit 1\n"
            )
        else:
            text = (
                "#!/bin/sh\n"
                f'exec "$(dirname "$0")/{binary_name}" "$@"\n'
            )
    path.write_text(text, encoding="utf-8")
    if not windows:
        path.chmod(0o755)


@dataclass
class CompileResult:
    executable: Path
    c_source: Path
    warnings: list[str] = field(default_factory=list)
    command: list[str] = field(default_factory=list)
    launcher: Optional[Path] = None
    diagnostics: list = field(default_factory=list)
    infos: list = field(default_factory=list)
    folded: int = 0
    comptime_calls: int = 0
    profile: Optional[Path] = None


@dataclass
class Analysis:
    source: str
    path: Path
    tree: ast.Module
    inferencer: Inferencer
    funcs: dict
    infos: list
    diagnostics: list
    warnings: list[str]
    folded: int
    comptime_calls: int
    modules: dict[str, ModuleInfo] = field(default_factory=dict)


def analyze_source(
    source: Path | str,
    *,
    comptime: bool = True,
    profile=None,
) -> Analysis:
    """Parse, fold constants, execute comptime code, then infer all types."""
    from .comptime import fold, run_comptime
    from .diagnostics import check as check_diagnostics

    path = Path(source).resolve()
    text = path.read_text(encoding="utf-8")
    tree = ast.parse(text, filename=str(path))
    modules, merged_defs = resolve_modules(tree, path)
    if merged_defs:
        tree.body.extend(merged_defs)

    folded = fold(tree) if comptime else 0
    if comptime:
        comptime_calls, comptime_warnings = run_comptime(tree)
    else:
        comptime_calls, comptime_warnings = 0, []

    inferencer = Inferencer()
    inferencer.modules = set(modules)
    inferencer.module_attrs = {
        name: set(info.exports) for name, info in modules.items()
    }
    inferencer.module_submodules = {
        name: dict(info.submodules) for name, info in modules.items()
    }
    funcs = inferencer.analyze(tree)
    if profile is not None:
        profile.apply(funcs)

    warnings = list(inferencer.warnings) + comptime_warnings
    infos = sorted(
        inferencer.expr_infos.values(),
        key=lambda info: (info.line, info.col, info.node),
    )
    return Analysis(
        source=text,
        path=path,
        tree=tree,
        inferencer=inferencer,
        funcs=funcs,
        infos=infos,
        diagnostics=check_diagnostics(tree, warnings),
        warnings=warnings,
        folded=folded,
        comptime_calls=comptime_calls,
        modules=modules,
    )


def find_compiler(explicit: Optional[str] = None) -> tuple[str, str]:
    """Return (path, kind) where kind is 'zig' or 'cc'."""
    if explicit:
        path = Path(explicit)
        if path.exists():
            return str(path), "zig" if "zig" in path.name.lower() else "cc"
        found = shutil.which(explicit)
        if found:
            return found, "zig" if "zig" in os.path.basename(found).lower() else "cc"
        raise RuntimeError(f"compiler not found: {explicit}")

    zig = shutil.which("zig")
    if zig:
        return zig, "zig"

    try:
        import ziglang  # type: ignore[import-not-found]

        base = Path(ziglang.__file__).parent
        candidates = list(base.rglob("zig.exe")) + list(base.rglob("zig"))
        if candidates:
            return str(candidates[0]), "zig"
    except ImportError:
        pass

    for name in ("cc", "gcc", "clang"):
        found = shutil.which(name)
        if found:
            return found, "cc"
    raise RuntimeError("no C compiler found")


def _combined_source(c_code: str, directory: Path) -> Path:
    """Write runtime + generated program as one C translation unit.

    This lets the optimizer inline runtime functions into generated code.
    Cross-TU inlining needs LTO, which requires LLVM extensions the pip Zig
    wheel does not ship, so a single TU is the portable way to get it.
    """
    runtime = (RUNTIME_DIR / "kasi_runtime.c").read_text(encoding="utf-8")
    handle = tempfile.NamedTemporaryFile(
        mode="w", suffix=".c", prefix="kasi_all_", delete=False,
        encoding="utf-8", dir=directory,
    )
    handle.write(runtime)
    handle.write("\n/* ---------------- generated program ---------------- */\n")
    handle.write(c_code)
    handle.close()
    return Path(handle.name)


def build_metadata(path: Path, flags: list[str], target: Optional[str], repro: bool) -> str:
    """Return the provenance string embedded in every native binary."""
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    data = {
        "version": __version__,
        "source": path.name if repro else str(path),
        "sha256": digest,
        "target": target or "native",
        "flags": " ".join(flags),
    }
    return META_MARKER + json.dumps(data, separators=(",", ":"))


def read_metadata(binary: Path | str) -> Optional[dict]:
    """Read provenance back out of a compiled KASI binary."""
    data = Path(binary).read_bytes()
    start = data.find(META_MARKER.encode("utf-8"))
    if start < 0:
        return None
    end = data.find(b"\x00", start)
    if end < 0:
        end = len(data)
    payload = data[start:end].decode("utf-8", "replace")[len(META_MARKER):]
    try:
        result = json.loads(payload)
    except json.JSONDecodeError:
        return None
    return result if isinstance(result, dict) else None


def _check_deterministic(analysis: Analysis) -> None:
    dynamic = [info for info in analysis.infos if not info.native]
    if dynamic:
        raise RuntimeError(
            f"deterministic build rejected dynamic fallback at line {dynamic[0].line}"
        )
    if any("dynamic" in w or "degraded" in w for w in analysis.warnings):
        raise RuntimeError("deterministic build rejected a degraded feature")


def _emit_llvm(
    compiler_path: str,
    kind: str,
    c_path: Path,
    ir_path: Path,
    opt: int,
    extra_flags: list[str],
) -> None:
    ir_path.parent.mkdir(parents=True, exist_ok=True)
    if kind == "zig":
        command = [
            compiler_path, "build-exe", str(c_path), "--name",
            f"kasi_ir_{os.getpid()}",
            "-O", {0: "Debug", 1: "ReleaseSafe", 2: "ReleaseSafe", 3: "ReleaseFast"}[opt],
            f"-femit-llvm-ir={ir_path}", "-fno-emit-bin", "-I" + str(RUNTIME_DIR),
            *extra_flags,
        ]
    else:
        command = [
            compiler_path, "-S", "-emit-llvm", f"-O{opt}",
            "-I", str(RUNTIME_DIR), str(c_path), "-o", str(ir_path), *extra_flags,
        ]
    try:
        subprocess.run(command, check=True)
    except subprocess.CalledProcessError:
        raise RuntimeError("LLVM IR not available; use --emit-c") from None
    if not ir_path.exists():
        raise RuntimeError("LLVM IR not available; use --emit-c")


def compile_file(
    source: Path | str,
    output: Optional[Path | str] = None,
    emit_c: Optional[Path | str] = None,
    opt: int = 3,
    compiler: Optional[str] = None,
    emit_llvm: Optional[Path | str] = None,
    target: Optional[str] = None,
    verbose: bool = False,
    *,
    guards: bool = False,
    train: bool = False,
    profile=None,
    deterministic: bool = False,
    arena_size: Optional[int] = None,
    emit_lib: Optional[str] = None,
    repro: bool = False,
    extra_flags: Optional[list[str]] = None,
    comptime: bool = True,
    include_dirs: Optional[list[str]] = None,
    with_metadata: bool = True,
    parallel: bool = True,
) -> CompileResult:
    """Compile normal Python source to a native executable or library."""
    target = _normalize_target(target)
    analysis = analyze_source(source, comptime=comptime, profile=profile)
    if deterministic:
        _check_deterministic(analysis)

    source_path = analysis.path
    output = Path(output) if output else source_path.with_suffix(".exe" if os.name == "nt" else ".out")
    output = output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)

    flags = [f"-O{opt}"]
    if target:
        flags += ["--target", target]
    if guards or train:
        flags.append("--guards" if guards else "--train")
    if deterministic:
        flags.append("--deterministic")
    if arena_size:
        flags.append(f"--arena-size={arena_size}")
    if emit_lib:
        flags.append(f"--emit-lib={emit_lib}")
    if not comptime:
        flags.append("--no-comptime")
    if not parallel:
        flags.append("--no-parallel")
    flags += list(extra_flags or [])
    metadata = build_metadata(source_path, flags, target, repro) if with_metadata else None

    generator = CodeGen(
        analysis.funcs,
        analysis.warnings,
        analysis.inferencer,
        guards=guards,
        train=train,
        library=bool(emit_lib),
        metadata=metadata,
        source_text=analysis.source,
        modules=analysis.modules,
        parallel=parallel,
    )
    c_code = generator.generate(analysis.tree)
    uses_parallel = "k_parallel_for_i64(" in c_code

    if emit_c:
        c_path = Path(emit_c).resolve()
        c_path.parent.mkdir(parents=True, exist_ok=True)
        c_path.write_text(c_code, encoding="utf-8")
    else:
        handle = tempfile.NamedTemporaryFile(
            mode="w", suffix=".c", prefix="kasi_", delete=False, encoding="utf-8"
        )
        c_path = Path(handle.name)
        handle.write(c_code)
        handle.close()

    compiler_path, kind = find_compiler(compiler)
    windows = _is_windows_target(target)
    build_c = _combined_source(c_code, c_path.parent)

    common: list[str] = []
    if uses_parallel and _supports_posix_threads(target):
        common.append("-DKASI_USE_PTHREADS")
        if kind == "zig":
            if not _needs_libc(target):
                common.append("-lc")
            lowered = (target or "").lower()
            if "linux" in lowered or (not target and sys.platform == "linux"):
                common.append("-lpthread")
        else:
            common.append("-pthread")
    if arena_size is not None:
        if arena_size < 4096:
            raise RuntimeError("arena size must be at least 4096 bytes")
        common.append(f"-DKASI_ARENA_BYTES={arena_size}")
    for directory in include_dirs or []:
        # The build runs from a temporary cwd, so relative header paths must
        # be anchored to the caller's directory first.
        common += ["-I" + str(Path(directory).resolve())]
    common += list(extra_flags or [])

    # Zig leaves an intermediate .lib named after --name in its working
    # directory. Build from a scratch cwd so user directories stay clean.
    work_dir = Path(tempfile.mkdtemp(prefix="kasi_build_"))
    try:
        if kind == "zig":
            mode = {0: "Debug", 1: "ReleaseSafe", 2: "ReleaseSafe", 3: "ReleaseFast"}[opt]
            build_name = "kasi_program" if repro else f"kasi_{os.getpid()}_{output.stem}"
            if emit_lib:
                shared = emit_lib in ("shared", "dll", "dylib")
                command = [
                    compiler_path, "build-lib", str(build_c),
                    "--name", build_name, "-O", mode,
                    f"-femit-bin={output}",
                    "-I" + str(RUNTIME_DIR),
                    "-fstrip", "-fomit-frame-pointer", "-fno-stack-protector",
                    "-fno-unwind-tables", "-fno-stack-check",
                ]
                if shared:
                    command.append("-dynamic")
                    if windows:
                        command.append("-DKASI_BUILD_SHARED")
                if not target and not repro:
                    command += ["-mcpu", "native"]
                if target:
                    command += ["-target", target]
                    if (
                        "freestanding" in target.lower()
                        or "none-eabi" in target.lower()
                    ):
                        command.append("-DKASI_FREESTANDING")
                if windows:
                    command.append("-lkernel32")
                elif _needs_libc(target):
                    command.append("-lc")
                command += common
            else:
                command = [
                    compiler_path, "build-exe", str(build_c),
                    "--name", build_name, "-O", mode,
                    f"-femit-bin={output}",
                    "-fentry=main", "-I" + str(RUNTIME_DIR),
                    "-fstrip", "-fomit-frame-pointer", "-fno-stack-protector",
                    "-fno-unwind-tables", "-fno-stack-check",
                ]
                if not target and not repro:
                    command += ["-mcpu", "native"]
                if target:
                    command += ["-target", target]
                    if (
                        "freestanding" in target.lower()
                        or "none-eabi" in target.lower()
                    ):
                        command.append("-DKASI_FREESTANDING")
                if windows:
                    command.append("-lkernel32")
                elif _needs_libc(target):
                    command.append("-lc")
                command += common
            if verbose:
                print("KASI command:", " ".join(command), file=sys.stderr)
            subprocess.run(command, check=True, cwd=work_dir)
            # Zig writes an intermediate static lib next to -femit-bin; it is
            # not part of KASI's output, so remove it from the user's folder.
            (output.parent / f"{build_name}.lib").unlink(missing_ok=True)
            (output.parent / f"{build_name}.a").unlink(missing_ok=True)
        else:
            common_cc = [
                f"-O{opt}", "-std=c11", "-march=native",
                "-fomit-frame-pointer", "-fno-stack-protector",
                "-I", str(RUNTIME_DIR),
            ]
            if repro:
                common_cc.remove("-march=native")
            if emit_lib == "static":
                obj = output.with_suffix(".o")
                command = [
                    compiler_path, *common_cc, "-c", str(build_c), "-o", str(obj),
                    *common,
                ]
                if verbose:
                    print("KASI command:", " ".join(command), file=sys.stderr)
                subprocess.run(command, check=True)
                archiver = shutil.which("ar") or "ar"
                subprocess.run([archiver, "rcs", str(output), str(obj)], check=True)
                obj.unlink(missing_ok=True)
                command = [archiver, "rcs", str(output), str(obj)]
            else:
                command = [
                    compiler_path, *common_cc,
                    *(["-shared", "-fPIC"] if emit_lib else []),
                    str(build_c), "-o", str(output), "-lm", *common,
                ]
                if verbose:
                    print("KASI command:", " ".join(command), file=sys.stderr)
                subprocess.run(command, check=True)
    finally:
        build_c.unlink(missing_ok=True)
        shutil.rmtree(work_dir, ignore_errors=True)

    launcher: Optional[Path] = None
    if not emit_lib:
        launcher = _launcher_path(output, windows)
        _write_launcher(launcher, output.name, windows, target)

    if emit_llvm:
        _emit_llvm(compiler_path, kind, c_path, Path(emit_llvm).resolve(), opt, common)
    if not emit_c and c_path.exists() and not verbose:
        c_path.unlink(missing_ok=True)

    return CompileResult(
        executable=output,
        c_source=c_path if emit_c else Path("<temporary>"),
        warnings=analysis.warnings,
        command=command,
        launcher=launcher,
        diagnostics=analysis.diagnostics,
        infos=analysis.infos,
        folded=analysis.folded,
        comptime_calls=analysis.comptime_calls,
    )


def train_profile(
    source: Path | str,
    output: Optional[Path | str] = None,
    input_path: Optional[Path | str] = None,
    compiler: Optional[str] = None,
    opt: int = 3,
    target: Optional[str] = None,
) -> CompileResult:
    """Build an instrumented binary, run it, then compile with its type profile."""
    from .profile import Profile

    target = _normalize_target(target)
    source_path = Path(source).resolve()
    output = Path(output) if output else source_path.with_suffix(".exe")
    output = output.resolve()
    # A stable path beside the output is less likely to trip Application
    # Control than a fresh temporary directory on every training run.
    instrumented = output.with_name(f"{output.stem}_train.exe")
    try:
        compile_file(
            source_path,
            output=instrumented,
            opt=opt,
            compiler=compiler,
            target=target,
            train=True,
            with_metadata=False,
        )
        if input_path is not None:
            stdin_data = Path(input_path).read_bytes()
        else:
            stdin_data = b""
        try:
            completed = subprocess.run(
                [str(instrumented)], input=stdin_data, capture_output=True,
                timeout=60, check=False,
            )
        except OSError as exc:
            raise RuntimeError(f"native run unavailable: {exc}") from None
        if completed.returncode == 4551 or "Device Guard" in completed.stderr.decode("utf-8", "replace"):
            raise RuntimeError("native run blocked by Device Guard policy")
        profile = Profile.parse_events(completed.stderr.decode("utf-8", "replace"))
        profile_path = output.with_suffix(".kprofile")
        profile.save(profile_path)
        result = compile_file(
            source_path,
            output=output,
            opt=opt,
            compiler=compiler,
            target=target,
            profile=profile,
        )
        result.profile = profile_path
        return result
    finally:
        instrumented.unlink(missing_ok=True)
