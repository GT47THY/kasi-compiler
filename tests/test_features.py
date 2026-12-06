from __future__ import annotations

import ast
import os
import subprocess
import uuid
from pathlib import Path

import pytest

from kasi.codegen import CodeGen
from kasi.driver import (
    analyze_source,
    compile_file,
    find_compiler,
    read_metadata,
)
from kasi.explain import html_report, json_report, text_report
from kasi.infer import Inferencer
from kasi.ktypes import FLOAT, INT
from kasi.profile import Profile
from kasi.version import __version__


def generate(source: str, **kwargs) -> tuple[str, Inferencer]:
    from kasi.comptime import fold, run_comptime

    tree = ast.parse(source)
    fold(tree)
    run_comptime(tree)
    inf = Inferencer()
    funcs = inf.analyze(tree)
    return CodeGen(funcs, inf.warnings, inf, **kwargs).generate(tree), inf


def _has_compiler() -> bool:
    try:
        find_compiler()
        return True
    except RuntimeError:
        return False


def _compile_and_run(
    source: str,
    tmp_path: Path,
    name: str,
    files: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    if not _has_compiler():
        pytest.skip("no C compiler installed")
    if os.environ.get("KASI_SKIP_NATIVE_RUN") == "1":
        pytest.skip("KASI_SKIP_NATIVE_RUN is set")
    for relative, text in (files or {}).items():
        helper = tmp_path / relative
        helper.parent.mkdir(parents=True, exist_ok=True)
        helper.write_text(text, encoding="utf-8")
    path = tmp_path / f"{name}.py"
    path.write_text(source, encoding="utf-8")
    blocked: object = "unknown"
    for _ in range(6):
        output = tmp_path / f"{name}_{uuid.uuid4().hex[:8]}.exe"
        compile_file(path, output=output)
        try:
            completed = subprocess.run(
                [str(output)], capture_output=True, text=True, timeout=30, check=False
            )
        except OSError as exc:
            blocked = exc
            continue
        if completed.returncode == 4551 or "Device Guard" in completed.stderr:
            blocked = completed.stderr.strip()
            continue
        return completed
    pytest.skip(f"native execution unavailable: {blocked}")


def test_explain_records_type_and_rule(tmp_path: Path) -> None:
    source = tmp_path / "sample.py"
    source.write_text("def add(a, b):\n    return a + b\n\nprint(add(2, 3))\n", encoding="utf-8")
    analysis = analyze_source(source)
    assert any(info.reason == "literal" for info in analysis.infos)
    assert any(
        info.node == "BinOp" and info.type == "int" and info.native
        for info in analysis.infos
    )
    assert all(info.line >= 1 for info in analysis.infos)


def test_explain_reports_are_renderable() -> None:
    from kasi.explain import ExprInfo

    infos = [
        ExprInfo(
            line=1, col=4, type="int", native=True,
            reason="literal", node="Constant",
        )
    ]
    assert "int" in text_report("x = 1", infos)
    assert "literal" in json_report(infos)
    assert "#0f1419" in html_report("x = 1", infos, [])


def test_comptime_folds_constant_expressions() -> None:
    code, _ = generate("x = 2 + 3 * 4\nprint(x)\n")
    assert "((int64_t)(14))" in code


def test_comptime_decorator_inlines_call() -> None:
    source = (
        "@kasi.comptime\n"
        "def square(n):\n    return n * n\n\n"
        "x = square(7)\nprint(x)\n"
    )
    code, inf = generate(source)
    assert "((int64_t)(49))" in code
    assert "square" not in inf.funcs


def test_comptime_can_be_disabled() -> None:
    source = _write("x = 2 + 3\nprint(x)\n")
    assert analyze_source(source).folded > 0
    assert analyze_source(source, comptime=False).folded == 0


def test_diagnostics_catch_division_by_zero() -> None:
    analysis = analyze_source(_write("x = 1 // 0\n"))
    assert any(d.code == "KASI001" for d in analysis.diagnostics)


def test_diagnostics_catch_int_overflow() -> None:
    analysis = analyze_source(_write("x = 99999999999999999999999\n"))
    assert any(d.code == "KASI002" for d in analysis.diagnostics)


def _write(text: str) -> Path:
    import tempfile

    handle = Path(tempfile.mkdtemp(prefix="kasi_test_")) / "source.py"
    handle.write_text(text, encoding="utf-8")
    return handle


def test_diagnostics_catch_unreachable_statement() -> None:
    analysis = analyze_source(_write("def f():\n    return 1\n    print(2)\n"))
    assert any(d.code == "KASI004" for d in analysis.diagnostics)


def test_profile_applies_observed_types() -> None:
    inf = Inferencer()
    funcs = inf.analyze(ast.parse("def f(x):\n    return x\n\nprint(f(1))\n"))
    assert inf.funcs["f"].params[0][1] == INT
    profile = Profile(observed={"f.0": ["float"]})
    assert profile.apply(funcs) == 1
    assert funcs["f"].params[0][1] == FLOAT
    assert Profile.parse_events("KASI_TYPE:f:0:float\n").observed == {"f.0": ["float"]}


def test_guards_emit_boxed_fallback_and_fast_path() -> None:
    code, _ = generate("def f(x):\n    return x + 1\n\nprint(f(2))\n", guards=True)
    assert "f__guard(" in code
    assert "f__dyn(" in code
    assert "k_arg(argc, argv, 0).tag == K_INT" in code
    assert "k_from_int64(" in code


def test_train_emits_profile_events() -> None:
    code, _ = generate("def f(x):\n    return x + 1\n\nprint(f(2))\n", train=True)
    assert 'k_profile_event("f", 0,' in code
    assert "f__guard(k_none()" in code


def test_native_decorator_emits_extern_declaration() -> None:
    source = (
        '@kasi.native("mymath.h")\n'
        "def twice(x: int) -> int:\n    return 0\n\n"
        "print(twice(3))\n"
    )
    code, inf = generate(source)
    assert '#include "mymath.h"' in code
    assert inf.funcs["twice"].is_native
    assert inf.funcs["twice"].params[0][1] == INT
    assert "k_print_int(twice(((int64_t)(3))))" in code


def test_library_output_has_exported_init_and_no_main() -> None:
    code, _ = generate("def f(x):\n    return x\n", library=True)
    assert "int main" not in code
    assert "KASI_EXPORT void kasi_init(void)" in code
    assert "KASI_EXPORT KValue f(" in code


def test_transpile_includes_source_comments() -> None:
    code, _ = generate("x = 1\nprint(x)\n", transpile=True, source_text="x = 1\nprint(x)\n")
    assert "/* line 1: x = 1 */" in code
    assert "/* line 2: print(x) */" in code


@pytest.mark.skipif(not _has_compiler(), reason="no C compiler installed")
def test_metadata_round_trip(tmp_path: Path) -> None:
    source = tmp_path / "meta.py"
    source.write_text("print(1)\n", encoding="utf-8")
    binary = tmp_path / "meta.exe"
    result = compile_file(source, output=binary)
    metadata = read_metadata(binary)
    assert metadata is not None
    assert metadata["version"] == __version__
    assert "sha256" in metadata
    assert result.folded >= 0


@pytest.mark.skipif(not _has_compiler(), reason="no C compiler installed")
def test_repro_uses_source_basename(tmp_path: Path) -> None:
    source = tmp_path / "repro.py"
    source.write_text("print(1)\n", encoding="utf-8")
    compile_file(source, output=tmp_path / "repro.exe", repro=True)
    metadata = read_metadata(tmp_path / "repro.exe")
    assert metadata["source"] == "repro.py"


@pytest.mark.skipif(not _has_compiler(), reason="no C compiler installed")
def test_deterministic_rejects_dynamic_fallback(tmp_path: Path) -> None:
    source = tmp_path / "dynamic.py"
    source.write_text("import os\nprint(1)\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="deterministic build rejected"):
        compile_file(source, output=tmp_path / "out.exe", deterministic=True)


@pytest.mark.skipif(not _has_compiler(), reason="no C compiler installed")
def test_arena_size_is_forwarded(tmp_path: Path) -> None:
    source = tmp_path / "arena.py"
    source.write_text("print(1)\n", encoding="utf-8")
    result = compile_file(source, output=tmp_path / "arena.exe", arena_size=1024 * 1024)
    assert any("KASI_ARENA_BYTES" in flag for flag in result.command)
    with pytest.raises(RuntimeError, match="arena size"):
        compile_file(source, output=tmp_path / "tiny.exe", arena_size=8)


@pytest.mark.skipif(not _has_compiler(), reason="no C compiler installed")
def test_wasm_target_writes_wasm_launcher(tmp_path: Path) -> None:
    _, kind = find_compiler()
    if kind != "zig":
        pytest.skip("Zig required for WASM")
    source = tmp_path / "wasm.py"
    source.write_text("print(1)\n", encoding="utf-8")
    result = compile_file(source, output=tmp_path / "app.wasm", target="wasm32-wasi")
    assert result.executable.exists()
    assert result.launcher is not None
    assert "wasmtime" in result.launcher.read_text(encoding="utf-8")


def test_tune_picks_fastest_variant(monkeypatch, tmp_path: Path) -> None:
    from kasi import tune as tune_module

    source = tmp_path / "tune.py"
    source.write_text("print(1)\n", encoding="utf-8")
    monkeypatch.setattr(
        tune_module,
        "compile_file",
        lambda source, output, **kwargs: _touch_binary(output),
    )
    timings = {"slow": 0.5, "fast": 0.1}
    monkeypatch.setattr(
        tune_module,
        "_measure",
        lambda exe, reps, args, stdin=b"": (timings[exe.stem], None),
    )
    variants = [
        tune_module.Variant("slow", 1),
        tune_module.Variant("fast", 3),
    ]
    result = tune_module.tune(source, output=tmp_path / "best.exe", variants=variants)
    assert result.best.name == "fast"
    assert result.executable.exists()
    assert result.launcher is not None


def _touch_binary(path: Path):
    from types import SimpleNamespace

    path.write_bytes(b"MZ")
    return SimpleNamespace(executable=Path(path), warnings=[], command=[])


def test_exceptions_emit_runtime_state_machine() -> None:
    source = (
        'try:\n    raise ValueError("boom")\n'
        "except ValueError as e:\n    print(e)\n"
        'else:\n    print("ok")\n'
        'finally:\n    print("done")\n'
    )
    code, inf = generate(source)
    assert 'k_raise_value("ValueError"' in code
    assert 'k_exc_matches("ValueError")' in code
    assert "k_clear_exception();" in code
    assert not any("degraded" in message for message in inf.warnings)


def test_bare_raise_restores_saved_exception() -> None:
    source = (
        "try:\n"
        '    raise ValueError("inner")\n'
        "except ValueError:\n"
        "    raise\n"
    )
    code, _ = generate(source)
    assert "k_restore_exception(k_saved_exc_" in code


def test_with_emits_context_manager_protocol() -> None:
    source = (
        "class Manager:\n"
        "    def __enter__(self):\n        return 1\n"
        "    def __exit__(self, t, v, tb):\n        return False\n"
        "with Manager() as value:\n    print(value)\n"
    )
    code, inf = generate(source)
    assert "k_with_enter(" in code
    assert "k_with_exit(" in code
    assert not any("with-statements are degraded" in m for m in inf.warnings)


def test_division_uses_checked_runtime_helper() -> None:
    code, _ = generate("def f(a, b):\n    return a / b\n\nprint(f(6, 3))\n")
    assert "k_div_f64(" in code


def test_native_exceptions_with_reraise(tmp_path: Path) -> None:
    source = (
        "def risky():\n"
        "    try:\n"
        '        raise ValueError("bad")\n'
        "    except ValueError as e:\n"
        '        print("inner", e)\n'
        "        raise\n"
        '    finally:\n        print("cleanup")\n'
        "\n"
        "try:\n"
        "    risky()\n"
        "except ValueError as e:\n"
        '    print("outer", e)\n'
        'else:\n    print("not reached")\n'
        'finally:\n    print("done")\n'
    )
    completed = _compile_and_run(source, tmp_path, "reraise")
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout == "inner bad\ncleanup\nouter bad\ndone\n"


def test_native_memoized_recursion(tmp_path: Path) -> None:
    result = _compile_and_run(
        "def fib(n):\n"
        "    if n < 2:\n        return n\n"
        "    return fib(n - 1) + fib(n - 2)\n"
        "print(fib(30))\n"
        "print(fib(30))\n",
        tmp_path,
        "memo_fib",
    )
    assert result.returncode == 0
    assert result.stdout == "832040\n832040\n"


def test_native_parallel_reduction_matches_python(tmp_path: Path) -> None:
    result = _compile_and_run(
        "total = 0\n"
        "for i in range(1000000):\n    total += i\n"
        "print(total)\n",
        tmp_path,
        "parallel_reduction",
    )
    assert result.returncode == 0
    assert result.stdout == "499999500000\n"


def test_native_parallel_reduction_inside_function(tmp_path: Path) -> None:
    result = _compile_and_run(
        "def total_loop():\n"
        "    total = 0\n"
        "    for i in range(1000000):\n        total += i * 2\n"
        "    return total\n"
        "print(total_loop())\n",
        tmp_path,
        "parallel_function_reduction",
    )
    assert result.returncode == 0
    assert result.stdout == "999999000000\n"


def test_native_zero_division_is_catchable(tmp_path: Path) -> None:
    source = (
        "try:\n"
        "    x = 1 // 0\n"
        "except ZeroDivisionError:\n"
        '    print("caught")\n'
    )
    completed = _compile_and_run(source, tmp_path, "zero")
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout == "caught\n"


def test_native_with_suppression_and_cleanup(tmp_path: Path) -> None:
    source = (
        "class Manager:\n"
        "    def __enter__(self):\n"
        '        print("enter")\n'
        "        return 42\n"
        "    def __exit__(self, t, v, tb):\n"
        '        print("exit")\n'
        "        return False\n"
        "\n"
        "class Quiet:\n"
        "    def __enter__(self):\n        return 1\n"
        "    def __exit__(self, t, v, tb):\n"
        '        print("suppressed")\n'
        "        return True\n"
        "\n"
        "with Manager() as value:\n    print(value)\n"
        "try:\n"
        "    with Quiet():\n"
        '        raise ValueError("x")\n'
        "except ValueError:\n"
        '    print("wrong")\n'
        'print("after")\n'
    )
    completed = _compile_and_run(source, tmp_path, "with")
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout == "enter\n42\nexit\nsuppressed\nafter\n"


def test_native_finally_runs_on_return(tmp_path: Path) -> None:
    source = (
        "def f():\n"
        "    try:\n        return 1\n"
        '    finally:\n        print("finally")\n'
        "\n"
        "print(f())\n"
    )
    completed = _compile_and_run(source, tmp_path, "finally")
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout == "finally\n1\n"


def test_native_uncaught_exception_reports(tmp_path: Path) -> None:
    completed = _compile_and_run('raise ValueError("boom")\n', tmp_path, "uncaught")
    assert completed.returncode != 0
    assert "KASI uncaught ValueError: boom" in completed.stderr


def test_inheritance_emits_registration_and_super() -> None:
    source = (
        "class A:\n"
        "    def label(self):\n        return 'A'\n"
        "class B(A):\n"
        "    def label(self):\n        return 'B+' + super().label()\n"
        "\n"
        "b = B()\n"
        "print(b.label())\n"
        "print(isinstance(b, B), isinstance(b, A), issubclass(B, A))\n"
    )
    code, inf = generate(source)
    assert 'k_register_class("B", 1, "A")' in code
    assert 'k_register_class("ZeroDivisionError", 1, "ArithmeticError")' in code
    assert 'k_super(' in code
    assert 'k_is_instance(' in code
    assert 'k_is_subclass(' in code
    assert not any("degraded" in message for message in inf.warnings)


def test_native_inheritance_super_and_isinstance(tmp_path: Path) -> None:
    source = (
        "class A:\n"
        "    def __init__(self, n):\n        self.n = n\n"
        "    def label(self):\n        return 'A'\n"
        "class B(A):\n"
        "    def label(self):\n        return 'B+' + super().label()\n"
        "\n"
        "b = B(7)\n"
        "print(b.n)\n"
        "print(b.label())\n"
        "print(isinstance(b, B), isinstance(b, A), issubclass(B, A))\n"
    )
    completed = _compile_and_run(source, tmp_path, "inherit")
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout == "7\nB+A\nTrue True True\n"


def test_native_exception_subclass_is_caught_by_parent(tmp_path: Path) -> None:
    source = (
        "class MyError(ValueError):\n    pass\n"
        "try:\n    raise MyError('bad')\n"
        "except ValueError as e:\n    print('caught', e)\n"
    )
    completed = _compile_and_run(source, tmp_path, "excsub")
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout == "caught bad\n"


def test_general_decorators_emit_function_values() -> None:
    source = (
        "def deco(fn):\n"
        "    def wrapper(*args, **kwargs):\n"
        "        return fn(*args, **kwargs)\n"
        "    return wrapper\n"
        "\n"
        "@deco\n"
        "def add(a, b):\n    return a + b\n"
        "\n"
        "print(add(2, 3))\n"
    )
    code, inf = generate(source)
    assert "g_kasi_func_add" in code
    assert "k_function_new(" in code
    assert "k_call_function_value(" in code
    assert inf.funcs["deco.wrapper"].free_vars == ["fn"]


def test_native_decorator_with_closure(tmp_path: Path) -> None:
    source = (
        "def tag(name):\n"
        "    def deco(fn):\n"
        "        def wrapper(*args):\n"
        "            print(name)\n"
        "            return fn(*args)\n"
        "        return wrapper\n"
        "    return deco\n"
        "\n"
        "@tag('hello')\n"
        "def inc(x):\n    return x + 1\n"
        "\n"
        "print(inc(2))\n"
    )
    completed = _compile_and_run(source, tmp_path, "deco")
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout == "hello\n3\n"


def test_native_decorated_method(tmp_path: Path) -> None:
    source = (
        "def loud(fn):\n"
        "    def wrapper(*args):\n"
        "        print('call')\n"
        "        return fn(*args)\n"
        "    return wrapper\n"
        "\n"
        "class A:\n"
        "    @loud\n"
        "    def hi(self):\n        return 7\n"
        "\n"
        "print(A().hi())\n"
    )
    completed = _compile_and_run(source, tmp_path, "methoddeco")
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout == "call\n7\n"


def test_native_function_as_value(tmp_path: Path) -> None:
    source = (
        "def add(a, b):\n    return a + b\n"
        "f = add\n"
        "print(f(4, 5))\n"
    )
    completed = _compile_and_run(source, tmp_path, "funcval")
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout == "9\n"


def test_local_imports_emit_module_attributes(tmp_path: Path) -> None:
    util = (
        "PI = 3\n"
        "\n"
        "def add(a, b):\n    return a + b\n"
        "\n"
        "def greet(name):\n    return 'hi ' + name\n"
    )
    source = (
        "import util\n"
        "from util import add, PI\n"
        "\n"
        "print(util.add(2, 3))\n"
        "print(add(4, 5))\n"
        "print(util.PI, PI)\n"
        "print(util.greet('bob'))\n"
    )
    path = tmp_path / "importer.py"
    path.write_text(source, encoding="utf-8")
    (tmp_path / "util.py").write_text(util, encoding="utf-8")
    analysis = analyze_source(path)
    assert "util" in analysis.modules
    assert not any("import" in warning and "dynamic" in warning for warning in analysis.warnings)
    code = CodeGen(
        analysis.funcs, analysis.warnings, analysis.inferencer,
        modules=analysis.modules,
    ).generate(analysis.tree)
    assert 'k_module_set_attr(k_module_new("util"), "add", ' in code
    assert 'k_module_set_attr(k_module_new("util"), "PI", ' in code

    completed = _compile_and_run(source, tmp_path, "importer", {"util.py": util})
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout == "5\n9\n3 3\nhi bob\n"


def test_native_dotted_module_import(tmp_path: Path) -> None:
    files = {
        "pkg/__init__.py": "NAME = 'pkg'\n\npackage_count = 1\n",
        "pkg/child.py": "def add(a, b):\n    return a + b\n",
    }
    source = (
        "import pkg.child\n"
        "from pkg.child import add\n"
        "\n"
        "print(pkg.child.add(2, 3))\n"
        "print(add(4, 5))\n"
        "print(pkg.NAME)\n"
    )
    path = tmp_path / "dotted.py"
    path.write_text(source, encoding="utf-8")
    for relative, text in files.items():
        helper = tmp_path / relative
        helper.parent.mkdir(parents=True, exist_ok=True)
        helper.write_text(text, encoding="utf-8")
    analysis = analyze_source(path)
    assert {"pkg", "pkg.child"} <= set(analysis.modules)
    assert "child" in analysis.modules["pkg"].exports

    completed = _compile_and_run(source, tmp_path, "dotted", files)
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout == "5\n9\npkg\n"


def test_native_generator_for_and_next(tmp_path: Path) -> None:
    source = (
        "def counter(n):\n"
        "    i = 0\n"
        "    while i < n:\n"
        "        yield i\n"
        "        i += 1\n"
        "\n"
        "for x in counter(3):\n"
        "    print(x)\n"
        "g = counter(2)\n"
        "print(next(g), next(g))\n"
        "try:\n"
        "    next(g)\n"
        "except StopIteration:\n"
        "    print('done')\n"
    )
    completed = _compile_and_run(source, tmp_path, "genfor")
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout == "0\n1\n2\n0 1\ndone\n"


def test_native_generator_yield_from(tmp_path: Path) -> None:
    source = (
        "def counter(n):\n"
        "    i = 0\n"
        "    while i < n:\n"
        "        yield i\n"
        "        i += 1\n"
        "\n"
        "def chain():\n"
        "    yield from counter(2)\n"
        "    yield 9\n"
        "\n"
        "for x in chain():\n"
        "    print(x)\n"
    )
    completed = _compile_and_run(source, tmp_path, "genfrom")
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout == "0\n1\n9\n"


def test_native_generator_function_value(tmp_path: Path) -> None:
    source = (
        "def counter(n):\n"
        "    yield n\n"
        "    yield n + 1\n"
        "\n"
        "f = counter\n"
        "g = f(5)\n"
        "print(next(g), next(g))\n"
    )
    completed = _compile_and_run(source, tmp_path, "genvalue")
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout == "5 6\n"


def test_native_generator_method(tmp_path: Path) -> None:
    source = (
        "class A:\n"
        "    def nums(self, n):\n"
        "        i = 0\n"
        "        while i < n:\n"
        "            yield i\n"
        "            i += 1\n"
        "\n"
        "for x in A().nums(3):\n"
        "    print(x)\n"
    )
    completed = _compile_and_run(source, tmp_path, "genmethod")
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout == "0\n1\n2\n"


def test_native_nested_generator(tmp_path: Path) -> None:
    source = (
        "def outer(n):\n"
        "    def inner():\n"
        "        yield n\n"
        "        yield n + 1\n"
        "    return inner\n"
        "\n"
        "g = outer(5)()\n"
        "print(next(g), next(g))\n"
    )
    completed = _compile_and_run(source, tmp_path, "gennested")
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout == "5 6\n"


def test_native_async_await_run(tmp_path: Path) -> None:
    source = (
        "async def add(a, b):\n"
        "    return a + b\n"
        "\n"
        "async def total(n):\n"
        "    s = 0\n"
        "    for i in range(n):\n"
        "        s = await add(s, i)\n"
        "    return s\n"
        "\n"
        "print(run(total(4)))\n"
    )
    completed = _compile_and_run(source, tmp_path, "asyncawait")
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout == "6\n"


def test_native_builtin_list_and_str_methods(tmp_path: Path) -> None:
    source = (
        "xs = [3, 1, 2]\n"
        "xs.append(4)\n"
        "xs.sort()\n"
        "xs.reverse()\n"
        "print(xs, xs.pop(), xs.index(2), xs.count(1))\n"
        "text = '  Hello World  '\n"
        "print(text.strip().lower().split())\n"
        "print('-'.join(['a', 'b']), 'abc'.upper(), 'abc'.startswith('a'))\n"
        "d = {'a': 1}\n"
        "d.setdefault('b', 2)\n"
        "print(d.get('b'), d.keys(), d.values())\n"
    )
    completed = _compile_and_run(source, tmp_path, "methods")
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout == "[4, 3, 2] 1 2 0\n['hello', 'world']\na-b ABC True\n2 ['a', 'b'] [1, 2]\n"


def test_native_builtins_and_slicing(tmp_path: Path) -> None:
    source = (
        "xs = [1, 2, 3, 4, 5]\n"
        "print(min(xs), max(xs), sum(xs), sorted(xs, reverse=True))\n"
        "print(any(xs), all(xs), list(reversed(xs)))\n"
        "print(xs[1:4], xs[::-1], xs[-1], xs[-3:])\n"
        "print(abs(-7), round(2.6), divmod(7, 2), chr(65), ord('A'), repr('x'))\n"
    )
    completed = _compile_and_run(source, tmp_path, "builtins")
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout == (
        "1 5 15 [5, 4, 3, 2, 1]\n"
        "True True [5, 4, 3, 2, 1]\n"
        "[2, 3, 4] [5, 4, 3, 2, 1] 5 [3, 4, 5]\n"
        "7 3 [3, 1] A 65 'x'\n"
    )


def test_native_global_nonlocal_walrus_assert(tmp_path: Path) -> None:
    source = (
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
    )
    completed = _compile_and_run(source, tmp_path, "scope")
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout == "2 7\n"


def test_native_math_json_modules(tmp_path: Path) -> None:
    source = (
        "import math\n"
        "import json\n"
        "from math import sqrt, pi\n"
        "print(math.floor(3.9), math.ceil(3.1), round(sqrt(16)))\n"
        "print(math.gcd(12, 18), math.factorial(5))\n"
        "print(round(pi, 2))\n"
        "text = json.dumps({'a': [1, 2], 'b': True})\n"
        "data = json.loads(text)\n"
        "print(data['a'][1], data['b'])\n"
    )
    completed = _compile_and_run(source, tmp_path, "native_modules")
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout == "3 4 4\n6 120\n3.14\n2 True\n"
