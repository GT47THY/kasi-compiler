from __future__ import annotations

import ast
import os
import subprocess
from pathlib import Path

import pytest

from kasi.codegen import CodeGen
from kasi.driver import compile_file, find_compiler
from kasi.infer import Inferencer
from kasi.ktypes import INT, STR

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"
EXAMPLE_NAMES = ("fib.py", "lists.py", "dynamic.py", "features.py", "objects.py")


def generate(source: str) -> tuple[str, Inferencer]:
    tree = ast.parse(source)
    inf = Inferencer()
    funcs = inf.analyze(tree)
    return CodeGen(funcs, inf.warnings, inf).generate(tree), inf


def test_infers_parameters_from_call_sites() -> None:
    _, inf = generate("def add(a, b):\n    return a + b\n\nprint(add(2, 3))\n")
    assert [ty for _, ty in inf.funcs["add"].params] == [INT, INT]
    assert inf.funcs["add"].ret == INT


def test_infers_string_specialization() -> None:
    _, inf = generate('def greet(name):\n    return "Hi " + name\n\nprint(greet("Mike"))\n')
    assert inf.funcs["greet"].params[0][1] == STR
    assert inf.funcs["greet"].ret == STR


def test_generated_code_uses_native_types() -> None:
    code, _ = generate("def f(x):\n    return x + 1\n\nprint(f(1))\n")
    assert "int64_t f(int64_t x)" in code
    assert "k_add(" not in code


def test_pure_functions_skip_redundant_exception_checks() -> None:
    code, _ = generate(
        "def fib(n):\n"
        "    if n < 2:\n        return n\n"
        "    return fib(n - 1) + fib(n - 2)\n"
        "print(fib(10))\n"
    )
    body = code.split("int64_t fib(int64_t n)", 1)[1].split("\n}", 1)[0]
    assert "k_exc_active" not in body


def test_pure_recursive_functions_are_memoized() -> None:
    code, _ = generate(
        "def fib(n):\n"
        "    if n < 2:\n        return n\n"
        "    return fib(n - 1) + fib(n - 2)\n"
        "print(fib(30))\n"
    )
    assert "static int64_t k_memo_fib[4096];" in code
    assert "k_memo_fib[(__kasi_tmp" in code
    assert "INT64_MIN" in code


def test_impure_recursive_functions_are_not_memoized() -> None:
    code, _ = generate(
        "def f(n):\n"
        "    if n < 2:\n        return n\n"
        "    return f(n - 1) // 2 + f(n - 2)\n"
        "print(f(10))\n"
    )
    assert "k_memo_" not in code


def test_large_integer_reduction_is_parallel() -> None:
    code, _ = generate(
        "total = 0\n"
        "for i in range(2000000):\n    total += i\n"
        "print(total)\n"
    )
    assert "static int64_t k_par_reduce_1(int64_t begin, int64_t end)" in code
    assert "k_parallel_for_i64((int64_t)0, (int64_t)2000000, k_par_reduce_1)" in code
    assert "total = ((total) + (k_parallel_for_i64" in code


def test_large_reduction_inside_function_is_parallel() -> None:
    code, _ = generate(
        "def total_loop():\n"
        "    total = 0\n"
        "    for i in range(2000000):\n        total += i * 2\n"
        "    return total\n"
        "print(total_loop())\n"
    )
    assert "static int64_t k_par_reduce_1(int64_t begin, int64_t end)" in code
    assert "k_parallel_for_i64((int64_t)0, (int64_t)2000000, k_par_reduce_1)" in code


def test_parallel_reduction_can_be_disabled() -> None:
    tree = ast.parse("total = 0\nfor i in range(2000000):\n    total += i\n")
    inf = Inferencer()
    funcs = inf.analyze(tree)
    code = CodeGen(funcs, inf.warnings, inf, parallel=False).generate(tree)
    assert "k_parallel_for_i64" not in code
    assert "k_par_reduce_" not in code


def test_small_and_impure_loops_stay_serial() -> None:
    sources = (
        "total = 0\nfor i in range(10):\n    total += i\n",
        "total = 0\nn = 10\nfor i in range(n):\n    total += i\n",
        "total = 0\nfor i in range(2000000, 0, -1):\n    total += i\n",
        "total = 0\nfor i in range(2000000):\n    total += i // 2\n",
    )
    for source in sources:
        code, _ = generate(source)
        assert "k_parallel_for_i64" not in code


def test_negative_step_range_keeps_signed_condition() -> None:
    code, _ = generate("for i in range(5, 0, -1):\n    print(i)\n")
    assert "> 0 ?" in code


def test_guarded_operations_keep_exception_checks() -> None:
    code, _ = generate(
        "def div(a, b):\n    return a // b\nprint(div(4, 2))\n"
    )
    body = code.split("int64_t div(int64_t a, int64_t b)", 1)[1].split("\n}", 1)[0]
    assert "k_exc_active" in body


def test_generates_dicts_and_comprehensions() -> None:
    source = (
        'd = {"a": 1}\nprint(d["a"])\n'
        "xs = [x * 2 for x in range(3)]\nprint(xs)\n"
        'ys = {str(x): x for x in range(2)}\nprint(ys["1"])\n'
    )
    code, _ = generate(source)
    assert "k_dict_from(" in code
    assert "k_dict_get(" in code
    assert "k_dict_set(" in code
    assert "k_list_append(" in code
    assert "for (int64_t" in code


def test_methods_use_dynamic_dispatch() -> None:
    source = "class A:\n    def hi(self):\n        return 1\n\na = A()\nprint(a.hi())\n"
    code, inf = generate(source)
    assert inf.funcs["A.hi"].is_method
    assert 'k_register_method("A", "hi"' in code
    assert "k_call_method_list(" in code
    assert "KValue A_hi(KValue __kasi_self" in code


def test_keyword_arguments_and_varargs() -> None:
    source = (
        "def f(a, *rest, **opts):\n    return a\n\n"
        'extra = [2, 3]\noptions = {"b": 4}\n'
        "print(f(1, *extra, **options))\n"
    )
    code, inf = generate(source)
    assert inf.funcs["f"].positional_names == ["a"]
    assert "KList * rest" in code
    assert "KDict * opts" in code
    assert "k_list_extend(" in code
    assert "k_dict_update(" in code


def test_keyword_only_argument_with_default() -> None:
    source = "def f(a, *, b=2):\n    return a + b\n\nprint(f(1))\n"
    code, inf = generate(source)
    assert inf.funcs["f"].kwonly_names == ["b"]
    assert "((int64_t)(2))" in code


def test_degraded_features_warn() -> None:
    source = (
        "import os\n"
        "try:\n    pass\nexcept Exception:\n    pass\n"
        "g = (i for i in range(3))\n"
    )
    code, inf = generate(source)
    messages = "\n".join(inf.warnings)
    assert "imports yield dynamic module objects" in messages
    assert "try/except is degraded" not in messages
    assert "k_exc_matches" not in code  # bare Exception is handled as catch-all
    assert "GeneratorExp uses the dynamic fallback" in messages


def test_generators_compile_to_resume_state_machines() -> None:
    source = "def gen():\n    yield 1\n    yield from [2]\n"
    code, inf = generate(source)
    assert inf.funcs["gen"].is_generator
    assert inf.funcs["gen"].ret.kind == "generator"
    assert "gen__resume" in code
    assert "k_generator_new(" in code
    assert not any("generators are degraded" in message for message in inf.warnings)


def test_closures_capture_outer_values() -> None:
    source = (
        "def outer():\n    x = 1\n"
        "    def inner():\n        return x\n    return inner\n"
    )
    code, inf = generate(source)
    assert not any("closures are degraded" in message for message in inf.warnings)
    assert inf.funcs["outer.inner"].free_vars == ["x"]
    assert "k_function_new(" in code
    assert "k_dict_get(" in code


def _has_compiler() -> bool:
    try:
        find_compiler()
        return True
    except RuntimeError:
        return False


def _run_native(executable: Path) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(
            [str(executable)], capture_output=True, text=True, timeout=30, check=False
        )
    except OSError as exc:
        pytest.skip(f"native execution unavailable: {exc}")


@pytest.mark.skipif(not _has_compiler(), reason="no C compiler installed")
@pytest.mark.parametrize("example", EXAMPLE_NAMES)
def test_examples_compile(example: str, tmp_path: Path) -> None:
    result = compile_file(EXAMPLES / example, output=tmp_path / "program.exe")
    assert result.executable.exists()
    assert result.executable.stat().st_size > 0
    assert result.launcher is not None
    assert result.launcher.exists()
    assert result.launcher.suffix == (".bat" if os.name == "nt" else ".sh")


@pytest.mark.skipif(not _has_compiler(), reason="no C compiler installed")
def test_linux_cross_compile(tmp_path: Path) -> None:
    _, kind = find_compiler()
    if kind != "zig":
        pytest.skip("Zig is required for cross compilation")
    result = compile_file(
        EXAMPLES / "fib.py",
        output=tmp_path / "fib_linux",
        target="x86_64-linux-musl",
    )
    assert result.executable.exists()
    assert result.executable.stat().st_size > 0
    assert "-target" in result.command
    assert result.launcher is not None
    assert result.launcher.suffix == ".sh"
    assert result.launcher.exists()


@pytest.mark.skipif(not _has_compiler(), reason="no C compiler installed")
@pytest.mark.skipif(
    os.environ.get("KASI_SKIP_NATIVE_RUN") == "1",
    reason="KASI_SKIP_NATIVE_RUN is set",
)
@pytest.mark.parametrize(
    ("example", "expected"),
    [
        ("fib.py", "832040\n"),
        ("lists.py", "15\nHello, Mike\nHello, Lerato\nHello, Sipho\n5\n"),
        ("dynamic.py", "None\n3\n"),
        ("features.py", "20\n3\nTrue\n[0, 4, 8]\n4\nsafe\nNone\n"),
        ("objects.py", "Hello, Mike\n6\nResult: score\nValue: score\n"),
    ],
)
def test_compiled_output_matches_python(example: str, expected: str, tmp_path: Path) -> None:
    result = compile_file(EXAMPLES / example, output=tmp_path / "program.exe")
    completed = _run_native(result.executable)

    if completed.returncode == 4551 or "Device Guard" in completed.stderr:
        pytest.skip("native execution blocked by Device Guard policy")

    assert completed.returncode == 0, completed.stderr
    assert completed.stdout == expected

def test_builtin_methods_lower_to_native_dispatch() -> None:
    source = (
        "xs = [3, 1, 2]\n"
        "xs.append(4)\n"
        "xs.sort()\n"
        "d = {'a': 1}\n"
        "d.get('a')\n"
        "text = ' Hi '\n"
        "text.strip().lower()\n"
    )
    code, _ = generate(source)
    assert "k_builtin_list_method(" in code
    assert "k_builtin_dict_method(" in code
    assert "k_builtin_str_method(" in code


def test_new_builtins_lower_to_native_calls() -> None:
    source = (
        "xs = [1, 2, 3]\n"
        "print(min(xs), max(xs), sum(xs), sorted(xs, reverse=True))\n"
        "print(any(xs), all(xs), list(reversed(xs)))\n"
        "print(abs(-1), round(2.6), divmod(7, 2), chr(65), ord('A'), repr('x'))\n"
    )
    code, _ = generate(source)
    for helper in (
        "k_builtin_min(",
        "k_builtin_max(",
        "k_sum_int_list(",
        "k_builtin_sorted(",
        "k_builtin_any(",
        "k_builtin_reversed(",
        "k_abs(",
        "k_builtin_round(",
        "k_builtin_divmod(",
        "k_builtin_chr(",
        "k_builtin_ord(",
        "k_builtin_repr(",
    ):
        assert helper in code


def test_slicing_lowers_to_native_calls() -> None:
    source = (
        "xs = [1, 2, 3, 4]\n"
        "print(xs[1:3], xs[::-1], xs[-1])\n"
        "print('abcd'[1:3], 'abcd'[::-1])\n"
    )
    code, _ = generate(source)
    assert "k_list_slice(" in code
    assert "k_str_slice(" in code


def test_native_modules_resolve_without_dynamic_warnings() -> None:
    source = (
        "import math\n"
        "from math import sqrt, pi\n"
        "print(math.floor(3.9), round(sqrt(16)), round(pi, 2))\n"
    )
    code, inf = generate(source)
    messages = "\n".join(inf.warnings)
    assert "imports yield dynamic module objects" not in messages
    assert "from-imports yield dynamic values" not in messages
    assert "k_floor_f64(" in code
    assert "k_math_sqrt(" in code


def test_global_and_nonlocal_use_shared_state() -> None:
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
    )
    code, _ = generate(source)
    assert "k_global_get(" in code
    assert "k_global_set(" in code
    assert "k_function_new(" in code


def test_walrus_and_assert_lower_to_c() -> None:
    source = (
        "def f():\n"
        "    return 3\n"
        "\n"
        "n = 0\n"
        "assert n == 0\n"
        "if (n := f()) == 3:\n"
        "    assert n == 3, 'bad'\n"
        "    print(n)\n"
    )
    code, _ = generate(source)
    assert "k_raise_value(" in code
    assert "k_raise(\"AssertionError\"" in code
