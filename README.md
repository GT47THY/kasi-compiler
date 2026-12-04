# KASI Compiler

**Python source → inferred types → C → native executable.**

KASI is an ahead-of-time compiler for a useful subset of Python. You write
normal Python; KASI parses it with `ast`, infers types (no annotations
required), emits C with native machine types for everything it can prove, and
compiles it with Zig/Clang into a standalone executable — no Python runtime,
no CPython ABI, no annotations.

## Installation

```bash
python -m pip install kasi-compiler
```

KASI needs a native C compiler at build time. Either install the optional Zig
wheel, or have `cc`, `gcc`, or `clang` on `PATH`:

```bash
python -m pip install "kasi-compiler[zig]"
kasi compiler        # show which compiler KASI found
```

The installed `kasi` command and `python -m kasi` are equivalent.

```bash
python -m kasi compile examples/fib.py -o fib.exe --emit-c fib.c
fib.bat        # Windows launcher (fib.sh on POSIX)
```

Compilation writes a small launcher beside the native binary: `.bat` on
Windows, `.sh` on POSIX. It forwards arguments and starts the compiled program,
so you can run the launcher instead of the `.exe`.

```bash
python -m kasi run examples/lists.py
python -m kasi compiler        # show the native compiler being used
python -m kasi bench           # compare CPython vs KASI (module: kasi.bench)
```

---

## What makes KASI different

### 1. Speculative specialization with runtime guards + PGO

Inference guesses types; guards make a wrong guess **slow instead of wrong**.
Each specialized function gets a boxed entry point that checks observed tags
and dispatches to the native fast path when they match, otherwise to a generic
`KValue` body.

```bash
python -m kasi compile app.py -o app.exe --guards
```

Profile-guided AOT: build an instrumented binary, run it on representative
input, feed the observed `KASI_TYPE:` events back into the final build:

```bash
python -m kasi compile app.py -o app.exe --train input.txt
# writes app.kprofile, then rebuilds using the observed parameter types
python -m kasi compile app.py -o app.exe --profile app.kprofile
```

### 2. `comptime` — execute Python at compile time

Pure constant expressions are folded automatically, and functions marked
`@kasi.comptime` run during compilation; constant calls are replaced by their
results and the function disappears from the binary. Think Zig-style comptime
without annotations.

```python
@kasi.comptime
def table(n):
    return n * n + 1

x = table(7)          # becomes the constant 50
```

Folding can be disabled with `--no-comptime`.

### 3. WASM and embedded targets

The bump allocator means no GC and deterministic memory, which suits browsers
and microcontrollers. `--target` accepts Zig triples and friendly aliases such
as `thumbv7m-none-eabi`:

```bash
python -m kasi compile app.py -o app.wasm --target wasm32-wasi
python -m kasi compile app.py -o app.wasm --target wasm32-freestanding
python -m kasi compile app.py -o firmware.elf --target thumbv7m-none-eabi
```

Freestanding targets get no-op I/O and a trap on exit; WASI links against libc.
The `.sh` launcher looks for `wasmtime`, `wasmer`, or `wasmedge`.

### 4. Explainable speed map

`--explain` writes a self-contained HTML report: green = native, amber =
dynamic, red = degraded. Hover an expression to see its inferred type and the
rule that produced it.

```bash
python -m kasi compile app.py -o app.exe --explain speed.html
python -m kasi explain app.py -o speed.html
python -m kasi types app.py            # per-line types + rules
python -m kasi types app.py --json     # machine-readable provenance
```

### 5. Compile-time diagnostics

Inference powers `-Wall`-style checks that are alien to normal Python tooling:
constant division by zero, int64 overflow, out-of-range literal indexing,
unreachable code, and every dynamic/degraded fallback.

```bash
python -m kasi compile app.py -o app.exe -Wall
python -m kasi lint app.py              # just the diagnostics
```

Codes: `KASI001` division by zero, `KASI002` int overflow, `KASI003` bad literal
index, `KASI004` unreachable code, `KASI005` degradation.

### 6. `kasi info` and reproducible builds

Every binary embeds a source hash, KASI version, target, and flags:

```bash
python -m kasi compile app.py -o app.exe --repro
python -m kasi info app.exe
```

`--repro` uses a fixed build name, records the source basename, and drops
`-mcpu native` so identical inputs produce identical binaries.

### 7. Library output

Produce a `.a` / `.so` / `.dll` with exported native-ABI functions taking plain
`int64_t`, `double`, and pointers — embeddable from C, Rust, or Go without any
Python runtime. Call the exported `kasi_init()` once to register methods.

```bash
python -m kasi compile app.py -o libapp.a --emit-lib static
python -m kasi compile app.py -o libapp.so --emit-lib shared
```

### 8. Native module ABI without `PyObject`

Skip the Python C API entirely. Annotate a stub with `@kasi.native("header.h")`;
KASI emits the include and calls the external C function with zero boxing.

```python
@kasi.native("mymath.h")
def twice(x: int) -> int:
    return 0                     # body ignored; the C header supplies it

print(twice(3))
```

Add header locations with `--include-dir DIR`.

### 9. Autotuning

The compiler benchmarks itself for your hardware: compile several flag
variants, run each on your input, and install the fastest.

```bash
python -m kasi tune app.py -o app.exe --reps 5 --input sample.txt
```

### 10. Deterministic mode

Expose the arena size and make any remaining dynamic path a compile error —
ideal for latency-sensitive strategies where allocation surprises are not an
option.

```bash
python -m kasi compile strategy.py -o strategy.exe --arena-size 64M --deterministic
```

### 11. First-class transpiler output

Readable, commented C you can inspect and ship:

```bash
python -m kasi transpile app.py -o app.c
```

---

## Pipeline

1. **Parse** — `ast.parse`, no custom syntax.
2. **Type inference** — `int`, `float`, `bool`, `str`, `list[T]`, `dict[T]`.
   Unannotated function parameters are inferred from their call sites:
   `fib(30)` makes `n` an `int`. Unknown expressions become `dynamic`
   instead of failing compilation. Every expression records its type, source
   position, and the rule that inferred it.
3. **Compile-time execution** — constant folding and `@kasi.comptime` inlining.
4. **IR / C generation** — typed expressions use `int64_t`, `double`,
   `bool`, `KStr *`, `KList *`, `KDict *`. Dynamic expressions use a tagged
   `KValue` runtime. C is the primary portable IR. `--emit-llvm` needs an
   LLVM-enabled Zig/Clang; the `ziglang` pip wheel omits LLVM extensions, so
   KASI reports `LLVM IR not available; use --emit-c`.
5. **Native compile** — the runtime and generated program are compiled as a
   single C translation unit with Zig's `build-exe -O ReleaseFast` (or a system
   C compiler). One TU plus `static inline` hot helpers gives full inlining
   without needing LTO. Speed flags (`-mcpu native` on native builds, strip,
   no frame pointers/unwind tables/stack checks) are on by default.
6. **Run** — no Python interpreter is required for compiled programs.

### Runtime platforms

The runtime has a small platform layer:

- **Windows** — `WriteFile`/`GetStdHandle` and `ExitProcess` (no CRT needed).
- **Linux x86_64 / aarch64** — direct `write`/`exit_group` syscalls, no libc.
- **Other POSIX targets (macOS, BSD, WASI, …)** — libc `write`/`_exit`.
- **WASM freestanding / Cortex-M** — no host I/O, trap on exit.

Use `--target` with a Zig target triple (or a common Rust-style alias). Plain
Linux targets such as `x86_64-linux-musl` need no libc unless an automatic
parallel reduction is emitted; in that case KASI links pthreads. Non-Linux
POSIX targets need libc as before.

## Status and honest expectations

This is a focused AOT compiler, not a complete Python implementation. Native
speedups of **100× or more** apply to **statically inferred loops and
arithmetic** when the workload is large enough for compute to dominate process
startup; short programs are startup-bound, and typed list/I-O workloads are
typically a few times faster. Dynamic fallback code is slower than CPython
because it is a small tagged-value interpreter, not CPython's runtime.

### Speed work

Native speed is the default; there is no "fast mode" to enable. The main
techniques are:

- `int`/`float` values stay as `int64_t`/`double` end-to-end — no boxing in
  arithmetic or typed loops.
- `range` loops lower to native `for` loops with hoisted bounds, not a
  materialised list.
- Typed list iteration goes straight to `KList->items[i]`; dict iteration walks
  `KDict->entries[i]` directly.
- Hot boxing/unboxing helpers (`k_from_int64`, `k_as_int64`, `k_truthy`, …) are
  `static inline` in `kasi_runtime.h`, so box/unbox pairs fold away.
- Runtime + program compile as one translation unit, letting the optimiser
  inline across both without LTO.
- Host-tuned, stripped, frame-pointer-free release builds.
- Exception checks are elided inside functions proven to contain no raising
  operation, so recursive numeric code such as `fib.py` keeps a bare
  call/return path.
- Pure, unary, recursive integer functions are automatically memoised with a
  bounded cache; no decorator or source rewrite is needed.
- Large, provably safe `range` reductions use native multicore workers. Only a
  single pure integer `+=`/`-=` body with constant bounds qualifies; dynamic,
  impure, small and custom-step loops stay serial. Pass `--no-parallel` to
  disable it.
- Native stdout is buffered, so a program with several `print` calls performs
  one host write at exit instead of one syscall per line.

`python -m kasi bench` reports both end-to-end speed and a compute-only estimate
that subtracts measured empty-process startup. On short programs, startup is
the floor: about 16 ms for KASI and 80–100 ms for CPython on this Windows
machine. Large compute-heavy programs clear 100×; tiny I/O-bound programs do not.

| Example | CPython | KASI | Speedup |
| --- | --- | --- | --- |
| `fib.py` | ~359 ms | ~15 ms | ~25× end-to-end |
| `loop.py` (20M iterations) | ~4.40 s | ~15 ms | ~288× end-to-end |
| `lists.py` | ~76 ms | ~17 ms | startup/I/O-bound; ~4.4× end-to-end |

Numbers are from `python -m kasi bench` on the development machine;
they vary with hardware, and Application Control can occasionally block a
native run. Use `--repeats` to increase the sample count.

### Track downloads

PyPI does not expose page views, but aggregate downloads are available from
[PyPI Stats](https://pypistats.org/). Record them over time with:

```powershell
python tools/track_downloads.py --csv downloads.csv
```

The script uses only the standard library and writes one row per UTC date.
PyPI Stats updates once daily, so run it at most once per day. You can also
query the API directly:

```powershell
python -m pip install pypistats
pypistats recent kasi-compiler
pypistats overall kasi-compiler
```

### Native fast paths

Constants, names, arithmetic, comparisons, `if`/`while`/`for`, `range`,
lists, strings, f-strings, `print`, `len`, `int`, `float`, `str`, `bool`,
list/dict literals, list/dict comprehensions, `in`/`not in`, user functions,
recursion, keyword arguments, `*args`, `**kwargs`, and `break`/`continue`.

### Exceptions and context managers

`try`/`except`/`else`/`finally`, `raise`, bare re-raise, `except E as e`, tuple
handlers, catch-all handlers, and `with` are compiled to a portable C state
machine. No `setjmp`/`longjmp` is used, so the same code works on native, WASM,
and embedded targets. `ZeroDivisionError`, `IndexError`, `AttributeError`,
`TypeError`, `ValueError`, checked native division/modulo, and runtime failures
are catchable. Exception classes participate in the same class hierarchy as
ordinary classes: a subclass of `ValueError` is caught by `except ValueError`,
and `Exception`/`BaseException` act as catch-all handlers. `with` calls
`__enter__` and `__exit__` through the tagged object runtime, including cleanup
on `return`/`break`/`continue` and suppression when `__exit__` returns true.

### Classes, inheritance, and decorators

Classes compile to a runtime class registry with depth-first MRO. `__init__`,
instance fields, `isinstance`, `issubclass`, and zero-argument `super()` work,
including inherited constructors and overridden methods. User exceptions follow
the same registry, so custom exception subclasses are catchable by their
parents.

Ordinary Python decorators work: decorated functions are boxed as first-class
`K_FUNC` values and applied through a callable trampoline. Nested functions and
closures capture outer locals in a runtime dict. Only functions that are used as
values (decorated, exported, or assigned) are boxed; direct calls keep their
native fast path.

```python
def memo(fn):
    def wrapper(n):
        return fn(n)
    return wrapper

@memo
def square(n):
    return n * n

print(square(7))
```

### Local imports

Local `.py` files are resolved at compile time and merged into the same C
translation unit — no embedded Python interpreter and no CPython ABI. Each
module gets a runtime module object holding its exported functions, classes,
and literal constants.

```python
import util
from util import add

print(util.add(2, 3), add(4, 5))
```

Dotted imports work too: `import pkg.child` binds `pkg`, and its `child`
submodule is reachable as `pkg.child`. Namespace-style parent packages are
created automatically. Known limitations: module-level side effects are not
emitted, `from ... import *` is unsupported, and unknown modules (for example
`math`) still produce dynamic stub module objects with a warning. Use
`@kasi.native` for a real zero-boxing C ABI.

### Generators and coroutines

`yield`, `yield from`, and `await` compile to lazy resume state machines backed
by a tagged `K_GEN` runtime object. Captured locals and loop iterators live in a
boxed dict so they survive suspension — no C stack is held across yields.

```python
def counter(n):
    i = 0
    while i < n:
        yield i
        i += 1

for x in counter(3):
    print(x)

g = counter(2)
print(next(g), next(g))
```

Generators work as top-level functions, nested functions, and methods.
`iter()`/`next()`/`StopIteration` follow the runtime iterator protocol.

`async def` is lowered through the same machinery; `await` delegates to the
awaited coroutine (`yield from` style), and `run()` drives a coroutine to
completion and returns its result. This is a cooperative, single-threaded model
— there is no event loop, tasks, or I/O scheduling yet.

```python
async def add(a, b):
    return a + b

async def total(n):
    s = 0
    for i in range(n):
        s = await add(s, i)
    return s

print(run(total(4)))
```

### Remaining dynamic/degraded features

- **Generator expressions** — `(x for x in ...)` still degrades to a dynamic
  value with a warning; use a generator function or a list comprehension.
- **Unknown stdlib modules** — dynamic stub module objects with a warning.
- **`from ... import *`** — unsupported; skipped with a warning.
- **Module side effects** — only exported definitions are emitted; top-level
  statements in imported modules are not executed.

Warnings are emitted during compilation, returned in `CompileResult.warnings`,
and surfaced as `KASI005` diagnostics with `-Wall` / `kasi lint`.

## Development

From the directory containing `pyproject.toml`:

```bash
python -m pip install -e ".[zig]"
python -m pip install pytest
python -m pytest -q
```

Examples that show the dynamic feature set:

```bash
python -m kasi compile examples/features.py -o features.exe   # dicts, comprehensions, imports, try
python -m kasi compile examples/objects.py  -o objects.exe    # classes, methods, kwargs, *args/**kwargs
```

On machines where Application Control/Device Guard blocks newly built `.exe`
files, the execution tests skip automatically; compile-only tests still verify
the full native link. Set `KASI_SKIP_NATIVE_RUN=1` to force that behavior.

This package is self-contained: the C runtime sources ship inside the wheel,
and no Python interpreter is needed to run compiled programs.


KASI Compiler v0.3.0 is live on PyPI 🚀

Normal Python. No annotations. No rewrites. AST → inferred types → C → native exe. No CPython at runtime.

New: PGO guards, comptime, WASM/embedded, self-tuning, type explainer, multicore reductions.

pip install kasi-compiler

pypi.org/project/kasi-compiler/0.3.0/
