# KASI Compiler

**Write normal Python. Get a native executable.**

KASI is an ahead-of-time compiler for a practical subset of Python. You write
ordinary Python, KASI reads it with `ast`, works out types without asking for
annotations, emits C for the parts it can prove, and builds a standalone binary.
The generated program does not embed Python or link against CPython.

It is built for the kind of code where you want native speed without rewriting
everything in C or sprinkling type hints over the whole file.

- Current release: **0.4.0**
- PyPI: <https://pypi.org/project/kasi-compiler/>
- GitHub: <https://github.com/GT47THY/kasi-compiler>

## Install

```bash
python -m pip install kasi-compiler
```

KASI needs a C compiler at build time. You can either install the optional Zig
wheel or have `cc`, `gcc`, or `clang` on `PATH`:

```bash
python -m pip install "kasi-compiler[zig]"
kasi compiler        # show which compiler KASI found
```

The `kasi` command and `python -m kasi` are equivalent.

## A quick compile

Here is the usual starting point:

```python
# examples/fib.py
def fib(n):
    if n < 2:
        return n
    return fib(n - 1) + fib(n - 2)

print(fib(30))
```

Compile it and run the result:

```bash
python -m kasi compile examples/fib.py -o fib.exe --emit-c fib.c
fib.bat
```

On POSIX, the launcher is `fib.sh` instead of `fib.bat`. KASI writes that small
launcher next to the native binary; it forwards arguments and starts the
compiled program, so you do not have to remember the exact output path.

A few other useful commands:

```bash
python -m kasi run examples/lists.py
python -m kasi compiler        # show the native compiler being used
python -m kasi bench           # compare CPython with KASI
```

## How it works

The pipeline is deliberately plain:

1. **Parse.** KASI uses `ast.parse`, so there is no custom syntax to learn.
2. **Infer.** Unannotated parameters are inferred from their call sites:
   `fib(30)` tells KASI that `n` is an `int`. Values it cannot prove become
   `dynamic` instead of stopping the build. KASI records the inferred type,
   source position, and rule for each expression.
3. **Fold constants and `comptime`.** Constant expressions are evaluated during
   compilation, and `@kasi.comptime` functions are run at compile time.
4. **Emit C.** Typed values use `int64_t`, `double`, `bool`, `KStr *`,
   `KList *`, and `KDict *`. Dynamic values use a tagged `KValue` runtime. C is
   the primary portable IR. `--emit-llvm` needs an LLVM-enabled Zig or Clang;
   the `ziglang` pip wheel does not include those extensions, so a normal pip
   install should use `--emit-c`.
5. **Build native.** The runtime and generated program are compiled as one C
   translation unit with Zig's `build-exe -O ReleaseFast` or a system C
   compiler. One translation unit plus `static inline` hot helpers gives the
   optimiser plenty to inline without needing LTO.
6. **Run.** The result is a standalone executable. No Python interpreter is
   required.

## What you get

### Types without the typing

KASI works out `int`, `float`, `bool`, `str`, `list[T]`, and `dict[T]` from the
way values are used. You do not have to annotate anything. If a value really is
unknown, KASI keeps it as a dynamic value rather than refusing to compile the
program.

### Guards when inference might be wrong

Inference is a best guess until it is proven. With `--guards`, each specialised
function gets a boxed entry point that checks the observed tags and dispatches to
the native fast path when they match. If the guess is wrong, the program takes a
slower path instead of producing a wrong result.

```bash
python -m kasi compile app.py -o app.exe --guards
```

You can also feed real input back into the build with profile-guided AOT:

```bash
python -m kasi compile app.py -o app.exe --train input.txt
# writes app.kprofile, then rebuilds using the observed parameter types
python -m kasi compile app.py -o app.exe --profile app.kprofile
```

### Run Python at compile time

Constant expressions are folded automatically. Functions marked
`@kasi.comptime` run during compilation, and constant calls are replaced with
their results, so the function does not need to exist in the final binary. It is
Zig-style comptime, without the extra syntax.

```python
@kasi.comptime
def table(n):
    return n * n + 1

x = table(7)          # becomes the constant 50
```

Use `--no-comptime` if you want to turn folding off.

### Build for WASM and embedded targets

The bump allocator means no garbage collector and deterministic memory, which
makes it a good fit for browsers and microcontrollers. `--target` accepts Zig
triples and friendly aliases such as `thumbv7m-none-eabi`:

```bash
python -m kasi compile app.py -o app.wasm --target wasm32-wasi
python -m kasi compile app.py -o app.wasm --target wasm32-freestanding
python -m kasi compile app.py -o firmware.elf --target thumbv7m-none-eabi
```

Freestanding targets get no-op I/O and a trap on exit. WASI links against libc.
The `.sh` launcher looks for `wasmtime`, `wasmer`, or `wasmedge`.

### See where the speed went

`--explain` writes a self-contained HTML report. Green means native, amber means
dynamic, and red means degraded. Hover over an expression to see its inferred
type and the rule that produced it.

```bash
python -m kasi compile app.py -o app.exe --explain speed.html
python -m kasi explain app.py -o speed.html
python -m kasi types app.py            # per-line types and rules
python -m kasi types app.py --json     # machine-readable provenance
```

### Catch mistakes before the C compiler does

Because KASI already knows the types, it can warn about things Python normally
lets you discover at runtime: constant division by zero, int64 overflow,
out-of-range literal indexing, unreachable code, and every dynamic fallback.

```bash
python -m kasi compile app.py -o app.exe -Wall
python -m kasi lint app.py              # just the diagnostics
```

The codes are:

- `KASI001` — division by zero
- `KASI002` — integer overflow
- `KASI003` — bad literal index
- `KASI004` — unreachable code
- `KASI005` — degradation to a dynamic path

### Builds you can inspect

Every binary embeds the source hash, KASI version, target, and build flags:

```bash
python -m kasi compile app.py -o app.exe --repro
python -m kasi info app.exe
```

`--repro` uses a fixed build name, records the source basename, and drops
`-mcpu native`, so identical inputs produce identical binaries.

### Use it as a library

You can produce a `.a`, `.so`, or `.dll` with exported native-ABI functions that
take plain `int64_t`, `double`, and pointers. That makes the result easy to call
from C, Rust, or Go without bringing Python along for the ride. Call the exported
`kasi_init()` once to register methods.

```bash
python -m kasi compile app.py -o libapp.a --emit-lib static
python -m kasi compile app.py -o libapp.so --emit-lib shared
```

### Call C without boxing

Skip the Python C API entirely. Mark a stub with `@kasi.native("header.h")` and
KASI will include the header and call the external C function with zero boxing:

```python
@kasi.native("mymath.h")
def twice(x: int) -> int:
    return 0                     # body ignored; the C header supplies it

print(twice(3))
```

Add header locations with `--include-dir DIR`.

### Let KASI tune itself

The compiler can benchmark a few build variants on your machine, run them on
your input, and keep the fastest one:

```bash
python -m kasi tune app.py -o app.exe --reps 5 --input sample.txt
```

### Lock down allocation

Deterministic mode exposes the arena size and turns any remaining dynamic path
into a compile error. That is useful when an unexpected allocation is worse than
a failed build.

```bash
python -m kasi compile strategy.py -o strategy.exe --arena-size 64M --deterministic
```

### Read the generated C

The C output is meant to be readable, not just machine food:

```bash
python -m kasi transpile app.py -o app.c
```

## What works today

Most of the Python you would reach for in a small numeric or data-heavy program
is supported on the native path: constants, names, arithmetic, comparisons,
`if`/`while`/`for`, `range`, lists, strings, f-strings, `print`, `len`, `int`,
`float`, `str`, `bool`, list and dict literals, list and dict comprehensions,
`in`/`not in`, user functions, recursion, keyword arguments, `*args`, `**kwargs`,
and `break`/`continue`.

### Built-in methods and stdlib modules

Common `list`, `dict`, and `str` methods are dispatched natively, without going
through the dynamic runtime: `append`, `extend`, `insert`, `pop`, `remove`,
`index`, `count`, `sort`, `reverse`, `clear`, and `copy`; `get`, `keys`,
`values`, `items`, `setdefault`, `update`, `pop`, and `popitem`; and `upper`,
`lower`, `strip`, `split`, `join`, `replace`, `startswith`, `find`, `count`,
`isdigit`, and friends. Dicts keep insertion order.

Slicing and negative indexing work on lists and strings, including steps that
run backwards:

```python
xs = [1, 2, 3, 4, 5]
print(xs[1:4], xs[::-1], xs[-1])
print('abcdef'[1:5], 'abcdef'[::-2])
```

The native builtin set includes `abs`, `min`, `max`, `sum`, `sorted`,
`enumerate`, `zip`, `any`, `all`, `round`, `reversed`, `map`, `filter`,
`divmod`, `chr`, `ord`, and `repr`. `math`, `random`, and `json` are not dynamic
stubs: importing them lowers calls to C helpers in the runtime.

```python
import math, json
print(math.floor(3.9), math.gcd(12, 18))
print(json.loads(json.dumps({'a': [1, 2]}))['a'][1])
```

`global`, `nonlocal`, `assert`, and the walrus operator (`:=`) are handled on
the native path too. Rebinding a `nonlocal` uses a shared scope dict, so the
enclosing function and the closure see the same value.

### Exceptions and context managers

`try`/`except`/`else`/`finally`, `raise`, bare re-raise, `except E as e`, tuple
handlers, catch-all handlers, and `with` all compile to a portable C state
machine. KASI does not use `setjmp`/`longjmp`, so the same approach works on
native, WASM, and embedded targets.

`ZeroDivisionError`, `IndexError`, `AttributeError`, `TypeError`,
`ValueError`, checked division and modulo, and runtime failures are catchable.
Exception classes use the same hierarchy as ordinary classes, so a subclass of
`ValueError` is caught by `except ValueError`, and `Exception` or
`BaseException` acts as a catch-all. `with` calls `__enter__` and `__exit__`,
including cleanup on `return`/`break`/`continue` and suppression when `__exit__`
returns true.

### Classes, inheritance, and decorators

Classes compile to a runtime class registry with depth-first MRO. `__init__`,
instance fields, `isinstance`, `issubclass`, and zero-argument `super()` work,
including inherited constructors and overridden methods. Custom exceptions use
the same registry, so they can be caught by their parent classes.

Ordinary Python decorators work too. Decorated functions become first-class
`K_FUNC` values and are applied through a callable trampoline. Nested functions
and closures capture outer locals in a runtime dict. Only functions used as
values are boxed; direct calls keep their native fast path.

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
translation unit. There is no embedded interpreter and no CPython ABI. Each
module gets a runtime object holding its exported functions, classes, and
literal constants.

```python
import util
from util import add

print(util.add(2, 3), add(4, 5))
```

Dotted imports work as well: `import pkg.child` binds `pkg`, and its `child`
submodule is reachable as `pkg.child`. Namespace-style parent packages are
created automatically.

There are a few limits here. Module-level side effects are not emitted,
`from ... import *` is unsupported, and unknown modules become dynamic stub
module objects with a warning. `math`, `random`, and `json` are the exception:
they are implemented natively by the runtime. If you need a real C function
instead, use `@kasi.native`.

### Generators and coroutines

`yield`, `yield from`, and `await` compile to lazy resume state machines backed
by a tagged `K_GEN` runtime object. Captured locals and loop iterators live in a
boxed dict, so they survive suspension without keeping a C stack alive.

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
`iter()`, `next()`, and `StopIteration` follow the runtime iterator protocol.

`async def` uses the same machinery. `await` delegates to the awaited coroutine,
and `run()` drives it to completion. This is a cooperative, single-threaded
model; there is no event loop, task scheduling, or async I/O yet.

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

### Known gaps

- **Generator expressions** — `(x for x in ...)` still becomes a dynamic value
  with a warning. Use a generator function or a list comprehension instead.
- **Unknown stdlib modules** — anything outside `math`, `random`, and `json`
  becomes a dynamic stub and produces a warning.
- **`from ... import *`** — not supported; it is skipped with a warning.
- **Module side effects** — imported modules only contribute their exported
  definitions. Top-level statements in an imported module are not executed.

Warnings show up during compilation, are returned in `CompileResult.warnings`,
and become `KASI005` diagnostics with `-Wall` or `kasi lint`.

## Performance, without the hype

Native speed is the default. There is no separate "fast mode" to turn on.

The big numbers apply to statically inferred loops and arithmetic when the
workload is large enough for compute to dominate process startup. Short
programs are startup-bound, and typed list or I/O-heavy workloads are usually a
few times faster rather than 100 times faster. The dynamic fallback is slower
than CPython on purpose: it is a small tagged-value interpreter, not a copy of
CPython's runtime.

These are the main reasons the native path is quick:

- Integers and floats stay as `int64_t` and `double` end to end, with no boxing
  in arithmetic or typed loops.
- `range` loops become native `for` loops with hoisted bounds. KASI does not
  build a list first.
- Typed list iteration goes straight to `KList->items[i]`; dict iteration walks
  `KDict->entries[i]`.
- Hot boxing and unboxing helpers such as `k_from_int64`, `k_as_int64`, and
  `k_truthy` are `static inline` in `kasi_runtime.h`, so the optimiser can fold
  the pairs away.
- The runtime and the generated program compile as one translation unit, which
  lets the optimiser inline across both without LTO.
- Builds are host-tuned, stripped, and free of frame pointers and unwind tables.
- Exception checks are removed inside functions that cannot raise, so recursive
  numeric code like `fib.py` keeps a bare call and return path.
- Pure, unary, recursive integer functions are memoised automatically with a
  bounded 4096-entry cache. No decorator or source rewrite is needed.
- Large, provably safe `range` reductions use native multicore workers. Only a
  single pure integer `+=` or `-=` body with constant bounds qualifies. Dynamic,
  impure, small, and custom-step loops stay serial. Use `--no-parallel` to turn
  this off.
- Native stdout is buffered, so a program with several `print` calls does one
  host write at exit instead of one syscall per line.

`python -m kasi bench` reports both end-to-end speed and a compute-only estimate
that subtracts measured empty-process startup. On short programs, startup is the
floor: roughly 35–45 ms for KASI and 130–160 ms for CPython on the development
machine.

| Example | CPython | KASI | Speedup |
| --- | --- | --- | --- |
| `fib.py` | ~600 ms | ~35 ms | ~18× end-to-end |
| `loop.py` (20M iterations) | ~5.2 s | ~33 ms | ~157× end-to-end |
| `lists.py` | ~126 ms | ~40 ms | startup/I/O-bound; ~3× end-to-end |

These numbers come from `python -m kasi bench` on the development machine. They
will vary with hardware, and Windows Application Control can occasionally block
a freshly built executable. Use `--repeats` for a larger sample.

## Platforms

The runtime has a small platform layer:

- **Windows** — `WriteFile`/`GetStdHandle` and `ExitProcess`, with no CRT needed.
- **Linux x86_64 / aarch64** — direct `write`/`exit_group` syscalls, no libc.
- **Other POSIX targets (macOS, BSD, WASI, and so on)** — libc `write` and
  `_exit`.
- **WASM freestanding / Cortex-M** — no host I/O, trap on exit.

Use `--target` with a Zig target triple or a common Rust-style alias. Plain Linux
targets such as `x86_64-linux-musl` need no libc unless KASI emits an automatic
parallel reduction; in that case it links pthreads. Non-Linux POSIX targets need
libc as before.

## Development

From the directory containing `pyproject.toml`:

```bash
python -m pip install -e ".[zig]"
python -m pip install pytest
python -m pytest -q
```

There are examples for the more dynamic parts of the language:

```bash
python -m kasi compile examples/features.py -o features.exe   # dicts, comprehensions, imports, try
python -m kasi compile examples/objects.py  -o objects.exe    # classes, methods, kwargs, *args/**kwargs
```

On machines where Application Control or Device Guard blocks newly built `.exe`
files, the execution tests skip automatically. The compile-only tests still
verify the full native link. Set `KASI_SKIP_NATIVE_RUN=1` to force that
behaviour.

The suite includes a differential harness that compiles small programs, runs the
native binary, and compares stdout with CPython:

```bash
python tools/differential.py
python tools/differential.py --filter slicing
```

The same cases run under pytest. CI exercises Python 3.11 through 3.14 on Linux,
macOS, and Windows.

The wheel is self-contained: the C runtime sources ship inside it, and compiled
programs do not need a Python interpreter.

### Downloads

PyPI does not expose page views, but aggregate downloads are available from
[PyPI Stats](https://pypistats.org/). You can record them over time with:

```powershell
python tools/track_downloads.py --csv downloads.csv
```

The script only uses the standard library and writes one row per UTC date. PyPI
Stats updates once a day, so running it once a day is enough. You can also query
it directly:

```powershell
python -m pip install pypistats
pypistats recent kasi-compiler
pypistats overall kasi-compiler
```

## License

MIT.
