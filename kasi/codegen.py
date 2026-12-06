"""Emit C from the typed KASI AST.

Every expression has a C representation: native scalars for inferred types,
``KValue`` for anything dynamic. The runtime bridges the two worlds.
"""

from __future__ import annotations

import ast
from typing import Callable, Optional

from .ktypes import (
    BOOL,
    DICT,
    DYN,
    FLOAT,
    GEN,
    INT,
    LIST,
    MAP,
    MODULE,
    NONE,
    OBJ,
    RANGE,
    STR,
    Ty,
    is_dict,
    is_list,
    is_num,
)

COMPARE_OPS = {
    ast.Eq: "==",
    ast.NotEq: "!=",
    ast.Lt: "<",
    ast.LtE: "<=",
    ast.Gt: ">",
    ast.GtE: ">=",
}

MEMO_CACHE_SIZE = 4096
PARALLEL_MIN_ITERATIONS = 1_000_000

DYN_COMPARE = {
    ast.Eq: "k_eq",
    ast.NotEq: "k_ne",
    ast.Lt: "k_lt",
    ast.LtE: "k_le",
    ast.Gt: "k_gt",
    ast.GtE: "k_ge",
}

BUILTIN_CLASS_BASES: dict[str, tuple[str, ...]] = {
    "BaseException": (),
    "Exception": ("BaseException",),
    "ArithmeticError": ("Exception",),
    "ZeroDivisionError": ("ArithmeticError",),
    "AttributeError": ("Exception",),
    "ImportError": ("Exception",),
    "IndexError": ("Exception",),
    "KeyError": ("Exception",),
    "NameError": ("Exception",),
    "OSError": ("Exception",),
    "RuntimeError": ("Exception",),
    "StopIteration": ("Exception",),
    "TypeError": ("Exception",),
    "ValueError": ("Exception",),
}

# Modules implemented directly by the native runtime. Importing one of these
# never touches the dynamic module registry; calls compile to C function calls.
BUILTIN_MODULES = {"math", "random", "json"}

MATH_CONSTANTS = {
    "pi": "3.14159265358979323846",
    "e": "2.71828182845904523536",
    "tau": "6.28318530717958647692",
    "inf": "(1.0/0.0)",
    "nan": "(0.0/0.0)",
}

MATH_UNARY_FLOAT = {
    "sqrt": "k_math_sqrt",
    "exp": "k_math_exp",
    "log": "k_math_log",
    "log2": "k_math_log2",
    "log10": "k_math_log10",
    "sin": "k_math_sin",
    "cos": "k_math_cos",
    "tan": "k_math_tan",
    "asin": "k_math_asin",
    "acos": "k_math_acos",
    "atan": "k_math_atan",
    "fabs": "k_math_fabs",
    "degrees": "k_math_degrees",
    "radians": "k_math_radians",
}

MATH_BINARY_FLOAT = {
    "atan2": "k_math_atan2",
    "hypot": "k_math_hypot",
    "pow": "k_pow_f64",
    "fmod": "k_fmod_f64",
    "copysign": "k_math_copysign",
}

MATH_INT_FUNCS = {
    "factorial": "k_math_factorial",
    "isqrt": "k_math_isqrt",
}

MATH_INT_BINARY = {
    "gcd": "k_math_gcd",
    "lcm": "k_math_lcm",
    "comb": "k_math_comb",
    "perm": "k_math_perm",
}


DYN_BINOP = {
    ast.Add: "k_add",
    ast.Sub: "k_sub",
    ast.Mult: "k_mul",
    ast.Div: "k_div",
    ast.FloorDiv: "k_floordiv",
    ast.Mod: "k_mod",
    ast.Pow: "k_pow",
}


def walk_own_body(body: list[ast.stmt]):
    """Walk a function body without descending into nested scopes."""
    stack: list[ast.AST] = list(body)
    while stack:
        node = stack.pop()
        yield node
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)):
            continue
        stack.extend(ast.iter_child_nodes(node))


def ctype(ty: Ty) -> str:
    return {
        INT.kind: "int64_t",
        FLOAT.kind: "double",
        BOOL.kind: "bool",
        STR.kind: "KStr *",
        "list": "KList *",
        "dict": "KDict *",
        "object": "KValue",
        "module": "KValue",
        "generator": "KValue",
        "dynamic": "KValue",
        "none": "void",
        "range": "KList *",
    }[ty.kind]


def k_tag(ty: Ty) -> Optional[str]:
    """Tagged-union tag expected by a speculative specialization guard."""
    return {
        "int": "K_INT",
        "float": "K_FLOAT",
        "bool": "K_BOOL",
        "str": "K_STR",
        "list": "K_LIST",
        "dict": "K_DICT",
        "object": "K_OBJ",
        "module": "K_MODULE",
        "generator": "K_GEN",
        "range": "K_LIST",
    }.get(ty.kind)


def c_string(value: str) -> str:
    """Emit a C string literal for a Python string (UTF-8 bytes, octal escapes)."""
    out = ['"']
    for byte in value.encode("utf-8"):
        if byte == 0x22:
            out.append('\\"')
        elif byte == 0x5C:
            out.append("\\\\")
        elif byte == 0x0A:
            out.append("\\n")
        elif byte == 0x0D:
            out.append("\\r")
        elif byte == 0x09:
            out.append("\\t")
        elif 0x20 <= byte < 0x7F:
            out.append(chr(byte))
        else:
            out.append(f"\\{byte:03o}")
    out.append('"')
    return "".join(out)


class CodeGen:
    def __init__(
        self,
        funcs: dict,
        warnings: list[str],
        inferencer,
        guards: bool = False,
        train: bool = False,
        library: bool = False,
        transpile: bool = False,
        source_text: str = "",
        metadata: Optional[str] = None,
        modules: Optional[dict] = None,
        parallel: bool = True,
    ) -> None:
        self.funcs = funcs
        self.warnings = warnings
        self.inf = inferencer
        self.inf.funcs = funcs
        self.lines: list[str] = []
        self.declared: dict[str, Ty] = {}
        self.counter = 0
        self.current_ret: Ty = NONE
        self.current_indent = 0
        self.guards = guards or train
        self.train = train
        self.library = library
        self.transpile = transpile
        self.source_lines = source_text.splitlines()
        self.metadata = metadata
        self.dynamic_sites = 0
        # Exception unwinding: labels that pending exceptions jump to, plus
        # finally blocks that must run before an early return/break/continue.
        self._exc_targets: list[str] = []
        self._exit_actions: list[Callable[[int, dict[str, Ty]], None]] = []
        self._reraise_vars: list[str] = []
        self._reraise_names: list[tuple[str, str]] = []
        self._aliases: dict[str, str] = {}
        self._function_end: Optional[str] = None
        self._class_stack: list[str] = []
        self._generator_list: Optional[str] = None
        self._function_values: dict[str, str] = {}
        self._local_funcs: list[dict[str, str]] = []
        self._alias_stack: list[dict[str, str]] = []
        self._resolved_decorators: set[str] = set()
        self._resolving_decorators: set[str] = set()
        self.modules: dict = modules or {}
        self._module_vars: set[str] = set()
        self._module_var_names: dict[str, str] = {}
        self._builtin_aliases: dict[str, tuple[str, str]] = {}
        self._global_names: set[str] = set()
        self._function_globals: dict[str, set[str]] = {}
        self._function_nonlocals: dict[str, set[str]] = {}
        self._current_globals: set[str] = set()
        self._current_function_name: Optional[str] = None
        self._scope_var: Optional[str] = None
        self.gen_ctx: Optional[dict] = None
        self._pure_funcs: dict[str, bool] = {}
        self._memo_funcs: dict[str, str] = {}
        self.parallel = parallel
        # id(loop node) -> (work function, start, stop, accumulator, operator)
        self._parallel_loops: dict[int, tuple[str, int, int, str, str]] = {}
        self._parallel_work: dict[str, tuple[str, ast.expr, str]] = {}

    def tmp(self) -> str:
        self.counter += 1
        return f"__kasi_tmp{self.counter}"

    def _c_var(self, name: str) -> str:
        """Map a Python name to its C variable (exception bindings use aliases)."""
        return self._aliases.get(name, name)

    def _module_path(self, node: ast.expr) -> Optional[str]:
        """Resolve a (possibly dotted) expression to a known local module name."""
        if isinstance(node, ast.Name):
            return self._module_var_names.get(self._c_var(node.id))
        if isinstance(node, ast.Attribute):
            parent = self._module_path(node.value)
            info = self.modules.get(parent or "")
            if info is not None:
                return info.submodules.get(node.attr)
        return None

    def _module_attr_kind(self, node: ast.Attribute) -> Optional[str]:
        module = self._module_path(node.value)
        info = self.modules.get(module or "")
        if info is not None and node.attr in info.exports:
            return info.exports[node.attr][0]
        return None

    def _builtin_module_of(self, node: ast.expr) -> Optional[str]:
        """Return the native module name bound to ``node``, if any."""
        if isinstance(node, ast.Name):
            module = self._module_var_names.get(self._c_var(node.id))
            return module if module in BUILTIN_MODULES else None
        return None

    def _builtin_attr(self, node: ast.Attribute) -> Optional[tuple[str, str]]:
        module = self._builtin_module_of(node.value)
        if module is None:
            return None
        return module, node.attr

    def _collect_scope_declarations(self, tree: ast.Module) -> None:
        """Pre-scan global/nonlocal declarations for the whole program."""
        self._global_names = set()
        self._function_globals = {}
        self._function_nonlocals = {}
        self._function_captured = {}

        def own_declarations(body: list[ast.stmt]) -> tuple[set[str], set[str]]:
            globals_: set[str] = set()
            nonlocals_: set[str] = set()
            for node in walk_own_body(body):
                if isinstance(node, ast.Global):
                    globals_.update(node.names)
                elif isinstance(node, ast.Nonlocal):
                    nonlocals_.update(node.names)
            return globals_, nonlocals_

        def nested_functions(body: list[ast.stmt]):
            for node in walk_own_body(body):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    yield node

        for fi in self.funcs.values():
            if fi.node is None:
                continue
            globals_, declared_nonlocals = own_declarations(fi.body)
            if globals_:
                self._function_globals[fi.name] = globals_
                self._global_names.update(globals_)
            if declared_nonlocals:
                self._function_nonlocals[fi.name] = declared_nonlocals
            # A nested function's `nonlocal x` belongs to this enclosing scope,
            # so the enclosing function must keep that name in a shared dict.
            captured: set[str] = set()
            for nested in nested_functions(fi.body):
                _, declared = own_declarations(nested.body)
                captured.update(declared)
                if declared:
                    nested_name = self.inf.func_nodes.get(id(nested))
                    nested_fi = self.funcs.get(nested_name or "")
                    if nested_fi is not None:
                        captured.update(nested_fi.free_vars)
            if captured:
                self._function_captured[fi.name] = captured

    def _in_global(self, name: str) -> bool:
        return name in self._current_globals

    def _in_nonlocal(self, name: str) -> bool:
        return self._scope_var is not None and name in self._function_nonlocals.get(
            self._current_function_name or "", set()
        )

    def _in_scope(self, name: str) -> bool:
        """A local of the current function that a nested closure mutates."""
        return self._scope_var is not None and name in self._function_captured.get(
            self._current_function_name or "", set()
        )

    def _open_scope(self, fi, seed: dict[str, str] | None = None) -> None:
        """Keep closure-captured locals in a dict shared with nested functions."""
        captured = self._function_captured.get(fi.name)
        if not captured:
            return
        self._scope_var = "__kasi_scope"
        self.line(1, "KDict *__kasi_scope = k_dict_new();")
        sources = seed or {}
        for name in captured:
            if name not in sources:
                continue
            value = sources[name]
            self.line(
                1,
                f"k_dict_set(__kasi_scope, k_from_str(k_str_new({c_string(name)})), "
                f"{value});",
            )

    def _scope_get(self, name: str) -> str:
        return (
            f"k_dict_get({self._scope_var}, k_from_str(k_str_new({c_string(name)})))"
        )

    def _scope_set(self, name: str, code: str, ty: Ty, indent: int) -> None:
        self.line(
            indent,
            f"k_dict_set({self._scope_var}, k_from_str(k_str_new({c_string(name)})), "
            f"{self.wrap(code, ty)});",
        )

    def _enter_function(self) -> tuple[str, Optional[str]]:
        """Open a C function body with a label for unhandled active exceptions."""
        label = f"k_func_end_{self.counter}"
        self.counter += 1
        previous = self._function_end
        self._function_end = label
        return label, previous

    def _leave_function(self, label: str, previous: Optional[str], indent: int = 0) -> None:
        # A null statement keeps labels valid in C11 (Zig's C frontend).
        self.line(indent, f"{label}: ;")
        self._function_end = previous

    def line(self, indent: int, text: str) -> None:
        self.lines.append("  " * indent + text)

    def warn(self, node: ast.AST, message: str) -> None:
        text = f"line {getattr(node, 'lineno', 0)}: {message}"
        if text not in self.warnings:
            self.warnings.append(text)
            if "dynamic" in message or "degraded" in message or "fallback" in message:
                self.dynamic_sites += 1

    @staticmethod
    def _comment(text: str) -> str:
        return "/* " + text.replace("*/", "* /").replace("\n", " ") + " */"

    def _check_exc(self, indent: int) -> None:
        """Propagate a pending exception to the innermost active handler."""
        target = self._exc_targets[-1] if self._exc_targets else self._function_end
        if target:
            self.line(indent, f"if (k_exc_active) goto {target};")

    def _compute_pure_functions(self, tree: ast.Module) -> None:
        """Find functions whose statements cannot raise a KASI exception.

        Pure native functions do not need an exception check after every
        statement. The fixed point lets recursive integer functions such as
        fibonacci keep their tight call/return path while anything involving
        dynamic values, division, I/O or unknown calls stays fully guarded.
        """
        pure: dict[str, bool] = {}
        for name, fi in self.funcs.items():
            pure[name] = bool(
                fi.node is not None
                and not fi.is_native
                and not fi.is_comptime
                and not fi.is_generator
                and not fi.is_async
            )
        self._pure_funcs = pure
        for _ in range(len(pure) + 1):
            changed = False
            for name, fi in self.funcs.items():
                if not pure.get(name):
                    continue
                if any(self._may_raise_stmt(stmt) for stmt in fi.body):
                    pure[name] = False
                    changed = True
            if not changed:
                break

    def _may_raise_expr(self, node: ast.AST) -> bool:
        """Conservatively report whether an expression can raise."""
        if isinstance(node, ast.Constant):
            return False
        if isinstance(node, ast.Name):
            return False
        if isinstance(node, ast.BinOp):
            # Division by zero and similar edge cases use guarded runtime ABI.
            return isinstance(
                node.op,
                (ast.Div, ast.FloorDiv, ast.Mod, ast.Pow, ast.LShift, ast.RShift),
            ) or self._may_raise_expr(node.left) or self._may_raise_expr(node.right)
        if isinstance(node, ast.UnaryOp):
            return self._may_raise_expr(node.operand)
        if isinstance(node, ast.BoolOp):
            return any(self._may_raise_expr(value) for value in node.values)
        if isinstance(node, ast.Compare):
            operands = [node.left, *node.comparators]
            if any(self._may_raise_expr(operand) for operand in operands):
                return True
            # Numeric and string comparisons compile to plain C operators.
            return any(
                isinstance(operand, (ast.List, ast.Dict, ast.Subscript))
                for operand in operands
            )
        if isinstance(node, ast.IfExp):
            return (
                self._may_raise_expr(node.test)
                or self._may_raise_expr(node.body)
                or self._may_raise_expr(node.orelse)
            )
        if isinstance(node, ast.Call):
            safe_builtins = {"range"}
            args = [*node.args, *(keyword.value for keyword in node.keywords)]
            if any(self._may_raise_expr(arg) for arg in args):
                return True
            if isinstance(node.func, ast.Name):
                if node.func.id in safe_builtins:
                    return False
                return not self._pure_funcs.get(node.func.id, False)
            return True
        if isinstance(node, ast.JoinedStr):
            return any(self._may_raise_expr(value) for value in node.values)
        if isinstance(node, ast.FormattedValue):
            return self._may_raise_expr(node.value)
        return True

    def _may_raise_stmt(self, node: ast.stmt) -> bool:
        """Conservatively report whether a statement can raise."""
        if isinstance(node, ast.Pass):
            return False
        if isinstance(node, (ast.Break, ast.Continue)):
            return False
        if isinstance(node, ast.Assign):
            return any(self._may_raise_expr(target) for target in node.targets) or (
                self._may_raise_expr(node.value)
            )
        if isinstance(node, ast.AugAssign):
            return self._may_raise_expr(node.target) or self._may_raise_expr(node.value)
        if isinstance(node, ast.Expr):
            return self._may_raise_expr(node.value)
        if isinstance(node, ast.Return):
            return node.value is not None and self._may_raise_expr(node.value)
        if isinstance(node, ast.If):
            return (
                self._may_raise_expr(node.test)
                or any(self._may_raise_stmt(stmt) for stmt in node.body)
                or any(self._may_raise_stmt(stmt) for stmt in node.orelse)
            )
        if isinstance(node, (ast.While, ast.For, ast.AsyncFor)):
            test = node.test if isinstance(node, ast.While) else node.iter
            return (
                self._may_raise_expr(test)
                or any(self._may_raise_stmt(stmt) for stmt in node.body)
                or any(self._may_raise_stmt(stmt) for stmt in node.orelse)
            )
        return True

    def _find_memoizable_functions(self) -> None:
        """Cache pure, unary, recursive integer functions such as fibonacci.

        The cache is a side table: the original native function is unchanged,
        only direct call sites consult the table first. Values outside the
        fixed cache range fall through to the original function, so semantics
        are identical and recursion benefits without annotations or rewrites.
        """
        self._memo_funcs = {}
        for name, fi in self.funcs.items():
            if (
                not self._pure_funcs.get(name)
                or fi.is_native
                or fi.is_method
                or fi.is_nested
                or fi.is_generator
                or fi.is_async
                or len(fi.params) != 1
                or fi.vararg
                or fi.kwarg
                or fi.defaults
                or fi.params[0][1].kind != "int"
                or fi.ret.kind != "int"
            ):
                continue

            param = fi.params[0][0]
            recursive = False
            valid = True
            for stmt in fi.body:
                if isinstance(stmt, ast.Expr):
                    if not (
                        isinstance(stmt.value, ast.Constant)
                        and isinstance(stmt.value.value, str)
                    ):
                        valid = False
                        break
                    continue
                if not isinstance(stmt, (ast.If, ast.Return, ast.Pass)):
                    valid = False
                    break
                for node in ast.walk(stmt):
                    if isinstance(node, ast.Name):
                        if (
                            not isinstance(node.ctx, ast.Load)
                            or node.id not in (param, name)
                        ):
                            valid = False
                            break
                    elif isinstance(node, ast.Call):
                        if (
                            not isinstance(node.func, ast.Name)
                            or node.func.id != name
                            or len(node.args) != 1
                            or node.keywords
                        ):
                            valid = False
                            break
                        recursive = True
                    elif isinstance(node, ast.Constant):
                        if type(node.value) not in (int, bool):
                            valid = False
                            break
                    elif isinstance(
                        node,
                        (
                            ast.Assign, ast.AugAssign, ast.Attribute, ast.Subscript,
                            ast.List, ast.Dict, ast.Tuple, ast.JoinedStr, ast.Lambda,
                            ast.Await, ast.Yield, ast.YieldFrom, ast.BoolOp,
                        ),
                    ):
                        valid = False
                        break
                    elif isinstance(node, ast.BinOp) and not isinstance(
                        node.op, (ast.Add, ast.Sub, ast.Mult)
                    ):
                        valid = False
                        break
                    elif isinstance(node, ast.UnaryOp) and not isinstance(
                        node.op, (ast.USub, ast.UAdd)
                    ):
                        valid = False
                        break
                if not valid:
                    break
            if valid and recursive:
                self._memo_funcs[name] = f"k_memo_{self._c_name(name)}"

    def _memoized_call(self, name: str, arg_code: str, indent: int) -> str:
        """Return a cache-checking expression for a memoized call."""
        temp = self.tmp()
        cache = self._memo_funcs[name]
        self.line(indent, f"int64_t {temp} = {arg_code};")
        direct = f"{self._c_name(name)}({temp})"
        in_range = f"(({temp}) >= 0 && ({temp}) < {MEMO_CACHE_SIZE})"
        cached = f"({cache}[({temp})] != INT64_MIN)"
        return (
            f"({in_range} && {cached} ? {cache}[({temp})] "
            f": ({in_range} ? ({cache}[({temp})] = {direct}) : {direct}))"
        )

    @staticmethod
    def _parallel_int(node: ast.AST) -> Optional[int]:
        """Return a compile-time integer, including a folded unary minus."""
        if isinstance(node, ast.Constant) and type(node.value) is int:
            return node.value
        if (
            isinstance(node, ast.UnaryOp)
            and isinstance(node.op, ast.USub)
            and isinstance(node.operand, ast.Constant)
            and type(node.operand.value) is int
        ):
            return -node.operand.value
        return None

    @classmethod
    def _parallel_pure_expr(cls, node: ast.AST, target: str) -> bool:
        """Only integer arithmetic over the loop variable may be parallelised."""
        if isinstance(node, ast.Constant):
            return type(node.value) in (int, bool)
        if isinstance(node, ast.Name):
            return isinstance(node.ctx, ast.Load) and node.id == target
        if isinstance(node, ast.BinOp):
            return isinstance(node.op, (ast.Add, ast.Sub, ast.Mult)) and (
                cls._parallel_pure_expr(node.left, target)
                and cls._parallel_pure_expr(node.right, target)
            )
        if isinstance(node, ast.UnaryOp):
            return isinstance(node.op, (ast.USub, ast.UAdd)) and (
                cls._parallel_pure_expr(node.operand, target)
            )
        return False

    def _parallel_loop_info(
        self, node: ast.stmt, previous: list[ast.stmt]
    ) -> Optional[tuple[int, int, str, str, ast.expr]]:
        """Recognise a large, provably safe integer reduction loop."""
        if (
            not self.parallel
            or not isinstance(node, ast.For)
            or node.orelse
            or len(node.body) != 1
            or not isinstance(node.target, ast.Name)
        ):
            return None
        call = node.iter
        if (
            not isinstance(call, ast.Call)
            or call.keywords
            or not isinstance(call.func, ast.Name)
            or call.func.id != "range"
            or len(call.args) not in (1, 2)
        ):
            return None
        values = [self._parallel_int(arg) for arg in call.args]
        if any(value is None for value in values):
            return None
        if len(values) == 1:
            start, stop = 0, values[0]
        else:
            start, stop = values
        assert start is not None and stop is not None
        count = stop - start
        if count < PARALLEL_MIN_ITERATIONS:
            return None

        reduction = node.body[0]
        if (
            not isinstance(reduction, ast.AugAssign)
            or not isinstance(reduction.target, ast.Name)
            or reduction.target.id == node.target.id
            or not isinstance(reduction.op, (ast.Add, ast.Sub))
        ):
            return None
        if not self._parallel_pure_expr(reduction.value, node.target.id):
            return None

        accumulator = reduction.target.id
        initialized = any(
            isinstance(stmt, ast.Assign)
            and any(
                isinstance(target, ast.Name)
                and target.id == accumulator
                and self._parallel_int(stmt.value) is not None
                for target in stmt.targets
            )
            for stmt in previous
        )
        if not initialized:
            return None
        symbol = "+" if isinstance(reduction.op, ast.Add) else "-"
        return start, stop, accumulator, symbol, reduction.value

    def _collect_parallel_work(self, tree: ast.Module) -> None:
        """Emit static work functions for loops that can use multiple cores."""
        self._parallel_loops = {}
        self._parallel_work = {}

        def collect(body: list[ast.stmt]) -> None:
            for index, stmt in enumerate(body):
                info = self._parallel_loop_info(stmt, body[:index])
                if info is None:
                    continue
                start, stop, accumulator, symbol, value = info
                name = f"k_par_reduce_{len(self._parallel_work) + 1}"
                assert isinstance(stmt, ast.For) and isinstance(stmt.target, ast.Name)
                self._parallel_loops[id(stmt)] = (name, start, stop, accumulator, symbol)
                self._parallel_work[name] = (stmt.target.id, value, symbol)

        collect(tree.body)
        # Plain top-level functions are safe too: the work expression is pure
        # and only reads the loop variable, so it needs no captured locals.
        for fi in self.funcs.values():
            if (
                fi.node is None
                or fi.is_native
                or fi.is_comptime
                or fi.is_method
                or fi.is_nested
                or fi.is_generator
                or fi.is_async
            ):
                continue
            collect(fi.body)

    def _emit_parallel_work(self) -> None:
        if not self._parallel_work:
            return
        self.lines.append("/* automatic parallel integer reductions */")
        saved_declared = self.declared
        saved_indent = self.current_indent
        for name, (target, value, symbol) in self._parallel_work.items():
            c_target = self._c_var(target)
            self.lines.append(f"static int64_t {name}(int64_t begin, int64_t end)")
            self.lines.append("{")
            self.declared = {c_target: INT}
            self.line(1, "int64_t __kasi_par_sum = 0;")
            self.line(
                1,
                f"for (int64_t {c_target} = begin; {c_target} < end; ++{c_target}) {{",
            )
            self.current_indent = 2
            code, ty = self.expr(value, {target: INT})
            self.line(2, f"__kasi_par_sum = (__kasi_par_sum) {symbol} {self.coerce(code, ty, INT)};")
            self.current_indent = 1
            self.line(1, "}")
            self.line(1, "return __kasi_par_sum;")
            self.lines.append("}")
            self.lines.append("")
        self.declared = saved_declared
        self.current_indent = saved_indent

    def _propagate_active(self, indent: int, target: Optional[str]) -> None:
        """Forward a pending exception from cleanup to an outer try/function."""
        if target is None:
            target = self._function_end
        if target:
            self.line(indent, f"if (k_exc_active) goto {target};")

    def _emit_finally_block(
        self,
        block: list[ast.stmt],
        indent: int,
        env: dict[str, Ty],
        target: Optional[str],
    ) -> None:
        """Emit a finally block without letting it jump to its own handler."""
        saved = self._exc_targets[:]
        self._exc_targets = []
        for child in block:
            self.stmt(child, indent, env)
        self._exc_targets = saved
        self._propagate_active(indent, target)

    def _push_finally(
        self, block: list[ast.stmt], target: Optional[str]
    ) -> Callable[[int, dict[str, Ty]], None]:
        def action(indent: int, env: dict[str, Ty]) -> None:
            self._emit_finally_block(block, indent, env, target)

        self._exit_actions.append(action)
        return action

    def _push_with_cleanup(
        self, manager: str, target: Optional[str]
    ) -> Callable[[int, dict[str, Ty]], None]:
        def action(indent: int, env: dict[str, Ty]) -> None:
            self.line(indent, f"(void)k_with_exit({manager}, k_none(), k_none());")
            self._propagate_active(indent, target)

        self._exit_actions.append(action)
        return action

    def _run_finally(self, indent: int, env: dict[str, Ty]) -> None:
        """Run pending finally/with cleanup before an early exit."""
        for action in reversed(self._exit_actions):
            action(indent, env)

    # ------------------------------------------------------------------ driver

    def generate(self, tree: ast.Module) -> str:
        heading = (
            "/* KASI transpiled C - readable, commented output. */"
            if self.transpile
            else "/* Generated by KASI Compiler - do not edit. */"
        )
        self.lines = [heading, '#include "kasi_runtime.h"', ""]
        self._compute_pure_functions(tree)
        self._find_memoizable_functions()
        self._collect_parallel_work(tree)
        self._collect_scope_declarations(tree)
        if self.transpile:
            self.lines.append("/* Inferred signatures: */")
            for fi in self.funcs.values():
                self.lines.append(
                    "/*   "
                    + self._prototype(fi).replace("KASI_EXPORT ", "")
                    + "; */"
                )
            self.lines.append("")

        # @kasi.native("header.h") contributes a normal C include.
        headers: set[str] = set()
        for fi in self.funcs.values():
            if fi.is_native and fi.native_header and fi.native_header not in headers:
                headers.add(fi.native_header)
                value = fi.native_header
                self.lines.append(
                    f"#include {value}"
                    if value.startswith("<") and value.endswith(">")
                    else f"#include {c_string(value)}"
                )
        if headers:
            self.lines.append("")

        if self._memo_funcs:
            self.lines.append("/* caches for pure recursive integer functions */")
            for cache in self._memo_funcs.values():
                self.lines.append(f"static int64_t {cache}[{MEMO_CACHE_SIZE}];")
            self.lines.append("")

        # First-class function values are initialised in kasi_init() and are
        # what decorators receive and return. Functions that are only called
        # directly keep their native, non-boxed fast path.
        value_names = self._functions_used_as_values(tree)
        export_fi_names = {
            value
            for info in self.modules.values()
            for kind, value in info.exports.values()
            if kind == "function"
        }
        module_constants: list[tuple[str, str, str, ast.expr]] = []
        for module_name, info in self.modules.items():
            for attr, node in info.constants.items():
                module_constants.append(
                    (module_name, attr, info.c_prefix + "_" + attr, node)
                )
        callable_funcs = [
            fi for fi in self.funcs.values()
            if not fi.is_nested
            and not fi.is_comptime
            and (
                self._is_decorated(fi)
                or fi.name in value_names
                or fi.name in export_fi_names
                or (fi.node is not None and fi.node.name in value_names)
            )
        ]
        if callable_funcs:
            self.lines.append("/* first-class function values */")
            for fi in callable_funcs:
                global_name = self._function_value_name(fi)
                self._function_values[fi.name] = global_name
                self.lines.append(f"KValue {global_name};")
            self.lines.append("")

        if module_constants:
            self.lines.append("/* module constants */")
            for _, _, cvar, _ in module_constants:
                self.lines.append(f"KValue {cvar};")
            self.lines.append("")

        # Nested and decorated functions emit boxed entry points after the
        # ordinary bodies. Declare them up front so callers can reference them
        # regardless of emission order.
        boxed_funcs = [
            fi for fi in self.funcs.values()
            if fi.is_nested and not fi.is_comptime
            or (not fi.is_comptime and fi.name in self._function_values)
        ]
        if boxed_funcs:
            self.lines.append("/* boxed callable entry points */")
            for fi in boxed_funcs:
                cname = self._c_name(fi.name)
                self.lines.append(
                    f"static KValue {cname}__value(KValue closure, int argc, "
                    "KValue *argv, KDict *kwargs);"
                )
            self.lines.append("")

        generator_funcs = [
            fi for fi in self.funcs.values()
            if fi.is_generator and not fi.is_comptime
        ]
        if generator_funcs:
            self.lines.append("/* generator resume entry points */")
            for fi in generator_funcs:
                self.lines.append(
                    f"static KValue {self._c_name(fi.name)}__resume("
                    "KGenerator *__kasi_gen);"
                )
            self.lines.append("")

        for fi in self.funcs.values():
            if fi.is_method or fi.is_nested:
                continue
            # The external header already declares native symbols.
            if fi.is_native and fi.native_header:
                continue
            self.lines.append(self._prototype(fi) + ";")
            if (
                self.guards
                and not fi.is_native
                and any(k_tag(ty) for _, ty in fi.params)
            ):
                self.lines.append(self._guard_prototype(fi) + ";")
        if self.metadata is not None:
            self.lines.append(
                "KASI_EXPORT const char kasi_metadata[] = "
                + c_string(self.metadata)
                + ";"
            )
        self.lines.append("")

        self._emit_parallel_work()

        # Native declarations have no KASI body; everything else is emitted.
        for fi in self.funcs.values():
            if fi.is_native or fi.is_method or fi.is_nested:
                continue
            if fi.is_generator:
                self._generator_wrapper(fi)
            else:
                self._function(fi)

        for fi in self.funcs.values():
            if fi.is_method and not fi.is_native:
                self._method(fi)

        if self.guards:
            for fi in self.funcs.values():
                if fi.is_native or fi.is_method or fi.is_nested or fi.is_generator or not fi.params:
                    continue
                self._guard(fi)

        # Boxed entry points make functions and methods usable as values.
        for fi in boxed_funcs:
            self._boxed_callable(fi)

        for fi in generator_funcs:
            self._generator_resume(fi)

        # Exported initialiser: embedders call this before using a library.
        self.lines.append("KASI_EXPORT void kasi_init(void)")
        self.lines.append("{")
        for cache in self._memo_funcs.values():
            self.line(
                1,
                f"for (int64_t i = 0; i < {MEMO_CACHE_SIZE}; ++i) "
                f"{cache}[i] = INT64_MIN;",
            )
        for name, bases in BUILTIN_CLASS_BASES.items():
            args = ", ".join([c_string(name), str(len(bases))] + [c_string(b) for b in bases])
            self.line(1, f"k_register_class({args});")
        for name, bases in self.inf.class_bases.items():
            args = ", ".join([c_string(name), str(len(bases))] + [c_string(b) for b in bases])
            self.line(1, f"k_register_class({args});")
        for fi in callable_funcs:
            self.line(
                1,
                f"{self._function_value_name(fi)} = "
                f"k_function_new({self._c_name(fi.name)}__value, k_none(), "
                f"{c_string(fi.name)});",
            )
        for fi in callable_funcs:
            if self._is_decorated(fi):
                self._apply_decorators(fi, 1)
        for module_name, info in self.modules.items():
            for attr, (kind, value) in info.exports.items():
                if kind == "function":
                    global_name = self._function_values.get(value)
                    if global_name is None:
                        continue
                    attr_value = global_name
                elif kind == "module":
                    attr_value = f"k_module_new({c_string(value)})"
                else:
                    continue
                self.line(
                    1,
                    f"k_module_set_attr(k_module_new({c_string(module_name)}), "
                    f"{c_string(attr)}, {attr_value});",
                )
        saved_indent = self.current_indent
        self.current_indent = 1
        for module_name, attr, cvar, node in module_constants:
            code, ty = self.expr(node, {})
            self.line(1, f"{cvar} = {self.wrap(code, ty)};")
            self.line(
                1,
                f"k_module_set_attr(k_module_new({c_string(module_name)}), "
                f"{c_string(attr)}, {cvar});",
            )
        self.current_indent = saved_indent
        for fi in self.funcs.values():
            if fi.is_method and not fi.is_native:
                trampoline = self._c_name(fi.name) + "__trampoline"
                if self._is_decorated(fi):
                    trampoline = self._c_name(fi.name) + "__decorated_trampoline"
                self.line(
                    1,
                    f"k_register_method({c_string(fi.class_name or '')}, "
                    f"{c_string(fi.method_name or '')}, {trampoline});",
                )
        self.lines.append("}")
        self.lines.append("")

        if not self.library:
            self.lines.append("int main(void)")
            self.lines.append("{")
            self.current_ret = NONE
            self.declared = {}
            env: dict[str, Ty] = {}
            self._current_function_name = None
            self._current_globals = set(self._global_names)
            self._scope_var = None
            self._push_local_funcs()
            end_label, previous_end = self._enter_function()
            self.line(1, "kasi_init();")
            for stmt in tree.body:
                if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    continue
                self.stmt(stmt, 1, env)
            self._leave_function(end_label, previous_end)
            self._pop_local_funcs()
            self._current_globals = set()
            self.line(1, "k_check_uncaught();")
            self.line(1, "k_exit(0);")
            self.lines.append("}")
        return "\n".join(self.lines) + "\n"

    @staticmethod
    def _c_name(name: str) -> str:
        return name.replace(".", "_")

    @staticmethod
    def _function_value_name(fi) -> str:
        return "g_kasi_func_" + fi.name.replace(".", "_")

    @staticmethod
    def _is_decorated(fi) -> bool:
        return bool(fi.decorators)

    def _push_local_funcs(self) -> None:
        self._local_funcs.append({})
        self._alias_stack.append(dict(self._aliases))

    def _pop_local_funcs(self) -> None:
        self._local_funcs.pop()
        self._aliases = self._alias_stack.pop()

    def _lookup_local_func(self, name: str) -> Optional[str]:
        for scope in reversed(self._local_funcs):
            if name in scope:
                return scope[name]
        return None

    def _enclosing_class(self, fi) -> str:
        current = fi
        while current is not None:
            if current.class_name:
                return current.class_name
            if not current.owner or current.owner not in self.funcs:
                return ""
            current = self.funcs[current.owner]
        return ""

    def _class_bases(self, name: str) -> list[str]:
        if name in self.inf.class_bases:
            return self.inf.class_bases[name]
        return list(BUILTIN_CLASS_BASES.get(name, ()))

    def _class_mro(self, name: str) -> list[str]:
        """C3-like depth-first MRO used to decide whether an __init__ exists."""
        result: list[str] = []
        seen: set[str] = set()

        def walk(current: str) -> None:
            if current in seen:
                return
            seen.add(current)
            result.append(current)
            for base in self._class_bases(current):
                walk(base)

        walk(name)
        return result

    def _has_init(self, name: str) -> bool:
        return any(f"{cls}.__init__" in self.funcs for cls in self._class_mro(name))

    def _prototype(self, fi) -> str:
        ret = ctype(fi.ret)
        params = ", ".join(f"{ctype(ty)} {name}" for name, ty in fi.params)
        prefix = "" if (fi.is_native and fi.native_header) else "KASI_EXPORT "
        return f"{prefix}{ret} {self._c_name(fi.name)}({params})"

    @staticmethod
    def _guard_prototype(fi) -> str:
        return (
            f"KASI_EXPORT KValue {CodeGen._c_name(fi.name)}__guard"
            "(KValue __self, int argc, KValue *argv, KDict *kwargs)"
        )

    def _guard(self, fi) -> None:
        """Emit a boxed fallback body plus a tag-guarded native fast path."""
        cname = self._c_name(fi.name)
        fixed = [
            (name, ty)
            for name, ty in fi.params
            if name not in (fi.vararg, fi.kwarg)
        ]
        if not any(k_tag(ty) for _, ty in fixed):
            return

        # Generic body: same source, compiled with every parameter boxed.
        self.lines.append(
            f"static KValue {cname}__dyn"
            "(KValue __self, int argc, KValue *argv, KDict *kwargs)"
        )
        self.lines.append("{")
        self.current_ret = DYN
        self.declared = {}
        env: dict[str, Ty] = {}
        end_label, previous_end = self._enter_function()
        for index, (name, _) in enumerate(fixed):
            self.line(1, f"KValue {name} = k_arg(argc, argv, {index});")
            self.declared[name] = DYN
            env[name] = DYN
        for stmt in fi.body:
            self.stmt(stmt, 1, env)
        self._leave_function(end_label, previous_end)
        self.line(1, "return k_none(); /* implicit generic return */")
        self.lines.append("}")
        self.lines.append("")

        # Fast path: check observed tags, then call the native specialization.
        self.lines.append(self._guard_prototype(fi))
        self.lines.append("{")
        conditions: list[str] = []
        native_args: list[str] = []
        for index, (_, ty) in enumerate(fixed):
            value = f"k_arg(argc, argv, {index})"
            if self.train:
                self.line(
                    1,
                    f"k_profile_event({c_string(fi.name)}, {index}, {value});",
                )
            tag = k_tag(ty)
            if tag:
                conditions.append(f"{value}.tag == {tag}")
                native_args.append(self.unwrap(value, ty))
        self.line(1, f"if ({' && '.join(conditions)}) {{")
        call = f"{cname}({', '.join(native_args)})"
        if fi.ret.kind == "none":
            self.line(2, f"(void)({call});")
            self.line(2, "return k_none();")
        else:
            self.line(2, f"return {self.wrap(call, fi.ret)};")
        self.line(1, "}")
        self.line(1, f"return {cname}__dyn(__self, argc, argv, kwargs);")
        self.lines.append("}")
        self.lines.append("")

    # ------------------------------------------------------------- generators

    @staticmethod
    def _generator_local_names(fi) -> set[str]:
        """Names that must survive a suspension, stored in a boxed locals dict."""
        names = {name for name, _ in fi.params} | set(fi.free_vars)
        for node in walk_own_body(fi.body):
            if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
                names.add(node.id)
            elif isinstance(node, ast.ExceptHandler) and node.name:
                names.add(node.name)
            elif isinstance(node, (ast.Import, ast.ImportFrom)):
                for alias in node.names:
                    names.add(alias.asname or alias.name.split(".")[0])
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                names.add(node.name)
        return names

    @staticmethod
    def _generator_labels(fi) -> tuple[dict[int, tuple[str, int]], list[tuple[str, int]]]:
        labels: dict[int, tuple[str, int]] = {}
        states: list[tuple[str, int]] = []
        for node in walk_own_body(fi.body):
            if isinstance(node, (ast.Yield, ast.YieldFrom, ast.Await)):
                label = f"k_gen_{CodeGen._c_name(fi.name)}_{len(states)}"
                labels[id(node)] = (label, len(states) + 1)
                states.append((label, len(states) + 1))
        return labels, states

    def _gen_load(self, name: str) -> str:
        ctx = self.gen_ctx or {}
        return (
            f"k_dict_get({ctx['locals']}, k_from_str(k_str_new({c_string(name)})))"
        )

    def _gen_set(self, name: str, code: str, ty: Ty, indent: Optional[int] = None) -> None:
        ctx = self.gen_ctx or {}
        self.line(
            self.current_indent if indent is None else indent,
            f"k_dict_set({ctx['locals']}, "
            f"k_from_str(k_str_new({c_string(name)})), {self.wrap(code, ty)});",
        )

    def _gen_persist(self, code: str, ty: Ty, tag: str, indent: Optional[int] = None) -> str:
        """Keep an internal temporary alive across a generator suspension."""
        key = f"__kasi_internal_{tag}_{self.counter}"
        self.counter += 1
        self._gen_set(key, code, ty, indent)
        return self._gen_load(key)

    def _generator_create(self, fi, call_parts: list[str]) -> str:
        locals_var = self.tmp()
        self.line(self.current_indent, f"KDict *{locals_var} = k_dict_new();")
        for (name, ty), code in zip(fi.params, call_parts):
            self.line(
                self.current_indent,
                f"k_dict_set({locals_var}, k_from_str(k_str_new({c_string(name)})), "
                f"{self.wrap(code, ty)});",
            )
        generator = self.tmp()
        self.line(
            self.current_indent,
            f"KValue {generator} = k_generator_new("
            f"{self._c_name(fi.name)}__resume, {locals_var});",
        )
        return generator

    def _generator_wrapper(self, fi) -> None:
        self.lines.append(self._prototype(fi))
        self.lines.append("{")
        locals_var = self.tmp()
        self.line(1, f"KDict *{locals_var} = k_dict_new();")
        for name, ty in fi.params:
            self.line(
                1,
                f"k_dict_set({locals_var}, k_from_str(k_str_new({c_string(name)})), "
                f"{self.wrap(name, ty)});",
            )
        generator = self.tmp()
        self.line(
            1,
            f"KValue {generator} = k_generator_new("
            f"{self._c_name(fi.name)}__resume, {locals_var});",
        )
        self.line(1, f"return {generator};")
        self.lines.append("}")
        self.lines.append("")

    def _generator_resume(self, fi) -> None:
        labels, states = self._generator_labels(fi)
        names = self._generator_local_names(fi)
        end_label, previous_end = self._enter_function()
        self.lines.append(
            f"static KValue {self._c_name(fi.name)}__resume(KGenerator *__kasi_gen)"
        )
        self.lines.append("{")
        cls = self._enclosing_class(fi)
        self._class_stack.append(cls)
        self.line(1, "KDict *__kasi_locals = __kasi_gen->locals;")
        self.line(1, "switch (__kasi_gen->state) {")
        # State 0 means "not started yet": fall through into the body. Any
        # other live state jumps back to the instruction after its yield.
        self.line(2, "case 0: break;")
        for label, state in states:
            self.line(2, f"case {state}: goto {label};")
        self.line(2, f"case -1: goto {end_label};")
        self.line(2, f"default: goto {end_label};")
        self.line(1, "}")

        saved_ctx = self.gen_ctx
        saved_declared = self.declared
        saved_ret = self.current_ret
        saved_name, saved_globals, saved_scope = (
            self._current_function_name,
            self._current_globals,
            self._scope_var,
        )
        self._current_function_name = fi.name
        self._current_globals = self._function_globals.get(fi.name, set())
        self._scope_var = None
        self.gen_ctx = {
            "gen": "__kasi_gen",
            "locals": "__kasi_locals",
            "labels": labels,
            "names": names,
        }
        self.current_ret = DYN
        self.declared = {}
        env: dict[str, Ty] = {name: DYN for name in names}
        self._push_local_funcs()
        for stmt in fi.body:
            self.stmt(stmt, 1, env)
        self._pop_local_funcs()
        self._class_stack.pop()
        self.gen_ctx = saved_ctx
        self._leave_function(end_label, previous_end)
        self.line(0, "__kasi_gen->result = k_none();")
        self.line(0, "__kasi_gen->state = -1;")
        self.line(0, "return k_none();")
        self.lines.append("}")
        self.lines.append("")
        self.declared = saved_declared
        self.current_ret = saved_ret
        self._current_function_name = saved_name
        self._current_globals = saved_globals
        self._scope_var = saved_scope

    def _gen_yield(self, node, code: str, ty: Ty) -> tuple[str, Ty]:
        label, state = (self.gen_ctx or {})["labels"][id(node)]
        gen = (self.gen_ctx or {})["gen"]
        self.line(self.current_indent, f"{gen}->value = {self.wrap(code, ty)};")
        self.line(self.current_indent, f"{gen}->state = {state};")
        self.line(self.current_indent, f"return {gen}->value;")
        self.line(self.current_indent, f"{label}: ;")
        return f"{gen}->value", DYN

    def _gen_yield_from(self, node, code: str, ty: Ty) -> tuple[str, Ty]:
        indent = self.current_indent
        # The iterator must live in boxed locals: a `goto` back into this loop
        # after a suspension would otherwise leave a plain C temporary stale.
        iterator = self._gen_persist(
            f"k_iter({self.wrap(code, ty)})", GEN, "yieldfrom", indent
        )
        item = self.tmp()
        self.line(indent, "for (;;) {")
        self.line(indent + 1, f"KValue {item} = k_iter_next_or_none({iterator});")
        self._check_exc(indent + 1)
        self.line(indent + 1, f"if ({item}.tag == K_NONE) break;")
        self.current_indent = indent + 1
        self._gen_yield(node, item, DYN)
        self.current_indent = indent
        self.line(indent, "}")
        return f"k_generator_result({iterator})", DYN

    def _function(self, fi) -> None:
        self.current_ret = fi.ret
        self.declared = {name: ty for name, ty in fi.params}
        env = {name: ty for name, ty in fi.params}
        saved_name, saved_globals, saved_scope = (
            self._current_function_name,
            self._current_globals,
            self._scope_var,
        )
        self._current_function_name = fi.name
        self._current_globals = self._function_globals.get(fi.name, set())
        self._scope_var = None
        self._push_local_funcs()
        self.lines.append(self._prototype(fi))
        self.lines.append("{")
        end_label, previous_end = self._enter_function()
        self._open_scope(
            fi,
            {name: self.wrap(name, ty) for name, ty in fi.params},
        )
        for stmt in fi.body:
            self.stmt(stmt, 1, env)
        self._leave_function(end_label, previous_end)
        if fi.ret != NONE:
            fallback = self._zero(fi.ret)
            self.line(1, f"return {fallback}; /* implicit return */")
        self.lines.append("}")
        self.lines.append("")
        self._pop_local_funcs()
        self._current_function_name = saved_name
        self._current_globals = saved_globals
        self._scope_var = saved_scope

    def _method(self, fi) -> None:
        """Emit a boxed method body plus the KMethodEx trampoline."""
        cname = self._c_name(fi.name)
        self.lines.append(
            f"KValue {cname}(KValue __kasi_self, int argc, KValue *argv, KDict *kwargs)"
        )
        self.lines.append("{")
        self.current_ret = DYN
        self.declared = {}
        env: dict[str, Ty] = {}
        self._class_stack.append(fi.class_name or "")
        saved_name, saved_globals, saved_scope = (
            self._current_function_name,
            self._current_globals,
            self._scope_var,
        )
        self._current_function_name = fi.name
        self._current_globals = self._function_globals.get(fi.name, set())
        self._scope_var = None
        self._push_local_funcs()
        end_label, previous_end = self._enter_function()
        fixed = [name for name, _ in fi.params if name not in (fi.vararg, fi.kwarg)]
        if fi.is_generator:
            # Bind the receiver and arguments into the generator's boxed
            # locals, then return a lazy generator instead of running the body.
            locals_var = self.tmp()
            self.line(1, f"KDict *{locals_var} = k_dict_new();")
            for index, name in enumerate(fixed):
                source = "__kasi_self" if index == 0 else f"k_arg(argc, argv, {index - 1})"
                self.line(
                    1,
                    f"k_dict_set({locals_var}, k_from_str(k_str_new({c_string(name)})), "
                    f"{source});",
                )
            if fi.vararg:
                start = max(len(fixed) - 1, 0)
                items = self.tmp()
                self.line(1, f"KList *{items} = k_list_new();")
                self.line(
                    1,
                    f"for (int64_t __kasi_i = {start}; __kasi_i < argc; ++__kasi_i) "
                    f"k_list_append({items}, k_arg(argc, argv, (int)__kasi_i));",
                )
                self.line(
                    1,
                    f"k_dict_set({locals_var}, "
                    f"k_from_str(k_str_new({c_string(fi.vararg)})), "
                    f"k_from_list({items}));",
                )
            if fi.kwarg:
                self.line(
                    1,
                    f"k_dict_set({locals_var}, "
                    f"k_from_str(k_str_new({c_string(fi.kwarg)})), "
                    f"k_from_dict(kwargs));",
                )
            generator = self.tmp()
            self.line(
                1,
                f"KValue {generator} = k_generator_new({cname}__resume, {locals_var});",
            )
            self.line(1, f"return {generator};")
        else:
            for index, name in enumerate(fixed):
                if index == 0:
                    source = "__kasi_self"
                else:
                    source = f"k_arg(argc, argv, {index - 1})"
                self.line(1, f"KValue {name} = {source};")
                self.declared[name] = DYN
                env[name] = DYN
            if fi.vararg:
                start = max(len(fixed) - 1, 0)
                self.line(1, f"KList *{fi.vararg} = k_list_new();")
                self.line(
                    1,
                    f"for (int64_t __kasi_i = {start}; __kasi_i < argc; ++__kasi_i) "
                    f"k_list_append({fi.vararg}, k_arg(argc, argv, (int)__kasi_i));",
                )
                self.declared[fi.vararg] = LIST(DYN)
                env[fi.vararg] = LIST(DYN)
            if fi.kwarg:
                self.line(1, f"KDict *{fi.kwarg} = kwargs;")
                self.declared[fi.kwarg] = DICT
                env[fi.kwarg] = DICT
            self._open_scope(
                fi, {name: name for name in fixed}
            )
            for stmt in fi.body:
                self.stmt(stmt, 1, env)
            self.line(1, "return k_none(); /* implicit return */")
        self._leave_function(end_label, previous_end)
        self.lines.append("}")
        self.lines.append("")
        self._class_stack.pop()
        self._pop_local_funcs()
        self._current_function_name = saved_name
        self._current_globals = saved_globals
        self._scope_var = saved_scope
        self.lines.append(
            f"static KValue {cname}__trampoline(KValue self, int argc, KValue *argv, "
            "KDict *kwargs) {"
        )
        self.line(1, f"return {cname}(self, argc, argv, kwargs);")
        self.lines.append("}")
        self.lines.append("")

    def _boxed_callable(self, fi) -> None:
        """Emit a KValue entry point so a function can be passed to decorators."""
        cname = self._c_name(fi.name)
        self.lines.append(
            f"KValue {cname}__body(KValue __kasi_closure, int argc, "
            "KValue *argv, KDict *kwargs)"
        )
        self.lines.append("{")
        self.current_ret = DYN
        self.declared = {}
        env: dict[str, Ty] = {}
        cls = self._enclosing_class(fi)
        self._class_stack.append(cls)
        saved_name, saved_globals, saved_scope = (
            self._current_function_name,
            self._current_globals,
            self._scope_var,
        )
        self._current_function_name = fi.name
        self._current_globals = self._function_globals.get(fi.name, set())
        self._scope_var = None
        self._push_local_funcs()
        end_label, previous_end = self._enter_function()

        if fi.is_native:
            args: list[str] = []
            for index, (name, ty) in enumerate(fi.params):
                if name in (fi.vararg, fi.kwarg):
                    continue
                code = f"k_arg(argc, argv, {index})"
                args.append(self.unwrap(code, ty))
            call = f"{cname}({', '.join(args)})"
            if fi.ret.kind == "none":
                self.line(1, f"(void)({call});")
                self.line(1, "return k_none();")
            else:
                self.line(1, f"KValue __kasi_result = {self.wrap(call, fi.ret)};")
                self.line(1, "if (k_exc_active) goto " + end_label + ";")
                self.line(1, "return __kasi_result;")
        elif fi.is_generator:
            # A boxed generator must carry its captured scope into the resume
            # state machine instead of running its body eagerly.
            locals_var = self.tmp()
            self.line(1, f"KDict *{locals_var} = k_dict_new();")
            for name in fi.free_vars:
                key = c_string(name)
                self.line(
                    1,
                    f"k_dict_set({locals_var}, k_from_str(k_str_new({key})), "
                    f"(__kasi_closure.tag == K_DICT) ? "
                    f"k_dict_get(__kasi_closure.as.d, "
                    f"k_from_str(k_str_new({key}))) : k_none());",
                )
            fixed = [name for name, _ in fi.params if name not in (fi.vararg, fi.kwarg)]
            for index, name in enumerate(fixed):
                self.line(
                    1,
                    f"k_dict_set({locals_var}, k_from_str(k_str_new({c_string(name)})), "
                    f"k_arg(argc, argv, {index}));",
                )
            if fi.vararg:
                start = max(len(fixed), 0)
                items = self.tmp()
                self.line(1, f"KList *{items} = k_list_new();")
                self.line(
                    1,
                    f"for (int64_t __kasi_i = {start}; __kasi_i < argc; ++__kasi_i) "
                    f"k_list_append({items}, k_arg(argc, argv, (int)__kasi_i));",
                )
                self.line(
                    1,
                    f"k_dict_set({locals_var}, "
                    f"k_from_str(k_str_new({c_string(fi.vararg)})), "
                    f"k_from_list({items}));",
                )
            if fi.kwarg:
                self.line(
                    1,
                    f"k_dict_set({locals_var}, "
                    f"k_from_str(k_str_new({c_string(fi.kwarg)})), "
                    f"k_from_dict(kwargs));",
                )
            generator = self.tmp()
            self.line(
                1,
                f"KValue {generator} = k_generator_new({cname}__resume, {locals_var});",
            )
            self.line(1, f"return {generator};")
        else:
            for name in fi.free_vars:
                self.line(
                    1,
                    f"KValue {name} = (__kasi_closure.tag == K_DICT) ? "
                    f"k_dict_get(__kasi_closure.as.d, "
                    f"k_from_str(k_str_new({c_string(name)}))) : k_none();",
                )
                self.declared[name] = DYN
                env[name] = DYN
            fixed = [name for name, _ in fi.params if name not in (fi.vararg, fi.kwarg)]
            for index, name in enumerate(fixed):
                self.line(1, f"KValue {name} = k_arg(argc, argv, {index});")
                self.declared[name] = DYN
                env[name] = DYN
            if fi.vararg:
                start = max(len(fixed), 0)
                self.line(1, f"KList *{fi.vararg} = k_list_new();")
                self.line(
                    1,
                    f"for (int64_t __kasi_i = {start}; __kasi_i < argc; ++__kasi_i) "
                    f"k_list_append({fi.vararg}, k_arg(argc, argv, (int)__kasi_i));",
                )
                self.declared[fi.vararg] = LIST(DYN)
                env[fi.vararg] = LIST(DYN)
            if fi.kwarg:
                self.line(1, f"KDict *{fi.kwarg} = kwargs;")
                self.declared[fi.kwarg] = DICT
                env[fi.kwarg] = DICT
            captured = self._function_captured.get(fi.name)
            if captured or self._function_nonlocals.get(fi.name):
                self.line(
                    1,
                    "KDict *__kasi_scope = (__kasi_closure.tag == K_DICT) ? "
                    "__kasi_closure.as.d : k_dict_new();",
                )
                self._scope_var = "__kasi_scope"
                bound = {name for name, _ in fi.params} | set(fi.free_vars)
                for name in captured or set():
                    if name not in bound:
                        continue
                    self.line(
                        1,
                        f"k_dict_set(__kasi_scope, k_from_str(k_str_new({c_string(name)})), "
                        f"{name});",
                    )
            for stmt in fi.body:
                self.stmt(stmt, 1, env)
            self.line(1, "return k_none(); /* implicit return */")

        self._leave_function(end_label, previous_end)
        self.lines.append("}")
        self.lines.append("")
        self._pop_local_funcs()
        self._class_stack.pop()
        self._current_function_name = saved_name
        self._current_globals = saved_globals
        self._scope_var = saved_scope

        self.lines.append(
            f"static KValue {cname}__value(KValue closure, int argc, "
            "KValue *argv, KDict *kwargs) {"
        )
        self.line(1, f"return {cname}__body(closure, argc, argv, kwargs);")
        self.lines.append("}")
        self.lines.append("")

        if fi.is_method and self._is_decorated(fi):
            self.lines.append(
                f"static KValue {cname}__decorated_trampoline(KValue self, int argc, "
                "KValue *argv, KDict *kwargs) {"
            )
            receiver_args = self.tmp()
            self.line(1, f"KList *{receiver_args} = k_list_new();")
            self.line(1, f"k_list_append({receiver_args}, self);")
            self.line(
                1,
                f"for (int64_t __kasi_i = 0; __kasi_i < argc; ++__kasi_i) "
                f"k_list_append({receiver_args}, k_arg(argc, argv, (int)__kasi_i));",
            )
            self.line(
                1,
                f"return k_call_function_value({self._function_value_name(fi)}, "
                f"(int){receiver_args}->len, {receiver_args}->items, kwargs);",
            )
            self.lines.append("}")
            self.lines.append("")

    def _decorator_value(self, decorator: ast.expr, indent: int) -> str:
        """Evaluate a decorator expression into a callable KValue."""
        if isinstance(decorator, ast.Name):
            local = self._lookup_local_func(decorator.id)
            if local is not None:
                return local
            fi = self.funcs.get(decorator.id)
            if fi is not None and not fi.is_nested and fi.name in self._function_values:
                return self._apply_decorators(fi, indent)
            self.warn(decorator, f"decorator {decorator.id!r} is unavailable; using None")
            return "k_none()"
        if isinstance(decorator, ast.Attribute):
            base, base_ty = self.expr(decorator.value, {})
            temp = self.tmp()
            saved = self.current_indent
            self.current_indent = indent
            self.line(indent, f"KValue {temp} = k_attr({self.wrap(base, base_ty)}, "
                              f"{c_string(decorator.attr)});")
            self.current_indent = saved
            return temp
        if isinstance(decorator, ast.Call):
            callee = self._decorator_value(decorator.func, indent)
            saved = self.current_indent
            self.current_indent = indent
            args = [self.wrap(*self.expr(arg, {})) for arg in decorator.args]
            self.current_indent = saved
            temp = self.tmp()
            self.line(
                indent,
                f"KValue {temp} = k_call_function_value({callee}, {len(args)}, "
                f"(KValue[]){{{', '.join(args)}}}, k_dict_new());",
            )
            return temp
        self.warn(decorator, "decorator expression is unsupported; using None")
        return "k_none()"

    def _apply_decorators(self, fi, indent: int) -> str:
        """Apply a function's decorators in Python's bottom-up order."""
        global_name = self._function_values.get(fi.name)
        if global_name is None:
            self.warn(fi.node or fi, f"decorated function {fi.name!r} has no value")
            return "k_none()"
        if fi.name in self._resolved_decorators:
            return global_name
        if fi.name in self._resolving_decorators:
            self.warn(fi.node or fi, f"cyclic decorator on {fi.name!r}")
            return global_name
        self._resolving_decorators.add(fi.name)
        for decorator in reversed(fi.decorators):
            deco = self._decorator_value(decorator, indent)
            temp = self.tmp()
            self.line(indent, f"KValue {temp} = {global_name};")
            self.line(
                indent,
                f"{global_name} = k_call_function_value({deco}, 1, "
                f"(KValue[]){{{temp}}}, k_dict_new());",
            )
        self._resolving_decorators.discard(fi.name)
        self._resolved_decorators.add(fi.name)
        return global_name

    # ------------------------------------------------------------- conversions

    def _zero(self, ty: Ty) -> str:
        return {
            "int": "0",
            "float": "0.0",
            "bool": "false",
            "str": "k_str_new(\"\")",
            "list": "k_list_from(0)",
            "range": "k_list_from(0)",
            "dict": "k_dict_new()",
            "object": "k_none()",
            "module": "k_none()",
            "generator": "k_none()",
            "dynamic": "k_none()",
            "none": "",
        }[ty.kind]

    def wrap(self, code: str, ty: Ty) -> str:
        """Convert a native value to a dynamic KValue."""
        if ty.kind == "dynamic":
            return code
        if ty.kind == "int":
            return f"k_from_int64((int64_t)({code}))"
        if ty.kind == "bool":
            return f"k_from_bool((bool)({code}))"
        if ty.kind == "float":
            return f"k_from_double((double)({code}))"
        if ty.kind == "str":
            return f"k_from_str({code})"
        if ty.kind == "list" or ty.kind == "range":
            return f"k_from_list({code})"
        if ty.kind == "dict":
            return f"k_from_dict({code})"
        if ty.kind in ("object", "module", "generator"):
            return code
        return "k_none()"

    def unwrap(self, code: str, ty: Ty) -> str:
        """Extract a native value from a dynamic KValue."""
        if ty.kind == "dynamic":
            return code
        if ty.kind == "int":
            return f"k_as_int64({code})"
        if ty.kind == "float":
            return f"k_as_double({code})"
        if ty.kind == "bool":
            return f"k_as_bool({code})"
        if ty.kind == "str":
            return f"k_as_str({code})"
        if ty.kind == "list" or ty.kind == "range":
            return f"k_as_list({code})"
        if ty.kind == "dict":
            return f"k_as_dict({code})"
        if ty.kind in ("object", "module", "generator"):
            return code
        return code

    def coerce(self, code: str, src: Ty, dst: Ty) -> str:
        if src == dst:
            return code
        if dst.kind == "dynamic":
            return self.wrap(code, src)
        if src.kind == "dynamic":
            return self.unwrap(code, dst)
        if is_num(src) and is_num(dst):
            return f"(({ctype(dst)})({code}))"
        if src.kind == "str" and dst.kind == "str":
            return code
        if src.kind == "list" and dst.kind == "list":
            return code
        return self.wrap(code, src)

    def as_cond(self, code: str, ty: Ty) -> str:
        if ty.kind == "bool":
            return code
        if is_num(ty):
            return f"(({code}) != 0)"
        return f"k_truthy({self.wrap(code, ty)})"

    # ------------------------------------------------------------- expressions

    def expr(self, node: ast.AST, env: dict[str, Ty]) -> tuple[str, Ty]:
        if isinstance(node, ast.Constant):
            value = node.value
            if type(value) is bool:
                return ("true" if value else "false"), BOOL
            if type(value) is int:
                return f"((int64_t)({value}))", INT
            if type(value) is float:
                return f"((double)({value!r}))", FLOAT
            if type(value) is str:
                return f"k_str_new({c_string(value)})", STR
            return "k_none()", NONE

        if isinstance(node, ast.Name):
            if self._in_global(node.id):
                return f"k_global_get({c_string(node.id)})", DYN
            if self._in_nonlocal(node.id) or self._in_scope(node.id):
                return self._scope_get(node.id), DYN
            if self.gen_ctx and node.id in self.gen_ctx["names"]:
                return self._gen_load(node.id), DYN
            ty = env.get(node.id, DYN)
            name = self._c_var(node.id)
            if name not in self.declared:
                fi = self.funcs.get(node.id)
                if fi is not None and not fi.is_nested and fi.name in self._function_values:
                    return self._function_values[fi.name], DYN
                self.warn(node, f"name {node.id!r} was never assigned; using dynamic None")
                return "k_none()", DYN
            return name, ty

        if isinstance(node, ast.BinOp):
            return self.binop(node, env)

        if isinstance(node, ast.UnaryOp):
            code, ty = self.expr(node.operand, env)
            if isinstance(node.op, ast.Not):
                return f"(!{self.as_cond(code, ty)})", BOOL
            if isinstance(node.op, (ast.USub, ast.UAdd)):
                if is_num(ty):
                    symbol = "-" if isinstance(node.op, ast.USub) else "+"
                    return f"({symbol}({code}))", ty
                func = "k_neg" if isinstance(node.op, ast.USub) else "k_pos"
                return f"{func}({self.wrap(code, ty)})", DYN
            if isinstance(node.op, ast.Invert) and ty.kind == "int":
                return f"(~({code}))", INT
            self.warn(node, "unsupported unary operator; using dynamic fallback")
            return self.wrap(code, ty), DYN

        if isinstance(node, ast.BoolOp):
            parts = []
            for value in node.values:
                code, ty = self.expr(value, env)
                parts.append(self.as_cond(code, ty))
            joiner = " && " if isinstance(node.op, ast.And) else " || "
            return "(" + joiner.join(parts) + ")", BOOL

        if isinstance(node, ast.Compare):
            left_code, left_ty = self.expr(node.left, env)
            results = []
            for op, comparator in zip(node.ops, node.comparators):
                right_code, right_ty = self.expr(comparator, env)
                results.append(self.compare(op, left_code, left_ty, right_code, right_ty))
                left_code, left_ty = right_code, right_ty
            return "(" + " && ".join(results) + ")" if results else "true", BOOL

        if isinstance(node, ast.List):
            items = [self.wrap(*self.expr(e, env)) for e in node.elts]
            elem_ty = self.inf.infer_expr(node, env).elem or DYN
            call = f"k_list_from({len(items)}" + "".join(f", {i}" for i in items) + ")"
            return call, LIST(elem_ty)

        if isinstance(node, ast.Dict):
            items: list[str] = []
            for key, value in zip(node.keys, node.values):
                key_code, key_ty = self.expr(key, env)
                value_code, value_ty = self.expr(value, env)
                items += [self.wrap(key_code, key_ty), self.wrap(value_code, value_ty)]
            call = f"k_dict_from({len(node.keys)}" + "".join(f", {i}" for i in items) + ")"
            inferred = self.inf.infer_expr(node, env)
            return call, inferred if inferred.kind == "dict" else DICT

        if isinstance(node, (ast.ListComp, ast.DictComp)):
            return self.comprehension(node, env)

        if isinstance(node, ast.Starred):
            code, ty = self.expr(node.value, env)
            return code, ty

        if isinstance(node, ast.Yield):
            code, ty = (
                self.expr(node.value, env)
                if node.value is not None
                else ("k_none()", NONE)
            )
            if self.gen_ctx is None:
                self.warn(node, "yield outside a generator; yielded dynamic None")
                return "k_none()", DYN
            return self._gen_yield(node, code, ty)

        if isinstance(node, ast.YieldFrom):
            code, ty = self.expr(node.value, env)
            if self.gen_ctx is None:
                self.warn(node, "yield from outside a generator; yielded dynamic None")
                return "k_none()", DYN
            return self._gen_yield_from(node, code, ty)

        if isinstance(node, ast.Await):
            code, ty = self.expr(node.value, env)
            if self.gen_ctx is None:
                self.warn(node, "await outside a coroutine; yielded dynamic None")
                return "k_none()", DYN
            return self._gen_yield_from(node, code, ty)

        if isinstance(node, ast.Subscript):
            base, base_ty = self.expr(node.value, env)
            if isinstance(node.slice, ast.Slice):
                return self._slice_expr(base, base_ty, node.slice, env)
            index, index_ty = self.expr(node.slice, env)
            idx = self.coerce(index, index_ty, INT)
            if base_ty.kind in ("list", "range"):
                value = f"k_list_get({base}, {idx})"
                elem = base_ty.elem or (INT if base_ty.kind == "range" else DYN)
                return self.unwrap(value, elem), elem
            if base_ty.kind == "dict":
                value = f"k_dict_get({base}, {self.wrap(index, index_ty)})"
                elem = base_ty.elem or DYN
                return self.unwrap(value, elem), elem
            if base_ty.kind == "str":
                return f"k_str_char({base}, {idx})", STR
            return f"k_getitem({self.wrap(base, base_ty)}, {self.wrap(index, index_ty)})", DYN

        if isinstance(node, ast.NamedExpr):
            code, ty = self.expr(node.value, env)
            target = node.target
            if isinstance(target, ast.Name):
                if self._in_global(target.id):
                    self.line(
                        self.current_indent,
                        f"k_global_set({c_string(target.id)}, {self.wrap(code, ty)});",
                    )
                    env[target.id] = DYN
                    return f"k_global_get({c_string(target.id)})", DYN
                if self._in_nonlocal(target.id):
                    self._scope_set(target.id, code, ty, self.current_indent)
                    env[target.id] = DYN
                    return self._scope_get(target.id), DYN
                name = self._c_var(target.id)
                if self.gen_ctx and target.id in self.gen_ctx["names"]:
                    self._gen_set(target.id, code, ty, self.current_indent)
                    env[target.id] = DYN
                    return self._gen_load(target.id), DYN
                if name not in self.declared:
                    temp = self.tmp()
                    self.line(self.current_indent, f"{ctype(ty)} {temp} = {code};")
                    self.line(self.current_indent, f"{ctype(ty)} {name} = {temp};")
                    self.declared[name] = ty
                else:
                    temp = self.tmp()
                    declared_ty = self.declared[name]
                    self.line(self.current_indent, f"{ctype(declared_ty)} {temp} = {self.coerce(code, ty, declared_ty)};")
                    self.line(self.current_indent, f"{name} = {temp};")
                    ty = declared_ty
                env[target.id] = ty
                return name, ty
            self.warn(node, "walrus target must be a simple name")
            return code, ty

        if isinstance(node, ast.Call):
            return self.call(node, env)

        if isinstance(node, ast.IfExp):
            cond, cond_ty = self.expr(node.test, env)
            a, at = self.expr(node.body, env)
            b, bt = self.expr(node.orelse, env)
            result = self.inf.unify(at, bt) if hasattr(self.inf, "unify") else DYN
            if at == bt:
                return f"({self.as_cond(cond, cond_ty)} ? {a} : {b})", at
            return f"k_select({self.as_cond(cond, cond_ty)}, {self.wrap(a, at)}, {self.wrap(b, bt)})", DYN

        if isinstance(node, ast.JoinedStr):
            result = "k_str_new(\"\")"
            for part in node.values:
                if isinstance(part, ast.Constant) and isinstance(part.value, str):
                    piece = f"k_str_new({c_string(part.value)})"
                elif isinstance(part, ast.FormattedValue):
                    code, ty = self.expr(part.value, env)
                    piece = f"k_to_str({self.wrap(code, ty)})"
                else:
                    piece = 'k_str_new("")'
                result = f"k_str_concat({result}, {piece})"
            return result, STR

        if isinstance(node, ast.Attribute):
            module = self._builtin_module_of(node.value)
            if module == "math" and node.attr in MATH_CONSTANTS:
                return MATH_CONSTANTS[node.attr], FLOAT
            kind = self._module_attr_kind(node)
            base, base_ty = self.expr(node.value, env)
            if kind:
                return (
                    f"k_module_attr({self.wrap(base, base_ty)}, "
                    f"{c_string(node.attr)})",
                    MODULE if kind == "module" else DYN,
                )
            return f"k_attr({self.wrap(base, base_ty)}, {c_string(node.attr)})", DYN

        self.warn(node, f"{type(node).__name__} expression is not supported; yielded dynamic None")
        return "k_none()", DYN

    def _slice_expr(
        self, base: str, base_ty: Ty, node: ast.Slice, env: dict[str, Ty]
    ) -> tuple[str, Ty]:
        """Lower ``a[start:stop:step]`` with Python's clamping rules."""
        values: list[tuple[str, bool]] = []
        for attribute in ("lower", "upper", "step"):
            part = getattr(node, attribute)
            if part is None:
                values.append(("((int64_t)0)", False))
            else:
                code, ty = self.expr(part, env)
                values.append((self.coerce(code, ty, INT), True))
        start, has_start = values[0]
        stop, has_stop = values[1]
        step, has_step = values[2]
        arguments = (
            f"{start}, {stop}, {step}, "
            f"{str(has_start).lower()}, {str(has_stop).lower()}, {str(has_step).lower()}"
        )
        if base_ty.kind in ("list", "range"):
            elem = base_ty.elem or (INT if base_ty.kind == "range" else DYN)
            return f"k_list_slice({base}, {arguments})", LIST(elem)
        if base_ty.kind == "str":
            return f"k_str_slice({base}, {arguments})", STR
        return f"k_slice_dyn({self.wrap(base, base_ty)}, {arguments})", DYN

    def comprehension(
        self, node: ast.ListComp | ast.DictComp, env: dict[str, Ty]
    ) -> tuple[str, Ty]:
        """Lower a comprehension into explicit C loops around a temp collection."""
        is_dict = isinstance(node, ast.DictComp)
        temp = self.tmp()
        declaration = "KDict *" if is_dict else "KList *"
        initial = "k_dict_new()" if is_dict else "k_list_new()"
        self.line(self.current_indent, f"{declaration}{temp} = {initial};")
        value_type = [DYN]

        if is_dict:
            def emit_item(local: dict[str, Ty]) -> None:
                key_code, key_ty = self.expr(node.key, local)  # type: ignore[attr-defined]
                value_code, value_ty = self.expr(node.value, local)  # type: ignore[attr-defined]
                value_type[0] = value_ty
                self.line(
                    self.current_indent,
                    f"k_dict_set({temp}, {self.wrap(key_code, key_ty)}, "
                    f"{self.wrap(value_code, value_ty)});",
                )
        else:
            def emit_item(local: dict[str, Ty]) -> None:
                code, ty = self.expr(node.elt, local)  # type: ignore[attr-defined]
                value_type[0] = ty
                self.line(
                    self.current_indent,
                    f"k_list_append({temp}, {self.wrap(code, ty)});",
                )

        self._emit_comp_generators(node.generators, 0, dict(env), emit_item)
        return (temp, MAP(value_type[0]) if is_dict else LIST(value_type[0]))

    def _emit_comp_generators(
        self,
        generators: list[ast.comprehension],
        index: int,
        env: dict[str, Ty],
        emit_item,
    ) -> None:
        if index == len(generators):
            emit_item(env)
            return

        generator = generators[index]
        indent = self.current_indent
        local = dict(env)
        target_name = generator.target.id if isinstance(generator.target, ast.Name) else self.tmp()
        iterable_node = generator.iter

        if (
            isinstance(iterable_node, ast.Call)
            and isinstance(iterable_node.func, ast.Name)
            and iterable_node.func.id == "range"
        ):
            args = [self.expr(arg, local) for arg in iterable_node.args]
            if len(args) == 1:
                start = "((int64_t)0)"
                stop = self.coerce(args[0][0], args[0][1], INT)
                step = "((int64_t)1)"
            elif len(args) == 2:
                start = self.coerce(args[0][0], args[0][1], INT)
                stop = self.coerce(args[1][0], args[1][1], INT)
                step = "((int64_t)1)"
            else:
                start = self.coerce(args[0][0], args[0][1], INT)
                stop = self.coerce(args[1][0], args[1][1], INT)
                step = self.coerce(args[2][0], args[2][1], INT)
            start_var = self.tmp()
            stop_var = self.tmp()
            step_var = self.tmp()
            self.line(indent, f"int64_t {start_var} = {start};")
            self.line(indent, f"int64_t {stop_var} = {stop};")
            self.line(indent, f"int64_t {step_var} = {step};")
            condition = (
                f"({target_name}) < ({stop_var})"
                if len(args) < 3
                else (
                    f"(({step_var}) > 0 ? ({target_name}) < ({stop_var}) "
                    f": ({target_name}) > ({stop_var}))"
                )
            )
            self.line(
                indent,
                f"for (int64_t {target_name} = {start_var}; {condition}; "
                f"{target_name} += ({step_var})) {{",
            )
            self.declared[target_name] = INT
            local[target_name] = INT
            body_indent = indent + 1
        else:
            iterable, iterable_ty = self.expr(iterable_node, local)
            if iterable_ty.kind == "list":
                element = iterable_ty.elem or DYN
                items = self.tmp()
                self.line(indent, f"KList *{items} = {iterable};")
                loop_index = self.tmp()
                self.line(
                    indent,
                    f"for (int64_t {loop_index} = 0; "
                    f"{loop_index} < {items}->len; ++{loop_index}) {{",
                )
                value = f"{items}->items[{loop_index}]"
                if element.kind != "dynamic":
                    value = self.unwrap(value, element)
                self._assign_loop_target(
                    generator.target, target_name, value, element, indent + 1, local
                )
                body_indent = indent + 1
            else:
                iterator = self.tmp()
                item = self.tmp()
                self.line(
                    indent,
                    f"KValue {iterator} = k_iter({self.wrap(iterable, iterable_ty)});",
                )
                self.line(indent, "for (;;) {")
                self.line(indent + 1, f"KValue {item} = k_iter_next_or_none({iterator});")
                self._check_exc(indent + 1)
                self.line(indent + 1, f"if ({item}.tag == K_NONE) break;")
                self._assign_loop_target(
                    generator.target, target_name, item, DYN, indent + 1, local
                )
                body_indent = indent + 1

        self.current_indent = body_indent
        for condition in generator.ifs:
            cond_code, cond_ty = self.expr(condition, local)
            self.line(self.current_indent, f"if ({self.as_cond(cond_code, cond_ty)}) {{")
            self.current_indent += 1
        self._emit_comp_generators(generators, index + 1, local, emit_item)
        for _ in generator.ifs:
            self.current_indent -= 1
            self.line(self.current_indent, "}")
        self.current_indent = indent
        self.line(indent, "}")

    def binop(self, node: ast.BinOp, env: dict[str, Ty]) -> tuple[str, Ty]:
        left, lt = self.expr(node.left, env)
        right, rt = self.expr(node.right, env)
        op = node.op

        if isinstance(op, ast.Add):
            if lt.kind == "str" and rt.kind == "str":
                return f"k_str_concat({left}, {right})", STR
            if is_list(lt) and is_list(rt):
                return f"k_list_concat({left}, {right})", LIST(lt.elem or rt.elem or DYN)

        if is_num(lt) and is_num(rt):
            result = self.inf._binop_type(op, lt, rt)
            if isinstance(op, ast.Add):
                symbol = "+"
            elif isinstance(op, ast.Sub):
                symbol = "-"
            elif isinstance(op, ast.Mult):
                symbol = "*"
            elif isinstance(op, ast.Div):
                return f"k_div_f64((double)({left}), (double)({right}))", result
            elif isinstance(op, ast.FloorDiv):
                if result.kind == "int":
                    return f"k_floor_div_i64({left}, {right})", INT
                return f"k_floor_div_f64((double)({left}), (double)({right}))", FLOAT
            elif isinstance(op, ast.Mod):
                if result.kind == "int":
                    return f"k_mod_i64({left}, {right})", INT
                return f"k_fmod_f64((double)({left}), (double)({right}))", FLOAT
            elif isinstance(op, ast.Pow):
                if result.kind == "int":
                    return f"k_pow_i64({left}, {right})", INT
                return f"k_pow_f64((double)({left}), (double)({right}))", FLOAT
            elif isinstance(op, ast.BitAnd):
                symbol = "&"
            elif isinstance(op, ast.BitOr):
                symbol = "|"
            elif isinstance(op, ast.BitXor):
                symbol = "^"
            elif isinstance(op, ast.LShift):
                symbol = "<<"
            elif isinstance(op, ast.RShift):
                symbol = ">>"
            else:
                symbol = "+"
            return f"(({left}) {symbol} ({right}))", result

        func = DYN_BINOP.get(type(op))
        if func is None:
            self.warn(node, f"operator {type(op).__name__} is not supported")
            return "k_none()", DYN
        result = BOOL if isinstance(op, ast.Compare) else DYN
        return f"{func}({self.wrap(left, lt)}, {self.wrap(right, rt)})", result

    def compare(self, op, left: str, lt: Ty, right: str, rt: Ty) -> str:
        if isinstance(op, (ast.In, ast.NotIn)):
            result = f"k_contains({self.wrap(right, rt)}, {self.wrap(left, lt)})"
            return f"(!{result})" if isinstance(op, ast.NotIn) else result
        symbol = COMPARE_OPS.get(type(op))
        if symbol is None:
            return "false"
        if lt.kind == "str" and rt.kind == "str":
            if isinstance(op, ast.Eq):
                return f"k_str_eq({left}, {right})"
            if isinstance(op, ast.NotEq):
                return f"(!k_str_eq({left}, {right}))"
            return f"k_str_cmp({left}, {right}) {symbol} 0"
        if is_num(lt) and is_num(rt):
            return f"(({left}) {symbol} ({right}))"
        func = DYN_COMPARE[type(op)]
        return f"k_as_bool({func}({self.wrap(left, lt)}, {self.wrap(right, rt)}))"

    @staticmethod
    def _functions_used_as_values(tree: ast.Module) -> set[str]:
        parents = {
            child: node
            for node in ast.walk(tree)
            for child in ast.iter_child_nodes(node)
        }
        used: set[str] = set()
        for node in ast.walk(tree):
            if not isinstance(node, ast.Name) or not isinstance(node.ctx, ast.Load):
                continue
            parent = parents.get(node)
            if isinstance(parent, ast.Call) and parent.func is node:
                continue
            used.add(node.id)
        # Decorator callees are loaded as values, even when they are called to
        # produce the decorator (e.g. ``@tag('hello')``).
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            for decorator in node.decorator_list:
                for child in ast.walk(decorator):
                    if isinstance(child, ast.Name) and isinstance(child.ctx, ast.Load):
                        used.add(child.id)
        return used

    @staticmethod
    def _builtin_call_names() -> set[str]:
        return {
            "print", "len", "range", "int", "float", "str", "bool", "list", "dict",
            "isinstance", "issubclass", "super", "iter", "next", "run",
            "abs", "min", "max", "sum", "sorted", "enumerate", "zip", "any", "all",
            "round", "reversed", "map", "filter", "divmod", "chr", "ord", "repr",
        }

    def _class_names(self, node: ast.AST) -> list[str]:
        """Extract class names from a type expression (name, string or tuple)."""
        if isinstance(node, ast.Tuple):
            result: list[str] = []
            for element in node.elts:
                result.extend(self._class_names(element))
            return result
        if isinstance(node, ast.Name):
            return [node.id]
        if isinstance(node, ast.Attribute):
            return [node.attr]
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return [node.value]
        return []

    def call(self, node: ast.Call, env: dict[str, Ty]) -> tuple[str, Ty]:
        name = node.func.id if isinstance(node.func, ast.Name) else None
        if isinstance(node.func, ast.Name):
            alias = self._builtin_aliases.get(name)
            if alias is not None:
                direct = self._builtin_module_call(alias[0], alias[1], node, env)
                if direct is not None:
                    return direct
        if isinstance(node.func, ast.Attribute):
            return self.method_call(node, env)
        if not isinstance(node.func, ast.Name):
            fn_code, fn_ty = self.expr(node.func, env)
            return self._dynamic_value_call(self.wrap(fn_code, fn_ty), node, env), DYN
        local_name = self._lookup_local_func(name)
        if local_name is not None:
            return self._dynamic_value_call(local_name, node, env), DYN
        fi = self.funcs.get(name)
        if fi is not None and self._is_decorated(fi):
            global_name = self._function_values.get(fi.name)
            if global_name is not None:
                return self._dynamic_value_call(global_name, node, env), DYN
        if (
            fi is None
            and name not in self.inf.classes
            and name not in self._builtin_call_names()
            and self._c_var(name) in self.declared
            and env.get(name, DYN).kind in ("dynamic", "object")
        ):
            return self._dynamic_value_call(self._c_var(name), node, env), DYN
        if name == "super":
            cls = self._class_stack[-1] if self._class_stack else ""
            if not cls:
                self.warn(node, "super() outside a class method; yielded dynamic None")
                return "k_none()", OBJ
            source = self._c_var("self") if "self" in self.declared else "__kasi_self"
            source_ty = env.get("self", DYN)
            proxy = self.tmp()
            self.line(
                self.current_indent,
                f"KValue {proxy} = k_super({self.wrap(source, source_ty)}, {c_string(cls)});",
            )
            return proxy, OBJ
        if name == "isinstance" and len(node.args) == 2:
            value_code, value_ty = self.expr(node.args[0], env)
            names = self._class_names(node.args[1])
            if not names:
                self.warn(node, "isinstance() needs a known class name; returned false")
                return "false", BOOL
            checks = " || ".join(
                f"k_is_instance({self.wrap(value_code, value_ty)}, {c_string(cls)})"
                for cls in names
            )
            return f"({checks})", BOOL
        if name == "issubclass" and len(node.args) == 2:
            names = self._class_names(node.args[0])
            bases = self._class_names(node.args[1])
            if not names or not bases:
                self.warn(node, "issubclass() needs known class names; returned false")
                return "false", BOOL
            checks = " || ".join(
                f"k_is_subclass({c_string(cls)}, {c_string(base)})"
                for cls in names for base in bases
            )
            return f"({checks})", BOOL
        if name in self.inf.classes:
            obj = self.tmp()
            self.line(
                self.current_indent,
                f"KValue {obj} = k_object_new({c_string(name or '')});",
            )
            if self._has_init(name or ""):
                init_call = self._dynamic_method_call(obj, "__init__", node, env)
                self.line(self.current_indent, f"(void)({init_call});")
            return obj, OBJ
        args = [self.expr(a, env) for a in node.args]

        if name == "print":
            if len(args) == 1:
                code, ty = args[0]
                if ty.kind == "int":
                    return f"k_print_int({code}), k_none()", NONE
                if ty.kind == "float":
                    return f"k_print_double({code}), k_none()", NONE
                if ty.kind == "bool":
                    return f"k_print_bool({code}), k_none()", NONE
                if ty.kind == "str":
                    return f"k_print_str({code}), k_none()", NONE
            pieces = ", ".join(self.wrap(code, ty) for code, ty in args)
            return f"k_print_many({len(args)}{', ' + pieces if pieces else ''}), k_none()", NONE

        if name == "len":
            code, ty = args[0] if args else ("k_none()", DYN)
            if ty.kind == "str":
                return f"k_str_len({code})", INT
            if is_list(ty) or ty.kind == "range":
                return f"k_list_len({code})", INT
            return f"k_len_dyn({self.wrap(code, ty)})", INT

        if name == "range":
            values = [self.coerce(code, ty, INT) for code, ty in args]
            # The runtime takes a variadic argument count first.
            inner = ", ".join([str(len(values))] + values)
            return f"k_range({inner})", LIST(INT)

        if name == "int":
            if not args:
                return "((int64_t)0)", INT
            code, ty = args[0]
            if ty.kind == "str":
                return f"k_str_to_int({code})", INT
            if is_num(ty):
                return f"((int64_t)({code}))", INT
            return f"k_as_int64({code})", INT

        if name == "float":
            if not args:
                return "0.0", FLOAT
            code, ty = args[0]
            if ty.kind == "str":
                return f"k_str_to_double({code})", FLOAT
            if is_num(ty):
                return f"((double)({code}))", FLOAT
            return f"k_as_double({code})", FLOAT

        if name == "str":
            if not args:
                return 'k_str_new("")', STR
            code, ty = args[0]
            return f"k_to_str({self.wrap(code, ty)})", STR

        if name == "bool":
            if not args:
                return "false", BOOL
            code, ty = args[0]
            return f"k_truthy({self.wrap(code, ty)})", BOOL

        if name == "list":
            if args:
                code, ty = args[0]
                if is_list(ty):
                    return code, ty
                return f"k_iterable_list({self.wrap(code, ty)})", LIST(DYN)
            return "k_list_new()", LIST(DYN)

        if name == "dict":
            if args:
                code, ty = args[0]
                return self.coerce(code, ty, DICT), DICT
            if node.keywords:
                items: list[str] = []
                for keyword in node.keywords:
                    value_code, value_ty = self.expr(keyword.value, env)
                    items += [
                        f"k_from_str(k_str_new({c_string(keyword.arg or '')}))",
                        self.wrap(value_code, value_ty),
                    ]
                call = f"k_dict_from({len(node.keywords)}" + "".join(f", {i}" for i in items) + ")"
                return call, DICT
            return "k_dict_new()", DICT

        if name == "iter":
            code, ty = args[0] if args else ("k_none()", DYN)
            return f"k_iter({self.wrap(code, ty)})", GEN
        if name == "next":
            code, ty = args[0] if args else ("k_none()", DYN)
            return f"k_iter_next({self.wrap(code, ty)})", DYN
        if name == "run":
            code, ty = args[0] if args else ("k_none()", DYN)
            return f"k_coroutine_run({self.wrap(code, ty)})", DYN

        if name == "abs" and args:
            code, ty = args[0]
            call = f"k_abs({self.wrap(code, ty)})"
            if ty.kind in ("int", "bool"):
                return self.unwrap(call, INT), INT
            if ty.kind == "float":
                return self.unwrap(call, FLOAT), FLOAT
            return call, DYN

        if name in ("min", "max") and args:
            argc, array = self._pack_args(args)
            return f"k_builtin_{name}({argc}, {array})", DYN

        if name == "sum" and args:
            code, ty = args[0]
            start = self.wrap(*args[1]) if len(args) > 1 else "k_from_int64(0)"
            if len(args) == 1 and is_list(ty) and ty.elem is not None:
                if ty.elem.kind == "int":
                    return f"k_sum_int_list({code})", INT
                if ty.elem.kind == "float":
                    return f"k_sum_float_list({code})", FLOAT
            return f"k_builtin_sum({self.wrap(code, ty)}, {start})", DYN

        if name == "sorted" and args:
            code, ty = args[0]
            reverse = "false"
            for keyword in node.keywords:
                if keyword.arg == "reverse":
                    rev_code, rev_ty = self.expr(keyword.value, env)
                    reverse = self.as_cond(rev_code, rev_ty)
            if len(args) > 1:
                reverse = self.as_cond(*args[1][:2])
            elem = ty.elem if is_list(ty) else DYN
            return (
                self.unwrap(
                    f"k_builtin_sorted({self.wrap(code, ty)}, {reverse})",
                    LIST(elem),
                ),
                LIST(elem),
            )

        if name == "enumerate" and args:
            code, ty = args[0]
            start = "0"
            if len(args) > 1:
                start = self.coerce(*args[1], INT)
            return (
                f"k_builtin_enumerate({self.wrap(code, ty)}, (int64_t){start})",
                DYN,
            )

        if name == "zip":
            argc, array = self._pack_args(args)
            return f"k_builtin_zip({argc}, {array})", DYN

        if name in ("any", "all") and args:
            code, ty = args[0]
            return (
                self.unwrap(
                    f"k_builtin_any({self.wrap(code, ty)}, "
                    f"{'true' if name == 'all' else 'false'})",
                    BOOL,
                ),
                BOOL,
            )

        if name == "round" and args:
            code, ty = args[0]
            extra = args[1:]
            argc, array = self._pack_args(extra)
            result_ty = INT if not extra else FLOAT
            result = f"k_builtin_round({self.wrap(code, ty)}, {argc}, {array})"
            return self.unwrap(result, result_ty), result_ty

        if name == "divmod" and len(args) == 2:
            (a_code, a_ty), (b_code, b_ty) = args
            return (
                f"k_builtin_divmod({self.wrap(a_code, a_ty)}, "
                f"{self.wrap(b_code, b_ty)})",
                DYN,
            )

        if name == "chr" and args:
            code, ty = args[0]
            return (
                self.unwrap(f"k_builtin_chr({self.coerce(code, ty, INT)})", STR),
                STR,
            )

        if name == "ord" and args:
            code, ty = args[0]
            return f"k_builtin_ord({self.coerce(code, ty, STR)})", INT

        if name == "repr" and args:
            code, ty = args[0]
            return (
                self.unwrap(f"k_builtin_repr({self.wrap(code, ty)})", STR),
                STR,
            )

        if name == "reversed" and args:
            code, ty = args[0]
            elem = ty.elem if is_list(ty) else DYN
            return (
                self.unwrap(f"k_builtin_reversed({self.wrap(code, ty)})", LIST(elem)),
                LIST(elem),
            )

        if name in ("map", "filter") and len(args) == 2:
            (fn_code, fn_ty), (seq_code, seq_ty) = args
            call = (
                f"k_builtin_{name}({self.wrap(fn_code, fn_ty)}, "
                f"{self.wrap(seq_code, seq_ty)})"
            )
            return self.unwrap(call, LIST(DYN)), LIST(DYN)

        if name in self.funcs:
            return self._call_function(node, env, args, self.funcs[name])

        self.warn(node, f"call to {name!r} is not supported; yielded dynamic None")
        return "k_none()", DYN

    def _call_function(
        self,
        node: ast.Call,
        env: dict[str, Ty],
        args: list[tuple[str, Ty]],
        fi,
    ) -> tuple[str, Ty]:
        """Lower positional, keyword, ``*args`` and ``**kwargs`` into a C call."""
        indent = self.current_indent
        param_types = {name: ty for name, ty in fi.params}
        slots: dict[str, str] = {}
        extras: list[str] = []
        spread_lists: list[str] = []
        kwargs_items: list[str] = []
        spread_dicts: list[str] = []

        saw_spread = False
        for index, (arg_node, (code, ty)) in enumerate(zip(node.args, args)):
            if saw_spread or isinstance(arg_node, ast.Starred):
                if isinstance(arg_node, ast.Starred):
                    collection = code if is_list(ty) else f"k_as_list({self.wrap(code, ty)})"
                    temp = self.tmp()
                    self.line(indent, f"KList *{temp} = {collection};")
                    spread_lists.append(temp)
                else:
                    extras.append(self.wrap(code, ty))
                saw_spread = True
                continue
            if index < len(fi.positional_names):
                slot = fi.positional_names[index]
                if slot in slots:
                    self.warn(arg_node, f"multiple values for argument {slot!r}; using the last")
                slots[slot] = self.coerce(code, ty, param_types[slot])
            else:
                if not fi.vararg:
                    self.warn(arg_node, "extra positional argument has no *args parameter; ignored")
                extras.append(self.wrap(code, ty))

        for keyword in node.keywords:
            if keyword.arg is None:
                code, ty = self.expr(keyword.value, env)
                collection = code if is_dict(ty) else f"k_as_dict({self.wrap(code, ty)})"
                temp = self.tmp()
                self.line(indent, f"KDict *{temp} = {collection};")
                spread_dicts.append(temp)
                continue
            code, ty = self.expr(keyword.value, env)
            if keyword.arg in param_types and keyword.arg not in (fi.vararg, fi.kwarg):
                if keyword.arg in slots:
                    self.warn(keyword, f"multiple values for argument {keyword.arg!r}; using the last")
                slots[keyword.arg] = self.coerce(code, ty, param_types[keyword.arg])
            else:
                if not fi.kwarg:
                    self.warn(keyword, f"unexpected keyword argument {keyword.arg!r}; ignored")
                kwargs_items += [
                    f"k_from_str(k_str_new({c_string(keyword.arg or '')}))",
                    self.wrap(code, ty),
                ]

        call_parts: list[str] = []
        for param_name, param_ty in fi.params:
            if param_name == fi.vararg:
                temp = self.tmp()
                literal = f"k_list_from({len(extras)}" + "".join(f", {item}" for item in extras) + ")"
                self.line(indent, f"KList *{temp} = {literal};")
                for spread in spread_lists:
                    self.line(indent, f"k_list_extend({temp}, {spread});")
                call_parts.append(temp)
            elif param_name == fi.kwarg:
                temp = self.tmp()
                literal = (
                    f"k_dict_from({len(kwargs_items) // 2}"
                    + "".join(f", {item}" for item in kwargs_items)
                    + ")"
                )
                self.line(indent, f"KDict *{temp} = {literal};")
                for spread in spread_dicts:
                    self.line(indent, f"k_dict_update({temp}, {spread});")
                call_parts.append(temp)
            elif param_name in slots:
                call_parts.append(slots[param_name])
            elif param_name in fi.defaults:
                code, ty = self.expr(fi.defaults[param_name], env)
                call_parts.append(self.coerce(code, ty, param_ty))
            else:
                call_parts.append(self._zero(param_ty))

        if fi.is_generator:
            return self._generator_create(fi, call_parts), GEN

        if fi.name in self._memo_funcs and len(call_parts) == 1:
            return self._memoized_call(fi.name, call_parts[0], indent), fi.ret
        native_call = f"{self._c_name(fi.name)}({', '.join(call_parts)})"
        if (
            self.train
            and not fi.is_native
            and not fi.is_method
            and any(k_tag(ty) for _, ty in fi.params)
        ):
            # Training builds go through the boxed dispatcher so it can record
            # the observed tag of every argument at every call site.
            items = [
                self.wrap(part, ty) for part, (_, ty) in zip(call_parts, fi.params)
            ]
            array = "(KValue *)0" if not items else "(KValue[]){" + ", ".join(items) + "}"
            guarded = (
                f"{self._c_name(fi.name)}__guard(k_none(), {len(items)}, "
                f"{array}, k_dict_new())"
            )
            if fi.ret.kind == "none":
                return f"({guarded}, k_none())", NONE
            return self.unwrap(guarded, fi.ret), fi.ret
        return native_call, fi.ret

    def _builtin_module_call(
        self, module: str, attr: str, node: ast.Call, env: dict[str, Ty]
    ) -> Optional[tuple[str, Ty]]:
        """Lower ``math``/``random``/``json`` calls to native C functions."""
        args = [self.expr(arg, env) for arg in node.args]

        def float_arg(index: int) -> str:
            code, ty = args[index]
            return self.coerce(code, ty, FLOAT)

        def int_arg(index: int) -> str:
            code, ty = args[index]
            return self.coerce(code, ty, INT)

        if module == "math":
            if attr in MATH_UNARY_FLOAT and len(args) == 1:
                return f"{MATH_UNARY_FLOAT[attr]}({float_arg(0)})", FLOAT
            if attr in MATH_BINARY_FLOAT and len(args) == 2:
                return (
                    f"{MATH_BINARY_FLOAT[attr]}({float_arg(0)}, {float_arg(1)})",
                    FLOAT,
                )
            if attr == "ceil" and len(args) == 1:
                return f"((int64_t)k_math_ceil({float_arg(0)}))", INT
            if attr == "floor" and len(args) == 1:
                return f"((int64_t)k_floor_f64({float_arg(0)}))", INT
            if attr == "trunc" and len(args) == 1:
                return f"((int64_t)k_math_trunc({float_arg(0)}))", INT
            if attr in MATH_INT_FUNCS and len(args) == 1:
                return f"{MATH_INT_FUNCS[attr]}({int_arg(0)})", INT
            if attr in MATH_INT_BINARY and len(args) == 2:
                return (
                    f"{MATH_INT_BINARY[attr]}({int_arg(0)}, {int_arg(1)})",
                    INT,
                )
            if attr in ("isnan", "isinf", "isfinite") and len(args) == 1:
                return f"k_math_{attr}({float_arg(0)})", BOOL
            return None

        if module == "random":
            if attr == "random" and not args:
                return "k_random_random()", FLOAT
            if attr == "seed" and len(args) == 1:
                return (
                    f"(k_random_seed((uint64_t){int_arg(0)}), k_none())",
                    NONE,
                )
            if attr == "randint" and len(args) == 2:
                return f"k_random_randint({int_arg(0)}, {int_arg(1)})", INT
            if attr == "randrange" and 1 <= len(args) <= 3:
                if len(args) == 1:
                    call = f"k_random_randrange(0, {int_arg(0)}, 1)"
                elif len(args) == 2:
                    call = f"k_random_randrange({int_arg(0)}, {int_arg(1)}, 1)"
                else:
                    call = (
                        f"k_random_randrange({int_arg(0)}, {int_arg(1)}, "
                        f"{int_arg(2)})"
                    )
                return call, INT
            if attr == "choice" and len(args) == 1:
                code, ty = args[0]
                return f"k_random_choice({self.wrap(code, ty)})", DYN
            if attr == "shuffle" and len(args) == 1:
                code, ty = args[0]
                if ty.kind in ("list", "range"):
                    sequence = code
                else:
                    sequence = f"k_as_list({self.wrap(code, ty)})"
                return f"(k_random_shuffle({sequence}), k_none())", NONE
            if attr == "uniform" and len(args) == 2:
                return (
                    f"k_random_uniform({float_arg(0)}, {float_arg(1)})",
                    FLOAT,
                )
            if attr == "gauss" and len(args) == 2:
                return f"k_random_gauss({float_arg(0)}, {float_arg(1)})", FLOAT
            return None

        if module == "json":
            if attr == "dumps" and len(args) == 1:
                code, ty = args[0]
                return f"k_json_dumps({self.wrap(code, ty)})", STR
            if attr == "loads" and len(args) == 1:
                code, ty = args[0]
                return f"k_json_loads({self.coerce(code, ty, STR)})", DYN
            return None

        return None

    def _typed_method_call(
        self, obj: str, obj_ty: Ty, method: str, node: ast.Call, env: dict[str, Ty]
    ) -> Optional[tuple[str, Ty]]:
        """Native built-in method dispatch for typed list/dict/str receivers."""
        if any(isinstance(arg, ast.Starred) for arg in node.args):
            return None
        if any(keyword.arg is None for keyword in node.keywords):
            return None
        args = [self.expr(arg, env) for arg in node.args]
        kwargs = "k_dict_new()"
        if node.keywords:
            kwargs_temp = self.tmp()
            self.line(self.current_indent, f"KDict *{kwargs_temp} = k_dict_new();")
            for keyword in node.keywords:
                code, ty = self.expr(keyword.value, env)
                self.line(
                    self.current_indent,
                    f"k_dict_set({kwargs_temp}, "
                    f"k_from_str(k_str_new({c_string(keyword.arg or '')})), "
                    f"{self.wrap(code, ty)});",
                )
            kwargs = kwargs_temp
        argc, array = self._pack_args(args)
        table = {
            "list": "k_builtin_list_method",
            "dict": "k_builtin_dict_method",
            "str": "k_builtin_str_method",
        }
        call = (
            f"{table[obj_ty.kind]}({obj}, {c_string(method)}, {argc}, "
            f"{array}, {kwargs})"
        )

        if obj_ty.kind == "list":
            elem = obj_ty.elem or DYN
            if method in ("append", "extend", "insert", "remove", "reverse", "sort", "clear"):
                return f"({call}, k_none())", NONE
            if method == "pop":
                return self.unwrap(call, elem), elem
            if method in ("index", "count"):
                return self.unwrap(call, INT), INT
            if method == "copy":
                return self.unwrap(call, LIST(elem)), LIST(elem)
        elif obj_ty.kind == "str":
            if method in (
                "upper", "lower", "capitalize", "strip", "lstrip", "rstrip",
                "join", "replace", "zfill",
            ):
                return self.unwrap(call, STR), STR
            if method in ("split", "rsplit", "splitlines"):
                return self.unwrap(call, LIST(STR)), LIST(STR)
            if method in ("startswith", "endswith", "isdigit", "isalpha",
                          "isalnum", "isspace", "isupper", "islower"):
                return f"k_truthy({call})", BOOL
            if method in ("find", "rfind", "index", "rindex", "count"):
                return self.unwrap(call, INT), INT
        else:
            elem = obj_ty.elem or DYN
            if method in ("clear", "update"):
                return f"({call}, k_none())", NONE
            if method in ("keys", "values"):
                return self.unwrap(call, LIST(DYN)), LIST(DYN)
            if method == "items":
                return self.unwrap(call, LIST(DYN)), LIST(DYN)
            if method == "copy":
                return self.unwrap(call, DICT), DICT
            if method in ("get", "setdefault", "pop"):
                return self.unwrap(call, elem), elem
        return None

    def method_call(self, node: ast.Call, env: dict[str, Ty]) -> tuple[str, Ty]:
        """Lower ``obj.method(...)`` into the dynamic method dispatcher."""
        if not isinstance(node.func, ast.Attribute):  # pragma: no cover - guarded by call()
            return "k_none()", DYN
        module = self._builtin_module_of(node.func.value)
        if module is not None:
            direct = self._builtin_module_call(module, node.func.attr, node, env)
            if direct is not None:
                return direct
        obj, obj_ty = self.expr(node.func.value, env)
        if obj_ty.kind in ("list", "dict", "str"):
            direct = self._typed_method_call(obj, obj_ty, node.func.attr, node, env)
            if direct is not None:
                return direct
        is_module = obj_ty.kind == "module" or (
            isinstance(node.func.value, ast.Name)
            and self._c_var(node.func.value.id) in self._module_vars
        )
        if is_module:
            fn_temp = self.tmp()
            self.line(
                self.current_indent,
                f"KValue {fn_temp} = k_attr({self.wrap(obj, obj_ty)}, "
                f"{c_string(node.func.attr)});",
            )
            return self._dynamic_value_call(fn_temp, node, env), DYN
        call = self._dynamic_method_call(
            self.wrap(obj, obj_ty), node.func.attr, node, env
        )
        return call, DYN

    def _pack_args(self, items: list[tuple[str, Ty]]) -> tuple[int, str]:
        """Emit a temporary ``KValue[]`` for runtime variadic helpers."""
        if not items:
            return 0, "(KValue *)0"
        array = self.tmp()
        values = ", ".join(self.wrap(code, ty) for code, ty in items)
        self.line(self.current_indent, f"KValue {array}[] = {{{values}}};")
        return len(items), array

    def _dynamic_args(self, node: ast.Call, env: dict[str, Ty]) -> tuple[str, str]:
        """Build boxed KList/KDict argument containers for a dynamic call."""
        indent = self.current_indent
        evaluated = [self.expr(arg, env) for arg in node.args]
        args_temp = self.tmp()
        self.line(indent, f"KList *{args_temp} = k_list_new();")
        saw_spread = False
        for arg_node, (code, ty) in zip(node.args, evaluated):
            if saw_spread or isinstance(arg_node, ast.Starred):
                if isinstance(arg_node, ast.Starred):
                    collection = code if is_list(ty) else f"k_as_list({self.wrap(code, ty)})"
                    self.line(indent, f"k_list_extend({args_temp}, {collection});")
                else:
                    self.line(indent, f"k_list_append({args_temp}, {self.wrap(code, ty)});")
                saw_spread = True
                continue
            self.line(indent, f"k_list_append({args_temp}, {self.wrap(code, ty)});")

        kwargs_temp = self.tmp()
        self.line(indent, f"KDict *{kwargs_temp} = k_dict_new();")
        for keyword in node.keywords:
            code, ty = self.expr(keyword.value, env)
            if keyword.arg is None:
                collection = code if is_dict(ty) else f"k_as_dict({self.wrap(code, ty)})"
                self.line(indent, f"k_dict_update({kwargs_temp}, {collection});")
            else:
                self.line(
                    indent,
                    f"k_dict_set({kwargs_temp}, k_from_str(k_str_new({c_string(keyword.arg)})), "
                    f"{self.wrap(code, ty)});",
                )
        return args_temp, kwargs_temp

    def _dynamic_method_call(self, obj_code: str, method: str, node: ast.Call, env: dict[str, Ty]) -> str:
        args_temp, kwargs_temp = self._dynamic_args(node, env)
        return (
            f"k_call_method_list({obj_code}, {c_string(method)}, "
            f"{args_temp}, {kwargs_temp})"
        )

    def _dynamic_value_call(self, fn_code: str, node: ast.Call, env: dict[str, Ty]) -> str:
        args_temp, kwargs_temp = self._dynamic_args(node, env)
        return (
            f"k_call_function_value({fn_code}, (int){args_temp}->len, "
            f"{args_temp}->items, {kwargs_temp})"
        )

    # -------------------------------------------------------------- statements

    def stmt(self, node: ast.stmt, indent: int, env: dict[str, Ty]) -> None:
        """Emit one statement, then propagate any exception it raised."""
        self.current_indent = indent
        self._stmt_impl(node, indent, env)
        if self._may_raise_stmt(node):
            self._check_exc(indent)

    def _stmt_impl(self, node: ast.stmt, indent: int, env: dict[str, Ty]) -> None:
        self.current_indent = indent
        if self.transpile:
            line = getattr(node, "lineno", 0)
            if 1 <= line <= len(self.source_lines):
                text = self.source_lines[line - 1].strip()
                if text:
                    self.line(indent, self._comment(f"line {line}: {text}"))
        if isinstance(node, ast.Assign):
            code, ty = self.expr(node.value, env)
            for target in node.targets:
                if isinstance(target, ast.Name):
                    if self._in_global(target.id):
                        self.line(
                            indent,
                            f"k_global_set({c_string(target.id)}, {self.wrap(code, ty)});",
                        )
                        env[target.id] = DYN
                        continue
                    if self._in_nonlocal(target.id) or self._in_scope(target.id):
                        self._scope_set(target.id, code, ty, indent)
                        env[target.id] = DYN
                        continue
                    if self.gen_ctx and target.id in self.gen_ctx["names"]:
                        self._gen_set(target.id, code, ty, indent)
                        env[target.id] = DYN
                        continue
                    name = self._c_var(target.id)
                    if name not in self.declared:
                        self.line(indent, f"{ctype(ty)} {name} = {code};")
                        self.declared[name] = ty
                    else:
                        declared_ty = self.declared[name]
                        self.line(indent, f"{name} = {self.coerce(code, ty, declared_ty)};")
                    env[target.id] = self.declared[name]
                elif isinstance(target, ast.Subscript):
                    base, base_ty = self.expr(target.value, env)
                    index, index_ty = self.expr(target.slice, env)
                    if base_ty.kind == "dict":
                        self.line(
                            indent,
                            f"k_dict_set({base}, {self.wrap(index, index_ty)}, "
                            f"{self.wrap(code, ty)});",
                        )
                    else:
                        self.line(
                            indent,
                            f"k_list_set({base}, {self.coerce(index, index_ty, INT)}, "
                            f"{self.wrap(code, ty)});",
                        )
                elif isinstance(target, ast.Attribute):
                    obj, obj_ty = self.expr(target.value, env)
                    self.line(
                        indent,
                        f"k_object_set_attr({self.wrap(obj, obj_ty)}, "
                        f"{c_string(target.attr)}, {self.wrap(code, ty)});",
                    )
                else:
                    self.warn(target, "assignment target is not supported")
            return

        if isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name):
            fake = ast.copy_location(
                ast.Name(id=node.target.id, ctx=ast.Load()), node.target
            )
            code, ty = self.binop(
                ast.copy_location(ast.BinOp(left=fake, op=node.op, right=node.value), node),
                env,
            )
            if self.gen_ctx and node.target.id in self.gen_ctx["names"]:
                self._gen_set(node.target.id, code, ty, indent)
                env[node.target.id] = DYN
                return
            if self._in_global(node.target.id):
                self.line(
                    indent,
                    f"k_global_set({c_string(node.target.id)}, {self.wrap(code, ty)});",
                )
                env[node.target.id] = DYN
                return
            if self._in_nonlocal(node.target.id) or self._in_scope(node.target.id):
                self._scope_set(node.target.id, code, ty, indent)
                env[node.target.id] = DYN
                return
            name = self._c_var(node.target.id)
            declared_ty = self.declared.get(name, ty)
            self.line(indent, f"{name} = {self.coerce(code, ty, declared_ty)};")
            return

        if isinstance(node, ast.If):
            cond, ty = self.expr(node.test, env)
            self.line(indent, f"if ({self.as_cond(cond, ty)}) {{")
            for stmt in node.body:
                self.stmt(stmt, indent + 1, env)
            if node.orelse:
                self.line(indent, "} else {")
                for stmt in node.orelse:
                    self.stmt(stmt, indent + 1, env)
            self.line(indent, "}")
            return

        if isinstance(node, ast.While):
            cond, ty = self.expr(node.test, env)
            self.line(indent, f"while ({self.as_cond(cond, ty)}) {{")
            for stmt in node.body:
                self.stmt(stmt, indent + 1, env)
            self.line(indent, "}")
            return

        if isinstance(node, ast.For) and id(node) in self._parallel_loops:
            name, start, stop, accumulator, symbol = self._parallel_loops[id(node)]
            call = f"k_parallel_for_i64((int64_t){start}, (int64_t){stop}, {name})"
            c_acc = self._c_var(accumulator)
            declared_ty = self.declared.get(c_acc, INT)
            value = f"(({c_acc}) {symbol} ({call}))"
            self.line(indent, f"{c_acc} = {self.coerce(value, INT, declared_ty)};")
            return

        if isinstance(node, (ast.For, ast.AsyncFor)):
            self._for_stmt(node, indent, env)
            return

        if isinstance(node, ast.Return):
            self._run_finally(indent, env)
            if self._exit_actions or self._may_raise_stmt(node):
                self._check_exc(indent)
            if self.gen_ctx is not None:
                gen = self.gen_ctx["gen"]
                if node.value is None:
                    result = "k_none()"
                else:
                    code, ty = self.expr(node.value, env)
                    result = self.wrap(code, ty)
                self.line(indent, f"{gen}->result = {result};")
                self.line(indent, f"{gen}->state = -1;")
                self.line(indent, "return k_none();")
                return
            if node.value is None:
                if self.current_ret.kind != "none":
                    self.line(indent, f"return {self._zero(self.current_ret)};")
                else:
                    self.line(indent, "return;")
                return
            code, ty = self.expr(node.value, env)
            if self._may_raise_expr(node.value):
                self._check_exc(indent)
            if self.current_ret.kind == "none":
                self.line(indent, f"(void)({code});")
                self.line(indent, "return;")
            else:
                self.line(indent, f"return {self.coerce(code, ty, self.current_ret)};")
            return

        if isinstance(node, ast.Expr):
            if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                return  # docstring / no-op string expression
            code, _ = self.expr(node.value, env)
            self.line(indent, f"(void)({code});")
            return

        if isinstance(node, ast.Pass):
            return

        if isinstance(node, (ast.Global, ast.Nonlocal)):
            # Declarations only affect name resolution, which was pre-scanned.
            return

        if isinstance(node, ast.Assert):
            cond, cond_ty = self.expr(node.test, env)
            self.line(indent, f"if (!({self.as_cond(cond, cond_ty)})) {{")
            if node.msg is None:
                self.line(indent + 1, 'k_raise("AssertionError", "");')
            else:
                message, message_ty = self.expr(node.msg, env)
                self.line(
                    indent + 1,
                    f"k_raise_value(\"AssertionError\", {self.wrap(message, message_ty)});",
                )
            self.line(indent, "}")
            return

        if isinstance(node, ast.Break):
            self._run_finally(indent, env)
            self._check_exc(indent)
            self.line(indent, "if (!k_exc_active) break;")
            return

        if isinstance(node, ast.Continue):
            self._run_finally(indent, env)
            self._check_exc(indent)
            self.line(indent, "if (!k_exc_active) continue;")
            return

        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                resolved = alias.name in self.modules or root in self.modules
                if not resolved and root not in BUILTIN_MODULES:
                    self.warn(node, "imports yield dynamic module objects, not Python modules")
                binding = alias.asname or root
                module = alias.name if alias.asname else root
                cname = self._c_var(binding)
                self.line(
                    indent,
                    f"KValue {cname} = k_module_new({c_string(module)});",
                )
                self.declared[cname] = MODULE
                self._module_vars.add(cname)
                self._module_var_names[cname] = module
                env[binding] = MODULE
            return

        if isinstance(node, ast.ImportFrom):
            module = node.module or ""
            if module in BUILTIN_MODULES:
                for alias in node.names:
                    if alias.name == "*":
                        continue
                    binding = alias.asname or alias.name
                    cname = self._c_var(binding)
                    if module == "math" and alias.name in MATH_CONSTANTS:
                        self.line(
                            indent,
                            f"double {cname} = {MATH_CONSTANTS[alias.name]};",
                        )
                        self.declared[cname] = FLOAT
                        env[binding] = FLOAT
                        continue
                    self.declared[cname] = DYN
                    env[binding] = DYN
                    self._builtin_aliases[binding] = (module, alias.name)
                return
            info = self.modules.get(module)
            if info is None:
                self.warn(node, "from-imports yield dynamic values, not Python objects")
            for alias in node.names:
                if alias.name == "*":
                    self.warn(node, "from-import * is unsupported; skipped")
                    continue
                binding = alias.asname or alias.name
                cname = self._c_var(binding)
                export = info.exports.get(alias.name) if info else None
                kind, value = export if export else ("", "")
                ty = MODULE if kind == "module" else DYN
                self.line(
                    indent,
                    f"KValue {cname} = k_module_attr("
                    f"k_module_new({c_string(module)}), "
                    f"{c_string(alias.name)});",
                )
                self.declared[cname] = ty
                if kind == "module":
                    self._module_vars.add(cname)
                    self._module_var_names[cname] = value
                env[binding] = ty
            return

        if isinstance(node, ast.Try):
            self._try_stmt(node, indent, env)
            return

        if isinstance(node, ast.Raise):
            self._raise_stmt(node, indent, env)
            return

        if isinstance(node, (ast.With, ast.AsyncWith)):
            self._with_stmt(node.items, 0, node.body, indent, env)
            return

        if isinstance(node, ast.ClassDef):
            self.warn(node, "classes use the dynamic object runtime")
            return

        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            fi_name = self.inf.func_nodes.get(id(node))
            fi = self.funcs.get(fi_name or "")
            if fi is None or not fi.is_nested:
                return  # top-level functions are emitted separately
            self.current_indent = indent
            var = self.tmp()
            if self._function_nonlocals.get(fi.name) and self._scope_var is not None:
                # A nested function that rebinds `nonlocal` names must share the
                # enclosing scope dict so mutations are visible to both sides.
                self.line(
                    indent,
                    f"KValue {var} = k_function_new({self._c_name(fi.name)}__value, "
                    f"k_from_dict({self._scope_var}), {c_string(node.name)});",
                )
            else:
                closure_items: list[str] = []
                for free in fi.free_vars:
                    fake = ast.copy_location(
                        ast.Name(id=free, ctx=ast.Load()), node
                    )
                    code, ty = self.expr(fake, env)
                    closure_items += [
                        f"k_from_str(k_str_new({c_string(free)}))",
                        self.wrap(code, ty),
                    ]
                closure_temp = self.tmp()
                self.line(indent, f"KDict *{closure_temp} = k_dict_new();")
                for index in range(0, len(closure_items), 2):
                    self.line(
                        indent,
                        f"k_dict_set({closure_temp}, {closure_items[index]}, "
                        f"{closure_items[index + 1]});",
                    )
                self.line(
                    indent,
                    f"KValue {var} = k_function_new({self._c_name(fi.name)}__value, "
                    f"k_from_dict({closure_temp}), {c_string(node.name)});",
                )
            self.declared[var] = DYN
            self._aliases[node.name] = var
            self.declared[self._c_var(node.name)] = DYN
            env[node.name] = DYN
            if self._local_funcs:
                self._local_funcs[-1][node.name] = var
            for decorator in reversed(fi.decorators):
                deco = self._decorator_value(decorator, indent)
                self.line(
                    indent,
                    f"{var} = k_call_function_value({deco}, 1, "
                    f"(KValue[]){{{var}}}, k_dict_new());",
                )
            return

        self.warn(node, f"{type(node).__name__} statement was skipped")

    @staticmethod
    def _handler_types(handler: ast.ExceptHandler) -> list[Optional[str]]:
        node = handler.type
        if node is None:
            return [None]
        if isinstance(node, ast.Tuple):
            result: list[Optional[str]] = []
            for item in node.elts:
                result.extend(CodeGen._handler_types(
                    ast.ExceptHandler(type=item, name=None, body=[])
                ))
            return result
        if isinstance(node, ast.Name):
            return [node.id]
        if isinstance(node, ast.Attribute):
            return [node.attr]
        return ["Exception"]

    def _raise_stmt(self, node: ast.Raise, indent: int, env: dict[str, Ty]) -> None:
        exc = node.exc
        if exc is None:
            if self._reraise_vars:
                self.line(indent, f"k_restore_exception({self._reraise_vars[-1]});")
            else:
                self.line(
                    indent,
                    'k_raise("RuntimeError", "No active exception to reraise");',
                )
            return
        if isinstance(exc, ast.Call):
            func = exc.func
            if isinstance(func, ast.Name):
                type_name = func.id
            elif isinstance(func, ast.Attribute):
                type_name = func.attr
            else:
                type_name = "Exception"
            if exc.args:
                code, ty = self.expr(exc.args[0], env)
                self._check_exc(indent)
                value = self.tmp()
                self.line(indent, f"KValue {value} = {self.wrap(code, ty)};")
                self.line(indent, f"k_raise_value({c_string(type_name)}, {value});")
            else:
                self.line(indent, f"k_raise({c_string(type_name)}, \"\");")
            return
        if isinstance(exc, ast.Name):
            for name, saved in reversed(self._reraise_names):
                if name == exc.id:
                    self.line(indent, f"k_restore_exception({saved});")
                    return
            self.line(indent, f"k_raise({c_string(exc.id)}, \"\");")
            return
        code, ty = self.expr(exc, env)
        self._check_exc(indent)
        self.line(indent, f"k_raise_value(\"Exception\", {self.wrap(code, ty)});")

    def _try_stmt(self, node: ast.Try, indent: int, env: dict[str, Ty]) -> None:
        n = self.counter
        self.counter += 1
        catch = f"k_catch_{n}"
        done_handlers = f"k_handlers_done_{n}"
        finally_label = f"k_finally_{n}"
        no_exc = f"k_no_exc_{n}"
        outer = self._exc_targets[-1] if self._exc_targets else None
        handler_labels = [f"k_handler_{n}_{i}" for i in range(len(node.handlers))]
        finally_action = (
            self._push_finally(node.finalbody, outer) if node.finalbody else None
        )

        self.line(indent, f"bool {no_exc} = true;")
        self._exc_targets.append(catch)
        for child in node.body:
            self.stmt(child, indent, env)
        self._exc_targets.pop()
        if finally_action is not None:
            self._exit_actions.remove(finally_action)
        self.line(indent, f"goto {done_handlers};")

        self.line(indent, f"{catch}:")
        self.line(indent, f"{no_exc} = false;")
        for index, handler in enumerate(node.handlers):
            for type_name in self._handler_types(handler):
                condition = (
                    "true"
                    if type_name is None or type_name in ("Exception", "BaseException")
                    else f"k_exc_matches({c_string(type_name)})"
                )
                self.line(indent, f"if ({condition}) goto {handler_labels[index]};")
        self.line(indent, f"goto {finally_label};")

        for index, handler in enumerate(node.handlers):
            saved = f"k_saved_exc_{n}_{index}"
            self.line(indent, f"{handler_labels[index]}:")
            self.line(indent, f"KException {saved} = k_exception;")
            bound = None
            previous_alias = None
            if handler.name:
                bound = f"k_exc_{n}_{index}"
                previous_alias = self._aliases.get(handler.name)
                self.line(indent, f"KValue {bound} = k_exc_value();")
                self.declared[bound] = DYN
                self._aliases[handler.name] = bound
                env[handler.name] = DYN
                self._reraise_names.append((handler.name, saved))
            self.line(indent, "k_clear_exception();")
            self._exc_targets.append(finally_label)
            if finally_action is not None:
                self._exit_actions.append(finally_action)
            self._reraise_vars.append(saved)
            for child in handler.body:
                self.stmt(child, indent, env)
            self._reraise_vars.pop()
            self._exc_targets.pop()
            if finally_action is not None:
                self._exit_actions.remove(finally_action)
            if handler.name:
                self._reraise_names.pop()
                if previous_alias is None:
                    self._aliases.pop(handler.name, None)
                else:
                    self._aliases[handler.name] = previous_alias
                env.pop(handler.name, None)
            self.line(indent, f"goto {finally_label};")

        self.line(indent, f"{done_handlers}:")
        self.line(indent, f"if ({no_exc}) {{")
        self._exc_targets.append(finally_label)
        if finally_action is not None:
            self._exit_actions.append(finally_action)
        for child in node.orelse:
            self.stmt(child, indent + 1, env)
        if finally_action is not None:
            self._exit_actions.remove(finally_action)
        self._exc_targets.pop()
        self.line(indent, "}")
        self.line(indent, f"goto {finally_label};")

        self.line(indent, f"{finally_label}:")
        if node.finalbody:
            self._emit_finally_block(node.finalbody, indent, env, outer)

    def _with_stmt(
        self,
        items: list[ast.withitem],
        index: int,
        body: list[ast.stmt],
        indent: int,
        env: dict[str, Ty],
    ) -> None:
        if index >= len(items):
            for child in body:
                self.stmt(child, indent, env)
            return
        item = items[index]
        n = self.counter
        self.counter += 1
        cleanup = f"k_with_cleanup_{n}"
        enter_failed = f"k_with_enter_failed_{n}"
        done = f"k_with_done_{n}"
        outer = self._exc_targets[-1] if self._exc_targets else None
        code, ty = self.expr(item.context_expr, env)
        manager = self.tmp()
        entered = self.tmp()
        self.line(indent, f"KValue {manager} = {self.wrap(code, ty)};")
        self.line(indent, f"KValue {entered} = k_with_enter({manager});")
        self.line(indent, f"if (k_exc_active) goto {enter_failed};")
        self._exc_targets.append(cleanup)
        cleanup_action = self._push_with_cleanup(manager, outer)
        if item.optional_vars is not None:
            if isinstance(item.optional_vars, ast.Name):
                name = item.optional_vars.id
                self.line(indent, f"KValue {name} = {entered};")
                self.declared[name] = DYN
                env[name] = DYN
            else:
                self.warn(item.optional_vars, "with target must be a simple name")
        self._with_stmt(items, index + 1, body, indent, env)
        self._exc_targets.pop()
        self._exit_actions.remove(cleanup_action)
        self.line(indent, f"if (k_exc_active) goto {cleanup};")
        self.line(indent, f"(void)k_with_exit({manager}, k_none(), k_none());")
        self.line(indent, f"goto {done};")
        self.line(indent, f"{cleanup}:")
        self.line(
            indent,
            f"if (k_with_exit({manager}, k_exc_type_value(), k_exc_value())) k_clear_exception();",
        )
        self.line(indent, f"goto {done};")
        self.line(indent, f"{enter_failed}:")
        self._propagate_active(indent, outer)
        self.line(indent, f"{done}:")

    def _assign_loop_target(
        self,
        node: ast.expr,
        name: str,
        code: str,
        ty: Ty,
        indent: int,
        env: dict[str, Ty],
    ) -> None:
        if not isinstance(node, ast.Name):
            self.warn(node, "loop target must be a simple name")
            return
        if self.gen_ctx and name in self.gen_ctx["names"]:
            self._gen_set(name, code, ty, indent)
            env[name] = DYN
            return
        self.line(indent, f"{ctype(ty)} {name} = {code};")
        self.declared[name] = ty
        env[name] = ty

    def _generic_for(
        self,
        node: ast.For | ast.AsyncFor,
        indent: int,
        env: dict[str, Ty],
        iterable: str,
        iterable_ty: Ty,
        target_name: str,
    ) -> None:
        """Iterate through the runtime protocol (lists, dicts, generators...)."""
        item = self.tmp()
        if self.gen_ctx is not None:
            # A yield inside the loop body suspends this frame; keep the
            # iterator in boxed locals so it survives the resume jump.
            iterator = self._gen_persist(
                f"k_iter({self.wrap(iterable, iterable_ty)})",
                GEN,
                "foriter",
                indent,
            )
        else:
            iterator = self.tmp()
            self.line(
                indent,
                f"KValue {iterator} = k_iter({self.wrap(iterable, iterable_ty)});",
            )
        self.line(indent, "for (;;) {")
        self.line(indent + 1, f"KValue {item} = k_iter_next_or_none({iterator});")
        self._check_exc(indent + 1)
        self.line(indent + 1, f"if ({item}.tag == K_NONE) break;")
        self._assign_loop_target(node.target, target_name, item, DYN, indent + 1, env)
        for child in node.body:
            self.stmt(child, indent + 1, env)
        self.line(indent, "}")

    def _for_stmt(self, node: ast.For | ast.AsyncFor, indent: int, env: dict[str, Ty]) -> None:
        target_name = node.target.id if isinstance(node.target, ast.Name) else self.tmp()
        iter_node = node.iter

        if self.gen_ctx is not None:
            iterable, iterable_ty = self.expr(iter_node, env)
            self._generic_for(node, indent, env, iterable, iterable_ty, target_name)
            return

        if (
            isinstance(iter_node, ast.Call)
            and isinstance(iter_node.func, ast.Name)
            and iter_node.func.id == "range"
        ):
            cargs = [self.expr(a, env) for a in iter_node.args]
            if len(cargs) == 1:
                start = "((int64_t)0)"
                stop = self.coerce(cargs[0][0], cargs[0][1], INT)
                step = "((int64_t)1)"
            elif len(cargs) == 2:
                start = self.coerce(cargs[0][0], cargs[0][1], INT)
                stop = self.coerce(cargs[1][0], cargs[1][1], INT)
                step = "((int64_t)1)"
            else:
                start = self.coerce(cargs[0][0], cargs[0][1], INT)
                stop = self.coerce(cargs[1][0], cargs[1][1], INT)
                step = self.coerce(cargs[2][0], cargs[2][1], INT)
            start_var = self.tmp()
            stop_var = self.tmp()
            step_var = self.tmp()
            self.line(indent, f"int64_t {start_var} = {start};")
            self.line(indent, f"int64_t {stop_var} = {stop};")
            self.line(indent, f"int64_t {step_var} = {step};")
            condition = (
                f"({target_name}) < ({stop_var})"
                if len(cargs) < 3
                else (
                    f"(({step_var}) > 0 ? ({target_name}) < ({stop_var}) "
                    f": ({target_name}) > ({stop_var}))"
                )
            )
            self.line(
                indent,
                f"for (int64_t {target_name} = {start_var}; {condition}; "
                f"{target_name} += ({step_var})) {{",
            )
            if isinstance(node.target, ast.Name):
                self.declared[target_name] = INT
                env[target_name] = INT
            for stmt in node.body:
                self.stmt(stmt, indent + 1, env)
            self.line(indent, "}")
            return

        iterable, iterable_ty = self.expr(iter_node, env)
        if iterable_ty.kind == "list":
            elem = iterable_ty.elem or DYN
            items = self.tmp()
            self.line(indent, f"KList *{items} = {iterable};")
            index = self.tmp()
            self.line(indent, f"for (int64_t {index} = 0; {index} < {items}->len; ++{index}) {{")
            item = f"{items}->items[{index}]"
            if isinstance(node.target, ast.Name):
                value = self.unwrap(item, elem) if elem.kind != "dynamic" else item
                self.line(indent + 1, f"{ctype(elem)} {target_name} = {value};")
                self.declared[target_name] = elem
                env[target_name] = elem
            for stmt in node.body:
                self.stmt(stmt, indent + 1, env)
            self.line(indent, "}")
            return

        if iterable_ty.kind == "dict":
            entries = self.tmp()
            self.line(indent, f"KDict *{entries} = {iterable};")
            index = self.tmp()
            self.line(indent, f"for (int64_t {index} = 0; {index} < {entries}->cap; ++{index}) {{")
            self.line(indent + 1, f"if (!{entries}->entries[{index}].used) continue;")
            if isinstance(node.target, ast.Name):
                self.line(indent + 1, f"KValue {target_name} = {entries}->entries[{index}].key;")
                self.declared[target_name] = DYN
                env[target_name] = DYN
            for child in node.body:
                self.stmt(child, indent + 1, env)
            self.line(indent, "}")
            return

        self._generic_for(node, indent, env, iterable, iterable_ty, target_name)
