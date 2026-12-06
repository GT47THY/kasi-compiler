"""Type inference for the KASI subset of Python.

Unknown values degrade to ``dynamic`` (the tagged C runtime) rather than
aborting compilation. Function parameter types are recovered from call sites,
so users do not need to write annotations.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
from typing import Optional

from .explain import ExprInfo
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
    merge_param,
    unify,
)

def walk_own_body(body: list[ast.stmt]):
    """Walk a function body without descending into nested scopes."""
    stack: list[ast.AST] = list(body)
    while stack:
        node = stack.pop()
        yield node
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)):
            continue
        stack.extend(ast.iter_child_nodes(node))


EXCEPTION_TYPES = {
    "BaseException",
    "Exception",
    "ArithmeticError",
    "AttributeError",
    "ImportError",
    "IndexError",
    "KeyError",
    "NameError",
    "OSError",
    "RuntimeError",
    "StopIteration",
    "TypeError",
    "ValueError",
    "ZeroDivisionError",
}


@dataclass
class FuncInfo:
    name: str
    params: list[tuple[str, Ty]]
    body: list[ast.stmt] = field(default_factory=list)
    ret: Ty = DYN
    node: Optional[ast.FunctionDef] = None
    class_name: Optional[str] = None
    method_name: Optional[str] = None
    is_method: bool = False
    vararg: Optional[str] = None
    kwarg: Optional[str] = None
    positional_names: list[str] = field(default_factory=list)
    kwonly_names: list[str] = field(default_factory=list)
    defaults: dict[str, ast.expr] = field(default_factory=dict)
    is_native: bool = False
    native_header: Optional[str] = None
    is_comptime: bool = False
    is_async: bool = False
    is_nested: bool = False
    is_generator: bool = False
    owner: Optional[str] = None
    free_vars: list[str] = field(default_factory=list)
    decorators: list[ast.expr] = field(default_factory=list)


class Inferencer:
    def __init__(self) -> None:
        self.funcs: dict[str, FuncInfo] = {}
        self.classes: set[str] = set()
        self.class_bases: dict[str, list[str]] = {}
        self.func_nodes: dict[int, str] = {}
        self.modules: set[str] = set()
        self.module_attrs: dict[str, set[str]] = {}
        self.module_aliases: dict[str, str] = {}
        self.module_submodules: dict[str, dict[str, str]] = {}
        self.module_values: set[str] = set()
        self.builtin_aliases: dict[str, str] = {}
        self.warnings: list[str] = []
        self._warned: set[tuple[int, str]] = set()
        self.expr_infos: dict[int, ExprInfo] = {}

    def warn(self, node: ast.AST, message: str) -> None:
        key = (getattr(node, "lineno", 0), message)
        if key not in self._warned:
            self._warned.add(key)
            self.warnings.append(f"line {key[0]}: {message}")

    # ------------------------------------------------------------------ setup

    def analyze(self, tree: ast.Module) -> dict[str, FuncInfo]:
        self._collect_functions(tree)

        module_env: dict[str, Ty] = {}
        for stmt in tree.body:
            if not isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                self.infer_stmt(stmt, module_env)

        # Call-site feedback: infer unannotated parameters from actual calls,
        # then refine return types. A few rounds handles simple recursion.
        for _ in range(4):
            for call in ast.walk(tree):
                if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Name):
                    continue
                fi = self.funcs.get(call.func.id)
                if fi is None or fi.is_native or fi.is_comptime:
                    continue
                names = [name for name, _ in fi.params]
                for index, arg in enumerate(call.args):
                    if isinstance(arg, ast.Starred) or index >= len(fi.positional_names):
                        break
                    name = fi.positional_names[index]
                    slot = names.index(name)
                    current = fi.params[slot][1]
                    inferred = self.infer_expr(arg, module_env)
                    fi.params[slot] = (name, merge_param(current, inferred))
                for keyword in call.keywords:
                    if keyword.arg is None or keyword.arg not in names:
                        continue
                    slot = names.index(keyword.arg)
                    name, current = fi.params[slot]
                    inferred = self.infer_expr(keyword.value, module_env)
                    fi.params[slot] = (name, merge_param(current, inferred))
            for fi in self.funcs.values():
                if fi.is_native or fi.is_comptime:
                    continue
                names = [name for name, _ in fi.params]
                for name, default in fi.defaults.items():
                    if name not in names:
                        continue
                    slot = names.index(name)
                    inferred = self.infer_expr(default, module_env)
                    fi.params[slot] = (
                        name,
                        merge_param(fi.params[slot][1], inferred),
                    )
                self.infer_function(fi)

        # Recompute module-level types with the refined function signatures.
        module_env = {}
        for stmt in tree.body:
            if not isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                self.infer_stmt(stmt, module_env)
        return self.funcs

    def _collect_functions(self, tree: ast.Module) -> None:
        owners: dict[int, str] = {}
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                owners[id(node)] = node.name
                self._add_function(node)
            elif isinstance(node, ast.ClassDef):
                self.classes.add(node.name)
                self.class_bases[node.name] = [
                    base_name for base in node.bases
                    if (base_name := self._base_name(base)) is not None
                ]
                for child in node.body:
                    if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        owners[id(child)] = f"{node.name}.{child.name}"
                        self._add_function(child, owner=node.name)

        def visit(node: ast.AST, owner: Optional[str]) -> None:
            for child in ast.iter_child_nodes(node):
                if not isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    visit(child, owner)
                    continue
                child_owner = owners.get(id(child))
                if child_owner is None:
                    child_owner = f"{owner}.{child.name}" if owner else child.name
                    owners[id(child)] = child_owner
                    self._add_function(child, owner=owner, nested=True)
                visit(child, child_owner)

        visit(tree, None)
        self._compute_free_vars()

    def _compute_free_vars(self) -> None:
        """Find closure captures for nested functions (needed by decorators)."""
        builtins = {
            "print", "len", "range", "int", "float", "str", "bool", "list", "dict",
            "isinstance", "issubclass", "super", "object", "True", "False", "None",
            "iter", "next", "run",
            "abs", "min", "max", "sum", "sorted", "enumerate", "zip", "any", "all",
            "round", "reversed", "map", "filter", "divmod", "chr", "ord", "repr",
            "open",
        }
        globals_ = {
            name for name in self.funcs
            if not self.funcs[name].is_nested and "." not in name
        } | self.classes
        for fi in self.funcs.values():
            if not fi.is_nested or fi.node is None:
                continue
            local: set[str] = {name for name, _ in fi.params}
            for child in ast.walk(ast.Module(body=fi.body, type_ignores=[])):
                if isinstance(child, ast.Name) and isinstance(child.ctx, (ast.Store, ast.Del)):
                    local.add(child.id)
                elif isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    local.add(child.name)
                    local.update(
                        arg.arg for arg in (
                            list(getattr(child.args, "posonlyargs", []))
                            + list(child.args.args)
                            + list(child.args.kwonlyargs)
                        )
                    )
                    if child.args.vararg:
                        local.add(child.args.vararg.arg)
                    if child.args.kwarg:
                        local.add(child.args.kwarg.arg)
                elif isinstance(child, ast.ClassDef):
                    local.add(child.name)
                elif isinstance(child, (ast.Import, ast.ImportFrom)):
                    for alias in child.names:
                        local.add(alias.asname or alias.name.split(".")[0])
            free: list[str] = []
            for child in ast.walk(ast.Module(body=fi.body, type_ignores=[])):
                if (
                    isinstance(child, ast.Name)
                    and isinstance(child.ctx, ast.Load)
                    and child.id not in local
                    and child.id not in globals_
                    and child.id not in builtins
                    and child.id not in free
                ):
                    free.append(child.id)
            fi.free_vars = free

    def _module_path(self, node: ast.expr) -> Optional[str]:
        """Resolve a (possibly dotted) expression to a known local module."""
        if isinstance(node, ast.Name):
            return self.module_aliases.get(node.id)
        if isinstance(node, ast.Attribute):
            parent = self._module_path(node.value)
            if parent:
                return self.module_submodules.get(parent, {}).get(node.attr)
        return None

    def _module_attr_target(self, node: ast.Attribute) -> Optional[str]:
        module = self._module_path(node.value)
        if module in ("math", "random", "json"):
            return module
        if module and node.attr in self.module_attrs.get(module, set()):
            return module
        return None

    @staticmethod
    def _base_name(node: ast.expr) -> Optional[str]:
        if isinstance(node, ast.Name):
            return node.id
        if isinstance(node, ast.Attribute):
            return node.attr
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return node.value
        return None

    @staticmethod
    def _is_kasi_decorator(decorator: ast.expr) -> bool:
        target = decorator.func if isinstance(decorator, ast.Call) else decorator
        return (
            isinstance(target, ast.Attribute)
            and isinstance(target.value, ast.Name)
            and target.value.id == "kasi"
        )

    @staticmethod
    def _decorator_flags(node: ast.FunctionDef) -> tuple[bool, Optional[str], bool]:
        """Read ``@kasi.native`` / ``@kasi.comptime`` without importing kasi.

        Returns (is_native, native_header, is_comptime).
        """
        is_native = False
        header: Optional[str] = None
        is_comptime = False
        for decorator in node.decorator_list:
            target = decorator.func if isinstance(decorator, ast.Call) else decorator
            if not (
                isinstance(target, ast.Attribute)
                and isinstance(target.value, ast.Name)
                and target.value.id == "kasi"
            ):
                continue
            if target.attr == "native":
                is_native = True
                if isinstance(decorator, ast.Call) and decorator.args:
                    value = decorator.args[0]
                    if isinstance(value, ast.Constant) and isinstance(value.value, str):
                        header = value.value
            elif target.attr == "comptime":
                is_comptime = True
        return is_native, header, is_comptime

    def _add_function(
        self,
        node: ast.FunctionDef | ast.AsyncFunctionDef,
        owner: Optional[str] = None,
        nested: bool = False,
    ) -> None:
        name = f"{owner}.{node.name}" if owner else node.name
        if name in self.funcs:
            self.warn(node, f"duplicate function {name!r}")
            return
        native, header, comptime = self._decorator_flags(node)
        args = node.args
        positional = list(args.posonlyargs) + list(args.args)
        kwonly = list(args.kwonlyargs)
        info = FuncInfo(
            name=name,
            params=[(arg.arg, DYN) for arg in positional + kwonly],
            body=node.body,
            node=node,
            is_native=native,
            native_header=header,
            is_comptime=comptime,
            is_async=isinstance(node, ast.AsyncFunctionDef),
            is_nested=nested,
            owner=owner,
            is_generator=isinstance(node, ast.AsyncFunctionDef) or any(
                isinstance(child, (ast.Yield, ast.YieldFrom))
                for child in walk_own_body(node.body)
            ),
            decorators=[
                decorator for decorator in node.decorator_list
                if not self._is_kasi_decorator(decorator)
            ],
        )
        self.func_nodes[id(node)] = name
        if owner and not nested:
            info.class_name = owner
            info.method_name = node.name
            info.is_method = True
            # Method parameters arrive boxed through the dynamic dispatcher.
            info.params[:] = [(arg_name, DYN) for arg_name, _ in info.params]
        info.vararg = args.vararg.arg if args.vararg else None
        info.kwarg = args.kwarg.arg if args.kwarg else None
        if info.vararg:
            info.params.append((info.vararg, LIST(DYN)))
        if info.kwarg:
            info.params.append((info.kwarg, DICT))
        info.positional_names = [arg.arg for arg in positional]
        info.kwonly_names = [arg.arg for arg in kwonly]
        if args.defaults:
            for arg, default in zip(positional[len(positional) - len(args.defaults) :], args.defaults):
                info.defaults[arg.arg] = default
        for arg, default in zip(kwonly, args.kw_defaults):
            if default is not None:
                info.defaults[arg.arg] = default
        if native and not owner:
            # Native ABI signatures come from ordinary Python annotations; the
            # body is supplied by the external C library, not by KASI.
            for index, arg in enumerate(positional + kwonly):
                annotated = annotation_type(arg.annotation)
                if annotated is not None:
                    info.params[index] = (arg.arg, annotated)
            info.ret = annotation_type(node.returns) or DYN
        self.funcs[name] = info

    def infer_function(self, fi: FuncInfo) -> Ty:
        if fi.is_native:
            return fi.ret
        env = {name: ty for name, ty in fi.params}
        for name in fi.free_vars:
            env.setdefault(name, DYN)

        # Seed with returns that do not call this function recursively, so
        # recursion like fib(n - 1) can specialize to int instead of dynamic.
        direct: list[Ty] = []
        for node in walk_own_body(fi.body):
            if isinstance(node, ast.Return) and node.value is not None:
                if not self._calls(node.value, fi.name):
                    direct.append(self.infer_expr(node.value, env))
        fi.ret = unify_many(direct) if direct else NONE

        for _ in range(4):
            returns: list[Ty] = []
            for stmt in fi.body:
                self.infer_stmt(stmt, env, returns)
            new_ret = unify_many(returns) if returns else NONE
            if new_ret == fi.ret:
                break
            fi.ret = new_ret
        if fi.is_generator:
            fi.ret = GEN
        return fi.ret

    @staticmethod
    def _calls(node: ast.AST, name: str) -> bool:
        return any(
            isinstance(child, ast.Call)
            and isinstance(child.func, ast.Name)
            and child.func.id == name
            for child in ast.walk(node)
        )

    # ------------------------------------------------------------ expressions

    @staticmethod
    def _expr_reason(node: ast.AST, ty: Ty, env: dict[str, Ty]) -> str:
        """Human-readable name of the inference rule that produced ``ty``."""
        if isinstance(node, ast.Constant):
            return "literal"
        if isinstance(node, ast.Name):
            return "parameter / local binding" if node.id in env else "unbound name -> dynamic"
        if isinstance(node, ast.BinOp):
            return "native operator" if ty.kind != "dynamic" else "operator needs dynamic fallback"
        if isinstance(node, (ast.BoolOp, ast.Compare)):
            return "boolean comparison"
        if isinstance(node, ast.List):
            return "list element unification"
        if isinstance(node, ast.Dict):
            return "dict value unification"
        if isinstance(node, (ast.ListComp, ast.DictComp)):
            return "comprehension element type"
        if isinstance(node, ast.Call):
            name = node.func.id if isinstance(node.func, ast.Name) else "method"
            return f"call to {name}()"
        if isinstance(node, ast.Subscript):
            return "container element"
        if isinstance(node, ast.IfExp):
            return "branch unification"
        if isinstance(node, ast.JoinedStr):
            return "f-string -> str"
        if isinstance(node, ast.Attribute):
            return "attribute -> dynamic object"
        if isinstance(node, (ast.Yield, ast.YieldFrom, ast.Await)):
            return "generator / coroutine suspension"
        return f"{type(node).__name__} rule"

    def infer_expr(self, node: ast.AST, env: dict[str, Ty]) -> Ty:
        """Infer a type and record its origin for ``--explain`` / ``kasi types``."""
        before = len(self.warnings)
        ty = self._infer_expr(node, env)
        line = getattr(node, "lineno", 0)
        degraded = any(
            warning.startswith(f"line {line}:") for warning in self.warnings[before:]
        )
        self.expr_infos[id(node)] = ExprInfo(
            line=line,
            col=getattr(node, "col_offset", 0),
            type=str(ty),
            native=ty.kind not in ("dynamic", "object") and not degraded,
            reason=self._expr_reason(node, ty, env),
            node=type(node).__name__,
            degraded=degraded,
        )
        return ty

    def _infer_expr(self, node: ast.AST, env: dict[str, Ty]) -> Ty:
        if isinstance(node, ast.Constant):
            value = node.value
            if type(value) is bool:
                return BOOL
            if type(value) is int:
                return INT
            if type(value) is float:
                return FLOAT
            if type(value) is str:
                return STR
            return NONE

        if isinstance(node, ast.Name):
            return env.get(node.id, DYN)

        if isinstance(node, ast.BinOp):
            left = self.infer_expr(node.left, env)
            right = self.infer_expr(node.right, env)
            return self._binop_type(node.op, left, right)

        if isinstance(node, ast.UnaryOp):
            operand = self.infer_expr(node.operand, env)
            if isinstance(node.op, ast.Not):
                return BOOL
            if isinstance(node.op, (ast.USub, ast.UAdd, ast.Invert)):
                return INT if is_num(operand) else DYN
            return DYN

        if isinstance(node, (ast.BoolOp, ast.Compare)):
            return BOOL

        if isinstance(node, ast.List):
            if not node.elts:
                return LIST(DYN)
            return LIST(unify_many([self.infer_expr(e, env) for e in node.elts]))

        if isinstance(node, ast.Dict):
            if not node.keys:
                return DICT
            return MAP(unify_many([self.infer_expr(v, env) for v in node.values]))

        if isinstance(node, (ast.ListComp, ast.DictComp)):
            comp_env = self._comp_env(node.generators, dict(env))
            if isinstance(node, ast.DictComp):
                return MAP(self.infer_expr(node.value, comp_env))
            return LIST(self.infer_expr(node.elt, comp_env))

        if isinstance(node, (ast.SetComp, ast.GeneratorExp)):
            self.warn(node, f"{type(node).__name__} uses the dynamic fallback")
            return DYN

        if isinstance(node, ast.Starred):
            return self.infer_expr(node.value, env)

        if isinstance(node, (ast.Yield, ast.YieldFrom, ast.Await)):
            for child in ast.iter_child_nodes(node):
                self.infer_expr(child, env)
            return DYN

        if isinstance(node, ast.NamedExpr):
            ty = self.infer_expr(node.value, env)
            if isinstance(node.target, ast.Name):
                env[node.target.id] = ty
            return ty

        if isinstance(node, ast.Tuple):
            self.warn(node, "tuples use the dynamic fallback")
            return DYN

        if isinstance(node, ast.Subscript):
            container = self.infer_expr(node.value, env)
            if is_list(container):
                return container.elem or DYN
            if is_dict(container):
                return container.elem or DYN
            if container == STR:
                return STR
            return DYN

        if isinstance(node, ast.Call):
            return self._call_type(node, env)

        if isinstance(node, ast.IfExp):
            return unify(
                self.infer_expr(node.body, env), self.infer_expr(node.orelse, env)
            )

        if isinstance(node, ast.JoinedStr):
            return STR

        if isinstance(node, ast.Attribute):
            module = self._module_attr_target(node)
            if module is None:
                self.warn(node, "attributes use the dynamic fallback")
            elif node.attr in self.module_submodules.get(module, {}):
                return MODULE
            return DYN

        self.warn(node, f"{type(node).__name__} expression uses the dynamic fallback")
        return DYN

    def _comp_env(self, generators: list[ast.comprehension], env: dict[str, Ty]) -> dict[str, Ty]:
        local = dict(env)
        for generator in generators:
            iterable = self.infer_expr(generator.iter, local)
            if iterable == RANGE:
                element = INT
            elif is_list(iterable):
                element = iterable.elem or DYN
            elif is_dict(iterable):
                element = iterable.elem or DYN
            else:
                element = DYN
            self._bind(generator.target, element, local)
            for condition in generator.ifs:
                self.infer_expr(condition, local)
        return local

    def _binop_type(self, op: ast.operator, left: Ty, right: Ty) -> Ty:
        if isinstance(op, ast.Add):
            if left == STR and right == STR:
                return STR
            if is_list(left) and is_list(right):
                return LIST(unify(left.elem or DYN, right.elem or DYN))
        if is_num(left) and is_num(right):
            if isinstance(op, ast.Div):
                return FLOAT
            if isinstance(op, (ast.FloorDiv, ast.Mod, ast.Pow, ast.BitAnd, ast.BitOr, ast.BitXor)):
                return INT
            return FLOAT if FLOAT in (left, right) else INT
        return DYN

    def _call_type(self, node: ast.Call, env: dict[str, Ty]) -> Ty:
        # A callee's signature determines the result, but its arguments still
        # need recording so ``--explain`` can show every expression's rule.
        for arg in node.args:
            self.infer_expr(arg.value if isinstance(arg, ast.Starred) else arg, env)
        for keyword in node.keywords:
            self.infer_expr(keyword.value, env)
        name = node.func.id if isinstance(node.func, ast.Name) else None
        if isinstance(node.func, ast.Attribute) and self._module_attr_target(node.func):
            return DYN
        if name in self.module_values:
            return DYN
        if name in self.builtin_aliases:
            return DYN
        if name == "print":
            return NONE
        if name == "len":
            return INT
        if name == "range":
            return RANGE
        if name == "int":
            return INT
        if name == "float":
            return FLOAT
        if name == "str":
            return STR
        if name == "bool":
            return BOOL
        if name in ("isinstance", "issubclass"):
            return BOOL
        if name == "super":
            return OBJ
        if name == "iter":
            return GEN
        if name in ("next", "run"):
            return DYN
        if name == "abs":
            if node.args:
                return self.infer_expr(node.args[0], env)
            return DYN
        if name in ("min", "max", "sum"):
            if name == "sum" and len(node.args) > 1:
                return unify(self.infer_expr(node.args[0], env), self.infer_expr(node.args[1], env))
            if node.args:
                arg = self.infer_expr(node.args[0], env)
                if is_list(arg):
                    return arg.elem or DYN
                return arg
            return DYN
        if name in ("sorted", "reversed", "map", "filter"):
            if node.args:
                arg = self.infer_expr(node.args[0], env)
                if is_list(arg):
                    return LIST(arg.elem or DYN)
            return LIST(DYN)
        if name in ("enumerate", "zip"):
            return LIST(DYN)
        if name in ("any", "all"):
            return BOOL
        if name == "round":
            return INT if len(node.args) <= 1 else FLOAT
        if name == "divmod":
            return LIST(DYN)
        if name == "chr":
            return STR
        if name == "ord":
            return INT
        if name == "repr":
            return STR
        if name == "list":
            if node.args:
                arg = self.infer_expr(node.args[0], env)
                if is_list(arg):
                    return arg
                return LIST(DYN)
            return LIST(DYN)
        if name == "dict":
            if node.args:
                return self.infer_expr(node.args[0], env)
            if node.keywords:
                return MAP(unify_many([self.infer_expr(k.value, env) for k in node.keywords]))
            return DICT
        if name in self.classes or name in EXCEPTION_TYPES:
            return OBJ
        if name in self.funcs:
            return self.funcs[name].ret
        self.warn(node, f"call to {name!r} uses the dynamic fallback")
        return DYN

    # ------------------------------------------------------------- statements

    def infer_stmt(
        self,
        node: ast.stmt,
        env: dict[str, Ty],
        returns: Optional[list[Ty]] = None,
    ) -> None:
        if isinstance(node, ast.Assign):
            ty = self.infer_expr(node.value, env)
            for target in node.targets:
                self._bind(target, ty, env)
            return

        if isinstance(node, ast.AnnAssign):
            ty = annotation_type(node.annotation)
            if ty is None:
                ty = self.infer_expr(node.value, env) if node.value else DYN
            self._bind(node.target, ty, env)
            return

        if isinstance(node, ast.AugAssign):
            current = env.get(node.target.id, DYN) if isinstance(node.target, ast.Name) else DYN
            rhs = self.infer_expr(node.value, env)
            ty = self._binop_type(node.op, current, rhs)
            if isinstance(node.target, ast.Name):
                env[node.target.id] = ty
            return

        if isinstance(node, ast.Return):
            if returns is not None:
                returns.append(self.infer_expr(node.value, env) if node.value else NONE)
            return

        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            return

        if isinstance(node, ast.If):
            then_env = dict(env)
            else_env = dict(env)
            for stmt in node.body:
                self.infer_stmt(stmt, then_env, returns)
            for stmt in node.orelse:
                self.infer_stmt(stmt, else_env, returns)
            merge_envs(env, then_env, else_env)
            return

        if isinstance(node, (ast.While, ast.For, ast.AsyncFor)):
            body_env = dict(env)
            if isinstance(node, (ast.For, ast.AsyncFor)):
                iter_ty = self.infer_expr(node.iter, body_env)
                element = INT if iter_ty == RANGE else (iter_ty.elem or DYN if is_list(iter_ty) else DYN)
                self._bind(node.target, element, body_env)
            for stmt in node.body:
                self.infer_stmt(stmt, body_env, returns)
            for stmt in node.orelse:
                self.infer_stmt(stmt, env, returns)
            merge_envs(env, env, body_env)
            return

        if isinstance(node, ast.Expr):
            self.infer_expr(node.value, env)
            return

        if isinstance(node, ast.Import):
            for alias in node.names:
                resolved = alias.name in self.modules
                root = alias.name.split(".")[0]
                if not resolved and root not in ("math", "random", "json"):
                    self.warn(node, "imports yield dynamic module objects, not Python modules")
                if alias.asname:
                    binding, module = alias.asname, alias.name
                else:
                    binding, module = root, root
                if resolved or root in ("math", "random", "json"):
                    self.module_aliases[binding] = module
                env[binding] = MODULE if (resolved or root in ("math", "random", "json")) else OBJ
            return

        if isinstance(node, ast.ImportFrom):
            module = node.module or ""
            resolved = module in self.modules
            builtin_module = module in ("math", "random", "json")
            if not resolved and not builtin_module:
                self.warn(node, "from-imports yield dynamic values, not Python objects")
            for alias in node.names:
                binding = alias.asname or alias.name
                submodule = self.module_submodules.get(module, {}).get(alias.name)
                if submodule:
                    self.module_aliases[binding] = submodule
                    env[binding] = MODULE
                elif resolved:
                    self.module_values.add(binding)
                    env[binding] = DYN
                elif builtin_module:
                    self.builtin_aliases[binding] = f"{module}:{alias.name}"
                    env[binding] = DYN
                else:
                    env[binding] = DYN
            return

        if isinstance(node, ast.Try):
            branch_env = dict(env)
            for stmt in node.body:
                self.infer_stmt(stmt, branch_env, returns)
            for handler in node.handlers:
                handler_env = dict(env)
                if handler.type is not None:
                    self.infer_expr(handler.type, handler_env)
                if handler.name:
                    handler_env[handler.name] = DYN
                for stmt in handler.body:
                    self.infer_stmt(stmt, handler_env, returns)
            else_env = dict(env)
            for stmt in node.orelse:
                self.infer_stmt(stmt, else_env, returns)
            final_env = dict(env)
            for stmt in node.finalbody:
                self.infer_stmt(stmt, final_env, returns)
            return

        if isinstance(node, ast.Raise):
            if node.exc is not None:
                self.infer_expr(node.exc, env)
            return

        if isinstance(node, (ast.With, ast.AsyncWith)):
            body_env = dict(env)
            for item in node.items:
                self.infer_expr(item.context_expr, body_env)
                if item.optional_vars is not None:
                    self._bind(item.optional_vars, DYN, body_env)
            for stmt in node.body:
                self.infer_stmt(stmt, body_env, returns)
            return

        if isinstance(node, ast.ClassDef):
            self.warn(node, "classes use the dynamic object runtime")
            for child in node.body:
                if not isinstance(child, ast.FunctionDef):
                    self.infer_stmt(child, dict(env), returns)
            return

        if isinstance(node, (ast.Pass, ast.Break, ast.Continue)):
            return

        self.warn(node, f"{type(node).__name__} statement uses the dynamic fallback")

    def _bind(self, target: ast.AST, ty: Ty, env: dict[str, Ty]) -> None:
        if isinstance(target, ast.Name):
            env[target.id] = ty
        elif isinstance(target, (ast.Tuple, ast.List)):
            for element in target.elts:
                self._bind(element, DYN, env)
        elif isinstance(target, ast.Subscript):
            pass  # list element assignment: container type is unchanged


def unify_many(types: list[Ty]) -> Ty:
    if not types:
        return DYN
    result = types[0]
    for ty in types[1:]:
        result = unify(result, ty)
    return result


def merge_envs(target: dict[str, Ty], a: dict[str, Ty], b: dict[str, Ty]) -> None:
    """Merge two branch environments into ``target``."""
    for name in set(a) | set(b):
        if name in a and name in b:
            target[name] = unify(a[name], b[name])
        else:
            target[name] = DYN
    # Remove bindings that were only introduced in a branch but not the other.
    for name in list(target):
        if name not in a and name not in b:
            del target[name]


def annotation_type(node: Optional[ast.expr]) -> Optional[Ty]:
    """Map simple ``int``/``list[int]`` style annotations into the lattice."""
    if node is None:
        return None
    if isinstance(node, ast.Name):
        return {
            "int": INT,
            "float": FLOAT,
            "bool": BOOL,
            "str": STR,
            "object": DYN,
            "Any": DYN,
        }.get(node.id)
    if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name):
        if node.value.id in ("list", "List"):
            return LIST(annotation_type(node.slice) or DYN)
    return None
