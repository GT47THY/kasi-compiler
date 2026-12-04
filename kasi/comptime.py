"""Compile-time execution for KASI.

Two layers:

* constant folding of pure expressions (arithmetic, comparisons, literals,
  simple builtin calls), and
* ``@kasi.comptime`` functions, which are executed at compile time and whose
  constant calls are replaced by their results.

Only a small safe builtin set is exposed; compiled programs never import the
Python runtime.
"""

from __future__ import annotations

import ast
import operator
from typing import Any

_NOT_CONST = object()

SAFE_BUILTINS: dict[str, Any] = {
    "abs": abs,
    "bool": bool,
    "float": float,
    "int": int,
    "len": len,
    "max": max,
    "min": min,
    "range": range,
    "round": round,
    "str": str,
    "sum": sum,
    "True": True,
    "False": False,
    "None": None,
}

_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.BitAnd: operator.and_,
    ast.BitOr: operator.or_,
    ast.BitXor: operator.xor,
    ast.LShift: operator.lshift,
    ast.RShift: operator.rshift,
}

_UNARYOPS = {ast.USub: operator.neg, ast.UAdd: operator.pos, ast.Invert: operator.invert, ast.Not: operator.not_}

_COMPARES = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
    ast.Is: operator.is_,
    ast.IsNot: operator.is_not,
    ast.In: lambda a, b: a in b,
    ast.NotIn: lambda a, b: a not in b,
}


def _literal(node: ast.AST) -> Any:
    """Evaluate a pure expression to a Python value, or return _NOT_CONST."""
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        values = [_literal(e) for e in node.elts]
        if any(v is _NOT_CONST for v in values):
            return _NOT_CONST
        return tuple(values) if isinstance(node, ast.Tuple) else values
    if isinstance(node, ast.Dict):
        keys = [_literal(k) for k in node.keys]
        values = [_literal(v) for v in node.values]
        if any(v is _NOT_CONST for v in keys + values):
            return _NOT_CONST
        return dict(zip(keys, values))
    if isinstance(node, ast.BinOp):
        fn = _BINOPS.get(type(node.op))
        left, right = _literal(node.left), _literal(node.right)
        if fn is None or left is _NOT_CONST or right is _NOT_CONST:
            return _NOT_CONST
        try:
            return fn(left, right)
        except Exception:
            return _NOT_CONST
    if isinstance(node, ast.UnaryOp):
        fn = _UNARYOPS.get(type(node.op))
        value = _literal(node.operand)
        if fn is None or value is _NOT_CONST:
            return _NOT_CONST
        try:
            return fn(value)
        except Exception:
            return _NOT_CONST
    if isinstance(node, ast.BoolOp):
        values = [_literal(v) for v in node.values]
        if any(v is _NOT_CONST for v in values):
            return _NOT_CONST
        return all(values) if isinstance(node.op, ast.And) else any(values)
    if isinstance(node, ast.Compare):
        left = _literal(node.left)
        if left is _NOT_CONST:
            return _NOT_CONST
        for op_node, comparator in zip(node.ops, node.comparators):
            fn = _COMPARES.get(type(op_node))
            right = _literal(comparator)
            if fn is None or right is _NOT_CONST:
                return _NOT_CONST
            try:
                if not fn(left, right):
                    return False
            except Exception:
                return _NOT_CONST
            left = right
        return True
    if isinstance(node, ast.IfExp):
        cond = _literal(node.test)
        if cond is _NOT_CONST:
            return _NOT_CONST
        return _literal(node.body) if cond else _literal(node.orelse)
    if isinstance(node, ast.Subscript):
        base = _literal(node.value)
        index = _literal(node.slice)
        if base is _NOT_CONST or index is _NOT_CONST:
            return _NOT_CONST
        try:
            return base[index]
        except Exception:
            return _NOT_CONST
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        fn = SAFE_BUILTINS.get(node.func.id)
        args = [_literal(a) for a in node.args]
        if fn is None or any(a is _NOT_CONST for a in args) or node.keywords:
            return _NOT_CONST
        try:
            return fn(*args)
        except Exception:
            return _NOT_CONST
    if isinstance(node, ast.JoinedStr):
        pieces: list[str] = []
        for part in node.values:
            if isinstance(part, ast.Constant) and isinstance(part.value, str):
                pieces.append(part.value)
            elif isinstance(part, ast.FormattedValue):
                value = _literal(part.value)
                if value is _NOT_CONST:
                    return _NOT_CONST
                pieces.append(str(value))
            else:
                return _NOT_CONST
        return "".join(pieces)
    return _NOT_CONST


def _is_comptime(decorator: ast.expr) -> bool:
    if isinstance(decorator, ast.Name):
        return decorator.id == "comptime"
    if isinstance(decorator, ast.Attribute):
        return (
            decorator.attr == "comptime"
            and isinstance(decorator.value, ast.Name)
            and decorator.value.id == "kasi"
        )
    return False


class _Folder(ast.NodeTransformer):
    def __init__(self) -> None:
        self.count = 0

    def visit(self, node: ast.AST) -> ast.AST:
        node = super().generic_visit(node)
        if isinstance(node, (ast.expr,)):
            value = _literal(node)
            if value is not _NOT_CONST and isinstance(value, (int, float, bool, str)):
                self.count += 1
                return ast.copy_location(ast.Constant(value=value), node)
        return node


def fold(tree: ast.Module) -> int:
    """Fold pure constant expressions in place. Returns the number folded."""
    folder = _Folder()
    folder.visit(tree)
    return folder.count


def run_comptime(tree: ast.Module) -> tuple[int, list[str]]:
    """Execute @kasi.comptime functions and inline constant call results.

    Returns (number of calls folded, warnings for calls that could not fold).
    """
    functions: dict[str, ast.FunctionDef] = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and any(_is_comptime(d) for d in node.decorator_list):
            functions[node.name] = node

    if not functions:
        return 0, []

    namespace: dict[str, Any] = {"__builtins__": SAFE_BUILTINS}
    executable = ast.Module(
        body=[
            ast.copy_location(
                ast.FunctionDef(
                    name=fn.name,
                    args=fn.args,
                    body=fn.body,
                    decorator_list=[],
                    returns=fn.returns,
                    type_comment=fn.type_comment,
                ),
                fn,
            )
            for fn in functions.values()
        ],
        type_ignores=[],
    )
    try:
        exec(compile(ast.fix_missing_locations(executable), "<kasi-comptime>", "exec"), namespace)
    except Exception:
        return 0, ["@kasi.comptime function body could not be evaluated at compile time"]

    replacements: dict[int, ast.Constant] = {}
    unfolded: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
            continue
        fn = namespace.get(node.func.id)
        if fn is None or node.func.id not in functions:
            continue
        args = [_literal(a) for a in node.args]
        if any(a is _NOT_CONST for a in args) or node.keywords:
            unfolded.append(f"line {node.lineno}: comptime call to {node.func.id} needs constant arguments")
            continue
        try:
            value = fn(*args)
        except Exception as exc:
            unfolded.append(f"line {node.lineno}: comptime call failed: {type(exc).__name__}")
            continue
        if isinstance(value, (int, float, bool, str)):
            replacements[id(node)] = ast.copy_location(ast.Constant(value=value), node)
        else:
            unfolded.append(f"line {node.lineno}: comptime call returned a non-scalar value")

    class Inline(ast.NodeTransformer):
        def visit_Call(self, node: ast.Call) -> ast.AST:
            return replacements.get(id(node), self.generic_visit(node))

    Inline().visit(tree)

    tree.body[:] = [
        node
        for node in tree.body
        if not (isinstance(node, ast.FunctionDef) and node.name in functions)
    ]
    return len(replacements), unfolded
