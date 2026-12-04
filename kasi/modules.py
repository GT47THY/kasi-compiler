"""Compile-time local module loading.

KASI does not embed a Python interpreter. Imports of local ``.py`` files are
therefore resolved while compiling and their definitions are emitted into the
same C translation unit. Each module gets a runtime module object whose
attributes point at its compiled functions and constants.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


@dataclass
class ModuleInfo:
    """A local module merged into the current compilation unit."""

    name: str
    path: Path
    exports: dict[str, tuple[str, str]] = field(default_factory=dict)
    constants: dict[str, ast.expr] = field(default_factory=dict)
    submodules: dict[str, str] = field(default_factory=dict)

    @property
    def c_prefix(self) -> str:
        return self.name.replace(".", "_")


class _Prefixer(ast.NodeTransformer):
    """Rename a module's top-level names so they cannot collide."""

    def __init__(self, prefix: str, names: set[str]) -> None:
        self.prefix = prefix
        self.names = names

    def visit_Name(self, node: ast.Name) -> ast.Name:  # noqa: N802
        if node.id in self.names:
            node.id = self.prefix + node.id
        return node

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.FunctionDef:  # noqa: N802
        renamed = self.prefix + node.name
        self.names.add(node.name)
        node.name = renamed
        return self.generic_visit(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> ast.AsyncFunctionDef:  # noqa: N802
        renamed = self.prefix + node.name
        self.names.add(node.name)
        node.name = renamed
        return self.generic_visit(node)

    def visit_ClassDef(self, node: ast.ClassDef) -> ast.ClassDef:  # noqa: N802
        renamed = self.prefix + node.name
        self.names.add(node.name)
        node.name = renamed
        return self.generic_visit(node)


def _module_path(name: str, base: Path) -> Optional[Path]:
    parts = name.split(".")
    candidates = [
        base.joinpath(*parts).with_suffix(".py"),
        base.joinpath(*parts, "__init__.py"),
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    return None


def _literal(node: ast.expr) -> Optional[ast.expr]:
    """Return a node if it is a value KASI can compile as a module constant."""
    try:
        value = ast.literal_eval(node)
    except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
        return None
    if type(value) in (int, float, bool, str) or value is None:
        return node
    return None


def _import_names(tree: ast.Module, base: Path) -> list[str]:
    """Collect local module names, including package parents and submodules."""
    names: list[str] = []

    def add(name: str) -> None:
        parts = name.split(".")
        for index in range(1, len(parts) + 1):
            candidate = ".".join(parts[:index])
            if candidate not in names:
                names.append(candidate)

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            add(node.module)
            for alias in node.names:
                if alias.name != "*" and _module_path(
                    node.module + "." + alias.name, base
                ):
                    add(node.module + "." + alias.name)
    return names


def resolve_modules(tree: ast.Module, source: Path) -> tuple[dict[str, ModuleInfo], list[str]]:
    """Find local modules reachable from ``tree`` and prepare merged AST nodes.

    Returns the module descriptions plus top-level definitions that should be
    appended to the main AST before inference.
    """
    base = source.parent
    modules: dict[str, ModuleInfo] = {}
    merged: list[ast.stmt] = []
    pending = _import_names(tree, base)
    seen: set[str] = set()

    while pending:
        name = pending.pop(0)
        if name in seen or name in modules:
            continue
        seen.add(name)
        path = _module_path(name, base)
        if path is None:
            continue
        module_tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        info = ModuleInfo(name=name, path=path)

        exported: set[str] = set()
        constants: dict[str, ast.expr] = {}
        for stmt in module_tree.body:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                exported.add(stmt.name)
            elif isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
                target = stmt.targets[0]
                if isinstance(target, ast.Name):
                    value = _literal(stmt.value)
                    if value is not None:
                        constants[target.id] = value
                        exported.add(target.id)
        info.constants = constants

        prefix = info.c_prefix + "_"
        renamer = _Prefixer(prefix, set(exported))
        module_tree = renamer.visit(module_tree)
        ast.fix_missing_locations(module_tree)

        for attr_name, value in constants.items():
            info.exports[attr_name] = ("constant", prefix + attr_name)
        for stmt in module_tree.body:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                info.exports[stmt.name[len(prefix):]] = ("function", stmt.name)
                merged.append(stmt)

        pending.extend(_import_names(module_tree, base))
        modules[name] = info

    # Expose every dotted module as an attribute of each parent package. This
    # also creates lightweight module objects for namespace-style parents that
    # have no __init__.py file.
    for name in list(modules):
        parts = name.split(".")
        for index in range(1, len(parts)):
            parent_name = ".".join(parts[:index])
            child_name = parts[index]
            child_full = ".".join(parts[: index + 1])
            parent = modules.get(parent_name)
            if parent is None:
                parent = ModuleInfo(
                    name=parent_name,
                    path=base.joinpath(*parts[:index]),
                )
                modules[parent_name] = parent
            parent.submodules[child_name] = child_full
            parent.exports[child_name] = ("module", child_full)

    return modules, merged
