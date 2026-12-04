"""Compile-time diagnostics for the KASI subset.

Uses the same AST and inference results as code generation so warnings point
at real, provable problems instead of generic style advice.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass


@dataclass
class Diagnostic:
    line: int
    col: int
    code: str
    message: str
    severity: str = "warning"

    def __str__(self) -> str:
        return f"{self.severity}: line {self.line}: [{self.code}] {self.message}"


def _literal(node: ast.AST) -> object:
    """Return a Python literal for simple constant expressions, else NotImplemented."""
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        value = _literal(node.operand)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return -value if isinstance(node.op, ast.USub) else +value
    return NotImplemented


def check(tree: ast.Module, warnings: list[str] | None = None) -> list[Diagnostic]:
    """Run all static checks and return diagnostics sorted by source position."""
    found: list[Diagnostic] = []
    found.extend(_numeric_checks(tree))
    found.extend(_reachability_checks(tree))
    found.extend(_degradation_checks(warnings or []))
    found.sort(key=lambda d: (d.line, d.col, d.code))
    return found


def _numeric_checks(tree: ast.Module) -> list[Diagnostic]:
    found: list[Diagnostic] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)):
            right = _literal(node.right)
            if right == 0:
                name = {ast.Div: "/", ast.FloorDiv: "//", ast.Mod: "%"}[type(node.op)]
                found.append(
                    Diagnostic(
                        node.lineno,
                        node.col_offset,
                        "KASI001",
                        f"constant {name} by zero is always a runtime error",
                    )
                )
        if isinstance(node, ast.Constant) and type(node.value) is int:
            if not (-(2**63) <= node.value < 2**63):
                found.append(
                    Diagnostic(
                        node.lineno,
                        node.col_offset,
                        "KASI002",
                        f"integer literal {node.value} exceeds int64 range and will wrap",
                    )
                )
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.List):
            items = node.value.elts
            index = _literal(node.slice)
            if isinstance(index, int) and not isinstance(index, bool):
                if index < -len(items) or index >= len(items):
                    found.append(
                        Diagnostic(
                            node.lineno,
                            node.col_offset,
                            "KASI003",
                            f"list literal has {len(items)} items but index {index} is used",
                        )
                    )
    return found


def _reachability_checks(tree: ast.Module) -> list[Diagnostic]:
    found: list[Diagnostic] = []
    for node in ast.walk(tree):
        blocks = [
            getattr(node, "body", None),
            getattr(node, "orelse", None),
            getattr(node, "finalbody", None),
        ]
        for block in blocks:
            if not isinstance(block, list):
                continue
            terminated = False
            for stmt in block:
                if terminated:
                    found.append(
                        Diagnostic(
                            getattr(stmt, "lineno", 0),
                            getattr(stmt, "col_offset", 0),
                            "KASI004",
                            "statement is unreachable after a terminating statement",
                        )
                    )
                    continue
                if isinstance(stmt, (ast.Return, ast.Raise, ast.Break, ast.Continue)):
                    terminated = True
    return found


def _degradation_checks(warnings: list[str]) -> list[Diagnostic]:
    found: list[Diagnostic] = []
    for text in warnings:
        if not text.startswith("line "):
            continue
        head, _, message = text.partition(": ")
        try:
            line = int(head.split()[1])
        except (IndexError, ValueError):
            continue
        found.append(Diagnostic(line, 0, "KASI005", message.strip()))
    return found
