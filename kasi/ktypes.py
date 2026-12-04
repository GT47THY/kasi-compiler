"""Small type lattice used by KASI's inference pass."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class Ty:
    kind: str
    elem: Optional["Ty"] = None

    def __str__(self) -> str:
        if self.kind == "list" and self.elem is not None:
            return f"list[{self.elem}]"
        return self.kind


INT = Ty("int")
FLOAT = Ty("float")
BOOL = Ty("bool")
STR = Ty("str")
NONE = Ty("none")
DYN = Ty("dynamic")
RANGE = Ty("range")
DICT = Ty("dict")
OBJ = Ty("object")
MODULE = Ty("module")
GEN = Ty("generator")

NUMERIC = (INT, FLOAT, BOOL)
SCALAR = (INT, FLOAT, BOOL, STR)


def LIST(elem: Ty = DYN) -> Ty:
    return Ty("list", elem)


def MAP(elem: Ty = DYN) -> Ty:
    """A dictionary whose values have type ``elem`` (keys stay dynamic)."""
    return Ty("dict", elem)


def is_num(t: Ty) -> bool:
    return t in NUMERIC


def is_scalar(t: Ty) -> bool:
    return t in SCALAR


def is_dyn(t: Ty) -> bool:
    return t.kind == "dynamic"


def is_list(t: Ty) -> bool:
    return t.kind == "list"


def is_dict(t: Ty) -> bool:
    return t.kind == "dict"


def unify(a: Ty, b: Ty) -> Ty:
    """Join two types at their nearest common supertype."""
    if a == b:
        return a
    if a.kind == "dynamic" or b.kind == "dynamic":
        return DYN
    if is_num(a) and is_num(b):
        return FLOAT if FLOAT in (a, b) else INT
    if is_list(a) and is_list(b):
        return LIST(unify(a.elem or DYN, b.elem or DYN))
    if is_dict(a) and is_dict(b):
        return MAP(unify(a.elem or DYN, b.elem or DYN))
    return DYN


def merge_param(old: Ty, new: Ty) -> Ty:
    """Call-site feedback for an unannotated parameter."""
    if old.kind == "dynamic":
        return new
    if new.kind == "dynamic":
        return old
    return unify(old, new)
