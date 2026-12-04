"""Type profiles for profile-guided AOT compilation.

An instrumented run reports observed argument tags on stderr as
``KASI_TYPE:<function>:<index>:<kind>``. This module turns those events into a
JSON profile that a later compile can apply to function parameters.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from .ktypes import BOOL, DICT, FLOAT, INT, LIST, STR, Ty

_EVENT = re.compile(r"KASI_TYPE:([^:]+):([^:]+):([A-Za-z]+)")

_KINDS: dict[str, Ty] = {
    "int": INT,
    "float": FLOAT,
    "bool": BOOL,
    "str": STR,
    "list": LIST,
    "dict": DICT,
}


@dataclass
class Profile:
    """Observed parameter kinds, keyed by ``function.argument``."""

    observed: dict[str, list[str]] = field(default_factory=dict)

    def add(self, function: str, index: int, kind: str) -> None:
        key = f"{function}.{index}"
        if kind in _KINDS:
            self.observed.setdefault(key, []).append(kind)

    def as_param_types(self) -> dict[str, list[Ty]]:
        """Collapse observations to a single type per function position."""
        result: dict[str, list[Ty]] = {}
        for key, kinds in self.observed.items():
            function, _, position = key.rpartition(".")
            unique = sorted(set(kinds))
            if len(unique) != 1:
                continue  # ambiguous sites keep inference's decision
            result.setdefault(function, []).append(_KINDS[unique[0]])
        return result

    def apply(self, funcs: dict) -> int:
        """Override inferred parameter types where the profile is unambiguous."""
        changes = 0
        for name, types in self.as_param_types().items():
            fi = funcs.get(name)
            if fi is None or len(types) != len(fi.params):
                continue
            for index, ty in enumerate(types):
                param_name, current = fi.params[index]
                if current != ty:
                    fi.params[index] = (param_name, ty)
                    changes += 1
        return changes

    def save(self, path: Path) -> None:
        path = Path(path).resolve()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"observed": self.observed}, indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: Path | str) -> "Profile":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(observed=data.get("observed", {}))

    @classmethod
    def parse_events(cls, text: str) -> "Profile":
        profile = cls()
        for match in _EVENT.finditer(text):
            function, index, kind = match.groups()
            try:
                profile.add(function, int(index), kind)
            except ValueError:
                continue
        return profile

    @classmethod
    def open_optional(cls, path: Optional[Path | str]) -> Optional["Profile"]:
        return cls.load(path) if path else None
