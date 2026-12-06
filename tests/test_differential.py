"""Run the differential CPython comparison as part of the pytest suite."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

_TOOL = Path(__file__).resolve().parents[1] / "tools" / "differential.py"
_spec = importlib.util.spec_from_file_location("kasi_differential_tool", _TOOL)
assert _spec is not None and _spec.loader is not None
harness = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = harness
_spec.loader.exec_module(harness)

NativeUnavailable = harness.NativeUnavailable


def _has_compiler() -> bool:
    try:
        from kasi.driver import find_compiler

        find_compiler()
        return True
    except RuntimeError:
        return False


@pytest.mark.parametrize("name", sorted(harness.CASES))
def test_matches_cpython(name: str, tmp_path: Path) -> None:
    if not _has_compiler():
        pytest.skip("no C compiler installed")
    try:
        ok, detail = harness.check_case(name, harness.CASES[name], tmp_path)
    except NativeUnavailable as exc:
        pytest.skip(f"native execution unavailable: {exc}")
    assert ok, detail
