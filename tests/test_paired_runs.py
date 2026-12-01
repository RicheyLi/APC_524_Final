"""Tests of scripts/paired_runs.py: pairs by seed, the edge rule and the paired interval."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

REPO = Path(__file__).resolve().parents[1]


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("paired_runs", REPO / "scripts" / "paired_runs.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _runs(path: Path, rows: list[tuple[str, float, float]]) -> Path:
    """A minimal _runs.csv: seed, edge time (nan if inside the grid) and one score."""
    lines = ["run,seed,reached_edge_s,jaccard_window"]
    lines += [f"{i},{seed},{edge},{j}" for i, (seed, edge, j) in enumerate(rows)]
    path.write_text("\n".join(lines) + "\n")
    return path


def test_pairs_by_seed_and_leaves_out_runs_at_the_edge(tmp_path: Path) -> None:
    module = _load()
    nan = float("nan")
    a = _runs(tmp_path / "a.csv", [("1", nan, 0.5), ("2", nan, 0.6), ("3", 100.0, 0.9), ("4", nan, 0.4)])
    b = _runs(tmp_path / "b.csv", [("4", nan, 0.1), ("2", nan, 0.4), ("1", nan, 0.3), ("3", nan, 0.0)])
    mean, lo, hi, n = module.paired(a, b, "jaccard_window")
    assert n == 3  # seed 3 reached the edge in a
    assert mean == pytest.approx((0.2 + 0.2 + 0.3) / 3)
    assert 0.2 - 1e-12 <= lo <= mean <= hi <= 0.3 + 1e-12  # every resample mean lies between the extremes
    assert module.main([str(a), str(b)]) == 0


def test_refuses_a_missing_column_or_no_common_seed(tmp_path: Path) -> None:
    module = _load()
    a = _runs(tmp_path / "a.csv", [("1", float("nan"), 0.5)])
    b = _runs(tmp_path / "b.csv", [("2", float("nan"), 0.5)])
    with pytest.raises(ValueError, match="column"):
        module.paired(a, a, "jaccard_final")
    with pytest.raises(ValueError, match="no seed"):
        module.paired(a, b, "jaccard_window")
    assert module.main([str(a), str(b)]) == 1
