"""Tests of scripts/screen_summary.py: the edge rule, the selection and the joint selection."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import pytest

REPO = Path(__file__).resolve().parents[1]


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("screen_summary", REPO / "scripts" / "screen_summary.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses look their module up there
    spec.loader.exec_module(module)
    return module


def _record(
    path: Path, region: str, window: float, lb: float, scans: dict[float, list[tuple[float, float, float | None]]]
) -> None:
    """A minimal sweep_eval record: per multiplier, runs of (J, arrival error, edge hour)."""
    scan = [
        {
            "ros_multiplier": m,
            "runs": [
                {"jaccard": j, "arrival_error": a, "area_ratio": 1.0, "reached_edge_h_after_ignition": e}
                for j, a, e in runs
            ],
        }
        for m, runs in scans.items()
    ]
    rec = {"region": region, "window_hours": window, "wind": "ignition", "params": {"lb_scale": lb}, "scan": scan}
    path.write_text(json.dumps(rec), encoding="utf-8")


def test_edge_rule_rejects_only_within_the_window() -> None:
    mod = _load()
    assert mod.rejected({"reached_edge_h_after_ignition": 20.0}, 27.5)
    assert not mod.rejected({"reached_edge_h_after_ignition": 30.0}, 27.5)
    assert not mod.rejected({"reached_edge_h_after_ignition": None}, 27.5)


def test_selection_skips_rejected_and_incomplete_points_and_joint_is_shared(tmp_path: Path) -> None:
    mod = _load()
    # fire A: m 0.5 best but one seed reaches the edge; m 0.3 has one seed only; m 0.4 is the choice
    _record(
        tmp_path / "a.json",
        "a",
        27.5,
        1.0,
        {0.4: [(0.6, 0.2, None), (0.5, 0.2, None)], 0.5: [(0.9, 0.0, None), (0.9, 0.0, 10.0)]},
    )
    _record(tmp_path / "a1.json", "a", 27.5, 1.0, {0.3: [(0.99, 0.0, None)]})
    # fire B: m 0.5 is its own best, m 0.4 worse
    _record(tmp_path / "b.json", "b", 48.0, 1.0, {0.4: [(0.3, 0.2, None)] * 2, 0.5: [(0.5, 0.2, None)] * 2})
    points = mod.load_points(tmp_path)
    sa = mod.select_single(points, ("a", 27.5), "ignition", [1.0], 0.5, 2)
    assert sa is not None and sa.m == pytest.approx(0.4)
    assert sa.mean("jaccard") == pytest.approx(0.55) and sa.se("jaccard") == pytest.approx(0.05)
    sb = mod.select_single(points, ("b", 48.0), "ignition", [1.0], 0.5, 2)
    assert sb is not None and sb.m == pytest.approx(0.5)
    joint = mod.select_joint(points, [("a", 27.5), ("b", 48.0)], "ignition", [1.0], 0.5, 2)
    assert joint is not None and {p.m for p in joint} == {0.4}
    # the objective is recomputed from the terms for any weight
    assert sa.objective(1.0) == pytest.approx(0.45) and sa.objective(0.0) == pytest.approx(0.2)


def test_runs_are_pooled_over_records_by_seed(tmp_path: Path) -> None:
    mod = _load()
    run = {"arrival_error": 0.1, "area_ratio": 1.0, "reached_edge_h_after_ignition": None}
    for name, seeds in (("s1.json", [1]), ("s4.json", [1, 2]), ("rest.json", [3, 4])):
        scan = [{"ros_multiplier": 0.5, "runs": [{**run, "seed": s, "jaccard": 0.1 * s} for s in seeds]}]
        rec = {"region": "a", "window_hours": 27.5, "wind": "field", "params": {"lb_scale": 1.0}, "scan": scan}
        (tmp_path / name).write_text(json.dumps(rec), encoding="utf-8")
    (p,) = mod.load_points(tmp_path).values()
    assert p.n == 4 and p.mean("jaccard") == pytest.approx(0.25)
