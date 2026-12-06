"""Tests that the scripts in ``examples/`` run on the core install, offline."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest

REPO = Path(__file__).resolve().parents[1]


def _example(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, REPO / "examples" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_basic_fire_writes_its_figures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Run from outside the repository: the example must find its scenario file from anywhere.
    monkeypatch.chdir(tmp_path)
    _example("basic_fire").main(["--n-runs", "2"])

    out = tmp_path / "runs" / "basic_fire"
    assert (out / "fire.gif").read_bytes().startswith(b"GIF8")
    for name in ("arrival.png", "burn_probability.png"):
        assert (out / name).read_bytes().startswith(b"\x89PNG")
    assert "2 runs: mean" in capsys.readouterr().out


def test_basic_fire_needs_two_runs_for_an_interval(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as stop:
        _example("basic_fire").main(["--n-runs", "1"])
    assert stop.value.code == 2
    assert "at least 2" in capsys.readouterr().err
