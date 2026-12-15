"""Tests that the scripts in ``examples/`` run on the core install, offline."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

from wildfire_sim.config import CachedGridConfig, load_scenario
from wildfire_sim.grid import Grid
from wildfire_sim.spread.moisture import dead_fuel_moisture
from wildfire_sim.types import LandUse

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


# ----------------------------------------------------------------------------- mixed_landscape

MIXED_SCENARIO = REPO / "configs" / "scenarios" / "mixed_landscape.yaml"


def test_mixed_landscape_has_every_cell_type() -> None:
    module = _example("mixed_landscape")
    grid = module.build_landscape()
    assert set(np.unique(grid.land_use)) == {int(lu) for lu in LandUse}
    assert set(np.unique(module.cell_types(grid))) == set(range(len(module.CELL_TYPES)))
    assert set(np.unique(grid.break_width_m)) == {0.0, module.STREAM_M, module.TRACK_M, module.COUNTY_ROAD_M}
    assert np.all(grid.asset_value[grid.land_use == int(LandUse.URBAN)] > 0)
    row, col = load_scenario(MIXED_SCENARIO).ignition.cells[0]
    assert grid.burnable_mask()[row, col]


def test_mixed_landscape_moisture_follows_its_temperature_and_humidity() -> None:
    """The dead fuel moistures in the YAML are the model's values for each point's air (sky codes as commented)."""
    points = load_scenario(MIXED_SCENARIO).weather.series
    sky = [0, 0, 0, 0, 1, None, None, None, 0, 0, 0]
    for point, code in zip(points, sky, strict=True):
        one_hour, ten_hour = dead_fuel_moisture(point.temperature_c, point.relative_humidity, code)
        assert point.moisture_1h == pytest.approx(float(one_hour), abs=6e-4)
        assert point.moisture_10h == pytest.approx(float(ten_hour), abs=6e-4)


def test_mixed_landscape_burns_fuels_and_spares_barriers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    module = _example("mixed_landscape")
    module.main([])

    out = tmp_path / "runs" / "mixed_landscape"
    for name in ("landscape.png", "weather.png", "progression.png", "final.png", "arrival.png"):
        assert (out / name).read_bytes().startswith(b"\x89PNG")
    assert (out / "fire.gif").read_bytes().startswith(b"GIF8")

    grid = Grid.load(out / "grid.npz")
    arrival = np.load(out / "arrival_time.npy")
    types = module.cell_types(grid)
    for i, (name, _) in enumerate(module.CELL_TYPES):
        burned = bool(np.isfinite(arrival[types == i]).any())
        assert burned == (name not in ("Water", "Highway", "Rock")), name
    # The highway crosses the whole grid: nothing south of it burns.
    last_highway_row = np.array([np.flatnonzero(column).max() for column in (types == 6).T])
    south = np.arange(grid.shape[0])[:, None] > last_highway_row[None, :]
    assert not np.isfinite(arrival[south]).any()
    # Grass is above its moisture of extinction from hour 14 to hour 22, so it does not spread then.
    grass = arrival[types == 0]
    assert not ((grass > 14.1 * 3600) & (grass < 22 * 3600)).any()
    assert (grass > 22 * 3600).any()


def test_mixed_landscape_grid_only_lets_the_cli_load_the_scenario(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    module = _example("mixed_landscape")
    module.main(["--grid-only"])
    source = load_scenario(MIXED_SCENARIO).grid
    assert isinstance(source, CachedGridConfig)
    assert Grid.load(source.path) == module.build_landscape()
    assert not (tmp_path / "runs").exists()
