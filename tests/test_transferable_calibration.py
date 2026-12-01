"""Tests for the transferable calibration (WP 3.5): the ignition-point wind of real fires, the
final-perimeter target of a fire without daily perimeters, held (fixed) parameters, per-region
settings and the joint study over several fires with its record.

Offline and deterministic: real fires are built in ``tmp_path`` with mocked observations, and
the studies run on small synthetic fires (optuna, the ``opt`` extra, is needed by the studies
and skipped otherwise).
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import importlib.util
import math
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import pytest
import yaml

from wildfire_sim import calibration
from wildfire_sim.calibration import (
    FINAL_PERIMETER_LABEL,
    CalibratedParams,
    Evaluation,
    FixedParameter,
    JointEvaluation,
    JointStudyResult,
    ParameterBound,
    RealFire,
    StudyFire,
    evaluate,
    evaluate_joint,
    joint_calibrated_params,
    joint_objective_surface,
    load_calibrated,
    load_calibration_settings,
    observed_target,
    run_joint_study,
    run_study,
    synthetic_target,
    with_params,
    write_calibrated,
)
from wildfire_sim.config import ScenarioConfig, WeatherConfig, configs_dir, load_yaml
from wildfire_sim.data import build_grid
from wildfire_sim.data.validation import Detection
from wildfire_sim.evaluation import ParameterRecord, check_not_tuned_on
from wildfire_sim.grid import Grid
from wildfire_sim.wind_field import WindFieldSeries, save_wind_field

REPO = Path(__file__).resolve().parents[1]
ENGINE = "numba" if importlib.util.find_spec("numba") else "numpy"
TRUTH = {"ros_multiplier": 1.5, "lb_scale": 1.25}


def flat_fire(head_bearing: float, *, size: int = 61, offset: int = 10, window_s: float = 2700.0) -> ScenarioConfig:
    """Flat uniform GR2, a steady 6 m/s wind driving the head toward ``head_bearing`` (as in test_calibration)."""
    c = size // 2
    row = round(c + offset * math.cos(math.radians(head_bearing)))
    col = round(c - offset * math.sin(math.radians(head_bearing)))
    return ScenarioConfig.model_validate(
        {
            "name": f"flat GR2, head {head_bearing:g} deg",
            "grid": {"kind": "synthetic", "generator": "flat_uniform", "shape": [size, size], "fuel_model": 102},
            "weather": {"series": [{"time_s": 0.0, "wind_speed": 6.0, "wind_direction": (head_bearing + 180.0) % 360}]},
            "spread": {"rule": "rothermel"},
            "ignition": {"cells": [[row, col]]},
            "dt_s": 60.0,
            "duration_s": window_s,
            "engine": ENGINE,
        }
    )


def synthetic_fire(name: str, head_bearing: float, truth: dict[str, float] = TRUTH, **kw: Any) -> StudyFire:
    config = flat_fire(head_bearing, **kw)
    target, _ = synthetic_target(config, truth, seed=999, overpass_interval_s=900.0, footprint_m=375.0)
    return StudyFire(name, config, target)


# ----------------------------------------------------------------------------- real fires: the wind input


def components(speed: float, direction_from: float) -> tuple[float, float]:
    b = math.radians(direction_from)
    return -speed * math.sin(b), -speed * math.cos(b)


def _build_region(root: Path, *, field: bool) -> tuple[Path, WindFieldSeries | None]:
    """A 12 x 14 region ``lake_2024`` with a 4-hour weather.yaml and, if ``field``, a wind field whose
    direction turns across the grid (from 340 deg in the west to 30 deg in the east, through north)."""
    grid = Grid.empty((12, 14), 30.0)
    grid.fuel_model[:] = 102
    grid.metadata["weather_start_utc"] = "2024-07-05T07:00:00+00:00"
    d = root / "lake_2024"
    d.mkdir(parents=True)
    grid.save(d / "grid.npz")
    points = [
        {
            "time_s": 3600.0 * k,
            "wind_speed": 5.0 + k,
            "wind_direction": 80.0 + 2 * k,
            "moisture_1h": 0.04 + 0.001 * k,
            "moisture_live_herb": 0.3 + 0.01 * k,
            "temperature_c": 25.0 + k,
        }
        for k in range(4)
    ]
    (d / "weather.yaml").write_text(yaml.safe_dump({"series": points}), encoding="utf-8")
    if not field:
        return d, None
    hours = 4
    u = np.empty((hours, 2, 3), np.float32)
    v = np.empty_like(u)
    for k in range(hours):
        for i in range(2):
            for j, b in enumerate((340.0, 5.0, 30.0)):
                u[k, i, j], v[k, i, j] = components(3.0 + j + k + i, (b + 4 * k) % 360.0)
    ci, cj = np.meshgrid(np.linspace(0.1, 0.9, 12), np.linspace(0.0, 2.0, 14), indexing="ij")
    series = WindFieldSeries(np.arange(hours) * 3600.0, u, v, ci.astype(np.float32), cj.astype(np.float32))
    save_wind_field(d / "wind_field.npz", series.times_s, series.u, series.v, series.cell_i, series.cell_j)
    return d, series


class _Obs:
    """Observations of the mocked region: ignited at 1 h in cell (3, 11), no perimeters."""

    ignition = SimpleNamespace(time_utc=dt.datetime(2024, 7, 5, 8, tzinfo=dt.UTC))
    daily = ()

    def seconds(self, g: Grid, t: dt.datetime) -> float:
        return 3600.0

    def ignition_cell(self, g: Grid) -> tuple[int, int]:
        return (3, 11)


@pytest.fixture
def region(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, WindFieldSeries]:
    monkeypatch.setattr(calibration, "fetch_observations", lambda *a, **k: _Obs())
    d, series = _build_region(tmp_path, field=True)
    assert series is not None
    return d, series


def _real(root: Path, **kw: Any) -> RealFire:
    return calibration.real_fire("lake_2024", 2.0, cache_root=root, viirs=False, engine="numpy", **kw)


def test_centroid_wind_is_weather_yaml_unchanged(region: tuple[Path, WindFieldSeries]) -> None:
    """``"centroid"`` is the behaviour of ``wind_field=False`` before WP 3.5: weather.yaml as it is."""
    d, _ = region
    root = d.parent
    point = _real(root, wind="centroid")
    assert point.wind == "centroid" and point.config.weather == load_yaml(d / "weather.yaml", WeatherConfig)
    assert _real(root, wind_field=False).config == point.config  # the deprecated alias
    field = _real(root)
    assert field.wind == "field" and field.config.weather.wind_field == str(d / "wind_field.npz")
    assert _real(root, wind_field=True).config == field.config
    assert field.config.weather.series == point.config.weather.series
    with pytest.raises(ValueError, match="contradicts"):
        _real(root, wind="ignition", wind_field=True)
    with pytest.raises(ValueError, match="one of"):
        _real(root, wind="nowhere")


def test_ignition_wind_is_the_field_at_the_ignition_cell(region: tuple[Path, WindFieldSeries]) -> None:
    d, series = region
    fire = _real(d.parent, wind="ignition")
    weather = fire.config.weather
    assert fire.wind == "ignition" and weather.wind_field is None
    assert list(fire.config.ignition.cells[0]) == [3, 11]
    original = load_yaml(d / "weather.yaml", WeatherConfig)
    assert [p.time_s for p in weather.series] == [p.time_s for p in original.series]
    directions = []
    for got, base, t in zip(weather.series, original.series, series.times_s, strict=True):
        f = series.at(float(t))
        assert got.wind_speed == pytest.approx(f.speed[3, 11], abs=1e-12)
        assert abs((got.wind_direction - f.direction_from[3, 11] + 180.0) % 360.0 - 180.0) < 1e-9
        assert got.model_dump(exclude={"wind_speed", "wind_direction"}) == base.model_dump(
            exclude={"wind_speed", "wind_direction"}
        )
        directions.append(got.wind_direction)
    assert directions != [p.wind_direction for p in original.series]
    # the field's gradient: the ignition cell (east part) differs from the grid's west edge
    west = series.at_cell(3, 0)[1]
    assert np.all(np.abs((np.asarray(directions) - west + 180.0) % 360.0 - 180.0) > 5.0)


def test_ignition_wind_needs_the_field(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(calibration, "fetch_observations", lambda *a, **k: _Obs())
    _build_region(tmp_path, field=False)
    with pytest.raises(FileNotFoundError, match=r"download_data\.py lake_2024 --wind-field"):
        _real(tmp_path, wind="ignition")
    assert _real(tmp_path).wind == "centroid"  # "field" without a field: the single point, as before


# ----------------------------------------------------------------------------- the final-perimeter target


def test_final_perimeter_target_is_an_explicit_opt_in() -> None:
    """A fire without daily perimeters is refused unless opted in; then its mask is the final perimeter
    (``observed_burn_mask`` with no time, as WP 3.3 scores fire B), with the detections of the window."""
    config = flat_fire(0.0, size=21, offset=0, window_s=7200.0).model_copy(
        update={"start_time_utc": dt.datetime(2020, 10, 26, 7, tzinfo=dt.UTC)}
    )
    config = ScenarioConfig.model_validate({**config.model_dump(), "ignition": {"cells": [(10, 10)], "time_s": 3600.0}})
    grid = Grid.empty((21, 21), 30.0)
    final = np.zeros((21, 21), bool)
    final[5:15, 5:15] = True
    dets = [Detection(3600.0, 5400.0, 10, 10), Detection(3600.0, 9000.0, 10, 11)]
    calls: list[Any] = []

    def mask(g: Grid, until: dt.datetime | None = None) -> np.ndarray:
        calls.append(until)
        return final

    obs = SimpleNamespace(daily=[], observed_burn_mask=mask, detections=lambda g: dets)
    fire = RealFire("silverado_2020", config, grid, obs)  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError, match="no daily perimeters"):
        observed_target(fire, 375.0)
    target = observed_target(fire, 375.0, final_perimeter_ok=True)
    assert calls == [None] and target.observed.sum() == 100 and target.detections == (dets[0],)
    assert target.description == f"region silverado_2020, 1 h, {FINAL_PERIMETER_LABEL}"
    assert "includes suppression" in target.description
    # a fire with daily perimeters uses them whatever the opt-in
    daily = SimpleNamespace(daily=["v1"], observed_burn_mask=lambda g, until=None: final[::-1], detections=lambda g: [])
    with_daily = observed_target(RealFire("x", config, grid, daily), 375.0, final_perimeter_ok=True)  # ty: ignore[invalid-argument-type]
    assert with_daily.description == "region x, 1 h"


# ----------------------------------------------------------------------------- settings


def test_committed_settings_are_the_screening_choice() -> None:
    """configs/calibration.yaml holds what the WP 3.5 screening adopted (docs/screening_wp35.md)."""
    s = load_calibration_settings()
    assert s.wind.value == "centroid" and "screening_wp35" in s.wind.source
    held = s.fixed_params("rothermel")["lb_scale"]
    assert held.value == 1.0 and "Anderson" in held.source and "screening_wp35" in held.source
    assert set(s.space("rothermel")) == {"ros_multiplier"}
    assert s.weights == (0.75, 0.25) and "screening_wp35" in s.weight_overlap.source
    assert s.window_for("lake_2024") == s.window_hours.value == 48.5
    assert s.window_for("silverado_2020") == 48.0  # the validation window of fire B
    assert s.final_perimeter_ok("silverado_2020") and not s.final_perimeter_ok("lake_2024")
    assert s.regions["silverado_2020"].final_perimeter_target is not None
    assert s.regions["silverado_2020"].final_perimeter_target.source


def _settings_with(tmp_path: Path, extra: str) -> Path:
    """The committed settings without their held parameters and regions, plus ``extra`` (YAML)."""
    raw = yaml.safe_load((configs_dir() / "calibration.yaml").read_text(encoding="utf-8"))
    raw.pop("fixed", None)
    raw.pop("regions", None)
    raw.update(yaml.safe_load(extra))
    path = tmp_path / "calibration.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return path


def test_fixed_parameters_leave_the_search_space(tmp_path: Path) -> None:
    extra = (
        "fixed:\n  rothermel:\n    lb_scale: {value: 1.0, units: dimensionless, source: 'Anderson (1983)'}\n"
        "regions:\n  lake_2024:\n    window_hours: {value: 27.5, units: h, source: x}\n"
    )
    s = load_calibration_settings(_settings_with(tmp_path, extra))
    assert set(s.space("rothermel")) == {"ros_multiplier"} and s.fixed_params("rothermel")["lb_scale"].value == 1.0
    assert s.fixed_params("alexandridis") == {}
    assert s.window_for("lake_2024") == 27.5 and s.window_for("silverado_2020") == 48.5
    both = "fixed:\n  rothermel:\n    lb_scale: {value: 1, source: x}\n    ros_multiplier: {value: 1, source: x}\n"
    with pytest.raises(ValueError, match="nothing is left to fit"):
        load_calibration_settings(_settings_with(tmp_path, both))
    with pytest.raises(ValueError, match="no calibration parameters"):
        load_calibration_settings(_settings_with(tmp_path, "fixed:\n  constant:\n    x: {value: 1, source: x}\n"))
    with pytest.raises(ValueError, match="window_hours"):
        load_calibration_settings(
            _settings_with(tmp_path, "regions:\n  lake_2024:\n    window_hours: {value: 0, source: x}\n")
        )
    with pytest.raises(ValueError):
        load_calibration_settings(_settings_with(tmp_path, "wind: {value: hrrr, source: x}\n"))


def _both_free() -> dict[str, ParameterBound]:
    """The bounds of both Rothermel parameters (the committed settings hold lb_scale since WP 3.5)."""
    return dict(load_calibration_settings().parameters["rothermel"])


# ----------------------------------------------------------------------------- joint evaluation


def test_joint_objective_is_the_mean_of_the_fires_objectives() -> None:
    fires = [synthetic_fire("a", 0.0), synthetic_fire("b", 22.5, size=71)]
    params = {"ros_multiplier": 1.3, "lb_scale": 1.1}
    ev = evaluate_joint(fires, params, [1, 2], (0.75, 0.25))
    alone = [evaluate(f.config, params, f.target, [1, 2], (0.75, 0.25)) for f in fires]
    assert ev.fires == tuple(alone) and not ev.rejected and ev.rejected_by is None
    assert ev.objective == float(np.mean([a.objective for a in alone]))
    assert ev.overlap == tuple(float(np.mean(a.overlap)) for a in alone)
    assert set(ev.per_fire()) == {"a", "b"}
    with pytest.raises(ValueError, match="distinct"):
        evaluate_joint([fires[0], fires[0]], params, [1], (0.5, 0.5))
    with pytest.raises(ValueError, match="at least one fire"):
        evaluate_joint([], params, [1], (0.5, 0.5))


def test_a_rejection_on_one_fire_rejects_the_set() -> None:
    """Fire "small" is on a grid too small for a fast fire: the set is rejected there, even though
    fire "big" scores it; the fires after the rejecting one are not run."""
    big, small = synthetic_fire("big", 0.0, size=101, offset=20), synthetic_fire("small", 0.0)
    fast = {"ros_multiplier": 3.0, "lb_scale": 1.0}
    assert not evaluate(big.config, fast, big.target, [1], (0.5, 0.5)).rejected
    ev = evaluate_joint([big, small], fast, [1], (0.5, 0.5))
    assert ev.rejected and ev.objective is None and ev.rejected_by == "small" and ev.reached_edge_s is not None
    assert len(ev.fires) == 2 and ev.overlap == (ev.overlap[0],)
    first = evaluate_joint([small, big], fast, [1], (0.5, 0.5))
    assert first.rejected_by == "small" and len(first.fires) == 1


def test_joint_surface_is_scored_per_fire() -> None:
    fires = [synthetic_fire("a", 0.0), synthetic_fire("b", 45.0)]
    space = _both_free()
    surface = joint_objective_surface(
        fires, TRUTH, {"ros_multiplier": space["ros_multiplier"]}, [-0.1, 0.0], [1], (0.5, 0.5)
    )
    assert [round(p.params["ros_multiplier"], 6) for p in surface] == [1.35, 1.5]  # one free parameter: a line
    assert all(isinstance(p, JointEvaluation) and len(p.fires) == 2 for p in surface)


# ----------------------------------------------------------------------------- joint studies (optuna)


def test_a_joint_study_of_one_fire_is_the_single_fire_study() -> None:
    pytest.importorskip("optuna")
    fire = synthetic_fire("a", 0.0)
    space = _both_free()
    single = run_study(fire.config, fire.target, space, n_trials=5, seeds=[1], weights=(0.5, 0.5), sampler_seed=3)
    joint = run_joint_study([fire], space, n_trials=5, seeds=[1], weights=(0.5, 0.5), sampler_seed=3)
    assert [t.params for t in joint.trials] == [t.params for t in single.trials]
    assert [t.objective for t in joint.trials] == [t.objective for t in single.trials]
    assert joint.best.params == single.best.params


def test_fixed_parameters_are_applied_and_not_searched(tmp_path: Path) -> None:
    pytest.importorskip("optuna")
    settings = load_calibration_settings()
    free = {"ros_multiplier": settings.space("rothermel")["ros_multiplier"]}
    fixed = {"lb_scale": FixedParameter(value=1.25, units="dimensionless", source="test")}
    fires = [synthetic_fire(n, b) for n, b in (("a", 0.0), ("b", 22.5))]
    held = [dataclasses.replace(f, config=with_params(f.config, {"lb_scale": 1.25})) for f in fires]
    study = run_joint_study(held, free, n_trials=4, seeds=[1], weights=(0.5, 0.5), sampler_seed=0)
    assert all(set(t.params) == {"ros_multiplier"} for t in study.trials)
    record = joint_calibrated_params(
        held, study, [], free, (0.5, 0.5), status="synthetic", command="x", fixed=fixed, wind=None
    )
    assert record.fixed == {"lb_scale": 1.25} and set(record.params) == {"ros_multiplier"}
    assert record.provenance is not None and record.provenance.fixed["lb_scale"].source == "test"
    applied = record.apply(fires[0].config)
    assert applied.spread.params == {"lb_scale": 1.25, "ros_multiplier": record.params["ros_multiplier"]}
    with pytest.raises(ValueError, match="both fitted and fixed"):
        CalibratedParams.model_validate({**record.model_dump(), "fixed": {"ros_multiplier": 1.0}})


@pytest.mark.slow
def test_a_joint_study_of_two_fires_recovers_their_shared_parameters() -> None:
    """Two synthetic fires made with the same parameters (heads along a grid axis and at 22.5 degrees,
    different grids and ignitions): a joint study recovers both parameters within 10 %."""
    pytest.importorskip("optuna")
    fires = [
        synthetic_fire("axis", 0.0, size=81, offset=15, window_s=3600.0),
        synthetic_fire("oblique", 22.5, size=81, offset=15, window_s=3600.0),
    ]
    settings = load_calibration_settings()
    study = run_joint_study(
        fires, _both_free(), n_trials=60, seeds=settings.seeds(2), weights=(0.5, 0.5), sampler_seed=0
    )
    for name, true in TRUTH.items():
        assert abs(study.best.params[name] / true - 1) <= 0.10, (name, study.best.params)
    assert study.best.objective is not None and len(study.best.fires) == 2


# ----------------------------------------------------------------------------- the record


def _joint_record(fires: list[StudyFire]) -> CalibratedParams:
    space = _both_free()
    best = evaluate_joint(fires, TRUTH, [1], (0.5, 0.5))
    rejected = JointEvaluation(
        {"ros_multiplier": 3.0, "lb_scale": 1.0}, best.names, (Evaluation({}, None, (), (), 9.0),)
    )
    study = JointStudyResult(best, (rejected, best), (1,), 0)
    return joint_calibrated_params(
        fires, study, [best, rejected], space, (0.5, 0.5), status="calibrated", command="x", wind="ignition"
    )


def test_joint_record_round_trips_and_names_its_fires(tmp_path: Path) -> None:
    fires = [
        dataclasses.replace(synthetic_fire("lake_2024", 0.0), final_perimeter=False),
        dataclasses.replace(synthetic_fire("silverado_2020", 45.0), final_perimeter=True),
    ]
    record = _joint_record(fires)
    write_calibrated(record, tmp_path / "joint.yaml")
    back = load_calibrated(tmp_path / "joint.yaml")
    assert back == record and back.fitted_on == ["lake_2024", "silverado_2020"]
    p = back.provenance
    assert p is not None and p.wind == "ignition" and p.window_hours is None and p.target.startswith("joint: ")
    assert [f.name for f in p.fires] == ["lake_2024", "silverado_2020"] and p.fires[1].final_perimeter
    assert p.fires[0].n_rejected == 1 and p.fires[1].n_rejected == 0  # the rejected trial stopped on the first fire
    assert p.objective == pytest.approx(np.mean([f.objective for f in p.fires]))
    assert p.surface[0].fires is not None and set(p.surface[0].fires) == {"lake_2024", "silverado_2020"}
    rejected = p.surface[1].fires
    assert p.surface[1].objective is None and rejected is not None and rejected["silverado_2020"].objective is None
    with pytest.raises(ValueError, match="silverado_2020 itself"):
        check_not_tuned_on(back, "silverado_2020")
    single = _joint_record(fires[:1])
    assert single.provenance is not None and single.provenance.target == fires[0].target.description
    assert single.provenance.window_hours == 0.75 and single.fitted_on == ["lake_2024"]
    check_not_tuned_on(single, "silverado_2020")
    info = ParameterRecord.read(back, tmp_path / "joint.yaml")
    assert info.fitted_on == ("lake_2024", "silverado_2020") and info.wind == "ignition"


def test_the_committed_record_still_loads_and_applies() -> None:
    record = load_calibrated()
    assert record.fixed == {} and record.fitted_on == ["lake_2024"] and record.all_params == record.params
    assert record.provenance is not None and record.provenance.wind is None and record.provenance.fires == []
    config = record.apply(flat_fire(0.0))
    assert config.spread.params == record.params


# ----------------------------------------------------------------------------- scripts


def _load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_calibrate_script_checks_its_region_arguments(capsys: pytest.CaptureFixture[str]) -> None:
    module = _load("calibrate")
    for argv, message in (
        (["nowhere"], "unknown region"),
        (["lake_2024", "lake_2024"], "given twice"),
        (["lake_2024", "--leave-one-out"], "at least two regions"),
        (["lake_2024", "silverado_2020", "--leave-one-out", "--out", "x.yaml"], "no --out"),
        (["lake_2024", "--no-wind-field", "--wind", "ignition"], "contradicts"),
    ):
        with pytest.raises(SystemExit) as stop:
            module.main(argv)
        assert stop.value.code == 2 and message in capsys.readouterr().err
    assert module.default_out(["lake_2024"], {"lake_2024"}) == Path("configs/calibrated.yaml")
    assert module.default_out(["silverado_2020"], {"lake_2024"}) == Path("configs/calibrated_silverado_2020.yaml")
    joint = module.default_out(["lake_2024", "silverado_2020"], {"lake_2024"})
    assert joint == Path("configs/calibrated_lake_2024_silverado_2020.yaml")


def test_calibrate_script_joint_and_leave_one_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The region mode with two (mocked) regions: one joint record fitted on both, with the shared wind
    and per-region windows; ``--leave-one-out`` writes one record per left-out region, not overwriting."""
    pytest.importorskip("optuna")
    module = _load("calibrate")
    asked: list[tuple[str, float, str]] = []
    bearing = {"lake_2024": 0.0, "silverado_2020": 45.0}

    def fake_real_fire(name: str, hours: float, **kw: Any) -> RealFire:
        asked.append((name, hours, kw["wind"]))
        config = flat_fire(bearing[name])
        obs = SimpleNamespace(daily=["v1"])
        return RealFire(name, config, build_grid(config.grid), obs, "centroid")  # ty: ignore[invalid-argument-type]

    def fake_target(fire: RealFire, footprint_m: float, *, final_perimeter_ok: bool = False) -> Any:
        return synthetic_target(fire.config, TRUTH, seed=999, overpass_interval_s=900.0, footprint_m=footprint_m)[0]

    monkeypatch.setattr(module, "real_fire", fake_real_fire)
    monkeypatch.setattr(module, "observed_target", fake_target)
    monkeypatch.chdir(tmp_path)
    argv = ["lake_2024", "silverado_2020", "--trials", "2", "--seeds", "1", "--no-surface", "--wind", "centroid"]
    assert module.main([*argv, "--out", "joint.yaml"]) == 0
    assert asked == [("lake_2024", 48.5, "centroid"), ("silverado_2020", 48.0, "centroid")]
    record = load_calibrated(tmp_path / "joint.yaml")
    assert record.fitted_on == ["lake_2024", "silverado_2020"] and record.provenance is not None
    assert record.provenance.wind == "centroid" and len(record.provenance.fires) == 2
    assert "WP 3.5 joint" in record.source
    assert module.main([*argv, "--leave-one-out"]) == 0
    a = load_calibrated(tmp_path / "configs" / "calibrated_silverado_2020.yaml")
    b = load_calibrated(tmp_path / "configs" / "calibrated.yaml")
    assert a.fitted_on == ["silverado_2020"] and b.fitted_on == ["lake_2024"]
    assert "leave one out" in capsys.readouterr().out


def test_validate_script_refuses_an_in_sample_test_fire_unless_asked(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fires = [synthetic_fire("lake_2024", 0.0), synthetic_fire("silverado_2020", 45.0)]
    write_calibrated(_joint_record(fires), tmp_path / "joint.yaml")
    module = _load("validate")
    argv = ["silverado_2020", "--calibrated", str(tmp_path / "joint.yaml"), "--cache-root", str(tmp_path)]
    argv += ["--out", str(tmp_path / "out")]
    assert module.main(argv) == 1
    assert "calibrated on silverado_2020 itself" in capsys.readouterr().err
    assert module.main([*argv, "--in-sample"]) == 1  # accepted, then the region is not built here
    assert "not built" in capsys.readouterr().out
    with pytest.raises(SystemExit) as stop:
        module.main([*argv, "--no-wind-field", "--wind", "field"])
    assert stop.value.code == 2


@pytest.mark.parametrize(
    ("filename", "fitted_on"),
    [
        ("calibrated_joint.yaml", ["lake_2024", "silverado_2020"]),
        ("calibrated_lake_2024.yaml", ["lake_2024"]),
        ("calibrated_silverado_2020.yaml", ["silverado_2020"]),
    ],
)
def test_committed_wp35_records_follow_the_adopted_settings(filename: str, fitted_on: list[str]) -> None:
    """The WP 3.5 records (docs/calibration.md, *WP 3.5*) were fitted with the committed settings:
    the multiplier free inside its bounds, lb_scale held at Anderson's 1.0, the centroid wind, the
    weights 0.75 / 0.25 and each fire's window; the WP 3.1 record is left as it was."""
    settings = load_calibration_settings()
    record = load_calibrated(configs_dir() / filename)
    prov = record.provenance
    assert record.status == "calibrated" and record.fitted_on == fitted_on and prov is not None
    assert record.fixed == {"lb_scale": 1.0} and set(record.params) == {"ros_multiplier"}
    bound = settings.parameters["rothermel"]["ros_multiplier"]
    assert bound.low < record.params["ros_multiplier"] < bound.high
    assert prov.wind == settings.wind.value == "centroid"
    assert (prov.weights["overlap"], prov.weights["arrival"]) == settings.weights
    assert [f.window_hours for f in prov.fires] == [settings.window_for(n) for n in fitted_on]
    assert prov.n_trials == 30 and prov.seeds == list(settings.seeds()) and len(prov.surface) == 5
    best = min(p.objective for p in prov.surface if p.objective is not None)
    assert best == prov.objective  # the optimum is the best point of its surface
    assert load_calibrated().params["lb_scale"] == pytest.approx(0.641, abs=1e-3)  # the WP 3.1 record
