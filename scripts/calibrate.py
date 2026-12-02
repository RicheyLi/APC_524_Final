"""Calibrate the spread rule on fires' early growth with an Optuna study (WP 3.1, WP 3.5).

The objective, the edge rule and the parameters are described in :mod:`wildfire_sim.calibration`
and docs/calibration.md; defaults come from ``configs/calibration.yaml``. Needs the ``opt``
extra (optuna), and the ``fast`` extra for the Numba engine.

Two targets:

* one or more built regions and their observations (``scripts/download_data.py <region>
  --observations``): each run starts at the recorded ignition and is scored against the daily
  perimeters posted by the end of the region's window (or, for a region opted in to
  ``final_perimeter_target``, its final perimeter) and the VIIRS detections in it. With several
  regions the spread parameters are shared and fitted jointly: a trial's objective is the mean
  of the fires' objectives and a run reaching the edge on any fire rejects it. Each region keeps
  its own window (``regions.<name>.window_hours``, else ``window_hours``); all use one wind
  input (``--wind``, default the settings' ``wind``). Writes ``configs/calibrated.yaml`` for
  the role-A region alone (fire A, as before) and ``configs/calibrated_<regions>.yaml``
  otherwise, so the joint fit and the single-fire fits do not overwrite each other.
  ``--leave-one-out`` runs one study per region, each fitted on all the other regions (with
  two regions: fire A alone and fire B alone), for the transfer test of ``scripts/validate.py``.
  With the observations cached it needs no network.
* ``--synthetic SCENARIO``: a synthetic "observed" fire, one run of the scenario with the known
  parameters ``--truth`` (seed ``truth_seed``), with detections sampled from its arrival times
  at synthetic overpasses. A test of the method; writes ``runs/calibration_synthetic.yaml``.
  ``--weather`` replaces the scenario's weather (e.g. the committed weather of a committed crop).

Parameters under ``fixed`` in the settings are held at their value, not searched, in both modes.

Usage::

    uv run --extra fast --extra opt --extra geo python scripts/calibrate.py lake_2024
    uv run --extra fast --extra opt --extra geo python scripts/calibrate.py lake_2024 silverado_2020 \\
        --trials 30 --out configs/calibrated_joint.yaml
    uv run --extra fast --extra opt --extra geo python scripts/calibrate.py lake_2024 \\
        --trials 30 --out configs/calibrated_lake_2024.yaml
    # a study kept in --storage under --study-name resumes after a crash when run again
    uv run --extra fast --extra opt --extra geo python scripts/calibrate.py silverado_2020 --trials 30 \\
        --storage sqlite:///runs/cal_silverado.db --study-name silverado_only
    uv run --extra fast --extra opt python scripts/calibrate.py --synthetic scenario.yaml \\
        --truth ros_multiplier=1.2 --truth lb_scale=1.1 --window-hours 1 --trials 3 --seeds 2

Prints the best parameters, the objective terms (per fire for regions), the trials rejected by
the edge rule and the objective surface around the optimum.
"""

from __future__ import annotations

import argparse
import importlib
import shlex
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from wildfire_sim.calibration import (
    WIND_MODES,
    CalibrationSettings,
    Evaluation,
    FixedParameter,
    JointEvaluation,
    StudyFire,
    Target,
    WindMode,
    calibrated_params,
    joint_calibrated_params,
    joint_objective_surface,
    load_calibration_settings,
    objective_surface,
    observed_target,
    real_fire,
    run_joint_study,
    run_study,
    synthetic_target,
    with_params,
    write_calibrated,
)
from wildfire_sim.config import ScenarioConfig, WeatherConfig, load_scenario, load_yaml
from wildfire_sim.data import build_grid
from wildfire_sim.data.cache import load_regions


def _truth(items: list[str]) -> dict[str, float]:
    out = {}
    for item in items:
        name, sep, value = item.partition("=")
        if not sep:
            raise ValueError(f"--truth takes NAME=VALUE, got {item!r}")
        out[name.strip()] = float(value)
    return out


def _format(ev: Evaluation | JointEvaluation) -> str:
    params = ", ".join(f"{k} {v:.4g}" for k, v in ev.params.items())
    if ev.objective is None:
        where = f" of {ev.rejected_by}" if isinstance(ev, JointEvaluation) and len(ev.names) > 1 else ""
        return f"{params}: rejected (a run{where} reached the grid edge at t = {ev.reached_edge_s:.0f} s)"
    text = (
        f"{params}: objective {ev.objective:.4f} (1 - Jaccard {np.mean(ev.overlap):.3f}, "
        f"arrival {np.mean(ev.arrival):.3f})"
    )
    if isinstance(ev, JointEvaluation) and len(ev.names) > 1:
        text += "; " + ", ".join(
            f"{n} {e.objective:.4f} ({np.mean(e.overlap):.3f}, {np.mean(e.arrival):.3f})"
            for n, e in ev.per_fire().items()
            if e.objective is not None
        )
    return text


def default_out(regions: list[str], role_a: set[str]) -> Path:
    """``configs/calibrated.yaml`` for the role-A region alone, else ``configs/calibrated_<regions>.yaml``."""
    if len(regions) == 1 and regions[0] in role_a:
        return Path("configs") / "calibrated.yaml"
    return Path("configs") / f"calibrated_{'_'.join(regions)}.yaml"


def _wind_mode(args: argparse.Namespace, settings: CalibrationSettings, ap: argparse.ArgumentParser) -> WindMode:
    if args.no_wind_field and args.wind not in (None, "centroid"):
        ap.error("--no-wind-field is --wind centroid; it contradicts --wind " + args.wind)
    if args.no_wind_field:
        return "centroid"
    return settings.wind.value if args.wind is None else args.wind


def main(argv: list[str] | None = None) -> int:
    regions = load_regions().regions
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "regions", nargs="*", metavar="REGION", help=f"built region(s) to calibrate on: {', '.join(sorted(regions))}"
    )
    ap.add_argument("--synthetic", type=Path, metavar="SCENARIO", help="scenario YAML of a synthetic observed fire")
    ap.add_argument("--weather", type=Path, help="weather YAML replacing the synthetic scenario's weather")
    ap.add_argument("--truth", action="append", default=[], metavar="NAME=VALUE", help="known parameter (synthetic)")
    ap.add_argument("--rule", default="rothermel", help="spread rule for a region (default rothermel)")
    ap.add_argument("--window-hours", type=float, help="early-growth window after the ignition, h (every region)")
    ap.add_argument("--trials", type=int, help="Optuna trials")
    ap.add_argument("--seeds", type=int, help="fixed run seeds per trial")
    ap.add_argument("--dt", type=float, default=60.0, help="time step for a region, s")
    ap.add_argument("--wind", choices=WIND_MODES, help="wind input of every region (default: the settings' wind)")
    ap.add_argument("--no-wind-field", action="store_true", help="alias of --wind centroid")
    ap.add_argument(
        "--final-perimeter",
        action="store_true",
        help="score a region without daily perimeters against its final perimeter (default: per region, settings)",
    )
    ap.add_argument(
        "--leave-one-out",
        action="store_true",
        help="one study per region, fitted on all the other regions (needs >= 2 regions; default output names)",
    )
    ap.add_argument("--cache-root", type=Path, default=Path("data") / "cache")
    ap.add_argument("--settings", type=Path, help="calibration settings (default configs/calibration.yaml)")
    ap.add_argument("--storage", help="Optuna storage URL, e.g. sqlite:///runs/calibration.db")
    ap.add_argument("--study-name", help="study name in --storage")
    ap.add_argument("--no-surface", action="store_true", help="skip the objective surface around the optimum")
    ap.add_argument("--out", type=Path, help="output YAML")
    args = ap.parse_args(argv)
    if bool(args.regions) == (args.synthetic is not None):
        ap.error("give either a region or --synthetic SCENARIO")
    unknown = [r for r in args.regions if r not in regions]
    if unknown:
        ap.error(f"unknown region(s) {unknown}; choose from {sorted(regions)}")
    if len(set(args.regions)) != len(args.regions):
        ap.error("a region is given twice")
    if args.synthetic is None and (args.truth or args.weather):
        ap.error("--truth and --weather apply to --synthetic only")
    if args.synthetic is not None and (args.wind or args.no_wind_field or args.final_perimeter or args.leave_one_out):
        ap.error("--wind, --no-wind-field, --final-perimeter and --leave-one-out apply to regions only")
    if args.leave_one_out and (len(args.regions) < 2 or args.out is not None):
        ap.error("--leave-one-out needs at least two regions and writes default file names (no --out)")

    settings = load_calibration_settings(args.settings)
    if args.regions and args.rule not in settings.parameters:
        ap.error(f"no calibration parameters for rule {args.rule!r}; available: {sorted(settings.parameters)}")
    command = shlex.join(["scripts/calibrate.py", *(sys.argv[1:] if argv is None else argv)])
    if args.synthetic is not None:
        return _synthetic(args, settings, ap, command)
    wind = _wind_mode(args, settings, ap)
    role_a = {name for name, r in regions.items() if r.role == "A"}
    if not args.leave_one_out:
        return _regions(args.regions, args, settings, wind, args.out or default_out(args.regions, role_a), command)
    status = 0
    for left_out in args.regions:
        fitted = [r for r in args.regions if r != left_out]
        print(f"leave one out: fit on {', '.join(fitted)}, {left_out} left out for the transfer test")
        name = None if args.study_name is None else f"{args.study_name}-without-{left_out}"
        status = max(status, _regions(fitted, args, settings, wind, default_out(fitted, role_a), command, name))
    return status


def _synthetic(
    args: argparse.Namespace, settings: CalibrationSettings, ap: argparse.ArgumentParser, command: str
) -> int:
    hours = settings.window_hours.value if args.window_hours is None else args.window_hours
    seeds = settings.seeds(args.seeds)
    footprint = float(settings.footprint_m.value)
    try:
        truth = _truth(args.truth)
    except ValueError as exc:
        ap.error(str(exc))
    base = load_scenario(args.synthetic)
    data = base.model_dump()
    if args.weather is not None:
        data["weather"] = load_yaml(args.weather, WeatherConfig).model_dump()
    data["duration_s"] = base.ignition.time_s + hours * 3600.0
    config = ScenarioConfig.model_validate(data)
    rule = config.spread.rule
    if rule not in settings.parameters:
        ap.error(f"no calibration parameters for rule {rule!r}; available: {sorted(settings.parameters)}")
    space = settings.space(rule)
    if set(truth) != set(space):
        ap.error(f"--truth must give exactly {sorted(space)} for rule {rule!r}")
    truth_seed = int(settings.truth_seed.value)
    if truth_seed in seeds:
        ap.error("truth_seed must not be one of the calibration seeds")
    fixed = settings.fixed_params(rule)
    config = with_params(config, {k: v.value for k, v in fixed.items()})
    grid = build_grid(config.grid)
    try:
        target, _ = synthetic_target(
            config,
            truth,
            seed=truth_seed,
            overpass_interval_s=float(settings.overpass_interval_s.value),
            footprint_m=footprint,
            grid=grid,
        )
    except ValueError as exc:
        print(f"calibration failed: {exc}", file=sys.stderr)
        return 1
    out = args.out or Path("runs") / "calibration_synthetic.yaml"
    n_trials = int(settings.n_trials.value) if args.trials is None else args.trials
    _header(target.description, grid.shape, config, target, n_trials, seeds, fixed)
    optuna = _optuna()
    if optuna is None:
        return 1
    start = time.perf_counter()
    try:
        study = run_study(
            config,
            target,
            space,
            n_trials=n_trials,
            seeds=seeds,
            weights=settings.weights,
            sampler_seed=int(settings.sampler_seed.value),
            grid=grid,
            storage=args.storage,
            study_name=args.study_name,
            progress=_progress(start),
        )
    except RuntimeError as exc:
        print(f"calibration failed: {exc}", file=sys.stderr)
        return 1
    print(f"best of {len(study.trials)} trials ({study.n_rejected} rejected by the edge rule): {_format(study.best)}")
    surface: list[Evaluation] = []
    if not args.no_surface:
        surface = objective_surface(
            config, target, study.best.params, space, settings.surface_steps, seeds, settings.weights, grid=grid
        )
        _print_surface(surface)
    record = calibrated_params(
        config, target, study, surface, space, settings.weights, status="synthetic", command=command, fixed=fixed
    )
    write_calibrated(record, out)
    print(f"wrote {out} ({time.perf_counter() - start:.0f} s)")
    return 0


def _regions(
    names: list[str],
    args: argparse.Namespace,
    settings: CalibrationSettings,
    wind: WindMode,
    out: Path,
    command: str,
    study_name: str | None = None,
) -> int:
    seeds = settings.seeds(args.seeds)
    footprint = float(settings.footprint_m.value)
    n_trials = int(settings.n_trials.value) if args.trials is None else args.trials
    fixed = settings.fixed_params(args.rule)
    space = settings.space(args.rule)
    fires: list[StudyFire] = []
    modes: set[WindMode] = set()
    for name in names:
        hours = settings.window_for(name) if args.window_hours is None else args.window_hours
        try:
            fire = real_fire(name, hours, cache_root=args.cache_root, dt_s=args.dt, rule=args.rule, wind=wind)
            target = observed_target(
                fire, footprint, final_perimeter_ok=args.final_perimeter or settings.final_perimeter_ok(name)
            )
        except FileNotFoundError as exc:
            print(exc)
            return 1
        except ValueError as exc:
            print(f"calibration failed: {exc}", file=sys.stderr)
            return 1
        assert fire.wind is not None
        modes.add(fire.wind)
        config = with_params(fire.config, {k: v.value for k, v in fixed.items()})
        final = not fire.observations.daily
        fires.append(StudyFire(name, config, target, fire.grid, final_perimeter=final))
        _header(target.description, fire.grid.shape, config, target, n_trials, seeds, fixed, fire.wind)
    if len(modes) != 1:
        print(
            f"calibration failed: the regions would use different wind inputs ({sorted(modes)}): --wind field falls "
            "back to the single point where no wind field is built; build the fields or choose --wind centroid",
            file=sys.stderr,
        )
        return 1
    effective = next(iter(modes))
    optuna = _optuna()
    if optuna is None:
        return 1
    start = time.perf_counter()
    try:
        study = run_joint_study(
            fires,
            space,
            n_trials=n_trials,
            seeds=seeds,
            weights=settings.weights,
            sampler_seed=int(settings.sampler_seed.value),
            storage=args.storage,
            study_name=args.study_name if study_name is None else study_name,
            progress=_progress(start),
        )
    except RuntimeError as exc:
        print(f"calibration failed: {exc}", file=sys.stderr)
        return 1
    by = ", ".join(f"{n} {k}" for n, k in study.rejected_by.items())
    print(
        f"best of {len(study.trials)} trials ({study.n_rejected} rejected by the edge rule{': ' + by if by else ''}): "
        f"{_format(study.best)}"
    )
    surface: list[JointEvaluation] = []
    if not args.no_surface:
        surface = joint_objective_surface(
            fires, study.best.params, space, settings.surface_steps, seeds, settings.weights
        )
        _print_surface(surface)
    record = joint_calibrated_params(
        fires,
        study,
        surface,
        space,
        settings.weights,
        status="calibrated",
        command=command,
        fixed=fixed,
        wind=effective,
    )
    write_calibrated(record, out)
    print(f"wrote {out}, fitted on {', '.join(names)} ({time.perf_counter() - start:.0f} s)")
    return 0


def _header(
    description: str,
    shape: tuple[int, int],
    config: ScenarioConfig,
    target: Target,
    n_trials: int,
    seeds: tuple[int, ...],
    fixed: dict[str, FixedParameter],
    wind: str | None = None,
) -> None:
    held = "; held " + ", ".join(f"{k} {v.value:g}" for k, v in fixed.items()) if fixed else ""
    print(
        f"{description}: {shape[0]} x {shape[1]} cells, rule {config.spread.rule}, {config.engine} engine"
        f"{'' if wind is None else ', wind ' + wind}; {np.count_nonzero(target.observed)} cells observed burned, "
        f"{len(target.detections)} detections; {n_trials} trials x {len(seeds)} seeds{held}"
    )


def _optuna() -> object | None:
    try:
        optuna = importlib.import_module("optuna")
    except ImportError:
        print("calibration needs optuna: install the opt extra (uv sync --extra opt)", file=sys.stderr)
        return None
    optuna.logging.set_verbosity(optuna.logging.WARNING)  # one line per trial is printed below
    return optuna


def _progress(start: float) -> Callable[[int, Any], None]:
    def progress(number: int, ev: Evaluation | JointEvaluation) -> None:
        print(f"  trial {number:3d}  {_format(ev)}  [{time.perf_counter() - start:.0f} s]", flush=True)

    return progress


def _print_surface(surface: list[Evaluation] | list[JointEvaluation]) -> None:
    print("objective surface around the optimum:")
    for ev in surface:
        print(f"  {_format(ev)}")


if __name__ == "__main__":
    raise SystemExit(main())
