"""Calibration of a spread rule against an observed fire (WP 3.1, docs/plan.md section 7).

A few parameters of the spread rule are tuned so that unsuppressed runs reproduce the early
growth of a real fire (fire A), before containment lines held:

* ``"rothermel"``: ``ros_multiplier``, the rate-of-spread adjustment factor (FARSITE's
  adjustment factors, Finney 1998), and ``lb_scale``, which scales the elongation of the fire
  ellipse, ``LB' = 1 + lb_scale (LB - 1)`` (:class:`~wildfire_sim.spread.rothermel.RothermelRule`);
* ``"alexandridis"``: its base rate ``ros_base`` (m/s) and wind direction coefficient ``c2``
  (s/m) (:class:`~wildfire_sim.spread.alexandridis.AlexandridisRule`).

**Objective.** For a parameter set the scenario is run once per fixed seed over the
early-growth window, from the ignition at ``t_0`` to the window end ``t_1``. Per seed,

.. math::

    f = w_o\\,(1 - J) + w_a\\,\\frac{\\overline{\\varepsilon}}{t_1 - t_0}

with ``J`` the Jaccard overlap of the simulated and the observed burned masks at ``t_1``
(:func:`wildfire_sim.metrics.jaccard`) and ``eps`` the mean arrival-interval error of the
detections in the window (:func:`wildfire_sim.metrics.arrival_interval_error`, the 375 m VIIRS
footprint), divided by the window length so that both terms are dimensionless and lie in
[0, 1]. The objective is ``f`` averaged over the seeds. The seeds are the same for every trial
(common random numbers), so two parameter sets are compared on the same link thresholds.

**Edge rule.** A run that reaches the grid edge (``provenance["reached_edge_s"]`` set, WP 1.11)
is a lower bound on its fire, so its score is meaningless: a trial in which any run reaches the
edge is rejected, not scored (an Optuna trial in state ``PRUNED``). It can never be the best
trial, and the number of rejected trials is reported. If every trial is rejected the study
fails instead of writing parameters.

**Search.** An Optuna study (multivariate TPE sampler, seeded, so a study reproduces; Akiba et
al. 2019) over the bounds of
``configs/calibration.yaml``; a parameter marked ``log`` (the rate multiplier) is sampled on a
log scale. Afterwards the objective is evaluated on a grid around the optimum
(:func:`objective_surface`), so it is visible whether the data identify the parameters or
whether they trade off against each other (section 7).

**Targets.** :func:`observed_target` builds the observed burned mask (the daily perimeters
posted by the window end) and the VIIRS detections of a built region. :func:`synthetic_target`
builds a synthetic "observed" fire from a run with known parameters, with detections sampled
from its arrival times at synthetic overpass times by the rule of
:mod:`wildfire_sim.data.validation`; recovering those parameters is the test of the method
(WP 3.1 acceptance).

**Several fires (WP 3.5).** :func:`run_joint_study` fits one set of spread parameters shared
by several fires; each fire keeps only its data-derived inputs (grid, weather, ignition,
window). The objective of a parameter set is the mean over the fires of each fire's objective
above, and a trial in which a run of any fire reaches the edge is rejected. Fitting on one fire
and testing on the other (leave one out) is a joint study of one fire; the record names the
fires it was fitted on (:attr:`CalibratedParams.fitted_on`). Parameters listed under ``fixed``
in the settings are held at their cited value instead of searched, and applied with the fitted
ones. A fire without daily perimeters can be scored against its final perimeter by opt-in
(:func:`observed_target`), and the wind input of real fires is one of :data:`WIND_MODES`, the
same for every fire of a study.

Settings, weights and bounds are read from ``configs/calibration.yaml``
(:func:`load_calibration_settings`); the result is written to ``configs/calibrated.yaml``
(:func:`write_calibrated`, :func:`load_calibrated`). ``optuna`` is an optional extra
(``uv sync --extra opt``), imported only by :func:`run_study`.

References:
    Finney, M. A. (1998). FARSITE: Fire Area Simulator - model development and evaluation.
    USDA For. Serv. Res. Pap. RMRS-RP-4.
    Akiba, T., Sano, S., Yanase, T., Ohta, T. & Koyama, M. (2019). Optuna: a next-generation
    hyperparameter optimization framework. Proc. KDD 2019, 2623-2631.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import hashlib
import importlib
import importlib.util
import itertools
import json
import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Literal

import numpy as np
from pydantic import Field, model_validator

from wildfire_sim import __version__
from wildfire_sim.config import CitedValue, ScenarioConfig, WeatherConfig, _Strict, configs_dir, dump_yaml, load_yaml
from wildfire_sim.data import build_grid
from wildfire_sim.data.cache import load_regions
from wildfire_sim.data.landfire import DEFAULT_CACHE
from wildfire_sim.data.validation import Detection, FireObservations, fetch_observations
from wildfire_sim.ensemble import derive_seeds
from wildfire_sim.grid import Grid
from wildfire_sim.metrics import arrival_interval_error, footprint_arrival, jaccard
from wildfire_sim.sim import RunResult, model_provenance, run
from wildfire_sim.spread import make_spread_rule
from wildfire_sim.types import BoolArray, FloatArray
from wildfire_sim.wind_field import WIND_FIELD_FILE, load_wind_field, point_weather

WindMode = Literal["field", "centroid", "ignition"]
"""Wind input of a real fire (:func:`real_fire`):

* ``"field"``: the per-cell HRRR field (``wind_field.npz``, WP 3.4) when the region has one,
  else the single point of ``weather.yaml`` (the behaviour before WP 3.5);
* ``"centroid"``: the single point of ``weather.yaml``, the HRRR wind at the grid centroid,
  uniform over the grid;
* ``"ignition"``: the HRRR wind at the recorded ignition cell, uniform over the grid, taken from
  the field hour by hour (:func:`wildfire_sim.wind_field.point_weather`); needs the field.
"""

WIND_MODES: tuple[WindMode, ...] = ("field", "centroid", "ignition")

# ----------------------------------------------------------------------------- settings


class ParameterBound(_Strict):
    """Search range of one rule parameter (a keyword argument of the rule)."""

    low: Annotated[float, Field(gt=0)]
    high: Annotated[float, Field(gt=0)]
    log: bool = False
    units: str = ""
    source: Annotated[str, Field(min_length=1)]
    note: str = ""

    @model_validator(mode="after")
    def _ordered(self) -> ParameterBound:
        if not self.low < self.high:
            raise ValueError("low must be < high")
        return self


class FixedParameter(_Strict):
    """A rule parameter held at a value during a study instead of searched."""

    value: float
    units: str = ""
    source: Annotated[str, Field(min_length=1)]
    note: str = ""


class CitedFlag(_Strict):
    """A yes/no setting together with where it came from."""

    value: bool
    source: Annotated[str, Field(min_length=1)]
    note: str = ""


class CitedWind(_Strict):
    """The wind input of real fires (:data:`WIND_MODES`) and where the choice came from."""

    value: WindMode
    source: Annotated[str, Field(min_length=1)]
    note: str = ""


class RegionCalibration(_Strict):
    """Per-region calibration settings; anything unset takes the file's default."""

    window_hours: CitedValue | None = None
    final_perimeter_target: CitedFlag | None = None

    @model_validator(mode="after")
    def _check(self) -> RegionCalibration:
        if self.window_hours is not None and not self.window_hours.value > 0:
            raise ValueError("window_hours must be > 0")
        return self


class CalibrationSettings(_Strict):
    """Contents of ``configs/calibration.yaml`` (every value cited, CONTRIBUTING rule 3).

    Besides the study settings: ``wind``, the wind input of every real fire (:data:`WIND_MODES`;
    one rule for all fires of a joint study); ``fixed``, per rule, parameters held at a cited
    value rather than searched (they leave the search space and are applied to every run and
    to the calibrated record); ``regions``, per region, a window other than ``window_hours`` and
    the opt-in to score a fire without daily perimeters against its final perimeter
    (:func:`observed_target`). Every addition defaults to the behaviour before it existed.
    """

    weight_overlap: CitedValue
    weight_arrival: CitedValue
    footprint_m: CitedValue
    window_hours: CitedValue
    n_trials: CitedValue
    n_seeds: CitedValue
    base_seed: CitedValue
    sampler_seed: CitedValue
    surface_steps: Annotated[list[float], Field(min_length=1)]
    surface_steps_source: Annotated[str, Field(min_length=1)]
    overpass_interval_s: CitedValue
    truth_seed: CitedValue
    parameters: dict[str, dict[str, ParameterBound]]
    wind: CitedWind = CitedWind(
        value="field", source="default: the per-cell HRRR field when the region has one (WP 3.4, real_fire)"
    )
    fixed: dict[str, dict[str, FixedParameter]] = Field(default_factory=dict)
    regions: dict[str, RegionCalibration] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _check(self) -> CalibrationSettings:
        if self.weight_overlap.value < 0 or self.weight_arrival.value < 0:
            raise ValueError("weights must be >= 0")
        if self.weight_overlap.value + self.weight_arrival.value <= 0:
            raise ValueError("at least one weight must be > 0")
        for name in ("footprint_m", "window_hours", "overpass_interval_s"):
            if not getattr(self, name).value > 0:
                raise ValueError(f"{name} must be > 0")
        for name in ("n_trials", "n_seeds", "base_seed", "sampler_seed", "truth_seed"):
            value = getattr(self, name).value
            if value != int(value) or value < (1 if name in ("n_trials", "n_seeds") else 0):
                raise ValueError(f"{name} must be a whole number (>= 1 for counts, >= 0 for seeds)")
        if any(not s > -1 for s in self.surface_steps):
            raise ValueError("surface_steps are relative changes and must be > -1")
        if not self.parameters:
            raise ValueError("parameters must name at least one rule")
        for rule, fixed in self.fixed.items():
            if rule not in self.parameters:
                raise ValueError(f"fixed parameters for rule {rule!r}, which has no calibration parameters")
            if not set(self.parameters[rule]) - set(fixed):
                raise ValueError(f"every calibration parameter of rule {rule!r} is fixed: nothing is left to fit")
        return self

    def space(self, rule: str) -> dict[str, ParameterBound]:
        """Bounds of the searched (free) parameters of ``rule``: those of ``parameters`` not in ``fixed``.

        Raises:
            KeyError: ``rule`` has no calibration parameters in the file.
        """
        if rule not in self.parameters:
            raise KeyError(f"no calibration parameters for rule {rule!r}; available: {sorted(self.parameters)}")
        fixed = self.fixed.get(rule, {})
        return {name: b for name, b in self.parameters[rule].items() if name not in fixed}

    def fixed_params(self, rule: str) -> dict[str, FixedParameter]:
        """Parameters of ``rule`` held at a value (empty when none is)."""
        return dict(self.fixed.get(rule, {}))

    def window_for(self, region: str) -> float:
        """Calibration window of ``region``, h: its own ``window_hours`` if set, else the default."""
        own = self.regions.get(region)
        if own is not None and own.window_hours is not None:
            return float(own.window_hours.value)
        return float(self.window_hours.value)

    def final_perimeter_ok(self, region: str) -> bool:
        """Whether ``region`` may be scored against its final perimeter when it has no daily ones."""
        own = self.regions.get(region)
        return own is not None and own.final_perimeter_target is not None and own.final_perimeter_target.value

    @property
    def weights(self) -> tuple[float, float]:
        """``(w_overlap, w_arrival)``, dimensionless."""
        return float(self.weight_overlap.value), float(self.weight_arrival.value)

    def seeds(self, n_seeds: int | None = None) -> tuple[int, ...]:
        """The fixed run seeds: :func:`~wildfire_sim.ensemble.derive_seeds` of ``base_seed``."""
        return derive_seeds(int(self.base_seed.value), int(self.n_seeds.value) if n_seeds is None else n_seeds)


def load_calibration_settings(path: str | Path | None = None) -> CalibrationSettings:
    """Read ``configs/calibration.yaml`` (or ``path``)."""
    return load_yaml(configs_dir() / "calibration.yaml" if path is None else path, CalibrationSettings)


# ----------------------------------------------------------------------------- targets


@dataclass(frozen=True)
class Target:
    """What a calibration run is compared with.

    Attributes:
        observed: ``(H, W)`` bool, cells observed burned at the window end.
        detections: First detections in the window, ``(t_clear, t_detect, row, col)``, s.
        ignition_s: Ignition time ``t_0``, s of simulated time.
        window_end_s: Window end ``t_1``, s of simulated time.
        footprint_m: Side of a detection's footprint, m.
        description: What the target is (for the provenance record).
    """

    observed: BoolArray
    detections: tuple[Detection, ...]
    ignition_s: float
    window_end_s: float
    footprint_m: float
    description: str

    def __post_init__(self) -> None:
        if not self.window_end_s > self.ignition_s:
            raise ValueError("the window must end after the ignition")
        if not self.footprint_m > 0:
            raise ValueError("footprint_m must be > 0 m")
        if not np.any(self.observed):
            raise ValueError("the observed burned mask is empty")
        late = [d for d in self.detections if d.t_detect > self.window_end_s]
        if late:
            raise ValueError(f"{len(late)} detections fall after the window end")

    @property
    def window_s(self) -> float:
        """Window length ``t_1 - t_0``, s."""
        return self.window_end_s - self.ignition_s

    def terms(self, result: RunResult) -> tuple[float, float]:
        """``(1 - J, mean arrival error / window length)`` of one run, both dimensionless in [0, 1].

        The arrival term is 0 when there are no detections.
        """
        overlap = 1.0 - jaccard(result.burned_mask, self.observed)
        if not self.detections:
            return overlap, 0.0
        err = arrival_interval_error(
            result.arrival_time, self.detections, self.footprint_m, self.window_end_s, dx=result.grid.dx
        )
        return overlap, float(np.mean(err)) / self.window_s


def synthetic_detections(
    arrival: FloatArray,
    overpass_s: Sequence[float] | FloatArray,
    ignition_s: float,
    window_end_s: float,
    footprint_m: float,
    dx: float,
) -> list[Detection]:
    """First detections of a fire with known arrival times, seen at synthetic overpasses.

    Pixel centres are laid out every ``round(footprint_m / dx)`` cells in row and column, starting
    half a footprint from the grid corner. A pixel sees the fire once any cell of its footprint
    has burned (:func:`wildfire_sim.metrics.footprint_arrival`, the footprint the arrival error
    searches). Its detection follows :mod:`wildfire_sim.data.validation`: ``t_detect`` is the
    first overpass at or after that arrival, ``t_clear`` the overpass before it, or the
    ignition if that came later. Pixels not seen by ``window_end_s`` give no detection.

    Args:
        arrival: ``(H, W)`` arrival times, s (NaN where never burned).
        overpass_s: Overpass times, s, increasing.
        ignition_s: Ignition time, s.
        window_end_s: End of the window, s.
        footprint_m: Side of a pixel's footprint, m.
        dx: Cell size, m.

    Returns:
        Detections ordered by detection time, then row and column.
    """
    times = np.asarray(overpass_s, dtype=np.float64)
    if times.ndim != 1 or np.any(np.diff(times) <= 0):
        raise ValueError("overpass_s must be strictly increasing")
    if footprint_m <= 0 or dx <= 0:
        raise ValueError("footprint_m and dx must be > 0")
    step = max(1, round(footprint_m / dx))
    half = int(footprint_m / 2 // dx)
    h, w = arrival.shape
    out: list[Detection] = []
    for r, c in itertools.product(range(step // 2, h, step), range(step // 2, w, step)):
        t_fire = footprint_arrival(arrival, r, c, half)
        if not math.isfinite(t_fire):
            continue
        k = int(np.searchsorted(times, t_fire, side="left"))  # first overpass at or after the arrival
        if k == times.size or times[k] > window_end_s or times[k] < ignition_s:
            continue
        t_clear = max(float(times[k - 1]), ignition_s) if k > 0 else ignition_s
        out.append(Detection(t_clear, float(times[k]), r, c))
    return sorted(out, key=lambda d: (d.t_detect, d.row, d.col))


def parse_truth(items: Sequence[str]) -> dict[str, float]:
    """Rule parameters of a synthetic truth from ``NAME=VALUE`` strings (the scripts' ``--truth``)."""
    out = {}
    for item in items:
        name, sep, value = item.partition("=")
        if not sep:
            raise ValueError(f"--truth takes NAME=VALUE, got {item!r}")
        out[name.strip()] = float(value)
    return out


def synthetic_target(
    config: ScenarioConfig,
    truth: Mapping[str, float],
    *,
    seed: int,
    overpass_interval_s: float,
    footprint_m: float,
    grid: Grid | None = None,
) -> tuple[Target, RunResult]:
    """A synthetic "observed" fire: one run of ``config`` with the parameters ``truth``.

    The window is ``config.ignition.time_s`` to ``config.duration_s``. The observed mask is the
    run's burned mask at the window end; the detections are sampled from its arrival times at
    overpasses every ``overpass_interval_s`` after the ignition (:func:`synthetic_detections`).

    Args:
        config: Scenario of the fire.
        truth: Rule parameters of the truth run (merged into ``config.spread.params``).
        seed: Seed of the truth run; use one that is not among the calibration seeds.
        overpass_interval_s: Time between synthetic overpasses, s.
        footprint_m: Side of a detection's footprint, m.
        grid: Starting grid; None builds it from ``config.grid``.

    Returns:
        The target and the truth run.

    Raises:
        ValueError: The truth run reached the grid edge, so it is not a whole fire.
    """
    if not overpass_interval_s > 0:
        raise ValueError("overpass_interval_s must be > 0 s")
    result = run(with_params(config, truth), seed=seed, grid=grid, record_events=False)
    if result.provenance["reached_edge_s"] is not None:
        raise ValueError("the synthetic observed fire reached the grid edge: enlarge the grid or shorten the window")
    t0, t1 = config.ignition.time_s, config.duration_s
    overpasses = np.arange(t0 + overpass_interval_s, t1 + 1e-9, overpass_interval_s)
    detections = synthetic_detections(result.arrival_time, overpasses, t0, t1, footprint_m, result.grid.dx)
    text = ", ".join(f"{k}={v:g}" for k, v in truth.items())
    target = Target(
        result.burned_mask, tuple(detections), t0, t1, footprint_m, f"synthetic fire on {config.name} ({text})"
    )
    return target, result


@dataclass(frozen=True)
class RealFire:
    """A validation fire set up on its own grid (``data/cache/<region>``).

    Attributes:
        name: Region name (``configs/regions.yaml``).
        config: Scenario: the cached grid and weather, the rule, ignited at the recorded cell and
            time, ``duration_s`` the window end, ``start_time_utc`` the grid's weather start.
        grid: The region's grid.
        observations: Ignition, perimeters and VIIRS overpasses of the fire.
        wind: The wind input the scenario uses (:data:`WindMode`): ``"field"`` only if the
            field is attached, so a ``"field"`` request on a region without one gives
            ``"centroid"``; None when unknown (built by hand).
    """

    name: str
    config: ScenarioConfig
    grid: Grid
    observations: FireObservations
    wind: WindMode | None = None

    @property
    def ignition_s(self) -> float:
        """Ignition time, s of simulated time."""
        return self.config.ignition.time_s

    @property
    def end_s(self) -> float:
        """End of the run, s of simulated time."""
        return self.config.duration_s

    @property
    def until(self) -> dt.datetime:
        """UTC instant of the end of the run."""
        assert self.config.start_time_utc is not None
        return self.config.start_time_utc + dt.timedelta(seconds=self.end_s)


def real_fire(
    name: str,
    hours: float,
    *,
    cache_root: str | Path = DEFAULT_CACHE,
    dt_s: float = 60.0,
    rule: str = "rothermel",
    engine: Literal["numpy", "numba"] | None = None,
    viirs: bool = True,
    wind: WindMode | None = None,
    wind_field: bool | None = None,
) -> RealFire:
    """Set up a built region's fire for ``hours`` after its recorded ignition.

    Once the region's observations are cached (``scripts/download_data.py <region>
    --observations``) nothing here needs the network.

    Args:
        name: Region name.
        hours: Hours simulated after the ignition, h.
        cache_root: Directory of the built regions.
        dt_s: Time step, s.
        rule: Spread rule name.
        engine: None uses ``"numba"`` when numba is installed, else ``"numpy"``.
        viirs: Also load the VIIRS overpasses (False: ignition and perimeters only, offline
            once cached).
        wind: Wind input (:data:`WindMode`); None is ``"field"``. ``"ignition"`` replaces only
            the wind speed and direction of ``weather.yaml``, hour by hour, by the field's at the
            ignition cell; moistures, temperature and humidity are unchanged.
        wind_field: Deprecated alias of ``wind``: True is ``"field"``, False ``"centroid"``.

    Raises:
        FileNotFoundError: The region is not built, or ``wind="ignition"`` and it has no wind
            field; the message says how to build it.
        ValueError: ``wind`` and ``wind_field`` disagree.
    """
    if wind_field is not None:
        alias: WindMode = "field" if wind_field else "centroid"
        if wind is not None and wind != alias:
            raise ValueError(f"wind={wind!r} contradicts the deprecated wind_field={wind_field}")
        wind = alias
    mode: WindMode = "field" if wind is None else wind
    if mode not in WIND_MODES:
        raise ValueError(f"wind must be one of {WIND_MODES}, got {mode!r}")
    region = load_regions().regions[name]
    root = Path(cache_root)
    grid_path = root / name / "grid.npz"
    if not grid_path.exists():
        raise FileNotFoundError(
            f"{name} is not built in {root}; build it first with\n"
            f"  uv run python scripts/download_data.py {name} --observations"
        )
    grid = Grid.load(grid_path)
    weather = load_yaml(root / name / "weather.yaml", WeatherConfig)
    field_path = root / name / WIND_FIELD_FILE
    if mode == "ignition" and not field_path.exists():
        raise FileNotFoundError(
            f"the ignition-point wind of {name} is taken from its wind field, and {field_path} does not exist; "
            f"build it with\n  uv run --extra geo python scripts/download_data.py {name} --wind-field\n"
            "or use the centroid wind (--wind centroid)"
        )
    obs = fetch_observations(name, region, cache_root=root, viirs=viirs)
    ignition_s = obs.seconds(grid, obs.ignition.time_utc)
    cell = obs.ignition_cell(grid)
    if mode == "field" and field_path.exists():
        weather = weather.model_copy(update={"wind_field": str(field_path)})
    elif mode == "field":
        mode = "centroid"  # no field built: the single point, as before WP 3.4
    elif mode == "ignition":
        weather = point_weather(weather, load_wind_field(field_path), cell)
    if engine is None:
        engine = "numba" if importlib.util.find_spec("numba") else "numpy"
    config = ScenarioConfig.model_validate(
        {
            "name": name,
            "grid": {"kind": "cached", "path": str(grid_path)},
            "weather": weather.model_dump(),
            "spread": {"rule": rule},
            "ignition": {"cells": [list(cell)], "time_s": ignition_s},
            "dt_s": dt_s,
            "duration_s": ignition_s + hours * 3600.0,
            "start_time_utc": region.weather_start_utc.isoformat(),
            "engine": engine,
        }
    )
    return RealFire(name, config, grid, obs, mode)


FINAL_PERIMETER_LABEL = "final MTBS perimeter, includes suppression"
"""What the observed mask of a final-perimeter target is (part of its description)."""


def observed_target(fire: RealFire, footprint_m: float, *, final_perimeter_ok: bool = False) -> Target:
    """The observed growth of a real fire over its window (docs/plan.md section 7).

    The observed mask is the cells inside a daily perimeter posted by the window end; the
    detections are the VIIRS first detections up to the window end. The description is
    ``"region <name>, <hours> h"``.

    A fire without daily perimeters (fire B: NIFC's archive starts in 2022) is refused unless
    ``final_perimeter_ok``: then the observed mask is its final MTBS perimeter, the mask
    :func:`wildfire_sim.evaluation.observed_fire` scores it against (``observed_burn_mask``
    with no time limit), and the description adds :data:`FINAL_PERIMETER_LABEL`. That mask
    includes the growth after the window and the effect of suppression, which the runs do not
    have (docs/validation.md section 3), so the overlap term is a weaker target than a daily
    perimeter (docs/scope_decision.md, S2). A fire with daily perimeters always uses them.

    Args:
        fire: The fire, ``fire.end_s`` the window end.
        footprint_m: Side of a detection's footprint, m.
        final_perimeter_ok: Opt in to the final perimeter for a fire without daily perimeters.

    Raises:
        ValueError: The fire has no daily perimeters and ``final_perimeter_ok`` is False, or its
            daily perimeters had none posted by the window end.
    """
    obs = fire.observations
    hours = (fire.end_s - fire.ignition_s) / 3600.0
    description = f"region {fire.name}, {hours:g} h"
    if not obs.daily:
        if not final_perimeter_ok:
            raise ValueError(
                f"{fire.name} has no daily perimeters: calibration scores early growth, and the final "
                "perimeter includes suppression (docs/plan.md section 7); opt in to score it against the final "
                "perimeter (final_perimeter_target in configs/calibration.yaml, or --final-perimeter)"
            )
        observed = obs.observed_burn_mask(fire.grid)
        description += f", {FINAL_PERIMETER_LABEL}"
    else:
        observed = obs.observed_burn_mask(fire.grid, fire.until)
        if not observed.any():
            raise ValueError(f"no daily perimeter of {fire.name} was posted by {fire.until:%Y-%m-%d %H:%M} UTC")
    detections = tuple(d for d in obs.detections(fire.grid) if d.t_detect <= fire.end_s)
    return Target(observed, detections, fire.ignition_s, fire.end_s, footprint_m, description)


# ----------------------------------------------------------------------------- objective


def with_params(config: ScenarioConfig, params: Mapping[str, float]) -> ScenarioConfig:
    """``config`` with ``params`` merged into ``spread.params`` (re-validated)."""
    data = config.model_dump()
    data["spread"]["params"] = {**data["spread"]["params"], **{k: float(v) for k, v in params.items()}}
    return ScenarioConfig.model_validate(data)


@dataclass(frozen=True)
class Evaluation:
    """The objective of one parameter set.

    Attributes:
        params: Rule parameters.
        objective: ``w_o (1 - J) + w_a E`` averaged over the seeds; None if rejected.
        overlap: ``1 - J`` per seed (dimensionless), for the seeds run.
        arrival: Normalized arrival-interval error ``E`` per seed (dimensionless).
        reached_edge_s: Time, s, at which the first run to reach the grid edge did so; None if
            no run did. The remaining seeds are not run once one has.
    """

    params: dict[str, float]
    objective: float | None
    overlap: tuple[float, ...]
    arrival: tuple[float, ...]
    reached_edge_s: float | None

    @property
    def rejected(self) -> bool:
        """True if a run reached the grid edge (the edge rule)."""
        return self.reached_edge_s is not None


def evaluate(
    config: ScenarioConfig,
    params: Mapping[str, float],
    target: Target,
    seeds: Sequence[int],
    weights: tuple[float, float],
    *,
    grid: Grid | None = None,
) -> Evaluation:
    """Run ``config`` with ``params`` once per seed and score it against ``target`` (module docstring).

    Args:
        config: Scenario; its ignition time and ``duration_s`` must be the target's window.
        params: Rule parameters merged into ``config.spread.params``.
        target: The observed fire.
        seeds: Run seeds, the same for every parameter set.
        weights: ``(w_overlap, w_arrival)``, dimensionless.
        grid: Starting grid; None builds it from ``config.grid`` (pass one to build it once).
    """
    if not seeds:
        raise ValueError("need at least one seed")
    if config.ignition.time_s != target.ignition_s or config.duration_s != target.window_end_s:
        raise ValueError("the scenario's ignition time and duration must be the target's window")
    scenario = with_params(config, params)
    rule = make_spread_rule(scenario.spread.rule, **scenario.spread.params)
    g = build_grid(scenario.grid) if grid is None else grid
    overlap: list[float] = []
    arrival: list[float] = []
    for seed in seeds:
        result = run(scenario, seed=seed, rule=rule, grid=g, record_events=False)
        edge = result.provenance["reached_edge_s"]
        if edge is not None:
            return Evaluation(dict(params), None, tuple(overlap), tuple(arrival), float(edge))
        o, a = target.terms(result)
        overlap.append(o)
        arrival.append(a)
    w_o, w_a = weights
    objective = float(np.mean([w_o * o + w_a * a for o, a in zip(overlap, arrival, strict=True)]))
    return Evaluation(dict(params), objective, tuple(overlap), tuple(arrival), None)


def objective_surface(
    config: ScenarioConfig,
    target: Target,
    center: Mapping[str, float],
    space: Mapping[str, ParameterBound],
    steps: Sequence[float],
    seeds: Sequence[int],
    weights: tuple[float, float],
    *,
    grid: Grid | None = None,
) -> list[Evaluation]:
    """The objective on the grid ``center * (1 + step)`` of every parameter, clipped to its bounds.

    Every combination of the parameters' values is evaluated (``len(steps) ** n`` points before
    duplicates from clipping are removed), on the same seeds as the study.
    """
    g = build_grid(config.grid) if grid is None else grid
    return [evaluate(config, p, target, seeds, weights, grid=g) for p in surface_points(center, space, steps)]


# ----------------------------------------------------------------------------- the study


@dataclass(frozen=True)
class StudyResult:
    """Outcome of :func:`run_study`.

    Attributes:
        best: Evaluation of the best scored trial.
        trials: Every trial in order; rejected ones have ``objective`` None.
        seeds: The fixed run seeds.
        sampler_seed: Seed of the TPE sampler.
    """

    best: Evaluation
    trials: tuple[Evaluation, ...]
    seeds: tuple[int, ...]
    sampler_seed: int

    @property
    def n_rejected(self) -> int:
        """Trials rejected by the edge rule."""
        return sum(t.rejected for t in self.trials)


def run_study(
    config: ScenarioConfig,
    target: Target,
    space: Mapping[str, ParameterBound],
    *,
    n_trials: int,
    seeds: Sequence[int],
    weights: tuple[float, float],
    sampler_seed: int,
    grid: Grid | None = None,
    storage: str | None = None,
    study_name: str | None = None,
    progress: Callable[[int, Evaluation], None] | None = None,
) -> StudyResult:
    """Minimize the objective over ``space`` with an Optuna study (TPE sampler).

    Args:
        config: Scenario; ignition time and ``duration_s`` are the target's window.
        target: The observed fire.
        space: Bounds of the calibrated parameters (rule keyword arguments).
        n_trials: Trials to run (>= 1).
        seeds: Fixed run seeds.
        weights: ``(w_overlap, w_arrival)``, dimensionless.
        sampler_seed: Seed of the TPE sampler; with a fresh study the trials reproduce.
        grid: Starting grid; None builds it once from ``config.grid``.
        storage: Optuna storage URL (e.g. ``sqlite:///runs/calibration.db``) that keeps a record
            of the study; None keeps it in memory only.
        study_name: Name of the study in ``storage``. If it exists there (an interrupted study)
            it is resumed: its finished trials are kept and only the missing ones run
            (:func:`_optimize`).
        progress: Called after every trial with its number and evaluation.

    Raises:
        ImportError: optuna is not installed.
        RuntimeError: Every trial was rejected by the edge rule.
    """
    g = build_grid(config.grid) if grid is None else grid
    trials = _optimize(
        lambda params: evaluate(config, params, target, seeds, weights, grid=g),
        space,
        n_trials=n_trials,
        sampler_seed=sampler_seed,
        storage=storage,
        study_name=study_name,
        progress=progress,
        setup=_setup([(config, target)], space, seeds, weights, sampler_seed),
    )
    return StudyResult(_best(trials), tuple(trials), tuple(int(s) for s in seeds), sampler_seed)


def _optimize[E: (Evaluation, JointEvaluation)](
    score: Callable[[dict[str, float]], E],
    space: Mapping[str, ParameterBound],
    *,
    n_trials: int,
    sampler_seed: int,
    storage: str | None,
    study_name: str | None,
    progress: Callable[[int, E], None] | None,
    setup: str | None = None,
) -> list[E]:
    """Run an Optuna study minimizing ``score(params).objective``; every trial's evaluation, in order.

    A trial whose evaluation has ``objective`` None (the edge rule) is pruned, not scored.

    Each finished trial stores its evaluation in the storage, so a named study that already
    exists there (one interrupted by a crash) is resumed: its finished trials are kept, not run
    again, and only ``n_trials`` minus their number run. A trial left running by the crash is
    ignored. The resumed sampler is reseeded with ``sampler_seed``, so its later proposals differ
    from those of an uninterrupted study; every trial is still scored the same way. ``setup``
    (:func:`_setup`) is stored with the study, and a stored study with another setup is refused.

    Raises:
        ImportError: optuna is not installed.
        RuntimeError: Every trial was rejected by the edge rule.
    """
    if n_trials < 1:
        raise ValueError("n_trials must be >= 1")
    if not space:
        raise ValueError("the search space is empty: at least one parameter must be free")
    try:
        optuna = importlib.import_module("optuna")
    except ImportError as exc:
        raise ImportError("calibration needs optuna: install the opt extra (uv sync --extra opt)") from exc
    evaluations: dict[int, E] = {}

    def objective(trial: Any) -> float:
        params = {name: trial.suggest_float(name, b.low, b.high, log=b.log) for name, b in space.items()}
        ev = score(params)
        evaluations[trial.number] = ev
        trial.set_user_attr("evaluation", _encode_evaluation(ev))
        if progress is not None:
            progress(trial.number, ev)
        if ev.objective is None:
            trial.set_user_attr("reached_edge_s", ev.reached_edge_s)
            raise optuna.TrialPruned("a run reached the grid edge")
        trial.set_user_attr("overlap", float(np.mean(ev.overlap)))
        trial.set_user_attr("arrival", float(np.mean(ev.arrival)))
        return ev.objective

    study = optuna.create_study(
        direction="minimize",
        # multivariate: the parameters are modelled jointly, as they can trade off; the default
        # since optuna 5, explicit so optuna 3.x and 4.x run the same search
        sampler=optuna.samplers.TPESampler(seed=sampler_seed, multivariate=True),
        storage=storage,
        study_name=study_name,
        load_if_exists=storage is not None and study_name is not None,
    )
    if setup is not None:
        stored = study.user_attrs.get("setup")
        if stored is None and study.trials:
            raise ValueError(f"study {study_name!r} in {storage} records no setup; it cannot be resumed safely")
        if stored is not None and stored != setup:
            raise ValueError(
                f"study {study_name!r} in {storage} was run with a different setup (fires, seeds, weights, bounds "
                "or scenario); choose another --study-name"
            )
        study.set_user_attr("setup", setup)
    done = optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED
    for t in study.trials:
        if t.state in done and "evaluation" in t.user_attrs:
            evaluations[t.number] = _decode_evaluation(t.user_attrs["evaluation"])
    if n_trials > len(evaluations):
        study.optimize(objective, n_trials=n_trials - len(evaluations))
    trials = [evaluations[n] for n in sorted(evaluations)]
    if not any(t.objective is not None for t in trials):
        raise RuntimeError(
            f"all {len(trials)} trials were rejected: in each, a run reached the grid edge. The grid is too "
            "small for the window or the bounds allow too fast a fire; no parameters were written"
        )
    return trials


def _setup(
    problems: Sequence[tuple[ScenarioConfig, Target]],
    space: Mapping[str, ParameterBound],
    seeds: Sequence[int],
    weights: tuple[float, float],
    sampler_seed: int,
    names: Sequence[str] | None = None,
) -> str:
    """A digest of what a study scores, so a stored study is resumed only by the same study."""
    fires = [
        {
            "config": config.model_dump(mode="json"),
            "observed": hashlib.sha256(np.ascontiguousarray(target.observed).tobytes()).hexdigest(),
            "shape": list(target.observed.shape),
            "detections": [list(map(float, d)) for d in target.detections],
            "window": [target.ignition_s, target.window_end_s, target.footprint_m],
        }
        for config, target in problems
    ]
    data = {
        "fires": fires,
        "names": None if names is None else list(names),
        "space": {k: b.model_dump(mode="json") for k, b in space.items()},
        "seeds": [int(s) for s in seeds],
        "weights": [float(w) for w in weights],
        "sampler_seed": int(sampler_seed),
    }
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def _encode_evaluation(ev: Evaluation | JointEvaluation) -> dict[str, Any]:
    """A JSON-able form of an evaluation, stored with its trial (:func:`_decode_evaluation`)."""
    if isinstance(ev, JointEvaluation):
        return {"params": ev.params, "names": list(ev.names), "fires": [_encode_evaluation(f) for f in ev.fires]}
    return {
        "params": ev.params,
        "objective": ev.objective,
        "overlap": list(ev.overlap),
        "arrival": list(ev.arrival),
        "reached_edge_s": ev.reached_edge_s,
    }


def _decode_evaluation(data: Mapping[str, Any]) -> Any:
    """The evaluation stored by :func:`_encode_evaluation`."""
    if "names" in data:
        return JointEvaluation(
            dict(data["params"]), tuple(data["names"]), tuple(_decode_evaluation(f) for f in data["fires"])
        )
    return Evaluation(
        dict(data["params"]),
        data["objective"],
        tuple(data["overlap"]),
        tuple(data["arrival"]),
        data["reached_edge_s"],
    )


def _best[E: (Evaluation, JointEvaluation)](trials: Sequence[E]) -> E:
    """The scored trial with the lowest objective (the first of equal ones)."""
    return min(
        (t for t in trials if t.objective is not None),
        key=lambda t: t.objective if t.objective is not None else math.inf,
    )


# ----------------------------------------------------------------------------- joint study over several fires


@dataclass(frozen=True)
class StudyFire:
    """One fire of a joint study: its scenario, what it is compared with and its grid.

    Attributes:
        name: Name of the fire in the outputs (the region for a real fire).
        config: Scenario; ignition time and ``duration_s`` are the target's window. Only
            data-derived inputs differ between fires; the searched parameters are shared.
        target: The observed fire.
        grid: Starting grid; None builds it from ``config.grid`` once per study.
        final_perimeter: True if the target's mask is a final perimeter (:func:`observed_target`).
    """

    name: str
    config: ScenarioConfig
    target: Target
    grid: Grid | None = None
    final_perimeter: bool = False


@dataclass(frozen=True)
class JointEvaluation:
    """The joint objective of one parameter set over several fires.

    Attributes:
        params: The shared rule parameters.
        names: Names of the fires, in study order.
        fires: Each fire's :class:`Evaluation`, in order. Once a fire is rejected by the edge
            rule the later fires are not run, so this may be shorter than ``names``.

    The objective is the mean over fires of each fire's objective (weights times terms averaged
    over the seeds, :func:`evaluate`), so every fire counts equally whatever its size or window;
    None if any fire was rejected.
    """

    params: dict[str, float]
    names: tuple[str, ...]
    fires: tuple[Evaluation, ...]

    @property
    def rejected(self) -> bool:
        """True if a run of any fire reached the grid edge."""
        return any(f.rejected for f in self.fires)

    @property
    def rejected_by(self) -> str | None:
        """Name of the fire whose run reached the edge, None if none did."""
        return next((n for n, f in zip(self.names, self.fires, strict=False) if f.rejected), None)

    @property
    def reached_edge_s(self) -> float | None:
        """Edge time, s, of the rejecting fire's run (None if no run reached the edge)."""
        return next((f.reached_edge_s for f in self.fires if f.rejected), None)

    @property
    def objective(self) -> float | None:
        """Mean of the fires' objectives (dimensionless); None if rejected."""
        if self.rejected or len(self.fires) != len(self.names):
            return None
        return float(np.mean([f.objective for f in self.fires]))

    @property
    def overlap(self) -> tuple[float, ...]:
        """Per fire, ``1 - J`` averaged over the seeds (dimensionless), for the fires scored."""
        return tuple(float(np.mean(f.overlap)) for f in self.fires if not f.rejected)

    @property
    def arrival(self) -> tuple[float, ...]:
        """Per fire, the normalized arrival error averaged over the seeds (dimensionless)."""
        return tuple(float(np.mean(f.arrival)) for f in self.fires if not f.rejected)

    def per_fire(self) -> dict[str, Evaluation]:
        """Fire name -> its evaluation, for the fires run."""
        return dict(zip(self.names, self.fires, strict=False))


def evaluate_joint(
    fires: Sequence[StudyFire],
    params: Mapping[str, float],
    seeds: Sequence[int],
    weights: tuple[float, float],
) -> JointEvaluation:
    """Score one shared parameter set on every fire (:func:`evaluate` per fire, same seeds).

    The fires are run in order; the first fire rejected by the edge rule rejects the set and
    the remaining fires are not run.
    """
    if not fires:
        raise ValueError("need at least one fire")
    names = tuple(f.name for f in fires)
    if len(set(names)) != len(names):
        raise ValueError(f"fire names must be distinct, got {names}")
    out: list[Evaluation] = []
    for fire in fires:
        ev = evaluate(fire.config, params, fire.target, seeds, weights, grid=fire.grid)
        out.append(ev)
        if ev.rejected:
            break
    return JointEvaluation(dict(params), names, tuple(out))


def surface_points(
    center: Mapping[str, float], space: Mapping[str, ParameterBound], steps: Sequence[float]
) -> list[dict[str, float]]:
    """The grid ``center * (1 + step)`` of every parameter of ``space``, clipped to its bounds.

    Every combination, duplicates from clipping removed (``len(steps) ** n`` points at most; a
    line for one parameter).
    """
    axes = []
    for name in space:
        b = space[name]
        axes.append(sorted({min(max(center[name] * (1.0 + s), b.low), b.high) for s in steps}))
    return [dict(zip(space, values, strict=True)) for values in itertools.product(*axes)]


def joint_objective_surface(
    fires: Sequence[StudyFire],
    center: Mapping[str, float],
    space: Mapping[str, ParameterBound],
    steps: Sequence[float],
    seeds: Sequence[int],
    weights: tuple[float, float],
) -> list[JointEvaluation]:
    """:func:`objective_surface` for a joint study: every point scored on every fire."""
    fires = _with_grids(fires)
    return [evaluate_joint(fires, p, seeds, weights) for p in surface_points(center, space, steps)]


def _with_grids(fires: Sequence[StudyFire]) -> list[StudyFire]:
    """``fires`` with every grid built (once)."""
    return [f if f.grid is not None else dataclasses.replace(f, grid=build_grid(f.config.grid)) for f in fires]


@dataclass(frozen=True)
class JointStudyResult:
    """Outcome of :func:`run_joint_study`.

    Attributes:
        best: Evaluation of the best scored trial.
        trials: Every trial in order; rejected ones have ``objective`` None.
        seeds: The fixed run seeds (the same on every fire).
        sampler_seed: Seed of the TPE sampler.
    """

    best: JointEvaluation
    trials: tuple[JointEvaluation, ...]
    seeds: tuple[int, ...]
    sampler_seed: int

    @property
    def n_rejected(self) -> int:
        """Trials rejected by the edge rule on any fire."""
        return sum(t.rejected for t in self.trials)

    @property
    def rejected_by(self) -> dict[str, int]:
        """Fire name -> trials it rejected."""
        out: dict[str, int] = {}
        for t in self.trials:
            if t.rejected_by is not None:
                out[t.rejected_by] = out.get(t.rejected_by, 0) + 1
        return out


def run_joint_study(
    fires: Sequence[StudyFire],
    space: Mapping[str, ParameterBound],
    *,
    n_trials: int,
    seeds: Sequence[int],
    weights: tuple[float, float],
    sampler_seed: int,
    storage: str | None = None,
    study_name: str | None = None,
    progress: Callable[[int, JointEvaluation], None] | None = None,
) -> JointStudyResult:
    """Fit one set of shared parameters to several fires (the TPE study of :func:`run_study`).

    The parameters in ``space`` are the same on every fire; each fire keeps its own scenario
    (grid, weather, ignition, window), which only data set. A trial's objective is the mean over
    the fires of each fire's objective (:class:`JointEvaluation`); a trial in which a run of any
    fire reaches the grid edge is rejected. With one fire the trials, their objectives and the
    best parameters are those of :func:`run_study` on that fire.

    Args:
        fires: The fires, each with its target and window.
        space: Bounds of the searched parameters (rule keyword arguments); held parameters must
            already be in each fire's ``config.spread.params`` (:func:`with_params`).
        n_trials: Trials to run (>= 1).
        seeds: Fixed run seeds, the same for every fire and trial.
        weights: ``(w_overlap, w_arrival)``, dimensionless.
        sampler_seed: Seed of the TPE sampler.
        storage: Optuna storage URL; None keeps the study in memory.
        study_name: Name of the study in ``storage``.
        progress: Called after every trial with its number and evaluation.

    Raises:
        ImportError: optuna is not installed.
        RuntimeError: Every trial was rejected by the edge rule.
    """
    built = _with_grids(fires)
    if not built:
        raise ValueError("need at least one fire")
    trials = _optimize(
        lambda params: evaluate_joint(built, params, seeds, weights),
        space,
        n_trials=n_trials,
        sampler_seed=sampler_seed,
        storage=storage,
        study_name=study_name,
        progress=progress,
        setup=_setup(
            [(f.config, f.target) for f in built], space, seeds, weights, sampler_seed, [f.name for f in built]
        ),
    )
    return JointStudyResult(_best(trials), tuple(trials), tuple(int(s) for s in seeds), sampler_seed)


# ----------------------------------------------------------------------------- configs/calibrated.yaml


class FireScore(_Strict):
    """One fire's objective and terms (seed means, dimensionless; None: rejected or not run)."""

    objective: float | None
    overlap: float | None
    arrival: float | None


class SurfacePoint(_Strict):
    """One point of the objective surface around the optimum (None: rejected by the edge rule).

    For a joint study ``objective`` is the mean over the fires, ``overlap`` and ``arrival`` the
    means of the fires' terms, and ``fires`` each fire's own (absent in single-fire records
    written before WP 3.5).
    """

    params: dict[str, float]
    objective: float | None
    overlap: float | None
    arrival: float | None
    fires: dict[str, FireScore] | None = None


class FitFire(_Strict):
    """A fire a calibration was fitted on, and its terms at the best parameters."""

    name: str
    target: str
    window_hours: float
    ignition_s: float
    observed_cells: int
    n_detections: int
    final_perimeter: bool
    objective: float
    overlap: float
    arrival: float
    n_rejected: int


class CalibrationProvenance(_Strict):
    """How a calibrated parameter set was produced.

    ``target``, ``window_hours`` and ``ignition_s`` describe the single fire of a one-fire study;
    for a joint study ``target`` names every fire and the other two are None, and
    ``observed_cells``, ``n_detections`` are sums and ``objective``, ``overlap``, ``arrival``
    means over the fires. The fields added by WP 3.5 default to empty, so earlier records load:
    ``fitted_on`` (the regions, or target descriptions, the parameters were fitted on),
    ``wind`` (the wind input, :data:`WindMode`), ``fixed`` (parameters held, with their sources)
    and ``fires`` (per fire: window and terms at the best parameters).
    """

    target: str
    rule: str
    window_hours: float | None
    ignition_s: float | None
    observed_cells: int
    n_detections: int
    seeds: list[int]
    sampler_seed: int
    n_trials: int
    n_rejected: int
    objective: float
    overlap: float
    arrival: float
    weights: dict[str, float]
    bounds: dict[str, ParameterBound]
    surface: list[SurfacePoint]
    git_commit: str | None
    package_version: str
    created_utc: dt.datetime
    command: str
    fitted_on: list[str] = Field(default_factory=list)
    wind: WindMode | None = None
    fixed: dict[str, FixedParameter] = Field(default_factory=dict)
    fires: list[FitFire] = Field(default_factory=list)


class CalibratedParams(_Strict):
    """Contents of ``configs/calibrated.yaml``: rule parameters and how they were obtained.

    ``status`` is ``"placeholder"`` (neutral values, produced by no study), ``"calibrated"``
    (a study on a real fire) or ``"synthetic"`` (a study on a synthetic observed fire, a test of
    the method). Only a placeholder may lack ``provenance``.
    """

    status: Literal["placeholder", "calibrated", "synthetic"]
    source: Annotated[str, Field(min_length=1)]
    rule: Annotated[str, Field(min_length=1)]
    params: dict[str, float]
    fixed: dict[str, float] = Field(default_factory=dict)
    provenance: CalibrationProvenance | None = None

    @model_validator(mode="after")
    def _check(self) -> CalibratedParams:
        if (self.status == "placeholder") != (self.provenance is None):
            raise ValueError("a placeholder has no provenance, and a study result must have one")
        both = sorted(set(self.params) & set(self.fixed))
        if both:
            raise ValueError(f"{both} are both fitted and fixed")
        return self

    @property
    def all_params(self) -> dict[str, float]:
        """The fixed and the fitted parameters together (what :meth:`apply` sets)."""
        return {**self.fixed, **self.params}

    @property
    def fitted_on(self) -> list[str]:
        """Regions (or target descriptions) the parameters were fitted on; empty for a placeholder.

        Records written before WP 3.5 have no list; their single target is returned.
        """
        p = self.provenance
        if p is None:
            return []
        if p.fitted_on:
            return list(p.fitted_on)
        match = re.match(r"region (\S+?),", p.target)
        return [match.group(1) if match else p.target]

    def apply(self, config: ScenarioConfig) -> ScenarioConfig:
        """``config`` with these parameters, fixed and fitted, in ``spread.params``.

        Raises:
            ValueError: ``config`` uses another spread rule.
        """
        if config.spread.rule != self.rule:
            raise ValueError(f"these parameters are for rule {self.rule!r}, the scenario uses {config.spread.rule!r}")
        return with_params(config, self.all_params)


def load_calibrated(path: str | Path | None = None) -> CalibratedParams:
    """Read ``configs/calibrated.yaml`` (or ``path``)."""
    return load_yaml(configs_dir() / "calibrated.yaml" if path is None else path, CalibratedParams)


def calibrated_params(
    config: ScenarioConfig,
    target: Target,
    study: StudyResult,
    surface: Sequence[Evaluation],
    space: Mapping[str, ParameterBound],
    weights: tuple[float, float],
    *,
    status: Literal["calibrated", "synthetic"],
    command: str,
    fixed: Mapping[str, FixedParameter] | None = None,
) -> CalibratedParams:
    """The record of a finished study, ready for :func:`write_calibrated`.

    ``fixed`` are the parameters held during the study (already in ``config.spread.params``);
    they are recorded with their sources and applied by :meth:`CalibratedParams.apply`.
    """
    fixed = dict(fixed or {})
    best = study.best
    assert best.objective is not None
    points = [
        SurfacePoint(
            params=p.params,
            objective=p.objective,
            overlap=None if p.rejected else float(np.mean(p.overlap)),
            arrival=None if p.rejected else float(np.mean(p.arrival)),
        )
        for p in surface
    ]
    code = model_provenance(config)
    provenance = CalibrationProvenance(
        target=target.description,
        rule=config.spread.rule,
        window_hours=target.window_s / 3600.0,
        ignition_s=target.ignition_s,
        observed_cells=int(np.count_nonzero(target.observed)),
        n_detections=len(target.detections),
        seeds=list(study.seeds),
        sampler_seed=study.sampler_seed,
        n_trials=len(study.trials),
        n_rejected=study.n_rejected,
        objective=best.objective,
        overlap=float(np.mean(best.overlap)),
        arrival=float(np.mean(best.arrival)),
        weights={"overlap": weights[0], "arrival": weights[1]},
        bounds=dict(space),
        surface=points,
        git_commit=code["git_commit"],
        package_version=__version__,
        created_utc=dt.datetime.now(dt.UTC),
        command=command,
        fixed=fixed,
    )
    source = (
        f"WP 3.1 study on {target.description}: {len(study.trials)} trials x {len(study.seeds)} seeds"
        if status == "calibrated"
        else f"SYNTHETIC - a test of the method, not a calibration of the model: {target.description}"
    )
    return CalibratedParams(
        status=status,
        source=source,
        rule=config.spread.rule,
        params=dict(best.params),
        fixed={k: v.value for k, v in fixed.items()},
        provenance=provenance,
    )


def _score(ev: Evaluation | None) -> FireScore:
    if ev is None or ev.objective is None:
        return FireScore(objective=None, overlap=None, arrival=None)
    return FireScore(objective=ev.objective, overlap=float(np.mean(ev.overlap)), arrival=float(np.mean(ev.arrival)))


def joint_calibrated_params(
    fires: Sequence[StudyFire],
    study: JointStudyResult,
    surface: Sequence[JointEvaluation],
    space: Mapping[str, ParameterBound],
    weights: tuple[float, float],
    *,
    status: Literal["calibrated", "synthetic"],
    command: str,
    fixed: Mapping[str, FixedParameter] | None = None,
    wind: WindMode | None = None,
) -> CalibratedParams:
    """The record of a finished joint study (:func:`run_joint_study`), ready for :func:`write_calibrated`.

    ``provenance.fitted_on`` names the fires (for a real fire, its region), ``provenance.fires``
    holds each fire's window, observations and terms at the best parameters, and every surface
    point its per-fire scores. With one fire the top-level fields are those of
    :func:`calibrated_params`, so a single-fire record reads as before.

    Args:
        fires: The fires of the study, in its order.
        study: The finished study.
        surface: The objective surface around the optimum (may be empty).
        space: Bounds of the searched parameters.
        weights: ``(w_overlap, w_arrival)``, dimensionless.
        status: ``"calibrated"`` (real fires) or ``"synthetic"``.
        command: The command that ran the study.
        fixed: Parameters held during the study, with their sources.
        wind: Wind input of the real fires (:data:`WindMode`); None for synthetic fires.
    """
    fixed = dict(fixed or {})
    best = study.best
    objective = best.objective
    assert objective is not None
    names = [f.name for f in fires]
    per_best = best.per_fire()
    fit_fires = []
    for f in fires:
        ev = per_best[f.name]
        assert ev.objective is not None
        fit_fires.append(
            FitFire(
                name=f.name,
                target=f.target.description,
                window_hours=f.target.window_s / 3600.0,
                ignition_s=f.target.ignition_s,
                observed_cells=int(np.count_nonzero(f.target.observed)),
                n_detections=len(f.target.detections),
                final_perimeter=f.final_perimeter,
                objective=ev.objective,
                overlap=float(np.mean(ev.overlap)),
                arrival=float(np.mean(ev.arrival)),
                n_rejected=study.rejected_by.get(f.name, 0),
            )
        )
    points = [
        SurfacePoint(
            params=p.params,
            objective=p.objective,
            overlap=None if p.objective is None else float(np.mean(p.overlap)),
            arrival=None if p.objective is None else float(np.mean(p.arrival)),
            fires={n: _score(p.per_fire().get(n)) for n in names},
        )
        for p in surface
    ]
    single = len(fires) == 1
    description = fires[0].target.description if single else "joint: " + "; ".join(f.target.description for f in fires)
    config = fires[0].config
    code = model_provenance(config)
    provenance = CalibrationProvenance(
        target=description,
        rule=config.spread.rule,
        window_hours=fit_fires[0].window_hours if single else None,
        ignition_s=fit_fires[0].ignition_s if single else None,
        observed_cells=sum(f.observed_cells for f in fit_fires),
        n_detections=sum(f.n_detections for f in fit_fires),
        seeds=list(study.seeds),
        sampler_seed=study.sampler_seed,
        n_trials=len(study.trials),
        n_rejected=study.n_rejected,
        objective=objective,
        overlap=float(np.mean(best.overlap)),
        arrival=float(np.mean(best.arrival)),
        weights={"overlap": weights[0], "arrival": weights[1]},
        bounds=dict(space),
        surface=points,
        git_commit=code["git_commit"],
        package_version=__version__,
        created_utc=dt.datetime.now(dt.UTC),
        command=command,
        fitted_on=names,
        wind=wind,
        fixed=fixed,
        fires=fit_fires,
    )
    what = description if single else f"{len(fires)} fires, shared parameters ({description})"
    source = (
        f"{'single-fire' if single else 'WP 3.5 joint'} study on {what}: "
        f"{len(study.trials)} trials x {len(study.seeds)} seeds"
        if status == "calibrated"
        else f"SYNTHETIC - a test of the method, not a calibration of the model: {what}"
    )
    return CalibratedParams(
        status=status,
        source=source,
        rule=config.spread.rule,
        params=dict(best.params),
        fixed={k: v.value for k, v in fixed.items()},
        provenance=provenance,
    )


def write_calibrated(record: CalibratedParams, path: str | Path) -> None:
    """Write ``record`` as YAML (round-trips through :func:`load_calibrated`)."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    dump_yaml(record, path)
