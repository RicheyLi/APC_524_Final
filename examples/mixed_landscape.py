"""Burn a synthetic landscape that has every cell type the model knows, through a day and a half of changing weather.

Needs only the core install (``uv sync``): no downloads and no optional extras. Run it from the
repository root::

    uv run python examples/mixed_landscape.py

The landscape (:func:`build_landscape`) is 4.8 km x 7.2 km of 30 m cells: grass, grass-shrub, chaparral
and timber on hilly ground, with a river and a lake, a highway, a rock outcrop, a town, and three
narrow breaks (a stream, a dirt track and a county road). The weather, the spread rule and the ignition are in
``configs/scenarios/mixed_landscape.yaml``. Both are invented for illustration, not measured.

The scenario loads its grid from ``data/cache/mixed_landscape/grid.npz``, which this script writes, so
after one run of the script ``wildfire-sim run configs/scenarios/mixed_landscape.yaml`` works too
(``--grid-only`` writes the grid and stops). Writes to ``runs/mixed_landscape/`` (change it with ``--out``):

* ``landscape.png``: fuels, barriers, breaks and elevation before the fire
* ``weather.png``: wind, humidity, dead fuel moisture and burned area against time
* ``progression.png``: the fire at six times
* ``summary_by_type.csv``: how much of each cell type burned
* the files of ``wildfire-sim run --gif``, among them ``final.png``, ``arrival.png`` and ``fire.gif``
"""

from __future__ import annotations

import argparse
import csv
import itertools
from datetime import timedelta, timezone
from pathlib import Path

import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.figure import Figure
from matplotlib.patches import Patch

from wildfire_sim import io, sim, viz
from wildfire_sim.config import CachedGridConfig, ScenarioConfig, configs_dir, load_costs, load_scenario
from wildfire_sim.data.osm import close_diagonal_gaps
from wildfire_sim.data.terrain import aspect_float32, slope_aspect
from wildfire_sim.grid import Grid
from wildfire_sim.types import BoolArray, FloatArray, LandUse
from wildfire_sim.urban import load_urban_model

SCENARIO = Path(__file__).resolve().parents[1] / "configs" / "scenarios" / "mixed_landscape.yaml"

SHAPE = (160, 240)
DX_M = 30.0
GRASS, GRASS_SHRUB, CHAPARRAL, TIMBER = 102, 122, 145, 188  # Scott & Burgan GR2, GS2, SH5, TL8
TRACK_M, STREAM_M, COUNTY_ROAD_M = 3.0, 2.0, 8.0  # the track, stream and tertiary widths of configs/osm.yaml
BUILDINGS_PER_URBAN_CELL = 1
LOCAL_TIME = timezone(timedelta(hours=-7))  # the offset of the scenario's start_time_utc

# name, colour; a cell's type is its index in this list
CELL_TYPES = [
    ("Grass (GR2)", "#E3D26F"),
    ("Grass-shrub (GS2)", "#B5B35C"),
    ("Chaparral (SH5)", "#A6761D"),
    ("Timber (TL8)", "#1B7837"),
    ("Urban", viz.CATEGORY_COLOURS[viz.DisplayClass.URBAN]),
    ("Water", viz.CATEGORY_COLOURS[viz.DisplayClass.WATER]),
    ("Highway", "#555555"),
    ("Rock", viz.CATEGORY_COLOURS[viz.DisplayClass.OTHER_UNBURNABLE]),
]


# ----------------------------------------------------------------------------- landscape


def _hill(row: float, col: float, height: float, r_row: float, r_col: float) -> FloatArray:
    """A Gaussian hill, m, centred on ``(row, col)`` with radii in cells."""
    rows, cols = np.mgrid[0 : SHAPE[0], 0 : SHAPE[1]]
    return height * np.exp(-(((rows - row) / r_row) ** 2) - ((cols - col) / r_col) ** 2)


def _line(points: list[tuple[int, int]], width: int = 1) -> BoolArray:
    """Cells of a polyline through ``(row, col)`` points, without corner gaps a fire could slip through."""
    cells = np.zeros(SHAPE)
    for (r0, c0), (r1, c1) in itertools.pairwise(points):
        n = max(abs(r1 - r0), abs(c1 - c0)) + 1
        rows, cols = np.linspace(r0, r1, n).round().astype(int), np.linspace(c0, c1, n).round().astype(int)
        for k in range(width):
            # widen across the line's main direction
            dr, dc = (0, k) if abs(r1 - r0) >= abs(c1 - c0) else (k, 0)
            cells[np.clip(rows + dr, 0, SHAPE[0] - 1), np.clip(cols + dc, 0, SHAPE[1] - 1)] = 1.0
    return close_diagonal_gaps(cells) > 0


def build_landscape() -> Grid:
    """The 160 x 240 cell landscape of the example (deterministic, 30 m cells)."""
    grid = Grid.empty(SHAPE, DX_M)
    rows, cols = np.mgrid[0 : SHAPE[0], 0 : SHAPE[1]]

    # Terrain: rolling grassland in the west, a ridge east of the river, timbered high ground in the north.
    ridge = _hill(70, 142, 260.0, 42, 16)
    north = _hill(12, 75, 180.0, 28, 40) + _hill(0, 205, 200.0, 30, 40)
    rolling = 12.0 * np.sin(rows / 11.0) * np.cos(cols / 14.0)
    grid.elevation[:] = 300.0 + ridge + north + rolling
    slope, aspect = slope_aspect(grid.elevation, DX_M)
    grid.slope[:] = slope
    grid.aspect[:] = aspect_float32(aspect)

    # Vegetation follows the terrain.
    grid.fuel_model[:] = GRASS
    grid.fuel_model[ridge > 25.0] = GRASS_SHRUB
    grid.fuel_model[ridge > 80.0] = CHAPARRAL
    timber = (north > 40.0) & (ridge <= 80.0)
    grid.fuel_model[timber] = TIMBER
    grid.canopy_cover[timber] = 0.6

    # Narrow breaks keep their fuel and hold or are crossed by the breach model.
    track = _line([(0, 64), (60, 58), (110, 66), (136, 64)])
    stream = _line([(88, 108), (112, 114), (136, 110)])
    county_road = _line([(138, 176), (110, 180), (82, 186)])
    for cells, width_m in ((track, TRACK_M), (stream, STREAM_M), (county_road, COUNTY_ROAD_M)):
        grid.break_width_m[cells] = width_m

    # Town.
    town = (np.abs(rows - 72) <= 10) & (np.abs(cols - 186) <= 13)
    grid.land_use[town] = int(LandUse.URBAN)
    grid.fuel_model[town] = load_urban_model().surrogate_fuel_model
    grid.canopy_cover[town] = 0.0
    usd_per_building = load_costs(configs_dir() / "costs.yaml").usd_per_building.value
    grid.asset_value[town] = BUILDINGS_PER_URBAN_CELL * usd_per_building

    # Cells that cannot burn: rock, water, highway.
    rock = ((rows - 62) / 9.0) ** 2 + ((cols - 142) / 4.0) ** 2 < 1.0
    lake = ((rows - 78) / 12.0) ** 2 + ((cols - 108) / 9.0) ** 2 < 1.0
    river = _line([(0, 100), (25, 94), (50, 104), (70, 106)], width=3)
    highway = _line([(132, 0), (138, 120), (138, 180), (130, 239)], width=2)
    grid.land_use[lake | river] = int(LandUse.WATER)
    grid.land_use[highway] = int(LandUse.ROAD)
    unburnable = rock | lake | river | highway
    grid.fuel_model[unburnable] = 0
    grid.canopy_cover[unburnable] = 0.0
    grid.break_width_m[unburnable | town] = 0.0

    grid.metadata["source"] = "synthetic:examples/mixed_landscape.py"
    grid.apply_unburnable()
    grid.validate()
    return grid


def cell_types(grid: Grid) -> np.ndarray:
    """``(H, W)`` index into :data:`CELL_TYPES` of every cell."""
    types = np.full(grid.shape, 7, dtype=np.int8)  # rock, unless something below says otherwise
    for i, fuel in enumerate((GRASS, GRASS_SHRUB, CHAPARRAL, TIMBER)):
        types[grid.fuel_model == fuel] = i
    for i, land_use in ((4, LandUse.URBAN), (5, LandUse.WATER), (6, LandUse.ROAD)):
        types[grid.land_use == int(land_use)] = i
    return types


# ----------------------------------------------------------------------------- figures


def _extent_km(grid: Grid) -> tuple[float, float, float, float]:
    h, w = grid.shape
    return (0.0, w * grid.dx / 1000.0, 0.0, h * grid.dx / 1000.0)


def _xy_km(grid: Grid, row: np.ndarray | float, col: np.ndarray | float) -> tuple[np.ndarray, np.ndarray]:
    """Cell centres as km east and north of the south-west corner."""
    return (np.asarray(col) + 0.5) * grid.dx / 1000.0, (grid.shape[0] - np.asarray(row) - 0.5) * grid.dx / 1000.0


def landscape_figure(grid: Grid, ignition: tuple[int, int]) -> Figure:
    """Cell types, narrow breaks, elevation contours and the ignition point."""
    fig = viz.new_figure(11.0, 5.8)
    ax = fig.add_subplot()
    extent = _extent_km(grid)
    cmap = ListedColormap([colour for _, colour in CELL_TYPES])
    norm = BoundaryNorm(np.arange(len(CELL_TYPES) + 1) - 0.5, len(CELL_TYPES))
    ax.imshow(cell_types(grid), cmap=cmap, norm=norm, extent=extent, interpolation="nearest")
    xs, ys = _xy_km(grid, np.arange(grid.shape[0]), np.arange(grid.shape[1]))
    lines = ax.contour(
        xs, ys, grid.elevation, levels=np.arange(350, 601, 50), colors="black", linewidths=0.5, alpha=0.5
    )
    ax.clabel(lines, fmt="%d m", fontsize="x-small")
    handles = [Patch(facecolor=colour, edgecolor="#555555", label=name) for name, colour in CELL_TYPES]
    marks = []
    for label, width_m, colour in (
        ("Stream, 2 m", STREAM_M, "#56B4E9"),
        ("Dirt track, 3 m", TRACK_M, "#FFFFFF"),
        ("County road, 8 m", COUNTY_ROAD_M, "#000000"),
    ):
        x, y = _xy_km(grid, *np.nonzero(grid.break_width_m == width_m))
        marks += ax.plot(x, y, "s", markersize=2.2, color=colour, label=label)
    x, y = _xy_km(grid, *ignition)
    marks += ax.plot(x, y, "*", markersize=16, color="#D55E00", markeredgecolor="black", label="Ignition")
    ax.legend(handles=[*handles, *marks], loc="upper left", bbox_to_anchor=(1.01, 1.0), facecolor="#CCCCCC")
    ax.set(title="Landscape before the fire", xlabel="Distance east (km)", ylabel="Distance north (km)")
    return fig


def weather_figure(cfg: ScenarioConfig, result: sim.RunResult) -> Figure:
    """The weather series and the burned area it produced, on one time axis."""
    points = cfg.weather.series
    end_h = cfg.duration_s / 3600.0
    hours = np.array([p.time_s / 3600.0 for p in points] + [end_h])

    def steps(values: list[float]) -> np.ndarray:
        return np.array([*values, values[-1]])

    fig = viz.new_figure(10.0, 8.5)
    wind_ax, humidity_ax, moisture_ax, area_ax = fig.subplots(4, 1, sharex=True)
    speed = np.array([p.wind_speed for p in points])
    wind_ax.step(hours, steps(speed.tolist()), where="post", color="#0072B2")
    middle = (hours[:-1] + hours[1:]) / 2.0
    toward = np.radians([p.wind_direction + 180.0 for p in points])
    wind_ax.quiver(middle, speed, np.sin(toward), np.cos(toward), scale=28, width=0.0035, pivot="middle", zorder=3)
    wind_ax.set(ylabel="10 m wind (m/s)", ylim=(-2, speed.max() + 4), title="Weather and fire growth")
    wind_ax.text(
        0.995,
        0.93,
        "arrows: direction the wind blows toward, north up",
        transform=wind_ax.transAxes,
        ha="right",
        va="top",
        fontsize="small",
    )
    humidity_ax.step(hours, 100 * steps([p.relative_humidity for p in points]), where="post", color="#009E73")
    humidity_ax.set(ylabel="Relative humidity (%)", ylim=(0, 100))
    moisture_ax.step(hours, 100 * steps([p.moisture_1h for p in points]), where="post", color="#CC79A7", label="1-h")
    moisture_ax.step(hours, 100 * steps([p.moisture_10h for p in points]), where="post", color="#E69F00", label="10-h")
    moisture_ax.axhline(15, color="black", linewidth=0.9, linestyle="--", label="extinction, GR2, GS2, SH5")
    moisture_ax.set(ylabel="Dead fuel moisture (%)", ylim=(0, None))
    moisture_ax.legend(loc="upper left", fontsize="small")

    arrival_h = np.sort(result.arrival_time[np.isfinite(result.arrival_time)]) / 3600.0
    area_ha = np.arange(1, arrival_h.size + 1) * result.grid.dx**2 / io.M2_PER_HA
    area_ax.plot(np.append(arrival_h, end_h), np.append(area_ha, area_ha[-1]), color="#D55E00")
    area_ax.set(ylabel="Burned area (ha)", ylim=(0, None), xlim=(0, end_h), xlabel="Hours since ignition")
    for ax in (wind_ax, humidity_ax, moisture_ax, area_ax):
        ax.grid(alpha=0.3)
    return fig


def progression_figure(cfg: ScenarioConfig, result: sim.RunResult, times_h: list[float]) -> Figure:
    """The burned area over the landscape at six times."""
    grid = result.grid
    fig = viz.new_figure(14.0, 7.4)
    axes = fig.subplots(2, 3, sharex=True, sharey=True)
    cmap = ListedColormap([colour for _, colour in CELL_TYPES])
    norm = BoundaryNorm(np.arange(len(CELL_TYPES) + 1) - 0.5, len(CELL_TYPES))
    series = cfg.weather.to_series()
    for ax, hour in zip(axes.flat, times_h, strict=True):
        ax.imshow(cell_types(grid), cmap=cmap, norm=norm, extent=_extent_km(grid), interpolation="nearest")
        age_h = hour - result.arrival_time / 3600.0
        burned = np.full((*grid.shape, 4), 0.0)
        burned[age_h >= 0] = (0.0, 0.0, 0.0, 0.85)
        burned[(age_h >= 0) & (age_h < 1.0)] = (0.835, 0.369, 0.0, 1.0)
        ax.imshow(burned, extent=_extent_km(grid), interpolation="nearest")
        weather = series.at(hour * 3600.0)
        toward = np.radians(weather.wind_to_bearing)
        ax.annotate(
            "",
            xy=(0.10 + 0.05 * np.sin(toward), 0.86 + 0.075 * np.cos(toward)),
            xytext=(0.10 - 0.05 * np.sin(toward), 0.86 - 0.075 * np.cos(toward)),
            xycoords="axes fraction",
            arrowprops={"arrowstyle": "-|>", "linewidth": 2.0, "color": "white"},
        )
        area_ha = np.count_nonzero(age_h >= 0) * grid.dx**2 / io.M2_PER_HA
        instant = cfg.time_at(hour * 3600.0)
        clock = "" if instant is None else f"{instant.astimezone(LOCAL_TIME):%H:%M}, "
        ax.set_title(f"{hour:g} h ({clock}wind {weather.wind_speed:g} m/s): {area_ha:,.0f} ha", fontsize="medium")
    handles = [Patch(facecolor=colour, edgecolor="#555555", label=name) for name, colour in CELL_TYPES]
    handles += [Patch(facecolor="#D55E00", label="Burned in the last hour"), Patch(facecolor="#262626", label="Burned")]
    fig.legend(handles=handles, loc="outside lower center", ncols=5)
    for ax in axes[-1]:
        ax.set_xlabel("Distance east (km)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Distance north (km)")
    return fig


# ----------------------------------------------------------------------------- run


def burned_by_type(result: sim.RunResult) -> list[tuple[str, int, int]]:
    """``(cell type, cells, burned cells)`` for every type."""
    types = cell_types(result.grid)
    return [
        (name, int(np.count_nonzero(types == i)), int(np.count_nonzero(result.burned_mask[types == i])))
        for i, (name, _) in enumerate(CELL_TYPES)
    ]


def main(argv: list[str] | None = None) -> None:
    """Run the example; ``argv`` defaults to the command line."""
    parser = argparse.ArgumentParser(description="Burn a mixed landscape through changing weather.")
    parser.add_argument("--out", type=Path, default=Path("runs/mixed_landscape"), help="output directory")
    parser.add_argument("--seed", type=int, default=None, help="random seed (default: the scenario's)")
    parser.add_argument("--grid-only", action="store_true", help="write the scenario's grid file and stop")
    args = parser.parse_args(argv)

    cfg = load_scenario(SCENARIO)
    if not isinstance(cfg.grid, CachedGridConfig):
        parser.error(f"{SCENARIO} must load its grid from a file (grid.kind: cached)")
    landscape = build_landscape()
    cfg.grid.path.parent.mkdir(parents=True, exist_ok=True)
    landscape.save(cfg.grid.path)
    print(f"Landscape written to {cfg.grid.path}")
    if args.grid_only:
        return

    seed = cfg.seed if args.seed is None else args.seed
    cfg = cfg.model_copy(update={"seed": seed})
    result = sim.run(cfg)

    io.prepare_output_dir(args.out, force=True, owned=io.RUN_OUTPUTS)
    summary = io.write_run(result, cfg, args.out, gif=True, frames=72)
    viz.save_figure(landscape_figure(landscape, cfg.ignition.cells[0]), args.out / "landscape.png")
    viz.save_figure(weather_figure(cfg, result), args.out / "weather.png")
    hours = cfg.duration_s / 3600.0
    viz.save_figure(progression_figure(cfg, result, [3, 6, 8, 12, 25, hours]), args.out / "progression.png")

    print(f"{summary['burned_area_ha']:,.0f} ha burned in {hours:g} h")
    with (args.out / "summary_by_type.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["cell_type", "cells", "burned_cells", "burned_fraction"])
        for name, cells, burned in burned_by_type(result):
            writer.writerow([name, cells, burned, f"{burned / cells:.4f}"])
            print(f"  {name:<18} {burned:>6,} of {cells:>6,} cells burned ({burned / cells:.0%})")
    print(f"  breaks crossed at {result.provenance['breaks']['breaches']} cells")
    if summary["reached_edge_s"] is not None:
        print(f"  the fire reached the grid edge at {summary['reached_edge_s'] / 3600.0:.1f} h: lower bound after that")
    print(f"Figures written to {args.out}")


if __name__ == "__main__":
    main()
