# wildfire-sim

APC 524 final project: a cellular-automaton (CA) wildfire spread model whose ignition
probabilities come from a physical rate of spread, calibrated and validated on two real
California fires with Monte Carlo ensembles.

* [GitHub](https://github.com/RicheyLi/APC_524_Final) | [Documentation](https://richeyli.github.io/APC_524_Final/)
* Richey Li, Oscar Ansted, and Sunny Lin, Princeton University
* MIT License

## What it does

* 30 m grid with static (fuel, terrain, land use, assets), weather, state and control (fireline, retardant) layers.
* Swappable spread rules behind one interface: constant rate, Alexandridis et al. (2008), Rothermel.
* Cell-to-cell crossing times drawn from a gamma distribution with mean `d / R`, so the front moves at the physical rate of spread and results do not depend on the time step.
* Roads, streams and constructed lines that hold or are breached depending on fire intensity and width (Wilson 1988).
* Ensembles of seeded runs with perturbed inputs, reported as burn-probability maps and metrics with confidence intervals.
* Optuna calibration of the rate-of-spread multiplier jointly on the 2024 Lake Fire (Santa Barbara County, CA) and the 2020 Silverado Fire (Orange County, CA), with a leave-one-out transfer test between them.

The [documentation site](https://richeyli.github.io/APC_524_Final/) covers installation, usage,
the model, running on real fires and the validation results. For contributors,
[docs/plan.md](docs/plan.md) holds the full model design, milestones and work packages, and
`docs/` the study reports (calibration, validation, lattice, sensitivity, performance).

## Installation

```sh
git clone https://github.com/RicheyLi/APC_524_Final.git
cd APC_524_Final
uv sync                 # core + dev tools
uv sync --extra all     # + numba, geospatial stack, pyrothermel, optuna
```

## Usage

Start with the example script. It simulates a wind-driven grass fire in under a minute and writes
an animation (`fire.gif`), an arrival-time map and a burn-probability map to `runs/basic_fire/`:

```sh
uv run python examples/basic_fire.py
```

`examples/mixed_landscape.py` is a larger one: a 30-hour fire through grass, shrub, timber and a town,
around water, rock and roads, under changing wind and fuel moisture.

The same model runs from the command line on any scenario file. Run from the
repository root; outputs go to `runs/` unless you pass `--out`.

```sh
uv run wildfire-sim --help
uv run wildfire-sim validate configs/scenarios/flat_no_wind.yaml
uv run wildfire-sim run configs/scenarios/steady_wind.yaml --seed 1 --out runs/wind --gif
uv run wildfire-sim ensemble configs/scenarios/steady_wind.yaml --n 20 --workers 2
uv run wildfire-sim plot runs/wind
```

`run` writes the final grid, arrival times, an event log, a summary, provenance and maps;
`ensemble` writes a burn-probability map and burned-area statistics; `plot` redraws the
figures of a saved run or ensemble. See [docs/usage.md](docs/usage.md) for every option,
the output files and the Python API.

## Assumptions and data

* **Asset value.** Every building is worth 400,000 USD (a team assumption, `configs/costs.yaml`);
  a cell's asset value is the number of OpenStreetMap buildings in it times that figure.
  Burned wildland carries no dollar value.
* **Data sources.** LANDFIRE (fuels and canopy), USGS 3DEP (elevation), NOAA HRRR (hourly
  weather), gridMET (fuel moisture; daily weather as an alternative) and OpenStreetMap (roads,
  water, buildings). Map data (c) OpenStreetMap contributors, available
  under the [Open Database Licence](https://www.openstreetmap.org/copyright).

## Development

```sh
just check   # ruff format/lint, ty type-check, pytest
just test
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for the branch/PR workflow and the rules every work
package follows.

## Credits

Built from the [audreyfeldroy/cookiecutter-pypackage](https://github.com/audreyfeldroy/cookiecutter-pypackage) template.
