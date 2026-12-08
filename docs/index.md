# wildfire-sim

A wildfire spread model for real US landscapes. Fire spreads cell by cell across a 30 m grid at
the rate of spread given by Rothermel's surface fire model, driven by public fuel, terrain,
weather and map data, and every forecast is an ensemble that reports burn probabilities with
confidence intervals.

- **Physical rate of spread.** Rothermel (1972) with the Albini (1976) revisions for the
  Scott & Burgan fuel models, checked against the BehavePlus engine; wind and slope combined as
  vectors; an elliptical fire shape (Anderson 1983).
- **Results independent of the time step**, with arrival times, fireline intensity and flame
  length for every cell.
- **Real data from a fire id.** LANDFIRE fuels, USGS elevation, NOAA HRRR hourly weather and
  OpenStreetMap roads, water and buildings, downloaded and cached with one command.
- **Roads, streams and fire lines** that hold or are crossed depending on the fire's
  intensity (Wilson 1988); towns that burn.
- **Calibrated and validated** on the 2024 Lake Fire and the 2020 Silverado Fire in California,
  against mapped perimeters and VIIRS satellite detections.

![Burn probability of the Lake Fire ensemble](img/validation/lake_2024_rothermel_wp35_joint_burn_probability.png)

## Quick start

```sh
git clone https://github.com/RicheyLi/APC_524_Final.git
cd APC_524_Final
uv sync
uv run wildfire-sim run configs/scenarios/steady_wind.yaml --seed 1 --gif
uv run wildfire-sim ensemble configs/scenarios/steady_wind.yaml --n 20 --workers 2
```

## Where to go next

| Page | For |
| --- | --- |
| [Installation](installation.md) | requirements and optional extras |
| [Usage](usage.md) | scenario files, the command line, outputs and the Python API |
| [The model](model.md) | what the model computes, its inputs and its limitations |
| [Real fires](real_fires.md) | building a real landscape, running, calibrating and validating on it |
| [Results](results.md) | how well the calibrated model reproduces the two validation fires |
| [API reference](api.md) | every public function and class |

The model covers surface fire only: no crown fire, spotting or suppression, and winds no finer
than the 3 km weather analysis. Read [the limitations](model.md#limitations) before using it to
predict a real fire.

## Documented functions

Fully documented functions in `wildfire_sim.spread.rothermel` (parameters, return values,
exceptions raised and usage examples):

- [`load_fuel_models`](api.md#wildfire_sim.spread.rothermel.load_fuel_models): read and validate the fuel model table
- [`fuel_bed`](api.md#wildfire_sim.spread.rothermel.fuel_bed): no-wind, no-slope Rothermel fuel bed values
- [`surface_fire`](api.md#wildfire_sim.spread.rothermel.surface_fire): head-fire spread rate, intensity, and flame length on a grid

Fully documented functions in `wildfire_sim.metrics` (parameters, return values, exceptions
raised and a usage example):

- [`jaccard`](api.md#wildfire_sim.metrics.jaccard): overlap of a simulated and an observed burned area
- [`consensus_mask`](api.md#wildfire_sim.metrics.consensus_mask): cells burned in enough of an ensemble's runs
- [`interval_error`](api.md#wildfire_sim.metrics.interval_error): error of a simulated arrival time against a satellite detection

Fully documented functions in `wildfire_sim.spread.ellipse` (parameters, return values,
exceptions raised and usage examples):

- [`twenty_foot_wind`](api.md#wildfire_sim.spread.ellipse.twenty_foot_wind): 20-ft wind from the 10 m wind of weather data
- [`length_to_breadth`](api.md#wildfire_sim.spread.ellipse.length_to_breadth): shape of the fire ellipse from the effective midflame wind
- [`eccentricity`](api.md#wildfire_sim.spread.ellipse.eccentricity): eccentricity of the fire ellipse from its length-to-breadth ratio

## Authors

wildfire-sim was written by Richey Li, Oscar Ansted and Sunny Lin (Princeton University, APC 524)
and is released under the MIT licence. The design notes, work plan and full study reports for
contributors are in the [repository](https://github.com/RicheyLi/APC_524_Final/tree/main/docs).
