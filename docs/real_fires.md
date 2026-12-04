# Real fires

The data pipeline builds a model grid for a past US fire from public data, runs the model on
it from the recorded ignition, and compares the result with what was observed. Two fires are
set up: the 2024 Lake Fire (`lake_2024`, Santa Barbara County, CA) and the 2020 Silverado Fire
(`silverado_2020`, Orange County, CA).

## What you need

- The `geo` extra for downloads, and `fast` for the compiled engine (strongly recommended on
  real grids); `opt` only to calibrate:

  ```sh
  uv sync --extra fast --extra geo --extra opt
  ```

  Repeat the extras on every `uv run` (for example `uv run --extra fast --extra geo ...`), or
  `uv` removes them again.

- **A LANDFIRE e-mail address.** The LANDFIRE Product Service asks for one with every job; no
  account is needed. It is read from the environment and never written to disk:

  ```sh
  export WILDFIRE_SIM_LANDFIRE_EMAIL="you@example.edu"
  ```

- **A NASA Earthdata token**, only for the satellite fire detections used in comparisons.
  Create a free account at <https://urs.earthdata.nasa.gov>, then *Profile*, *Generate Token*
  (valid 60 days), and either export it as `EARTHDATA_TOKEN` or save it in
  `data/.earthdata_token` (git-ignored). Never commit a token; if one is pushed, revoke it.

## Build a region

```sh
uv run --extra fast --extra geo python scripts/download_data.py lake_2024 --observations
```

This downloads, for the fire's final perimeter plus a 3 km buffer:

- fuels and canopy from LANDFIRE (the newest version that predates the fire, so the fuels do
  not already show its scar);
- elevation from USGS 3DEP, from which slope and aspect are computed;
- roads, waterways, water bodies and buildings from OpenStreetMap;
- hourly wind, temperature, humidity and cloud cover from NOAA's HRRR analysis, with 100-h fuel
  moisture from gridMET;
- with `--observations`: the ignition point and time (IRWIN), the final perimeter (MTBS), daily
  perimeters where published (NIFC, from 2022 on) and VIIRS active-fire detections.

Everything is cached under `data/cache/` with a manifest of sources, versions and SHA-256
hashes; after the build nothing needs the network. `--verify` rebuilds the region from the
caches and checks that every file hash matches. The LANDFIRE job is queued by the service and is
usually the slowest step (15-30 minutes in all).

The region directory `data/cache/<region>/` holds `grid.npz` (the model grid), `weather.yaml`
(one weather point per hour at the grid centre), `wind_field.npz` (the hourly HRRR wind on its
3 km nodes, interpolated to every cell at run time), `canopy.npz` and `perimeter.geojson`.

### Another fire

Regions are defined in `configs/regions.yaml`. To add one, copy an entry and set the fire's MTBS
id and year, its IRWIN id, the ignition date, the LANDFIRE version (the newest one whose
disturbance years end before the fire; see `configs/landfire_versions.yaml`, which the build
checks), the start and length of the weather window and the weather source (`hrrr`, or
`gridmet` for fires before HRRR's archive). The grid must be in the US, and it is sized from the
perimeter, so a large fire makes a large grid.

## Run the model on a region

A quick look, uncalibrated, with a map written to `runs/demo_<region>.png` and the overlap with
the observed perimeter printed:

```sh
uv run --extra fast python scripts/demo_real_fire.py silverado_2020 --hours 12
```

With the calibrated parameters, from Python:

```python
from wildfire_sim import sim, viz
from wildfire_sim.calibration import load_calibrated, real_fire

record = load_calibrated("configs/calibrated_joint.yaml")  # ros_multiplier 0.374, lb_scale 1.0
fire = real_fire("silverado_2020", hours=6, wind="centroid")  # the wind input it was fitted with
config = record.apply(fire.config)  # a ScenarioConfig: edit it, save it, or run it
result = sim.run(config, seed=1)
print(f"{result.burned_mask.sum() * 0.09:.0f} ha burned")  # 30 m cells are 0.09 ha
viz.save_figure(viz.plot_arrival(result), "runs/silverado_arrival.png")
```

`real_fire` ignites the recorded cell at the recorded time and uses the region's grid and hourly
weather; `wind` is `"centroid"` (one HRRR series for the whole grid), `"field"` (the HRRR wind
interpolated to every cell) or `"ignition"` (the HRRR wind at the ignition cell). The resulting
config works with everything in [Usage](usage.md), including ensembles.

## Calibrate and validate

Calibration fits the Rothermel rule's `ros_multiplier` with Optuna, minimizing
`0.75 (1 - Jaccard) + 0.25 (VIIRS arrival-time error)` over the first two days of each fire
(`configs/calibration.yaml`). Regions named together are fitted jointly, with shared
parameters; `--leave-one-out` instead runs one study per region, fitted on all the others, for a
transfer test:

```sh
uv run --extra fast --extra opt --extra geo python scripts/calibrate.py lake_2024 silverado_2020 \
    --trials 30 --out runs/calibrated_mine.yaml
```

Validation runs a 200-member ensemble with the parameters of a calibrated file and scores it
against the observations (overlap with the perimeter, arrival time at VIIRS detections, burned
area, runs that reached the grid edge), writing tables and figures:

```sh
uv run --extra fast --extra geo python scripts/validate.py lake_2024 \
    --calibrated configs/calibrated_joint.yaml --workers 3 --out runs/validation
```

On the Lake Fire's grid (815 x 978 cells) one 48-hour run takes about half a minute with the
compiled engine, and each worker needs about 1.5 GB of memory. Both scripts take `--help`.

## Data sources and attribution

Downloaded data is never committed. If you publish results built from it, attribute the sources:

| Data | Source | Licence | Attribution |
| --- | --- | --- | --- |
| Fuels and canopy | [LANDFIRE](https://landfire.gov) | Public domain | LANDFIRE, U.S. Department of the Interior and U.S. Department of Agriculture |
| Elevation | USGS [3D Elevation Program](https://www.usgs.gov/3d-elevation-program) | Public domain | U.S. Geological Survey |
| Hourly weather | NOAA [HRRR](https://rapidrefresh.noaa.gov/hrrr/) on the NOAA Open Data archive | No restrictions | NOAA; Dowell et al. (2022), Weather and Forecasting 37, 1371-1395 |
| Daily weather, 100-h fuel moisture | [gridMET](https://www.climatologylab.org/gridmet.html) | CC BY 4.0 | Abatzoglou (2013), Int. J. Climatol. 33, 121-131 |
| Roads, water, buildings | [OpenStreetMap](https://www.openstreetmap.org) | [ODbL 1.0](https://www.openstreetmap.org/copyright) | (c) OpenStreetMap contributors |
| Final perimeters | [MTBS](https://www.mtbs.gov) | Public domain | Monitoring Trends in Burn Severity, USDA Forest Service and USGS |
| Ignition record, daily perimeters | National Interagency Fire Center (IRWIN, Operational Data Archive) | Public domain | National Interagency Fire Center |
| Active-fire detections | NASA VIIRS 375 m (VNP14IMG, VJ114IMG, VJ214IMG and their geolocation) | No restrictions | NASA LP DAAC and LAADS DAAC; cite the product DOIs, e.g. 10.5067/VIIRS/VNP14IMG.002 |

Asset values assume 400,000 USD per OpenStreetMap building (`configs/costs.yaml`), a team
assumption.
