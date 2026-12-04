# Validation (WP 3.3, WP 3.5)

How the calibrated model is tested against the two validation fires: which fires and why, what
the test can and cannot show, how the suppression of the real fires is kept out of the score,
the ensemble, the edge rule, each metric, the lattice cap, the comparison of the two spread rules,
and the exact commands that produce every table and figure. The design is in `docs/plan.md`
section 7; the code is `wildfire_sim.evaluation` and `scripts/validate.py`; the settings are
`configs/validation.yaml`; `notebooks/validation.ipynb` displays the outputs.

**Status: both fires validated; milestone M2 is reported** as decision D2 of
[scope_decision.md](scope_decision.md) sets it (the metrics with their intervals, no pass/fail
threshold on the overlap; `docs/plan.md` section 9). Its condition that no run reaches the grid
edge is still not met (4 and 2 of 200 with the joint record, section 11.5). The paragraph
below is the WP 3.3 result (section 11); the current one is WP 3.5's, after it.

**WP 3.3 (section 11): both fires validated with both rules; M2 not met.** With the
Rothermel rule calibrated on fire A, the ensemble overlaps fire A's 48.5 h perimeter with a
Jaccard index of 0.40 and fire B's final perimeter with 0.42; 19 and 24 of 200 runs reach the
grid edge, and 9 % and 14 % of the VIIRS detections fall inside their observed interval. Both
fires burn about the right extent in partly the wrong place, which points to the wind more than
the spread rate. The Alexandridis results are confounded: that rule's fires cannot cross a road
or other break (section 11.2). No published simulation of either fire was found (section 9).

**WP 3.5 (section 11.5):** with one spread-rate multiplier fitted jointly on both fires
(`lb_scale` held at Anderson's 1.0, weights 0.75 / 0.25), the mean Jaccard rises to 0.43 on
fire A and 0.43 on fire B, the runs at the grid edge fall from 20 and 27 to 4 and 2, and fire
A's burned area falls from 1.79 to 1.33 times the observed; the arrival errors grow. Each fire's
own fit scores the other fire within 0.003 (fire B) and 0.014 (fire A) of the joint fit, and
at least as well as the WP 3.1 fit. Runs still reach the grid edge (4 and 2), and both fires
still burn partly in the wrong place. The transfer holds out the fitted multiplier but not the
shared settings, which were screened on both fires (section 11.5, *Caveats*).

Units: times in s (windows and arrival errors in h where stated), areas in ha, lengths in m;
overlaps, ratios and the calibration factors are dimensionless.

## 1. The two fires

**Fire A, calibration: the 2024 Lake Fire**, Santa Barbara County, CA (MTBS
`CA3478712005220240705`, region `lake_2024`), a chaparral and grass fire that grew for about twelve
days in July 2024 in onshore summer winds. It has an MTBS final perimeter, daily perimeters in
NIFC's archive, VIIRS detections from three satellites (Suomi NPP, NOAA-20, NOAA-21), hourly HRRR
analyses and pre-fire LANDFIRE fuels (LF2023). It replaced the 2016 Chimney Fire, whose pre-fire
fuels could not be obtained (`docs/plan.md` section 13).

**Fire B, test: the 2020 Silverado Fire**, Orange County, CA (MTBS `CA3375311768720201026`,
region `silverado_2020`, 5,060 ha): grass-shrub and chaparral like fire A, but driven by offshore
Santa Ana winds in October, in another county; aircraft were grounded by the wind at first, so
early suppression was light. It was chosen against three other candidates for the most VIIRS
overpasses in its first 48 hours (11, from Suomi NPP and NOAA-20) and complete HRRR hours
(`docs/plan.md` section 13). It has the same data as fire A **except daily perimeters**: NIFC's
archive starts in 2022.

## 2. Calibrate on A, test on B without retuning

The spread rule's few free parameters (`ros_multiplier` and `lb_scale` for Rothermel) are fitted
to fire A's early growth (WP 3.1). Fire B is then run with **exactly fire A's parameters**:
`scripts/validate.py` never tunes anything, records `retuned: false` in every summary, and refuses
a calibrated file whose study was run on fire B itself. Its seeds are not the calibration seeds
(checked), so the test does not reuse the link thresholds the parameters were fitted on.

**What fire B can show.** The calibrated multiplier mostly corrects the bias of the fuel models
that dominate fire A; FARSITE's rate-of-spread adjustment factors are specific to a fuel model for
this reason (Finney 1998). Fire B is therefore in the same broad fuel group (shrub and grass) but
a different place, wind direction and season. If the model with fire A's parameters reproduces
fire B within its uncertainty, the calibration transfers between fires of that fuel group and is
not an artefact of fire A's wind, terrain or grid orientation.

**What it cannot show.**

- Transfer across fuel groups: a timber fire, or one dominated by other fuel models, would be
  expected to fail for a reason known in advance (`docs/plan.md` section 7).
- Anything that depends on the fire's growth between its overpasses at a resolution finer than
  the VIIRS interval: without daily perimeters, fire B's growth is known only from the
  detections (section 6) and its final perimeter.
- A clean test of spread in Santa Ana winds: the lattice cap draws such a fire rounder than its
  wind implies (section 7), so a failure on fire B's flanks may be the cap, not the calibration.
- A test of the urban model: 34 % of fire B's grid is urban (5.5 % inside the perimeter, the edge
  of Irvine and Lake Forest), and the urban surrogate's parameters are placeholders
  (`docs/plan.md` section 13). Where the simulated fire runs into town, the comparison mixes the
  two.

One fire B is one test. A pass is evidence, not proof, and a failure needs the diagnostics below
(edge count, cell-hours under the cap, the arrival errors by place) before it is read.

## 3. The suppression confound

Real fires are fought; the model runs are not. Comparing unsuppressed runs with a fought fire's
final perimeter biases a calibrated rate low and makes a validated model look too fast
(`docs/plan.md` section 7). The validation limits this in three ways:

- **The comparison window.** Each fire is compared over a window after its recorded ignition
  (`window_hours` in `configs/validation.yaml`: 48 h for both, the first two burning periods),
  before containment lines held. For fire A the observed burned area at the window end is the
  daily perimeters posted by then, the same target the calibration used.
- **The detections.** The VIIRS detections in the window are scored as intervals (section 6),
  independently of any perimeter.
- **The final perimeter is reported separately** and labelled "includes suppression" in every
  table and figure. It is the only overlap available for fire B, so fire B's overlap carries the
  confound by construction; its detections do not.

The window reduces the confound but does not remove it: initial attack begins within hours of
discovery, and fire B burned to the edge of Irvine (`docs/plan.md` section 13), though its
aircraft were at first grounded by the wind. A run that burns beyond the final perimeter where
the fire was fought is consistent with suppression; a run that has not reached a place by the
time VIIRS saw it burning is not explained by suppression.

## 4. The ensemble

One validation of one fire is an ensemble of `n_runs` unsuppressed runs (200 by default, the top
of the 50-200 range of `docs/plan.md` section 6) from the recorded ignition cell and time to the
window end, with the calibrated parameters. Each run draws, from its own seed
(`derive_seeds(base_seed, n)`, `base_seed` 20261117):

- the kernel's link thresholds (the run's random fire spread);
- a perturbation of the inputs, applied to the whole run (`docs/plan.md` section 6), drawn and
  applied exactly as `wildfire_sim.ensemble.run_ensemble` does (tested bit for bit):

| Input | Distribution | Sigma | Source (`configs/validation.yaml`) |
| --- | --- | --- | --- |
| 10 m wind speed | log-normal factor, median 1 | 0.15 | judgment: the +-30 % range of `configs/sensitivity.yaml` as two standard deviations; no local verification of the HRRR wind has been done for these fires |
| wind direction | normal offset | 15 deg | judgment: the +-30 deg range of `configs/sensitivity.yaml` as two standard deviations |
| all five fuel moistures together | log-normal factor, median 1 | 0.15 | judgment: the +-30 % dead-moisture ranges of `configs/sensitivity.yaml` as two standard deviations |
| rate of spread | log-normal factor on top of the calibrated `ros_multiplier`, median 1 | 0.10 | judgment: of the order of the 10 % recovery tolerance of WP 3.1 |

The ignition point and time are not perturbed: they are the incident record's (IRWIN), and the
uncertainty of the point of origin is not known. The sigmas are judgments, and the width of the
burn-probability map depends on them; the Morris screening (`docs/sensitivity.md`) shows that wind
speed and the rate multiplier matter most.

**How many runs.** The burned area is reported with a 95 % Student-t interval, and the script
computes the number of runs whose interval would be within 5 % of the mean
(`ensemble.runs_for_precision`, the stated precision of section 6), and plots the running mean
with its interval (`_convergence.png`). If the number needed exceeds the runs made, the metrics
table says "more runs needed".

**Cost (estimate, not a measurement).** One 48-hour run on fire A's grid is estimated at about
2 min with the Numba engine (`docs/performance.md`, *Sizing the calibration study*), so 200 runs
are about 7 core-hours: about an hour with 8 worker processes. Fire B's grid has 573 x 543 cells,
fewer than fire A's 815 x 978, but its fire burns faster. Runs are independent; `--workers`
spreads them over processes, and the results do not depend on the number of workers (tested).

## 5. The edge rule

A run that reaches the edge band of its grid is a lower bound on its fire: the model cannot say
what would have burned beyond (`docs/plan.md` section 2). Each run records whether and when it
reached the edge. Such runs are

- **counted** (the first row of every metrics table, `runs_reaching_edge`; printed on every run of
  the script; `edge.n_reached` in the summary), and **listed** with their seed and the time they
  reached the edge (`_runs.csv`, `edge.runs` in the summary);
- **left out of every metric**: the burn probability, the consensus mask, the overlaps, the
  arrival errors, the area ratios and the burned area are computed over the runs that stayed
  inside the grid;
- included in exactly one number, the mean burned area over **all** runs, which is labelled a
  lower bound.

Leaving them out is not neutral either: the runs that stay inside are the slower ones, so the
remaining metrics describe a selection. Milestone M2 requires that **no reported run reaches the
edge**; the summary records whether that holds (`edge.m2_no_run_reaches_edge`). If every run
reaches the edge nothing is scored and the script exits with code 1. A grid that is too small for
the window is a problem of the region build (`buffer_m` in `configs/regions.yaml`) or of the
window, not something to average away.

## 6. Metrics

All from `wildfire_sim.metrics`, over the runs inside the grid; per-run values are averaged over
runs with a 95 % percentile bootstrap interval (10,000 resamples, seeded; Efron & Tibshirani
1993).

| Metric | Definition | Compared with |
| --- | --- | --- |
| Jaccard, consensus | `|A and B| / |A or B|`, `A` the cells burned in at least half the runs (`docs/plan.md` section 7), `B` observed | fire A: daily perimeters posted by the window end; both: final perimeter (includes suppression) |
| Sorensen, consensus | `2 |A and B| / (|A| + |B|)` | as above |
| Jaccard, Sorensen per run | the same with each run's burned cells; mean and interval over runs | as above |
| Fraction of detections inside their interval | per run, the share of VIIRS first detections whose simulated arrival falls in `(t_clear, t_detect]` | VIIRS first detections up to the window end |
| Median and mean arrival-interval error | per run, over detections (h) | as above |
| Burned-area ratio per day | simulated over observed cells burned by the end of each day after the ignition and by the window end | fire A only: daily perimeters posted by then |
| Burned area | mean with Student-t interval (ha); over all runs as a lower bound if any run reached the edge | - |
| Runs for precision | runs needed for a 95 % half-width within 5 % of the mean burned area | - |
| Cell-hours under the lattice cap | `lb_capped_cell_hours` per run (cell-h), and the fraction of runs with any | - (section 7) |
| Breaks breached | per run (WP 2.9) | - |

**Arrival time against an interval** (`docs/plan.md` section 7). A VIIRS detection says only
that the fire had arrived by the detecting overpass, so its arrival lies between the last earlier
overpass that saw the place clear (or the ignition) and the detecting one. The simulated arrival
of a detection is the earliest among the cells of its 375 m footprint (Schroeder et al. 2014;
about 12 x 12 cells). The error is 0 inside the interval and the distance to the nearer end
otherwise; a footprint no simulated fire reached by the window end scores `max(0, window end -
t_detect)`, the smallest error consistent with arriving later. Treating the detection time as the
arrival time would make the model look several hours slow per detection. The scatter
(`_arrival.png`) draws each detection's interval as a horizontal segment at the height of the
median simulated arrival over runs, with the 5-95 % range of the runs; the simulated arrival is in
the interval where the segment crosses the diagonal. A run that never reached the footprint
counts as arriving after the window end in those quantiles.

**Daily ratio caveat.** A daily perimeter is posted after the flight that mapped it, so the
observed area at a given time lags the fire; the ratio is biased high by that lag.

## 7. The lattice cap and what fire B tests

A lattice cannot draw a narrow ellipse: the Rothermel rule caps the length-to-breadth ratio at
2.1 on 16 neighbours, the largest the fitted directional rates represent within 10 % at every
bearing (WP 2.1d, `docs/lattice_study.md` section 7). Above it, about 3.4 m/s effective midflame
wind (a 10 m wind of about 10.7 m/s over open grass), the fire keeps its head rate but is drawn
rounder than it is: its flanks run too wide (`docs/plan.md` section 2.4). Each run records the
burning cell-hours under the cap.

Fire B is a Santa Ana fire: its HRRR 10 m wind reaches 20.3 m/s (`docs/data.md`),
so it will very likely spend its main run above the cap. That makes fire B the test of option
(a) of the open decision "Front propagation above a ratio of 2.1" (`docs/plan.md` section 13):
accept the cap and flag it. What to look for, once the results exist:

- `lb_capped_cell_hours` and the fraction of capped runs, fire B against fire A;
- the overlap: a capped fire is too wide, so the consensus mask spills over the observed flanks
  and the overlap falls even with the right head rate;
- the arrival errors: the head rate is kept, so detections along the fire's axis should fare
  better than those on its flanks (`_detections.csv` has each detection's cell for this).

`lb_scale` is not identified above the cap (`docs/calibration.md`): a calibration on a fire that
grew mostly capped fixes the multiplier but not the shape.

## 8. Rothermel against Alexandridis

The same validation with the Alexandridis et al. (2008) rule, calibrated on fire A over its own
two parameters (`ros_base` and `c2`, `configs/calibration.yaml`), on the same window, seeds and
perturbations. `scripts/validate.py --compare` reads the two summaries of one fire and writes the
metrics present in both side by side. The Alexandridis rule has no lattice cap (its cell-hours
under the cap are "not applicable") and reports no intensity, which is below the breach model's
minimum intensity, so with it no road or stream break is ever breached (`wildfire_sim.breaks`,
WP 2.9): every break is a full barrier. Part of any difference between the rules on a grid with
breaks is this, not the rate of spread. Otherwise both rules share the kernel, the grid and the
weather, so a difference in the metrics is a difference of the spread rule after each was
calibrated on fire A.

`scripts/calibrate.py` writes `configs/calibrated.yaml` unless told otherwise: the Alexandridis
calibration must be written elsewhere (`--out configs/calibrated_alexandridis.yaml`, section 11)
or it replaces the Rothermel one. `scripts/validate.py` refuses a calibrated file of another rule
and prints that command.

## 9. Comparison with published simulations

- **Fire A.** The plan's earlier fire A, the 2016 Chimney Fire, had a published simulation to
  compare with (arXiv 2507.00761); that comparison went with the fire when it was replaced by the
  Lake Fire (`docs/plan.md` sections 7 and 13).
- **The Lake Fire and the Silverado Fire: none found.** A web search on 2026-11-27 (the fire
  names with "fire spread", "simulation", FARSITE, WRF-SFIRE, Cell2Fire and arXiv) found no
  published simulation of either fire. It found simulations of other Santa Barbara fires, which
  are not comparisons with these: FARSITE on two downslope-wind fires (Zigner et al. 2020, Fire
  3, 29, doi:10.3390/fire3030029), and Cell2Fire on Santa Barbara landscapes (Scientific
  Reports, 2025, doi:10.1038/s41598-025-05706-6). Nothing on this page compares with a
  published simulation; the search should be repeated before the report is written.

## 10. Running a validation

```sh
uv run --extra fast --extra geo python scripts/validate.py lake_2024 --workers 8
```

- Inputs: the built region under `--cache-root` (default `data/cache`), its observations, the
  calibrated file (`--calibrated`, default `configs/calibrated.yaml`) and the settings
  (`--settings`, default `configs/validation.yaml`). `--window-hours`, `--runs` and `--dt`
  override the settings; `--rule alexandridis` selects the other rule.
- Outputs, all under `--out` (default `docs/img/validation/`), with the prefix
  `<region>_<rule>`: `_summary.json` (target, parameters with their status, file and SHA-256,
  ensemble seeds and sigmas, the edge runs, the metrics, the git commit, package and library
  versions, the command), `_metrics.csv`, `_runs.csv`, `_detections.csv`, `_convergence.csv`,
  `_maps.npz` (burn probability, consensus, observed masks), `_surface.csv` (the calibration's
  objective surface), and the figures `_burn_probability.png`, `_arrival.png`,
  `_convergence.png`, `_surface.png`. Every figure is drawn from the files beside it; given the
  seeds, every file except the summary's record of the command is byte for byte the same for any
  number of workers (tested for one and two).
- **Parameter status.** Every output records whether the parameters were `calibrated`,
  `placeholder` or `synthetic`. Anything but `calibrated` is printed as a warning and stamped in
  bold on every figure. With the committed placeholder the script runs, but its results are of
  the uncalibrated model and say so.
- **Without a calibration** there is no objective surface; the script says so.
- **Exit code** 1 if the region is not built (the message says how to build it), the parameters
  are of another rule or were tuned on fire B, or every run reached the edge.
- **Clusters.** Nothing is interactive; every input is a flag and every output goes under `--out`.
  With a region and its observations cached nothing touches the network, so the runs can be made
  on a compute node without internet access (`docs/real_data.md`).
- **Synthetic mode** (`--synthetic SCENARIO --weather FILE --truth NAME=VALUE ... --window-hours
  H`): a run of the scenario with known parameters (seed `truth_seed`) stands in for the
  observations, as in `scripts/calibrate.py --synthetic`; outputs are named `synthetic_...` and
  labelled "SYNTHETIC OBSERVED FIRE - NOT A VALIDATION RESULT" in every table and figure. It is
  how the pipeline is tested (section 12).

## 11. Results

Run on 2026-11-27 on an Apple M4 Pro (macOS 26.6, Python 3.12.15, NumPy 2.5.4, Numba 0.68.1)
from the calibration of fire A (`docs/calibration.md`, *Fire A*): 200 runs per fire and rule,
seeds from `base_seed` 20261117, windows 48.5 h (fire A) and 48 h (fire B). Every number below
is in `docs/img/validation/<region>_<rule>_metrics.csv` or `_summary.json`; intervals are 95 %
bootstrap intervals of the mean over the runs that stayed on the grid.

Sections 11.1-11.4 are the WP 3.3 record and were made before the fix of the ensemble's rate
factor (section 11.6); they were not rerun. The Rothermel ensembles of 11.1 have the parameters
of the "before" ensembles of section 11.5, which were rerun with the fix and differ from them by
at most 0.001 in Jaccard and three runs at the edge (fire B: 27 instead of 24).

**Milestone M2 is not met.** Runs reached the grid edge on both fires with the Rothermel rule
(M2 requires none), and the overlap is poor on both. The pipeline works end to end; the model,
as calibrated, does not reproduce where these fires burned.

### 11.1 Rothermel, fire A (calibrated on it) and fire B (not retuned)

| Metric | Fire A, Lake 2024 | Fire B, Silverado 2020 |
| --- | --- | --- |
| Runs reaching the grid edge (M2 requires 0) | **19 of 200** | **24 of 200** |
| Jaccard, consensus mask, against the window-end perimeter | 0.427 (6,699 ha observed at 48.5 h) | (no daily perimeters) |
| Jaccard, mean over runs, window-end perimeter | 0.397 [0.389, 0.405] | |
| Jaccard, consensus mask, against the final MTBS perimeter | 0.349 | **0.453** |
| Jaccard, mean over runs, final perimeter | 0.335 [0.328, 0.342] | 0.416 [0.411, 0.422] |
| Burned area, runs on the grid (ha) | 12,020 [11,440, 12,590] | 4,771 [4,656, 4,886] |
| Area ratio to the window-end perimeter | 1.79 [1.71, 1.88] | (final perimeter 5,183 ha) |
| VIIRS detections inside their observed interval | 8.7 % [8.2, 9.3] | 14.2 % [13.3, 15.1] |
| Median arrival error (h) | 10.1 [9.6, 10.6] | 13.5 [12.5, 14.5] |
| Burned-area precision: runs needed for a 5 % half-width | 166 (of 181) | 43 (of 176) |
| Lattice cap: capped cell-hours per run | 1,010 [770, 1,290] | 4,733 [4,530, 4,936] |
| Breaks crossed per run | 1,623 | 754 |

![Burn probability, fire A](img/validation/lake_2024_rothermel_burn_probability.png)
![Burn probability, fire B](img/validation/silverado_2020_rothermel_burn_probability.png)
![Arrival at VIIRS detections, fire A](img/validation/lake_2024_rothermel_arrival.png)

**Fire A: about the right extent, the wrong shape.** The simulated fire spreads north and west
of the ignition, well outside the observed perimeter, and almost never reaches the large
southeastern lobe the real fire burned by 48.5 h (burn probability about 0 there). Most VIIRS
detections were first seen at the first overpass, about 10 h after the ignition; the model
reaches those places 10 to 45 h later, and the southeastern ones not at all. The hourly HRRR wind
at the grid centroid blows from the east-northeast (50-80 deg) at 6-8 m/s for the first 16 h,
then is light and variable; westerlies of about 3 m/s appear only at 42-48 h. These winds push
the simulated fire west and cannot drive the observed southeastward run. Our working hypothesis,
not tested here, is that terrain-channelled local winds or spotting, neither represented by one
3 km analysis point, drove it. This is consistent with the calibration's shallow optimum,
`lb_scale` 0.64 (a rounder fire) and its 42 % overlap (`docs/calibration.md`).

**Fire B: the right size, partly in the wrong place.** Run with fire A's parameters unchanged,
the ensemble's mean burned area (4,771 ha) is within 8 % of the final perimeter (5,183 ha), and
its overlap with the final perimeter (Jaccard 0.45) is higher than fire A's. The simulated fire
covers the centre of the real burn but also spreads north and east of the ignition, and misses
the real fire's western and southern lobes. Its western boundary is straight and sharp, the shape
a mapped break leaves when the model does not cross it; the real fire did burn beyond it, which
spotting (not modelled) could explain. Fire B's score is against a perimeter
that includes suppression (section 3), so its closer area match is not evidence that the
calibrated rate is right for it.

**The edge.** 19 and 24 runs reached the grid edge: the ensemble's perturbations (wind speed and
direction, moisture, a 10 % spread in the rate) send its fast draws off the grid within the
window. They are left out of every metric, which biases the burned areas low; the all-run means
are lower bounds of 12,960 ha (A) and 5,042 ha (B). The rate uncertainty sampled
(`ros_multiplier_sigma_frac` 0.1) is smaller than the calibration's (about 20 % from the surface,
a factor of 2 from the weights, `docs/calibration.md`), so the ensemble is if anything too narrow.

**The lattice cap (section 7).** Every run of both fires had capped cells. Fire B, the smaller
Santa Ana fire, had 4.7 times fire A's capped cell-hours, as the plan expected: its wind-driven
run is drawn rounder than its wind implies.

### 11.2 Rothermel against Alexandridis

| Metric | Fire A, Rothermel | Fire A, Alexandridis | Fire B, Rothermel | Fire B, Alexandridis |
| --- | --- | --- | --- | --- |
| Runs reaching the edge | 19 | 80 | 24 | 0 |
| Jaccard, mean, window-end perimeter (A) / final perimeter (B) | 0.397 | 0.345 | 0.416 | 0.003 |
| Detections inside their interval | 8.7 % | 5.8 % | 14.2 % | 0 % |
| Median arrival error (h) | 10.1 | 12.6 | 13.5 | 40.6 |
| Burned area, runs on the grid (ha) | 12,020 | 14,550 | 4,771 | 221 (every run) |
| Breaks crossed per run | 1,623 | **0** | 754 | **0** |

Rothermel is better on overlap with fire A's window-end perimeter, on the VIIRS arrivals of
both fires and on fire B's overlap. Alexandridis overlaps fire A's final perimeter more (Jaccard
0.367 against 0.335 for Rothermel; its fire is larger) and has no edge runs on fire B (its fire
never leaves a 221 ha block). **The comparison is not like for like:** the
Alexandridis rule reports zero fireline intensity (`spread/alexandridis.py`), and the breach
model of WP 2.9 crosses a road, stream or built line only above an intensity floor, so an
Alexandridis fire never crosses a break. On fire B the ignition lies in a 221 ha block enclosed
by breaks, and every one of the 200 runs burns that block and stops; on fire A the fire crossed
none of the 1,600 breaks a Rothermel fire crosses. The Alexandridis calibration on fire A and
both of its validations are therefore confounded with this, and the Alexandridis results above
should not be read as a test of that rule's spread law. The same holds for its edge-limited
calibration. Giving the rule an intensity, or a break rule of its own, is a design decision for
the team (outside WP 3.3).

### 11.3 What else limits these results

- **Suppression (section 3).** Both fires were fought from the start; the model has none. Fire
  A's calibrated rate absorbs it (`docs/calibration.md`), and fire B's only perimeter is the
  final, suppressed one.
- **Wind.** One HRRR point per region, at the grid centroid. Fire A's misplaced spread is the
  strongest evidence against it (11.1).
- **Fire B's live fuel moisture is the seasonal placeholder** (30 % herbaceous, 60 % woody,
  `configs/weather.yaml`): the measured samples of `configs/live_fuel_moisture.yaml` are all in
  Santa Barbara County. For a late-October Santa Ana fire 60 % woody may be close, but it is not
  measured.
- **The calibration's weights** are placeholders, and the calibrated multiplier could lie
  anywhere from about 0.25 to 0.5 depending on them (`docs/calibration.md`).

### 11.4 How they were produced

The commands, in this order (each prints its metrics table and the edge count). Fewer workers
give the same results; `--workers 3` and `6` were used here:

```sh
# 1. build both regions with their observations (LANDFIRE e-mail, NASA Earthdata token; docs/data.md)
uv run --extra geo python scripts/download_data.py lake_2024 --observations
uv run --extra geo python scripts/download_data.py silverado_2020 --observations

# 2. calibrate both rules on fire A (docs/calibration.md); the second must not overwrite the first
uv run --extra fast --extra opt --extra geo python scripts/calibrate.py lake_2024
uv run --extra fast --extra opt --extra geo python scripts/calibrate.py lake_2024 --rule alexandridis \
    --out configs/calibrated_alexandridis.yaml

# 3. validate: fire A (calibrated on it) and fire B (not retuned), each with both rules
#    (about 1.3 GB of memory per worker on fire A's grid; 21 min with 6 workers for fire A, Rothermel)
uv run --extra fast --extra geo python scripts/validate.py lake_2024 --workers 6
uv run --extra fast --extra geo python scripts/validate.py silverado_2020 --workers 3
uv run --extra fast --extra geo python scripts/validate.py lake_2024 --rule alexandridis \
    --calibrated configs/calibrated_alexandridis.yaml --workers 3
uv run --extra fast --extra geo python scripts/validate.py silverado_2020 --rule alexandridis \
    --calibrated configs/calibrated_alexandridis.yaml --workers 3

# 4. the two rules side by side
uv run python scripts/validate.py --compare docs/img/validation/lake_2024_rothermel_summary.json \
    docs/img/validation/lake_2024_alexandridis_summary.json
uv run python scripts/validate.py --compare docs/img/validation/silverado_2020_rothermel_summary.json \
    docs/img/validation/silverado_2020_alexandridis_summary.json
```

| Deliverable (WP 3.3) | Written by | File(s) in `docs/img/validation/` |
| --- | --- | --- |
| Burn-probability map against the observed perimeter, fire A | step 3 | `lake_2024_rothermel_burn_probability.png`, `_maps.npz` |
| Burn-probability map against the observed perimeter, fire B | step 3 | `silverado_2020_rothermel_burn_probability.png`, `_maps.npz` |
| Arrival-time scatter, A and B | step 3 | `<region>_rothermel_arrival.png`, `_detections.csv` |
| Metrics table with intervals, A and B | step 3 | `<region>_rothermel_metrics.csv`, `_summary.json` |
| Objective surface | step 3 (from step 2's file) | `lake_2024_rothermel_surface.png`, `_surface.csv` |
| Convergence of the ensemble | step 3 | `<region>_rothermel_convergence.png`, `_convergence.csv` |
| Rothermel against Alexandridis | steps 3-4 | `<region>_alexandridis_*`, `<region>_rule_comparison.csv`, `.json` |

The regions and observations are not committed (`data/` is git-ignored); step 1 rebuilds them.
`notebooks/validation.ipynb` displays whatever the output directory holds.

### 11.5 WP 3.5: joint calibration, before and after, and the transfer test

First run on 2026-12-01 (commits `b77a268`-`13fe75f`); every ensemble below was rerun on
2026-12-04 at commit `b254036`, after the fix of the ensemble's rate factor (section 11.6), on
the same 8-core x86-64 machine under WSL2 (Linux, Python 3.12.16, NumPy 2.5.4, numba engine, 3-4
worker processes). Each
ensemble is 200 runs with the validation seeds (`base_seed` 20261117) and the input perturbations
of section 4, the centroid wind, fire A over 48.5 h against its 48.1 h daily perimeter, fire B
over 48 h against its final MTBS perimeter. Six ensembles, one per parameter record and fire (no
two records share their parameters to three significant figures, so none was reused):

| Ensemble | Record (`configs/`) | Parameters | Fitted on | Status of the test |
| --- | --- | --- | --- | --- |
| A before | `calibrated.yaml` (WP 3.1) | m 0.383, `lb_scale` 0.641 | A | in-sample |
| A after | `calibrated_joint.yaml` | m 0.374, `lb_scale` 1.0 (held) | A and B | in-sample |
| A transfer | `calibrated_silverado_2020.yaml` | m 0.405, `lb_scale` 1.0 (held) | B | out of sample |
| B before | `calibrated.yaml` (WP 3.1) | m 0.383, `lb_scale` 0.641 | A | out of sample (the WP 3.3 test) |
| B after | `calibrated_joint.yaml` | m 0.374, `lb_scale` 1.0 (held) | A and B | **in-sample** (`--in-sample`) |
| B transfer | `calibrated_lake_2024.yaml` | m 0.355, `lb_scale` 1.0 (held) | A | out of sample |

| Metric | A before | A after (joint) | A transfer (B's fit) | B before | B after (joint) | B transfer (A's fit) |
| --- | --- | --- | --- | --- | --- | --- |
| Runs reaching the grid edge (of 200) | 20 | **4** | 11 | 27 | **2** | **0** |
| Jaccard, mean over runs [95 % CI] | 0.398 [0.389, 0.406] | **0.428** [0.421, 0.436] | 0.418 [0.410, 0.426] | 0.417 [0.411, 0.423] | **0.425** [0.419, 0.432] | 0.422 [0.415, 0.429] |
| Jaccard, consensus mask | 0.427 | **0.473** | 0.453 | 0.459 | 0.451 | 0.442 |
| Burned area / observed [95 % CI] | 1.79 [1.71, 1.88] | 1.33 [1.26, 1.40] | 1.51 [1.43, 1.59] | 0.92 [0.90, 0.95] | 0.81 [0.79, 0.83] | 0.78 [0.76, 0.80] |
| Burned area, runs on the grid (ha) | 12,000 | 8,930 | 10,100 | 4,790 | 4,210 | 4,060 |
| Median VIIRS arrival error, h [95 % CI] | 10.1 [9.6, 10.6] | 12.7 [12.2, 13.2] | 11.7 [11.2, 12.2] | 13.6 [12.6, 14.6] | 16.0 [14.9, 17.1] | 17.2 [16.0, 18.4] |
| Detections inside their interval | 8.8 % | 6.3 % | 7.3 % | 14.2 % | 13.4 % | 12.6 % |
| Jaccard against the final MTBS perimeter (A only) | 0.335 | 0.282 | 0.301 | | | |
| Paired difference of the mean Jaccard against "before" (same seeds) [95 % CI] | | +0.039 [+0.032, +0.045] | +0.026 [+0.022, +0.030] | | +0.009 [+0.004, +0.015] | +0.004 [-0.002, +0.011] |
| Paired difference against "after" (same seeds) [95 % CI] | | | -0.014 [-0.017, -0.010] | | | -0.003 [-0.005, -0.002] |
| Lattice cap: capped cell-hours per run | 1,011 | 5,058 | 5,355 | 4,732 | 7,414 | 7,329 |
| Breaks crossed per run | 1,634 | 1,194 | 1,386 | 702 | 574 | 543 |

The observed area is fire A's 48.1 h perimeter (6,699 ha) and fire B's final perimeter (5,183
ha; its ratio is the burned area over that, computed from `_metrics.csv`, as fire B has no daily
area ratio). The paired differences compare the twin runs of two ensembles (the same seed, so
the same link thresholds and input perturbations; `scripts/paired_runs.py`), over the seeds that
stayed inside the grid in both, with a bootstrap interval that resamples the pairs: much
tighter than the separate intervals, because most of the run-to-run spread is shared. They
leave out the runs at the edge in either ensemble, so they can differ from the difference of the
two means (fire A, after against before: +0.039 paired over 180 seeds, +0.030 between the
means, the after mean including 16 fast runs the before ensemble lost at the edge). Every other
number is in
`docs/img/validation/<region>_rothermel_wp35_<before|joint|transfer>_metrics.csv` and
`_summary.json`; intervals as in section 11.

**Reproducing the "before".** Before the fix of section 11.6, fire A's "before" ensemble
reproduced the WP 3.3 ensemble of section 11.1 run for run: all 200 rows of `_runs.csv` were
identical to those made on the Apple M4 in WP 3.3. Since the fix it differs from it as section
11.6 describes (one more run at the edge, Jaccard 0.398 against 0.397). Fire B's did not, quite,
even then: mean Jaccard 0.417 [0.412, 0.423] against WP 3.3's 0.416 [0.411,
0.422], consensus 0.456 against 0.453, 702 breaches per run against 754, the same 24 runs at
the edge. The seeds and the perturbations are the same; 171 of the 200 runs burn a different
area (by up to 129 ha; 34 ha more on average). It is not the code: the WP 3.3 code (commit
`fb9f81b`) on this machine reproduces the new runs exactly (4 runs checked). Fire B's region was rebuilt on
this machine on 2026-11-30 for the screening (`manifest.json`, `built_utc`), and fire A's was not;
the difference is most likely in that build's inputs (the breaches point to the break layer,
which comes from OpenStreetMap as downloaded on the day), though the WP 3.3 summary did not
record the region's hashes, so this is not confirmed. The difference is within the interval and
does not change any conclusion; the before / after comparison above uses the same build for both.

**What changed.**

- **Overlap.** The joint record raises fire A's mean Jaccard by 0.030 (0.398 to 0.428, intervals
  disjoint; +0.039 [0.032, 0.045] paired) and its consensus Jaccard by 0.046. On fire B the
  mean rises by 0.008 (0.417 to 0.425, intervals overlapping; +0.009 [0.004, 0.015] paired) and
  the consensus Jaccard falls by 0.008. **On fire B the gain is small, and it is in-sample**: the
  joint record was fitted on fire B.
- **Edge runs.** From 20 to 4 on fire A and from 27 to 2 on fire B. The before ensembles left
  their fastest 10-14 % of runs (20 and 27 of 200) out of every metric; the after ensembles nearly all count. That
  makes the after numbers less selected, and is a gain in itself: milestone M2 asks for none.
- **Size.** Fire A's overprediction shrinks from 1.79 to 1.33 times the observed area; fire B
  goes from 0.92 to 0.81 times its final perimeter (which includes growth after the window).
- **Arrivals get worse.** The median arrival error rises by 2.6 h on fire A and 2.5 h on fire B,
  and fewer detections fall inside their interval. This is the trade the weights state (0.75 on
  the overlap): a slower fire with fewer false alarms reaches the detected cells later. It is
  reported, not hidden.
- **The lattice cap binds more.** With `lb_scale` 1.0 instead of 0.641 the fire ellipse is
  longer, so more cells hit the 2.1 cap: fire A's capped cell-hours rise five-fold and fire B's
  by about half. Where the cap binds, the fire's shape is the lattice's, not Anderson's (section 7).
- **Not changed:** where the fires go wrong (section 11.1). Fire A still does not reach its
  day-2 south-eastern lobe and still burns well outside its perimeter west and south-west of the
  ignition; fire B still misses
  the western and southern lobes behind a straight break edge.

**Transfer.** Each fire's own fit, applied unchanged to the other fire:

- **Fire A's fit on fire B** (m 0.355): mean Jaccard 0.422 [0.415, 0.429], no run at the edge.
  Paired, 0.003 [0.002, 0.005] below the joint record's (in-sample) and 0.004 [-0.002, 0.011]
  above the WP 3.1 record's (not resolved). A fit on fire A alone, transferred, does at least as
  well on fire B as the WP 3.1 fit did, with no edge runs instead of 24.
- **Fire B's fit on fire A** (m 0.405): mean Jaccard 0.418 [0.410, 0.426], 11 runs at the edge.
  Paired, 0.014 [0.010, 0.017] below the joint record's and 0.026 [0.022, 0.030] above the WP
  3.1 record's (both of those were fitted on fire A). Its faster fire burns 1.51 times the
  observed area and reaches the edge more often.

So the transfer costs something, and the ensembles resolve it: 0.003 on fire B and 0.014 on fire
A, against the joint fit. Both transferred fits still score at least as well as the WP 3.1
record on the receiving fire, with fewer edge runs. The cost is larger on fire A, mostly because
fire A's overlap falls faster above its optimum than fire B's does below its own (the surfaces in
`docs/calibration.md`); fire B's optimum (0.405) is 14 % above fire A's (0.355), about the
precision with which each is known. Two fires of one fuel group (shrub and grass, southern
California) are one test; this is evidence that one factor serves both fires at a small cost,
not that it transfers to other fuels or regions.

**Against the screening.** The screening estimated Jaccard 0.460 on both fires at m 0.383 (4
seeds, no input perturbation, [screening_wp35.md](screening_wp35.md)). The ensembles score lower
(0.43), most likely because they perturb the wind speed, direction, moisture and rate in every
run (section 4), which spreads the runs around the calibrated fire, and use 200 other seeds; the screening's baseline (0.421 and
0.427) likewise exceeds the before ensembles (0.398 and 0.417). The gain predicted by the
screening (+0.04 on fire A, +0.03 on fire B) shows in the ensembles as +0.03 on fire A and +0.01
on fire B.

**Caveats.**

- **Fire B's target includes suppression.** Its only perimeter is the final MTBS one, which
  includes the fire's growth after the window and the effect of suppression, which the runs do
  not have (section 3). A fitted multiplier absorbs that too; fire B's overlap is a weaker target
  than fire A's daily perimeter.
- **Fire B after is in-sample.** Its only out-of-sample numbers are the before and transfer
  columns. Fire A's before and after are in-sample too (both records were fitted on fire A).
- **The transfer is out of sample in the multiplier only.** The settings every record shares
  (the weights 0.75 / 0.25, `lb_scale` held at 1.0, the centroid wind) were adopted in the
  screening by their Jaccard on both fires ([screening_wp35.md](screening_wp35.md)), so the
  transfer columns hold out the fitted `ros_multiplier` but not those choices. The adoption rule
  was fixed before the screening and the choices are few and discrete, but neither fire is a
  wholly unseen test; a third fire would be.
- **Calibrated without, validated with input perturbations.** The calibration runs use the
  region's inputs as they are (`calibration.py`); the validation ensembles perturb the wind
  speed, direction, moisture and rate in every run (section 4). The factors have median 1, but
  the spread rate is not linear in them (Rothermel's wind factor grows as `U^B` with `B` about
  1.3-1.6 for these fuels), so the ensemble is spread around the calibrated fire rather than
  centred on it. This is part of why the ensembles score below the screening (above); its effect
  on the fitted multiplier has not been measured.
- **One parameter, two fires.** The joint fit has one free parameter and two targets; a
  sharper test needs a third fire.
- **The arrival error rose** on both fires (above).
- **Fire A's burned-area precision.** The joint ensemble needs 223 runs for a 5 % half-width on
  the burned area (196 on the grid) and the transfer ensemble 207 (189), so their areas are known
  to about 5.3 % and 5.2 %; the other metrics are unaffected.
- **The deficit remains** ([scope_decision.md](scope_decision.md) section 5): the wind speed
  along the terrain below the HRRR's 3 km (fire A's day-1 head speed), fire A's day-2
  south-eastern lobe grown in local circulations, fire B's Santa Ana shape drawn rounder than
  its wind by the lattice cap, spotting across breaks (fire B's western and southern lobes) and
  suppression on both. None of them is touched by a multiplier, and M2's edge condition is not met.

The commands (the calibrations are in `docs/calibration.md`, *Joint calibration of fires A and
B*; `--wind centroid` is needed for the WP 3.1 record only, which does not record its wind):

```sh
C=data/cache
uv run --extra fast --extra geo python scripts/validate.py lake_2024 --cache-root $C --workers 2 \
    --calibrated configs/calibrated.yaml --wind centroid --tag wp35_before
uv run --extra fast --extra geo python scripts/validate.py silverado_2020 --cache-root $C --workers 1 \
    --calibrated configs/calibrated.yaml --wind centroid --tag wp35_before
uv run --extra fast --extra geo python scripts/validate.py lake_2024 --cache-root $C --workers 2 \
    --calibrated configs/calibrated_joint.yaml --tag wp35_joint
uv run --extra fast --extra geo python scripts/validate.py silverado_2020 --cache-root $C --workers 1 \
    --calibrated configs/calibrated_joint.yaml --in-sample --tag wp35_joint
uv run --extra fast --extra geo python scripts/validate.py lake_2024 --cache-root $C --workers 3 \
    --calibrated configs/calibrated_silverado_2020.yaml --tag wp35_transfer
uv run --extra fast --extra geo python scripts/validate.py silverado_2020 --cache-root $C --workers 1 \
    --calibrated configs/calibrated_lake_2024.yaml --tag wp35_transfer
```

The commands above use 1-3 workers; the rerun of 2026-12-04 used `--workers 4` for fire B and
`--workers 3` for fire A, which does not change any result (section 4). Its wall times: 26, 30
and 33 min (fire B before, after, transfer), 1 h 49 min, 1 h 46 min and 1 h 52 min (fire A);
about 7 hours in all, one ensemble at a time (each worker holds 1.2-1.6 GB on fire A's grid; the
machine has 7.7 GB).

![Burn probability, fire A, joint record](img/validation/lake_2024_rothermel_wp35_joint_burn_probability.png)
![Burn probability, fire B, joint record](img/validation/silverado_2020_rothermel_wp35_joint_burn_probability.png)

### 11.6 Fix of the ensemble's rate factor (2026-12-04)

**The fault.** Every validation ensemble perturbs the rate of spread of each run by a log-normal
factor (section 4), applied by `ensemble.ScaledRateRule`. That wrapper multiplied the rule's
directional rates but dropped its heat per unit area, which switched the simulator to its
fallback for the front-normal intensity (WP 1.12): the rule's head intensity times
`R_n / max_k ros`. With the lattice-fitted rates of the Rothermel rule `max_k ros` is not the head
rate (0.80-1.14 times it on 8 neighbours, 0.96-1.07 on 16), so the wrapper changed the front
intensities even at a factor of exactly 1, by up to about 9 % on 8 neighbours and 3 % on 16. It
also left the intensity of a run drawn faster unchanged, against Byram's `I = H_A R` and against
the rule's own calibrated `ros_multiplier`, which does scale it. The calibration runs are not
wrapped, so the break crossings (Wilson 1988, driven by intensity) of the validation ensembles
were computed differently from those of the calibration. Arrival times were not affected
directly, only through the breaks.

**The fix.** The wrapper now keeps the heat per unit area and multiplies the head intensity by the
factor and the flame length by its 0.46 power (Byram 1959), as the Rothermel rule's
`ros_multiplier` does; a factor of 1 returns the inner rule's output unchanged
(`tests/test_ensemble.py`, `tests/test_intensity.py`). The six ensembles of section 11.5 were
rerun with it; the numbers there are the new ones.

**Its effect**, on the same seeds (`scripts/paired_runs.py`, new against the ensembles of
2026-12-01, over the runs inside the grid in both):

| Ensemble | Runs at the edge | Mean Jaccard | Paired difference of the Jaccard [95 % CI] | Breaks crossed per run |
| --- | --- | --- | --- | --- |
| A before | 19 -> 20 | 0.397 -> 0.398 | -0.0002 [-0.0006, +0.0002] | 1,623 -> 1,634 |
| A after (joint) | 4 -> 4 | 0.429 -> 0.428 | -0.0006 [-0.0010, -0.0003] | 1,176 -> 1,194 |
| A transfer | 11 -> 11 | 0.418 -> 0.418 | -0.0003 [-0.0005, -0.0001] | 1,370 -> 1,386 |
| B before | 24 -> 27 | 0.417 -> 0.417 | -0.0005 [-0.0022, +0.0011] | 702 -> 702 |
| B after (joint) | 1 -> 2 | 0.426 -> 0.425 | -0.0007 [-0.0020, +0.0005] | 568 -> 574 |
| B transfer | 0 -> 0 | 0.423 -> 0.422 | -0.0010 [-0.0020, +0.0000] | 533 -> 543 |

Runs drawn faster now also burn hotter, so they cross up to 2 % more breaks and a few more reach
the grid edge; the mean Jaccard falls by less than 0.001 in every ensemble, far inside each
ensemble's interval. Single runs move more (fire B's joint ensemble: 196 of the 198 runs inside
the grid burn a different area, one by 788 ha), but no
conclusion of section 11.5 changes, and the paired comparisons between the records, which share
the same wrapper, move by at most 0.001.

## 12. What the tests check (offline)

`tests/test_evaluation.py`, without the real regions:

- the scores and their aggregation against hand calculations on 6 x 6 cell arrays (overlaps,
  interval errors, unreached detections, daily ratios, the consensus mask, bootstrap means);
- the edge rule: a run that reached the edge is counted, listed and left out of every metric
  except the burned area over all runs, labelled a lower bound; with every run at the edge only
  the count is reported and the script exits with 1; and end to end, on a synthetic fire where two
  of three runs reach the edge;
- fire A's path (daily perimeters by each day end and the window end) and fire B's (no daily
  perimeters: only the final perimeter, labelled as including suppression, and the detections) on
  stubbed observations;
- that an ensemble member is bit for bit the member of `run_ensemble` and still counts the
  cell-hours under the cap when the rate is perturbed;
- the whole script in `--synthetic` mode on the committed 5 km crop of fire A with its HRRR
  weather, both rules: every table and figure written, labelled synthetic, the parameters'
  status recorded and stamped, and one and two workers giving byte-identical tables and figures;
- the refusals: an unbuilt region, another rule's parameters, parameters tuned on fire B, seeds
  shared with the calibration; the comparison of two rules; the notebook running with and
  without outputs.

Not tested, because it cannot be offline: reading a real region's observations
(`observed_fire` on a real `FireObservations`), and anything about the real fires.

## References

- Alexandridis, A., Vakalis, D., Siettos, C. I. & Bafas, G. V. (2008). A cellular automata model
  for forest fire spread prediction: the case of the wildfire that swept through Spetses Island
  in 1990. Applied Mathematics and Computation 204, 191-201.
- Efron, B. & Tibshirani, R. J. (1993). An Introduction to the Bootstrap. Chapman & Hall,
  chapter 13.
- Finney, M. A. (1998). FARSITE: Fire Area Simulator - model development and evaluation. USDA
  For. Serv. Res. Pap. RMRS-RP-4.
- Schroeder, W., Oliva, P., Giglio, L. & Csiszar, I. A. (2014). The New VIIRS 375 m active fire
  detection data product: algorithm description and initial assessment. Remote Sens. Environ.
  143, 85-96.
