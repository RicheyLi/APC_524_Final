# Screening for the transferable calibration (WP 3.5, 2026-11-30)

Which shared settings of the calibration raise the Jaccard index on **both** validation fires,
measured before the real (Optuna) calibration is run. Fire A is the 2024 Lake Fire
(`lake_2024`), fire B the 2020 Silverado Fire (`silverado_2020`). Every candidate is one rule or
setting applied identically to both fires; the spread-rate multiplier `ros_multiplier` (m) is
refitted for every configuration. Context: [scope_decision.md](scope_decision.md) (sections 2
and 4), [root_cause_fire_a.md](root_cause_fire_a.md) (appendix A.4), [calibration.md](calibration.md)
(section *Several fires, the wind input and held parameters*).

**Result.** Adopted: objective weights 0.75 overlap / 0.25 arrival, `lb_scale` held at 1.0
(Anderson 1983), the single-point `centroid` wind. Not adopted: the one-burning-period window for
fire A (27.5 h) and the `ignition` and `field` wind rules. With m refitted jointly the adopted
design selects m 0.383 and scores **J 0.460 ± 0.004 on fire A** (48.1 h perimeter) and
**0.461 ± 0.004 on fire B** (final perimeter), against 0.421 ± 0.002 and 0.427 ± 0.001 for the
WP 3.1 / 3.3 design. Each fire fitted alone selects the same m, so the transfer costs nothing.
These are screening numbers (a grid of multipliers, 4 seeds, no input perturbation), not the
validation; the calibration and the 200-run validation are the next step.

## 1. Protocol

**Baseline ("before").** The WP 3.1 / 3.3 design: wind `centroid` (the single HRRR point of
`weather.yaml`), `lb_scale` 0.641 (fitted on fire A in WP 3.1), weights 0.5 / 0.5, fire A
scored at 48.5 h against its 48.1 h daily perimeter, fire B at 48 h against its final MTBS
perimeter (`configs/validation.yaml`).

**Candidates** (each shared by both fires):

| # | Candidate | Against |
|---|---|---|
| 1 | Fire A window of one burning period, 27.5 h (just after the 27.1 h perimeter); fire B keeps 48 h | 48.5 h |
| 2 | Objective weights 0.75 overlap / 0.25 arrival | 0.5 / 0.5 |
| 3 | `lb_scale` held at 1.0 (Anderson 1983 as published; one fitted parameter fewer) | `lb_scale` fitted, scanned over {0.641, 1.0, 1.5} |
| 4 | Wind input `centroid`, `field` (per-cell HRRR, WP 3.4) or `ignition` (HRRR at the ignition cell, uniform; no typed or fitted offset) | each other |

Not tested (rejected earlier): kernel `arrival_shape` 20 (lattice error) and scaling the wind
speed (lowers J, [scope_decision.md](scope_decision.md) section 3).

**Runs.** `scripts/sweep_eval.py` on the built regions, factorial wind (3) x `lb_scale`
{0.641, 1.0, 1.5} on fire A at 27.5 h and at 48.5 h and on fire B at 48 h (27 groups),
m in {0.3, 0.383, 0.45, 0.5, 0.6, 0.7, 0.85, 1.0}, extended to 0.25 where 0.3 was the best of a
group (fire A at 48.5 h with `lb_scale` 0.641, every wind, and fire B with the same settings for
the joint fit). The seeds are the first 4 calibration seeds (`derive_seeds(0, 4)`, as WP 3.1).
The weights only change which m is selected, so both weightings are computed from the same runs:
the objective `w_o (1 - J) + w_a eps` is recomputed from each run's two terms.

**Two stages** (to fit the budget of an 8-core, 7.7 GB machine, three runs at a time, each
holding 1.5-1.8 GB):

1. Every grid point with seed 1 (216 runs).
2. All 4 seeds where the point could be selected: not at the grid edge with seed 1, and either
   within 0.03 of its group's best one-seed objective (for `w_o` 0.5 or 0.75) or, on fire A, at
   an m that stayed inside on fire B (a candidate of the joint fit). Fire B: every point inside
   the grid with seed 1. A point skipped here reached the edge with seed 1 (not selectable) or
   is at least 0.03 worse than its group's best.

**Edge rule.** As in the calibration: a run that reaches the grid edge within its window is
rejected; an m with any rejected seed is not selectable for that fire, nor for the joint fit.
`sweep_eval` scores such a run anyway and flags it.

**Selection.** By the objective (with the weights under test) averaged over the 4 seeds:
per fire alone, over m (and over `lb_scale` when fitted); jointly, by the mean of the two fires'
objectives at a shared m and shared `lb_scale`. Reported at the selected point: the Jaccard
(mean over seeds ± standard error of that mean), the burned-area ratio and the arrival error,
and the transfers (m selected on A alone -> J on B, and the reverse).

**Adoption rule** (fixed before the results). A candidate is adopted if, with m refitted
jointly, it raises the mean Jaccard over the two fires and lowers neither fire's Jaccard by more
than one standard error of the seed mean. `lb_scale` held at 1.0 is adopted if it is not worse
by more than one standard error (it removes a fitted parameter, which is the transferability
gain). The wind rule is chosen among the three by the same rule, one rule for both fires. The
window of candidate 1 changes fire A's target, so it is judged on the targets it does not
change: fire B and fire A's 48.1 h perimeter, at the m it selects. Its own 27.5 h score is
reported but is not a model improvement.

## 2. Commands

Each grid point is one `sweep_eval` call (`runs/` is git-ignored; the records are in
`runs/screen_wp35/raw/` of the machine that ran them, `/home/riche/APC_524_Final`):

```sh
# stage 1: one seed; stage 2: the other three (--seeds 4 --skip-seeds 1; fire B was run with --seeds 4)
uv run --extra fast --extra opt --extra geo python scripts/sweep_eval.py lake_2024 \
    --cache-root data/cache --wind {centroid|field|ignition} --param lb_scale={0.641|1.0|1.5} \
    --window-hours {27.5|48.5} --multipliers M --seeds 1 --out runs/screen_wp35/raw/<name>.json
uv run --extra fast --extra opt --extra geo python scripts/sweep_eval.py silverado_2020 \
    --cache-root data/cache --final-perimeter --wind ... --param lb_scale=... \
    --window-hours 48 --multipliers M --seeds 4 --out runs/screen_wp35/raw/<name>.json

# every table below
uv run python scripts/screen_summary.py runs/screen_wp35/raw --seeds 4 \
    --fire-a lake_2024:27.5 --fire-a lake_2024:48.5 --fire-b silverado_2020:48 --scan
# the WP 3.1 lb_scale held as the "held" design (baseline rows)
uv run python scripts/screen_summary.py runs/screen_wp35/raw --seeds 4 --held-lb 0.641 \
    --fire-a lake_2024:27.5 --fire-a lake_2024:48.5 --fire-b silverado_2020:48
```

`scripts/screen_summary.py` pools the records of a point by seed, applies the edge rule and the
selections above and prints the tables; its selection logic is tested
(`tests/test_screen_summary.py`). Code at commit `88419ed` (stage 1 and fire B) and `e913b04`
(adds `sweep_eval --skip-seeds`, stage 2 of fire A); the model code is the same in both.
Python 3.12.16, numba engine, Linux (WSL2).

## 3. Sanity checks

| Check | Result |
|---|---|
| Fire A target, 27.5 h | 4,959 ha (27.1 h daily perimeter), 196 VIIRS first detections in the window |
| Fire A target, 48.5 h | 6,699 ha (48.1 h daily perimeter), 308 detections |
| Fire B target, 48 h | final MTBS perimeter 5,183 ha (57,585 cells of 30 m; includes suppression), 192 detections in the window: all of the fire's first detections, the last 31.1 h after the ignition (116 by 12 h, 72 at 12-24 h, 4 at 24-36 h) |
| Fire B build | `download_data.py silverado_2020 --observations` completed (38 overpasses, 192 first detections, median interval 6.6 h; the first attempts were interrupted by machine restarts and resumed from the cache) |
| Baseline reproduces fire A | centroid, `lb_scale` 0.641, m 0.383: J 0.421 ± 0.002 at 48.5 h (documented 0.421) and 0.567 ± 0.002 at 27.5 h (documented 0.563 for one seed); fire A alone with weights 0.5 / 0.5 and `lb_scale` 0.641 selects m 0.383, as WP 3.1 did |
| Determinism | the seed-1 runs of fire B repeated in stage 2 (36 points) are bit-identical to stage 1 |
| Rejections | at 48.5 h fire A reaches the edge for m >= 0.6-0.7; fire B for m >= 0.45-0.7 (lowest with `lb_scale` 0.641, highest with 1.5); at 27.5 h fire A for m >= 0.7-1.0. Within m <= 0.5 the edge cuts only fire B with `lb_scale` 0.641: m 0.5 (every wind) and m 0.45 with the `field` and `ignition` winds (2 of 4 seeds) |

Rejected runs per group (all stages; each point's runs counted, so stage 1 counts once):

| Fire, window | `centroid` 0.641 / 1.0 / 1.5 | `field` 0.641 / 1.0 / 1.5 | `ignition` 0.641 / 1.0 / 1.5 |
|---|---|---|---|
| A, 27.5 h | 3/20, 2/26, 2/26 | 2/26, 1/26, 1/29 | 2/23, 2/23, 1/26 |
| A, 48.5 h | 4/24, 3/23, 3/23 | 4/24, 5/23, 3/23 | 4/24, 3/20, 3/23 |
| B, 48 h | 5/24, 4/24, 3/28 | 7/24, 4/24, 3/28 | 7/24, 4/24, 4/28 |

## 4. Results

Fire A 27.5 h means the 27.5 h window was used for the selection; fire A 48.5 h the 48.5 h one.
"A at the other window" is fire A scored against the other perimeter at the same selected point
(the same model, a different target). "Fitted" selects `lb_scale` from {0.641, 1.0, 1.5};
"held 1" holds it at 1.0. J is the mean over 4 seeds ± its standard error; "edge, k/n" marks a
point with rejected seeds (not selectable, shown for the transfer).

### 4.1 Joint selection, fire A 48.5 h + fire B 48 h

| w_o | wind | lb_scale | lb / m | J A ± SE | J B ± SE | mean J | A 27.5 h, same lb / m | A alone: lb / m -> J B | B alone: lb / m -> J A |
|---|---|---|---|---|---|---|---|---|---|
| 0.5 | centroid | held 0.641 (baseline) | 0.641 / 0.383 | 0.421 ± 0.002 | 0.427 ± 0.001 | 0.424 | 0.567 ± 0.002 | 0.641 / 0.383 -> 0.427 ± 0.001 | 0.641 / 0.383 -> 0.421 ± 0.002 |
| 0.5 | centroid | held 1 | 1 / 0.45 | 0.410 ± 0.003 | 0.442 ± 0.008 | 0.426 | 0.552 ± 0.002 | 1 / 0.45 -> 0.442 ± 0.008 | 1 / 0.45 -> 0.410 ± 0.003 |
| 0.5 | centroid | fitted | 1.5 / 0.5 | 0.414 ± 0.003 | 0.461 ± 0.000 | 0.437 | 0.534 ± 0.001 | 0.641 / 0.383 -> 0.427 ± 0.001 | 1.5 / 0.5 -> 0.414 ± 0.003 |
| 0.5 | field | held 1 | 1 / 0.45 | 0.386 ± 0.002 | 0.426 ± 0.008 | 0.406 | 0.507 ± 0.002 | 1 / 0.45 -> 0.426 ± 0.008 | 1 / 0.383 -> 0.420 ± 0.001 |
| 0.5 | field | fitted | 1.5 / 0.5 | 0.399 ± 0.001 | 0.437 ± 0.007 | 0.418 | 0.498 ± 0.003 | 1.5 / 0.5 -> 0.437 ± 0.007 | 1.5 / 0.45 -> 0.416 ± 0.002 |
| 0.5 | ignition | held 1 | 1 / 0.45 | 0.415 ± 0.003 | 0.436 ± 0.007 | 0.426 | 0.568 ± 0.006 | 1 / 0.45 -> 0.436 ± 0.007 | 1 / 0.45 -> 0.415 ± 0.003 |
| 0.5 | ignition | fitted | 1.5 / 0.5 | 0.440 ± 0.005 | 0.445 ± 0.008 | 0.442 | 0.559 ± 0.007 | 1.5 / 0.5 -> 0.445 ± 0.008 | 1.5 / 0.5 -> 0.440 ± 0.005 |
| 0.75 | centroid | held 0.641 | 0.641 / 0.3 | 0.475 ± 0.003 | 0.428 ± 0.003 | 0.452 | 0.506 ± 0.006 | 0.641 / 0.3 -> 0.428 ± 0.003 | 0.641 / 0.383 -> 0.421 ± 0.002 |
| **0.75** | **centroid** | **held 1** | **1 / 0.383** | **0.460 ± 0.004** | **0.461 ± 0.004** | **0.461** | 0.539 ± 0.001 | 1 / 0.383 -> 0.461 ± 0.004 | 1 / 0.383 -> 0.460 ± 0.004 |
| 0.75 | centroid | fitted | 1.5 / 0.45 | 0.458 ± 0.005 | 0.461 ± 0.001 | 0.460 | 0.537 ± 0.002 | 0.641 / 0.3 -> 0.428 ± 0.003 | 1.5 / 0.5 -> 0.414 ± 0.003 |
| 0.75 | field | held 1 | 1 / 0.383 | 0.420 ± 0.001 | 0.464 ± 0.001 | 0.442 | 0.471 ± 0.008 | 1 / 0.383 -> 0.464 ± 0.001 | 1 / 0.383 -> 0.420 ± 0.001 |
| 0.75 | field | fitted | 1.5 / 0.45 | 0.416 ± 0.002 | 0.460 ± 0.004 | 0.438 | 0.485 ± 0.006 | 1 / 0.383 -> 0.464 ± 0.001 | 1.5 / 0.45 -> 0.416 ± 0.002 |
| 0.75 | ignition | held 1 | 1 / 0.383 | 0.475 ± 0.002 | 0.440 ± 0.003 | 0.458 | 0.460 ± 0.009 | 1 / 0.383 -> 0.440 ± 0.003 | 1 / 0.45 -> 0.415 ± 0.003 |
| 0.75 | ignition | fitted | 1.5 / 0.45 | 0.472 ± 0.001 | 0.447 ± 0.005 | 0.460 | 0.493 ± 0.011 | 1.5 / 0.45 -> 0.447 ± 0.005 | 1.5 / 0.5 -> 0.440 ± 0.005 |

### 4.2 Joint selection, fire A 27.5 h + fire B 48 h

| w_o | wind | lb_scale | lb / m | J A ± SE | J B ± SE | mean J | A 48.5 h, same lb / m | A alone: lb / m -> J B | B alone: lb / m -> J A |
|---|---|---|---|---|---|---|---|---|---|
| 0.5 | centroid | held 0.641 | 0.641 / 0.45 | 0.546 ± 0.002 | 0.382 ± 0.007 | 0.464 | 0.324 ± 0.002 | 0.641 / 0.45 -> 0.382 ± 0.007 | 0.641 / 0.383 -> 0.567 ± 0.002 |
| 0.5 | centroid | held 1 | 1 / 0.45 | 0.552 ± 0.002 | 0.442 ± 0.008 | 0.497 | 0.410 ± 0.003 | 1 / 0.6 -> 0.348 (edge, 1/1 seeds) | 1 / 0.45 -> 0.552 ± 0.002 |
| 0.5 | centroid | fitted | 0.641 / 0.45 | 0.546 ± 0.002 | 0.382 ± 0.007 | 0.464 | 0.324 ± 0.002 | 0.641 / 0.45 -> 0.382 ± 0.007 | 1.5 / 0.5 -> 0.534 ± 0.001 |
| 0.5 | field | held 1 | 1 / 0.5 | 0.499 ± 0.001 | 0.400 ± 0.011 | 0.449 | 0.343 ± 0.003 | 1 / 0.6 -> 0.338 (edge, 1/1 seeds) | 1 / 0.383 -> 0.471 ± 0.008 |
| 0.5 | field | fitted | 1 / 0.5 | 0.499 ± 0.001 | 0.400 ± 0.011 | 0.449 | 0.343 ± 0.003 | 1 / 0.6 -> 0.338 (edge, 1/1 seeds) | 1.5 / 0.45 -> 0.485 ± 0.006 |
| 0.5 | ignition | held 1 | 1 / 0.5 | 0.564 ± 0.001 | 0.409 ± 0.014 | 0.486 | 0.362 ± 0.005 | 1 / 0.5 -> 0.409 ± 0.014 | 1 / 0.45 -> 0.568 ± 0.006 |
| 0.5 | ignition | fitted | 1 / 0.5 | 0.564 ± 0.001 | 0.409 ± 0.014 | 0.486 | 0.362 ± 0.005 | 1 / 0.5 -> 0.409 ± 0.014 | 1.5 / 0.5 -> 0.559 ± 0.007 |
| 0.75 | centroid | held 0.641 | 0.641 / 0.383 | 0.567 ± 0.002 | 0.427 ± 0.001 | 0.497 | 0.421 ± 0.002 | 0.641 / 0.45 -> 0.382 ± 0.007 | 0.641 / 0.383 -> 0.567 ± 0.002 |
| 0.75 | centroid | held 1 | 1 / 0.45 | 0.552 ± 0.002 | 0.442 ± 0.008 | 0.497 | 0.410 ± 0.003 | 1 / 0.45 -> 0.442 ± 0.008 | 1 / 0.383 -> 0.539 ± 0.001 |
| 0.75 | centroid | fitted | 1 / 0.45 | 0.552 ± 0.002 | 0.442 ± 0.008 | 0.497 | 0.410 ± 0.003 | 0.641 / 0.45 -> 0.382 ± 0.007 | 1.5 / 0.5 -> 0.534 ± 0.001 |
| 0.75 | field | held 1 | 1 / 0.45 | 0.507 ± 0.002 | 0.426 ± 0.008 | 0.466 | 0.386 ± 0.002 | 1 / 0.5 -> 0.400 ± 0.011 | 1 / 0.383 -> 0.471 ± 0.008 |
| 0.75 | field | fitted | 1.5 / 0.5 | 0.498 ± 0.003 | 0.437 ± 0.007 | 0.467 | 0.399 ± 0.001 | 1 / 0.5 -> 0.400 ± 0.011 | 1.5 / 0.45 -> 0.485 ± 0.006 |
| 0.75 | ignition | held 1 | 1 / 0.45 | 0.568 ± 0.006 | 0.436 ± 0.007 | 0.502 | 0.415 ± 0.003 | 1 / 0.5 -> 0.409 ± 0.014 | 1 / 0.45 -> 0.568 ± 0.006 |
| 0.75 | ignition | fitted | 1.5 / 0.5 | 0.559 ± 0.007 | 0.445 ± 0.008 | 0.502 | 0.440 ± 0.005 | 1 / 0.5 -> 0.409 ± 0.014 | 1.5 / 0.5 -> 0.559 ± 0.007 |

### 4.3 The scan of the adopted design and of the baseline (centroid wind)

| m | A 27.5 h, lb 1 | A 48.5 h, lb 1 | B 48 h, lb 1 | A 48.5 h, lb 0.641 | B 48 h, lb 0.641 |
|---|---|---|---|---|---|
| 0.25 | | | | 0.460 ± 0.004 | 0.406 ± 0.006 |
| 0.3 | 0.416 ± 0.010 | 0.461 ± 0.002 | 0.439 ± 0.007 | 0.475 ± 0.003 | 0.428 ± 0.003 |
| 0.383 | 0.539 ± 0.001 | 0.460 ± 0.004 | 0.461 ± 0.004 | 0.421 ± 0.002 | 0.427 ± 0.001 |
| 0.45 | 0.552 ± 0.002 | 0.410 ± 0.003 | 0.442 ± 0.008 | 0.324 ± 0.002 | 0.382 ± 0.007 |
| 0.5 | 0.538 ± 0.002 | 0.356 ± 0.003 | 0.409 ± 0.009 | 0.282 ± 0.001 | edge (42.6 h) |
| 0.6 | 0.482 ± 0.005 | 0.278 ± 0.001 | edge (44.6 h) | edge (35.9 h) | edge |
| 0.7 | 0.376 ± 0.004 | edge (32.7 h) | edge | edge | edge |
| 0.85, 1.0 | edge | edge | edge | edge | edge |

At the adopted point (lb 1, m 0.383): fire A burns 1.33 times the observed area at 48.5 h
(0.77 at 27.5 h) with an arrival error of 0.288 of the window (14.0 h); fire B 0.83 times, arrival
error 0.407 (19.5 h). Baseline (lb 0.641, m 0.383): 1.76 and 0.99 times, arrival errors 0.226 and
0.385.

## 5. Decisions

**Candidate 2, weights 0.75 / 0.25: adopted.** In every design and both windows the jointly
selected point under 0.75 / 0.25 has a mean J at least as high as under 0.5 / 0.5 and neither
fire loses more than one SE. Window 48.5 h: centroid held 1 0.426 -> 0.461 (A 0.410 -> 0.460,
B 0.442 -> 0.461); centroid fitted 0.437 -> 0.460; ignition held 1 0.426 -> 0.458; field held 1
0.406 -> 0.442; the baseline design (lb 0.641) 0.424 -> 0.452 (A 0.421 -> 0.475, B 0.427 ->
0.428). Window 27.5 h: equal or higher in every design. The weight moves the selection to a
slower fire (m 0.45 -> 0.383): fewer false alarms at the cost of arrival error (A 0.232 ->
0.288, B 0.375 -> 0.407 at the adopted design). That trade is what the weights state, and the
arrival error stays reported.

**Candidate 1, fire A window 27.5 h: not adopted.** With the window changed the jointly
selected m changes, and that m is worse on both targets the window does not change. Adopted
design (centroid, lb 1, 0.75 / 0.25): the 27.5 h window selects m 0.45, fire B 0.442 ± 0.008
(against 0.461 ± 0.004 with the 48.5 h window) and fire A against its 48.1 h perimeter 0.410 ±
0.003 (against 0.460 ± 0.004). In every design at 0.75 / 0.25 the 27.5 h window lowers fire A's
48.1 h score (by 0.017-0.060) and lowers fire B's by 0.019-0.038 (centroid held 1 and fitted,
field held 1 and fitted) or leaves it within one SE (centroid with `lb_scale` 0.641, ignition
held 1 and fitted); it never raises either. The higher fire A score
at 27.5 h (0.552 here, up to 0.568) is a different, easier target: it leaves out the day-2
south-east lobe ([scope_decision.md](scope_decision.md) section 2.1), not a better model. Fire A
is reported at both windows.

**Candidate 4, wind input: `centroid` kept; `ignition` and `field` not adopted.** At 48.5 h and
0.75 / 0.25, held lb 1: centroid mean 0.461 (A 0.460 ± 0.004, B 0.461 ± 0.004); ignition 0.458
(A 0.475 ± 0.002, B 0.440 ± 0.003); field 0.442 (A 0.420 ± 0.001, B 0.464 ± 0.001). With lb
fitted: centroid 0.460 (A 0.458, B 0.461), ignition 0.460 (A 0.472, B 0.447 ± 0.005), field
0.438. The ignition rule raises fire A by 0.014-0.015 but lowers fire B by 0.014-0.021 (more
than one SE) and does not raise the mean, so by the rule it loses. It helps fire A because fire
A's ignition-cell wind turns the head towards the observed west-north-west run
([root_cause_fire_a.md](root_cause_fire_a.md)); why it costs fire B was not diagnosed here.
The field rule scores fire A 0.04 lower (the valley's weak wind slows the head,
[scope_decision.md](scope_decision.md) section 2.3) and fire B the same within 0.003. The choice
depends on the window: with fire A at 27.5 h the ignition rule would pass the rule (mean 0.502
against 0.497, fire B 0.436 ± 0.007 against 0.442 ± 0.008). The evidence supports the
`centroid` wind for the adopted window; it is a choice by fit, not by physics (decision D6).

**Candidate 3, `lb_scale` held at 1.0: adopted.** With centroid wind, 48.5 h, 0.75 / 0.25:
held 1.0 mean 0.461 (A 0.460 ± 0.004, B 0.461 ± 0.004), fitted over {0.641, 1.0, 1.5} 0.460
(selects 1.5 / 0.45; A 0.458 ± 0.005, B 0.461 ± 0.001). Not worse; one fitted parameter fewer.
The fitted scan does not identify `lb_scale`: 1.0 and 1.5 score within 0.002 on the mean (the
lattice caps the length-to-breadth ratio at 2.1 on 16 neighbours, so a larger `lb_scale` changes
little where the cap binds, [calibration.md](calibration.md)). Against the WP 3.1 value held at
0.641 (mean 0.452: A 0.475 ± 0.003, B 0.428 ± 0.003), 1.0 trades fire A (-0.015) for fire B
(+0.033): 0.641 was fitted on fire A alone and does not transfer.

**Transfer.** At the adopted design fire A alone and fire B alone select the same m (0.383), so
the A -> B transfer (J B 0.461 ± 0.004) and the B -> A transfer (J A 0.460 ± 0.004) equal the
joint fit. In the baseline design they also agree (m 0.383; J B 0.427, J A 0.421). Where they do
not, the transfer costs the receiving fire: ignition, held 1, B alone selects m 0.45, which
scores fire A 0.415 ± 0.003 against 0.475 ± 0.002 at its own m 0.383.

**Adopted settings** (`configs/calibration.yaml`): `weight_overlap` 0.75, `weight_arrival`
0.25, `wind` `centroid`, `fixed.rothermel.lb_scale` 1.0 (Anderson 1983), fire A's window
48.5 h (the default, unchanged), `regions.silverado_2020.window_hours` 48.0 (the validation
window, so the calibration and the validation score fire B over the same 48 h). In
`configs/validation.yaml` fire A's window stays 48.5 h (the note cites this page); the
validation takes the wind of the calibrated record. The calibrated records
(`configs/calibrated*.yaml`) are untouched; the joint calibration with these settings is the
next step.

## 6. Caveats

- **A screening, not a calibration.** m on a grid with steps of 15-25 %, 4 seeds, no input
  perturbation. The SE is the spread over the seeds' link thresholds only; it is small (0.001-
  0.014) and not the validation's uncertainty. Several of the decisive differences are 0.01-
  0.02, a few SE; the calibration (continuous m, Optuna) and the 200-run validation decide the
  final numbers.
- **The m grid is coarse near the optimum.** At the adopted design fire A is flat between m 0.3
  and 0.383 (0.461 and 0.460); the joint objective picks 0.383 because of fire B and the arrival
  term. The value 0.383 equals the WP 3.1 multiplier by coincidence of the grid.
- **The edge rule bounds fire B.** Fire B reaches its grid edge at m >= 0.45-0.7 within 48 h, so
  its selectable range is narrow and its J is flat (0.43-0.46) over it; fire B decides the wind
  rule through a small margin.
- **Fire B's target includes suppression and growth after the window** (final MTBS perimeter),
  so its overlap term is a weaker target than a daily perimeter
  ([scope_decision.md](scope_decision.md), S2).
- **Two-stage shortcut.** Points 0.03 or more worse than their group's one-seed best were not run
  with 4 seeds (section 1). At the 134 points run both ways the seed-1 objective differs from
  the 4-seed mean by a median of 0.003 and at most 0.030 (268 point-weight pairs), so a skipped
  point could only have been selected in the rare worst case; the transfer rows that show "1
  seed" or "edge, 1/1" are such points.
- **Weights trade the arrival error.** The adopted weighting raises J and the arrival error
  together; both are reported.
- **Run budget.** 660 runs (624 distinct; 36 fire B seed-1 runs repeated bit-identically),
  10.4 CPU hours, 4.3 hours of wall time at three runs at a time (the machine cannot hold more:
  each run needs 1.5-1.8 GB). Earlier attempts with five runs at a time ran the machine out of
  memory and were discarded.
