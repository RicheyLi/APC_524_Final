# Results

The model was calibrated and validated on two southern California fires in grass, shrub and
chaparral:

- **2024 Lake Fire**, Santa Barbara County: about 6,700 ha in its first 48 hours, in onshore
  summer winds. Scored against the daily perimeter mapped 48.1 hours after ignition.
- **2020 Silverado Fire**, Orange County: 5,183 ha, driven by offshore Santa Ana winds of up to
  20 m/s. It has no daily perimeters, so it is scored against its final perimeter, which also
  reflects firefighting.

Both are also scored against VIIRS satellite detections, by the time the simulated fire
reaches each detected place.

## Calibrated parameters

One parameter is fitted: `ros_multiplier`, a factor on Rothermel's rate of spread, like FARSITE's
adjustment factors. The ellipse shape is left as Anderson (1983) published it (`lb_scale` 1),
and the wind is the hourly HRRR analysis at the centre of each grid.

| Record (`configs/`) | Fitted on | `ros_multiplier` |
| --- | --- | --- |
| `calibrated_joint.yaml` (recommended) | both fires | 0.374 |
| `calibrated_lake_2024.yaml` | Lake Fire only | 0.355 |
| `calibrated_silverado_2020.yaml` | Silverado Fire only | 0.405 |

A factor of about 0.37 means the uncalibrated model spreads these fires roughly 2.7 times too
fast. The factor is not a correction of Rothermel's equations: it absorbs firefighting (not
modelled), errors in the wind input, and other biases of these two fires. Treat it as specific
to this model and to similar fuels and conditions.

## Validation

Each number is from an ensemble of 200 runs with uncertain wind, fuel moisture and spread rate.
The *transfer* columns run each fire with the parameter fitted on the other fire only.

| | Lake, joint fit | Lake, Silverado's fit | Silverado, joint fit | Silverado, Lake's fit |
| --- | --- | --- | --- | --- |
| Overlap with the observed area (Jaccard, mean over runs) | 0.43 | 0.42 | 0.43 | 0.42 |
| Simulated / observed burned area | 1.33 | 1.50 | 0.81 | 0.78 |
| Median error of the arrival time at VIIRS detections | 12.7 h | 11.7 h | 16.0 h | 17.2 h |
| Runs that reached the grid edge (of 200, left out) | 4 | 11 | 1 | 0 |

A parameter fitted on one fire alone scores the other fire almost as well as the joint fit
(0.014 lower on the Lake Fire, 0.003 lower on Silverado, in paired comparisons). The settings
both fits share (the objective weights, `lb_scale` and the wind input) were chosen while looking
at both fires, so this is a weaker test than a third, unseen fire would be.

![Burn probability, Lake Fire, joint fit](img/validation/lake_2024_rothermel_wp35_joint_burn_probability.png)
![Burn probability, Silverado Fire, joint fit](img/validation/silverado_2020_rothermel_wp35_joint_burn_probability.png)

## What the model gets wrong, and why

The simulated fires have about the right size but burn partly in the wrong place: an overlap of
0.43 means a little under half of the burned and simulated area is shared. The causes found:

- **Wind below 3 km.** The Lake Fire's head ran about 11 km in under 10 hours along a valley and
  ridge where the 3 km HRRR analysis shows only 1-4 m/s. Terrain-channelled wind like this needs
  a terrain wind model such as WindNinja, which is outside this project. A uniform wind
  correction was tried and made the fit worse.
- **Second-day growth.** A quarter of the Lake Fire's 48-hour area grew in light, local winds the
  analysis does not resolve.
- **Spotting.** Parts of the Silverado Fire burned beyond roads the simulated fire could not
  cross; embers carried over them, which the model does not represent.
- **Strong wind shapes.** Silverado's Santa Ana wind asks for a narrower fire than the grid can
  draw (the length-to-breadth cap of 2.1), so its flanks spread too wide.
- **Firefighting** shaped both real fires and is absent from the simulations.

The spread rule, the fuel and moisture inputs and the grid were each checked separately
(agreement with BehavePlus, tests against the analytic ellipse, and a sweep over every
uncertain parameter), and none of them explains the difference.

The full calibration and validation reports, with every metric, interval and command, are in the
repository: [calibration](https://github.com/RicheyLi/APC_524_Final/blob/main/docs/calibration.md)
and [validation](https://github.com/RicheyLi/APC_524_Final/blob/main/docs/validation.md).
