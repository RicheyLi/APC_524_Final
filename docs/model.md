# The model

wildfire-sim is a cellular automaton in which fire crosses from cell to cell at a physical rate
of spread. This page summarizes what the model computes and what it leaves out; the equations
and the reasoning behind each choice are in the
[design notes](https://github.com/RicheyLi/APC_524_Final/blob/main/docs/plan.md) in the
repository.

## Grid

The landscape is a grid of square cells, 30 m by default (the resolution of the US fuel maps).
Each cell holds:

- **static layers:** fuel model (Scott & Burgan 40, or Anderson 13), canopy cover, elevation,
  slope, aspect, land use (wildland, urban, water, road), asset value and the width of any road
  or stream crossing it;
- **state:** unburnable, fuel, burning or burned, with its arrival time and fireline intensity;
- **control layers:** constructed fire lines and retardant strength (a factor on the rate of
  spread).

A grid is either generated (`flat_uniform`, `slope_ramp`, `with_river`, `with_town`) or loaded
from a file, such as one built from real data ([Real fires](real_fires.md)). Real grids carry
their coordinate reference system, so results can be compared with mapped perimeters.

## How fire spreads

A burning cell spreads to each of its neighbours along a *link*. The default 16-neighbour
stencil adds the eight knight moves to the usual eight neighbours, so that fire shapes are not
forced onto the grid's axes; the 8-neighbour stencil is also available (`stencil: 8`).

- **Crossing time.** Fire crosses a link of length `d` in a random time with mean `d / R`,
  where `R` is the link's rate of spread: the harmonic mean of the two cells' rates in that
  direction, so fire cannot enter slow fuel at the speed of the fast cell. The time is
  gamma-distributed with shape `spread.arrival_shape` (default 200, a coefficient of variation
  of 7 %), drawn once per link at the start of a run.
- **Arrival times.** A cell ignites when the first of its incoming links completes. Arrival
  times are interpolated inside the time step, and fire may cross several cells within one
  step, so results do not depend on the time step `dt_s`; it only sets how often the weather is
  read.
- **Burning out.** A cell keeps spreading until it has no neighbour left to ignite, and flames
  for the time the front takes to cross it plus its fuel's residence time. A cell whose spread
  has stopped for the moment (fuel too moist overnight) stays a dormant source (not flaming) for a
  holdover time and spreads again when conditions allow.
- **Grid edge.** Every run records when fire first reached the edge of the grid. Beyond that
  point the run is only a lower bound, and the tools warn about it.

## Rate of spread

The rate of spread in every direction comes from a *spread rule*, selected by name in the
scenario (`spread.rule`):

| Rule | What it is | Use it for |
| --- | --- | --- |
| `rothermel` | Rothermel's (1972) surface fire model with Albini's (1976) revisions, for the Scott & Burgan fuel models, agreeing with the BehavePlus engine to 0.02 % | real landscapes; the calibrated model |
| `alexandridis` | a base rate times vegetation, density, wind and slope factors (Alexandridis et al. 2008) | quick studies on synthetic grids |
| `constant` | one rate in every direction | tests and teaching |

With the Rothermel rule:

- **Wind.** The 10 m wind is reduced to the 20-ft wind (divided by 1.15) and then to midflame
  height with a wind adjustment factor that depends on canopy cover and fuel bed depth
  (Andrews 2012).
- **Wind and slope** are added as vectors, so the fire's head points between the wind and the
  upslope direction when they differ.
- **Fire shape.** The rate in other directions follows an ellipse whose length-to-breadth ratio
  comes from the effective wind (Anderson 1983).
- **Fuel moisture.** The rule reads dead (1-h, 10-h, 100-h) and live (herbaceous, woody)
  moistures from the weather. For real fires the 1-h and 10-h moistures are computed every hour
  from temperature, humidity and cloud cover (the NFDRS equilibrium moisture model, Cohen &
  Deeming 1985).
- **Intensity and flame length.** Byram's fireline intensity is computed for every cell from the
  rate at which the front actually crossed it, so flanks and the back of a fire are cooler than
  its head; flame length follows from it (Byram 1959).
- **Calibration factors.** `ros_multiplier` scales the head rate (and with it intensity and
  flame length), like FARSITE's rate-of-spread adjustment factors; `lb_scale` scales the
  ellipse's elongation. Both default to 1. The values fitted on two real fires are in
  [Results](results.md).

## Roads, streams, fire lines and towns

- **Water bodies, wide rivers and motorways** (15 m wide or more) are unburnable.
- **Narrower roads and streams** are *breaks*: the cell keeps its fuel, and the break holds or
  is crossed depending on the intensity of the fire that meets it and the break's width, by
  Wilson's (1988) experiments on grass fires. Constructed fire lines with a width behave the
  same way; lines without a width always hold.
- **Urban cells burn**, more slowly and for longer than wildland, through a surrogate timber
  fuel model scaled by two factors (`configs/urban.yaml`). This stands in for
  structure-to-structure spread; it is not a model of it.

## Ensembles

A single run is close to deterministic, because the link-crossing noise is small. An ensemble
therefore also samples the uncertainty of the inputs: each run draws a wind-speed factor, a
wind-direction offset, a fuel-moisture factor, a rate-of-spread factor and optionally an
ignition offset, from the distributions in the scenario's `ensemble` section. The results are a
burn-probability map and the distribution of burned area with confidence intervals. Each run
has its own seed, so an ensemble is reproducible and does not depend on the number of worker
processes.

## Limitations

- **Surface fire only.** No crown fire and no spotting (embers carried across breaks), so the
  model should not be used for timber fires or where spotting drives spread.
- **No suppression.** Real fires are fought; simulated ones are not.
- **Wind at 3 km.** Real-fire winds come from the HRRR hourly analysis at 3 km resolution.
  Terrain-channelled winds below that scale are not represented, and they were the main source
  of error on the validation fires ([Results](results.md)).
- **Fire shape in strong wind.** The grid draws an elliptical fire accurately up to a
  length-to-breadth ratio of 2.1 (16 neighbours) or 1.4 (8 neighbours). Above that the ratio is
  capped: the head keeps its speed but the flanks run too wide. Each run reports the
  cell-hours spent under the cap (`lb_capped_cell_hours`), and the CLI warns.
- **US data only**, where 30 m LANDFIRE fuel maps exist.
- **Placeholder values.** Some parameters have no published source yet and carry flagged team
  values: holdover times, the urban factors, the minimum intensity that can cross a break, and
  default road and stream widths. Each is cited as such in its `configs/` file.

## References

- Albini, F. A. (1976). Estimating wildfire behavior and effects. USDA For. Serv. Gen. Tech.
  Rep. INT-30.
- Alexandridis, A., Vakalis, D., Siettos, C. I. & Bafas, G. V. (2008). A cellular automata model
  for forest fire spread prediction: the case of the wildfire that swept through Spetses Island
  in 1990. Appl. Math. Comput. 204, 191-201.
- Anderson, H. E. (1983). Predicting wind-driven wild land fire size and shape. USDA For. Serv.
  Res. Pap. INT-305.
- Andrews, P. L. (2012). Modeling wind adjustment factor and midflame wind speed for Rothermel's
  surface fire spread model. USDA For. Serv. Gen. Tech. Rep. RMRS-GTR-266.
- Byram, G. M. (1959). Combustion of forest fuels. In K. P. Davis (ed.), Forest Fire: Control
  and Use. McGraw-Hill.
- Cohen, J. D. & Deeming, J. E. (1985). The National Fire-Danger Rating System: basic equations.
  USDA For. Serv. Gen. Tech. Rep. PSW-82.
- Rothermel, R. C. (1972). A mathematical model for predicting fire spread in wildland fuels.
  USDA For. Serv. Res. Pap. INT-115.
- Scott, J. H. & Burgan, R. E. (2005). Standard fire behavior fuel models. USDA For. Serv. Gen.
  Tech. Rep. RMRS-GTR-153.
- Wilson, A. A. G. (1988). Width of firebreak that is necessary to stop grass fires: some field
  experiments. Can. J. For. Res. 18, 682-687.
