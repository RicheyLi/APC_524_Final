"""Simulate a wind-driven grass fire, animate it, and map its burn probability.

Needs only the core install (``uv sync``): no downloads and no optional extras. Usage::

    uv run python examples/basic_fire.py

The fire starts in the middle of a flat 3 km x 3 km grassland (30 m cells) and burns for two hours
in an 8 m/s wind from the west, as described in ``configs/scenarios/uncertain_wind.yaml``. Writes to
``runs/basic_fire/`` (change it with ``--out``):

* ``fire.gif``: the fire spreading
* ``arrival.png``: when the fire reached each cell
* ``burn_probability.png``: the fraction of an ensemble of runs, each with slightly different
  wind, rate of spread and ignition point, that burned each cell
"""

from __future__ import annotations

import argparse
from pathlib import Path

from wildfire_sim import ensemble, sim, viz
from wildfire_sim.config import load_scenario

SCENARIO = Path(__file__).resolve().parents[1] / "configs" / "scenarios" / "uncertain_wind.yaml"
M2_PER_HA = 1e4


def main(argv: list[str] | None = None) -> None:
    """Run the example; ``argv`` defaults to the command line."""
    parser = argparse.ArgumentParser(description="Simulate, animate and map a wind-driven grass fire.")
    parser.add_argument("--out", type=Path, default=Path("runs/basic_fire"), help="output directory")
    parser.add_argument("--seed", type=int, default=1, help="random seed of the animated run")
    parser.add_argument("--n-runs", type=int, default=20, help="number of runs in the ensemble (at least 2)")
    args = parser.parse_args(argv)
    if args.n_runs < 2:
        parser.error("--n-runs must be at least 2 (a confidence interval needs two runs)")

    # 1. A scenario file describes the landscape, weather, spread rule and ignition.
    scenario = load_scenario(SCENARIO)

    # 2. One run. The seed fixes every random draw, so the same seed gives the same fire.
    result = sim.run(scenario, seed=args.seed)
    cell_area_m2 = result.grid.dx**2
    print(f"One run: {result.burned_mask.sum() * cell_area_m2 / M2_PER_HA:.1f} ha burned")
    viz.save_figure(viz.plot_arrival(result), args.out / "arrival.png")
    viz.animate(result, args.out / "fire.gif")

    # 3. An ensemble: each run has its own seed, and draws its own wind, rate of spread and ignition
    #    point from the spreads set in the scenario's `ensemble` section.
    runs = ensemble.run_ensemble(scenario, n_runs=args.n_runs, base_seed=0, n_workers=1)
    mean, low, high = ensemble.mean_ci(runs.burned_area_m2 / M2_PER_HA)
    print(f"{args.n_runs} runs: mean {mean:.1f} ha burned (95 % CI {low:.1f} to {high:.1f} ha)")
    viz.save_figure(
        viz.plot_burn_probability(runs.burn_probability, result.grid.dx),
        args.out / "burn_probability.png",
    )

    print(f"Figures written to {args.out}")


if __name__ == "__main__":
    main()
