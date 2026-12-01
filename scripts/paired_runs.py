"""Paired difference of a per-run score between two validation ensembles (WP 3.5).

Two ensembles of ``scripts/validate.py`` with the same seeds (``_runs.csv``) differ only in their
parameters, so each run of one has a twin in the other with the same link thresholds and input
perturbations. The difference of a per-run score (e.g. ``jaccard_window``), averaged over the
seeds where neither twin reached the grid edge, with a percentile bootstrap interval that
resamples the pairs together (:func:`wildfire_sim.metrics.paired_difference_ci`), is much tighter
than the two ensembles' separate intervals.

Usage::

    uv run python scripts/paired_runs.py docs/img/validation/lake_2024_rothermel_wp35_joint_runs.csv \\
        docs/img/validation/lake_2024_rothermel_wp35_before_runs.csv --column jaccard_window
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

from wildfire_sim.metrics import paired_difference_ci


def scores(path: Path, column: str) -> dict[str, float]:
    """Seed -> score of the runs of ``path`` that stayed inside the grid (the edge rule)."""
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    if rows and column not in rows[0]:
        raise ValueError(f"{path} has no column {column!r}")
    return {r["seed"]: float(r[column]) for r in rows if math.isnan(float(r["reached_edge_s"] or "nan"))}


def paired(a: Path, b: Path, column: str, level: float = 0.95, seed: int = 0) -> tuple[float, float, float, int]:
    """Mean of ``a - b`` over the seeds inside the grid in both, its interval and the pair count.

    Raises:
        ValueError: The column is missing, or no seed is inside the grid in both ensembles.
    """
    x, y = scores(a, column), scores(b, column)
    common = [s for s in x if s in y]
    if not common:
        raise ValueError("no seed stayed inside the grid in both ensembles")
    mean, lo, hi = paired_difference_ci([x[s] for s in common], [y[s] for s in common], level, seed=seed)
    return mean, lo, hi, len(common)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("a", type=Path, help="_runs.csv of the first ensemble")
    ap.add_argument("b", type=Path, help="_runs.csv of the second ensemble (the difference is a - b)")
    ap.add_argument("--column", default="jaccard_window", help="per-run score (default jaccard_window)")
    ap.add_argument("--level", type=float, default=0.95, help="interval level (default 0.95)")
    args = ap.parse_args(argv)
    try:
        mean, lo, hi, n = paired(args.a, args.b, args.column, args.level)
    except ValueError as exc:
        print(f"paired_runs: {exc}")
        return 1
    print(f"{args.column}: a - b = {mean:+.4f} [{lo:+.4f}, {hi:+.4f}] over {n} seeds inside the grid in both")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
