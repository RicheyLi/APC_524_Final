"""Summarise a WP 3.5 screening: sweep_eval records -> per-configuration selection tables.

Reads every ``scripts/sweep_eval.py`` JSON record under a directory (one record per region,
window, wind input, ``lb_scale`` and multiplier; a record with more seeds supersedes one with
fewer), applies the calibration's edge rule (a run that reaches the grid edge within its window
is rejected, and a multiplier with any rejected seed is not selectable), selects the multiplier
(and, when fitted, ``lb_scale``) by the mean objective over the seeds for given weights, and
prints Markdown tables: single-fire selections, joint selections (the mean objective of the two
fires at a shared multiplier and ``lb_scale``) and the transfer of a single-fire selection to
the other fire. The objective is recomputed from the two terms of each run, so one set of runs
serves every weighting.

    uv run python scripts/screen_summary.py runs/screen_wp35/raw --seeds 4 \\
        --fire-a lake_2024:27.5 --fire-a lake_2024:48.5 --fire-b silverado_2020:48
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

WINDS = ("centroid", "field", "ignition")


@dataclass(frozen=True)
class Point:
    """One (region, window, wind, lb_scale, multiplier) with its runs (one per seed)."""

    region: str
    window_h: float
    wind: str
    lb_scale: float
    m: float
    runs: tuple[dict[str, Any], ...]

    @property
    def n(self) -> int:
        return len(self.runs)

    @property
    def n_rejected(self) -> int:
        return sum(1 for r in self.runs if rejected(r, self.window_h))

    def mean(self, key: str) -> float:
        return sum(float(r[key]) for r in self.runs) / self.n

    def se(self, key: str) -> float:
        """Standard error of the seed mean (sample standard deviation / sqrt(n)); nan for one seed."""
        if self.n < 2:
            return math.nan
        mu = self.mean(key)
        var = sum((float(r[key]) - mu) ** 2 for r in self.runs) / (self.n - 1)
        return math.sqrt(var / self.n)

    def objective(self, w_overlap: float) -> float:
        """Mean over seeds of ``w_o (1 - J) + (1 - w_o) arrival``."""
        return (
            sum(w_overlap * (1.0 - r["jaccard"]) + (1.0 - w_overlap) * r["arrival_error"] for r in self.runs) / self.n
        )


def rejected(run: dict[str, Any], window_h: float) -> bool:
    """The calibration's edge rule: the run reached the grid edge within the window."""
    edge = run.get("reached_edge_h_after_ignition")
    return edge is not None and float(edge) <= window_h + 1e-9


def load_points(directory: Path) -> dict[tuple[str, float, str, float, float], Point]:
    """Every record under ``directory``, keyed by (region, window, wind, lb_scale, m).

    The runs of one key are pooled over records by seed (a seed run twice counts once, which
    ``sweep_eval --skip-seeds`` relies on); a run without a seed counts on its own.
    """
    pooled: dict[tuple[str, float, str, float, float], dict[Any, dict[str, Any]]] = {}
    for path in sorted(directory.glob("*.json")):
        rec = json.loads(path.read_text(encoding="utf-8"))
        lb = float(rec["params"].get("lb_scale", 1.0))
        for scan in rec["scan"]:
            key = (rec["region"], float(rec["window_hours"]), str(rec["wind"]), lb, float(scan["ros_multiplier"]))
            runs = pooled.setdefault(key, {})
            for run in scan["runs"]:
                runs.setdefault(run.get("seed", (path.name, len(runs))), run)
    return {key: Point(*key, runs=tuple(runs.values())) for key, runs in pooled.items()}


def selectable(p: Point | None, n_seeds: int) -> bool:
    """All seeds run and none rejected."""
    return p is not None and p.n >= n_seeds and p.n_rejected == 0


def select_single(
    points: dict[tuple[str, float, str, float, float], Point],
    fire: tuple[str, float],
    wind: str,
    lbs: Sequence[float],
    w_overlap: float,
    n_seeds: int,
) -> Point | None:
    """The selectable point of one fire with the lowest mean objective over ``lbs`` and every m."""
    cands = [
        p
        for (r, w, wd, lb, _), p in points.items()
        if (r, w) == fire and wd == wind and lb in lbs and selectable(p, n_seeds)
    ]
    return min(cands, key=lambda p: (p.objective(w_overlap), p.m), default=None)


def select_joint(
    points: dict[tuple[str, float, str, float, float], Point],
    fires: Sequence[tuple[str, float]],
    wind: str,
    lbs: Sequence[float],
    w_overlap: float,
    n_seeds: int,
) -> tuple[Point, ...] | None:
    """The shared (lb_scale, m) minimising the mean objective over ``fires``, selectable on every fire."""
    best: tuple[float, tuple[Point, ...]] | None = None
    ms = sorted({k[4] for k in points})
    for lb in lbs:
        for m in ms:
            ps = tuple(points.get((r, w, wind, lb, m)) for r, w in fires)
            if not all(selectable(p, n_seeds) for p in ps):
                continue
            pts = tuple(p for p in ps if p is not None)
            score = sum(p.objective(w_overlap) for p in pts) / len(pts)
            if best is None or score < best[0]:
                best = (score, pts)
    return None if best is None else best[1]


def fmt_point(p: Point | None, w_overlap: float) -> str:
    if p is None:
        return "none selectable | | | |"
    se = p.se("jaccard")
    se_s = "" if math.isnan(se) else f" ± {se:.3f}"
    return (
        f"{p.lb_scale:g} / {p.m:g} | {p.mean('jaccard'):.3f}{se_s} | {p.mean('area_ratio'):.2f} | "
        f"{p.mean('arrival_error'):.3f} | {p.objective(w_overlap):.3f}"
    )


def fmt_j(p: Point | None) -> str:
    """Mean Jaccard ± its SE, flagged when a seed was rejected or seeds are missing."""
    if p is None:
        return "not run"
    se = p.se("jaccard")
    txt = f"{p.mean('jaccard'):.3f}" + ("" if math.isnan(se) else f" ± {se:.3f}")
    if p.n_rejected:
        txt += f" (edge, {p.n_rejected}/{p.n} seeds)"
    elif p.n < 2:
        txt += " (1 seed)"
    return txt


def scan_table(
    points: dict[tuple[str, float, str, float, float], Point], fires: Iterable[tuple[str, float]]
) -> list[str]:
    """Raw scan: every point with J (± SE), area ratio, arrival error, seeds and rejected seeds."""
    lines = [
        "| fire | window (h) | wind | lb_scale | m | J ± SE | area ratio | arrival err | seeds | rejected (edge h) |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for fire in fires:
        for key in sorted(k for k in points if (k[0], k[1]) == fire):
            p = points[key]
            se = p.se("jaccard")
            edges = [r["reached_edge_h_after_ignition"] for r in p.runs if rejected(r, p.window_h)]
            edge_s = f"{p.n_rejected} ({min(edges):.1f})" if edges else "0"
            lines.append(
                f"| {p.region} | {p.window_h:g} | {p.wind} | {p.lb_scale:g} | {p.m:g} | {p.mean('jaccard'):.3f}"
                f"{'' if math.isnan(se) else f' ± {se:.3f}'} | {p.mean('area_ratio'):.2f} | "
                f"{p.mean('arrival_error'):.3f} | {p.n} | {edge_s} |"
            )
    return lines


def _fire(text: str) -> tuple[str, float]:
    region, _, hours = text.partition(":")
    return region, float(hours)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("directory", type=Path)
    ap.add_argument("--seeds", type=int, default=4, help="seeds a selectable point must have")
    ap.add_argument("--fire-a", type=_fire, action="append", required=True, help="region:window_h (repeatable)")
    ap.add_argument("--fire-b", type=_fire, required=True, help="region:window_h")
    ap.add_argument("--weights", type=float, action="append", help="w_overlap (repeatable; default 0.5 and 0.75)")
    ap.add_argument("--fitted-lb", default="0.641,1.0,1.5", help="lb_scale values of the 'fitted' design")
    ap.add_argument("--held-lb", type=float, default=1.0)
    ap.add_argument("--scan", action="store_true", help="also print the raw scan")
    args = ap.parse_args(argv)

    points = load_points(args.directory)
    weights = args.weights or [0.5, 0.75]
    designs = {f"held {args.held_lb:g}": [args.held_lb], "fitted": [float(x) for x in args.fitted_lb.split(",")]}
    b = args.fire_b
    out: list[str] = []
    if args.scan:
        out += ["## Raw scan", "", *scan_table(points, [*args.fire_a, b]), ""]
    for a in args.fire_a:
        others = [x for x in args.fire_a if x != a]
        other_cols = "".join(f" A {x[1]:g} h at same lb / m |" for x in others)
        out += [
            f"## Joint selection, fire A {a[1]:g} h + fire B {b[1]:g} h",
            "",
            f"| w_o | wind | lb_scale | lb / m | J A ± SE | J B ± SE | mean J |{other_cols} A alone: lb / m -> J B | "
            "B alone: lb / m -> J A |",
            "|---|---|---|---|---|---|---|" + "---|" * len(others) + "---|---|",
        ]
        for w in weights:
            for wind in WINDS:
                for name, lbs in designs.items():
                    joint = select_joint(points, [a, b], wind, lbs, w, args.seeds)
                    sa = select_single(points, a, wind, lbs, w, args.seeds)
                    sb = select_single(points, b, wind, lbs, w, args.seeds)
                    tb = None if sa is None else points.get((*b, wind, sa.lb_scale, sa.m))
                    ta = None if sb is None else points.get((*a, wind, sb.lb_scale, sb.m))
                    a_txt = "none" if sa is None else f"{sa.lb_scale:g} / {sa.m:g} -> {fmt_j(tb)}"
                    b_txt = "none" if sb is None else f"{sb.lb_scale:g} / {sb.m:g} -> {fmt_j(ta)}"
                    if joint is None:
                        out.append(f"| {w:g} | {wind} | {name} | none selectable | | | |" + " |" * len(others))
                        continue
                    pa, pb = joint
                    alt = "".join(f" {fmt_j(points.get((*x, wind, pa.lb_scale, pa.m)))} |" for x in others)
                    mean_j = (pa.mean("jaccard") + pb.mean("jaccard")) / 2
                    out.append(
                        f"| {w:g} | {wind} | {name} | {pa.lb_scale:g} / {pa.m:g} | {fmt_j(pa)} | {fmt_j(pb)} | "
                        f"{mean_j:.3f} |{alt} {a_txt} | {b_txt} |"
                    )
        out.append("")
    for a in args.fire_a:
        out += [
            f"## Fire A {a[1]:g} h + fire B {b[1]:g} h",
            "",
            "| w_o | wind | lb_scale | design | fire | lb / m | J ± SE | area ratio | arrival err | objective |",
            "|---|---|---|---|---|---|---|---|---|---|",
        ]
        for w in weights:
            for wind in WINDS:
                for name, lbs in designs.items():
                    joint = select_joint(points, [a, b], wind, lbs, w, args.seeds)
                    sa = select_single(points, a, wind, lbs, w, args.seeds)
                    sb = select_single(points, b, wind, lbs, w, args.seeds)
                    rows: list[tuple[str, str, Point | None]] = [
                        ("joint", "A", None if joint is None else joint[0]),
                        ("joint", "B", None if joint is None else joint[1]),
                        ("A alone", "A", sa),
                        ("A alone -> B", "B", None if sa is None else points.get((*b, wind, sa.lb_scale, sa.m))),
                        ("B alone", "B", sb),
                        ("B alone -> A", "A", None if sb is None else points.get((*a, wind, sb.lb_scale, sb.m))),
                    ]
                    for design, fire, p in rows:
                        flag = ""
                        if p is not None and p.n_rejected:
                            flag = f" (edge: {p.n_rejected} of {p.n} seeds)"
                        out.append(f"| {w:g} | {wind} | {name} | {design} | {fire} | {fmt_point(p, w)}{flag} |")
        out.append("")
    print("\n".join(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
