"""Recompute the simulation table statistics from a completed sweep.

Reads `results/base_loading_nogain/simulation_base/sweep.csv`, written by
`run_experiment.py`, and reports for every arm: mean RMSEP over repeats, its standard
error, the difference from sDOP, and the p value of a two-sided paired t-test against
sDOP over the same repeats.

Note on the p values
--------------------
A ten-repeat paired t-test can return |t| far above n - 1 = 9, because
t = mean(d) / (sd(d)/sqrt(n)) is unbounded when the per-repeat differences are nearly
constant. The |t| <= n - 1 bound belongs to the sign test, not to this one, so these are
ordinary two-sided p values with no floor applied.

Run:
    python recompute_table_p.py
"""

from __future__ import annotations

import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

sys.dont_write_bytecode = True

# Anchored to this file so the script works from any working directory.
SWEEP = (Path(__file__).resolve().parent
         / "results" / "base_loading_nogain" / "simulation_base" / "sweep.csv")
REF = "M4_sdop"

# (display label, method key)
ARMS = [
    ("PLS", "M0_pls"),
    ("DMC", "M8_dmc"),
    ("QM only", "M5_qm_only"),
    ("di-PLS", "M3_dipals"),
    ("sDOP", REF),
    ("projection only", "M6_proj_only"),
    ("DOP", "M1_dop"),
    ("source model, source test", "M7_indomain"),
    ("sDOP, source test", "M9_sdop_source"),
]


def main() -> None:
    if not SWEEP.exists():
        raise SystemExit(
            f"missing {SWEEP}; run run_experiment.py on "
            f"configs/base_config.json first"
        )

    per: dict[str, dict[int, float]] = defaultdict(dict)
    with SWEEP.open() as fh:
        for row in csv.DictReader(fh):
            per[row["method"]][int(row["seed"])] = float(row["RMSE"])

    seeds = sorted(per[REF])
    n = len(seeds)
    print(f"{SWEEP}  n_repeats={n}\n")

    ref = np.array([per[REF][s] for s in seeds])
    header = f"{'arm':<28}{'RMSEP':>10}{'SE':>9}{'delta':>9}{'p':>12}"
    print(header)
    print("-" * len(header))

    for label, key in ARMS:
        x = np.array([per[key][s] for s in seeds])
        mean = float(x.mean())
        se = float(x.std(ddof=1) / np.sqrt(n)) if n > 1 else float("nan")
        delta = mean - float(ref.mean())
        if key == REF or n < 2:
            p_txt = "--"
        else:
            p_txt = f"{float(stats.ttest_rel(x, ref).pvalue):.3g}"
        print(f"{label:<28}{mean:>10.3f}{se:>9.4f}{delta:>+9.3f}{p_txt:>12}")


if __name__ == "__main__":
    main()
