"""How the transfer degrades as the target adaptation block shrinks.

Motivation. The main protocol uses a data-set-specific adaptation budget:
30% of the training block by default, and 50% for gasoline. In practice one does not get to
choose that number: it is however many unlabelled target spectra the laboratory happened to measure.
This scan varies it from 10% to 90% of the training block and reports what sDOP and di-PLS
do, so the analysis can locate where the method stops working rather than only asserting
that it works at one budget.

Design
------
* The split is the main one: one permutation per repeat, 70/30, both domains share the index.
  Only the target spectra handed to the adaptation step change.
* The subsets are NESTED: one permutation of the training block per repeat, and the subset at
  fraction f is its first ``round(f * n_train)`` entries. Two consequences, both wanted --
  the curve is not polluted by subset-to-subset noise, and the f = 0.3 point is the SAME
  subset the main table uses, because `main_table.adapt_indices` draws from the identical
  stream. `--check` verifies that: at f = 0.3 the sDOP RMSEP must match the canonical
  `main_table_*.csv` digit for digit.
* The source calibration set is untouched at 70% of the samples: the question is how many
  target spectra are needed, not how many labelled source standards.
* M1 (supervised DOP) is carried as a reference arm: it is given the TRUE labels of the
  adaptation block at every fraction, so the scan can ask whether sDOP's pseudo-labels close
  the gap as the block grows. It is not a baseline to rank against, and its predictions come
  from `predict_all` at no extra fitting cost. As with the other non-sDOP arms the degeneracy
  flag never masks it.
* The kernel width is NOT rescaled when the block shrinks. `eps = clip(1/n_s, ...)` is frozen
  by the protocol and `n_s` is the source calibration size, so the kernel keeps the width the
  paper reports while the target spectra thin out. That is the intended reading of "fewer
  target samples": the estimator does not get to widen its kernel to compensate.
* di-PLS re-selects lambda at every fraction, by the same 10-fold CV on the source, because
  its regularisation strength depends on how much target data there is. Its folds are seeded
  by the repeat seed only, so the same folds are used across fractions (paired comparison).
* A run whose fitted model predicts, on the adaptation block, a mean outside the range of the
  calibration response is a degenerate fit and is excluded from the mean; the count is carried
  in the CSV as `n_degenerate` and printed, never dropped silently. The test block plays no
  part in that decision. See `fit_is_degenerate`.

Usage
-----
    python experiments/target_fraction_scan.py --jobs 10
    python experiments/target_fraction_scan.py --jobs 10 --check     # protocol fraction only
    python experiments/target_fraction_scan.py --jobs 10 --dataset "Gasoline S1 spec1->spec2"
"""

from __future__ import annotations

import argparse
import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from experiments.main_table import (  # noqa: E402
    APPENDIX_DATASETS, DATASETS, _pin_blas, lambda_search, predict_all, sdop_params, slug,
    split_indices,
)
from experiments.protocol import (  # noqa: E402
    ADAPT_SEED_OFFSET, N_REPEATS, SEED, adapt_fraction, fixed_lv,
)
from src.eval import evaluate  # noqa: E402
from src.sdop import SDOP  # noqa: E402

RES = ROOT / "experiments" / "results"
ALL_FRACTIONS = tuple(round(0.1 * i, 1) for i in range(1, 10))
ARMS = ("PLS", "DMC", "QM only", "sDOP", "di-PLS", "M1 DOP")


def subset(idx_tr: np.ndarray, seed: int, fraction: float) -> np.ndarray:
    """Nested subset of the training block: the first k of one fixed permutation.

    Same stream as `main_table.adapt_indices`, so at the protocol's fraction this returns
    exactly the block the main table used.
    """
    order = np.random.default_rng(seed + ADAPT_SEED_OFFSET).permutation(idx_tr.size)
    k = max(2, int(round(fraction * idx_tr.size)))
    return np.sort(idx_tr[order[:k]])


def fit_is_degenerate(X_tr: np.ndarray, y_tr: np.ndarray, X_adapt: np.ndarray,
                      lv: int) -> tuple[bool, float]:
    """Label-free check that the fitted model is a model at all.

    A projection can remove the level from the source calibration spectra without putting
    it back, and then every prediction is displaced by a constant that has nothing to do
    with the target block. The signature is visible without any reference value: the model
    predicts values for the adaptation spectra that lie outside the range of the calibration
    response. On gasoline, one split of the 90% point does exactly that --- it predicts a
    mean of 3.0 when every calibration standard lies between 9.9 and 29.8 --- and its test
    RMSEP is 13.6 against 0.65--2.13 for the other nine.

    The rule is therefore: **a run whose mean prediction on the adaptation block falls
    outside the calibration range is a degenerate fit and is excluded from the mean**, and
    the count of such runs is reported rather than dropped silently. It is decided from
    calibration and adaptation data only; the test block plays no part, so it cannot be
    tuned to make a result look better. It fires on 1 of 90 gasoline runs, 0 of 90 on the
    tablets and corn, and 0 of 120 runs of the main table.

    Returns ``(degenerate, mean_prediction)``.
    """
    model = SDOP(**sdop_params(lv, int(np.asarray(y_tr).size)))
    mean_pred = float(np.mean(model.fit(X_tr, y_tr, X_adapt).predict(X_adapt)))
    lo, hi = float(np.min(y_tr)), float(np.max(y_tr))
    return not (lo <= mean_pred <= hi), mean_pred


def run_cell(label: str, loader, fractions, repeats: int, pool) -> list[dict]:
    ds = loader()
    X_s = np.asarray(ds["X_s"], float)
    X_t = np.asarray(ds["X_t"], float)
    y = np.asarray(ds["y_s"], float).ravel()
    lv = fixed_lv(label)
    rows = []
    for rep in range(repeats):
        seed = SEED + rep
        idx_tr, idx_te = split_indices(y.size, seed)
        X1_tr, y_tr = X_s[idx_tr], y[idx_tr]
        X1_te, X2_te, y_te = X_s[idx_te], X_t[idx_te], y[idx_te]
        line = []
        for f in fractions:
            idx_ad = subset(idx_tr, seed, f)
            X2_ad, y_ad = X_t[idx_ad], y[idx_ad]
            degenerate, mean_pred = fit_is_degenerate(X1_tr, y_tr, X2_ad, lv)
            lam, _ = lambda_search(X1_tr, y_tr, X2_ad, lv, seed, pool)
            preds = predict_all(X1_tr, y_tr, X2_ad, y_ad, X2_te, lv, lam, X_src_te=X1_te)
            row = {"dataset": label, "repeat": rep, "fraction": f,
                   "n_train": int(idx_tr.size), "n_adapt": int(idx_ad.size),
                   "pred_adapt_mean": f"{mean_pred:.10g}",
                   "degenerate": int(degenerate), "lambda": f"{lam:.10g}"}
            for m in ARMS:
                row[f"{m}_rmse"] = f"{evaluate(preds[m], y_te)['RMSE']:.10g}"
            rows.append(row)
            line.append(f"f={f:.1f}({idx_ad.size}):{float(row['sDOP_rmse']):.3f}"
                        + ("*" if degenerate else ""))
        print(f"  {label.split('(')[0].strip()} repeat {rep + 1}/{repeats}  "
              + "  ".join(line), flush=True)
    return rows


def summarise(rows: list[dict]) -> list[dict]:
    """Mean over the runs in which each arm's own fit is a model of the block.

    The degeneracy flag is a property of the sDOP fit, so it masks that arm and nothing
    else. Dropping the whole run would also drop the baselines measured on the same split,
    and those are valid measurements of the baselines: the untransferred model does not read
    the adaptation block at all, so discarding its value there would bend a line that is
    flat by construction (3.65 instead of 3.89 at the 90% point of gasoline).
    `n_valid` and `n_degenerate` count sDOP.
    """
    out = []
    for label in dict.fromkeys(r["dataset"] for r in rows):
        for f in dict.fromkeys(r["fraction"] for r in rows if r["dataset"] == label):
            allrows = [r for r in rows if r["dataset"] == label and r["fraction"] == f]
            sel = [r for r in allrows if int(r["degenerate"]) == 0]
            rec = {"dataset": label, "fraction": f, "n_adapt": sel[0]["n_adapt"],
                   "n_valid": len(sel), "n_degenerate": len(allrows) - len(sel)}
            for m in ARMS:
                use = sel if m == "sDOP" else allrows
                v = np.array([float(r[f"{m}_rmse"]) for r in use])
                rec[f"{m}_mean"] = f"{v.mean():.10g}"
                rec[f"{m}_sd"] = f"{v.std(ddof=1):.10g}"
                rec[f"{m}_se"] = f"{v.std(ddof=1) / np.sqrt(v.size):.10g}"
                rec[f"{m}_median"] = f"{np.median(v):.10g}"
                rec[f"{m}_iqr"] = f"{np.subtract(*np.quantile(v, [0.75, 0.25])):.10g}"
            out.append(rec)
    return out


def check(rows: list[dict]) -> int:
    """At each data set's own budget the sDOP column must reproduce the canonical table."""
    bad = 0
    for label, _ in DATASETS:
        fraction = adapt_fraction(label)
        path = RES / f"main_table_{slug(label)}.csv"
        if not path.exists():
            print(f"  {label}: no canonical file at {path.name}, skipped")
            bad += 1
            continue
        canon = {int(r["repeat"]): float(r["sDOP_rmse"])
                 for r in csv.DictReader(path.open(encoding="utf-8"))}
        mine = {r["repeat"]: float(r["sDOP_rmse"]) for r in rows
                if r["dataset"] == label and float(r["fraction"]) == fraction}
        diffs = [abs(mine[k] - canon[k]) for k in sorted(mine) if k in canon]
        worst = max(diffs) if diffs else float("nan")
        ok = bool(diffs) and worst < 5e-4
        print(f"  {label}: f={fraction:.2f} vs canonical, {len(diffs)} repeats, "
              f"worst |diff| = {worst:.2e}  {'OK' if ok else 'MISMATCH'}")
        bad += 0 if ok else 1
    return bad


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--jobs", type=int, default=1, help="processes for the lambda folds")
    ap.add_argument("--repeats", type=int, default=N_REPEATS)
    ap.add_argument("--check", action="store_true",
                    help="run each data set at its protocol fraction and compare with the canonical table")
    ap.add_argument("--resummarise", action="store_true",
                    help="rebuild the summary from the existing per-repeat CSV, no fitting")
    ap.add_argument("--dataset", default=None,
                    help="scan one cell instead of the three body cells; give its label or "
                         "an unambiguous part of it (the appendix cells are searched too)")
    ap.add_argument("--csv", default=None,
                    help="per-repeat CSV name; defaults to target_fraction_scan.csv, or to a "
                         "per-cell name when --dataset is given")
    args = ap.parse_args()

    if args.resummarise:
        args.csv = args.csv or "target_fraction_scan.csv"
        path = RES / args.csv
        rows = list(csv.DictReader(path.open(encoding="utf-8")))
        recs = summarise(rows)
        out = RES / args.csv.replace(".csv", "_summary.csv")
        with out.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(recs[0].keys()))
            w.writeheader()
            w.writerows(recs)
        print(f"rebuilt {out.relative_to(ROOT)} from {path.name}, {len(recs)} rows")
        return 0

    datasets = list(DATASETS)
    if args.dataset:
        # A cell outside the body table is a legitimate place to ask whether a shape in the
        # scan is a property of the data set or of one instrument direction, so the appendix
        # registry is searched as well. The match must be unique: two cells whose labels both
        # contain the key would otherwise be scanned into one file without saying so.
        every = list(DATASETS) + list(APPENDIX_DATASETS)
        hits = [d for d in every if d[0] == args.dataset]
        if not hits:
            key = args.dataset.lower()
            hits = [d for d in every if key in d[0].lower()]
        if len(hits) != 1:
            print(f"--dataset {args.dataset!r} matched {len(hits)} cells:")
            for label, _ in hits:
                print(f"  {label}")
            return 2
        datasets = hits
    csv_name = args.csv or ("target_fraction_scan.csv" if not args.dataset
                            else f"target_fraction_scan_{slug(datasets[0][0])}.csv")

    fractions = (tuple(sorted({adapt_fraction(label) for label, _ in DATASETS}))
                 if args.check else ALL_FRACTIONS)
    _pin_blas()
    pool = ProcessPoolExecutor(max_workers=args.jobs) if args.jobs > 1 else None
    rows = []
    try:
        for label, loader in datasets:
            print(f"\n== {label} ==", flush=True)
            rows += run_cell(label, loader, fractions, args.repeats, pool)
    finally:
        if pool is not None:
            pool.shutdown()

    if args.check:
        return 1 if check(rows) else 0

    for name, recs in (("per-repeat", rows), ("summary", summarise(rows))):
        path = RES / (csv_name if name == "per-repeat"
                      else csv_name.replace(".csv", "_summary.csv"))
        with path.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(recs[0].keys()))
            w.writeheader()
            w.writerows(recs)
        print(f"\nwrote {path.relative_to(ROOT)}")

    recs = summarise(rows)
    print("\nRMSEP by adaptation fraction (mean over repeats, degenerate fits excluded)")
    print(f"{'dataset':<22}{'n':>5}" + "".join(f"{f:>9.1f}" for f in fractions))
    for label in dict.fromkeys(r["dataset"] for r in rows):
        sel = [s for s in recs if s["dataset"] == label]
        for m in ("sDOP", "di-PLS"):
            print(f"{label.split('(')[0].strip() + ' ' + m:<22}{sel[0]['n_adapt']:>5}"
                  + "".join(f"{float(s[f'{m}_mean']):>9.3f}" for s in sel))
        dropped = [f"{s['fraction']}:{s['n_degenerate']}" for s in sel if s["n_degenerate"]]
        if dropped:
            print(f"{'  degenerate fits':<22}{'':>5}" + "  " + ", ".join(dropped))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
