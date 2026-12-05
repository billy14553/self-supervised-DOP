"""Single entry point for the real-data main table.

One script, one protocol, no variants. Everything the paper's real-data table needs:

  SPLIT   one random 70/30 partition per repeat (`rng.permutation(n)`), the SAME indices
          for both domains: source-train -> calibration (with y), target-train ->
          adaptation (spectra only), test -> evaluation only. 10 repeats by default.
  LV      FROZEN per dataset (protocol.FIXED_LV): tablet 5 / corn 7 / gasoline 8, shared
          by all methods. There is no LV search in this script; the values and the rule
          that produced them live in protocol.py.
  LAMBDA  di-PLS lambda re-selected in EVERY repeat: 10-fold CV on the source training
          split, 24 lambdas >= 0, minimal CV error (the original paper's rule). The
          adaptation spectra are fixed in every fold, as in AC 2018.
  STATS   mean +/- SE over repeats, plus paired t-tests against sDOP.
  ARMS    PLS / QM only / sDOP / di-PLS, plus M7 = the SAME PLS model applied to the
          source test block. M7 is not a transfer method; it is the in-domain reference
          line, and `M7 - X` for any transfer arm X is what the transfer costs. It adds
          one matmul, not one model (the PLS fit is shared with the PLS arm).

Usage:

    python experiments/main_table.py tablet --repeats 1 --tag timing  # timing run
    python experiments/main_table.py all                             # 10 repeats each
    python experiments/main_table.py --appendix --repeats 10 --jobs 10   # 10 appendix cells

Outputs (per dataset, then merged -- one file per dataset, so rerunning a single cell
cannot overwrite another):
    experiments/results/main_table_<slug>.csv       one row per repeat
    experiments/results/main_table_<slug>_raw.csv   per-fold lambda-search errors
    experiments/results/main_table_summary.csv      mean +/- SE and paired t
A `--tag` run writes `<slug>_<tag>.csv` and `main_table_summary_<tag>.csv` instead, so the
canonical body table is never overwritten by a timing, ablation or appendix run.
"""

from __future__ import annotations

import csv
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

from experiments.real_common import (  # noqa: E402
    GASOLINE_RANGE, TABLET_RANGE_WIDE, load_corn, load_gasoline, load_tablet,
)
from experiments.protocol import (  # noqa: E402
    ADAPT_SEED_OFFSET, CV_FOLDS, LAMBDA_GRID, N_REPEATS, SDOP_KERNEL_WIDTH_RULE, SEED,
    TARGET_ADAPT_FRACTION, TRAIN_FRACTION, UDOP_NCOMP, UDOP_SVD_MAX, adapt_fraction,
    fixed_lv, sdop_params,
)
from src.baselines import (  # noqa: E402
    run_dipals, run_dmc, run_dop, run_projection_only, run_qm_only, run_udop,
)
from src.eval import evaluate  # noqa: E402
from src.pls import PLS  # noqa: E402
from src.sdop import SDOP  # noqa: E402

METHODS = ("PLS", "DMC", "QM only", "sDOP", "di-PLS", "M2 uDOP", "M1 DOP",
           "M7 in-domain")

# M1 / M2: the two arms a transfer study is asked about first, and neither is answerable
# from a table that only holds PLS, QM-only and di-PLS.
#
#   M2 uDOP  the closest published unsupervised baseline.
#   M1 DOP   a REFERENCE line, not a baseline: DOP driven by the true labels of the whole
#            adaptation block. Read it the same way as M7 -- never ranked against arms that
#            are not allowed those labels. It uses the whole block rather than the five
#            standards of di-PLS's own design, so the split stays identical to every other
#            arm and only the available information differs.
#
# Both are implemented in src/baselines.py. Neither needs the lambda search, so they add a
# few milliseconds per repeat, not a second pass over the grid.
DOP_REFERENCE_COUNT = None       # None = the whole adaptation block (see dop_pred)
# uDOP's basis size lives in protocol.py (UDOP_SVD_MAX / UDOP_SVD_FRACTION) because the cap
# is part of the method's definition, not a per-dataset setting; run_udop applies it.

# M7 is not a transfer method and not a competitor: it is the SAME source-domain PLS
# model as the `PLS` arm, evaluated on the SOURCE test block
# instead of the target one. It answers "how much does the transfer cost?" -- the gap
# between it and every transfer arm is the price of changing instrument, and it is the
# reference line the other rows should be read against.
#
# It costs nothing: `predict_all` fits PLS once and predicts two blocks with it, so the
# arm adds one matmul, not one model. Keeping it in `METHODS` also gives it a paired
# t-test against sDOP, which is the residual transfer cost.
M7 = "M7 in-domain"

# The 2x2 ablation: M0 / M5 / M6 / M4 separate the two ingredients of sDOP on the
# SAME splits, the same frozen LV and the same lambda as the main table. M6 is the
# projection driven by UNALIGNED pseudo-responses -- identical to sDOP except that the
# quantile map is replaced by the identity, so M4 - M6 is what QM contributes *inside*
# the projection and M4 - M5 is what the projection adds *after* QM. Adding M6 to the
# method list is therefore the whole experiment; nothing else changes.
ABLATION_METHODS = ("PLS", "QM only", "proj only", "sDOP", "M7 in-domain")
REFERENCE = "sDOP"

# Set by `--ablation`. A module-level flag rather than a parameter threaded through four
# functions: `run_dataset` is called from `main` only and there is no second entry point,
# so the flag cannot leak between a full run and an ablation run inside one process.
ABLATION = False


def active_methods() -> tuple:
    return ABLATION_METHODS if ABLATION else METHODS


# --- the predictors ------------------------------------------------------------------

_SDOP_CFG = {"rank_mode": "variance", "dop_explained_variance": 0.99,
             "dop_projection_rank": 3, "max_projection_rank": None}


def qm_only_pred(X_fit, y_fit, X_adapt, X_query, lv):
    cfg = dict(_SDOP_CFG, pls_components=lv)
    pred, _ = run_qm_only(X_fit, y_fit, X_adapt, X_query, cfg)
    return np.asarray(pred, dtype=float).ravel()


def dmc_pred(X_fit, y_fit, X_adapt, X_query, lv):
    """M8: direct mean correction -- the mean spectral offset of the adaptation block.

    The simplest correction in the table, and the one that has to be in it: it uses the
    same unlabelled information as every other transfer baseline (one mean spectrum per
    domain), and it removes the term the error decomposition says carries most of the
    untransferred error. Anything sDOP gains on top of this row is what the projection
    contributes beyond a level shift.
    """
    cfg = dict(_SDOP_CFG, pls_components=lv)
    pred, _ = run_dmc(X_fit, y_fit, X_adapt, X_query, cfg)
    return np.asarray(pred, dtype=float).ravel()


def proj_only_pred(X_fit, y_fit, X_adapt, X_query, lv):
    """M6: same projection loop as sDOP, unaligned pseudo-responses (no quantile map).

    Shares `sdop_params` on purpose: the two arms have to differ in exactly one place --
    the quantile map -- otherwise M4 - M6 stops isolating the QM step and starts mixing in
    a kernel-width change.
    """
    n_cal = int(np.asarray(y_fit).size)
    cfg = dict(_SDOP_CFG, pls_components=lv, n_iter=1,
               kernel_width=sdop_params(lv, n_cal)["kernel_width"])
    pred, _ = run_projection_only(X_fit, y_fit, X_adapt, X_query, cfg)
    return np.asarray(pred, dtype=float).ravel()


def sdop_pred(X_fit, y_fit, X_adapt, X_query, lv):
    """sDOP with the protocol's kernel width, resolved from the calibration size.

    The signature deliberately has no `eps` argument: the kernel width must be resolved
    inside, because the library default of 1.0 is outside the range the DOP paper calls
    usable.
    """
    model = SDOP(**sdop_params(lv, int(np.asarray(y_fit).size)))
    return model.fit(X_fit, y_fit, X_adapt).predict(X_query)


def dipals_pred(X_fit, y_fit, X_adapt, X_query, lv, lam):
    cfg = {"pls_components": lv, "dipls_lambda": float(lam), "dipls_center_mode": "target"}
    pred, _ = run_dipals(X_fit, y_fit, X_adapt, X_query, cfg)
    return np.asarray(pred, dtype=float).ravel()

DATASETS = [
    ("Tablet API (inst1->inst2, 1100-1800 nm)",
     lambda: load_tablet("api", TABLET_RANGE_WIDE)),
    # Corn: mp6 -> m5, the ordered pair with the largest untransferred error (M0 = 2.967;
    # mp5->m5 2.842, m5->mp5 2.099, m5->mp6 1.707, mp5->mp6 0.649, mp6->mp5 0.642). The
    # criterion uses M0 only and never looks at a transfer arm, so the body row is the
    # hardest cell in the set rather than the most favourable one. All six ordered pairs
    # are reported in the appendix; see APPENDIX_DATASETS below.
    ("Corn starch (mp6->m5)",
     lambda: load_corn(("mp6", "m5"), "starch")),
    ("Gasoline S1 (spec2->spec1, 800-1400 nm)",
     lambda: load_gasoline(("spec2", "spec1"), "S1", GASOLINE_RANGE)),
]

# --- appendix: the same protocol on the cells the body table cannot hold --------------
# The body table is three rows because that is what fits on a page, not because those are
# the only cells that exist. The appendix answers the obvious follow-up question -- "is this
# one lucky property / one lucky instrument direction?" -- with the SAME split rule, the SAME
# per-family frozen LV (protocol.fixed_lv matches on the family word, so a property cell
# cannot drift to its own LV) and the SAME lambda search.
#
# 10 cells: corn 6 ordered pairs x starch, gasoline 2 directions x S1, tablet API in both
# directions at 1100-1800 nm. `Tablet API` is deliberately repeated: it is the one cell that also
# appears in the body table, so the appendix run doubles as a bit-for-bit reproduction
# check of the body row. If those two disagree, the appendix is not trustworthy.
#
# Corn's six pairs are all ordered pairs of {m5, mp5, mp6} -- both directions of each
# instrument pair, because the transfer direction is not symmetric and averaging over it
# would hide exactly the effect being claimed.
_CORN_INSTRUMENTS = ("m5", "mp5", "mp6")
# Display names, because `TABLET_PROPERTIES` is lowercase and the body row is "Tablet API".
_TABLET_DISPLAY = {"api": "API", "weight": "weight", "hardness": "hardness"}
APPENDIX_DATASETS = (
    # Tablet: API only. Weight and hardness are outside the scope of this study because
    # NIR predicts both poorly on this data set (negative R2 under M0), so those cells
    # would compare the reference properties rather than the transfer methods. The body's
    # tablet row is API, and the appendix follows it.
    #
    # Both directions are included. Every tablet is measured on both instruments, so
    # inst2->inst1 is a complete cell; omitting it would leave the tablet grid
    # inconsistent with corn and gasoline, which enumerate their ordered pairs. The
    # direction is carried in the label head (as for corn) because the slug is built from
    # the head and two directions would otherwise collide on `tablet_api`.
    [(f"Tablet {_TABLET_DISPLAY['api']} {a}->{b} (1100-1800 nm)",
      (lambda a=a, b=b: load_tablet("api", TABLET_RANGE_WIDE, (a, b))))
     for a, b in (("inst1", "inst2"), ("inst2", "inst1"))]
    + [(f"Corn starch {a}->{b} (1100-2498 nm)",
        (lambda a=a, b=b: load_corn((a, b), "starch")))
       for a in _CORN_INSTRUMENTS for b in _CORN_INSTRUMENTS if a != b]
    + [(f"Gasoline S1 {a}->{b} (800-1400 nm)",
        (lambda a=a, b=b: load_gasoline((a, b), "S1", GASOLINE_RANGE)))
       for a in ("spec1", "spec2") for b in ("spec1", "spec2") if a != b]
)


def slug(label: str) -> str:
    """Filename-safe slug. The body labels' slugs are unchanged by the sanitiser.

    The appendix labels carry an instrument direction (`m5->mp5`), and `>` is not a legal
    filename character on Windows -- an unsanitised slug would either crash the write or,
    worse, collapse two cells onto one file. Everything outside [a-z0-9] becomes `_`.
    """
    head = label.split("(")[0].strip().lower()
    out = "".join(c if (c.isalnum() and c.isascii()) else "_" for c in head)
    while "__" in out:
        out = out.replace("__", "_")
    return out.strip("_")


def split_indices(n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """One random 70/30 partition, shared by both domains."""
    idx = np.random.default_rng(seed).permutation(n)
    n_tr = int(round(TRAIN_FRACTION * n))
    return idx[:n_tr], idx[n_tr:]


def adapt_indices(idx_tr: np.ndarray, seed: int,
                  fraction: float = TARGET_ADAPT_FRACTION) -> np.ndarray:
    """The target adaptation block: a random subset of the training block.

    The source calibration set keeps the whole 70% block; only the target spectra handed to
    the adaptation step are thinned, because that is the asymmetry of the real problem --
    labelled source standards are cheap, unlabelled target spectra are not. The subset is
    drawn from its own stream so it does not follow the split order (see
    `protocol.ADAPT_SEED_OFFSET`), and it is a deterministic function of the repeat seed.

    `fraction` is the budget for one data set; callers pass `protocol.adapt_fraction(label)`,
    which is 0.30 except for gasoline at 0.50.
    """
    n_ad = max(2, int(round(fraction * idx_tr.size)))
    order = np.random.default_rng(seed + ADAPT_SEED_OFFSET).permutation(idx_tr.size)
    return np.sort(idx_tr[order[:n_ad]])


def _lambda_fold(payload) -> list[float]:
    """CV RMSE at every lambda for ONE fold. Module-level so it can be pickled.

    Separate folds are the only unit that parallelises: pycaltransfer's NIPALS loop is
    Python-level, so threads give a measured 1.0x speedup. Processes do help.
    """
    Xf, yf, Xa, Xq, yq, lv = payload
    out = []
    for lam in LAMBDA_GRID:
        p = dipals_pred(Xf, yf, Xa, Xq, lv, lam)
        out.append(float(np.sqrt(np.mean((p - yq) ** 2))))
    return out


def _worker_init() -> None:
    """Pin every worker to one BLAS thread.

    On POSIX this is the mechanism that works. On Windows it is a no-op: the child is
    spawned, imports this module (which does `import numpy` at the top) and initialises
    BLAS *before* the initializer runs, so the environment it sets is read too late.
    `_pin_blas()` is what actually pins them -- see its docstring.
    """
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[var] = "1"


_PINNED = None


def _pin_blas(n_threads: int = 1) -> None:
    """Single-thread BLAS in this process AND in every child. Call once, from `main`.

    Two mechanisms, because neither alone covers both processes on Windows:

      * `os.environ` is read by a child's BLAS at initialisation, and a spawned child
        inherits the parent's environment. Setting it here therefore pins the workers.
        It does NOT affect this process, whose BLAS already read the environment.
      * `threadpoolctl.threadpool_limits` retunes libraries that are already loaded,
        which is the only way to pin this process after `import numpy`.

    Why it matters: these matrices are 351-700 wide -- far too small to pay for a thread
    pool -- and workers x threads oversubscribe the machine, so `--jobs` buys little
    without pinning. The 24-lambda x 10-fold search is 240 such fits per repeat.
    """
    global _PINNED
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[var] = str(n_threads)
    if _PINNED is not None:
        return
    try:
        from threadpoolctl import threadpool_limits
    except Exception:                      # threadpoolctl is optional
        return
    # Deliberately not a `with` block: the limits must stay applied for the whole run,
    # so the object is kept alive in a module global instead of being collected.
    _PINNED = threadpool_limits(n_threads)


def lambda_search(X_tr, y_tr, X_adapt, lv, seed, pool=None) -> tuple[float, dict]:
    """di-PLS lambda by 10-fold CV on the source, at the FROZEN LV.

    The adaptation spectra are the whole target training split in every fold (they are
    unlabelled, so holding some out would throw information away). Returns the lambda
    with the smallest mean CV error plus the full per-(lambda, fold) record, which is
    written to disk so the choice can be re-derived without refitting.

    `pool` (a ProcessPoolExecutor) parallelises over folds; without it the search runs
    serially. The 240 di-PLS fits per repeat are ~99% of the runtime.
    """
    n = y_tr.size
    k = max(2, min(CV_FOLDS, n))
    folds = np.array_split(np.random.default_rng(seed).permutation(n), k)
    payloads = []
    for f in range(k):
        te = folds[f]
        tr = np.concatenate([folds[g] for g in range(k) if g != f])
        payloads.append((X_tr[tr], y_tr[tr], X_adapt, X_tr[te], y_tr[te], lv))

    per_fold = list(pool.map(_lambda_fold, payloads)) if pool is not None \
        else [_lambda_fold(p) for p in payloads]

    surface = {float(lam): [per_fold[f][i] for f in range(k)]
               for i, lam in enumerate(LAMBDA_GRID)}
    best = min(surface, key=lambda la: float(np.mean(surface[la])))
    return best, surface


def resolve_eps(n_source: int) -> tuple[float, str]:
    """sDOP kernel width and the rule string, both from `protocol.sdop_params`.

    Single source of truth: this only formats what the protocol resolver decides, so the
    number in a results row and the number handed to `SDOP()` cannot diverge.
    """
    eps = float(sdop_params(1, n_source)["kernel_width"])
    clipped = " (clipped)" if eps != 1.0 / max(1, int(n_source)) else ""
    return eps, f"{SDOP_KERNEL_WIDTH_RULE.format(n_s=int(n_source))}={eps:.6g}{clipped}"


def udop_pred(X_fit, y_fit, X_adapt, X_query, lv):
    """M2: unsupervised DOP via pycaltransfer, one direction removed.

    `y_fit` is only used to re-fit the source model on the projected spectra; uDOP builds
    its projection from the two *unlabelled* blocks, so this arm never sees a target
    response. Shares `_SDOP_CFG` with the other projection arms so the only difference is
    where the projection comes from.
    """
    cfg = dict(_SDOP_CFG, pls_components=lv,
               udop_ncomp=UDOP_NCOMP, udop_svd_ncomp=UDOP_SVD_MAX)
    pred, _ = run_udop(X_fit, y_fit, X_adapt, X_query, cfg)
    return np.asarray(pred, dtype=float).ravel()


def dop_pred(X_fit, y_fit, X_adapt, y_adapt, X_query, lv):
    """M1: supervised DOP driven by the true labels of the whole adaptation block.

    This is a reference line, not a baseline, and it is not ranked against the transfer
    arms -- the same standing as M7. It answers one question: if the target labels were
    available, where would DOP land?

    It uses every adaptation spectrum rather than a handful of standards. The "five
    standard samples" setting is di-PLS's own experiment design; imported here it produces
    a regime that is not comparable with anything else in the table -- five labelled points
    out of hundreds on the tablets. Using the whole adaptation block keeps the split
    identical to every other arm (same 70/30, same shared index, same frozen LV, same
    kernel width); the only thing that differs is that this arm is allowed the labels.

    `y_adapt` is the label vector of the adaptation block. The two domains are paired, so it
    is `y[idx_ad]`. It is passed separately from `y_fit` because the adaptation block is a
    dataset-specific subset of the training block: 30% by default, 50% for gasoline. The
    length check below is the guard -- if a caller ever hands over a y that does not belong
    to `X_adapt`, this arm would silently calibrate on the wrong standards.
    """
    y_fit = np.asarray(y_fit, dtype=float).ravel()
    y_adapt = np.asarray(y_adapt, dtype=float).ravel()
    if X_adapt.shape[0] != y_adapt.size:
        raise ValueError(
            f"M1 needs one label per adaptation spectrum, got {X_adapt.shape[0]} spectra "
            f"and {y_adapt.size} labels -- the source and target blocks must be paired."
        )
    n_cal = int(y_fit.size)
    cfg = dict(_SDOP_CFG, pls_components=lv,
               dop_reference_count=None,           # None = every adaptation spectrum
               kernel_width=sdop_params(lv, n_cal)["kernel_width"])
    pred, _ = run_dop(X_fit, y_fit, X_adapt, y_adapt, X_query, cfg)
    return np.asarray(pred, dtype=float).ravel()


def predict_all(X_tr, y_tr, X_adapt, y_adapt, X_te, lv, lam,
                X_src_te=None) -> dict[str, np.ndarray]:
    # The PLS arm's fitted model is reused for M7: same model, different query block, so
    # the arm is free and the two rows are guaranteed to describe one and the same fit.
    pls = PLS(lv).fit(X_tr, y_tr)
    out = {
        "PLS": pls.predict(X_te),
        "DMC": dmc_pred(X_tr, y_tr, X_adapt, X_te, lv),
        "QM only": qm_only_pred(X_tr, y_tr, X_adapt, X_te, lv),
        "sDOP": sdop_pred(X_tr, y_tr, X_adapt, X_te, lv),
        "M2 uDOP": udop_pred(X_tr, y_tr, X_adapt, X_te, lv),
        "M1 DOP": dop_pred(X_tr, y_tr, X_adapt, y_adapt, X_te, lv),
    }
    if X_src_te is not None:
        out[M7] = pls.predict(X_src_te)
    if "di-PLS" in active_methods():
        out["di-PLS"] = dipals_pred(X_tr, y_tr, X_adapt, X_te, lv, lam)
    if ABLATION:
        # Appended, not substituted: the first four keys stay bit-identical to the main
        # table, so the ablation can be read against already-published numbers.
        out["proj only"] = proj_only_pred(X_tr, y_tr, X_adapt, X_te, lv)
    return out


def run_dataset(label: str, loader, repeats: int, jobs: int = 1) -> tuple[list[dict], list[dict]]:
    ds = loader()
    X_s = np.asarray(ds["X_s"], float)
    X_t = np.asarray(ds["X_t"], float)
    y = np.asarray(ds["y_s"], float).ravel()
    lv = fixed_lv(label)

    # Threads over folds were measured at 1.0x (pycaltransfer's NIPALS loop is Python-level,
    # so the GIL is held throughout). Processes are the only lever.
    pool = ProcessPoolExecutor(max_workers=jobs, initializer=_worker_init) \
        if jobs > 1 else None
    rows, raw = [], []
    t0 = time.time()
    try:
        for rep in range(repeats):
            seed = SEED + rep
            idx_tr, idx_te = split_indices(y.size, seed)
            idx_ad = adapt_indices(idx_tr, seed, adapt_fraction(label))
            X1_tr, y_tr = X_s[idx_tr], y[idx_tr]
            X2_ad, y_ad = X_t[idx_ad], y[idx_ad]
            X1_te, X2_te, y_te = X_s[idx_te], X_t[idx_te], y[idx_te]
            eps, eps_rule = resolve_eps(int(y_tr.size))   # n_s = the calibration set used

            # di-PLS is the only arm that consumes lambda. When it is not in the active
            # set (the --ablation run reports M0/M5/M6/M4 only), the 10-fold lambda search
            # is dead work -- and it dominates the wall clock. Skipping it changes no
            # reported number: lambda enters nothing except `dipals_pred`.
            need_lambda = "di-PLS" in active_methods()
            if need_lambda:
                t_lam = time.time()
                lam, surface = lambda_search(X1_tr, y_tr, X2_ad, lv, seed, pool)
                lam_s = time.time() - t_lam
            else:
                lam, surface, lam_s = float("nan"), {}, 0.0

            preds = predict_all(X1_tr, y_tr, X2_ad, y_ad, X2_te, lv, lam, X_src_te=X1_te)
            row = {"dataset": label, "repeat": rep, "seed": seed, "lv": lv,
                   "lambda": f"{lam:.10g}", "n_train": y_tr.size, "n_adapt": y_ad.size,
                   "n_test": y_te.size,
                   "n_channels": X_s.shape[1], "epsilon": f"{eps:.6g}",
                   "epsilon_rule": eps_rule,
                   "lambda_search_s": f"{lam_s:.1f}"}
            for m in active_methods():
                ev = evaluate(preds[m], y_te)
                row[f"{m}_rmse"] = f"{ev['RMSE']:.10g}"
                row[f"{m}_r2"] = f"{ev['R2']:.10g}"
                row[f"{m}_rpd"] = f"{ev['RPD']:.10g}"
                row[f"{m}_bias"] = f"{ev['bias']:.10g}"
            rows.append(row)
            for lam_v, errs in surface.items():
                for f, e in enumerate(errs):
                    raw.append({"repeat": rep, "lv": lv, "lambda": f"{lam_v:.10g}",
                                "fold": f, "rmse": f"{e:.10g}"})
            print(f"  repeat {rep + 1}/{repeats}: "
                  + (f"lambda={lam:.3g} ({lam_s:.0f} s)  " if need_lambda else "no lambda search  ")
                  + "  ".join(f"{m}={float(row[f'{m}_rmse']):.4f}" for m in active_methods()),
                  flush=True)
    finally:
        if pool is not None:
            pool.shutdown()
    print(f"  [{label.split('(')[0].strip()}] {repeats} repeats in {time.time() - t0:.0f} s")
    return rows, raw


def summarise(rows: list[dict], label: str) -> list[dict]:
    out = []
    ms = active_methods()
    mats = {m: np.array([float(r[f"{m}_rmse"]) for r in rows]) for m in ms}
    print(f"\n== {label}  (LV={rows[0]['lv']}, n_test={rows[0]['n_test']}, "
          f"{len(rows)} repeats) ==")
    print(f"  {'method':10s} {'RMSEP':>9s} {'+/- SE':>8s}   paired t vs {REFERENCE}")
    enough = len(rows) > 1
    for m in ms:
        se = mats[m].std(ddof=1) / np.sqrt(len(rows)) if enough else float("nan")
        line = f"  {m:10s} {mats[m].mean():9.4f} {se:8.4f}"
        if m != REFERENCE:
            d = mats[REFERENCE] - mats[m]
            if enough:
                t, p = stats.ttest_rel(mats[REFERENCE], mats[m])
                line += f"   diff={d.mean():+.4f}  t={t:+.2f}  p={p:.3g}"
                out.append({"dataset": label, "method": m, "lv": rows[0]["lv"],
                            "mean_rmse": f"{mats[m].mean():.10g}", "se": f"{se:.10g}",
                            "diff_vs_sdop": f"{d.mean():.10g}", "t": f"{t:.6g}",
                            "p": f"{p:.6g}", "n_repeats": len(rows)})
            else:
                line += f"   diff={d.mean():+.4f}  (1 repeat: no test)"
                out.append({"dataset": label, "method": m, "lv": rows[0]["lv"],
                            "mean_rmse": f"{mats[m].mean():.10g}", "se": "",
                            "diff_vs_sdop": f"{d.mean():.10g}", "t": "", "p": "",
                            "n_repeats": len(rows)})
        else:
            out.append({"dataset": label, "method": m, "lv": rows[0]["lv"],
                        "mean_rmse": f"{mats[m].mean():.10g}",
                        "se": f"{se:.10g}" if enough else "",
                        "diff_vs_sdop": "", "t": "", "p": "",
                        "n_repeats": len(rows)})
        print(line)
    return out


def main() -> int:
    args = sys.argv[1:]
    _pin_blas()
    repeats = N_REPEATS
    if "--repeats" in args:
        repeats = int(args[args.index("--repeats") + 1])
    jobs = 1
    if "--jobs" in args:
        jobs = int(args[args.index("--jobs") + 1])
    # --tag writes main_table_<slug>_<tag>.csv instead of the canonical file. Timing runs
    # MUST use it: a plain `--repeats 1` overwrites the 10-repeat file with a single row
    # and, worse, rewrites the merged summary from whatever partial state is on disk.
    tag = None
    if "--tag" in args:
        tag = args[args.index("--tag") + 1]

    # --ablation adds the M6 arm (projection on unaligned pseudo-responses) so the 2x2
    # M0 / M5 / M6 / M4 can be read on real data. It is off by default because it costs
    # an extra sDOP-style fit per repeat for a result that is not part of the main table.
    if "--ablation" in args:
        globals()["ABLATION"] = True

    # --appendix swaps the three body cells for the ten appendix cells. Same protocol,
    # same arms, same lambda search -- only the cell list changes, so the two tables are
    # produced by one code path and cannot drift apart.
    appendix = "--appendix" in args

    # Positional args are dataset filters. Consume every option (and its value) first,
    # otherwise `--tag timing` leaves "timing" behind as a filter that matches no dataset.
    consumed = set()
    for opt in ("--repeats", "--jobs", "--tag"):
        if opt in args:
            i = args.index(opt)
            consumed.update({i, i + 1})
    for flag in ("--ablation", "--appendix"):
        if flag in args:
            consumed.add(args.index(flag))
    want = [a.lower() for i, a in enumerate(args)
            if i not in consumed and not a.startswith("-") and not a.isdigit()]

    if ABLATION and not tag:
        # Never let an ablation run overwrite the main table: the extra columns change the
        # header, and a silent header change is exactly how a table stops being comparable.
        tag = "ablation"
        print("--ablation without --tag: writing to *_ablation.csv")
    if appendix and not tag:
        # Same reason, one level stronger: several appendix cells share a family prefix,
        # so an untagged run would write main_table_corn_starch_m5_mp5.csv into the same
        # directory as the body table's main_table_corn_starch.csv and the merged summary
        # would then mix 3 body rows with 10 appendix rows.
        tag = "appendix"
        print("--appendix without --tag: writing to *_appendix.csv")
    datasets = APPENDIX_DATASETS if appendix else DATASETS

    res = ROOT / "experiments" / "results"
    res.mkdir(parents=True, exist_ok=True)
    summary_rows = []
    for label, loader in datasets:
        if want and "all" not in want and not any(w in label.lower() for w in want):
            continue
        print(f"\n== {label} ==")
        rows, raw = run_dataset(label, loader, repeats, jobs)
        s = slug(label) + (f"_{tag}" if tag else "")
        with (res / f"main_table_{s}.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        if raw:
            with (res / f"main_table_{s}_raw.csv").open("w", newline="",
                                                        encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=list(raw[0].keys()))
                w.writeheader()
                w.writerows(raw)
        else:
            # No lambda search was run (di-PLS not an active arm), so there is no surface
            # to write. Say so rather than leaving a stale file from an earlier run.
            print(f"  [{label.split('(')[0].strip()}] no lambda surface: di-PLS not reported")
        summary_rows += summarise(rows, label)

    # A tagged run is a timing/diagnostic run: write its own summary and never touch the
    # canonical one, which must always reflect the full 10-repeat set.
    summary_name = f"main_table_summary_{tag}.csv" if tag else "main_table_summary.csv"
    # A filtered run (`main_table.py --appendix inst2`) carries only the cells it ran, so
    # writing the merged summary from it would silently truncate a ten-cell file to one
    # cell -- the same failure mode as `--repeats 1` without `--tag`. Say so and skip.
    filtered = bool(want) and "all" not in want
    if filtered:
        print("\nfiltered run: merged summary not rewritten (it would hold only the "
              "cells just run); rebuild it with an unfiltered pass")
        summary_rows = []
    if summary_rows:
        merged = sorted(p for p in res.glob("main_table_*.csv")
                        if not p.name.endswith("_raw.csv")
                        and not p.name.startswith("main_table_summary"))
        with (res / summary_name).open("w", newline="",
                                       encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(summary_rows[0].keys()))
            w.writeheader()
            w.writerows(summary_rows)
        print(f"\nwrote results/{summary_name} "
              f"({len(summary_rows)} rows); per-repeat files present: "
              f"{', '.join(p.name for p in merged)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
