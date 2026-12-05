"""Comparison methods: PLS, DOP (supervised), uDOP, di-PLS and the sDOP ablations.

Every method has the same two-part contract:

    fit side   the source calibration set ``(X_s, y_s)`` plus, where the method needs
               it, a target-side *reference* set: labelled for the supervised baseline
               (M1), spectra-only for every transductive method
    query side ``X_query`` -- the held-out target spectra to predict

Keeping the reference and query sets separate is what lets the runner hold out a target
test set that no method ever sees during fitting.

`uDOP` and `di-PLS` call `pycaltransfer` directly. The supervised DOP baseline is built
from the same primitives as sDOP (`src/dop_core.py`) so that the DOP-vs-sDOP comparison
differs in exactly one thing: the source of the target-domain reference values (true
labels vs. quantile-mapped pseudo-responses).

The two ablations form a 2x2 factorial with the main method:

===========================  ==================  ==================
                             no projection       with projection
===========================  ==================  ==================
no QM (raw predictions)      M0 (plain PLS)      M6 (projection only)
QM                           M5 (QM only)        **M4 (sDOP)**
===========================  ==================  ==================

- ``M0 -> M5``  what quantile mapping buys on its own;
- ``M0 -> M6``  what the projection buys when fed unaligned pseudo-responses;
- ``M5 -> M4``  what the projection adds on top of an already-aligned response;
- ``M6 -> M4``  what QM contributes inside the projection, which is the point of the
  whole method: DOP builds its virtual standards from the reference values, so if those
  values are biased by the domain shift, the projection inherits the bias.

Every method returns ``(pred, info)`` where `pred` is the prediction on the query
spectra and `info` is a small dict of diagnostics.
"""

from __future__ import annotations

import numpy as np

from ._vendor import pycaltransfer
from .dop_core import (
    difference_matrix,
    kernel_sigma,
    orthogonal_projection,
    projection_rank,
    virtual_spectra,
)
from .pls import PLS
from .sdop import apply_quantile_mapping, fit_quantile_mapping, iterative_projection

METHODS = (
    "M0_pls",
    "M1_dop",
    "M2_udop",
    "M3_dipals",
    "M4_sdop",
    "M5_qm_only",
    "M6_proj_only",
    # Reference lines, not competitors: they score the *source* test block, so they are
    # never ranked against the transfer arms.
    "M7_indomain",
    "M8_dmc",
    "M9_sdop_source",
)


def _pls_components(cfg: dict) -> int:
    return int(cfg.get("pls_components", 8))


def run_pls(X_s, y_s, X_query, cfg: dict) -> tuple[np.ndarray, dict]:
    """M0: source-domain PLS applied directly to the target domain (lower bound)."""
    model = PLS(_pls_components(cfg)).fit(X_s, y_s)
    return model.predict(np.asarray(X_query, dtype=float)), {
        "n_components": model.n_components_
    }


def _dop_projection_fit(X_s, y_s, y_ref, X_ref, cfg: dict):
    """Build the DOP projection from ``(y_ref, X_ref)`` pairs and refit PLS.

    Shared by M1 (true target reference values), M6 (unaligned pseudo-responses on the
    whole adaptation set) and sDOP (QM pseudo-responses on the whole adaptation set), so
    the three differ only in where the reference values come from.
    """
    sigma = kernel_sigma(y_s, cfg.get("kernel_width", 1.0))
    X_hat = virtual_spectra(X_s, y_s, y_ref, sigma)
    D = difference_matrix(X_hat, X_ref)
    k = projection_rank(
        D,
        rank_mode=cfg.get("rank_mode", "variance"),
        projection_rank=cfg.get("dop_projection_rank", 3),
        explained_variance=cfg.get("dop_explained_variance", 0.99),
        max_components=cfg.get("max_projection_rank"),
    )
    E = orthogonal_projection(X_hat, X_ref, k)
    model = PLS(_pls_components(cfg)).fit(X_s @ E, y_s)
    return model, E, k, sigma


def run_dop(X_s, y_s, X_ref, y_ref, X_query, cfg: dict) -> tuple[np.ndarray, dict]:
    """M1: classic supervised DOP using labelled target samples.

    `X_ref` / `y_ref` is the labelled pool. `dop_reference_count` selects how many of its
    rows are used:

      * an integer -- the DOP paper's "a few standard samples" setting (5 is its default);
      * ``None``   -- the whole pool. This is what the main table uses, so that M1 differs
        from every other arm only in the information it is allowed, not also in its split.

    The two settings are different estimators, so a table must not mix them under one
    label; the simulation and the real data both pass ``None`` for that reason.
    """
    X_s = np.asarray(X_s, dtype=float)
    X_ref = np.asarray(X_ref, dtype=float)
    X_query = np.asarray(X_query, dtype=float)
    y_s = np.asarray(y_s, dtype=float).ravel()
    y_ref = np.asarray(y_ref, dtype=float).ravel()

    requested = cfg.get("dop_reference_count", 5)
    n_ref = X_ref.shape[0] if requested is None else int(min(requested, X_ref.shape[0]))
    if n_ref < 1:
        raise ValueError("dop_reference_count must be >= 1 for the DOP baseline.")

    model, E, k, sigma = _dop_projection_fit(X_s, y_s, y_ref[:n_ref], X_ref[:n_ref], cfg)
    return model.predict(X_query @ E), {"k": k, "n_reference": n_ref, "sigma": sigma}


def run_udop(X_s, y_s, X_ref, X_query, cfg: dict) -> tuple[np.ndarray, dict]:
    """M2: unsupervised DOP (uDOP) via pycaltransfer.

    uDOP never uses responses to build `E`; `y_s` is only needed to re-fit the source
    model on the projected spectra, exactly as for DOP and sDOP. `X_ref` is the
    unlabelled adaptation set that defines the domain shift.

    Two constraints come from the algorithm, not from this implementation:

    * uDOP maps target scores through the source basis, so both blocks must supply
      `svd_ncomp` components. pycaltransfer's sign-alignment loop indexes ``Vtar[:, h]``
      for every source column, so a target block with fewer spectra than `svd_ncomp`
      raises `IndexError` on real data (the gasoline set has 9 adaptation spectra).
      `svd_ncomp` is therefore capped by the smaller of the two blocks.
    * `udop_ncomp` is the number of directions removed. It is kept at the value used by
      the reference implementation's documented example (1) rather than tuned per
      dataset: removing more directions makes the removed subspace overlap the PLS
      regression vector, and the projection then deletes the analyte signal itself.
    """
    ct = pycaltransfer()
    X_s = np.asarray(X_s, dtype=float)
    X_ref = np.asarray(X_ref, dtype=float)
    X_query = np.asarray(X_query, dtype=float)
    n_comp = int(cfg.get("udop_ncomp", 1))
    # -1 because the blocks are mean-centred before the SVD.
    n_available = int(min(X_s.shape[0], X_ref.shape[0]) - 1)
    # Never spend more than half the available components on the shared basis. uDOP removes
    # `udop_ncomp` directions from a basis of size `svd_ncomp`, so on a small block a
    # full-rank basis leaves nothing behind and the projection deletes the analyte. Half
    # the block keeps the removed subspace a strict subset of the signal subspace.
    svd_cap = max(2, n_available // 2)
    svd_ncomp = int(min(int(cfg.get("udop_svd_ncomp", 20)), svd_cap))
    if svd_ncomp < 1:
        raise ValueError(
            f"uDOP needs at least two spectra per block, got "
            f"n_source={X_s.shape[0]}, n_reference={X_ref.shape[0]}"
        )
    n_comp = int(min(n_comp, svd_ncomp))
    E = np.asarray(ct.udop(X_s, X_ref, udop_ncomp=n_comp, svd_ncomp=svd_ncomp), dtype=float)
    model = PLS(_pls_components(cfg)).fit(X_s @ E, y_s)
    return model.predict(X_query @ E), {"udop_ncomp": n_comp, "svd_ncomp": svd_ncomp}


def run_dipals(X_s, y_s, X_ref, X_query, cfg: dict) -> tuple[np.ndarray, dict]:
    """M3: domain-invariant PLS (di-PLS) via pycaltransfer.

    di-PLS learns the regression from the source spectra while penalising the difference
    between its prediction on the source and on the unlabelled target spectra, so `X_ref`
    is the adaptation set and `X_query` the held-out test set.

    The response is centred before the call and the mean added back afterwards.
    pycaltransfer computes ``b0 = mean(ycal)`` but then does ``y = ycal.copy()``: it never
    centres y, so the ``l/(y.T @ y)`` in the regulariser divides by the *uncentred*
    squared norm. Both di-PLS papers centre y first (KBS 2020 Algorithm 1 step 0), and the
    consequence is not cosmetic: on a response with a large mean the denominator is
    inflated by orders of magnitude and the penalty becomes inert. Centring makes `l`
    equal the paper's gamma, which is the unit `LAMBDA_GRID` is quoted in.

    At l=0 this reduces to plain PLS: the penalty term vanishes and PLS is invariant to a
    shift of y up to the intercept, so predictions are unchanged. That is the check to run
    after touching this function.
    """
    ct = pycaltransfer()
    X_s = np.asarray(X_s, dtype=float)
    X_ref = np.asarray(X_ref, dtype=float)
    X_query = np.asarray(X_query, dtype=float)
    y_s = np.asarray(y_s, dtype=float).reshape(-1, 1)

    n_lv = _pls_components(cfg)
    lam = float(cfg.get("dipls_lambda", 100.0))
    heuristic = bool(cfg.get("dipls_heuristic", False))

    # Centre y so that l is the paper's gamma. b0 becomes 0, so beta loses the level and
    # the level is restored below; forgetting the second half would be a silent bias of
    # |mean(y)|.
    y_mean = float(np.mean(y_s))

    B, beta = ct.dipals(
        xcal=X_s,
        ycal=y_s - y_mean,
        xs=X_s,
        xt=X_ref,
        A=n_lv,
        l=lam,
        center_mode=str(cfg.get("dipls_center_mode", "target")),
        heuristic=heuristic,
    )[:2]
    pred = (X_query @ np.asarray(B, dtype=float)).ravel() + float(beta) + y_mean
    return pred, {"n_lv": n_lv, "lambda": lam, "heuristic": heuristic,
                  "y_centred": True}


def run_dmc(X_s, y_s, X_ref, X_query, cfg: dict) -> tuple[np.ndarray, dict]:
    """M8: direct mean correction -- the mean spectral offset, and nothing else.

    One quantity is estimated from the unlabelled adaptation block: the difference between
    the mean target spectrum and the mean source spectrum. Every query spectrum has that
    vector subtracted before the source model is applied, so the correction is a single
    translation of the target cloud onto the source cloud. No labels, no projection, no
    per-wavelength rescaling.

    For a linear model the prediction shift produced by subtracting ``delta`` is
    ``b^T delta``, which is the same number as the difference of the two prediction means.
    DMC therefore sets the floor that a projection has to beat before it can claim to have
    removed anything structural. It is also the natural competitor of the quantile map:
    both correct a location, one in spectral space and one in response space.
    """
    X_s = np.asarray(X_s, dtype=float)
    y_s = np.asarray(y_s, dtype=float).ravel()
    X_ref = np.asarray(X_ref, dtype=float)
    X_query = np.asarray(X_query, dtype=float)

    model = PLS(_pls_components(cfg)).fit(X_s, y_s)
    delta = X_ref.mean(axis=0) - X_s.mean(axis=0)
    pred = model.predict(X_query - delta)
    return pred, {
        "n_components": model.n_components_,
        "offset_norm": float(np.linalg.norm(delta)),
        "prediction_shift": float(delta @ model.coef_),
    }


def run_qm_only(X_s, y_s, X_ref, X_query, cfg: dict) -> tuple[np.ndarray, dict]:
    """M5: quantile mapping alone -- no orthogonal projection.

    The map is fitted on the adaptation spectra and then applied to the held-out test
    predictions. Fitting it on the test batch itself would hand this arm the test batch's
    own prediction distribution, an advantage sDOP never gets, and the M5-vs-M4 comparison
    would then be confounded with a difference in available information rather than a
    difference in mechanism.
    """
    X_s = np.asarray(X_s, dtype=float)
    y_s = np.asarray(y_s, dtype=float).ravel()
    X_ref = np.asarray(X_ref, dtype=float)
    X_query = np.asarray(X_query, dtype=float)

    model = PLS(_pls_components(cfg)).fit(X_s, y_s)
    knots_x, knots_y = fit_quantile_mapping(model.predict(X_ref), y_s)
    y_hat = model.predict(X_query)
    pred = apply_quantile_mapping(y_hat, knots_x, knots_y)
    return pred, {
        "n_components": model.n_components_,
        "qm_shift": float(np.mean(pred - y_hat)),
        "qm_knots": int(knots_x.size),
    }


def run_projection_only(X_s, y_s, X_ref, X_query, cfg: dict) -> tuple[np.ndarray, dict]:
    """M6: orthogonal projection driven by *unaligned* pseudo-responses.

    Identical to sDOP except for one line: the pseudo-responses handed to the Gaussian
    kernel are the raw source-model predictions on the adaptation spectra, not their
    quantile-mapped version. It therefore isolates the contribution of the QM step inside
    the projection. No true target reference value is used anywhere in this method.
    """
    X_s = np.asarray(X_s, dtype=float)
    X_ref = np.asarray(X_ref, dtype=float)
    X_query = np.asarray(X_query, dtype=float)
    y_s = np.asarray(y_s, dtype=float).ravel()

    # Same loop as sDOP, with the identity in place of the quantile map. The two arms share
    # `n_iter`, otherwise M4 - M6 would mix the effect of QM with the effect of iterating.
    out = iterative_projection(
        X_s, y_s, X_ref,
        build_ref=lambda y_hat_t: y_hat_t,   # unaligned: no quantile mapping
        n_components=_pls_components(cfg),
        n_iter=cfg.get("n_iter", 1),
        rank_mode=cfg.get("rank_mode", "variance"),
        projection_rank=cfg.get("dop_projection_rank", 3),
        explained_variance=cfg.get("dop_explained_variance", 0.99),
        kernel_width=cfg.get("kernel_width", 1.0),
        max_projection_rank=cfg.get("max_projection_rank"),
        early_stop=cfg.get("early_stop", True),
    )
    model, E = out["model"], out["E"]
    return model.predict(X_query @ E), {
        "k": out["diagnostics"]["k"],
        "sigma": out["diagnostics"]["sigma"],
        "pseudo_response_shift": float(np.mean(out["y_qm"]) - np.mean(y_s)),
        "n_iter": int(cfg.get("n_iter", 1)),
        "n_rounds": out["n_rounds"],
        "converged": float(out["converged"]),
        "cycle_period": out["cycle_period"],
    }
