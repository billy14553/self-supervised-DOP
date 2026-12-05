"""sDOP: self-supervised Dynamic Orthogonal Projection.

Definition:

    sDOP = standard DOP flow, with the target-domain reference values replaced by
           Quantile-Mapping pseudo-responses built from the source-domain model's
           predictions.

The DOP maths is the standard one (Zeaiter et al., 2006); see `src/dop_core.py` for the
projection primitives.

The method is transductive: the unlabelled target spectra `X_t` are needed at fit time
to build the pseudo-responses.
"""

from __future__ import annotations

import numpy as np
from scipy import stats

from .dop_core import (
    difference_matrix,
    kernel_sigma,
    orthogonal_projection,
    projection_rank as _projection_rank,
    virtual_spectra,
)
from .pls import PLS


def fit_quantile_mapping(y_batch: np.ndarray, y_ref: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Learn the monotone map ``y -> Q_{y_ref}( F_{y_batch}(y) )`` from one batch.

    Returns the knots ``(x, y)`` of the piecewise-linear interpolant, so the same map can
    be applied to a different batch later. Keeping fit and application separate is what
    lets the ablation estimate the map on the adaptation spectra and then apply it to the
    held-out test predictions.

    Plotting positions are ``(rank - 0.5) / n`` with average ranks for ties; tied
    predictions are collapsed onto a single knot carrying the mean mapped value, so the
    map is strictly monotone and deterministic. It never extrapolates beyond the range
    of the batch it was fitted on.
    """
    y_batch = np.asarray(y_batch, dtype=float).ravel()
    y_ref = np.asarray(y_ref, dtype=float).ravel()
    n = y_batch.size
    if n == 0:
        raise ValueError("cannot fit a quantile mapping on an empty batch.")
    if y_ref.size == 0:
        raise ValueError("the reference distribution for quantile mapping is empty.")

    order = np.argsort(y_batch, kind="mergesort")
    xs = y_batch[order]
    ranks = stats.rankdata(y_batch, method="average")[order]
    ys = np.quantile(y_ref, (ranks - 0.5) / n, method="linear")

    unique_x, inverse = np.unique(xs, return_inverse=True)
    if unique_x.size != xs.size:  # ties: average their mapped values
        sums = np.bincount(inverse, weights=ys)
        counts = np.bincount(inverse)
        xs, ys = unique_x, sums / counts
    return xs, ys


def apply_quantile_mapping(y: np.ndarray, knots_x: np.ndarray, knots_y: np.ndarray) -> np.ndarray:
    """Apply a mapping learned by `fit_quantile_mapping`, clamping outside its range."""
    return np.interp(np.asarray(y, dtype=float).ravel(), knots_x, knots_y)


def quantile_map(y_query: np.ndarray, y_ref: np.ndarray) -> np.ndarray:
    """``y_qm = Q_{y_ref}( F_{y_query}(y_query) )`` -- fit and apply on the same batch.

    The output is confined to ``[min(y_ref), max(y_ref)]``, i.e. it never extrapolates.
    """
    y_query = np.asarray(y_query, dtype=float).ravel()
    if y_query.size == 0:
        return np.empty(0, dtype=float)
    knots_x, knots_y = fit_quantile_mapping(y_query, y_ref)
    return apply_quantile_mapping(y_query, knots_x, knots_y)


def _qq_slope(y_s: np.ndarray, y_t: np.ndarray) -> float:
    """Slope of the Q-Q fit between source and target predictions (diagnostic).

    A non-positive slope means the target prediction ordering is inverted, in which
    case quantile mapping amplifies rather than corrects the error.
    """
    q = np.linspace(0.05, 0.95, 19)
    qs = np.quantile(y_s, q)
    qt = np.quantile(y_t, q)
    if np.std(qs) < 1e-12:
        return float("nan")
    return float(np.polyfit(qs, qt, 1)[0])


def iterative_projection(
    X_s: np.ndarray,
    y_s: np.ndarray,
    X_t: np.ndarray,
    build_ref,
    n_components: int,
    *,
    n_iter: int = 1,
    rank_mode: str = "variance",
    projection_rank: int = 3,
    explained_variance: float = 0.99,
    kernel_width: float = 1.0,
    max_projection_rank: int | None = None,
    scale: bool = False,
    store_path: bool = False,
    early_stop: bool = True,
) -> dict:
    """Run the DOP projection with `n_iter` rounds of pseudo-response refresh.

    One round is: predict the target spectra in the current projected space, rebuild the
    reference values from those predictions, rebuild ``D`` and ``E``, refit PLS on
    ``X_s @ E``. The next round therefore predicts with the corrected model in the
    corrected space, which is how the model is applied at test time (``X_test @ E``).

    ``E`` is the only state in the loop: the prediction, the pseudo-response, ``D``, ``k``
    and the model are all deterministic functions of it, so refreshing the pseudo-responses
    is equivalent to re-estimating the projection. The default budget is one round, which
    is the method; larger budgets are the documented ablation and are passed explicitly.

    The loop stops as soon as the reference vector repeats: lag 1 is a fixed point, where
    ``E`` and the model are already the answer; lag 2..3 is a cycle, where further rounds
    only alternate between states already computed. All lags are checked, so a reported
    "budget exhausted" means genuinely non-repeating within the budget. Both tests are
    exact; no tolerance is involved. ``converged`` and ``cycle_period`` report which of the
    three outcomes happened (fixed point / cycle / budget exhausted).

    The orbit cannot diverge. Quantile mapping replaces the marginal but keeps the
    ordering of ``y_hat_t``, so every round's pseudo-response is a permutation of the same
    multiset ``{Q_{y_s}((i - 0.5) / n_t)}``. The state therefore lives in a finite set (the
    orderings) and the update is deterministic, so the orbit must be eventually periodic:
    a fixed point or a cycle of period >= 2. With the identity ``build_ref`` the state
    space is not finite, and the budget cap is the only guarantee.

    `build_ref(y_hat_t)` maps predictions to reference values: quantile mapping for sDOP,
    the identity for the projection-only ablation. Keeping it a callback is what guarantees
    the two arms differ in exactly one thing.

    Returns a dict with ``E``, ``model``, ``diagnostics`` (last round), ``history``
    (per-round ``k`` and relative change of the pseudo-responses), ``n_rounds`` (rounds
    actually executed), ``converged`` (whether an exact fixed point was reached before
    the budget ran out), and optionally ``path`` (per-round ``E`` and model, for scoring
    each iteration).
    """
    X_s = np.asarray(X_s, dtype=float)
    X_t = np.asarray(X_t, dtype=float)
    y_s = np.asarray(y_s, dtype=float).ravel()
    n_iter = max(1, int(n_iter))

    model = PLS(n_components, scale=scale).fit(X_s, y_s)
    E = np.eye(X_s.shape[1])
    history: list[dict] = []
    path: list[dict] = []
    prev_ref: np.ndarray | None = None
    refs_seen: list[np.ndarray] = []
    prev_hat: np.ndarray | None = None
    diagnostics: dict[str, float] = {}
    n_rounds = 0
    converged = False
    cycle_period = 0

    for it in range(n_iter):
        y_hat_t = model.predict(X_t @ E)
        y_ref = np.asarray(build_ref(y_hat_t), dtype=float).ravel()

        # Stop when the state repeats. Period 1 is a fixed point; period 2..n means the
        # orbit is cycling, so running to the cap would make the final round an arbitrary
        # pick. Every lag is checked, so "budget hit" means genuinely non-repeating within
        # the budget. Both tests are exact; no tolerance is involved.
        if early_stop and refs_seen:
            for lag in range(1, len(refs_seen) + 1):
                if np.array_equal(y_ref, refs_seen[-lag]):
                    converged = lag == 1
                    cycle_period = 0 if lag == 1 else lag
                    break
            else:
                lag = 0
            if lag:
                break

        y_hat_s = model.predict(X_s @ E)
        sigma = kernel_sigma(y_s, kernel_width)

        X_hat = virtual_spectra(X_s, y_s, y_ref, sigma)
        D = difference_matrix(X_hat, X_t)
        k = _projection_rank(
            D,
            rank_mode=rank_mode,
            projection_rank=projection_rank,
            explained_variance=explained_variance,
            max_components=max_projection_rank,
        )
        E_new = orthogonal_projection(X_hat, X_t, k)

        if prev_ref is None:
            ref_change = float("nan")
        else:
            ref_change = float(np.linalg.norm(y_ref - prev_ref)
                               / (np.linalg.norm(prev_ref) + 1e-12))
        prev_ref = y_ref
        refs_seen.append(y_ref)

        # Two per-round distances that answer different questions. `ref_change` is how far
        # the pseudo-response moved: it detects when the state stops changing, but says
        # nothing about whether the state is good. `qm_residual_sd` is the size of the
        # correction quantile mapping had to apply, so it shrinks when the projection
        # absorbs the shift and plateaus above zero when the target marginal genuinely
        # differs. For the projection-only ablation it is identically zero by construction.
        #
        # `rank_change` is how much the ordering of the target predictions rotated since the
        # previous round. The pseudo-response is the rank-quantile map of `y_hat_t`, so the
        # ordering decides which source standards each target sample borrows; a rotating
        # ordering therefore rebuilds the virtual standards, and through them `D`, `E` and
        # the final model, while `ref_change` alone can look deceptively small.
        if prev_hat is None:
            rank_change = float("nan")
            rank_spearman = float("nan")
        else:
            rank_change = float(np.mean(np.argsort(y_hat_t) != np.argsort(prev_hat)))
            rank_spearman = float(stats.spearmanr(y_hat_t, prev_hat).correlation)

        qm_residual_sd = float(np.std(y_hat_t - y_ref, ddof=1))
        qq_slope = _qq_slope(y_hat_s, y_hat_t)

        history.append({"iter": it + 1, "k": int(k), "sigma": float(sigma),
                        "ref_change": ref_change, "qm_residual_sd": qm_residual_sd,
                        "qq_slope": qq_slope, "rank_change": rank_change,
                        "rank_spearman": rank_spearman})
        n_rounds = it + 1
        prev_hat = y_hat_t

        lo, hi = float(np.min(y_s)), float(np.max(y_s))
        diagnostics = {
            "k": float(k),
            "sigma": float(sigma),
            "qq_slope": qq_slope,
            "overlap_fraction": float(np.mean((y_hat_t >= lo) & (y_hat_t <= hi))),
            "qm_residual_sd": qm_residual_sd,
            "y_hat_t_sd": float(np.std(y_hat_t, ddof=1)),
            "y_s_sd": float(np.std(y_s, ddof=1)),
        }

        E = E_new
        model = PLS(n_components, scale=scale).fit(X_s @ E, y_s)
        # Store the paired state: `model` was fitted on `X_s @ E`, so scoring it as
        # ``model.predict(X_test @ E)`` is exactly what round ``it + 1`` predicts.
        if store_path:
            path.append({"iter": it + 1, "E": E.copy(), "model": model, "k": int(k)})

    return {"E": E, "model": model, "diagnostics": diagnostics, "history": history,
            "path": path, "y_hat_t": y_hat_t, "y_qm": y_ref,
            "n_rounds": int(n_rounds), "converged": bool(converged),
            "cycle_period": int(cycle_period)}


class SDOP:
    """Self-supervision Dynamic Orthogonal Projection.

    Parameters
    ----------
    n_components:
        Number of PLS latent variables, fixed for both the initial and the re-fitted
        source model.
    rank_mode:
        How the projection rank ``k`` is chosen.

        - ``"variance"`` (default): smallest ``k`` whose cumulative explained variance
          of the difference matrix ``D`` reaches ``explained_variance``. This is the
          rule of the original DOP paper (Zeaiter et al., 2006, section 3.2).
        - ``"fixed"``: ``k = projection_rank``. Ablation only.
    projection_rank:
        The fixed ``k`` used when ``rank_mode == "fixed"``.
    explained_variance:
        Threshold ``v`` used when ``rank_mode == "variance"``. The DOP paper scans
        ``v in {0.80, 0.90, 0.95, 0.99, 0.999}`` and recommends ``v = 0.99``.
    kernel_width:
        ``epsilon`` in ``sigma = epsilon * std(y_s)``.
    n_iter:
        Maximum number of pseudo-response refresh rounds. The default (1) is the method;
        larger budgets are the documented ablation and must be passed explicitly. The
        actual number of rounds executed is reported in ``n_rounds_``.
    early_stop:
        Stop as soon as the reference vector repeats: lag 1 is a provable fixed point,
        lag 2..3 is a cycle. See `iterative_projection`. Turn it off only to inspect the
        full trajectory.
    store_path:
        Keep the ``(E, model)`` of every round in ``path_`` so the RMSEP trajectory can be
        scored without refitting. Off by default: ``E`` is ``p x p``.
    """

    def __init__(
        self,
        n_components: int = 8,
        rank_mode: str = "variance",
        projection_rank: int = 3,
        explained_variance: float = 0.99,
        kernel_width: float = 1.0,
        max_projection_rank: int | None = None,
        scale: bool = False,
        n_iter: int = 1,
        store_path: bool = False,
        early_stop: bool = True,
    ):
        self.n_components = int(n_components)
        if rank_mode not in ("fixed", "variance"):
            raise ValueError("rank_mode must be 'fixed' or 'variance'")
        self.rank_mode = str(rank_mode)
        self.projection_rank = int(projection_rank)
        self.explained_variance = float(explained_variance)
        self.kernel_width = float(kernel_width)
        self.max_projection_rank = max_projection_rank
        self.scale = bool(scale)
        self.n_iter = max(1, int(n_iter))
        self.store_path = bool(store_path)
        self.early_stop = bool(early_stop)
        self.E_: np.ndarray | None = None
        self.model_: PLS | None = None
        self.diagnostics_: dict[str, float] = {}
        self.history_: list[dict] = []
        self.path_: list[dict] = []
        self.n_rounds_ = 0
        self.converged_ = False
        self.cycle_period_ = 0

    def fit(self, X_s: np.ndarray, y_s: np.ndarray, X_t: np.ndarray) -> "SDOP":
        X_s = np.asarray(X_s, dtype=float)
        X_t = np.asarray(X_t, dtype=float)
        y_s = np.asarray(y_s, dtype=float).ravel()

        out = iterative_projection(
            X_s, y_s, X_t,
            build_ref=lambda y_hat_t: quantile_map(y_hat_t, y_s),
            n_components=self.n_components,
            n_iter=self.n_iter,
            rank_mode=self.rank_mode,
            projection_rank=self.projection_rank,
            explained_variance=self.explained_variance,
            kernel_width=self.kernel_width,
            max_projection_rank=self.max_projection_rank,
            scale=self.scale,
            store_path=self.store_path,
            early_stop=self.early_stop,
        )

        self.E_ = out["E"]
        self.model_ = out["model"]
        self.diagnostics_ = dict(out["diagnostics"])
        self.diagnostics_["n_rounds"] = float(out["n_rounds"])
        self.diagnostics_["converged"] = float(out["converged"])
        self.diagnostics_["cycle_period"] = float(out["cycle_period"])
        self.history_ = out["history"]
        self.path_ = out["path"]
        self.n_rounds_ = int(out["n_rounds"])
        self.converged_ = bool(out["converged"])
        self.cycle_period_ = int(out["cycle_period"])
        self.y_hat_t_ = out["y_hat_t"]
        self.y_qm_ = out["y_qm"]
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.E_ is None or self.model_ is None:
            raise RuntimeError("SDOP.fit() must be called before predict().")
        return self.model_.predict(np.asarray(X, dtype=float) @ self.E_)
