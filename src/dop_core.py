"""DOP primitives shared by the supervised DOP baseline and sDOP.

Formulation follows the original DOP paper (Zeaiter et al., 2006):

1. Gaussian kernel alignment   A_ji = exp(-(y_ref_i - y_query_j)^2 / (2 sigma^2)) / sum_i(...)
2. Virtual standard spectra    X_hat = A X_s
3. Orthogonal projection       D = X_hat - X_t,  D = U S V^T,  E = I - V[:, 1:k] V[:, 1:k]^T

The number of removed components `k` follows the original DOP paper (Zeaiter et al.,
2006), which selects it by the explained variance of the difference matrix:

> "The amount of variance explained by the k first components is also currently used,
> with empirical values like 90%, 95% or 99%." (Zeaiter 2006, section 3.2)

The paper scans ``v in {80%, 90%, 95%, 99%, 99.9%}`` and reports that DOP is insensitive
to `v`, which "can be fixed to 99%". The default here is therefore
``rank_mode="variance"`` with ``v = 0.99``.

A ``rank_mode="fixed"`` option is retained for ablations. Note that the `pycaltransfer`
implementation `dop()` takes a fixed integer `dop_ncomp` (default 3), which is an
implementation detail and not the rule from the original paper.
"""

from __future__ import annotations

import numpy as np

from ._vendor import pycaltransfer


def kernel_sigma(y_s: np.ndarray, kernel_width: float = 1.0) -> float:
    """Kernel scale ``sigma = kernel_width * std(y_s)``.

    This is ``sigma = epsilon * std(y_s)`` with ``epsilon = 1 / n_s``, the choice of
    Zeaiter et al. (2006). The value is exposed as `kernel_width` so the setting can be
    changed without touching the maths.
    """
    y_s = np.asarray(y_s, dtype=float).ravel()
    sd = float(np.std(y_s, ddof=1)) if y_s.size > 1 else 0.0
    if sd <= 0.0:
        raise ValueError("std(y_s) is zero; the Gaussian kernel is undefined.")
    return float(kernel_width) * sd


def gaussian_similarity(
    y_query: np.ndarray, y_ref: np.ndarray, sigma: float
) -> np.ndarray:
    """Row-normalised Gaussian similarity weights, shape (len(y_query), len(y_ref))."""
    y_query = np.asarray(y_query, dtype=float).ravel()
    y_ref = np.asarray(y_ref, dtype=float).ravel()
    diff = y_query[:, None] - y_ref[None, :]
    W = np.exp(-(diff ** 2) / (2.0 * float(sigma) ** 2))
    denom = W.sum(axis=1, keepdims=True)
    denom[denom <= 0.0] = 1.0
    return W / denom


def virtual_spectra(
    X_s: np.ndarray,
    y_ref: np.ndarray,
    y_query: np.ndarray,
    sigma: float,
) -> np.ndarray:
    """Virtual target spectra ``X_hat = A X_s``."""
    A = gaussian_similarity(y_query, y_ref, sigma)
    return A @ np.asarray(X_s, dtype=float)


def difference_matrix(X_hat: np.ndarray, X_t: np.ndarray) -> np.ndarray:
    """``D = X_hat - X_t``."""
    return np.asarray(X_hat, dtype=float) - np.asarray(X_t, dtype=float)


def n_components_for_variance(
    D: np.ndarray, explained_variance: float, max_components: int | None = None
) -> int:
    """Smallest k whose cumulative explained variance of `D` reaches the threshold.

    Mirrors the role of the parameter `v` in Zeaiter et al. (2006), section 3.2.
    """
    D = np.asarray(D, dtype=float)
    s = np.linalg.svd(D, compute_uv=False)
    total = float(np.sum(s ** 2))
    if total <= 0.0 or s.size == 0:
        return 1
    cumulative = np.cumsum(s ** 2) / total
    k = int(np.searchsorted(cumulative, float(explained_variance)) + 1)
    upper = int(min(D.shape))
    if max_components is not None:
        upper = min(upper, int(max_components))
    return int(np.clip(k, 1, max(1, upper)))


def projection_rank(
    D: np.ndarray,
    rank_mode: str = "variance",
    projection_rank: int = 3,
    explained_variance: float = 0.99,
    max_components: int | None = None,
) -> int:
    """Resolve the number of removed components ``k`` from one shared rule.

    Both the supervised DOP baseline and sDOP call this, so the DOP-vs-sDOP comparison
    differs only in where the target reference values come from, never in how many
    directions are projected out.

    - ``"variance"`` (default): smallest ``k`` whose cumulative explained variance of
      ``D`` reaches ``explained_variance``, the original DOP rule applied with
      ``v = 0.99``.
    - ``"fixed"``: ``k = projection_rank`` (ablation only).
    """
    if rank_mode == "fixed":
        k = int(projection_rank)
        if max_components is not None:
            k = min(k, int(max_components))
        return max(1, int(k))
    if rank_mode == "variance":
        return n_components_for_variance(D, explained_variance, max_components)
    raise ValueError("rank_mode must be 'fixed' or 'variance'")


def orthogonal_projection(X_hat: np.ndarray, X_t: np.ndarray, k: int) -> np.ndarray:
    """Projection matrix ``E = I - V[:, 1:k] V[:, 1:k]^T`` from ``D = X_hat - X_t``.

    Delegates the SVD to `pycaltransfer.epo_fit` so that DOP and sDOP use the library's
    EPO implementation. The offset returned by `epo_fit` is discarded: every downstream
    model is re-fitted on the projected spectra, so its intercept absorbs any mean shift.

    Note that ``D`` is not mean-centred, matching the library and the DOP paper. Its first
    singular vector is therefore dominated by the level difference between the two
    instruments rather than by a spectral shape difference, and the refitted intercept
    puts that level back. ``E`` consequently has most of its eigenvalues at exactly 1 and
    removes only a few directions out of the number of channels; it should not be
    described as spanning the instrument-difference subspace.
    """
    ct = pycaltransfer()
    E, _offset = ct.epo_fit(
        np.asarray(X_hat, dtype=float), np.asarray(X_t, dtype=float), epo_ncp=int(k)
    )
    return np.asarray(E, dtype=float)
