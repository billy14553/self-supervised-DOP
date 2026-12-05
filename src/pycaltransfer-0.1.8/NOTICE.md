# NOTICE: modifications to the vendored pycaltransfer package

This directory contains `pycaltransfer` 0.1.8 by Valeria Fonseca Diaz, redistributed
unmodified in its public API and under its original MIT license (see `LICENSE`).

The files `pycaltransfer/caltransfer.py` and `pycaltransfer/utils.py` carry local
modifications. They are performance-only and numerically equivalent to upstream:

1. `utils.convex_relaxation_eig()` and `utils._eig_symmetric()` are added. They return
   the eigenpairs of the covariance-difference matrix without forming it, and take the
   cheaper of two exact routes to those eigenpairs depending on whether the matrix rank
   is below its dimension. `utils.convex_relaxation()` is unchanged in behaviour and
   still available.

2. `caltransfer.dipals()` uses those eigenpairs to apply
   `(I + c D)^-1` through the Woodbury identity instead of forming and solving a
   `k x k` system per latent variable. The identity is exact, so the regression vector
   is unchanged; only the cost drops from `O(k^3)` to `O(k*r)`.

3. `utils.convex_relaxation()` symmetrises the covariance difference by
   `0.5 * (rot + rot.T)`. Both terms are Gram matrices and therefore already symmetric
   in exact arithmetic; the step only removes floating-point asymmetry before the
   eigendecomposition.

No algorithm, default, or signature was altered. Callers see the same results as with
the upstream release.
