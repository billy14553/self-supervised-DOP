"""Thin PLS regression wrapper shared by all methods.

Only a univariate response is supported, consistent with the sDOP setting (one analyte
property per transfer problem). Centering is delegated to scikit-learn, so the intercept
absorbs any mean shift introduced by an orthogonal projection.
"""

from __future__ import annotations

import numpy as np
from sklearn.cross_decomposition import PLSRegression


class PLS:
    """Partial least squares regression on a single response."""

    def __init__(self, n_components: int = 8, scale: bool = False):
        self.n_components = int(n_components)
        self.scale = bool(scale)
        self._model: PLSRegression | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "PLS":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).reshape(-1, 1)
        # PLSRegression requires n_components <= min(n_samples - 1, n_features).
        n_comp = max(1, min(self.n_components, X.shape[0] - 1, X.shape[1]))
        self._model = PLSRegression(n_components=n_comp, scale=self.scale)
        self._model.fit(X, y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self._model is None:
            raise RuntimeError("PLS.fit() must be called before predict().")
        return self._model.predict(np.asarray(X, dtype=float)).ravel()

    @property
    def n_components_(self) -> int:
        if self._model is None:
            raise RuntimeError("PLS.fit() must be called first.")
        return int(self._model.n_components)

    @property
    def coef_(self) -> np.ndarray:
        """Regression coefficients in the input space, shape ``(n_features,)``."""
        if self._model is None:
            raise RuntimeError("PLS.fit() must be called first.")
        return np.asarray(self._model.coef_, dtype=float).ravel()
