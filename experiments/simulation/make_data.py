"""Generate synthetic NIR spectra from a bilinear loading model.

Design note
-----------
A generator that builds the target domain as ``x_t = (I + E) x* + g x* + h + xi`` with
``E`` drawn from products of iid Gaussians makes the term the DOP family is designed for
-- the sample-specific residual ``v^T x*`` with ``v = (I+E)^T b - a b`` -- numerically a
white-noise direction: projecting it onto a Legendre basis of degree 10 captures only
2.5 % of its energy. A low-rank ``E`` constrains how many singular values it has, not
whether its row space is smooth, and real instrument deviations (band-shape change,
wavelength shift, scattering) are all smooth low-frequency curves.

The generator therefore follows the perturbation model of the paper itself,

    x_t = L x* + h + xi,        L = (1 + g) diag(1 + eps)

rather than uDOP's construction, which modifies the loadings of the second instrument.
The bilinear model only supplies the source spectra; everything that differs between the
domains is written on the spectra.

Model
-----
Loadings ``P`` (p x k), orthogonal, drawn once per instrument profile:

    p_1 = analyte profile s_a                -> the only loading that carries y
    p_2 = co-component profile s_c           -> present in both domains, makes PLS non-trivial
    p_3 .. p_k = smooth interferents         -> Gaussian-peak sums, carry no y at all

Scores ``T`` (n x k), ``y = T q`` with ``q = (1, 0, 0, ...)`` so that ``y = t_1`` exactly:
the analyte score *is* the reference value. That is the clean statement of "the
disturbance changes the spectra but not the chemistry".

The two domains are **paired**: one set of n samples is drawn, the noise-free source
spectrum ``x* = P t`` is formed first, and the target spectrum is generated from it.
Nothing is re-drawn for the second domain except the noise. That is what the model says
("the same samples measured twice") and what the three measured sets are.

Two disturbances, each drawn **once** for the whole target domain (``rng_shift``), so
both describe the pair of instruments rather than the individual measurement:

``shift.eps_rms`` (eps)     a *wavelength-dependent multiplicative coefficient*:
                            ``x_t = (1 + eps) * x*``. Smooth curve of normalised
                            wavelength, Legendre order ``eps_order``, rms ``eps_rms``
                            times the per-channel spectral sd. Made orthogonal to
                            ``p_1^2`` so that the response scale factor stays at one.
                            Each sample's perturbation is ``eps`` times its own
                            spectrum -- a rank-one object -- and smoothness keeps the
                            whole cloud inside a few directions.
``shift.h_rms`` (h)         a *shared additive baseline*: one smooth polynomial added to
                            every target spectrum, rms ``h_rms`` times the spectral sd.
``shift.eps_mean`` (g)      a *shared scale factor*, ``(1+g)`` multiplying the whole
                            spectrum. Lands in ``a = 1+g``: a pure scale shift on the
                            response, with nothing in the residual.

Because ``L`` is diagonal, it rescales each channel and neither moves nor broadens a
band; band-shape change is admitted by the model but is not simulated here.

Reference values are the analyte score in both domains (a laboratory value does not
change between instruments), so every bias is induced by the disturbance.

Conventions
-----------
- ``profile_seed`` fixes the instrument (loadings, interferent shapes, polynomial
  shapes). Repeats re-draw samples only. ``profile_seed = None`` follows ``seed``.
- ``snr`` is a true signal-to-noise ratio: noise sd = spectral sd / snr.
- Discrete outliers are deliberately out of scope (Huber re-weighting is not part of the
  method).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import Any

import numpy as np

# Design constants (not swept parameters).
N_WAVELENGTHS = 200
N_LOADINGS = 6          # p_1 analyte, p_2 co-component, p_3..p_6 interferents
N_INTERFERENT_BANDS = 2


@dataclass
class ShiftConfig:
    """Domain-shift parameters, named after the two objects of Eq. (9).

    The generator has exactly two of them: ``eps`` (the multiplicative coefficient) and
    ``h`` (the additive baseline). Everything below describes one of the two, so a reader
    can go from a symbol in the paper to a field here without a translation table.
    """

    # rms(h) as a fraction of the per-channel sd of the source spectra. Drives t_loc.
    h_rms: float = 0.0
    # Mean of eps along the wavelength axis: L = diag(1 + eps), so a constant curve is a
    # shared scale factor and a = 1 + eps_mean. Drives t_scale.
    eps_mean: float = 0.0
    # rms of the variation of eps about its mean, as a fraction of the per-channel sd of
    # the source spectra. Drives t_res.
    eps_rms: float = 0.0
    # Legendre order of that variation (0 switches the mechanism off).
    eps_order: int = 2
    # Per-sample additive baseline on a random subset. Quantile mapping cannot fix this
    # (r_perp); it lands in t_res together with the variation of eps.
    sample_specific_probability: float = 0.0
    # Per-sample multiplicative jitter on the analyte score: the response itself wobbles.
    # Off by default; sensitivity check only.
    score_jitter: float = 0.0
    snr: float = 100.0


@dataclass
class SimulationConfig:
    seed: int
    n_samples_source: int = 300
    n_samples_target: int = 350
    n_wavelengths: int = N_WAVELENGTHS
    score_range: tuple[float, float] = (0.0, 10.0)
    # Marginal shape of the analyte score. "bell" is a Gaussian truncated to the working
    # range, which is what a calibration set with a finite working range looks like;
    # "uniform" spaces the levels evenly; "gaussian" is unbounded and kept only as the
    # sensitivity case that shows why the truncation matters (see SCORE_BELL_SD_FRACTION).
    score_shape: str = "uniform"
    # sd of the bell, as a fraction of the score span. 0.2 puts the truncation at +/-2.5 sd.
    score_sd: float = 0.2
    shift: ShiftConfig = field(default_factory=ShiftConfig)
    meta: dict[str, Any] = field(default_factory=dict)
    # Fixed instrument stream. None -> follow `seed`.
    profile_seed: int | None = None


def load_config(path: str | Path) -> SimulationConfig:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return _config_from_dict(data)


def _first(value: Any, default: Any) -> Any:
    if value is None:
        return default
    return np.ravel(value)[0]


def _shift_value(shift_raw: dict[str, Any], key: str, default: Any) -> Any:
    """Read a shift parameter, taking the first element if it is list-valued."""
    if key in shift_raw:
        return _first(shift_raw.get(key), default)
    return default


def _config_from_dict(data: dict[str, Any]) -> SimulationConfig:
    shift_raw = data.get("shift", {})
    data_raw = data.get("data", {})
    shift = ShiftConfig(
        h_rms=float(_shift_value(shift_raw, "h_rms", 0.0)),
        eps_mean=float(_shift_value(shift_raw, "eps_mean", 0.0)),
        eps_rms=float(_shift_value(shift_raw, "eps_rms", 0.0)),
        eps_order=int(_shift_value(shift_raw, "eps_order", 2)),
        sample_specific_probability=float(
            _first(shift_raw.get("sample_specific_probability"), 0.0)
        ),
        score_jitter=float(_first(shift_raw.get("score_jitter"), 0.0)),
        snr=float(_first(shift_raw.get("snr"), 100.0)),
    )
    rng_scores = data_raw.get("score_range", [0.0, 10.0])
    reserved = {"seed", "profile_seed", "data", "shift", "experiment", "description",
                "n_repeats", "out_dir", "model", "methods"}
    return SimulationConfig(
        seed=int(data.get("seed", 0)),
        profile_seed=(None if data.get("profile_seed") is None
                      else int(data["profile_seed"])),
        n_samples_source=int(data_raw.get("n_samples_source", 300)),
        n_samples_target=int(data_raw.get("n_samples_target", 350)),
        n_wavelengths=int(data_raw.get("n_wavelengths", N_WAVELENGTHS)),
        score_range=(float(rng_scores[0]), float(rng_scores[1])),
        score_shape=str(data_raw.get("score_shape", "uniform")).lower(),
        score_sd=float(data_raw.get("score_sd", 0.2)),
        shift=shift,
        meta={k: v for k, v in data.items() if k not in reserved},
    )


# --------------------------------------------------------------------------- loadings
def _smooth_basis(p: int, n_basis: int) -> np.ndarray:
    """Orthonormal smooth basis (Legendre polynomials) on a normalised axis, p x n_basis."""
    w = np.linspace(-1.0, 1.0, p)
    basis = np.stack([np.polynomial.legendre.Legendre.basis(d)(w)
                      for d in range(n_basis)], axis=1)
    q, _ = np.linalg.qr(basis)
    return q


def _smooth_vector(rng: np.random.Generator, p: int, n_basis: int = 5,
                   unit: str = "l2") -> np.ndarray:
    """A smooth curve: random combination of a few low-order Legendre modes.

    This is the key difference from a generator built on iid draws. A polynomial or
    Gaussian-peak sum is *smooth by construction*, so a low-rank disturbance built from it
    can be covered by a handful of projections. Drawing iid normals instead gives a
    white-noise direction that no finite-rank projection can remove.

    ``unit`` picks the normalisation: ``"l2"`` (unit Euclidean norm, for building an
    orthonormal loading) or ``"rms"`` (unit root-mean-square, for a *curve* whose amplitude
    a config will scale directly -- with ``"l2"`` a requested rms would come out scaled by
    ``1/sqrt(p)``).
    """
    basis = _smooth_basis(p, n_basis)
    coef = rng.normal(0.0, 1.0, n_basis) / np.arange(1, n_basis + 1)
    v = basis @ coef
    scale = (float(np.linalg.norm(v)) if unit == "l2"
             else float(np.sqrt(np.mean(v ** 2))))
    return v / scale if scale > 0 else v


def _gauss_peaks(rng: np.random.Generator, p: int, n_bands: int) -> np.ndarray:
    """Sum of Gaussian bands: a physically shaped NIR profile, smooth and analytic."""
    w = np.linspace(0.0, 1.0, p)
    profile = np.zeros(p)
    centers = np.linspace(0.15, 0.85, n_bands) + rng.uniform(-0.03, 0.03, n_bands)
    widths = rng.uniform(0.03, 0.07, n_bands)
    for center, width in zip(centers, widths):
        profile += rng.uniform(0.5, 1.0) * np.exp(-0.5 * ((w - center) / width) ** 2)
    return profile


def _make_loadings(
    rng_shift: np.random.Generator, p: int, k: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Orthogonal loading matrix ``P`` (p x k), plus the analyte and co-component profiles.

    ``p_1`` is the analyte band profile (so ``y`` has a chemical meaning), ``p_2`` the
    co-component present in both domains, and ``p_3..p_k`` smooth interferents carrying no
    response. Gram-Schmidt orthogonalisation keeps the bilinear model identifiable and
    matches uDOP's use of an orthonormal basis.
    """
    s_a = _gauss_peaks(rng_shift, p, 3)
    s_c = _gauss_peaks(rng_shift, p, 2)

    raw = [s_a, s_c]
    for _ in range(k - 2):
        raw.append(_gauss_peaks(rng_shift, p, N_INTERFERENT_BANDS))
    M = np.stack(raw, axis=1)

    P, _ = np.linalg.qr(M)
    for j in range(P.shape[1]):
        if float(P[:, j] @ M[:, j]) < 0:
            P[:, j] = -P[:, j]
    return P, s_a, s_c


def _gain_curve(
    rng_shift: np.random.Generator,
    p: int,
    eps_rms: float,
    eps_order: int,
    analyte_loading: np.ndarray,
) -> np.ndarray:
    """Target-domain multiplicative change: a smooth gain curve ``eps``.

    The target spectra become ``(1 + eps) * x_s^* + h + xi``, i.e. ``L = diag(1 + eps)``.
    ``eps`` is drawn **once per instrument** (``rng_shift``), so the operator is fixed for
    the whole target domain, which is what ``L`` is defined to be: a property of the pair
    of domains, not of the sample. Its rms is ``eps_rms`` times the spectral rms.

    Why diagonal. A wavelength-dependent response change is the multiplicative term of
    the MSC model, and it is the one multiplicative mechanism a projection can be asked
    to remove without ambiguity: each sample's perturbation is ``eps`` times that sample's
    own spectrum, a rank-one object.

    Why smooth (two or three Legendre orders). Smoothness is what keeps those rank-one
    objects inside a common low-dimensional subspace. With an iid per-wavelength gain the
    perturbations of different samples are nearly orthogonal, only a small fraction of the
    energy sits in the first three directions, and no fixed projection can remove it; with
    a smooth curve most of it does. The smooth curve is also the only version whose
    leading direction can be plotted and named.

    Why the curve is orthogonalised against ``p_1^2``. The scalar ``a`` of the response
    decomposition is the ``beta^2``-weighted mean of the gain, with ``beta`` parallel to
    ``p_1``, so a curve with zero *unweighted* mean still tilts the response scale.
    Projecting the curve onto the complement of ``p_1^2`` makes that weighted mean exactly
    zero, so the whole scale term of the response is carried by the mean level added on
    top of it: ``a = 1 + eps_mean`` exactly.
    """
    if eps_rms == 0.0 or eps_order <= 0:
        return np.zeros(p)

    v = _smooth_vector(rng_shift, p, n_basis=int(eps_order) + 1)   # degrees 0 .. r
    w = np.asarray(analyte_loading, dtype=float) ** 2              # the analyte's weight
    v = v - float(w @ v) / float(w.sum())                          # a = 1 exactly
    rms = float(np.sqrt(np.mean(v ** 2)))
    if rms == 0.0:
        return np.zeros(p)
    return float(eps_rms) * v / rms


# ------------------------------------------------------------------------ disturbance
def _additive_platform(
    rng: np.random.Generator,
    rng_shift: np.random.Generator,
    n: int,
    p: int,
    h_rms: float,
    spectral_sd: float,
    sample_specific_prob: float,
) -> np.ndarray:
    """Additive interference ``h`` (n x p).

    The shared part is a smooth polynomial drawn once from ``rng_shift`` (an instrument
    property), scaled to ``rms = h_rms * spectral_sd``. The per-sample part is a random
    offset on a subset of samples, drawn from ``rng`` because it belongs to the sample.
    """
    if h_rms == 0.0 and sample_specific_prob == 0.0:
        return np.zeros((n, p))

    poly = _smooth_vector(rng_shift, p, n_basis=3, unit="rms")
    h = np.broadcast_to(float(h_rms) * float(spectral_sd) * poly, (n, p)).copy()

    if sample_specific_prob > 0.0:
        mask = rng.random(n) < float(sample_specific_prob)
        offset = np.zeros(n)
        offset[mask] = rng.normal(0.0, 1.0, int(mask.sum()))
        h += (float(spectral_sd) * offset)[:, None]
    return h


def _scores(rng: np.random.Generator, n: int, k: int,
            score_range: tuple[float, float], shape: str = "uniform",
            sd_fraction: float = 0.2) -> np.ndarray:
    """Scores ``T`` (n x k): ``t_1`` is the analyte level, the rest are nuisance variation.

    ``y = t_1`` exactly, and the interferent scores are independent of it, so a
    disturbance confined to ``p_2..p_k`` cannot change the reference value.

    ``shape`` sets the marginal of ``t_1`` only. ``"bell"`` draws a Gaussian of sd
    ``sd_fraction * span`` truncated to ``score_range``: a calibration set covers a finite
    working range, so its reference values are bounded, but within that range they are not
    spaced evenly. ``"uniform"`` is the evenly spaced set; ``"gaussian"`` is unbounded and
    kept as the sensitivity case -- the truncation is what keeps the tails dense enough for
    the kernel of the projection to interpolate across them (see `kernel_width`).
    """
    lo, hi = score_range
    T = np.zeros((n, k))
    mid = 0.5 * (lo + hi)
    if shape == "bell":
        sd = float(sd_fraction) * (hi - lo)
        x = rng.normal(mid, sd, n)
        bad = (x < lo) | (x > hi)
        while bad.any():
            x[bad] = rng.normal(mid, sd, int(bad.sum()))
            bad = (x < lo) | (x > hi)
        T[:, 0] = x
    elif shape == "gaussian":
        T[:, 0] = rng.normal(mid, (hi - lo) / 6.0, n)
    elif shape == "uniform":
        T[:, 0] = rng.uniform(lo, hi, n)
    else:
        raise ValueError(f"unknown score_shape {shape!r}; use 'bell', 'uniform' or 'gaussian'")
    for j in range(1, k):
        T[:, j] = rng.normal(0.0, 1.0, n)
    return T


def _noise_std(reference: np.ndarray, snr: float) -> np.ndarray:
    if snr <= 0.0:
        raise ValueError("snr must be positive.")
    return (reference.std(axis=0, keepdims=True) + 1e-12) / float(snr)


# ------------------------------------------------------------------------ generation
def generate_simulation(config: SimulationConfig) -> dict[str, Any]:
    """Generate one paired synthetic dataset (source + target, shared samples and y).

    One set of samples is drawn; the noise-free source spectrum ``x* = P t`` is formed
    once and the target spectrum is generated from it,

        x_t = (1 + eps) * x* + h + xi,        L = diag(1 + eps),

    with ``eps`` and ``h`` drawn once for the whole target domain. ``eps`` is a single
    smooth curve of normalised wavelength; its mean level is a shared scale factor and its
    variation with wavelength a multiplicative coefficient. The two domains therefore
    describe the same samples measured on two instruments, which is the model of Eq. (1)
    and the structure of the three measured sets.
    """
    rng = np.random.default_rng(config.seed)
    profile_seed = config.seed if config.profile_seed is None else int(config.profile_seed)
    rng_shift = np.random.default_rng(profile_seed)

    p = config.n_wavelengths
    k = N_LOADINGS

    if int(config.n_samples_source) != int(config.n_samples_target):
        raise ValueError(
            "the domains are paired: n_samples_source and n_samples_target must be equal "
            f"(got {config.n_samples_source} and {config.n_samples_target})."
        )

    P, s_a, s_c = _make_loadings(rng_shift, p, k)
    b = s_a / float(s_a @ s_a)

    # --- one set of samples, one noise-free spectrum per sample ----------------------
    T = _scores(rng, config.n_samples_source, k, config.score_range,
                config.score_shape, config.score_sd)
    if config.shift.score_jitter > 0.0:
        T[:, 0] = T[:, 0] * (1.0 + rng.normal(0.0, config.shift.score_jitter, len(T)))
    X_star = T @ P.T
    # Normalisation reference for every disturbance amplitude: the *mean per-channel* sd
    # of the source spectra, i.e. the typical height of a spectrum. Using X.std() over the
    # whole matrix instead mixes the between-channel trend (the three gaussian bands) into
    # the scale and makes `h_rms = 1` correspond to a small fraction of a spectrum's height.
    spectral_sd = float(X_star.std(axis=0).mean())

    # --- the two disturbances, each drawn once for the target instrument -------------
    # The multiplicative coefficient is one smooth curve, eps = eps_mean + eps_tilde,
    # applied as L = diag(1 + eps). The shared scale factor is the mean level of that curve
    # rather than a separate operator: a curve that is constant along the wavelength axis
    # *is* a scaling, and keeping it inside eps leaves L a single diagonal matrix.
    # eps_tilde is orthogonal to p_1^2, so the response factor a of Eq. (3) is exactly
    # 1 + eps_mean.
    eps_tilde = _gain_curve(rng_shift, p, config.shift.eps_rms, config.shift.eps_order,
                            P[:, 0])
    eps = float(config.shift.eps_mean) + eps_tilde
    # Additive baseline: one smooth polynomial, the same on every target spectrum. The
    # per-sample offsets are switched off by default (sample_specific_probability = 0);
    # when they are on they belong to the sample, not to the instrument, hence `rng`.
    h = _additive_platform(rng, rng_shift, config.n_samples_source, p,
                           config.shift.h_rms, spectral_sd,
                           config.shift.sample_specific_probability)

    # --- source domain: the reference instrument ------------------------------------
    X_s = X_star + rng.normal(0.0, 1.0, X_star.shape) * _noise_std(X_star, config.shift.snr)

    # --- target domain: the second instrument, same samples -------------------------
    X_t_clean = (1.0 + eps) * X_star + h
    X_t = X_t_clean + rng.normal(0.0, 1.0, X_t_clean.shape) * _noise_std(
        X_t_clean, config.shift.snr)

    y = T[:, 0].copy()

    return {
        "X_s": X_s,
        "y_s": y,
        "X_t": X_t,
        "y_t": y.copy(),
        "X_star": X_star,
        "analyte_profile": s_a,
        "cocomponent_profile": s_c,
        "regression_vector": b,
        "loadings_source": P,
        "loadings_target": P,
        "gain_target": eps,
        "baseline_target": h,
        "scores_source": T,
        "scores_target": T,
        "config": asdict(config),
    }


def save_dataset(dataset: dict[str, Any], out_dir: str | Path, prefix: str = "sim") -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_dir / f"{prefix}.npz",
        X_s=dataset["X_s"], y_s=dataset["y_s"],
        X_t=dataset["X_t"], y_t=dataset["y_t"],
    )
    heavy = ("analyte_profile", "cocomponent_profile", "regression_vector",
             "loadings_source", "loadings_target", "gain_target",
             "scores_source", "scores_target")
    (out_dir / f"{prefix}_meta.json").write_text(
        json.dumps({k: v for k, v in dataset.items() if k not in heavy},
                   indent=2, default=str),
        encoding="utf-8",
    )
