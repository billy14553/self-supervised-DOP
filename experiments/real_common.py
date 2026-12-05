"""Shared loading + protocol for the three real-data transfer experiments.

Why a shared module
-------------------
Corn, gasoline and the tablet set differ only in how the spectra are read out of the
`.mat` files. The protocol and the method dispatch are identical, and they must stay
identical -- otherwise a difference between two tables could be an artefact of two
slightly different code paths. So the loaders live here, and the methods are dispatched by
`experiments.simulation.run_experiment.run_methods`, the same function the simulation uses.

Protocol
--------
1. The **source** instrument provides the labelled calibration set (all its samples).
2. The **target** instrument spectra are split at RANDOM (one seeded permutation) into an
   unlabelled **adaptation** set (`target_adapt_fraction`, default 0.30) and a held-out
   **test** set. The test reference values are used for scoring only.
3. Every method in `src/baselines.py` runs on that split, including the 2x2 ablation
   (M5 = QM only, M6 = projection on unaligned pseudo-responses).

Paired-data caveat
------------------
Corn, gasoline and the tablet set are *paired*: the same physical samples are measured on
both instruments. Building the source model on all source samples therefore means the
test samples' reference values were part of the source calibration. That is the standard
convention in the calibration-transfer literature (the question is whether the transfer
corrects the instrument difference, not whether it generalises to new chemistry), and it
is applied identically to every method, so the comparison stays fair. The strict
independent-sample claim is carried by the simulation, where the two domains are drawn
independently; the two claims should not be mixed.

Kernel width
------------
`epsilon = clip(1/n_s, 2.5e-4, 1e-2)`. The DOP paper recommends `epsilon = 1/n0` and
reports the usable range as 2.5e-4 to 1e-2, with degradation above 1e-2 (section 5.2).
The real datasets have 30-655 source spectra, so the unclipped rule would leave that
range in both directions; the ceiling matters for gasoline (n_s = 30 gives 0.033). The
applied value is what the scripts print and what `protocol.sdop_params` returns.

Target split
------------
The target domain uses 30% for adaptation and 70% for testing. The source keeps its full
70% calibration block and only the unlabelled target spectra are thinned. In a real
transfer problem the target instrument has few labelled spectra, so giving it 30% is the
realistic setting; the adaptation-size experiment (`adapt_subsample`) then shows what
happens when even that is scarce.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy.io import loadmat

sys.dont_write_bytecode = True

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Splitting is RANDOM everywhere (one permutation per repeat, seeded) -- see split_target.
# There is no second split mode.

EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"

# Corn reference columns, in the order stored in `propvals`.
CORN_PROPERTIES = ("moisture", "oil", "protein", "starch")
# Tablet reference columns; the mapping is inferred from the value ranges. Columns are
# weight (mg), hardness, API (mg).
TABLET_PROPERTIES = ("weight", "hardness", "api")
# Tablet partitions. All three are merged into one source pool and one target pool, so
# the only split that depends on the spectra is the random one inside the target pool.
TABLET_PARTITIONS = ("calibrate", "test", "validate")
# Gasoline: `conc` is a five-component simplex (rows sum to 100), so column 0 is the
# first saturate hydrocarbon, matching the "S1" property used by the SDOP paper.
GASOLINE_COLUMNS = ("S1", "S2", "S3", "A1", "A2")

# Documented spectral regions. Removing unstable / uninformative channels is applied
# *before* any splitting, so it cannot leak test information, and it is justified from the
# source domain only (dataset description plus a source-only diagnostic).
#
# The truncation matters for *this* method specifically: sDOP builds its pseudo-responses
# from predictions on the target spectra, and DOP builds the difference matrix from those
# pseudo-responses. An unstable region adds target-side variance that the source model
# cannot explain, so it inflates the pseudo-response error, and that error then propagates
# into the quantile-mapping alignment and into the SVD of the difference matrix.
# Truncating is therefore not cosmetic for sDOP -- it protects the self-supervision signal.
# Corn is the exception: its 700 channels are all retained.
GASOLINE_RANGE = (800.0, 1400.0)     # 1400-1600 nm unstable
TABLET_RANGE = (1050.0, 1630.0)      # the window used by Hopkins (NIR news 14(5), 2003)
TABLET_RANGE_WIDE = (1100.0, 1800.0)  # the window used by the two-domain table

DEFAULT_MODEL = {
    "pls_components": 4,
    "rank_mode": "variance",
    "dop_explained_variance": 0.99,
    "dop_projection_rank": 3,
    "max_projection_rank": None,
    "kernel_width": None,          # None -> clip(1/n_s, 0.001, 0.01)
    # One round is the method; iterating the pseudo-response refresh is the documented
    # ablation and must be requested explicitly. This matches the library default
    # (`SDOP(n_iter=1)`), so a run that omits the key gets the method, not the ablation.
    "n_iter": 1,
    "early_stop": True,            # stop at the first repeated state (lag>=1); cap = n_iter
    "dop_reference_count": 5,
    "udop_ncomp": 1,               # directions removed; 1 as in pycaltransfer's own example
    "udop_svd_ncomp": 20,          # capped by the smaller block, see run_udop
    "dipls_lambda": 100.0,
    "dipls_heuristic": False,
    "dipls_center_mode": "target",
}

METHODS = ("M0_pls", "M1_dop", "M2_udop", "M3_dipals", "M4_sdop", "M5_qm_only",
           "M6_proj_only")


def _mat_path(name: str) -> Path:
    path = EXPERIMENTS_DIR / name
    if not path.exists():
        raise SystemExit(f"missing dataset: {path}")
    return path


def _dataset_data(mat: dict[str, Any], key: str) -> np.ndarray:
    """Read a variable that may be a MATLAB `dataset` object.

    Eigenvector ships its files as `dataset` objects, so the numeric payload sits in the
    object's `data` field instead of at the top level. Plain numeric variables are
    returned unchanged, which keeps the same helper usable for both conventions.
    """
    value = mat[key]
    if value.dtype.names:
        node = value.reshape(-1)[0]
        return np.asarray(node["data"], dtype=float)
    return np.asarray(value, dtype=float)


def _column_index(mat: dict[str, Any], key: str, name: str, fallback: tuple[str, ...]) -> int:
    """Locate a named column in a MATLAB `dataset` via its `label` field.

    Eigenvector stores `label` as a 1-D cell array with one entry *per axis* (rows,
    columns, ...), and only the entry matching the column count actually holds the column
    names. Reading `label[0]` therefore yields an empty string and would silently shift
    which property is modelled, so the labels are matched by their length here.

    Falls back to the documented column order when the file carries no usable labels.
    """
    value = mat[key]
    n_cols = np.asarray(value.reshape(-1)[0]["data"]).shape[1] if value.dtype.names else None
    if value.dtype.names and n_cols is not None:
        node = value.reshape(-1)[0]
        for entry in np.asarray(node["label"]).ravel():
            labels = np.asarray(entry).ravel()
            if labels.size != n_cols:
                continue
            names = [str(x).strip().lower() for x in labels]
            if name.lower() in names:
                return names.index(name.lower())
    if name not in fallback:
        raise ValueError(f"unknown column {name!r}")
    return fallback.index(name)


# --------------------------------------------------------------------------- loaders


def _axis_scale(mat: dict[str, Any], key: str, n_channels: int) -> np.ndarray | None:
    """Read the wavelength axis of an Eigenvector `dataset`.

    `axisscale` is stored like `label`: a 2x2 cell array with one slot per axis, and the
    numeric axis sits in the entry whose length matches the number of channels. Returns
    ``None`` when the file carries no axis, so callers can fall back to channel indices.
    """
    node = mat[key][0, 0]
    scale = np.asarray(node["axisscale"])
    for idx in np.ndindex(scale.shape):
        arr = np.asarray(scale[idx], dtype=float).ravel()
        if arr.size == n_channels:
            return arr
    return None


def _channel_mask(
    axis: np.ndarray | None,
    wavelength_range: tuple[float, float] | None,
    n_channels: int,
) -> np.ndarray:
    """Boolean mask keeping the channels inside `wavelength_range`."""
    if wavelength_range is None:
        return np.ones(n_channels, dtype=bool)
    if axis is None:
        raise ValueError("wavelength_range given but the file has no wavelength axis")
    lo, hi = sorted(float(v) for v in wavelength_range)
    keep = (axis >= lo) & (axis <= hi)
    if not keep.any():
        raise ValueError(f"wavelength_range {wavelength_range} selects no channel")
    return keep


def tablet_wavelength_axis() -> np.ndarray:
    """The tablet file's wavelength axis (650 channels, 600-1898 nm @ 2 nm).

    Exposed so the region diagnostic plots against real wavelengths instead of assuming
    a uniform grid.
    """
    mat = loadmat(_mat_path("nir_shootout_2002.mat"))
    n_channels = np.asarray(mat["calibrate_1"][0, 0]["data"]).shape[1]
    axis = _axis_scale(mat, "calibrate_1", n_channels)
    if axis is None:
        raise ValueError("tablet file carries no wavelength axis")
    return axis


def load_corn(pair: tuple[str, str] = ("m5", "mp5"), prop: str = "starch") -> dict[str, Any]:
    """Corn: 80 samples x 700 channels (1100-2498 nm), instruments m5 / mp5 / mp6."""
    mat = loadmat(_mat_path("corn.mat"))
    instruments = ("m5", "mp5", "mp6")
    if pair[0] not in instruments or pair[1] not in instruments or pair[0] == pair[1]:
        raise ValueError(f"invalid corn pair {pair}; choose two of {instruments}")
    if prop not in CORN_PROPERTIES:
        raise ValueError(f"unknown corn property {prop!r}; choose from {CORN_PROPERTIES}")

    propvals = _dataset_data(mat, "propvals")
    col = _column_index(mat, "propvals", prop, CORN_PROPERTIES)
    y = propvals[:, col].ravel()
    X_s = _dataset_data(mat, f"{pair[0]}spec")
    X_t = _dataset_data(mat, f"{pair[1]}spec")
    return {
        "X_s": X_s,
        "y_s": y.copy(),
        "X_t": X_t,
        "y_t": y.copy(),
        "meta": {"dataset": "corn", "pair": f"{pair[0]}->{pair[1]}", "property": prop,
                 "n_samples": int(y.size), "n_channels": int(X_s.shape[1])},
    }


def load_gasoline(
    pair: tuple[str, str] = ("spec2", "spec1"),
    prop: str = "S1",
    wavelength_range: tuple[float, float] | None = GASOLINE_RANGE,
) -> dict[str, Any]:
    """Gasoline: 30 samples x 401 channels (800-1600 nm), two instruments.

    `wavelength_range` defaults to 800-1400 nm, following the SDOP paper, which drops the
    channels above 1400 nm as unstable. Pass ``None`` to keep all 401 channels.
    """
    mat = loadmat(_mat_path("nir_data.mat"))
    if pair[0] not in ("spec1", "spec2") or pair[1] not in ("spec1", "spec2") or pair[0] == pair[1]:
        raise ValueError("invalid gasoline pair; choose spec1->spec2 or spec2->spec1")
    if prop not in GASOLINE_COLUMNS:
        raise ValueError(f"unknown gasoline property {prop!r}; choose from {GASOLINE_COLUMNS}")

    lam = np.asarray(mat["lamda"], dtype=float).ravel()
    X_s_full = np.asarray(mat[pair[0]], dtype=float)
    keep = _channel_mask(lam, wavelength_range, X_s_full.shape[1])
    y = np.asarray(mat["conc"], dtype=float)[:, GASOLINE_COLUMNS.index(prop)].ravel()

    return {
        "X_s": X_s_full[:, keep],
        "y_s": y.copy(),
        "X_t": np.asarray(mat[pair[1]], dtype=float)[:, keep],
        "y_t": y.copy(),
        "meta": {"dataset": "gasoline", "pair": f"{pair[0]}->{pair[1]}", "property": prop,
                 "n_samples": int(y.size), "n_channels": int(keep.sum()),
                 "wavelength_range": list(wavelength_range) if wavelength_range else "full"},
    }


def load_tablet(
    prop: str = "api",
    wavelength_range: tuple[float, float] | None = TABLET_RANGE,
    direction: tuple[str, str] = ("inst1", "inst2"),
) -> dict[str, Any]:
    """Tablet (appendix): one instrument -> the other, 655 paired tablets.

    `direction` is the ordered pair (source, target) of instruments. Both are measured on
    every tablet, so both orders are available and neither is a subset of the other; the
    default is the direction the body table uses.

    The file splits the tablets into `calibrate` (155), `test` (460) and `validate` (40)
    partitions, and every tablet is measured on *both* instruments with one shared
    reference vector per property. Those partitions are an instrument-level split, not a
    domain split, so they are merged here:

        Xs, ys <- instrument 1, all 655 tablets
        Xt, yt <- instrument 2, all 655 tablets (same rows, same property)

    The source/target split is therefore the instrument, and the adaptation/test split is
    a random split inside the 655 target spectra. Keeping only instrument 2's `test`
    partition would throw away 195 target spectra and mix two different splits (the file's
    and ours) in one number.

    `wavelength_range` defaults to 1050-1630 nm, the window used by the dataset's own
    publication (Hopkins, NIR news 14(5):10-13, 2003), who cut it for two stated reasons:
    the spectra "become quite noisy above 1750 nm as detector sensitivity falls", and the
    two units "showed differences in response particularly below 800 nm".

    NOTE: the sDOP two-domain table does NOT use that default. It uses
    `TABLET_RANGE_WIDE` (1100-1800 nm) because roughly 45% of the instrument difference
    between the two units sits in 1630-1800 nm, so this is the window in which the domain
    shift actually lives. The 1050-1630 nm window is kept as a sensitivity check.
    """
    mat = loadmat(_mat_path("nir_shootout_2002.mat"))
    if prop not in TABLET_PROPERTIES:
        raise ValueError(f"unknown tablet property {prop!r}; choose from {TABLET_PROPERTIES}")
    col = TABLET_PROPERTIES.index(prop)

    def data(key: str) -> np.ndarray:
        node = mat[key][0, 0]
        payload = node["data"] if node.dtype.names else node
        return np.asarray(payload, dtype=float)

    # Stack in the same partition order on both instruments so row i is the same tablet
    # everywhere. Verified: 655 distinct spectra on instrument 1, no duplicated rows.
    X_s_full = np.vstack([data(f"{p}_1") for p in TABLET_PARTITIONS])
    X_t_full = np.vstack([data(f"{p}_2") for p in TABLET_PARTITIONS])
    Y = np.vstack([data(f"{p}_Y") for p in TABLET_PARTITIONS])
    if not (X_s_full.shape[0] == X_t_full.shape[0] == Y.shape[0]):
        raise ValueError("tablet partitions do not align across instruments")

    axis = _axis_scale(mat, "calibrate_1", X_s_full.shape[1])
    keep = _channel_mask(axis, wavelength_range, X_s_full.shape[1])
    # Record the numeric extent actually used, even for the untruncated case: "full" in a
    # CSV is ambiguous once the dataset's nominal range is questioned, "600-1898" is not.
    used_range = ([float(np.min(axis)), float(np.max(axis))] if wavelength_range is None
                  else [float(v) for v in sorted(wavelength_range)])

    # The blocks are named by instrument, not by role: `X_s_full` is instrument 1 because
    # that is the order the file stores them in, not because instrument 1 is the source.
    # `direction` picks which one plays which part, so reversing the transfer is a
    # one-word change rather than a second loader.
    blocks = {"inst1": X_s_full[:, keep], "inst2": X_t_full[:, keep]}
    if direction not in (("inst1", "inst2"), ("inst2", "inst1")):
        raise ValueError(
            f"unknown tablet direction {direction!r}; choose ('inst1', 'inst2') or "
            f"('inst2', 'inst1')")
    first, second = direction

    return {
        "X_s": blocks[first],
        "y_s": Y[:, col].copy(),
        "X_t": blocks[second],
        "y_t": Y[:, col].copy(),
        "meta": {"dataset": "tablet", "pair": f"{first}->{second}", "property": prop,
                 "n_samples": int(Y.shape[0]), "n_channels": int(keep.sum()),
                 "wavelength_range": used_range},
    }


# -------------------------------------------------------------------------- protocol


def make_config(methods: tuple[str, ...] = METHODS, **model_overrides: Any) -> dict[str, Any]:
    """Build the `cfg` dict the shared dispatcher expects."""
    model = dict(DEFAULT_MODEL)
    model.update(model_overrides)
    return {"methods": list(methods), "model": model}


def split_target(
    X_t: np.ndarray,
    adapt_fraction: float = 0.30,
    adapt_subsample: float = 1.0,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Random split of the target spectra into (adaptation, test) index arrays.

    Random: the whole protocol uses ONE split rule. A single deterministic partition lets
    one sampling draw decide a ranking; random draws with a fixed seed are reproducible
    and can be repeated.

    `adapt_subsample` shrinks the adaptation set while keeping the test set fixed, which
    is the protocol used by the adaptation-size experiment.
    """
    rng = np.random.default_rng(seed)
    perm = rng.permutation(np.asarray(X_t).shape[0])
    n_adapt = int(round(adapt_fraction * perm.size))
    idx_pool, idx_test = perm[:n_adapt], perm[n_adapt:]
    if adapt_subsample >= 1.0 or idx_pool.size < 3:
        return idx_pool, idx_test
    n_keep = int(np.clip(round(adapt_subsample * idx_pool.size), 2, idx_pool.size))
    return np.sort(rng.choice(idx_pool, size=n_keep, replace=False)), idx_test


def epsilon_for(n_source: int) -> float:
    """The kernel width the dispatcher will use, so scripts can print the applied value."""
    from experiments.simulation.run_experiment import resolve_kernel_width

    return resolve_kernel_width(n_source)


def run_transfer(
    dataset: dict[str, Any],
    adapt_fraction: float = 0.30,
    adapt_subsample: float = 1.0,
    **model_overrides: Any,
) -> dict[str, Any]:
    """Run every method on one transfer problem and return per-method metrics."""
    from experiments.simulation.run_experiment import run_methods

    cfg = make_config(**model_overrides)
    idx_adapt, idx_test = split_target(dataset["X_t"], adapt_fraction, adapt_subsample)
    results = run_methods(dataset, cfg, idx_adapt, idx_test)
    results["_meta"] = {
        **dataset["meta"],
        "n_source": int(dataset["X_s"].shape[0]),
        "epsilon": epsilon_for(int(dataset["X_s"].shape[0])),
        "n_adapt": int(idx_adapt.size),
        "n_test": int(idx_test.size),
        "adapt_fraction": float(adapt_fraction),
        "adapt_subsample": float(adapt_subsample),
    }
    return results


# ------------------------------------------------------------------- parameter choice


def select_lv(
    X_s: np.ndarray,
    y_s: np.ndarray,
    candidates: tuple[int, ...] = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10),
    folds: int | None = None,
    seed: int = 0,
) -> dict[str, Any]:
    """Pick the number of PLS latent variables by source-domain cross-validation.

    Uses the one-standard-error rule: the smallest candidate whose mean CV RMSE is within
    one standard error of the best one. This keeps the model as simple as the data
    supports, and it uses no target-domain reference values, so the parameter choice does
    not depend on the test set.

    The same choice is applied to every method, exactly as the simulation applies one
    `pls_components` to all of them, so the comparison is not confounded with a
    per-method hyper-parameter search.
    """
    from sklearn.model_selection import KFold

    # One fold count for the whole study: protocol.CV_FOLDS is the single source of
    # truth, and it is also the fold count used by the di-PLS paper, so the baseline and
    # the method it is compared with are cross-validated identically.
    if folds is None:
        from experiments.protocol import CV_FOLDS

        folds = CV_FOLDS

    X_s = np.asarray(X_s, dtype=float)
    y_s = np.asarray(y_s, dtype=float).ravel()
    folds = int(min(folds, X_s.shape[0]))
    splitter = KFold(n_splits=folds, shuffle=True, random_state=seed)

    scores: list[tuple[int, float, float]] = []
    for n_comp in candidates:
        if n_comp > X_s.shape[0] - 1:
            break
        errors = []
        for tr, va in splitter.split(X_s):
            from src.pls import PLS

            model = PLS(n_comp).fit(X_s[tr], y_s[tr])
            errors.append(float(np.sqrt(np.mean((model.predict(X_s[va]) - y_s[va]) ** 2))))
        errors_arr = np.asarray(errors)
        scores.append((int(n_comp), float(errors_arr.mean()),
                       float(errors_arr.std(ddof=1) / np.sqrt(errors_arr.size))))

    best = min(scores, key=lambda s: s[1])
    threshold = best[1] + best[2]
    chosen = next(s[0] for s in scores if s[1] <= threshold)
    return {"lv": int(chosen), "cv_rmse": best[1], "cv_se": best[2], "folds": int(folds),
            "curve": [(s[0], round(s[1], 5)) for s in scores]}


# ---------------------------------------------------------------------------- output


METRIC_KEYS = ("RMSE", "MAE", "R2", "RPD", "bias", "slope", "spearman", "k")


def _range_label(spec: Any) -> str:
    """Render `meta["wavelength_range"]` as a compact label for the CSV."""
    if spec is None or spec == "full":
        return "full"
    if isinstance(spec, (list, tuple)) and len(spec) == 2:
        return f"{float(spec[0]):.0f}-{float(spec[1]):.0f}"
    return str(spec)


def collect_rows(results: dict[str, Any], lv: int) -> list[dict[str, Any]]:
    """Flatten one `run_transfer` result into CSV rows (one per method)."""
    meta = results["_meta"]
    rows = []
    for method, metrics in results.items():
        if method == "_meta":
            continue
        row: dict[str, Any] = {
            "dataset": meta.get("dataset", ""),
            "pair": meta.get("pair", ""),
            "property": meta.get("property", ""),
            "method": method,
            "pls_components": lv,
            "n_source": meta.get("n_source", ""),
            "n_adapt": meta.get("n_adapt", ""),
            "n_test": meta.get("n_test", ""),
            "epsilon": meta.get("epsilon", ""),
            "n_channels": meta.get("n_channels", ""),
            "spectral_range": _range_label(meta.get("wavelength_range")),
            "status": metrics.get("status", ""),
        }
        for key in METRIC_KEYS:
            row[key] = metrics.get(key, "")
        rows.append(row)
    return rows


def write_rows(rows: list[dict[str, Any]], path: Path) -> None:
    """Write rows to CSV with a stable column order."""
    import csv

    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {path}")


def print_table(rows: list[dict[str, Any]]) -> None:
    """Print one compact block per (pair, property)."""
    from collections import defaultdict

    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[(row["pair"], row["property"])].append(row)

    for (pair, prop), members in groups.items():
        print(f"\n{pair}  property={prop}  (LV={members[0]['pls_components']}, "
              f"n_adapt={members[0]['n_adapt']}, n_test={members[0]['n_test']})")
        print(f"  {'method':14s} {'RMSE':>9s} {'R2':>8s} {'RPD':>7s} {'bias':>9s} {'k':>4s}")
        for row in members:
            def fmt(key: str, spec: str) -> str:
                value = row.get(key, "")
                return format(float(value), spec) if value not in ("", None) else " " * 6

            print(f"  {row['method']:14s} {fmt('RMSE', '9.4f')} {fmt('R2', '8.4f')} "
                  f"{fmt('RPD', '7.2f')} {fmt('bias', '9.4f')} {fmt('k', '4.1f')}")
