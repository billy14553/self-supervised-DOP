"""Run simulation experiments and write results.

Data
----
`make_data.generate_simulation` instantiates *this paper's own* disturbance model,
not another paper's simulation: the source domain is the reference instrument and the
target domain is ``x_t = (I + E) x* + h + xi`` with a low-rank response deviation ``E``,
an additive baseline ``h`` and a multiplicative gain.

Method set:

    M0_pls       PLS applied directly to the target domain (lower bound)
    M1_dop       DOP with supervised target reference values (reference line)
    M2_udop      unsupervised DOP (pycaltransfer)
    M3_dipals    domain-invariant PLS / di-PLS (pycaltransfer)
    M4_sdop      self-supervision DOP (this project, `src/sdop.py`)
    M5_qm_only   quantile mapping alone, no projection (ablation)
    M6_proj_only projection on *unaligned* pseudo-responses, no QM (ablation)
    M8_dmc       direct mean correction (baseline)

and two reference lines, scored on the *source* test block and never ranked with the
transfer arms:

    M7_indomain  the source model applied to the source test block (what the same samples
                 would carry had they stayed on the reference instrument)
    M9_sdop_source  the fitted sDOP model applied to the source test block (does the
                 universal model still work on the instrument it was trained for?)

M5 and M6 form a 2x2 factorial with M0 and M4, which is what separates the two
ingredients of sDOP (see `src/baselines.py`).

Huber re-weighting is intentionally absent: it is not part of the method. For the same
reason discrete outliers are not simulated -- the difference-matrix decomposition is a
plain SVD and therefore not robust; ROBPCA is possible future work.

Protocol
--------
The target domain is split at random (one seeded permutation per repeat) into an
unsupervised **adaptation** set and a held-out **test** set, with
`data.target_adapt_fraction` (default 0.3, following the SDOP paper's stability study).
Transductive methods see only the adaptation spectra; the test reference values are used
for scoring and nothing else. M1 does use labels, but only of the adaptation set.

Sweep axes
----------
Any *list-valued* key in `data`, `shift` or `model` becomes a sweep axis and the
config expands to the full cartesian product; scalar keys contribute a single point.
Model hyper-parameters can be swept the same way, e.g. ``"pls_components": [1, 2, 3]``,
and so can the adaptation fraction, e.g. ``"target_adapt_fraction": [0.2, 0.3, 0.5]``.
The projection rank is *not* sweepable: the explained-variance threshold is fixed at
``EXPLAINED_VARIANCE`` (the DOP paper's recommended ``v = 0.99``) and ``rank_mode`` is
forced to ``"variance"``, so no config can turn the rank rule into a free parameter.

Usage
-----
    python run_experiment.py <config.json> [--repeats N] [--out DIR]

Results are written as `sweep.csv` (long format), `summary.csv` (mean/std per point
and method) and `raw/run_<experiment>_p<point>_s<seed>.json`.
"""

from __future__ import annotations

import csv
import itertools
import json
import sys
from pathlib import Path
from typing import Any, Iterator

# Bytecode writing is disabled for every experiment run: the __pycache__ trees carry
# machine-specific timestamps and only add noise to a directory that is often synced
# or archived.
sys.dont_write_bytecode = True

import numpy as np  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.simulation.make_data import (  # noqa: E402
    SimulationConfig,
    _config_from_dict,
    generate_simulation,
)
from src.baselines import (  # noqa: E402
    METHODS,
    run_dipals,
    run_dmc,
    run_dop,
    run_pls,
    run_projection_only,
    run_qm_only,
    run_udop,
)
from src.eval import evaluate  # noqa: E402
from src.sdop import SDOP  # noqa: E402

# The Gaussian kernel width follows the original DOP paper: epsilon = 1/n0
# (Zeaiter et al., 2006, section 3.2). The rule needs a floor and a ceiling, both taken
# from the same paper:
#   * floor  -- when n0 is very large, 1/n0 drives the kernel toward a degenerate delta;
#   * ceiling -- when n0 is small (the real datasets have 30-615 source spectra) 1/n0
#     leaves the range the paper calls usable, 2.5e-4 to 1e-2 (section 5.2), where it
#     reports clear degradation above 1e-2.
# Clipping keeps epsilon inside the validated range instead of extrapolating the rule to
# sample sizes the paper never covered. The applied width is recorded in the per-run JSON
# under `raw/` (as `sigma`).
KERNEL_WIDTH_FLOOR = 2.5e-4
KERNEL_WIDTH_CEIL = 0.01

# The projection rank follows the original DOP paper (Zeaiter et al., 2006, section
# 3.2): k is the smallest number of components whose cumulative explained variance of
# the difference matrix reaches v, and the paper recommends fixing v = 0.99. This is
# deliberately a constant, not a config key -- it must not become a tunable parameter.
EXPLAINED_VARIANCE = 0.99
RANK_MODE = "variance"

# Model keys that are fixed by design and therefore never treated as sweep axes.
FIXED_MODEL_KEYS = frozenset({
    "rank_mode",
    "dop_explained_variance",
    "dop_projection_rank",
    "max_projection_rank",
})


def resolve_kernel_width(n_source: int) -> float:
    """``epsilon = clip(1/n_s, KERNEL_WIDTH_FLOOR, KERNEL_WIDTH_CEIL)``."""
    return float(np.clip(1.0 / max(1, int(n_source)), KERNEL_WIDTH_FLOOR, KERNEL_WIDTH_CEIL))


BASE_COLUMNS = ["experiment", "seed", "point_id"]

METRIC_COLUMNS = ["RMSE", "MAE", "RPD", "bias", "slope", "corr", "spearman", "R2",
                  "k", "qq_slope", "overlap_fraction", "n_adapt", "n_test"]

# Data/protocol axes: config key -> output column name.
DATA_AXES = {
    "target_adapt_fraction": "adapt_fraction",
    "adapt_subsample": "adapt_subsample",
}
DATA_DEFAULTS = {
    "target_adapt_fraction": 0.3,
    "adapt_subsample": 1.0,
}

# Data/shift axes: config key -> output column name. The names are the symbols of the
# disturbance model: `h_rms` is the additive baseline, `eps_mean`/`eps_rms`/`eps_order`
# describe the multiplicative coefficient.
SHIFT_AXES = {
    "h_rms": "h_rms",
    "eps_mean": "eps_mean",
    "eps_rms": "eps_rms",
    "eps_order": "eps_order",
    "sample_specific_probability": "sample_specific_prob",
    "score_jitter": "score_jitter",
}
SHIFT_DEFAULTS = {
    "h_rms": 0.0, "eps_mean": 0.0, "eps_rms": 0.0, "eps_order": 2,
    "sample_specific_probability": 0.0, "score_jitter": 0.0,
}

# Keys forwarded to `generate_simulation`.
OVERRIDE_KEYS = set(SHIFT_AXES.values())

# Protocol axes are consumed by `run_single` itself, not by the generator or a method.
PROTOCOL_KEYS = set(DATA_AXES.values())


def _as_list(value: Any, default: Any = None) -> list:
    if value is None:
        return list(default) if default is not None else [None]
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


def _model_axes(model_cfg: dict[str, Any]) -> dict[str, list]:
    """Model parameters given as lists become sweep axes; scalars stay fixed.

    This is what lets a config scan the number of PLS components without any code
    change. Keys in ``FIXED_MODEL_KEYS`` (the projection-rank rule) are always skipped,
    even if a config hands them a list.
    """
    return {
        k: list(v)
        for k, v in model_cfg.items()
        if isinstance(v, (list, tuple)) and k not in FIXED_MODEL_KEYS
    }


def _sweep_axis_names(cfg: dict[str, Any]) -> list[str]:
    """Ordered column names of every sweep axis in this config."""
    names = [DATA_AXES[k] for k in DATA_AXES]
    names += [SHIFT_AXES[k] for k in SHIFT_AXES]
    names += list(_model_axes(cfg.get("model", {})))
    return names


def _iter_sweep_points(cfg: dict[str, Any]) -> Iterator[dict[str, Any]]:
    """Expand the sweep axes of a config into individual override dicts."""
    data = cfg.get("data", {})
    shift = cfg.get("shift", {})
    model = cfg.get("model", {})

    axes: dict[str, list] = {}
    for src, out in DATA_AXES.items():
        axes[out] = _as_list(data.get(src), [DATA_DEFAULTS[src]])

    for src, out in SHIFT_AXES.items():
        axes[out] = _as_list(shift.get(src), [SHIFT_DEFAULTS[src]])

    axes.update(_model_axes(model))

    for combo in itertools.product(*axes.values()):
        yield dict(zip(axes.keys(), combo))


def _run_methods(
    dataset: dict[str, Any],
    cfg: dict[str, Any],
    model_overrides: dict[str, Any] | None = None,
    idx_adapt: np.ndarray | None = None,
    idx_test: np.ndarray | None = None,
) -> dict[str, Any]:
    """Run every requested method on one generated dataset.

    The target domain is split at random into an **adaptation** set (spectra only,
    used by every transductive method) and a **test** set (never seen during fitting,
    used only for scoring). Passing `idx_adapt` / `idx_test` is optional so the
    function stays usable without a split.
    """
    X_s, y_s = dataset["X_s"], dataset["y_s"]
    X_t_all, y_t_all = dataset["X_t"], dataset["y_t"]

    if idx_adapt is None:
        idx_adapt = np.arange(X_t_all.shape[0])
    if idx_test is None:
        idx_test = np.arange(X_t_all.shape[0])
    idx_adapt = np.asarray(idx_adapt, dtype=int)
    idx_test = np.asarray(idx_test, dtype=int)
    X_adapt, y_adapt = X_t_all[idx_adapt], y_t_all[idx_adapt]
    X_test, y_test = X_t_all[idx_test], y_t_all[idx_test]

    model_cfg = dict(cfg.get("model", {}))
    model_cfg.update(model_overrides or {})
    # The original DOP paper sets the Gaussian kernel width to epsilon = 1/n0
    # (Zeaiter et al., 2006, section 3.2). `kernel_width: null` in a config means
    # "use that rule"; a number overrides it.
    if model_cfg.get("kernel_width") is None:
        model_cfg["kernel_width"] = resolve_kernel_width(int(X_s.shape[0]))
    # The projection-rank rule is fixed by design (see EXPLAINED_VARIANCE above): the
    # config cannot change it, and the sweep cannot treat it as an axis.
    model_cfg["rank_mode"] = RANK_MODE
    model_cfg["dop_explained_variance"] = EXPLAINED_VARIANCE
    requested = cfg.get("methods", list(METHODS))

    results: dict[str, Any] = {}
    # The source test block: the same samples as the target test block, measured on the
    # reference instrument. The two reference arms below are scored against it, so their
    # errors are on the same footing as the transfer arms' (same samples, same y).
    X_s_test, y_s_test = X_s[idx_test], y_s[idx_test]

    for name in requested:
        try:
            y_ref = y_test
            if name == "M0_pls":
                pred, info = run_pls(X_s, y_s, X_test, model_cfg)
            elif name == "M1_dop":
                pred, info = run_dop(X_s, y_s, X_adapt, y_adapt, X_test, model_cfg)
            elif name == "M2_udop":
                pred, info = run_udop(X_s, y_s, X_adapt, X_test, model_cfg)
            elif name == "M3_dipals":
                pred, info = run_dipals(X_s, y_s, X_adapt, X_test, model_cfg)
            elif name == "M4_sdop":
                model = SDOP(
                    n_components=model_cfg.get("pls_components", 8),
                    rank_mode=model_cfg.get("rank_mode", "variance"),
                    projection_rank=model_cfg.get("dop_projection_rank", 3),
                    explained_variance=model_cfg.get("dop_explained_variance", 0.99),
                    kernel_width=model_cfg.get("kernel_width", 1.0),
                    max_projection_rank=model_cfg.get("max_projection_rank"),
                    # The default *is* the method (one round). A config that wants the
                    # refresh ablation must say "n_iter": 10 explicitly, so the sweep can
                    # never silently change the method's definition.
                    n_iter=model_cfg.get("n_iter", 1),
                    early_stop=model_cfg.get("early_stop", True),
                ).fit(X_s, y_s, X_adapt)
                pred, info = model.predict(X_test), dict(model.diagnostics_)
                info["n_iter"] = model.n_iter
            elif name == "M5_qm_only":
                pred, info = run_qm_only(X_s, y_s, X_adapt, X_test, model_cfg)
            elif name == "M6_proj_only":
                pred, info = run_projection_only(X_s, y_s, X_adapt, X_test, model_cfg)
            elif name == "M7_indomain":
                # Reference line: the source model applied to the source test block. This
                # is the floor the transfer cannot beat, not a competitor -- it is the
                # error the same samples would carry had they stayed on the source.
                pred, info = run_pls(X_s, y_s, X_s_test, model_cfg)
                y_ref = y_s_test
            elif name == "M8_dmc":
                pred, info = run_dmc(X_s, y_s, X_adapt, X_test, model_cfg)
            elif name == "M9_sdop_source":
                # The same fitted sDOP model applied to the source test block. Tests the
                # universality claim: one projection and one regression vector, applied
                # unchanged to either instrument. Refitted rather than reused so this arm
                # stays a drop-in for the dispatcher; the fit is deterministic.
                model = SDOP(
                    n_components=model_cfg.get("pls_components", 8),
                    rank_mode=model_cfg.get("rank_mode", "variance"),
                    projection_rank=model_cfg.get("dop_projection_rank", 3),
                    explained_variance=model_cfg.get("dop_explained_variance", 0.99),
                    kernel_width=model_cfg.get("kernel_width", 1.0),
                    max_projection_rank=model_cfg.get("max_projection_rank"),
                    n_iter=model_cfg.get("n_iter", 1),
                    early_stop=model_cfg.get("early_stop", True),
                ).fit(X_s, y_s, X_adapt)
                pred, info = model.predict(X_s_test), dict(model.diagnostics_)
                info["n_iter"] = model.n_iter
                y_ref = y_s_test
            else:
                raise ValueError(f"unknown method '{name}'")

            metrics = evaluate(pred, y_ref)
            metrics.update({k: v for k, v in info.items()})
            metrics["status"] = "ok"
            results[name] = metrics
        except Exception as exc:  # keep the sweep running, but never hide the reason
            print(f"[warn] {name} failed: {type(exc).__name__}: {exc}", file=sys.stderr)
            results[name] = {"status": f"error: {type(exc).__name__}: {exc}"}
    return results


def run_methods(
    dataset: dict[str, Any],
    cfg: dict[str, Any],
    idx_adapt: np.ndarray,
    idx_test: np.ndarray,
) -> dict[str, Any]:
    """Public entry point for the real-data experiments (`experiments/real_common.py`).

    They reuse this dispatcher rather than re-implementing it, so the simulation and the
    real datasets can never drift apart in how a method is configured (kernel width
    rule, forced projection rank, method set).
    """
    return _run_methods(dataset, cfg, None, idx_adapt, idx_test)


def run_single(config: dict[str, Any], overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """Generate one dataset, split the target domain, and run every method."""
    overrides = overrides or {}
    sim_cfg: SimulationConfig = _config_from_dict(config)
    if "seed" in overrides:
        sim_cfg.seed = int(overrides["seed"])
    # Optionally hold the *instrument* fixed while the samples are re-drawn. Without this
    # the generator draws a fresh E, baseline polynomial and band profiles every repeat,
    # so a batch-level bias (which no method can remove from within a repeat) is booked as
    # repeat-to-repeat noise.
    if "profile_seed" in overrides:
        sim_cfg.profile_seed = int(overrides["profile_seed"])

    # Sweep axes land back on the dataclass, because the generator reads the whole shift
    # block from the config instead of taking per-call keyword overrides.
    shift_field = {
        "h_rms": "h_rms",
        "eps_mean": "eps_mean",
        "eps_rms": "eps_rms",
        "eps_order": "eps_order",
        "sample_specific_prob": "sample_specific_probability",
        "score_jitter": "score_jitter",
    }
    for axis, value in overrides.items():
        if axis in shift_field and value is not None:
            setattr(sim_cfg.shift, shift_field[axis], value)

    model_overrides = {
        k: v
        for k, v in overrides.items()
        if k not in OVERRIDE_KEYS
        and k not in PROTOCOL_KEYS
        and k not in ("seed", "profile_seed")
    }

    dataset = generate_simulation(sim_cfg)

    # Protocol: a RANDOM split of the target domain into an unsupervised adaptation set
    # and a held-out test set -- the same rule as the real data (one permutation, drawn
    # once per repeat from the run seed). No method ever sees the test reference values;
    # only M1 sees labels, and only of the adaptation set.
    adapt_fraction = float(
        overrides.get(
            "adapt_fraction",
            config.get("data", {}).get(
                "target_adapt_fraction", DATA_DEFAULTS["target_adapt_fraction"]
            ),
        )
    )
    rng = np.random.default_rng(sim_cfg.seed)
    perm = rng.permutation(dataset["X_t"].shape[0])
    n_adapt = int(round(adapt_fraction * perm.size))
    idx_pool, idx_test = perm[:n_adapt], perm[n_adapt:]

    # Adaptation-size experiment. The *test set is held fixed* and only the number of
    # adaptation spectra varies, so the RMSEP curve isolates the effect of calibration
    # data from the effect of which samples happen to land in the test set.
    subsample = float(overrides.get("adapt_subsample", DATA_DEFAULTS["adapt_subsample"]))
    if subsample >= 1.0 or idx_pool.size < 3:
        idx_adapt = idx_pool
    else:
        n_keep = int(np.clip(round(subsample * idx_pool.size), 2, idx_pool.size))
        idx_adapt = np.sort(rng.choice(idx_pool, size=n_keep, replace=False))

    results = _run_methods(dataset, config, model_overrides, idx_adapt, idx_test)
    results["_meta"] = {
        "seed": int(sim_cfg.seed),
        "profile_seed": int(sim_cfg.profile_seed),
        "n_samples_source": int(len(dataset["X_s"])),
        "n_samples_target": int(len(dataset["X_t"])),
        "n_adapt": int(idx_adapt.size),
        "n_test": int(idx_test.size),
        "adapt_fraction": adapt_fraction,
        "adapt_subsample": subsample,
        "overrides": {k: v for k, v in overrides.items() if k != "seed"},
    }
    return results


def sweep(config: dict[str, Any], out_dir: Path, n_repeats: int | None = None) -> None:
    """Run the full sweep, writing `sweep.csv`, `summary.csv` and per-seed JSON.

    Outputs go to ``<out_dir>/<experiment>/`` so several configs can share one results
    directory without overwriting each other.
    """
    experiment = str(config.get("experiment", "simulation"))
    out_dir = Path(out_dir) / experiment
    raw_dir = out_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    base_seed = int(config.get("seed", 0))
    # `profile_seed` pins the instrument (band profiles, E, shared baseline polynomial)
    # across repeats, so the repeats re-draw *samples*, not the whole instrument. Defaults
    # to `seed` when absent.
    profile_seed = int(config.get("profile_seed", base_seed))
    repeats = int(n_repeats if n_repeats is not None else config.get("n_repeats", 1))
    axis_names = _sweep_axis_names(config)
    points = list(_iter_sweep_points(config))

    sweep_columns = [*BASE_COLUMNS, *axis_names, "method", "status", *METRIC_COLUMNS]

    rows: list[dict[str, Any]] = []
    for point_id, point in enumerate(points):
        for rep in range(repeats):
            seed = base_seed + rep
            results = run_single(
                config, {**point, "seed": seed, "profile_seed": profile_seed}
            )
            (raw_dir / f"run_{experiment}_p{point_id:03d}_s{seed:04d}.json").write_text(
                json.dumps(results, indent=2, default=str), encoding="utf-8"
            )
            for method, metrics in results.items():
                if method == "_meta":
                    continue
                meta = results["_meta"]
                row: dict[str, Any] = {
                    "experiment": experiment,
                    "seed": seed,
                    "point_id": point_id,
                    **{k: point.get(k, "") for k in axis_names},
                    "method": method,
                    "status": metrics.get("status", ""),
                    "n_adapt": meta.get("n_adapt", ""),
                    "n_test": meta.get("n_test", ""),
                }
                for col in METRIC_COLUMNS:
                    row.setdefault(col, metrics.get(col, ""))
                rows.append(row)
        print(f"[sweep] point {point_id + 1}/{len(points)} done ({experiment})")

    with (out_dir / "sweep.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=sweep_columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    _write_summary(rows, out_dir / "summary.csv", [*axis_names, "method"])


def _write_summary(rows: list[dict[str, Any]], path: Path, group_keys: list[str]) -> None:
    """Mean/std of every numeric metric, grouped by sweep point and method."""
    groups: dict[tuple, list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault(tuple(row.get(k, "") for k in group_keys), []).append(row)

    fieldnames = ["experiment", *group_keys, "n",
                  *[f"{m}_{s}" for m in METRIC_COLUMNS for s in ("mean", "std")]]

    out_rows = []
    for group_key, members in sorted(groups.items(), key=lambda kv: str(kv[0])):
        row: dict[str, Any] = {"experiment": members[0]["experiment"]}
        row.update(dict(zip(group_keys, group_key)))
        row["n"] = len(members)
        for col in METRIC_COLUMNS:
            vals = []
            for m in members:
                raw = m.get(col)
                if raw in ("", None):
                    continue
                try:
                    value = float(raw)
                except (TypeError, ValueError):
                    continue
                if np.isfinite(value):
                    vals.append(value)
            row[f"{col}_mean"] = float(np.mean(vals)) if vals else ""
            row[f"{col}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else ""
        out_rows.append(row)

    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(out_rows)


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        print(__doc__)
        return 1

    config_path = Path(argv[0])
    config = json.loads(config_path.read_text(encoding="utf-8"))

    n_repeats = None
    out_dir_arg = None
    if "--repeats" in argv:
        n_repeats = int(argv[argv.index("--repeats") + 1])
    if "--out" in argv:
        out_dir_arg = argv[argv.index("--out") + 1]

    out_dir = Path(out_dir_arg) if out_dir_arg else Path(config.get("out_dir", "results"))
    if not out_dir.is_absolute():
        out_dir = PROJECT_ROOT / "experiments" / "simulation" / out_dir

    sweep(config, out_dir, n_repeats=n_repeats)
    print(f"Results written to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
