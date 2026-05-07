"""Custom IPOPT linear solver for the TV-MPCC denoising augmented KKT.

Strategy (denoising, ``A = None`` only): per-pixel polar elimination of the
local 9-equation block, leaving a reduced symmetric indefinite system on
``(Δu, Δα, λ_h1)`` that is factorized with HSL MA57.  See the design plan in
``.claude/plans/`` for the algebraic derivation and inertia accounting.

The current implementation is a **scaffold**: it routes every call through a
cold MA57 on the full augmented system, validating the pympcc callback
contract end-to-end.  Stage 1 / Stage 2 elimination kernels are layered in by
subsequent commits and selectively replace the fallback path.
"""
from __future__ import annotations

import os
import time
from typing import Callable, Optional

import numpy as np
import scipy.sparse as sp

from .ma57 import MA57Solver, _DEFAULT_LIB
from .ma97 import MA97Solver, MATRIX_REAL_INDEF, _DEFAULT_LIB as _MA97_DEFAULT_LIB


SolverFn = Callable[
    [int, np.ndarray, np.ndarray, np.ndarray, int, np.ndarray],
    tuple[np.ndarray, int],
]


def make_normal_eq_solver_fn(
    problem,
    *,
    ma57_lib_path: str = _DEFAULT_LIB,
    r_floor: float = 1e-8,
) -> SolverFn:
    """Build an IPOPT ``linear_solver_fn`` callback for the TV-MPCC.

    Parameters
    ----------
    problem
        ``MPCCProblem`` returned by :func:`build_tv_mpcc` with ``A=None``.
        Must carry the ``_tv_mpcc_meta`` attribute attached by ``problem.py``.
    ma57_lib_path
        Path to ``libhsl_ma57``.  Defaults to the build location used by
        :class:`MA57Solver`.
    r_floor
        Minimum ``|r_i|`` threshold below which Stage 1 elimination is
        considered ill-conditioned and the call is routed through the cold
        MA57 fallback.  (Reserved for the structured solve.)

    Returns
    -------
    solver_fn : callable
        Callback with the signature documented in
        ``pympcc/cython/_custom_solver.pyx``::

            solver_fn(dim, ia, ja, vals, nrhs, rhs) -> (solution, neg_evals)

        ``ia/ja`` are 0-based COO lower-triangle indices; duplicate entries
        at the same ``(i, j)`` must be summed.
    """
    meta = getattr(problem, "_tv_mpcc_meta", None)
    if meta is None:
        raise ValueError(
            "problem is missing _tv_mpcc_meta — was it built with build_tv_mpcc?"
        )
    if meta["A"] is not None:
        raise NotImplementedError(
            "normal-equations solver currently supports denoising only (A=None)"
        )

    icntl_overrides = _parse_icntl_overrides(os.environ.get("TVMPCC_MA57_ICNTL", ""))
    if icntl_overrides:
        print(f"[linear_solver] MA57 ICNTL overrides: {icntl_overrides}")
    backend = os.environ.get("TVMPCC_LINSOL_BACKEND", "ma57").lower()
    if backend not in ("ma57", "ma97"):
        raise ValueError(f"unknown backend {backend!r}; expected ma57 or ma97")
    ma97 = None
    if backend == "ma97":
        ma97_ord = os.environ.get("TVMPCC_MA97_ORDER")
        ma97_scale = os.environ.get("TVMPCC_MA97_SCALE")
        ma97 = MA97Solver(
            _MA97_DEFAULT_LIB,
            ordering=int(ma97_ord) if ma97_ord else None,
            scaling=int(ma97_scale) if ma97_scale else None,
        )
        print(
            f"[linear_solver] backend=ma97 "
            f"ordering={ma97._control.ordering} scaling={ma97._control.scaling} "
            f"OMP_NUM_THREADS={os.environ.get('OMP_NUM_THREADS', '<unset>')}"
        )
    state = {
        "backend": backend,
        "ma57": MA57Solver(ma57_lib_path, icntl_overrides=icntl_overrides),
        "ma97": ma97,
        "analyzed_pattern": None,
        "schur_plan": None,
        "schur_irn": None,
        "schur_jcn": None,
        "schur_keep": None,
        "schur_dim": None,
        "schur_ig_diag_red_idx": None,
        "n_calls": 0,
        "n_fallback": 0,
        "n_schur": 0,
        "r_floor": r_floor,
        "meta": meta,
        # Profiling counters (full-MA57 path)
        "t_analyze": 0.0,
        "t_factorize": 0.0,
        "t_solve": 0.0,
        "t_assemble": 0.0,
        "n_analyze": 0,
        "n_factorize": 0,
        "n_solve": 0,
        "info_log": [],   # list of (call_idx, INFO copy, RINFO copy) when profiling
    }

    def solver_fn(
        dim: int,
        ia: np.ndarray,
        ja: np.ndarray,
        vals: np.ndarray,
        nrhs: int,
        rhs: np.ndarray,
    ) -> tuple[np.ndarray, int]:
        state["n_calls"] += 1
        # Optional: dump the first call's COO triplet for offline structural
        # analysis.  Trigger with env var TVMPCC_KKT_DUMP=/path/to/file.npz.
        dump_path = os.environ.get("TVMPCC_KKT_DUMP")
        if dump_path and state["n_calls"] == 1:
            np.savez_compressed(
                dump_path,
                dim=dim,
                ia=np.asarray(ia, dtype=np.int64),
                ja=np.asarray(ja, dtype=np.int64),
                vals=np.asarray(vals, dtype=np.float64),
                nrhs=nrhs,
                rhs=np.asarray(rhs, dtype=np.float64),
                meta_n=meta["d"] + 5 * meta["m"] + meta["p"],
                meta_n_eq=meta["n_eq"],
                meta_d=meta["d"],
                meta_m=meta["m"],
                meta_p=meta["p"],
            )
            print(f"[linear_solver] dumped first KKT call to {dump_path}")
        try:
            mode = os.environ.get("TVMPCC_LINSOL_MODE", "full")
            if mode == "slack":
                return _solve_schur_slack(state, dim, ia, ja, vals, nrhs, rhs)
            if mode == "xelim":
                return _solve_schur_xelim(state, dim, ia, ja, vals, nrhs, rhs)
            if mode == "xelim2":
                return _solve_schur_xelim2(state, dim, ia, ja, vals, nrhs, rhs)
            if state["backend"] == "ma97":
                return _solve_full_ma97(state, dim, ia, ja, vals, nrhs, rhs)
            return _solve_full_ma57(state, dim, ia, ja, vals, nrhs, rhs)
        except Exception:
            import traceback
            traceback.print_exc()
            raise

    solver_fn.state = state  # expose diagnostics on the closure

    def _print_profile() -> None:
        if state["backend"] == "ma97":
            _emit_ma97_profile(state, state.get("last_dim", 0))
        else:
            _emit_ma57_profile(state, state.get("last_dim", 0))

    solver_fn.print_profile = _print_profile
    return solver_fn


def _solve_full_ma57(
    state: dict,
    dim: int,
    ia: np.ndarray,
    ja: np.ndarray,
    vals: np.ndarray,
    nrhs: int,
    rhs: np.ndarray,
) -> tuple[np.ndarray, int]:
    """Cold MA57 on the full augmented system (fallback / v0 baseline).

    IPOPT's COO triplet may contain duplicate ``(i, j)`` entries that must be
    summed.  We re-sum every call (simple) — symbolic analysis is reused
    across calls because the sparsity *pattern* (the (i, j) set) is fixed
    even when individual duplicate offsets shift between iterations.
    """
    state["n_fallback"] += 1
    state["last_dim"] = dim
    for k, v in (
        ("t_analyze", 0.0), ("t_factorize", 0.0), ("t_solve", 0.0),
        ("t_assemble", 0.0), ("t_reuse_check", 0.0),
        ("n_analyze", 0), ("n_factorize", 0), ("n_factor_hits", 0),
        ("n_solve", 0), ("info_log", []),
        ("last_a", None), ("last_neg_eigs", 0),
    ):
        state.setdefault(k, v)
    ma57 = state["ma57"]

    profile = os.environ.get("TVMPCC_MA57_PROFILE", "") not in ("", "0")
    reuse_disabled = os.environ.get("TVMPCC_NO_REUSE", "") not in ("", "0")

    t0 = time.perf_counter()
    irn, jcn, a = _coo_sum_duplicates_1based(ia, ja, vals, dim)
    pattern_key = (len(irn), int(irn.sum()), int(jcn.sum()))
    t1 = time.perf_counter()
    state["t_assemble"] += t1 - t0

    if state["analyzed_pattern"] != pattern_key:
        t0 = time.perf_counter()
        ma57.analyze(dim, irn, jcn)
        state["t_analyze"] += time.perf_counter() - t0
        state["n_analyze"] += 1
        state["analyzed_pattern"] = pattern_key
        state["last_a"] = None  # pattern changed — old factor is stale

    last_a = state["last_a"]
    reuse_hit = False
    if (
        not reuse_disabled
        and last_a is not None
        and last_a.shape == a.shape
    ):
        t0 = time.perf_counter()
        reuse_hit = bool(np.array_equal(last_a, a))
        state["t_reuse_check"] += time.perf_counter() - t0

    if reuse_hit:
        state["n_factor_hits"] += 1
        neg_eigs = state["last_neg_eigs"]
    else:
        t0 = time.perf_counter()
        ma57.factorize(a)
        state["t_factorize"] += time.perf_counter() - t0
        state["n_factorize"] += 1
        neg_eigs = ma57.neg_eigs
        state["last_a"] = a.copy()
        state["last_neg_eigs"] = neg_eigs

        if profile:
            state["info_log"].append(
                (
                    state["n_calls"],
                    np.array(ma57._info, copy=True),
                    np.array(ma57._rinfo, copy=True),
                )
            )

    rhs_mat = np.asarray(rhs, dtype=np.float64).reshape(dim, nrhs, order="F")
    t0 = time.perf_counter()
    sol = ma57.solve(rhs_mat)
    state["t_solve"] += time.perf_counter() - t0
    state["n_solve"] += 1
    sol_flat = np.ascontiguousarray(sol).reshape(-1, order="F")

    if profile and (state["n_calls"] == 1 or state["n_calls"] % 50 == 0):
        _emit_ma57_profile(state, dim)

    return sol_flat, neg_eigs


def _solve_full_ma97(
    state: dict,
    dim: int,
    ia: np.ndarray,
    ja: np.ndarray,
    vals: np.ndarray,
    nrhs: int,
    rhs: np.ndarray,
) -> tuple[np.ndarray, int]:
    """MA97 mirror of :func:`_solve_full_ma57`.

    Uses MA97's 0-based COO interface (``control.f_arrays = 0``) and
    ``info.num_neg`` for inertia.  Honours the same factor-reuse cache
    keyed on dedup'd value array.
    """
    state["n_fallback"] += 1
    state["last_dim"] = dim
    for k, v in (
        ("t_analyze", 0.0), ("t_factorize", 0.0), ("t_solve", 0.0),
        ("t_assemble", 0.0), ("t_reuse_check", 0.0),
        ("n_analyze", 0), ("n_factorize", 0), ("n_factor_hits", 0),
        ("n_solve", 0), ("info_log", []),
        ("last_a", None), ("last_neg_eigs", 0),
    ):
        state.setdefault(k, v)
    ma97 = state["ma97"]

    reuse_disabled = os.environ.get("TVMPCC_NO_REUSE", "") not in ("", "0")

    t0 = time.perf_counter()
    # MA57 dedup returns 1-based; subtract 1 for MA97's 0-based interface.
    irn1, jcn1, a = _coo_sum_duplicates_1based(ia, ja, vals, dim)
    irn0 = irn1 - 1
    jcn0 = jcn1 - 1
    pattern_key = (len(irn0), int(irn0.sum()), int(jcn0.sum()))
    t1 = time.perf_counter()
    state["t_assemble"] += t1 - t0

    if state["analyzed_pattern"] != pattern_key:
        t0 = time.perf_counter()
        ma97.analyze_coord(dim, irn0, jcn0)
        state["t_analyze"] += time.perf_counter() - t0
        state["n_analyze"] += 1
        state["analyzed_pattern"] = pattern_key
        state["last_a"] = None  # pattern changed — old factor is stale

    last_a = state["last_a"]
    reuse_hit = False
    if (
        not reuse_disabled
        and last_a is not None
        and last_a.shape == a.shape
    ):
        t0 = time.perf_counter()
        reuse_hit = bool(np.array_equal(last_a, a))
        state["t_reuse_check"] += time.perf_counter() - t0

    if reuse_hit:
        state["n_factor_hits"] += 1
        neg_eigs = state["last_neg_eigs"]
    else:
        t0 = time.perf_counter()
        ma97.factorize(a, matrix_type=MATRIX_REAL_INDEF)
        state["t_factorize"] += time.perf_counter() - t0
        state["n_factorize"] += 1
        neg_eigs = ma97.neg_eigs
        state["last_a"] = a.copy()
        state["last_neg_eigs"] = neg_eigs

    rhs_mat = np.asarray(rhs, dtype=np.float64).reshape(dim, nrhs, order="F")
    t0 = time.perf_counter()
    sol = ma97.solve(rhs_mat)
    state["t_solve"] += time.perf_counter() - t0
    state["n_solve"] += 1
    sol_flat = np.ascontiguousarray(sol).reshape(-1, order="F")

    profile = os.environ.get("TVMPCC_MA57_PROFILE", "") not in ("", "0")
    if profile and (state["n_calls"] == 1 or state["n_calls"] % 50 == 0):
        _emit_ma97_profile(state, dim)

    return sol_flat, neg_eigs


def _emit_ma97_profile(state: dict, dim: int) -> None:
    """Phase-cost summary for the MA97 backend (no INFO array dump)."""
    n_fact = max(state["n_factorize"], 1)
    n_solve = max(state["n_solve"], 1)
    n_hits = state.get("n_factor_hits", 0)
    n_total = state["n_factorize"] + n_hits
    hit_rate = n_hits / max(n_total, 1)
    print(
        f"[ma97-profile] call={state['n_calls']} dim={dim} "
        f"analyze={state['t_analyze']:.3f}s ({state['n_analyze']}) "
        f"factorize={state['t_factorize']:.3f}s ({state['n_factorize']}, "
        f"avg {state['t_factorize'] / n_fact * 1e3:.1f} ms) "
        f"reuse_hits={n_hits} ({hit_rate * 100:.1f}%) "
        f"reuse_check={state.get('t_reuse_check', 0.0):.3f}s "
        f"solve={state['t_solve']:.3f}s ({state['n_solve']}, "
        f"avg {state['t_solve'] / n_solve * 1e3:.1f} ms) "
        f"assemble={state['t_assemble']:.3f}s",
        flush=True,
    )


def _emit_ma57_profile(state: dict, dim: int) -> None:
    """Print a running summary of MA57 phase costs and the latest INFO/RINFO."""
    log = state["info_log"]
    if not log:
        return
    last_call, info, rinfo = log[-1]
    n_fact = max(state["n_factorize"], 1)
    n_solve = max(state["n_solve"], 1)
    n_hits = state.get("n_factor_hits", 0)
    n_total = state["n_factorize"] + n_hits
    hit_rate = n_hits / max(n_total, 1)
    print(
        f"[ma57-profile] call={state['n_calls']} dim={dim} "
        f"analyze={state['t_analyze']:.3f}s ({state['n_analyze']}) "
        f"factorize={state['t_factorize']:.3f}s ({state['n_factorize']}, "
        f"avg {state['t_factorize'] / n_fact * 1e3:.1f} ms) "
        f"reuse_hits={n_hits} ({hit_rate * 100:.1f}%) "
        f"reuse_check={state.get('t_reuse_check', 0.0):.3f}s "
        f"solve={state['t_solve']:.3f}s ({state['n_solve']}, "
        f"avg {state['t_solve'] / n_solve * 1e3:.1f} ms) "
        f"assemble={state['t_assemble']:.3f}s",
        flush=True,
    )
    # INFO is 1-indexed in MA57 docs; the array is 0-indexed in Python.
    # Key entries (post-factorize, ma57bd_):
    #   INFO(14) = real entries used in factor       [idx 13]
    #   INFO(15) = integer entries used in factor    [idx 14]
    #   INFO(20) = number of compresses              [idx 19]
    #   INFO(24) = negative eigenvalues              [idx 23]
    #   INFO(25) = matrix rank                       [idx 24]
    #   INFO(28) = number of 2x2 pivots              [idx 27]
    #   RINFO(3) = floating-point ops in assembly    [idx 2]
    #   RINFO(4) = floating-point ops in elim        [idx 3]
    #   RINFO(5) = pivot growth bound (max element)  [idx 4]
    print(
        f"[ma57-profile]   INFO(14,15,20,24,25,28) = "
        f"{int(info[13])}, {int(info[14])}, {int(info[19])}, "
        f"{int(info[23])}, {int(info[24])}, {int(info[27])}",
        flush=True,
    )
    print(
        f"[ma57-profile]   RINFO(3,4,5) = "
        f"{rinfo[2]:.3e}, {rinfo[3]:.3e}, {rinfo[4]:.3e}",
        flush=True,
    )


def _parse_icntl_overrides(spec: str) -> dict[int, int]:
    """Parse env-var spec like ``ord:4,scale:1`` into ICNTL index overrides.

    Aliases: ``ord`` → ICNTL(6) ordering, ``scale`` → ICNTL(15) MC64 scaling,
    ``pivot`` → ICNTL(7), ``thresh`` → ICNTL(8). Numeric keys (e.g. ``6:4``)
    are passed through verbatim.
    """
    if not spec:
        return {}
    aliases = {"ord": 6, "scale": 15, "pivot": 7, "thresh": 8}
    out: dict[int, int] = {}
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        k, _, v = part.partition(":")
        key = aliases.get(k.strip().lower())
        if key is None:
            try:
                key = int(k)
            except ValueError as exc:
                raise ValueError(f"unknown ICNTL key {k!r}") from exc
        out[key] = int(v)
    return out


def _coo_sum_duplicates_1based(
    ia: np.ndarray,
    ja: np.ndarray,
    vals: np.ndarray,
    dim: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Collapse duplicate (i, j) entries and return MA57's 1-based triplet.

    IPOPT may emit the same (i, j) multiple times; MA57's analyze expects
    each pattern entry once.  We sort by linear index and reduce.
    """
    ia = np.asarray(ia, dtype=np.int64)
    ja = np.asarray(ja, dtype=np.int64)
    vals = np.asarray(vals, dtype=np.float64)

    key = ia * dim + ja
    order = np.argsort(key, kind="stable")
    key_s = key[order]
    vals_s = vals[order]

    boundaries = np.concatenate(([True], key_s[1:] != key_s[:-1]))
    group_starts = np.flatnonzero(boundaries)
    summed = np.add.reduceat(vals_s, group_starts)
    key_unique = key_s[group_starts]

    irn = (key_unique // dim).astype(np.int32) + 1
    jcn = (key_unique % dim).astype(np.int32) + 1
    return irn, jcn, summed


# ---------------------------------------------------------------------------
# KKT decomposition plan
# ---------------------------------------------------------------------------
#
# IPOPT hands us the lower triangle of the symmetric augmented system
#
#       [ W + Σ_x + δ_w I        A_h^T          A_g^T          0    ]
#       [ A_h                   -δ_c I           0             0    ]
#       [ A_g                    0               0            -I    ]
#       [ 0                      0              -I            Σ_s   ]
#
# laid out with variable order  [x(n) | s(n_ineq) | λ_eq(n_eq) | λ_g(n_ineq)],
# but in row-major lower-tri the (s,s) and (λ_g,λ_g) slots only appear via the
# diagonal Σ_s and the off-diagonal -I.  In our convention the block layout
# (after sorting rows so all "smaller" indices come first) is:
#
#    rows 0..n-1                    : x
#    rows n..n+n_ineq-1             : s      (offset s0)
#    rows n+n_ineq..n+n_ineq+n_eq-1 : λ_eq   (offset eq0)
#    rows n+n_ineq+n_eq..dim-1      : λ_g    (offset ig0)
#
# The lower-tri blocks we expect (verified empirically against an N=8 dump):
#    (x,x)      diag                    n entries
#    (s,s)      diag                    n_ineq
#    (eq,eq)    diag                    n_eq    (-δ_c I + reg)
#    (ig,ig)    diag                    n_ineq  (-δ_c I + reg)
#    (eq,x)     off-diag, A_h pattern   ≈ 19·m entries (5·d for h1 etc.)
#    (ig,x)     off-diag, A_g pattern   6·m entries (G:m, H:2m, C:3m)
#    (ig,s)     off-diag, -I            n_ineq entries (g(x) - s = 0)
#
# The (x,x) block is *purely diagonal* — IPOPT applies the L-BFGS rank-2L
# update internally via SMW, so we never see those off-diagonals here.
# ---------------------------------------------------------------------------


def _build_kkt_decomposition_plan(
    ia: np.ndarray,
    ja: np.ndarray,
    dim: int,
    meta: dict,
) -> dict:
    """Compile a once-per-pattern map from the COO triplet to named blocks.

    The returned plan can be applied by ``_apply_decomposition_plan`` to a
    fresh ``vals`` array on every IPOPT call without re-sorting.

    Returns
    -------
    plan : dict
        sum_perm    int64[N_raw]      raw-idx -> sorted-slot
        sum_starts  int64[M]          group_starts for np.add.reduceat
        irn, jcn    int32[M]          1-based unique lower-tri (for MA57)
        ij_to_k     dict[(i,j) -> int]  0-based (i,j) -> dedup index
        role_idx    dict[name -> int32 array]  indices into the dedup'ed vals
        unmatched   int32 array       dedup indices not claimed by any role
                                      (sanity check; should be empty)
    """
    n   = meta["d"] + 5 * meta["m"] + meta["p"]
    n_eq = meta["n_eq"]
    n_ineq = (dim - n - n_eq) // 2
    if 2 * n_ineq + n + n_eq != dim:
        raise ValueError(
            f"dim={dim} inconsistent with n={n}, n_eq={n_eq}: implied "
            f"n_ineq={(dim - n - n_eq) / 2} is not integral"
        )

    d, m, p = meta["d"], meta["m"], meta["p"]
    sl = meta["slices"]
    pat = meta["sparsity"]
    pixel_to_block = meta.get("pixel_to_block")

    # Sort by linear key; precompute the once-and-for-all group_starts.
    ia = np.asarray(ia, dtype=np.int64)
    ja = np.asarray(ja, dtype=np.int64)
    key = ia * dim + ja
    sum_perm = np.argsort(key, kind="stable").astype(np.int64)
    key_s = key[sum_perm]
    boundaries = np.concatenate(([True], key_s[1:] != key_s[:-1]))
    sum_starts = np.flatnonzero(boundaries).astype(np.int64)
    key_unique = key_s[sum_starts]
    M = len(key_unique)

    irn_0 = (key_unique // dim).astype(np.int64)
    jcn_0 = (key_unique % dim).astype(np.int64)
    ij_to_k = {(int(i), int(j)): k for k, (i, j) in enumerate(zip(irn_0, jcn_0))}

    s0  = n
    eq0 = n + n_ineq
    ig0 = n + n_ineq + n_eq

    def lookup_pairs(rows: np.ndarray, cols: np.ndarray, label: str) -> np.ndarray:
        """Vectorized dedup-index lookup; rows[k] >= cols[k] required."""
        out = np.empty(len(rows), dtype=np.int64)
        for k, (r, c) in enumerate(zip(rows, cols)):
            r, c = int(r), int(c)
            if r < c:
                r, c = c, r  # promote to lower triangle
            try:
                out[k] = ij_to_k[(r, c)]
            except KeyError as e:
                raise KeyError(
                    f"{label}: COO is missing expected lower-tri entry ({r},{c})"
                ) from e
        return out

    role_idx: dict[str, np.ndarray] = {}

    # ---- diagonals ----
    role_idx["xx_diag"] = lookup_pairs(np.arange(n), np.arange(n), "xx_diag")
    role_idx["ss_diag"] = lookup_pairs(
        s0 + np.arange(n_ineq), s0 + np.arange(n_ineq), "ss_diag"
    )
    role_idx["eq_diag"] = lookup_pairs(
        eq0 + np.arange(n_eq), eq0 + np.arange(n_eq), "eq_diag"
    )
    role_idx["ig_diag"] = lookup_pairs(
        ig0 + np.arange(n_ineq), ig0 + np.arange(n_ineq), "ig_diag"
    )

    # ---- (ig, s) = -I slack coupling ----
    role_idx["ig_to_s"] = lookup_pairs(
        ig0 + np.arange(n_ineq), s0 + np.arange(n_ineq), "ig_to_s"
    )

    # ---- (eq, x) = A_h, broken out by sub-block ----
    # h1 row offset, h2x, h2y, h3x, h3y in the equality Jacobian.
    r_h1, r_h2x, r_h2y = 0, d, d + m
    r_h3x, r_h3y = d + 2 * m, d + 3 * m

    # h1: u (I_d for denoising; AtA for deblur), qx (Kx^T), qy (Ky^T).
    Kx = meta["Kx"]
    Ky = meta["Ky"]
    Kxt = Kx.T.tocoo()
    Kyt = Ky.T.tocoo()

    if meta["A"] is None:
        h1_u_rows = np.arange(d) + r_h1
        h1_u_cols = np.arange(d) + sl["u"].start
    else:
        AtA = (meta["A"].T @ meta["A"]).tocoo()
        h1_u_rows = AtA.row + r_h1
        h1_u_cols = AtA.col + sl["u"].start
    role_idx["eq_h1_u"]  = lookup_pairs(eq0 + h1_u_rows, h1_u_cols, "eq_h1_u")
    role_idx["eq_h1_qx"] = lookup_pairs(
        eq0 + Kxt.row + r_h1, Kxt.col + sl["qx"].start, "eq_h1_qx"
    )
    role_idx["eq_h1_qy"] = lookup_pairs(
        eq0 + Kyt.row + r_h1, Kyt.col + sl["qy"].start, "eq_h1_qy"
    )

    # h2x: row of Kx (∂/∂u), diag (∂/∂r), diag (∂/∂θ).
    Kx_coo = Kx.tocoo()
    Ky_coo = Ky.tocoo()
    role_idx["eq_h2x_u"]  = lookup_pairs(
        eq0 + Kx_coo.row + r_h2x, Kx_coo.col + sl["u"].start, "eq_h2x_u"
    )
    role_idx["eq_h2x_r"]  = lookup_pairs(
        eq0 + r_h2x + np.arange(m), sl["r"].start + np.arange(m), "eq_h2x_r"
    )
    role_idx["eq_h2x_th"] = lookup_pairs(
        eq0 + r_h2x + np.arange(m), sl["theta"].start + np.arange(m), "eq_h2x_th"
    )

    # h2y: row of Ky (∂/∂u), diag (∂/∂r), diag (∂/∂θ).
    role_idx["eq_h2y_u"]  = lookup_pairs(
        eq0 + Ky_coo.row + r_h2y, Ky_coo.col + sl["u"].start, "eq_h2y_u"
    )
    role_idx["eq_h2y_r"]  = lookup_pairs(
        eq0 + r_h2y + np.arange(m), sl["r"].start + np.arange(m), "eq_h2y_r"
    )
    role_idx["eq_h2y_th"] = lookup_pairs(
        eq0 + r_h2y + np.arange(m), sl["theta"].start + np.arange(m), "eq_h2y_th"
    )

    # h3x / h3y: each has diag entries on (qx|qy), (δ), (θ).
    role_idx["eq_h3x_qx"] = lookup_pairs(
        eq0 + r_h3x + np.arange(m), sl["qx"].start + np.arange(m), "eq_h3x_qx"
    )
    role_idx["eq_h3x_d"]  = lookup_pairs(
        eq0 + r_h3x + np.arange(m), sl["delta"].start + np.arange(m), "eq_h3x_d"
    )
    role_idx["eq_h3x_th"] = lookup_pairs(
        eq0 + r_h3x + np.arange(m), sl["theta"].start + np.arange(m), "eq_h3x_th"
    )
    role_idx["eq_h3y_qy"] = lookup_pairs(
        eq0 + r_h3y + np.arange(m), sl["qy"].start + np.arange(m), "eq_h3y_qy"
    )
    role_idx["eq_h3y_d"]  = lookup_pairs(
        eq0 + r_h3y + np.arange(m), sl["delta"].start + np.arange(m), "eq_h3y_d"
    )
    role_idx["eq_h3y_th"] = lookup_pairs(
        eq0 + r_h3y + np.arange(m), sl["theta"].start + np.arange(m), "eq_h3y_th"
    )

    # ---- (ig, x) = A_g, broken out by Scholtes block ----
    # IPOPT inequality layout from pympcc: rows [G(m) | H(m) | C(m)].
    rg0 = 0           # G block row offset within ineq
    rh0 = m           # H block
    rc0 = 2 * m       # complementarity block

    if pixel_to_block is None:
        alpha_col_per_pixel = np.full(m, sl["alpha"].start)
    else:
        alpha_col_per_pixel = sl["alpha"].start + np.asarray(pixel_to_block)

    # G: ∂G/∂r = I_m
    role_idx["ig_G_r"] = lookup_pairs(
        ig0 + rg0 + np.arange(m), sl["r"].start + np.arange(m), "ig_G_r"
    )
    # H: ∂H/∂δ = -I_m, ∂H/∂α[b(i)] = exp(α[b(i)])
    role_idx["ig_H_delta"] = lookup_pairs(
        ig0 + rh0 + np.arange(m), sl["delta"].start + np.arange(m), "ig_H_delta"
    )
    role_idx["ig_H_alpha"] = lookup_pairs(
        ig0 + rh0 + np.arange(m), alpha_col_per_pixel, "ig_H_alpha"
    )
    # C (Scholtes): ∂C/∂r = H_i, ∂C/∂δ = -r_i, ∂C/∂α = r_i · exp(α[b(i)])
    role_idx["ig_C_r"]     = lookup_pairs(
        ig0 + rc0 + np.arange(m), sl["r"].start + np.arange(m), "ig_C_r"
    )
    role_idx["ig_C_delta"] = lookup_pairs(
        ig0 + rc0 + np.arange(m), sl["delta"].start + np.arange(m), "ig_C_delta"
    )
    role_idx["ig_C_alpha"] = lookup_pairs(
        ig0 + rc0 + np.arange(m), alpha_col_per_pixel, "ig_C_alpha"
    )

    # Sanity: no double-claimed and no orphaned entries.
    claimed = np.concatenate([v for v in role_idx.values()])
    if len(np.unique(claimed)) != len(claimed):
        raise RuntimeError(
            "internal error: KKT decomposition plan claimed an entry twice"
        )
    all_idx = np.arange(M, dtype=np.int64)
    unmatched = np.setdiff1d(all_idx, claimed, assume_unique=False)

    return {
        "n": n,
        "n_ineq": n_ineq,
        "n_eq": n_eq,
        "dim": dim,
        "M": M,
        "sum_perm": sum_perm,
        "sum_starts": sum_starts,
        "irn": (irn_0 + 1).astype(np.int32),
        "jcn": (jcn_0 + 1).astype(np.int32),
        "ij_to_k": ij_to_k,
        "role_idx": role_idx,
        "unmatched": unmatched.astype(np.int64),
    }


def _apply_decomposition_plan(plan: dict, vals: np.ndarray) -> np.ndarray:
    """Sum duplicates per the precomputed plan, returning the deduped values."""
    vals = np.asarray(vals, dtype=np.float64)
    vals_s = vals[plan["sum_perm"]]
    return np.add.reduceat(vals_s, plan["sum_starts"])


# ---------------------------------------------------------------------------
# Schur reduction: stage 0 — eliminate slacks
# ---------------------------------------------------------------------------
#
# IPOPT's augmented system has variable order [x | s | λ_eq | λ_g] and the
# slack equations
#     Σ_s · Δs  +  S_ig · Δλ_g  =  r_s        (with S_ig = -I)
# Σ_s is strictly positive on the (s,s) diagonal, so:
#     Δs = ( r_s - S_ig · Δλ_g ) / Σ_s.
# Substituting into the (ig) equations folds a diagonal contribution into the
# (λ_g, λ_g) block:  D_ig_new = D_ig - S_ig² / Σ_s.  No fill-in elsewhere.
#
# The reduced system has dim_red = dim - n_ineq, sparsity pattern fixed once
# at the first call.  Inertia: Σ_s contributes n_ineq positive pivots, all
# remaining negative eigenvalues come from MA57 on the reduced matrix.
# ---------------------------------------------------------------------------


def _build_schur_slack_pattern(plan: dict) -> dict:
    """Precompute the reduced (post-slack-elim) COO pattern from the plan."""
    n, n_eq, n_ineq = plan["n"], plan["n_eq"], plan["n_ineq"]
    dim, M = plan["dim"], plan["M"]
    s0 = n
    eq0 = n + n_ineq
    ig0 = n + n_ineq + n_eq

    # Row/col remap from full → reduced layout [x | eq | ig].
    remap = np.empty(dim, dtype=np.int64)
    remap[:s0]      = np.arange(s0)
    remap[s0:eq0]   = -1                                    # s rows/cols dropped
    remap[eq0:ig0]  = n + np.arange(n_eq)
    remap[ig0:]     = n + n_eq + np.arange(n_ineq)

    irn0 = plan["irn"].astype(np.int64) - 1
    jcn0 = plan["jcn"].astype(np.int64) - 1
    irn_red = remap[irn0]
    jcn_red = remap[jcn0]
    keep = (irn_red >= 0) & (jcn_red >= 0)

    cum = np.cumsum(keep) - 1
    cum[~keep] = -1
    ig_diag_red_idx = cum[plan["role_idx"]["ig_diag"]]
    if np.any(ig_diag_red_idx < 0):
        raise RuntimeError("ig_diag entry was unexpectedly dropped from reduced pattern")

    return {
        "dim_red": n + n_eq + n_ineq,
        "irn_red_1": (irn_red[keep] + 1).astype(np.int32),
        "jcn_red_1": (jcn_red[keep] + 1).astype(np.int32),
        "keep": keep,
        "cum_kept": cum,
        "ig_diag_red_idx": ig_diag_red_idx,
        "n": n,
        "n_eq": n_eq,
        "n_ineq": n_ineq,
        "s0": s0,
        "eq0": eq0,
        "ig0": ig0,
    }


def _solve_schur_slack(
    state: dict,
    dim: int,
    ia: np.ndarray,
    ja: np.ndarray,
    vals: np.ndarray,
    nrhs: int,
    rhs: np.ndarray,
) -> tuple[np.ndarray, int]:
    """Eliminate slacks then solve the reduced system with MA57.

    Saves ~n_ineq rows/cols (~35% at N=8) without any fill-in, since
    (s,s) is strictly diagonal.  Inertia accounting: Σ_s contributes
    n_ineq positive pivots; all remaining negative eigenvalues come
    from MA57 on the reduced matrix.
    """
    state["n_schur"] += 1
    ma57 = state["ma57"]
    meta = state["meta"]

    # Build/cache the decomposition plan and reduced pattern (once per pattern).
    plan = state["schur_plan"]
    if plan is None:
        plan = _build_kkt_decomposition_plan(ia, ja, dim, meta)
        sp_meta = _build_schur_slack_pattern(plan)
        state["schur_plan"] = plan
        state["schur_pattern"] = sp_meta
        ma57.analyze(sp_meta["dim_red"], sp_meta["irn_red_1"], sp_meta["jcn_red_1"])
        state["analyzed_pattern"] = ("schur_slack", id(plan))

    sp_meta = state["schur_pattern"]
    role = plan["role_idx"]

    # Decompose values.
    summed = _apply_decomposition_plan(plan, vals)
    D_ss = summed[role["ss_diag"]]
    D_ig = summed[role["ig_diag"]]
    S_ig = summed[role["ig_to_s"]]

    if np.any(D_ss <= 0):
        raise FloatingPointError(
            "Σ_s has non-positive entry — IPOPT slack diagonal must be > 0"
        )

    # Apply slack-elim correction to (ig,ig) diagonal.
    vals_red = summed[sp_meta["keep"]].copy()
    vals_red[sp_meta["ig_diag_red_idx"]] = D_ig - (S_ig * S_ig) / D_ss

    # Reduced RHS.
    rhs_arr = np.asarray(rhs, dtype=np.float64).reshape(dim, nrhs, order="F")
    s0, eq0, ig0 = sp_meta["s0"], sp_meta["eq0"], sp_meta["ig0"]
    n, n_eq, n_ineq = sp_meta["n"], sp_meta["n_eq"], sp_meta["n_ineq"]
    rhs_x  = rhs_arr[:s0]
    rhs_s  = rhs_arr[s0:eq0]
    rhs_eq = rhs_arr[eq0:ig0]
    rhs_ig = rhs_arr[ig0:]
    rhs_ig_new = rhs_ig - (S_ig / D_ss)[:, None] * rhs_s

    rhs_red = np.empty((sp_meta["dim_red"], nrhs), dtype=np.float64, order="F")
    rhs_red[:n]            = rhs_x
    rhs_red[n:n + n_eq]    = rhs_eq
    rhs_red[n + n_eq:]     = rhs_ig_new

    # Factorize + solve the reduced system.
    ma57.factorize(np.ascontiguousarray(vals_red))
    sol_red = ma57.solve(rhs_red).reshape(sp_meta["dim_red"], nrhs, order="F")

    # Reassemble full Δ and back-substitute Δs.
    sol = np.empty((dim, nrhs), dtype=np.float64, order="F")
    sol[:s0]     = sol_red[:n]
    sol[eq0:ig0] = sol_red[n:n + n_eq]
    sol[ig0:]    = sol_red[n + n_eq:]
    dlam_g       = sol[ig0:]
    sol[s0:eq0]  = (rhs_s - S_ig[:, None] * dlam_g) / D_ss[:, None]

    sol_flat = np.ascontiguousarray(sol).reshape(-1, order="F")
    return sol_flat, ma57.neg_eigs


# ---------------------------------------------------------------------------
# Schur reduction: stage 1 — scalar elimination of (r, δ, θ)
# ---------------------------------------------------------------------------
#
# After slack elim, the (x,x) block is strictly positive definite (IPOPT
# applies inertia perturbation δ_w to enforce this).  Each x-variable
# (r_i, δ_i, θ_i) is a SCALAR positive pivot whose elimination introduces
# rank-1 fill in *local* multiplier rows only — no spatial neighbour leak,
# because A_g and the relevant A_h sub-blocks (h2x/h2y/h3x/h3y) couple r/δ/θ
# only to per-pixel multipliers.
#
# Reduced layout: [u | qx | qy | α | h1 | h2x | h2y | h3x | h3y | G | H | C]
# dim_red = 2d + 9m + p (down from full dim = 17d + p when d = m).
#
# Inertia: 3 positive pivots per pixel ⇒ +3m positive eigenvalues.  Slack
# pivots contribute +n_ineq.  Remaining are reported by MA57.
# ---------------------------------------------------------------------------


def _build_schur_xelim_pattern(plan: dict, meta: dict) -> dict:
    """Precompute reduced (s, r, δ, θ)-eliminated lower-tri pattern."""
    d, m, p = meta["d"], meta["m"], meta["p"]
    o_u  = 0
    o_qx = d
    o_qy = d + m
    o_a  = d + 2 * m
    o_h1  = d + 2 * m + p
    o_h2x = o_h1 + d
    o_h2y = o_h2x + m
    o_h3x = o_h2y + m
    o_h3y = o_h3x + m
    o_G   = o_h3y + m
    o_H   = o_G + m
    o_C   = o_H + m
    dim_red = o_C + m

    sl = meta["slices"]
    pixel_to_block = meta.get("pixel_to_block")
    role_idx = plan["role_idx"]
    irn_full = plan["irn"].astype(np.int64) - 1
    jcn_full = plan["jcn"].astype(np.int64) - 1
    eq0 = plan["n"] + plan["n_ineq"]

    block_specs: list[tuple[str, np.ndarray, np.ndarray]] = []

    def diag(name: str, off: int, n: int):
        ar = np.arange(n, dtype=np.int64)
        block_specs.append((name, off + ar, off + ar))

    diag("D_u",   o_u,  d)
    diag("D_qx",  o_qx, m)
    diag("D_qy",  o_qy, m)
    diag("D_a",   o_a,  p)
    diag("D_h1",  o_h1, d)
    diag("D_h2x", o_h2x, m)
    diag("D_h2y", o_h2y, m)
    diag("D_h3x", o_h3x, m)
    diag("D_h3y", o_h3y, m)
    diag("D_G",   o_G,  m)
    diag("D_H",   o_H,  m)
    diag("D_C",   o_C,  m)

    def role_pair(role_name: str, row_origin: int, col_origin: int,
                  red_row_off: int, red_col_off: int):
        idx = role_idx[role_name]
        rows = (irn_full[idx] - row_origin) + red_row_off
        cols = (jcn_full[idx] - col_origin) + red_col_off
        return rows, cols

    rows, cols = role_pair("eq_h1_u",  eq0,         sl["u"].start,    o_h1,  o_u)
    block_specs.append(("J_h1_u", rows, cols))
    rows, cols = role_pair("eq_h1_qx", eq0,         sl["qx"].start,   o_h1,  o_qx)
    block_specs.append(("J_h1_qx", rows, cols))
    rows, cols = role_pair("eq_h1_qy", eq0,         sl["qy"].start,   o_h1,  o_qy)
    block_specs.append(("J_h1_qy", rows, cols))
    rows, cols = role_pair("eq_h2x_u", eq0 + d,     sl["u"].start,    o_h2x, o_u)
    block_specs.append(("J_h2x_u", rows, cols))
    rows, cols = role_pair("eq_h2y_u", eq0 + d + m, sl["u"].start,    o_h2y, o_u)
    block_specs.append(("J_h2y_u", rows, cols))

    ar_m = np.arange(m, dtype=np.int64)
    block_specs.append(("J_h3x_qx", o_h3x + ar_m, o_qx + ar_m))
    block_specs.append(("J_h3y_qy", o_h3y + ar_m, o_qy + ar_m))

    if pixel_to_block is None:
        a_per_pix = np.zeros(m, dtype=np.int64)
    else:
        a_per_pix = np.asarray(pixel_to_block, dtype=np.int64)
    block_specs.append(("J_H_a", o_H + ar_m, o_a + a_per_pix))
    block_specs.append(("J_C_a", o_C + ar_m, o_a + a_per_pix))

    for name, ro, co in [
        ("F_h2y_h2x", o_h2y, o_h2x),
        ("F_h3x_h2x", o_h3x, o_h2x),
        ("F_h3x_h2y", o_h3x, o_h2y),
        ("F_h3y_h2x", o_h3y, o_h2x),
        ("F_h3y_h2y", o_h3y, o_h2y),
        ("F_h3y_h3x", o_h3y, o_h3x),
        ("F_G_h2x",   o_G,   o_h2x),
        ("F_G_h2y",   o_G,   o_h2y),
        ("F_H_h3x",   o_H,   o_h3x),
        ("F_H_h3y",   o_H,   o_h3y),
        ("F_C_h2x",   o_C,   o_h2x),
        ("F_C_h2y",   o_C,   o_h2y),
        ("F_C_h3x",   o_C,   o_h3x),
        ("F_C_h3y",   o_C,   o_h3y),
        ("F_C_G",     o_C,   o_G),
        ("F_C_H",     o_C,   o_H),
    ]:
        block_specs.append((name, ro + ar_m, co + ar_m))

    all_rows = np.concatenate([np.asarray(b[1], dtype=np.int64) for b in block_specs])
    all_cols = np.concatenate([np.asarray(b[2], dtype=np.int64) for b in block_specs])

    if not (all_rows >= all_cols).all():
        raise RuntimeError("Stage 1 pattern violates lower-triangular invariant")

    lengths = [len(b[1]) for b in block_specs]
    pre_starts = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)

    key = all_rows * dim_red + all_cols
    if len(np.unique(key)) != len(key):
        raise RuntimeError("Stage 1 pattern has duplicate (i,j) entries")
    order = np.argsort(key, kind="stable")
    inv_order = np.empty_like(order)
    inv_order[order] = np.arange(len(order))

    block_post_idx: dict[str, np.ndarray] = {}
    for i, (name, _, _) in enumerate(block_specs):
        block_post_idx[name] = inv_order[pre_starts[i]:pre_starts[i + 1]].astype(np.int64)

    return {
        "dim_red": int(dim_red),
        "irn_red_1": (all_rows[order] + 1).astype(np.int32),
        "jcn_red_1": (all_cols[order] + 1).astype(np.int32),
        "block_post_idx": block_post_idx,
        "M_red": int(len(all_rows)),
        "offsets": dict(o_u=o_u, o_qx=o_qx, o_qy=o_qy, o_a=o_a,
                        o_h1=o_h1, o_h2x=o_h2x, o_h2y=o_h2y,
                        o_h3x=o_h3x, o_h3y=o_h3y,
                        o_G=o_G, o_H=o_H, o_C=o_C),
    }


def _solve_schur_xelim(
    state: dict,
    dim: int,
    ia: np.ndarray,
    ja: np.ndarray,
    vals: np.ndarray,
    nrhs: int,
    rhs: np.ndarray,
) -> tuple[np.ndarray, int]:
    """Slack + scalar (r, δ, θ) elimination, then MA57 on the reduced system."""
    state["n_schur"] += 1
    ma57 = state["ma57"]
    meta = state["meta"]

    plan = state.get("schur_plan")
    sp_xe = state.get("schur_xelim_pattern")
    if plan is None:
        plan = _build_kkt_decomposition_plan(ia, ja, dim, meta)
        sp_xe = _build_schur_xelim_pattern(plan, meta)
        state["schur_plan"] = plan
        state["schur_xelim_pattern"] = sp_xe
        ma57.analyze(sp_xe["dim_red"], sp_xe["irn_red_1"], sp_xe["jcn_red_1"])
        state["analyzed_pattern"] = ("schur_xelim", id(plan))

    summed = _apply_decomposition_plan(plan, vals)
    role = plan["role_idx"]
    sl = meta["slices"]
    d, m, p = meta["d"], meta["m"], meta["p"]
    n      = plan["n"]
    n_eq   = plan["n_eq"]
    n_ineq = plan["n_ineq"]
    s0  = n
    eq0 = n + n_ineq
    ig0 = eq0 + n_eq
    o   = sp_xe["offsets"]
    bp  = sp_xe["block_post_idx"]

    # Scalar pivots and slack-corrected ig diagonal.
    D_xx = summed[role["xx_diag"]]
    D_eq = summed[role["eq_diag"]]
    D_ig0 = summed[role["ig_diag"]]
    D_ss = summed[role["ss_diag"]]
    S_ig = summed[role["ig_to_s"]]
    if (D_ss <= 0).any():
        raise FloatingPointError("Σ_s has non-positive entry — slack diagonal must be > 0")
    D_ig = D_ig0 - (S_ig * S_ig) / D_ss

    D_u  = D_xx[sl["u"]]
    D_qx = D_xx[sl["qx"]]
    D_qy = D_xx[sl["qy"]]
    D_r  = D_xx[sl["r"]]
    D_d  = D_xx[sl["delta"]]
    D_t  = D_xx[sl["theta"]]
    D_a  = D_xx[sl["alpha"]]
    if (D_r <= 0).any() or (D_d <= 0).any() or (D_t <= 0).any():
        raise FloatingPointError("Stage 1: (r,δ,θ) pivot non-positive")

    inv_Dr = 1.0 / D_r
    inv_Dd = 1.0 / D_d
    inv_Dt = 1.0 / D_t

    h2x_r = summed[role["eq_h2x_r"]]
    h2x_t = summed[role["eq_h2x_th"]]
    h2y_r = summed[role["eq_h2y_r"]]
    h2y_t = summed[role["eq_h2y_th"]]
    h3x_d = summed[role["eq_h3x_d"]]
    h3x_t = summed[role["eq_h3x_th"]]
    h3y_d = summed[role["eq_h3y_d"]]
    h3y_t = summed[role["eq_h3y_th"]]
    G_r   = summed[role["ig_G_r"]]
    H_d   = summed[role["ig_H_delta"]]
    C_r   = summed[role["ig_C_r"]]
    C_d   = summed[role["ig_C_delta"]]

    D_eq_h1  = D_eq[:d]
    D_eq_h2x = D_eq[d:d + m]
    D_eq_h2y = D_eq[d + m:d + 2 * m]
    D_eq_h3x = D_eq[d + 2 * m:d + 3 * m]
    D_eq_h3y = D_eq[d + 3 * m:d + 4 * m]
    D_ig_G = D_ig[:m]
    D_ig_H = D_ig[m:2 * m]
    D_ig_C = D_ig[2 * m:]

    # Diagonal corrections from r/δ/θ elimination.
    D_h2x_new = D_eq_h2x - (h2x_r * h2x_r) * inv_Dr - (h2x_t * h2x_t) * inv_Dt
    D_h2y_new = D_eq_h2y - (h2y_r * h2y_r) * inv_Dr - (h2y_t * h2y_t) * inv_Dt
    D_h3x_new = D_eq_h3x - (h3x_t * h3x_t) * inv_Dt - (h3x_d * h3x_d) * inv_Dd
    D_h3y_new = D_eq_h3y - (h3y_t * h3y_t) * inv_Dt - (h3y_d * h3y_d) * inv_Dd
    D_G_new   = D_ig_G   - (G_r   * G_r)   * inv_Dr
    D_H_new   = D_ig_H   - (H_d   * H_d)   * inv_Dd
    D_C_new   = D_ig_C   - (C_r   * C_r)   * inv_Dr - (C_d   * C_d)   * inv_Dd

    # Off-diagonal Schur fills (lower triangle).
    F_h2y_h2x = -(h2y_r * h2x_r) * inv_Dr - (h2y_t * h2x_t) * inv_Dt
    F_h3x_h2x = -(h3x_t * h2x_t) * inv_Dt
    F_h3x_h2y = -(h3x_t * h2y_t) * inv_Dt
    F_h3y_h2x = -(h3y_t * h2x_t) * inv_Dt
    F_h3y_h2y = -(h3y_t * h2y_t) * inv_Dt
    F_h3y_h3x = -(h3y_t * h3x_t) * inv_Dt - (h3y_d * h3x_d) * inv_Dd
    F_G_h2x   = -(G_r   * h2x_r) * inv_Dr
    F_G_h2y   = -(G_r   * h2y_r) * inv_Dr
    F_H_h3x   = -(H_d   * h3x_d) * inv_Dd
    F_H_h3y   = -(H_d   * h3y_d) * inv_Dd
    F_C_h2x   = -(C_r   * h2x_r) * inv_Dr
    F_C_h2y   = -(C_r   * h2y_r) * inv_Dr
    F_C_h3x   = -(C_d   * h3x_d) * inv_Dd
    F_C_h3y   = -(C_d   * h3y_d) * inv_Dd
    F_C_G     = -(C_r   * G_r)   * inv_Dr
    F_C_H     = -(C_d   * H_d)   * inv_Dd

    vals_red = np.empty(sp_xe["M_red"], dtype=np.float64)
    vals_red[bp["D_u"]]   = D_u
    vals_red[bp["D_qx"]]  = D_qx
    vals_red[bp["D_qy"]]  = D_qy
    vals_red[bp["D_a"]]   = D_a
    vals_red[bp["D_h1"]]  = D_eq_h1
    vals_red[bp["D_h2x"]] = D_h2x_new
    vals_red[bp["D_h2y"]] = D_h2y_new
    vals_red[bp["D_h3x"]] = D_h3x_new
    vals_red[bp["D_h3y"]] = D_h3y_new
    vals_red[bp["D_G"]]   = D_G_new
    vals_red[bp["D_H"]]   = D_H_new
    vals_red[bp["D_C"]]   = D_C_new

    vals_red[bp["J_h1_u"]]   = summed[role["eq_h1_u"]]
    vals_red[bp["J_h1_qx"]]  = summed[role["eq_h1_qx"]]
    vals_red[bp["J_h1_qy"]]  = summed[role["eq_h1_qy"]]
    vals_red[bp["J_h2x_u"]]  = summed[role["eq_h2x_u"]]
    vals_red[bp["J_h2y_u"]]  = summed[role["eq_h2y_u"]]
    vals_red[bp["J_h3x_qx"]] = summed[role["eq_h3x_qx"]]
    vals_red[bp["J_h3y_qy"]] = summed[role["eq_h3y_qy"]]
    vals_red[bp["J_H_a"]]    = summed[role["ig_H_alpha"]]
    vals_red[bp["J_C_a"]]    = summed[role["ig_C_alpha"]]

    vals_red[bp["F_h2y_h2x"]] = F_h2y_h2x
    vals_red[bp["F_h3x_h2x"]] = F_h3x_h2x
    vals_red[bp["F_h3x_h2y"]] = F_h3x_h2y
    vals_red[bp["F_h3y_h2x"]] = F_h3y_h2x
    vals_red[bp["F_h3y_h2y"]] = F_h3y_h2y
    vals_red[bp["F_h3y_h3x"]] = F_h3y_h3x
    vals_red[bp["F_G_h2x"]]   = F_G_h2x
    vals_red[bp["F_G_h2y"]]   = F_G_h2y
    vals_red[bp["F_H_h3x"]]   = F_H_h3x
    vals_red[bp["F_H_h3y"]]   = F_H_h3y
    vals_red[bp["F_C_h2x"]]   = F_C_h2x
    vals_red[bp["F_C_h2y"]]   = F_C_h2y
    vals_red[bp["F_C_h3x"]]   = F_C_h3x
    vals_red[bp["F_C_h3y"]]   = F_C_h3y
    vals_red[bp["F_C_G"]]     = F_C_G
    vals_red[bp["F_C_H"]]     = F_C_H

    # RHS reduction.
    rhs_arr = np.asarray(rhs, dtype=np.float64).reshape(dim, nrhs, order="F")
    rhs_x  = rhs_arr[:s0]
    rhs_s  = rhs_arr[s0:eq0]
    rhs_eq = rhs_arr[eq0:ig0]
    rhs_ig = rhs_arr[ig0:]

    rhs_ig_after_slack = rhs_ig - (S_ig / D_ss)[:, None] * rhs_s

    rhs_u  = rhs_x[sl["u"]]
    rhs_qx = rhs_x[sl["qx"]]
    rhs_qy = rhs_x[sl["qy"]]
    rhs_r  = rhs_x[sl["r"]]
    rhs_dl = rhs_x[sl["delta"]]
    rhs_t  = rhs_x[sl["theta"]]
    rhs_a  = rhs_x[sl["alpha"]]

    rhs_h1  = rhs_eq[:d]
    rhs_h2x = rhs_eq[d:d + m]
    rhs_h2y = rhs_eq[d + m:d + 2 * m]
    rhs_h3x = rhs_eq[d + 2 * m:d + 3 * m]
    rhs_h3y = rhs_eq[d + 3 * m:d + 4 * m]
    rhs_G_in  = rhs_ig_after_slack[:m]
    rhs_H_in  = rhs_ig_after_slack[m:2 * m]
    rhs_C_in  = rhs_ig_after_slack[2 * m:]

    iDr = inv_Dr[:, None]
    iDd = inv_Dd[:, None]
    iDt = inv_Dt[:, None]
    rhs_h2x_n = rhs_h2x - h2x_r[:, None] * rhs_r * iDr - h2x_t[:, None] * rhs_t * iDt
    rhs_h2y_n = rhs_h2y - h2y_r[:, None] * rhs_r * iDr - h2y_t[:, None] * rhs_t * iDt
    rhs_h3x_n = rhs_h3x - h3x_t[:, None] * rhs_t * iDt - h3x_d[:, None] * rhs_dl * iDd
    rhs_h3y_n = rhs_h3y - h3y_t[:, None] * rhs_t * iDt - h3y_d[:, None] * rhs_dl * iDd
    rhs_G_n   = rhs_G_in - G_r[:, None]   * rhs_r  * iDr
    rhs_H_n   = rhs_H_in - H_d[:, None]   * rhs_dl * iDd
    rhs_C_n   = rhs_C_in - C_r[:, None]   * rhs_r  * iDr - C_d[:, None] * rhs_dl * iDd

    rhs_red = np.empty((sp_xe["dim_red"], nrhs), dtype=np.float64, order="F")
    rhs_red[o["o_u"]:o["o_u"] + d]      = rhs_u
    rhs_red[o["o_qx"]:o["o_qx"] + m]    = rhs_qx
    rhs_red[o["o_qy"]:o["o_qy"] + m]    = rhs_qy
    rhs_red[o["o_a"]:o["o_a"] + p]      = rhs_a
    rhs_red[o["o_h1"]:o["o_h1"] + d]    = rhs_h1
    rhs_red[o["o_h2x"]:o["o_h2x"] + m]  = rhs_h2x_n
    rhs_red[o["o_h2y"]:o["o_h2y"] + m]  = rhs_h2y_n
    rhs_red[o["o_h3x"]:o["o_h3x"] + m]  = rhs_h3x_n
    rhs_red[o["o_h3y"]:o["o_h3y"] + m]  = rhs_h3y_n
    rhs_red[o["o_G"]:o["o_G"] + m]      = rhs_G_n
    rhs_red[o["o_H"]:o["o_H"] + m]      = rhs_H_n
    rhs_red[o["o_C"]:o["o_C"] + m]      = rhs_C_n

    ma57.factorize(np.ascontiguousarray(vals_red))
    sol_red = ma57.solve(rhs_red).reshape(sp_xe["dim_red"], nrhs, order="F")

    Du   = sol_red[o["o_u"]:o["o_u"] + d]
    Dqx  = sol_red[o["o_qx"]:o["o_qx"] + m]
    Dqy  = sol_red[o["o_qy"]:o["o_qy"] + m]
    Da   = sol_red[o["o_a"]:o["o_a"] + p]
    Dh1  = sol_red[o["o_h1"]:o["o_h1"] + d]
    Dh2x = sol_red[o["o_h2x"]:o["o_h2x"] + m]
    Dh2y = sol_red[o["o_h2y"]:o["o_h2y"] + m]
    Dh3x = sol_red[o["o_h3x"]:o["o_h3x"] + m]
    Dh3y = sol_red[o["o_h3y"]:o["o_h3y"] + m]
    DG   = sol_red[o["o_G"]:o["o_G"] + m]
    DH   = sol_red[o["o_H"]:o["o_H"] + m]
    DC   = sol_red[o["o_C"]:o["o_C"] + m]

    # Back-substitute primal: Δr, Δθ, Δδ.
    Dr = (rhs_r  - h2x_r[:, None] * Dh2x - h2y_r[:, None] * Dh2y
                 - G_r[:, None]   * DG   - C_r[:, None]   * DC) * iDr
    Dt = (rhs_t  - h2x_t[:, None] * Dh2x - h2y_t[:, None] * Dh2y
                 - h3x_t[:, None] * Dh3x - h3y_t[:, None] * Dh3y) * iDt
    Dd = (rhs_dl - h3x_d[:, None] * Dh3x - h3y_d[:, None] * Dh3y
                 - H_d[:, None]   * DH   - C_d[:, None]   * DC) * iDd

    # Back-substitute slack: Δs.
    Dlam_g = np.concatenate([DG, DH, DC], axis=0)
    Ds = (rhs_s - S_ig[:, None] * Dlam_g) / D_ss[:, None]

    sol = np.empty((dim, nrhs), dtype=np.float64, order="F")
    sol[sl["u"]]     = Du
    sol[sl["qx"]]    = Dqx
    sol[sl["qy"]]    = Dqy
    sol[sl["r"]]     = Dr
    sol[sl["delta"]] = Dd
    sol[sl["theta"]] = Dt
    sol[sl["alpha"]] = Da
    sol[s0:eq0]              = Ds
    sol[eq0:eq0 + d]         = Dh1
    sol[eq0 + d:eq0 + d + m] = Dh2x
    sol[eq0 + d + m:eq0 + d + 2 * m] = Dh2y
    sol[eq0 + d + 2 * m:eq0 + d + 3 * m] = Dh3x
    sol[eq0 + d + 3 * m:eq0 + d + 4 * m] = Dh3y
    sol[ig0:ig0 + m]                = DG
    sol[ig0 + m:ig0 + 2 * m]        = DH
    sol[ig0 + 2 * m:ig0 + 3 * m]    = DC

    sol_flat = np.ascontiguousarray(sol).reshape(-1, order="F")
    return sol_flat, ma57.neg_eigs


# ---------------------------------------------------------------------------
# Schur reduction: stage 2 — additionally eliminate (qx, qy)
# ---------------------------------------------------------------------------
#
# Extends Stage 1 by removing qx, qy from the primal block via their (x,x)
# diagonal pivots.  Effects:
#   • (h1, h1) gains a 5-stencil fill from Kxᵀ Dq⁻¹ Kx + Kyᵀ Dq⁻¹ Ky — the
#     2D Laplacian-like graph operator MA57 nest-dissection handles well.
#   • (h3x, h1) and (h3y, h1) gain Kx- and Ky-pattern off-diagonals.
#   • (h3x, h3x) and (h3y, h3y) diagonals receive a -Dq⁻¹ correction.
#
# Reduced layout: [u | α | h1 | h2x | h2y | h3x | h3y | G | H | C]
# dim_red = d + p + 8m  (xelim was 2d + 9m + p).
#
# Inertia (positive pivots eliminated): n_ineq slack + 3m (r,δ,θ) + 2m (qx,qy)
# = n_ineq + 5m.  Remaining negative eigenvalues come from MA57.
# ---------------------------------------------------------------------------


def _build_schur_xelim2_pattern(plan: dict, meta: dict) -> dict:
    """Reduced lower-tri pattern after slack + (r, δ, θ, qx, qy) elimination."""
    d, m, p = meta["d"], meta["m"], meta["p"]
    Kx = meta["Kx"].tocsr()
    Ky = meta["Ky"].tocsr()

    o_u  = 0
    o_a  = d
    o_h1 = d + p
    o_h2x = o_h1 + d
    o_h2y = o_h2x + m
    o_h3x = o_h2y + m
    o_h3y = o_h3x + m
    o_G   = o_h3y + m
    o_H   = o_G + m
    o_C   = o_H + m
    dim_red = o_C + m

    sl = meta["slices"]
    pixel_to_block = meta.get("pixel_to_block")
    role_idx = plan["role_idx"]
    irn_full = plan["irn"].astype(np.int64) - 1
    jcn_full = plan["jcn"].astype(np.int64) - 1
    eq0 = plan["n"] + plan["n_ineq"]

    block_specs: list[tuple[str, np.ndarray, np.ndarray]] = []

    def diag(name: str, off: int, n_: int):
        ar = np.arange(n_, dtype=np.int64)
        block_specs.append((name, off + ar, off + ar))

    diag("D_u",   o_u,  d)
    diag("D_a",   o_a,  p)
    diag("D_h1",  o_h1, d)
    diag("D_h2x", o_h2x, m)
    diag("D_h2y", o_h2y, m)
    diag("D_h3x", o_h3x, m)
    diag("D_h3y", o_h3y, m)
    diag("D_G",   o_G,  m)
    diag("D_H",   o_H,  m)
    diag("D_C",   o_C,  m)

    # h1-h1 strict-lower 5-stencil pattern from Kxᵀ Kx ∪ Kyᵀ Ky.
    A_template = (Kx.T @ Kx + Ky.T @ Ky).tocsr()
    A_template.sort_indices()
    A_template.eliminate_zeros()
    A_coo = A_template.tocoo()
    mask_off = A_coo.row > A_coo.col
    h1h1_rows_local = A_coo.row[mask_off].astype(np.int64)
    h1h1_cols_local = A_coo.col[mask_off].astype(np.int64)
    block_specs.append((
        "D_h1_off",
        o_h1 + h1h1_rows_local,
        o_h1 + h1h1_cols_local,
    ))

    def role_pair(role_name: str, row_origin: int, col_origin: int,
                  red_row_off: int, red_col_off: int):
        idx = role_idx[role_name]
        rows = (irn_full[idx] - row_origin) + red_row_off
        cols = (jcn_full[idx] - col_origin) + red_col_off
        return rows, cols

    rows, cols = role_pair("eq_h1_u",  eq0,         sl["u"].start, o_h1,  o_u)
    block_specs.append(("J_h1_u",  rows, cols))
    rows, cols = role_pair("eq_h2x_u", eq0 + d,     sl["u"].start, o_h2x, o_u)
    block_specs.append(("J_h2x_u", rows, cols))
    rows, cols = role_pair("eq_h2y_u", eq0 + d + m, sl["u"].start, o_h2y, o_u)
    block_specs.append(("J_h2y_u", rows, cols))

    ar_m = np.arange(m, dtype=np.int64)
    if pixel_to_block is None:
        a_per_pix = np.zeros(m, dtype=np.int64)
    else:
        a_per_pix = np.asarray(pixel_to_block, dtype=np.int64)
    block_specs.append(("J_H_a", o_H + ar_m, o_a + a_per_pix))
    block_specs.append(("J_C_a", o_C + ar_m, o_a + a_per_pix))

    Kx_coo = meta["Kx"].tocoo()
    Ky_coo = meta["Ky"].tocoo()
    block_specs.append((
        "F_h3x_h1",
        o_h3x + Kx_coo.row.astype(np.int64),
        o_h1 + Kx_coo.col.astype(np.int64),
    ))
    block_specs.append((
        "F_h3y_h1",
        o_h3y + Ky_coo.row.astype(np.int64),
        o_h1 + Ky_coo.col.astype(np.int64),
    ))

    for name, ro, co in [
        ("F_h2y_h2x", o_h2y, o_h2x),
        ("F_h3x_h2x", o_h3x, o_h2x),
        ("F_h3x_h2y", o_h3x, o_h2y),
        ("F_h3y_h2x", o_h3y, o_h2x),
        ("F_h3y_h2y", o_h3y, o_h2y),
        ("F_h3y_h3x", o_h3y, o_h3x),
        ("F_G_h2x",   o_G,   o_h2x),
        ("F_G_h2y",   o_G,   o_h2y),
        ("F_H_h3x",   o_H,   o_h3x),
        ("F_H_h3y",   o_H,   o_h3y),
        ("F_C_h2x",   o_C,   o_h2x),
        ("F_C_h2y",   o_C,   o_h2y),
        ("F_C_h3x",   o_C,   o_h3x),
        ("F_C_h3y",   o_C,   o_h3y),
        ("F_C_G",     o_C,   o_G),
        ("F_C_H",     o_C,   o_H),
    ]:
        block_specs.append((name, ro + ar_m, co + ar_m))

    all_rows = np.concatenate([np.asarray(b[1], dtype=np.int64) for b in block_specs])
    all_cols = np.concatenate([np.asarray(b[2], dtype=np.int64) for b in block_specs])

    if not (all_rows >= all_cols).all():
        raise RuntimeError("Stage 2 pattern violates lower-triangular invariant")

    lengths = [len(b[1]) for b in block_specs]
    pre_starts = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)

    key = all_rows * dim_red + all_cols
    if len(np.unique(key)) != len(key):
        raise RuntimeError("Stage 2 pattern has duplicate (i,j) entries")
    order = np.argsort(key, kind="stable")
    inv_order = np.empty_like(order)
    inv_order[order] = np.arange(len(order))

    block_post_idx: dict[str, np.ndarray] = {}
    for i, (name, _, _) in enumerate(block_specs):
        block_post_idx[name] = inv_order[pre_starts[i]:pre_starts[i + 1]].astype(np.int64)

    # Pre-compute CSR data positions for diagonal and off-diagonal
    # of (Kxᵀ diag(inv_Dqx) Kx + Kyᵀ diag(inv_Dqy) Ky), assuming the CSR
    # layout matches A_template (true while inv_Dqx, inv_Dqy > 0).
    A_indptr = A_template.indptr
    A_indices = A_template.indices
    diag_data_idx = np.empty(d, dtype=np.int64)
    for i in range(d):
        rs, re = A_indptr[i], A_indptr[i + 1]
        j_pos = np.searchsorted(A_indices[rs:re], i)
        diag_data_idx[i] = rs + j_pos
    offdiag_data_idx = np.empty(len(h1h1_rows_local), dtype=np.int64)
    for k, (i, j) in enumerate(zip(h1h1_rows_local, h1h1_cols_local)):
        rs, re = A_indptr[i], A_indptr[i + 1]
        j_pos = np.searchsorted(A_indices[rs:re], j)
        offdiag_data_idx[k] = rs + j_pos

    return {
        "dim_red": int(dim_red),
        "irn_red_1": (all_rows[order] + 1).astype(np.int32),
        "jcn_red_1": (all_cols[order] + 1).astype(np.int32),
        "block_post_idx": block_post_idx,
        "M_red": int(len(all_rows)),
        "offsets": dict(o_u=o_u, o_a=o_a, o_h1=o_h1, o_h2x=o_h2x, o_h2y=o_h2y,
                        o_h3x=o_h3x, o_h3y=o_h3y, o_G=o_G, o_H=o_H, o_C=o_C),
        "h1h1_rows_local": h1h1_rows_local,
        "h1h1_cols_local": h1h1_cols_local,
        "diag_data_idx": diag_data_idx,
        "offdiag_data_idx": offdiag_data_idx,
        "Kx_coo_row": Kx_coo.row.astype(np.int64),
        "Kx_coo_col": Kx_coo.col.astype(np.int64),
        "Kx_coo_data": Kx_coo.data.astype(np.float64),
        "Ky_coo_row": Ky_coo.row.astype(np.int64),
        "Ky_coo_col": Ky_coo.col.astype(np.int64),
        "Ky_coo_data": Ky_coo.data.astype(np.float64),
    }


def _solve_schur_xelim2(
    state: dict,
    dim: int,
    ia: np.ndarray,
    ja: np.ndarray,
    vals: np.ndarray,
    nrhs: int,
    rhs: np.ndarray,
) -> tuple[np.ndarray, int]:
    """Slack + scalar (r, δ, θ, qx, qy) elim, then MA57 on the reduced system."""
    state["n_schur"] += 1
    ma57 = state["ma57"]
    meta = state["meta"]

    plan = state.get("schur_plan")
    sp_xe = state.get("schur_xelim2_pattern")
    if plan is None or sp_xe is None:
        plan = _build_kkt_decomposition_plan(ia, ja, dim, meta)
        sp_xe = _build_schur_xelim2_pattern(plan, meta)
        state["schur_plan"] = plan
        state["schur_xelim2_pattern"] = sp_xe
        ma57.analyze(sp_xe["dim_red"], sp_xe["irn_red_1"], sp_xe["jcn_red_1"])
        state["analyzed_pattern"] = ("schur_xelim2", id(plan))

    summed = _apply_decomposition_plan(plan, vals)
    role = plan["role_idx"]
    sl = meta["slices"]
    d, m, p = meta["d"], meta["m"], meta["p"]
    n      = plan["n"]
    n_eq   = plan["n_eq"]
    n_ineq = plan["n_ineq"]
    s0  = n
    eq0 = n + n_ineq
    ig0 = eq0 + n_eq
    o   = sp_xe["offsets"]
    bp  = sp_xe["block_post_idx"]

    D_xx = summed[role["xx_diag"]]
    D_eq = summed[role["eq_diag"]]
    D_ig0 = summed[role["ig_diag"]]
    D_ss = summed[role["ss_diag"]]
    S_ig = summed[role["ig_to_s"]]
    if (D_ss <= 0).any():
        raise FloatingPointError("Σ_s has non-positive entry")
    D_ig = D_ig0 - (S_ig * S_ig) / D_ss

    D_u  = D_xx[sl["u"]]
    D_qx = D_xx[sl["qx"]]
    D_qy = D_xx[sl["qy"]]
    D_r  = D_xx[sl["r"]]
    D_d  = D_xx[sl["delta"]]
    D_t  = D_xx[sl["theta"]]
    D_a  = D_xx[sl["alpha"]]
    if (D_r <= 0).any() or (D_d <= 0).any() or (D_t <= 0).any():
        raise FloatingPointError("Stage 2: (r, δ, θ) pivot non-positive")
    if (D_qx <= 0).any() or (D_qy <= 0).any():
        raise FloatingPointError("Stage 2: (qx, qy) pivot non-positive")

    inv_Dr  = 1.0 / D_r
    inv_Dd  = 1.0 / D_d
    inv_Dt  = 1.0 / D_t
    inv_Dqx = 1.0 / D_qx
    inv_Dqy = 1.0 / D_qy

    h2x_r = summed[role["eq_h2x_r"]]
    h2x_t = summed[role["eq_h2x_th"]]
    h2y_r = summed[role["eq_h2y_r"]]
    h2y_t = summed[role["eq_h2y_th"]]
    h3x_d = summed[role["eq_h3x_d"]]
    h3x_t = summed[role["eq_h3x_th"]]
    h3y_d = summed[role["eq_h3y_d"]]
    h3y_t = summed[role["eq_h3y_th"]]
    G_r   = summed[role["ig_G_r"]]
    H_d   = summed[role["ig_H_delta"]]
    C_r   = summed[role["ig_C_r"]]
    C_d   = summed[role["ig_C_delta"]]

    D_eq_h1  = D_eq[:d]
    D_eq_h2x = D_eq[d:d + m]
    D_eq_h2y = D_eq[d + m:d + 2 * m]
    D_eq_h3x = D_eq[d + 2 * m:d + 3 * m]
    D_eq_h3y = D_eq[d + 3 * m:d + 4 * m]
    D_ig_G = D_ig[:m]
    D_ig_H = D_ig[m:2 * m]
    D_ig_C = D_ig[2 * m:]

    # Stage 1 corrections: (r, δ, θ) elim.
    D_h2x_new = D_eq_h2x - (h2x_r * h2x_r) * inv_Dr - (h2x_t * h2x_t) * inv_Dt
    D_h2y_new = D_eq_h2y - (h2y_r * h2y_r) * inv_Dr - (h2y_t * h2y_t) * inv_Dt
    D_h3x_s1  = D_eq_h3x - (h3x_t * h3x_t) * inv_Dt - (h3x_d * h3x_d) * inv_Dd
    D_h3y_s1  = D_eq_h3y - (h3y_t * h3y_t) * inv_Dt - (h3y_d * h3y_d) * inv_Dd
    D_G_new   = D_ig_G   - (G_r   * G_r)   * inv_Dr
    D_H_new   = D_ig_H   - (H_d   * H_d)   * inv_Dd
    D_C_new   = D_ig_C   - (C_r   * C_r)   * inv_Dr - (C_d   * C_d)   * inv_Dd

    F_h2y_h2x = -(h2y_r * h2x_r) * inv_Dr - (h2y_t * h2x_t) * inv_Dt
    F_h3x_h2x = -(h3x_t * h2x_t) * inv_Dt
    F_h3x_h2y = -(h3x_t * h2y_t) * inv_Dt
    F_h3y_h2x = -(h3y_t * h2x_t) * inv_Dt
    F_h3y_h2y = -(h3y_t * h2y_t) * inv_Dt
    F_h3y_h3x = -(h3y_t * h3x_t) * inv_Dt - (h3y_d * h3x_d) * inv_Dd
    F_G_h2x   = -(G_r   * h2x_r) * inv_Dr
    F_G_h2y   = -(G_r   * h2y_r) * inv_Dr
    F_H_h3x   = -(H_d   * h3x_d) * inv_Dd
    F_H_h3y   = -(H_d   * h3y_d) * inv_Dd
    F_C_h2x   = -(C_r   * h2x_r) * inv_Dr
    F_C_h2y   = -(C_r   * h2y_r) * inv_Dr
    F_C_h3x   = -(C_d   * h3x_d) * inv_Dd
    F_C_h3y   = -(C_d   * h3y_d) * inv_Dd
    F_C_G     = -(C_r   * G_r)   * inv_Dr
    F_C_H     = -(C_d   * H_d)   * inv_Dd

    # Stage 2 corrections: (qx, qy) elim.
    D_h3x_new = D_h3x_s1 - inv_Dqx
    D_h3y_new = D_h3y_s1 - inv_Dqy

    Kx = meta["Kx"]
    Ky = meta["Ky"]
    A_h1 = (Kx.T @ sp.diags(inv_Dqx) @ Kx + Ky.T @ sp.diags(inv_Dqy) @ Ky).tocsr()
    A_h1.sort_indices()
    A_h1_data = A_h1.data
    D_h1_new = D_eq_h1 - A_h1_data[sp_xe["diag_data_idx"]]
    F_h1_off = -A_h1_data[sp_xe["offdiag_data_idx"]]

    F_h3x_h1 = -sp_xe["Kx_coo_data"] * inv_Dqx[sp_xe["Kx_coo_row"]]
    F_h3y_h1 = -sp_xe["Ky_coo_data"] * inv_Dqy[sp_xe["Ky_coo_row"]]

    vals_red = np.empty(sp_xe["M_red"], dtype=np.float64)
    vals_red[bp["D_u"]]   = D_u
    vals_red[bp["D_a"]]   = D_a
    vals_red[bp["D_h1"]]  = D_h1_new
    vals_red[bp["D_h2x"]] = D_h2x_new
    vals_red[bp["D_h2y"]] = D_h2y_new
    vals_red[bp["D_h3x"]] = D_h3x_new
    vals_red[bp["D_h3y"]] = D_h3y_new
    vals_red[bp["D_G"]]   = D_G_new
    vals_red[bp["D_H"]]   = D_H_new
    vals_red[bp["D_C"]]   = D_C_new
    vals_red[bp["D_h1_off"]] = F_h1_off

    vals_red[bp["J_h1_u"]]  = summed[role["eq_h1_u"]]
    vals_red[bp["J_h2x_u"]] = summed[role["eq_h2x_u"]]
    vals_red[bp["J_h2y_u"]] = summed[role["eq_h2y_u"]]
    vals_red[bp["J_H_a"]]   = summed[role["ig_H_alpha"]]
    vals_red[bp["J_C_a"]]   = summed[role["ig_C_alpha"]]

    vals_red[bp["F_h3x_h1"]] = F_h3x_h1
    vals_red[bp["F_h3y_h1"]] = F_h3y_h1

    vals_red[bp["F_h2y_h2x"]] = F_h2y_h2x
    vals_red[bp["F_h3x_h2x"]] = F_h3x_h2x
    vals_red[bp["F_h3x_h2y"]] = F_h3x_h2y
    vals_red[bp["F_h3y_h2x"]] = F_h3y_h2x
    vals_red[bp["F_h3y_h2y"]] = F_h3y_h2y
    vals_red[bp["F_h3y_h3x"]] = F_h3y_h3x
    vals_red[bp["F_G_h2x"]]   = F_G_h2x
    vals_red[bp["F_G_h2y"]]   = F_G_h2y
    vals_red[bp["F_H_h3x"]]   = F_H_h3x
    vals_red[bp["F_H_h3y"]]   = F_H_h3y
    vals_red[bp["F_C_h2x"]]   = F_C_h2x
    vals_red[bp["F_C_h2y"]]   = F_C_h2y
    vals_red[bp["F_C_h3x"]]   = F_C_h3x
    vals_red[bp["F_C_h3y"]]   = F_C_h3y
    vals_red[bp["F_C_G"]]     = F_C_G
    vals_red[bp["F_C_H"]]     = F_C_H

    # RHS reduction.
    rhs_arr = np.asarray(rhs, dtype=np.float64).reshape(dim, nrhs, order="F")
    rhs_x  = rhs_arr[:s0]
    rhs_s  = rhs_arr[s0:eq0]
    rhs_eq = rhs_arr[eq0:ig0]
    rhs_ig = rhs_arr[ig0:]

    rhs_ig_after_slack = rhs_ig - (S_ig / D_ss)[:, None] * rhs_s

    rhs_u  = rhs_x[sl["u"]]
    rhs_qx = rhs_x[sl["qx"]]
    rhs_qy = rhs_x[sl["qy"]]
    rhs_r  = rhs_x[sl["r"]]
    rhs_dl = rhs_x[sl["delta"]]
    rhs_t  = rhs_x[sl["theta"]]
    rhs_a  = rhs_x[sl["alpha"]]

    rhs_h1  = rhs_eq[:d]
    rhs_h2x = rhs_eq[d:d + m]
    rhs_h2y = rhs_eq[d + m:d + 2 * m]
    rhs_h3x = rhs_eq[d + 2 * m:d + 3 * m]
    rhs_h3y = rhs_eq[d + 3 * m:d + 4 * m]
    rhs_G_in  = rhs_ig_after_slack[:m]
    rhs_H_in  = rhs_ig_after_slack[m:2 * m]
    rhs_C_in  = rhs_ig_after_slack[2 * m:]

    iDr  = inv_Dr[:, None]
    iDd  = inv_Dd[:, None]
    iDt  = inv_Dt[:, None]
    iDqx = inv_Dqx[:, None]
    iDqy = inv_Dqy[:, None]

    rhs_h2x_n = rhs_h2x - h2x_r[:, None] * rhs_r * iDr - h2x_t[:, None] * rhs_t * iDt
    rhs_h2y_n = rhs_h2y - h2y_r[:, None] * rhs_r * iDr - h2y_t[:, None] * rhs_t * iDt
    rhs_h3x_n = (rhs_h3x - h3x_t[:, None] * rhs_t * iDt
                          - h3x_d[:, None] * rhs_dl * iDd
                          - rhs_qx * iDqx)
    rhs_h3y_n = (rhs_h3y - h3y_t[:, None] * rhs_t * iDt
                          - h3y_d[:, None] * rhs_dl * iDd
                          - rhs_qy * iDqy)
    rhs_G_n   = rhs_G_in - G_r[:, None]   * rhs_r  * iDr
    rhs_H_n   = rhs_H_in - H_d[:, None]   * rhs_dl * iDd
    rhs_C_n   = rhs_C_in - C_r[:, None]   * rhs_r  * iDr - C_d[:, None] * rhs_dl * iDd

    # rhs_h1 -= Kxᵀ (rhs_qx / D_qx) + Kyᵀ (rhs_qy / D_qy).
    Kx_T = Kx.T
    Ky_T = Ky.T
    rhs_h1_n = rhs_h1 - Kx_T @ (rhs_qx * iDqx) - Ky_T @ (rhs_qy * iDqy)

    rhs_red = np.empty((sp_xe["dim_red"], nrhs), dtype=np.float64, order="F")
    rhs_red[o["o_u"]:o["o_u"] + d]      = rhs_u
    rhs_red[o["o_a"]:o["o_a"] + p]      = rhs_a
    rhs_red[o["o_h1"]:o["o_h1"] + d]    = rhs_h1_n
    rhs_red[o["o_h2x"]:o["o_h2x"] + m]  = rhs_h2x_n
    rhs_red[o["o_h2y"]:o["o_h2y"] + m]  = rhs_h2y_n
    rhs_red[o["o_h3x"]:o["o_h3x"] + m]  = rhs_h3x_n
    rhs_red[o["o_h3y"]:o["o_h3y"] + m]  = rhs_h3y_n
    rhs_red[o["o_G"]:o["o_G"] + m]      = rhs_G_n
    rhs_red[o["o_H"]:o["o_H"] + m]      = rhs_H_n
    rhs_red[o["o_C"]:o["o_C"] + m]      = rhs_C_n

    ma57.factorize(np.ascontiguousarray(vals_red))
    sol_red = ma57.solve(rhs_red).reshape(sp_xe["dim_red"], nrhs, order="F")

    Du   = sol_red[o["o_u"]:o["o_u"] + d]
    Da   = sol_red[o["o_a"]:o["o_a"] + p]
    Dh1  = sol_red[o["o_h1"]:o["o_h1"] + d]
    Dh2x = sol_red[o["o_h2x"]:o["o_h2x"] + m]
    Dh2y = sol_red[o["o_h2y"]:o["o_h2y"] + m]
    Dh3x = sol_red[o["o_h3x"]:o["o_h3x"] + m]
    Dh3y = sol_red[o["o_h3y"]:o["o_h3y"] + m]
    DG   = sol_red[o["o_G"]:o["o_G"] + m]
    DH   = sol_red[o["o_H"]:o["o_H"] + m]
    DC   = sol_red[o["o_C"]:o["o_C"] + m]

    # Back-substitute Δqx, Δqy: D_qx Δqx + Kx Δh1 + Δh3x = rhs_qx.
    Dqx = (rhs_qx - Kx @ Dh1 - Dh3x) * iDqx
    Dqy = (rhs_qy - Ky @ Dh1 - Dh3y) * iDqy

    # Back-substitute Stage 1 primals: Δr, Δθ, Δδ.
    Dr = (rhs_r  - h2x_r[:, None] * Dh2x - h2y_r[:, None] * Dh2y
                 - G_r[:, None]   * DG   - C_r[:, None]   * DC) * iDr
    Dt = (rhs_t  - h2x_t[:, None] * Dh2x - h2y_t[:, None] * Dh2y
                 - h3x_t[:, None] * Dh3x - h3y_t[:, None] * Dh3y) * iDt
    Dd = (rhs_dl - h3x_d[:, None] * Dh3x - h3y_d[:, None] * Dh3y
                 - H_d[:, None]   * DH   - C_d[:, None]   * DC) * iDd

    Dlam_g = np.concatenate([DG, DH, DC], axis=0)
    Ds = (rhs_s - S_ig[:, None] * Dlam_g) / D_ss[:, None]

    sol = np.empty((dim, nrhs), dtype=np.float64, order="F")
    sol[sl["u"]]     = Du
    sol[sl["qx"]]    = Dqx
    sol[sl["qy"]]    = Dqy
    sol[sl["r"]]     = Dr
    sol[sl["delta"]] = Dd
    sol[sl["theta"]] = Dt
    sol[sl["alpha"]] = Da
    sol[s0:eq0]                    = Ds
    sol[eq0:eq0 + d]               = Dh1
    sol[eq0 + d:eq0 + d + m]       = Dh2x
    sol[eq0 + d + m:eq0 + d + 2*m] = Dh2y
    sol[eq0 + d + 2*m:eq0 + d + 3*m] = Dh3x
    sol[eq0 + d + 3*m:eq0 + d + 4*m] = Dh3y
    sol[ig0:ig0 + m]               = DG
    sol[ig0 + m:ig0 + 2*m]         = DH
    sol[ig0 + 2*m:ig0 + 3*m]       = DC

    sol_flat = np.ascontiguousarray(sol).reshape(-1, order="F")
    return sol_flat, ma57.neg_eigs
