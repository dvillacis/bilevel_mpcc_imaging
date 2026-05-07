"""Tests for the custom IPOPT linear solver scaffolding."""
from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

from bilevel_mpcc_imaging.linear_solver import (
    _apply_decomposition_plan,
    _build_kkt_decomposition_plan,
    _coo_sum_duplicates_1based,
    _parse_icntl_overrides,
    _solve_full_ma57,
    _solve_full_ma97,
    _solve_schur_slack,
    _solve_schur_xelim,
    _solve_schur_xelim2,
    make_normal_eq_solver_fn,
)
from bilevel_mpcc_imaging.ma57 import MA57Solver, _DEFAULT_LIB
from bilevel_mpcc_imaging.ma97 import MA97Solver, _DEFAULT_LIB as _MA97_DEFAULT_LIB
from bilevel_mpcc_imaging.problem import build_tv_mpcc


def _build_problem_n8(N: int = 8, grid_M: int = 1):
    rng = np.random.default_rng(0)
    u_clean = rng.standard_normal(N * N)
    u_obs = u_clean + 0.1 * rng.standard_normal(N * N)
    return build_tv_mpcc(
        f=u_obs,
        u_clean=u_clean,
        N=N,
        grid_M=grid_M,
        reg_alpha=1e-3,
        use_analytical_hessian=False,
    )


def test_decomposition_plan_roundtrip_from_dump():
    """Plan applied to dumped IPOPT KKT recovers a sparse matrix == COO sum."""
    import os
    dump = "/tmp/kkt_n8.npz"
    if not os.path.exists(dump):
        pytest.skip(f"no dump at {dump}; run a denoising case with TVMPCC_KKT_DUMP")

    d = np.load(dump)
    ia, ja, vals = d["ia"], d["ja"], d["vals"]
    dim = int(d["dim"])

    problem = _build_problem_n8(N=int(np.sqrt(int(d["meta_d"]))), grid_M=1)
    meta = problem._tv_mpcc_meta
    assert meta["d"] == int(d["meta_d"])
    assert meta["n_eq"] == int(d["meta_n_eq"])

    plan = _build_kkt_decomposition_plan(ia, ja, dim, meta)

    # Every dedup entry must be claimed exactly once by some role.
    assert len(plan["unmatched"]) == 0, (
        f"unclaimed entries: {plan['unmatched'][:20]}..."
    )

    # Reassemble the deduped lower-tri triplet and compare to a manual dedup.
    summed = _apply_decomposition_plan(plan, vals)
    irn_ref, jcn_ref, vals_ref = _coo_sum_duplicates_1based(ia, ja, vals, dim)

    np.testing.assert_array_equal(plan["irn"], irn_ref)
    np.testing.assert_array_equal(plan["jcn"], jcn_ref)
    np.testing.assert_allclose(summed, vals_ref, rtol=0, atol=0)


def test_decomposition_block_counts_match_problem_sparsity():
    """Counts per role equal the problem-level sparsity counts."""
    import os
    dump = "/tmp/kkt_n8.npz"
    if not os.path.exists(dump):
        pytest.skip(f"no dump at {dump}")

    d_npz = np.load(dump)
    ia, ja = d_npz["ia"], d_npz["ja"]
    dim = int(d_npz["dim"])

    problem = _build_problem_n8(N=int(np.sqrt(int(d_npz["meta_d"]))), grid_M=1)
    meta = problem._tv_mpcc_meta
    plan = _build_kkt_decomposition_plan(ia, ja, dim, meta)
    rd = plan["role_idx"]

    n = meta["d"] + 5 * meta["m"] + meta["p"]
    n_eq = meta["n_eq"]
    n_ineq = (dim - n - n_eq) // 2
    m, mm = meta["d"], meta["m"]

    assert rd["xx_diag"].shape == (n,)
    assert rd["ss_diag"].shape == (n_ineq,)
    assert rd["eq_diag"].shape == (n_eq,)
    assert rd["ig_diag"].shape == (n_ineq,)
    assert rd["ig_to_s"].shape == (n_ineq,)

    Kx_nnz = problem._tv_mpcc_meta["Kx"].nnz
    Ky_nnz = problem._tv_mpcc_meta["Ky"].nnz
    assert rd["eq_h1_u"].shape  == (m,)        # I_d for denoising (A=None)
    assert rd["eq_h1_qx"].shape == (Kx_nnz,)
    assert rd["eq_h1_qy"].shape == (Ky_nnz,)
    assert rd["eq_h2x_u"].shape == (Kx_nnz,)
    assert rd["eq_h2y_u"].shape == (Ky_nnz,)
    for k in ("eq_h2x_r", "eq_h2x_th", "eq_h2y_r", "eq_h2y_th",
              "eq_h3x_qx", "eq_h3x_d", "eq_h3x_th",
              "eq_h3y_qy", "eq_h3y_d", "eq_h3y_th",
              "ig_G_r", "ig_H_delta", "ig_H_alpha",
              "ig_C_r", "ig_C_delta", "ig_C_alpha"):
        assert rd[k].shape == (mm,), f"{k} expected ({mm},), got {rd[k].shape}"


def test_decomposition_recovers_symmetric_matrix():
    """Materializing all roles into a symmetric matrix matches direct COO assembly."""
    import os
    dump = "/tmp/kkt_n8.npz"
    if not os.path.exists(dump):
        pytest.skip(f"no dump at {dump}")

    d_npz = np.load(dump)
    ia, ja, vals = d_npz["ia"], d_npz["ja"], d_npz["vals"]
    dim = int(d_npz["dim"])

    problem = _build_problem_n8(N=int(np.sqrt(int(d_npz["meta_d"]))), grid_M=1)
    plan = _build_kkt_decomposition_plan(ia, ja, dim, problem._tv_mpcc_meta)
    summed = _apply_decomposition_plan(plan, vals)

    # Reassemble into a symmetric CSR (mirror lower triangle to upper).
    L = sp.coo_matrix(
        (summed, (plan["irn"] - 1, plan["jcn"] - 1)),
        shape=(dim, dim),
    ).tocsr()
    A_sym = L + L.T - sp.diags(L.diagonal())

    # Reference: collapse the raw triplet into a symmetric CSR directly.
    L_ref = sp.coo_matrix((vals, (ia, ja)), shape=(dim, dim)).tocsr()
    A_ref = L_ref + L_ref.T - sp.diags(L_ref.diagonal())

    diff = (A_sym - A_ref)
    assert abs(diff).max() < 1e-12


def _make_state_for_solve():
    return {
        "backend": "ma57",
        "ma57": MA57Solver(_DEFAULT_LIB),
        "ma97": None,
        "analyzed_pattern": None,
        "schur_plan": None,
        "schur_pattern": None,
        "n_calls": 0,
        "n_fallback": 0,
        "n_schur": 0,
        "r_floor": 1e-8,
        "meta": None,
    }


def _make_state_for_ma97_solve():
    return {
        "backend": "ma97",
        "ma57": None,
        "ma97": MA97Solver(_MA97_DEFAULT_LIB),
        "analyzed_pattern": None,
        "schur_plan": None,
        "schur_pattern": None,
        "n_calls": 0,
        "n_fallback": 0,
        "n_schur": 0,
        "r_floor": 1e-8,
        "meta": None,
    }


def test_schur_slack_matches_full_ma57_on_dump():
    """Slack-elim Schur solve agrees with cold MA57 on the full dumped KKT."""
    import os
    dump = "/tmp/kkt_n8.npz"
    if not os.path.exists(dump):
        pytest.skip(f"no dump at {dump}")

    d_npz = np.load(dump)
    ia, ja, vals = d_npz["ia"], d_npz["ja"], d_npz["vals"]
    dim = int(d_npz["dim"])
    nrhs = int(d_npz["nrhs"])
    rhs = d_npz["rhs"]

    problem = _build_problem_n8(N=int(np.sqrt(int(d_npz["meta_d"]))), grid_M=1)

    # Full path
    state_full = _make_state_for_solve()
    sol_full, neg_full = _solve_full_ma57(state_full, dim, ia, ja, vals, nrhs, rhs)

    # Schur path
    state_schur = _make_state_for_solve()
    state_schur["meta"] = problem._tv_mpcc_meta
    sol_schur, neg_schur = _solve_schur_slack(
        state_schur, dim, ia, ja, vals, nrhs, rhs
    )

    np.testing.assert_allclose(sol_schur, sol_full, rtol=1e-9, atol=1e-9)
    # Slack pivots are positive ⇒ neg-eig count must equal full-system value.
    assert neg_schur == neg_full


def test_schur_slack_residual_is_small():
    """Schur solve's residual ‖A x - b‖ on the original COO is small."""
    import os, scipy.sparse as sp
    dump = "/tmp/kkt_n8.npz"
    if not os.path.exists(dump):
        pytest.skip(f"no dump at {dump}")

    d_npz = np.load(dump)
    ia, ja, vals = d_npz["ia"], d_npz["ja"], d_npz["vals"]
    dim = int(d_npz["dim"])
    nrhs = int(d_npz["nrhs"])
    rhs = d_npz["rhs"]

    L = sp.coo_matrix((vals, (ia, ja)), shape=(dim, dim)).tocsr()
    A = L + L.T - sp.diags(L.diagonal())

    problem = _build_problem_n8(N=int(np.sqrt(int(d_npz["meta_d"]))), grid_M=1)
    state = _make_state_for_solve()
    state["meta"] = problem._tv_mpcc_meta
    sol, _ = _solve_schur_slack(state, dim, ia, ja, vals, nrhs, rhs)

    res = A @ sol - rhs
    assert np.linalg.norm(res) / max(np.linalg.norm(rhs), 1.0) < 1e-9


def test_schur_xelim_matches_full_ma57_on_dump():
    """Stage 1 (slack + scalar r/δ/θ elim) agrees with cold MA57 on the full KKT."""
    import os
    dump = "/tmp/kkt_n8.npz"
    if not os.path.exists(dump):
        pytest.skip(f"no dump at {dump}")

    d_npz = np.load(dump)
    ia, ja, vals = d_npz["ia"], d_npz["ja"], d_npz["vals"]
    dim = int(d_npz["dim"])
    nrhs = int(d_npz["nrhs"])
    rhs = d_npz["rhs"]

    problem = _build_problem_n8(N=int(np.sqrt(int(d_npz["meta_d"]))), grid_M=1)

    state_full = _make_state_for_solve()
    sol_full, neg_full = _solve_full_ma57(state_full, dim, ia, ja, vals, nrhs, rhs)

    state_xe = _make_state_for_solve()
    state_xe["meta"] = problem._tv_mpcc_meta
    sol_xe, neg_xe = _solve_schur_xelim(state_xe, dim, ia, ja, vals, nrhs, rhs)

    np.testing.assert_allclose(sol_xe, sol_full, rtol=1e-8, atol=1e-8)
    # Slack pivots (n_ineq) plus scalar (r,δ,θ) pivots (3m) are positive — the
    # remaining negative eigenvalues come from MA57 on the reduced system, so
    # the totals must match.
    assert neg_xe == neg_full


def test_schur_xelim_residual_is_small():
    """Stage 1 solve's residual ‖A x - b‖ on the original COO is small."""
    import os, scipy.sparse as sp
    dump = "/tmp/kkt_n8.npz"
    if not os.path.exists(dump):
        pytest.skip(f"no dump at {dump}")

    d_npz = np.load(dump)
    ia, ja, vals = d_npz["ia"], d_npz["ja"], d_npz["vals"]
    dim = int(d_npz["dim"])
    nrhs = int(d_npz["nrhs"])
    rhs = d_npz["rhs"]

    L = sp.coo_matrix((vals, (ia, ja)), shape=(dim, dim)).tocsr()
    A = L + L.T - sp.diags(L.diagonal())

    problem = _build_problem_n8(N=int(np.sqrt(int(d_npz["meta_d"]))), grid_M=1)
    state = _make_state_for_solve()
    state["meta"] = problem._tv_mpcc_meta
    sol, _ = _solve_schur_xelim(state, dim, ia, ja, vals, nrhs, rhs)

    res = A @ sol - rhs
    assert np.linalg.norm(res) / max(np.linalg.norm(rhs), 1.0) < 1e-8


def test_schur_xelim2_matches_full_ma57_on_dump():
    """Stage 2 (slack + r/δ/θ/qx/qy elim) agrees with cold MA57 on full KKT."""
    import os
    dump = "/tmp/kkt_n8.npz"
    if not os.path.exists(dump):
        pytest.skip(f"no dump at {dump}")

    d_npz = np.load(dump)
    ia, ja, vals = d_npz["ia"], d_npz["ja"], d_npz["vals"]
    dim = int(d_npz["dim"])
    nrhs = int(d_npz["nrhs"])
    rhs = d_npz["rhs"]

    problem = _build_problem_n8(N=int(np.sqrt(int(d_npz["meta_d"]))), grid_M=1)

    state_full = _make_state_for_solve()
    sol_full, neg_full = _solve_full_ma57(state_full, dim, ia, ja, vals, nrhs, rhs)

    state_xe2 = _make_state_for_solve()
    state_xe2["meta"] = problem._tv_mpcc_meta
    sol_xe2, neg_xe2 = _solve_schur_xelim2(state_xe2, dim, ia, ja, vals, nrhs, rhs)

    np.testing.assert_allclose(sol_xe2, sol_full, rtol=1e-7, atol=1e-7)
    assert neg_xe2 == neg_full


def test_schur_xelim2_residual_is_small():
    """Stage 2 solve's residual ‖A x - b‖ on the original COO is small."""
    import os, scipy.sparse as sp
    dump = "/tmp/kkt_n8.npz"
    if not os.path.exists(dump):
        pytest.skip(f"no dump at {dump}")

    d_npz = np.load(dump)
    ia, ja, vals = d_npz["ia"], d_npz["ja"], d_npz["vals"]
    dim = int(d_npz["dim"])
    nrhs = int(d_npz["nrhs"])
    rhs = d_npz["rhs"]

    L = sp.coo_matrix((vals, (ia, ja)), shape=(dim, dim)).tocsr()
    A = L + L.T - sp.diags(L.diagonal())

    problem = _build_problem_n8(N=int(np.sqrt(int(d_npz["meta_d"]))), grid_M=1)
    state = _make_state_for_solve()
    state["meta"] = problem._tv_mpcc_meta
    sol, _ = _solve_schur_xelim2(state, dim, ia, ja, vals, nrhs, rhs)

    res = A @ sol - rhs
    assert np.linalg.norm(res) / max(np.linalg.norm(rhs), 1.0) < 1e-7


def test_full_ma57_skips_factorize_on_identical_vals():
    """Two consecutive _solve_full_ma57 calls with identical vals must call
    ma57bd_ exactly once and reuse the cached factor for the second solve."""
    import os
    dump = "/tmp/kkt_n8.npz"
    if not os.path.exists(dump):
        pytest.skip(f"no dump at {dump}")

    d_npz = np.load(dump)
    ia, ja, vals = d_npz["ia"], d_npz["ja"], d_npz["vals"]
    dim = int(d_npz["dim"])
    nrhs = int(d_npz["nrhs"])
    rhs = d_npz["rhs"]

    state = _make_state_for_solve()
    sol1, neg1 = _solve_full_ma57(state, dim, ia, ja, vals, nrhs, rhs)
    sol2, neg2 = _solve_full_ma57(state, dim, ia, ja, vals, nrhs, rhs)

    assert state["n_factorize"] == 1, (
        f"expected one factorize call, got {state['n_factorize']}"
    )
    assert state["n_factor_hits"] == 1
    assert state["n_solve"] == 2
    assert neg1 == neg2
    np.testing.assert_array_equal(sol1, sol2)


def test_full_ma57_refactorizes_when_vals_change():
    """Modifying a single entry of vals must invalidate the reuse cache."""
    import os
    dump = "/tmp/kkt_n8.npz"
    if not os.path.exists(dump):
        pytest.skip(f"no dump at {dump}")

    d_npz = np.load(dump)
    ia, ja, vals = d_npz["ia"], d_npz["ja"], d_npz["vals"]
    dim = int(d_npz["dim"])
    nrhs = int(d_npz["nrhs"])
    rhs = d_npz["rhs"]

    state = _make_state_for_solve()
    _solve_full_ma57(state, dim, ia, ja, vals, nrhs, rhs)
    vals2 = vals.copy()
    vals2[0] += 1e-3
    _solve_full_ma57(state, dim, ia, ja, vals2, nrhs, rhs)

    assert state["n_factorize"] == 2
    assert state["n_factor_hits"] == 0


def test_parse_icntl_overrides():
    assert _parse_icntl_overrides("") == {}
    assert _parse_icntl_overrides("ord:4,scale:1") == {6: 4, 15: 1}
    assert _parse_icntl_overrides("6:4,15:1,pivot:2") == {6: 4, 15: 1, 7: 2}
    with pytest.raises(ValueError):
        _parse_icntl_overrides("nonsense:1")


def test_ma57_icntl_overrides_solve_consistently():
    """ICNTL overrides should not change the solve answer (just the path to it)."""
    import os
    dump = "/tmp/kkt_n8.npz"
    if not os.path.exists(dump):
        pytest.skip(f"no dump at {dump}")
    d_npz = np.load(dump)
    ia, ja, vals = d_npz["ia"], d_npz["ja"], d_npz["vals"]
    dim = int(d_npz["dim"])
    nrhs = int(d_npz["nrhs"])
    rhs = d_npz["rhs"]

    state_def = _make_state_for_solve()
    sol_def, _ = _solve_full_ma57(state_def, dim, ia, ja, vals, nrhs, rhs)

    state_ord = _make_state_for_solve()
    state_ord["ma57"] = MA57Solver(_DEFAULT_LIB, icntl_overrides={15: 1})
    sol_ord, _ = _solve_full_ma57(state_ord, dim, ia, ja, vals, nrhs, rhs)

    np.testing.assert_allclose(sol_def, sol_ord, rtol=1e-10, atol=1e-10)


def test_ma97_matches_ma57_on_dump():
    """MA97 and MA57 should produce the same solution and same neg_eigs."""
    import os
    dump = "/tmp/kkt_n8.npz"
    if not os.path.exists(dump):
        pytest.skip(f"no dump at {dump}")
    d_npz = np.load(dump)
    ia, ja, vals = d_npz["ia"], d_npz["ja"], d_npz["vals"]
    dim = int(d_npz["dim"])
    nrhs = int(d_npz["nrhs"])
    rhs = d_npz["rhs"]

    s57 = _make_state_for_solve()
    sol57, neg57 = _solve_full_ma57(s57, dim, ia, ja, vals, nrhs, rhs)

    s97 = _make_state_for_ma97_solve()
    sol97, neg97 = _solve_full_ma97(s97, dim, ia, ja, vals, nrhs, rhs)

    assert neg57 == neg97, f"neg_eigs differ: ma57={neg57} ma97={neg97}"
    rel = np.linalg.norm(sol97 - sol57) / max(np.linalg.norm(sol57), 1.0)
    assert rel < 1e-8, f"|sol97 - sol57| / |sol57| = {rel:.2e}"


def test_ma97_skips_factorize_on_identical_vals():
    """Factor-reuse cache must apply to the MA97 backend too."""
    import os
    dump = "/tmp/kkt_n8.npz"
    if not os.path.exists(dump):
        pytest.skip(f"no dump at {dump}")
    d_npz = np.load(dump)
    ia, ja, vals = d_npz["ia"], d_npz["ja"], d_npz["vals"]
    dim = int(d_npz["dim"])
    nrhs = int(d_npz["nrhs"])
    rhs = d_npz["rhs"]

    state = _make_state_for_ma97_solve()
    sol1, neg1 = _solve_full_ma97(state, dim, ia, ja, vals, nrhs, rhs)
    sol2, neg2 = _solve_full_ma97(state, dim, ia, ja, vals, nrhs, rhs)

    assert state["n_factorize"] == 1
    assert state["n_factor_hits"] == 1
    assert state["n_solve"] == 2
    assert neg1 == neg2
    np.testing.assert_array_equal(sol1, sol2)
