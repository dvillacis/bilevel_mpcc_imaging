"""Tests for build_tv_mcp — TV bilevel problem in MCP (var-pair) form."""
from __future__ import annotations

import numpy as np
import pytest

import pympcc
from bilevel_mpcc_imaging.problem import build_tv_mcp, build_tv_mpcc


def _make_inputs(N: int = 8, seed: int = 0):
    rng = np.random.default_rng(seed)
    u_clean = rng.uniform(0.2, 0.8, size=N * N)
    u_obs = np.clip(u_clean + 0.05 * rng.standard_normal(N * N), 0.0, 1.0)
    return u_obs, u_clean


class TestStructure:
    def test_comp_var_pairs_bulk_populated(self):
        u_obs, u_clean = _make_inputs(N=8)
        p = build_tv_mcp(f=u_obs, u_clean=u_clean, N=8, reg_alpha=1e-3)
        assert p.comp_var_pairs_bulk is not None
        var_idxs, h_fn, h_jac_fn, h_sp = p.comp_var_pairs_bulk
        assert len(var_idxs) == 8 * 8

    def test_sparse_jacobian_patterns(self):
        u_obs, u_clean = _make_inputs(N=8)
        p = build_tv_mcp(f=u_obs, u_clean=u_clean, N=8, reg_alpha=1e-3)
        assert p.comp_G_jacobian_sparsity is not None
        assert p.comp_H_jacobian_sparsity is not None
        gr, gc = p.comp_G_jacobian_sparsity
        hr, hc = p.comp_H_jacobian_sparsity
        m = 8 * 8
        # G: identity rows at the r block (k=m nonzeros).
        assert gr.size == m and gc.size == m
        # H: 2 nonzeros per pair (δ_i and α_b(i)) → 2m total.
        assert hr.size == 2 * m and hc.size == 2 * m
        np.testing.assert_array_equal(gr, np.arange(m))

    def test_jacobian_shapes_values_only(self):
        u_obs, u_clean = _make_inputs(N=8)
        p = build_tv_mcp(f=u_obs, u_clean=u_clean, N=8, reg_alpha=1e-3)
        m = 8 * 8
        vG = p.comp_G_jacobian(p.x0)
        vH = p.comp_H_jacobian(p.x0)
        assert vG.ndim == 1 and vG.size == m
        assert vH.ndim == 1 and vH.size == 2 * m
        # G is identity → constant ones.
        np.testing.assert_allclose(vG, 1.0)
        # H interleaves [-1, exp(α_b(i))] per pair.
        np.testing.assert_allclose(vH[0::2], -1.0)
        np.testing.assert_array_less(0.0, vH[1::2])

    def test_comp_values_match_mpcc(self):
        u_obs, u_clean = _make_inputs(N=8)
        p_mpcc = build_tv_mpcc(f=u_obs, u_clean=u_clean, N=8, reg_alpha=1e-3)
        p_mcp = build_tv_mcp(f=u_obs, u_clean=u_clean, N=8, reg_alpha=1e-3)
        np.testing.assert_allclose(p_mcp.comp_G(p_mcp.x0), p_mpcc.comp_G(p_mpcc.x0))
        np.testing.assert_allclose(p_mcp.comp_H(p_mcp.x0), p_mpcc.comp_H(p_mpcc.x0))

    def test_r_lower_bound_matches_mpcc(self):
        """r block xl matches build_tv_mpcc (unbounded) — no redundant bound with G>=0 constraint."""
        u_obs, u_clean = _make_inputs(N=8)
        p_mcp  = build_tv_mcp(f=u_obs, u_clean=u_clean, N=8, reg_alpha=1e-3)
        p_mpcc = build_tv_mpcc(f=u_obs, u_clean=u_clean, N=8, reg_alpha=1e-3)
        meta = p_mcp._tv_mpcc_meta
        sl = meta["slices"]
        np.testing.assert_array_equal(p_mcp.xl[sl["r"]], p_mpcc.xl[sl["r"]])


class TestSolveEquivalence:
    @pytest.mark.parametrize("strategy", ["scholtes", "smoothing"])
    def test_objective_matches_mpcc(self, strategy):
        u_obs, u_clean = _make_inputs(N=8)
        common = dict(
            f=u_obs, u_clean=u_clean, N=8, reg_alpha=1e-3,
            normalize_objective=True, normalize_alpha_reg=True,
        )
        p_mpcc = build_tv_mpcc(**common)
        p_mcp = build_tv_mcp(**common)
        r_mpcc = pympcc.solve(p_mpcc, strategy=strategy, max_iter=20)
        r_mcp = pympcc.solve(p_mcp, strategy=strategy, max_iter=20)
        assert r_mpcc.success and r_mcp.success
        np.testing.assert_allclose(r_mcp.obj, r_mpcc.obj, rtol=5e-3, atol=1e-5)
        # Both formulations should reach a small comp residual; absolute values
        # may differ slightly because pympcc's per-row vs values-only call paths
        # interact differently with the strategy's continuation schedule.
        assert r_mcp.comp_residual < 5e-2
        assert r_mpcc.comp_residual < 5e-2
