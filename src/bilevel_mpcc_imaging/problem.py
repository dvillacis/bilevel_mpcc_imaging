"""TV-MPCC bilevel problem builder.

Builds a pympcc.MPCCProblem for the bilevel TV hyperparameter learning problem.

**Denoising** (default, ``A=None``):

    min_{u,q,r,δ,θ,α}  ½‖u − u_clean‖² + (reg_α/2)‖α‖²
    s.t.  (u − f) + Kx.T @ qx + Ky.T @ qy = 0          [stationarity, d eqs]
          ...

**Deblurring** (``A`` = blur matrix):

    min_{u,q,r,δ,θ,α}  ½‖u − u_clean‖² + (reg_α/2)‖α‖²
    s.t.  A.T@(A@u − f) + Kx.T @ qx + Ky.T @ qy = 0    [stationarity, d eqs]
          ...

The complementarity structure, variable layout, and all other constraints are
identical between the two variants.  Only the h1 stationarity block and its
Jacobian (∂h1/∂u = I_d for denoising, A.T@A for deblurring) differ.

Variable flat vector  x = [u(d) | qx(m) | qy(m) | r(m) | δ(m) | θ(m) | α(p)]
For N×N image: d = m = N², p = grid_M² (one α per block), n = d + 5m + p.

Q(α)_i = exp(α[b(i)]) where b(i) is the grid block index for pixel i.
With grid_M=1 (default): p=1, global uniform weight, Q(α) = exp(α[0])·ones(m).

All Jacobians are sparse (COO format). Sparsity patterns are fixed at construction
time; only the nonzero values change with x.
"""

from __future__ import annotations

import math as _math

import numpy as np
import pympcc

from .operators import make_diff_x, make_diff_y

try:
    from numba import njit as _njit
    _HAS_NUMBA = True
except ImportError:
    _HAS_NUMBA = False


# ---------------------------------------------------------------------------
# Sparsity pattern helpers
# ---------------------------------------------------------------------------

def _make_pixel_to_block(N: int, M: int) -> np.ndarray:
    """Return an int array of shape (N*N,) mapping pixel index → block index.

    The image is divided into an M×M grid of blocks.  For pixel at (row, col):
        block_row = row * M // N
        block_col = col * M // N
        block_idx = block_row * M + block_col  ∈ [0, M²)

    Uses floor division, so N need not be divisible by M.
    """
    if M > N:
        raise ValueError(f"grid_M={M} cannot exceed image size N={N}")
    idx = np.arange(N * N)
    row, col = divmod(idx, N)
    return (row * M // N) * M + (col * M // N)


def upsample_alpha(alpha_c: np.ndarray, M_c: int, M_f: int, N: int) -> np.ndarray:
    """Upsample an α field from an M_c×M_c grid to an M_f×M_f grid (same N).

    α is in log space; this routine just copies values, so the output is also
    in log space.  For aligned grids (e.g. M_c=16, M_f=32 with N=64), each
    fine block sits inside exactly one coarse block and inherits its α.
    For non-aligned grids the fine block takes the mean of its pixels' coarse
    α values.

    Used for coarse-to-fine α refinement: the coarse solve is upsampled to
    seed both ``alpha0`` (the warm-start point) and ``alpha_prior`` (the L2
    centre) of the next finer MPCC, replacing the PDHG warm-start.
    """
    if M_c == M_f:
        return np.asarray(alpha_c, dtype=float).copy()
    p_to_b_c = _make_pixel_to_block(N, M_c)
    p_to_b_f = _make_pixel_to_block(N, M_f)
    alpha_pix = np.asarray(alpha_c, dtype=float)[p_to_b_c]
    p_f       = M_f * M_f
    sums      = np.zeros(p_f)
    counts    = np.zeros(p_f)
    np.add.at(sums,   p_to_b_f, alpha_pix)
    np.add.at(counts, p_to_b_f, 1.0)
    return sums / np.maximum(counts, 1.0)


def _diag_coo(size: int, row_offset: int, col_offset: int):
    """COO pattern for an m×m identity (diagonal ones) block."""
    idx = np.arange(size)
    return (idx + row_offset, idx + col_offset)


_PAIR_RESCALE_TAU = 1e-2
_PAIR_RESCALE_CLIP = (1e-3, 1e3)


def _compute_pair_rescale(
    mode,
    comp_G_fn,
    comp_H_fn,
    comp_G_jac_fn,
    comp_H_jac_fn,
    G_sparsity,
    H_sparsity,
    x0: np.ndarray,
    n_comp: int,
    n: int,
):
    """Compute per-pair diagonal scaling vectors ``(s_G, s_H)`` for the MPCC.

    See pympcc rescaling notes — the goal is to make the relaxed product
    ``(s_G_i G_i)(s_H_i H_i) ≤ ε`` uniformly conditioned across pairs.

    ``mode`` accepts ``False`` / ``"none"`` (no scaling), ``"magnitude"``
    (default heuristic, Fletcher–Leyffer style), ``"geomean"`` (KNITRO style),
    or ``"jacobian"`` (gradient-based, IPOPT analog).

    Returns ``(None, None)`` when no scaling should be applied.
    """
    if mode is False or mode is None or mode == "none":
        return None, None
    if mode is True:
        mode = "magnitude"
    if mode not in ("magnitude", "geomean", "jacobian"):
        raise ValueError(
            f"pair_rescale must be False/'none'/'magnitude'/'geomean'/'jacobian', "
            f"got {mode!r}"
        )

    G0 = np.abs(np.asarray(comp_G_fn(x0), dtype=float))
    H0 = np.abs(np.asarray(comp_H_fn(x0), dtype=float))
    tau = _PAIR_RESCALE_TAU
    s_lo, s_hi = _PAIR_RESCALE_CLIP

    if mode == "magnitude":
        s_G = 1.0 / (G0 + tau)
        s_H = 1.0 / (H0 + tau)
    elif mode == "geomean":
        prod = np.sqrt(G0 * H0 + tau)
        s_G = 1.0 / prod
        s_H = 1.0 / prod
    else:  # "jacobian"
        # Per-row infinity norm of the comp Jacobian, scattered into rows.
        vG = np.asarray(comp_G_jac_fn(x0), dtype=float)
        vH = np.asarray(comp_H_jac_fn(x0), dtype=float)
        rG = np.zeros(n_comp)
        rH = np.zeros(n_comp)
        if vG.ndim == 2:
            rG = np.max(np.abs(vG), axis=1)
        else:
            np.maximum.at(rG, np.asarray(G_sparsity[0]), np.abs(vG))
        if vH.ndim == 2:
            rH = np.max(np.abs(vH), axis=1)
        else:
            np.maximum.at(rH, np.asarray(H_sparsity[0]), np.abs(vH))
        s_G = 1.0 / (rG + tau)
        s_H = 1.0 / (rH + tau)

    s_G = np.clip(s_G, s_lo, s_hi)
    s_H = np.clip(s_H, s_lo, s_hi)
    return s_G, s_H


def _make_sparsity(Kx, Ky, d: int, m: int, p: int, A=None, pixel_to_block=None):
    """Pre-compute all fixed COO sparsity patterns for the TV-MPCC.

    Returns a dict mapping block names to (rows, cols) index arrays (0-based).
    Also returns the total number of nonzeros in each Jacobian.
    """
    # Slices for variable blocks in x (length n = d + 5m + p)
    sl = _make_slices(d, m, p)

    patterns = {}

    # ------------------------------------------------------------------
    # Equality Jacobian  (n_eq × n),  n_eq = d + 4m
    # Row offsets for each constraint group:
    r_h1  = 0          # rows [0,      d)
    r_h2x = d          # rows [d,      d+m)
    r_h2y = d + m      # rows [d+m,    d+2m)
    r_h3x = d + 2 * m  # rows [d+2m,   d+3m)
    r_h3y = d + 3 * m  # rows [d+3m,   d+4m)
    # ------------------------------------------------------------------

    # h1: ∂/∂u = I_d (denoising) or A.T @ A (deblurring)
    if A is None:
        rows_h1_u, cols_h1_u = _diag_coo(d, r_h1, sl["u"].start)
        vals_h1_u_base = np.ones(d)
    else:
        AtA = (A.T @ A).tocoo()
        rows_h1_u = AtA.row + r_h1
        cols_h1_u = AtA.col + sl["u"].start
        vals_h1_u_base = AtA.data.copy()

    # h1: ∂/∂qx = Kx.T  (d×m)
    Kxt = Kx.T.tocoo()
    rows_h1_qx = Kxt.row + r_h1
    cols_h1_qx = Kxt.col + sl["qx"].start
    vals_h1_qx_base = Kxt.data.copy()  # constant values

    # h1: ∂/∂qy = Ky.T  (d×m)
    Kyt = Ky.T.tocoo()
    rows_h1_qy = Kyt.row + r_h1
    cols_h1_qy = Kyt.col + sl["qy"].start
    vals_h1_qy_base = Kyt.data.copy()  # constant values

    # h2x: ∂/∂u = Kx  (m×d)
    Kx_coo = Kx.tocoo()
    rows_h2x_u = Kx_coo.row + r_h2x
    cols_h2x_u = Kx_coo.col + sl["u"].start
    vals_h2x_u_base = Kx_coo.data.copy()

    # h2x: ∂/∂r = -diag(cos θ)  (diagonal m×m)
    rows_h2x_r, cols_h2x_r = _diag_coo(m, r_h2x, sl["r"].start)

    # h2x: ∂/∂θ = diag(r sin θ)  (diagonal m×m)
    rows_h2x_th, cols_h2x_th = _diag_coo(m, r_h2x, sl["theta"].start)

    # h2y: ∂/∂u = Ky  (m×d)
    Ky_coo = Ky.tocoo()
    rows_h2y_u = Ky_coo.row + r_h2y
    cols_h2y_u = Ky_coo.col + sl["u"].start
    vals_h2y_u_base = Ky_coo.data.copy()

    # h2y: ∂/∂r = -diag(sin θ)
    rows_h2y_r, cols_h2y_r = _diag_coo(m, r_h2y, sl["r"].start)

    # h2y: ∂/∂θ = -diag(r cos θ)
    rows_h2y_th, cols_h2y_th = _diag_coo(m, r_h2y, sl["theta"].start)

    # h3x: ∂/∂qx = I_m
    rows_h3x_qx, cols_h3x_qx = _diag_coo(m, r_h3x, sl["qx"].start)

    # h3x: ∂/∂δ = -diag(cos θ)
    rows_h3x_d, cols_h3x_d = _diag_coo(m, r_h3x, sl["delta"].start)

    # h3x: ∂/∂θ = diag(δ sin θ)
    rows_h3x_th, cols_h3x_th = _diag_coo(m, r_h3x, sl["theta"].start)

    # h3y: ∂/∂qy = I_m
    rows_h3y_qy, cols_h3y_qy = _diag_coo(m, r_h3y, sl["qy"].start)

    # h3y: ∂/∂δ = -diag(sin θ)
    rows_h3y_d, cols_h3y_d = _diag_coo(m, r_h3y, sl["delta"].start)

    # h3y: ∂/∂θ = -diag(δ cos θ)
    rows_h3y_th, cols_h3y_th = _diag_coo(m, r_h3y, sl["theta"].start)

    # Assemble full equality sparsity
    eq_rows = np.concatenate([
        rows_h1_u,  rows_h1_qx,  rows_h1_qy,
        rows_h2x_u, rows_h2x_r,  rows_h2x_th,
        rows_h2y_u, rows_h2y_r,  rows_h2y_th,
        rows_h3x_qx, rows_h3x_d, rows_h3x_th,
        rows_h3y_qy, rows_h3y_d, rows_h3y_th,
    ])
    eq_cols = np.concatenate([
        cols_h1_u,  cols_h1_qx,  cols_h1_qy,
        cols_h2x_u, cols_h2x_r,  cols_h2x_th,
        cols_h2y_u, cols_h2y_r,  cols_h2y_th,
        cols_h3x_qx, cols_h3x_d, cols_h3x_th,
        cols_h3y_qy, cols_h3y_d, cols_h3y_th,
    ])

    # ------------------------------------------------------------------
    # G Jacobian  (m × n):  G(x) = r  →  ∂G/∂r = I_m, rest zero
    # ------------------------------------------------------------------
    G_rows, G_cols = _diag_coo(m, 0, sl["r"].start)

    # ------------------------------------------------------------------
    # H Jacobian  (m × n):  H(x) = exp(α[0])·1 − δ
    #   ∂H/∂δ = -I_m
    #   ∂H/∂α[0] = exp(α[0])·ones(m)  (one column, m rows)
    # ------------------------------------------------------------------
    H_rows_delta, H_cols_delta = _diag_coo(m, 0, sl["delta"].start)
    H_rows_alpha = np.arange(m)
    if pixel_to_block is None:
        H_cols_alpha = np.full(m, sl["alpha"].start)       # p=1: all → α[0]
    else:
        H_cols_alpha = sl["alpha"].start + pixel_to_block  # grid: row i → α[b(i)]

    H_rows = np.concatenate([H_rows_delta, H_rows_alpha])
    H_cols = np.concatenate([H_cols_delta, H_cols_alpha])

    patterns.update(
        eq_rows=eq_rows.astype(np.int32),
        eq_cols=eq_cols.astype(np.int32),
        G_rows=G_rows.astype(np.int32),
        G_cols=G_cols.astype(np.int32),
        H_rows=H_rows.astype(np.int32),
        H_cols=H_cols.astype(np.int32),
        # Keep base values for constant blocks
        vals_h1_u_base=vals_h1_u_base,
        vals_h1_qx_base=vals_h1_qx_base,
        vals_h1_qy_base=vals_h1_qy_base,
        vals_h2x_u_base=vals_h2x_u_base,
        vals_h2y_u_base=vals_h2y_u_base,
        # Sizes for block boundaries (used in value assembly)
        nnz_h1_u=len(rows_h1_u),
        nnz_h1_qx=len(rows_h1_qx),
        nnz_h1_qy=len(rows_h1_qy),
        nnz_h2x_u=len(rows_h2x_u),
        nnz_h2y_u=len(rows_h2y_u),
        # Number of H nonzeros split
        nnz_H_delta=m,
        nnz_H_alpha=m,
    )
    return patterns


def _make_slices(d: int, m: int, p: int) -> dict:
    return {
        "u":     slice(0,           d),
        "qx":    slice(d,           d + m),
        "qy":    slice(d + m,       d + 2 * m),
        "r":     slice(d + 2 * m,   d + 3 * m),
        "delta": slice(d + 3 * m,   d + 4 * m),
        "theta": slice(d + 4 * m,   d + 5 * m),
        "alpha": slice(d + 5 * m,   d + 5 * m + p),
    }


# ---------------------------------------------------------------------------
# Jacobian value assemblers (called at every IPOPT iteration)
# ---------------------------------------------------------------------------

def _eq_vals_clean(x: np.ndarray, m: int, sl: dict, pat: dict) -> np.ndarray:
    """Cleaner assembler using precomputed block sizes."""
    r     = x[sl["r"]]
    delta = x[sl["delta"]]
    theta = x[sl["theta"]]
    c = np.cos(theta)
    s = np.sin(theta)

    return np.concatenate([
        pat["vals_h1_u_base"],           # h1: I_d (denoising) or A.T@A (deblurring)
        pat["vals_h1_qx_base"],          # h1: Kx.T (constant)
        pat["vals_h1_qy_base"],          # h1: Ky.T (constant)
        pat["vals_h2x_u_base"],          # h2x: Kx (constant)
        -c,                              # h2x: -diag(cos θ)
        r * s,                           # h2x: diag(r sin θ)
        pat["vals_h2y_u_base"],          # h2y: Ky (constant)
        -s,                              # h2y: -diag(sin θ)
        -r * c,                          # h2y: -diag(r cos θ)
        np.ones(m),                      # h3x: I_m (qx block)
        -c,                              # h3x: -diag(cos θ)
        delta * s,                       # h3x: diag(δ sin θ)
        np.ones(m),                      # h3y: I_m (qy block)
        -s,                              # h3y: -diag(sin θ)
        -delta * c,                      # h3y: -diag(δ cos θ)
    ])


def _compG_vals(m: int) -> np.ndarray:
    """G(x)=r → ∂G/∂r = I_m (constant, all ones)."""
    return np.ones(m)


def _compH_vals(x: np.ndarray, sl: dict, pat: dict,
                pixel_to_block: np.ndarray) -> np.ndarray:
    """H(x) = exp(α[b(i)]) − δ_i  →  ∂H_i/∂δ_i = -1,  ∂H_i/∂α[b(i)] = exp(α[b(i)])."""
    alpha = x[sl["alpha"]]
    exp_alpha_px = np.exp(alpha[pixel_to_block])   # shape (m,), one value per pixel
    return np.concatenate([
        -np.ones(pat["nnz_H_delta"]),  # ∂H/∂δ = -I_m
        exp_alpha_px,                   # ∂H/∂α[b(i)] per pixel
    ])


# ---------------------------------------------------------------------------
# Equality Jacobian hot kernel
# ---------------------------------------------------------------------------

if _HAS_NUMBA:  # pragma: no cover
    @_njit(cache=True)
    def _fill_eq_jac_variable(
        buf: np.ndarray,
        theta: np.ndarray,
        r: np.ndarray,
        delta: np.ndarray,
        O4: int, O5: int, O7: int, O8: int,
        O10: int, O11: int, O13: int, O14: int,
    ) -> None:
        """Fill the 8 variable-value segments of the equality Jacobian buffer.

        Computes cos(theta[i]) and sin(theta[i]) once per pixel i and writes
        all 8 dependent entries in a single fused loop — no temporaries, no
        intermediate NumPy allocations.

        Buffer segment assignments (all length m = len(theta)):
            buf[O4  + i] = -cos θ_i          (h2x  ∂/∂r)
            buf[O5  + i] =  r_i · sin θ_i    (h2x  ∂/∂θ)
            buf[O7  + i] = -sin θ_i          (h2y  ∂/∂r)
            buf[O8  + i] = -r_i · cos θ_i   (h2y  ∂/∂θ)
            buf[O10 + i] = -cos θ_i          (h3x  ∂/∂δ)
            buf[O11 + i] =  δ_i · sin θ_i   (h3x  ∂/∂θ)
            buf[O13 + i] = -sin θ_i          (h3y  ∂/∂δ)
            buf[O14 + i] = -δ_i · cos θ_i  (h3y  ∂/∂θ)
        """
        m = len(theta)
        for i in range(m):
            c = _math.cos(theta[i])
            s = _math.sin(theta[i])
            ri = r[i]
            di = delta[i]
            buf[O4  + i] = -c
            buf[O5  + i] = ri * s
            buf[O7  + i] = -s
            buf[O8  + i] = -ri * c
            buf[O10 + i] = -c
            buf[O11 + i] = di * s
            buf[O13 + i] = -s
            buf[O14 + i] = -di * c

else:
    def _fill_eq_jac_variable(  # type: ignore[misc]
        buf: np.ndarray,
        theta: np.ndarray,
        r: np.ndarray,
        delta: np.ndarray,
        O4: int, O5: int, O7: int, O8: int,
        O10: int, O11: int, O13: int, O14: int,
    ) -> None:
        """NumPy fallback (no Numba). Same 12-op in-place sequence."""
        m = len(theta)
        np.cos(theta, out=buf[O4:O4 + m])
        np.multiply(r, buf[O4:O4 + m], out=buf[O8:O8 + m])
        np.negative(buf[O4:O4 + m], out=buf[O4:O4 + m])
        np.negative(buf[O8:O8 + m], out=buf[O8:O8 + m])
        np.sin(theta, out=buf[O7:O7 + m])
        np.multiply(r, buf[O7:O7 + m], out=buf[O5:O5 + m])
        np.negative(buf[O7:O7 + m], out=buf[O7:O7 + m])
        buf[O10:O10 + m] = buf[O4:O4 + m]
        np.multiply(delta, buf[O7:O7 + m], out=buf[O11:O11 + m])
        np.negative(buf[O11:O11 + m], out=buf[O11:O11 + m])
        buf[O13:O13 + m] = buf[O7:O7 + m]
        np.multiply(delta, buf[O4:O4 + m], out=buf[O14:O14 + m])


# ---------------------------------------------------------------------------
# Analytical Lagrangian Hessian
# ---------------------------------------------------------------------------

def _make_lagrangian_hessian(d: int, m: int, p: int, reg_alpha: float, sl: dict,
                             pixel_to_block: np.ndarray):
    """Build the analytical Lagrangian Hessian callable and its sparsity.

    Compatible with the **scholtes**, **lin_fukushima**, and **direct**
    strategies.  These three share the constraint ordering::

        [h(n_eq), G(m), H(m), G*H-reform(m, optional)]

    For **lin_fukushima** the extra G+H block has zero Hessian (G+H is linear)
    and its multiplier is simply ignored.  For **augmented_lagrangian** and
    **smoothing**, the objective/constraint Hessian has additional terms not
    captured here; use JAX autodiff or L-BFGS for those strategies.

    Lagrange ordering within the callable:

    =========== ===========================
    Indices      Block
    =========== ===========================
    0 … d-1      lam_h1   (unused, linear)
    d … d+m-1    lam_h2x
    d+m…d+2m-1   lam_h2y
    d+2m…d+3m-1  lam_h3x
    d+3m…d+4m-1  lam_h3y
    n_eq…n_eq+m  lam_G    (unused, G linear)
    +m…+2m       lam_H
    +2m…+3m      lam_GH   (optional; absent → zeros)
    =========== ===========================

    where ``n_eq = d + 4*m``.

    Nonzero groups (lower triangle, IPOPT convention: row ≥ col):

    Group   Entry                  Source
    ------  --------------------   -----------------------------------------------
    1       (u_i, u_i)             σ ∂²f/∂u²  =  σ
    2       (θ_i, r_i)             h2x: sin θ;  h2y: −cos θ
    3       (θ_i, θ_i)             h2x: r cosθ;  h2y: r sinθ;  h3x: δ cosθ; h3y: δ sinθ
    4       (θ_i, δ_i)             h3x: sin θ;  h3y: −cos θ
    5       (δ_i, r_i)             G*H: ∂²(r·H)/∂δ∂r = −1
    6       (α[b(i)], r_i)         G*H: ∂²(r·H)/∂α[b]∂r  = exp(α[b])
    7       (α[b], α[b]) ∀b        σ reg_α + exp(α[b]) · Σ_{i∈block b}(λ_H[i] + λ_GH[i]·r_i)
    """
    n_eq        = d + 4 * m
    r_start     = sl["r"].start
    delta_start = sl["delta"].start
    theta_start = sl["theta"].start
    alpha_start = sl["alpha"].start

    idx = np.arange(m, dtype=np.intp)

    hess_rows = np.concatenate([
        np.arange(d, dtype=np.intp),                        # 1: (u_i, u_i)
        theta_start + idx,                                   # 2: (θ_i, r_i)
        theta_start + idx,                                   # 3: (θ_i, θ_i)
        theta_start + idx,                                   # 4: (θ_i, δ_i)
        delta_start + idx,                                   # 5: (δ_i, r_i)
        (alpha_start + pixel_to_block).astype(np.intp),     # 6: (α[b(i)], r_i)
        (alpha_start + np.arange(p)).astype(np.intp),       # 7: (α[b], α[b])
    ])
    hess_cols = np.concatenate([
        np.arange(d, dtype=np.intp),                        # 1
        r_start + idx,                                       # 2
        theta_start + idx,                                   # 3
        delta_start + idx,                                   # 4
        r_start + idx,                                       # 5
        r_start + idx,                                       # 6
        (alpha_start + np.arange(p)).astype(np.intp),       # 7
    ])

    def lagrangian_hessian(x: np.ndarray, lagrange: np.ndarray,
                           obj_factor: float) -> np.ndarray:
        r     = x[sl["r"]]
        delta = x[sl["delta"]]
        theta = x[sl["theta"]]
        alpha = x[sl["alpha"]]          # shape (p,)
        c = np.cos(theta)
        s = np.sin(theta)
        exp_alpha_px = np.exp(alpha[pixel_to_block])   # shape (m,)

        lam_h2x = lagrange[d       : d + m]
        lam_h2y = lagrange[d + m   : d + 2 * m]
        lam_h3x = lagrange[d + 2*m : d + 3 * m]
        lam_h3y = lagrange[d + 3*m : d + 4 * m]
        # lam_G = lagrange[n_eq : n_eq + m]  — G linear, not used
        lam_H  = lagrange[n_eq + m   : n_eq + 2 * m]
        lam_GH = (lagrange[n_eq + 2*m : n_eq + 3*m]
                  if len(lagrange) > n_eq + 2 * m else np.zeros(m))

        # Group 7: per-block aggregation
        val_per_pixel = lam_H + lam_GH * r
        block_sum = np.bincount(pixel_to_block, weights=val_per_pixel, minlength=p)

        return np.concatenate([
            # 1: (u_i, u_i)
            np.full(d, obj_factor),
            # 2: (θ_i, r_i)
            lam_h2x * s - lam_h2y * c,
            # 3: (θ_i, θ_i)
            r * (lam_h2x * c + lam_h2y * s) + delta * (lam_h3x * c + lam_h3y * s),
            # 4: (θ_i, δ_i)
            lam_h3x * s - lam_h3y * c,
            # 5: (δ_i, r_i) — G*H: ∂²(r·H)/∂δ∂r = −1
            -lam_GH,
            # 6: (α[b(i)], r_i) — G*H: ∂²(r·H)/∂α[b]∂r = exp(α[b])
            lam_GH * exp_alpha_px,
            # 7: (α[b], α[b]) — σ reg_α + exp(α[b]) · Σ_{i∈b}(λ_H[i] + λ_GH[i]·r_i)
            obj_factor * reg_alpha + np.exp(alpha) * block_sum,
        ])

    return lagrangian_hessian, (hess_rows, hess_cols)


def _make_lagrangian_hessian_slack(d: int, m: int, p: int, reg_alpha: float,
                                   sl: dict, n: int, pixel_to_block: np.ndarray):
    """Build the analytical Lagrangian Hessian for the **slack** strategy.

    The slack strategy works in the lifted space
    ``z = [x (n), s_G (m), s_H (m)]``, so the Hessian is
    ``(n + 2m) × (n + 2m)``.

    Constraint ordering for slack (n_g = 0 for TV-MPCC)::

        [h(n_eq), G−s_G(m), H−s_H(m), s_G·s_H−ε(m)]

    Nonzero groups (lower triangle, z-variable indices):

    Group   Entry                  Source
    ------  --------------------   ------------------------------------------------
    1       (u_i, u_i)             σ ∂²f/∂u² = σ
    2       (θ_i, r_i)             h2x/h2y cross-derivative
    3       (θ_i, θ_i)             h2x/h2y/h3x/h3y diagonal
    4       (θ_i, δ_i)             h3x/h3y cross-derivative
    5       (α[b], α[b]) ∀b        σ reg_α + exp(α[b]) · Σ_{i∈b} λ_{H−sH,i}
    6       (s_H_i, s_G_i)         s_G·s_H: ∂²(s_G·s_H)/∂s_G∂s_H = 1

    Note: no (δ,r) or (α,r) cross terms — those came from G×H coupling
    through x; here complementarity is purely on the slack variables.
    """
    n_eq        = d + 4 * m
    r_start     = sl["r"].start
    delta_start = sl["delta"].start
    theta_start = sl["theta"].start
    alpha_start = sl["alpha"].start
    sG_start    = n
    sH_start    = n + m

    idx = np.arange(m, dtype=np.intp)

    hess_rows = np.concatenate([
        np.arange(d, dtype=np.intp),                        # 1: (u_i, u_i)
        theta_start + idx,                                   # 2: (θ_i, r_i)
        theta_start + idx,                                   # 3: (θ_i, θ_i)
        theta_start + idx,                                   # 4: (θ_i, δ_i)
        (alpha_start + np.arange(p)).astype(np.intp),       # 5: (α[b], α[b])
        sH_start + idx,                                      # 6: (s_H_i, s_G_i)
    ])
    hess_cols = np.concatenate([
        np.arange(d, dtype=np.intp),                        # 1
        r_start + idx,                                       # 2
        theta_start + idx,                                   # 3
        delta_start + idx,                                   # 4
        (alpha_start + np.arange(p)).astype(np.intp),       # 5
        sG_start + idx,                                      # 6
    ])

    def lagrangian_hessian_slack(z: np.ndarray, lagrange: np.ndarray,
                                 obj_factor: float) -> np.ndarray:
        x     = z[:n]
        r     = x[sl["r"]]
        delta = x[sl["delta"]]
        theta = x[sl["theta"]]
        alpha = x[sl["alpha"]]         # shape (p,)
        c = np.cos(theta)
        s = np.sin(theta)

        lam_h2x  = lagrange[d       : d + m]
        lam_h2y  = lagrange[d + m   : d + 2 * m]
        lam_h3x  = lagrange[d + 2*m : d + 3 * m]
        lam_h3y  = lagrange[d + 3*m : d + 4 * m]
        # lam_{G-sG} = lagrange[n_eq : n_eq+m]  — G linear, not used
        lam_HsH  = lagrange[n_eq + m   : n_eq + 2 * m]
        lam_sGsH = lagrange[n_eq + 2*m : n_eq + 3 * m]

        # Group 5: per-block aggregation of H−sH multipliers
        block_sum_HsH = np.bincount(pixel_to_block, weights=lam_HsH, minlength=p)

        return np.concatenate([
            # 1: (u_i, u_i)
            np.full(d, obj_factor),
            # 2: (θ_i, r_i)
            lam_h2x * s - lam_h2y * c,
            # 3: (θ_i, θ_i)
            r * (lam_h2x * c + lam_h2y * s) + delta * (lam_h3x * c + lam_h3y * s),
            # 4: (θ_i, δ_i)
            lam_h3x * s - lam_h3y * c,
            # 5: (α[b], α[b]) — no G*H through x; only H−sH constraint
            obj_factor * reg_alpha + np.exp(alpha) * block_sum_HsH,
            # 6: (s_H_i, s_G_i)
            lam_sGsH,
        ])

    return lagrangian_hessian_slack, (hess_rows, hess_cols)


# ---------------------------------------------------------------------------
# Smooth TV NLP warm-start solver
# ---------------------------------------------------------------------------

def _rof_pdhg(
    f: np.ndarray,
    alpha_per_pixel: np.ndarray,
    Kx,
    Ky,
    Kxt,
    Kyt,
    m: int,
    n_iter: int,
    u_init: np.ndarray | None = None,
    qx_init: np.ndarray | None = None,
    qy_init: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Chambolle–Pock PDHG sweeps on isotropic ROF.

    Solves  min_u ½‖u−f‖² + ∑_i α_i · ‖∇u_i‖₂  for fixed (per-pixel) α.
    Step sizes σ=τ=1/√8 satisfy στ < 1/L² with L²=8 for periodic forward
    differences.  Each iteration is two sparse mat-vecs (Kx ū, Ky ū) plus
    two more for divergence (Kxᵀ q, Kyᵀ q) — fully matrix-free.
    """
    inv_sqrt_L2 = 1.0 / np.sqrt(8.0)
    sigma = inv_sqrt_L2
    tau   = inv_sqrt_L2
    inv1pt = 1.0 / (1.0 + tau)

    u  = f.copy() if u_init  is None else u_init.copy()
    qx = np.zeros(m) if qx_init is None else qx_init.copy()
    qy = np.zeros(m) if qy_init is None else qy_init.copy()
    u_bar = u.copy()

    for _ in range(n_iter):
        # Dual ascent: q ← proj_{‖·‖₂ ≤ α}(q + σ ∇ū)
        qx_t = qx + sigma * (Kx @ u_bar)
        qy_t = qy + sigma * (Ky @ u_bar)
        qnorm = np.sqrt(qx_t * qx_t + qy_t * qy_t)
        scale = np.minimum(1.0, alpha_per_pixel / np.maximum(qnorm, 1e-30))
        qx = qx_t * scale
        qy = qy_t * scale

        # Primal descent: u ← (u − τ Kᵀq + τ f) / (1+τ)
        u_new = (u - tau * (Kxt @ qx + Kyt @ qy) + tau * f) * inv1pt
        u_bar = 2.0 * u_new - u
        u = u_new

    return u, qx, qy


def _solve_smooth_tv_nlp(
    f: np.ndarray,
    u_clean: np.ndarray,
    Kx,
    Ky,
    d: int,
    m: int,
    p: int,
    pixel_to_block: np.ndarray,
    gamma: float = 100.0,           # legacy; unused (kept for back-compat)
    eps_smooth: float = 1e-6,       # legacy; unused
    max_iter: int = 200,            # treated as "PDHG inner iterations"
    ipopt_options: dict | None = None,  # legacy; unused
    verbose: bool = True,
    label: str | None = None,
    n_alpha_search: int = 6,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fast PDHG-based warm start.

    The previous implementation solved a bilevel single-level NLP via
    IPOPT — which routinely hit "locally infeasible" or burned >20 s
    before producing anything useful.  A *warm start* doesn\'t need
    bilevel optimality; it just needs:

      * u close to a TV-denoised f at *some* sensible α
      * q parallel to ∇u with ‖q‖ ≤ α  (h2/h3 of the MPCC near-feasible)
      * α in the right ballpark

    All three drop out of plain ROF denoising at a data-driven α.
    Strategy: golden-section search on ``log α`` minimising
    ``½‖u(α) − u_clean‖²``, where ``u(α)`` is approximated by a fixed
    number of Chambolle–Pock sweeps.  Each evaluation is ~50 sparse
    mat-vecs; total cost is well under 1 s at N=128.

    Output is in the same shape as the previous IPOPT version so the
    existing MPCC handoff (which recomputes r, δ, θ from u, q) keeps
    working unchanged.

    Parameters
    ----------
    max_iter:
        Number of PDHG sweeps per α evaluation (also used for the final
        refinement at the best α, doubled).  50–100 is plenty for a
        warm start.
    n_alpha_search:
        Golden-section iterations on log α.  6 evaluations narrow the
        bracket to ~5 % of its log-width.
    gamma, eps_smooth, ipopt_options:
        Retained in the signature for API stability.  Ignored.
    """
    Kxt = Kx.T.tocsr()
    Kyt = Ky.T.tocsr()
    Kx_csr = Kx.tocsr()
    Ky_csr = Ky.tocsr()

    pdhg_iters = max(50, int(max_iter) // 4)   # legacy max_iter=200 → 50 sweeps

    # Heuristic α range from gradient stats of f.  For typical Gaussian
    # noise on a [0,1] image, the optimal α sits near σ; mean‖∇f‖
    # over-estimates it by ~10× because gradient norm averages over both
    # signal and noise.  Bracket spans 1.5 decades around mean‖∇f‖/10.
    Kxf = Kx_csr @ f
    Kyf = Ky_csr @ f
    grad_norms = np.sqrt(Kxf * Kxf + Kyf * Kyf)
    alpha_anchor = max(float(np.mean(grad_norms)) * 0.1, 1e-4)
    log_lo = np.log(alpha_anchor / 30.0)
    log_hi = np.log(alpha_anchor * 30.0)

    if verbose:
        import time as _time
        tag = f" [{label}]" if label else ""
        print(f"[warm-start]{tag} PDHG ROF + α-search "
              f"(d={d}, m={m}, p={p}, pdhg_iters={pdhg_iters}, "
              f"α-evals={n_alpha_search}, α-bracket=[{np.exp(log_lo):.2e}, "
              f"{np.exp(log_hi):.2e}])…", flush=True)
        _t0 = _time.perf_counter()

    def _eval(log_alpha):
        a_val = float(np.exp(log_alpha))
        u, qx, qy = _rof_pdhg(
            f, np.full(m, a_val), Kx_csr, Ky_csr, Kxt, Kyt, m, pdhg_iters,
        )
        loss = 0.5 * float(np.dot(u - u_clean, u - u_clean))
        return loss, u, qx, qy, a_val

    # Golden-section search on log α
    inv_phi = 2.0 / (1.0 + np.sqrt(5.0))   # 1/φ ≈ 0.618
    a, b = log_lo, log_hi
    c     = b - (b - a) * inv_phi
    d_pt  = a + (b - a) * inv_phi
    L_c, u_c, qxc, qyc, alpha_c = _eval(c)
    L_d, u_d, qxd, qyd, alpha_d = _eval(d_pt)

    best = (L_c, u_c, qxc, qyc, alpha_c) if L_c < L_d else (L_d, u_d, qxd, qyd, alpha_d)

    for _ in range(max(0, n_alpha_search - 2)):
        if L_c < L_d:
            b, d_pt = d_pt, c
            L_d, u_d, qxd, qyd, alpha_d = L_c, u_c, qxc, qyc, alpha_c
            c = b - (b - a) * inv_phi
            L_c, u_c, qxc, qyc, alpha_c = _eval(c)
            if L_c < best[0]:
                best = (L_c, u_c, qxc, qyc, alpha_c)
        else:
            a, c = c, d_pt
            L_c, u_c, qxc, qyc, alpha_c = L_d, u_d, qxd, qyd, alpha_d
            d_pt = a + (b - a) * inv_phi
            L_d, u_d, qxd, qyd, alpha_d = _eval(d_pt)
            if L_d < best[0]:
                best = (L_d, u_d, qxd, qyd, alpha_d)

    best_loss, u_ws, qx_ws, qy_ws, best_alpha = best

    # Final polish at the best α with twice as many PDHG sweeps,
    # warm-started from the corresponding bracket evaluation.
    u_ws, qx_ws, qy_ws = _rof_pdhg(
        f, np.full(m, best_alpha), Kx_csr, Ky_csr, Kxt, Kyt, m,
        pdhg_iters * 2, u_init=u_ws, qx_init=qx_ws, qy_init=qy_ws,
    )

    alpha_ws = np.full(p, best_alpha)

    if verbose:
        elapsed = _time.perf_counter() - _t0
        from skimage.metrics import peak_signal_noise_ratio as _psnr
        psnr_ws = _psnr(u_clean, np.clip(u_ws, 0.0, 1.0), data_range=1.0)
        print(f"[warm-start]{tag} done in {elapsed:5.2f}s  "
              f"α*={best_alpha:.3e}  PSNR(u_ws)={psnr_ws:5.2f} dB  "
              f"loss={best_loss:.3e}", flush=True)

    return u_ws, qx_ws, qy_ws, alpha_ws



# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def build_tv_mpcc(
    f: np.ndarray,
    u_clean: np.ndarray,
    N: int,
    grid_M: int = 1,
    alpha0: np.ndarray | None = None,
    reg_alpha: float | str = 1e-3,
    alpha_prior: float | np.ndarray | None = None,
    h1_alpha: float = 0.0,
    A=None,
    use_analytical_hessian: bool = False,
    normalize_objective: bool = False,
    normalize_alpha_reg: bool = False,
    warm_start: bool = False,
    warm_start_mode: str = "alpha_only",
    warm_start_iters: int = 3000,
    warm_start_ipopt_options: dict | None = None,
    pair_rescale: str | bool = False,
) -> pympcc.MPCCProblem:
    """Build the TV-MPCC bilevel problem as a pympcc.MPCCProblem.

    Parameters
    ----------
    f:
        Observed (corrupted) image, flat array of shape (N*N,).
        For denoising: ``f = u_clean + noise``.
        For deblurring: ``f = A @ u_clean + noise``.
    u_clean:
        Ground-truth clean image, flat array of shape (N*N,).
    N:
        Image side length (image is N×N pixels).
    grid_M:
        Grid size for the α parameterization. The image is divided into an
        M×M grid of blocks (p = M² hyperparameters). Each block gets its own
        independent α, so Q(α)_i = exp(α[b(i)]) where b(i) is the block index
        for pixel i. Default 1 gives a single global weight (p=1).
    alpha0:
        Initial hyperparameter vector of shape (p,). Defaults to
        ``log(mean‖∇f‖)`` so that the initial TV weight exp(α₀) matches the
        average gradient magnitude of the noisy image.  Pass explicit values
        to override.
    reg_alpha:
        L2 regularization weight on α to prevent degenerate α → −∞ solutions.
        When ``normalize_objective=True`` this weight is applied to the scaled
        objective, so its effective strength is ``reg_alpha / d``.
    h1_alpha:
        H¹ semi-norm regularisation weight on α: adds
        ``(h1_alpha/2)·Σ(α_+ − α_−)²`` (sum over all adjacent block pairs on the
        grid_M×grid_M α-grid with periodic BC) to the objective.  Mesh-
        independent without extra scaling: in 2D the cell-area factor cancels
        the ``(1/h)²`` from each derivative, so the unscaled finite-difference
        sum is the natural quadrature of ``∫|∇α|² dx``.  Couples neighbouring
        α blocks and resolves the flat-direction ill-posedness that L²-on-α
        suffers when ``p = grid_M² → d`` (per-pixel α).  Default 0.0 reproduces
        the legacy L²-only regulariser.  No-op when ``grid_M == 1``.  When
        ``normalize_objective=True`` the H¹ term is also divided by ``d`` so it
        rides the same scaling as the data and L² terms.  Not implemented for
        ``use_analytical_hessian=True`` (sparsity pattern would need updating);
        production runs use L-BFGS so this is fine.
    A:
        Forward (blur) operator as a scipy sparse matrix of shape (N*N, N*N).
        When ``None`` (default), the identity is used (denoising).
        When provided, the stationarity constraint becomes
        ``A.T @ (A @ u − f) + Kx.T @ qx + Ky.T @ qy = 0`` (deblurring).
    normalize_objective:
        When ``True``, divide the objective by ``d = N²`` so that
        ``J = (1/d)·½‖u−u_clean‖²`` is independent of image resolution.
        This keeps IPOPT's NLP scaling balanced across problem sizes.
        Callers should scale ``reg_alpha`` by ``1/d`` as well to preserve
        its relative strength.  Default ``False`` preserves legacy behaviour.
    normalize_alpha_reg:
        When ``True``, divide ``reg_alpha`` by ``p`` internally so that the
        per-block MPCC stationarity gives the same optimal α as the p=1 case.
        The MPCC stationarity at block b is reg_alpha·α[b] + exp(α[b])·Σλ_H = 0,
        where Σλ_H ∝ d/p (fewer pixels per block).  Without this, fixed
        ``reg_alpha`` dominates at large ``grid_M``, driving α[b] → 0 (Q → 1)
        and producing over-smoothed, cartoon-like reconstructions.
        Default ``False`` preserves legacy behaviour (caller supplies an
        already-scaled ``reg_alpha``).
    warm_start:
        When ``True``, solve a smooth TV NLP before constructing ``x0``.
        The NLP minimises ``½‖u−u_clean‖²`` subject to TV stationarity and
        a smooth dual projection constraint with parameter ``gamma=100``,
        jointly optimising ``u``, ``q``, and the TV weight ``alpha``.  The
        solution warm-starts all MPCC variables including ``alpha``
        (converted to log space), yielding a near-feasible starting point
        with a data-driven hyperparameter estimate.  Default ``False``
        preserves legacy behaviour.

        When ``True``, the returned problem has an extra attribute
        ``suggested_epsilon_0`` — see below.
    warm_start_mode:
        Controls how the smooth-NLP solution is used to warm-start the MPCC:

        ``"alpha_only"`` *(default)* — Only the TV weight ``α`` is taken from
        the smooth NLP.  All other primal variables use the cold-start values
        (u=f, q=0, δ=0).  This keeps δ=0 so H(x0)=exp(α)≫0, placing the
        starting point deep in the interior of every outer subproblem — the
        same structure that makes the cold start converge quickly on the first
        outer iterate.  The better α reduces iterations on the *later*
        (tighter) outer iterates, where α convergence matters more.
        ``suggested_epsilon_0`` is set to 0.5 (default) since the point is in
        the interior regardless.

        ``"full"`` — Uses all variables (u, q, r, δ, θ, α) from the smooth
        NLP, producing a near-complementarity-satisfied starting point.  This
        is compatible only with very small ``epsilon_0``; use
        ``suggested_epsilon_0`` from the returned problem object::

            problem = build_tv_mpcc(..., warm_start=True, warm_start_mode="full")
            eps0 = getattr(problem, 'suggested_epsilon_0', 0.5)
            result = pympcc.solve(problem, epsilon_0=eps0, ...)
    warm_start_iters:
        Maximum IPOPT iterations for the smooth TV NLP pre-solve.
        Default 3000.
    warm_start_ipopt_options:
        Extra IPOPT options for the smooth TV NLP (e.g. MA57 settings).
        Example: ``{'linear_solver': 'ma57', 'hsllib': '/path/to/libhsl_ma57.dylib'}``.
        When ``None``, IPOPT uses MUMPS (always available).
    """
    p = grid_M * grid_M
    pixel_to_block = _make_pixel_to_block(N, grid_M)

    d = N * N
    m = N * N  # one gradient vector per pixel
    n = d + 5 * m + p

    # ------------------------------------------------------------------
    # Resolve reg_alpha="auto" to σ_noise² = var(f − u_clean).
    # MAP intuition (with both normalisations on, the objective is
    #   (1/d)·½‖u−u_clean‖² + (reg_α/(2p))·‖α−α_prior‖²
    # which corresponds to Gaussian noise σ_noise² and a Gaussian prior on
    # log α with std σ_α; the coefficient ratio gives reg_α = σ_noise²/σ_α².
    # Choosing σ_α = 1 (one e-fold of variation in linear α around the
    # prior) yields reg_α = σ_noise², a mesh-independent, tuning-free
    # default.  Computed *before* the normalize_alpha_reg /p scaling.
    # Note: assumes additive noise (denoising); for deblurring/inpainting
    # f − u_clean also contains structural residual and σ² is overestimated.
    # ------------------------------------------------------------------
    if isinstance(reg_alpha, str):
        if reg_alpha != "auto":
            raise ValueError(f"reg_alpha string must be 'auto', got {reg_alpha!r}")
        reg_alpha = float(np.var(f - u_clean))
        print(f"  reg_alpha=auto → σ_noise² = {reg_alpha:.3e}  (from var(f−u_clean))")

    # Scale reg_alpha so that per-block stationarity gives the same optimal α as p=1.
    # The MPCC stationarity at block b is: reg_alpha * α[b] + exp(α[b]) * Σ_{i∈b} λ_H = 0.
    # The λ_H sum scales as d/p (fewer pixels per block), so to keep the ratio
    # reg / complementarity constant we need reg_alpha_new = reg_alpha / p.
    # Without this, fixed reg_alpha dominates at large p and drives all α[b] → 0
    # (Q → 1, over-smoothed cartoon-like result).
    if normalize_alpha_reg and p > 1:
        reg_alpha = reg_alpha / p

    Kx  = make_diff_x(N)
    Ky  = make_diff_y(N)
    Kxt = Kx.T.tocsr()   # pre-computed: avoids rebuilding a new CSC matrix on every eq_constraints call
    Kyt = Ky.T.tocsr()

    # Pre-computed gather indices for Kx/Ky ±1 mat-vecs (improvement 3).
    # Kx @ u  = u[_kx_fwd]  - u       Kxt @ q = q[_kxt_adj] - q
    # Ky @ u  = u[_ky_fwd]  - u       Kyt @ q = q[_kyt_adj] - q
    _idx_px = np.arange(d)
    _row_px, _col_px = divmod(_idx_px, N)
    _kx_fwd  = (_row_px * N + (_col_px + 1) % N).astype(np.intp)
    _ky_fwd  = ((_row_px + 1) % N * N + _col_px).astype(np.intp)
    _kxt_adj = (_row_px * N + (_col_px - 1 + N) % N).astype(np.intp)
    _kyt_adj = ((_row_px - 1 + N) % N * N + _col_px).astype(np.intp)
    del _idx_px, _row_px, _col_px  # temporaries only needed for index construction

    sl  = _make_slices(d, m, p)
    pat = _make_sparsity(Kx, Ky, d, m, p, A=A, pixel_to_block=pixel_to_block)

    # ------------------------------------------------------------------
    # Pre-allocated hot-path buffers (improvements 3–5)
    # Constant sections are filled once here; variable sections are
    # updated in-place on each callback invocation.  This eliminates all
    # intermediate array allocations and the np.concatenate call in the
    # equality Jacobian hot path (~6 allocs + 1 concat per IPOPT iter).
    # ------------------------------------------------------------------

    # Equality Jacobian buffer —————————————————————————————————————————
    _nnz_eq = len(pat["eq_rows"])
    _eq_jac_buf = np.empty(_nnz_eq)

    # Byte offsets into _eq_jac_buf (one contiguous array, 15 logical blocks)
    _O0  = 0
    _O1  = _O0  + pat["nnz_h1_u"]    # after h1 ∂/∂u
    _O2  = _O1  + pat["nnz_h1_qx"]   # after h1 ∂/∂qx
    _O3  = _O2  + pat["nnz_h1_qy"]   # after h1 ∂/∂qy
    _O4  = _O3  + pat["nnz_h2x_u"]   # h2x ∂/∂r  = -cos θ     (variable)
    _O5  = _O4  + m                   # h2x ∂/∂θ  =  r·sin θ   (variable)
    _O6  = _O5  + m                   # after h2x variable; h2y ∂/∂u starts
    _O7  = _O6  + pat["nnz_h2y_u"]   # h2y ∂/∂r  = -sin θ     (variable)
    _O8  = _O7  + m                   # h2y ∂/∂θ  = -r·cos θ   (variable)
    _O9  = _O8  + m                   # h3x ∂/∂qx = I_m         (constant 1)
    _O10 = _O9  + m                   # h3x ∂/∂δ  = -cos θ     (variable, = _O4 block)
    _O11 = _O10 + m                   # h3x ∂/∂θ  =  δ·sin θ   (variable)
    _O12 = _O11 + m                   # h3y ∂/∂qy = I_m         (constant 1)
    _O13 = _O12 + m                   # h3y ∂/∂δ  = -sin θ     (variable, = _O7 block)
    _O14 = _O13 + m                   # h3y ∂/∂θ  = -δ·cos θ   (variable)

    # Fill constant sections once at construction:
    _eq_jac_buf[_O0:_O1] = pat["vals_h1_u_base"]
    _eq_jac_buf[_O1:_O2] = pat["vals_h1_qx_base"]
    _eq_jac_buf[_O2:_O3] = pat["vals_h1_qy_base"]
    _eq_jac_buf[_O3:_O4] = pat["vals_h2x_u_base"]
    _eq_jac_buf[_O6:_O7] = pat["vals_h2y_u_base"]
    _eq_jac_buf[_O9:_O10]  = 1.0   # h3x: ∂/∂qx = I_m
    _eq_jac_buf[_O12:_O13] = 1.0   # h3y: ∂/∂qy = I_m

    # comp_G Jacobian — ∂G/∂r = I_m (constant for all x) ——————————————
    _G_jac_const = np.ones(m)

    # comp_H value and Jacobian buffers ———————————————————————————————
    _H_val_buf = np.empty(m)          # stores exp(α[b(i)]) − δ per pixel
    _H_jac_buf = np.empty(2 * m)
    _H_jac_buf[:m] = -1.0             # ∂H/∂δ = -I_m (constant)

    # ------------------------------------------------------------------
    # H¹ regulariser on α: build discrete Laplacian on the grid_M α-grid.
    # Lap_alpha = Lx_αᵀ Lx_α + Ly_αᵀ Ly_α  (5-point graph Laplacian with
    # periodic BC).  Stored in CSR for fast mat-vec; Lx_α/Ly_α themselves
    # are kept for the objective evaluation.  Skipped when h1_alpha == 0
    # or grid_M == 1 (a single α has no spatial gradient).
    # ------------------------------------------------------------------
    h1_alpha = float(h1_alpha)
    if h1_alpha < 0.0:
        raise ValueError(f"h1_alpha must be ≥ 0, got {h1_alpha}")
    if h1_alpha > 0.0 and grid_M > 1:
        Lx_alpha = make_diff_x(grid_M)
        Ly_alpha = make_diff_y(grid_M)
        Lap_alpha = (Lx_alpha.T @ Lx_alpha + Ly_alpha.T @ Ly_alpha).tocsr()
    else:
        Lx_alpha = Ly_alpha = Lap_alpha = None

    if use_analytical_hessian:
        if h1_alpha > 0.0 and grid_M > 1:
            raise NotImplementedError(
                "analytical Lagrangian Hessian does not yet include the H¹ "
                "block on α; pass use_analytical_hessian=False (L-BFGS) when "
                "h1_alpha > 0."
            )
        hess_fn, hess_sp = _make_lagrangian_hessian(
            d, m, p, reg_alpha, sl, pixel_to_block)
        hess_fn_slack, hess_sp_slack = _make_lagrangian_hessian_slack(
            d, m, p, reg_alpha, sl, n, pixel_to_block)
    else:
        hess_fn = hess_sp = hess_fn_slack = hess_sp_slack = None

    # ------------------------------------------------------------------
    # Initial guess
    # ------------------------------------------------------------------
    Kxf = Kx @ f
    Kyf = Ky @ f
    r0  = np.sqrt(Kxf**2 + Kyf**2)

    x0 = np.empty(n)

    if warm_start:
        # ------------------------------------------------------------------
        # Warm start: solve smooth TV NLP (½‖u−u_clean‖² s.t. stationarity
        # + smooth dual constraint) to jointly initialise u, q, and alpha.
        # ------------------------------------------------------------------
        u_ws, qx_ws, qy_ws, alpha_ws = _solve_smooth_tv_nlp(
            f, u_clean, Kx, Ky, d, m, p, pixel_to_block,
            max_iter=warm_start_iters,
            ipopt_options=warm_start_ipopt_options,
        )
        Kxu = Kx @ u_ws;  Kyu = Ky @ u_ws
        r_ws    = np.sqrt(Kxu**2 + Kyu**2)
        delta_ws = np.sqrt(qx_ws**2 + qy_ws**2)
        # Use primal angle for theta — satisfies h2 (Kx@u = r·cosθ, Ky@u = r·sinθ)
        # exactly by construction, so IPOPT starts from a feasible h2/h1 point.
        # h3 (qx = δ·cosθ, qy = δ·sinθ) will have a residual proportional to the
        # primal-dual angle mismatch, which is small at a well-converged TV solution.
        theta_ws = np.arctan2(Kyu, Kxu)
        theta_ws[r_ws < 1e-14] = 0.0
        # Convert direct TV weight → log space; clip to variable bounds [-15,15].
        # The smooth dual constraint clips componentwise (anisotropic), so
        # delta_i = ‖q_i‖₂ can exceed alpha_ws[b(i)].  Enforce H(x0) ≥ 0 by
        # taking alpha0[b] ≥ log(max delta in block b).
        # Honour an explicit alpha0 override if the caller supplied one.
        if alpha0 is None:
            max_delta_per_block = np.zeros(p)
            np.maximum.at(max_delta_per_block, pixel_to_block, delta_ws)
            alpha_floor = np.maximum(alpha_ws, max_delta_per_block)
            alpha0 = np.clip(np.log(np.maximum(alpha_floor, 1e-6)), -15.0, 15.0)
        if warm_start_mode == "full":
            # Use all variables from the smooth NLP.  The starting point is
            # near-complementarity-satisfied (G·H ≈ 0), so the caller must
            # use a small epsilon_0 ≈ suggested_epsilon_0.
            x0[sl["u"]]     = u_ws
            x0[sl["qx"]]    = qx_ws
            x0[sl["qy"]]    = qy_ws
            x0[sl["r"]]     = r_ws
            x0[sl["delta"]] = delta_ws
            x0[sl["theta"]] = theta_ws
            x0[sl["alpha"]] = alpha0
            # Complementarity at x0: used as suggested_epsilon_0.
            _H_x0 = np.exp(alpha0[pixel_to_block]) - delta_ws
            _warm_comp = float(np.max(r_ws * _H_x0))
            _ws_epsilon_0 = max(_warm_comp, 1e-8)
        else:
            # "alpha_only" (default): only α comes from the smooth NLP.
            # All other variables use the cold-start structure (u=f, q=0, δ=0)
            # so H(x0)=exp(α)≫0, keeping the starting point deep in the
            # interior of every outer subproblem and allowing fast convergence
            # on the first outer iterate (same as cold start).
            if alpha0 is None:
                # alpha0 was set above from the smooth NLP solution.
                pass  # already assigned
            theta_alpha = np.arctan2(Kyf, Kxf)   # angle from noisy image
            theta_alpha[r0 < 1e-14] = 0.0
            x0[sl["u"]]     = f
            x0[sl["qx"]]    = 0.0
            x0[sl["qy"]]    = 0.0
            x0[sl["r"]]     = r0
            x0[sl["delta"]] = 0.0
            x0[sl["theta"]] = theta_alpha
            x0[sl["alpha"]] = alpha0
            # In alpha_only mode the starting point is deep in the interior
            # (δ=0 → H=exp(α)≫0), so ε₀=0.5 works fine.
            _ws_epsilon_0 = 0.5
    else:
        # ------------------------------------------------------------------
        # Cold start: u = f, q = 0, δ = 0; α₀ from mean gradient magnitude.
        # ------------------------------------------------------------------
        if alpha0 is None:
            # exp(α₀) ≈ per-block mean ‖∇f‖ so that each block starts near its
            # local gradient scale.  For p=1 this reduces to the global mean.
            block_sum_r0 = np.bincount(pixel_to_block, weights=r0, minlength=p)
            block_count  = np.bincount(pixel_to_block, minlength=p).astype(float)
            block_mean_r0 = block_sum_r0 / np.maximum(block_count, 1)
            alpha0 = np.log(np.maximum(block_mean_r0, 1e-6))
        theta0 = np.arctan2(Kyf, Kxf)
        theta0[r0 < 1e-14] = 0.0
        x0[sl["u"]]     = f
        x0[sl["qx"]]    = 0.0
        x0[sl["qy"]]    = 0.0
        x0[sl["r"]]     = r0
        x0[sl["delta"]] = 0.0
        x0[sl["theta"]] = theta0
        x0[sl["alpha"]] = alpha0

    # ------------------------------------------------------------------
    # Variable bounds:
    #   u  ∈ [0, 1]            — image intensities (data is normalised).
    #   θ  ∈ [−π, π]           — natural angle range for polar decomp.
    #   δ ≥ 0
    #   α ∈ [−15, 15]          — prevents exp overflow and KKT scale
    #                            mismatch when ∂H/∂α = exp(α) grows large.
    #   qx, qy, r              — unbounded (left to the solver).
    # ------------------------------------------------------------------
    xl = np.full(n, -np.inf)
    xu = np.full(n, np.inf)
    xl[sl["delta"]] = 0.0
    xl[sl["alpha"]] = -15.0   # exp(-15) ≈ 3e-7 — effectively zero TV weight
    xu[sl["alpha"]] =  15.0   # exp(+15) ≈ 3.3e6 — upper bound, above any physical weight

    # ------------------------------------------------------------------
    # Resolve α-prior centre for the L2 penalty (reg/2)‖α − α_prior‖².
    # Without a prior, blocks with no gradient activity decouple from the
    # complementarity stationarity and are pulled toward log α = 0
    # (i.e. linear α = 1), an arbitrary and over-smoothing default.
    # Anchoring at the warm-start estimate keeps silent blocks at a sensible
    # data-driven value rather than an artefact of the regulariser.
    #   alpha_prior=None + warm_start → use alpha0 (warm-start log α)
    #   alpha_prior=None + cold start → zeros (legacy: anchor at α=1)
    #   scalar                        → broadcast to (p,) (interpreted as log α)
    #   array                         → used directly, must have shape (p,)
    # ------------------------------------------------------------------
    if alpha_prior is None:
        alpha_prior_arr = alpha0.copy() if warm_start else np.zeros(p)
    elif np.ndim(alpha_prior) == 0:
        alpha_prior_arr = np.full(p, float(alpha_prior))
    else:
        alpha_prior_arr = np.asarray(alpha_prior, dtype=float).reshape(p)

    # ------------------------------------------------------------------
    # Shared exp(α[b(i)]) cache (improvements 1–2).
    # eq_jacobian, comp_H, and comp_H_jacobian all call
    # np.exp(x[sl["alpha"]][pixel_to_block]) with the same x within one
    # IPOPT iterate.  Caching on id(x) (Python object identity) skips the
    # redundant exp + gather on cache hits.
    # ------------------------------------------------------------------
    _exp_cache = [None, None]  # [last id(x), last exp_alpha_px array]

    def _get_exp_alpha_px(x: np.ndarray) -> np.ndarray:
        xid = id(x)
        if _exp_cache[0] != xid:
            _exp_cache[0] = xid
            _exp_cache[1] = np.exp(x[sl["alpha"]][pixel_to_block])
        return _exp_cache[1]

    # ------------------------------------------------------------------
    # Objective: J(x) = ½‖u − u_clean‖² + (reg_α/2)‖α − α_prior‖²
    # (optionally normalised per pixel so J is O(1) independent of N)
    # ------------------------------------------------------------------
    _obj_scale = 1.0 / d if normalize_objective else 1.0

    def objective(x: np.ndarray) -> float:
        u     = x[sl["u"]]
        alpha = x[sl["alpha"]]
        da    = alpha - alpha_prior_arr
        val = (
            0.5 * np.dot(u - u_clean, u - u_clean)
            + 0.5 * reg_alpha * np.dot(da, da)
        )
        if Lap_alpha is not None:
            # ‖∇α‖² = αᵀ(Lxᵀ Lx + Lyᵀ Ly)α — sum over adjacent-pair squared diffs
            val = val + 0.5 * h1_alpha * float(alpha @ (Lap_alpha @ alpha))
        return _obj_scale * val

    def gradient(x: np.ndarray) -> np.ndarray:
        alpha = x[sl["alpha"]]
        g = np.zeros(n)
        g[sl["u"]]     = _obj_scale * (x[sl["u"]] - u_clean)
        g[sl["alpha"]] = _obj_scale * reg_alpha * (alpha - alpha_prior_arr)
        if Lap_alpha is not None:
            g[sl["alpha"]] += _obj_scale * h1_alpha * (Lap_alpha @ alpha)
        return g

    # ------------------------------------------------------------------
    # Equality constraints: h(x) = 0,  shape (n_eq,) with n_eq = d + 4m
    # ------------------------------------------------------------------
    n_eq = d + 4 * m

    def eq_constraints(x: np.ndarray) -> np.ndarray:
        u     = x[sl["u"]]
        qx    = x[sl["qx"]]
        qy    = x[sl["qy"]]
        r     = x[sl["r"]]
        delta = x[sl["delta"]]
        theta = x[sl["theta"]]
        c = np.cos(theta)
        s = np.sin(theta)

        # Kx/Ky are ±1 — replace sparse mat-vecs with gather-subtract
        # (improvement 3).  Saves 4 CSR mat-vecs per constraint eval.
        Kxu = u[_kx_fwd] - u
        Kyu = u[_ky_fwd] - u

        if A is None:
            h1 = (u - f) + (qx[_kxt_adj] - qx) + (qy[_kyt_adj] - qy)
        else:
            h1 = A.T @ (A @ u - f) + Kxt @ qx + Kyt @ qy
        h2x = Kxu - r * c
        h2y = Kyu - r * s
        h3x = qx - delta * c
        h3y = qy - delta * s

        return np.concatenate([h1, h2x, h2y, h3x, h3y])

    def eq_jacobian(x: np.ndarray) -> np.ndarray:
        _fill_eq_jac_variable(
            _eq_jac_buf, x[sl["theta"]], x[sl["r"]], x[sl["delta"]],
            _O4, _O5, _O7, _O8, _O10, _O11, _O13, _O14,
        )
        # Clip h3 θ-Jacobian to [−exp(α[b(i)]), exp(α[b(i)])] — prevents
        # blow-up when δ > exp(α) (H constraint infeasible). No-op when δ ≤ exp(α).
        # Improvement 1: skip exp+clip entirely when H is feasible at this iterate.
        # Improvement 2: use shared exp cache when clipping is actually needed.
        if float(x[sl["delta"]].max()) > np.exp(float(x[sl["alpha"]].min())):
            exp_alpha_px = _get_exp_alpha_px(x)
            np.clip(_eq_jac_buf[_O11:_O11 + m], -exp_alpha_px, exp_alpha_px,
                    out=_eq_jac_buf[_O11:_O11 + m])
            np.clip(_eq_jac_buf[_O14:_O14 + m], -exp_alpha_px, exp_alpha_px,
                    out=_eq_jac_buf[_O14:_O14 + m])
        return _eq_jac_buf

    # ------------------------------------------------------------------
    # Complementarity G(x) = r ≥ 0
    # ------------------------------------------------------------------
    def comp_G(x: np.ndarray) -> np.ndarray:
        return x[sl["r"]]

    def comp_G_jacobian(_x: np.ndarray) -> np.ndarray:
        return _G_jac_const   # constant ∂G/∂r = I_m; pre-allocated at construction

    # ------------------------------------------------------------------
    # Complementarity H(x) = exp(α[b(i)]) − δ_i ≥ 0
    # ------------------------------------------------------------------
    def comp_H(x: np.ndarray) -> np.ndarray:
        np.subtract(_get_exp_alpha_px(x), x[sl["delta"]], out=_H_val_buf)
        return _H_val_buf

    def comp_H_jacobian(x: np.ndarray) -> np.ndarray:
        _H_jac_buf[m:] = _get_exp_alpha_px(x)   # copy cached exp into jac buf
        return _H_jac_buf   # first m entries (-1s) are constant, filled at construction

    s_G_pair, s_H_pair = _compute_pair_rescale(
        pair_rescale, comp_G, comp_H,
        comp_G_jacobian, comp_H_jacobian,
        (pat["G_rows"], pat["G_cols"]),
        (pat["H_rows"], pat["H_cols"]),
        x0, m, n,
    )

    problem = pympcc.MPCCProblem(
        n=n,
        n_comp=m,
        x0=x0,
        xl=xl,
        xu=xu,
        objective=objective,
        gradient=gradient,
        n_eq=n_eq,
        eq_constraints=eq_constraints,
        eq_jacobian=eq_jacobian,
        eq_jacobian_sparsity=(pat["eq_rows"], pat["eq_cols"]),
        comp_G=comp_G,
        comp_G_jacobian=comp_G_jacobian,
        comp_G_jacobian_sparsity=(pat["G_rows"], pat["G_cols"]),
        comp_H=comp_H,
        comp_H_jacobian=comp_H_jacobian,
        comp_H_jacobian_sparsity=(pat["H_rows"], pat["H_cols"]),
        comp_G_scale=s_G_pair,
        comp_H_scale=s_H_pair,
        lagrangian_hessian=hess_fn,
        lagrangian_hessian_sparsity=hess_sp,
        lagrangian_hessian_slack=hess_fn_slack,
        lagrangian_hessian_slack_sparsity=hess_sp_slack,
    )
    # When warm_start=True, attach the complementarity residual at x0 as the
    # recommended epsilon_0 for pympcc.solve.  Using this value places the
    # first outer subproblem right at the warm-start feasibility boundary,
    # avoiding the large-epsilon excursion that wastes IPOPT iterations.
    # Access via:  epsilon_0 = getattr(problem, 'suggested_epsilon_0', 0.5)
    if warm_start:
        problem.suggested_epsilon_0 = _ws_epsilon_0

    # Expose internals so a custom linear_solver_fn can introspect the block
    # structure without re-deriving anything.  All read-only.
    problem._tv_mpcc_meta = {
        "N": N,
        "d": d,
        "m": m,
        "p": p,
        "grid_M": grid_M,
        "A": A,
        "Kx": Kx,
        "Ky": Ky,
        "slices": sl,
        "sparsity": pat,
        "pixel_to_block": pixel_to_block,
        "n_eq": n_eq,
        "h1_alpha": h1_alpha,
        "Lap_alpha": Lap_alpha,
    }
    return problem


def build_tv_mcp(*args, **kwargs) -> pympcc.MPCCProblem:
    """Build the TV bilevel problem in MCP form (variable-paired complementarity).

    Identical to :func:`build_tv_mpcc` except the complementarity block is
    declared via ``pympcc.MPCCProblem.comp_var_pairs_bulk`` (vectorised bulk
    form):

        x[r_i] >= 0  ⊥  H_i(x) = exp(α[b(i)]) − δ_i  >= 0,   i = 0, …, m−1.

    The G-side identity at the ``r`` block is derived from ``var_idxs`` by
    pympcc.  The H Jacobian sparsity is interleaved per row: each row i has
    nonzeros at (i, δ_start+i) and (i, α_start+b(i)), matching the vectorised
    ``h_bulk_jac_fn``.  No per-pixel Python loop at construction time.

    Forwards every argument to :func:`build_tv_mpcc` and reuses its
    objective, gradient, equality block, optional Lagrangian Hessian, pair
    rescaling, warm-start metadata, and ``_tv_mpcc_meta`` dict.
    """
    base = build_tv_mpcc(*args, **kwargs)
    meta = base._tv_mpcc_meta
    sl = meta["slices"]
    m = meta["m"]
    pixel_to_block = meta["pixel_to_block"]
    r_start     = sl["r"].start
    delta_start = sl["delta"].start
    alpha_start = sl["alpha"].start

    # G_i = r_i,  H_i = exp(α[b(i)]) − δ_i.
    # Bulk form: var_idxs selects the r variables for the G side; the H
    # Jacobian sparsity is interleaved — row i contributes nonzeros at
    # (i, δ_start+i) with value −1 and (i, α_start+b(i)) with value exp(α_{b(i)}).
    var_idxs = np.arange(r_start, r_start + m, dtype=np.intp)

    H_rows = np.repeat(np.arange(m, dtype=np.intp), 2)
    H_cols = np.empty(2 * m, dtype=np.intp)
    H_cols[0::2] = delta_start + np.arange(m, dtype=np.intp)
    H_cols[1::2] = alpha_start + pixel_to_block.astype(np.intp)

    _H_val_buf = np.empty(m)
    _H_jac_buf = np.empty(2 * m)
    _H_jac_buf[0::2] = -1.0   # ∂H/∂δ (constant)

    def h_bulk_fn(x, _sl=sl["alpha"], _sl_d=sl["delta"], _p2b=pixel_to_block, _out=_H_val_buf):
        np.exp(x[_sl][_p2b], out=_out)
        np.subtract(_out, x[_sl_d], out=_out)
        return _out

    def h_bulk_jac_fn(x, _start=alpha_start, _p2b=pixel_to_block, _out=_H_jac_buf):
        np.exp(x[_start + _p2b], out=_out[1::2])
        return _out

    problem = pympcc.MPCCProblem(
        n=base.n,
        n_comp=m,
        x0=base.x0.copy(),
        xl=base.xl.copy(),
        xu=base.xu.copy(),
        objective=base.objective,
        gradient=base.gradient,
        n_eq=base.n_eq,
        eq_constraints=base.eq_constraints,
        eq_jacobian=base.eq_jacobian,
        eq_jacobian_sparsity=base.eq_jacobian_sparsity,
        comp_var_pairs_bulk=(var_idxs, h_bulk_fn, h_bulk_jac_fn, (H_rows, H_cols)),
        lagrangian_hessian=base.lagrangian_hessian,
        lagrangian_hessian_sparsity=base.lagrangian_hessian_sparsity,
        lagrangian_hessian_slack=base.lagrangian_hessian_slack,
        lagrangian_hessian_slack_sparsity=base.lagrangian_hessian_slack_sparsity,
    )

    # _apply_var_pairs_bulk clamps xl[r] to 0, but every pympcc strategy
    # already adds G_i(x) >= 0 as an explicit NLP inequality constraint.
    # Keeping xl[r]=0 creates a redundant active constraint at r_i=0
    # (LICQ failure), which degrades IPOPT conditioning and triggers
    # restoration-based rollbacks.  Restore the unconstrained bound that
    # build_tv_mpcc uses.
    problem.xl[sl["r"]] = base.xl[sl["r"]]   # = -inf

    # Carry over per-pair rescaling and warm-start metadata.
    if base.comp_G_scale is not None:
        problem.comp_G_scale = base.comp_G_scale
    if base.comp_H_scale is not None:
        problem.comp_H_scale = base.comp_H_scale
    if hasattr(base, "suggested_epsilon_0"):
        problem.suggested_epsilon_0 = base.suggested_epsilon_0
    problem._tv_mpcc_meta = base._tv_mpcc_meta
    return problem


# ---------------------------------------------------------------------------
# Dataset helpers
# ---------------------------------------------------------------------------

def _make_slices_dataset(K: int, d: int, m: int, p: int):
    """Return (slices_list, sl_alpha) for a K-image dataset problem.

    ``slices_list[k]`` is a dict of slices into the full variable vector x
    for image k.  ``sl_alpha`` is the shared slice for all K images.
    """
    block_size = d + 5 * m
    slices = []
    for k in range(K):
        off = k * block_size
        slices.append({
            "u":     slice(off,             off + d),
            "qx":    slice(off + d,         off + d + m),
            "qy":    slice(off + d + m,     off + d + 2 * m),
            "r":     slice(off + d + 2 * m, off + d + 3 * m),
            "delta": slice(off + d + 3 * m, off + d + 4 * m),
            "theta": slice(off + d + 4 * m, off + d + 5 * m),
        })
    alpha_start = K * block_size
    return slices, slice(alpha_start, alpha_start + p)


def _make_sparsity_dataset(Kx, Ky, K: int, d: int, m: int, p: int,
                           pixel_to_block: np.ndarray) -> dict:
    """Pre-compute COO sparsity patterns for the dataset TV-MPCC (K images, shared α).

    The equality Jacobian is block-diagonal (α does not appear in h1–h3).
    The H Jacobian δ-columns shift per image; the α-columns are constant
    (all K images point to the same shared α block).
    """
    block_size = d + 5 * m
    n_eq_1     = d + 4 * m
    alpha_start = K * block_size

    # ------------------------------------------------------------------
    # Build reference single-image sparsity patterns (image k=0, offset=0)
    # ------------------------------------------------------------------
    Kxt    = Kx.T.tocoo()
    Kyt    = Ky.T.tocoo()
    Kx_coo = Kx.tocoo()
    Ky_coo = Ky.tocoo()

    # Row offsets for the 5 equality constraint groups
    r_h1  = 0
    r_h2x = d
    r_h2y = d + m
    r_h3x = d + 2 * m
    r_h3y = d + 3 * m

    # h1 ∂/∂u = I_d  (denoising)
    rows_h1_u = np.arange(d)
    cols_h1_u = np.arange(d)          # u starts at 0 for image k=0
    vals_h1_u_base = np.ones(d)

    rows_h1_qx = Kxt.row + r_h1;  cols_h1_qx = Kxt.col + d
    rows_h1_qy = Kyt.row + r_h1;  cols_h1_qy = Kyt.col + d + m
    vals_h1_qx_base = Kxt.data.copy()
    vals_h1_qy_base = Kyt.data.copy()

    rows_h2x_u = Kx_coo.row + r_h2x; cols_h2x_u = Kx_coo.col
    vals_h2x_u_base = Kx_coo.data.copy()
    rows_h2x_r,  cols_h2x_r  = _diag_coo(m, r_h2x, d + 2 * m)
    rows_h2x_th, cols_h2x_th = _diag_coo(m, r_h2x, d + 4 * m)

    rows_h2y_u = Ky_coo.row + r_h2y; cols_h2y_u = Ky_coo.col
    vals_h2y_u_base = Ky_coo.data.copy()
    rows_h2y_r,  cols_h2y_r  = _diag_coo(m, r_h2y, d + 2 * m)
    rows_h2y_th, cols_h2y_th = _diag_coo(m, r_h2y, d + 4 * m)

    rows_h3x_qx, cols_h3x_qx = _diag_coo(m, r_h3x, d)
    rows_h3x_d,  cols_h3x_d  = _diag_coo(m, r_h3x, d + 3 * m)
    rows_h3x_th, cols_h3x_th = _diag_coo(m, r_h3x, d + 4 * m)

    rows_h3y_qy, cols_h3y_qy = _diag_coo(m, r_h3y, d + m)
    rows_h3y_d,  cols_h3y_d  = _diag_coo(m, r_h3y, d + 3 * m)
    rows_h3y_th, cols_h3y_th = _diag_coo(m, r_h3y, d + 4 * m)

    eq_rows_ref = np.concatenate([
        rows_h1_u,   rows_h1_qx,  rows_h1_qy,
        rows_h2x_u,  rows_h2x_r,  rows_h2x_th,
        rows_h2y_u,  rows_h2y_r,  rows_h2y_th,
        rows_h3x_qx, rows_h3x_d,  rows_h3x_th,
        rows_h3y_qy, rows_h3y_d,  rows_h3y_th,
    ])
    eq_cols_ref = np.concatenate([
        cols_h1_u,   cols_h1_qx,  cols_h1_qy,
        cols_h2x_u,  cols_h2x_r,  cols_h2x_th,
        cols_h2y_u,  cols_h2y_r,  cols_h2y_th,
        cols_h3x_qx, cols_h3x_d,  cols_h3x_th,
        cols_h3y_qy, cols_h3y_d,  cols_h3y_th,
    ])

    # Reference G and H-delta sparsity (image k=0, row offset=0)
    G_rows_ref, G_cols_ref = _diag_coo(m, 0, d + 2 * m)    # ∂G/∂r
    H_rows_delta_ref = np.arange(m)
    H_cols_delta_ref = np.arange(d + 3 * m, d + 4 * m)     # ∂H/∂δ

    # ------------------------------------------------------------------
    # Tile across K images
    # ------------------------------------------------------------------
    eq_rows_full = np.concatenate([eq_rows_ref + k * n_eq_1    for k in range(K)])
    eq_cols_full = np.concatenate([eq_cols_ref + k * block_size for k in range(K)])

    G_rows_full = np.concatenate([G_rows_ref + k * m          for k in range(K)])
    G_cols_full = np.concatenate([G_cols_ref + k * block_size  for k in range(K)])

    # H: δ-columns shift per image; α-columns are constant (shared α)
    H_rows_full = np.concatenate(
        [H_rows_delta_ref + k * m for k in range(K)]   # δ part
      + [H_rows_delta_ref + k * m for k in range(K)]   # α part (same row indices)
    )
    H_cols_full = np.concatenate(
        [H_cols_delta_ref + k * block_size for k in range(K)]  # δ cols shift
      + [alpha_start + pixel_to_block] * K                      # α cols constant
    )

    return dict(
        eq_rows=eq_rows_full.astype(np.int32),
        eq_cols=eq_cols_full.astype(np.int32),
        G_rows=G_rows_full.astype(np.int32),
        G_cols=G_cols_full.astype(np.int32),
        H_rows=H_rows_full.astype(np.int32),
        H_cols=H_cols_full.astype(np.int32),
        vals_h1_u_base=vals_h1_u_base,
        vals_h1_qx_base=vals_h1_qx_base,
        vals_h1_qy_base=vals_h1_qy_base,
        vals_h2x_u_base=vals_h2x_u_base,
        vals_h2y_u_base=vals_h2y_u_base,
        nnz_h1_u=len(rows_h1_u),
        nnz_h1_qx=len(rows_h1_qx),
        nnz_h1_qy=len(rows_h1_qy),
        nnz_h2x_u=len(rows_h2x_u),
        nnz_h2y_u=len(rows_h2y_u),
    )


def _eq_vals_dataset(x: np.ndarray, K: int, m: int,
                     slices: list, pat: dict) -> np.ndarray:
    """Assemble equality Jacobian values for K images (block-diagonal tiling)."""
    parts = []
    for k in range(K):
        sl_k    = slices[k]
        r_k     = x[sl_k["r"]]
        delta_k = x[sl_k["delta"]]
        theta_k = x[sl_k["theta"]]
        c = np.cos(theta_k)
        s = np.sin(theta_k)
        parts.append(np.concatenate([
            pat["vals_h1_u_base"],
            pat["vals_h1_qx_base"],
            pat["vals_h1_qy_base"],
            pat["vals_h2x_u_base"],
            -c,
            r_k * s,
            pat["vals_h2y_u_base"],
            -s,
            -r_k * c,
            np.ones(m),
            -c,
            delta_k * s,
            np.ones(m),
            -s,
            -delta_k * c,
        ]))
    return np.concatenate(parts)


def _make_lagrangian_hessian_dataset(K: int, d: int, m: int, p: int,
                                     reg_alpha: float, slices: list,
                                     sl_alpha: slice,
                                     pixel_to_block: np.ndarray):
    """Analytical Lagrangian Hessian for the dataset problem (scholtes/direct)."""
    n_eq_1      = d + 4 * m
    alpha_start = sl_alpha.start
    idx         = np.arange(m, dtype=np.intp)
    scale       = 1.0 / K

    u_starts     = [slices[k]["u"].start     for k in range(K)]
    r_starts     = [slices[k]["r"].start     for k in range(K)]
    delta_starts = [slices[k]["delta"].start for k in range(K)]
    theta_starts = [slices[k]["theta"].start for k in range(K)]

    hess_rows = np.concatenate([
        # Group 1: (u_{k,i}, u_{k,i}) — K*d diagonal entries
        *[np.arange(u_starts[k], u_starts[k] + d, dtype=np.intp) for k in range(K)],
        # Group 2: (θ_{k,i}, r_{k,i})
        *[(theta_starts[k] + idx).astype(np.intp) for k in range(K)],
        # Group 3: (θ_{k,i}, θ_{k,i})
        *[(theta_starts[k] + idx).astype(np.intp) for k in range(K)],
        # Group 4: (θ_{k,i}, δ_{k,i})
        *[(theta_starts[k] + idx).astype(np.intp) for k in range(K)],
        # Group 5: (δ_{k,i}, r_{k,i})
        *[(delta_starts[k] + idx).astype(np.intp) for k in range(K)],
        # Group 6: (α[b(i)], r_{k,i}) — same α rows for every k
        *[(alpha_start + pixel_to_block).astype(np.intp) for _ in range(K)],
        # Group 7: (α[b], α[b]) — shared, appears once
        (alpha_start + np.arange(p)).astype(np.intp),
    ])
    hess_cols = np.concatenate([
        *[np.arange(u_starts[k], u_starts[k] + d, dtype=np.intp) for k in range(K)],
        *[(r_starts[k]     + idx).astype(np.intp) for k in range(K)],
        *[(theta_starts[k] + idx).astype(np.intp) for k in range(K)],
        *[(delta_starts[k] + idx).astype(np.intp) for k in range(K)],
        *[(r_starts[k]     + idx).astype(np.intp) for k in range(K)],
        *[(r_starts[k]     + idx).astype(np.intp) for k in range(K)],
        (alpha_start + np.arange(p)).astype(np.intp),
    ])

    def lagrangian_hessian(x: np.ndarray, lagrange: np.ndarray,
                           obj_factor: float) -> np.ndarray:
        alpha        = x[sl_alpha]
        exp_alpha_px = np.exp(alpha[pixel_to_block])  # (m,), shared

        g1, g2, g3, g4, g5, g6 = [], [], [], [], [], []
        block_sum = np.zeros(p)

        for k in range(K):
            r_k     = x[slices[k]["r"]]
            delta_k = x[slices[k]["delta"]]
            theta_k = x[slices[k]["theta"]]
            c = np.cos(theta_k)
            s = np.sin(theta_k)

            base     = k * n_eq_1
            lam_h2x  = lagrange[base + d       : base + d + m]
            lam_h2y  = lagrange[base + d + m   : base + d + 2 * m]
            lam_h3x  = lagrange[base + d + 2*m : base + d + 3 * m]
            lam_h3y  = lagrange[base + d + 3*m : base + d + 4 * m]

            comp_off = K * n_eq_1
            lam_H    = lagrange[comp_off + K*m + k*m : comp_off + K*m + (k+1)*m]
            lam_GH   = (lagrange[comp_off + 2*K*m + k*m : comp_off + 2*K*m + (k+1)*m]
                        if len(lagrange) > comp_off + 2 * K * m else np.zeros(m))

            g1.append(np.full(d, obj_factor * scale))
            g2.append(lam_h2x * s - lam_h2y * c)
            g3.append(r_k * (lam_h2x * c + lam_h2y * s)
                      + delta_k * (lam_h3x * c + lam_h3y * s))
            g4.append(lam_h3x * s - lam_h3y * c)
            g5.append(-lam_GH)
            g6.append(lam_GH * exp_alpha_px)

            block_sum += np.bincount(pixel_to_block,
                                     weights=lam_H + lam_GH * r_k, minlength=p)

        g7 = obj_factor * scale * reg_alpha + np.exp(alpha) * block_sum

        return np.concatenate([*g1, *g2, *g3, *g4, *g5, *g6, g7])

    return lagrangian_hessian, (hess_rows, hess_cols)


def _make_lagrangian_hessian_slack_dataset(K: int, d: int, m: int, p: int,
                                           reg_alpha: float, slices: list,
                                           sl_alpha: slice, n: int,
                                           pixel_to_block: np.ndarray):
    """Analytical Lagrangian Hessian for the dataset problem (slack strategy).

    The lifted variable is z = [x(n) | s_G(K*m) | s_H(K*m)].
    """
    n_eq_1      = d + 4 * m
    alpha_start = sl_alpha.start
    sG_start    = n
    sH_start    = n + K * m
    idx         = np.arange(m, dtype=np.intp)
    idx_Km      = np.arange(K * m, dtype=np.intp)
    scale       = 1.0 / K

    u_starts     = [slices[k]["u"].start     for k in range(K)]
    r_starts     = [slices[k]["r"].start     for k in range(K)]
    delta_starts = [slices[k]["delta"].start for k in range(K)]
    theta_starts = [slices[k]["theta"].start for k in range(K)]

    hess_rows = np.concatenate([
        *[np.arange(u_starts[k], u_starts[k] + d, dtype=np.intp) for k in range(K)],
        *[(theta_starts[k] + idx).astype(np.intp) for k in range(K)],
        *[(theta_starts[k] + idx).astype(np.intp) for k in range(K)],
        *[(theta_starts[k] + idx).astype(np.intp) for k in range(K)],
        (alpha_start + np.arange(p)).astype(np.intp),       # Group 5: α diagonal
        sH_start + idx_Km,                                   # Group 6: (s_H, s_G)
    ])
    hess_cols = np.concatenate([
        *[np.arange(u_starts[k], u_starts[k] + d, dtype=np.intp) for k in range(K)],
        *[(r_starts[k]     + idx).astype(np.intp) for k in range(K)],
        *[(theta_starts[k] + idx).astype(np.intp) for k in range(K)],
        *[(delta_starts[k] + idx).astype(np.intp) for k in range(K)],
        (alpha_start + np.arange(p)).astype(np.intp),
        sG_start + idx_Km,
    ])

    def lagrangian_hessian_slack(z: np.ndarray, lagrange: np.ndarray,
                                 obj_factor: float) -> np.ndarray:
        x     = z[:n]
        alpha = x[sl_alpha]

        g1, g2, g3, g4 = [], [], [], []
        block_sum_HsH = np.zeros(p)

        for k in range(K):
            r_k     = x[slices[k]["r"]]
            delta_k = x[slices[k]["delta"]]
            theta_k = x[slices[k]["theta"]]
            c = np.cos(theta_k)
            s = np.sin(theta_k)

            base    = k * n_eq_1
            lam_h2x = lagrange[base + d       : base + d + m]
            lam_h2y = lagrange[base + d + m   : base + d + 2 * m]
            lam_h3x = lagrange[base + d + 2*m : base + d + 3 * m]
            lam_h3y = lagrange[base + d + 3*m : base + d + 4 * m]

            comp_off  = K * n_eq_1
            lam_HsH_k = lagrange[comp_off + K*m + k*m : comp_off + K*m + (k+1)*m]

            g1.append(np.full(d, obj_factor * scale))
            g2.append(lam_h2x * s - lam_h2y * c)
            g3.append(r_k * (lam_h2x * c + lam_h2y * s)
                      + delta_k * (lam_h3x * c + lam_h3y * s))
            g4.append(lam_h3x * s - lam_h3y * c)

            block_sum_HsH += np.bincount(pixel_to_block, weights=lam_HsH_k, minlength=p)

        comp_off  = K * n_eq_1
        lam_sGsH  = lagrange[comp_off + 2*K*m : comp_off + 3*K*m]

        g5 = obj_factor * scale * reg_alpha + np.exp(alpha) * block_sum_HsH
        g6 = lam_sGsH

        return np.concatenate([*g1, *g2, *g3, *g4, g5, g6])

    return lagrangian_hessian_slack, (hess_rows, hess_cols)


# ---------------------------------------------------------------------------
# Dataset public API
# ---------------------------------------------------------------------------

def build_tv_mpcc_dataset(
    F: np.ndarray,
    U_clean: np.ndarray,
    N: int,
    grid_M: int = 1,
    alpha0: np.ndarray | None = None,
    reg_alpha: float | str = 1e-3,
    alpha_prior: float | np.ndarray | None = None,
    use_analytical_hessian: bool = False,
    normalize_objective: bool = False,
    warm_start: bool = False,
    warm_start_iters: int = 200,
    warm_start_ipopt_options: dict | None = None,
    pair_rescale: str | bool = False,
) -> pympcc.MPCCProblem:
    """Build a TV-MPCC bilevel problem for a dataset of K image pairs.

    The hyperparameter vector α is **shared** across all K images.  Each image
    k has its own primal/dual variables (u_k, qx_k, qy_k, r_k, δ_k, θ_k), but
    the complementarity coupling ``H_k(x) = exp(α[b(i)]) − δ_{k,i}`` uses the
    same α for every image.

    Variable layout:
        x = [block_1 | block_2 | ... | block_K | α]
        block_k = [u_k(d) | qx_k(m) | qy_k(m) | r_k(m) | δ_k(m) | θ_k(m)]
        n = K*(d + 5m) + p,   d = m = N²,   p = grid_M²

    Objective (1/K-averaged to keep scale independent of K):
        J = (1/K) * Σ_k ½‖u_k − U_clean[k]‖² + (reg_α/2)‖α‖²

    Parameters
    ----------
    F:
        Observed (noisy) images, shape ``(K, N*N)``.  A single image of shape
        ``(N*N,)`` is automatically promoted to ``(1, N*N)``.
    U_clean:
        Ground-truth images, same shape as F.
    N:
        Image side length (images are N×N pixels).
    grid_M:
        Grid size for the α parameterization (p = grid_M²).  Default 1 gives
        a single global weight.
    alpha0:
        Initial shared hyperparameter vector of shape (p,).  Defaults to
        ``log(mean‖∇F‖)`` averaged across all K images.
    reg_alpha:
        L2 regularization weight on α.
    use_analytical_hessian:
        If True, supply exact analytical Lagrangian Hessians (supports both
        the scholtes/direct and slack strategies).  Default False uses
        L-BFGS approximation.
    normalize_objective:
        When ``True``, divide the per-image fitting term by ``d = N²`` so the
        objective is O(1) independent of image resolution.  See
        ``build_tv_mpcc`` for full details.
    warm_start:
        When ``True``, run a smooth TV NLP pre-solve independently for each
        image to warm-start ``u_k``, ``q_k``, and the shared ``alpha``.  The
        shared α is the geometric mean of the per-image TV weights returned by
        each NLP solve.  See ``build_tv_mpcc`` for full details.
    warm_start_iters:
        Maximum IPOPT iterations per image for the smooth TV NLP.  Default 200.
    warm_start_ipopt_options:
        Extra IPOPT options for the smooth TV NLP (e.g. MA57 settings).
        Passed identically to each per-image NLP solve.
    """
    F       = np.asarray(F,       dtype=float)
    U_clean = np.asarray(U_clean, dtype=float)
    if F.ndim == 1:
        F       = F[np.newaxis]
        U_clean = U_clean[np.newaxis]
    K = F.shape[0]
    if U_clean.shape[0] != K:
        raise ValueError(
            f"F has {K} images but U_clean has {U_clean.shape[0]}")

    p              = grid_M * grid_M
    pixel_to_block = _make_pixel_to_block(N, grid_M)

    d          = N * N
    m          = N * N
    block_size = d + 5 * m
    n          = K * block_size + p
    n_eq       = K * (d + 4 * m)

    # Resolve reg_alpha="auto" → mean σ_noise² across the K image pairs.
    # See build_tv_mpcc for the full derivation.
    if isinstance(reg_alpha, str):
        if reg_alpha != "auto":
            raise ValueError(f"reg_alpha string must be 'auto', got {reg_alpha!r}")
        reg_alpha = float(np.mean([np.var(F[k] - U_clean[k]) for k in range(K)]))
        print(f"  reg_alpha=auto → ⟨σ_noise²⟩ = {reg_alpha:.3e}  (mean over {K} pairs)")

    Kx  = make_diff_x(N)
    Ky  = make_diff_y(N)
    Kxt = Kx.T.tocsr()   # pre-computed: avoids rebuilding a new CSC matrix on every eq_constraints call
    Kyt = Ky.T.tocsr()

    slices, sl_alpha = _make_slices_dataset(K, d, m, p)
    pat = _make_sparsity_dataset(Kx, Ky, K, d, m, p, pixel_to_block)

    # ------------------------------------------------------------------
    # Pre-allocated hot-path buffers for the dataset variant.
    # Same layout as the single-image case; replicated K times.
    # ------------------------------------------------------------------
    _nnz_eq_1   = len(pat["eq_rows"]) // K     # nnz per image block
    _nnz_eq_tot = len(pat["eq_rows"])           # K * _nnz_eq_1
    _eq_jac_buf = np.empty(_nnz_eq_tot)

    # Single-image block offsets (same formula as build_tv_mpcc)
    _O0  = 0
    _O1  = _O0  + pat["nnz_h1_u"]
    _O2  = _O1  + pat["nnz_h1_qx"]
    _O3  = _O2  + pat["nnz_h1_qy"]
    _O4  = _O3  + pat["nnz_h2x_u"]
    _O5  = _O4  + m
    _O6  = _O5  + m
    _O7  = _O6  + pat["nnz_h2y_u"]
    _O8  = _O7  + m
    _O9  = _O8  + m
    _O10 = _O9  + m
    _O11 = _O10 + m
    _O12 = _O11 + m
    _O13 = _O12 + m
    _O14 = _O13 + m

    # Fill constant sections for all K image blocks at construction
    for _k in range(K):
        _base = _k * _nnz_eq_1
        _eq_jac_buf[_base + _O0 : _base + _O1] = pat["vals_h1_u_base"]
        _eq_jac_buf[_base + _O1 : _base + _O2] = pat["vals_h1_qx_base"]
        _eq_jac_buf[_base + _O2 : _base + _O3] = pat["vals_h1_qy_base"]
        _eq_jac_buf[_base + _O3 : _base + _O4] = pat["vals_h2x_u_base"]
        _eq_jac_buf[_base + _O6 : _base + _O7] = pat["vals_h2y_u_base"]
        _eq_jac_buf[_base + _O9  : _base + _O10] = 1.0
        _eq_jac_buf[_base + _O12 : _base + _O13] = 1.0

    # comp_G Jacobian — constant
    _G_jac_const = np.ones(K * m)

    # comp_H buffers
    _H_val_buf  = np.empty(K * m)
    _H_jac_buf  = np.empty(2 * K * m)
    _H_jac_buf[:K * m] = -1.0   # ∂H/∂δ block (constant)

    if use_analytical_hessian:
        hess_fn, hess_sp = _make_lagrangian_hessian_dataset(
            K, d, m, p, reg_alpha, slices, sl_alpha, pixel_to_block)
        hess_fn_slack, hess_sp_slack = _make_lagrangian_hessian_slack_dataset(
            K, d, m, p, reg_alpha, slices, sl_alpha, n, pixel_to_block)
    else:
        hess_fn = hess_sp = hess_fn_slack = hess_sp_slack = None

    scale = 1.0 / K

    # ------------------------------------------------------------------
    # Initial guess
    # Pass 1 — compute r0/theta0 for every image (used for cold start and
    # to derive the default alpha0 heuristic for the cold path).
    # ------------------------------------------------------------------
    r0_list, th0_list = [], []
    mean_r_sum = 0.0
    for k in range(K):
        Kxf = Kx @ F[k];  Kyf = Ky @ F[k]
        r0_k  = np.sqrt(Kxf**2 + Kyf**2)
        th0_k = np.arctan2(Kyf, Kxf)
        th0_k[r0_k < 1e-14] = 0.0
        mean_r_sum += float(np.mean(r0_k))
        r0_list.append(r0_k);  th0_list.append(th0_k)

    x0 = np.empty(n)

    if warm_start:
        # ------------------------------------------------------------------
        # Warm start: run a smooth TV NLP independently for each image.
        # The shared alpha is the geometric mean of per-image results.
        # ------------------------------------------------------------------
        log_alpha_sum = np.zeros(p)
        for k in range(K):
            u_ws, qx_ws, qy_ws, alpha_ws = _solve_smooth_tv_nlp(
                F[k], U_clean[k], Kx, Ky, d, m, p, pixel_to_block,
                max_iter=warm_start_iters,
                ipopt_options=warm_start_ipopt_options,
                label=f"image {k+1}/{K}",
            )
            Kxu = Kx @ u_ws;  Kyu = Ky @ u_ws
            r_ws     = np.sqrt(Kxu**2 + Kyu**2)
            delta_ws = np.sqrt(qx_ws**2 + qy_ws**2)
            # Primal angle — satisfies h2 exactly (see build_tv_mpcc warm path).
            theta_ws = np.arctan2(Kyu, Kxu)
            theta_ws[r_ws < 1e-14] = 0.0
            sl_k = slices[k]
            x0[sl_k["u"]]     = u_ws
            x0[sl_k["qx"]]    = qx_ws
            x0[sl_k["qy"]]    = qy_ws
            x0[sl_k["r"]]     = r_ws
            x0[sl_k["delta"]] = delta_ws
            x0[sl_k["theta"]] = theta_ws
            log_alpha_sum += np.log(np.maximum(alpha_ws, 1e-6))
        if alpha0 is None:
            # Geometric mean of per-image TV weights, converted to log space.
            # Also enforce H(x0) ≥ 0: alpha0[b] ≥ log(max delta across all images
            # in block b).  Needed because the anisotropic clipping does not
            # guarantee delta_i = ‖q_i‖₂ ≤ alpha_ws[b(i)].
            max_delta_per_block = np.zeros(p)
            for k in range(K):
                sl_k = slices[k]
                dw_k = np.sqrt(x0[sl_k["qx"]]**2 + x0[sl_k["qy"]]**2)
                np.maximum.at(max_delta_per_block, pixel_to_block, dw_k)
            log_alpha_mean = log_alpha_sum / K
            alpha_floor = np.maximum(np.exp(log_alpha_mean), max_delta_per_block)
            alpha0 = np.clip(np.log(np.maximum(alpha_floor, 1e-6)), -15.0, 15.0)
        x0[sl_alpha] = alpha0
    else:
        # ------------------------------------------------------------------
        # Cold start: u_k = f_k, q_k = 0, δ_k = 0; shared α₀ from mean grad.
        # ------------------------------------------------------------------
        if alpha0 is None:
            mean_r = mean_r_sum / K
            alpha0 = np.full(p, np.log(max(mean_r, 1e-6)))
        for k in range(K):
            sl_k = slices[k]
            x0[sl_k["u"]]     = F[k]
            x0[sl_k["qx"]]    = 0.0
            x0[sl_k["qy"]]    = 0.0
            x0[sl_k["r"]]     = r0_list[k]
            x0[sl_k["delta"]] = 0.0
            x0[sl_k["theta"]] = th0_list[k]
        x0[sl_alpha] = alpha0

    # ------------------------------------------------------------------
    # Variable bounds (per-image):
    #   u_k ∈ [0, 1]           — image intensities (data is normalised).
    #   θ_k ∈ [−π, π]          — natural angle range for polar decomp.
    #   δ_k ≥ 0
    #   α  ∈ [−15, 15]         — prevents exp(α) overflow.
    # ------------------------------------------------------------------
    xl = np.full(n, -np.inf)
    xu = np.full(n,  np.inf)
    for k in range(K):
        xl[slices[k]["delta"]] = 0.0
    xl[sl_alpha] = -15.0
    xu[sl_alpha] =  15.0

    # ------------------------------------------------------------------
    # Resolve α-prior centre (see build_tv_mpcc for the rationale).
    #   alpha_prior=None + warm_start → use alpha0 (warm-start log α)
    #   alpha_prior=None + cold start → zeros (legacy)
    #   scalar / array                → as documented in build_tv_mpcc
    # ------------------------------------------------------------------
    if alpha_prior is None:
        alpha_prior_arr = alpha0.copy() if warm_start else np.zeros(p)
    elif np.ndim(alpha_prior) == 0:
        alpha_prior_arr = np.full(p, float(alpha_prior))
    else:
        alpha_prior_arr = np.asarray(alpha_prior, dtype=float).reshape(p)

    # ------------------------------------------------------------------
    # Objective: (1/K) * Σ_k ½‖u_k − U_clean[k]‖² + (reg_α/2)‖α − α_prior‖²
    # (optionally further normalised per pixel)
    # ------------------------------------------------------------------
    _obj_scale = scale / d if normalize_objective else scale

    def objective(x: np.ndarray) -> float:
        da    = x[sl_alpha] - alpha_prior_arr
        obj   = 0.5 * reg_alpha * np.dot(da, da)
        for k in range(K):
            u_k  = x[slices[k]["u"]]
            obj += 0.5 * np.dot(u_k - U_clean[k], u_k - U_clean[k])
        return _obj_scale * obj

    def gradient(x: np.ndarray) -> np.ndarray:
        g           = np.zeros(n)
        g[sl_alpha] = _obj_scale * reg_alpha * (x[sl_alpha] - alpha_prior_arr)
        for k in range(K):
            sl_u        = slices[k]["u"]
            g[sl_u]     = _obj_scale * (x[sl_u] - U_clean[k])
        return g

    # ------------------------------------------------------------------
    # Equality constraints: K independent image blocks
    # ------------------------------------------------------------------
    def eq_constraints(x: np.ndarray) -> np.ndarray:
        blocks = []
        for k in range(K):
            sl_k    = slices[k]
            u_k     = x[sl_k["u"]]
            qx_k    = x[sl_k["qx"]]
            qy_k    = x[sl_k["qy"]]
            r_k     = x[sl_k["r"]]
            delta_k = x[sl_k["delta"]]
            theta_k = x[sl_k["theta"]]
            c = np.cos(theta_k)
            s = np.sin(theta_k)
            blocks.extend([
                (u_k - F[k]) + Kxt @ qx_k + Kyt @ qy_k,
                Kx @ u_k - r_k * c,
                Ky @ u_k - r_k * s,
                qx_k - delta_k * c,
                qy_k - delta_k * s,
            ])
        return np.concatenate(blocks)

    def eq_jacobian(x: np.ndarray) -> np.ndarray:
        exp_alpha_px = np.exp(x[sl_alpha][pixel_to_block])
        for k in range(K):
            sl_k    = slices[k]
            r_k     = x[sl_k["r"]]
            delta_k = x[sl_k["delta"]]
            theta_k = x[sl_k["theta"]]
            base    = k * _nnz_eq_1
            buf     = _eq_jac_buf[base:]   # view into k-th block (offsets relative)
            np.cos(theta_k, out=buf[_O4:_O5])
            np.multiply(r_k, buf[_O4:_O5], out=buf[_O8:_O9])
            np.negative(buf[_O4:_O5], out=buf[_O4:_O5])
            np.negative(buf[_O8:_O9], out=buf[_O8:_O9])
            np.sin(theta_k, out=buf[_O7:_O8])
            np.multiply(r_k, buf[_O7:_O8], out=buf[_O5:_O6])
            np.negative(buf[_O7:_O8], out=buf[_O7:_O8])
            buf[_O10:_O11] = buf[_O4:_O5]
            np.multiply(delta_k, buf[_O7:_O8], out=buf[_O11:_O12])
            np.negative(buf[_O11:_O12], out=buf[_O11:_O12])
            buf[_O13:_O14] = buf[_O7:_O8]
            np.multiply(delta_k, buf[_O4:_O5], out=buf[_O14:_O14 + m])
            # Clip h3 θ-Jacobian to [−exp(α[b(i)]), exp(α[b(i)])] — prevents
            # blow-up when δ > exp(α) (H constraint infeasible). No-op when δ ≤ exp(α).
            np.clip(buf[_O11:_O12], -exp_alpha_px, exp_alpha_px, out=buf[_O11:_O12])
            np.clip(buf[_O14:_O14 + m], -exp_alpha_px, exp_alpha_px, out=buf[_O14:_O14 + m])
        return _eq_jac_buf

    # ------------------------------------------------------------------
    # Complementarity G(x) = concat(r_k) ≥ 0
    # ------------------------------------------------------------------
    def comp_G(x: np.ndarray) -> np.ndarray:
        return np.concatenate([x[slices[k]["r"]] for k in range(K)])

    def comp_G_jacobian(_x: np.ndarray) -> np.ndarray:
        return _G_jac_const   # constant; pre-allocated at construction

    # ------------------------------------------------------------------
    # Complementarity H(x) = concat(exp(α[b(i)]) − δ_{k,i}) ≥ 0
    # ------------------------------------------------------------------
    def comp_H(x: np.ndarray) -> np.ndarray:
        exp_alpha_px = np.exp(x[sl_alpha][pixel_to_block])   # (m,), shared
        for k in range(K):
            np.subtract(exp_alpha_px, x[slices[k]["delta"]],
                        out=_H_val_buf[k * m : (k + 1) * m])
        return _H_val_buf

    def comp_H_jacobian(x: np.ndarray) -> np.ndarray:
        np.exp(x[sl_alpha][pixel_to_block], out=_H_jac_buf[K * m : K * m + m])
        for k in range(1, K):
            _H_jac_buf[K * m + k * m : K * m + (k + 1) * m] = _H_jac_buf[K * m : K * m + m]
        return _H_jac_buf

    s_G_pair, s_H_pair = _compute_pair_rescale(
        pair_rescale, comp_G, comp_H,
        comp_G_jacobian, comp_H_jacobian,
        (pat["G_rows"], pat["G_cols"]),
        (pat["H_rows"], pat["H_cols"]),
        x0, K * m, n,
    )

    return pympcc.MPCCProblem(
        n=n,
        n_comp=K * m,
        x0=x0,
        xl=xl,
        xu=xu,
        objective=objective,
        gradient=gradient,
        n_eq=n_eq,
        eq_constraints=eq_constraints,
        eq_jacobian=eq_jacobian,
        eq_jacobian_sparsity=(pat["eq_rows"], pat["eq_cols"]),
        comp_G=comp_G,
        comp_G_jacobian=comp_G_jacobian,
        comp_G_jacobian_sparsity=(pat["G_rows"], pat["G_cols"]),
        comp_H=comp_H,
        comp_H_jacobian=comp_H_jacobian,
        comp_H_jacobian_sparsity=(pat["H_rows"], pat["H_cols"]),
        comp_G_scale=s_G_pair,
        comp_H_scale=s_H_pair,
        lagrangian_hessian=hess_fn,
        lagrangian_hessian_sparsity=hess_sp,
        lagrangian_hessian_slack=hess_fn_slack,
        lagrangian_hessian_slack_sparsity=hess_sp_slack,
    )
