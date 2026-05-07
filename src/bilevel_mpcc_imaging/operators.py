"""2D image operators with periodic boundary conditions.

For an N×N image flattened in row-major (C) order, pixel (i, j) maps to index i*N + j.

K_x  computes the horizontal finite difference: (K_x u)_{i,j} = u_{i,(j+1)%N} - u_{i,j}
K_y  computes the vertical   finite difference: (K_y u)_{i,j} = u_{(i+1)%N,j} - u_{i,j}
A    computes the Gaussian blur (separable, periodic BC).

All operators are returned as scipy CSR sparse matrices of shape (N*N, N*N).
"""

import numpy as np
import scipy.sparse as sp


def make_diff_x(N: int) -> sp.csr_matrix:
    """Horizontal finite difference on N×N image (periodic BC).

    Returns a CSR matrix of shape (N*N, N*N) such that
    (K_x @ u.ravel())_{i*N+j} = u[i, (j+1)%N] - u[i, j].
    """
    d = N * N
    idx = np.arange(d)
    i_arr, j_arr = divmod(idx, N)
    col_right = i_arr * N + (j_arr + 1) % N
    rows = np.concatenate([idx, idx])
    cols = np.concatenate([col_right, idx])
    vals = np.concatenate([np.ones(d), -np.ones(d)])
    return sp.csr_matrix((vals, (rows, cols)), shape=(d, d))


def make_diff_y(N: int) -> sp.csr_matrix:
    """Vertical finite difference on N×N image (periodic BC).

    Returns a CSR matrix of shape (N*N, N*N) such that
    (K_y @ u.ravel())_{i*N+j} = u[(i+1)%N, j] - u[i, j].
    """
    d = N * N
    idx = np.arange(d)
    i_arr, j_arr = divmod(idx, N)
    col_down = ((i_arr + 1) % N) * N + j_arr
    rows = np.concatenate([idx, idx])
    cols = np.concatenate([col_down, idx])
    vals = np.concatenate([np.ones(d), -np.ones(d)])
    return sp.csr_matrix((vals, (rows, cols)), shape=(d, d))


def make_gaussian_blur(N: int, sigma_blur: float, truncate: float = 3.0) -> sp.csr_matrix:
    """Gaussian blur on N×N image (separable, periodic BC).

    Returns a CSR matrix A of shape (N*N, N*N) such that ``A @ u.ravel()``
    is the blurred image.  The blur is separable: ``A = kron(Bv, I_N) @ kron(I_N, Bh)``
    where ``Bh`` (``Bv``) is the 1-D horizontal (vertical) convolution matrix,
    both of shape (N, N) with periodic boundary conditions.

    Parameters
    ----------
    N:
        Image side length.
    sigma_blur:
        Gaussian standard deviation in pixels.
    truncate:
        Kernel half-width in units of sigma_blur (default 3.0, giving radius
        ``k = round(truncate * sigma_blur)`` pixels).
    """
    k = int(truncate * sigma_blur + 0.5)

    # 1-D normalised Gaussian kernel of length 2k+1
    coords = np.arange(-k, k + 1, dtype=float)
    kernel = np.exp(-0.5 * (coords / sigma_blur) ** 2)
    kernel /= kernel.sum()

    # Build an (N×N) 1-D circular-convolution matrix for a single axis.
    # Row i is the kernel centred at i (periodic wrap).
    rows_1d = np.repeat(np.arange(N), len(kernel))
    cols_1d = np.concatenate([(np.arange(N)[:, None] + coords[None, :]).astype(int) % N
                               for _ in [None]]).ravel()
    # Rebuild properly: each row i has kernel entries at (i + offset) % N
    offsets = np.arange(-k, k + 1)
    rows_1d = np.repeat(np.arange(N), len(offsets))
    cols_1d = (rows_1d + np.tile(offsets, N)) % N
    vals_1d = np.tile(kernel, N)
    B = sp.csr_matrix((vals_1d, (rows_1d, cols_1d)), shape=(N, N))

    # Separable 2-D blur: apply B horizontally then vertically via Kronecker products.
    I_N = sp.eye(N, format="csr")
    Bh = sp.kron(I_N, B, format="csr")   # horizontal: acts on each row independently
    Bv = sp.kron(B, I_N, format="csr")   # vertical:   acts on each column independently
    return (Bv @ Bh).tocsr()
