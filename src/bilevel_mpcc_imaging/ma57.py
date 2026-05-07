"""
Ctypes wrapper for the HSL MA57 symmetric indefinite sparse solver.

MA57 uses multifrontal factorization (LDL^T with pivoting) for symmetric
indefinite matrices.  It reports exact inertia after factorization, which
is critical for IPOPT's inertia correction.

Usage
-----
>>> solver = MA57Solver(lib_path)
>>> solver.analyze(n, irn, jcn)          # symbolic — call once per sparsity pattern
>>> solver.factorize(a)                  # numerical — call per iteration
>>> x = solver.solve(rhs)               # solve Ax = b
>>> neg = solver.neg_eigs               # number of negative eigenvalues
"""
from __future__ import annotations

import ctypes
from ctypes import (
    POINTER,
    byref,
    c_double,
    c_int,
)

import numpy as np
import scipy.sparse as sp

# Fortran integer and double pointer types
_ip = POINTER(c_int)
_dp = POINTER(c_double)

_DEFAULT_LIB = "/Users/davidvillacis/src/hsl/hsl_ma57-5.3.2/src/.libs/libhsl_ma57.dylib"


def _csc_to_lower_coo_1based(A: sp.spmatrix):
    """Convert a symmetric sparse matrix to lower-triangle COO with 1-based indices.

    Parameters
    ----------
    A : sparse matrix
        Must be square and symmetric.  Only the lower triangle (including
        diagonal) is extracted.

    Returns
    -------
    irn, jcn : ndarray of int32
        1-based row and column indices of the lower triangle.
    a : ndarray of float64
        Corresponding values.
    """
    A_coo = sp.tril(A).tocoo()
    irn = (A_coo.row + 1).astype(np.int32)
    jcn = (A_coo.col + 1).astype(np.int32)
    a = A_coo.data.astype(np.float64)
    return irn, jcn, a


class MA57Solver:
    """Symmetric indefinite sparse solver via HSL MA57 (Fortran 77 interface).

    The workflow mirrors the Fortran calling sequence:

    1. ``analyze(n, irn, jcn)`` — symbolic factorization (once per pattern)
    2. ``factorize(a)`` — numerical factorization (once per matrix)
    3. ``solve(rhs)`` — triangular solve (once per RHS)

    After ``factorize``, ``neg_eigs`` gives the number of negative eigenvalues
    (from ``INFO(24)``), which IPOPT needs for inertia correction.

    Parameters
    ----------
    lib_path : str
        Path to the MA57 shared library (.dylib / .so).
    """

    def __init__(
        self,
        lib_path: str = _DEFAULT_LIB,
        icntl_overrides: dict[int, int] | None = None,
        cntl_overrides: dict[int, float] | None = None,
    ):
        self._lib = ctypes.CDLL(lib_path)

        # Bind Fortran 77 entry points — double-precision variants (d suffix)
        self._ma57i = self._lib.ma57id_
        self._ma57a = self._lib.ma57ad_
        self._ma57b = self._lib.ma57bd_
        self._ma57c = self._lib.ma57cd_

        # Control arrays (persist across calls)
        self._cntl = np.zeros(5, dtype=np.float64)
        self._icntl = np.zeros(20, dtype=np.int32)
        self._info = np.zeros(40, dtype=np.int32)
        self._rinfo = np.zeros(20, dtype=np.float64)

        # Initialize defaults
        self._ma57i(
            self._cntl.ctypes.data_as(_dp),
            self._icntl.ctypes.data_as(_ip),
        )

        # Suppress printing (ICNTL(5) = 0: no messages)
        self._icntl[4] = 0   # ICNTL(5) — print level

        # User overrides — keys are 1-based ICNTL/CNTL indices.
        if icntl_overrides:
            for k, v in icntl_overrides.items():
                self._icntl[k - 1] = int(v)
        if cntl_overrides:
            for k, v in cntl_overrides.items():
                self._cntl[k - 1] = float(v)

        # State
        self._n = 0
        self._ne = 0
        self._analyzed = False
        self._factored = False

        # Buffers allocated after analyze/factorize
        self._keep = None
        self._fact = None
        self._ifact = None
        self._irn = None
        self._jcn = None

    # ------------------------------------------------------------------
    # Symbolic analysis
    # ------------------------------------------------------------------

    def analyze(self, n: int, irn: np.ndarray, jcn: np.ndarray):
        """Perform symbolic analysis of the sparsity pattern.

        Parameters
        ----------
        n : int
            Matrix dimension.
        irn, jcn : ndarray of int32
            1-based row/column indices (lower triangle, length NE).
        """
        ne = len(irn)
        self._n = n
        self._ne = ne

        # Store pattern (MA57 may modify these, so copy)
        self._irn = np.array(irn, dtype=np.int32, copy=True)
        self._jcn = np.array(jcn, dtype=np.int32, copy=True)

        # LKEEP = 5*N + NE + max(N, NE) + 42
        lkeep = 5 * n + ne + max(n, ne) + 42
        self._keep = np.zeros(lkeep, dtype=np.int32)
        iwork = np.zeros(5 * n, dtype=np.int32)

        _n = c_int(n)
        _ne = c_int(ne)
        _lkeep = c_int(lkeep)

        self._ma57a(
            byref(_n),
            byref(_ne),
            self._irn.ctypes.data_as(_ip),
            self._jcn.ctypes.data_as(_ip),
            byref(_lkeep),
            self._keep.ctypes.data_as(_ip),
            iwork.ctypes.data_as(_ip),
            self._icntl.ctypes.data_as(_ip),
            self._info.ctypes.data_as(_ip),
            self._rinfo.ctypes.data_as(_dp),
        )

        if self._info[0] < 0:
            raise RuntimeError(
                f"MA57 analyze failed: INFO(1) = {self._info[0]}"
            )

        # Allocate factor storage with 2x safety margin
        lfact = int(2.0 * self._info[8])    # INFO(9) = min LFACT
        lifact = int(2.0 * self._info[9])   # INFO(10) = min LIFACT
        self._fact = np.zeros(lfact, dtype=np.float64)
        self._ifact = np.zeros(lifact, dtype=np.int32)
        self._lfact = lfact
        self._lifact = lifact

        self._analyzed = True
        self._factored = False

    # ------------------------------------------------------------------
    # Numerical factorization
    # ------------------------------------------------------------------

    def factorize(self, a: np.ndarray):
        """Perform numerical factorization with the given values.

        Parameters
        ----------
        a : ndarray of float64
            Matrix values corresponding to the (irn, jcn) pattern from
            ``analyze``.  Length must equal NE.
        """
        if not self._analyzed:
            raise RuntimeError("Must call analyze() before factorize()")
        if len(a) != self._ne:
            raise ValueError(
                f"Expected {self._ne} values, got {len(a)}"
            )

        a_buf = np.array(a, dtype=np.float64, copy=True)
        iwork = np.zeros(self._n, dtype=np.int32)

        _n = c_int(self._n)
        _ne = c_int(self._ne)
        _lfact = c_int(self._lfact)
        _lifact = c_int(self._lifact)
        _lkeep = c_int(len(self._keep))

        self._ma57b(
            byref(_n),
            byref(_ne),
            a_buf.ctypes.data_as(_dp),
            self._fact.ctypes.data_as(_dp),
            byref(_lfact),
            self._ifact.ctypes.data_as(_ip),
            byref(_lifact),
            byref(_lkeep),
            self._keep.ctypes.data_as(_ip),
            iwork.ctypes.data_as(_ip),
            self._icntl.ctypes.data_as(_ip),
            self._cntl.ctypes.data_as(_dp),
            self._info.ctypes.data_as(_ip),
            self._rinfo.ctypes.data_as(_dp),
        )

        if self._info[0] == -3:
            # Insufficient FACT/IFACT space — reallocate and retry
            self._lfact = int(2.0 * self._info[16])   # INFO(17) = needed LFACT
            self._lifact = int(2.0 * self._info[17])   # INFO(18) = needed LIFACT
            self._fact = np.zeros(self._lfact, dtype=np.float64)
            self._ifact = np.zeros(self._lifact, dtype=np.int32)

            _lfact = c_int(self._lfact)
            _lifact = c_int(self._lifact)
            a_buf = np.array(a, dtype=np.float64, copy=True)

            self._ma57b(
                byref(_n),
                byref(_ne),
                a_buf.ctypes.data_as(_dp),
                self._fact.ctypes.data_as(_dp),
                byref(_lfact),
                self._ifact.ctypes.data_as(_ip),
                byref(_lifact),
                byref(_lkeep),
                self._keep.ctypes.data_as(_ip),
                iwork.ctypes.data_as(_ip),
                self._icntl.ctypes.data_as(_ip),
                self._cntl.ctypes.data_as(_dp),
                self._info.ctypes.data_as(_ip),
                self._rinfo.ctypes.data_as(_dp),
            )

        if self._info[0] < 0:
            raise RuntimeError(
                f"MA57 factorize failed: INFO(1) = {self._info[0]}"
            )

        self._factored = True

    # ------------------------------------------------------------------
    # Solve
    # ------------------------------------------------------------------

    def solve(self, rhs: np.ndarray) -> np.ndarray:
        """Solve Ax = b using the stored factorization.

        Parameters
        ----------
        rhs : ndarray
            Right-hand side vector(s).  Shape ``(n,)`` for a single RHS or
            ``(n, nrhs)`` for multiple RHS (column-major / Fortran order).

        Returns
        -------
        x : ndarray
            Solution vector(s), same shape as ``rhs``.
        """
        if not self._factored:
            raise RuntimeError("Must call factorize() before solve()")

        if rhs.ndim == 1:
            nrhs = 1
            rhs_buf = rhs.astype(np.float64, copy=True).reshape(self._n, 1,
                                                                  order='F')
        else:
            nrhs = rhs.shape[1]
            rhs_buf = np.array(rhs, dtype=np.float64, copy=True, order='F')

        lrhs = self._n
        lwork = self._n * nrhs
        work = np.zeros((self._n, nrhs), dtype=np.float64, order='F')
        iwork = np.zeros(self._n, dtype=np.int32)

        _job = c_int(1)       # JOB=1: solve Ax=b
        _n = c_int(self._n)
        _lfact = c_int(self._lfact)
        _lifact = c_int(self._lifact)
        _nrhs = c_int(nrhs)
        _lrhs = c_int(lrhs)
        _lwork = c_int(lwork)

        self._ma57c(
            byref(_job),
            byref(_n),
            self._fact.ctypes.data_as(_dp),
            byref(_lfact),
            self._ifact.ctypes.data_as(_ip),
            byref(_lifact),
            byref(_nrhs),
            rhs_buf.ctypes.data_as(_dp),
            byref(_lrhs),
            work.ctypes.data_as(_dp),
            byref(_lwork),
            iwork.ctypes.data_as(_ip),
            self._icntl.ctypes.data_as(_ip),
            self._info.ctypes.data_as(_ip),
        )

        if self._info[0] < 0:
            raise RuntimeError(
                f"MA57 solve failed: INFO(1) = {self._info[0]}"
            )

        if nrhs == 1:
            return rhs_buf.ravel()
        return rhs_buf

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def neg_eigs(self) -> int:
        """Number of negative eigenvalues (from INFO(24) after factorize)."""
        if not self._factored:
            return 0
        return int(self._info[23])   # INFO(24), 0-indexed → [23]

    @property
    def rank(self) -> int:
        """Matrix rank (from INFO(25) after factorize)."""
        if not self._factored:
            return 0
        return int(self._info[24])   # INFO(25)

    # ------------------------------------------------------------------
    # Convenience: analyze + factorize + solve from scipy sparse
    # ------------------------------------------------------------------

    def analyze_from_sparse(self, A: sp.spmatrix):
        """Run symbolic analysis from a scipy sparse matrix."""
        irn, jcn, _ = _csc_to_lower_coo_1based(A)
        self.analyze(A.shape[0], irn, jcn)

    def factorize_from_sparse(self, A: sp.spmatrix):
        """Run numerical factorization from a scipy sparse matrix.

        If ``analyze`` has not been called, calls ``analyze_from_sparse`` first.
        """
        irn, jcn, a = _csc_to_lower_coo_1based(A)
        if not self._analyzed:
            self.analyze(A.shape[0], irn, jcn)
        self.factorize(a)

    def solve_sparse(self, A: sp.spmatrix, b: np.ndarray) -> np.ndarray:
        """One-shot: analyze + factorize + solve."""
        self.factorize_from_sparse(A)
        return self.solve(b)
