"""
Ctypes wrapper for the HSL MA97 multi-threaded sparse symmetric solver.

MA97 is the modern multifrontal LDL^T (with pivoting for symmetric indefinite)
successor to MA57.  The factor and solve phases are OpenMP-parallel and
exploit BLAS3.  Honours ``OMP_NUM_THREADS``; setting it to 1 disables
parallelism.

Usage
-----
>>> solver = MA97Solver(lib_path)
>>> solver.analyze_coord(n, irn0, jcn0)   # 0-based COO row/col indices
>>> solver.factorize(a, matrix_type=4)    # 4 = real symmetric indefinite
>>> x = solver.solve(rhs)
>>> neg = solver.neg_eigs                  # info.num_neg
"""
from __future__ import annotations

import ctypes
from ctypes import (
    POINTER,
    Structure,
    byref,
    c_char_p,
    c_double,
    c_int,
    c_long,
    c_void_p,
)

import numpy as np

_ip = POINTER(c_int)
_dp = POINTER(c_double)

_DEFAULT_LIB = (
    "/Users/davidvillacis/src/hsl/hsl_ma97-2.8.1/src/.libs/libhsl_ma97.dylib"
)

# Matrix types per HSL_MA97 user guide.
MATRIX_REAL_SPD = 3       # symmetric positive (semi-)definite
MATRIX_REAL_INDEF = 4     # symmetric indefinite


class _Ma97ControlD(Structure):
    """C struct ``ma97_control_d`` from ``hsl_ma97d.h``.

    Field order and types must mirror the header exactly; natural alignment
    is used (``ctypes`` default).
    """
    _fields_ = [
        ("f_arrays", c_int),
        ("action", c_int),
        ("nemin", c_int),
        ("multiplier", c_double),
        ("ordering", c_int),
        ("print_level", c_int),
        ("scaling", c_int),
        ("small", c_double),
        ("u", c_double),
        ("unit_diagnostics", c_int),
        ("unit_error", c_int),
        ("unit_warning", c_int),
        ("factor_min", c_long),
        ("solve_blas3", c_int),
        ("solve_min", c_long),
        ("solve_mf", c_int),
        ("consist_tol", c_double),
        ("ispare", c_int * 5),
        ("rspare", c_double * 10),
    ]


class _Ma97InfoD(Structure):
    _fields_ = [
        ("flag", c_int),
        ("flag68", c_int),
        ("flag77", c_int),
        ("matrix_dup", c_int),
        ("matrix_rank", c_int),
        ("matrix_outrange", c_int),
        ("matrix_missing_diag", c_int),
        ("maxdepth", c_int),
        ("maxfront", c_int),
        ("num_delay", c_int),
        ("num_factor", c_long),
        ("num_flops", c_long),
        ("num_neg", c_int),
        ("num_sup", c_int),
        ("num_two", c_int),
        ("ordering", c_int),
        ("stat", c_int),
        ("maxsupernode", c_int),
        ("ispare", c_int * 4),
        ("rspare", c_double * 10),
    ]


class MA97Solver:
    """Symmetric indefinite sparse solver via HSL MA97.

    Parameters
    ----------
    lib_path
        Path to ``libhsl_ma97.dylib`` (or ``.so``).
    ordering
        ``control.ordering`` — 1 = AMD, 3 = METIS, 5 = automatic (default).
        With the fakemetis shim that ships in this build, METIS falls back
        to AMD; supply a real METIS via ``DYLD_LIBRARY_PATH`` if the choice
        matters.
    scaling
        ``control.scaling`` — 0 = none, 1 = MC64, 2 = MC77.
    """

    def __init__(
        self,
        lib_path: str = _DEFAULT_LIB,
        *,
        ordering: int | None = None,
        scaling: int | None = None,
    ):
        self._lib = ctypes.CDLL(lib_path)

        self._default = self._lib.ma97_default_control_d
        self._default.argtypes = [POINTER(_Ma97ControlD)]
        self._default.restype = None

        self._analyse_coord = self._lib.ma97_analyse_coord_d
        self._analyse_coord.argtypes = [
            c_int, c_int, _ip, _ip, _dp,
            POINTER(c_void_p), POINTER(_Ma97ControlD),
            POINTER(_Ma97InfoD), _ip,
        ]
        self._analyse_coord.restype = None

        self._factor = self._lib.ma97_factor_d
        self._factor.argtypes = [
            c_int, _ip, _ip, _dp,
            POINTER(c_void_p), POINTER(c_void_p),
            POINTER(_Ma97ControlD), POINTER(_Ma97InfoD), _dp,
        ]
        self._factor.restype = None

        self._solve = self._lib.ma97_solve_d
        self._solve.argtypes = [
            c_int, c_int, _dp, c_int,
            POINTER(c_void_p), POINTER(c_void_p),
            POINTER(_Ma97ControlD), POINTER(_Ma97InfoD),
        ]
        self._solve.restype = None

        self._finalise = self._lib.ma97_finalise_d
        self._finalise.argtypes = [POINTER(c_void_p), POINTER(c_void_p)]
        self._finalise.restype = None

        self._control = _Ma97ControlD()
        self._info = _Ma97InfoD()
        self._default(byref(self._control))

        # 0-based indexing: pass IPOPT's indices verbatim.
        self._control.f_arrays = 0
        # Silence diagnostics.
        self._control.print_level = -1
        self._control.unit_diagnostics = -1
        self._control.unit_error = -1
        self._control.unit_warning = -1

        if ordering is not None:
            self._control.ordering = int(ordering)
        if scaling is not None:
            self._control.scaling = int(scaling)

        self._akeep = c_void_p(0)
        self._fkeep = c_void_p(0)

        self._n = 0
        self._ne = 0
        self._matrix_type = MATRIX_REAL_INDEF
        self._row = None   # held to keep memory alive
        self._col = None
        self._analyzed = False
        self._factored = False

    # ------------------------------------------------------------------

    def analyze_coord(self, n: int, irn0: np.ndarray, jcn0: np.ndarray) -> None:
        """Symbolic analysis from 0-based COO indices.

        Stores ``irn0`` / ``jcn0`` so the same arrays can be referenced by
        the Fortran side during ``factor`` (it requires ne, row, col in the
        same order as analyse).
        """
        irn0 = np.ascontiguousarray(irn0, dtype=np.int32)
        jcn0 = np.ascontiguousarray(jcn0, dtype=np.int32)
        if irn0.shape != jcn0.shape:
            raise ValueError("irn and jcn must have matching shapes")
        self._n = int(n)
        self._ne = int(irn0.size)
        self._row = irn0
        self._col = jcn0

        # Free any previous akeep before re-analysing.
        if self._akeep.value:
            self._finalise(byref(self._akeep), byref(self._fkeep))
            self._akeep = c_void_p(0)
            self._fkeep = c_void_p(0)

        self._analyse_coord(
            self._n,
            self._ne,
            self._row.ctypes.data_as(_ip),
            self._col.ctypes.data_as(_ip),
            None,                          # val (NULL — values not yet known)
            byref(self._akeep),
            byref(self._control),
            byref(self._info),
            None,                          # order (NULL — use control.ordering)
        )
        if self._info.flag < 0:
            raise RuntimeError(
                f"MA97 analyse failed: info.flag = {self._info.flag}"
            )
        self._analyzed = True
        self._factored = False

    def factorize(self, a: np.ndarray, matrix_type: int = MATRIX_REAL_INDEF) -> None:
        if not self._analyzed:
            raise RuntimeError("Must call analyze_coord() before factorize()")
        if a.size != self._ne:
            raise ValueError(f"Expected {self._ne} values, got {a.size}")
        a_buf = np.ascontiguousarray(a, dtype=np.float64)
        self._matrix_type = int(matrix_type)

        # Free any prior fkeep so MA97 can produce a fresh one.
        # ma97_factor_d takes &fkeep and will allocate; calling it twice
        # without finalising leaks. Free here, then re-factor.
        if self._fkeep.value:
            # Free fkeep but keep akeep — symbolic factor stays valid.
            self._lib.ma97_free_fkeep_d(byref(self._fkeep))
            self._fkeep = c_void_p(0)

        self._factor(
            self._matrix_type,
            self._row.ctypes.data_as(_ip),
            self._col.ctypes.data_as(_ip),
            a_buf.ctypes.data_as(_dp),
            byref(self._akeep),
            byref(self._fkeep),
            byref(self._control),
            byref(self._info),
            None,    # scale (NULL — auto if scaling != 0)
        )
        if self._info.flag < 0:
            raise RuntimeError(
                f"MA97 factor failed: info.flag = {self._info.flag}"
            )
        self._factored = True

    def solve(self, rhs: np.ndarray, job: int = 0) -> np.ndarray:
        """Solve ``A x = rhs``.  ``job=0`` means full solve.

        ``rhs`` may be 1-D (single RHS) or 2-D (n × nrhs, Fortran-contiguous).
        Returns the solution; the input is not modified.
        """
        if not self._factored:
            raise RuntimeError("Must call factorize() before solve()")

        if rhs.ndim == 1:
            nrhs = 1
            x = np.array(rhs, dtype=np.float64, copy=True, order="F").reshape(
                self._n, 1, order="F"
            )
        else:
            nrhs = int(rhs.shape[1])
            x = np.array(rhs, dtype=np.float64, copy=True, order="F")

        ldx = self._n
        self._solve(
            int(job),
            nrhs,
            x.ctypes.data_as(_dp),
            ldx,
            byref(self._akeep),
            byref(self._fkeep),
            byref(self._control),
            byref(self._info),
        )
        if self._info.flag < 0:
            raise RuntimeError(
                f"MA97 solve failed: info.flag = {self._info.flag}"
            )
        return x.ravel() if rhs.ndim == 1 else x

    # ------------------------------------------------------------------

    @property
    def neg_eigs(self) -> int:
        return int(self._info.num_neg) if self._factored else 0

    @property
    def rank(self) -> int:
        return int(self._info.matrix_rank) if self._factored else 0

    @property
    def num_flops(self) -> int:
        return int(self._info.num_flops) if self._factored else 0

    def __del__(self):
        try:
            if self._akeep.value or self._fkeep.value:
                self._finalise(byref(self._akeep), byref(self._fkeep))
        except Exception:
            pass
