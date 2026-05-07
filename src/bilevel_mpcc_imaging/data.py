"""Synthetic image generation, real image loading, noise utilities, and Dataset."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


def make_test_image(N: int, kind: str = "squares") -> np.ndarray:
    """Generate a synthetic N×N test image, returned as a flat array of shape (N*N,).

    Parameters
    ----------
    N:
        Image size (N×N pixels). Values in [0, 1].
    kind:
        "squares" — two solid squares on a gray background.
        "gradient" — smooth horizontal gradient.
    """
    img = np.zeros((N, N))
    if kind == "squares":
        img[:] = 0.3
        q = N // 4
        img[q : 2 * q, q : 2 * q] = 0.9
        img[2 * q : 3 * q, 2 * q : 3 * q] = 0.1
    elif kind == "gradient":
        for j in range(N):
            img[:, j] = j / (N - 1)
    else:
        raise ValueError(f"Unknown kind: {kind!r}. Choose 'squares' or 'gradient'.")
    return img.ravel()


_SKIMAGE_SOURCES = {
    "camera", "astronaut", "chelsea", "coins", "moon",
    "horse", "clock", "coffee", "hubble_deep_field", "rocket",
}


def load_image(source: str | Path, size: int | None = None) -> np.ndarray:
    """Load a benchmark or file image, convert to grayscale, return flat array in [0, 1].

    The image is center-cropped to a square at its native resolution, then
    resized to ``size × size`` pixels using bicubic interpolation.

    Parameters
    ----------
    source:
        A named scikit-image dataset (``'camera'``, ``'astronaut'``,
        ``'chelsea'``, ``'coins'``, ``'moon'``, ``'horse'``, ``'clock'``,
        ``'coffee'``, ``'hubble_deep_field'``, ``'rocket'``), or a path to
        any image file (PNG, JPEG, TIFF, BMP, …).
    size:
        Output side length in pixels — the returned array has shape
        ``(size * size,)``.  When ``None``, the image is returned at its
        native (cropped) square resolution.

    Returns
    -------
    ndarray, shape (size*size,), dtype float64, values in [0, 1].

    Examples
    --------
    >>> u = load_image("camera", size=64)       # classic cameraman, 64×64
    >>> u = load_image("astronaut", size=32)    # 32×32, very fast
    >>> u = load_image("path/to/lena.png", size=128)
    """
    from scipy.ndimage import zoom

    if isinstance(source, str) and source in _SKIMAGE_SOURCES:
        import skimage.data as skdata
        arr = getattr(skdata, source)().astype(float)
    else:
        from PIL import Image
        img = Image.open(source)
        if img.mode != "L":
            img = img.convert("L")
        arr = np.asarray(img, dtype=float)

    # RGB → grayscale (luminance weights) if skimage returned a colour image
    if arr.ndim == 3:
        arr = 0.2989 * arr[..., 0] + 0.5870 * arr[..., 1] + 0.1140 * arr[..., 2]

    # Center-crop to square
    h, w = arr.shape
    s = min(h, w)
    arr = arr[(h - s) // 2 : (h - s) // 2 + s, (w - s) // 2 : (w - s) // 2 + s]

    # Resize to size×size
    if size is not None and size != s:
        arr = zoom(arr, size / s, order=3)
        arr = np.clip(arr, 0.0, 255.0)

    # Normalise to [0, 1]
    lo, hi = arr.min(), arr.max()
    arr = (arr - lo) / (hi - lo) if hi > lo else np.zeros_like(arr)

    return arr.ravel()


def add_blur(u: np.ndarray, A) -> np.ndarray:
    """Apply forward blur operator A to flat image u.

    Parameters
    ----------
    u:
        Clean image, flat array shape (d,).
    A:
        Blur operator, scipy sparse matrix of shape (d, d).
    """
    return np.asarray(A @ u, dtype=float)


def make_random_mask(N: int, ratio: float = 0.5, rng=None) -> np.ndarray:
    """Generate a random binary mask for inpainting.

    Parameters
    ----------
    N:
        Image side length (mask is N×N).
    ratio:
        Fraction of pixels to *remove* (set to 0).  ``ratio=0.5`` means
        50% of pixels are missing.
    rng:
        Optional numpy random Generator for reproducibility.

    Returns
    -------
    Flat array of shape (N*N,) with values 0 (missing) or 1 (observed).
    """
    if rng is None:
        rng = np.random.default_rng()
    mask = np.ones(N * N)
    n_remove = int(round(ratio * N * N))
    idx = rng.choice(N * N, size=n_remove, replace=False)
    mask[idx] = 0.0
    return mask


def make_block_mask(N: int, block_size: int = 8, ratio: float = 0.5,
                    rng=None) -> np.ndarray:
    """Generate a block-structured binary mask for inpainting.

    Removes rectangular blocks of size ``block_size × block_size`` until
    approximately ``ratio`` fraction of pixels are missing.

    Parameters
    ----------
    N:
        Image side length (mask is N×N).
    block_size:
        Side length of each removed block.
    ratio:
        Target fraction of pixels to remove.
    rng:
        Optional numpy random Generator for reproducibility.

    Returns
    -------
    Flat array of shape (N*N,) with values 0 (missing) or 1 (observed).
    """
    if rng is None:
        rng = np.random.default_rng()
    mask = np.ones((N, N))
    target_removed = int(round(ratio * N * N))
    removed = 0
    while removed < target_removed:
        r = rng.integers(0, N - block_size + 1) if block_size <= N else 0
        c = rng.integers(0, N - block_size + 1) if block_size <= N else 0
        bs = min(block_size, N)
        block = mask[r:r + bs, c:c + bs]
        removed += int(np.sum(block))  # count newly removed (currently 1s)
        block[:] = 0.0
    return mask.ravel()


def apply_mask(u: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Apply a binary mask to a flat image: observed pixels kept, missing set to 0.

    Parameters
    ----------
    u:
        Image, flat array shape (d,).
    mask:
        Binary mask, flat array shape (d,) with values 0 or 1.

    Returns
    -------
    Masked image: ``u * mask``.
    """
    return u * mask


def mask_to_operator(mask: np.ndarray):
    """Convert a flat binary mask to a sparse diagonal operator.

    Returns a scipy sparse diagonal matrix A = diag(mask) suitable for
    use as the forward operator in ``build_tv_mpcc(..., A=A)``.

    Parameters
    ----------
    mask:
        Flat array of shape (d,) with values 0 or 1.

    Returns
    -------
    scipy.sparse.dia_matrix of shape (d, d).
    """
    import scipy.sparse as sp
    return sp.diags(mask, format="csr")


def add_noise(u: np.ndarray, sigma: float, rng=None) -> np.ndarray:
    """Add i.i.d. Gaussian noise with standard deviation sigma.

    Parameters
    ----------
    u:
        Clean image, flat array shape (d,).
    sigma:
        Noise standard deviation.
    rng:
        Optional numpy random Generator for reproducibility.
    """
    if rng is None:
        rng = np.random.default_rng()
    return u + sigma * rng.standard_normal(u.shape)


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

@dataclass
class Dataset:
    """A collection of (corrupted, clean) image pairs for bilevel TV learning.

    Attributes
    ----------
    F:
        Corrupted (noisy / blurry) images, shape ``(K, N*N)``.
    U_clean:
        Ground-truth images, shape ``(K, N*N)``.
    N:
        Image side length (images are N×N pixels).

    Construction
    ------------
    Use one of the three classmethods rather than the constructor directly:

    * :meth:`from_noise`  — K noisy realisations of a single clean image.
    * :meth:`from_images` — one corrupted version per clean image in a list.
    * :meth:`from_pairs`  — explicit ``(f_k, u_clean_k)`` pairs; no generation.

    Persistence
    -----------
    :meth:`save` / :meth:`load` store the dataset as a ``.npz`` file so you
    generate once and reload for any number of solver runs.
    """

    F:       np.ndarray   # (K, N*N)
    U_clean: np.ndarray   # (K, N*N)
    N:       int

    # ------------------------------------------------------------------
    # Constructors
    # ------------------------------------------------------------------

    @classmethod
    def from_noise(
        cls,
        u_clean: np.ndarray,
        N: int,
        K: int = 5,
        sigma: float = 0.05,
        seed: int = 42,
    ) -> "Dataset":
        """Build K noisy realisations of one clean image.

        Each of the K images uses a distinct RNG derived from ``seed + k``,
        so the dataset is fully reproducible from (u_clean, K, sigma, seed).

        Parameters
        ----------
        u_clean:
            Ground-truth image, flat array of shape (N*N,).
        N:
            Image side length.
        K:
            Number of noisy copies to generate.
        sigma:
            Gaussian noise standard deviation.
        seed:
            Base integer seed; image k uses ``seed + k``.
        """
        F = np.stack([
            add_noise(u_clean, sigma, rng=np.random.default_rng(seed + k))
            for k in range(K)
        ])
        return cls(F=F, U_clean=np.tile(u_clean, (K, 1)), N=N)

    @classmethod
    def from_images(
        cls,
        u_cleans: list[np.ndarray],
        N: int,
        sigma: float = 0.05,
        seed: int = 42,
        A=None,
    ) -> "Dataset":
        """Corrupt each image in ``u_cleans`` once to form a K-image dataset.

        Parameters
        ----------
        u_cleans:
            List of K clean images, each a flat array of shape (N*N,).
        N:
            Image side length.
        sigma:
            Gaussian noise standard deviation added after any blur.
        seed:
            Base integer seed; image k uses ``seed + k``.
        A:
            Optional sparse blur operator (N*N × N*N).  When provided, each
            image is first blurred (``f = A @ u + noise``) before noise is
            added.  When ``None``, denoising only.
        """
        corrupted = []
        for k, u in enumerate(u_cleans):
            rng = np.random.default_rng(seed + k)
            base = add_blur(u, A) if A is not None else u
            corrupted.append(add_noise(base, sigma, rng=rng))
        F       = np.stack(corrupted)
        U_clean = np.stack(u_cleans)
        return cls(F=F, U_clean=U_clean, N=N)

    @classmethod
    def from_pairs(
        cls,
        pairs: list[tuple[np.ndarray, np.ndarray]],
        N: int,
    ) -> "Dataset":
        """Build a dataset from explicit (corrupted, clean) pairs.

        No generation is performed — the arrays are used as-is.

        Parameters
        ----------
        pairs:
            List of ``(f_k, u_clean_k)`` tuples, each a flat array of shape
            ``(N*N,)``.
        N:
            Image side length.
        """
        F       = np.stack([f   for f, _ in pairs])
        U_clean = np.stack([u   for _, u in pairs])
        return cls(F=F, U_clean=U_clean, N=N)

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: str | Path) -> None:
        """Save the dataset to a ``.npz`` file.

        Parameters
        ----------
        path:
            Destination file path.  A ``.npz`` extension is appended if absent.
        """
        path = Path(path)
        if path.suffix != ".npz":
            path = path.with_suffix(".npz")
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, F=self.F, U_clean=self.U_clean, N=np.array(self.N))
        print(f"Dataset saved to {path}  (K={self.K}, N={self.N})")

    @classmethod
    def load(cls, path: str | Path) -> "Dataset":
        """Load a dataset previously saved with :meth:`save`.

        Parameters
        ----------
        path:
            Path to a ``.npz`` file produced by :meth:`save`.
        """
        data = np.load(path)
        return cls(F=data["F"], U_clean=data["U_clean"], N=int(data["N"]))

    # ------------------------------------------------------------------
    # Convenience properties / methods
    # ------------------------------------------------------------------

    @property
    def K(self) -> int:
        """Number of image pairs in the dataset."""
        return self.F.shape[0]

    def summary(self) -> None:
        """Print per-image PSNR and dataset metadata."""
        print(f"Dataset: K={self.K}  N={self.N}  d={self.N*self.N}")
        for k in range(self.K):
            mse  = np.mean((self.F[k] - self.U_clean[k]) ** 2)
            psnr = 10 * np.log10(1.0 / mse) if mse > 0 else float("inf")
            print(f"  [{k}] PSNR(corrupted) = {psnr:.2f} dB")
