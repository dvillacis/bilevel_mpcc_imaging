"""Plotting utilities for TV-MPCC reconstruction experiments."""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from skimage.metrics import peak_signal_noise_ratio as _psnr
from skimage.metrics import structural_similarity as _ssim


def _metrics(u_ref: np.ndarray, u: np.ndarray) -> tuple[float, float]:
    """Return (PSNR, SSIM) of *u* against *u_ref*, both flat arrays in [0, 1]."""
    psnr = _psnr(u_ref, u, data_range=1.0)
    ssim = _ssim(u_ref, u, data_range=1.0)
    return psnr, ssim


def plot_reconstruction(
    u_clean: np.ndarray,
    u_corrupted: np.ndarray,
    u_star: np.ndarray,
    N: int,
    corrupted_label: str = "Noisy",
    alpha_star: float | None = None,
    alpha_grid: np.ndarray | None = None,
    save_path: str | None = None,
) -> plt.Figure:
    """Plot a reconstruction figure with PSNR and SSIM annotations.

    Parameters
    ----------
    u_clean:
        Ground-truth image, flat array of shape (N*N,) in [0, 1].
    u_corrupted:
        Observed (noisy / blurry) image, same shape.
    u_star:
        Reconstructed image from the bilevel solver, same shape.
    N:
        Image side length.
    corrupted_label:
        Label for the middle panel, e.g. ``"Noisy"`` or ``"Blurry+Noisy"``.
    alpha_star:
        Optimal hyperparameter value Q(α*) = exp(α*) to display in the
        reconstructed panel title.  Omitted when ``None``.
    alpha_grid:
        2-D array of shape (M, M) containing Q(α*) = exp(α*) for each block.
        When provided, a fifth panel is appended showing the spatial
        hyperparameter map.  Ignored when ``None``.
    save_path:
        If given, the figure is saved to this path at 150 dpi.

    Returns
    -------
    matplotlib Figure
    """
    psnr_c, ssim_c = _metrics(u_clean, u_corrupted)
    psnr_r, ssim_r = _metrics(u_clean, u_star)

    recon_title = "Reconstructed"
    if alpha_star is not None:
        recon_title += f"  [Q(α*)={alpha_star:.3f}]"

    titles = ["Clean", corrupted_label, recon_title]
    captions = [
        "",
        f"PSNR={psnr_c:.2f} dB   SSIM={ssim_c:.3f}",
        f"PSNR={psnr_r:.2f} dB   SSIM={ssim_r:.3f}",
    ]
    images = [u_clean, u_corrupted, u_star]

    diff = np.abs(u_star - u_clean)

    n_panels = 5 if alpha_grid is not None else 4
    fig_width = 3.5 * n_panels
    vmin, vmax = u_clean.min(), u_clean.max()
    fig, axes = plt.subplots(1, n_panels, figsize=(fig_width, 3.8))
    for ax, img, title, caption in zip(axes, images, titles, captions):
        ax.imshow(img.reshape(N, N), cmap="gray", vmin=vmin, vmax=vmax,
                  interpolation="nearest")
        ax.set_title(title, fontsize=9)
        ax.axis("off")
        if caption:
            ax.text(0.5, -0.04, caption, transform=ax.transAxes,
                    ha="center", va="top", fontsize=8)

    # Difference panel with colorbar
    im = axes[3].imshow(diff.reshape(N, N), cmap="hot", vmin=0,
                        vmax=diff.max(), interpolation="nearest")
    axes[3].set_title("|u* − u_clean|", fontsize=9)
    axes[3].axis("off")
    fig.colorbar(im, ax=axes[3], fraction=0.046, pad=0.04)

    # Spatial hyperparameter map (only when grid α is used)
    if alpha_grid is not None:
        im2 = axes[4].imshow(alpha_grid, cmap="viridis", interpolation="nearest")
        M = alpha_grid.shape[0]
        axes[4].set_title(f"Q(α*) map  ({M}×{M} blocks)", fontsize=9)
        axes[4].axis("off")
        fig.colorbar(im2, ax=axes[4], fraction=0.046, pad=0.04)

    fig.tight_layout()

    if save_path is not None:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Plot saved to {save_path}")

    return fig
