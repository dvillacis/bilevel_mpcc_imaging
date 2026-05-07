"""Single-image TV-MPCC denoising experiment.

Usage examples
--------------
# From a saved Dataset .npz (uses first image pair):
uv run python scripts/run_tv_denoising.py --dataset data/my_dataset.npz --N 64

# From a scikit-image benchmark image (generates noise on the fly):
uv run python scripts/run_tv_denoising.py --image camera --N 64 --sigma 0.1

# With spatial hyperparameter grid and warm start:
uv run python scripts/run_tv_denoising.py --image moon --N 128 --grid-M 8 \\
    --strategy slack --warm-start --out results/
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pympcc

import bilevel_mpcc_imaging as bmi


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Bilevel TV denoising (single image) via MPCC.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument(
        "--dataset", metavar="PATH",
        help="Path to a .npz Dataset file (uses the first image pair, ignores --sigma).",
    )
    src.add_argument(
        "--image", metavar="SOURCE",
        help=(
            "Scikit-image name ('camera', 'moon', …) or path to an image file. "
            "Noise is added at --sigma."
        ),
    )

    p.add_argument("--N",        type=int,   default=64,       help="Image side length (resizes to N×N).")
    p.add_argument("--sigma",    type=float, default=0.1,      help="Gaussian noise std (ignored when --dataset is used).")
    p.add_argument("--seed",     type=int,   default=42,       help="RNG seed for noise generation.")
    p.add_argument("--grid-M",   type=int,   default=1,        dest="grid_M", help="Spatial α grid size (p = grid_M²).")
    p.add_argument("--reg-alpha", type=float, default=1e-3, dest="reg_alpha",
                   help="Continuum L²(Ω) regularisation weight on α(x). With the "
                        "default normalisations on, the discrete objective is "
                        "(1/(2d))‖u−u_c‖² + (reg_α/(2p))‖α‖², a quadrature of the "
                        "continuum problem on Ω=[0,1]². reg_α is then mesh-"
                        "independent across N and grid_M.")
    p.add_argument("--no-normalize", action="store_false", dest="normalize",
                   help="Disable objective normalization by d=N² (breaks mesh-"
                        "independence — pair with --no-normalize-alpha-reg).")
    p.add_argument("--no-normalize-alpha-reg", action="store_false", dest="normalize_alpha_reg",
                   help="Disable dividing reg_alpha by p=grid_M² (breaks mesh-"
                        "independence — pair with --no-normalize).")
    p.add_argument(
        "--strategy",
        default="scholtes",
        choices=["scholtes", "slack", "smoothing", "lin_fukushima", "direct", "augmented_lagrangian"],
        help="MPCC reformulation strategy.",
    )
    p.add_argument("--epsilon-0", default="auto",   dest="epsilon_0",  help="Initial relaxation ε₀ (iterative strategies).")
    p.add_argument("--reduction",  type=float, default=0.1,   help="ε reduction factor per outer iteration.")
    p.add_argument("--max-outer",  type=int,   default=20,    dest="max_outer",  help="Maximum outer iterations.")
    p.add_argument("--max-inner",  type=int,   default=3000,   dest="max_inner",  help="IPOPT max iterations per NLP solve.")
    p.add_argument("--comp-tol",   type=float, default=1e-5,  dest="comp_tol",
                   help="Early-terminate continuation when comp_residual ≤ "
                        "comp_tol.  Default: no early stop (runs to "
                        "epsilon_min or max_outer).")
    p.add_argument("--warm-start", action="store_true", dest="warm_start",
                   help="Run smooth TV NLP pre-solve for warm start.")
    p.add_argument("--safeguards", action="store_true", dest="safeguards",
                   help="Enable rollback / adaptive-ε / KKT-termination / quadratic "
                        "inner-tol safeguards in the MPCC continuation loop.")
    p.add_argument("--inner-tol-mode", dest="inner_tol_mode",
                   choices=("linear", "quadratic", "matched"), default="matched",
                   help="Inner IPOPT tolerance schedule.  'linear' (pympcc "
                        "default): max(user_tol, 0.01·ε).  'quadratic' "
                        "(Leyffer; implied by --safeguards): max(user_tol, "
                        "ε^1.5).  'matched': max(inner_tol_floor, factor·ε) — "
                        "drops the user_tol floor so IPOPT stops chasing "
                        "precision the relaxation can't deliver.  When set, "
                        "overrides the value picked by --safeguards.")
    p.add_argument("--cleanup", action=argparse.BooleanOptionalAction, default=None,
                   help="Run (--cleanup) or suppress (--no-cleanup) the "
                        "post-continuation active-set polish NLP.  Default: "
                        "auto-enabled by --safeguards, off otherwise.")
    p.add_argument("--presolve", action="store_true", dest="presolve",
                   help="Enable pympcc's presolve pass (pinned-variable "
                        "elimination + dead-pair pruning) before the first "
                        "inner solve.  Opt-in; no-op when nothing to eliminate.")
    p.add_argument("--pair-rescale", dest="pair_rescale",
                   choices=("none", "magnitude", "geomean", "jacobian"),
                   default="magnitude",
                   help="Per-pair diagonal rescaling of (G, H) at problem build "
                        "time so the relaxed product is uniformly conditioned "
                        "across pairs.  Default: none.")
    p.add_argument("--out", metavar="DIR", default=None,
                   help="Directory to save plot and result .npz.")
    p.set_defaults(normalize=True, normalize_alpha_reg=True)
    p.add_argument("--no-plot",    action="store_true",        dest="no_plot",    help="Skip saving the reconstruction figure.")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args = _parse()
    rng = np.random.default_rng(args.seed)

    # ------------------------------------------------------------------
    # Load or generate image pair
    # ------------------------------------------------------------------
    if args.dataset:
        ds = bmi.Dataset.load(args.dataset)
        u_clean = ds.U_clean[0]
        f       = ds.F[0]
        N       = ds.N
        if args.N != 64 and args.N != N:
            print(f"[warn] --N={args.N} ignored: dataset has N={N}")
        N = ds.N
    else:
        N       = args.N
        u_clean = bmi.load_image(args.image, size=N)
        f       = bmi.add_noise(u_clean, args.sigma, rng=rng)

    # ------------------------------------------------------------------
    # Regularisation scaling
    # ------------------------------------------------------------------
    d   = N * N
    p   = args.grid_M ** 2
    reg_alpha           = args.reg_alpha
    normalize_alpha_reg = args.normalize_alpha_reg

    effective_reg = reg_alpha / p if normalize_alpha_reg else reg_alpha
    print(f"Building TV-MPCC  N={N}  grid_M={args.grid_M}  p={p}  "
          f"strategy={args.strategy}")
    print(f"  reg_alpha={reg_alpha:.3e}  normalize_obj={args.normalize}  "
          f"normalize_alpha_reg={normalize_alpha_reg}  "
          f"effective per-block reg={effective_reg:.3e}")
    t0 = time.perf_counter()

    # IPOPT options for both the warm-start NLP and the MPCC solve.
    # The same MA57 config is reused for the warm-start so it doesn't
    # silently fall back to MUMPS, which is far slower at N ≥ 128.
    ipopt_opts = {
        "max_iter": args.max_inner,
        "hsllib": "/Users/davidvillacis/src/hsl/hsl_ma57-5.3.2/src/.libs/libhsl_ma57.dylib",
        # "hsllib": "/Users/davidvillacis/.local/hsl-ma97-omp-fakemetis-o2-ldsrkserial/lib/libhsl_ma97.dylib",
        "linear_solver": "ma57",
        "ma57_pre_alloc": 40.0,
        "print_timing_statistics": "yes",  # TEMP: diagnose IPOPT C-level time
        "output_file": "ipopt_timing.log",
        "file_print_level": 4,
    }
    warm_start_ipopt_opts = {
        "hsllib": ipopt_opts["hsllib"],
        "linear_solver": ipopt_opts["linear_solver"],
        "tol": 1e-5,
        "max_iter": 300,
    }

    problem = bmi.build_tv_mpcc(
        f, u_clean, N,
        grid_M=args.grid_M,
        reg_alpha=reg_alpha,
        normalize_objective=args.normalize,
        normalize_alpha_reg=normalize_alpha_reg,
        warm_start=args.warm_start,
        warm_start_ipopt_options=warm_start_ipopt_opts,
        pair_rescale=args.pair_rescale
    )

    # Resolve ε₀:
    #   "auto" → pass through to pympcc (resolves max|G·H|(x₀) at solve time;
    #            this works correctly with warm-started x₀ as well).
    #   numeric → user override.
    # We deliberately do not consult problem.suggested_epsilon_0 here:
    # build_tv_mpcc hardcodes it to 0.5 in warm_start_mode="alpha_only",
    # which masks pympcc's auto-resolve and is no better than the cold
    # default — see _maybe_resolve_auto_epsilon_0 in pympcc/_base.py.
    eps0 = args.epsilon_0 if args.epsilon_0 == "auto" else float(args.epsilon_0)

    # ------------------------------------------------------------------
    # Solve
    # ------------------------------------------------------------------
    strategy_opts: dict = {}
    if args.strategy != "direct":
        strategy_opts = {
            "epsilon_0": eps0,
            "reduction": args.reduction,
            "max_iter":  args.max_outer,
        }
        if args.comp_tol is not None:
            strategy_opts["comp_tol"] = args.comp_tol
        if args.safeguards:
            strategy_opts["safeguards"] = "all"
        if args.inner_tol_mode is not None:
            strategy_opts["inner_tol_mode"] = args.inner_tol_mode
        if args.cleanup is not None:
            strategy_opts["cleanup"] = args.cleanup  # True or explicit False

    if args.presolve:
        from pympcc import presolve as _presolve_fn
        reduced, pmap = _presolve_fn(problem)
        if pmap.is_identity:
            print("  presolve: no-op (no pinned vars or dead comp pairs)")
        else:
            print(f"  presolve: n {pmap.n_orig} → {reduced.n}  "
                  f"(pinned {pmap.fixed_vars.size}); "
                  f"n_comp {pmap.n_comp_orig} → {reduced.n_comp} "
                  f"(pruned {pmap.n_comp_orig - pmap.keep_comp.size})")

    result = pympcc.solve(
        problem,
        strategy=args.strategy,
        ipopt_options=ipopt_opts,
        verbose=True,
        presolve=args.presolve,
        **strategy_opts,
    )
    elapsed = time.perf_counter() - t0

    # ------------------------------------------------------------------
    # Report
    # ------------------------------------------------------------------
    # d and p already defined above (regularisation section)
    u_star    = result.x[:d]
    alpha_star = result.x[d + 5 * d : d + 5 * d + p]

    from skimage.metrics import peak_signal_noise_ratio as psnr_fn
    psnr_noisy  = psnr_fn(u_clean, f,      data_range=1.0)
    psnr_recon  = psnr_fn(u_clean, u_star, data_range=1.0)
    Q_star     = float(np.exp(alpha_star).mean())

    print(f"\n{'─'*55}")
    print(f"  status        : {result.message}  (success={result.success})")
    print(f"  solve_time    : {elapsed:.1f} s")
    print(f"  comp_residual : {result.comp_residual:.2e}")
    kkt_str = (f"{result.kkt_residual:.2e}"
               if result.kkt_residual is not None else "n/a")
    print(f"  stationarity  : {result.stationarity}  (kkt_residual={kkt_str})")
    print(f"  PSNR noisy    : {psnr_noisy:.2f} dB")
    print(f"  PSNR recon    : {psnr_recon:.2f} dB  (+{psnr_recon-psnr_noisy:.2f} dB)")
    print(f"  Q(α*)         : {Q_star:.4f}  (mean of {p} block(s))")
    print(f"{'─'*55}")

    # ------------------------------------------------------------------
    # Save outputs
    # ------------------------------------------------------------------
    if args.out:
        out_dir = Path(args.out)
        out_dir.mkdir(parents=True, exist_ok=True)

        tag = f"N{N}_M{args.grid_M}_{args.strategy}"
        np.savez_compressed(
            out_dir / f"result_{tag}.npz",
            u_clean=u_clean, f=f, u_star=u_star,
            alpha_star=alpha_star,
            comp_residual=result.comp_residual,
        )
        print(f"Saved result → {out_dir}/result_{tag}.npz")

        if not args.no_plot:
            fig = bmi.plot_reconstruction(
                u_clean, f, u_star, N,
                alpha_star=(Q_star if p == 1 else None),
                alpha_grid=(np.exp(alpha_star).reshape(args.grid_M, args.grid_M)
                            if p > 1 else None),
                save_path=str(out_dir / f"recon_{tag}.png"),
            )
            import matplotlib.pyplot as plt
            plt.close(fig)
            print(f"Saved figure → {out_dir}/recon_{tag}.png")


if __name__ == "__main__":
    main()
