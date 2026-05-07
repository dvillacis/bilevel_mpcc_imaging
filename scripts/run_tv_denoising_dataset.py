"""Dataset TV-MPCC denoising experiment (shared α across K images).

Usage examples
--------------
# From a saved Dataset .npz:
uv run python scripts/run_tv_denoising_dataset.py --dataset data/my_dataset.npz

# Generate K noisy copies of a benchmark image:
uv run python scripts/run_tv_denoising_dataset.py --image camera --N 64 --K 5 --sigma 0.1

# With spatial α grid and warm start:
uv run python scripts/run_tv_denoising_dataset.py --image moon --N 128 --K 3 \\
    --grid-M 8 --strategy slack --warm-start --out results/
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
        description="Bilevel TV denoising (dataset, shared α) via MPCC.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument(
        "--dataset", metavar="PATH",
        help="Path to a .npz Dataset file produced by Dataset.save().",
    )
    src.add_argument(
        "--image", metavar="SOURCE",
        help=(
            "Scikit-image name ('camera', 'moon', …) or path to an image file. "
            "K noisy copies are generated at --sigma."
        ),
    )

    p.add_argument("--N",         type=int,   default=64,   help="Image side length (resizes to N×N).")
    p.add_argument("--K",         type=int,   default=5,    help="Number of image pairs (ignored with --dataset).")
    p.add_argument("--sigma",     type=float, default=0.1,  help="Gaussian noise std (ignored with --dataset).")
    p.add_argument("--seed",      type=int,   default=42,   help="Base RNG seed for noise generation.")
    p.add_argument("--grid-M",    type=int,   default=1,    dest="grid_M", help="Spatial α grid size (p = grid_M²).")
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
    p.add_argument("--epsilon-0", type=float, default=0.5,  dest="epsilon_0",  help="Initial relaxation ε₀.")
    p.add_argument("--reduction", type=float, default=0.1,  help="ε reduction factor per outer iteration.")
    p.add_argument("--max-outer", type=int,   default=20,   dest="max_outer",  help="Maximum outer iterations.")
    p.add_argument("--max-inner", type=int,   default=300,  dest="max_inner",  help="IPOPT max iterations per NLP solve.")
    p.add_argument("--warm-start", action="store_true", dest="warm_start",
                   help="Run smooth TV NLP pre-solve for warm start.")
    p.add_argument("--safeguards", action="store_true", dest="safeguards",
                   help="Enable rollback / adaptive-ε / KKT-termination / quadratic "
                        "inner-tol safeguards in the MPCC continuation loop.")
    p.add_argument("--cleanup", action="store_true", dest="cleanup",
                   help="Run a post-continuation active-set cleanup NLP that "
                        "fixes the inferred biactive set as equalities.")
    p.add_argument("--presolve", action="store_true", dest="presolve",
                   help="Enable pympcc's presolve pass (pinned-variable "
                        "elimination + dead-pair pruning) before the first "
                        "inner solve.  Opt-in; no-op when nothing to eliminate.")
    p.add_argument("--pair-rescale", dest="pair_rescale",
                   choices=("none", "magnitude", "geomean", "jacobian"),
                   default="none",
                   help="Per-pair diagonal rescaling of (G, H) at problem build "
                        "time so the relaxed product is uniformly conditioned "
                        "across pairs.  Default: none.")
    p.set_defaults(normalize=True, normalize_alpha_reg=True)
    p.add_argument("--save-dataset", metavar="PATH",         dest="save_dataset",
                   help="Save the generated Dataset to this .npz path for reuse.")
    p.add_argument("--out",        metavar="DIR", default=None, help="Directory to save plots and result .npz.")
    p.add_argument("--no-plot",    action="store_true",      dest="no_plot",    help="Skip saving reconstruction figures.")
    p.add_argument("--time-limit", type=float, default=None, dest="time_limit",
                   help="Wall-clock time limit in seconds for the MPCC solve "
                        "(passed to pympcc.solve as time_limit=).  When hit, "
                        "the best iterate so far is returned with "
                        "result.time_limit_hit=True.")
    p.add_argument("--stall-patience", type=int, default=0, dest="stall_patience",
                   help="If > 0, stop an inner IPOPT solve early when inf_pr "
                        "has not improved by ≥0.1%% over this many consecutive "
                        "iterations.  Default: 0 (disabled).")
    p.add_argument("--diagnostics", action="store_true", dest="diagnostics",
                   help="After the solve, print active-set conditioning "
                        "diagnostics (CQ classification, smallest singular "
                        "value of active Jacobian, condition number, merit "
                        "disagreement).  Builds + SVDs the active constraint "
                        "Jacobian; can be slow for large N or K.")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Inner-solve stall detector
# ---------------------------------------------------------------------------

def _make_stall_callback(patience: int, min_rel_improvement: float = 1e-3):
    """Stop an inner IPOPT solve when inf_pr has not improved for *patience* iters."""
    state: dict = {}

    def cb(iter_count: int, info: dict) -> bool:
        if iter_count == 0:
            state["best"] = float("inf")
            state["stall"] = 0
        inf_pr = float(info.get("inf_pr", 1.0))
        if inf_pr < state["best"] * (1.0 - min_rel_improvement):
            state["best"] = inf_pr
            state["stall"] = 0
        else:
            state["stall"] += 1
        if state["stall"] >= patience:
            return False  # ask IPOPT to stop
        return True

    return cb


# ---------------------------------------------------------------------------
# Active-set conditioning diagnostics
# ---------------------------------------------------------------------------

def _print_diagnostics(result, problem) -> None:
    """Print active-set conditioning diagnostics at result.x."""
    from pympcc._diagnostics import jac_condition_number

    cq  = pympcc.classify_cq(result, problem)
    rep = pympcc.degeneracy_report(result, problem)
    mc  = pympcc.merit_cross_check(result, problem)
    cnd = jac_condition_number(result, problem)

    msv     = rep["min_singular_value"]
    msv_str = f"{msv:.2e}" if msv is not None else "n/a"
    cnd_str = f"{cnd:.2e}" if cnd is not None else "n/a"
    sizes   = cq["active_set_sizes"]
    if sizes is None:
        sizes_str = "n/a (not converged)"
    else:
        sizes_str = (f"g={sizes['g']} G={sizes['G']} H={sizes['H']} "
                     f"biactive={sizes['biactive']} "
                     f"xL={sizes['xL']} xU={sizes['xU']}")
    print(f"  cq             : {cq['cq']}  (rank_deficit={cq['rank_deficit']})")
    print(f"  active sizes   : {sizes_str}")
    print(f"  min_sing_val   : {msv_str}")
    print(f"  jac_cond_num   : {cnd_str}")
    print(f"  merit_disagree : {mc['disagreement_ratio']:.2e}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args = _parse()

    # ------------------------------------------------------------------
    # Load or generate dataset
    # ------------------------------------------------------------------
    if args.dataset:
        ds = bmi.Dataset.load(args.dataset)
        print(f"Loaded dataset: K={ds.K}  N={ds.N}")
        N = ds.N
    else:
        N       = args.N
        u_clean = bmi.load_image(args.image, size=N)
        ds      = bmi.Dataset.from_noise(u_clean, N, K=args.K, sigma=args.sigma, seed=args.seed)
        ds.summary()
        if args.save_dataset:
            ds.save(args.save_dataset)

    # ------------------------------------------------------------------
    # Regularisation scaling
    # ------------------------------------------------------------------
    d = N * N
    p_blocks = args.grid_M ** 2

    reg_alpha           = args.reg_alpha
    normalize_alpha_reg = args.normalize_alpha_reg
    effective_reg = reg_alpha / p_blocks if normalize_alpha_reg else reg_alpha

    # ------------------------------------------------------------------
    # Build problem
    # ------------------------------------------------------------------
    print(
        f"\nBuilding TV-MPCC dataset  K={ds.K}  N={N}  "
        f"grid_M={args.grid_M}  p={p_blocks}  strategy={args.strategy}"
    )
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
        "linear_solver": "ma57",
    }
    warm_start_ipopt_opts = {
        "hsllib": ipopt_opts["hsllib"],
        "linear_solver": ipopt_opts["linear_solver"],
    }

    problem = bmi.build_tv_mpcc_dataset(
        ds.F, ds.U_clean, N,
        grid_M=args.grid_M,
        reg_alpha=reg_alpha,
        normalize_objective=args.normalize,
        warm_start=args.warm_start,
        warm_start_ipopt_options=warm_start_ipopt_opts,
        pair_rescale=args.pair_rescale,
    )

    # CLI value takes precedence; do not let problem.suggested_epsilon_0
    # silently override (it is hardcoded to 0.5 in warm_start_mode="alpha_only"
    # and masks both the user's flag and pympcc's auto-resolve).
    eps0 = args.epsilon_0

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
        if args.safeguards:
            strategy_opts["safeguards"] = "all"
        if args.cleanup:
            strategy_opts["cleanup"] = True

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

    inner_cb = _make_stall_callback(args.stall_patience) if args.stall_patience > 0 else None

    result = pympcc.solve(
        problem,
        strategy=args.strategy,
        ipopt_options=ipopt_opts,
        verbose=True,
        presolve=args.presolve,
        time_limit=args.time_limit,
        inner_callback=inner_cb,
        **strategy_opts,
    )
    if getattr(result, "time_limit_hit", False):
        print("[warn] time limit hit — result may not be fully converged")
    elapsed = time.perf_counter() - t0

    # ------------------------------------------------------------------
    # Report
    # ------------------------------------------------------------------
    from skimage.metrics import peak_signal_noise_ratio as psnr_fn

    # d, p_blocks already defined above
    K          = ds.K
    block_size = d + 5 * d

    alpha_star = result.x[K * block_size : K * block_size + p_blocks]
    Q_star     = float(np.exp(alpha_star).mean())

    print(f"\n{'─'*60}")
    print(f"  status        : {result.message}  (success={result.success})")
    print(f"  solve_time    : {elapsed:.1f} s")
    print(f"  comp_residual : {result.comp_residual:.2e}")
    print(f"  Q(α*)         : {Q_star:.4f}  (mean of {p_blocks} block(s))")

    psnr_noisy_vals = []
    psnr_recon_vals = []
    for k in range(K):
        start_k = k * block_size
        u_k     = result.x[start_k : start_k + d]
        psnr_n  = psnr_fn(ds.U_clean[k], ds.F[k],  data_range=1.0)
        psnr_r  = psnr_fn(ds.U_clean[k], u_k,      data_range=1.0)
        psnr_noisy_vals.append(psnr_n)
        psnr_recon_vals.append(psnr_r)
        print(f"  image [{k}]      : PSNR noisy={psnr_n:.2f} dB  recon={psnr_r:.2f} dB  "
              f"(+{psnr_r-psnr_n:.2f} dB)")

    print(f"  PSNR avg      : {np.mean(psnr_noisy_vals):.2f} → {np.mean(psnr_recon_vals):.2f} dB  "
          f"(+{np.mean(psnr_recon_vals)-np.mean(psnr_noisy_vals):.2f} dB)")
    print(f"{'─'*60}")

    if args.diagnostics:
        print(f"\n{'─'*60}")
        print("  Diagnostics (active-set conditioning)")
        _print_diagnostics(result, problem)
        print(f"{'─'*60}")

    # ------------------------------------------------------------------
    # Save outputs
    # ------------------------------------------------------------------
    if args.out:
        out_dir = Path(args.out)
        out_dir.mkdir(parents=True, exist_ok=True)

        tag = f"K{K}_N{N}_M{args.grid_M}_{args.strategy}"
        np.savez_compressed(
            out_dir / f"result_{tag}.npz",
            U_clean=ds.U_clean, F=ds.F,
            x=result.x, alpha_star=alpha_star,
            comp_residual=result.comp_residual,
        )
        print(f"Saved result → {out_dir}/result_{tag}.npz")

        if not args.no_plot:
            import matplotlib.pyplot as plt
            for k in range(K):
                start_k = k * block_size
                u_k     = result.x[start_k : start_k + d]
                fig = bmi.plot_reconstruction(
                    ds.U_clean[k], ds.F[k], u_k, N,
                    alpha_star=(Q_star if p_blocks == 1 else None),
                    alpha_grid=(np.exp(alpha_star).reshape(args.grid_M, args.grid_M)
                                if p_blocks > 1 else None),
                    save_path=str(out_dir / f"recon_{tag}_k{k}.png"),
                )
                plt.close(fig)
            print(f"Saved {K} figure(s) → {out_dir}/recon_{tag}_k*.png")


if __name__ == "__main__":
    main()
