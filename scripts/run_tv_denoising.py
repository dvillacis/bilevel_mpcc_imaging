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
    p.add_argument("--load-init", default=None, dest="load_init",
                   help="Path to a previous result .npz to use as warm-start. "
                        "Loads the full primal/dual x_star and upsamples α to "
                        "the current --grid-M (or to the first --coarse-to-fine "
                        "level if set). Skips PDHG. Requires the npz to have "
                        "been saved by this script's updated save block "
                        "(must contain x_star and grid_M).")
    p.add_argument("--coarse-to-fine", default=None, dest="coarse_to_fine",
                   help="Comma-separated grid sizes for coarse-to-fine α "
                        "refinement, e.g. '4,8,16,32'. Each level seeds the "
                        "next via upsampled α (used as both alpha0 and "
                        "alpha_prior) and a full primal/dual x0 carryover. "
                        "Only the first level uses PDHG warm-start; "
                        "refinement levels are warm-started from the previous "
                        "solve, which is already complementarity-feasible. "
                        "When set, --grid-M is ignored.")
    p.add_argument("--reg-alpha", default="auto", dest="reg_alpha",
                   help="Continuum L²(Ω) regularisation weight on α(x). Pass a "
                        "float, or 'auto' (default) to set reg_α = σ_noise² = "
                        "var(f−u_clean), the MAP-derived value with σ_α=1 (one "
                        "e-fold prior on log α). With the default normalisations, "
                        "the objective is (1/(2d))‖u−u_c‖² + (reg_α/(2p))"
                        "‖α−α_prior‖², a mesh-independent quadrature of the "
                        "continuum problem on Ω=[0,1]².")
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
    p.add_argument("--comp-tol",   type=float, default=1e-6,  dest="comp_tol",
                   help="Early-terminate continuation when comp_residual ≤ "
                        "comp_tol.  Default: no early stop (runs to "
                        "epsilon_min or max_outer).")
    p.add_argument("--warm-start", action="store_true", dest="warm_start",
                   help="Run smooth TV NLP pre-solve for warm start.")
    p.add_argument("--safeguards", action="store_true", dest="safeguards",
                   help="Enable rollback / adaptive-ε / KKT-termination / quadratic "
                        "inner-tol safeguards in the MPCC continuation loop.")
    p.add_argument("--inner-tol-mode", dest="inner_tol_mode",
                   choices=("linear", "quadratic", "matched"), default="linear",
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
    p.add_argument("--linear-solver", dest="linear_solver",
                   choices=("default", "normal-eq"), default="default",
                   help="IPOPT linear solver path. 'default' uses MA57 on the "
                        "full augmented system. 'normal-eq' routes through the "
                        "custom per-pixel polar elimination + reduced MA57 "
                        "(denoising only, A=None).")
    p.add_argument("--out", metavar="DIR", default=None,
                   help="Directory to save plot and result .npz.")
    p.set_defaults(normalize=True, normalize_alpha_reg=True)
    p.add_argument("--no-plot",    action="store_true",        dest="no_plot",    help="Skip saving the reconstruction figure.")
    p.add_argument("--tnlp-refine", action="store_true", dest="tnlp_refine",
                   help="After relaxation, re-solve with fixed active set to get "
                        "certified MPCC multipliers (S-stationarity check). "
                        "Adds one extra NLP solve; skip for large N.")
    p.add_argument("--tnlp-max-iter", type=int, default=2000, dest="tnlp_max_iter",
                   help="Max IPOPT iterations for the TNLP refinement solve "
                        "(default 2000; increase for large n or L-BFGS).")
    p.add_argument("--time-limit", type=float, default=None, dest="time_limit",
                   help="Wall-clock time limit in seconds for each per-level "
                        "MPCC solve (passed to pympcc.solve as time_limit=).  "
                        "When hit, the best iterate so far is returned with "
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
                        "Jacobian; can be slow for large N.")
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
    """Print active-set conditioning diagnostics at result.x.

    Builds the active-constraint Jacobian and reports CQ classification,
    smallest singular value, condition number, and merit disagreement.
    """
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
    # Regularisation scaling + coarse-to-fine schedule
    # ------------------------------------------------------------------
    d                   = N * N
    reg_alpha           = args.reg_alpha
    if reg_alpha != "auto":
        reg_alpha = float(reg_alpha)
    normalize_alpha_reg = args.normalize_alpha_reg

    if args.coarse_to_fine:
        levels = [int(s) for s in args.coarse_to_fine.split(",")]
        if any(M2 < M1 for M1, M2 in zip(levels, levels[1:])):
            raise ValueError(f"--coarse-to-fine grid sizes must be non-decreasing: {levels}")
    else:
        levels = [args.grid_M]
    grid_M_final = levels[-1]
    p            = grid_M_final ** 2

    t0 = time.perf_counter()

    # IPOPT options for both the warm-start NLP and the MPCC solve.
    # The same MA57 config is reused for the warm-start so it doesn't
    # silently fall back to MUMPS, which is far slower at N ≥ 128.
    ipopt_opts = {
        "max_iter": args.max_inner,
        "hsllib": "/Users/davidvillacis/src/hsl/hsl_ma57-5.3.2/src/.libs/libhsl_ma57.dylib",
        # "hsllib": "/Users/davidvillacis/.local/hsl-ma97-omp-fakemetis-o2-ldsrkserial/lib/libhsl_ma97.dylib",
        "linear_solver": "ma57",
        "tol": 1e-8
    }
    warm_start_ipopt_opts = {
        "hsllib": ipopt_opts["hsllib"],
        "linear_solver": ipopt_opts["linear_solver"],
        "tol": 1e-8,
        "max_iter": 300,
    }

    # ------------------------------------------------------------------
    # Build + solve loop (one iteration unless --coarse-to-fine is set).
    # If --load-init is set, prime prev_x/prev_M from disk so even the
    # first level uses the upsample-from-carry-over code path.
    # ------------------------------------------------------------------
    prev_x: np.ndarray | None = None
    prev_M: int               = 0
    result                    = None
    problem                   = None
    custom_solver_fn          = None

    if args.load_init:
        init_data = np.load(args.load_init)
        if "x_star" not in init_data.files or "grid_M" not in init_data.files:
            raise ValueError(
                f"--load-init {args.load_init}: npz must contain 'x_star' and "
                f"'grid_M'. Re-run the source experiment with the updated save "
                f"block (current keys: {list(init_data.files)})."
            )
        prev_x = np.asarray(init_data["x_star"], dtype=float)
        prev_M = int(init_data["grid_M"])
        expected_n = 6 * d + prev_M * prev_M
        if prev_x.size != expected_n:
            raise ValueError(
                f"--load-init: x_star size {prev_x.size} ≠ 6·d + p = {expected_n} "
                f"(d={d}, prev_M={prev_M}). N mismatch with --N {N}."
            )
        if prev_M > levels[0]:
            raise ValueError(
                f"--load-init: loaded grid_M={prev_M} > first target level "
                f"{levels[0]}. upsample_alpha only refines (M_c ≤ M_f)."
            )
        print(f"[load-init] {args.load_init}: N={N}, source grid_M={prev_M}")

    for k, M_k in enumerate(levels):
        p_k = M_k * M_k
        # First level is a fresh PDHG warm-start only when nothing was
        # carried over from disk; otherwise treat it like a refinement step.
        is_first = (k == 0 and prev_x is None)
        if len(levels) > 1:
            print(f"\n=== Coarse-to-fine level {k+1}/{len(levels)}: grid_M={M_k} ===")
        print(f"Building TV-MPCC  N={N}  grid_M={M_k}  p={p_k}  "
              f"strategy={args.strategy}")
        if isinstance(reg_alpha, str):
            print(f"  reg_alpha=auto  normalize_obj={args.normalize}  "
                  f"normalize_alpha_reg={normalize_alpha_reg}")
        else:
            effective_reg = reg_alpha / p_k if normalize_alpha_reg else reg_alpha
            print(f"  reg_alpha={reg_alpha:.3e}  normalize_obj={args.normalize}  "
                  f"normalize_alpha_reg={normalize_alpha_reg}  "
                  f"effective per-block reg={effective_reg:.3e}")

        if is_first:
            problem = bmi.build_tv_mpcc(
                f, u_clean, N,
                grid_M=M_k,
                reg_alpha=reg_alpha,
                normalize_objective=args.normalize,
                normalize_alpha_reg=normalize_alpha_reg,
                warm_start=args.warm_start,
                warm_start_ipopt_options=warm_start_ipopt_opts,
                pair_rescale=args.pair_rescale,
            )
            # Resolve ε₀: "auto" → pympcc resolves max|G·H|(x₀); numeric → override.
            eps0 = args.epsilon_0 if args.epsilon_0 == "auto" else float(args.epsilon_0)
        else:
            # Refinement: upsample α from the previous level. The coarse
            # solve is complementarity-feasible (max r·H ≈ comp_residual),
            # and upsampling preserves H = exp(α) − δ pointwise, so the
            # upsampled point inherits that feasibility. PDHG warm-start is
            # not needed; α_prior is set per-block from the upsampled field
            # so silent blocks stay anchored at the coarse value rather
            # than being pulled to the uniform default.
            assert prev_x is not None
            alpha_prev = prev_x[d + 5*d : d + 5*d + prev_M*prev_M]
            alpha_init = bmi.upsample_alpha(alpha_prev, prev_M, M_k, N)
            problem = bmi.build_tv_mpcc(
                f, u_clean, N,
                grid_M=M_k,
                alpha0=alpha_init,
                alpha_prior=alpha_init,
                reg_alpha=reg_alpha,
                normalize_objective=args.normalize,
                normalize_alpha_reg=normalize_alpha_reg,
                warm_start=False,
                pair_rescale=args.pair_rescale,
            )
            # Override pixel-level slices in x0 from the previous solve
            # (u, qx, qy, r, δ, θ all have length d=N², independent of grid_M).
            problem.x0[0*d:1*d] = prev_x[0*d:1*d]   # u
            problem.x0[1*d:2*d] = prev_x[1*d:2*d]   # qx
            problem.x0[2*d:3*d] = prev_x[2*d:3*d]   # qy
            problem.x0[3*d:4*d] = prev_x[3*d:4*d]   # r
            problem.x0[4*d:5*d] = prev_x[4*d:5*d]   # δ
            problem.x0[5*d:6*d] = prev_x[5*d:6*d]   # θ
            # α slice already initialised by alpha0 in build_tv_mpcc.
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
                strategy_opts["cleanup"] = args.cleanup

        custom_solver_fn = None
        if args.linear_solver == "normal-eq":
            from bilevel_mpcc_imaging.linear_solver import make_normal_eq_solver_fn
            custom_solver_fn = make_normal_eq_solver_fn(
                problem, ma57_lib_path=ipopt_opts["hsllib"]
            )
            strategy_opts["linear_solver_fn"] = custom_solver_fn
            print(f"  linear_solver: custom normal-equations (per-pixel polar elim)")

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
            tnlp_refine=args.tnlp_refine,
            tnlp_max_iter=args.tnlp_max_iter,
            time_limit=args.time_limit,
            inner_callback=inner_cb,
            **strategy_opts,
        )
        if getattr(result, "time_limit_hit", False):
            print("[warn] time limit hit — result may not be fully converged")

        prev_x = result.x.copy()
        prev_M = M_k

    elapsed = time.perf_counter() - t0

    if custom_solver_fn is not None:
        try:
            custom_solver_fn.print_profile()
        except Exception as exc:
            print(f"[ma57-profile] summary failed: {exc}")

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
    if result.tnlp_refined is not None:
        tn = result.tnlp_refined
        tnlp_kkt = f"{tn.kkt_residual:.2e}" if tn.kkt_residual is not None else "n/a"
        viol_str = f"  violations={tn.n_violations}" if tn.n_violations > 0 else ""
        print(f"  TNLP refine   : {tn.stationarity}  (success={tn.success}  kkt={tnlp_kkt}{viol_str})")
        if not tn.success:
            print(f"  TNLP status   : {tn.status}  ({tn.message})  n_iter={tn.n_iter}  t={tn.solve_time:.1f}s")
    print(f"  PSNR noisy    : {psnr_noisy:.2f} dB")
    print(f"  PSNR recon    : {psnr_recon:.2f} dB  (+{psnr_recon-psnr_noisy:.2f} dB)")
    print(f"  Q(α*)         : {Q_star:.4f}  (mean of {p} block(s))")
    print(f"{'─'*55}")

    if args.diagnostics:
        print(f"\n{'─'*55}")
        print("  Diagnostics (active-set conditioning)")
        _print_diagnostics(result, problem)
        print(f"{'─'*55}")

    # ------------------------------------------------------------------
    # Save outputs
    # ------------------------------------------------------------------
    if args.out:
        out_dir = Path(args.out)
        out_dir.mkdir(parents=True, exist_ok=True)

        tag = f"N{N}_M{grid_M_final}_{args.strategy}"
        np.savez_compressed(
            out_dir / f"result_{tag}.npz",
            u_clean=u_clean, f=f, u_star=u_star,
            alpha_star=alpha_star,
            comp_residual=result.comp_residual,
            x_star=result.x,         # full primal/dual: needed for --load-init seed
            grid_M=grid_M_final,
        )
        print(f"Saved result → {out_dir}/result_{tag}.npz")

        if not args.no_plot:
            fig = bmi.plot_reconstruction(
                u_clean, f, u_star, N,
                alpha_star=(Q_star if p == 1 else None),
                alpha_grid=(np.exp(alpha_star).reshape(grid_M_final, grid_M_final)
                            if p > 1 else None),
                save_path=str(out_dir / f"recon_{tag}.png"),
            )
            import matplotlib.pyplot as plt
            plt.close(fig)
            print(f"Saved figure → {out_dir}/recon_{tag}.png")


if __name__ == "__main__":
    main()
