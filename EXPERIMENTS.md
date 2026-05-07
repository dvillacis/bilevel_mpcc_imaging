# Experimental Plan

## Context

The companion paper *Bilevel Imaging Learning Problems as MPCC: Applications* (De los Reyes, Riera & Villacís) reformulates bilevel imaging hyperparameter learning into a single-level MPCC and solves it via IPOPT. The current draft drops the Pseudo-Huber-with-slack penalty formulation and instead drives the complementarity to zero through the **pympcc relaxation suite** (Scholtes, slack, smoothing, Lin–Fukushima, augmented-Lagrangian) — exactly what is already implemented in `bilevel_mpcc_imaging` and `pympcc`.

This file defines the experiments needed to instantiate the paper's §4 (Numerical Experiments) and to extend §3 (Applications) with the work the user wants beyond what the current draft contains. It is the contract: every table/figure listed here corresponds to an artifact the LaTeX source expects.

The paper structure is fixed:

- **§4.1 Algorithmic Validation: Convergence and Stationarity** — `\label{tab:alpha_grid_sweep}`, `\label{fig:continuation_behavior}` (3 sub-figures: `figures/alpha_grid_{1x1,4x4,8x8}.png` already exist; `16x16` referenced in the table but no figure yet).
- **§4.2 Algorithmic Validation: Ablation Study** — `\label{tab:ablation_homotopy}` (currently compares Static IPOPT / Single-Loop Penalty / Double-Loop Homotopy → must be **rewritten** as a comparison across pympcc strategies).
- **§4.3 Comparison with Global Grid Search** — `\label{tab:grid_vs_mpcc}` (commented-out body; needs numbers and figure references).
- **§4.4 Spatially Variant Hyperparameter Learning for Denoising** — `tv_denoising_mpcc_{square,cross}_10.png`, `tv_denoising_mpcc_dataset_32.png` (referenced, currently commented out).
- **§4.5 Deblurring** — `blur_32_3.png` (referenced, commented out).
- **§4.6 Computational Scalability** — `\label{tab:scalability}` at N ∈ {32, 64, 128, 256} (table has placeholder values).

Beyond what the draft already lists, the user has asked for **inpainting** (filling §3.1 — currently empty placeholder) and **MRI sampling-pattern learning** (entirely new, beyond §3.3).

## Reformulation alignment

Section §3.2 of the draft (Pseudo-Huber penalty with slack variables) and §3.4 (Double-Loop Homotopy Algorithm) both need to be rewritten to describe the pympcc continuation: a single ε relaxing the complementarity (per strategy), driven down by a geometric reduction factor `κ` between successive IPOPT subsolves. This is the change of methodology that drives the rewrite of §4.2 below. **The experimental code does not change** — `pympcc.solve(strategy=…, epsilon_0=…, reduction=…, max_iter=…)` already does this — only the prose and the ablation table do.

## Critical files

Existing (no changes required for §4.1–§4.6 except the new app builders):
- `src/bilevel_mpcc_imaging/problem.py` — `build_tv_mpcc` (denoising / deblurring / inpainting via `A`), `build_tv_mpcc_dataset`
- `src/bilevel_mpcc_imaging/data.py` — `Dataset`, `make_test_image` (squares + crosses already supported), `add_noise`, `add_blur`, `mask_to_operator`
- `src/bilevel_mpcc_imaging/operators.py` — finite differences
- `src/bilevel_mpcc_imaging/preconditioner.py` — MA57 / normal-eq / BBD
- `src/bilevel_mpcc_imaging/multigrid.py` — `interpolate_mpcc_solution`
- `src/bilevel_mpcc_imaging/plotting.py` — `plot_reconstruction`
- `scripts/run_tv_denoising.py`, `scripts/run_tv_denoising_dataset.py` — existing drivers

To be created:
- `experiments/_runner.py` — shared harness; per-run JSON `{N, M, K, strategy, ε₀, reduction, time, ipopt_iters, outer_iters, comp_residual, kkt, eq_res, dual_vio, psnr, ssim, status}`; `make_tables.py` aggregator → drops LaTeX table fragments matching the labels in §4.
- `experiments/algo/` — drivers for §4.1, §4.2, §4.6
- `experiments/apps/` — drivers for §4.3, §4.4, §4.5 + new: inpainting and MRI sampling-pattern learning
- `src/bilevel_mpcc_imaging/mri.py` — `make_fft_operator`, `make_radial_mask`, `make_cartesian_mask`, `make_variable_density_mask`; complex-input adaptation of `build_tv_mpcc` (or a thin builder that wires `A = S F` into the existing one).
- `src/bilevel_mpcc_imaging/sampling.py` — sampling-pattern learning MPCC: per-line weights `s ∈ [0,1]^L`, budget `1ᵀs ≤ B`, complementarity `0 ≤ s_i ⊥ (κ − slack_i) ≥ 0`, jointly with α.

Reuse, don't reinvent:
- pympcc's auto-resolve of `epsilon_0="auto"` (`pympcc/strategies/_base.py:232`) — let it pick `clip(max|G·H|(x₀), 0.1, 1.0)` rather than guessing per experiment.
- `make_normal_eq_solver_fn_v2` for N ≤ 128, `make_ma57_solver_fn` for N ≥ 256.
- `interpolate_mpcc_solution` for the §4.6 scaling sweep.

---

## §4.1 — Algorithmic Validation: Convergence and Stationarity

**Goal.** Reproduce `tab:alpha_grid_sweep` and `fig:continuation_behavior` (3 sub-figures) from real runs.

- **Working problem.** TV denoising; one image (cross or square phantom from `make_test_image`); N=64; σ=0.1.
- **Strategy.** `scholtes` (the one the table's "Final τ" column implicitly refers to — pympcc's outer ε plays the role of τ here).
- **Sweep.** α-grid resolution ∈ {1×1, 4×4, 8×8, 16×16}.
- **Outputs:**
  - `tab:alpha_grid_sweep` columns: `Final max r(α-δ)` (= `result.comp_residual`), `Monotone` (boolean from per-iter trace), `Max eq_res`, `Max dual_vio`, `Final ε` (last outer iterate), `Accepted/Attempted` (outer-iter accept rate).
  - `fig:continuation_behavior` panels for 1×1, 4×4, 8×8 — log-scale evolution of `comp_residual`, `eq_res`, `dual_vio` per outer iterate. Existing `figures/alpha_grid_{1x1,4x4,8x8}.png` will be overwritten with regenerated plots.
  - **New:** `figures/alpha_grid_16x16.png` to match the table's fourth row.
- **Reproducibility.** Single driver `experiments/algo/A1_continuation_alpha_grid.py`; emits the LaTeX `\multicolumn` row fragment.

## §4.2 — Algorithmic Validation: Ablation Study (rewritten)

**Goal.** Replace the Static-IPOPT / Single-Loop / Double-Loop comparison with a **pympcc-strategy comparison** that supports the same prose claim ("standard NLP fails; structured relaxation succeeds").

- **Working problem.** 64×64 TV denoising; same instance as §4.1.
- **Strategies (rows of `tab:ablation_homotopy`):**
  - `direct` — IPOPT applied to the raw MPCC, no relaxation. The "Static Penalty IPOPT" stand-in. Expected to fail or stagnate (LICQ violation).
  - `scholtes` — geometric ε reduction.
  - `slack`, `smoothing`, `lin_fukushima`, `augmented_lagrangian` — for completeness.
- **α-grid resolutions (multirow blocks):** 1×1, 4×4, 8×8, 16×16 (matches the existing table).
- **Columns:** `comp_residual` (= `scholtes_vio`), `mean_comp`, `dual_vio`, upper-level cost J(u), PSNR, IPOPT status. Add a wallclock column.
- **Driver.** `experiments/algo/A2_ablation_strategies.py`. Reuses A1's runner.
- **Companion narrative change.** §3.4 prose needs to be updated to describe pympcc's continuation (single ε per strategy, geometric reduction, optional safeguards/cleanup) rather than the μ-outer / τ-inner double loop. **Out of scope for this file** but flagged so the table doesn't precede an inconsistent algorithm description.

## §4.3 — Comparison with Global Grid Search

- **Working problem.** Squares + crosses phantoms (`make_test_image(kind="squares")` and a new `kind="cross"`); N=64; σ=0.1.
- **Baselines.**
  - `α* (grid search)`: lower-level only, dense 1-D grid over scalar α (e.g. 100 evaluations on a log range), pick by PSNR. Use the existing TV denoising solver from `_solve_smooth_tv_nlp` with γ→∞ as a clean inner solve.
  - `MPCC block-wise (8×8)`: `build_tv_mpcc(grid_M=8)` + Scholtes.
- **Outputs.** `tab:grid_vs_mpcc` populated with PSNR, SSIM, wallclock (split: lower-level evals vs MPCC solve). Plus the two phantom-result subfigures the LaTeX already references but currently has commented out (`tv_denoising_mpcc_square_10.png`, `tv_denoising_mpcc_cross_10.png` — NB: these are reused in §4.4 too).
- **Driver.** `experiments/apps/B1_grid_vs_mpcc.py` (also generates the §4.4 figures in the same run).
- **Note.** `make_test_image` currently supports `"squares"` and `"gradient"`; add `"cross"`.

## §4.4 — Spatially Variant Hyperparameter Learning (Denoising)

- **Single-image figures.** Reuse §4.3 reconstructions; produce side-by-side `[noisy | reconstructed | learned α-map]` for square and cross phantoms via `plot_reconstruction`.
- **Dataset figure.** `build_tv_mpcc_dataset(K=4, grid_M=8)` over a heterogeneous mini-dataset (e.g. {square, cross, two skimage benchmarks} at N=64, σ=0.1) → `tv_denoising_mpcc_dataset_32.png`.
- **Driver.** `experiments/apps/B2_spatial_alpha_dataset.py` (uses BBD solver via `make_bbd_solver_fn`).

## §4.5 — Deblurring

- **Forward operator.** Gaussian blur, σ_b=2 (FFT-fast circulant); periodic boundary; one motion-blur kernel as a sanity check.
- **Datasets.** N=64 first (matches `blur_32_3.png` resolution claim — actually 64, not 32; rename in LaTeX or keep filename), then a single N=128 demonstration.
- **Outputs.** `blur_64_2.png` (rename from `blur_32_3.png`): clean / blurred+noisy / MPCC-reconstructed / learned α-map. PSNR/SSIM annotations.
- **Driver.** `experiments/apps/B3_deblurring.py` — reuses `build_tv_mpcc(A=…)`.

## §4.6 — Computational Scalability

- **Sweep.** N ∈ {32, 64, 128, 256}; `grid_M ∈ {1, 8}`; Scholtes; image=`camera`; σ=0.1.
- **Linear solver per N.** `make_normal_eq_solver_fn_v2` for N ≤ 128, `make_ma57_solver_fn` for N=256 (existing `CLAUDE.md` rule). Coarse-to-fine warm-start via `interpolate_mpcc_solution` so N=256 actually finishes.
- **Columns of `tab:scalability`.** `Total Variables` (= n), `Constraints` (= n_eq + 2·n_comp), `Jacobian Non-zeros` (from `pat["eq_rows"].size + …`), `Time / Iter`, plus a `Total Time` column for transparency.
- **Driver.** `experiments/algo/A6_scalability.py`. Replaces the table's placeholder values with measured ones.

---

## Beyond the current draft (user's additional applications)

These extend §3 with concrete experiments. Each gets a sub-section in `EXPERIMENTS.md` and a §3.x in the paper to be added.

### Inpainting (replaces / fills §3.1's DTV-inpainting placeholder)

- **Forward operator.** Mask `A = M_Ω` via existing `mask_to_operator`.
- **Mask families** (new in `data.py` or a new `masks.py` helper): random pixel-loss at 50/70/90 %, text overlay, scratch/scribble.
- **Datasets.** `coins`, `astronaut` (luminance), and a phantom; N=64, 128.
- **Baselines.** Harmonic inpainting (Laplace solve); fixed-α TV with grid-searched α.
- **Outputs.** Reconstruction grid figure per mask family; PSNR/SSIM table; learned α-map showing structure-aware regularisation near holes.
- **Driver.** `experiments/apps/B4_inpainting.py`.
- **Scope note.** This is plain TV inpainting, not DTV. DTV (with rotation matrices `M = Λ R_θ`) requires a new MPCC builder and is left as future work.

### MRI sampling-pattern learning (new application beyond §3.3)

- **Forward operator (`mri.py`).** `A = S F` where `F` is 2-D FFT (use `np.fft` for the operator-form Jacobian; `A` is dense in pixel space but a fast operator; the MPCC h1 row uses `Aᵀ(Au − f)` via FFT). Provide three mask makers: radial (16, 32 spokes), Cartesian (1-in-3 lines, ACS=8), variable-density Gaussian (~25 % rate).
- **Bilevel parameterisation.** First sub-experiment: ring-α (concentric annuli, K=6) reproduces the paper's §3.3 stub.
- **Sampling-pattern learning (new MPCC, `sampling.py`).** Variables: per-line weights `s ∈ [0,1]^L`. Budget: `1ᵀs ≤ B` (linear inequality). Replace `S` by `diag(s) F`. Encourage soft-binarity via a complementarity pair `0 ≤ s_i ⊥ (κ − slack_i) ≥ 0` — leverages exactly the same pympcc relaxation machinery the paper now relies on, which is the methodological selling point. Joint learning with α is the most ambitious variant; α-fixed (from the ring-α run) is the safer first cut.
- **Datasets.** Shepp-Logan phantom + a `skimage.data.brain` slice at N=128; one N=256 demonstration if budget allows.
- **Outputs.**
  - Ring-α experiment: ring-profile plot of α* vs radius for each baseline mask; PSNR/SSIM table; reconstruction grid.
  - Sampling-learning experiment: learned mask vs radial / Cartesian / variable-density at matched undersampling rate; PSNR/SSIM gain; visualisation of `s`.
- **Risk.** The sampling-learning MPCC is the most novel piece and may need its own coarse-to-fine schedule plus a binarity penalty before a sharp final round. Acceptable to ship the paper without B6's sharp variant if the ring-α experiment closes §3.3.
- **Drivers.** `experiments/apps/B5_mri_ring_alpha.py`, `experiments/apps/B6_mri_sampling.py`.

---

## Reproducibility, hardware, and reporting

- All seeds fixed at the runner level; record `git rev-parse HEAD` per run.
- Per-run JSON in `experiments/results/<exp>/<tag>.json` plus the raw `result.x` `.npz` for replotting.
- One hardware target (record CPU model, RAM, MA57 version) — the paper already says "M1 MacBook Pro, 16 GB"; use that.
- Primary metrics: PSNR, SSIM, `comp_residual` (the table's `scholtes_vio` / `Final max r(α-δ)`), `kkt_residual`, wallclock, IPOPT iters, outer iters, stationarity label (from pympcc).
- `make_tables.py` aggregator emits LaTeX fragments named exactly to match the paper's `\input{...}` calls (or `\csvreader` paths). One command (`uv run python experiments/make_tables.py`) regenerates every numeric cell in §4.
- Each driver supports `--smoke`: tiny instance (~30 s) for CI/pre-flight.

## Verification

- `uv run pytest` keeps green throughout.
- For each new operator (`mri.py`, `sampling.py`): `adjointness` test (`<Ax, y> = <x, Aᵀy>` to 1e-10) and a finite-difference Jacobian-row check on 10 random rows (re-uses the existing `_make_sparsity()` + values-only callback idiom — the failure mode most likely to bite us).
- End-to-end: `experiments/algo/A1_continuation_alpha_grid.py --smoke` and `experiments/apps/B3_deblurring.py --smoke` run to completion and produce both the `.npz` and the figure on a clean clone.

## Sequencing

1. `experiments/_runner.py` and `make_tables.py` skeletons (~½ day).
2. **§4.1 + §4.2** drivers — both pure orchestration on existing code (~1 day). `tab:alpha_grid_sweep`, `tab:ablation_homotopy`, three continuation figures.
3. **§4.6** scalability — needs coarse-to-fine wiring at N=256 (~½ day).
4. **§4.3 + §4.4** — squares/crosses + dataset figure; needs `make_test_image(kind="cross")` (~1 day).
5. **§4.5** deblurring (~½ day).
6. **Inpainting** — mask families + driver (~1 day).
7. **MRI ring-α** — `mri.py` operator + ring parameterisation (~3 days).
8. **MRI sampling-learning** — `sampling.py` MPCC builder; the most novel piece (~5 days; can slip without blocking the paper's core message).

## Future work (currently §3 placeholders, deliberately deferred)

- **DTV inpainting** with rotation matrices `M = Λ R_θ` (Woven Silk dataset).
- **TGV² denoising** with symmetrised gradient `Ê` and matrix-valued dual `Λ` (currently the `\dva{Complete: …}` stub in §3.2).
- **Bilevel-learnable forward operators** (mentioned in the paper's Conclusions as future work).
