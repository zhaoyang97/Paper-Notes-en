---
title: >-
  [Paper Note] ENCORE: Exact Non-equilibrium COntrol with Replica Exchange for Diffusion Generation
description: >-
  [ICLR 2027][Optimization & Theory][Inference-Time Control] ENCORE introduces the first exact parallel replica-exchange method for diffusion inference-time control by lifting replicas to partial generation trajectories so upward moves become exact truncations.
tags:
  - ICLR 2027
  - Optimization & Theory
  - Diffusion Models
  - Replica Exchange
  - Inference-Time Control
date: 2026-12-19
content_hash: ede068fff1280a2d
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/optimization/encore_exact_non-equilibrium_control_with_replica_exchange_for_diffusion_generat/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/optimization/encore_exact_non-equilibrium_control_with_replica_exchange_for_diffusion_generat/) for clean math rendering, diagrams, and cross-venue search.

# ENCORE: Exact Non-equilibrium COntrol with Replica Exchange for Diffusion Generation

**Conference**: ICLR 2027  
**arXiv**: [2610.02538](https://arxiv.org/abs/2610.02538)  
**OpenReview**: [https://openreview.net/forum?id=VfF8pxLQ8f](https://openreview.net/forum?id=VfF8pxLQ8f)  
**Area**: Optimization  
**Keywords**: diffusion inference-time control, replica exchange, path-space sampling, non-equilibrium Monte Carlo, Doob transform  
**Web**: [https://en.papernotes.org/ICLR2027/optimization/encore_exact_non-equilibrium_control_with_replica_exchange_for_diffusion_generat/](https://en.papernotes.org/ICLR2027/optimization/encore_exact_non-equilibrium_control_with_replica_exchange_for_diffusion_generat/)  

## TL;DR
This paper proposes ENCORE, the first exact parallel inference-time control method for diffusion models, which stores each replica's partial generation trajectory so upward exchanges reduce to truncation without simulating an intractable time reversal, achieving unbiased, diverse tilted sampling across synthetic, biomolecular, and distilled text-to-image benchmarks.

## Background & Motivation
Pretrained diffusion models excel at generating images, videos, and molecular conformations, yet downstream applications often require steering the sampler's output law $p_0$ toward an endpoint-tilted target $\pi_0(\mathrm{d}x_0) \propto G_0(x_0)p_0(\mathrm{d}x_0)$ without retraining. Existing inference-time control approaches fall into three families: guidance methods approximate the exact Doob $h$-transform but incur endpoint bias because the conditional expectation over remaining generation steps is intractable; sequential Monte Carlo (SMC) methods such as TDS and FKD target $\pi_0$ exactly via importance weighting and resampling, but require large particle populations, suffer from ancestral degeneracy, and cannot sample online without restarting; and parallel annealing methods based on replica exchange (RE), notably CREPE, evolve persistent replicas across a ladder of intermediate distributions for online sampling.

However, no exact parallel control method previously existed. Unlike SMC—which never simulates upward moves and can set the forward proposal to the exact time-reversal kernel $P_{n|n-1}$ so the intractable marginal ratio cancels—state-level replica exchange must explicitly simulate an upward transition from level $n-1$ to level $n$. CREPE substitutes the diffusion model's forward noising kernel $\widehat{P}_{n|n-1}$ for $P_{n|n-1}$, which is exact only if the learned sampler reverses the noising process without model or discretization error. Any mismatch accumulates over the steps spanned by an exchange and creates a persistent bias that longer runs cannot remove; furthermore, distilled few-step samplers such as SDXL-Turbo or DMD2 lack a paired noising kernel altogether, leaving CREPE inapplicable.

The authors observe that while intermediate sampler marginals $p_n$ are intractable, the joint law $\mathbf{p}_n$ of a partial denoising trajectory is explicit as a product of transition kernels. Lifting each replica from a single state to its partial trajectory replaces upward simulation with simple truncation, causing all prefix path terms to cancel identically in the acceptance ratio. **Core idea: lift replica exchange to the space of partial generation trajectories so that upward exchanges truncate stored paths while downward moves extend them, yielding exact parallel control equivalent to non-equilibrium replica exchange with the exact time reversal, backed by a continuous-time diffusion barrier analysis for tuning guided and unguided ladders.**

## Method

### Overall Architecture
Given a pretrained sampler with reference distribution $\eta$ and denoising kernels $P_{n-1|n}$, intermediate potentials $G_n$ ($G_N \equiv 1$ down to endpoint $G_0$), and downward proposals $Q_{n-1|n}$, ENCORE constructs a lifted ladder of trajectory distributions $\bm{\pi}_n(\mathrm{d}\mathbf{x}_n) \propto G_n(x_n)\mathbf{p}_n(\mathrm{d}\mathbf{x}_n)$ across $N+1$ levels, where replica $n$ stores the partial path $\mathbf{x}_n = (x_N, \dots, x_n)$. At each iteration, the top reference replica is redrawn from $\eta$, and adjacent pairs $(n-1, n)$ are scheduled in parallel via an even-odd non-reversible sweep: the upper replica extends by one proposal step, the lower replica drops its last state, and the pair swaps according to a Metropolis-Hastings acceptance probability that depends only on evaluable backward weights. The final state $x_0$ of level $0$ is recorded as a sample from $\pi_0$.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input: reference η, denoiser P, potentials G, proposals Q"] --> B["Trajectory-Space Ladder Lifting<br/>level n stores partial path x_N..x_n"]
    B --> C["Refresh top replica x_N ~ η<br/>even-odd parallel pairing (n-1, n)"]
    C --> D["Simulation-Free Path Exchange<br/>extend upper by Q, truncate lower tail"]
    D --> E["Exact Acceptance Test<br/>evaluate backward weight ratio w_{n-1|n} only"]
    E -->|accept or keep| F["Optional within-level MCMC move<br/>record level-0 endpoint x_0 ~ π_0"]
    F -->|next iteration| C
```

### Key Designs

**1. Trajectory-Space Ladder Lifting: eliminating intractable marginals and noising kernels**

State-level replica exchange stalls because intermediate marginals $p_n$ require integrating out all preceding denoising transitions, rendering the exact time reversal $P_{n|n-1}$ impossible to evaluate or simulate. ENCORE resolves this by redefining the replica at level $n$ as its partial generation trajectory $\mathbf{x}_n = (x_N, \dots, x_n)$, whose sampler-induced path law satisfies the recursion $\mathbf{p}_{n-1} = \mathbf{p}_n \otimes P_{n-1|n}$ and recovers $p_n$ as its terminal marginal. The sampler then targets the product law $\bm{\pi}_N \otimes \cdots \otimes \bm{\pi}_0$ with $\bm{\pi}_n(\mathrm{d}\mathbf{x}_n) \propto G_n(x_n)\mathbf{p}_n(\mathrm{d}\mathbf{x}_n)$.

Because the $x_0$-marginal of $\bm{\pi}_0$ is identically $\pi_0$, target invariance holds without evaluating any marginal density or requiring a paired noising kernel $\widehat{P}_{n|n-1}$. This allows ENCORE to operate natively on distilled few-step samplers (e.g., DMD2) and even deterministic samplers, since under unguided proposals ($Q_{n-1|n}=P_{n-1|n}$) the backward weight reduces to $G_{n-1}/G_n$ and requires no transition density at all.

**2. Simulation-Free Path Exchange: replacing upward simulation with path truncation**

For an active pair $(n-1, n)$, write the lower replica as $\mathbf{x}_{n-1} = (\mathbf{y}_n, x_{n-1})$, where $\mathbf{y}_n = \mathcal{T}_{n|n-1}(\mathbf{x}_{n-1})$ truncates the last state, and extend the upper replica $\mathbf{x}_n$ by drawing $y_{n-1} \sim Q_{n-1|n}(\cdot \mid x_n)$ to form $\mathbf{y}_{n-1} = (\mathbf{x}_n, y_{n-1})$. The exchange proposes swapping $(\mathbf{x}_{n-1}, \mathbf{x}_n) \leftarrow (\mathbf{y}_{n-1}, \mathbf{y}_n)$. This is a reversible-jump move whose reverse re-extends $\mathbf{y}_n$ by $x_{n-1}$ under $Q_{n-1|n}$.

By the path recursion $\mathbf{p}_{n-1} = \mathbf{p}_n \otimes P_{n-1|n}$, every factor of the prefix law $\mathbf{p}_n$ cancels identically on the common trajectory space, leaving an acceptance ratio determined solely by the evaluable backward incremental weight $w_{n-1|n}$:

$$\bm{\alpha}_{n-1,n}(\mathbf{x}_{n-1},\mathbf{x}_{n};\,\mathbf{y}_{n-1},\mathbf{y}_{n}) = \min\left\{1,\ \frac{w_{n-1|n}(y_{n-1}, x_n)}{w_{n-1|n}(x_{n-1}, y_n)}\right\}, \quad w_{n-1|n}(x_{n-1}, x_n) = \frac{G_{n-1}(x_{n-1})}{G_n(x_n)}\frac{P_{n-1|n}(x_{n-1}\mid x_n)}{Q_{n-1|n}(x_{n-1}\mid x_n)}$$

Theorem 3.1 establishes that ENCORE preserves $\bm{\pi}_N \otimes \cdots \otimes \bm{\pi}_0$, attains the exact stationary rejection rate of non-equilibrium RE with forward proposal $P_{n|n-1}$, is uniformly ergodic under bounded weights, and achieves the optimal restart rate $\tau = 1/2$ if and only if the potentials and proposals satisfy the Doob relations. Because upward moves require no simulation, each iteration executes only $\lfloor N/2 \rfloor$ parallel proposal calls (half of CREPE's $N$), trading compute for $O(N^2 d)$ trajectory memory.

**3. Diffusion Communication Barrier Analysis and Ladder Scheduling**

To guide practical choices of ladder depth $N$ and proposal guidance, the paper analyzes Euler-Maruyama diffusion samplers in the limit $N \to \infty$ ($\max_n \Delta t_n \to 0$). Theorem 3.2 reveals a sharp qualitative split between unguided and guided ladders: without guidance ($\mathbf{1}_{\mathrm{guided}}=0$), the single-step log-weight is a mean-zero $O(\sqrt{\Delta t})$ fluctuation, so per-level rejection scales as $\lambda^{\mathrm{u}}(t_n)\sqrt{\Delta t_n}$ and the summed rejection diverges ($\sum_n r_{n-1,n} \to \infty$), driving the restart rate to zero under refinement. With score guidance ($\sigma_t\sigma_t^\top \nabla \log G_t$), the Gaussian log-density ratio of the proposal correction cancels the $\sqrt{\Delta t}$ term exactly, reducing the log-weight to $O(\Delta t)$ and yielding a finite global communication barrier $\Lambda = \int_0^1 \lambda(t)\,\mathrm{d}t < \infty$.

This barrier directly measures deviation from the continuous-time Doob transform and yields concrete tuning rules: a guided ladder stabilizes communication at $N \approx 2\Lambda$ equi-rejection levels, beyond which extra budget should go to more iterations $M$ rather than finer levels. Conversely, an unguided ladder should space levels by roughly $1.2$ in log-weight standard deviation and collapse high-noise zero-potential regions ($G_t \equiv 1$) into a single coarse jump—where ENCORE enjoys unit acceptance regardless of step span.

### A Worked Example
Consider alanine hexapeptide (A6) under the coarse-to-fine ladder $(200, 80, 76, \dots, 0)$ to illustrate why ENCORE tolerates wide high-noise jumps while CREPE fails:
1. Level $N$ (step 200) refreshes a new Gaussian noise state $x_{200}$ from $\eta$ as a length-1 trajectory.
2. When paired with step 80, the upper replica runs the native denoising transitions from 200 to 80 to propose $y_{80}$ and forms $(x_{200}, y_{80})$, while the lower replica simply truncates its state back to step 200. Because $G_n = G_{n-1} \equiv 1$ and $Q = P$ across this high-noise span, $w_{80|200} = 1$, yielding 100% acceptance with zero bias. Under the same 120-step jump, CREPE's reversal error accumulates severely and causes nearly 100% rejection.
3. Once replicas enter the finer low-noise region $(80, 76, \dots, 0)$, the intermediate potentials ramp up to the full Boltzmann tempering factor $G_0(x) = \exp\{-(\beta_{T_t} - \beta_{T_s})U(x)\}$, and alternating path exchanges continuously deliver unbiased conformations to level 0.

## Key Experimental Results

### Main Results
Boltzmann tempering accuracy on alanine hexapeptide (A6, $800 \to 600\,\mathrm{K}$) using 5,000 samples per evaluation (mean $\pm$ std over three subsampling evaluations, Table 2):

| Method | Energy TVD $\downarrow$ | Distance TVD $\downarrow$ | Aligned $\mathrm{W}_2$ $\downarrow$ | Torsion $\mathrm{MMD}^2$ $\downarrow$ |
|--------|------------------------:|---------------------------:|------------------------------------:|----------------------------------------:|
| Uncontrolled | $0.8897 \pm 0.0017$ | $0.0201 \pm 0.0013$ | $1.2625 \pm 0.0020$ | $0.0094 \pm 0.0002$ |
| CREPE | $0.3366 \pm 0.0070$ | $0.0140 \pm 0.0007$ | $1.2879 \pm 0.0019$ | $0.0042 \pm 0.0002$ |
| RNE | $0.1600 \pm 0.0042$ | $0.0226 \pm 0.0008$ | $1.5912 \pm 0.0029$ | $0.0091 \pm 0.0006$ |
| FKC-Score | $0.1687 \pm 0.0047$ | $0.0123 \pm 0.0005$ | $1.5962 \pm 0.0054$ | $0.0112 \pm 0.0006$ |
| FKC-Noise | $0.1346 \pm 0.0047$ | $0.0097 \pm 0.0009$ | $1.5842 \pm 0.0037$ | $0.0083 \pm 0.0003$ |
| FKD | $0.1963 \pm 0.0061$ | $0.0059 \pm 0.0003$ | **$1.1928 \pm 0.0030$** | **$0.0011 \pm 0.0000$** |
| **ENCORE (Ours)** | **$0.0982 \pm 0.0017$** | **$0.0055 \pm 0.0003$** | $1.2531 \pm 0.0030$ | $0.0016 \pm 0.0002$ |

ImageReward tilting on four-step distilled text-to-image models SDXL-Turbo-4 and DMD2-UNet-4 (32 prompts, 32 outputs per prompt, Tables 12–13):

| Model & Method | IR $\uparrow$ | HPS $\uparrow$ | CLIP-T $\uparrow$ | DINO-Vendi $\uparrow$ | LPIPS $\uparrow$ | Unique (%) $\uparrow$ |
|----------------|--------------:|---------------:|------------------:|----------------------:|-----------------:|----------------------:|
| SDXL-Turbo · Uncontrolled | $1.048$ | $0.311$ | $0.285$ | $3.905$ | $0.609$ | $100.0$ |
| SDXL-Turbo · FKD | $1.703$ | $0.326$ | $0.291$ | $1.720$ | $0.299$ | $44.9$ |
| SDXL-Turbo · CREPE (16 chains) | $1.704$ | $0.320$ | $0.290$ | $3.095$ | $0.583$ | $78.8$ |
| SDXL-Turbo · **ENCORE (16 chains)** | **$1.711$** | $0.324$ | $0.290$ | $3.020$ | $0.577$ | $84.1$ |
| DMD2-UNet · Uncontrolled | $0.962$ | $0.314$ | $0.295$ | $3.976$ | $0.619$ | $100.0$ |
| DMD2-UNet · FKD | $1.659$ | $0.324$ | $0.298$ | $1.473$ | $0.194$ | $38.5$ |
| DMD2-UNet · CREPE | N/A | N/A | N/A | N/A | N/A | N/A |
| DMD2-UNet · **ENCORE (16 chains)** | **$1.661$** | $0.324$ | **$0.299$** | **$3.276$** | **$0.595$** | **$78.3$** |

### Ablation Study
Robustness to transition-variance perturbations in synthetic tilting (81,920 outputs/seed, 8 seeds, Table 4) and dense vs. coarse-to-fine ladders on A6 tempering (3 seeds, Table 11):

| Config | Comparison | Primary Metric 1 | Primary Metric 2 | Note |
|--------|------------|------------------|------------------|------|
| 1D smooth · nominal ($c=1$) | ENCORE / CREPE | $\mathrm{W}_2$: $0.024$ / $0.029$ | — | Both closely match the nominal target |
| 1D smooth · perturbed ($c=0.01$) | ENCORE / CREPE | $\mathrm{W}_2$: **$0.015$** / $0.650$ | — | CREPE distorts mode weights under mismatch; ENCORE stays exact |
| 2D smooth · perturbed | ENCORE / CREPE | $\mathrm{SW}_2$: **$0.458$** / $0.609$ | — | FKD(256) gets $8.291$; TDS(256) gets $0.525$ |
| A6 dense ladder $(200,196,\dots,0)$ | ENCORE / CREPE | RMSD $\mathrm{W}_1$: $0.0057$ / $0.0024$ | Energy TVD: **$0.1435$** / $0.3291$ | ENCORE yields much lower energy error |
| A6 coarse-to-fine $(200,80,76,\dots,0)$ | ENCORE / CREPE | RMSD $\mathrm{W}_1$: **$0.0063$** / $0.0296$ | Energy TVD: **$0.1394$** / $0.2914$ | CREPE RMSD error jumps ~12x; ENCORE remains stable |

### Key Findings
- **Complete immunity to sampler perturbations**: On the perturbed 1D sampler, CREPE's error jumps from $0.029$ to $0.650$ and fails to improve with larger compute budgets because its noising kernel no longer reverses the perturbed transitions, whereas ENCORE achieves $0.015$ and improves monotonically with budget (Table 5).
- **Coarse-to-fine ladders confirm theory**: Across ALDP, A4, and A6, ENCORE achieves 100% exchange acceptance over the high-noise zero-potential jump and preserves low Energy TVD and RMSD $\mathrm{W}_1$, while CREPE rejects every proposal across the coarse interval and degrades sharply.
- **Applicability to distilled samplers with high diversity**: On DMD2-UNet, where CREPE cannot run due to the missing paired noising kernel, 16-chain ENCORE matches FKD on ImageReward ($1.661$ vs. $1.659$) while more than doubling DINO-Vendi diversity ($3.276$ vs. $1.473$) and raising unique decoded images from $38.5\%$ to $78.3\%$.
- **Cleaner rare-event molecular sampling**: On alanine dipeptide transition-region sampling at $800\,\mathrm{K}$ (Table 9), ENCORE attains the lowest regional TVD ($0.012$) compared with CREPE ($0.027$), FKD ($0.037$), and TDS ($0.037$), without requiring TDS's additional backward gradient passes.

## Highlights & Insights
- **Elegant space-for-exactness path lifting**: Storing partial trajectories turns the intractable time-reversal simulation into a zero-cost truncation operation, eliminating reversal bias while cutting per-iteration proposal evaluations in half (from $N$ to $\lfloor N/2 \rfloor$).
- **Unified continuous-time communication barrier**: Theorem 3.2 explains why unguided ladders destabilize under refinement due to $O(\sqrt{\Delta t})$ log-weight fluctuations while score guidance cancels this leading term to yield a finite Doob-residual barrier $\Lambda$—a result that simultaneously governs SMC weight variance and RE restart rates.
- **Broad compatibility with modern few-step generators**: Because unguided ENCORE needs neither a paired noising kernel nor transition density evaluations, the same mechanism transfers directly to flow-matching models, consistency models, LCMs, and black-box deterministic generative chains.

## Limitations & Future Work
- **Quadratic trajectory memory ($O(N^2 d)$)**: Storing full partial paths across all levels costs more memory than state-level RE's $O(Nd)$, which can become tight for high-dimensional images or deep ladders (though still smaller than SMC's $O(Md)$ once $M > N^2$).
- **Target defined relative to $p_0$**: ENCORE samples $\pi_0 \propto G_0 p_0$ exactly, so it cannot correct misspecification of the underlying pretrained generative model $p_0$ relative to the true physical or data distribution.
- **Manual ladder and potential design**: Practical mixing speed depends on the chosen level spacing, intermediate potentials $G_n$, and proposals $Q_{n-1|n}$; future work could explore memory-efficient trajectory representations and adaptive ladder/potential tuning driven by online barrier diagnostics.

## Related Work & Insights
- **vs CREPE (He et al., 2026b)**: Both perform parallel replica-exchange control; CREPE uses $O(Nd)$ state memory but approximates $P_{n|n-1}$ with a forward noising kernel, incurring persistent bias and failing on samplers without paired noising kernels, whereas ENCORE trades $O(N^2 d)$ memory for exactness, half the per-iteration proposals, and coarse-ladder robustness.
- **vs FKD / TDS (Singhal et al., 2025; Wu et al., 2023a)**: These are the sequential Monte Carlo counterparts of unguided and guided ENCORE; both are exact but use $O(Md)$ memory for one-shot particle batches and suffer from ancestral collapse, whereas ENCORE runs online with higher sample diversity (while SMC remains faster in wall-clock time when only a small batch is needed).
- **vs RNE / FKC (He et al., 2026a; Skreta et al., 2025)**: RNE approximates marginal ratios via transition ratios and is generally biased, while FKC derives continuous-time marginal weights that reduce to TDS on this ladder; ENCORE establishes finite-step exact invariance directly in discrete path space.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Introduces the first exact parallel inference-time control algorithm for diffusion models via a remarkably clean path-truncation construction.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Thoroughly validated across synthetic perturbations, molecular transition regions, multi-peptide Boltzmann tempering, and distilled text-to-image generation.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous and lucid theoretical exposition connecting sequential/parallel annealing duality with continuous-time diffusion barriers.
- Value: ⭐⭐⭐⭐☆ Offers a practical, unbiased test-time scaling framework for diffusion and distilled samplers, with clear room for future memory and adaptive-schedule optimizations.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Diffusion Removes Langevin's Conditioning Dependence: A Sharp Gaussian Analysis](diffusion_removes_langevins_conditioning_dependence_a_sharp_gaussian_analysis.md)
- [\[ICLR 2027\] Predictive Dual Smoothing for Column Generation](predictive_dual_smoothing_for_column_generation.md)
- [\[ICLR 2027\] Bandit Submodular Maximization under Matroid Constraints: Learning Compressed Exchange Policy](bandit_submodular_maximization_under_matroid_constraints_learning_compressed_exc.md)
- [\[ICLR 2027\] Learn Feasibility Once, Optimize All Objectives: Derivative-Free Diffusion Models for Chance-Constrained Programming](learn_feasibility_once_optimize_all_objectives_derivative-free_diffusion_models_.md)
- [\[ICLR 2027\] Spectra: Exact Component Transport for Test-Time Prior Adaptation in Simulation-Based Inference](spectra_exact_component_transport_for_test-time_prior_adaptation_in_simulation-b.md)

</div>

<!-- RELATED:END -->
