---
title: >-
  [Paper Note] Steering Diffusion Models to Rare Events with Sequential Monte Carlo
description: >-
  [ICLR 2027][Optimization & Theory][Rare-Event Sampling] DireSMC embeds Sequential Monte Carlo with closed-form Gaussian-CDF Tweedie guidance inside a single diffusion denoising pass to deliver unbiased rare-event probability estimates with 9x to 1413x net speed-ups.
tags:
  - ICLR 2027
  - Optimization & Theory
  - Diffusion Model
  - Rare-Event Sampling
  - Sequential Monte Carlo
date: 2026-12-19
content_hash: 467f5695e405c319
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/optimization/steering_diffusion_models_to_rare_events_with_sequential_monte_carlo/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/optimization/steering_diffusion_models_to_rare_events_with_sequential_monte_carlo/) for clean math rendering, diagrams, and cross-venue search.

# Steering Diffusion Models to Rare Events with Sequential Monte Carlo

**Conference**: ICLR 2027  
**arXiv**: [2610.08652](https://arxiv.org/abs/2610.08652)  
**OpenReview**: [https://openreview.net/forum?id=8k8TDJiXMj](https://openreview.net/forum?id=8k8TDJiXMj)  
**Area**: Optimization  
**Keywords**: Diffusion Model, Rare-Event Sampling, Sequential Monte Carlo, Inference-Time Guidance, Probability Estimation  
**Web**: [https://en.papernotes.org/ICLR2027/optimization/steering_diffusion_models_to_rare_events_with_sequential_monte_carlo/](https://en.papernotes.org/ICLR2027/optimization/steering_diffusion_models_to_rare_events_with_sequential_monte_carlo/)  

## TL;DR
This paper introduces DireSMC, a training-free Sequential Monte Carlo scheme built directly onto the denoising bridge of a pretrained diffusion model using a smooth Gaussian-CDF event reward and closed-form Tweedie look-ahead guidance, jointly producing conditional rare-event samples and unbiased probability estimates with $9\times$ to $1413\times$ net speed-ups over crude Monte Carlo on a climate emulator at rarities from $10^{-3}$ to $10^{-5}$.

## Background & Motivation
Score-based diffusion models are increasingly adopted as fast surrogates for expensive physical simulators in numerical weather prediction, molecular dynamics, and materials design. In scientific risk assessment, practitioners are often most interested in rare tail events $E$ with tiny probability $p_0[E]$—such as compound heatwaves, rare metastable states, or engineering failure modes—and require both representative conditional samples and calibrated probability estimates. Crude Monte Carlo (MC) suffers from a relative error of $1/\sqrt{N p_0[E]}$, forcing sample budgets to scale as $N \propto 1/p_0[E]$, which quickly becomes computationally prohibitive at $10^{-4}$ to $10^{-5}$ rarity levels.

The core tension lies in achieving sampling efficiency without sacrificing unbiased probability calibration. Inference-time reward guidance (e.g., DPS, $\Pi$GDM) can steer a pretrained diffusion sampler toward a tilted distribution, yet the ideal rare-event indicator reward $e^{r_0}\equiv \mathbf{1}_E$ has zero gradient outside $E$ and cannot guide particles across the boundary, while approximate look-ahead rewards distort the target distribution and fail to yield calibrated probabilities. Existing diffusion-based rare-event probability estimators also incur heavy compute overhead: multi-window reweighting methods adapted from molecular simulation (e.g., MBAR over nested events) must sample and stitch together multiple intermediate event sets, whereas probability-flow ODE (PF-ODE) importance sampling (Manshausen et al., 2026) requires two additional guided and unguided ODE passes plus Jacobian trace estimation after generation, cannot resample mid-trajectory, and suffers substantial discretization bias because explicit ODE integrators are not time-reversible.

The authors observe that the reverse denoising chain of a pretrained diffusion model already forms the annealing bridge that classical rare-event samplers have to construct by hand. **Core idea: tilt each intermediate denoising marginal with a smooth Gaussian-CDF event reward whose look-ahead guidance is closed-form under a Tweedie Gaussian posterior, and run Sequential Monte Carlo (SMC) inside a single denoising pass—accumulating zero-overhead importance weights, adaptively resampling, and optionally rejuvenating with MCMC—to obtain both conditional rare-event samples and unbiased probability estimates.**

## Method

### Overall Architecture
DireSMC takes a pretrained score-based diffusion model, a user-defined rare event $E$ (such as a threshold exceedance $E=\{x:\phi(x)\ge \tau\}$), and a $K$-step discretization schedule, returning an unbiased probability estimate $\hat{p}_0[E]$ alongside weighted conditional samples $\hat{p}_0[\mathrm{d}x\mid E]$. Starting from $N$ equal-weight particles drawn from the Gaussian reference $p_{\mathrm{ref}}$, the sampler performs a single reverse pass $k=K,\dots,1$: at each step, particles are stepped with a score tilted by the closed-form look-ahead reward gradient, and their importance weights are updated analytically; whenever the effective sample size (ESS) falls below $\eta N$, systematic resampling prunes low-weight lineages, optionally followed by gated MADM MCMC rejuvenation to restore diversity; at $k=0$, the un-tilted weights of particles inside $E$ directly yield both the event probability and the conditional distribution estimate.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input: Pretrained Diffusion Model,<br/>Rare Event E, N Prior Particles"] --> B["Smooth Event Reward & Closed-Form Guidance<br/>Gaussian CDF + Tweedie Convolution -> grad r_k"]
    B --> C["Single-Pass Denoising & Unbiased Weighting<br/>Tilted Score Step + Cameron-Martin Weight"]
    C -->|ESS/N < eta| D["Adaptive Resampling & MADM Rejuvenation<br/>Systematic Resampling + Gated MCMC"]
    D -->|Next step k-1| B
    C -->|ESS/N >= eta and k > 1| B
    C -->|Reach k = 0| E["Output: Unbiased p_0[E]<br/>& Conditional Rare-Event Samples"]
```

### Key Designs

**1. Smooth Event Reward & Closed-Form Guidance: turning a non-differentiable event indicator into an analytical sequential guidance path**

The authors' variance bound (Theorem 2) shows that without resampling, the estimator's relative variance is controlled by two factors: how tightly the terminal reward covers the indicator $\mathbf{1}_E$, and the Pearson $\chi^2$ divergence between the guided path law and the optimal Doob $h$-transform path. The ideal indicator $e^{r_0}=\mathbf{1}_E$ has zero gradient outside $E$, while the exact Doob value function requires an intractable integral over the denoising posterior.

For threshold-exceedance events $E=\{x:\phi(x)\ge \tau\}$, DireSMC replaces the indicator with a smooth terminal reward based on the standard normal CDF with width $\delta>0$, $r_{0,\delta}(x)=\log\Phi((\phi(x)-\tau)/\delta)$. This satisfies $e^{r_{0,\delta}}\ge 1/2$ on $E$ (bounding the coverage factor in Theorem 2) while providing non-zero gradients everywhere outside $E$. Crucially, for a linear observable $\phi(x)=a^\top x+b$, approximating the denoising posterior by a Gaussian $\mathcal{N}(\hat{x}_{0\mid k}(x_k),\Sigma_k)$ via Tweedie's formula and a diagonal $\Pi$GDM covariance proxy yields a closed-form convolution with the Gaussian CDF. To handle uninformative look-aheads at high noise and enforce the boundary condition $r_K=0$, the authors temper the reward with a guidance schedule $\lambda_k$ ($\lambda_K=0,\lambda_0=1$) and an optional threshold schedule $\tau_k$:

$$
r_k(x_k) = \lambda_k \log \Phi\!\left(\frac{\phi(\hat{x}_{0\mid k}(x_k)) - \tau_k}{\sqrt{\delta^2 + a^\top \Sigma_k a}}\right)
$$

This construction requires no value-function training and extends cleanly to interval and multi-constraint events—for example, using a bivariate normal CDF $\Phi_2$ for compound hot-and-dry climate extremes to capture strong cross-variable correlation directly.

**2. Single-Pass Denoising & Unbiased Weighting: cancelling intractable marginal ratios with zero extra network calls**

A generic SMC weight update along a discretized diffusion chain involves the intractable base marginal ratio $p_{k-1}(x_{k-1})/p_k(x_k)$. DireSMC eliminates this ratio by choosing the auxiliary forward kernel $\vec{F}_{k\mid k-1}$ to be the exact time reversal of the base reverse diffusion kernel $\overleftarrow{P}_{k-1\mid k}$, reducing the incremental weight to the product of consecutive reward tilts and the kernel ratio $\overleftarrow{P}_{k-1\mid k}/\overleftarrow{Q}_{k-1\mid k}$.

Moreover, for one-step explicit Gaussian SDE integrators whose mean is affine in the score (such as Euler-Maruyama and SEEDS-1), adding the guidance drift $\nabla_x r_k$ shifts only the transition mean while leaving the covariance unchanged. By Lemma 1, the log incremental weight reduces to a discrete Cameron-Martin correction:

$$
\log g_{k-1\mid k}(x_{k-1},x_k) = r_{k-1}(x_{k-1}) - r_k(x_k) - \frac{\zeta_k^2}{2}\|\nabla_x r_k(x_k)\|^2 - \zeta_k \langle \nabla_x r_k(x_k), \epsilon_k \rangle
$$

where $\zeta_k = c_k/\sqrt{v_k}$ depends solely on integrator scalars and $\epsilon_k$ is the standard Gaussian noise already drawn for the step. Tracking weights therefore incurs zero additional neural network evaluations. Theorem 1 proves that for any reward sequence with $r_K=0$, the resulting un-tilted estimator $\hat{p}_0[E] = \frac{1}{N}\sum_{n=1}^N w_0^n e^{-r_0(X_0^n)}\mathbf{1}_E(X_0^n)$ is strictly unbiased for the discretized chain probability $p_0[E]$; imperfect look-ahead rewards affect only variance, never unbiasedness.

**3. Adaptive Resampling & MADM Rejuvenation: pruning mismatched trajectories mid-denoising while gating non-conservative score artifacts**

Even with smooth look-ahead guidance, posterior approximation mismatch compounds over long denoising trajectories and produces heavy-tailed importance weights. DireSMC monitors $\mathrm{ESS}(w_{k-1}) = \|w_{k-1}\|_1^2 / \|w_{k-1}\|_2^2$ and triggers systematic resampling whenever $\mathrm{ESS} < \eta N$ ($\eta=0.5$ in experiments), pruning poorly steered trajectories and resetting particle weights to their ancestor mean so that the normalizing constant continues to accumulate without bias.

To counteract lineage collapse after resampling, DireSMC can apply Metropolis-Adjusted Diffusion Model (MADM) rejuvenation steps that approximate a $\pi_{k-1}$-invariant Metropolis-Hastings kernel using only the existing score and $r_k$. Ablations reveal an important practical subtlety: learned score networks violate the conservative-field assumption of MADM as $t\to 0$, introducing bias if run at low noise. The authors therefore gate rejuvenation to higher noise levels (e.g., $t\ge 0.30$ on the GMM) and explicitly weigh MADM's $1.1$–$1.25\times$ wall-clock overhead against simply allocating that compute to a larger particle count $N$ on high-dimensional climate fields.

### Loss & Training
DireSMC is entirely training-free and operates purely at inference time on any pretrained score-based diffusion model. Only a handful of inference hyperparameters need to be set: smoothing width $\delta$, tempering schedule $\lambda_k$ (e.g., $\lambda(t)=1-(t/0.9)^2$ for $t\le 0.9$ on the GMM), optional threshold schedule $\tau_k$, ESS threshold $\eta=0.5$, and an optional MADM noise gate. In the climate emulator suite, hyperparameters were tuned once on the least rare marginal hot/dry threshold $\tau_1$ and reused unchanged across deeper rarities, compound events, and the full warming sweep.

## Key Experimental Results

### Main Results
The authors evaluate DireSMC on a 7-mode 2D correlated Gaussian Mixture Model (GMM, with both analytical and learned scores) and on a pretrained global monthly-mean climate diffusion emulator trained on CMIP6 MPI-ESM1-2-LR (Bouabid et al., 2026). Over the Pacific Northwest (PNW) box in July at $\Delta T=+1.5\text{ K}$ warming, DireSMC ($N=1024$ particles, $K=200$ exponential-integrator steps) estimates both marginal and compound hot (`tas`) and dry (`hurs`) extreme probabilities and the dependence ratio $d = p_0[\text{hot},\text{dry}]/(p_0[\text{hot}]p_0[\text{dry}])$ against a $\sim 10^7$-sample MC reference $p^\star$:

| Event / Rarity ($p^\star$) | Estimate Ratio $\hat{p}/p^\star$ | Relative Std CV $\downarrow$ | True Dep. Ratio $d^\star$ | Est. Dep. Ratio $\hat{d}/d^\star$ | Net Speed-up vs. MC $\uparrow$ |
|---------|--------|------|----------|------|------|
| Compound Hot & Dry ($3.14\times 10^{-3}$) | $0.97 \pm 0.02$ | 0.07 | 31 | $1.04 \pm 0.02$ | $9\times$ |
| Compound Hot & Dry ($2.12\times 10^{-4}$) | $0.99 \pm 0.03$ | 0.11 | 212 | $1.02 \pm 0.03$ | $47\times$ |
| Compound Hot & Dry ($1.39\times 10^{-5}$) | $1.04 \pm 0.02$ | 0.08 | 1384 | $1.06 \pm 0.06$ | $1413\times$ |
| Marginal Hot $\tau_3$ ($1.01\times 10^{-5}$) | $1.05 \pm 0.13$ | 0.12 | — | — | Matched-compute VR $2722\times$ |
| Marginal Dry $\tau_3$ ($1.01\times 10^{-5}$) | $1.06 \pm 0.12$ | 0.11 | — | — | Matched-compute VR $3567\times$ |

Note: Compound rows report mean $\pm$ standard error over 16 seeds (Table 1). Marginal $\tau_3$ rows report mean $\pm$ standard deviation over 16 seeds against matched-compute unguided MC using 4813 draws (Table 15), where 14/16 unguided MC replicates record zero exceedances.

### Ablation Study
The table below summarizes key ablations on compound reward design (Table 18), adaptive resampling on the climate emulator (Table 16), and discretization bias on the 2D GMM with analytical scores and exact Doob guidance compared against Manshausen et al. (2026) (Table 23):

| Config | Metric | Note |
|--------|---------|------|
| Compound $10^{-4}$ marginal: factorised product reward | $\hat{p}/p^\star = 1.124\pm 0.087$, CV = 0.310 | Ignores strong `tas`/`hurs` correlation ($\rho\approx 0.72$), inflating weight variance |
| Compound $10^{-4}$ marginal: joint $\Phi_2$ reward | $\hat{p}/p^\star = 1.044\pm 0.021$, CV = 0.080 | Cuts CV nearly $4\times$ (variance ratio $14.8$) and halves dependence-ratio error |
| Climate Hot $10^{-4}$: no resampling | CV = 0.191, net speed-up $56\times$ | Heavy-tailed weights with Pareto shape $\hat{k}=0.57>0.5$ |
| Climate Hot $10^{-4}$: adaptive resampling | CV = 0.082, net speed-up $311\times$ | Cuts CV by more than half and boosts net speed-up over $5\times$ |
| GMM discretization bias ($K=50$): Manshausen et al. (2026) | Signed bias $+155.7\% \pm 0.3\%$ | Non-reversible explicit PF-ODE causes severe overestimation at $3.5\times$ eval cost |
| GMM discretization bias ($K=50$): DireSMC (Ours) | Signed bias $-2.2\% \pm 0.7\%$ | Two orders of magnitude lower bias; drops to $-1.0\%$ at $K=500$ vs. $+14.7\%$ |

### Key Findings
- **Adaptive resampling is the dominant variance-reduction lever in high dimensions**: Without resampling, 7 of 9 climate-emulator cells exhibit weight Pareto shape $\hat{k}>0.5$ (infinite second moment). Enabling adaptive resampling lowers CV in 8 of 9 cells. MADM rejuvenation consistently achieves the lowest CV on the 2D GMM and prevents isolated lineage collapse on climate extremes (e.g., dry at $10^{-4}$), but its $1.1$–$1.25\times$ wall-clock overhead makes investing compute in more particles $N$ often preferable on the climate emulator.
- **Non-factorised rewards are critical for correlated compound events**: Over the PNW box, extreme heat and dryness co-occur three orders of magnitude more often than independence predicts ($d^\star=1384$). Using the joint bivariate Gaussian CDF $\Phi_2$ instead of a product of marginal rewards reduces CV from $0.310$ to $0.080$ at the rarest level.
- **Seamless tracking across six orders of magnitude in climate attribution**: Fixing the heatwave threshold at $\tau_{\texttt{tas}}\ge 5.81\text{ K}$ and sweeping global warming $\Delta T\in[0,4]\text{ K}$, DireSMC accurately tracks exceedance probability from $\sim 10^{-6}$ at pre-industrial levels to near-certainty at $+4\text{ K}$ without modifying the recipe, whereas equal-compute MC records at most one hit per seed for $\Delta T\le 1.0\text{ K}$.

## Highlights & Insights
- **Repurposing the diffusion denoising path as a free annealing bridge**: Classical rare-event algorithms (multilevel splitting, annealed importance sampling) require hand-crafted intermediate distributions; DireSMC recognizes that a pretrained diffusion model already supplies the annealing schedule and simply tilts its marginals along the existing reverse chain.
- **Zero-overhead Cameron-Martin weight accumulation**: By exploiting shared-covariance Gaussian transitions of first-order explicit SDE solvers (Lemma 1), DireSMC computes exact incremental log-weights directly from the guidance gradient and Gaussian noise already used to step each particle, avoiding multi-pass ODE likelihood evaluation and Jacobian trace probes.
- **Closed-form Gaussian-CDF Tweedie guidance**: Softening indicator rewards with a normal CDF simultaneously satisfies the boundedness and non-zero exterior-gradient conditions of Theorem 2 and stays analytically closed under Gaussian posterior convolution. This recipe transfers directly to risk quantification in other scientific diffusion surrogates, such as molecular metastable-state occupancy, materials failure bounds, or rare autonomous-driving collisions.

## Limitations & Future Work
- **Discretization and learned-score errors remain**: DireSMC is unbiased for the discretized approximate model law $p_0$, but still inherits $O(1/K)$ integrator discretization bias and any tail inaccuracies of the pretrained score network, which rare-event probabilities are particularly sensitive to.
- **Conservative-score and continuous-time mismatch in MADM**: The MADM rejuvenation kernel assumes a conservative score field (which learned networks often violate as $t\to 0$, requiring heuristic noise gating) and targets continuous-time marginals rather than the integrator-induced $\gamma_k$; distilling into an energy-based model or plugging in alternative MCMC kernels is left for future work.
- **Integrator and observable restrictions**: Lemma 1's closed-form weight ratio does not cover higher-order stochastic integrators that evaluate the score at noisy intermediate states (e.g., stochastic Heun), and the closed-form look-ahead reward assumes linear observables; strongly nonlinear rare-event criteria will require local linearization or learned Doob $h$-transform approximations.

## Related Work & Insights
- **vs Manshausen et al. (2026) (PF-ODE Importance Sampling)**: They generate extreme weather events with a guided ODE and then run two extra guided/unguided PF-ODE passes with Hutchinson trace estimation to form importance weights. DireSMC accumulates weights in a single SDE denoising pass, supports adaptive resampling, uses roughly $3.5\times$ fewer network evaluations per particle, and exhibits far smaller discretization bias.
- **vs Xie et al. (2026) (Multi-Window Diffusion Rare-Event Sampling)**: They adapt umbrella sampling and MBAR to estimate rare metastable-state occupancy in molecular diffusion models by stitching together a sequence of nested events $E_i$. DireSMC estimates $p_0[E]$ directly in one pass along the diffusion time axis without managing overlapping windows.
- **vs General Diffusion-SMC Steering (Wu et al., 2023; Singhal et al., 2025; He et al., 2026)**: Prior SMC-for-diffusion methods target conditional generation and reward alignment rather than calibrated tail probability estimation. DireSMC formalizes the unbiased rare-event probability estimator, derives a Doob-$h$-transform $\chi^2$ variance bound, and introduces a closed-form Gaussian-CDF smooth reward tailored to threshold and compound extremes.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Cleanly unifies diffusion denoising bridges, unbiased SMC normalizing-constant estimation, and closed-form Gaussian-CDF Tweedie guidance for rare-event probability quantification.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Pairs controlled 2D GMM diagnostics (separating discretization, score, and rejuvenation errors) with a realistic CMIP6 climate emulator covering marginal extremes, compound hot-dry events, and a six-order-of-magnitude warming sweep.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear progression from theoretical guarantees (Theorems 1–2, Lemma 1) to practical engineering trade-offs such as MADM gating and particle-vs-rejuvenation compute allocation.
- Value: ⭐⭐⭐⭐⭐ Training-free, drop-in compatible with pretrained scientific diffusion surrogates, and delivers up to $1413\times$ net speed-up at $10^{-5}$ rarity—highly valuable for climate attribution and extreme-risk modeling.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Diffusion Path Samplers via Sequential Monte Carlo](../../NeurIPS2026/optimization/diffusion_path_samplers_via_sequential_monte_carlo.md)
- [\[ICLR 2027\] Spectra: Exact Component Transport for Test-Time Prior Adaptation in Simulation-Based Inference](spectra_exact_component_transport_for_test-time_prior_adaptation_in_simulation-b.md)
- [\[ICML 2026\] Efficient Stochastic Optimisation via Sequential Monte Carlo](../../ICML2026/optimization/efficient_stochastic_optimisation_via_sequential_monte_carlo.md)
- [\[ICLR 2027\] Learn Feasibility Once, Optimize All Objectives: Derivative-Free Diffusion Models for Chance-Constrained Programming](learn_feasibility_once_optimize_all_objectives_derivative-free_diffusion_models_.md)
- [\[ICLR 2027\] Diffusion Removes Langevin's Conditioning Dependence: A Sharp Gaussian Analysis](diffusion_removes_langevins_conditioning_dependence_a_sharp_gaussian_analysis.md)

</div>

<!-- RELATED:END -->
