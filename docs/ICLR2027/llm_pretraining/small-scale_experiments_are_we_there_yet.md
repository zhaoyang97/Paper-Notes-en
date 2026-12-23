---
title: >-
  [Paper Note] Small-Scale Experiments: Are We There Yet?
description: >-
  [ICLR 2027][Pretraining][Scaling Laws] Shows that small-scale scaling laws fail mainly due to insufficient hyperparameter tuning, introduces a diagnostic small-scale methodology with compute-optimal budget allocation, and recovers Pre-Norm's advantage over Post-Norm from 4M-134M runs.
tags:
  - ICLR 2027
  - Pretraining
  - Scaling Laws
  - Hyperparameter Tuning
  - Small-Scale Experiments
date: 2026-12-19
content_hash: e684c4954ef87ea5
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_pretraining/small-scale_experiments_are_we_there_yet/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_pretraining/small-scale_experiments_are_we_there_yet/) for clean math rendering, diagrams, and cross-venue search.

# Small-Scale Experiments: Are We There Yet?

**Conference**: ICLR 2027  
**arXiv**: [2608.11859](https://arxiv.org/abs/2608.11859)  
**OpenReview**: [https://openreview.net/forum?id=hAZxes7EMV](https://openreview.net/forum?id=hAZxes7EMV)  
**Area**: Pretraining  
**Keywords**: Scaling Laws, Hyperparameter Tuning, Small-Scale Experiments, Noisy Quadratic Limit, Pretraining  
**Web**: [https://en.papernotes.org/ICLR2027/llm_pretraining/small-scale_experiments_are_we_there_yet/](https://en.papernotes.org/ICLR2027/llm_pretraining/small-scale_experiments_are_we_there_yet/)  

## TL;DR
This paper traces the notorious unreliability of small-scale language model scaling laws to under-tuned hyperparameters rather than an absence of small-scale regularity, showing that hyperparameter sensitivity fades and effective dimensionality drops toward one as models grow; building on this geometry, the authors propose a diagnostic small-scale experimental methodology and a closed-form compute-optimal tuning allocation rule that recovers Pre-Norm's advantage over Post-Norm using only 4M–134M models.

## Background & Motivation
Exploratory experiments—rather than final training runs—now dominate the compute cost of developing foundation models. Scaling laws (Kaplan et al., 2020) promised a way out by enabling cheap small-scale experiments to forecast large-scale outcomes, yet six years later that promise remains largely unfulfilled. Early landmark studies reached conflicting parameter-to-data ratios (Kaplan et al., 2020 vs. Hoffmann et al., 2022), and subsequent surveys (Li et al., 2025c) found scaling laws fitted below 100M parameters hard to reproduce and unreliable, cementing a widespread belief in a "scaling gap" between small-scale findings and production-scale training.

The underlying tension is that scaling laws only hold on the **fully tuned frontier**, yet researchers routinely judge small-scale models using modest hyperparameter grids. If small models are far more sensitive to hyperparameters than large ones, light sweeps fail to reach the optimum and inject suboptimal noise that masks the true power law. Meanwhile, running thorough sweeps at large scales is prohibitively expensive, trapping model-centric pretraining research between untrusted small experiments and unaffordable large ones.

This paper probes the geometry of the hyperparameter loss surface across 4M to 268M effective-parameter Llama models via extensive random search and controlled ablations, demonstrating that clean scaling laws extend all the way down to 4M parameters once tuning is rigorous. **Core idea: because small models suffer high hyperparameter sensitivity that decays with scale (with effective hyperparameter count dropping toward one), model-centric pretraining research with fixed data can be executed reliably and cheaply by pairing thorough small-scale random search with statistical diagnostics and compute-optimal cross-scale budget allocation.**

## Method

### Overall Architecture
Rather than introducing a new neural module, the paper establishes an end-to-end experimental methodology and analytical framework for **model-centric pretraining research** (comparing architectures or training recipes while holding the pretraining corpus fixed). Given candidate model recipes, a fixed dataset, and a total compute budget, the pipeline outputs scale-wise tuning allocations, qualitative scalability diagnostics, and reliable scaling comparisons.

Four coupled mechanisms form the workflow: first, run extensive random search at small scales and apply the noisy quadratic limit to verify whether the search has reached the optimal hyperparameter frontier; second, track how the hyperparameter loss surface evolves across parameter and data budgets to confirm that sensitivity diminishes and effective dimensionality falls; third, apply a four-step diagnostic evaluation grounded in perplexity–capability correspondence rather than trusting blind far-range extrapolation; and fourth, combine log-space regression leverage with extreme-value convergence rates to allocate tuning runs across scales in closed form under a fixed compute budget.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    I["Candidate Recipes + Fixed Corpus + Compute Budget"] --> A["Noisy Quadratic Frontier Diagnostic<br/>Verify random search reaches optimum"]
    A --> B["Cross-Scale Sensitivity & Dimension Analysis<br/>Track near-optimal mass & effective count γ"]
    B --> C["Four-Step Diagnostic Scaling Evaluation<br/>Tuning · Sensitivity · Capability · Near-Data Fit"]
    C --> D["Compute-Optimal Cross-Scale Allocation<br/>Solve Mj* via leverage & EVT convergence"]
    D --> O["Scalability Verdict & Low-Cost Scale-Up"]
```

### Key Designs

**1. Noisy Quadratic Frontier Diagnostic: Testing Whether Hyperparameters Are Truly Tuned**

Scaling laws describe the best attainable loss for each parameter–data budget, yet practitioners rarely know whether their sweep has actually reached that frontier. The paper leverages the noisy quadratic limit (Lourie et al., 2025a): near an optimum, the hyperparameter loss surface behaves like a low-rank quadratic corrupted by additive Gaussian seed noise. Consequently, the lower tail of validation losses from random search converges to a four-parameter noisy quadratic distribution $\mathcal{Q}_{\min}(\alpha, \beta, \gamma, \sigma)$, where $\alpha$ denotes the best attainable loss $y_*$, $\beta$ controls how tightly scores concentrate near it, $\gamma$ is the effective number of hyperparameters (Hessian intrinsic dimension), and $\sigma$ is the random-seed noise scale.

In the noiseless limit ($\sigma \to 0$), the distribution's CDF follows a polynomial tail on $[\alpha, \beta]$:

$$
F_Q(y; \alpha, \beta, \gamma) = \left(\frac{y - \alpha}{\beta - \alpha}\right)^{\gamma/2}
$$

This turns tuning sufficiency into a falsifiable statistical check: if the empirical lower tail fails to match the noisy quadratic limit, the sweep has missed the optimum and any fitted scaling law will be corrupted by tuning noise. Moreover, a narrower asymptotic tail immediately flags an architecture with elevated hyperparameter sensitivity.

**2. Cross-Scale Sensitivity & Dimension Analysis: Why Small Models Are Harder to Tune Than Large Ones**

To explain why small-scale scaling laws are so easily missed, the authors fit noisy quadratic distributions across 4M to 268M effective parameters and use random search as Monte Carlo integration to measure the volume of near-optimal configurations. As parameters and data scale up together, good configurations occupy a rapidly growing share of the search space and the loss density sharpens into a tall peak near $y_*$. Simultaneously, the effective hyperparameter dimension $\gamma$ declines monotonically with parameter count and approaches one at larger scales; increasing data alone barely reduces $\gamma$, though scaling both parameters and data together is required to collapse the gap between the 25th-percentile and minimum loss.

The authors also evaluate several interpretable joint models of the hyperparameter loss surface across scales—multiplying the reducible scaling-law loss by a low-rank quadratic penalty under static, dynamic-optima, dynamic-curvature, and fully dynamic variants. Even a static quadratic that ignores scale effects already provides a strong baseline, and none of the joint surface models approaches the accuracy of a scaling law fitted directly on the optimal frontier. This negative result reinforces the operational takeaway: because large models are forgiving while small models are fragile, thorough tuning should be concentrated at small scales and carried upward rather than modeled as a complex cross-scale response surface.

**3. Four-Step Diagnostic Scaling Evaluation: Replacing Blind Extrapolation with Holistic Evidence**

Even after rigorous tuning recovers a clean scaling law at 4M parameters, pure long-range extrapolation remains statistically brittle. In the standard Chinchilla form $\mathcal{L}(p, d) = \epsilon + \zeta p^{-\iota} + \eta d^{-\kappa}$, independent random-search subsamples agree closely near the observed scales yet diverge sharply far out, because distant extrapolation is dominated by the irreducible error $\epsilon$, which cannot be estimated accurately before loss curves saturate.

Building on perplexity–capability correspondence under fixed pretraining data (Mayilvahanan et al., 2025), the authors structure small-scale model comparison into four sequential diagnostics: (1) check whether the noisy quadratic limit emerges to verify thorough tuning and gauge tuning difficulty; (2) inspect how the score distribution concentrates with scale to assess whether scale-up will be easy; (3) confirm on small-scale-sensitive tasks such as ARC-Easy that downstream accuracy collapses onto a single curve against pretraining loss across architectures; and (4) validate scaling-law extrapolation on a held-out larger scale while comparing architectures both with free $\epsilon$ and with a shared $\epsilon$, weighting comparisons most heavily near the observed data.

**4. Compute-Optimal Cross-Scale Allocation: Closed-Form Tuning Budgets from Leverage and EVT**

In Appendix D, the paper formalizes scaling-law experimental design as a constrained optimization problem: given a fixed compute budget $C = \sum_{j=1}^K M_j N_j$ across $K$ geometrically spaced scales, how many random-search runs $M_j$ should be placed at each scale to minimize extrapolated prediction error at a target scale $u_\star$?

Linearizing a power law in log–log space shows that a measurement error $\epsilon_j$ at scale $j$ propagates to the extrapolated target scaled by its ordinary-least-squares leverage $h_j(u_\star)$, which is largest at the endpoints and near zero at the center of the fitted range. Meanwhile, Extreme Value Theory (in the Weibull domain of attraction) shows that the expected gap between the best of $M_j$ noiseless-quadratic draws and the true optimum decays as $\mathbb{E}[T_{M_j}] - \alpha \sim C(\gamma_j) M_j^{-2/\gamma_j}$—meaning that matching 100 runs at $\gamma = 2$ requires only about 14 runs at $\gamma = 1$ (a $7\times$ reduction) but roughly 858 runs at $\gamma = 3$. Solving the Lagrangian under the total compute constraint yields a closed-form allocation:

$$
M_j^\star \propto \left(\frac{|h_j|}{\gamma_j N_j}\right)^{\frac{\gamma_j}{\gamma_j + 2}}, \qquad C_j^\star = N_j M_j^\star \propto \left(\frac{|h_j|}{\gamma_j}\right)^{\frac{\gamma_j}{\gamma_j + 2}} N_j^{\frac{2}{\gamma_j + 2}}
$$

The solution reveals an actionable allocation pattern: cheap lower scales absorb many runs at negligible total compute, the high-leverage largest fitting scale receives only a handful of runs yet takes the largest compute share, and near-central scales with $h_j \approx 0$ need only minimal anchoring runs.

### Loss & Training
All experiments train decoder-only Llama models (RMSNorm, SwiGLU, RoPE, `p50k_base` tokenizer padded to 50,536 tokens, context length 1,024) implemented in Meta Lingua on the 100B-token subset of FineWeb-Edu. Pretraining quality is measured in bits per character (BPC) on the validation split, and downstream capabilities are evaluated via `lm-evaluation-harness` on six multiple-choice benchmarks (ARC-Easy, ARC-Challenge, BoolQ, MMLU, OpenBookQA, and PIQA).

Scale is measured by effective parameter count $N_{eff} = (3d_{ff} + 4d)dl + dv + ndl$ (excluding input embeddings, including unembedding and attention FLOPs so that $c = 6pd$ holds exactly) across seven powers of two from $2^{22} \approx 4\text{M}$ to $2^{28} \approx 268\text{M}$, partitioned into training (4M–34M), validation (67M–134M), and test (268M) scales. Models are optimized with AdamW and a Warmup-Stable-Decay (WSD) schedule up to $32 \times N_{eff}$ tokens (about 50% beyond Chinchilla-optimal), branching linear cooldowns (25% extra steps, decaying to $10^{-6}$ of peak LR over the final 20% of training) from checkpoints at $1/8 \dots 8/8$ of training; the first two checkpoints are discarded when fitting scaling laws. Random search samples seven non-architectural hyperparameters (`batch_size`, `lr`, `beta1`, `beta2`, `warmup`, `weight_decay`, `rope_theta`) plus `n_layers` and `n_heads` in the random-architecture experiments using linear, log-uniform, and logit-uniform distributions.

## Key Experimental Results

### Main Results
To test whether the cross-scale hyperparameter loss surface can be captured by an explicit parametric model, the authors fit candidate surface models on 4M–34M ladder runs (with LR decay) and evaluate BPC prediction MSE on held-out 67M, 134M, and 268M scales (Table 2; lower is better):

| Model | Target | Val 67M (MSE) | Val 134M (MSE) | Test 268M (MSE) |
|-------|--------|---------------|----------------|-----------------|
| Scaling Law | Optimal frontier only | 0.000011 | 0.000025 | 0.000020 |
| Parameters & Tokens Only | Asymptotic regime (no HPs) | 0.011471 | 0.014014 | 0.019795 |
| Polynomial | Asymptotic regime (unconstrained rank) | 0.004452 | 0.005217 | 0.008790 |
| Static | Asymptotic regime (fixed optimum & curvature) | 0.004820 | 0.005900 | 0.010027 |
| **Dynamic Optima** | Asymptotic regime (log-linear optimum shift) | **0.002824** | **0.004401** | **0.006630** |
| Dynamic Sensitivity | Asymptotic regime (power-law curvature) | 0.005413 | 0.007185 | 0.010813 |
| Dynamic | Asymptotic regime (dynamic optimum & curvature) | 0.003672 | 0.006806 | 0.010102 |
| Multilayer Perceptron | Asymptotic regime (nonlinear neural net) | 0.008866 | 0.012003 | 0.015464 |

In the Pre-Norm vs. Post-Norm case study across three separated scales—4M and 34M for fitting, 134M for validation (128 configs per scale for Pre-Norm; 511 / 512 / 128 configs for Post-Norm, costing only a handful of 1B-parameter runs in total)—all four diagnostics favor Pre-Norm. Post-Norm exhibits a narrower noisy-quadratic tail at 4M (3%–7% vs. 7%–8% for Pre-Norm) and retains a pronounced suboptimal secondary peak at 134M; both architectures lie on a single perplexity–capability curve across tasks; and Pre-Norm scales more efficiently near the observed data as well as across all scales when both architectures share a common irreducible error $\epsilon$.

### Ablation Study
Systematic ablations of the small-scale scaling-law recipe (fitted on 4M–34M, evaluated on held-out 268M) isolate the effect of parameter definitions, fitting refinements, and hyperparameter sweep size:

| Ablation Axis | Configuration / Variant | Key Observation & Quantitative Impact |
|---------------|-------------------------|---------------------------------------|
| Parameter Definition | 6 combinations of Attention / Embedding / Unembedding | Minimal impact; all 6 definitions yield reasonable scaling laws |
| Recipe Refinement: Per-Budget Tuning | Best config per $(p, d)$ budget vs. single best run per scale | Reduces 268M test extrapolation MSE by **50%** |
| Recipe Refinement: LR Decay | Linear WSD cooldown over final 20% of steps vs. constant LR | Reduces 268M test extrapolation MSE by **98%** |
| Recipe Refinement: Tied Exponents | Enforcing $\iota = \kappa$ | Inconsistent (slightly helps test MSE, hurts validation MSE) |
| Sweep Size: 4 / 16 Configs | Small random search per scale | Scaling law is completely absent or drowned out by tuning noise |
| Sweep Size: 64 Configs | Medium random search per scale | Scaling law clearly emerges, but extrapolation remains weak |
| Sweep Size: 256 Configs | Extensive random search per scale | Reaches the tuned frontier and yields an accurate scaling law |
| Sensitivity Across Scale | Score distribution from 4M to 134M / 268M | Near-optimal density peak at 268M is **$3\times$** higher than 4M; configs within 0.1 BPC of $y_*$ rise from **7.9%** to **28.1%** |

### Key Findings
- **Sweep depth determines whether a small-scale scaling law exists at all, whereas recipe tweaks only refine precision**: Even without learning rate decay, a recognizable scaling law appears once hyperparameters are thoroughly searched, whereas 4–16 configurations per scale leave nothing reliable to fit.
- **Parameter count drives the drop in effective hyperparameter dimension $\gamma$, while parameters and data jointly shrink sensitivity**: Increasing parameters from 4M to 268M pushes $\gamma$ down toward one while increasing data has a minor effect on $\gamma$; however, collapsing the gap between the 25th-percentile and minimum loss requires scaling both parameters and data together.
- **Flexible cross-scale surface models overfit and depend on optimization initialization**: Adding dynamic curvature or an MLP degrades 268M test MSE relative to Dynamic Optima and even the static quadratic, confirming that independent per-scale tuning is more robust than fitting a global hyperparameter response surface.
- **Unconstrained irreducible error $\epsilon$ distorts distant model comparisons**: Allowing separate $\epsilon$ terms makes Post-Norm appear to overtake Pre-Norm far beyond the observed scales due to sampling variance, whereas tying $\epsilon$ preserves Pre-Norm's advantage everywhere.

## Highlights & Insights
- **Inverting the conventional tuning intuition**: Practitioners typically assume small models need only quick sanity sweeps while large models demand heavy tuning; this paper shows the opposite is true because small models have higher effective dimensionality $\gamma$ and smaller near-optimal volume, while quadratic compute scaling ($c \propto p^2$) means one 1B run pays for 65,536 runs at 4M or 1,024 runs at 34M.
- **Turning hidden assumptions into falsifiable diagnostics**: Rather than treating small-scale scaling laws as black-box extrapolators, the four-step protocol checks tuning convergence, sensitivity decay, perplexity–capability alignment, and near-data scaling separately so failures pinpoint whether the issue lies in tuning, implementation, or architecture.
- **Bridging Extreme Value Theory and regression leverage for experimental design**: Combining the $M^{-2/\gamma}$ random-search convergence rate with log-linear leverage $h_j(u_\star)$ produces a clean closed-form allocation rule showing that near-central scales barely affect extrapolated accuracy and compute should concentrate at the cheap bottom and high-leverage top scales—a principle directly transferable to vision, multimodal, and RL scaling studies.

## Limitations & Future Work
- **Restricted to model-centric research**: Because the methodology relies on perplexity–capability correspondence under a fixed corpus, it breaks down for data-centric research (e.g., data filtering or mixture optimization) where pretraining loss is no longer comparable across datasets and downstream scaling laws remain unreliable.
- **Closed-form budget allocation awaits empirical end-to-end validation**: Appendix D's optimal allocation manual assumes the noiseless regime ($\sigma = 0$) to avoid heavy-tailed EVT behavior and assumes prior knowledge of $\gamma_j$ at each scale; executing and validating this protocol in practice is left to future work.
- **Test scale caps at 268M under standard parametrization**: While 4M–268M spans nearly two orders of magnitude, verifying $\gamma \to 1$ and the Pre/Post-Norm comparison directly at 1B–7B+ scales, as well as testing how $\gamma$ evolves under maximal update parametrizations ($\mu$P), remains open.

## Related Work & Insights
- **vs Kaplan et al. (2020) / Hoffmann et al. (2022) / Porian et al. (2024)**: Prior reconciliations focused on parameter counting, warmup duration, and functional forms; this work demonstrates via controlled ablations that those choices refine accuracy, whereas insufficient hyperparameter search is the primary confounder making sub-100M scaling laws appear broken.
- **vs $\mu$P (Yang et al., 2021) / Step Law (Li et al., 2025b)**: Those lines of work transfer optimal hyperparameters across scales via reparametrization or fitted hyperparameter scaling laws; this paper offers a complementary geometric explanation—many transfer heuristics work in practice largely because large models become far less sensitive to hyperparameters as $\gamma$ drops toward one.
- **vs Lourie et al. (2025a) / Mayilvahanan et al. (2025)**: These prior works established the single-scale noisy quadratic limit and fixed-data perplexity–capability correspondence respectively; this paper synthesizes both with classic scaling laws into an operational small-scale experimental methodology and cross-scale budget allocation theory.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Resolves the six-year puzzle of unreliable small-scale scaling laws through hyperparameter loss-surface geometry and derives an EVT-and-leverage closed-form budget allocation rule.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Executes thousands of controlled random-search runs across 4M–268M scales covering model ladders, random architectures, and Pre/Post-Norm, though direct 1B+ verification and executing the Appendix D protocol remain future work.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear, disciplined, and candid about statistical limits, seamlessly weaving empirical diagnostics with clean theoretical derivations.
- Value: ⭐⭐⭐⭐⭐ Delivers an immediately usable, falsifiable small-scale methodology that lowers the compute barrier for rigorous model-centric pretraining research.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Synthetic Pre-pretraining Survives Scale, but Not as a Grammatical Prior](synthetic_pre-pretraining_survives_scale_but_not_as_a_grammatical_prior.md)
- [\[NeurIPS 2025\] Memory Mosaics at Scale](../../NeurIPS2025/llm_pretraining/memory_mosaics_at_scale.md)
- [\[ICLR 2027\] SMELT: Scaling Laws for Compute-Matched MoE Looped Transformers](smelt_scaling_laws_for_compute-matched_moe_looped_transformers.md)
- [\[ICLR 2027\] Scaling Laws for Looped Mixture of Experts](scaling_laws_for_looped_mixture_of_experts.md)
- [\[ICLR 2027\] Hierarchical Residuals: A Minimalist Decoupling of Residual Width from Compute Width](hierarchical_residuals_a_minimalist_decoupling_of_residual_width_from_compute_wi.md)

</div>

<!-- RELATED:END -->
