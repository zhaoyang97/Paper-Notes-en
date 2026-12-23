---
title: >-
  [Paper Note] Primal-Dual Guided Decoding for Constrained Discrete Diffusion
description: >-
  [NeurIPS 2026][discrete diffusion models] Addressing the heavy computational overhead and auxiliary classifier dependencies of existing constrained discrete diffusion decoding, this paper introduces Stochastic Primal-Dual guided Decoding (SPDD), which reformulates constrained generation as online KL-regularized optimization via mirror descent to adaptively adjust token logits with minimal inference overhead and superior distributional fidelity.
tags:
  - "NeurIPS 2026"
  - "discrete diffusion models"
  - "constrained generation"
  - "primal-dual optimization"
  - "mirror descent"
  - "guided decoding"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/image_generation/primal-dual_guided_decoding_for_constrained_discrete_diffusion/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/image_generation/primal-dual_guided_decoding_for_constrained_discrete_diffusion/) for clean math rendering, diagrams, and cross-venue search.

# Primal-Dual Guided Decoding for Constrained Discrete Diffusion

**Conference**: NeurIPS 2026  
**arXiv**: [2605.09749](https://arxiv.org/abs/2605.09749)  
**OpenReview**: [https://openreview.net/forum?id=RdcJpbmm7F](https://openreview.net/forum?id=RdcJpbmm7F)  
**Area**: Image Generation  
**Keywords**: discrete diffusion models, constrained generation, primal-dual optimization, mirror descent, guided decoding  
**Web**: [https://en.papernotes.org/NeurIPS2026/image_generation/primal-dual_guided_decoding_for_constrained_discrete_diffusion/](https://en.papernotes.org/NeurIPS2026/image_generation/primal-dual_guided_decoding_for_constrained_discrete_diffusion/)  

## TL;DR
Addressing the heavy computational overhead and auxiliary classifier dependencies of existing constrained discrete diffusion decoding, this paper introduces Stochastic Primal-Dual guided Decoding (SPDD), which reformulates constrained generation as online KL-regularized optimization via mirror descent to adaptively adjust token logits with minimal inference overhead and superior distributional fidelity.

## Background & Motivation
Discrete diffusion models, such as Masked Diffusion Language Models (MDLM) and SEDD, have emerged as a powerful alternative to autoregressive architectures by iteratively unmasking tokens from completely masked representations using bidirectional context. This framework has demonstrated notable versatility across structured sequence generation tasks, including natural language modeling, molecular SMILES design, music playlist synthesis, and biological sequence generation. In practical deployment scenarios, however, sampled sequences must adhere to strict global property constraints—such as enforcing topical vocabulary counts in text, maintaining target molecular weight thresholds and heteroatom counts in drug design, or sustaining target subgenre composition in music playlists. Enforcing such global expectations while preserving fidelity to the model's unconstrained data distribution introduces a fundamental trade-off.

Existing steering techniques for discrete diffusion exhibit critical operational bottlenecks. Predictor- and classifier-guided formulations (such as D-CBG) necessitate training auxiliary neural networks for each desired property; furthermore, smooth first-order Taylor approximations frequently fail to elevate sparse lexical targets above sampling thresholds. Conversely, training-free alternatives like Constrained Discrete Diffusion (CDD) incorporate inner-loop Gumbel-softmax optimization at every denoising step, incurring severe computational slowdowns of $5\times$ to $20\times$ and suffering from substantial token diversity collapse when extended across heterogeneous domains.

The authors address this challenge by framing inference-time constrained generation as a KL-regularized sequence optimization problem solved online through stochastic primal-dual approximation under evolving denoising contexts. **Core idea: formulate constrained discrete diffusion as an online KL-regularized projection problem and derive closed-form additive logit biases via adaptive Lagrangian multipliers updated through mirror descent, achieving Pareto-optimal constraint satisfaction without auxiliary models or inner-loop optimization.**

## Method

### Overall Architecture
During the reverse diffusion process in masked discrete diffusion (MDLM), sequences evolve from a fully masked state $x_T = [\texttt{M}]^L$ to a clean output $x_0$. Each candidate token $j$ at sequence position $\ell$ contributes a non-negative attribute score $b_{\ell j} \ge 0$, and the generation objective requires the expected total sequence score to satisfy $\sum_{\ell=1}^L \sum_{j=1}^V b_{\ell j} r(x_0^\ell = j) \ge R$. To satisfy this target while minimizing deviation from the pre-trained diffusion distribution $p_\theta(x_{0:T})$, the algorithm derives an additive dual logit bias $\lambda_{t+1} b_{\ell j}$ via first-order optimality, iteratively updating the dual multiplier $\lambda_t$ according to the running deficit in constraint satisfaction.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Fully masked sequence x_T & initial dual multiplier λ_T"] --> B["Stage 1: Additive Dual Logit Bias Injection<br/>Adjust unmasked token distribution via current λ"]
    B --> C["Stage 2: Categorical Distribution Sampling<br/>Unmask candidate positions and fix committed tokens"]
    C --> D["Stage 3: Constraint Slack Evaluation & Mirror Descent<br/>Evaluate cumulative deficit and adaptively update λ_t"]
    D -->|Step t > 0| B
    D -->|Denoising completes at t=0| E["Constraint-satisfying high-fidelity discrete sequence x_0"]
```

### Key Designs

**1. KL-Regularized Projection & Closed-Form Logit Bias: External Energy Field Steering**

To eliminate auxiliary discriminator training and expensive iterative inner loops, the target distribution $r(x_{0:T})$ is restricted to the Markov factorization matching the base diffusion model, minimizing trajectory-level divergence $D_{\mathrm{KL}}(r(x_{0:T}) \,||\, p_\theta(x_{0:T}))$ subject to linear constraints. Because committed tokens remain permanently unmasked under the absorbing-state assumption, token log-probabilities observed at each reverse step are treated as fixed constants. Introducing Lagrangian multiplier $\lambda_{t+1} \ge 0$, first-order optimality yields an exponential reweighting of sampling probabilities at masked positions:

$$a_{\ell j}^t = \frac{p_\theta(x_t^\ell = j \mid x_{t+1}) e^{\lambda_{t+1} b_{\ell j}}}{\sum_{i=1}^V p_\theta(x_t^\ell = i \mid x_{t+1}) e^{\lambda_{t+1} b_{\ell i}}}$$

In log-probability (logit) space, this corresponds to adding an explicit linear bias term $\lambda_{t+1} b_{\ell j}$. From an energy-based modeling perspective, this term operates as an external field on the unconstrained model's energy landscape, making constraint-favoring tokens energetically cheaper and steering sampling trajectories with minimal distributional disruption.

**2. Online Mirror Descent Multiplier Adaptation: Closed-Loop Deficit Tracking**

Static scalar biases cannot adapt to stochastic generation trajectories, often leading to either insufficient early steering or severe post-satisfaction overshooting that degrades coherence. The method resolves this by applying mirror descent with Bregman divergence induced by negative entropy $h(\lambda) = \lambda \ln \lambda - \lambda$ to the inner dual problem, yielding a closed-form recursive update rule:

$$\lambda_t = \lambda_T \exp\left\{ -\eta \sum_{\tau=t}^{T-1} \sum_{\ell=1}^L \sum_{j=1}^V \left(b_{\ell j} - \frac{R}{L}\right) a_{\ell j}^\tau \right\}$$

When sampled tokens lag behind the prorated per-position target $R/L$, the multiplier $\lambda_t$ scales up exponentially, amplifying the steering pressure toward high-scoring tokens. As soon as the cumulative contribution matches or exceeds the required threshold, $\lambda_t$ decays toward zero, releasing control back to the unconstrained model distribution to preserve natural syntax and termination tokens.

**3. Multi-Regime Slack Formulations & Optimistic Mirror Descent (OMD): Temporal Deficit Compensation**

Distributing the global requirement uniformly as $R/L$ (accumulated slack) delivers stable, conservative target tracking with minimal KL divergence, but may respond sluggishly under sparse token distributions. The paper introduces instantaneous slack and an anticipation-driven variant via Optimistic Mirror Descent (OMD). OMD incorporates a step-wise prediction of future attribute shortfalls $M_\tau = R - \sum_{\ell \in \text{masked}} \sum_j p_\theta(x_\tau^\ell = j \mid x_{\tau+1}) b_{\ell j}$:

$$\lambda_t = \lambda_T \exp\left\{ -\eta \sum_{\tau=t}^{T-1} \left[ \left(\sum_{\ell=1}^L \sum_{j=1}^V b_{\ell j} a_{\ell j}^\tau - R\right) - M_\tau + M_{\tau+1} \right] \right\}$$

By annealing future predictions early when model uncertainty is elevated and activating sharper corrections in later steps, OMD eliminates overshooting and prevents linguistic degradation while satisfying the target threshold.

**4. Theoretical Constraint Violation & Regret Guarantees: Rigorous Trade-off Characterization**

Under weak temporal consistency (modeling reverse-step logit increments as bounded Gaussian drifts with near-zero spatial covariance), the authors establish formal theoretical guarantees: expected constraint violation is upper-bounded by $\mathcal{O}\left(\frac{1}{\eta} \log \frac{\eta + 1}{b_{\max} - R/L}\right)$, proving that increasing step size $\eta$ monotonically suppresses violations. Concurrently, the regret against the optimal static allocation policy grows as $\mathcal{O}\left(\frac{\lambda_T}{\eta} e^{\eta L T \max |b_{\ell j} - R/L|}\right)$. This theoretically validates $\eta$ as a single, smooth knob governing the Pareto frontier between constraint satisfaction and distributional fidelity.

### Loss & Training
SPDD is an inference-time guided decoding framework; **the underlying discrete diffusion backbone (MDLM) requires no parameter fine-tuning or retraining**. The algorithm requires only an offline token-level score vector $b_{\ell j}$ (e.g., target vocabulary indicators, atomic weights, or cluster subgenre proportions). When enforcing simultaneous multi-objective constraints (such as molecular weight $\mathrm{MW} \ge 350$ and heteroatom count $\#(N+O) \ge 5$), each constraint maintains its own multiplier and step size $(\lambda_i, \eta_i)$, combining linearly as $\sum_i \lambda_i b_{\ell j}^{(i)}$ with native compositional support.

## Key Experimental Results

### Main Results
The method was evaluated across three distinct sequence domains: sparse counting in topical text generation (TinyStories, requiring $\ge 10$ ocean-related tokens), dense additive properties under syntactic validity constraints in molecular generation (ZINC20, enforcing molecular weight $\mathrm{MW} \ge 350$), and noisy indirect cluster steering in music playlist generation (LSH audio clusters targeting specific subgenres). Baselines include unconstrained MDLM, static logit bias, classifier guidance (D-CBG), and constrained discrete diffusion (CDD).

| Domain & Benchmark | Metric | Unconstrained | Static Bias | Classifier (D-CBG) | Constrained (CDD) | SPDD (Ours) |
|---|---|---|---|---|---|---|
| **Topical Text** (TinyStories) | Pass% (Satisfaction) ↑ | 0.50% | 81.90% | 0.00% | 38.00% | **92.10%** |
| | Unigram KL Divergence ↓ | — | 0.706 | 0.127 | 0.221 | **0.420** |
| **Molecular SMILES** (ZINC20) | Pass% ($\text{MW} \ge 350$) ↑ | 29.40% | 41.40% | 42.80% | 42.20% | **48.50%** |
| | Unigram KL Divergence ↓ | — | 0.019 | 0.035 | 0.034 | 0.096 |
| **Music Playlist** (Cluster Tracks) | Pass% (Subgenre Sat.) ↑ | 1.14% | 1.72% | 1.92% | 9.18% | **9.28%** |
| | Unigram KL Divergence ↓ | — | 0.003 | 0.115 | 0.779 | **0.355** |
| **Relative Inference Latency** | Sampling Cost (Sample $\times$) | 1.00× | 1.03× | 1.09× | 7.28× | **1.03×** |
| **Auxiliary Training Cost** | Training Overhead (Train) | none | none | requires classifier | none | **none** |

### Ablation Study
On the TinyStories ocean-steering setup ($R=10$, sample size $N=1000$), the ablation table compares different slack update regimes and calibration step sizes $\eta$ across satisfaction, GPT-2 perplexity (PPL), distinct 2-gram diversity (Dist-2), and KL divergence:

| Slack Mode | Step Size $\eta$ | Mean Ocean Tokens | Pass% ↑ | PPL ↓ | Dist-2 ↑ | KL Divergence ↓ | Note |
|---|---|---|---|---|---|---|---|
| **Accumulated** | 0.1 | 6.5 ± 4.0 | 20.5% | 25.5 | 0.185 | **0.281** | Minimal distortion, gentle ramp |
| **Accumulated** | 0.5 | 9.5 ± 2.6 | 46.9% | 25.6 | 0.181 | 0.365 | Closely tracks target $R=10$ |
| **Accumulated** | 1.0 | 10.5 ± 2.0 | 67.6% | 25.7 | 0.180 | 0.402 | Consistent satisfaction gain |
| **Accumulated** | 2.0 | 11.0 ± 1.7 | 92.1% | 25.3 | 0.175 | 0.420 | Best balance of pass and fidelity |
| **Instantaneous** | 0.5 | 21.4 ± 4.4 | 100.0% | 23.0 | 0.159 | 0.890 | Aggressive bang-bang, heavy overshoot |
| **Optimistic (OMD)** | 0.1 | 10.6 ± 5.4 | 53.1% | 24.8 | 0.176 | 0.399 | Outperforms early modes at low $\eta$ |
| **Optimistic (OMD)** | 0.5 | 21.3 ± 4.3 | 100.0% | 23.2 | 0.158 | 0.898 | Predictive correction dampens bias |

### Key Findings
- **Decisive Superiority on Sparse Lexical Constraints**: In text steering, D-CBG failed completely (0.00% Pass) because first-order Taylor approximations over-smoothed gradient signals across the 8,192-token vocabulary. In contrast, SPDD directly modulated unnormalized logits via exponential dual scaling, reaching 92.10% satisfaction.
- **Dramatically Lower Inference Latency than CDD**: While CDD achieved moderate steering, its inner-loop Gumbel-softmax optimization inflated wall-clock inference time by $7.28\times$ and triggered severe token-diversity collapse on playlist completion; SPDD required only scalar logit addition ($1.03\times$ latency) with less than half of CDD's KL divergence.
- **Native Multi-Constraint Composition**: When simultaneously enforcing $\text{MW} \ge 350$ and $\#(N+O) \ge 8$ in molecular generation, single-objective baselines collapsed to $\le 17\%$ joint pass rates. SPDD sustained 34.4% joint satisfaction, outperforming a joint-classifier D-CBG baseline (25.1%) without requiring retrained multi-label discriminators.

## Highlights & Insights
- **Seamless Fusion of Online Convex Optimization and Discrete Diffusion**: By recognizing that absorbing-state discrete diffusion permanently commits unmasked tokens, the authors elegantly map reverse sampling onto online resource allocation under evolving bandit feedback, yielding closed-loop mirror descent dynamics in logit space.
- **Zero-Shot Transfer Across Model Scales**: SPDD transferred seamlessly to LLaDA-8B, an 8-billion-parameter masked diffusion language model, without parameter modification or fine-tuning, achieving a 100% lexical pass rate through test-time logit intervention alone.
- **Plug-and-Play Multi-Objective Scalability**: Unlike classifier guidance requiring combinatorial retrained networks for multi-attribute generation, SPDD scales linearly by adding independent Lagrange multipliers, establishing an adaptable decoding interface for scientific sequence discovery.

## Limitations & Future Work
- **Absorbing-State Irreversibility**: The formulation assumes standard absorbing-state diffusion where early token commitments cannot be revisited; catastrophic early commitments under noisy slack updates cannot be retracted during later steps.
- **Dependence on Decomposable Token Scores**: Properties that resist linear token-level decomposition (such as drug likeness QED or holistic syntactic coherence) necessitate heuristic localized surrogates, which may degrade steering precision.
- **Repetition Artifacts on Large Backbones**: In unconstrained 8B models like LLaDA-8B, aggressive dual bias can trigger degenerate token repetitions without supplementary top-$k$ or repetition-penalty sampling schedules.

## Related Work & Insights
- **vs CDD (Cardei et al., 2025)**: CDD avoids training but relies on per-step inner-loop gradient ascent, causing $5\times$ to $20\times$ inference overhead and optimization instability; SPDD delivers closed-form multiplier updates with near-zero runtime overhead.
- **vs D-CBG (Schiff et al., 2025)**: D-CBG requires training task-specific classifiers whose gradient approximations fail on sparse targets; SPDD operates without auxiliary models and preserves sharp steering on localized subsets.
- **vs Autoregressive Constrained Decoding (e.g., NeuroLogic, FUDGE)**: Left-to-right autoregressive heuristics rely on sequential beam expansions that cannot exploit bidirectional contexts; SPDD establishes a mathematically grounded dual guidance framework tailored for non-autoregressive discrete diffusion.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Establishes a pioneering online primal-dual mirror descent formulation for constrained discrete diffusion decoding with rigorous theoretical bounds.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across text, molecules, and playlist generation, complete with zero-shot 8B scaling, dual-constraint composition, and empirical validation of theoretical assumptions.
- Writing Quality: ⭐⭐⭐⭐⭐ Mathematically rigorous, elegantly structured, and clearly motivated with insightful qualitative and quantitative analyses.
- Value: ⭐⭐⭐⭐⭐ Delivers a lightweight, practical, and theoretically grounded decoding framework that substantially bridges the gap between discrete diffusion theory and controllable real-world generation.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Support Before Frequency in Discrete Diffusion](https://en.papernotes.org/NeurIPS2026/interpretability/support_before_frequency_in_discrete_diffusion/)
- [\[NeurIPS 2026\] Neural-Visual Decoding via Cognitive-guided Adaptive Blurring and Information-Constrained Alignment](https://en.papernotes.org/NeurIPS2026/others/neuralvisual_decoding_via_cognitiveguided_adaptive_blurring_and_information/)
- [\[NeurIPS 2026\] Tempered Guided Diffusion](https://en.papernotes.org/NeurIPS2026/generative_models/tempered_guided_diffusion/)
- [\[NeurIPS 2026\] On the Error Correcting Effects of Stochasticity in Discrete Diffusion](https://en.papernotes.org/NeurIPS2026/generative_models/on_the_error_correcting_effects_of_stochasticity_in_discrete_diffusion/)
- [\[NeurIPS 2026\] When Copying Is Hard: Copy-Constrained Decoding for Exact Span Reproduction](https://en.papernotes.org/NeurIPS2026/llm_nlp/when_copying_is_hard_copy-constrained_decoding_for_exact_span_reproduction/)

</div>

<!-- RELATED:END -->
