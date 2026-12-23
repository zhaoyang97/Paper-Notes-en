---
title: >-
  [Paper Note] Consolidating Rewarded Perturbations for LLM Post-Training
description: >-
  [NeurIPS 2026][Others][Gradient-free Optimization] CoRP replaces prediction-level ensembling of rewarded weight perturbations with a single deployable update via compatibility-aware reweighting and held-out gating.
tags:
  - NeurIPS 2026
  - Others
  - Post-training
  - Gradient-free Optimization
  - Model Merging
date: 2026-10-29
content_hash: 8433f688f38a9a2e
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_alignment/consolidating_rewarded_perturbations_for_llm_post_training/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_alignment/consolidating_rewarded_perturbations_for_llm_post_training/) for clean math rendering, diagrams, and cross-venue search.

# Consolidating Rewarded Perturbations for LLM Post-Training

**Conference**: NeurIPS 2026  
**arXiv**: [2605.31494](https://arxiv.org/abs/2605.31494)  
**Code**: [https://github.com/oooranz/CoRP](https://github.com/oooranz/CoRP)  
**Area**: LLM Alignment  
**Keywords**: LLM post-training, gradient-free optimization, weight perturbation consolidation, compatibility-aware reweighting, validation gate  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_alignment/consolidating_rewarded_perturbations_for_llm_post_training/](https://en.papernotes.org/NeurIPS2026/llm_alignment/consolidating_rewarded_perturbations_for_llm_post_training/)  

## TL;DR
Addressing the prohibitive test-time compute of prediction-level ensembling in weight-space post-training (e.g., RandOpt), CoRP introduces a gradient-free consolidation operator that uncovers the reproducible low-rank geometry of rewarded Gaussian perturbations, combines compatibility-aware reweighting with held-out validation gating, and deploys a single consolidated model that achieves over half of the 50-pass ensemble gain at one forward pass per test example using 1/10th the perturbation budget.

## Background & Motivation
Post-training is widely framed as an iterative sample-score-update loop implemented through gradient descent. The dominant contemporary paradigms—reinforcement learning with verifiable rewards (RLVR) and on-policy distillation (OPD)—rely on back-propagating token- or trajectory-level feedback directly into model parameters. Extensive mechanistic studies on chain-of-thought elicitation and reasoning fine-tuning suggest that post-training largely functions by exposing and stabilizing capabilities already made accessible during pretraining rather than creating novel functional circuits from scratch. Guided by this perspective, recent work such as RandOpt shifts the search arena from output token space to weight space: sampling isotropic Gaussian perturbations around the pretrained base model, identifying top-performing task specialists on a compact support set, and ensembling their predictions via majority voting at test time.

Despite matching or exceeding PPO and GRPO under compute-matched settings without computing any gradients through the language model, RandOpt's prediction-level ensemble incurs severe deployment liabilities. Attaining competitive performance requires ensembling $K \approx 50$ distinct models, necessitating 50 full forward passes per test query. Furthermore, discrete prediction voting cannot cleanly generalize to open-ended, free-form text generation. A natural alternative is to fold the rewarded perturbation population into a single consolidated weight update. However, independent Gaussian directions in billion-dimensional parameter spaces are almost mutually orthogonal; naive reward-weighted averaging causes complementary specialist directions to cancel rather than reinforce each other. Concurrently, established model merging techniques (such as TIES or DARE) rely on coordinate signs and curvature estimates tailored for independently fine-tuned checkpoints, which fail to transfer to randomly drawn perturbation populations.

Across 25 model-task pairs spanning five model families and five reasoning tasks, a split-half reliability diagnostic reveals that rewarded perturbations consistently exhibit a statistically significant, reproducible low-rank subspace structure in 100% of cases, whereas a reproducible mean consensus direction emerges in only 40% of cases. This fundamental geometric property indicates that the useful signal is distributed across a family of compatible directions rather than concentrated along a single mean. **Core idea: decompose the consolidation of rewarded perturbations into a provisional reward-weighted proposal followed by compatibility-aware reweighting based on directional alignment and orthogonal dispersion, guarded by a held-out validation gate that strictly penalizes regressions.**

## Method

### Overall Architecture
CoRP (Consolidating Rewarded Perturbations) converts a population of sampled and evaluated weight perturbations $\mathcal{P} = \{(\Delta_i, r_i)\}_{i=1}^N$ into a single deployable parameter update $\bar{\Delta}$, yielding an adapted model $\hat{\theta} = \theta_0 + \eta \bar{\Delta} / \|\bar{\Delta}\|$ that executes in a single forward pass per test input. CoRP splits a small task support set $D_{\mathrm{sup}}$ (e.g., 200 examples) into three disjoint subsets: construction fold $A$, gating validation fold $B$, and probe fold $P$.

The overall pipeline proceeds across two sequential weighting stages followed by validation gating and optional local centering iterations: first, computing an initial proposal direction from elite perturbations on fold $A$ via exponential reward tilting; second, reweighting perturbations based on their directional alignment and orthogonal dispersion relative to the proposal to prevent destructive interference; third, screening candidate updates through a held-out validation gate that penalizes regressions and calibrating step size on the probe fold; and finally, optionally running multi-round covariance-adaptive exploration around the accepted weight center.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    In["Pretrained Weights & Support Folds<br/>θ0 with split folds A, B, P"] --> S1["Reward-Weighted Proposal<br/>Filter top-q quantile & tilt via softmax"]
    S1 --> S2["Compatibility-Aware Reweighting<br/>Penalize orthogonal dispersion & promote alignment"]
    S2 --> S3["Held-Out Validation Gate<br/>Score constructive fixes & prune regressions"]
    S3 --> S4["Local Centering Iteration<br/>Low-rank covariance-adaptive exploration"]
    S4 --> Out["Single-Model Deployment<br/>θ^ = θ0 + η Δ¯ / ‖Δ¯‖"]
```

### Key Designs

**1. Reward-Weighted Proposal: Filtering elite populations and extracting a provisional mean direction**

Directly aggregating all sampled perturbations introduces substantial unstructured noise. CoRP first restricts the candidate population to the elite top-$q$ reward quantile on construction fold $A$, defined as $E_q = \{i : r_i \ge \tau_q\}$. To accentuate the influence of top-tier performers while maintaining population smoothness, an exponential reward-tilted weight with inverse temperature $\beta > 0$ forms a provisional proposal direction $m^{(1)}$:

$$w_i^{(1)} = \frac{\exp(\beta r_i)\,\mathbf{1}[i \in E_q]}{\sum_{j} \exp(\beta r_j)\,\mathbf{1}[j \in E_q]}, \qquad m^{(1)} = \sum_{i=1}^N w_i^{(1)} \Delta_i$$

While $m^{(1)}$ summarizes what is individually beneficial on the support set, it only reflects individual usefulness and cannot guarantee that these directions can be combined without mutual interference.

**2. Compatibility-Aware Reweighting: Jointly optimizing alignment and penalizing orthogonal dispersion**

A perturbation may attain a high reward on the support set while projecting significant variance into directions incompatible with the rest of the elite population. To suppress destructive interference, CoRP computes two geometric metrics for each elite perturbation: cosine similarity against the provisional proposal $a_i = \cos(\Delta_i, m^{(1)})$ (measuring directional support), and residual squared norm in the orthogonal subspace $d_i = \|\Delta_i - \Pi_{m^{(1)}}\Delta_i\|^2$ (measuring orthogonal dispersion). Both metrics are standardized via $z$-score normalization across $E_q$ and incorporated into the second-pass exponent:

$$w_i^{(2)} = \frac{\exp\left(\beta r_i + \gamma_a z(a_i) - \gamma_d z(d_i)\right)\mathbf{1}[i \in E_q]}{\sum_j \exp\left(\beta r_j + \gamma_a z(a_j) - \gamma_d z(d_j)\right)\mathbf{1}[j \in E_q]}$$

Here, $\gamma_a$ rewards perturbations that reinforce the shared consensus, while $\gamma_d$ aggressively downweights perturbations injecting substantial orthogonal mass. The resulting consolidated direction $\bar{\Delta} = \sum_{i=1}^N w_i^{(2)} \Delta_i$ establishes a coherent update vector specifically designed for random perturbation populations.

**3. Held-Out Validation Gate: Regression penalization and probe step-size calibration**

Optimizing aggregation parameters purely on construction data risks empirical overfitting. CoRP implements a strict cross-validation gate on held-out folds $B$ and $P$. Candidate parameter combinations $(q, \beta, \eta)$ constructed from fold $A$ are evaluated on validation fold $B$ using a constructive score $s^B$ and a lower confidence bound (LCB) on accuracy improvement:

$$s^A(q, \beta, \eta) = \frac{|F^A(q, \beta, \eta)| - \lambda |G^A(q, \beta, \eta)|}{|A|}, \qquad \widehat{\mathrm{LCB}} = \widehat{\Delta\mathrm{Acc}} - z_{\mathrm{LCB}}\,\widehat{\mathrm{SE}}(\Delta\mathrm{Acc})$$

where $F$ denotes the set of newly corrected examples, $G$ represents regression examples (instances correctly solved by base model $\theta_0$ but failed by the adapted model), and $\lambda = 2.0$ penalizes regressions. A candidate is accepted only if its constructive score on fold $B$ is strictly positive and its one-sided 95% normal-approximation LCB on accuracy delta is positive. If no candidate passes the gate, CoRP abstains and cleanly defaults to $\theta_0$. For accepted candidates, step size multiplier $\alpha$ is calibrated across a discrete multiplier grid $\{\alpha_j\}$ using probe fold $P$.

**4. Local Centering Iteration: Multi-round exploration via low-rank adaptive covariance**

An accepted update relocates the parameter center from $\theta_0$ to $\theta_1$, altering the local optimization landscape. CoRP supports iterative exploration around the new center. Subsequent perturbation rounds draw local perturbations $\Delta_j^{\mathrm{loc}} \sim \mathcal{N}(0, \rho_t^2 \Sigma_t)$, where proposal covariance $\Sigma_t$ adapts to the preceding round's geometry:

$$\Sigma_t = \lambda_{\mathrm{iso}} I_d + (1 - \lambda_{\mathrm{iso}}) U_t \Lambda_t U_t^\top$$

Here, $(U_t, \Lambda_t)$ corresponds to the rank-$r$ ($r=8$) truncated eigendecomposition of the compatibility-weighted second-moment matrix of the previous round's elite perturbations, while $\lambda_{\mathrm{iso}} = 0.5$ maintains isotropic exploration breadth. Crucially, the covariance governs only the proposal sampling distribution and is not written into the deployed weights. The resulting candidate must independently pass the held-out validation gate on fresh splits before advancing to $\theta_{t+1}$.

## Key Experimental Results

### Main Results
Evaluations span five instruction-tuned models across three model families (Qwen2.5-0.5B/1.5B/3B, OLMo3-7B, Llama-3.1-8B) on five distinct benchmarks: arithmetic search (Countdown), grade-school math (GSM8K), Olympiad-level mathematical reasoning (OlympiadBench), creative writing (ROCStories), and Python code generation (MBPP). CoRP utilizes a sampling budget of $N=500$ (1/10th of RandOpt) and operates strictly at single-inference cost ($K=1$).

| Model | Method | Training FLOPs | Inference Passes | 25-Pair Avg | Countdown | GSM8K | OlyBench | ROCStories | MBPP |
|---|---|---|---|---|---|---|---|---|---|
| **All Models (25-Pair Avg)** | Base | – | 1 | 41.9 | – | – | – | – | – |
| | PPO | $1\times 10^6$ | 1 | 47.7 | – | – | – | – | – |
| | GRPO | $1\times 10^6$ | 1 | 48.8 | – | – | – | – | – |
| | RandOpt (K=1) | $1\times 10^6$ | 1 | 43.5 | – | – | – | – | – |
| | RandOpt (K=50) | $1\times 10^6$ | 50 | **56.3** | – | – | – | – | – |
| | **CoRP (Ours)** | $\mathbf{1\times 10^5}$ | **1** | **50.0** | – | – | – | – | – |
| **Qwen2.5-3B-Inst** | Base | – | 1 | 59.7 | 10.0 | 79.8 | 24.5 | 54.7 | 69.5 |
| | PPO | $1\times 10^6$ | 1 | 55.6 | 35.3 | 83.1 | 34.4 | 49.0 | 76.3 |
| | GRPO | $1\times 10^6$ | 1 | 55.6 | 32.6 | 83.2 | 29.0 | 56.3 | 77.0 |
| | RandOpt (K=1) | $1\times 10^6$ | 1 | 49.1 | 10.4 | 81.4 | 30.3 | 54.6 | 69.1 |
| | RandOpt (K=50) | $1\times 10^6$ | 50 | 59.4 | 58.4 | 87.1 | 39.2 | 56.5 | 75.9 |
| | **CoRP (Ours)** | $\mathbf{1\times 10^5}$ | **1** | **56.2** | 36.9 | 82.3 | 32.5 | 59.1 | 70.3 |
| **OLMo3-7B-Inst** | Base | – | 1 | 61.3 | 64.8 | 82.9 | 28.7 | 64.0 | 65.9 |
| | PPO | $1\times 10^6$ | 1 | 63.4 | 69.0 | 88.4 | 28.0 | 64.7 | 67.7 |
| | GRPO | $1\times 10^6$ | 1 | 64.0 | 68.5 | 87.0 | 27.9 | 65.8 | 70.8 |
| | RandOpt (K=1) | $1\times 10^6$ | 1 | 64.2 | 74.4 | 83.2 | 37.5 | 64.2 | 66.5 |
| | RandOpt (K=50) | $1\times 10^6$ | 50 | 70.0 | 85.0 | 89.5 | 35.4 | 64.5 | 75.1 |
| | **CoRP (Ours)** | $\mathbf{1\times 10^5}$ | **1** | **67.4** | 78.9 | 84.8 | 39.2 | 64.8 | 69.1 |

### Ablation Study
A component ablation across model scales (Qwen2.5-3B and OLMo3-7B) and task formats (GSM8K and ROCStories) confirms the role of each architectural component (reporting test accuracy and delta $\Delta$ relative to base).

| Configuration | Qwen-3B GSM8K | Qwen-3B ROCStories | OLMo-7B GSM8K | OLMo-7B ROCStories | Note |
|---|---|---|---|---|---|
| **Base** | 79.81 (–) | 54.73 (–) | 82.92 (–) | 64.04 (–) | Pretrained instruction-tuned base model |
| **reward only ($\gamma_a=\gamma_d=0$)** | 80.97 (+1.16) | 54.70 (-0.03) | 84.16 (+1.24) | 63.31 (-0.73) | Naive exponential reward weighting without compatibility |
| **reward + alignment ($\gamma_d=0$)** | 80.89 (+1.08) | 53.97 (-0.76) | 84.69 (+1.77) | 62.82 (-1.22) | Promotes alignment but omits orthogonal dispersion penalties |
| **reward + dispersion ($\gamma_a=0$)** | 79.76 (-0.05) | 54.66 (-0.07) | 84.57 (+1.65) | 63.40 (-0.64) | Penalizes dispersion without a grounded proposal anchor |
| **no gate (w/o validation gate)** | 80.67 (+0.86) | 54.59 (-0.14) | 85.63 (+2.71) | 63.66 (-0.38) | Omits held-out LCB and regression checks; exhibits regressions |
| **no iteration (single round)** | 82.31 (+2.50) | 56.71 (+1.98) | 84.82 (+1.90) | 64.61 (+0.57) | Terminates after first consolidated update |
| **Full CoRP** | **82.31 (+2.50)** | **59.11 (+4.38)** | **84.82 (+1.90)** | **64.81 (+0.77)** | Full pipeline: compatibility reweighting, gating & iteration |

### Key Findings
- **Bridging the Ensemble Gap with Single Inference**: Across 25 benchmark pairs, CoRP averages 50.0 points, outperforming the single-perturbation baseline RandOpt $K=1$ (43.5) by +6.5 points, surpassing compute-matched PPO (47.7) and GRPO (48.8), and recovering over 56% of the 50-pass majority vote ensemble gain (56.3) at one forward pass per test sample.
- **Order-of-Magnitude Compute Reduction**: CoRP operates effectively with only $N=500$ perturbations—one-tenth of RandOpt's initial budget ($N=5000$)—saving 90% of perturbation scoring FLOPs while cutting inference forward passes by 98% relative to the 50-pass ensemble.
- **Genuine Reasoning Repairs vs. Format Artifacts**: Error composition analyses show that on hard mathematical tasks like Countdown and OlympiadBench, performance gains are predominantly driven by genuine reasoning fixes (cases where the base model fails on answer content and CoRP succeeds) rather than superficial format alignment.
- **Failure of Standard Merging on Perturbations**: Direct comparisons with naive averaging, top-$r$ principal subspace projection, and TIES-style coordinate sparsification demonstrate that standard checkpoint-merging operators underperform or actively degrade performance (e.g., TIES drops ROCStories by -1.72%), because coordinate signs and magnitudes in random Gaussian perturbations lack the semantic structure present in fine-tuned models.

## Highlights & Insights
- **Empirical Confirmation of Low-Rank Geometry in Perturbation Space**: By evaluating split-half reliability statistics, the authors provide definitive empirical evidence that rewarded Gaussian perturbations concentrate useful variation on a shared low-rank subspace across 25 of 25 model-task pairs, laying a mathematical foundation for parameter-space consolidation.
- **Principled Two-Pass Weighting Formula**: The formulation elegantly separates individual utility from collective compatibility through directional cosine alignment and orthogonal variance penalization, preventing destructive cancellation among mutually orthogonal specialists without computing curvature matrices.
- **Risk-Averse Gating with Abstention Capability**: The validation gate rigorously couples a regression-penalized constructive score with statistical lower confidence bounds, allowing the method to gracefully abstain and preserve the base model when no stable candidate emerges.

## Limitations & Future Work
- **Dependency on Verifiable Rewards and Support Sets**: Like RandOpt and RLVR, CoRP requires verifiable rewards or ground-truth execution signals on a small support set, limiting its direct applicability to open-ended conversational tasks lacking automatic verifiers.
- **Performance Gap on Sub-Billion Models**: The gap between CoRP and the 50-pass ensemble is notably larger on smaller models (e.g., Qwen2.5-0.5B), where rewarded perturbations act as highly disparate, disjoint specialists that resist compression into a single vector.
- **Hybrid Trajectory-and-Weight Search**: Integrating weight-space perturbation consolidation with output-space exploration (e.g., combining CoRP with RLVR or on-policy distillation) represents a promising frontier for post-training.

## Related Work & Insights
- **vs RandOpt (Gan & Isola, 2026)**: RandOpt demonstrated that diverse task specialists are dense around pretrained base weights but relied on a 50-pass inference-time majority vote. CoRP identifies the low-rank structure of this population and consolidates it into a single deployable model, lowering inference cost by 50x and training budget by 10x.
- **vs Parameter-Space Model Merging (TIES / DARE / Model Soups)**: Conventional model merging methods operate on independently fine-tuned checkpoints whose disagreements reflect trained task vectors. CoRP introduces alignment-dispersion reweighting specifically designed for random Gaussian perturbations, where coordinate signs and magnitudes carry no intrinsic semantic meaning.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ [Pioneers the consolidation of random weight-space perturbations into a single deployable model, resolving the inference bottleneck of weight-space search]
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ [Rigorous evaluation across 5 model architectures, 5 tasks, 25 pairs, with split-half geometric diagnostics and detailed error decompositions]
- Writing Quality: ⭐⭐⭐⭐⭐ [Clear mathematical formalization, elegant prose, and rigorous presentation of statistical and geometric findings]
- Value: ⭐⭐⭐⭐⭐ [Offers a highly practical, gradient-free post-training alternative for edge deployment and compute-constrained environments]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Geometry Conflict: Explaining and Controlling Forgetting in LLM Continual Post-Training](geometry_conflict_explaining_and_controlling_forgetting_in_llm_continual_post_tr.md)
- [\[NeurIPS 2026\] SCOPE-RL: Stable and Quantitative Control of Policy Entropy in RL Post-Training](https://en.papernotes.org/NeurIPS2026/llm_alignment/scope-rl_%E5%9F%BA%E4%BA%8E%E6%B8%A9%E5%BA%A6%E8%87%AA%E9%80%82%E5%BA%94%E6%AD%A3%E6%A0%B7%E6%9C%AC%E7%9A%84%E7%AD%96%E7%95%A5%E7%86%B5%E7%A8%B3%E5%AE%9A%E4%B8%8E%E5%AE%9A%E9%87%8F%E6%8E%A7%E5%88%B6/)
- [\[ICLR 2026\] Spectrum Tuning: Post-Training for Distributional Coverage and In-Context Steerability](../../ICLR2026/llm_alignment/spectrum_tuning_post-training_for_distributional_coverage_and_in-context_steerab.md)
- [\[NeurIPS 2025\] Trajectory Balance with Asynchrony: Decoupling Exploration and Learning for Fast, Scalable LLM Post-Training](../../NeurIPS2025/llm_alignment/trajectory_balance_with_asynchrony_decoupling_exploration_and_learning_for_fast_.md)
- [\[ICLR 2026\] Fluent Alignment with Disfluent Judges: Post-training for Lower-Resource Languages](../../ICLR2026/llm_alignment/fluent_alignment_with_disfluent_judges_post-training_for_lower-resource_language.md)

</div>

<!-- RELATED:END -->
