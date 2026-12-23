---
title: >-
  [Paper Note] Steering Recurrent Reasoners at Inference Time with Readout Feedback
description: >-
  [ICLR 2027][LLM Reasoning][Recurrent Reasoning] Readout Feedback (RoFB) converts intermediate readout probability disagreements into manifold tangent-space repulsive coupling forces to steer frozen recurrent reasoners at test time, outperforming longer rollouts and voting on 4 of 6 model-task pairs.
tags:
  - ICLR 2027
  - LLM Reasoning
  - Recurrent Reasoning
  - Test-Time Control
  - Readout Feedback
date: 2026-12-19
content_hash: 9bb81cf1ce682d29
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_reasoning/steering_recurrent_reasoners_at_inference_time_with_readout_feedback/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_reasoning/steering_recurrent_reasoners_at_inference_time_with_readout_feedback/) for clean math rendering, diagrams, and cross-venue search.

# Steering Recurrent Reasoners at Inference Time with Readout Feedback

**Conference**: ICLR 2027  
**arXiv**: [2608.24136](https://arxiv.org/abs/2608.24136)  
**OpenReview**: [https://openreview.net/forum?id=uGG2zuJPp4](https://openreview.net/forum?id=uGG2zuJPp4)  
**Area**: LLM Reasoning  
**Keywords**: recurrent reasoning models, inference-time control, readout feedback, latent space clustering, test-time compute  
**Web**: [https://en.papernotes.org/ICLR2027/llm_reasoning/steering_recurrent_reasoners_at_inference_time_with_readout_feedback/](https://en.papernotes.org/ICLR2027/llm_reasoning/steering_recurrent_reasoners_at_inference_time_with_readout_feedback/)  

## TL;DR
This paper introduces Readout Feedback (RoFB), a training-free closed-loop test-time intervention that converts intermediate readout probability disagreements into pairwise repulsive coupling forces on the latent manifold, achieving accuracy gains beyond longer rollouts and multi-trajectory voting in four of six model-task pairs across AKOrN, ItrSA++, and TRM on Sudoku and Maze.

## Background & Motivation
Recurrent reasoning models solve structured problems by iteratively applying shared computation blocks to a latent state, directly exposing test-time compute through the number of recurrent updates. Alongside looped language models, compact recurrent reasoners—including oscillator-inspired AKOrN, two-level iterative self-attention ItrSA++, and hierarchical Tiny Recursive Model (TRM)—have demonstrated strong performance on combinatorial benchmarks such as Sudoku, Maze, and ARC-AGI. Yet existing inference-time scaling strategies exploit this iterative structure passively: they either run the dynamics for more steps ($T_{\text{eval}}$) or sample $K_{\text{vote}}$ independent trajectories from random initializations and pick one via lowest potential or minimum entropy (confidence-based voting).

These passive strategies hit structural limits. Extending rollouts cannot rescue a trajectory trapped in an unsuccessful dynamical regime, while multi-trajectory voting scales compute roughly linearly with candidate count and is inapplicable to architectures with a learned deterministic initialization such as TRM. Examining AKOrN's inference trajectories reveals a striking geometric signature: while a puzzle remains unsolved, blank-cell latent tokens collapse toward nearly parallel directions (cosine similarity $\approx 1.0$) with persistently high readout entropy; once the model reaches a correct solution, tokens spontaneously organize into class-aligned clusters with high intra-class alignment and clear inter-class separation. Standard inference leaves all of this intermediate readout signal unused.

This motivates a direct question: can a frozen recurrent reasoner be steered actively during inference using its own intermediate predictions to encourage class-wise separation? **Core idea: Readout Feedback (RoFB) injects a gated, tangent-space pairwise repulsive coupling derived from intermediate readout probability disagreements into blank-cell latent dynamics at every step, unlocking higher accuracy at equal or lower inference compute without modifying model weights.**

## Method

### Overall Architecture
RoFB targets general recurrent reasoning architectures composed of an input embedding $\varphi$, a recurrent update block $R$ operating on a compact latent manifold $\mathcal{M}$ (a hypersphere or product of spheres), and a readout head $\psi$ producing per-token class probabilities. Without altering any parameters, RoFB adds a closed-loop feedback branch alongside the standard recurrent step: whenever the gate is open, the frozen readout head evaluates the current latent state, converts pairwise probability disagreements among blank-cell tokens into repulsive coupling weights, projects the resulting force onto the manifold tangent space, and adds it to the latent update before manifold projection.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Current Latent State + Input Embedding"] --> B["Standard Recurrent Update<br/>AKOrN / ItrSA++ / TRM"]
    A --> C["Frozen Readout Head<br/>Per-Token Class Probabilities"]
    C --> D["Readout-Disagreement Repulsive Coupling<br/>Applied to Blank-Cell Tokens Only"]
    C --> E["Warmup & Max-Entropy Gating<br/>Active When Uncertain, Decays at Convergence"]
    D --> F["Tangent-Space Projection & Manifold Adaptation<br/>Injected into Velocity or Low-Level State"]
    E -->|Modulates Strength| F
    B --> G["Combine Feedback & Project to Manifold<br/>Next Latent State"]
    F --> G
    G -->|Steps Remaining| A
    G -->|Final Step| H["Final Readout Prediction"]
```

### Key Designs

**1. Readout-Disagreement Repulsive Coupling: turning intermediate prediction divergence into inter-class separation**

In unsolved states, blank-cell latent representations often remain collapsed along nearly identical directions, preventing class structure from emerging. At step $t$, RoFB reads out per-token probabilities $\mathbf{p}^{(i)}_t = \operatorname{softmax}(\psi(\mathbf{z}^{(i)}_t))$ for blank-cell tokens $i \in \mathcal{B}$, measures pairwise disagreement via $d(\mathbf{p}^{(i)}_t, \mathbf{p}^{(j)}_t) = 1 - (\mathbf{p}^{(i)}_t)^\top \mathbf{p}^{(j)}_t \in [0, 1]$, and forms a purely repulsive coupling via the linear non-increasing kernel $h(d) = -d$ with absolute row-sum normalization ($\varepsilon = 10^{-6}$):

$$\tilde{J}^{(ij)}_t = \frac{J^{(ij)}_t}{\sum_{k \neq i} |J^{(ik)}_t| + \varepsilon}, \quad J^{(ij)}_t = -\left(1 - (\mathbf{p}^{(i)}_t)^\top \mathbf{p}^{(j)}_t\right)$$

This coupling naturally exhibits two complementary regimes. When predictions are uncertain and nearly uniform, every blank-cell pair shares roughly constant disagreement $1 - 1/C$, reducing the feedback to uniform repulsion that breaks blank-token collapse and helps trajectories escape stagnant states. Once predictions become confident, same-class pairs yield inner products near 1 so their mutual repulsion vanishes, while cross-class pairs retain strong repulsion—preserving newly formed clusters rather than tearing a valid solution apart. Restricting both the update and inner summation to mutable blank cells $\mathcal{B}$ leaves fixed puzzle clues undisturbed.

**2. Warmup & Max-Entropy Gating: preventing premature disruption and post-convergence drift**

Applying repulsive forces before the base dynamics form initial structure—or continuing to push states after a confident solution has stabilized—degrades accuracy. RoFB therefore modulates the coupling strength with a scalar gate combining a hard warmup indicator and a soft confidence check:

$$g(\mathbf{z}_t) = \mathbb{1}[t \ge t_{\min}] \cdot \sigma\!\left(\frac{\max_{i \in \mathcal{B}} H^{(i)}_t - \alpha H_{\text{unif}}}{\tau}\right)$$

Here $H^{(i)}_t$ is the readout entropy of blank cell $i$ at step $t$ and $H_{\text{unif}}$ is the uniform-distribution entropy. The warmup term lets the native dynamics run freely for $t_{\min}$ steps; taking the **maximum** cell entropy over $\mathcal{B}$ ensures sensitivity even when only a single cell remains ambiguous, smoothly shutting off feedback once every mutable cell becomes confident below threshold $\alpha H_{\text{unif}}$. RoFB introduces only four hyperparameters $(\lambda, t_{\min}, \alpha, \tau)$, tuned once per model-task pair via a 30-trial Optuna TPE sweep with Successive Halving pruning on a small validation set and then reused across all $(K_{\text{vote}}, T_{\text{eval}})$ operating points.

**3. Tangent-Space Projection & Manifold Adaptation: geometry-preserving injection across heterogeneous architectures**

Because recurrent reasoners constrain latent tokens to specific manifolds and hierarchical update schedules, adding raw Euclidean perturbations would violate state geometry. RoFB projects the weighted coupling vector onto the tangent space of $\mathcal{M}$ at $\mathbf{z}^{(i)}_t$ before combining it with the native update and re-projecting onto $\mathcal{M}$:

$$\mathbf{z}^{(i)}_{t+1} = \Pi_{\mathcal{M}}\!\left(R^{(i)}(\mathbf{z}_t, \mathbf{x}) + \lambda \cdot g(\mathbf{z}_t) \cdot \operatorname{Proj}_{\mathbf{z}^{(i)}_t}\!\left(\sum_{j \in \mathcal{B},\, j \neq i} \tilde{J}^{(ij)}_t \mathbf{m}^{(j)}_t\right)\right)$$

Each architecture adapts this template cleanly: in single-level **AKOrN** on the product sphere $(\mathbb{S}^{m-1})^{D/m}$, tangent projection and normalization act groupwise across $m=4$ oscillator channels, adding the feedback directly to the Kuramoto velocity $\Delta\mathbf{z}^{(i)}_t$; in two-level **ItrSA++** on $\mathbb{S}^{D-1}(\sqrt{D})$ (with affine-free RMSNorm), readout probabilities are computed from the pre-update state via the SwiGLU residual head, and the tangent-projected force is added after each self-attention update followed by RMSNorm; in hierarchical **TRM**, readout probabilities come from the slow high-level state $\mathbf{y}_t$ while the repulsive coupling is injected into the fast low-level state $\mathbf{z}_t$ at every low-level step, forming a cross-level closed loop.

### Loss & Training
RoFB is purely a test-time intervention with no weight updates or retraining. All base models are trained from scratch following their published recipes: AKOrN and ItrSA++ use AdamW, truncated backpropagation through time (TBPTT), and EMA; TRM uses TBPTT with deep supervision and EMA. Shared datasets are Sudoku Extreme (1,000 base puzzles augmented to $\sim$1.001M training samples; 20,000 test boards evaluated) and Maze Hard ($30\times 30$ grids; 1,000 train / 1,000 test).

## Key Experimental Results

### Main Results
Test accuracy across all six model-task pairs at standard horizons ($T_{\text{eval}}=256$ for AKOrN and ItrSA++; $N_{\text{block}}=16$ for TRM). Metrics are board-exact accuracy for Sudoku and shortest-path accuracy for Maze; $K_{\text{vote}}=4$ rows report mean $\pm$ SD over 8 paired inference seeds (42–49), supplemented by key single-seed grid points.

| Model × Task | Operating Point | Baseline (%) | RoFB (%) | Gain (pp) | 95% CI / Note |
|--------------|-----------------|--------------|----------|-----------|---------------|
| AKOrN × Sudoku | $K=4, T=256$ (8 seeds) | 85.1 ± 0.1 | **91.5 ± 0.1** | +6.38 | [6.05, 6.70]; 8/8 positive seeds |
| AKOrN × Sudoku | $K=64, T=256$ (seed 42) | 93.5 | **98.4** | +4.9 | Only +1.7% per-forward FLOPs |
| AKOrN × Maze | $K=4, T=256$ (8 seeds) | 74.2 ± 0.4 | **77.0 ± 0.3** | +2.83 | [1.49, 4.21]; 8/8 positive seeds |
| ItrSA++ × Sudoku | $K=4, T=256$ (8 seeds) | 78.0 ± 0.2 | **78.6 ± 0.2** | +0.61 | [0.46, 0.76]; small consistent gain |
| ItrSA++ × Maze | $K=4, T=256$ (8 seeds) | 81.3 ± 0.2 | **85.1 ± 0.3** | +3.80 | [2.65, 5.01]; 8/8 positive seeds |
| ItrSA++ × Maze | $K=1, T=128$ (seed 42) | 79.8 | **83.6** | +3.8 | Beats best baseline 82.1% ($K=64$) at $\sim$1/62 FLOPs |
| TRM × Sudoku | $K=1, N_{\text{block}}=16$ | 68.4 | **74.2** | +5.75 | [5.32, 6.20]; no voting needed |
| TRM × Maze | $K=1, N_{\text{block}}=16$ | **92.0** | 91.9 | -0.10 | [-0.30, 0.00]; baseline saturated |

### Ablation Study
Coupling kernel ablations (Table 13) and gate-factor ablations (Table 14) at standard inference horizons (% accuracy; $K_{\text{vote}}=4$ for AKOrN/ItrSA++, $K_{\text{vote}}=1$ for TRM).

| Ablation Axis | Config | AKOrN (Sudoku) | TRM (Sudoku) | AKOrN (Maze) | ItrSA++ (Maze) | Note |
|---------------|--------|----------------|--------------|--------------|----------------|------|
| Coupling | Original RoFB ($h=-d$) | 91.52 | 74.17 | **78.80** | **85.30** | Best overall balance |
| Coupling | Attractive ($h=1-d$) | 72.35 | 56.88 | 75.40 | 70.60 | Collapses classes; sharp drop |
| Coupling | Mixed ($h=1-2d$) | 90.82 | 73.33 | 79.60 | 84.40 | Requires $1/N_{\text{blank}}$ normalization |
| Coupling | Constant repulsion ($h=-1$) | **91.62** | **74.72** | 73.80 | 84.30 | Matches on Sudoku, drops on Maze |
| Gate | Original RoFB | 93.2 | 71.0 | **78.8** | **85.0** | Shared 500-board cohort |
| Gate | Warmup $\equiv 1$ | 93.8 | 72.0 | 63.8 | 82.2 | -15.0 pp on AKOrN-Maze |
| Gate | Entropy gate $\equiv 1$ | 89.0 | 69.4 | 75.0 | 84.8 | -3.8 to -4.2 pp on AKOrN |
| Gate | Both gates $\equiv 1$ | 82.0 | 63.0 | 30.0 | 77.4 | -48.8 pp collapse on AKOrN-Maze |

### Key Findings
- **Pareto compute-accuracy shift**: In the four strongly positive model-task pairs (AKOrN on both tasks, ItrSA++ on Maze, TRM on Sudoku), RoFB reaches accuracies unattainable anywhere on the baseline $(K_{\text{vote}}, T_{\text{eval}})$ grid while adding only 0.8%–9.8% forward FLOPs per trajectory; the Pareto advantage persists when including one-time hyperparameter sweep cost and on measured GH200 wall-clock time.
- **Two distinct roles—reaching vs. retaining solutions**: Constant repulsion ($h\equiv -1$) matches RoFB on Sudoku (where unsolved blank tokens are nearly parallel and same-class pairs account for only ~10% of pairs) but underperforms on Maze (~68% same-class pairs). In $4\times$-horizon diagnostics, both reach correct solutions at similar rates, yet constant repulsion subsequently drifts back to wrong answers far more often (AKOrN: 11.4% vs. 3.1%; ItrSA++: 2.0% vs. 0.2%). Thus repulsion drives escape from unsolved states, while readout-dependent weighting turns off intra-class repulsion to retain solutions.
- **Separation directions are causally required and outperform alternatives**: Projecting out the first-order inter-class similarity gradient direction from the RoFB force (with matched magnitude) drops accuracy by 2.3–3.3 pp across all three models on Sudoku and by 8.9 and 11.0 pp for AKOrN and ItrSA++ on Maze. Among four alternative separation objectives (margin repulsion, probability-weighted contrastive loss, within-class variance + centroid margin, readout-free K-means), none beat RoFB in any of 24 comparisons and 12 were significantly worse. A fixed-scale entropy-gradient control changed accuracy by at most 0.7 pp in the four positive pairs, confirming RoFB does more than merely sharpen predictions.
- **Clear failure boundary**: RoFB does not improve TRM on Maze (92.0% vs. 91.9%) or TRM on ARC-AGI-1 (41.67% pass@1 for both at 100 augmentations). Diagnostics show that 71 of 72 incorrect TRM-Maze outputs already have maximum normalized entropy $\le 0.10$ and all 72 have silhouette $\ge 0.5$ (median 0.968), while 45 of 97 confident terminal predictions in the ARC-AGI-1 diagnostic subset are wrong—when errors are already confident and strongly clustered, prediction-based repulsion cannot distinguish wrong assignments from correct ones and is attenuated by the entropy gate.

## Highlights & Insights
- **Closed-loop test-time control for frozen reasoners**: Existing test-time scaling for recurrent networks is open-loop (longer rollouts or post-hoc voting). RoFB demonstrates that intermediate readout probabilities alone provide an effective closed-loop control signal, even when multi-trajectory voting is impossible (boosting deterministic-init TRM on Sudoku by +5.75 pp).
- **Clean mechanistic dissection of a minimal intervention**: Translating the empirical clusterization observation into a single batched matrix multiplication $(B,N,N)\times(B,N,D)$ on the tangent space keeps overhead minimal, while the first-order gradient ablation and constant-repulsion comparison cleanly separate solution-reaching from solution-retention.
- **Transferable design pattern**: Any iterative latent reasoner with an intermediate readout head (e.g., looped Transformers, iterative graph solvers, or discrete diffusion refiners) can adopt the "warmup + max-entropy gate + manifold tangent-space coupling" recipe, provided pairwise coupling is adapted for large vocabularies or long sequences.

## Limitations & Future Work
- **No predictive pre-check for when RoFB helps**: High confidence and strong latent clustering can co-occur with incorrect answers (as in TRM on Maze and ARC-AGI-1), leaving no validated diagnostic to predict positive transfer on an unseen model or task.
- **Scope limited to compact puzzle reasoners**: Main experiments cover $9\times 9$ Sudoku, $30\times 30$ Maze, and three small recurrent architectures. Direct transfer to large-vocabulary recurrent LLMs is non-trivial because probability inner products dilute over large vocabularies and $O(N^2 D)$ all-pairs coupling scales poorly with sequence length.
- **Sensitivity to per-pair hyperparameter selection**: Although positive gains persist across single-parameter perturbations in three strong pairs, directly transferring modified-AKOrN hyperparameters to the reproduced original AKOrN architecture degrades accuracy by 31.7–48.2 pp (Appendix L). Future work could explore adaptive gain schedules driven by latent velocity or constraint violations, as well as sparse or semantic-subspace couplings for language models.

## Related Work & Insights
- **vs C-voting (Kubo et al., 2026) & potential-based selection (Miyato et al., 2024)**: Prior methods sample $K$ trajectories and select one post-hoc by minimum entropy or energy, incurring linear compute scaling without altering individual dynamics. RoFB actively steers each trajectory and stacks cleanly with voting (pushing AKOrN-Sudoku at $K=64$ from 93.5% to 98.4%).
- **vs Entropy minimization & confidence steering (Agarwal et al., 2025; Meng et al., 2026)**: Those methods push representations directly along negative entropy gradients to sharpen token-level predictions. The paper's entropy-gradient controls fail to match RoFB, showing that pairwise inter-token relational repulsion is the primary driver of accuracy gains.
- **vs Probabilistic TRM (Sghaier et al., 2026)**: While Probabilistic TRM injects stochasticity into frozen dynamics to encourage exploration, RoFB provides deterministic closed-loop steering and outperforms norm-matched random perturbations by 4.1–11.1 pp across three model-task pairs.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Elegant, training-free closed-loop steering mechanism grounded directly in latent-space clustering geometry.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive compute-accuracy grids, 8-seed paired statistics, first-order directional ablations, alternative clustering baselines, and honest failure diagnostics including ARC-AGI-1.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear narrative from geometric observation to mechanism and failure modes, with careful statistical framing.
- Value: ⭐⭐⭐⭐☆ Establishes intra-trajectory closed-loop control as a complementary test-time scaling axis for recurrent reasoners, though LLM generalization remains open.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICML 2026\] Inference Time Optimization with Confidence Dynamics](../../ICML2026/llm_reasoning/inference_time_optimization_with_confidence_dynamics.md)
- [\[ICLR 2027\] Test-Time Adaptation of Reasoning Strategies with Bayesian Nonparametric Memory](test-time_adaptation_of_reasoning_strategies_with_bayesian_nonparametric_memory.md)
- [\[ICLR 2026\] MoDr: Mixture-of-Depth-Recurrent Transformers for Test-Time Reasoning](../../ICLR2026/llm_reasoning/modr_mixture-of-depth-recurrent_transformers_for_test-time_reasoning.md)
- [\[ICLR 2027\] Compare to Correct: Pairwise-Guided Logit Adjustment for LLM Test-Time Scaling](compare_to_correct_pairwise-guided_logit_adjustment_for_llm_test-time_scaling.md)
- [\[ACL 2025\] Enhancing Retrieval Systems with Inference-Time Logical Reasoning](../../ACL2025/llm_reasoning/enhancing_retrieval_systems_with_inference-time_logical_reasoning.md)

</div>

<!-- RELATED:END -->
