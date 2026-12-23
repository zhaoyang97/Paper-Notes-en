---
title: >-
  [Paper Note] Boosting Inference with Guided Reasoning: Stochastic Exploration for Recursive Models
description: >-
  [NeurIPS 2026][Reasoning][Recursive Models] To overcome the failure of tiny recursive models where deterministic latent trajectories become trapped in local attractor states, this paper formulates recursive inference as approximate Bayesian inference over latent trajectories, injecting stochastic perturbations to explore candidate paths and repurposing the pre-trained Q-head for online Feynman–Kac reweighting (SMC framework)—achieving zero-retraining accuracy gains on Sudoku-…
tags:
  - "NeurIPS 2026"
  - "Reasoning"
  - "Recursive Models"
  - "Latent Reasoning"
  - "Sequential Monte Carlo"
  - "Feynman-Kac Tilt"
  - "Test-Time Compute"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_reasoning/boosting_inference_with_guided_reasoning_stochastic_exploration_for_recursive_mo/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_reasoning/boosting_inference_with_guided_reasoning_stochastic_exploration_for_recursive_mo/) for clean math rendering, diagrams, and cross-venue search.

# Boosting Inference with Guided Reasoning: Stochastic Exploration for Recursive Models

**Conference**: NeurIPS 2026  
**arXiv**: [2605.25230](https://arxiv.org/abs/2605.25230)  
**OpenReview**: [https://openreview.net/forum?id=nZD0FHMUmR](https://openreview.net/forum?id=nZD0FHMUmR)  
**Area**: Reasoning  
**Keywords**: Recursive Models, Latent Reasoning, Sequential Monte Carlo, Feynman-Kac Tilt, Test-Time Compute  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_reasoning/boosting_inference_with_guided_reasoning_stochastic_exploration_for_recursive_mo/](https://en.papernotes.org/NeurIPS2026/llm_reasoning/boosting_inference_with_guided_reasoning_stochastic_exploration_for_recursive_mo/)  

## TL;DR
To overcome the failure of tiny recursive models where deterministic latent trajectories become trapped in local attractor states, this paper formulates recursive inference as approximate Bayesian inference over latent trajectories, injecting stochastic perturbations to explore candidate paths and repurposing the pre-trained Q-head for online Feynman–Kac reweighting (SMC framework)—achieving zero-retraining accuracy gains on Sudoku-Extreme while introducing three label-free diagnostics for stability, alignment, and uncertainty.

## Background & Motivation
Recent breakthroughs in tiny recursive architectures (such as the Tiny Recursive Model, TRM, and Hierarchical Reasoning Model, HRM) demonstrate that neural networks with as few as 7M parameters can rival massive language models on structured reasoning benchmarks like extreme Sudoku and maze navigation. These architectures repeatedly iterate an inner latent update alongside an outer answer readout loop, translating massive scaling requirements into sequential latent-space computation well-suited for low-latency, privacy-preserving, and resource-constrained edge deployments. However, at test time, existing recursive models rely strictly on deterministic trajectory unrolling. Once early latent updates drift away from the correct solution manifold or fall into local attractor basins, the model becomes irreversibly trapped in cyclic errors or sub-optimal answers.

The core tension underlying this limitation is that recursive models already possess the representational capacity to represent the correct solution—the ground-truth trajectory is demonstrably within the latent neighborhood—yet single-path deterministic rollout lacks the exploratory capacity to escape attractor basins. Conversely, unconstrained perturbations in continuous latent space risk wandering off the valid task manifold, causing latent state divergence. While existing test-time adaptation approaches attempt to adjust weights via self-supervised objectives or policy fine-tuning, such interventions sacrifice the lightweight, plug-and-play inference efficiency of frozen recursive models.

This paper's angle of attack is to revisit the auxiliary components already present within the TRM framework: specifically, the scalar Q-head originally trained via binary cross-entropy (BCE) to predict early stopping for Adaptive Computation Time (ACT). **Core idea: formulate test-time recursive reasoning as approximate Bayesian inference over latent trajectory path spaces (where deterministic recursion represents the single-particle, zero-noise limit), perturbing the inner latent updates to generate a diverse candidate particle cloud and repurposing the frozen Q-head to perform online Feynman–Kac exponential tilting and resampling, thereby closing the oracle trajectory gap without modifying model weights.**

## Method

### Overall Architecture
The proposed Guided Stochastic Exploration framework conceptualizes recursive reasoning as a discrete-time Sequential Monte Carlo (SMC) particle filtering procedure across the continuous latent state space. Given an embedded input, the model initializes an empirical particle cloud in the joint state space; at each outer recursion step, every particle undergoes local stochastic exploration in its inner loop via isotropic Gaussian perturbations to explore neighboring latent reasoning trajectories; the pre-trained Q-head then evaluates each candidate state to compute a log-likelihood score, exponentially tilting and updating particle importance weights via a Feynman–Kac potential; whenever particle degeneracy occurs (monitored via the Effective Sample Size, ESS), systematic stratified resampling is triggered to prune unpromising branches and replicate high-probability particles; finally, a weighted maximum a posteriori (MAP) decoder aggregates predictions across surviving particles to yield the definitive output.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input x and Initial Joint State h0"] --> B["Stage 1: Local Stochastic Exploration<br/>Inject isotropic noise into inner loop latent updates"]
    B --> C["Stage 2: Q-head Guided Exponential Tilt<br/>Repurpose early-stopping head for online Feynman-Kac reweighting"]
    C --> D{"Effective Sample Size Check<br/>ESS < τ·S ?"}
    D -->|Yes| E["Stage 3: Systematic Stratified Resampling<br/>Replicate high-confidence particles and drop degraded paths"]
    D -->|No| F["Maintain Current Particle Weight Distribution"]
    E --> G["Stage 4: Weighted MAP Terminal Decoding<br/>Aggregate terminal particle cloud to decode final answer"]
    F --> G
```

### Key Designs
**1. Local Stochastic Exploration: Exploring Neighboring Trajectories Within Contractive Tubes**
To enable the frozen model to break free from local deterministic attractors without diverging from the reasoning manifold, stochastic perturbations are injected into the inner recursive rollout at each outer step $n$. Representing the joint state as $h_n=(y_n, z_n) \in \mathbb{R}^{L\times D} \times \mathbb{R}^{L\times D}$ (where $y_n$ denotes the answer latent state and $z_n$ the reasoning latent state), the inner loop unfolds recursively for $m=1,\dots,M-1$:
$$
\zeta_{n,1} = z_{n,1} + \sigma \xi_{n,0}, \quad \zeta_{n,m+1} = f_\theta(x + y_n + \zeta_{n,m}) + \sigma \xi_{n,m}
$$
where $\xi_{n,m} \sim \mathcal{N}(0, I_{LD})$ represents isotropic mean-zero Gaussian noise and $\sigma \ge 0$ controls the exploration magnitude. In the deterministic limit ($\sigma = 0$), this kernel collapses exactly to the original TRM update. Theoretical analysis establishes that if the recursive operator $f_\theta$ is locally contractive (Lipschitz constant $\rho_r < 1$) within an $r$-tube around the deterministic path, the expected in-tube squared deviation obeys a geometric decay bound: $\mathbb{E}[\|e_m\|^2 \mathbf{1}_{\{\tau_r > m\}}] \le \frac{\sigma^2 \nu^2}{1 - \rho_r^2}$. This guarantees that stochastic exploration widens the reasoning trajectory locally while remaining bounded within the stable tube.

**2. Q-head Guided Exponential Tilt: Repurposing the Halting Classifier as a Bayesian Potential**
Unchecked stochastic exploration expands the latent volume, creating many unviable trajectories. Rather than training a separate verifier, this method leverages the pre-trained halting classifier $\tilde{q}_\theta(y) \in \mathbb{R}$ from TRM. Defining the log-probability score $q_\theta(h) := \log \text{sigmoid}(\tilde{q}_\theta(y))$, the algorithm defines a Feynman–Kac potential $G_\beta(h) := \exp(\beta q_\theta(h))$, where $\beta \ge 0$ acts as an inverse temperature parameter. The update sequentially tilts the predictive distribution by multiplying particle weights with the potential:
$$
\widetilde{w}_{n+1}^{(s)} = w_n^{(s)} \exp\bigl(\beta\, q_\theta(h_{n+1}^{(s)})\bigr), \quad w_{n+1}^{(s)} = \frac{\widetilde{w}_{n+1}^{(s)}}{\sum_{r=1}^S \widetilde{w}_{n+1}^{(r)}}
$$
By Lemma 5.4, any BCE-trained guide is aligned with the ground-truth binary success label, ensuring that exponential tilting provably shifts probability mass toward successful trajectories. Crucially, the authors derive a label-free necessary condition—the Q-spread bound $|\Delta p_n| \le \frac{\beta}{2} \sup \widehat{\text{std}}_s[q_\theta]$—which bounds the achievable mass shift by the in-cloud guide dispersion, enabling a priori verification of guide effectiveness before testing.

**3. Adaptive Systematic Resampling & Weighted MAP Decoding: Mitigating Particle Degeneracy and Aggregating Consensus**
Over multiple outer iterations, sequential importance sampling inevitably encounters particle weight collapse. The algorithm continuously tracks the normalized effective sample size $\text{ESS}_n = (\sum_{s=1}^S (w_n^{(s)})^2)^{-1}$. When $\text{ESS}_{n+1} / S < \tau_{\text{ESS}}$ (with threshold $\tau_{\text{ESS}} \in (0, 1]$), systematic stratified resampling is executed: particles are resampled using stratified cumulative distribution thresholds with a single uniform offset, pruning low-weight trajectories and resetting all surviving particles to uniform weights $1/S$. At terminal outer step $N$, rather than relying on an arbitrary trajectory, the model decodes predictions from all surviving particles and selects the consensus answer via weighted MAP decoding: $\widehat{a}_N(x) = \arg\max_a \sum_{s:\text{Decode}(y_N^{(s)})=a} w_N^{(s)}$.

### Loss & Training
This method is an entirely training-free, post-hoc inference framework. The underlying TRM backbone and Q-head weights remain frozen. The standard hyperparameter setup uses particle count $S=16$, outer recursion horizon $N=48$, and resampling threshold $\tau_{\text{ESS}}=0.3$. For Sudoku-Extreme, noise scale is set to $\sigma=0.3$ and inverse temperature to $\beta=0.25$; for Maze-Hard, $\sigma=0.5$ and $\beta=1.0$. Because particles unfold independently within each step, forward computations across the particle cloud are parallelized across GPU batch dimensions, matching the wall-clock latency of single-particle rollout.

## Key Experimental Results

### Main Results
Evaluated on the complex structured reasoning benchmarks Sudoku-Extreme (10k Test split, 1.4k Deterministic Failure [DF] split where baseline scores 0%) and Maze-Hard (1k Test split), comparing deterministic TRM against unguided stochastic exploration ($\beta=0$), the post-hoc oracle particle upper bound, and the proposed Guided MAP decoding.

| Benchmark | Split | Size | Deterministic TRM (Baseline) | Unguided Exploration | Oracle Particle Bound | Guided MAP (Ours) |
|---|---|---|---|---|---|---|
| Sudoku-Extreme | Test | 10,000 | 85.9 ± 0.6% | 84.3 ± 0.7% | 98.0 ± 0.2% | **98.0 ± 0.3%** |
| Sudoku-Extreme | DF (Deterministic Failure) | 1,400 | 0.0% | 35.7 ± 2.8% | 86.0 ± 1.5% | **85.9 ± 1.5%** |
| Maze-Hard | Test | 1,000 | 86.6 ± 2.1% | 85.3 ± 3.0% | 90.9 ± 2.4% | 85.3 ± 2.5% |

### Ablation Study
Ablation across particle cloud size $S$, inverse temperature $\beta$, noise scale $\sigma$, and resampling schemes on Sudoku-Extreme:

| Config Dimension | Variant Setting | Exact-Solve Rate (%) | Mechanistic Analysis & Observation |
|---|---|---|---|
| Particle Size $S$ | $S = 2$ | ~89.2% | Limited exploration coverage; samples few neighboring trajectories |
| Particle Size $S$ | $S = 4$ | ~93.1% | Increasing cloud size substantially expands success candidate reach |
| Particle Size $S$ | $S = 8$ | ~96.4% | Strong accuracy-compute trade-off, recovering most tractable failures |
| Particle Size $S$ | $S = 16$ (Full) | **98.0 ± 0.3%** | Saturates the oracle trajectory ceiling (98.0%), fully closing the gap |
| Inverse Temp $\beta$ | $\beta = 0$ (Unguided) | 84.3 ± 0.7% | Pure perturbation lacks discrimination; slightly hurts solved instances |
| Inverse Temp $\beta$ | $\beta = 0.25$ (Ours) | **98.0 ± 0.3%** | Optimal exponential tilt, perfectly identifying correct solution paths |
| Inverse Temp $\beta$ | $\beta = 2.0$ (High) | ~94.5% | Overly sharp weighting leads to premature collapse onto pseudo-attractors |
| Resampling Policy | Without Resampling | ~91.8% | Severe weight degeneracy causes effective sample size to drop near zero |
| Noise Scale $\sigma$ | $\sigma = 0.05$ (Low) | ~88.4% | Perturbations too weak to escape deep deterministic attractor basins |
| Noise Scale $\sigma$ | $\sigma = 0.3$ (Optimal) | **98.0 ± 0.3%** | Maximizes exploration volume while staying within contractive Lipschitz tube |
| Noise Scale $\sigma$ | $\sigma = 0.8$ (High) | ~72.1% | Breaches tube-stability bounds, triggering trajectory divergence |

### Key Findings
- **Closing the Oracle Trajectory Gap**: On Sudoku-Extreme Test, Guided MAP improves exact-solve accuracy from 85.9% to 98.0%, capturing virtually all correct trajectories discovered in the particle cloud. On the DF split (where the baseline fails completely on all 1,400 puzzles), Guided MAP achieves an astonishing 85.9% accuracy against an oracle upper bound of 86.0%, proving that deterministic failure stems from greedy path selection rather than network capacity limits.
- **Label-Free Diagnostic Verification on Maze-Hard**: On Maze-Hard, while stochastic exploration uncovers 5% oracle headroom (rising from 86.6% to 90.9%), Guided MAP remains at 85.3%. The label-free Q-spread bound successfully predicted this outcome a priori: the in-cloud guide standard deviation was below 0.04 (bounding achievable probability mass shift to $<0.5\%$). Post-hoc inspection confirmed that Maze-Hard's Q-head failed to converge during pre-training due to the multi-modal shortest-path objective conflicting with binary cross-entropy.
- **Uncertainty Quantification via Token-Marginal Entropy**: The Shannon entropy computed over terminal token marginals $H_\ell$ (and aggregated trajectory entropy $\bar{H}_\ell$) serves as an exceptional error-ranking metric (AUROC 0.834 on Test, 0.710 on DF). Abstaining on the highest 10% entropy puzzles raises retained accuracy to 100.0% on Test and 99.7% on the DF split.

## Highlights & Insights
- **Grounding Latent Heuristics in Bayesian Path Measure Theory**: Elevates informal design features of recurrent models (such as early-stopping heads and looped latent states) into a principled Feynman–Kac nonlinear filtering framework, establishing deterministic rollout as a special-case limit.
- **Principled Label-Free Diagnostics**: Formulates a complete audit suite—contractive tube stability (Lipschitz geometric decay), the Q-spread bound for guide discriminability, and path entropy contraction—enabling practitioners to audit and predict test-time compute gains without access to ground-truth labels.
- **Training Acceleration via Decoupled Guidance**: Demonstrates that because the Q-head converges much faster than the recurrent backbone, pairing early checkpoints (at roughly 1/3 of total training epochs) with Guided MAP achieves the terminal accuracy of fully converged deterministic models, opening avenues for training lightweight specialized guide heads independently.

## Limitations & Future Work
- **Reliance on Guide Quality**: The procedure is fundamentally dependent on the calibration and ranking ability of the guide head. When the guide head suffers from flat logits or training divergence (as on Maze-Hard), the method cannot steer the particle cloud toward ground truth.
- **Compute Overhead in Peak Memory**: Although particles are evaluated concurrently via batch parallelization, maintaining $S=16$ particles incurs a 16x increase in instantaneous tensor operations and memory footprint.
- **Future Extensions**: Developing specialized modular guide heads (incorporating symbolic verifiers or external rule engines) and extending continuous latent Sequential Monte Carlo sampling to latent-reasoning and chain-of-thought exploration in large autoregressive language models.

## Related Work & Insights
- **vs TRM / HRM (Jolicoeur-Martineau 2025; Wang et al., 2025)**: Baseline architectures follow a deterministic single-particle path vulnerable to local attractors; this work generalizes the inference procedure to an SMC particle cloud with zero retraining, recovering the baseline at $\sigma=0, S=1$.
- **vs Test-Time Adaptation via Self-Supervision (McGovern, 2025)**: Prior work updates network parameters at test time using auxiliary gradient steps; this work keeps all weights strictly frozen, eliminating backward passes and achieving superior solve rates purely through forward particle path sampling.
- **vs Discrete-Token LLM Test-Time Compute (Twisted SMC / Zhao et al., 2024; Lightman et al., 2024)**: While LLM search methods operate over discrete token sequences with process reward models, this work demonstrates that the same Feynman–Kac mathematical formulation operates effectively over continuous latent dynamics in tiny 7M-parameter recurrent networks.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ (Formulates latent recurrence as a Feynman–Kac flow with elegant probabilistic mechanics and repurposed guide heads)
- Experimental Thoroughness: ⭐⭐⭐⭐☆ (Spectacular results on Sudoku with comprehensive ablations, though evaluated primarily on synthetic reasoning benchmarks)
- Writing Quality: ⭐⭐⭐⭐⭐ (Exceptionally rigorous mathematical derivations with tight correspondence to empirical observations and diagnostics)
- Value: ⭐⭐⭐⭐☆ (Provides a foundational, training-free inference enhancement tool for tiny models and sheds light on latent-space test-time compute)

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Confidence-Calibrated Inference Expansion for Evaluator-Guided Test-Time Reasoning](https://en.papernotes.org/NeurIPS2026/llm_reasoning/confidence_calibrated_inference_expansion_for_evaluator_guided_test_time_reasoni/)
- [\[NeurIPS 2026\] CITE: Anytime-Valid Statistical Inference in LLM Self-Consistency](cite_anytime_valid_statistical_inference_in_llm_self_consistency.md)
- [\[ICML 2025\] MARGE: Improving Math Reasoning for LLMs with Guided Exploration](../../ICML2025/llm_reasoning/marge_improving_math_reasoning_for_llms_with_guided_exploration.md)
- [\[AAAI 2026\] Jupiter: Enhancing LLM Data Analysis Capabilities via Notebook and Inference-Time Value-Guided Search](../../AAAI2026/llm_reasoning/jupiter_enhancing_llm_data_analysis_capabilities_via_notebook_and_inference-time.md)
- [\[NeurIPS 2026\] Compute-Aligned Training: Optimizing for Test-Time Inference](https://en.papernotes.org/NeurIPS2026/llm_reasoning/compute_aligned_training_optimizing_for_test_time_inference/)

</div>

<!-- RELATED:END -->
