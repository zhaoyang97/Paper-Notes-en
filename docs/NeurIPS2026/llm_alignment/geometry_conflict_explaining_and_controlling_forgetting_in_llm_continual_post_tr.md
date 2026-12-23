---
title: '[Paper Note] Geometry Conflict: Explaining and Controlling Forgetting in LLM Continual Post-Training'
description: '[NeurIPS2026][Safety][continual learning] This paper explains catastrophic forgetting in LLM continual post-training as a state-relative update-integration failure, introducing a Bures-Wasserstein geometry conflict metric and GCWM, a data-free merging algorithm that constructs shared Wasserstein metrics and gates geometry-aware corrections to enhance retention and downstream performance.'
tags:
- NeurIPS2026
- Safety
- continual post-training
- model merging
- catastrophic forgetting
- task geometry
- Wasserstein barycenter
content_hash: d1d4665af8f95bba
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_alignment/geometry_conflict_explaining_and_controlling_forgetting_in_llm_continual_post_tr/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_alignment/geometry_conflict_explaining_and_controlling_forgetting_in_llm_continual_post_tr/) for clean math rendering, diagrams, and cross-venue search.

# Geometry Conflict: Explaining and Controlling Forgetting in LLM Continual Post-Training

**Conference**: NeurIPS 2026  
**arXiv**: [2605.09608](https://arxiv.org/abs/2605.09608)  
**Code**: [https://github.com/wyy-code/GCWM](https://github.com/wyy-code/GCWM)  
**Area**: LLM Alignment  
**Keywords**: continual post-training, catastrophic forgetting, task geometry, geometry conflict, model merging, Wasserstein barycenter  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_alignment/geometry_conflict_explaining_and_controlling_forgetting_in_llm_continual_post_tr/](https://en.papernotes.org/NeurIPS2026/llm_alignment/geometry_conflict_explaining_and_controlling_forgetting_in_llm_continual_post_tr/)  

## TL;DR

This paper characterizes catastrophic forgetting in LLM continual post-training as a state-relative update-integration failure, formulates geometry conflict via normalized Bures-Wasserstein distance, and develops Geometry-Conflict Wasserstein Merging (GCWM) to achieve data-free, compatibility-controlled parameter integration.

## Background & Motivation

Continual post-training has emerged as an essential paradigm for incrementally expanding large language models (LLMs) with specialized domain knowledge, reasoning skills, and safety behaviors. However, sequential post-training routinely triggers catastrophic forgetting, where acquiring new capabilities compromises performance on previously mastered tasks. Current remedies broadly fall into four categories: sequential supervised fine-tuning (Seq. SFT), experience replay that revisits historical data, parameter regularization methods (e.g., EWC) that penalize parameter drift, and model merging techniques that combine task-specific adapters. Nonetheless, existing methods offer limited principled criteria for assessing task compatibility, leaving open a critical practical question: when should incoming parameter updates be strongly integrated into the current model, and when should integration be restrained?

Investigating the root drivers of forgetting reveals that traditional heuristics, which attribute degradation purely to update magnitude or parameter drift, provide only a coarse baseline with weak rank correlation to retention loss. Furthermore, isolated pairwise compatibility metrics—such as the Subspace Alignment Ratio (SAR) and gradient cosine conflict—fail to reliably track continual forgetting. The underlying tension stems from the fact that continual learning is an evolving sequence: incoming updates act upon a dynamic model state shaped by past adaptations, meaning that isolated task-to-task comparisons overlook the geometric baseline of the evolving state. Additionally, gradient conflicts primarily expose optimization-level friction concentrated in attention query/key projections, whereas update-integration failures stem from covariance geometry misalignments predominantly concentrated in MLP gate/up/down projections.

To establish a principled, compatibility-controlled integration framework, this paper approaches continual post-training from the perspective of task geometry, representing each adaptation by its induced covariance geometry and quantifying conflict against the evolving model state via Bures-Wasserstein discrepancy. **Core Idea: treat catastrophic forgetting as a state-relative update-integration failure, establish a shared metric space via Gaussian Wasserstein barycenters, and utilize layer-wise geometry conflict as an adaptive gate to modulate geometry-aware merge corrections.**

## Method

### Overall Architecture

Geometry-Conflict Wasserstein Merging (GCWM) is a data-free update-integration method executed at each continual stage without requiring historical or current training samples. The workflow operates as follows: low-rank covariance geometries are extracted from active task updates, and right-singular directions are orthogonalized into a shared projection subspace; normalized Bures-Wasserstein distances are computed layer by layer to evaluate geometric conflict and mapped through a sigmoid function to produce adaptive gate coefficients; Gaussian Wasserstein barycenters are computed within the projection subspace to establish a shared local metric, enabling whitening, base merging, and recoloring; finally, an incremental differencing step injects only the net change relative to the preceding merged state into the evolving model parameters.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Active Task Vectors<br/>Δ_i = θ_i - θ_pre"] --> B["Low-Rank Projection & Shared Basis<br/>Truncated SVD builds Q^(ℓ)"]
    B --> C["Layer-wise Conflict Estimation<br/>Normalized Bures-Wasserstein distance"]
    C --> D["Adaptive Conflict Gate<br/>Compute α^(ℓ) to modulate correction"]
    B --> E["Gaussian Wasserstein Barycenter<br/>Local shared metric B_bar^(ℓ)"]
    E --> F["Metric Whitening & Geometry Merge<br/>Whiten → Base merge → Recolor"]
    D --> G["Gated Blending & Incremental Update<br/>Inject net Δ_merge^(ℓ) into model"]
    F --> G
```

### Key Designs

**1. Task Covariance Geometry and Normalized Bures-Wasserstein Conflict: capturing spectral energy and subspace orientation**

Standard parameter norms and cosine similarities cannot distinguish updates that share magnitudes but affect disparate functional subspaces. For target linear layer $\ell$, task $T_i$ induces an update matrix $\Delta_i^{(\ell)} \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$, whose covariance geometry is defined by the regularized Gram matrix $C_i^{(\ell)} = (\Delta_i^{(\ell)})^\top \Delta_i^{(\ell)} + \lambda I$. To compare multiple tasks within a common coordinate system, GCWM computes a truncated SVD for each task to retain dominant right-singular vectors, orthonormalizes them into a shared basis $Q^{(\ell)} = \text{orth}([V_1^{(\ell)}, \dots, V_m^{(\ell)}])$, and projects the geometries via $B_i^{(\ell)} = (Q^{(\ell)})^\top C_i^{(\ell)} Q^{(\ell)}$. The layer-wise geometry conflict between two tasks is formalized as the normalized Bures-Wasserstein discrepancy:

$$
\gamma_{ij}^{(\ell)} = \frac{d_{\text{B}}^2\left(B_i^{(\ell)}, B_j^{(\ell)}\right)}{\text{tr}\left(B_i^{(\ell)}\right) + \text{tr}\left(B_j^{(\ell)}\right) + \varepsilon}, \quad d_{\text{B}}^2(A, B) = \text{tr}(A) + \text{tr}(B) - 2\,\text{tr}\left(\left(A^{1/2} B A^{1/2}\right)^{1/2}\right).
$$

This formulation satisfies Riemannian distance axioms, capturing rotational misalignment of principal eigenspaces and eigenvalue spectral disparities to deliver a refined compatibility diagnostic compared to update norms or subspace overlap ratios.

**2. Adaptive Conflict Gating: converting conflict diagnostics into actionable integration control**

After evaluating pairwise discrepancies, the layer-wise aggregated conflict is calculated as $g^{(\ell)} = \sum_{i < j} w_{ij} \gamma_{ij}^{(\ell)}$ using normalized task-pair weights $w_{ij}$. Rather than functioning merely as an observational metric, $g^{(\ell)}$ directly governs an adaptive layer-wise gate $\alpha^{(\ell)}$:

$$
\alpha^{(\ell)} = \alpha_{\min} + (\alpha_{\max} - \alpha_{\min}) \, \sigma\left(\kappa (g^{(\ell)} - \tau)\right),
$$

where $\tau$ is the conflict threshold, $\kappa$ controls transition sharpness, and $\sigma$ denotes the standard sigmoid function. For layers characterized by mild geometric conflict ($g^{(\ell)} \le \tau$), indicating strong alignment with the model state, $\alpha^{(\ell)}$ stays low and preserves standard merge dynamics; for layers exhibiting acute geometric conflict ($g^{(\ell)} \ge \tau$), $\alpha^{(\ell)}$ ramps up to activate geometry-aware correction, selectively suppressing interference where risk is greatest.

**3. Gaussian Wasserstein Barycenters and Whitening-Recoloring: unbiased fusion on curved manifolds**

To reconcile disparate curvature profiles induced by heterogeneous tasks, GCWM solves for the Gaussian Wasserstein barycenter on the positive semi-definite cone: $\bar{B}^{(\ell)} = \arg\min_{B \succeq 0} \sum_{i=1}^m \omega_i d_{\text{B}}^2(B, B_i^{(\ell)})$. In the resulting shared metric space, projected updates are whitened via $\tilde{\Delta}_i^{(\ell)} = \Delta_i^{(\ell)} Q^{(\ell)} (\bar{B}^{(\ell)})^{-1/2}$ to equalize variance and prevent individual task updates from dominating based on arbitrary scaling. An underlying base merge operator $\mathcal{M}$ (such as weighted WUDI) synthesizes the intermediate representation $\tilde{\Delta}_{\text{geo}}^{(\ell)}$, followed by recoloring and projection reversal: $\Delta_{\text{geo}}^{(\ell)} = \tilde{\Delta}_{\text{geo}}^{(\ell)} (\bar{B}^{(\ell)})^{1/2} (Q^{(\ell)})^\top$. The combined merge proposal blends the geometry-aware update with a plain baseline:

$$
\Delta_{\text{merge}}^{(\ell)} = \alpha^{(\ell)} \Delta_{\text{geo}}^{(\ell)} + (1 - \alpha^{(\ell)}) \Delta_{\text{plain}}^{(\ell)}.
$$

**4. Incremental Continual Update Differencing: preventing cumulative drift across sequential stages**

Applying raw full-merged proposals at each stage risks drifting from previously stabilized parameter trajectories. GCWM employs an incremental differencing rule, computing only the net modification relative to the previous stage merge proposal: $\Delta_{\text{inc}, t}^{(\ell)} = \Delta_{\text{merge}, t}^{(\ell)} - \Delta_{\text{merge}, t-1}^{(\ell)}$. Parameters are updated sequentially as $\theta_t^{(\ell)} = \theta_{t-1}^{(\ell)} + \eta_t \Delta_{\text{inc}, t}^{(\ell)}$, with step scale $\eta_t$. This ensures that sequential adaptations incorporate only genuine compatibility-controlled innovations.

### Loss & Training

Under standard local smoothness and projected-geometry adequacy assumptions, the paper proves that the excess loss incurred on a previously acquired task $u$ by the GCWM proposal relative to the plain merge is strictly bounded by the geometry conflict $g_t^{(\ell)}$ and the metric displacement:

$$
\mathcal{L}_u(\Theta_{\text{GCWM}, t}) - \mathcal{L}_u(\Theta_{\text{plain}, t}) \le \eta_t \sum_{\ell} c_{u, t}^{(\ell)} g_t^{(\ell)} + \frac{\eta_t^2}{2} \sum_{\ell} d_{u, t}^{(\ell)} \left\|\Delta_{\text{merge}, t}^{(\ell)} - \Delta_{\text{plain}, t}^{(\ell)}\right\|_{\widetilde{B}_t^{(\ell)}}^2.
$$

To maintain efficiency, the truncated SVD rank is constrained to $r=16$, restricting the iterative Wasserstein barycenter computation to compact $r \times r$ matrices and avoiding prohibitive $d_{\text{in}} \times d_{\text{in}}$ dimensional scaling.

## Key Experimental Results

### Main Results

Evaluations span the complete Qwen3 model family (0.6B to 14B) across two distinct benchmarks: a 14-task sequential domain-continual post-training setting evaluated on MMLU-Pro sub-domains, and a capability-continual sequence covering math and code tasks evaluated across GSM8K, MATH-500, MBPP, HumanEval, GPQA-Diamond, and MMLU-Pro. All reported figures represent averages across five independent evaluation runs.

**Table 1: Domain-continual MMLU-Pro overall accuracy across model scales (%)**

| Method Type | Method | Qwen3-1.7B | Qwen3-8B | Qwen3-14B |
|---|---|---|---|---|
| Upper Bound | Multi-Task Learning (MTL) | 44.4 | 65.3 | 68.6 |
| Baseline | Sequential SFT | 36.8 | 55.2 | 60.4 |
| Regularization | EWC | 40.0 | 60.4 | 65.3 |
| Replay Reference | FOREVER | 38.5 | 59.6 | 66.5 |
| Data-Free Merging | Localize-and-Stitch (L&S) | 41.1 | 62.4 | 65.6 |
| Data-Free Merging | AIMMerging | 41.8 | 62.9 | 66.4 |
| Data-Free Merging | OPCM | 41.7 | 61.9 | 66.6 |
| **Data-Free Merging** | **GCWM (Ours)** | **43.5** | **63.7** | **67.8** |

**Table 2: Capability-continual evaluation on Qwen3-1.7B and 14B (Accuracy / Pass@1, %)**

| Model Scale | Method | Avg. | GPQA-D. | GSM8K | HumanEval | MATH-500 | MBPP | MMLU-Pro |
|---|---|---|---|---|---|---|---|---|
| **1.7B** | MTL (Reference) | 57.1 | 26.7 | 76.1 | 61.6 | 63.6 | 56.8 | 57.5 |
| | Seq. SFT | 51.9 | 18.2 | 70.6 | 64.0 | 64.2 | 59.1 | 35.3 |
| | EWC | 54.7 | 24.8 | 75.7 | 61.6 | 67.8 | 57.6 | 40.5 |
| | FOREVER (Replay) | 58.3 | 27.3 | 76.7 | 62.2 | 69.6 | 66.9 | 47.3 |
| | L&S | 52.4 | 21.3 | 71.0 | 62.8 | 57.5 | 58.4 | 43.5 |
| | AIMMerging | 53.4 | 21.7 | 72.4 | 64.0 | 58.6 | 59.5 | 44.3 |
| | OPCM | 56.8 | 23.2 | 73.0 | 65.2 | 67.6 | 59.9 | 51.9 |
| | **GCWM (Ours)** | **58.3** | **26.3** | **79.0** | **67.4** | **63.4** | **61.5** | **52.0** |
| **14B** | MTL (Reference) | 74.6 | 33.3 | 92.1 | 84.2 | 87.8 | 80.5 | 69.8 |
| | Seq. SFT | 70.4 | 43.4 | 95.8 | 86.6 | 66.2 | 63.4 | 67.2 |
| | EWC | 73.5 | 43.4 | 95.4 | 86.0 | 68.0 | 78.6 | 69.4 |
| | FOREVER (Replay) | 75.9 | 54.0 | 96.4 | 87.2 | 69.2 | 75.9 | 72.8 |
| | L&S | 71.3 | 38.4 | 94.1 | 83.7 | 76.5 | 78.5 | 56.8 |
| | AIMMerging | 72.2 | 38.8 | 95.2 | 84.7 | 77.4 | 79.4 | 57.5 |
| | OPCM | 72.9 | 38.0 | 94.5 | 80.5 | 79.7 | 78.6 | 66.3 |
| | **GCWM (Ours)** | **74.3** | **39.9** | **95.8** | **86.6** | **78.2** | **76.7** | **68.8** |

### Ablation Study

**Table 3: Core component ablations on Qwen3-8B in the capability-continual setting**

| Config | Avg. | GPQA-D. | GSM8K | HumanEval | MATH-500 | MBPP | MMLU-Pro | Note |
|---|---|---|---|---|---|---|---|---|
| **Full GCWM** | **72.5** | **38.8** | 94.5 | **84.9** | 75.4 | 75.0 | **66.5** | Full pipeline |
| w/o gate (Uniform merge) | 67.9 | 34.8 | **95.0** | 81.7 | 61.4 | 71.2 | 63.4 | Removing gate drops avg score by 4.6% |
| w/o WB (Mean covariance) | 68.8 | 35.4 | 88.9 | 76.8 | **76.8** | **76.6** | 58.3 | Replacing barycenter drops avg score by 3.7% |

### Key Findings

- **State-relative geometry gap exhibits the highest correlation with forgetting**: The global state-active geometry gap attains a Spearman correlation of $|\rho_s| = 0.59$ globally, reaching $|\rho_s| = 0.86$ on Qwen3-14B, substantially outperforming update norms ($|\rho_s| = 0.48$) and isolated pairwise conflicts ($|\rho_s| = 0.30$).
- **Geometry and gradient conflicts reveal complementary failure modes**: High geometry conflict concentrates within MLP projection families (`gate_proj`, `up_proj`, `down_proj` account for ~89% of top-conflict layers), whereas negative gradient conflicts concentrate in attention query/key projections (~86%), demonstrating that geometry conflict provides a distinct, integration-native control signal.
- **Ablations validate gating and metric barycenters**: Omitting the conflict gate sharply harms reasoning and math benchmarks (averaging a 4.6% decline on Qwen3-8B), while replacing the Wasserstein barycenter with an arithmetic mean covariance degrades general knowledge and coding capabilities.

## Highlights & Insights

- **Conceptual shift from parameter drift to state-relative alignment**: Reframing catastrophic forgetting as an integration mismatch relative to the evolving model state explains why uniform norms or static pairwise metrics fail to capture retention trends in large models.
- **Tractable Wasserstein barycentric whitening on low-rank manifolds**: Operating within an $r=16$ projected subspace enables Riemannian metric whitening and recoloring at a reasonable computational footprint (Qwen3-8B merge requires ~40.5 minutes and 7.8 GB peak GPU memory per step without test-time data).

## Limitations & Future Work

- **Requirement of separate task checkpoints**: GCWM assumes the availability of task-specific adapters or fine-tuned weights, requiring checkpoint management overhead in streaming online environments.
- **Subspace rank truncation**: While $r=16$ delivers robust empirical results across benchmarked scales, the theoretical implications of low-rank truncation under highly heterogeneous, long-horizon task sequences remain open for exploration.
- **Computational overhead during merge**: Computing SVDs and Gaussian Wasserstein barycenters adds offline processing cost, motivating future research into closed-form barycenter approximations or accelerated manifold solvers.

## Related Work & Insights

- **vs. OPCM / AIMMerging**: Existing data-free merging strategies primarily leverage orthogonal subspace projections or training trajectory extrapolation, lacking explicit manifold-curvature alignment. GCWM incorporates rigorous Bures-Wasserstein metrics, offering theoretical loss bounds and curvature-aligned correction.
- **vs. EWC / FOREVER**: While EWC relies on Fisher information approximations and FOREVER depends on memory buffers and replay optimization, GCWM operates completely data-free during model integration, achieving competitive or superior retention across multiple benchmarks.

## Rating

- Novelty: ⭐⭐⭐⭐⭐ Formulates catastrophic forgetting through task-induced covariance geometry and state-relative mismatch, introducing Gaussian Wasserstein barycenters to continual model merging.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across Qwen3 scales from 0.6B to 14B on both domain- and capability-continual setups, accompanied by extensive ablations and profiling.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous mathematical framework, clear theoretical exposition, and seamless progression from empirical findings to algorithmic implementation.
- Value: ⭐⭐⭐⭐⭐ Provides a practical, data-free paradigm for continual post-training and modular LLM updating with solid theoretical grounding.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Consolidating Rewarded Perturbations for LLM Post-Training](consolidating_rewarded_perturbations_for_llm_post_training.md)
- [\[NeurIPS 2026\] SCOPE-RL: Stable and Quantitative Control of Policy Entropy in RL Post-Training](https://en.papernotes.org/NeurIPS2026/llm_alignment/scope-rl_%E5%9F%BA%E4%BA%8E%E6%B8%A9%E5%BA%A6%E8%87%AA%E9%80%82%E5%BA%94%E6%AD%A3%E6%A0%B7%E6%9C%AC%E7%9A%84%E7%AD%96%E7%95%A5%E7%86%B5%E7%A8%B3%E5%AE%9A%E4%B8%8E%E5%AE%9A%E9%87%8F%E6%8E%A7%E5%88%B6/)
- [\[NeurIPS 2026\] Explaining and Preventing Alignment Collapse in Iterative RLHF](https://en.papernotes.org/NeurIPS2026/llm_alignment/explaining_and_preventing_alignment_collapse_in_iterative_rlhf/)
- [\[ICLR 2026\] Spectrum Tuning: Post-Training for Distributional Coverage and In-Context Steerability](../../ICLR2026/llm_alignment/spectrum_tuning_post-training_for_distributional_coverage_and_in-context_steerab.md)
- [\[ICLR 2026\] Fluent Alignment with Disfluent Judges: Post-training for Lower-Resource Languages](../../ICLR2026/llm_alignment/fluent_alignment_with_disfluent_judges_post-training_for_lower-resource_language.md)

</div>

<!-- RELATED:END -->
