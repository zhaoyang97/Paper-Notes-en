---
title: >-
  [Paper Note] Nexus: Same Pretraining Loss, Better Downstream Generalization via Common Minima
description: >-
  [NeurIPS 2026][LLM Pretraining][Optimizer] Introduces Nexus, a second-order gradient approximator that maximizes inter-source gradient cosine similarity during pretraining, steering convergence toward common task minima and drastically improving downstream generalization under identical pretraining loss.
tags:
  - NeurIPS 2026
  - LLM Pretraining
  - Implicit Bias
  - Optimizer
  - Common Minima
date: 2026-10-31
content_hash: 6508b6ac9426edec
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_pretraining/nexus_same_pretraining_loss_better_downstream_generalization_via_common_minima/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_pretraining/nexus_same_pretraining_loss_better_downstream_generalization_via_common_minima/) for clean math rendering, diagrams, and cross-venue search.

# Nexus: Same Pretraining Loss, Better Downstream Generalization via Common Minima

**Conference**: NeurIPS 2026  
**arXiv**: [2604.09258](https://arxiv.org/abs/2604.09258)  
**OpenReview**: [https://openreview.net/forum?id=gEYdmlnR5G](https://openreview.net/forum?id=gEYdmlnR5G)  
**Area**: LLM Pretraining  
**Keywords**: Pretraining Optimizer, Implicit Bias, Common Minima, Gradient Similarity, Downstream Generalization  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_pretraining/nexus_same_pretraining_loss_better_downstream_generalization_via_common_minima/](https://en.papernotes.org/NeurIPS2026/llm_pretraining/nexus_same_pretraining_loss_better_downstream_generalization_via_common_minima/)  

## TL;DR
Addressing the issue where standard optimizers converge to average-type minimizers that harm downstream transfer, this paper proposes Nexus—a plug-and-play second-order gradient approximator that maximizes gradient cosine similarity across heterogeneous data sources, driving models toward tightly clustered common minima and dramatically boosting downstream performance under identical pretraining loss.

## Background & Motivation
During the pretraining phase of Large Language Models (LLMs), foundational knowledge across natural language, mathematics, code, and complex reasoning is acquired from massive, heterogeneous corpora. Standard training practice aggregates these diverse data sources by computing an arithmetic average of their respective empirical losses and minimizing the total sum. Within this paradigm, practitioners universally rely on the pretraining validation loss as the sole proxy for model capability and optimization progress, operating under the implicit assumption that lower pretraining loss inevitably dictates superior downstream performance.

However, examining the optimization landscape reveals that identical pretraining loss values can correspond to fundamentally disparate geometric convergence states. On one hand, optimization trajectories often fall into an "Average-type Minimizer," where the combined pretraining loss reaches a local minimum, yet the converged parameter state remains geometrically distant from the true minimizer of any individual data source. On the other hand, the trajectory can theoretically reach an "Intersection-type Minimizer" (or common minimum), where the parameter state is not only optimal for the sum, but also geometrically close to each source's specific minimizer. Theoretical derivations demonstrate that under locally strongly convex conditions where pretraining sources and downstream tasks share an underlying distribution, expected downstream generalization error is directly proportional to the geometric closeness between task-specific minima; greater dispersion translates into higher generalization error on unseen downstream tasks. Standard optimizers such as AdamW lack inductive biases toward minimum closeness, leaving downstream potential locked away.

Directly minimizing parameter distance across task-specific minima is computationally intractable because tracking individual optima at every training step requires expensive nested optimization. **The core idea is that gradient cosine similarity across tasks acts as a tractable, tight upper bound on geometric closeness, leading to Nexus—a dual-loop optimizer that uses a normalized SGD inner loop over micro-batches to compute pseudo-gradients that implicitly maximize cross-source gradient similarity without extra backpropagation overhead, achieving substantially better downstream generalization at the exact same pretraining loss.**

## Method

### Overall Architecture
The core philosophy of Nexus is incorporating inter-source gradient cosine similarity into the optimization trajectory via a second-order approximation, balancing empirical pretraining loss reduction with gradient directional alignment across data sources. The overall pipeline is architected as a dual-loop framework: the inner loop acts as a second-order gradient approximator without explicit Hessian computation, executing sequential Normalized Stochastic Gradient Descent (NSGD) steps to probe landscape curvature and accumulate inter-source interactions; the outer loop functions as a standard base optimizer (e.g., AdamW) consuming the accumulated pseudo-gradient to update the master model weights. In distributed production environments, Nexus seamlessly reuses gradient accumulation boundaries through an auxiliary inner model, achieving zero additional backward-pass computational overhead.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input: Heterogeneous Multi-Source Mini-batch Stream"] --> B["1. Geometric Closeness & Second-Order Generalization Bias"]
    B --> C["2. Gradient Similarity Dual Upper Bound"]
    C --> D["3. Nexus Dual-Loop Gradient Approximation"]
    D --> E["4. Distributed Gradient Accumulation Adaptation"]
    E --> F["Output: Update Master Model via Pseudo-Gradients Toward Common Minima"]
```

### Key Designs

**1. Geometric Closeness & Second-Order Generalization Bias: Uncovering the Geometry Behind Equal-Loss Discrepancies**

Prevailing generalization theories in deep learning predominantly focus on the flatness of local minima, typically measured by the Hessian trace or top eigenvalues. In multi-task pretraining environments, however, flatness alone fails to explain why checkpoints with identical training losses diverge dramatically on downstream tasks. By applying a second-order Taylor expansion with Lagrange remainder around the downstream task minimizer $\boldsymbol{\theta}^*_{\mathcal{T}}$, the downstream loss at the converged pretraining state $\boldsymbol{\theta}_{\text{train}}^*$ decomposes into intrinsic loss, directional sharpness, and geometric closeness:
$$\mathcal{L}_{\mathcal{T}}(\boldsymbol{\theta}_{\text{train}}^*) = \mathcal{L}_{\mathcal{T}}(\boldsymbol{\theta}_{\mathcal{T}}^*) + \frac{1}{2} \|\boldsymbol{\theta}_{\text{train}}^* - \boldsymbol{\theta}_{\mathcal{T}}^*\|_2^2 \cdot \boldsymbol{u}^\top \nabla^2 \mathcal{L}_{\mathcal{T}}(\boldsymbol{\xi}) \boldsymbol{u}$$
Assuming tasks are sampled from distribution $\mathcal{P}$ with locally strongly convex landscapes ($\lambda_{\min} \mathbf{I} \preceq \nabla^2 \mathcal{L} \preceq \lambda_{\max} \mathbf{I}$) and task-specific minima variance $\sigma^2$, the authors prove that conditioned on achieving a fixed pretraining loss $C_{\text{train}}$, the expected downstream error bound is strictly controlled by minimum variance:
$$\mathbb{E}_{\mathcal{T} \sim \mathcal{P}}[\mathcal{L}_{\mathcal{T}}(\boldsymbol{\theta}_{\text{train}}^*)] - C_{\text{train}} \le \frac{\lambda_{\max}\left(\left(\frac{\lambda_{\max}}{\lambda_{\min}}\right)^2 + 1\right)}{2K}\sigma^2$$
This formulation establishes geometric closeness $\sigma^2$ as an autonomous second-order implicit bias on equal footing with flatness: by trading a marginal increase in individual task depths for tighter minimum clustering, models drastically reduce downstream generalization error while keeping total pretraining loss unchanged.

**2. Gradient Similarity Dual Upper Bound: Transforming Intractable Distance into Gradient Alignment**

Because explicitly identifying each task's local minimum $\boldsymbol{\theta}_k^*$ is an intractable multi-level optimization problem, the authors establish a mathematical duality connecting gradient cosine similarity directly to parameter Euclidean distance. Utilizing Cauchy-Schwarz and strong convexity bounds:
$$\frac{1}{K}\sum_{k=1}^K \|\boldsymbol{\theta} - \boldsymbol{\theta}_k^*\|_2^2 \le \frac{1}{K\lambda_{\min}^2}\sum_{i \neq j} \left(-\nabla \mathcal{L}_i(\boldsymbol{\theta})^\top \nabla \mathcal{L}_j(\boldsymbol{\theta})\right) \le \frac{G^2}{K\lambda_{\min}^2}\sum_{i \neq j}\left(1 - \text{CosSim}(\nabla \mathcal{L}_i(\boldsymbol{\theta}), \nabla \mathcal{L}_j(\boldsymbol{\theta}))\right)$$
This upper bound demonstrates that maximizing pairwise gradient cosine similarity is mathematically sufficient to enforce parameter closeness. From a first-order dynamical perspective, taking a gradient descent step on task $j$ yields a loss decrease on task $i$ approximated by $\gamma \nabla \mathcal{L}_i(\boldsymbol{\theta})^\top \nabla \mathcal{L}_j(\boldsymbol{\theta}) + \mathcal{O}(\gamma^2)$. Consequently, high gradient similarity guarantees mutual constructive transfer across all training and downstream tasks, mitigating negative gradient interference.

**3. Nexus Dual-Loop Gradient Approximation: Second-Order Optimization without Explicit Hessians**

Directly differentiating cosine similarity requires evaluating computationally expensive Jacobian-vector products (JVPs):
$$\nabla_{\boldsymbol{\theta}} \text{CosSim}(\nabla \mathcal{L}_i, \nabla \mathcal{L}_j) = \left(\nabla_{\boldsymbol{\theta}} \frac{\nabla \mathcal{L}_i}{\|\nabla \mathcal{L}_i\|_2}\right)^\top \frac{\nabla \mathcal{L}_j}{\|\nabla \mathcal{L}_j\|_2} + \left(\nabla_{\boldsymbol{\theta}} \frac{\nabla \mathcal{L}_j}{\|\nabla \mathcal{L}_j\|_2}\right)^\top \frac{\nabla \mathcal{L}_i}{\|\nabla \mathcal{L}_i\|_2}$$
Nexus bypasses explicit JVP evaluation through a sequential inner-loop mechanism. Starting from outer state $\boldsymbol{\theta}_{t,0}$, the inner loop performs $K$ consecutive updates using memory-free normalized SGD: $\boldsymbol{\theta}_{t,m} \leftarrow \boldsymbol{\theta}_{t,m-1} - \gamma \frac{\boldsymbol{g}}{\|\boldsymbol{g}\|_2}$. The net displacement $\hat{\boldsymbol{g}}_t = \boldsymbol{\theta}_{t,0} - \boldsymbol{\theta}_{t,K}$ forms the pseudo-gradient passed to the outer optimizer. In expectation over task sampling permutations, the expected pseudo-gradient matches the first-order gradient sum plus the gradient of cosine similarity:
$$\mathbb{E}[\hat{\boldsymbol{g}}_t] = \gamma \sum_{i=1}^K \frac{\nabla \mathcal{L}_i(\boldsymbol{\theta}_t)}{\|\nabla \mathcal{L}_i(\boldsymbol{\theta}_t)\|_2} - \gamma^2 \frac{K-1}{4K}\left(\nabla_{\boldsymbol{\theta}}\sum_{i\neq j}\text{CosSim}(\nabla \mathcal{L}_i, \nabla \mathcal{L}_j) + \boldsymbol{\mathcal{E}}_{\text{sym},i,j}\right) + \mathcal{O}(\gamma^3)$$
Here, the non-symmetric error $\boldsymbol{\mathcal{E}}_{\text{sym},i,j}$ is orthogonal to the target gradient and vanishes under the Edge of Stability (EoS) dynamic where gradients align with top Hessian eigenvectors. Hence, Nexus acts as an explicit regularizer maximizing gradient similarity with strength $\gamma^2 \frac{K-1}{4K}$.

**4. Distributed Gradient Accumulation Adaptation: Zero-Communication Production Deployment**

Directly applying the idealized dual-loop algorithm requires evaluating gradients across all $K$ tasks simultaneously before taking an outer step, which inflates the effective batch size and disrupts tuned hyperparameters. Nexus resolves this via an engineering adaptation built into standard gradient accumulation: maintaining an auxiliary clone `inner_model`. At each micro-batch step, forward and backward passes execute on `inner_model`, followed by an immediate per-parameter NSGD step; upon reaching the accumulation boundary, the total parameter displacement $\hat{\boldsymbol{g}} = \text{inner\_model} - \text{model}$ is supplied as the pseudo-gradient to the outer base optimizer (e.g., AdamW), after which `inner_model` synchronizes with the master weights. This harnesses natural data mixture diversity across micro-batches to regularize gradient similarity with zero extra backward passes and negligible memory overhead.

### Loss & Training
From the outer perspective, Nexus implicitly optimizes a regularized second-order composite objective:
$$\mathcal{J}_{\text{2nd}}(\boldsymbol{\theta}) = \gamma \sum_{i=1}^K \mathcal{L}_i(\boldsymbol{\theta}) - \gamma^2 \frac{K-1}{4K} \sum_{i \neq j} \text{CosSim}\left(\nabla \mathcal{L}_i(\boldsymbol{\theta}), \nabla \mathcal{L}_j(\boldsymbol{\theta})\right)$$
The inner loop employs per-parameter (per-matrix) rather than global vector normalization, aligning with $\mu\text{P}$ theory and RMSNorm to guarantee stable hyperparameter transfer across model scales. The outer optimizer remains modular; all experiments pair Nexus with AdamW while preserving identical learning rates, weight decays, and scheduling trajectories.

## Key Experimental Results

### Main Results
On a decontaminated, high-quality pretraining corpus, 1B (4× Chinchilla tokens) and 3B (2× Chinchilla tokens) Llama models were trained using standard AdamW versus Nexus. Nexus maintains virtually identical pretraining validation loss while delivering striking improvements across downstream benchmarks:

| Model Scale | Optimizer | Pretrain Loss (↓) | OOD Loss (↓) | MMLU Acc (↑) | GSM8k Acc (↑) | MATH Acc (↑) | HumanEval (↑) | Avg Benchmark (↑) |
|---|---|---|---|---|---|---|---|---|
| **1B** | AdamW | 1.826 | 1.433 | 32.1% | 18.0% | 13.0% | 19.0% | 21.9% |
| **1B** | **Nexus** | **1.826** | **1.428** | **33.5%** | **20.0%** | **13.0%** | **19.0%** | **23.6% (+1.7%)** |
| **3B** | AdamW | 1.606 | 1.302 | 47.8% | 44.0% | 32.0% | 43.0% | 37.1% |
| **3B** | **Nexus** | **1.602** | **1.290** | **48.9%** | **59.0%** | **40.0%** | **47.0%** | **40.3% (+3.2%)** |

### Ablation Study
On the 3B model scale, ablations isolating implicit bias mechanisms, training token budgets, and similarity formulations demonstrate the structural necessity of Nexus:

| Configuration / Dimension | Pretrain Loss (↓) | OOD Loss (↓) | GSM8k Acc (↑) | MATH Acc (↑) | Mechanism & Empirical Finding |
|---|---|---|---|---|---|
| **AdamW Baseline (2× Chinchilla)** | 1.606 | 1.302 | 44.0% | 32.0% | Standard first-order aggregation lacking geometric consensus |
| **Muon Optimizer** | 1.577 | 1.288 | 51.0% | 36.0% | Faster loss descent without superior equal-loss implicit bias |
| **NSGD Direct ($K=1$)** | 1.605 | 1.301 | 44.5% | 32.2% | Regularizer coefficient $\frac{K-1}{4K}=0$, confirms gains are not from normalization |
| **Nexus-Dot (Unnormalized)** | 1.684 | 1.385 | 31.0% | 21.0% | Norm scaling artifact creates pathological shortcut, degrading pretraining |
| **Nexus (4× Chinchilla)** | **1.588** | **1.281** | **62.0%** | **33.0%** | Outperforms 4× AdamW (54.0% GSM8k), proving bias remains vital with more compute |

### Key Findings
- **Generalization Gains Amplify Monotonically with Scale**: Across 130M, 300M, 520M, 1.2B, and 2.3B parameter models, the average benchmark gain from Nexus over AdamW expands from +0.8%, +1.5%, +1.7%, +2.6%, to +3.2%. Overparameterization provides the necessary capacity to satisfy geometric closeness without degrading pretraining loss minimization.
- **Capability Expansion without Catastrophic Forgetting**: Detailed output tracking on 3B models reveals that Nexus achieves >95% retention on benchmark questions already answered correctly by AdamW. The +15.0% net gain on GSM8k arises almost entirely from solving problems AdamW failed, representing an expansion of capability frontiers.
- **Implicit Data Mixture Balancing**: Under skewed data mixtures where mathematics sampling proportions vary from 10% to 70%, Nexus delivers its largest relative gains on the minority, sample-sparse domains (e.g., general domain gain grows from +1.1% to +5.8% as general data shrinks). Inter-source gradient similarity enables dense domains to structurally reinforce under-represented domains.

## Highlights & Insights
- **Challenging the "Pretraining Loss as Sole Metric" Dogma**: Both mathematical proofs and rigorous empirics demonstrate that identical pretraining loss can yield vastly different downstream performance. As pretraining shifts from compute-bound to data-bound regimes, engineering the optimizer's geometric implicit bias emerges as a potent scaling lever.
- **Zero-Communication Second-Order Engineering Elegance**: By mapping inner iterations onto micro-batch gradient accumulation steps, Nexus extracts second-order gradient similarity signals without computing Hessian matrices or executing additional backward passes.

## Limitations & Future Work
- **Muon Incompatibility**: Nexus currently exhibits poor synergy when paired with the orthogonalized Muon optimizer, resulting in optimization slowdown and diminished downstream metrics. Reconciling Newton-Schulz iterations with pseudo-gradient dynamics remains an open challenge.
- **Distance Reduction Remains Moderate**: Empirical landscape analysis shows that while Nexus meaningfully contracts the Euclidean distance to task-specific minima, it falls short of achieving true intersection minima. Developing stronger, computationally efficient convergence mechanics represents a promising research direction.

## Related Work & Insights
- **vs Muon / SOAP / Sophia**: Optimizers like Muon and Sophia accelerate pretraining loss convergence through matrix preconditioning and curvature estimates. However, conditioned on reaching the same pretraining loss, Muon's downstream accuracy overlaps with AdamW; Nexus introduces an orthogonal generalization bias focused on task minima closeness.
- **vs Sharpness-Aware Minimization (SAM)**: While SAM optimizes isotropic flatness ($\nabla^2 \mathcal{L}$ eigenvalues), Nexus shows that flatness and closeness together encompass all second-order generalization information, pioneering minimum-distance regularization in multi-task pretraining.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Formulates the geometric closeness of task minima in multi-source pretraining and derives a practical cosine similarity upper bound.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorously tested across models from 130M to 3B, up to 4× Chinchilla tokens, diverse mixtures, and schedulers.
- Writing Quality: ⭐⭐⭐⭐⭐ Highly structured mathematical derivations spanning Taylor expansions, geometric bounds, and convergence analysis.
- Value: ⭐⭐⭐⭐⭐ Challenges fundamental assumptions regarding pretraining loss evaluation and provides a zero-overhead production-ready optimizer.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Learning What to Predict: Downstream-Guided Task Design for Continued Pretraining](https://en.papernotes.org/NeurIPS2026/llm_pretraining/learning_what_to_predict_downstream_guided_task_design_for_continued_pretra/)
- [\[ICLR 2026\] Pretraining with Hierarchical Memories: Separating Long-Tail and Common Knowledge](../../ICLR2026/llm_pretraining/pretraining_with_hierarchical_memories_separating_long-tail_and_common_knowledge.md)
- [\[NeurIPS 2026\] An Empirical Study on Noisy Data and LLM Pretraining Loss Divergence](https://en.papernotes.org/NeurIPS2026/llm_pretraining/an_empirical_study_on_noisy_data_and_llm_pretraining_loss_divergence/)
- [\[ICLR 2026\] Rethinking Data Curation in LLM Training: Online Reweighting Offers Better Generalization than Offline Methods](../../ICLR2026/llm_pretraining/rethinking_data_curation_in_llm_training_online_reweighting_offers_better_genera.md)
- [\[ACL 2025\] Nemotron-CC: Transforming Common Crawl into a Refined Long-Horizon Pretraining Dataset](../../ACL2025/llm_pretraining/nemotron_cc_pretraining_data.md)

</div>

<!-- RELATED:END -->
