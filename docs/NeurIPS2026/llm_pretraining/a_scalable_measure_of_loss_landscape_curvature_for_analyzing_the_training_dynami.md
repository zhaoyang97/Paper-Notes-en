---
date: 2026-10-28
content_hash: 2da45374e3b74da9
description: '[NeurIPS 2026][LLM Pretraining][loss landscape curvature] This paper
  introduces critical sharpness and relative critical sharpness—curvature proxies
  computed via fewer than 10 forward passes along the training update direction—providing
  the first empirical demonstration of progressive sharpening and Edge of Stability
  at 7B parameter scale, while prescribing optimal pre-training data mixtures for
  mid-training and fine-tuning without grid searches.'
tags:
- NeurIPS 2026
- LLM Pretraining
- loss landscape curvature
- critical sharpness
- training dynamics
- edge of stability
- catastrophic forgetting
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_pretraining/a_scalable_measure_of_loss_landscape_curvature_for_analyzing_the_training_dynami/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_pretraining/a_scalable_measure_of_loss_landscape_curvature_for_analyzing_the_training_dynami/) for clean math rendering, diagrams, and cross-venue search.

# A Scalable Measure of Loss Landscape Curvature for Analyzing the Training Dynamics of LLMs

**Conference**: NeurIPS 2026  
**arXiv**: [2601.16979](https://arxiv.org/abs/2601.16979)  
**OpenReview**: [https://openreview.net/forum?id=5l3JqAoTnr](https://openreview.net/forum?id=5l3JqAoTnr)  
**Code**: [https://github.com/facebookresearch/scalable-curvature](https://github.com/facebookresearch/scalable-curvature)  
**Area**: LLM Pretraining  
**Keywords**: loss landscape curvature, critical sharpness, training dynamics, edge of stability, catastrophic forgetting  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_pretraining/a_scalable_measure_of_loss_landscape_curvature_for_analyzing_the_training_dynami/](https://en.papernotes.org/NeurIPS2026/llm_pretraining/a_scalable_measure_of_loss_landscape_curvature_for_analyzing_the_training_dynami/)  

## TL;DR
This paper introduces critical sharpness and relative critical sharpness—curvature proxies computed via fewer than 10 forward passes along the training update direction—providing the first empirical demonstration of progressive sharpening and Edge of Stability at 7B parameter scale, while prescribing optimal pre-training data mixtures for mid-training and fine-tuning without grid searches.

## Background & Motivation
Tracking the curvature evolution of the loss landscape is fundamental to unraveling the optimization mechanics, generalization properties, and stability limits of deep neural networks. In classical optimization literature, the local geometry is typically characterized by Hessian sharpness $\lambda_{\max}^H$, the largest eigenvalue of the loss Hessian matrix. When training with constant learning rates, models systematically exhibit progressive sharpening—where curvature grows continually until hitting the theoretical Edge of Stability (EoS) threshold $\sim 2/\eta$—after which it enters a self-stabilizing regime oscillating around this critical value. In realistic learning rate schedules with warmup and decay, curvature dynamically mirrors the schedule, serving as an indispensable indicator of training health.

However, calculating Hessian sharpness at large language model (LLM) scales is blocked by fundamental computational and architectural barriers. Standard iterative eigensolvers (e.g., Power Iteration or Lanczos algorithms) require repeated Hessian-vector products (HVPs). In contemporary distributed training pipelines, custom fused kernels such as FlashAttention explicitly lack the second-derivative backward passes necessary for double backpropagation. Furthermore, eigensolvers require hundreds of forward-backward steps with persistent risks of convergence failure. Consequently, previous curvature analyses have been overwhelmingly confined to toy models or small networks ($\sim 10$M parameters), leaving it unresolved whether progressive sharpening and EoS persist in real-world LLM regimes.

To circumvent the incompatibility between second-order derivatives and modern distributed training architectures, the authors shift the measurement paradigm from unconstrained worst-case curvature to direction-aware curvature along the active trajectory. **Core idea: evaluate the critical step size along the optimizer update direction via a lightweight two-phase line search requiring only 5-6 forward passes, using critical sharpness as a gradient-free curvature proxy and introducing relative critical sharpness to quantify task interference and guide data mixing during fine-tuning.**

## Method

### Overall Architecture
The proposed curvature diagnostic pipeline takes the current parameter state $\bm{\theta}$ and optimizer update direction $\Delta\bm{\theta}$ as probes. It identifies the critical learning rate $\eta_c$ where the loss first ceases to decrease through purely forward evaluations, yielding the critical sharpness $\lambda_c = 2/\eta_c$. For multi-task, mid-training, or fine-tuning scenarios, the method evaluates the relative critical sharpness $\lambda_c^{1\to 2}$, quantifying how aggressively updating on task $L_2$ destabilizes the basin of task $L_1$.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Current Parameters and Update Direction<br/>θ and Δθ from SGD or AdamW"] --> B["Exponential Search for Range Bracketing<br/>Double or halve step size to bracket loss increase"]
    B --> C["Binary Search Refinement<br/>Refine interval to relative error ϵ=1/2^k for η_c"]
    C --> D["Critical Sharpness Estimation<br/>λ_c = 2/η_c matching pre-conditioned Hessian EoS"]
    D --> E["Relative Critical Sharpness Evaluation<br/>Probe loss L_1 along update direction of loss L_2"]
    E --> F["Data Mixture Prescription<br/>Locate curvature intersection to balance retention and adaptation"]
```

### Key Designs

**1. Critical Sharpness and Forward-Only Line Search: Lightweight Curvature Probing Along the Update Direction**
Direct Hessian eigenvalue computation requires expensive and operator-incompatible second-order automatic differentiation. In practice, the governing quantity for optimization stability is the largest step size the model can take along its actual update direction $\Delta\bm{\theta}$ before the objective degrades. The critical learning rate is defined as:
$$
\eta_{c} = \inf\{\eta > 0 \mid L(\bm{\theta} - \eta\Delta\bm{\theta}) > L(\bm{\theta})\}
$$
The corresponding critical sharpness is defined as the scaled reciprocal $\lambda_c = 2/\eta_c$. To measure $\eta_c$ efficiently, the algorithm employs a two-phase line search. Starting from the previous estimate $\eta_0$, an exponential search doubles or halves $\eta$ until bracketed in $[\eta_{\text{lower}}, \eta_{\text{upper}}]$ where $\eta_{\text{upper}} = 2\eta_{\text{lower}}$, needing only 1-2 forward passes. A subsequent binary search bisects the interval until $|1 - \eta_{\text{lower}}/\eta_{\text{upper}}| < \epsilon$. Setting $\epsilon = 1/16$ ($k=4$) reliably pinpoints $\eta_c$ in 5-6 forward passes without backward passes, fully preserving compatibility with distributed pipelines and FlashAttention.

**2. Bridging Critical Sharpness and Pre-Conditioned Hessian Dynamics: Theoretical Grounding Under Quadratic Approximation**
Under a local quadratic approximation of the loss along $\Delta\bm{\theta}$, the step size causing loss escalation is governed by directional sharpness:
$$
\lambda_{\text{dir}} = \frac{\Delta\bm{\theta}^T H(\bm{\theta}) \Delta\bm{\theta}}{\Delta\bm{\theta}^T \bm{g}(\bm{\theta})}
$$
For adaptive optimizers with pre-conditioner $P(\bm{\theta})$ (e.g., AdamW) where $\Delta\bm{\theta} = P^{-1}\bm{g}$, projecting the pre-conditioned gradient $P^{-1/2}\bm{g}$ onto the eigenvectors $\{v_i\}$ of the pre-conditioned Hessian $P^{-1/2} H P^{-1/2}$ reveals that directional sharpness is a convex combination of pre-conditioned eigenvalues:
$$
\lambda_{\text{dir}} = \frac{\sum_{i=1}^n c_i^2 \lambda_i^{PH}}{\sum_{i=1}^n c_i^2} \le \lambda_{\max}^{PH}
$$
where $c_i = P^{-1/2}\bm{g}^T v_i$. The measures coincide when the gradient aligns with the top eigenvector. Furthermore, analyzing the second-order difference equations for AdamW with weight decay $\gamma$ yields the shifted EoS stability boundary:
$$
\lambda_{\max}^{PH} = \left(\frac{2}{\eta} - \gamma\right) \left(\frac{1 + \beta_1}{1 - \beta_1}\right)
$$
Critical sharpness accurately captures this dynamical threshold while incorporating weighted contributions from sub-dominant eigenmodes, resulting in smoother and more representative tracking than the raw maximal Hessian eigenvalue.

**3. Relative Critical Sharpness and Basin Retention: Geometric Guidance for Data Composition**
During mid-training or task adaptation, neural networks frequently suffer from catastrophic forgetting on pre-training capabilities. The authors introduce relative critical sharpness $\lambda_c^{1\to 2} = 2/\eta_c^{1\to 2}$, where the relative critical learning rate is defined as:
$$
\eta_{c}^{1\to 2} = \inf\{\eta > 0 \mid L_1(\bm{\theta} - \eta\Delta\bm{\theta}_2) > L_1(\bm{\theta})\}
$$
Here, $\Delta\bm{\theta}_2$ is the update direction computed from the fine-tuning mixture $L_2$, and $L_1$ is the general pre-training loss. This metric quantifies the allowable step size along the adaptation trajectory before the parameters leave the pre-trained loss basin. If $\eta > 2/\lambda_c^{1\to 2}$, the pre-training objective deteriorates. Plotting $\lambda_c^{1\to 2}$ across varying rehearsal ratios reveals an intersection point where the curvature of pre-training and downstream objectives balance, providing an analytical guideline for data mixing without extensive grid searches.

### Loss & Training
The foundational objective is autoregressive next-token prediction modeled via cross-entropy loss. For pre-training and mid-training analyses, models use AdamW ($\beta_1=0.9, \beta_2=0.95$ or $0.99$) under WSD or cosine schedules. Crucially, during line-search curvature evaluations, model weights remain frozen; line search steps are evaluated virtually on the evaluation batch.

## Key Experimental Results

### Main Results
The methodology is validated across three primary regimes: MLP verification on CIFAR-10, 100M-parameter GPT models on FineWebEdu tracking AdamW dynamics, and full-scale validation on OLMo-2 7B checkpoints across 4T pre-training tokens and 50B mid-training tokens.

| Experimental Regime | Model & Architecture | Evaluated Metrics | Observed Dynamics & Key Findings | Theoretical Agreement |
|---|---|---|---|---|
| CIFAR-10 / SGD | 4-layer MLP (W=512) | $\lambda_{\max}^H, \lambda_{\text{dir}}, \lambda_c$ | Full-batch: $\lambda_c$ exhibits sudden jump to EoS threshold $2/\eta$; Mini-batch: progressive increase from start | Confirms $\lambda_c$ closely bounds $\lambda_{\text{dir}}$ and tracks EoS |
| FineWebEdu / AdamW | 100M GPT (WSD Schedule) | $\lambda_{\max}^{PH}, \lambda_{\text{dir}}, \lambda_c$ | Warmup drives sharpness down; Stable phase holds at EoS threshold; Decay phase triggers secondary progressive sharpening | Strictly matches analytical AdamW threshold in Eq. (5) |
| OLMo-2 Checkpoints | OLMo-2 7B (Pre & Mid-training) | $\lambda_c$ across 4T tokens | Sharpness drops initially, followed by continuous progressive sharpening across pre-training and linear mid-training decay | First empirical proof of progressive sharpening in 7B LLM training |
| Data Mixture Tuning | OLMo-2 7B + DCLM/Math (1B) | GSM8K & MMLU Accuracy | Pure math tuning maximizes GSM8K but severely degrades MMLU; 0.6 DCLM ratio balances both tasks | Matches intersection point (0.7) predicted by relative critical sharpness |

### Ablation Study
On OLMo-2 7B fine-tuned for 16,000 steps (1B tokens) on mixtures of DCLM and Dolmino Math, the authors ablated the pre-training data fraction and learning rate:

| Mixture Config (DCLM Fraction) | Learning Rate ($\eta$) | GSM8K Relative Change | MMLU Relative Change | Basin Geometry & Relative Curvature Interpretation |
|---|---|---|---|---|
| 0.0 (Pure Math) | $1.0\times 10^{-4}$ (High) | Large Gain (Dark Blue) | Severe Drop (Dark Red) | $\eta > \eta_c^{\text{DCLM}}$; updates catapult completely outside pre-training basin |
| 0.2 (Low Rehearsal) | $3.0\times 10^{-5}$ (Medium) | Substantial Gain | Noticeable Drop | Pre-training curvature remains steep; high sensitivity to interference |
| **0.6 (Balanced Setting)** | $3.0\times 10^{-5}$ (Medium) | **Substantial Gain** | **Preserved / Positive (White/Blue)** | **Optimal trade-off; updates respect both task curvature envelopes** |
| 0.7 (Curvature Intersection) | $3.0\times 10^{-5}$ (Medium) | Moderate Gain | Fully Preserved | Analytical intersection of relative sharpness curves across tasks |
| 1.0 (Pure DCLM) | $1.0\times 10^{-5}$ (Low) | No Change (White) | Fully Preserved | Parameters strictly confined to pre-training basin without task adaptation |

### Key Findings
- **Progressive Sharpening Persists at 7B Scale**: Previous literature questioned whether progressive sharpening and EoS were artifacts of small-batch or toy network regimes. Measuring OLMo-2 7B checkpoints shows that sharpness continuously increases during both pre-training and mid-training cosine/linear decay phases.
- **Geometric Criterion for Forgetting**: Retaining generic knowledge (MMLU) requires keeping the step size within the pre-trained basin ($\eta < 2/\lambda_c^{1\to 2}$), while maximizing specialized performance (GSM8K) often requires breaking out of that basin.
- **Accurate Rehearsal Prediction**: On the complete 50B Dolmino mid-training mix, relative critical sharpness predicts an optimal DCLM rehearsal ratio of $\sim 0.6$, remarkably close to the empirical $0.47$ chosen independently by the OLMo-2 team through extensive manual trials.

## Highlights & Insights
- Replaces costly second-order Hessian calculations with an elegant 1D line search along the actual training update direction, achieving high-fidelity curvature estimation in 5-6 forward passes without backward passes or operator modifications.
- Formulates relative critical sharpness $\lambda_c^{1\to 2}$, formalizing catastrophic forgetting as a directional loss-increase threshold and turning empirical data mixing into an analytical trade-off problem.
- Bridges theoretical deep learning optimization dynamics (Edge of Stability) and large-scale industrial training practices (OLMo-2 7B).

## Limitations & Future Work
- **Approximations in Checkpoint Evaluation**: Because exact optimizer moment states were not preserved for every checkpoint, evaluations required a 100-step Adam warmup on 65k token batches (rather than the original 4M token batch size), which alters the absolute EoS threshold while preserving qualitative dynamics.
- **Optimization Momentum Dependency**: For static checkpoints, measuring critical sharpness requires running forward passes over tens of steps to accumulate meaningful first and second momentum states.
- **Future Directions**: Extending relative critical sharpness to multimodal data balancing, context-length extension curricula, and reinforcement learning alignment (PPO/DPO) stability monitoring.

## Related Work & Insights
- **vs Hessian Sharpness (Cohen et al., 2021; Gilmer et al., 2022)**: Conventional Hessian sharpness relies on Lanczos/Power iteration, which fails on modern kernels like FlashAttention due to missing second derivatives. Critical sharpness uses only forward passes and scales seamlessly to arbitrary model sizes.
- **vs Directional Sharpness Tuners (Roulet et al., 2024; Bu & Xu, 2025)**: Prior work primarily attempted to force step sizes to the boundary ($\eta_t = 2/\lambda_{\text{dir}}$) during training, which underperforms standard warmup-decay schedules. This paper repurposes the directional boundary into a non-invasive diagnostic metric and data composition guide.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Elegant, forward-only formulation of critical and relative sharpness that bridges loss landscape geometry with LLM training practice.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive experiments from toy MLPs and 100M Transformers to full OLMo-2 7B pre-training and mid-training trajectories.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear narrative, rigorous derivations under quadratic assumptions, and well-designed empirical validations.
- Value: ⭐⭐⭐⭐⭐ Provides practitioners with an actionable, low-cost diagnostic tool for monitoring pre-training health and optimizing data mixing.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] A Theory of Training Profit-Optimal LLMs](https://en.papernotes.org/NeurIPS2026/llm_pretraining/a_theory_of_training_profit-optimal_llms/)
- [\[ACL 2025\] Training Dynamics Underlying Language Model Scaling Laws: Loss Deceleration and Zero-Sum Learning](../../ACL2025/llm_pretraining/training_dynamics_underlying_language_model_scaling_laws_loss_deceleration_and_z.md)
- [\[NeurIPS 2026\] Accelerating LLM Pre-Training through Flat-Direction Dynamics Enhancement](accelerating_llm_pre-training_through_flat-direction_dynamics_enhancement.md)
- [\[ICLR 2026\] Intrinsic Training Dynamics of Deep Neural Networks](../../ICLR2026/llm_pretraining/intrinsic_training_dynamics_of_deep_neural_networks.md)
- [\[NeurIPS 2026\] Lumos: Tracing Parametric Knowledge from Training Data to Behavioral Outputs in LLMs](https://en.papernotes.org/NeurIPS2026/llm_pretraining/lumos_tracing_parametric_knowledge_from_training_data_to_behavioral_outputs/)

</div>

<!-- RELATED:END -->
