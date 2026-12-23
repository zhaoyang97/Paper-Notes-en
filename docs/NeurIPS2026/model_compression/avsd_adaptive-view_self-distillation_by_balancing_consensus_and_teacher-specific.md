---
title: >-
  [Paper Note] AVSD: Adaptive-View Self-Distillation by Balancing Consensus and Teacher-Specific Privileged Signals
description: >-
  [NeurIPS 2026][Model Compression][Self-Distillation] AVSD decouples multi-view privileged self-distillation into geometric consensus and arithmetic marginal residuals via dual-constrained gating to improve math and code reasoning.
tags:
  - NeurIPS 2026
  - Model Compression
  - Self-Distillation
  - Privileged Information
  - Mathematical Reasoning
date: 2026-10-29
content_hash: c5d224d1f7d3a999
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/model_compression/avsd_adaptive-view_self-distillation_by_balancing_consensus_and_teacher-specific/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/model_compression/avsd_adaptive-view_self-distillation_by_balancing_consensus_and_teacher-specific/) for clean math rendering, diagrams, and cross-venue search.

# AVSD: Adaptive-View Self-Distillation by Balancing Consensus and Teacher-Specific Privileged Signals

**Conference**: NeurIPS 2026  
**arXiv**: [2605.20643](https://arxiv.org/abs/2605.20643)  
**OpenReview**: [https://openreview.net/forum?id=fRtcETLCZ2](https://openreview.net/forum?id=fRtcETLCZ2)  
**Code**: [https://github.com/duykhuongnguyen/AVSD](https://github.com/duykhuongnguyen/AVSD)  
**Area**: Model Compression  
**Keywords**: self-distillation, privileged information, on-policy learning, geometric consensus, mathematical reasoning  
**Web**: [https://en.papernotes.org/NeurIPS2026/model_compression/avsd_adaptive-view_self-distillation_by_balancing_consensus_and_teacher-specific/](https://en.papernotes.org/NeurIPS2026/model_compression/avsd_adaptive-view_self-distillation_by_balancing_consensus_and_teacher-specific/)  

## TL;DR
To tackle distribution shifts and ungeneralizable artifacts from committing to a single privileged teacher view, AVSD extracts stable update directions from cross-view geometric consensus and selectively integrates arithmetic marginal residuals via an alignment- and magnitude-constrained gate for on-policy self-distillation.

## Background & Motivation
In post-training large language models (LLMs) for complex reasoning tasks such as competition math and program synthesis, reinforcement learning with verifiable rewards (RLVR, e.g., GRPO) has become the dominant paradigm. However, RLVR relies heavily on sparse, outcome-level binary rewards; when a model struggles to generate any correct solution during exploration, the learning signal completely vanishes, resulting in high sampling inefficiency. While knowledge distillation can offer dense token-level feedback, standard offline distillation suffers from severe train-test mismatch. On-policy self-distillation overcomes this by training the model on its own generated rollouts using itself conditioned on training-time privileged information (e.g., ground-truth rationale, final answers, or hints) as a teacher, yet existing frameworks implicitly assume that a single privileged view remains fixed throughout training.

This single-view paradigm introduces a fundamental information asymmetry and optimization tension. In practice, no single privileged format is universally optimal across tasks or model scales. Conditioning the teacher on a complete reference solution locks it into rigid reasoning patterns that may diverge sharply from the student rollout, exerting pressure to encode view-specific correlations that the student cannot access during inference (privileged information leakage). Conversely, conditioning solely on final answers preserves student exploration flexibility but leaves intermediate tokens with inadequate dense guidance. Different privileged views vary widely in information density and induced teacher-student distribution shifts, and committing to any single view degrades out-of-domain reasoning generalization.

This paper tackles this issue from a multi-view consensus perspective: when multiple distinct privileged views agree on promoting or suppressing a given token, that update direction represents a robust and task-relevant learning signal; conversely, support from an isolated view may carry complementary reasoning paths but risks conveying privileged noise. **The core idea is to decompose multi-view self-distillation into a stable cross-view geometric consensus target and an arithmetic marginal residual, utilizing a dual-constrained adaptive gate on directional alignment and relative magnitude to selectively incorporate beneficial residuals while strictly preserving the consensus update direction.**

## Method

### Overall Architecture
For each prompt $x$, the student model generates an on-policy rollout $y \sim P_\theta^S(\cdot \mid x)$. At each prefix $h_t = (x, y_{<t})$, the same base model is conditioned on $M$ distinct privileged views (e.g., full solutions, partial rationales, and final answers in math) to instantiate a teacher family $\{q_t^{(m)}\}_{m=1}^M$. AVSD constructs two pooled distributions: a geometric consensus target that captures intersection support across all views, and an arithmetic marginal target that retains union support across any view. The gap between them defines the non-negative cross-view residual. An adaptive gating module evaluates view alignment and relative magnitude to reconstruct a token-level distillation target, optimizing the student via reverse-KL divergence without incurring extra rollout sampling costs.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Student input x and on-policy rollout y ~ P_θ(·|x)"] --> B["Construct multi-view privileged teacher family {q_t^(m)}"]
    B --> C["Dual pooled targets: geometric consensus q_t^G & arithmetic marginal q_t^A"]
    C --> D["Dual-constrained adaptive residual gate: alignment C_t & magnitude ratio R_t"]
    D --> E["Reconstructed target distribution q_t* & bounded reverse-KL distillation"]
```

### Key Designs

**1. Geometric Consensus and Arithmetic Marginal Targets: Decoupling Consensus from Residual Support**

Standard on-policy self-distillation computes reverse-KL token advantages from a single teacher. Under $M$ privileged views $\{r^{(m)}\}_{m=1}^M$, each view induces a per-view advantage $\Delta_t^{(m)}(v) := \log q_t^{(m)}(v) - \log p_t(v)$. To capture stable signals shared across all views, AVSD introduces the unnormalized geometric consensus target $\widetilde{q}_t^G(v)$, which solves the average reverse-KL minimization over the teacher family:
$$\widetilde{q}_t^G(v) = \exp\left(\frac{1}{M}\sum_{m=1}^M \log q_t^{(m)}(v)\right), \quad A_t^G(v) = \log \widetilde{q}_t^G(v) - \log p_t(v) = \frac{1}{M}\sum_{m=1}^M \Delta_t^{(m)}(v)$$
Because the geometric mean heavily penalizes tokens assigned near-zero probability by any single view, $A_t^G(v)$ provides an intrinsically conservative, robust average signed update direction. Concurrently, to avoid discarding valid reasoning paths supported by only a subset of views, the arithmetic marginal target is formulated as $q_t^A(v) = \frac{1}{M}\sum_{m=1}^M q_t^{(m)}(v)$, which minimizes the average forward-KL divergence. By the AM-GM inequality, the cross-view residual is guaranteed to be non-negative:
$$J_t(v) := \log q_t^A(v) - \log \widetilde{q}_t^G(v) \ge 0$$
This residual explicitly quantifies the extra probability mass preserved by the permissive arithmetic marginal but omitted by the strict geometric consensus.

**2. Dual-Constrained Adaptive Gating: Preserving Consensus Direction via Bounded Residuals**

Directly distilling from the arithmetic target risks allowing an individual privileged view to override consensus (e.g., when one view strongly promotes a token while others suppress it). AVSD defines the reconstructed advantage as $\widehat{A}_t(v) = A_t^G(v) + \lambda_t(v) J_t(v)$, where the gate $\lambda_t(v) \in [0, 1]$ comprises two cooperative terms:
$$\lambda_t(v) = C_t(v) R_t(v) = \left( \frac{|A_t^G(v)|}{\frac{1}{M}\sum_{m=1}^M |\Delta_t^{(m)}(v)| + \epsilon} \right) \left( \frac{|A_t^G(v)|}{|A_t^G(v)| + J_t(v) + \epsilon} \right)$$
The alignment component $C_t(v)$ gauges whether all views share the same sign: it approaches 1 when views agree on promotion or suppression, and vanishes when positive and negative updates conflict. The magnitude component $R_t(v)$ prevents large residuals from dominating weak consensus. Crucially, algebraic expansion reveals that $\lambda_t(v) J_t(v) \le |A_t^G(v)|$. Consequently, the residual can only modulate the update step size and can never flip the sign determined by $A_t^G(v)$, mathematically safeguarding the student from view-specific hallucinations and privileged artifacts.

**3. Reconstructed Teacher Target and Computationally Efficient On-Policy Distillation**

Reweighting the geometric consensus target with the gated residual yields the normalized reconstructed target distribution $q_t^\star(v)$:
$$q_t^\star(v) = \frac{\widetilde{q}_t^G(v)\exp(\lambda_t(v)J_t(v))}{\sum_{u \in \mathcal{V}} \widetilde{q}_t^G(u)\exp(\lambda_t(u)J_t(u))}$$
Setting $\lambda_t(v) = 0$ reduces the formulation to pure geometric consensus, while $\lambda_t(v) = 1$ recovers the arithmetic marginal. When training with reverse-KL loss $\mathcal{L}_{\mathrm{AVSD}}(\theta) = \mathbb{E}[D_{\mathrm{KL}}(p_t(\cdot) \parallel \operatorname{sg}[q_t^\star(\cdot)])]$, policy gradients on sampled tokens evaluate directly to $\widehat{A}_t(y_t)$. Because student rollouts are sampled once on-policy, evaluating multiple teacher views requires only batched or parallel prefill forward passes over the prompt and generated prefix. This incurs only a modest 13% wall-clock overhead compared to single-view OPSD.

### Loss & Training
The framework minimizes the reverse-KL objective using stop-gradients on all teacher distributions and the reconstructed target. Models are trained using LoRA (rank=64, alpha=128 across all attention and MLP projection layers) with the AdamW optimizer at a learning rate of $5 \times 10^{-6}$ and an effective batch size of 16 for 200 steps. Autoregressive rollout generation uses temperature 0.7 with 1 rollout per prompt (in contrast to 8 rollouts and 500 steps in GRPO), drastically reducing test-time and training-time compute requirements.

## Key Experimental Results

### Main Results
AVSD is evaluated on competition-level mathematics (AIME 2024, AIME 2025, HMMT 2025) and coding benchmarks (Codeforces, LiveCodeBench v6) across multiple open-weight foundation models using Avg@8 accuracy.

| Base Model | Benchmark / Task | Metric (Avg@8) | Ours (AVSD) | Prev. SOTA (GRPO/OPSD) | Gain |
|------------|------------------|----------------|-------------|------------------------|------|
| Qwen3-4B | AIME 2024 | Accuracy (%) | **76.2** | 73.3 (OPSD) | +2.9% |
| Qwen3-4B | AIME 2025 | Accuracy (%) | **68.3** | 65.7 (GRPO) | +2.6% |
| Qwen3-4B | HMMT 2025 | Accuracy (%) | **44.2** | 43.3 (OPSD) | +0.9% |
| Qwen3-4B | Codeforces | Accuracy (%) | **65.6** | 63.6 (OPSD) | +2.0% |
| Qwen3-4B | LiveCodeBench | Accuracy (%) | **45.4** | 45.2 (OPSD) | +0.2% |
| Qwen3-4B | All-Task Average | Accuracy (%) | **59.9** | 58.2 (OPSD) | +1.7% |
| Qwen3-8B | AIME 2024 | Accuracy (%) | **75.4** | 74.2 (OPSD) | +1.2% |
| Qwen3-8B | AIME 2025 | Accuracy (%) | **69.6** | 67.1 (GRPO) | +2.5% |
| Qwen3-8B | HMMT 2025 | Accuracy (%) | **47.1** | 43.0 (GRPO) | +4.1% |
| Qwen3-8B | Codeforces | Accuracy (%) | **65.8** | 63.2 (OPSD) | +2.6% |
| Qwen3-8B | LiveCodeBench | Accuracy (%) | **52.4** | 50.3 (OPSD) | +2.1% |
| Qwen3-8B | All-Task Average | Accuracy (%) | **62.1** | 59.2 (OPSD) | +2.9% |
| DeepSeek-R1-Distill-7B | All-Task Average | Accuracy (%) | **41.4** | 39.3 (GRPO) | +2.1% |

### Ablation Study
Ablation experiments conducted on Qwen3-4B isolate the impact of geometric consensus, arithmetic marginal pooling, and adaptive gating against single-view baselines.

| Config | AIME24 | AIME25 | HMMT25 | 3-Math Avg. | Note |
|--------|--------|--------|--------|-------------|------|
| **AVSD (full model)** | **76.2** | **68.3** | **44.2** | **62.9** | Geometric consensus + gated arithmetic residual |
| w/o residual (consensus-only) | 74.5 | 67.8 | 42.1 | 61.5 | Discards $J_t(v)$, overly conservative (-1.4%) |
| w/o consensus (arithmetic-only) | 75.0 | 66.0 | 42.7 | 61.2 | Directly distills from $q_t^A$, noise-sensitive (-1.7%) |
| Single-View OPSD (full solution) | 73.3 | 65.4 | 43.3 | 60.7 | Standard reference-solution teacher (-2.2%) |
| Single-View OPSD (final answer) | 70.8 | 64.9 | 39.7 | 58.5 | Insufficient token-level guidance (-4.4%) |
| Single-View OPSD (partial rationale) | 72.1 | 63.8 | 40.5 | 58.8 | Incomplete intermediate reasoning trace (-4.1%) |

### Key Findings
- **Task-Dependent Superiority of Single Views**: No isolated privileged view consistently outperforms others across tasks. In coding, reference solutions dominate Codeforces while execution feedback proves superior on LiveCodeBench; AVSD dynamically reconciles them to achieve the overall highest score on both benchmarks.
- **Superior Token-Level Credit Reliability**: On incorrect student rollouts, GRPO suffers from zero gradient feedback in 29.6% of instances due to the absence of successful samples. Single-view OPSD incorrectly rewards erroneous tokens with positive advantage on 12.3% of high-impact positions. AVSD slashes this error rate to 2.9% by leveraging multi-view consensus.
- **Adaptive Gate Dynamics & Computational Cost**: The residual gate opens on 21% to 27% of token positions across model variants, confirming that AVSD selectively incorporates complementary signals without collapsing to either extreme. Training step latency rises modestly from 41.5s to 46.7s (+12.5%) relative to OPSD.

## Highlights & Insights
- **Geometric vs. Arithmetic Mean Duality**: The formulation establishes a principled link between opinion pooling and on-policy distillation, mapping reverse-KL minimization to conservative consensus (geometric mean) and forward-KL minimization to permissive marginalization (arithmetic mean).
- **Directional Invariance Guarantee**: The mathematical guarantee $\lambda_t(v) J_t(v) \le |A_t^G(v)|$ ensures that residual information adjusts update magnitude without ever reversing the consensus direction, eliminating privileged hallucination risks.
- **Broad Versatility Across Reasoning Paradigms**: The multi-view abstraction applies naturally to heterogeneous supervision forms, seamlessly accommodating mathematical steps, execution logs, and algorithmic hints.

## Limitations & Future Work
- **Dependence on View Construction Quality**: Performance relies on access to reasonably informative and diverse privileged views; corrupt or redundant views may dilute the consensus signal.
- **Extension to Multi-Turn Interactive Settings**: Current evaluations focus on single-turn reasoning tasks; adapting online multi-view self-distillation to multi-turn agent environments with dynamic tool interactions remains an open challenge.
- **Theoretical Specificity to Reverse-KL Objectives**: While the reconstructed teacher distribution can be paired with forward-KL or symmetric divergences, the bounded-advantage interpretation strictly hinges on the policy-gradient formulation of reverse-KL.

## Related Work & Insights
- **vs. Single-View Self-Distillation (OPSD, Zhao et al. 2026)**: OPSD relies on a static privileged context, risking severe distribution shifts and privileged leakage. AVSD reconciles multiple views via gated consensus.
- **vs. Group Relative Policy Optimization (GRPO, Shao et al. 2024)**: GRPO provides outcome-level scalar feedback and fails in zero-reward exploration deadlocks. AVSD delivers dense, robust token-level advantages.
- **vs. Hybrid Privileged RL (Self-Distilled RLVR / Yang et al. 2026)**: While previous hybrid approaches rely on external environment rewards to anchor update directions, AVSD extracts intrinsic update directions directly from the geometric geometry of a multi-teacher family.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Elegant decomposition of multi-view distillation into consensus and bounded residual signals with solid theoretical backing.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Thoroughly validated across multiple model families and scales on competition math and code benchmarks with granular credit allocation analysis.
- Writing Quality: ⭐⭐⭐⭐⭐ Cohesive, lucid narrative with rigorous mathematical derivations and clear visual interpretations.
- Value: ⭐⭐⭐⭐⭐ Offers a practical, generalizable blueprint for post-training LLMs on privileged supervision without extra rollout overhead.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Rebellious Student: Reversing Teacher Signals for Reasoning Exploration with Self-Distilled RLVR](rebellious_student_reversing_teacher_signals_for_reasoning_exploration_with_self.md)
- [\[NeurIPS 2026\] SHRED: Retain-Set-Free Unlearning via Self-Distillation with Logit Demotion](https://en.papernotes.org/NeurIPS2026/model_compression/shred_retain-set-free_unlearning_via_self-distillation_with_logit_demotion/)
- [\[NeurIPS 2026\] Learning from the Self-future: On-policy Self-distillation for dLLMs](learning_from_the_self_future_on_policy_self_distillation_for_dllms.md)
- [\[NeurIPS 2026\] Procedural Memory Distillation: Online Reflection for Self-Improving Language Models](procedural_memory_distillation_online_reflection_for_self-improving_language_mod.md)
- [\[NeurIPS 2026\] DDMS: Discriminative Distillation of Multi-view Foundational Features into Single-view Models](https://en.papernotes.org/NeurIPS2026/model_compression/ddms_discriminative_distillation_of_multi_view_foundational_features_into_single/)

</div>

<!-- RELATED:END -->
