---
title: >-
  [Paper Note] Evidence-RL: Towards Evidence-Intensive Visual Reasoning
description: >-
  [NeurIPS 2026][VLM Reasoning][Multimodal RL] Proposes Counterfactual Evidence Disentanglement (CED) with GRPO to eliminate language prior shortcuts via feature-space local intervention audits.
tags:
  - NeurIPS 2026
  - VLM Reasoning
  - Multimodal RL
  - Counterfactual Intervention
  - Visual Grounding
date: 2026-10-30
content_hash: 1acacc8313aeac27
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/vlm_reasoning/evidence_rl_towards_evidence_intensive_visual_reasoning/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/vlm_reasoning/evidence_rl_towards_evidence_intensive_visual_reasoning/) for clean math rendering, diagrams, and cross-venue search.

# Evidence-RL: Towards Evidence-Intensive Visual Reasoning

**Conference**: NeurIPS 2026  
**arXiv**: [2608.08021](https://arxiv.org/abs/2608.08021)  
**Code**: [https://evidencerl.github.io](https://evidencerl.github.io)  
**Area**: VLM Reasoning  
**Keywords**: Multimodal RL, Counterfactual Intervention, Visual Grounding, GRPO, Hallucination Mitigation  
**Web**: [https://en.papernotes.org/NeurIPS2026/vlm_reasoning/evidence_rl_towards_evidence_intensive_visual_reasoning/](https://en.papernotes.org/NeurIPS2026/vlm_reasoning/evidence_rl_towards_evidence_intensive_visual_reasoning/)  

## TL;DR
Proposes Counterfactual Evidence Disentanglement (CED), a post-training audit that measures candidate answer support drop under feature-space mean replacement of object-centric evidence regions versus matched non-evidence regions, integrating the resulting causal evidence margin into GRPO to eliminate language-prior shortcuts with zero inference overhead.

## Background & Motivation
Vision-language models (VLMs) have demonstrated impressive multimodal reasoning capabilities across visual question answering, counting, and spatial relation tasks. However, high benchmark accuracy frequently masks a critical vulnerability: models often succeed without inspecting the concrete visual evidence required to justify their answers. Instead, they exploit language priors, scene-level regularities, or dataset shortcuts—for instance, asserting default counts or spatial arrangements regardless of visual modifications, or generating plausible-sounding rationales that directly contradict the physical contents of the image.

Recent perception-aware post-training approaches attempt to mitigate this issue by incorporating visual supervision into reinforcement learning. Methods such as PAPO introduce global image corruptions, while VPPO employs internal attention weights as visual dependency proxies. Nevertheless, these approaches target coarse visual sensitivity rather than causal evidence dependence. A natural image contains target evidence alongside irrelevant background context and salient distractors; global perturbations introduce out-of-distribution masking artifacts and measure overall image sensitivity rather than pinpointing whether an answer relies on local decisive evidence. Furthermore, internal attention weights act merely as routing heuristics rather than falsifiable tests of support. Meanwhile, text-only process rewards and self-evolution schemes remain "evidence-closed" under the structural causal graph, rendering genuine grounding formally unidentifiable from shortcut reasoning when both pathways terminate at the same output string.

Viewing grounding through a structural causal graph, the challenge lies in isolating the target-evidence path from shortcut and nuisance paths. **The core idea is to frame evidence grounding as a training-time counterfactual test: intervene locally on proposed Evidence Regions via feature-space mean replacement, compare the candidate response's support drop against matched non-evidence reference regions to form an evidence margin, and integrate this margin into GRPO to reward correct answers that causally depend on visual evidence.**

## Method

### Overall Architecture
Evidence-RL is a training-time post-training framework that audits visual evidence dependence without requiring question-specific region annotations or adding inference-time overhead. Given an input image, a question, and a sampled response from the policy, the system identifies an object-centric Evidence Region candidate using weak object detection priors and samples spatially separated, area-matched non-evidence regions as a local null baseline. The pipeline applies a local mean replacement intervention directly in the merged visual token feature space, evaluates the counterfactual log-likelihood drop of the candidate response, and computes a standardized evidence margin. This margin is passed through a non-linear gate that modulates answer correctness within Group Relative Policy Optimization (GRPO), rewarding rollouts whose correctness is anchored in visual evidence.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input Image & Query<br/>I, q"] --> B["Policy Candidate Rollout<br/>y ~ π_θ(·|I, q)"]
    B --> C["Weak Evidence Proposal<br/>Select Ω_ev & K non-evidence Ω_non"]
    C --> D["Feature-Space Mean Replacement<br/>h_i_tilde = μ_T baseline preservation"]
    D --> E["Counterfactual Likelihood Drop<br/>s(Ω) = log π(y|I) - log π(y|I_tilde)"]
    E --> F["Local-Null Normalized Evidence Margin<br/>m(I, q, y) = tanh(z-score)"]
    F --> G["Correctness-Anchored Gated Reward<br/>R_train = R_ans · g(m) + ε_tie · m"]
    G --> H["GRPO Advantage & Policy Update<br/>Zero inference-time cost"]
```

### Key Designs

**1. Feature-space mean replacement: removing target evidence while preserving the local representation manifold**

Standard visual interventions such as pixel zeroing, Gaussian noise, or global corruption introduce significant distribution-shift artifacts, confounding causal evidence removal with model sensitivity to arbitrary corruption noise. To isolate evidence while keeping the feature manifold intact, CED intervenes on visual tokens after spatial merging at the vision encoder's final layer. For an Evidence Region $\Omega$ mapped to visual token indices $\mathcal{T}(\Omega)$, each token vector is substituted with the mean vector $\boldsymbol{\mu}_T$ of its spatial neighborhood outside $\mathcal{T}(\Omega)$:

$$\tilde{\mathbf{h}}_{i} = \begin{cases} \boldsymbol{\mu}_{T} & \text{if } i \in \mathcal{T}(\Omega), \\ \mathbf{h}_{i} & \text{otherwise} \end{cases}$$

Decomposing the original token into a context baseline and an evidence component $h_T = b_T + e_T$, first-order Taylor expansion reveals that mean replacement isolates the desired evidence-removal term $-J_T e_T$ with only a minor neighborhood offset artifact $J_T \delta_T$. In contrast, zero replacement introduces a large systematic baseline-removal penalty $-J_T b_T$, distorting causal attribution.

**2. Non-evidence reference regions as a local null: discounting generic perturbation and scale sensitivity**

A response's log-likelihood drop under spatial intervention can stem from generic sensitivity to feature perturbations or large region areas rather than genuine evidence grounding. CED constructs $K$ area-matched non-evidence regions $\{\Omega_k^{\mathrm{non}}\}_{k=1}^K$ satisfying spatial separation ($\text{IoU} \le 0.05$ with $\Omega^{\mathrm{ev}}$) to establish a sample-specific null distribution. The sensitivity of candidate response $y$ to region intervention is defined as $s(\Omega) = \log\pi_\theta(y \mid I, q) - \log\pi_\theta(y \mid \tilde{I}_{\setminus \Omega}, q)$. CED then evaluates the standardized z-score of the Evidence Region sensitivity against the non-evidence distribution, mapped into $[-1, 1]$ via hyperbolic tangent:

$$m(I, q, y) = \tanh\left(\frac{s(\Omega^{\mathrm{ev}}) - \mu(s^{\mathrm{non}})}{\sigma(s^{\mathrm{non}}) + \epsilon}\right)$$

A positive evidence margin $m$ emerges only when the candidate answer is substantially more sensitive to the Evidence Region than to area-matched background distractors, cleanly filtering out non-evidence sensitivity.

**3. Correctness-anchored gated reward and answer-level scoring: eliminating length hacking and stabilizing GRPO**

Applying dense token-level evidence rewards across full Chain-of-Thought (CoT) sequences allows the policy to game GRPO by truncating connective reasoning tokens to artificially inflate average per-token evidence density, causing reasoning chains to collapse into shorthand cues. To eliminate this degenerative failure mode, Evidence-RL restricts scoring to the final answer span (Answer-CED) and structures the training reward as a correctness-anchored non-linear gate:

$$R_{\text{train}} = R_{\text{ans}} \cdot g(m) + \varepsilon_{\text{tie}} m, \qquad g(m) = \frac{1}{2}\left(1 + \tanh\left(\frac{m}{\tau_g}\right)\right)$$

with temperature $\tau_g = 0.20$ and tiebreaker weight $\varepsilon_{\text{tie}} = 0.10$. When an answer is correct ($R_{\text{ans}} \approx 1$), $g(m)$ acts as a multiplicative gate rewarding evidence-grounded trajectories while heavily discounting prior-driven guesses. When an answer is incorrect ($R_{\text{ans}} \to 0$), the term collapses to a bounded tiebreaker, ensuring that answer correctness dominates group advantage calculations while providing decisive within-group gradient separation among identical correct answers.

### Loss & Training
The framework is optimized using GRPO with a group size of 32 and 2,000 update steps. Training updates are confined to the top 4 layers of the backbone (or parameterized via LoRA with $r=16, \alpha=32$), maintaining a learning rate of $1 \times 10^{-5}$ and a KL penalty coefficient of $0.01$. The training set comprises 15,314 samples from COCO val2017 spanning counting, attribute, and spatial tasks, relying solely on off-the-shelf bounding boxes without human per-question evidence annotations.

## Key Experimental Results

### Main Results
Evaluation spans nine public benchmarks covering fine-grained grounding (CountBench, SpatialEval, HallusionBench, VLMsAreBlind, FREAK) and general multimodal reasoning (MathVista, MMBench, MMMU, ScienceQA). Evidence-RL (Ours) is benchmarked against leading RL post-training baselines using Qwen2.5-VL-7B as the common backbone.

| Benchmark | Category | Qwen2.5-VL-7B Base | VPPO-7B | PAPO-G-H | SophiaVL-R1 | Ours (Evidence-RL) | Gain (Δ) |
|---|---|---|---|---|---|---|---|
| CountBench | Fine-grained Counting | 81.82 | 85.90 | 90.90 | 82.83 | **88.89** | +7.07 |
| SpatialEval | Spatial Reasoning | 59.21 | 61.80 | 64.80 | 61.38 | **63.34** | +4.13 |
| HallusionBench | Hallucination Detection | 68.64 | 68.20 | 69.50 | 66.87 | **70.08** | +1.44 |
| VLMsAreBlind | Visual Perception Bottleneck | 46.44 | 49.35 | 47.92 | 47.09 | **54.02** | +7.58 |
| FREAK | Counter-Prior Reasoning | 12.18 | 12.70 | 12.80 | 24.18 | **26.40** | **+14.22** |
| MathVista | Visual Math Reasoning | 63.10 | 67.90 | 69.40 | 66.30 | **69.40** | +6.30 |
| MMBench | General Multimodal | 84.73 | 84.90 | 82.80 | 87.41 | **87.53** | +2.80 |
| MMMU | Expert Multidiscipline | 50.63 | 52.10 | 50.50 | 52.18 | **57.47** | +6.84 |
| ScienceQA | Scientific Question Answering | 83.98 | 88.40 | 85.60 | 87.64 | **87.08** | +3.10 |
| **Average** | 9 Benchmarks Overall | 61.19 | 63.47 | 63.80 | 63.99 | **67.13** | **+5.94** |

### Ablation Study
A strictly controlled comparison on Qwen3.5-9B under matched training data (15,314 samples), compute budget (2,000 steps), and router configurations isolates the contribution of CED and evaluates architectural variants.

| Configuration / Method | Average Score (Avg) | Net Gain (Δ vs Base) | Observations & Failure Modes |
|---|---|---|---|
| Frozen Base (Qwen3.5-9B) | 62.46 | — | Base pre-trained multimodal foundation model |
| Correctness-only ($\lambda=0$) | 61.22 | -1.24 | Suffers from severe negative transfer on general reasoning |
| Retrained VPPO (Attention Proxy) | 60.68 | -1.78 | Attention heuristics fail to capture causal dependencies |
| Retrained PAPO (Global Perturbation) | 41.07 | -21.39 | Degenerates into repetitive loops; 58% budget exhaustion at 24k tokens |
| **Answer-CED (Full Model)** | **73.80** | **+11.34** | Consistent positive gains on all 9 benchmarks (+12.58 over correctness-only) |
| CoT-CED Variant | 73.06 | +10.60 | High training rewards but collapses CoT length to 3.6 tokens on counting |
| Zero Replacement Intervention | — | — | AUC drops to 0.6409 (vs 0.6686 for mean replacement due to baseline shock) |
| Global Masking Perturbation | — | — | Discrimination drops to 0.4900 (below random chance), confirming local need |

### Key Findings
- **Correctness-only RL exhibits reward zero-variance and negative transfer**: Rewarding string correctness alone produces a within-group zero-variance rate of 94.9% on evidence-intensive tasks. Because correct answers driven by prior shortcuts receive identical reward to grounded answers, policy optimization fails to discriminate trajectories, leading to negative transfer on downstream reasoning tasks (-1.24 on Qwen3.5-9B).
- **Causal evidence grounding resolves prior-conflict reasoning**: On FREAK, which specifically probes counter-prior visual reasoning, Evidence-RL delivers remarkable absolute improvements of +14.22% on Qwen2.5-VL-7B and +13.17% on Qwen3.5-9B. Qualitative cases demonstrate that while baselines adhere to canonical language priors (e.g., predicting 2 rolling-pin handles or 2 eyeglass arms), Evidence-RL correctly recovers the anomalous 1-handle or 1-arm configuration shown in the image.
- **Answer-level interface prevents reasoning length collapse**: While CoT-CED achieves higher apparent training rewards, it suffers from process-reward hacking, shrinking average CoT length from 49.3 tokens down to 3.6 tokens on counting tasks. Answer-CED removes this exploit by evaluating only the final answer span, sustaining detailed multi-sentence visual inspection while achieving superior downstream generalization.

## Highlights & Insights
- **Operationalizing structural causal grounding into zero-overhead post-training**: Formalizes the distinction between coarse image sensitivity and counterfactual evidence dependence, translating causal path decomposition into an efficient training-time diagnostic that requires no specialized verifier and leaves inference latency completely unaffected.
- **Local null baseline via area-matched non-evidence references**: Elegantly addresses intervention artifacts and region area confounding by benchmarking evidence sensitivity against matched reference regions from the same image, establishing a sample-specific statistical null hypothesis without human negative annotations.
- **Broad cross-backbone transferability**: Proves consistently effective across four diverse foundation backbones (Qwen2.5-VL-3B/7B, Qwen3-VL-8B-Instruct, and Qwen3.5-9B), yielding non-negative gains across all 36 evaluated benchmark-backbone pairs.

## Limitations & Future Work
- **Dependence on bounding box proposals**: The current framework relies on off-the-shelf object detection bounding boxes from dataset metadata (such as COCO), which may become imprecise or overly coarse for dense visual charts, irregular segmentation shapes, or microscopic text.
- **Restricted variance in binary decision tasks**: On binary presence tasks (Yes/No), restricted output cardinality limits within-group rollout diversity, resulting in a higher baseline zero-variance rate that dampens CED's discriminative leverage.
- **Future directions**: Extending counterfactual evidence disentanglement to continuous mask proposals via cross-attention guidance, as well as applying the evidence audit to embodied agent trajectory planning and high-resolution document parsing.

## Related Work & Insights
- **vs PAPO (Wang et al., 2025d)**: PAPO enforces KL divergence constraints between original and globally perturbed images, which introduces severe out-of-distribution noise and triggers repetitive generation loops during long-sequence rollouts; Evidence-RL applies local feature-space mean replacement, ensuring stable convergence without harming general language reasoning.
- **vs VPPO (Huang et al., 2025)**: VPPO uses attention weights as visual dependency proxies, but internal attention correlates poorly with causal falsification; Evidence-RL measures true counterfactual likelihood drop, achieving robust transfer without negative reasoning degradation.
- **vs SophiaVL-R1 / VLM-R1 (Fan et al., 2025; Shen et al., 2025)**: Text-only process reward models and self-verifiers are structurally "evidence-closed," making it impossible to distinguish genuine visual grounding from well-articulated hallucinations; CED breaks this closure by directly conditioning on visual counterfactual interventions.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Formulates a rigorous causal path decomposition for VLM grounding and implements feature-space counterfactual evidence audits without per-query annotations.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensively validated across 9 benchmarks and 4 diverse backbones, with extensive signal telemetry, blindfold controls, and ablation of intervention modalities.
- Writing Quality: ⭐⭐⭐⭐⭐ Outstanding causal argumentation, crystal-clear mathematical formulations, and tightly organized diagnostic narratives.
- Value: ⭐⭐⭐⭐⭐ Directly resolves the prevalent shortcut-learning and language-prior overfitting bottlenecks in multimodal RL, presenting high practical utility for production VLM post-training.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] DRAGON: A Benchmark for Evidence-Grounded Visual Reasoning over Diagrams](https://en.papernotes.org/NeurIPS2026/vlm_reasoning/dragon_a_benchmark_for_evidence_grounded_visual_reasoning_over_diagrams/)
- [\[NeurIPS 2026\] TopoGraphRAG-Bench: Evaluating Multimodal GraphRAG on Layout-Grounded Evidence Reasoning](https://en.papernotes.org/NeurIPS2026/vlm_reasoning/topographrag-bench_evaluating_multimodal_graphrag_on_layout-grounded_evidence_re/)
- [\[NeurIPS 2026\] Taming CoT Obfuscation in VLMs: From Mechanistic Evidence to Activation-Level Enforcement](https://en.papernotes.org/NeurIPS2026/vlm_reasoning/taming_cot_obfuscation_in_vlms_from_mechanistic_evidence_to_activation-level_enf/)
- [\[CVPR 2026\] DocSeeker: Structured Visual Reasoning with Evidence Grounding for Long Document Understanding](../../CVPR2026/vlm_reasoning/docseeker_long_document_understanding.md)
- [\[CVPR 2026\] Conan: Progressive Learning to Reason Like a Detective over Multi-Scale Visual Evidence](../../CVPR2026/vlm_reasoning/conan_progressive_learning_to_reason_like_a_detective_over_multi-scale_visual_ev.md)

</div>

<!-- RELATED:END -->
