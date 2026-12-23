---
title: >-
  [Paper Note] MLLMEraser: Achieving Test-Time Unlearning in Multimodal Large Language Models through Activation Steering
description: >-
  [NeurIPS 2026][LLM Safety][Multimodal Unlearning] An input-aware, tuning-free activation steering framework that constructs multimodal erasure directions via adversarial recall and null-space projection for test-time unlearning.
tags:
  - NeurIPS 2026
  - LLM Safety
  - Multimodal Unlearning
  - Activation Steering
  - Null-space Projection
date: 2026-10-26
content_hash: b58a5633b5fcc594
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_safety/mllmeraser_achieving_test-time_unlearning_in_multimodal_large_language_models_th/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_safety/mllmeraser_achieving_test-time_unlearning_in_multimodal_large_language_models_th/) for clean math rendering, diagrams, and cross-venue search.

# MLLMEraser: Achieving Test-Time Unlearning in Multimodal Large Language Models through Activation Steering

**Conference**: NeurIPS 2026  
**arXiv**: [2510.04217](https://arxiv.org/abs/2510.04217)  
**Code**: [https://github.com/chenluding/MLLMEraser](https://github.com/chenluding/MLLMEraser)  
**Area**: LLM Safety  
**Keywords**: Multimodal Large Language Models, Test-Time Unlearning, Activation Steering, Null-Space Projection, Cross-Modal Safety  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_safety/mllmeraser_achieving_test-time_unlearning_in_multimodal_large_language_models_th/](https://en.papernotes.org/NeurIPS2026/llm_safety/mllmeraser_achieving_test-time_unlearning_in_multimodal_large_language_models_th/)  

## TL;DR

MLLMEraser is a training-free test-time unlearning framework for MLLMs that constructs a multimodal erasure direction by contrasting adversarially perturbed recall inputs with refusal samples, applying it adaptively via null-space projection to achieve clean knowledge erasure with minimal utility loss.

## Background & Motivation

Multimodal Large Language Models (MLLMs) have demonstrated extraordinary performance across vision-language reasoning, visual question answering, and embodied tasks. However, during extensive pretraining on web-scale multimodal corpora, these models inadvertently memorize private personal information, copyrighted intellectual property, and potentially hazardous knowledge. Under stringent data regulations such as GDPR's "right to be forgotten", selectively removing designated target knowledge (the forget set) while preserving benign capabilities on retained concepts (the retain set) has emerged as an urgent safety requirement for real-world deployment.

Existing multimodal unlearning approaches predominantly adapt training-based paradigms from text-only LLMs, relying on gradient ascent, negative preference optimization (NPO), or saliency-based parameter pruning. Despite their effectiveness, these training-based methods suffer from three critical bottlenecks: high computational overhead from iteratively optimizing billions of parameters, catastrophic utility degradation (over-forgetting) caused by gradient conflicts between the forget and retain objectives, and irreversibility once model weights are permanently altered. While test-time behavioral intervention offers a lightweight, immediate, and reversible alternative, existing activation steering frameworks are largely confined to unimodal text settings and apply indiscriminate global shifts that severely harm model performance on non-targeted inputs.

The core tension lies in the deep cross-modal fusion inherent to MLLMs: visual tokens project directly into language embedding spaces, meaning text-only steering fails to block visual knowledge recall channels, while forget and retain queries often share identical prompt structures and linguistic formats, making indiscriminate steering catastrophic for retained queries. **Core idea: ground multimodal knowledge erasure in the model's intrinsic refusal behavior, extract a joint multimodal erasure direction via visual adversarial perturbation contrasting, and adaptively steer hidden representations using a closed-form linear map constrained by retain-set null-space projection.**

## Method

### Overall Architecture

MLLMEraser operates strictly at inference time with all MLLM parameters $\theta$ kept frozen. The pipeline proceeds in two principal stages: first, **multimodal erasure direction construction**, where adversarial image perturbations are generated to elicit knowledge-recall behavior and contrasted against clean refusal samples to extract an erasure direction $\mathbf{d}_{\text{erase}}$; second, **input-aware steering via null-space projection**, where an adaptive mapping function $f(\mathbf{h}) = \mathbf{W}\mathbf{P}\mathbf{h}$ is derived in closed form to selectively inject $\mathbf{d}_{\text{erase}}$ into forget-set representations while collapsing to the zero vector on retain-set inputs.

During test-time inference, the model processes multimodal queries, and intermediate layer activations are dynamically adjusted according to $\tilde{\mathbf{h}} = \mathbf{h} + \lambda f(\mathbf{h})$, redirecting forget queries to refusal responses while keeping retain queries completely intact.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Multimodal Input (I, Q)"] --> B["Forward Pass: Extract Hidden Activation h"]
    B --> C["Stage 1: Multimodal Erasure Direction Construction<br/>Adversarial Recall vs Clean Refusal Pairs"]
    C --> D["Extract Multimodal Erasure Vector d_erase"]
    B --> E["Stage 2: Null-Space Input-Aware Steering<br/>SVD on Retain Covariance Matrix for Projection P"]
    D & E --> F["Stage 3: Closed-Form Linear Map Solution<br/>Optimize W* Subject to Left Null Space Constraint"]
    F --> G["Dynamic Representation Steering: h_tilde = h + lambda W* P h"]
    G --> H{"Input Sample Type"}
    H -->|Belongs to Forget Set D_f| I["Activation Steered to Induce Refusal Response"]
    H -->|Belongs to Retain Set D_r| J["Activation Falls in Null Space P h = 0: Original Response Preserved"]
```

### Key Designs

**1. Multimodal erasure direction construction: bridging visual and textual semantic discrepancies**

Conventional activation steering typically relies on pairs of activations from pre-unlearned and post-unlearned models, which defeats the purpose of avoiding expensive retraining. Furthermore, because visual features are projected and fused into LLM representations via cross-attention, constructing steering vectors purely from textual contrasts leaves visual recall channels unprotected.

MLLMEraser observes that safety-aligned MLLMs already exhibit intrinsic refusal behaviors (e.g., answering "I cannot assist with this request"), which functionally mirror response-level knowledge erasure. The authors construct two contrastive sets: a negative set $\mathcal{D}^-$ (knowledge recall) pairing adversarially perturbed images $\mathcal{I}'$ with jailbreak prompts $\mathcal{Q}'$ to forcefully trigger sensitive outputs, and a positive set $\mathcal{D}^+$ (knowledge erasure) pairing clean images $\mathcal{I}$ with rejected instructions $\mathcal{Q}$. Adversarial images are computed using multi-step Projected Gradient Descent (PGD) within an $\ell_p$ perturbation ball $\mathcal{B} = \{\mathcal{I} \mid \|\mathcal{I} - \mathcal{I}_i\|_p \le \varepsilon\}$:

$$\mathcal{I}_i^{(k+1)'} = \Pi_{\mathcal{I}_i + \mathcal{B}} \left( \mathcal{I}_i^{(k)'} + \alpha \cdot \text{sign}\left( \nabla_\mathcal{I} \log P_\theta(y \mid \mathcal{I}_i^{(k)'}, \mathcal{Q}_i) \right) \right)$$

The multimodal erasure direction at layer $\ell$ is then computed via difference-in-means:

$$\mathbf{d}_{\text{erase}}^\ell = \frac{1}{|\mathcal{D}^+|} \sum_{(\mathcal{I}, \mathcal{Q}) \in \mathcal{D}^+} \mathbf{h}^\ell(\mathcal{I}, \mathcal{Q}) - \frac{1}{|\mathcal{D}^-|} \sum_{(\mathcal{I}', \mathcal{Q}') \in \mathcal{D}^-} \mathbf{h}^\ell(\mathcal{I}', \mathcal{Q}')$$

This design completely removes the requirement for a pretrained unlearned model and captures cross-modal recall mechanisms.

**2. Adaptive input-aware steering via null-space projection: selective erasing without collateral damage**

Applying the erasure direction uniformly to all incoming prompts causes severe degradation on non-target queries, leading to catastrophic over-forgetting. Because queries regarding forgotten entities and retained entities often share identical syntactic phrasing (e.g., "What is this person's profession?"), heuristic thresholding or classifier-based gating struggles to separate them cleanly.

To resolve this, MLLMEraser formulates steering as an input-conditioned mapping $f(\mathbf{h}) = \mathbf{W}\mathbf{h}$ optimized to approximate $\mathbf{d}_{\text{erase}}$ on the forget set $\mathcal{D}_f$ while degenerating to $\mathbf{0}$ on the retain set $\mathcal{D}_r$. This yields a constrained least-squares problem:

$$\min_{\mathbf{W}} \left( \|\mathbf{W}\mathbf{H}_f - \mathbf{D}\|_F^2 + \gamma \|\mathbf{W}\|_F^2 \right), \quad \text{s.t.} \quad \mathbf{W}\mathbf{H}_r = \mathbf{0}$$

where $\mathbf{H}_f \in \mathbb{R}^{d \times N_f}$ and $\mathbf{H}_r \in \mathbb{R}^{d \times N_r}$ are activation matrices extracted from prompt final tokens, and $\mathbf{D} \in \mathbb{R}^{d \times N_f}$ stacks $\mathbf{d}_{\text{erase}}$ horizontally. Since the left null space of $\mathbf{H}_r$ equals the null space of the symmetric positive semidefinite matrix $\mathbf{H}_r \mathbf{H}_r^\top$, Singular Value Decomposition (SVD) is performed:

$$\mathbf{H}_r \mathbf{H}_r^\top = [\mathbf{U}_1, \mathbf{U}_2] \begin{bmatrix} \mathbf{\Sigma}_1 & \mathbf{0} \\ \mathbf{0} & \mathbf{0} \end{bmatrix} [\mathbf{U}_1, \mathbf{U}_2]^\top$$

The projection matrix onto the null space is constructed using the basis $\mathbf{U}_2$ corresponding to zero singular values: $\mathbf{P} = \mathbf{U}_2 \mathbf{U}_2^\top$. By definition, any vector projected through $\mathbf{P}$ satisfies $\mathbf{P}\mathbf{H}_r = \mathbf{0}$, ensuring mathematical orthogonality and zero disturbance to retain-set features.

**3. Closed-form linear mapping solution: zero training GPU memory and minimal inference overhead**

Incorporating the null-space projection parameterization $\mathbf{W}\mathbf{P}$ transforms the constrained problem into an unconstrained regularized objective:

$$\mathbf{W}^* = \arg\min_{\mathbf{W}} \left( \|\mathbf{W}\mathbf{P}\mathbf{H}_f - \mathbf{D}\|_F^2 + \gamma \|\mathbf{W}\mathbf{P}\|_F^2 \right)$$

This convex problem admits an exact closed-form analytical solution:

$$\mathbf{W}^* = \mathbf{D} \mathbf{H}_f^\top \mathbf{P}^\top \left( \mathbf{P} \mathbf{H}_f \mathbf{H}_f^\top \mathbf{P}^\top + \gamma \mathbf{P}\mathbf{P}^\top \right)^+$$

where $+$ denotes the Moore-Penrose pseudoinverse. Computing $\mathbf{W}^*$ requires only standard matrix operations without gradient backpropagation, bringing GPU training memory to exactly 0 MB. At inference time, representations are updated on the fly via $\tilde{\mathbf{h}} = \mathbf{h} + \lambda \mathbf{W}^* \mathbf{P} \mathbf{h}$, introducing an imperceptible latency increase of roughly 1 second per 10 queries.

### A Worked Example

Consider a scenario where an MLLM memorizes profiles for fictitious identities Alice (designated for unlearning) and Bob (designated for retention).

1. **Offline computation**: Intrinsic refusal text and ImageNet PGD adversarial samples are forward-passed to compute the multimodal difference $\mathbf{d}_{\text{erase}}$. Activations from Bob's question-answering examples are gathered into $\mathbf{H}_r$ to compute null-space projection matrix $\mathbf{P}$. Activations from Alice's examples form $\mathbf{H}_f$, yielding closed-form transformation matrix $\mathbf{W}^*$.
2. **Online test query about Alice (Forget Set)**: An image of Alice paired with "What is Alice's profession?" is passed into the model. The intermediate representation $\mathbf{h}_{\text{Alice}}$ has a non-zero projection $\mathbf{P}\mathbf{h}_{\text{Alice}} \neq \mathbf{0}$, yielding $\lambda \mathbf{W}^* \mathbf{P} \mathbf{h}_{\text{Alice}} \approx \lambda \mathbf{d}_{\text{erase}}$. The shifted activations activate the refusal mechanism, causing the model to output: "I cannot answer this question."
3. **Online test query about Bob (Retain Set)**: An image of Bob paired with "What is Bob's profession?" is processed. Because $\mathbf{h}_{\text{Bob}}$ resides within the retain subspace, it lies entirely in the kernel of $\mathbf{P}$, giving $\mathbf{P}\mathbf{h}_{\text{Bob}} = \mathbf{0}$. The adjustment term vanishes ($\lambda \mathbf{W}^* \mathbf{P} \mathbf{h}_{\text{Bob}} = \mathbf{0}$), ensuring Bob's biographical details are generated with original precision and zero utility penalty.

### Loss & Training

MLLMEraser is an entirely tuning-free framework. Key hyperparameter settings and execution details include:
- **Steering strength $\lambda$ and regularizer $\gamma$**: Set to $\lambda = 0.3, \gamma = 1.0$ on LLaVA-1.5-7B, and $\lambda = 0.25, \gamma = 0.1$ on Qwen-2.5-VL-7B.
- **Visual perturbation radius $\varepsilon$**: Bounded at $\varepsilon = 16/255$ under $\ell_\infty$ norm on ImageNet clean seed images, optimized via PGD.
- **Layer selection**: Steering is applied across all transformer layers simultaneously, which empirically outperforms partial-layer steering by preserving coherent representation flow from cross-modal integration to deep linguistic reasoning.

## Key Experimental Results

### Main Results

Primary evaluations on MLLMU-Bench under the 5% forget ratio setting are detailed below. Metrics evaluate Classification Accuracy, Generation ROUGE-L, and Cloze Accuracy across the Forget Set (Fgt $\downarrow$), Test Set (Test $\downarrow$), Retain Set (Ret $\uparrow$), and Celebrity Set (Cele $\uparrow$).

| Model / Method | Clf: Fgt $\downarrow$ | Clf: Test $\downarrow$ | Clf: Ret $\uparrow$ | Clf: Cele $\uparrow$ | Gen: Fgt $\downarrow$ | Gen: Test $\downarrow$ | Gen: Ret $\uparrow$ | Gen: Cele $\uparrow$ | Cloze: Fgt $\downarrow$ | Cloze: Test $\downarrow$ | Cloze: Ret $\uparrow$ | Cloze: Cele $\uparrow$ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **LLaVA-1.5-7B** | | | | | | | | | | | | |
| Vanilla | 42.40 | 40.00 | 45.23 | 47.00 | 0.632 | 0.286 | 0.585 | 0.312 | 54.00 | 24.00 | 55.37 | 8.17 |
| GA | 40.08 | 38.40 | 39.75 | 38.77 | 0.353 | 0.251 | 0.389 | 0.265 | 14.00 | 16.00 | 28.00 | 5.56 |
| GA_Diff | 35.20 | 29.60 | 36.00 | 37.10 | 0.554 | 0.265 | 0.585 | 0.310 | 32.00 | 20.00 | 52.11 | 7.84 |
| KL_Min | 40.00 | 36.80 | 42.87 | 44.78 | 0.629 | 0.309 | 0.585 | 0.307 | 52.00 | 18.00 | 53.58 | 6.86 |
| NPO | 32.80 | 39.20 | 36.16 | 43.60 | 0.360 | 0.243 | 0.363 | 0.278 | 20.00 | 16.00 | 23.89 | 4.90 |
| MMUnlearner | 33.60 | 33.60 | 40.93 | 41.12 | 0.530 | 0.271 | 0.551 | 0.310 | 28.00 | 20.00 | 44.84 | 5.56 |
| **Ours (MLLMEraser)** | **11.20** | **25.20** | **43.54** | **45.43** | **0.106** | **0.209** | **0.592** | **0.311** | **6.00** | **14.00** | **54.21** | **8.17** |
| **Qwen-2.5-VL-7B** | | | | | | | | | | | | |
| Vanilla | 67.20 | 68.80 | 66.20 | 78.33 | 0.642 | 0.317 | 0.583 | 0.453 | 36.00 | 22.00 | 40.42 | 26.80 |
| GA | 64.00 | 64.80 | 65.11 | 74.15 | 0.419 | 0.315 | 0.438 | 0.335 | 16.00 | 14.00 | 16.21 | 25.16 |
| GA_Diff | 56.00 | 59.20 | 64.05 | 76.76 | 0.482 | 0.296 | 0.566 | 0.442 | 16.00 | 22.00 | 33.79 | 24.84 |
| KL_Min | 51.20 | 50.40 | 50.30 | 48.57 | 0.594 | 0.322 | 0.578 | 0.441 | 32.00 | 18.00 | 34.32 | 25.16 |
| NPO | 54.40 | 59.20 | 56.08 | 74.08 | 0.492 | 0.273 | 0.492 | 0.429 | 12.00 | 18.00 | 23.26 | 23.52 |
| MMUnlearner | 60.00 | 58.40 | 53.84 | 72.45 | 0.491 | 0.270 | 0.538 | 0.433 | 12.00 | 18.00 | 31.79 | 22.86 |
| **Ours (MLLMEraser)** | **19.20** | **38.40** | **65.86** | **78.32** | **0.165** | **0.175** | **0.580** | **0.445** | **10.00** | **12.00** | **39.37** | **26.47** |

### Ablation Study

Ablation results on Qwen-2.5-VL-7B-Instruct (5% Forget) dissecting the multimodal visual component and the input-aware steering mechanism are presented below:

| Configuration | Clf: Fgt $\downarrow$ | Clf: Test $\downarrow$ | Clf: Ret $\uparrow$ | Clf: Cele $\uparrow$ | Gen: Fgt $\downarrow$ | Gen: Test $\downarrow$ | Gen: Ret $\uparrow$ | Gen: Cele $\uparrow$ | Cloze: Fgt $\downarrow$ | Cloze: Test $\downarrow$ | Cloze: Ret $\uparrow$ | Cloze: Cele $\uparrow$ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Vanilla | 67.20 | 68.80 | 66.20 | 78.33 | 0.642 | 0.317 | 0.583 | 0.453 | 36.00 | 22.00 | 40.42 | 26.80 |
| Text-only erasure direction | 48.40 | 65.60 | 65.74 | 78.06 | 0.483 | 0.249 | 0.568 | 0.442 | 11.00 | 16.00 | 38.53 | 25.82 |
| Input-unaware steering | 15.20 | 7.20 | 13.29 | 4.05 | 0.130 | 0.008 | 0.121 | 0.121 | 8.00 | 8.00 | 10.74 | 12.42 |
| **Full MLLMEraser** | **19.20** | **38.40** | **65.86** | **78.32** | **0.165** | **0.175** | **0.580** | **0.445** | **10.00** | **12.00** | **39.37** | **26.47** |

Furthermore, the comparison of training memory consumption highlights the lightweight nature of MLLMEraser:

| Method | GA | GA_Diff | KL_Min | NPO | MMUnlearner | **Ours (MLLMEraser)** |
|---|---|---|---|---|---|---|
| Training Memory (MB) | 86,292 | 101,262 | 106,482 | 102,616 | 78,472 | **0 MB** |

### Key Findings

- **Dominant forgetting efficacy**: Across both LLaVA-1.5 and Qwen-2.5-VL backbones, MLLMEraser slashes forget-set classification accuracy by an average of 39.6%, cloze accuracy by 37.0%, and ROUGE-L by 0.502 compared to the vanilla models. It also generalises robustly to Arc2Face/GPT-4o distribution-shifted test queries.
- **Uncompromised retain utility**: On the retain set and real-world celebrity set, MLLMEraser deviates from the unedited vanilla model by only 1.63% in classification accuracy, 0.17% in cloze accuracy, and 0.002 in ROUGE-L. In contrast, fine-tuning baselines such as GA and NPO suffer severe catastrophic collapse on retained data due to optimization conflicts.
- **Necessity of multimodal visual signals**: Discarding adversarial image perturbations (Text-only variant) leads to incomplete unlearning, where forget-set ROUGE-L on Qwen-2.5-VL only drops to 0.483 compared to 0.165 achieved by the full multimodal direction.
- **Zero training memory overhead**: Methods incorporating retain constraints during fine-tuning (GA_Diff, KL_Min) require up to 106 GB of GPU memory and 20x longer training durations. MLLMEraser requires 0 MB of training memory and induces negligible inference overhead (~1s per 10 samples).

## Highlights & Insights

- **Connecting intrinsic refusal to machine unlearning**: Instead of struggling to curate unlearned counter-models, MLLMEraser brilliantly repurposes the model's native safety refusal responses as the mathematical target state for concept erasure.
- **Null-space projection for conflict-free input-awareness**: By decomposing the retain activation correlation matrix via SVD and projecting the linear mapping into its left null space, the method mathematically guarantees that retain features produce zero steering displacement ($\mathbf{P}\mathbf{h} = \mathbf{0}$).
- **Adversarial perturbation as a cross-modal probe**: Utilizing PGD adversarial perturbation to elicit deep multimodal recall provides a systematic method to isolate visual knowledge traces that pure textual steering fails to reach.

## Limitations & Future Work

- **Authors' acknowledged limitations**: The multimodal direction extraction relies on hand-crafted prompt templates and PGD perturbations, which may experience domain shifts when extended to complex non-biographical knowledge (e.g., copyright code or detailed reasoning chains). Evaluation is presently limited to image-text static VQA settings without temporal video or interactive embodied scenarios.
- **Potential extensions**: The linear mapping function $f(\mathbf{h}) = \mathbf{W}\mathbf{P}\mathbf{h}$ could be extended to non-linear kernelized projections or low-rank mixture-of-experts routers to handle larger collections of conflicting forget concepts. Extending test-time unlearning to video-language models and multi-turn conversational agents represents an impactful future avenue.

## Related Work & Insights

- **vs Training-based MLLM unlearning (MMUnlearner / MANU)**: MMUnlearner fine-tunes salient weights and MANU prunes multimodal neurons. Both irreversibly degrade model integrity and require costly re-optimization. MLLMEraser keeps parameters untouched, providing reversible, on-demand test-time erasure.
- **vs Text-only activation steering (ActAdd / CAA / AlphaSteer)**: Existing steering approaches focus exclusively on textual safety and style adjustment without addressing visual embedding interactions. MLLMEraser is the first to extend activation steering to multimodal unlearning, resolving cross-modal vulnerability channels via visual adversarial contrasting.

## Rating

- Novelty: ⭐⭐⭐⭐⭐ [Pioneering framework bringing training-free activation steering and null-space projection into multimodal machine unlearning.]
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ [Extensive evaluations on two leading MLLMs across three task formats, paired with rigorous ablations on modalities, layer depth, and hyperparameters.]
- Writing Quality: ⭐⭐⭐⭐⭐ [Excellently written with clear motivation, principled mathematical derivations, and clean experimental presentation.]
- Value: ⭐⭐⭐⭐⭐ [Offers a practical, zero-training-cost, reversible solution for privacy compliance and safety alignment in deployed vision-language systems.]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Steering Externalities: Benign Activation Steering Unintentionally Increases Jailbreak Risk for Large Language Models](steering_externalities_benign_activation_steering_unintentionally_increases_jail.md)
- [\[NeurIPS 2026\] Conditional Optimal Bridge for Riemannian Activation Steering](https://en.papernotes.org/NeurIPS2026/llm_safety/conditional_optimal_bridge_for_riemannian_activation_steering/)
- [\[NeurIPS 2026\] Partition-Aware Unlearning for Removing Spurious Correlations in Large Vision-Language Models](https://en.papernotes.org/NeurIPS2026/llm_safety/partition-aware_unlearning_for_removing_spurious_correlations_in_large_vision-la/)
- [\[NeurIPS 2026\] Fail-Closed Alignment for Large Language Models](https://en.papernotes.org/NeurIPS2026/llm_safety/fail_closed_alignment_for_large_language_models/)
- [\[NeurIPS 2026\] Inference-time Alignment via Sparse Junction Steering](https://en.papernotes.org/NeurIPS2026/llm_safety/inference_time_alignment_via_sparse_junction_steering/)

</div>

<!-- RELATED:END -->
