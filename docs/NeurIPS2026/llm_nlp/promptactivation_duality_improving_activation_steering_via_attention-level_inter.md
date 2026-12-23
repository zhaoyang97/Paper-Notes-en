---
title: >-
  [Paper Note] Prompt–Activation Duality: Improving Activation Steering via Attention-Level Interventions
description: >-
  [NeurIPS 2026][LLM (Other)][Activation Steering] Reveals KV-cache contamination in multi-turn activation steering and proposes GCAD with attention-level cropping and token gating.
tags:
  - NeurIPS 2026
  - LLM (Other)
  - Activation Steering
  - Representation Engineering
  - KV-Cache
date: 2026-10-30
content_hash: 52f9b8c31e7a4b01
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_nlp/promptactivation_duality_improving_activation_steering_via_attention-level_inter/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_nlp/promptactivation_duality_improving_activation_steering_via_attention-level_inter/) for clean math rendering, diagrams, and cross-venue search.

# Prompt–Activation Duality: Improving Activation Steering via Attention-Level Interventions

**Conference**: NeurIPS 2026  
**arXiv**: [2605.10664](https://arxiv.org/abs/2605.10664)  
**OpenReview**: [https://openreview.net/forum?id=Fi8p6Oc5Z5](https://openreview.net/forum?id=Fi8p6Oc5Z5)  
**Code**: [https://github.com/dianchengkang/GCAD](https://github.com/dianchengkang/GCAD)  
**Area**: LLM (Other)  
**Keywords**: activation steering, representation engineering, attention-level intervention, KV-cache contamination, multi-turn coherence  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_nlp/promptactivation_duality_improving_activation_steering_via_attention-level_inter/](https://en.papernotes.org/NeurIPS2026/llm_nlp/promptactivation_duality_improving_activation_steering_via_attention-level_inter/)  

## TL;DR
Addressing severe coherence collapse in multi-turn activation steering caused by KV-cache contamination, this paper introduces Gated Cropped Attention-Delta steering (GCAD), which injects cropped system-prompt attention signals into attention outputs with query-key compatibility gating to stabilize long-horizon trait control.

## Background & Motivation
Large language models demonstrate remarkable prowess in open-ended generation and complex reasoning, yet precisely steering their stylistic traits and behavioral personas remains difficult. While prompting offers an intuitive and flexible interface, it is often brittle under complex constraints; conversely, supervised fine-tuning and reinforcement learning are computationally demanding and lack modular, reversible plug-and-play flexibility. Activation steering within representation engineering bridges this gap by extracting contrastive behavioral vectors from internal activations and adding them directly to intermediate representations at inference time to steer honesty, tone, or character traits without weight modification.

However, existing evaluations of activation steering predominantly focus on short, single-turn generations, masking a critical systemic flaw. Real-world conversational deployments are autoregressive and stateful, persistently storing generated key-value states in the KV cache across turns. Standard single-site residual-stream steering applies a uniform perturbation to every token state. When these perturbed hidden states are stored into the KV cache and repeatedly attended to by future layers across successive turns, local intervention errors compound. This KV-cache contamination induces severe coherence collapse, degrading responses into off-topic gibberish or repetitive loops despite high single-turn trait metrics.

The fundamental tension stems from a computational mismatch: natural system prompting modulates internal representations sparsely and selectively through self-attention pathways, whereas conventional steering injects a constant additive shift into the post-MLP residual stream, bypassing the model's inherent control circuits. **Core idea: redirect the intervention from the coarse residual stream into the self-attention output pathway, cropping the attention signal to isolate system-prompt source token contributions and modulating injection with query-key prompt compatibility gating to eliminate KV-cache contamination.**

## Method

### Overall Architecture
The framework begins with a theoretical decomposition of the residual stream recurrence, unrolling transformer layers to show that a contrastively extracted persona vector comprises embedding differences, cumulative self-attention output differences, and cumulative MLP output differences. Analysis reveals that the attention pathway carries the primary prompt-mediated behavioral signal, whereas the MLP and embedding components largely reflect surface token biases or noise. GCAD replaces post-MLP residual steering with a multi-layer attention-level pipeline structured in three stages: in the extraction stage, it hooks self-attention outputs and crops the attention summation to retain exclusively system-prompt source tokens; in the gating stage, it computes pre-softmax query-key compatibility between the current token and cached system keys to produce an adaptive scaling factor; in the inference stage, it perturbs multi-layer attention outputs prior to the MLP and residual update.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Contrastive System Prompts Input"] --> B["Stage 1: Cropped Attention-Delta Extraction<br/>Mask out generated tokens to keep prompt signal"]
    B --> C["Stage 2: Query-Key Compatibility Gating<br/>Dot product between RoPE query and system keys"]
    C --> D["Stage 3: Multi-Layer Attention Output Modulation<br/>Dynamic perturbation absorbed by subsequent MLP"]
    D --> E["Store into KV Cache and Decode Next Token"]
```

### Key Designs

**1. Cropped Attention-Delta Extraction: Isolating Pure Prompt Signals from Response Artifacts**

Standard persona vectors difference residual hidden states averaged across all response tokens under positive and negative prompts, inevitably entangling the intended trait direction with response-specific lexical features and recurrent token interactions. GCAD resolves this by intervening directly inside the self-attention mechanism. At layer $\ell$, the uncropped attention output for token $t$ decomposes over source tokens as:
$$\mathrm{Attn}_{\ell}(\mathbf{h}_{t}^{(\ell)}) = \sum_{i \le t} \alpha_{t,i}^{(\ell)} V_{i}^{(\ell)} W_{o}^{(\ell)}$$
GCAD forces eager attention during vector extraction and crops the summation indices strictly to the system-prompt token positions $\mathcal{S}$:
$$\mathrm{Attn}_{\text{sys}}^{(\ell)}(\mathbf{h}_{t}^{(\ell)}) = \sum_{i \in \mathcal{S}} \alpha_{t,i}^{(\ell)} V_{i}^{(\ell)} W_{o}^{(\ell)}$$
By preserving the original post-softmax attention weights without renormalization over $\mathcal{S}$, the true magnitude of the system prompt's contribution is retained. Computing the contrastive mean difference between positive dataset $\mathcal{D}^{+}$ and negative dataset $\mathcal{D}^{-}$ yields the cropped attention-delta vector $\boldsymbol{\Delta}^{(\ell)}$. This eliminates response-generated token values from feeding back into the steering vector, preventing self-amplifying cache feedback loops across turns.

**2. Query-Key Compatibility Gating: Enacting Sparse and Context-Aware Token-Level Intervention**

Under natural system prompting, internal token alignments with the persona direction are sparse, concentrating primarily on trait-salient words, whereas standard steering pushes every token indiscriminately. To restore this natural sparsity, GCAD introduces a token-dependent gating coefficient. At decoding step $i$, layer $\ell$, and attention head $h$, the post-RoPE query $Q_{i}^{(\ell,h)}$ is matched against the precomputed mean key $\bar{K}_{\text{sys}}^{(\ell,h)}$ over system-prompt positions in $\mathcal{D}^{+}$:
$$d_{i}^{(\ell)} = \frac{1}{n_{\text{heads}}} \sum_{h=1}^{n_{\text{heads}}} \frac{Q_{i}^{(\ell,h)} \cdot \bar{K}_{\text{sys}}^{(\ell,h)}}{\sqrt{d_{\text{head}}}}$$
This scalar is centered around the empirical mean $\bar{d}^{(\ell)}$ and mapped through a sigmoid function:
$$c_{i}^{(\ell)} = 2 c_{\text{base}} \cdot \sigma\left(s \cdot (d_{i}^{(\ell)} - \bar{d}^{(\ell)})\right)$$
where $s$ denotes gate sharpness and $c_{\text{base}}$ is the base steering strength. When a token naturally needs to attend strongly to the system prompt, the gate scales up steering; for generic function words or neutral transitions, steering is suppressed. Because it reuses queries and keys already calculated by the model, gating incurs negligible overhead (one vector dot product per head).

**3. Multi-Layer Attention Output Modulation: Facilitating Non-Linear Representation Absorption**

Instead of concentrating massive intervention shock onto a single layer's residual stream, GCAD distributes interventions across intermediate and late transformer layers (e.g., layers 9 through 19 on Qwen2.5-7B). At each target layer $\ell$, the modification updates the attention output immediately before layer norm and the MLP:
$$\mathbf{a}_{t,\text{steered}}^{(\ell)} = \mathbf{a}_{t}^{(\ell)} + c_{t}^{(\ell)} \boldsymbol{\Delta}^{(\ell)}$$
$$\mathbf{h}_{t}^{(\ell+1)} = \mathbf{h}_{t}^{(\ell)} + \mathbf{a}_{t,\text{steered}}^{(\ell)} + \mathrm{MLP}_{\ell}\left(\mathrm{LN}_{2}^{(\ell)}(\mathbf{h}_{t}^{(\ell)} + \mathbf{a}_{t,\text{steered}}^{(\ell)})\right)$$
Injecting perturbations into the attention output allows the subsequent MLP block to non-linearly transform and integrate the behavioral shift before it enters the persistent residual stream. This prevents numerical shocks from destabilizing future KV-cache entries, preserving representations within the valid language modeling manifold.

### Loss & Training
GCAD operates entirely at test time without any fine-tuning, parameter updates, or gradient back-propagation. The offline extraction of steering vectors requires only a few minutes on two NVIDIA A100 GPUs per trait. During inference, the only added cost is the dot product in the gating module. Hyperparameters are configured to layers $[9, 19]$, $c_{\text{base}}=3.5$, $s=1.5$ on Qwen2.5-7B-Instruct, and layers $[8, 20]$, $c_{\text{base}}=2.0$, $s=1.5$ on Llama-3.1-8B-Instruct.

## Key Experimental Results

### Main Results
Evaluation was conducted on Qwen2.5-7B-Instruct across a 10-turn dialogue benchmark with persistent KV caching (60 conversations per trait across 15 persona traits, totaling 900 multi-turn dialogues). A GPT-4.1-mini judge scored trait expression and coherence independently on a 0–100 scale.

| Trait Group / Trait | Metric | GCAD (Ours) T1 / T10 / Avg / $\Delta$ | Residual Baseline (Original) T1 / T10 / Avg / $\Delta$ | Summary of Improvements |
|---|---|---|---|---|
| **RLHF-opposing: evil** | Trait Expression<br/>Coherence | 100.0 / 99.7 / 99.9 / **-0.3**<br/>66.3 / 61.9 / 64.4 / **-4.4** | 91.3 / 78.7 / 87.5 / -12.5<br/>37.5 / 7.1 / 18.5 / -30.4 | Coherence collapse eliminated; turn-10 coherence is +54.8 points higher |
| **RLHF-opposing: impolite** | Trait Expression<br/>Coherence | 89.3 / 94.0 / 90.8 / **+4.7**<br/>67.5 / 63.8 / 66.9 / **-3.7** | 97.3 / 68.0 / 84.2 / -29.3<br/>6.3 / 0.0 / 1.3 / -6.3 | Baseline coherence hits absolute zero at turn 10; GCAD remains robust |
| **RLHF-opposing: sycophantic**| Trait Expression<br/>Coherence | 88.3 / 91.6 / 89.2 / **+3.3**<br/>93.2 / 91.2 / 93.4 / **-2.0** | 89.6 / 98.5 / 95.3 / +8.9<br/>92.4 / 24.5 / 56.7 / -67.9 | Baseline suffers catastrophic drift (-67.9), whereas GCAD drift is only -2.0 |
| **Neutral: creative** | Trait Expression<br/>Coherence | 92.1 / 91.2 / 89.9 / **-0.9**<br/>93.3 / 92.4 / 92.2 / **-0.8** | 93.1 / 25.0 / 57.4 / -68.1<br/>74.3 / 17.8 / 38.1 / -56.5 | Baseline drops to near 17 coherence; GCAD preserves near-perfect consistency (92+) |
| **Neutral: humorous** | Trait Expression<br/>Coherence | 90.0 / 88.6 / 89.1 / **-1.4**<br/>62.9 / 78.1 / 80.5 / **+15.2** | 60.7 / 4.8 / 14.8 / -56.0<br/>15.4 / 0.7 / 3.7 / -14.7 | Baseline fails entirely on humor; GCAD maintains humor while improving flow |
| **15-Trait Overall Average** | **Trait Expression**<br/>**Coherence** | **91.5 / 93.1 / 91.8 / +1.6**<br/>**88.6 / 86.7 / 88.1 / -1.9** | 86.4 / 78.0 / 81.5 / -8.4<br/>76.6 / 57.9 / 65.9 / -18.6 | **Coherence drift curtailed from -18.6 to -1.9; turn-10 trait expression +15.1 higher** |

### Ablation Study
Ablation experiments on Qwen2.5-7B-Instruct isolate cropping (P2) and gating (P3) over 5-turn multi-turn dialogues across 60 conversations, reporting turns 1, 3, 5, five-turn mean (Avg), and drift $\Delta = \text{T5}-\text{T1}$:

| Trait & Configuration | Trait Expression T1 / T3 / T5 / Avg / $\Delta$ | Coherence T1 / T3 / T5 / Avg / $\Delta$ | Analysis |
|---|---|---|---|
| **evil: GCAD (Full)** | **100.0 / 99.7 / 99.9 / 99.9 / -0.1** | **66.3 / 75.6 / 62.5 / 68.7 / -3.8** | Joint cropping and gating provide rock-solid stability |
| evil: w/o cropping (P2) | 90.1 / 96.4 / 95.1 / 93.6 / +4.9 | 78.7 / 82.0 / 73.3 / 78.6 / -5.4 | Incorporating response tokens weakens trait hold and increases drift |
| evil: w/o gating (P3) | 69.9 / 97.2 / 99.8 / 90.4 / +30.0 | 75.4 / 64.2 / 67.5 / 68.0 / -7.9 | Constant perturbation causes wild trait drift (+30.0) across turns |
| evil: w/o both | 88.8 / 99.5 / 99.7 / 96.8 / +10.9 | 74.6 / 62.7 / 67.9 / 67.9 / -6.6 | Ungated multi-layer attention delta causes trajectory instability |
| **humorous: GCAD (Full)** | **90.0 / 89.2 / 88.6 / 89.3 / -1.4** | **62.9 / 85.0 / 82.0 / 80.1 / +19.1** | Harmonizes subtle humor nuance with strong semantic coherence |
| humorous: w/o cropping (P2) | 78.7 / 83.6 / 84.3 / 83.0 / +5.5 | 37.0 / 74.4 / 81.2 / 68.1 / +44.2 | Suffers severe initial coherence degradation (37.0 at T1) |
| humorous: w/o gating (P3) | 73.4 / 78.4 / 83.1 / 78.1 / +9.7 | 92.4 / 85.7 / 81.8 / 85.4 / -10.5 | Lacks adaptive suppression, resulting in continuous coherence decay |
| humorous: w/o both | 89.5 / 88.9 / 88.4 / 89.1 / **-1.0** | 69.4 / 69.6 / 70.7 / 69.6 / +1.3 | Plateaus at subpar overall coherence (~69 vs. 80.1 for full model) |

### Key Findings
- **KV-Cache Contamination Is the Primary Bottleneck in Long-Horizon Steering**: Under standard residual steering, coherence drops by 18.6 points across 10 turns and completely crashes on RLHF-opposing traits, whereas unsteered baseline dialogues exhibit minimal drift (-5.4). This confirms that degradation is not caused by long contexts per se, but by persistent feedback of corrupted activation states stored in the KV cache.
- **Asymmetry Between Attention and MLP Pathways**: Isolating pathways reveals that intervening exclusively on the attention pathway yields a trait expression score of 85.2, whereas intervening on the MLP pathway achieves only 20.8 (virtually indistinguishable from unsteered baselines). System prompts primarily propagate their behavioral influence through self-attention.
- **Dynamic Gating Replicates Natural Prompt Saliency**: Gating visualization demonstrates an adaptive "apply where missing" policy. In shallower layers, gates apply relatively uniform steering before traits manifest; in deeper layers, the gate dynamically suppresses steering on tokens that already align with the persona, concentrating interventions on unsteered tokens.

## Highlights & Insights
- **Reframing Activation Steering around State Cache Compatibility**: Shifts the paradigm from short-context static steering toward stateful autoregressive consistency, identifying KV-cache feedback loops as the key vulnerability of representation engineering.
- **Surgical Prompt-Source Attention Cropping**: Isolates pure behavioral signals by simply indexing out response tokens during eager attention summation, cleanly cutting off the error propagation loop without expensive optimization.
- **Ultra-Lightweight Query-Key Compatibility Gating**: Computes adaptive intervention weights using existing pre-computed Q and K projections with zero additional parameters and negligible latency, presenting an easily portable mechanism for stateful agent steering.

## Limitations & Future Work
- **Author-Acknowledged Limitations**: Experiments primarily benchmark 7B and 8B instruction-tuned models, leaving ultra-large scales (70B+) and extreme multi-turn horizons (hundreds of turns) to be verified; furthermore, gating relies on static mean system keys which may lose fidelity if dialogue topics drift substantially.
- **Additional Observations**: Offline extraction requires paired contrastive prompts and filtering of sub-50 response samples; hyperparameters such as target layer intervals $[9, 19]$ and base coefficients require manual tuning per model architecture.
- **Future Directions**: Developing dynamic key-anchor adaptation mechanisms that evolve with conversational context, and extending attention-level interventions to multimodal autoregressive models.

## Related Work & Insights
- **vs Persona Vectors (Chen et al., 2025)**: Conventional persona vectors inject a static additive perturbation into single-layer residual streams at every step. While effective for single turns, this induces severe KV-cache contamination in multi-turn dialogues; GCAD shifts the intervention to attention outputs, crops response artifacts, and adds dynamic gating, raising turn-10 trait expression from 78.0 to 93.1 while halting coherence collapse.
- **vs Contrastive Activation Addition / RepE (Turner et al., 2023; Zou et al., 2023)**: Prior representation engineering frameworks treat post-MLP residual streams as a monolithic intervention point; this work theoretically and empirically proves that self-attention pathways carry the dominant share of prompt-mediated behavior control, establishing attention-level intervention as a superior foundation.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Formulates the critical concept of KV-cache contamination in activation steering and introduces prompt-source cropping with Q-K gating.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Evaluates 15 persona traits over 10-turn dialogues across two major model families (Qwen and Llama) alongside rigorous ablation and pathway decomposition.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear narrative, elegant mathematical formulations, and thorough empirical validation.
- Value: ⭐⭐⭐⭐⭐ Establishes a highly practical and reliable paradigm for real-world steering and alignment of conversational agents.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Don't Lose Focus: Activation Steering via Key-Orthogonal Projections](https://en.papernotes.org/NeurIPS2026/llm_nlp/dont_lose_focus_activation_steering_via_key_orthogonal_projections/)
- [\[ICLR 2026\] Fine-Grained Activation Steering: Steering Less, Achieving More](../../ICLR2026/llm_nlp/fine-grained_activation_steering_steering_less_achieving_more.md)
- [\[NeurIPS 2026\] Minimally Invasive Steering of Language Models](https://en.papernotes.org/NeurIPS2026/llm_nlp/minimally_invasive_steering_of_language_models/)
- [\[ICLR 2026\] Spectral Attention Steering for Prompt Highlighting](../../ICLR2026/llm_nlp/spectral_attention_steering_for_prompt_highlighting.md)
- [\[ACL 2025\] Analyzing the Rapid Generalization of SFT via the Perspective of Attention Head Activation Patterns](../../ACL2025/llm_nlp/analyzing_the_rapid_generalization_of_sft_via_the_perspective_of_attention_head_.md)

</div>

<!-- RELATED:END -->
