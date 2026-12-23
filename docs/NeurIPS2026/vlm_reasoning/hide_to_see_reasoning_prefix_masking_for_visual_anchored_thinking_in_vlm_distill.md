---
title: >-
  [Paper Note] Hide to See: Reasoning-Prefix Masking for Visual-Anchored Thinking in VLM Distillation
description: >-
  [NeurIPS 2026][LLM Reasoning][VLM Distillation] Masking-KD addresses visual forgetting in long think-answer VLM distillation by selectively masking salient reasoning prefixes, forcing students to leverage visual evidence for an average gain of up to +9.08% on reasoning benchmarks.
tags:
  - NeurIPS 2026
  - LLM Reasoning
  - VLM Distillation
  - Visual-Anchored Thinking
  - Prefix Masking
date: 2026-10-30
content_hash: 1c98363b849cfcd6
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/vlm_reasoning/hide_to_see_reasoning_prefix_masking_for_visual_anchored_thinking_in_vlm_distill/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/vlm_reasoning/hide_to_see_reasoning_prefix_masking_for_visual_anchored_thinking_in_vlm_distill/) for clean math rendering, diagrams, and cross-venue search.

# Hide to See: Reasoning-Prefix Masking for Visual-Anchored Thinking in VLM Distillation

**Conference**: NeurIPS 2026  
**arXiv**: [2605.11651](https://arxiv.org/abs/2605.11651)  
**Code**: [https://seonghoon-yu.github.io/Masking-KD-Page](https://seonghoon-yu.github.io/Masking-KD-Page)  
**Area**: VLM Reasoning  
**Keywords**: VLM Knowledge Distillation, Visual-Anchored Thinking, Reasoning-Prefix Masking, Visual Forgetting, Self-Paced Distillation Scheduling  
**Web**: [https://en.papernotes.org/NeurIPS2026/vlm_reasoning/hide_to_see_reasoning_prefix_masking_for_visual_anchored_thinking_in_vlm_distill/](https://en.papernotes.org/NeurIPS2026/vlm_reasoning/hide_to_see_reasoning_prefix_masking_for_visual_anchored_thinking_in_vlm_distill/)  

## TL;DR
Addressing the visual forgetting issue where compact VLMs over-rely on accumulated textual prefixes during long think-answer distillation, Masking-KD selectively masks salient reasoning prefixes and adaptively schedules the masking budget, forcing the student to exploit visual evidence and establishing new state-of-the-art multimodal reasoning across 2B, 4B, and 8B scales.

## Background & Motivation
Recent think-answer vision-language models (VLMs) and reasoning models, such as Qwen3-VL-Thinking and DeepSeek-R1, have demonstrated remarkable breakthroughs across mathematical, scientific, and complex logical reasoning benchmarks by explicitly generating long, step-by-step intermediate thinking traces prior to delivering final answers. However, deploying these massive models in compute- and latency-constrained settings, such as on-device and mobile applications, remains heavily hindered by their immense parameter scales and decoding costs. Transferring these deliberative multimodal thinking capabilities into compact student models through knowledge distillation (KD) has consequently become an essential research frontier.

Nonetheless, conventional VLM distillation techniques fail significantly when applied to long think-answer trajectories. Standard distillation methods typically focus on minimizing intermediate feature discrepancies—such as aligning visual attention maps, vision token correlation matrices, or projector representations—under the assumption that teaching the student to mimic the teacher's internal visual patterns is sufficient. In long reasoning trajectories, however, the accumulated textual reasoning context rapidly grows into a self-sufficient, highly informative knowledge reservoir. Empirical attention profiling reveals that student models disproportionately attend to a tiny subset of salient textual prefix tokens at each decoding step, causing visual attention to plunge drastically as generation proceeds. This shortcut learning mechanism induces severe "visual forgetting": the student effectively learns to predict subsequent tokens by exploiting linguistic cues alone, progressively detaching its thinking process from the underlying visual input.

This observation exposes a critical tension: if easily accessible, highly attended textual prefixes act as shortcuts that disincentivize visual engagement, can we deliberately deny access to these textual shortcuts to force the model back to the visual input? **The core idea is to introduce a "Hide to See" mechanism (Masking-KD) during distillation, selectively masking the student's salient reasoning prefixes while adaptively scheduling the masking budget according to token-wise distillation difficulty, thereby compelling the student to exploit visual evidence as an indispensable compensatory source of information.**

## Method

### Overall Architecture
Masking-KD distills the predictive distribution of a teacher model $\theta_t$ into a compact student model $\theta_s$ using reverse Kullback-Leibler (KL) divergence over target thinking traces. Unlike conventional auto-regressive language modeling where both teacher and student operate under a standard lower-triangular causal attention mask, Masking-KD equips the student with a specialized "salient reasoning-prefix mask" $\tilde{\mathbf{M}}$, while leaving the teacher's causal mask $\mathbf{M}$ intact.

The overall training pipeline per step comprises two coordinated phases: first, an auxiliary student forward pass is executed under the vanilla causal mask using shared weights to extract two diagnostic signals—the response-to-response attention map $\mathbf{A}^{\text{resp}}$ and the token-wise reverse KL divergence vector $\mathbf{r}$. Second, these signals determine which prefix tokens to suppress (salient prefix selection) and how aggressively to suppress them (budget scheduling). Finally, the dynamically constructed mask $\tilde{\mathbf{M}}$ governs the student's main distillation forward pass, guiding gradient updates via reverse KL alignment against the unmasked teacher distribution.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Multimodal Inputs<br/>Image xv + Question xq + Trace y"] --> B["Auxiliary Student Forward<br/>Weight-shared forward pass under standard causal mask"]
    B --> C["Token-wise Salient Prefix Masking<br/>Identify top-ρ high-attention reasoning cues"]
    B --> D["Self-Paced Budget Scheduling<br/>Modulate masking ratio ρn via reverse KL difficulty"]
    C & D --> E["Salient Reasoning-Prefix Mask M~<br/>Augment causal mask with targeted prefix suppression"]
    E --> F["Main Distillation Objective<br/>Reverse KL divergence against unmasked teacher"]
    F --> G["Visual-Anchored Reasoning<br/>Compensate for masked text via visual features"]
```

### Key Designs

**1. Token-wise Salient Reasoning-Prefix Masking: Suppressing Dominant Textual Shortcuts**
Uniform or random token dropouts fail in structured multi-step reasoning because they do not reflect the dynamic, non-uniform attention patterns inherent to auto-regressive decoding. Profiling reveals that at any decoding step $n$, only a sparse subset of prefix tokens within $\{y_1, \dots, y_{n-1}\}$ heavily influences the prediction of $y_n$, and this salient set shifts dynamically across steps. To systematically block these dominant textual shortcuts, Masking-KD identifies salient prefixes using a greedy nucleus-style Top-$\rho$ selection rule. From the auxiliary forward pass, the attention maps across all $H$ transformer layers are averaged and restricted to the response token positions, yielding $\mathbf{A}^{\text{resp}} \in \mathbb{R}^{N \times N}$. For each token $y_n$, prefix attention weights are normalized across all $n-1$ preceding positions:
$$\bar{\mathbf{A}}^{\text{resp}}_{n,j} = \frac{\mathbf{A}^{\text{resp}}_{n,j}}{\sum_{k=1}^{n-1}\mathbf{A}^{\text{resp}}_{n,k}}$$
Sorting prefixes in descending order of attention mass, the top-ranked tokens are collected until their cumulative sum reaches the dynamic threshold $\rho_n$, forming the salient set $\mathcal{S}_n$. The salient mask $\tilde{\mathbf{M}}$ then suppresses attention to both future tokens and tokens in $\mathcal{S}_n$:
$$\tilde{\mathbf{M}}_{n,j} = \begin{cases} -\infty, & \text{if } j > n \text{ (causal masking)} \\ -\infty, & \text{if } j \in \mathcal{S}_n \text{ (salient prefix masking)} \\ 0, & \text{otherwise} \end{cases}$$
Crucially, the immediate preceding token $y_{n-1}$ is strictly excluded from masking. This ensures that essential local syntax and phonetic transitions are preserved, preventing gradient explosion and maintaining training stability.

**2. Self-Paced Masking Budget Scheduling: Difficulty-Aware Dynamic Regulation**
As reasoning traces unfold, later tokens often become trivial to predict given sufficient context, yielding near-zero distillation loss and weak learning signals. Conversely, critical reasoning transitions represent high-entropy inflection points. Imposing a rigid, uniform masking threshold across all tokens would overwhelm hard tokens while leaving easy tokens insufficiently challenged. To resolve this, Masking-KD introduces a self-paced scheduling mechanism using token-wise reverse KL divergence $r_n$ as an intrinsic difficulty metric. To stabilize optimization and compress extreme variations, $r_n$ is transformed via negative log scaling and zero-centered by its sequence mean:
$$\tilde{r}_n = -\log(r_n + \epsilon), \quad \mu_{\tilde{r}} = \frac{1}{N}\sum_{i=1}^N \tilde{r}_i$$
A sigmoid mapping then scales the threshold within predetermined operational bounds $[\rho_{\min}, \rho_{\max}]$:
$$\rho_n = \rho_{\min} + (\rho_{\max} - \rho_{\min}) \cdot \sigma(\tilde{r}_n - \mu_{\tilde{r}})$$
Under this formulation, easily imitated tokens with low divergence receive higher thresholds ($\rho_n \to \rho_{\max}$), intensely hiding textual context to stimulate visual exploration, whereas inherently difficult tokens retain larger prefix access ($\rho_n \to \rho_{\min}$) to prevent divergence and collapse.

**3. Weight-Shared Auxiliary Forwarding and Self-Distillation Support**
To avoid memory duplication and multi-model synchronization overhead, the auxiliary extraction forward pass shares exact weights with the actively distilled student. Furthermore, the architecture naturally supports self-distillation without requiring an external superior teacher. In the self-distillation configuration, the student model generates its own target distribution under the unmasked causal mask, applies a stop-gradient operator, and optimizes its masked branch against this frozen target:
$$\mathcal{L}_{\text{Self-Distill}} = \frac{1}{N}\sum_{n=1}^N \sum_{y \in \mathcal{V}} p_s(y \mid \mathbf{x}_v, \mathbf{x}_q, \mathbf{y}_{<n}, \tilde{\mathbf{M}}) \log \frac{p_s(y \mid \mathbf{x}_v, \mathbf{x}_q, \mathbf{y}_{<n}, \tilde{\mathbf{M}})}{\text{StopGrad}\big(p_s(y \mid \mathbf{x}_v, \mathbf{x}_q, \mathbf{y}_{<n}, \mathbf{M})\big)}$$
This enables autonomous self-correction and visual attention rejuvenation without requiring costly teacher annotations or external APIs.

### Loss & Training
The overall model is trained by minimizing the vocabulary-level reverse KL divergence scaled by distillation temperature $\tau$:
$$\mathcal{L}_{\text{Distill}} = \frac{1}{N}\sum_{n=1}^N \sum_{y \in \mathcal{V}} p_s(y \mid \mathbf{x}_v, \mathbf{x}_q, \mathbf{y}_{<n}, \tilde{\mathbf{M}}) \log \frac{p_s(y \mid \mathbf{x}_v, \mathbf{x}_q, \mathbf{y}_{<n}, \tilde{\mathbf{M}})}{p_t(y \mid \mathbf{x}_v, \mathbf{x}_q, \mathbf{y}_{<n}, \mathbf{M})}$$
Training runs for 2 epochs on NVIDIA A100 GPUs with a batch size of 1, gradient accumulation over 512 steps, and a learning rate of $1 \times 10^{-6}$. Hyperparameters are set to $\tau = 2$, $\rho_{\min} = 0.3$, and $\rho_{\max} = 0.5$. Training trajectories are curated from ViRL39K using teacher greedy decoding (up to 4096 tokens), retaining exclusively verified correct responses.

## Key Experimental Results

### Main Results
Performance was evaluated using greedy decoding Pass@1 (up to 4096 tokens) across 7 benchmarks spanning geometric reasoning (Geometry-3K), visual math (MathVista, We-Math, MMK12, MathVerse), visual logic (LogicVista), and multidisciplinary reasoning (MMMU-Pro):

| Model / Method | Geo3k | MathVista | We-Math | MMK12 | MathVerse | LogicVista | MMMU-Pro | Avg. |
|----------------|-------|-----------|---------|-------|-----------|------------|----------|------|
| **~8B Scale** | | | | | | | | |
| Qwen3-VL-8B-Thinking (Teacher) | 54.58 | 65.20 | 66.15 | 42.55 | 63.81 | 43.40 | 39.83 | 53.65 |
| Ovis2-8B | 42.43 | 68.20 | 64.66 | 48.15 | 61.19 | 43.62 | 16.18 | 49.20 |
| InternVL3.5-8B | 44.59 | 68.50 | 56.61 | 44.95 | 53.26 | 37.81 | 38.50 | 49.17 |
| **Masking-KD-8B (Self-Distill)** | **58.24** | **67.10** | **71.72** | **49.95** | **67.84** | **48.10** | **43.47** | **58.06** |
| **~4B Scale** | | | | | | | | |
| Qwen3-VL-4B-Thinking (Base Student)| 43.93 | 62.60 | 49.37 | 31.55 | 49.86 | 39.37 | 32.08 | 44.11 |
| Naïve Response KD (8B $\to$ 4B) | 47.42 | 62.80 | 60.00 | 37.85 | 56.97 | 42.95 | 34.22 | 48.89 |
| LLaVA-KD (ICCV 2025) | 49.75 | 63.80 | 62.59 | 39.45 | 59.27 | 43.40 | 34.28 | 50.36 |
| CompoDistill (ICLR 2026) | 50.92 | 63.40 | 64.54 | 39.30 | 60.18 | 45.19 | 35.49 | 51.29 |
| Align-TI (2026) | 50.58 | 62.80 | 62.75 | 39.15 | 58.30 | 42.95 | 35.38 | 50.27 |
| **Masking-KD-4B (8B $\to$ 4B)** | **52.58** | **66.50** | **71.03** | **51.00** | **62.66** | **52.35** | **40.52** | **56.66** |
| **~2B Scale** | | | | | | | | |
| Qwen3-VL-2B-Thinking (Base Student)| 26.29 | 43.10 | 25.17 | 13.00 | 28.21 | 18.57 | 14.51 | 24.12 |
| Naïve Response KD (8B $\to$ 2B) | 35.94 | 54.50 | 51.38 | 26.10 | 48.67 | 28.64 | 22.60 | 38.26 |
| CompoDistill (8B $\to$ 2B) | 38.94 | 57.50 | 57.07 | 28.30 | 49.50 | 34.80 | 24.51 | 41.52 |
| **Masking-KD-2B (8B $\to$ 2B)** | **40.93** | **59.20** | **63.79** | **37.20** | **57.89** | **41.61** | **30.75** | **47.34** |

### Ablation Study
Ablations on individual components were systematically conducted on the 8B teacher $\to$ 2B student configuration:

| Configuration / Variant | Geo3k | MathVista | We-Math | MMK12 | MathVerse | LogicVista | MMMU-Pro | Avg. | Note |
|-------------------------|-------|-----------|---------|-------|-----------|------------|----------|------|------|
| Naïve Response Distillation | 35.94 | 54.50 | 51.38 | 26.10 | 48.67 | 28.64 | 22.60 | 38.26 | Standard causal distillation |
| + Token-wise Salient Mask (Fixed $\rho$)| 40.03 | 57.50 | 62.46 | 35.70 | 57.75 | 38.70 | 29.23 | 45.91 | Large jump of +7.65 points |
| + Self-Paced Budget (Full Masking-KD)| **40.93** | **59.20** | **63.79** | **37.20** | **57.89** | **41.61** | **30.75** | **47.34** | Further +1.43 point gain |
| Masked Region: Visual Tokens | 31.80 | 53.20 | 49.10 | 24.50 | 47.10 | 28.00 | 21.05 | 37.39 | Degrades below baseline |
| Masked Region: Question Tokens | 25.10 | 45.80 | 41.50 | 18.20 | 39.50 | 26.40 | 18.80 | 31.31 | Severe query context damage |
| Selection: Random Prefixes | 38.20 | 55.40 | 56.10 | 30.20 | 52.40 | 34.10 | 26.80 | 42.71 | Ineffective shortcut cutting |
| Selection: Low-Attention Prefixes | 35.10 | 53.60 | 50.20 | 25.30 | 47.80 | 27.50 | 22.10 | 37.29 | Reinforces reliance on shortcuts |
| Masking Immediate Previous Token | 41.43 | 57.70 | 54.89 | 26.35 | 51.06 | 30.43 | 24.51 | 40.91 | Severe local syntax disruption |

### Key Findings
- **Surpassing Undistilled Models of Larger Scale**: The distilled Masking-KD-4B model scores 56.66% on average, clearly outperforming the undistilled 8B teacher baseline (53.65%). Similarly, the distilled Masking-KD-2B model achieves 47.34%, substantially exceeding the undistilled 4B base model (44.11%).
- **Reversal of Visual Attention Decay**: Attention tracking shows that during 1000+ token generations, baseline models experience a steep visual attention drop from ~15% down to under 2%. Direct attention matching (e.g., CompoDistill) only sustains ~4%, whereas Masking-KD maintains a dense 8%–10% visual attention allocation throughout the trace.
- **Superiority in Self-Distillation**: When self-distilling without an external teacher, Masking-KD improves 8B, 4B, and 2B models by +4.41%, +11.90%, and +8.83% respectively, consistently outperforming the self-distillation benchmark OPSD.

## Highlights & Insights
- **Counter-Intuitive "Hide to See" Insight**: Rather than aggressively forcing teacher attention maps onto the student, Masking-KD demonstrates that students naturally pivot to visual evidence when high-influence textual shortcuts are withheld.
- **Difficulty-Calibrated Dynamic Scheduling**: Repurposing reverse KL divergence as a difficulty gauge dynamically optimizes distillation signals, heavily masking easily imitated tokens while safeguarding challenging reasoning steps.
- **Broad Transferability**: The principle of masking salient linguistic prefixes to prevent multimodal shortcuts provides a versatile blueprint for embodied trajectory planning, document grounding, and long-context multimodal agent distillation.

## Limitations & Future Work
- **Training Computational Overhead**: Extracting and maintaining full response-to-response attention maps introduces roughly $2\times$ per-step wall-clock latency compared to naïve distillation (157.9s vs. 75.8s per 512 samples on two A100s).
- **Extension to Multi-Turn and Tool-Use Scenarios**: The current framework is evaluated on single-turn reasoning traces; determining how to treat external environment feedback or tool-execution logs under prefix masking remains an open question.
- **Future Optimizations**: Investigating lightweight attention approximations (e.g., head pruning or top-$k$ layer sampling) and exploring prefix masking in online reinforcement learning (such as GRPO) offer promising next steps.

## Related Work & Insights
- **vs CompoDistill / LLaVA-KD**: Existing methods focus on explicit visual feature mimicry (matching attention maps or vision projectors), yet students still fall back on textual shortcuts during long generation; Masking-KD acts inductively by removing shortcuts, outperforming prior KD methods without needing intermediate visual loss objectives.
- **vs OPSD / SDRT (Self-Distillation)**: Existing self-distillation methods require complex prompt engineering or sampling multiple diverse trajectories; Masking-KD achieves stronger self-distillation gains purely through attention mask alteration in a single forward pass.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Formulates an insightful shortcut-elimination framework specifically targeted at the long-trace visual forgetting pathology.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorous validation across 7 multimodal benchmarks, three model scales (8B/4B/2B), self-distillation settings, and four-seed variance verification.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp problem framing, elegant mathematical formulation, and convincing ablation evidence.
- Value: ⭐⭐⭐⭐⭐ Provides a foundational, highly effective methodology for building lightweight yet deeply grounded multimodal reasoning models.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Does Seeing More Mean Knowing More? Mono-Anchored Advantage Normalization for Multi-Source Visual Reasoning](https://en.papernotes.org/NeurIPS2026/vlm_reasoning/does_seeing_more_mean_knowing_more_mono_anchored_advantage_normalization_for_mul/)
- [\[CVPR 2026\] See Further, Think Deeper: Advancing VLM's Reasoning Ability with Low-level Visual Cues and Reflection](../../CVPR2026/vlm_reasoning/see_further_think_deeper_advancing_vlms_reasoning_ability_with_low-level_visual_.md)
- [\[NeurIPS 2026\] On the Faithfulness of Visual Thinking: Measurement and Enhancement](on_the_faithfulness_of_visual_thinking_measurement_and_enhancement.md)
- [\[NeurIPS 2026\] UniVR: Thinking in Visual Space for Unified Visual Reasoning](https://en.papernotes.org/NeurIPS2026/vlm_reasoning/univr_thinking_in_visual_space_for_unified_visual_reaso/)
- [\[NeurIPS 2026\] VISD: Enhancing Video Reasoning via Structured Self-Distillation](visd_enhancing_video_reasoning_via_structured_self-distillation.md)

</div>

<!-- RELATED:END -->
