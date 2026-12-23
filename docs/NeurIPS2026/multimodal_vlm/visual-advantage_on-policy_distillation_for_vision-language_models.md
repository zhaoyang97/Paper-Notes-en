---
title: >-
  [Paper Note] Visual-Advantage On-Policy Distillation for Vision-Language Models
description: >-
  [NeurIPS 2026][Multimodal VLM][Vision-Language Models] Addressing the issue where standard on-policy distillation with uniform KL loss dilutes critical visual supervision signals in VLMs, this paper proposes visual advantage counterfactual probing and two-level on-policy distillation (VA-OPD) to reweight trajectories and group tokens, significantly boosting visual reliance and reasoning.
tags:
  - "NeurIPS 2026"
  - "Multimodal VLM"
  - "Vision-Language Models"
  - "On-Policy Distillation"
  - "Visual Advantage"
  - "Multimodal Hallucination"
  - "Fine-Grained Visual Reasoning"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/visual-advantage_on-policy_distillation_for_vision-language_models/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/visual-advantage_on-policy_distillation_for_vision-language_models/) for clean math rendering, diagrams, and cross-venue search.

# Visual-Advantage On-Policy Distillation for Vision-Language Models

**Conference**: NeurIPS 2026  
**arXiv**: [2605.21924](https://arxiv.org/abs/2605.21924)  
**Area**: Multimodal VLM  
**Keywords**: Vision-Language Models, On-Policy Distillation, Visual Advantage, Multimodal Hallucination, Fine-Grained Visual Reasoning  
**Web**: [https://en.papernotes.org/NeurIPS2026/multimodal_vlm/visual-advantage_on-policy_distillation_for_vision-language_models/](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/visual-advantage_on-policy_distillation_for_vision-language_models/)  

## TL;DR
Addressing the issue where standard on-policy distillation with uniform KL loss dilutes critical visual supervision signals in VLMs, this paper proposes visual advantage counterfactual probing and two-level on-policy distillation (VA-OPD) to reweight trajectories and group tokens, significantly boosting visual reliance and reasoning.

## Background & Motivation
On-policy distillation (OPD) has proven remarkably effective for large language model compression and alignment by forcing the student model to match the teacher's output distribution on self-generated rollouts, thereby mitigating exposure bias. However, extending this paradigm to multimodal vision-language models (VLMs) encounters a structural imbalance that text-only distillation never had to confront. In a typical VLM reasoning rollout, the vast majority of tokens serve merely as language scaffolding, connective phrases, or chain-of-thought reasoning templates, while only a small minority of tokens strictly depend on fine-grained visual evidence, such as specific geometric values, subtle diagram markers, or spatial coordinates.

This language-dominated sequence structure introduces a fatal flaw when standard OPD averages the reverse KL divergence uniformly across all sequence positions with an equal $1/T$ scale factor. Under this uniform weighting, the abundant linguistic scaffolding tokens contribute the overwhelming majority of gradient updates, while the sparse yet critical visual supervision signals are severely diluted. Empirical tracking reveals an alarming pattern during standard OPD training: while the student's task accuracy on downstream benchmarks steadily improves, its visual reliance on the image remains essentially flat. The student learns to mimic the teacher's linguistic tone and reasoning templates via strong language priors without genuinely grounding its predictions on fine-grained visual details, precipitating severe visual hallucinations and spurious reasoning shortcuts.

The core challenge is identifying vision-dependent tokens without introducing expensive manual annotations or complex auxiliary reward models, while breaking the gradient dilution caused by uniform averaging. **The core idea is to introduce an annotation-free counterfactual probe called Visual Advantage (VA)—measured by the teacher's log-probability difference on student rollouts with versus without fine-grained visual details—and employ it to construct a two-level distillation framework (VA-OPD) that combines rollout-level reweighting with token-level grouped KL normalization.**

## Method

### Overall Architecture
VA-OPD aims to strengthen genuine visual reliance in VLM student models during on-policy distillation. The end-to-end framework operates across three closely coordinated stages. First, given an image and query prompt, the student model autoregressively samples $K$ candidate rollout trajectories. Second, the teacher model executes forward evaluations over both the intact image and a downsampled image where fine-grained visual details have been destroyed, calculating the non-negative visual advantage (VA) at every token position via log-probability differences. Finally, the reverse KL divergence objective is restructured at two complementary granularities: trajectory-level soft reweighting based on relative visual advantage via softmax, and token-level grouped KL normalization where tokens are split into high- and low-VA sets to prevent linguistic scaffolding from diluting the visual gradient.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input: Image v and Query q"] --> B["Student Rollout Sampling<br/>K Candidate Trajectories"]
    B --> C["Visual Advantage Probe: Teacher Scoring on Intact vs Degraded Images"]
    C --> D["Rollout-Level Reweighting: Softmax Trajectory Weights via Relative VA"]
    D --> E["Token-Level Grouped KL: Decoupled Group Normalization for High/Low VA"]
    E --> F["Student Policy Parameter Update<br/>(Strengthening Fine-Grained Visual Grounding)"]
```

### Key Designs

**1. Visual Advantage Probe: Counterfactual Visual Dependency Quantification Without Annotations**

To quantify token-level visual reliance in student rollouts without requiring dense human ground-truth annotations, the authors introduce a counterfactual probing mechanism. For a student-generated sequence $y = (y_1, \dots, y_T)$, the teacher scores each token under two matched conditions: the original intact image $v$ and a degraded image $\tilde{v}$ stripped of fine-grained details. Here, $\tilde{v}$ is synthesized by bilinearly downsampling the image to 10% of its spatial resolution and subsequently upsampling it back via nearest-neighbor interpolation. This degradation eliminates high-frequency details such as text labels, small symbols, and fine edges while strictly preserving the global layout, color distribution, and visual token count, thereby ensuring token-by-token alignment. The per-token visual advantage $a_t$ is computed via non-negative rectification:

$$a_t = \max\left(\log p_{\mathrm{T}}(y_t \mid v, q, y_{<t}) - \log p_{\mathrm{T}}(y_t \mid \tilde{v}, q, y_{<t}), \; 0\right)$$

A large $a_t$ signifies that the teacher cannot predict the token without access to fine-grained visual details (e.g., precise numerical measurements read off a diagram), whereas $a_t \approx 0$ indicates that the token is linguistic scaffolding or inferable from coarse global context. Empirical analyses confirm that VA follows a heavy-tailed distribution: the top 10% of tokens account for approximately 93% of the total VA mass. Furthermore, masking out these top-VA tokens during distillation collapses downstream accuracy, confirming that this minority subset carries the primary visual supervision signal.

**2. Rollout-Level Reweighting: Prioritizing Visually Grounded Reasoning Paths**

Even under identical $(v, q)$ inputs, sibling rollouts sampled from the student policy exhibit substantial variance in their reliance on visual evidence: some rollouts rely heavily on language priors, while others engage deeply with visual entities and measurements. To direct gradient updates toward visually grounded trajectories, VA-OPD applies relative advantage reweighting across sibling rollouts. The trajectory-averaged visual advantage $\bar{a}^{(k)} = \frac{1}{T^{(k)}} \sum_{t=1}^{T^{(k)}} a_t^{(k)}$ is calculated and normalized via within-group $z$-score transformation:

$$\hat{z}^{(k)} = \frac{\bar{a}^{(k)} - \mu}{\sigma + \epsilon}$$

where $\mu$ and $\sigma$ denote the empirical mean and standard deviation of $\{\bar{a}^{(j)}\}_{j=1}^K$. Rollout-level weights are then assigned via a temperature-scaled softmax ($\tau=1.0$ by default): $w^{(k)} = \frac{\exp(\hat{z}^{(k)}/\tau)}{\sum_{j=1}^K \exp(\hat{z}^{(j)}/\tau)}$. This dynamic reweighting automatically penalizes ungrounded hallucinated rollouts while amplifying trajectories that exhibit active visual engagement.

**3. Token-Level Grouped KL: Decoupled Group Normalization Against Gradient Dilution**

Within an individual rollout, standard uniform reverse KL averaging scales gradients by $1/T$. Consequently, as reasoning sequences lengthen with verbose chain-of-thought templates, the gradient magnitude on critical visual tokens diminishes proportionally. To eliminate this dilution, VA-OPD sorts tokens within each rollout in descending order of $a_t$ and partitions them into a high-VA subset $V^{(k)}$ containing the top-$p_v$ fraction (default $p_v = 0.2$) and a low-VA subset $L^{(k)}$ containing the remainder. KL divergence is then computed separately via independent group-size normalization before being aggregated:

$$\mathcal{L}_{\text{group}}^{(k)} = \lambda \cdot \frac{1}{|V^{(k)}|} \sum_{t \in V^{(k)}} \mathrm{KL}_t + (1 - \lambda) \cdot \frac{1}{|L^{(k)}|} \sum_{t \in L^{(k)}} \mathrm{KL}_t$$

where $\lambda \in (0, 1)$ governs the gradient allocation between groups (default $\lambda=0.5$). Because each group is normalized by its own size rather than total trajectory length, the gradient contribution from vision-critical tokens depends solely on $|V^{(k)}|$ and $\lambda$, fully decoupled from the length of the surrounding linguistic scaffolding $|L^{(k)}|$.

### Loss & Training
Combining rollout-level weights with token-level grouped KL yields the complete per-prompt objective for $x=(v, q)$:

$$\mathcal{L}_{\text{VA-OPD}}(x) = \sum_{k=1}^K w^{(k)} \left[ \lambda \cdot \frac{1}{|V^{(k)}|} \sum_{t \in V^{(k)}} \mathrm{KL}(p_{\mathrm{S}}(\cdot \mid v, q, y_{<t}) \,\|\, p_{\mathrm{T}}(\cdot \mid v, q, y_{<t})) + (1 - \lambda) \cdot \frac{1}{|L^{(k)}|} \sum_{t \in L^{(k)}} \mathrm{KL}(p_{\mathrm{S}}(\cdot \mid v, q, y_{<t}) \,\|\, p_{\mathrm{T}}(\cdot \mid v, q, y_{<t})) \right]$$

Crucially, the teacher distribution in the KL divergence is always conditioned on the original intact image $v$. The degraded image $\tilde{v}$ is utilized exclusively for evaluating scalar visual advantage values $a_t$. Hence, training requires only one additional teacher forward pass without gradient computation. Standard hyperparameters include $K=4$ rollouts per prompt, batch size 16, AdamW optimizer, and 5 training epochs.

## Key Experimental Results

### Main Results
On the primary benchmark setting using the Qwen3-VL family (8B teacher $\to$ 2B student, trained on Geometry3K), VA-OPD consistently outperforms all competitive baselines across eight benchmarks (reported as avg@8 at temperature 1.0).

| Method | Math Reasoning Avg | WeMath | MathVista | MathVerse | Visual Understanding Avg | HallusionB | AI2D | MMMU | MMStar | OCRBench |
|---|---|---|---|---|---|---|---|---|---|---|
| Base (Student Directly) | 40.1 | 36.8 | 63.9 | 19.6 | 64.3 | 52.6 | 77.8 | 49.1 | 56.1 | 85.9 |
| CoT-SFT | 42.7 | 39.7 | 64.4 | 23.9 | 63.7 | 51.0 | 75.7 | 48.7 | 57.1 | 86.2 |
| Off-policy KD | 42.8 | 38.9 | 65.3 | 24.3 | 64.1 | 52.3 | 76.0 | 49.3 | 57.4 | 85.5 |
| GRPO | 44.5 | 44.1 | 64.6 | 24.9 | 65.4 | 54.0 | 77.5 | 52.9 | 57.8 | 84.8 |
| PAPO | 45.0 | 44.8 | 64.5 | 25.8 | 65.4 | 54.0 | 77.8 | 52.7 | 58.0 | 84.7 |
| Standard OPD | 45.4 | 43.3 | 63.7 | 29.1 | 64.6 | 52.0 | 75.8 | 50.9 | 59.7 | 84.7 |
| **VA-OPD (Ours)** | **48.3** | **46.6** | **66.4** | **31.9** | **66.1** | **54.5** | **78.2** | **51.5** | **59.9** | **86.4** |

Compared to Standard OPD, VA-OPD achieves strict improvements across all eight benchmarks without regression: Math Reasoning Avg improves by +2.9 and Visual Understanding Avg improves by +1.5. Gains are particularly pronounced on tasks requiring fine-grained image parsing, such as HallusionBench (+2.5), AI2D (+2.4), and MathVerse (+2.8).

### Ablation Study & Generalization
The table below details generalization across teacher scales (4B, 8B, 32B) and dataset sizes (Geometry3K vs ViRL39K) for Standard OPD versus VA-OPD.

| Teacher Scale $\to$ Student | Training Dataset | Method | Math Reasoning Avg | Gain (Math) | Visual Understanding Avg | Gain (Visual) | MathVerse | HallusionB | AI2D |
|---|---|---|---|---|---|---|---|---|---|
| 4B $\to$ 2B | Geometry3K | OPD | 45.3 | - | 64.4 | - | 26.9 | 52.5 | 75.0 |
| 4B $\to$ 2B | Geometry3K | **VA-OPD** | **47.4** | **+2.1** | **65.2** | **+0.8** | **29.0** | **53.7** | **75.8** |
| 8B $\to$ 2B | Geometry3K | OPD | 45.4 | - | 64.6 | - | 29.1 | 52.0 | 75.8 |
| 8B $\to$ 2B | Geometry3K | **VA-OPD** | **48.3** | **+2.9** | **66.1** | **+1.5** | **31.9** | **54.5** | **78.2** |
| 32B $\to$ 2B | Geometry3K | OPD | 51.1 | - | 65.3 | - | 31.5 | 52.3 | 77.0 |
| 32B $\to$ 2B | Geometry3K | **VA-OPD** | **54.8** | **+3.7** | **67.3** | **+2.0** | **36.1** | **55.1** | **79.5** |
| 8B $\to$ 2B | ViRL39K | OPD | 46.4 | - | 65.5 | - | 29.7 | 53.6 | 75.4 |
| 8B $\to$ 2B | ViRL39K | **VA-OPD** | **50.2** | **+3.8** | **68.0** | **+2.5** | **32.7** | **55.8** | **79.5** |

Component-level ablations on MathVerse / HallusionBench / OCRBench demonstrate:
1. Rollout-level reweighting alone yields gains of +1.3 / +1.2 / +0.8;
2. Token-level grouped KL alone yields gains of +1.8 / +1.5 / +1.1;
3. Combining both in full VA-OPD yields the full gains of +2.8 / +2.5 / +1.7, confirming strong mutual synergy.

### Key Findings
- **Monotonic Scaling Across Teacher Size and Data Scale**: When scaling the teacher from 4B to 32B, the Math Avg gain expands from +2.1 to +3.7. Expanding the training data $\sim$20$\times$ (Geometry3K to ViRL39K) further magnifies gains to +3.8 (Math) and +2.5 (Visual), indicating that broader data coverage exposes more high-VA tokens rather than washing out the signal.
- **Genuine Visual Grounding Over Surface-Level Mimicry**: In the (all-token mean VA, MathVerse accuracy) trajectory space, Standard OPD moves vertically (accuracy increases while mean VA stays nearly unchanged at 0.07 $\to$ 0.10). In contrast, VA-OPD climbs diagonally (accuracy increases to 31.9 as mean VA grows to 0.16), proving that performance improvements stem from genuine visual grounding.
- **3.0$\times$ Training Acceleration**: On an $8\times\text{A100}$ cluster, VA-OPD achieves Standard OPD's final accuracy (29.1) in only 6.5 hours compared to 19.3 hours, delivering a $\sim$3.0$\times$ wall-clock speedup while reaching a higher overall accuracy ceiling.

## Highlights & Insights
- **Annotation-Free Counterfactual Visual Probing**: By combining spatial downsampling and nearest-neighbor upsampling to destroy high-frequency details while preserving visual token count, the method extracts precise per-token visual dependency with a single forward pass.
- **Dual-Granularity Gradient Rebalancing**: Combining trajectory-level soft reweighting with token-level decoupled normalization solves the fundamental issue of visual supervision being swamped by lengthy language scaffolding in multimodal chain-of-thought reasoning.
- **Zero Inference Overhead**: All counterfactual probes and reweighting computations are confined strictly to training; the resulting student model operates with standard, single-pass forward inference during deployment.

## Limitations & Future Work
- **Single Degradation Mechanism**: Relying solely on spatial downsampling may exhibit reduced sensitivity toward high-level semantic relations, holistic color contrasts, or complex graphical logic that do not depend purely on high spatial frequency.
- **Modest Gains on Text-Shortcut Benchmarks**: On benchmarks where many questions can be answered using textual world knowledge and language priors alone (e.g., MMStar, MMMU), performance gains are relatively modest.
- **Future Directions**: Exploring localized, region-level or bounding-box-level counterfactual masking, and integrating visual advantage into advantage estimation for multimodal reinforcement learning (PPO/GRPO).

## Related Work & Insights
- **vs Standard OPD (Gu et al., MiniLLM / Agarwal et al., GKD)**: Standard on-policy distillation applies uniform KL penalization across all tokens, which works for pure text but severely dilutes sparse visual supervision in multimodal settings; VA-OPD resolves this via dual-granularity visual advantage reweighting.
- **vs PAPO (Wang et al., 2025)**: PAPO optimizes visual perception via reinforcement learning requiring verifiable ground-truth rewards; VA-OPD operates purely under teacher distillation, utilizing teacher soft distributions without environment reward models.
- **vs Visual Contrastive Decoding (VCD / ICD)**: Contrastive decoding methods mitigate hallucinations at inference time by contrasting logits from intact and noisy images, doubling inference latency; VA-OPD internalizes visual reliance during training, incurring zero test-time overhead.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Formulates the visual gradient dilution problem in VLM on-policy distillation and introduces an elegant counterfactual probe and dual-level objective.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluations across 3 teacher sizes, 2 datasets, and 8 benchmarks, accompanied by trajectory analysis and efficiency curves.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally structured, insightful motivation, and intuitive visualizations of the visual advantage distribution.
- Value: ⭐⭐⭐⭐⭐ Highly practical and foundational for distilling compact, hallucination-resistant multimodal models.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Beyond SFT-to-RL: Pre-Alignment via Black-Box On-Policy Distillation for Multimodal LLMs](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/beyond_sft_to_rl_pre_alignment_via_black_box_on_policy_distillation_for_multimod/)
- [\[NeurIPS 2026\] Beyond SFT-to-RL: Pre-alignment via Black-box On-policy Distillation for Multimodal RL](beyond_sft-to-rl_pre-alignment_via_black-box_on-policy_distillation_for_multimod.md)
- [\[NeurIPS 2026\] PRPO: Perception-Reinforced Policy Optimization via Token-Level Dynamic Advantage Reshaping](prpo_perception-reinforced_policy_optimization_via_token-level_dynamic_advantage.md)
- [\[NeurIPS 2026\] Simple yet Effective Semi-supervised Knowledge Distillation from Vision-Language Models via Dual-Head Optimization](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/simple_yet_effective_semi-supervised_knowledge_distillation_from_vision-language/)
- [\[NeurIPS 2026\] Learn where to Click from Yourself: On-Policy Self-Distillation for GUI Grounding](learn_where_to_click_from_yourself_on_policy_self_distillation_for_gui_grou.md)

</div>

<!-- RELATED:END -->
