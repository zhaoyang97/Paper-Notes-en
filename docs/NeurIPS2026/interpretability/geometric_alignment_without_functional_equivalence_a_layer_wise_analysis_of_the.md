---
title: "Geometric Alignment without Functional Equivalence: A Layer-wise Analysis of the Speech–Text Modality Gap"
description: "NeurIPS 2026 Paper Note: Layer-wise analysis of speech LLMs via cross-layer CKA and candidate margins, revealing that mid-layer geometric alignment decouples from late-layer functional decision equivalence."
tags:
  - Speech LLM
  - Modality Gap
  - Representation Alignment
  - Interpretability
  - CKA
  - Attention Intervention
date: 2026-10-30
content_hash: bd4bcc39194ff5c7
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/interpretability/geometric_alignment_without_functional_equivalence_a_layer_wise_analysis_of_the/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/interpretability/geometric_alignment_without_functional_equivalence_a_layer_wise_analysis_of_the/) for clean math rendering, diagrams, and cross-venue search.

# Geometric Alignment without Functional Equivalence: A Layer-wise Analysis of the Speech–Text Modality Gap

**Conference**: NeurIPS 2026  
**arXiv**: [2603.01502](https://arxiv.org/abs/2603.01502)  
**Code**: [https://github.com/mhhsu/speech-llm-modality-gap](https://github.com/mhhsu/speech-llm-modality-gap)  
**Area**: Interpretability  
**Keywords**: speech LLMs, modality gap, geometric alignment, functional equivalence, attention intervention  
**Web**: [https://en.papernotes.org/NeurIPS2026/interpretability/geometric_alignment_without_functional_equivalence_a_layer_wise_analysis_of_the/](https://en.papernotes.org/NeurIPS2026/interpretability/geometric_alignment_without_functional_equivalence_a_layer_wise_analysis_of_the/)  

## TL;DR
This paper demonstrates that the speech-text modality gap in end-to-end speech LLMs is not simply a representation alignment problem: even when speech and text representations attain high geometric alignment (CKA) in middle layers, late-layer candidate answer margins diverge, and late-layer attention dispersion exerts a causal effect on candidate separation.

## Background & Motivation
End-to-end speech large language models (LLMs) aim to make the extensive reasoning and knowledge retrieval capabilities of language models accessible directly through voice interactions. However, on semantics-matched question answering tasks where the target response is dictated solely by linguistic content rather than speaker identity, emotion, prosody, or acoustic environment, contemporary models consistently exhibit an unexpected modality gap: answering the identical question from speech yields substantially lower accuracy than from text.

Existing research has predominantly studied this modality gap through representation geometry, using cross-layer Centered Kernel Alignment (CKA) or cosine similarity to evaluate how closely speech hidden states align with text hidden states, thereby motivating stronger representation alignment loss functions. Yet geometric similarity only captures the manifold shape of internal activations; it does not determine how the downstream residual stream and attention mechanisms utilize those representations during downstream answer formation.

This disconnect leaves a fundamental tension unresolved: does intermediate geometric alignment between speech and text necessarily translate to functional equivalence during late-layer decision making? This paper bridges representation geometry with layer-wise answer dynamics (reminiscent of the logit lens) to investigate where and why the speech and text pathways diverge inside open-weight speech LLMs. **The core idea is to combine cross-layer CKA representation geometry with layer-wise candidate answer margin readouts, proving that geometric alignment does not imply functional equivalence; furthermore, through fixed-input attention interventions, the authors establish a causal effect of late-layer attention allocation on candidate answer separation.**

## Method

### Overall Architecture
The analytical framework consists of two complementary layer-wise diagnostic streams: first, dynamic time warping (DTW) pairs speech frames with text token representations to compute linear cross-layer CKA across all layer pairs, mapping geometric convergence across depth; second, candidate answer logits and probabilities are probed at the decision position to track how candidate preference margins develop. In addition, fixed-input, fixed-sequence-length attention interventions and temporal/token compression techniques are introduced to isolate causal mechanisms behind answer separation and speech-only errors.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Paired Inputs<br/>Semantically matched S2T and T2T queries"] --> B["Cross-Layer CKA Geometry Analysis<br/>DTW token alignment across hidden state layers"]
    B --> C["Layer-wise Candidate Margin Readout<br/>Probing correct vs. competing candidate margins at decision position"]
    C --> D["Late Attention Causal Intervention<br/>Sharpening late speech attention while fixing input and sequence length"]
    D --> E["Redundancy Compression Diagnostics<br/>Waveform temporal compaction and post-projection token merging"]
```

### Key Designs

**1. Cross-Layer CKA Representation Geometry: Tracing Inter-Modal Manifold Convergence**

Cross-modal geometric comparison typically faces sequence length disparity between continuous speech frames and discrete text tokens. Instead of relying on linear interpolation or temporal averaging that can distort representation geometry, the authors compute a cosine-distance cost matrix at an empirically stable base layer (layer 10 for SpeechMMLU, layer 20 for BBH) and derive a monotonic dynamic time warping (DTW) path. This alignment is frozen across all layer pairs, selecting native speech states corresponding to each text token to ensure uncorrupted linear CKA evaluation.

Linear Centered Kernel Alignment is computed between aligned representations $X \in \mathbb{R}^{N \times D}$ (speech) and $Y \in \mathbb{R}^{N \times D}$ (text):

$$\mathrm{CKA}(X,Y)=\frac{\langle HKH, HLH\rangle_{F}}{\|HKH\|_{F}\|HLH\|_{F}},\quad K=XX^{\top},\ L=YY^{\top}$$

where $H = I - \frac{1}{N}\mathbf{1}\mathbf{1}^{\top}$ denotes the centering matrix. By evaluating the complete grid of speech-layer versus text-layer pairs, the analysis delineates three distinct structural phases: Phase I (early separation), Phase II (a broad middle-layer high-similarity band termed Semantic Smearing), and Phase III (late convergence or saturation).

**2. Decision-Position Candidate Margin Readout: Uncovering Late-Layer Functional Divergence**

To follow actual answer formation without auxiliary probe fine-tuning, the authors read activations directly at the decision position (the final valid prompt token preceding assistant answer generation). Hidden states at each intermediate layer $\ell$ are normalized by the model's native final RMSNorm and projected through the vocabulary head to obtain candidate logits $z_{i,\ell}^c$. Across the candidate set (e.g., yes/no or A/B), temperature-1 softmax probabilities $q_{i,\ell}^c$ yield the primary candidate probability margin:

$$m_{i,\ell}^{p} = q_{i,\ell}^{y_i} - \max_{c \neq y_i} q_{i,\ell}^{c}$$

Across the late-layer window $\mathcal{L}_{\mathrm{late}} = \{23, \dots, 28\}$, the authors evaluate the paired difference $\delta_i^p = \frac{1}{|\mathcal{L}_{\mathrm{late}}|}\sum_{\ell \in \mathcal{L}_{\mathrm{late}}} (m_{i,\ell}^{p,\mathrm{T2T}} - m_{i,\ell}^{p,\mathrm{S2T}})$ across discordant correctness groups (text-only-correct vs. speech-only-correct). The crossover contrast:

$$\Delta_{\mathrm{crossover}} = \mathbb{E}_{\text{T-correct}}[\delta_i^p] - \mathbb{E}_{\text{S-correct}}[\delta_i^p]$$

quantifies whether candidate margins follow the eventual generative outcome, demonstrating that even when mid-layer representations align geometrically, late-layer answer margins separate according to modality-specific outcomes.

**3. Fixed-Input Attention Intervention: Causal Attribution of Late Attention Allocation**

Speech inputs exhibit pronounced attention dispersion at the decision position: covering 90% of cumulative attention mass requires 2.20× (mid layers) to 3.74× (late layers) more tokens in speech than in text. To determine whether this dispersion causally impairs answer separation, the authors introduce an intervention holding input tensors, token counts, and weights completely unchanged. In layers 23–28, post-softmax attention weights $p_j$ over the speech span are sharpened via temperature $\tau = 0.6$:

$$p'_j = \frac{p_j^{1/\tau}}{\sum_k p_k^{1/\tau}}$$

while preserving the per-head total attention mass allocated to the speech span and leaving all out-of-span weights and value vectors untouched. Coupled with counterbalanced answer-to-code mappings (swapping label codes X and Y) and rule order reversals, the intervention isolates the change in absolute two-choice logit gap $\Delta |z_X - z_Y|$, establishing that late attention dispersion directly drives candidate code separation.

**4. Redundancy Compression Diagnostic Probing: Identifying Repairable Error Mechanisms**

Because spoken queries carry high acoustic and temporal redundancy, the authors probe whether sequence length and pause structures trigger late-layer failure. Two distinct compression modalities are evaluated: waveform compaction via pitch-preserving tempo 1.2× acceleration and energy-based silence trimming, versus inference-time token merging across mid-layer Transformer blocks (layers 8–22) where cosine-similar odd and even speech tokens are merged with a 50% retention ratio. Tracking the reversal rate on text-correct/speech-incorrect items clarifies which speech-induced failures stem from sequence length versus representation degradation.

## Key Experimental Results

### Main Results

Evaluations across four open-weight speech LLMs on semantics-matched benchmarks (SpeechMMLU and VoiceBench BBH) illustrate the persistent speech-text modality gap alongside ASR-to-LLM cascade comparisons.

| Model | Benchmark | T2T Acc. (%) | S2T Acc. (%) | Modality Gap $\Delta$ (pts) | ASR-to-LLM Acc. (%) |
|---|---|---|---|---|---|
| Qwen2.5-Omni-7B | SpeechMMLU | 73.49 | 70.24 | +3.25 | 59.23 (-11.0 vs S2T) |
| Qwen2.5-Omni-7B | VoiceBench BBH | 72.70 | 59.90 | +12.80 | 67.40 (+7.5 vs S2T) |
| MiniCPM-o 2.6 | SpeechMMLU | 57.30 | 50.00 | +7.30 | - |
| MiniCPM-o 2.6 | VoiceBench BBH | 50.00 | 56.70 | -6.70* | - |
| Qwen2-Audio-7B | SpeechMMLU | 55.30 | 33.30 | +22.00 | - |
| Qwen2-Audio-7B | VoiceBench BBH | 42.30 | 49.00 | -6.70* | - |
| LLaMA-Omni-8B | SpeechMMLU | 67.00 | 16.30 | +50.70 | - |
| LLaMA-Omni-8B | VoiceBench BBH | 57.30 | 29.30 | +28.00 | - |

*(Note: Negative gaps in unparsed-heavy protocols for MiniCPM-o and Qwen2-Audio on BBH reflect formatting failures; in the 1024-token diagnostic, Qwen2.5-Omni displays a +37.6 pt gap on Web-of-lies alone.)*

### Ablation Study & In-Depth Diagnostics

#### 1. Pooling-Free CKA Robustness and Late-Margin Crossover
Validation of mid-layer CKA lift ($\Delta A$) and band width ($\Delta W_{.95}$) against position-permutation baselines without pooling, paired with late-layer candidate margin crossover contrast.

| Evaluation Metric / Setup | Metric Space / Benchmark | Value [95% Bootstrap CI] | Physical Meaning / Finding |
|---|---|---|---|
| CKA Lift $\Delta A$ (no pooling) | Qwen2.5-Omni on SpeechMMLU | 0.0952 [0.0867, 0.1034] | Statistically significant mid-layer geometric alignment |
| Band Width $\Delta W_{.95}$ | Qwen2.5-Omni on BBH | 5.64 [5.07, 6.21] | Single speech layer aligns with ~6 text layers (smearing) |
| Candidate Prob. Crossover | Probability space $m^p$ | +0.3652 [0.2867, 0.4426] | Late margins strictly align with generation correctness |
| Signed Logit Crossover | Signed logit space $m^z$ | +1.7897 [1.4431, 2.1331] | Strong divergence in late-layer candidate separation |

#### 2. Compression-Based Error Repair on VoiceBench BBH
Intervention results on the 233 items answered correctly under text but failed under speech for Qwen2.5-Omni (shared-instruction protocol).

| Compression Intervention | Target of Intervention | Repaired Items / Subset | Repair Rate (%) | Overall $\Delta$Acc. (pts) |
|---|---|---|---|---|
| Tempo 1.2× Speedup | Waveform duration | 113 / 233 | 48.5% | +2.2 [-1.1, +5.4] |
| Silence Trimming | Audio pause removal | 104 / 233 | 44.6% | +1.3 [-1.9, +4.5] |
| Inference Token Merging | Mid-layer audio tokens | 99 / 233 | 42.5% | -1.5 [-4.8, +1.8] |
| ASR Cascade Control | Full lexical transcription | 181 / 233 | 77.7% | +10.0 [+6.7, +13.4] |

### Key Findings
- **Decoupling of Geometry and Function**: In Qwen2.5-Omni and MiniCPM-o, speech and text achieve high CKA similarity across layers 10–21, yet diverge sharply in late layers (23–28) where candidate margins separate along generation outcomes ("Decision Instability"). Conversely, Qwen2-Audio exhibits low CKA throughout all middle layers ($\le 0.13$), identifying a distinct "Representation Failure" mode.
- **Causal Role of Late Attention Allocation**: Speech attention at the decision position is significantly more dispersed than text attention. Localized sharpening of late-layer speech attention consistently increases the absolute candidate separation gap $\Delta |z_X - z_Y|$ across counterbalanced code conditions, verifying that attention allocation causally modulates decision sharpness.
- **Acoustic vs. Token Compression Trade-offs**: Waveform compaction (tempo acceleration and silence trimming) repairs 44%–48% of speech-only errors with positive net accuracy gains, whereas internal token merging introduces collateral representation damage that offsets repair benefits.

## Highlights & Insights
- **Challenging the Representation Alignment Dogma**: The central takeaway is that high representational similarity does not guarantee identical computation or decision fidelity in multimodal architectures, exposing blind spots in alignment-only training objectives.
- **Rigorous, Confounder-Free Causal Design**: The attention intervention holds model weights, prompt strings, token positions, and attention mass exactly constant, eliminating length and feature scale artifacts to establish true causal attribution.
- **Taxonomy of Multimodal Failures**: Differentiating between mid-layer Decision Instability (Qwen2.5-Omni, MiniCPM-o) and upstream Representation Failure (Qwen2-Audio) provides targeted diagnostic criteria for model builders.

## Limitations & Future Work
- **Scope Limitations**: The empirical study concentrates on ~7B parameter open-weight models and synthetic voice prompts; applicability to larger models (e.g., 70B+) and natural spontaneous speech remains to be verified.
- **Intervention Granularity**: While late attention sharpening improves candidate code separation, label swapping shows semantic inconsistencies that prevent concluding that attention sharpening universally restores correct answers.
- **Future Directions**: Developing training-time loss functions that encourage late-layer attention focus and exploring dynamic token compression architectures offer promising avenues for closing the modality gap.

## Related Work & Insights
- **vs. ALAS / Xiang et al. (2025)**: While prior studies relied on static representation alignment metrics to quantify the modality gap, this work reveals that geometric alignment can coexist with late-stage decision failure.
- **vs. Logit Lens / Tuned Lens**: Adapts unimodal transformer layer-wise decoding to paired multimodal reasoning, proving that downstream failure originates in the late sharpening phase rather than early feature extraction.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Systematically disproves the assumption that geometric alignment implies functional equivalence in speech LLMs.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive cross-model evaluations, permutation baselines, fixed-input causal interventions, and dual compression protocols.
- Writing Quality: ⭐⭐⭐⭐⭐ Lucid narrative structure, precise mathematical formulations, and rigorous statistical hypothesis testing.
- Value: ⭐⭐⭐⭐⭐ Provides crucial conceptual and diagnostic frameworks for understanding and overcoming speech-text reasoning disparities.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[CVPR 2026\] Where Culture Fades: Revealing the Cultural Gap in Text-to-Image Generation](../../CVPR2026/interpretability/where_culture_fades_revealing_the_cultural_gap_in_text-to-image_generation.md)
- [\[ICLR 2026\] Dynamic Reflections: Probing Video Representations with Text Alignment](../../ICLR2026/interpretability/dynamic_reflections_probing_video_representations_with_text_alignment.md)
- [\[ICML 2025\] On the Effect of Uncertainty on Layer-wise Inference Dynamics](../../ICML2025/interpretability/on_the_effect_of_uncertainty_on_layer-wise_inference_dynamics.md)
- [\[NeurIPS 2026\] Listening to the Wise Few: Query–Key Alignment Unlocks Latent Correct Answers in Large Language Models](listening_to_the_wise_few_querykey_alignment_unlocks_latent_correct_answers_in_l.md)
- [\[NeurIPS 2026\] Listening to the Wise Few: Query-Key Alignment Unlocks Latent Correct Answers in Large Language Models](listening_to_the_wise_few_query-key_alignment_unlocks_latent_correct_answers_in_.md)

</div>

<!-- RELATED:END -->
