---
date: 2026-10-28
content_hash: 0cc6b145bafaf0ef
description: '[NeurIPS 2026][Multimodal VLM][multimodal instruction following] This
  paper investigates multimodal instruction following from an information flow perspective,
  discovering that instruction tokens serve as structural anchors where modality arbitration
  crystallizes—transitioning from undifferentiated shallow-layer buffering to sparse,
  deep-layer attention head arbitration.'
tags:
- NeurIPS 2026
- Multimodal VLM
- multimodal instruction following
- mechanistic interpretability
- modality arbitration
- attention knockout analysis
- instruction anchor
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/instruction_anchor_dissecting_the_mechanistic_dynamics_of_modality_arbitration/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/instruction_anchor_dissecting_the_mechanistic_dynamics_of_modality_arbitration/) for clean math rendering, diagrams, and cross-venue search.

# Instruction Anchor: Dissecting the Mechanistic Dynamics of Modality Arbitration

**Conference**: NeurIPS 2026  
**arXiv**: [2602.03677](https://arxiv.org/abs/2602.03677)  
**OpenReview**: [https://openreview.net/forum?id=i55gKixTsv](https://openreview.net/forum?id=i55gKixTsv)  
**Area**: Multimodal VLM  
**Keywords**: multimodal instruction following, mechanistic interpretability, modality arbitration, attention knockout analysis, instruction anchor  
**Web**: [https://en.papernotes.org/NeurIPS2026/multimodal_vlm/instruction_anchor_dissecting_the_mechanistic_dynamics_of_modality_arbitration/](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/instruction_anchor_dissecting_the_mechanistic_dynamics_of_modality_arbitration/)  

## TL;DR
This paper investigates multimodal instruction following from an information flow perspective, discovering that instruction tokens serve as structural anchors where modality arbitration crystallizes—transitioning from undifferentiated shallow-layer buffering to sparse, deep-layer attention head arbitration.

## Background & Motivation
Multimodal instruction following (MIF) is fundamental to ensuring the safety, trustworthiness, and operational reliability of multimodal large language models (MLLMs) across safety-critical domains such as embodied robotics, GUI agent navigation, and interactive visual dialogue. Unlike text-only instruction following, which predominantly emphasizes strict adherence to output format constraints, MIF presents an additional foundational challenge: MLLMs must selectively harness and prioritize specific modality evidence dictated by user intent, particularly when heterogeneous visual and textual contexts present conflicting factual cues. Despite its paramount importance, the internal decision-making process governing this cross-modal selection has remained an opaque black box, severely hindering root-cause failure diagnosis and behavioral alignment.

Prior mechanistic interpretability efforts in MLLMs have predominantly adhered to a perception-centric paradigm. These studies typically isolate modality-specific neurons, examine cross-modal projection layers, or probe concept emergence across residual streams using Sparse Autoencoders and Logit Lens. While these perception-focused frameworks have advanced our understanding of visual feature transformation and retrieval, they largely overlook the dynamics of decision-level cross-modal arbitration. Specifically, when conflicting sensory cues compete, the field lacked rigorous mechanistic explanations detailing which architectural components, at which token loci, and through what layer-wise dynamics the ultimate arbitration decision is reached.

This work addresses this gap by departing from standard generation-token analysis and framing cross-modal evidence synthesis through an information routing and relay lens. **Core idea: instruction tokens function as structural anchors for modality arbitration, orchestrating a layer-wise progression from undifferentiated multi-modal feature buffering in shallow attention layers to definitive, intent-aligned arbitration driven by a remarkably sparse subset of deep attention heads.**

## Method

### Overall Architecture
The framework establishes a controlled diagnostic protocol based on cross-modal contradiction pairs, where visual and textual contexts support conflicting answer candidates under an explicit steering instruction. By probing mainstream MLLMs (e.g., Qwen2.5-VL-7B and InternVL3-8B), the methodology isolates the internal routing pathways and decision-crystallization dynamics across three integrated stages: attention knockout analysis to uncover structural anchors, latent belief tracking and attribution inside instruction tokens, and targeted causal intervention over identified arbitration heads.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}, 'subGraphTitleMargin': {'top': 8, 'bottom': 16}}}%%
flowchart TD
    In["Multimodal Conflict Input<br/>(Visual Context + Text Context + Instruction)"] --> K1["1. Attention Knockout Analysis<br/>Normalized Signed Structural Divergence"]
    K1 --> K2["2. Latent Decision Alignment Tracking<br/>Subspace Probing via Instruction Anchors"]
    K2 --> K3["3. Layer-Wise Attention Stratification<br/>Shallow Latent Buffer vs Deep Arbiter"]
    K3 --> K4["4. Targeted Head Intervention<br/>Causal Blocking and Signal Amplification"]
    K4 --> Out["Behavioral Modulation Output<br/>(General Task Preservation / Failure Recovery)"]
```

### Key Designs

**1. Attention Knockout Analysis: Localizing Instruction Anchors via Normalized Signed Structural Divergence**

To trace the essential attention edges channeling modality cues without conflating general task-irrelevant output variations, this design introduces targeted pathway severance coupled with a subspace-restricted divergence metric. Within the multi-head self-attention module across Transformer layers, specific routing edges between source token sets and destination token sets are zeroed out by setting attention mask entries to $-\infty$ across a sliding window of $k=3$ layers. The analysis isolates the decision subspace $\mathcal{U} = Y_p \cup Y_c$, where $Y_p$ and $Y_c$ denote the instruction-compliant and competing candidate answer subspaces, respectively. The Normalized Signed Structural Divergence quantifies this causal shift:
$$\mathcal{I}_{\text{NSSD}} := \operatorname{sign}\!\left[\widetilde{P}_{\mathcal{U}}(Y_{p})-P_{\mathcal{U}}(Y_{p})\right] D_{\mathrm{KL}}\!\left(P_{\mathcal{U}}\,\middle\|\,\widetilde{P}_{\mathcal{U}}\right)$$
A negative sign reveals that severing the pathway drives probability mass away from the instruction-mandated choice, proving the pathway's structural necessity. Knockout experiments show that severing connections from modality contexts directly to generated tokens produces negligible divergence, whereas cutting connections from modality cues into instruction tokens ($X_{\text{inst}}$) triggers massive negative shifts. Positional counter-ablations confirm this convergence specifically targets semantic modality-specifying tokens rather than output formatting tokens, establishing instruction tokens as genuine structural anchors.

**2. Latent Decision Alignment Tracking: Probing Decision Crystallization inside Instruction Tokens**

Having localized instruction tokens as the primary convergence site, this design verifies whether the cross-modal decision is already settled inside instruction tokens before reaching the generation phase. Layer-wise hidden states at instruction tokens are projected onto the vocabulary via Logit Lens using an expanded bilingual synonym dictionary. The subspace signal intensity is extracted via max-pooling across candidates:
$$S_{m}(\mathbf{H}_{\text{inst}}^{l}):=\frac{1}{K}\sum_{i\in\mathcal{T}_{m}^{l}}\max_{y\in\mathcal{E}_{m}}(\mathbf{E}\cdot\mathbf{h}_{i}^{l})_{y},\quad m\in\{p,c\}$$
To rigorously track convergence, the paper defines the Latent Decision Alignment Rate across dataset $\mathcal{D}$:
$$\operatorname{LDAR}(l):=\frac{1}{|\mathcal{D}|}\sum \mathbb{I}\left[S_{p}(\mathbf{H}_{\text{inst}}^{l})>S_{c}(\mathbf{H}_{\text{inst}}^{l})\right]$$
Empirical tracking demonstrates that while shallow layers exhibit chance-level alignment ($\text{LDAR} \approx 0.5$), deeper layers witness a steep surge exceeding $95\%$. Concurrently, cutting the attention pathway from instruction tokens to generated tokens precipitates catastrophic performance failure, whereas cutting direct context-to-generation edges leaves performance intact. Crucially, sample-wise agreement between latent decisions at instruction tokens and generated tokens surpasses $90\%$, confirming that modality arbitration is definitively crystallized within the instruction tokens prior to output generation.

**3. Layer-Wise Attention Stratification: Dissecting the Transition from Buffering to Arbitration**

To uncover the internal mechanics driving arbitration within instruction tokens, residual stream updates are decomposed into attention contributions $\mathbf{A}^l$ and MLP contributions $\mathbf{F}^l$. The arbitration margin is formulated as $\Delta S = S_p - S_c$, and logit-difference attribution is applied to evaluate their respective modulation:
$$\delta_A^l(\Delta S) := \Delta S(\mathbf{H}_{\text{inst}}^{l-1} + \mathbf{A}_{\text{inst}}^l) - \Delta S(\mathbf{H}_{\text{inst}}^{l-1})$$
The analysis reveals that MLPs predominantly reflect intrinsic parametric priors (frequently opposing instruction intent), whereas attention consistently exerts a positive steering force toward the user instruction.

Further vertical stratification uncovers a distinct two-phase functional transition: in shallow layers, attention modulates both instruction-compliant and competing subspaces symmetrically ($\delta_A^l(S_p) \approx \delta_A^l(S_c)$), yielding a near-zero arbitration margin update. Here, shallow attention functions as an unselective "latent buffer" aggregating raw multimodal evidence. In deep layers, attention switches to selective amplification of the compliant modality over the competitor, actively resolving the competition. Decomposing $\delta_A^l(\Delta S)$ into individual heads reveals that this decisive arbitration is driven not by diffuse network activity, but by a remarkably sparse subset of specialized attention heads.

**4. Targeted Head Intervention: Functional Specialization via Causal Blocking and Amplification**

To demonstrate that the identified sparse heads possess causal functional specificity rather than spurious statistical correlation, the framework implements targeted head interventions. Specifically, the output projections of identified heads at instruction tokens are either blocked ($\text{Head}_{\text{inst}}^{l,j} \leftarrow 0$) or scaled by an amplification factor $\alpha > 1$:
$$\text{Head}_{\text{inst}}^{l,j} \leftarrow \alpha \cdot \text{Head}_{\text{inst}}^{l,j}$$
The protocol benchmarks targeted heads against equal numbers of randomly selected heads and cross-modal shared heads across Modality Following Ratio (MFR) and diverse general capabilities (TextVQA, Flickr30k, MMLU, IFEval). The results confirm an exquisite causal double-dissociation: selectively manipulating only $\sim 5\%$ of the identified heads alters modality choice by up to $60\%$ without impairing foundational vision-language or instruction-following competencies.

## Key Experimental Results

### Main Results
Preservation of general multimodal and linguistic capabilities in Qwen2.5-VL-7B when progressively blocking the identified top modality arbitration heads:

| Configuration / Intervention | TextVQA (Acc %) | Flickr30k (CIDEr / PPL) | MMLU (Acc %) | IFEval (Acc %) |
| :--- | :---: | :---: | :---: | :---: |
| Baseline (Qwen2.5-VL-7B) | 63.10 | 28.4 / 19.6 | 68.3 | 66.4 |
| Block #10 Targeted Heads | 62.95 | 28.0 / 19.1 | 68.5 | 66.0 |
| Block #20 Targeted Heads | 63.26 | 26.9 / 18.4 | 67.8 | 65.7 |
| Block #30 Targeted Heads | 63.32 | 28.5 / 20.3 | 66.9 | 65.3 |

Generalization to open-ended generation under misleading text context interference (Flickr30k Image Captioning) by severing specific attention pathways at critical layers (14–16):

| Evaluated Setting / Cut Pathway | METEOR (↑) | CIDEr (↑) | SPICE (↑) |
| :--- | :---: | :---: | :---: |
| Qwen2.5-VL-7B Baseline | 20.0 | 18.6 | 13.5 |
| Vision Context $\nrightarrow$ Misleading Text Context | 19.6 | 18.5 | 13.3 |
| Vision Context $\nrightarrow$ Generated Tokens | 20.0 | 18.4 | 13.6 |
| Vision Context $\nrightarrow$ Instruction Tokens | 2.3 | 0.8 | 0.6 |

### Ablation Study
Sensitivity analysis and stability boundaries of the amplification coefficient $\alpha$ on restoring Modality Following Ratio (MFR, %) on failed samples (Original MFR = 0%):

| Amplification Coefficient $\alpha$ | Text Following MFR (%) | Vision Following MFR (%) | Empirical Observation |
| :--- | :---: | :---: | :--- |
| $\alpha = 8$ | 48.8 | 52.5 | Substantial recovery, robust syntax |
| $\alpha = 10$ | 49.7 | 51.0 | Near peak recovery performance |
| $\alpha = 12$ | 47.5 | 48.5 | Mild saturation effects |
| $\alpha = 14$ | 34.1 | 30.6 | Over-amplification degradation |
| $\alpha = 16$ | 21.0 | 21.9 | Disrupted semantic coherency |
| $\alpha = 18$ | 2.0 | 3.3 | Severe language model collapse |

### Key Findings
- **Dominant routing via instruction anchors**: Severing vision-to-instruction pathways slashes captioning metrics catastrophically (CIDEr plunges from 18.6 to 0.8), while severing vision-to-generation edges causes negligible variation ($<0.2$ change), disproving the assumption that output tokens independently resolve cross-modal ambiguity.
- **Sparse head causal potency**: Suppressing merely 30 to 40 deep attention heads ($\sim 5\%$ of all heads) induces a steep $\sim 60\%$ collapse in modality following ratio on successful cases, while random-head suppression shows virtually zero impact.
- **Substantial failure case recovery**: Selectively scaling identified heads by $\alpha \in [8, 10]$ rescues failed modality-following cases by up to $60\%$, verifying that failure stems from insufficient steering gain at sparse arbitration circuits rather than perceptual blindness.

## Highlights & Insights
- **Cross-modal relay perspective**: Reframes multimodal reasoning from static token-level decoding into a dynamic multi-stage relay, proving that instruction tokens actively mediate context arbitration rather than passively defining generation prefixes.
- **Bifurcated attention dynamics**: Identifies an elegant architectural division of labor between shallow unselective information buffering and deep sparse arbitration, providing concrete theoretical guidance for efficient model design.
- **Zero-retraining steering utility**: The targeted head amplification framework provides an immediate, parameter-free inference-time intervention mechanism to steer modality fidelity and mitigate hallucinations in deployment.

## Limitations & Future Work
- **Absence of sub-head neuron granularity**: The investigation isolates functional circuits at the attention head level, leaving fine-grained sub-circuit mechanics (e.g., specific Key/Query projection singular vectors and individual MLP neurons) for future work.
- **Scope limited to pairwise modality competition**: The diagnostic protocol concentrates on pairwise vision-versus-text contradiction, which may not encompass multi-way conflicts involving audio, point clouds, or complex temporal video sequences.
- **Rigid amplification threshold**: The intervention coefficient lacks dynamic adaptive scaling, causing severe perplexity degradation and model collapse when $\alpha$ exceeds 16.

## Related Work & Insights
- **vs Perception-Centric MLLM Interpretability (e.g., LVLM-Interpret, Miner)**: Previous work focuses on feature representation and multimodal neuron localization; this study pioneers the investigation of decision-level arbitration dynamics under cross-modal conflict.
- **vs Text-Only Factual Recall & Logit Lens (e.g., Ortu et al., Zhao et al.)**: Prior studies explore parametric versus in-context knowledge conflicts; this work generalizes causal attribution to heterogeneous cross-modal spaces with custom subspace-divergence metrics.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Groundbreaking structural formulation of instruction anchors and modality arbitration dynamics.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across multiple model families, causal interventions, and diverse task benchmarks.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous mathematical modeling, lucid conceptual narrative, and coherent analytical progression.
- Value: ⭐⭐⭐⭐⭐ Offers foundational insights for resolving cross-modal hallucinations, safety steering, and context-compression architectures.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[CVPR 2026\] Dynamics-Aware Preference Optimization for Vision-Language Models](../../CVPR2026/multimodal_vlm/dynamics-aware_preference_optimization_for_vision-language_models.md)
- [\[CVPR 2026\] Cluster-aware Anchor Learning for Multi-View Clustering](../../CVPR2026/multimodal_vlm/cluster-aware_anchor_learning_for_multi-view_clustering.md)
- [\[CVPR 2026\] Anchor-Guided Gradient Alignment for Incomplete Multimodal Learning](../../CVPR2026/multimodal_vlm/anchor-guided_gradient_alignment_for_incomplete_multimodal_learning.md)
- [\[ICML 2026\] Dimension-Free Multimodal Sampling via Preconditioned Annealed Langevin Dynamics](../../ICML2026/multimodal_vlm/dimension-free_multimodal_sampling_via_preconditioned_annealed_langevin_dynamics.md)
- [\[ECCV 2026\] ADAPT: Attention Dynamics Alignment with Preference Tuning for Faithful MLLMs](https://en.papernotes.org/ECCV2026/multimodal_vlm/adapt_attention_dynamics_alignment_with_preference_tuning_for_faithful_mllms/)

</div>

<!-- RELATED:END -->
