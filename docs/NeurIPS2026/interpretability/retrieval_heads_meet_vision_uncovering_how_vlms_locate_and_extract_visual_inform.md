---
title: >-
  [Paper Note] Retrieval Heads Meet Vision: Uncovering How VLMs Locate and Extract Visual Information
description: >-
  [NeurIPS 2026][Interpretability][Visual Retrieval Heads] Uncovers the internal mechanism of how VLMs route visual evidence by identifying Visual Retrieval Heads (VRHs), proving that a sparse subset (~1.7-2.6%) of attention heads causally governs visual reference resolution across models and multimodal tasks.
tags:
  - NeurIPS 2026
  - "Interpretability"
  - Vision-Language Models
  - Visual Retrieval Heads
  - Mechanistic Interpretability
  - Visual Grounding
date: 2026-10-30
content_hash: b8e1a742c3d5f961
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/interpretability/retrieval_heads_meet_vision_uncovering_how_vlms_locate_and_extract_visual_inform/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/interpretability/retrieval_heads_meet_vision_uncovering_how_vlms_locate_and_extract_visual_inform/) for clean math rendering, diagrams, and cross-venue search.

# Retrieval Heads Meet Vision: Uncovering How VLMs Locate and Extract Visual Information

**Conference**: NeurIPS 2026  
**arXiv**: [2608.27417](https://arxiv.org/abs/2608.27417)  
**Area**: Interpretability  
**Keywords**: Vision-Language Models, Visual Retrieval Heads, Mechanistic Interpretability, Visual Grounding, Causal Analysis  
**Web**: [https://en.papernotes.org/NeurIPS2026/interpretability/retrieval_heads_meet_vision_uncovering_how_vlms_locate_and_extract_visual_inform/](https://en.papernotes.org/NeurIPS2026/interpretability/retrieval_heads_meet_vision_uncovering_how_vlms_locate_and_extract_visual_inform/)  

## TL;DR
This paper uncovers the internal mechanism of visual retrieval in vision-language models (VLMs), demonstrating that a sparse subset of attention heads (~1.7%–2.6%), termed Visual Retrieval Heads (VRHs), is causally responsible for binding referring expressions to image regions, functioning as an architecturally shared circuit that generalizes across diverse visual reasoning benchmarks.

## Background & Motivation
In large language model (LLM) long-context understanding, the classic "needle-in-a-haystack" retrieval challenge has been mechanistically explained: a tiny fraction of attention heads, known as retrieval heads, are causally necessary for routing target input tokens to the output tokens. These heads exhibit a remarkable causal-sparse-universal triad, occupying less than 5% of all heads while persisting across model families and parameter scales. In contrast, while contemporary vision-language models (VLMs) demonstrate impressive capabilities in referring expression comprehension, visual grounding, and multimodal reasoning, the precise neural mechanism governing how a VLM identifies an image region referred to by a text prompt and extracts the relevant visual evidence into autoregressive language tokens remains an unexplored black box.

Prior attempts to extend retrieval head analyses to vision-language settings present substantial conceptual and methodological limitations. On one hand, studies such as OCR Heads and VERA identify heads specialized in extracting visual text evidence from document images; however, their retrieval targets are essentially rendered typographical symbols and textual tokens, failing to address continuous, spatially distributed natural visual concepts. On the other hand, while Localization Heads examines attention maps on natural imagery, its discovery pipeline relies strictly on spatial entropy without validating the causal necessity of the identified heads, leaving it uncertain whether the detected attention patterns are functionally vital or mere correlational artifacts.

To determine whether causal, universal, and sparse retrieval heads truly exist for general image retrieval and how to reliably isolate them, this work leverages referring-expression visual grounding as an ideal probing setup where ground-truth bounding boxes spatially delineate the exact target visual tokens. By formulating a unified head-scoring design space and applying causal inference-time masking, the authors systematically isolate these functional units. **Core idea: VLMs contain a sparse subset of causally essential "Visual Retrieval Heads (VRHs)"; scoring attention from output prediction tokens to target visual regions reliably isolates them, showing that masking only ~2% of VRHs collapses visual grounding while revealing a shared circuit that transfers across same-backbone VLMs and generalizes across varied visual reasoning tasks.**

## Method

### Overall Architecture
The proposed framework establishes a systematic pipeline to discover, validate, and characterize Visual Retrieval Heads (VRHs) across diverse model architectures. The methodology adopts referring-expression visual grounding as a spatial probing task, where ground-truth bounding boxes define the precise key evidence tokens. It establishes a unified mathematical design space for head scoring spanning three orthogonal axes: query token selection, key token aggregation, and cross-sample aggregation. Candidate scoring variants are causally validated by applying inference-time attention head masking and recording downstream grounding accuracy degradation. Finally, discovered VRHs are thoroughly evaluated across downstream visual reasoning benchmarks (attributes, space, counting, and math) as well as cross-model backbone transfers.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Multimodal Input & Probing Task<br/>Image I_s + Referring Expression q_s + GT Box B_s"] --> B["Unified Head-Scoring Space<br/>Aggregate Attention from Output Tokens to Visual Region"]
    B --> C["Causal Masking & Sparsity Audit<br/>Ablate Top-k VRHs to Validate Grounding Collapse"]
    C --> D["Task Generalization & Specificity<br/>Evaluate on Attribute/Spatial/Math VQA & Format Integrity"]
    D --> E["Cross-Model Backbone Transfer<br/>Mask Transferred Head Indices across Same-LLM VLMs"]
    E --> F["Downstream Optimization<br/>DPO Preference Alignment Guided by Ablated VRHs"]
```

### Key Designs

**1. Unified Head-Scoring Design Space: Isolating Causal Heads via Output-Stage Region Summation**

To systematically formulate head importance, the authors unify previous LLM, OCR, and localization head detection formulations into a single general framework. Given a scoring dataset $\mathcal{S}$ and sample $s = (I_s, q_s, B_s)$, the target visual tokens overlapping bounding box $B_s$ form key token set $\mathcal{K}_s$. The importance score $\bar{\Theta}_{l,h}$ of head $h$ in layer $l$ is obtained by aggregating per-sample scores $\Theta_{l,h}(s)$:

$$\bar{\Theta}_{l,h} = \Omega_{s\in\mathcal{S}} \left[\Theta_{l,h}(s)\right], \quad \Theta_{l,h}(s) = \frac{1}{|\mathcal{Q}_s|} \sum_{t\in\mathcal{Q}_s} \Phi_{j\in\mathcal{K}_s} \left[\alpha_{l,h}(t,j)\right]$$

This formulation spans three design dimensions: (1) **Query token set $\mathcal{Q}_s$**: prompt input tokens $\mathcal{Q}_s^{\text{in}}$ versus autoregressive output prediction tokens $\mathcal{Q}_s^{\text{out}}$; (2) **Key aggregation function $\Phi$**: argmax indicator $\Phi^{\text{argmax}}$ denoting whether the top-attended key falls within $\mathcal{K}_s$, versus sum aggregation $\Phi^{\text{sum}}$ pooling total attention mass; (3) **Cross-sample aggregation $\Omega$**: dataset-level mean $\Omega^{\text{avg}}$ versus selection frequency voting $\Omega^{\text{freq}}$. Systematic grid exploration reveals that key and sample aggregations exert negligible influence, whereas query token selection is paramount: scoring attention from output tokens to target regions $(\mathcal{Q}_s^{\text{out}}, \Phi^{\text{sum}}, \Omega^{\text{avg}})$ consistently isolates heads with the strongest causal impact, demonstrating that visual routing occurs during response generation rather than prompt ingestion.

**2. Inference-Time Causal Masking Protocol: Demonstrating Extreme Sparsity and Performance Collapse**

Spatial attention concentration alone cannot establish whether a head actively performs functional computation. The authors therefore deploy an inference-time causal masking protocol: heads are ranked by score $\bar{\Theta}_{l,h}$, and the top-$k$ heads have their attention outputs zeroed out during forward inference while tracking grounding accuracy ($\text{IoU} \ge 0.5$). Across 11 diverse open-source VLMs, VRHs exhibit extreme sparsity: in Qwen2.5-VL-7B (784 total heads), fewer than 15% receive scores above $10^{-3}$, and only 20 heads (about 2.6%) carry substantial weight. Masking merely these top-20 VRHs collapses RefCOCO accuracy from 86.2% to 7.5% (an absolute drop of 78.7 percentage points), whereas masking 20 random heads maintains 86.1% accuracy. This establishes that VRHs serve as the minimal causal unit for visual retrieval.

**3. Functional Specificity and Cross-Task Generalization: Mediating General Visual Reference Resolution**

The authors analyze whether VRHs are merely specialized for generating bounding box coordinates or embody general visual reference resolution. First, evaluating **Functional Specificity**, grounding errors under VRH masking are decomposed into parse failures (syntactically invalid outputs) and mislocations (syntactically valid coordinates localizing incorrect regions). Masking VRHs yields virtually zero parse failures while causing mislocation rates to soar, perfectly mirroring the "fluent-but-not-factual" failure mode of text retrieval heads. Second, evaluating **Cross-Task Generalization**, top-20 VRHs discovered on RefCOCO visual grounding are directly masked when evaluating seven diverse visual question answering benchmarks: attribute prediction (VAW), spatial reasoning (Spatial457, SpatialRGPT), fine-grained counting (CountBenchQA), general perception (CV-Bench, MMStar), and visual mathematics (MathVista). Consistent, substantial accuracy degradations emerge across all tasks (e.g., dropping 30–40 percentage points on Spatial457), proving that VRHs govern general multimodal reference resolution rather than coordinate prediction specifically.

**4. Architectural Transferability Across Shared LLM Backbones: Localizing a Universal Language Circuit**

Contemporary VLMs frequently pair distinct vision encoders (e.g., CLIP-ViT, SigLIP) and custom projectors with identical open-source LLM backbones (e.g., Qwen2.5-7B, Qwen3-8B, Llama-3-8B). The authors uncover that VRH index distributions across layers and heads are largely invariant across same-backbone models. Layer-head score heatmaps between Qwen2.5-VL-7B and InternVL3-8B (both built on Qwen2.5-7B) demonstrate high rank correlation and top-head overlap. Crucially, in cross-model masking experiments, applying the top-20 VRH indices discovered from Qwen2.5-VL-7B onto InternVL3-8B slashes its grounding accuracy from 93.6% down to 8.8%. In the Llama-3 pair, cross-masking VRHs from LLaVA-NeXT onto Magma-8B reduces grounding accuracy from 68.8% to 0.0%. This confirms that visual retrieval is implemented via an architecturally shared, reusable circuit rooted within the language backbone rather than an idiosyncratic multimodal projection.

### Loss & Training
While primarily an interpretability investigation, the authors validate the practical utility of VRHs by leveraging them for downstream policy steering via Direct Preference Optimization (DPO).
Specifically, the unmasked baseline VLM is treated as positive policy $\pi^{+}$, while the VLM with its top-20 VRHs masked serves as negative policy $\pi^{-}$. For sample $(I_s, q_s)$, the grounded response is sampled as chosen output $y_w \sim \pi^{+}(\cdot \mid I_s, q_s)$ and the mislocalized output as rejected response $y_l \sim \pi^{-}(\cdot \mid I_s, q_s)$. The base model is optimized via standard DPO loss:

$$\mathcal{L}_{\text{DPO}}(\pi_\theta; \pi_{\text{ref}}) = -\mathbb{E}_{(I_s, q_s, y_w, y_l)} \left[ \log \sigma \left( \beta \log \frac{\pi_\theta(y_w \mid I_s, q_s)}{\pi_{\text{ref}}(y_w \mid I_s, q_s)} - \beta \log \frac{\pi_\theta(y_l \mid I_s, q_s)}{\pi_{\text{ref}}(y_l \mid I_s, q_s)} \right) \right]$$

Trained on 6,000 paired examples from RefCOCO/+/g for 4 epochs (learning rate $2\times 10^{-7}$), VRH-guided negative sampling encourages the model to penalize the exact failure mode caused by absent retrieval heads, yielding a consistent average gain of 0.78 percentage points over standard grounding baselines.

## Key Experimental Results

### Main Results
The primary evaluation examines the causal impact of masking discovered VRHs across five visual grounding benchmarks (RefCOCO, RefCOCO+, RefCOCOg, Toloka, and RefSpatialBench) over four modern open-source VLMs. Grounding accuracy ($\text{IoU} \ge 0.5$) serves as the primary metric. Masking 20 random heads leaves performance largely intact, whereas masking the top-20 VRHs causes catastrophic failure across all model-benchmark combinations.

| Model | Benchmark | Unmasked Baseline ($k=0$) | Random Masking ($k=20$) | Top-20 VRH Masking ($k=20$) | Accuracy Gap ($\Delta$) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Qwen2.5-VL-7B | RefCOCO | 86.2% | 86.1% | 7.5% | -78.7% |
| Qwen2.5-VL-7B | RefCOCO+ | 78.5% | 78.3% | 7.5% | -71.0% |
| Qwen2.5-VL-7B | RefCOCOg | 82.8% | 82.5% | 9.2% | -73.6% |
| Qwen2.5-VL-7B | Toloka | 67.4% | 67.2% | 1.1% | -66.3% |
| Qwen2.5-VL-7B | RefSpatialBench | 43.0% | 36.0% | 0.0% | -43.0% |
| Qwen3-VL-8B | RefCOCO | 91.3% | 91.1% | 20.4% | -70.9% |
| Qwen3-VL-8B | RefCOCO+ | 84.2% | 83.8% | 17.0% | -67.2% |
| Qwen3-VL-8B | RefCOCOg | 87.7% | 87.3% | 23.5% | -64.2% |
| Qwen3-VL-8B | Toloka | 77.7% | 76.5% | 5.0% | -72.7% |
| Qwen3-VL-8B | RefSpatialBench | 47.0% | 46.0% | 6.0% | -41.0% |
| InternVL3-8B | RefCOCO | 93.6% | 92.5% | 8.8% | -84.8% |
| InternVL3-8B | RefCOCO+ | 86.8% | 86.0% | 8.0% | -78.8% |
| InternVL3-8B | RefCOCOg | 90.0% | 88.9% | 12.1% | -77.9% |
| InternVL3-8B | Toloka | 81.2% | 80.2% | 1.6% | -79.6% |
| InternVL3-8B | RefSpatialBench | 39.0% | 40.0% | 6.0% | -33.0% |
| InternVL3.5-8B | RefCOCO | 90.5% | 88.9% | 32.1% | -58.4% |
| InternVL3.5-8B | RefCOCO+ | 83.4% | 82.2% | 25.4% | -58.0% |
| InternVL3.5-8B | RefCOCOg | 86.8% | 85.7% | 32.1% | -54.7% |
| InternVL3.5-8B | Toloka | 67.0% | 61.3% | 10.3% | -56.7% |
| InternVL3.5-8B | RefSpatialBench | 44.0% | 34.0% | 5.0% | -39.0% |

Furthermore, tests on seven additional VLMs across various language backbones (Magma-8B, LLaVA-NeXT-8B, PaliGemma2-10B, DeepSeek-VL2-Small, InternVL2.5-8B, GLM-4.6V-Flash, Phi-4-Reasoning-Vision) show that masking top-20 VRHs slashes RefCOCO scores from 68.8%–93.0% down to 5.0%–21.4%, proving broad universality.

### Ablation Study
The ablation evaluations explore: (1) cross-task generalization across seven diverse VQA benchmarks when masking RefCOCO-detected VRHs; (2) cross-model transferability between same-backbone architectures; and (3) scoring function variations over query and aggregation options. The table below details task generalization performance for Qwen2.5-VL-7B and Qwen3-VL-8B:

| Model & Condition | VAW (Attr) | Spatial457 (Spatial) | SpatialRGPT (Grounded) | CV-Bench (Perception) | MMStar (General) | CountBench (Counting) | MathVista (Math) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Qwen2.5-VL-7B** | | | | | | | |
| Baseline ($k=0$) | 63.8% | 68.2% | 36.1% | 75.1% | 58.3% | 83.9% | 71.5% |
| Random Mask ($k=20$) | 63.7% | 67.2% | 39.5% | 71.9% | 56.8% | 84.1% | 72.0% |
| VRH Mask ($k=20$) | **40.5%** | **36.0%** | **21.8%** | **53.3%** | **47.9%** | **61.5%** | **61.7%** |
| Accuracy Drop ($\Delta$) | -23.3% | -32.2% | -14.3% | -21.8% | -10.4% | -22.4% | -9.8% |
| **Qwen3-VL-8B** | | | | | | | |
| Baseline ($k=0$) | 74.8% | 78.2% | 50.8% | 87.6% | 63.0% | 88.4% | 66.5% |
| Random Mask ($k=20$) | 74.3% | 76.4% | 46.2% | 87.1% | 63.3% | 89.6% | 69.4% |
| VRH Mask ($k=20$) | **51.0%** | **36.9%** | **22.9%** | **68.7%** | **47.7%** | **74.5%** | **43.0%** |
| Accuracy Drop ($\Delta$) | -23.8% | -41.3% | -27.9% | -18.9% | -15.3% | -13.9% | -23.5% |

In backbone transfer ablations between Magma-8B and LLaVA-NeXT-Llama3-8B, masking Magma's own VRHs drops its accuracy from 68.8% to 7.8%, while masking VRHs transferred from LLaVA-NeXT collapses it completely to 0.0% (compared to 64.0% for random masking), verifying the high cross-model transferability of backbone circuits.

### Key Findings
- **Output-token queries are essential for causal identification**: Ablations show scoring attention from input prompt tokens ($\mathcal{Q}_s^{\text{in}}$) identifies heads whose removal causes minor drops, whereas output prediction tokens ($\mathcal{Q}_s^{\text{out}}$) target heads with severe causal impact.
- **Extreme sample efficiency**: VRH detection is highly stable; as few as 5–10 annotated bounding box examples reliably recover the exact top-20 VRH set identified using 200 samples.
- **Independence from vision encoders**: Regardless of differences in image token resolution or visual encoders, models sharing an LLM backbone exhibit virtually identical VRH distributions, indicating that reference routing circuits reside natively in the language core.

## Highlights & Insights
- **Extends the mechanistic "retrieval head" paradigm to continuous vision**: Successfully establishes the causal-sparse-universal triad for natural image understanding, filling a foundational void in multimodal mechanistic interpretability.
- **Uncovers the architectural decoupling between grounding and formatting**: Proves that VRHs selectively execute visual evidence routing without corrupting grammatical syntax, offering mechanistic evidence for the origin of multimodal hallucinations.
- **Provides an actionable lever for efficient inference and preference tuning**: Demonstrates that VRHs can serve as targets for DPO alignment to suppress misgrounded hallucinations and provide principled guidance for visual KV cache pruning.

## Limitations & Future Work
- **Attention weights capture routing pathways rather than value transformations**: While attention weights pinpoint where visual evidence originates, they do not explain how information is transformed within Value projections or subsequent MLP layers. Future work could integrate activation patching or causal mediation analysis.
- **Limited to single-image static contexts**: The current empirical study focuses on single-image grounding and VQA; extending VRH analysis to multi-image contexts, interleaved documents, and long video streams represents an important avenue for investigation.

## Related Work & Insights
- **vs. Retrieval Heads (Wu et al., 2025)**: Retrieval Heads pioneers the concept in text-only LLMs; this work generalizes the mechanism to high-dimensional continuous visual inputs while demonstrating cross-task and cross-architecture transferability.
- **vs. OCR Heads (Baek et al., 2025) & VERA (Pei et al., 2026)**: Prior VLM retrieval heads focus exclusively on rendered textual documents; this paper tackles arbitrary natural imagery and geometric visual grounding.
- **vs. Localization Heads (Kang et al., 2025)**: Localization Heads relies purely on spatial entropy without verifying functional necessity; this paper establishes a unified scoring framework grounded in causal ablation validation.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Establishes the existence and causality of Visual Retrieval Heads in general VLMs for the first time.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across 11 VLMs, 8 LLM backbones, 5 grounding datasets, and 7 diverse reasoning benchmarks.
- Writing Quality: ⭐⭐⭐⭐⭐ Elegantly unified mathematical formulation, clear narrative progression, and compelling empirical validations.
- Value: ⭐⭐⭐⭐⭐ Offers crucial mechanistic insights for multimodal interpretability, hallucination mitigation, and KV cache compression.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] PCFBench: How Far Can Large Vision-Language Models Go in Physics-aware Photonic Inverse Design?](https://en.papernotes.org/NeurIPS2026/physics/pcfbench_how_far_can_large_vision_language_models_go_in_physics_aware_ph/)
- [\[NeurIPS 2026\] Neural-Visual Decoding via Cognitive-guided Adaptive Blurring and Information-Constrained Alignment](https://en.papernotes.org/NeurIPS2026/others/neuralvisual_decoding_via_cognitiveguided_adaptive_blurring_and_informationconst/)
- [\[NeurIPS 2026\] PaperScorer: How Predictable Is Paper Acceptance?](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/paperscorer_how_predictable_is_paper_acceptance/)
- [\[NeurIPS 2026\] Robust Multi-view Clustering against Imperfect Information](https://en.papernotes.org/NeurIPS2026/others/robust_multi-view_clustering_against_imperfect_information/)
- [\[NeurIPS 2026\] Task-Induced Riemannian Metrics for Vision Transformer Feature Spaces](https://en.papernotes.org/NeurIPS2026/model_compression/task-induced_riemannian_metrics_for_vision_transformer_feature_spaces/)

</div>

<!-- RELATED:END -->
