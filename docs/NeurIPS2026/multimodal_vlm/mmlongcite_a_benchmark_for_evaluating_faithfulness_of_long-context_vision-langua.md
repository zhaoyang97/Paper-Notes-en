---
title: >-
  [Paper Note] MMLongCite: A Benchmark for Evaluating Faithfulness of Long-Context Vision-Language Models
description: >-
  [NeurIPS 2026][Multimodal VLM][Long-Context VLM] MMLongCite is the first comprehensive benchmark evaluating the fine-grained citation faithfulness of long-context vision-language models (scaling from 16K to 128K tokens across 8 diverse datasets), demonstrating across 28 leading models that high answer correctness frequently decouples from citation faithfulness and collapses under spatial grid re-stitching (MMLongCite-HR).
tags:
  - "NeurIPS 2026"
  - "Multimodal VLM"
  - "Long-Context VLM"
  - "Multimodal Citation"
  - "Faithfulness Benchmark"
  - "Visual Grounding"
  - "Multimodal Hallucination"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/mmlongcite_a_benchmark_for_evaluating_faithfulness_of_long-context_vision-langua/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/mmlongcite_a_benchmark_for_evaluating_faithfulness_of_long-context_vision-langua/) for clean math rendering, diagrams, and cross-venue search.

# MMLongCite: A Benchmark for Evaluating Faithfulness of Long-Context Vision-Language Models

**Conference**: NeurIPS 2026  
**arXiv**: [2510.13276](https://arxiv.org/abs/2510.13276)  
**Code**: [https://github.com/bytedance/MMLongCite](https://github.com/bytedance/MMLongCite)  
**Area**: Multimodal Vision-Language Models  
**Keywords**: Long-Context VLM, Multimodal Citation, Faithfulness Benchmark, Visual Grounding, Multimodal Hallucination  
**Web**: [https://en.papernotes.org/NeurIPS2026/multimodal_vlm/mmlongcite_a_benchmark_for_evaluating_faithfulness_of_long-context_vision-langua/](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/mmlongcite_a_benchmark_for_evaluating_faithfulness_of_long-context_vision-langua/)  

## TL;DR
MMLongCite is the first comprehensive benchmark evaluating the fine-grained citation faithfulness of long-context vision-language models (scaling from 16K to 128K tokens across 8 diverse datasets), demonstrating across 28 leading models that high answer correctness frequently decouples from citation faithfulness and collapses under spatial grid re-stitching (MMLongCite-HR).

## Background & Motivation
The rapid progression of long-context vision-language models (LCVLMs) has pushed context windows from tens of thousands of tokens to millions, unlocking the ability to digest voluminous documents, heterogeneous image-text streams, and hour-scale video feeds. However, an expanded context window does not ensure effective or faithful utilization of the provided contextual evidence. A major bottleneck in real-world deployments is parametric override: when input contextual evidence conflicts with a model's internal parametric knowledge, the model frequently defaults to its internal priors, disregarding the context and generating unfaithful, hallucinated outputs. This vulnerability compromises user trust in mission-critical applications such as multi-page financial auditing, medical diagnostic reviews, and surveillance forensics.

To diagnose and enforce model faithfulness, requiring models to generate explicit citations tied to each claimed statement has emerged as a promising direction. Yet, existing multimodal attribution benchmarks suffer from three foundational weaknesses. First, their context lengths remain far too short (rarely exceeding 16K tokens), failing to genuinely challenge state-of-the-art LCVLMs. Second, their data sources are narrow and monolithic, largely restricted to academic PDF papers and neglecting natural imagery, dense slide decks, and temporal video contexts. Third, their task formats remain simplistic, focusing on basic extractive question-answering while failing to assess multi-hop cross-document reasoning amidst extensive background distractor noise.

To close these gaps, a standardized, scalable, and cross-modal benchmark is required to test both textual and fine-grained visual attribution. **The core idea is to formalize long-context multimodal faithfulness as an explicit statement-level citation task across 16K to 128K context tokens spanning image-only, interleaved image-text, and video-only modalities (MMLongCite), and to challenge spatial grounding via high-resolution composite grid stitching (MMLongCite-HR) while dissecting failure modes through attention-based evidence recall.**

## Method

### Overall Architecture
The evaluation framework of MMLongCite unifies "long-context multimodal sequence construction", "statement-level citation generation", and "leave-one-out automated LLM adjudication". Given a long multimodal context $\mathcal{D}$ (comprising discrete images, document pages, video frames, or interleaved text passages, where each element is indexed with a bracketed ID $[i]$) and a user prompt $\mathcal{Q}$, the model generates a response $\mathcal{R}$ consisting of $n$ distinct factual statements $\mathcal{S}=\{s_1, s_2, \dots, s_n\}$, where each statement is tagged with a set of citations $\mathcal{C}_i=\{c_{i,1}, c_{i,2}, \dots\}$. A strong LLM judge (GPT-5.2) then evaluates the response along two orthogonal dimensions: citation quality (precision and recall via factual entailment) and generation correctness.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Multimodal Long Context D<br/>(16K~128K: Image, Interleaved, Video)"] --> B["Proportional Truncation & Collision-Free Distractors<br/>Position-bias preservation & LLM filter"]
    B --> C["High-Resolution Grid Aggregation MMLongCite-HR<br/>4/16-image spatial re-stitching"]
    C --> D["LCVLM Statement-Level Generation<br/>Response statements with bracketed index citations"]
    D --> E["Dual-Axis Automated Evaluation<br/>GPT-5.2 Judge: Citation Quality + Correctness"]
    E --> F["Mechanistic Attribution & Error Taxonomy<br/>Attention Evidence Recall & 6-class diagnosis"]
```

### Key Designs

**1. Context Resampling with Position-Bias Preservation and Distractor Collision Filtering**

Naively assembling long contexts through random concatenation introduces positional artifacts or unintended semantic interference. For single-source long documents (LongDocURL, MMLongBench-Doc), the authors bypass original short truncations by returning to full raw document corpora, resizing them to target lengths $L_t$ using a proportional trimming strategy around evidence length $L_e$. By scaling original prefix $L_p$ and suffix $L_s$ symmetrically, the relative location of key evidence within the sequence is preserved:
$$L^{\prime}_{p} = (L_{t}-L_{e}) \times \frac{L_{p}}{L_{p}+L_{s}}, \quad L^{\prime}_{s} = (L_{t}-L_{e}) \times \frac{L_{s}}{L_{p}+L_{s}}$$
For multi-source datasets (SlideVQA, 2WikiMultiHopQA), extending sequences requires drawing distractors from external document collections. However, uncurated distractor sampling introduces "distractor collision"—where irrelevant images inadvertently offer alternative clues or contradict the ground truth. To eliminate this confounding factor, an open-source model (Qwen3.5-397B-A17B) audits every candidate distractor against the target query and answer, discarding any negative item that presents an alternate-evidence trap.

**2. Spatial Pixel-Space Stress Testing via MMLongCite-HR Grid Aggregation**

Standard multi-image benchmarks present inputs as discrete 1D sequences of independent images, where models simply index ordinal image positions. To evaluate fine-grained visual grounding within dense pixel layouts, MMLongCite-HR introduces a grid-stitching paradigm: the Easy setting merges every 4 images into a $1\text{K}\sim 2\text{K}$ resolution composite, while the Hard setting merges 16 images into a $2\text{K}\sim 4\text{K}$ layout. While preserving total visual resolution, this spatial re-organization fractures the 1D serialization of Vision Transformer patches—pushing spatially adjacent patches within a sub-image far apart in token sequence order. This forces models to implicitly segment dense composite views and disambiguate fine-grained visual evidence amidst severe spatial feature entanglement.

**3. Leave-One-Out Entailment Criteria for Citation Precision and Recall**

Rather than relying on superficial n-gram or keyword overlap, the benchmark measures citation fidelity via logical entailment assessed by an advanced adjudicator (GPT-5.2). Citation Recall (CR) measures whether the cited sources $C(s)$ fully entail statement $s$:
$$\text{CR} = \frac{1}{|S|}\sum_{s \in S} \mathbb{I}(f_{\text{eval}}(C(s), s) = \text{relevant})$$
Citation Precision (CP) tests the necessity of every individual citation $c$ using a leave-one-out formulation:
$$\text{CP} = \frac{\sum_{s \in S} \sum_{c \in C(s)} \mathbb{I}_{\text{necessary}}(c, s)}{|\mathcal{C}_{\text{total}}|}$$
Here $\mathbb{I}_{\text{necessary}}(c, s) = 1$ if and only if the full citation set $C(s)$ entails the statement ($f_{\text{eval}}(C(s), s) = \text{entailment}$) and removing the specific source $c$ breaks entailment ($f_{\text{eval}}(C(s) \setminus \{c\}, s) \neq \text{entailment}$). Superfluous citations are penalized, and overall citation faithfulness is summarized by the harmonic mean $F_1$.

**4. Attention-Based Evidence Recall and Fine-Grained Error Taxonomy**

To diagnose why models fail, the authors analyze generation attention weights against context images, defining Evidence Recall as the proportion of ground-truth evidence images captured within the top-10 most attended context images. This metric cleanly decouples "Failure to See" (inadequate attention allocation during retrieval) from "Failure to Use" (strong attention on correct evidence, but inability to synthesize the answer or cite the source). Furthermore, an expert-annotated taxonomy categorizes failure cases into 6 distinct modes: Comprehension Failure, Joint Failure, Citation Hallucination, Over-Citation, Citation Omission, and Format Error.

### Loss & Training
As an evaluation benchmark, MMLongCite requires no dedicated training loss. During evaluation of the 28 models, inference setups are systematically structured:
1. **Reasoning Paradigms**: Models are evaluated across both standard direct generation (non-thinking) and extended Chain-of-Thought (thinking) modes to study reasoning trade-offs.
2. **Standardized Prompting**: Models are prompted with unified constraints limiting citations to at most three bracketed indices per sentence (`[i]`), ensuring consistent format adherence across image, interleaved text-image, and video inputs.

## Key Experimental Results

### Main Benchmark Results
Evaluation across 28 leading LCVLMs (including proprietary frontrunners Gemini-3, Seed-2.0, and open-source models across Qwen2.5-VL, Qwen3-VL, Qwen3.5, MiMo-VL, and GLM-4.6V) reveals that top proprietary models consistently outperform open-source models in citation faithfulness, while open-source models suffer a severe gap between correctness and citation quality.

| Model / Category | Single-Source QA F1 / Cor | Multi-Source QA F1 / Cor | Visual Grounding F1 / Cor | Video Understanding F1 / Cor |
|------------------|---------------------------|--------------------------|---------------------------|------------------------------|
| **Gemini-3-Pro (think)** | **83.36** / 80.86 | **84.02** / **85.85** | 75.07 / **87.28** | **71.75** / **85.31** |
| Gemini-3-Flash (think) | 81.06 / **82.73** | 87.22 / 85.40 | **81.32** / 84.52 | 71.74 / 84.69 |
| Seed-2.0-Pro | 70.57 / 73.67 | 76.56 / 78.71 | - / - | 54.63 / 82.87 |
| Seed-1.6 | 62.86 / 63.67 | 75.89 / 78.00 | 71.29 / 72.84 | 64.79 / 80.16 |
| **Qwen3.5-122B-A10B** | 71.33 / 71.95 | 80.51 / 78.26 | 67.36 / 75.45 | 56.87 / 80.16 |
| Qwen3-VL-235B-A22B-Ins | 65.98 / 68.36 | 75.78 / 74.55 | 65.34 / 66.33 | 63.84 / 80.62 |
| Qwen3-VL-30B-A3B-Ins | 59.47 / 60.47 | 68.91 / 67.65 | 48.15 / 73.33 | 49.92 / 76.41 |
| Qwen2.5-VL-72B-Ins | 56.31 / 59.92 | 59.77 / 60.37 | 49.07 / 61.81 | 56.03 / 72.97 |
| Qwen2.5-VL-7B-Ins | 28.63 / 46.09 | 33.10 / 52.59 | 17.92 / 51.23 | 38.89 / 68.44 |
| Qwen2.5-VL-3B-Ins | 5.91 / 35.23 | 9.86 / 40.17 | 3.93 / 43.02 | 22.50 / 66.25 |
| GLM-4.6V (think) | 58.99 / 70.94 | 68.19 / 75.36 | 51.54 / 80.12 | 53.42 / 78.28 |
| MiMo-VL-7B-RL (think) | 39.20 / 61.64 | 48.57 / 67.83 | 44.29 / 55.95 | 28.60 / 73.44 |

### High-Resolution Grid Aggregation Ablation (MMLongCite-HR)
Testing models on dense composite stitched grids exposes severe fragility in visual grounding under spatial reorganizations:

| Model | LongDocURL Base F1 / Cor | LongDocURL Easy F1 / Cor | LongDocURL Hard F1 / Cor | 2Wiki Base F1 / Cor | 2Wiki Easy F1 / Cor | 2Wiki Hard F1 / Cor |
|-------|--------------------------|--------------------------|--------------------------|---------------------|---------------------|---------------------|
| Gemini-3-Pro | **87.07** / 85.78 | **84.68** / **85.31** | **63.78** / **70.31** | 76.68 / 83.12 | **78.17** / **83.75** | **76.77** / **85.47** |
| Qwen3-VL-30B-A3B-Ins | 57.44 / 63.12 | 26.41 / 59.53 | 30.41 / 55.00 | 59.36 / 61.72 | 19.04 / 54.84 | 33.78 / 56.09 |
| Qwen2.5-VL-72B-Ins | 56.87 / 65.00 | 33.72 / 61.25 | 20.70 / 54.84 | 42.20 / 42.34 | 20.41 / 40.00 | 20.39 / 36.41 |
| Qwen2.5-VL-7B-Ins | 25.69 / 49.06 | 15.19 / 50.00 | 12.81 / 45.62 | 21.18 / 41.25 | 11.25 / 38.44 | 13.22 / 38.91 |

### Key Findings
- **Correctness-Faithfulness Decoupling in Smaller Models**: Smaller models ($\le 7\text{B}$) exhibit a severe divergence between accuracy and attribution. Qwen2.5-VL-7B scores 51.23 in correctness on Visual Grounding, yet its citation $F_1$ drops to 17.92. These models frequently guess answers correctly using internal parametric memory while generating fabricated, hallucinated citations.
- **Thinking Mode Acts as a Double-Edged Sword**: Enabling explicit reasoning (CoT / think) consistently enhances answer correctness and citation precision, but induces a steep drop in citation recall (e.g., MiMo-VL-7B-RL and Kimi-VL-A3B). Deliberative reasoning makes models overly conservative, citing fewer supporting items; GLM-4.6V is a notable exception where both metrics improve due to specialized training recipes.
- **Spatial Grid Breakdown**: Stitching images into composite grids disrupts patch spatial locality in Vision Transformers. Open-source models suffer steep degradation (Qwen2.5-VL-72B drops from 42.20 to 20.39 on 2Wiki Hard), whereas Gemini-3-Pro maintains robust spatial disentanglement (76.77 on 2Wiki Hard).
- **Error Evolution Across Scales**: Analyzing 120 failure cases reveals that 7B models fail primarily from localization errors (Joint Failure 20.0%, Citation Hallucination 17.5%). Scaling to 72B drastically suppresses these retrieval errors, shifting 77.5% of total errors to Comprehension Failure (correct evidence localized, but failed cross-modal reasoning to derive the answer).

## Highlights & Insights
- **Standardizing Long Multimodal Faithfulness**: Extends attribution evaluation from text-only documents to heterogeneous multi-page PDFs, natural image haystacks, and video frame sequences up to 128K tokens.
- **MMLongCite-HR as a Novel Diagnostic Tool**: Uncovers that contemporary vision encoders struggle when multiple scenes are merged into dense composite canvases, highlighting architectural limitations in current 1D tokenized vision backbones.
- **Mechanistic Evidence for "Failure to Use"**: Demonstrates via attention heatmaps that models frequently attend strongly to ground-truth evidence images (high Evidence Recall) yet still output incorrect answers or fabricated citations, disproving the assumption that long-context failures stem solely from retrieval misses.

## Limitations & Future Work
- **Reliance on Automated Judges**: While GPT-5.2 achieves strong human alignment (Krippendorff's $\alpha > 0.83$, Spearman correlation $> 0.90$), automated judges may introduce minor domain-specific biases in complex visual nuances.
- **Sample Scale per Length Bin**: Due to stringent curation and human verification costs, sample counts in video bins are relatively small (40 instances per dataset-length slice).
- **Future Directions**: The authors plan MMLongCite v2, aiming for natively collected high-resolution visual inputs across broader real-world domains rather than synthetic grid stitching.

## Related Work & Comparison
- **vs MCiteBench (Hu et al., 2025)**: MCiteBench evaluates multimodal citations exclusively on academic papers within short contexts (< 16K); MMLongCite extends context lengths to 128K, incorporates natural images and videos, and tests multi-hop cross-source reasoning.
- **vs LongCite (Zhang et al., 2025) / L-CiteEval (Tang et al., 2025)**: Text-only long-context citation benchmarks that lack visual grounding and cannot evaluate dense spatial or video token distributions.
- **vs Visual Haystack (Wu et al., 2025) / MM-NIAH (Wang et al., 2024)**: Traditional needle-in-a-haystack benchmarks measure answer correctness alone; MMLongCite proves that correctness often arises from lucky guessing or parametric hallucination rather than genuine context grounding.

## Score
- Novelty: ⭐⭐⭐⭐⭐ First benchmark systematically targeting long-context multimodal citation faithfulness, featuring the novel MMLongCite-HR spatial grid stress test.
- Experimental Rigor: ⭐⭐⭐⭐⭐ Comprehensive benchmarking of 28 cutting-edge models up to 128K tokens, complete with mechanistic attention analysis and PhD human calibration.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous problem definition, cohesive narrative, and extensive ablation reporting.
- Value: ⭐⭐⭐⭐⭐ Critical diagnostic benchmark for mitigating hallucinations and building verifiable, trustworthy LCVLMs.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Training Long-Context Vision-Language Models Effectively with Generalization Beyond 128K Context](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/training_long-context_vision-language_models_effectivel/)
- [\[NeurIPS 2025\] MMLongBench: Benchmarking Long-Context Vision-Language Models Effectively and Thoroughly](../../NeurIPS2025/multimodal_vlm/mmlongbench_benchmarking_longcontext_visionlanguage_models_e.md)
- [\[NeurIPS 2026\] I Don’t Miss You, but I Do: Self-Explanation Faithfulness of Modality Missingness in Vision-Language Models](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/i_don_t_miss_you_but_i_do_self_explanation_faithfulness_of_modality/)
- [\[NeurIPS 2026\] VisualWorldBench: A Fine-Grained Multi-Task Benchmark for Evaluating Visual World Knowledge in MLLMs](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/visualworldbench_a_fine-grained_multi-task_benchmark_for_evaluating_visual_world/)
- [\[NeurIPS 2026\] ReToken: Improving Long-Context VLMs with Visual Retrieval Token](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/retoken_improving_long_context_vlms_with_visual_retrieval_token/)

</div>

<!-- RELATED:END -->
