---
title: >-
  [Paper Note] FineVision: Open Data Is All You Need
description: >-
  [NeurIPS 2026][multimodal_vlm][Multimodal Dataset] FineVision unifies 200+ open sources into a 24.3M-sample, 88.9M-turn instruction dataset with unified GUI action spaces and strict SSCD deduplication/decontamination, outperforming proprietary-mixed baselines.
tags:
  - NeurIPS 2026
  - multimodal_vlm
  - Multimodal Dataset
  - Data Curation
  - Vision-Language Models
date: 2026-10-26
content_hash: b540fd8786dcf1d0
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/finevision_open_data_is_all_you_need/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/finevision_open_data_is_all_you_need/) for clean math rendering, diagrams, and cross-venue search.

# FineVision: Open Data Is All You Need

**Conference**: NeurIPS 2026  
**arXiv**: [2510.17269](https://arxiv.org/abs/2510.17269)  
**Code**: [https://github.com/huggingface/large-scale-image-deduplication](https://github.com/huggingface/large-scale-image-deduplication)  
**Area**: Multimodal VLM  
**Keywords**: Multimodal Dataset, Data Curation, Decontamination, GUI Action Space, Vision-Language Models  
**Web**: [https://en.papernotes.org/NeurIPS2026/multimodal_vlm/finevision_open_data_is_all_you_need/](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/finevision_open_data_is_all_you_need/)  

## TL;DR
FineVision curates and unifies over 200 public multimodal sources into an open 24.3M-sample, 88.9M-turn instruction dataset with a standardized GUI action space and rigorous SSCD-based decontamination, consistently outperforming existing open-data mixtures across 11 standard benchmarks.

## Background & Motivation
The rapid advancement of vision-language models (VLMs) is fundamentally powered by scaling model parameters alongside expansive training mixtures. However, the open-source research ecosystem faces a structural disadvantage: while frontier proprietary models are trained on massive, tightly curated internal corpora, open alternatives must assemble fragments from hundreds of disparate, specialized, and often contaminated academic releases. Earlier open aggregation efforts, including The Cauldron, Cambrian-7M, and LLaVA-OneVision, demonstrated the value of multi-source pooling, but they fell short in overall scale, conversational schema uniformity, action space alignment for agentic tasks, and conceptual balance.

The core tension is that simply concatenating hundreds of heterogeneous datasets introduces corrupted media, incompatible supervision formats, and severe benchmark contamination. Meanwhile, relying exclusively on synthetic data generated via proprietary black-box APIs introduces licensing bottlenecks, domain hallucination, and cultural imbalances. The open community urgently requires a principled, transparent, and reproducible data curation engineering pipeline that extracts genuine supervision signals while rigorously eliminating noise, duplicates, and test-set leakage.

This paper tackles the challenge by introducing a scalable semi-automated, human-in-the-loop curation workflow. Automation handles high-throughput ingestion and schema conversion, while human reviewers audit annotation mappings, inspect sample outputs for fidelity, and verify agentic trajectory execution. The pipeline is coupled with Self-Supervised Copy Detection (SSCD) for intra-source deduplication and decontamination against 66 downstream evaluation benchmarks. **Core idea: by combining agent-assisted automation with human-in-the-loop quality checkpoints and self-supervised copy detection, FineVision unifies over 200 open sources into a 24.3M-sample corpus with superior conceptual balance and unified action spaces, proving that rigorously curated open data is all you need to surpass complex proprietary mixtures.**

## Method

### Overall Architecture
The FineVision curation workflow comprises five sequential stages: ingestion from heterogeneous sources (Hugging Face Hub, cloud repositories, code repos, and direct web links); semi-automated conversational schema mapping; multimodal data hygiene and standardization; dual-stage SSCD-based deduplication and test-set decontamination; and multi-axis quality profiling using LLM/VLM-as-a-judge.

Targeted human checkpoints are embedded across the entire pipeline—specifically reviewing mapping designs, signing off conversion scripts, spot-checking post-conversion samples, and verifying executable fidelity for GUI trajectories—to enforce strict quality, alignment, and safety.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["200+ Raw Heterogeneous Multimodal Sources<br/>(HF Hub / GDrive / GitHub / Web)"] --> B["Stage 1: Human-in-the-Loop Schema Unification<br/>Claude-assisted mapping + human review"]
    B --> C["Stage 2: Multimodal Hygiene & Cleaning<br/>RGB format checks + text sanitization"]
    C --> D["Stage 3: SSCD Global Deduplication & Decontamination<br/>Intra-dataset clustering + 66-benchmark filtering"]
    D --> E["Stage 4: Unified GUI Action Space Mapping<br/>Normalized signatures & coordinates in [0, 1]"]
    E --> F["Stage 5: LLM/VLM Four-Axis Quality Profiling<br/>Formatting, Relevance, Dependency, Correspondence"]
    F --> G["Final FineVision Corpus<br/>(185 subsets / 24.3M samples / 88.9M turns)"]
```

### Key Designs

**1. Human-in-the-Loop Conversational Schema Unification: Bridging Heterogeneous Supervision and Expressive Diversity**

Raw data sources span diverse annotation paradigms, including simple image-caption pairs, multi-page document QA with chain-of-thought derivations, and bounding-box spatial grounding. To prevent schema loss or rigid prompting templates, the authors deployed Claude as an agent to systematically execute deep annotation parsing, mapping strategy design, script implementation, and automated validation. Human reviewers audited the resulting mapping plans and spot-checked generated samples to ensure faithful consumption of source annotations without dropping critical intermediate steps or rationale fields.

All datasets are standardized into a canonical sample representation:
$$\texttt{sample} = \{\texttt{images},\, \texttt{texts},\, \texttt{source},\, \texttt{metadata}\}$$
where $\texttt{texts}$ consists of alternating user and assistant turns. Six specialized conversion strategies were designed: Visual QA aggregates multiple questions on the same image into coherent multi-turn dialogues; Captioning wraps ground truth into randomized conversational prompts; Grounding converts bounding boxes into natural language descriptions while retaining normalized coordinates $(c_x, c_y, w, h)$ in metadata; Document Understanding structures multi-page image lists with interleaved reasoning; and Classification converts discrete labels into explanatory QA pairs.

**2. Industrial-Scale Multimodal Data Hygiene: Eliminating Corrupted Media and Degenerate Text**

Aggregating raw web and academic datasets exposes pipelines to corrupted files, zero-byte artifacts, and malformed text. For image processing, robust decoding backends automatically drop undecodable or corrupted images, correct orientations via EXIF metadata, enforce RGB conversion, and clamp the longest dimension to 2048 pixels while strictly preserving the aspect ratio.

For text normalization, the pipeline enforces UTF-8 encoding, strips unprintable control characters, standardizes punctuation and quotes, and purges base64 blobs. Repetitive characters and punctuation (e.g., collapsing consecutive exclamation marks) are collapsed, and degenerate turns containing empty or single-character loops are completely removed. Single turns are restricted to a combined maximum of 8,192 tokens to ensure sequence-packing numerical stability during instruction tuning.

**3. Dual-Stage SSCD Deduplication and Benchmark Decontamination: Preventing Inflation from Data Leakage**

Traditional perceptual hashes fail under subtle cropping, rotation, or compression variations. FineVision employs a self-supervised copy detection (SSCD) model trained with entropy regularization, ensuring that image embeddings uniformly occupy the unit hypersphere and make cosine distance comparisons reliable.

The hygiene workflow operates across two levels: intra-dataset deduplication clusters near-identical images to merge redundant samples into cohesive multi-turn dialogues or unified subsets (e.g., merging three fragmented online versions of AI2D into $\texttt{ai2d\_merged}$); and test-set decontamination computes embeddings across all test splits of 66 evaluation benchmarks from the lmms-eval framework. A conservative cosine similarity threshold is enforced:
$$\tau = 0.95$$
Training images satisfying $\cos(\mathbf{e}_{\text{train}}, \mathbf{e}_{\text{test}}) \ge \tau$ are flagged. FineVision exhibits an exceptionally low raw contamination rate of 1.02% (compared to 2.15%–3.05% in baseline open collections).

**4. Unified Cross-Platform GUI Action Space: Standardizing Agentic Grounding Representations**

To equip VLMs with actionable computer-use capabilities across desktop, mobile, and web environments, FineVision addresses the fragmentation of action signatures and coordinate systems across GUI datasets (such as OS-Atlas and Aguvis). A specialized parsing and transformation module normalizes arbitrary function calls into a strongly typed action schema.

All interaction coordinates are mapped to resolution-agnostic floating-point values in $[0, 1]$. The unified action space defines shared core actions (e.g., $\texttt{click}(x, y)$, $\texttt{type}(\text{text})$, $\texttt{navigate\_back}()$, $\texttt{drag}(\text{from}, \text{to})$), desktop-specific operations ($\texttt{move\_mouse}$, $\texttt{double\_click}$, $\texttt{right\_click}$, $\texttt{press}$, $\texttt{scroll}$), mobile gestures ($\texttt{long\_press}$, $\texttt{swipe}$), and terminal completion tokens ($\texttt{final\_answer}$, $\texttt{wait}$), providing coherent grounding supervision across heterogeneous UI environments.

**5. Visual Diversity Spectrum Analysis and Four-Axis Turn Profiling: Quantifying Conceptual Balance**

To move beyond crude sample counts, FineVision evaluates visual diversity via the covariance eigenvalue spectrum of SSCD embeddings. Given normalized eigenvalues $p_i = \lambda_i / \sum_j \lambda_j$, conceptual breadth is quantified via Effective Rank (equivalent to the Vendi Score):
$$r_{\text{eff}} = \exp\left(-\sum_i p_i \log p_i\right)$$
while dimensional uniformity is measured by the Participation Ratio:
$$\text{PR} = \frac{\left(\sum_i \lambda_i\right)^2}{\sum_i \lambda_i^2}$$
Additionally, Qwen3-32B and Qwen2.5VL-32B-Instruct (hosted locally via vLLM) assess every turn on a 1–5 scale across Formatting, Relevance, Visual Dependency, and Image-Question Correspondence, providing granular metadata for analysis and mixture reweighting.

### Loss & Training
All empirical evaluations train a 460M-parameter SmolVLM architecture (combining a SmolLM2-360M-Instruct language backbone with a SigLIP2-Base-512 vision encoder) using the nanoVLM framework:
- Models are trained using a single-stage instruction tuning schedule for 20,000 steps;
- Effective batch size is set to 512 with sequence packing up to 8,192 tokens, covering more than one effective epoch across the full FineVision dataset;
- Optimization is performed across 32 NVIDIA H100 GPUs (approximately 20 wall-clock hours) using standard autoregressive cross-entropy loss.

## Key Experimental Results

### Main Results
Across a comprehensive evaluation suite of 11 established benchmarks (AI2D, ChartQA, DocVQA, InfoVQA, MME, MMMU, ScienceQA, MMStar, OCRBench, TextVQA, and SEED-Bench), the model trained on FineVision significantly outperforms all open-data baselines:

| Dataset | Images (M) | Samples (M) | Turns (M) | Answer Tokens (B) | Eff. Rank ($r_{\text{eff}}$) | Part. Ratio ($\text{PR}$) | 11-Bench Avg. Acc. (%) |
|---|---|---|---|---|---|---|---|
| The Cauldron | 2.0 | 1.8 | 27.8 | 0.3 | 324.05 | 129.22 | 38.9 |
| LLaVA-OneVision | 2.5 | 3.9 | 9.1 | 1.0 | 267.89 | 87.05 | 35.9 |
| Cambrian-7M | 5.4 | 7.1 | 12.2 | 0.8 | **359.73** | 152.70 | 44.6 |
| **FineVision (Ours)** | **17.3** | **24.3** | **88.9** | **9.5** | 359.22 | **182.52** | **49.6** |

The impact of test-set decontamination across datasets highlights FineVision's authentic generalization gains:

| Dataset / Benchmark Split | Original Avg. (%) | Decontaminated Avg. (%) | Performance Drop (pp) | Contamination Rate (%) |
|---|---|---|---|---|
| The Cauldron | 38.9 | 36.1 | -2.8 | 3.05% |
| LLaVA-OneVision | 35.9 | 33.2 | -2.7 | 2.15% |
| Cambrian-7M | 44.6 | 40.9 | -3.7 | 2.29% |
| **FineVision (Ours)** | **49.6** | **48.0** | **-1.6** | **1.02%** |

### Ablation Study: GUI Agent Capabilities
Evaluating base zero-shot models and single-epoch fine-tuned models on the challenging ScreenSpot-Pro and ScreenSpot-V2 benchmarks reveals substantial gains from FineVision's agentic subsets:

| Architecture | Model Parameters | ScreenSpot-Pro (Base) | ScreenSpot-Pro (FineTuned) | ScreenSpot-V2 (Base) | ScreenSpot-V2 (FineTuned) |
|---|---|---|---|---|---|
| Smol-2B | 2.2B | 0.00 | **0.07** | 0.00 | 0.41 |
| Smol-0.5B | 460M | 0.00 | 0.01 | 0.00 | 0.24 |
| **FV-0.5B (FineVision)** | 460M | 0.00 | 0.06 | **0.20** | **0.48** |

### Key Findings
- **Participation Ratio drives generalization**: While FineVision and Cambrian-7M show comparable effective rank (359.22 vs 359.73), FineVision achieves a substantially higher participation ratio (182.52 vs 152.70). This balanced coverage across visual concepts explains why FineVision outperforms Cambrian-7M by +5.0 pp in average downstream accuracy.
- **Robustness under decontamination**: Retraining models on decontaminated subsets causes baseline scores to drop sharply by 2.7–3.7 percentage points, whereas FineVision drops by only 1.6 pp. This confirms that FineVision's performance lead reflects genuine reasoning capacity rather than benchmark leakage.
- **Emergent GUI proficiency in lightweight models**: On ScreenSpot-V2, base FV-0.5B attains 0.20 zero-shot accuracy when standard baselines score 0.00. Following single-epoch fine-tuning, FV-0.5B reaches 0.48, outperforming the 4x larger Smol-2B baseline (0.41).
- **Pitfalls of naive prompt-based filtering**: Ablations on threshold filtering with LLM-as-a-judge scores reveal that pruning subsets based on prompt ratings consistently degrades downstream benchmark accuracy. Preserving data breadth and natural diversity proves superior to aggressive heuristic truncation.

## Highlights & Insights
- **New scale benchmark for open multimodal instruction data**: FineVision scales open, transparent multimodal instruction tuning to 24.3M samples, 88.9M turns, and 9.5B answer tokens, establishing a reproducible foundation for open VLM development.
- **Principled dual-stage SSCD contamination audit**: Replacing fragile string or perceptual hashing with self-supervised copy detection enables robust, semantic-aware image deduplication and test-set decontamination across 66 benchmark splits.
- **Unified cross-domain GUI action ontology**: Developing a normalized, resolution-independent action schema unifies disparate mobile, desktop, and web agent trajectories into a coherent supervision format.

## Limitations & Future Work
- **Constrained ultra-long context and multi-image reasoning**: While multi-page documents are supported, the 8,192-token turn threshold restricts complex reasoning across dozens of high-resolution images or entire book-length contexts.
- **Absence of video-temporal modalities**: The 185 subsets focus strictly on static image grounding, leaving video understanding and dynamic temporal interaction for future iterations.
- **Unstandardized execution-level GUI evaluation**: Current GUI benchmarks prioritize static element coordinate grounding over multi-step interactive execution within live sandbox environments.

## Related Work & Insights
- **vs The Cauldron / Cambrian-7M**: Previous collections aggregated datasets using heuristic templates. FineVision introduces agent-assisted parsing with human auditing, yielding vastly superior scale (24.3M vs 1.8M/7.1M) and higher participation ratios.
- **vs LLaVA-OneVision**: While LLaVA-OneVision explored multi-image and video mixtures, its static document and OCR cleaning lacked unified decontamination, allowing FineVision to achieve a +13.8 pp margin on core vision-language benchmarks.
- **vs OS-Atlas / Aguvis**: These works pioneered GUI-specific collections with custom environments. FineVision incorporates their trajectories into a standardized, resolution-agnostic action space, enabling unified multi-task training alongside general VQA and reasoning.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Introduces a unified cross-platform action schema, dual-stage SSCD hygiene, and a comprehensive human-in-the-loop curation workflow.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across 11 general benchmarks, decontamination retrainings, GUI grounding benchmarks, and diversity spectrum analyses.
- Writing Quality: ⭐⭐⭐⭐⭐ Well-structured, transparently detailing pipeline engineering choices, failure modes, and negative filtering findings.
- Value: ⭐⭐⭐⭐⭐ Provides an invaluable open-source asset (corpus, curation tools, and benchmark embeddings) to democratize frontier multimodal model training.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Fusion or Confusion? Multimodal Complexity Is Not All You Need](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/fusion_or_confusion_multimodal_complexity_is_not_all_you_need/)
- [\[CVPR 2026\] Foundation Encoders Are All You Need for Preference-Aware Personalization](../../CVPR2026/multimodal_vlm/foundation_encoders_are_all_you_need_for_preference-aware_personalization.md)
- [\[ICCV 2025\] Oasis: One Image is All You Need for Multimodal Instruction Data Synthesis](../../ICCV2025/multimodal_vlm/oasis_one_image_is_all_you_need_for_multimodal_instruction_data_synthesis.md)
- [\[CVPR 2025\] Distraction is All You Need for Multimodal Large Language Model Jailbreaking](../../CVPR2025/multimodal_vlm/distraction_is_all_you_need_for_multimodal_large_language_model_jailbreaking.md)
- [\[NeurIPS 2026\] I Don’t Miss You, but I Do: Self-Explanation Faithfulness of Modality Missingness in Vision-Language Models](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/i_don_t_miss_you_but_i_do_self_explanation_faithfulness_of_modality/)

</div>

<!-- RELATED:END -->
