---
title: >-
  [Paper Note] MDPBench: A Benchmark for Multilingual Document Parsing in Real-World Scenarios
description: >-
  [NeurIPS 2026][LLM (Other)][Multilingual Document Parsing] The first benchmark for multilingual digital and photographed document parsing across 17 languages and 3,400 images, exposing severe performance collapse in open-source parsers on non-Latin scripts and physical capture degradations.
tags:
  - NeurIPS 2026
  - LLM (Other)
  - Multilingual Document Parsing
  - Photographed Documents
  - Benchmark
date: 2026-10-30
content_hash: aaaafb644a7b4c44
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/mdpbench_a_benchmark_for_multilingual_document_parsing_in_real_world_scenar/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/mdpbench_a_benchmark_for_multilingual_document_parsing_in_real_world_scenar/) for clean math rendering, diagrams, and cross-venue search.

# MDPBench: A Benchmark for Multilingual Document Parsing in Real-World Scenarios

**Conference**: NeurIPS 2026  
**arXiv**: [2603.28130](https://arxiv.org/abs/2603.28130)  
**Code**: [https://github.com/Yuliang-Liu/MultimodalOCR](https://github.com/Yuliang-Liu/MultimodalOCR)  
**Area**: Multimodal VLM  
**Keywords**: Multilingual Document Parsing, Photographed Documents, Document Benchmark, Multimodal Large Language Models, Robustness Evaluation  
**Web**: [https://en.papernotes.org/NeurIPS2026/multimodal_vlm/mdpbench_a_benchmark_for_multilingual_document_parsing_in_real_world_scenar/](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/mdpbench_a_benchmark_for_multilingual_document_parsing_in_real_world_scenar/)  

## TL;DR

MDPBench establishes the first comprehensive benchmark evaluating document parsing across both clean digital-born and physically degraded photographed documents in 17 languages with 3,400 rigorously annotated images, demonstrating a severe performance collapse in open-source parsers on non-Latin scripts and real-world photographic distortions.

## Background & Motivation

Document parsing bridges the gap between raw visual information and machine-readable structured text, serving as an foundational pillar for constructing high-fidelity pre-training corpora for large language models (LLMs). While recent benchmarks such as OmniDocBench and olmOCR-Bench have spurred significant advancements across general-purpose vision-language models and specialized two-stage parsing pipelines, they remain predominantly confined to clean, digital-born, and standardized documents in a handful of high-resource languages such as English and Chinese. This structural limitation causes existing parsing architectures to develop strong inductive biases toward standardized digital inputs.

In real-world deployment scenarios, a substantial portion of critical human knowledge exists strictly in photographed physical form—including historical archives, administrative receipts, textbooks, and handwritten notes—frequently without any native digital counterparts. Concurrently, global knowledge is intrinsically multilingual; restricting parsing capabilities to dominant languages introduces severe representational disparity. Prior evaluation suites lack representation across non-Latin writing systems (such as Arabic, Devanagari, and Thai scripts) and overlook pervasive physical capturing artifacts like 3D warping, surface wrinkles, lighting variations, moiré patterns, and cluttered background distractors.

To eliminate this systemic blind spot in multilingual and in-the-wild document parsing, researchers from Huazhong University of Science and Technology and Kingsoft Office established a standardized evaluation suite. **Core idea: construct MDPBench, the first multilingual document parsing benchmark spanning 17 languages and 3,400 document images across digital and photographed conditions, supported by an expert-model consensus labeling, two-stage manual correction, and independent verification pipeline with page-level aggregation metrics and leakage-proof public/private evaluation splits.**

## Method

### Overall Architecture

MDPBench is built upon three core design tenets: diversity, realism, and reliability. The benchmark collects 850 digital-born document pages across 17 representative languages from globally accessible public repositories, and maps them into 2,550 photographed images captured across indoor and outdoor environments under controlled physical degradations. The resulting 3,400 document images encompass diverse layout structures, including plain running text, complex inline/display formulas, wireless multi-span tables, and figures. Addressing the prohibitive manual annotation cost and high error rates of non-Latin scripts, the framework executes a three-phase annotation protocol: expert-model consensus initialization, standardized manual correction, and independent human verification, coupled with a page-level metric aggregation strategy.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400, 'subGraphTitleMargin': {'top': 8, 'bottom': 16}}}}%%
flowchart TD
    subgraph S1["Dataset Construction & Degradation Simulation"]
        direction TB
        A["Multilingual Digital Document Collection<br/>17 Languages / 850 Diverse Layout Pages"] --> B["Photographed Degradation Simulation<br/>Physical Warping / In-the-wild Lighting / Angles"]
    end
    subgraph S2["Multi-Stage Collaborative Annotation Pipeline"]
        direction TB
        B --> C["Expert Model Consensus Labeling<br/>Layout Selection + Element Voting + Gemini Arbitration"]
        C --> D["Two-Stage Manual Correction & Verification<br/>Reading Order Fix + Element Refinement + QA Loop"]
    end
    subgraph S3["Evaluation Aggregation & Benchmark Splits"]
        direction TB
        D --> E["Page-Level Multi-Task Metric Aggregation<br/>Text NED + Formula CDM + Table TEDS"]
        E --> F["Public/Private Benchmark Partitioning<br/>2,720 Public Benchmark / 680 Private Blind Test"]
    end
```

### Key Designs

**1. Photographed Degradation Simulation: Synthesizing Realistic Capture Spaces**  
Document parsing models that perform near-optimally on scanned PDF pages frequently fail in real-world mobile capture and field office deployment. To reproduce the physical degradation distribution encountered in the wild, MDPBench prints all 850 digital pages onto physical paper or displays them on monitors, capturing three distinct photographic images per document across indoor and outdoor scenes (2 indoor and 1 outdoor, yielding 2,550 photographed samples). The collection incorporates five systematic environmental variations: physical deformations (inward curvature, outward bowing, irregular folds, and crumpled paper); varied camera viewing angles (left, right, top-down, and oblique perspective tilts); complex optical degradations (deep outdoor shadows, non-uniform glare, fluorescent highlights, motion blur, and screen-rephotograph moiré patterns); and background texture clutter (office desks, patterned wood floors, and extraneous printed text).

**2. Expert Model Consensus Labeling: Multi-Model Voting with Frontier Arbitration**  
Non-Latin scripts (e.g., Arabic, Hindi Devanagari, Thai) present substantial annotation barriers, where single-model auto-annotation frequently yields hallucinated or missing characters. MDPBench establishes a collaborative model-driven bootstrapping protocol. First, dots.ocr and PaddleOCR-VL perform layout detection on digital documents, and human annotators select the candidate exhibiting fewer missed and false bounding boxes. Second, detected text, table, and formula blocks are cropped into isolated element-level patches and dispatched to three distinct vision-language architectures: PaddleOCR-VL, dots.ocr, and Qwen3-VL. Exploiting the statistical property that correct transcriptions are unique and consistent while parsing errors are diverse and randomized, the system measures pairwise similarities across model outputs, assigning the prediction with the highest average similarity as the initial ground-truth label. For text and mathematical formulas, similarity is evaluated via $1 - \text{NED}$; for tables, Tree Edit Distance-based Similarity ($\text{TEDS}$) is employed:
$$\text{TEDS}(T_p, T_g) = 1 - \frac{\text{TED}(T_p, T_g)}{\max(|T_p|, |T_g|)}$$
When the maximum average similarity drops below 0.7, signaling high model divergence in difficult regions, the pipeline automatically routes the element to the commercial state-of-the-art Gemini-3-Pro for authoritative arbitration and fallback labeling.

**3. Two-Stage Manual Correction & Verification: Quality Assurance and Reading Order Auditing**  
Following automated consensus generation, all candidate annotations enter a standardized human quality-control pipeline. Annotators initially undergo training on benchmark-specific rules concerning script ligatures and semantic boundary definitions. During the primary manual correction phase, annotators inspect bounding box coordinates, rectify misclassified element categories (e.g., body text mislabeled as heading, formula mislabeled as image), and verify reading order across multi-column layouts to ensure natural human logical progression. In the secondary correction phase, annotators inspect individual character-level transcriptions. Every refined document is subsequently delivered to an independent reviewer for double-blind verification; compliant files are approved as "Passed", while samples containing misplaced reading order, dropped diacritics, or misaligned coordinates are marked "Failed" with diagnostic feedback and returned for mandatory revision.

**4. Page-Level Multi-Task Metric Aggregation: Neutralizing Cross-Lingual Content Bias**  
Standard parsing evaluation suites like OmniDocBench compute macroscopic element-level metric averages across an entire corpus before averaging modality scores. However, multilingual documents exhibit severe layout and element distribution disparities (e.g., English computer science preprints contain dozens of complex equations, whereas Hindi or Thai news articles rarely contain mathematical expressions). Under a global element-level regime, an entire language's score would be disproportionately skewed by a handful of isolated formula or table errors. MDPBench introduces page-level metric aggregation: element metrics (text, table, formula) are computed within each individual page and averaged into a single page score, followed by cross-page and cross-language averaging. Text and reading order utilize Normalized Edit Distance (NED):
$$\text{Score}_{\text{text}} = 1 - \frac{\text{Levenshtein}(P, G)}{\max(|P|, |G|)}$$
Formula recognition utilizes CDM to prevent penalizing syntactically valid LaTeX alternatives, and tables are scored via TEDS. Furthermore, to eliminate benchmark overfitting and contamination, the dataset is cleanly partitioned into a 2,720-image public development benchmark and a 680-image undisclosed private evaluation set accessible only via the official submission portal.

## Key Experimental Results

### Main Results

The authors comprehensively benchmarked leading proprietary general-purpose VLMs, open-weight specialized VLMs, and conventional multi-stage pipeline tools on the full MDPBench test suite across 9 Latin and 8 non-Latin languages. All models were evaluated zero-shot without prior conditioning on the input language or capture modality.

| Model Category | Model Name | Overall | Digit. | Photo. | Latin Avg. | Non-Latin Avg. | Private Set |
|---|---|---|---|---|---|---|---|
| General VLM (Closed) | Gemini-3-pro-preview | **86.4** | **90.4** | **85.1** | **88.4** | **84.1** | **89.8** |
| General VLM (Closed) | kimi-K2.5 | 77.5 | 85.0 | 75.0 | 81.6 | 72.9 | 81.2 |
| General VLM (Closed) | Doubao-2.0-pro | 74.2 | 78.9 | 72.8 | 75.7 | 72.5 | 79.5 |
| General VLM (Closed) | Claude-Sonnet-4.6 | 73.1 | 85.0 | 69.3 | 79.2 | 66.2 | 77.6 |
| General VLM (Closed) | ChatGPT-5.2-2025-12-11 | 68.6 | 85.6 | 63.0 | 75.2 | 61.1 | 74.0 |
| General VLM (Open) | Qwen3-VL-Instruct-8B | 68.3 | 78.4 | 65.0 | 73.6 | 62.5 | 70.8 |
| General VLM (Open) | Qwen3.5-Instruct-9B | 65.7 | 74.8 | 62.7 | 72.5 | 58.2 | 68.9 |
| General VLM (Open) | InternVL-3.5-8B | 42.7 | 59.7 | 37.0 | 53.4 | 30.6 | 45.3 |
| Specialized VLM (Open) | dots.mocr | 80.5 | 90.5 | 77.2 | 81.7 | 79.2 | 82.8 |
| Specialized VLM (Open) | PaddleOCR-VL-1.5 | 78.3 | 87.4 | 75.2 | 81.2 | 74.9 | 80.7 |
| Specialized VLM (Open) | dots.ocr | 76.5 | 88.8 | 72.3 | 79.1 | 73.5 | 79.7 |
| Specialized VLM (Open) | olmOCR2 | 70.4 | 79.9 | 67.2 | 76.7 | 63.3 | 76.1 |
| Specialized VLM (Open) | PaddleOCR-VL | 69.6 | 87.6 | 63.6 | 72.1 | 66.7 | 70.9 |
| Specialized VLM (Open) | HunyuanOCR | 68.3 | 80.2 | 64.3 | 72.4 | 63.7 | 68.6 |
| Specialized VLM (Open) | GLM-OCR | 67.3 | 77.9 | 63.7 | 78.7 | 54.3 | 68.8 |
| Specialized VLM (Open) | MonkeyOCRv1.5 | 65.0 | 84.3 | 58.6 | 67.4 | 62.4 | 69.0 |
| Specialized VLM (Open) | Nanonets-ocr2-3B | 64.2 | 79.2 | 59.3 | 71.4 | 56.2 | 67.6 |
| Specialized VLM (Open) | DeepSeek-OCR | 51.8 | 80.7 | 42.2 | 54.5 | 48.9 | 54.5 |
| Specialized VLM (Open) | MinerU-2.5-VLM | 46.3 | 61.9 | 40.8 | 63.0 | 27.4 | 48.7 |
| Traditional Pipeline | PP-StructureV3 | 45.4 | 56.2 | 41.7 | 59.8 | 28.9 | 49.6 |
| Traditional Pipeline | MinerU-2.5-pipeline | 33.5 | 57.6 | 25.4 | 46.5 | 18.7 | 36.2 |

### Component-Level & Degradation Ablation

The following table isolates component-level evaluations across isolated text block edit distance (Text Edit $\downarrow$), mathematical formula recognition (Formula CDM $\uparrow$), complex table parsing (Table TEDS $\uparrow$), and multilingual layout bounding box detection (Layout PageIoU $\uparrow$):

| Evaluation Dimension & Metric | Gemini-3-pro-preview | dots.mocr | PaddleOCR-VL-1.5 | Qwen3-VL-Instruct-8B | PP-StructureV3 |
|---|---|---|---|---|---|
| Text Edit: English (EN) $\downarrow$ | 0.041 | 0.022 | **0.019** | 0.135 | 0.279 |
| Text Edit: German (DE) $\downarrow$ | 0.026 | **0.003** | **0.003** | 0.126 | 0.288 |
| Text Edit: Arabic (AR) $\downarrow$ | **0.040** | 0.059 | 0.262 | 0.412 | 0.975 |
| Text Edit: Hindi (HI) $\downarrow$ | **0.017** | 0.024 | 0.224 | 0.065 | 0.969 |
| Text Edit: Thai (TH) $\downarrow$ | **0.042** | 0.598 | 0.330 | 0.226 | 0.931 |
| Formula CDM (Digital-Born) $\uparrow$ | **93.4** | 89.8 | 88.4 | 92.9 | 88.6 |
| Formula CDM (Photographed) $\uparrow$ | **90.5** | 78.7 | 85.1 | 89.3 | 56.9 |
| Table TEDS (Digital-Born) $\uparrow$ | **75.9** | 59.6 | 76.0 | 65.0 | 56.3 |
| Table TEDS (Photographed) $\uparrow$ | **69.2** | 55.9 | 65.0 | 56.2 | 46.2 |
| Layout PageIoU: German (DE) $\uparrow$ | — | **93.1** | 92.4 | — | 65.5 |
| Layout PageIoU: Arabic (AR) $\uparrow$ | — | **95.4** | 87.5 | — | 59.3 |
| Layout PageIoU: Hindi (HI) $\uparrow$ | — | **92.7** | 86.6 | — | 66.5 |

### Key Findings

- **Pervasive Performance Degradation Under Physical Distortion**: Evaluating on photographed documents incurs an average accuracy drop of **17.8%** across all models. While Gemini-3-Pro demonstrates the greatest optical resilience (degrading by 5.3% from 90.4% to 85.1%), mainstream open-source models collapse significantly under physical capture; DeepSeek-OCR drops by 38.5% (80.7% $\to$ 42.2%), and traditional multi-stage pipelines slide to 25.4%, exposing their brittle over-reliance on clean, planar rectilinear rasterization.
- **Pronounced Disparity on Non-Latin Scripts**: Models exhibit a **14.0%** average drop on non-Latin writing systems compared to Latin-script languages. Models fine-tuned primarily on English and Chinese data (e.g., MinerU-2.5 and MonkeyOCR) generalize moderately well to other Latin alphabets such as German and Spanish (scoring above 65%), but fail catastrophically on Arabic (AR), Hindi (HI), and Thai (TH), where performance plummets below 10%.
- **Script-Specific Error Archetypes in Real-World Parsing**:
  1. *Vowel Diacritic Omission*: In Devanagari (Hindi), which relies on vowel matras affixed around base consonants, parsers consistently drop vowel modifiers while transcribing bare consonants (e.g., decoding Arvind as Aravid).
  2. *Cyrillic-Latin Homoglyph Confusion*: In Russian documents, models frequently hallucinate cross-script decodings, transcribing Cyrillic glyphs identical to Latin characters (such as а, е, о, р) into Latin tokens due to lack of script-aware context.
  3. *Unspaced Script Word Segmentation Hallucination*: In Thai, where whitespace functions strictly as a syntactic sentence boundary rather than word delimiter, parsers hallucinate arbitrary intra-word spaces, disrupting lexical continuity.
  4. *Right-to-Left Layout Inversion*: In two-column Arabic pages, models like PaddleOCR-VL and dots.ocr invert logical reading order, reading left-to-right across columns.
- **Layout Robustness vs. Text Recognition Bottlenecks**: Layout detection (PageIoU) remains largely language-invariant, with specialized VLMs achieving >85% PageIoU across Arabic and Hindi despite achieving end-to-end scores under 10%. This isolates the failure mode specifically to multilingual text recognition heads and limited cross-lingual vocabulary coverage.

## Highlights & Insights

- **Pioneering a Dual-Axis Robustness Evaluation Standard**: MDPBench provides the first unified benchmark jointly evaluating physical capture artifacts alongside cross-lingual script variations, creating a vital evaluation harness for next-generation multilingual multimodal pre-training.
- **Statistical Cross-Model Voting for Low-Resource Bootstrapping**: Exploiting the consensus principle—where correct OCR predictions coincide while hallucinated errors diverge randomly—provides an elegant, cost-effective paradigm for generating high-quality seed annotations across unfamiliar scripts without prohibitive human annotation budgets.
- **Exposing the Empirical Gap Between Clean SOTA and Deployment**: The benchmark clearly reveals the divergence between benchmark leaderboard scores on clean PDF scans and real-world deployment efficacy, demonstrating that specialized open-source parsers lag proprietary frontiers by 7.9% in the wild and mandate physical augmentation and script-balanced curricula.

## Limitations & Future Work

- **Underrepresented and Endangered Indigenous Scripts**: The current benchmark covers 17 major national and regional languages; critically low-resource indigenous languages across Africa and the Americas remain unaddressed.
- **Single-Page Isolation and Long-Context Multi-Page Flows**: The benchmark curates single-page crops, lacking cross-page reading order continuity, running header elimination, and split-table reconstruction across multi-page legal and financial filings.
- **Geometric Invariance in Open-Source Backbones**: Future open-source parsing architectures must integrate spatial transformer mechanisms, thin-plate spline rectifications, and coordinate-free visual flow routing to match proprietary models in physical invariance.

## Related Work & Insights

- **vs OmniDocBench / olmOCR-Bench**: These seminal benchmarks target purely digital-born Chinese and English documents. They cannot evaluate parser resilience against non-Latin scripts, geometric page curvature, or camera glare; MDPBench establishes a 17-language, 5-degradation-factor counterpart.
- **vs DocPTBench / Real5-OmniDocBench**: While prior works explored photographed documents, their source materials were restricted to Chinese and English. MDPBench orthogonalizes physical photographic degradations with 17 distinct global languages.
- **Implications for Parsing Architectures**: The marked resilience of PaddleOCR-VL-1.5 over earlier iterations stems directly from supporting oriented bounding polygons, confirming that bounding-box representation flexibility is essential for real-world curved and warped pages.

## Rating

- Novelty: ⭐⭐⭐⭐⭐ First benchmark to systematically evaluate both multilingual script diversity and real-world photographic degradations in document parsing.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Evaluates 20+ models across general VLMs, specialized parsers, and pipelines across end-to-end, layout, text, formula, and table granularities.
- Writing Quality: ⭐⭐⭐⭐⭐ Highly structured narrative with thorough diagnostic analyses of language-specific visual and syntactic error patterns.
- Value: ⭐⭐⭐⭐⭐ High foundational impact on directing robust, non-biased, in-the-wild document parsing and multimodal LLM data engine development.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] DocPTBench: Benchmarking End-to-End Photographed Document Parsing and Translation](docptbench_benchmarking_end-to-end_photographed_document_parsing_and_translation.md)
- [\[CVPR 2026\] Towards Real-World Document Parsing via Realistic Scene Synthesis and Document-Aware Training](../../CVPR2026/multimodal_vlm/towards_real-world_document_parsing_via_realistic_scene_synthesis_and_document-a.md)
- [\[NeurIPS 2026\] VisualWorldBench: A Fine-Grained Multi-Task Benchmark for Evaluating Visual World Knowledge in MLLMs](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/visualworldbench_a_fine-grained_multi-task_benchmark_for_evaluating_visual_world/)
- [\[NeurIPS 2025\] WearVQA: A Visual Question Answering Benchmark for Wearables in Egocentric Authentic Real-world scenarios](../../NeurIPS2025/multimodal_vlm/wearvqa_a_visual_question_answering_benchmark_for_wearables_in_egocentric_authen.md)
- [\[NeurIPS 2026\] MPDocBench-Parse: Benchmarking Practical Multi-Page Document Parsing](mpdocbench_parse_benchmarking_practical_multi_page_document_parsing.md)

</div>

<!-- RELATED:END -->
