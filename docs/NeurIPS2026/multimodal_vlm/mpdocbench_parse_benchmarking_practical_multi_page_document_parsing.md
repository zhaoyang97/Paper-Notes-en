---
title: >-
  [Paper Note] MPDocBench-Parse: Benchmarking Practical Multi-Page Document Parsing
description: >-
  [NeurIPS 2026][Multimodal VLM][Document Parsing] MPDocBench-Parse establishes a practical benchmark for multi-page document parsing covering 15 document types with 3,246 pages, evaluating content fidelity and logical structural correctness across text/table/formula recognition, truncated merging, figure extraction, reading order, and heading hierarchy recovery.
tags:
  - NeurIPS 2026
  - Multimodal VLM
  - Document Parsing
  - Multi-page Parsing
  - Vision-Language Models
date: 2026-10-30
content_hash: 84e3640c19c461c6
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/mpdocbench_parse_benchmarking_practical_multi_page_document_parsing/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/mpdocbench_parse_benchmarking_practical_multi_page_document_parsing/) for clean math rendering, diagrams, and cross-venue search.

# MPDocBench-Parse: Benchmarking Practical Multi-Page Document Parsing

**Web**: [https://en.papernotes.org/NeurIPS2026/multimodal_vlm/mpdocbench_parse_benchmarking_practical_multi_page_document_parsing/](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/mpdocbench_parse_benchmarking_practical_multi_page_document_parsing/)  

> English edition: standardized with glossary and reviewed for quality.

**Conference**: NeurIPS 2026  
**arXiv**: [2605.22100](https://arxiv.org/abs/2605.22100)  
**Code**: [https://github.com/Tongyi-Zhiwen/Qwen-Doc](https://github.com/Tongyi-Zhiwen/Qwen-Doc)  
**Area**: Multimodal VLM  
**Keywords**: multi-page document parsing, truncated merging, heading hierarchy recovery, figure extraction, end-to-end benchmark

## TL;DR
To overcome the limitations of existing benchmarks that focus on single-page, text-centric, or isolated subtasks, MPDocBench-Parse introduces a practical multi-page document parsing benchmark encompassing 15 diverse English and Chinese document categories across 3,246 pages, establishing an eight-dimensional evaluation protocol spanning text/table/formula recognition, truncated text and table merging, fine-grained visual figure extraction, reading order, and heading hierarchy tree recovery.

## Background & Motivation
Documents serve as the indispensable medium for recording and communicating information across industries, finance, law, and academic research. In the era of autonomous agents and foundation models, transforming visually rich document images into structured, machine-readable representations (such as Markdown or JSON) provides the foundational corpus for pretraining Large Language Models (LLMs) and Multimodal Large Language Models (MLLMs), while simultaneously acting as the external knowledge interface for Retrieval-Augmented Generation (RAG) and workflow agents. As enterprise deployment demands robust document parsing in realistic workflows, evaluation benchmarks must faithfully mirror the full complexity of production conditions.

However, existing document parsing benchmarks diverge significantly from real-world requirements. Early task-specific datasets (such as PubLayNet, PubTabNet, and SciTSR) decouple parsing into fragmented sub-problems—layout analysis, text detection, and isolated table parsing—failing to test a system's end-to-end capability to deliver directly usable structured documents. On the other hand, recent end-to-end benchmarks (such as OmniDocBench, olmOCR-Bench, and Fox) evaluate primarily on single-page images and exhibit a strong bias toward clean, academic-style publications. When parsers confront realistic multi-page documents spanning dozens of pages, critical challenges such as cross-page paragraph and table truncation merging, global hierarchical heading tree recovery, and the precise grounding and preservation of multimodal visual elements (including official seals, flowcharts, and rich-text graphics) remain completely unmeasured.

Closing this gap requires establishing a unified multi-page evaluation paradigm that jointly audits parsing content fidelity and logical structural correctness under realistic document variations. **Core idea: build an end-to-end multi-page benchmark comprising 433 manually annotated documents with 3,246 pages across 15 real-world document categories in English and Chinese, coupled with an eight-dimensional evaluation protocol covering cross-page truncated merging, fine-grained figure extraction, reading order, and heading hierarchy recovery, exposing the severe bottlenecks of current vision-language parsers in cross-page semantic continuity and structural organization.**

## Method

### Overall Architecture
The overall construction and benchmarking pipeline of MPDocBench-Parse comprises three core stages: balanced multi-page document collection, iterative multi-model pre-annotation with multi-tier human verification, and an eight-dimensional end-to-end evaluation protocol. The input encompasses raw multi-page PDF documents across 15 practical document categories (such as financial reports, annual reports, textbooks, exam papers, government notices, magazines, and prospectuses). The dataset undergoes a multi-model structural and textual pre-annotation followed by a three-reviewer consensus audit, producing fine-grained bounding boxes across 30 layout categories, cross-page reading orders, semantic truncation linkages, and parent-child heading trees. The evaluation suite ingests the model-generated global Markdown and normalized coordinates, objectively scoring topological and semantic alignment against annotated ground truth.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400, 'subGraphTitleMargin': {'top': 8, 'bottom': 16}}}%%
flowchart TD
    A["Raw Multi-Page PDF Input<br/>15 Real-World Types / 3,246 Pages"] --> B["Multi-Model Pre-Annotation & Confidence Routing<br/>PP-DocLayoutV2 + Qwen-VL/PaddleOCR/MinerU"]
    B --> C["Three-Reviewer Iterative Verification Loop<br/>30 Fine-Grained Classes + Truncation/Hierarchy"]
    C --> D["End-to-End Evaluation Protocol<br/>Content Fidelity + Logical Structural Correctness"]
    subgraph E["Eight-Dimensional Quantitative Protocol"]
        direction TB
        F["Basic Content Recognition<br/>Text / Table / Formula: NED / TEDS / CDM"]
        G["Semantic Continuity Recovery<br/>Truncated Text & Table Merging"]
        H["Visual Content Extraction<br/>9 Figure Types Normalized to 0-1000 F1"]
        I["Global Logical Organization<br/>Reading Order NED + Heading Tree TEDS"]
    end
    D --> E
    E --> J["Comprehensive Scoring & Bottleneck Diagnostics"]
```

### Key Designs

**1. Multi-Stage Hybrid Pre-Annotation and Verification Loop**
Annotating complex multi-page documents from scratch incurs prohibitive manual overhead and risks cross-page annotation divergence. The benchmark adopts decoupled pipelines for structure and content pre-annotation: structure pre-annotation deploys PP-DocLayoutV2 to detect initial bounding boxes, categories, and reading sequences; content pre-annotation crops non-figure elements and concurrently queries three heterogeneous engines—Qwen-VL, PaddleOCR-VL-1.5, and Mineru2.5. A consistency score $Sim_{avg} = \frac{1}{3}\sum (1 - \text{NED})$ computes pairwise agreement. If $Sim_{avg} \le 0.95$, the ambiguous crop is routed to human annotators for manual correction; otherwise, an advanced MLLM refines the label. Annotators explicitly record hierarchical parent-child associations (`parent_son`) and truncation relationships (`truncated`). Automated Python scripts prevent cyclic dependencies and dangling parents, and each annotated document requires unanimous sign-off from three independent quality inspectors before inclusion.

**2. Truncated Text and Table Continuity Evaluation**
To evaluate whether a parser can recover semantic continuity across column boundaries and page breaks, the benchmark constructs logical ground-truth units from fragmented layout blocks. For truncated text, text blocks sharing the `truncated` relation are merged into paragraph-level units and matched against predicted text segments using bipartite matching under Normalized Edit Distance (NED). For truncated tables spanning two to four pages, the fragments are consolidated into single unified HTML table ground truths and compared against predicted HTML tables using Tree-Edit-Distance-based Similarity (TEDS):

$$S_{\text{TEDS}}(T_a, T_b) = 1 - \frac{\text{EditDist}(T_a, T_b)}{\max(|T_a|, |T_b|)}$$

This design departs from single-page benchmarks by explicitly testing whether parsing models possess the cross-page context awareness required to fuse split table headers and multi-page text continuations.

**3. Coordinate-Normalized Fine-Grained Visual Content Extraction**
Non-textual visual elements such as charts, seals, chemical diagrams, flowcharts, and product illustrations convey essential information, yet parsers operate under disparate image rendering resolutions and DPI configurations. To ensure equitable evaluation, MPDocBench-Parse categorizes visual items into nine fine-grained subcategories and projects all predicted and ground-truth bounding boxes onto a canonical $[0, 1000] \times [0, 1000]$ integer grid. Figure boxes are matched page by page using Intersection over Union (IoU), and performance is evaluated via the harmonic mean of precision and recall:

$$\text{Figure}_{\text{F1}} = \frac{2 M_{\text{match}}}{M_{\text{pred}} + M_{\text{gt}}}$$

This normalization enables standard pipeline parsers and end-to-end coordinate-generating VLMs to be benchmarked within a shared, unbiased metric space.

**4. Tree-Edit-Distance-Based Heading Hierarchy Recovery**
Preserving global heading structure is critical for table-of-contents generation and hierarchical chunking in downstream RAG frameworks (such as BookRAG and KohakuRAG). Rather than flattening headings into isolated labels, the evaluation protocol formalizes heading levels into ordered tree topologies. In predicted Markdown, the count of leading `#` symbols determines node depth, and a backtrack stack builds the tree $T_{pred}$. The ground truth tree $T_{gold}$ is constructed directly from the annotated `parent_son` relationship edges. The APTED algorithm computes the tree edit distance $D$ between the two trees, yielding the structural recovery score $S_{heading} = 1.0 - \frac{D}{\max(|T_{pred}|, |T_{gold}|)}$. This metric precisely rewards models that preserve correct document-wide nesting and parent-child encapsulation.

## Key Experimental Results

### Main Results
The benchmark evaluates pipeline-based specialized parsers, end-to-end specialized vision-language models, and general-purpose VLMs across eight individual tasks alongside an overall composite score (on a 0-100 scale; higher is better, except for Text Edit, T-Text Edit, and Read Order Edit where lower indicates fewer errors).

| Model Category | Model Name | Overall↑ | TextEdit↓ | T-TextEdit↓ | FormulaCDM↑ | TableTEDS↑ | T-TableTEDS↑ | FigureF1↑ | HeadingTEDS↑ |
|---|---|---|---|---|---|---|---|---|---|
| Pipeline Specialized | PaddleOCR-VL-1.5 | 80.80 | 0.047 | 0.147 | 87.86 | 83.54 | 83.07 | 75.19 | 46.78 |
| Pipeline Specialized | MinerU2.5 | 76.70 | 0.059 | 0.328 | 81.01 | 85.87 | 88.14 | 72.44 | 36.90 |
| Pipeline Specialized | GLM-OCR | 74.70 | 0.060 | 0.314 | 85.25 | 82.41 | 63.10 | 71.90 | 44.79 |
| End-to-End Specialized | DeepSeek-OCR2 | 75.64 | 0.070 | 0.284 | 84.31 | 81.07 | 63.01 | 73.25 | 49.53 |
| End-to-End Specialized | dots.ocr | 74.17 | 0.079 | 0.303 | 86.15 | 83.18 | 60.68 | 67.82 | 45.12 |
| End-to-End Specialized | FireRed-OCR | 69.32 | 0.041 | 0.178 | 89.96 | 81.65 | 62.62 | - (0.0) | 50.84 |
| General VLM | Qwen3-VL-235B | 73.98 | 0.087 | 0.187 | 84.71 | 81.35 | 61.25 | 63.25 | 42.34 |
| General VLM | Gemini-3.1-pro-preview | 71.79 | 0.070 | 0.232 | 88.37 | 81.68 | 61.26 | 59.08 | 26.94 |
| General VLM | ChatGPT-5.2-2025-12-11 | 65.66 | 0.111 | 0.372 | 84.33 | 78.98 | 58.71 | 30.97 | 37.50 |
| General VLM | InternVL-3.5-38B | 57.01 | 0.133 | 0.515 | 84.30 | 69.86 | 51.69 | 7.97 | 27.01 |

### Ablation & In-Depth Diagnostics
The study further investigates parsing robustness across truncation locations (within-page W-P vs. cross-page C-P), heading hierarchy tree depths, and distinct figure subcategories.

| Model Name | T-Text W-P Edit↓ | T-Text C-P Edit↓ | T-Table C-P F1↑ | Heading Depth ≤2↑ | Heading Depth ≥7↑ | Seal F1↑ | Chart F1↑ | Rich-text Img F1↑ |
|---|---|---|---|---|---|---|---|---|
| PaddleOCR-VL-1.5 | 0.095 | 0.286 | 86.73 | 91.38 | 84.46 | 69.56 | 82.86 | 51.61 |
| MinerU2.5 | 0.332 | 0.315 | 87.88 | 89.20 | 82.26 | 44.43 | 82.87 | 48.87 |
| DeepSeek-OCR2 | 0.283 | 0.287 | - (0.0) | 90.97 | 83.66 | 52.18 | 86.58 | 48.90 |
| FireRed-OCR | 0.138 | 0.283 | - (0.0) | 85.76 | 77.06 | - | - | - |
| Qwen3-VL-235B | 0.147 | 0.295 | - (0.0) | 86.72 | 81.67 | 2.84 | 72.67 | 38.75 |
| Gemini-3.1-pro-preview | 0.209 | 0.293 | - (0.0) | 88.40 | 78.66 | 10.52 | 58.44 | 43.78 |

### Key Findings
- **Text recognition is saturated, but semantic continuity collapses across page breaks**: State-of-the-art models consistently achieve over 95% accuracy in basic text, table, and formula extraction (e.g., FireRed-OCR achieves a text edit distance of 0.041). However, cross-page truncated text and table merging reveal steep performance drops. Almost all end-to-end VLMs and general models achieve 0% F1 on cross-page table merging; only PaddleOCR-VL-1.5 (86.73%) and MinerU2.5 (87.88%) maintain robustness through explicit reading-order-aware heuristic post-processing.
- **Visual content extraction exposes localization and grounding gaps**: While models reliably localize high-contrast elements such as charts, detection collapses on small or visually ambiguous elements such as official seals (Qwen3-VL reaches only 2.84% F1) and embedded rich-text graphics (hovering around 40%-50% F1 across systems).
- **Hierarchical organization degrades with nesting depth**: When document heading trees deepen from $\le 2$ levels to $\ge 7$ levels, parsing performance drops steadily by 7% to 10% across all models, underscoring difficulties in long-range structural modeling.
- **Page volume increases error accumulation in end-to-end models**: As page count scales from $\le 4$ pages to $\ge 17$ pages, pipeline-based systems experience an average degradation of approximately 3.0%, whereas end-to-end specialized models degrade by 4.9% and general VLMs drop by over 6.0%, highlighting pipeline stability in enterprise-scale multi-page ingestion.

## Highlights & Insights
- **From isolated single-page OCR to comprehensive multi-page topology**: The benchmark formalizes cross-page truncation stitching and global heading tree evaluation, dismantling the illusion of high accuracy created by single-page benchmarks that overlook document continuity.
- **Unified coordinate normalization bridges disparate parsing paradigms**: By mapping coordinates onto a canonical $[0, 1000]$ grid, the protocol establishes an objective, scale-invariant standard for evaluating crop-based pipelines and generative grounding VLMs side by side.
- **Complementarity between end-to-end generation and modular pipelines**: Findings caution against assuming that fully end-to-end autoregressive generation unilaterally supersedes modular architectures, proving that explicit structural logic and post-processing remain essential for enterprise-grade multi-page document fidelity.

## Limitations & Future Work
- **Limited coverage of historical and highly stylized layouts**: While the benchmark encompasses 15 contemporary enterprise and academic document types, historical handwritten archives, multi-column folding periodicals, and low-resource languages warrant broader representation in future releases.
- **Indirect assessment of downstream task gains**: The benchmark assesses intermediate Markdown fidelity via edit and tree distance metrics; directly linking parsing outputs to downstream multi-hop RAG retrieval accuracy and Agent task completion rates represents a valuable extension.

## Related Work & Insights
- **vs OmniDocBench / READoc**: OmniDocBench focuses on single-page PDF evaluations; READoc introduces multi-page evaluation but limits ground truth to flat Markdown without visual figure bounding boxes or explicit truncation relations. MPDocBench-Parse provides unified coverage of multi-page layouts, multimodal figures, and hierarchical relations.
- **vs DocPTBench**: DocPTBench focuses on physical camera distortions and photometric degradation in handheld photographed documents; MPDocBench-Parse concentrates on logical structure recovery, cross-page continuity, and visual element extraction in multi-page digital documents, offering complementary evaluation axes for document intelligence.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Establishes the first multi-page document parsing benchmark focusing on cross-page truncation merging and hierarchical tree recovery.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Evaluates 16 representative specialized pipelines, end-to-end parsers, and leading general VLMs across multiple granular dimensions.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorously articulated motivation, exhaustive annotation protocol descriptions, and comprehensive appendix statistics.
- Value: ⭐⭐⭐⭐⭐ Delivers an indispensable benchmark for advancing robust document ingestion in LLM pretraining, Agent tool use, and enterprise RAG pipelines.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] DocPTBench: Benchmarking End-to-End Photographed Document Parsing and Translation](docptbench_benchmarking_end-to-end_photographed_document_parsing_and_translation.md)
- [\[ACL 2026\] SlideAgent: Hierarchical Agentic Framework for Multi-Page Visual Document Understanding](../../ACL2026/multimodal_vlm/slideagent_hierarchical_agentic_framework_for_multi-page_visual_document_underst.md)
- [\[CVPR 2026\] Towards Real-World Document Parsing via Realistic Scene Synthesis and Document-Aware Training](../../CVPR2026/multimodal_vlm/towards_real-world_document_parsing_via_realistic_scene_synthesis_and_document-a.md)
- [\[CVPR 2026\] M3DocDep: Multi-modal, Multi-page, Multi-document Dependency Chunking with Large Vision-Language Models](../../CVPR2026/multimodal_vlm/m3docdep_multi-modal_multi-page_multi-document_dependency_chunking_with_large_vi.md)
- [\[NeurIPS 2026\] MDPBench: A Benchmark for Multilingual Document Parsing in Real-World Scenarios](mdpbench_a_benchmark_for_multilingual_document_parsing_in_real_world_scenar.md)

</div>

<!-- RELATED:END -->
