---
title: >-
  [Paper Note] DocPTBench: Benchmarking End-to-End Photographed Document Parsing and Translation
description: >-
  [NeurIPS 2026][multimodal_vlm][Document Parsing and Translation] DocPTBench benchmarks end-to-end parsing and translation on 1,300+ photographed documents across 8 language pairs, revealing severe performance drops of 18%-25% in parsing and 12% in translation.
tags:
  - NeurIPS 2026
  - multimodal_vlm
  - Document Parsing and Translation
  - Photographed Documents
  - Multimodal Large Language Models
date: 2026-10-26
content_hash: 701347867bccec41
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/docptbench_benchmarking_end-to-end_photographed_document_parsing_and_translation/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/docptbench_benchmarking_end-to-end_photographed_document_parsing_and_translation/) for clean math rendering, diagrams, and cross-venue search.

# DocPTBench: Benchmarking End-to-End Photographed Document Parsing and Translation

**Conference**: NeurIPS 2026  
**arXiv**: [2511.18434](https://arxiv.org/abs/2511.18434)  
**Code**: [https://github.com/Topdu/DocPTBench](https://github.com/Topdu/DocPTBench)  
**Area**: Multimodal VLM  
**Keywords**: Document Parsing and Translation, Photographed Documents, Multimodal LLMs, Geometric Distortion & Photometric Degradation, End-to-End Benchmark  
**Web**: [https://en.papernotes.org/NeurIPS2026/multimodal_vlm/docptbench_benchmarking_end-to-end_photographed_document_parsing_and_translation/](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/docptbench_benchmarking_end-to-end_photographed_document_parsing_and_translation/)  

## TL;DR
DocPTBench establishes the first end-to-end benchmarking suite for parsing and translating real-world photographed documents across 1,300+ high-resolution images and 8 translation directions, revealing that photographic degradation induces an 18%-25% accuracy collapse in parsing and a 12% BLEU score drop in translation across existing SOTA MLLMs and specialized systems.

## Background & Motivation
With the rapid maturation of Multimodal Large Language Models (MLLMs) in document understanding, consolidating traditional multi-stage pipelines—spanning geometric unwarping, layout analysis, OCR text extraction, and machine translation—into a unified end-to-end neural framework has emerged as a promising paradigm. In ubiquitous real-world workflows such as mobile scanning, multilingual invoice digitization, and cross-border document analysis, documents are captured via handheld devices under uncontrolled physical environments. These settings regularly introduce severe perspective skew, complex non-rigid folds, paper curvature, motion blur, and uneven lighting. However, reigning document parsing benchmarks (e.g., OmniDocBench, olmOCR-Bench, FoxPage) and document translation benchmarks (e.g., DoTA, DITrans) are overwhelmingly dominated by pristine, born-digital PDFs or flat, high-resolution scans, failing to represent authentic photographic acquisition environments.

This gap between idealized benchmarks and operational reality obscures critical system bottlenecks. While recent benchmarks like WildDoc have begun collecting in-the-wild document photographs, they focus narrowly on short-form visual question answering (VQA) rather than exhaustive page-level structural parsing or dense text translation. Consequently, researchers lack a rigorous and reproducible standard to answer fundamental questions: how fragile are specialized OCR models compared to general-purpose MLLMs under real capture distortions? To what degree does automated geometric unwarping recover lost accuracy? And how do visual perceptual errors interact with downstream cross-lingual generative translation?

To dismantle these blind spots, this paper introduces DocPTBench, the first dedicated benchmark evaluating end-to-end parsing and translation of photographed documents. **Core idea: construct a three-tiered evaluation benchmark spanning digital originals, real-and-simulated photographs, and commercial-grade unwarped documents, systematically decoupling the distinct impacts of geometric distortion, photometric noise, and multimodal perception across dual tasks and eight translation directions.**

## Method

### Overall Architecture
The DocPTBench framework is architected around a systematic data tiering hierarchy, a dual-task evaluation suite, and a decoupled diagnostic prompting pipeline. Sourced from 981 high-quality, complex-layout documents in OmniDocBench, DocPTBench progressively isolates degradation factors across three distinct image conditions: pristine born-digital documents (Original), degraded photographic captures with geometric and photometric noise (Photographed, 1,381 images), and rectified versions processed by a commercial unwarping API (Unwarping, 1,381 images). On the task plane, DocPTBench unifies structured document parsing (Markdown/HTML layout reconstruction) and end-to-end document translation, while benchmarking direct end-to-end prompting against Chain-of-Thought (CoT) prompting to disentangle visual recognition errors from linguistic translation deficiencies.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Raw Document Collection<br/>OmniDocBench 981 curated pages"] --> B["Three-Tiered Image Corpus<br/>Original / Photographed / Unwarping"]
    B --> C["Dual-Task Annotation Pipeline<br/>Structured layouts + 8-direction MT GT"]
    C --> D["Decoupled Evaluation Protocol<br/>Direct Simple vs. OCR-CoT prompting"]
    D --> E["Multi-Metric Diagnostic Suite<br/>Edit / TEDS parsing & BLEU / STEDS MT"]
```

### Key Designs

**1. Three-Tiered Image Corpus: Decoupling Geometric Distortion and Photometric Degradation**
To cleanly isolate the degradation mechanisms induced by distinct real-world physical factors, DocPTBench establishes a rigorous three-tiered image corpus. The Original tier comprises 981 pristine born-digital documents, providing a noise-free baseline ceiling for each model's foundational parsing and translation capacity. The Photographed tier expands this to 1,381 images, combining 981 algorithmically simulated photographic degradations with 400 authentic physical camera captures obtained by photographing 100 printed documents across four hostile lighting, perspective, and physical wear conditions (introducing wrinkles, glare, severe shadows, and motion blur). The Unwarping tier processes all 1,381 photographic images through a leading commercial document unwarping API, flattening the curved page surface and correcting perspective warp. By comparatively evaluating models across Original, Photographed, and Unwarping states, the benchmark systematically isolates the respective penalties imposed by spatial-geometric deformation versus low-level photometric pixel corruption.

**2. Dual-Task Unified Ground Truth: Full-Structure Parsing and 8-Direction High-Fidelity Translation**
Unlike existing benchmarks that strictly bifurcate OCR extraction from cross-lingual translation, DocPTBench constructs a unified dual-task annotation foundation. On the parsing side, human-verified layout structures are formalized in Markdown and HTML, maintaining precise representations of paragraphs, inline and display LaTeX equations, HTML table structures, and reading order hierarchies. On the translation side, ground truth is constructed across eight major language pairs: En-Zh, Zh-En, En-De, Zh-De, En-Fr, Zh-Fr, En-Ru, and Zh-Ru. Ground-truth translations were created via a semi-automated pipeline combining initial generation by Qwen-Max followed by exhaustive human post-editing and cross-validation, preserving precise terminological fidelity and Markdown token alignment across both modalities.

**3. Perception-Translation Decoupling: Direct Simple vs. OCR-CoT Prompting**
In end-to-end visual document translation, determining whether translation failures arise from visual perception failures or linguistic translation deficiencies requires targeted prompting paradigms. DocPTBench establishes a text-only translation baseline (Text-only) to measure the intrinsic linguistic ceiling of each model. For multimodal document inputs, it benchmarks a direct Simple prompt (instructing the model to translate directly from image to target text in a single step) against a Chain-of-Thought (CoT) prompt (explicitly directing the model to transcribe the document into source-language Markdown before performing translation). This design reveals and remedies a critical instruction-following collapse observed in smaller open-source MLLMs, which frequently regress into pure OCR transcription when faced with complex direct translation directives.

### A Worked Example
Consider an authentic photograph of an academic document containing a curved table under non-uniform shadow (Photographed tier):
- **Direct Simple Strategy**: A compact open-source model (such as InternVL3.5-2B or Qwen2.5-VL-3B) prompted to execute Zh-En end-to-end translation suffers from instruction collapse—it fails to translate the content and instead emits raw Chinese OCR tokens, crashing Zh-En BLEU to 8.42.
- **OCR-CoT Prompting Strategy**: By guiding the model to explicitly transcribe the intermediate source-language Markdown before translating into English, the reasoning chain stabilizes, lifting Zh-En BLEU to 28.28 (+19.86 gain).
- **Geometric Unwarping Impact**: Prior to unwarping, PaddleOCR-VL merges curved table columns, yielding a low Table TEDS of 54.2. After geometric planarization, the spatial grid rectifies and Table TEDS rebounds to 82.9, though subtle photometric blur still causes occasional character-level substitutions.

### Loss & Training
DocPTBench is an evaluation benchmark and introduces no training loss of its own. It unifies evaluation across standardized parsing and translation metrics:
1. **Document Parsing Metrics**: Normalized Levenshtein Edit Distance for text (Text Edit), equations (Formula Edit), reading order (Read Order Edit), and overall layout (Overall Edit), complemented by Tree-Edit-Distance-based Similarity (Table TEDS) and Table Edit distance.
2. **Document Translation Metrics**: BLEU-4 for lexical precision, chrF for character-level overlap, METEOR for semantic alignment with stemming, and STEDS for tree-edit structural fidelity on translated Markdown formatting.

## Key Experimental Results

### Main Results: Document Parsing Across Acquisition Conditions
DocPTBench benchmarks 18 specialized expert systems and general-purpose MLLMs across Original, Photographed, and Unwarping document images. The table below summarizes core results on Overall Edit Distance (OverallEdit) and Table Structural Similarity (Table TEDS):

| Model Family | Model Name | Condition | Overall Edit↓ (En / Zh) | Text Edit↓ (En / Zh) | Table TEDS↑ (En / Zh) |
|---|---|---|---|---|---|
| Expert Models | PaddleOCR-VL (0.9B) | Original<br/>Photographed<br/>Unwarping | 10.5 / 12.6<br/>37.5 (↓27.0) / 39.6 (↓27.0)<br/>15.7 (↑21.8) / 22.0 (↑17.6) | 4.1 / 6.2<br/>29.4 (↓25.3) / 37.7 (↓31.5)<br/>9.4 / 17.6 | 88.0 / 92.1<br/>54.2 (↓33.8) / 65.3 (↓26.8)<br/>82.9 (↑28.7) / 83.2 (↑17.9) |
| Expert Models | MinerU2.5 | Original<br/>Photographed<br/>Unwarping | 11.1 / 17.4<br/>37.3 (↓26.2) / 47.4 (↓30.0)<br/>17.3 (↑20.0) / 25.2 (↑22.2) | 5.0 / 7.4<br/>37.0 (↓32.0) / 53.6 (↓46.2)<br/>13.1 / 19.1 | 88.3 / 89.2<br/>54.9 (↓33.4) / 59.8 (↓29.4)<br/>79.2 (↑24.3) / 81.1 (↑21.3) |
| Expert Models | DeepSeek-OCR | Original<br/>Photographed<br/>Unwarping | 13.4 / 18.1<br/>54.4 (↓41.0) / 57.8 (↓39.7)<br/>22.1 (↑32.3) / 33.5 (↑24.3) | 4.6 / 9.7<br/>56.7 (↓52.1) / 57.6 (↓47.9)<br/>14.9 / 29.4 | 82.6 / 89.0<br/>28.0 (↓54.6) / 35.4 (↓53.6)<br/>67.0 (↑39.0) / 75.8 (↑40.4) |
| General MLLMs | Gemini 2.5-Pro | Original<br/>Photographed<br/>Unwarping | 14.8 / 21.2<br/>18.2 (↓3.4) / 30.4 (↓9.2)<br/>16.9 (↑1.3) / 27.3 (↑3.1) | 5.5 / 16.8<br/>9.8 / 27.7<br/>9.2 / 20.8 | 85.8 / 86.4<br/>81.3 (↓4.5) / 82.9 (↓3.5)<br/>83.4 / 85.9 |
| General MLLMs | Qwen-VL-Max | Original<br/>Photographed<br/>Unwarping | 16.6 / 26.5<br/>27.7 (↓11.1) / 42.7 (↓16.2)<br/>19.0 (↑8.7) / 32.6 (↑10.1) | 5.2 / 20.5<br/>15.9 / 41.5<br/>6.8 / 32.1 | 84.2 / 86.7<br/>71.1 (↓13.1) / 71.6 (↓15.1)<br/>81.3 / 83.3 |
| General MLLMs | GLM-4.5v | Original<br/>Photographed<br/>Unwarping | 25.5 / 32.0<br/>36.7 (↓11.2) / 49.6 (↓17.6)<br/>23.9 (↑12.8) / 36.9 (↑12.7) | 16.1 / 27.7<br/>26.2 / 47.7<br/>13.1 / 37.7 | 74.0 / 77.4<br/>58.9 (↓15.1) / 54.0 (↓23.4)<br/>73.8 / 75.6 |
| General MLLMs | Kimi-VL | Original<br/>Photographed<br/>Unwarping | 36.5 / 38.7<br/>69.6 (↓33.1) / 68.7 (↓30.0)<br/>41.1 (↑28.5) / 50.7 (↑18.0) | 17.2 / 22.0<br/>66.0 / 63.5<br/>26.3 / 38.5 | 57.1 / 67.8<br/>16.4 (↓40.7) / 22.9 (↓44.9)<br/>55.4 / 62.3 |

### Ablation & Analysis: Modality Gap and Prompting in End-to-End Translation
The transition from text-only translation to image-based translation exposes a stark modality gap, which CoT prompting substantially mitigates:

| Category | Model Name | Evaluation Mode | En-Zh BLEU | En-Zh chrF | Zh-En BLEU | Zh-En METEOR |
|---|---|---|---|---|---|---|
| Open Source | Qwen3-VL-4B | Text Baseline<br/>Original-Simple<br/>Original-CoT | 49.61<br/>32.11 (↓17.50)<br/>36.86 (↑4.75) | 56.87<br/>40.22 (↓16.65)<br/>45.17 (↑4.95) | 50.20<br/>28.31 (↓21.89)<br/>34.84 (↑6.53) | 64.91<br/>40.44 (↓24.47)<br/>48.75 (↑8.31) |
| Open Source | InternVL3.5-2B | Text Baseline<br/>Original-Simple<br/>Original-CoT | 57.49<br/>25.43 (↓32.06)<br/>31.42 (↑5.99) | 63.14<br/>34.62 (↓28.52)<br/>41.25 (↑6.63) | 48.46<br/>8.42 (↓40.04)<br/>28.28 (↑19.86) | 61.02<br/>10.52 (↓50.50)<br/>41.75 (↑31.23) |
| Closed Source | Gemini 2.5-Pro | Text Baseline<br/>Original-Simple<br/>Original-CoT | 60.07<br/>44.34 (↓15.73)<br/>44.41 (↑0.07) | 66.54<br/>53.83 (↓12.71)<br/>53.94 (↑0.11) | 53.62<br/>37.96 (↓15.66)<br/>42.81 (↑4.85) | 70.06<br/>58.04 (↓12.02)<br/>61.67 (↑3.63) |
| Closed Source | Qwen-VL-Max | Text Baseline<br/>Original-Simple<br/>Original-CoT | 69.41<br/>41.04 (↓28.37)<br/>47.60 (↑6.56) | 74.05<br/>50.81 (↓23.24)<br/>55.70 (↑4.89) | 54.33<br/>36.29 (↓18.04)<br/>42.28 (↑5.99) | 67.35<br/>50.40 (↓16.95)<br/>56.44 (↑6.04) |
| Closed Source | GLM-4.5v | Text Baseline<br/>Original-Simple<br/>Original-CoT | 62.53<br/>42.14 (↓20.39)<br/>45.90 (↑3.76) | 68.38<br/>51.20 (↓17.18)<br/>55.09 (↑3.89) | 55.51<br/>39.02 (↓16.49)<br/>42.34 (↑3.32) | 68.56<br/>53.10 (↓15.46)<br/>57.48 (↑4.38) |
| Closed Source | Kimi-VL | Text Baseline<br/>Original-Simple<br/>Original-CoT | 67.95<br/>38.20 (↓29.75)<br/>42.36 (↑4.16) | 72.45<br/>47.17 (↓25.28)<br/>50.94 (↑3.77) | 60.76<br/>32.07 (↓28.69)<br/>42.63 (↑10.56) | 73.47<br/>44.93 (↓28.54)<br/>55.75 (↑10.82) |

### Key Findings
- **Structural Fragility of Expert OCR Pipelines**: Specialized document parsing systems (e.g., DeepSeek-OCR, MonkeyOCR) experience a severe average parsing drop of 25% under photographic conditions. DeepSeek-OCR's Overall Edit Distance surges from 13.4 to 54.4, driven by rigid bounding box and planar layout assumptions failing on non-rectilinear text trajectories.
- **Robustness Advantage of General-Purpose MLLMs**: Frontier generalist models like Gemini 2.5-Pro exhibit significantly higher resilience, suffering only a 3.4-point increase in English Overall Edit Distance (14.8 to 18.2), indicating that large-scale pre-training across unconstrained web images provides superior feature robustness against visual perturbations.
- **Unwarping as a Necessary but Insufficient Fix**: While geometric rectification via unwarping restores significant performance (e.g., DeepSeek-OCR recovering from 54.4 back to 22.1), a persistent gap remains relative to the Original tier, proving that unwarping cannot eliminate photometric blur, glare, and shadow corruption.
- **Dual Bottlenecks in End-to-End Translation**: Multimodal document translation is constrained jointly by perceptual OCR fidelity and intrinsic linguistic proficiency. For instance, while Doubao-1.6-vision parses well, its modest text translation capability caps end-to-end BLEU; conversely, strong language models fail if the visual front-end hallucinates under photographic noise.

## Highlights & Insights
- **Progressive Image Condition Triad**: By structuring the benchmark across Original, Photographed, and Unwarping states, the authors present an elegant diagnostic methodology that decouples geometric curvature from photometric lighting noise.
- **Resolving Small MLLM Task Collapse via CoT**: Demonstrating that compact MLLMs collapse into simple OCR under direct translation prompts, and proving that an explicit transcription-first CoT prompt restores up to ~20 BLEU points, provides a highly actionable operational takeaway.
- **Challenging the Domain-Expert Hegemony**: The findings refute the common assumption that specialized document parsing models universally outperform generalist MLLMs, proving that generalists excel in robustness under real-world, in-the-wild acquisition noise.

## Limitations & Future Work
- **Head Language Concentration**: The benchmark's eight translation directions focus primarily on high-resource languages (En, Zh, De, Fr, Ru), leaving low-resource scripts and non-Latin typography under-explored.
- **Static Framing vs. Video Streaming**: The dataset evaluates static high-resolution still photographs and does not capture mobile preview camera video streams or interactive re-capture dynamics.
- **Lack of Native Jointly Trained Baselines**: Most evaluated systems are evaluated zero-shot without task-specific end-to-end multi-task fine-tuning on diverse photographed document corpora.

## Related Work & Insights
- **vs OmniDocBench / olmOCR-Bench**: Prior parsing benchmarks focus almost exclusively on clean digital PDFs and scanned pages. DocPTBench introduces over 1,300 complex camera captures featuring realistic perspective warp, folds, and illumination gradients.
- **vs DoTA / DITrans**: While DoTA and DITrans pioneered document image translation, they rely heavily on LaTeX source files or scanned documents without full-structure parsing evaluation. DocPTBench unifies end-to-end layout parsing and multi-pair translation within a single framework.

## Rating
- Novelty: ⭐⭐⭐⭐☆ First dedicated benchmark unifying end-to-end parsing and translation on authentic photographed documents.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorously benchmarks 18 models across 3 acquisition conditions, 8 language pairs, and multiple prompting strategies.
- Writing Quality: ⭐⭐⭐⭐⭐ Methodical diagnostic analysis, high-clarity error decomposition, and compelling data presentation.
- Value: ⭐⭐⭐⭐⭐ Essential benchmark for advancing mobile document intelligence and closing the lab-to-field performance chasm.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] MDPBench: A Benchmark for Multilingual Document Parsing in Real-World Scenarios](mdpbench_a_benchmark_for_multilingual_document_parsing_in_real_world_scenar.md)
- [\[NeurIPS 2026\] MPDocBench-Parse: Benchmarking Practical Multi-Page Document Parsing](mpdocbench_parse_benchmarking_practical_multi_page_document_parsing.md)
- [\[AAAI 2026\] SpeakerLM: End-to-End Versatile Speaker Diarization and Recognition with Multimodal Large Language Models](../../AAAI2026/multimodal_vlm/speakerlm_end-to-end_versatile_speaker_diarization_and_recognition_with_multimod.md)
- [\[ICLR 2026\] WebDS: An End-to-End Benchmark for Web-based Data Science](../../ICLR2026/multimodal_vlm/webds_an_end-to-end_benchmark_for_web-based_data_science.md)
- [\[CVPR 2026\] MarkushGrapher-2: End-to-end Multimodal Recognition of Chemical Structures](../../CVPR2026/multimodal_vlm/markushgrapher-2_end-to-end_multimodal_recognition_of_chemical_structures.md)

</div>

<!-- RELATED:END -->
