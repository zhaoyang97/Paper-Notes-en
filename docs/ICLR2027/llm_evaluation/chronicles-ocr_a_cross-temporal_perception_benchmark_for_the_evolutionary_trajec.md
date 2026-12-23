---
title: >-
  [Paper Note] Chronicles-OCR: A Cross-Temporal Perception Benchmark for the Evolutionary Trajectory of Chinese Characters
description: >-
  [ICLR 2027][LLM Evaluation][Historical OCR] Chronicles-OCR introduces a 2,800-image benchmark spanning all Seven Chinese Scripts with stage-adaptive annotations and four decoupled tasks, exposing severe VLLM bottlenecks in archaic grounding, decipherment, and fine-grained stroke perception.
tags:
  - ICLR 2027
  - LLM Evaluation
  - Historical OCR
  - Vision-Language Models
  - Digital Humanities
date: 2026-12-19
content_hash: 02b995e0abc8c325
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_evaluation/chronicles-ocr_a_cross-temporal_perception_benchmark_for_the_evolutionary_trajec/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_evaluation/chronicles-ocr_a_cross-temporal_perception_benchmark_for_the_evolutionary_trajec/) for clean math rendering, diagrams, and cross-venue search.

# Chronicles-OCR: A Cross-Temporal Perception Benchmark for the Evolutionary Trajectory of Chinese Characters

**Conference**: ICLR 2027  
**arXiv**: [2605.11960](https://arxiv.org/abs/2605.11960)  
**OpenReview**: [https://openreview.net/forum?id=bp0HEA9om7](https://openreview.net/forum?id=bp0HEA9om7)  
**Code**: [https://github.com/VirtualLUOUCAS/Chronicles-OCR](https://github.com/VirtualLUOUCAS/Chronicles-OCR)  
**Area**: LLM Evaluation  
**Keywords**: Historical OCR, VLLM Evaluation, Chinese Character Evolution, Stage-Adaptive Annotation, Digital Humanities  
**Web**: [https://en.papernotes.org/ICLR2027/llm_evaluation/chronicles-ocr_a_cross-temporal_perception_benchmark_for_the_evolutionary_trajec/](https://en.papernotes.org/ICLR2027/llm_evaluation/chronicles-ocr_a_cross-temporal_perception_benchmark_for_the_evolutionary_trajec/)  

## TL;DR
This paper introduces Chronicles-OCR, the first unified 2,800-image benchmark spanning the complete evolutionary trajectory of the "Seven Chinese Scripts," pairing a stage-adaptive annotation paradigm with four decoupled tasks to expose systematic VLLM bottlenecks in archaic grounding, character decipherment, and fine-grained stroke perception.

## Background & Motivation
Vision Large Language Models (VLLMs) have reached strong maturity on modern text-rich understanding benchmarks such as OCRBench, OmniDocBench, and OCR-Reasoning, reliably performing text localization, layout parsing, and cross-modal reasoning. Yet this proficiency rests heavily on modern typographic priors: standardized glyph topology, crisp character boundaries, and clean digital backgrounds. Moving backward through history dissolves each of these assumptions. From Regular script to Running and Cursive scripts, connected strokes and radical simplifications blur character boundaries; further back in Clerical and Seal scripts, structural topology diverges sharply from modern conventions; and in Oracle Bone and Bronze inscriptions, text manifests as unstandardized, pictographic carvings embedded in cracked tortoise shells, weathered bronze vessels, and noisy stone rubbings with unconstrained layouts.

Existing historical text datasets remain heavily fragmented and fail to capture this continuous multi-millennial distribution shift. One line of work (such as HWOBC, HUST-OBC, OBIMD, and OBI-Bench) isolates Oracle Bone Inscriptions alone, while document-level benchmarks (such as M5HisDoc and HisDoc1B) focus on mature pre-modern books. Even cross-period collections like EVOBC and GEVO-Bench restrict evaluation to cropped single-character recognition, leaving full-image spotting, historical layout parsing, and real Digital Humanities workflows untested. Without a unified benchmark across the full script timeline, the community has lacked a quantitative way to pinpoint where VLLM perception breaks down—and whether failures stem from spatial localization, glyph decipherment, or reading-order comprehension.

Through an institutional collaboration with the Key Laboratory of Oracle Bone Inscription Information Processing at Anyang Normal University, paleography scholars, and the Palace Museum, the authors assemble a balanced benchmark across all Seven Chinese Scripts (Oracle Bone, Bronze, Seal, Clerical, Regular, Running, and Cursive). **Core idea: introduce a Stage-Adaptive Annotation Paradigm tailored to the distinct visual properties of archaic versus mature scripts, and build four decoupled quantitative tasks—cross-period character spotting, visual-referring archaic recognition, ancient text parsing, and script classification—to isolate spatial grounding, morphological decipherment, and layout comprehension.**

## Method

### Overall Architecture
Chronicles-OCR follows a three-stage benchmark pipeline—expert-driven multi-media data curation, stage-adaptive annotation, and four-task decoupled evaluation—to systematically stress-test VLLMs across millennia of visual distribution shifts. First, domain experts curate 2,800 strictly balanced images spanning diverse physical artifacts across the Seven Chinese Scripts. Next, annotations branch by evolutionary stage, providing fine-grained character boxes and modern mappings for archaic scripts while using line- and paragraph-level transcriptions for mature scripts. Finally, four progressive tasks evaluate end-to-end spotting, pure morphological decipherment, sequence-level parsing, and macro-level script classification.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Historical Artifact Images<br/>Shells/Bronzes/Steles/Scrolls"] --> B["Expert-Driven Multi-Media Data Curation<br/>2,800 Balanced Seven-Script Images"]
    B --> C["Stage-Adaptive Annotation Paradigm"]
    C -->|Archaic: Oracle/Bronze/Seal| D["Single-Char Boxes + Modern Mapping + [UNK]<br/>+ Reading-Order Paragraph Transcriptions"]
    C -->|Mature: Clerical/Regular/Running/Cursive| E["Line- & Paragraph-Level<br/>Continuous Transcriptions"]
    D --> F["Four-Task Decoupled Evaluation Suite<br/>Spotting · Visual Referring · Parsing · Classification"]
    E --> F
    F --> G["Quantitative Bottleneck Diagnosis<br/>H-mean · Exact Match · NED · Acc"]
```

### Key Designs

**1. Expert-Driven Multi-Media Data Curation: ensuring historical authenticity across all Seven Scripts**

Reliable evaluation of historical writing requires authentic physical artifacts rather than web-scraped fonts or synthetic renderings that miss real-world degradation and layout noise. Chronicles-OCR therefore partitions sourcing and verification across domain-matched institutional partners: Oracle Bone images come from the Key Laboratory of Oracle Bone Inscription Information Processing at Anyang Normal University; Bronze and Seal script images are curated by paleography Master's and Ph.D. researchers; and Clerical, Regular, Running, and Cursive scripts are built in collaboration with the Palace Museum, combining archival collections with digitized real-world media including plaques, stone steles, calligraphic scrolls, and ancient paintings.

The resulting corpus comprises 2,800 images strictly balanced across the Seven Chinese Scripts, establishing the first unified benchmark covering the entire lineage from Shang-dynasty Oracle Bone inscriptions to unconstrained Cursive calligraphy. Multi-tier expert cross-verification ensures high fidelity across script labels, bounding boxes, and modern character transcriptions.

**2. Stage-Adaptive Annotation Paradigm: aligning annotation granularity with script morphology**

Applying a single uniform annotation schema across 3,000+ years of script evolution distorts evaluation. For archaic scripts (Oracle Bone, Bronze, Seal), characters appear in unconstrained spatial arrangements over heavily degraded physical media; relying solely on paragraph-level transcriptions conflates layout confusion with character decipherment failure. Conversely, mature pre-modern scripts (Clerical, Regular, Running, Cursive) generally follow continuous paragraph layouts and share foundational topological structures with modern Chinese—making character-level bounding boxes redundant and counterintuitive, particularly for continuous Cursive strokes.

Chronicles-OCR resolves this with a Stage-Adaptive Annotation Paradigm. Archaic scripts receive fine-grained character-level bounding boxes paired with modern Chinese character mappings—marking paleographically undeciphered glyphs with a uniform `[UNK]` token—alongside reading-order paragraph transcriptions. Mature scripts receive line- and paragraph-level sequence transcriptions, naturally shifting evaluation focus to continuous layout and sequence recognition.

**3. Four-Task Decoupled Evaluation Suite: isolating grounding, decipherment, layout, and style perception**

Built on these stage-adaptive annotations, Chronicles-OCR formulates four rigorous tasks grounded in practical Digital Humanities workflows while isolating visual perception from high-level semantic reasoning:

- **Cross-period Character Spotting**: Modeling automated pre-annotation for paleographers, this end-to-end task evaluates Oracle Bone, Bronze, and Seal scripts. Models must output both bounding boxes and modern character mappings for every archaic symbol; a prediction counts as a True Positive only when $\text{IoU} \ge 0.75$ and the modern character matches exactly (`[UNK]` excluded), scored via standard text-spotting H-mean.
- **Fine-grained Archaic Character Recognition**: Modeling interactive expert-in-the-loop assistance, this task uses a visual referring mechanism on the three archaic scripts by drawing a colored bounding box directly around the target glyph on the image and prompting the model to identify it (`[UNK]` never sampled). Measured by Exact Match Accuracy, it cleanly separates pure morphological decipherment from spatial grounding.
- **Ancient Text Parsing**: Targeting digital transcription across all seven scripts, this task tests whether models can follow historical layouts (e.g., right-to-left vertical columns) and transcribe text strictly in reading order. Performance is measured by paragraph-level Normalized Edit Distance (NED) after filtering `[UNK]` tokens from both sequences:

$$\text{NED}=1-\frac{D(s_{\text{pred}},s_{\text{gt}})}{\max(|s_{\text{pred}}|,|s_{\text{gt}}|)}$$

where $D(\cdot,\cdot)$ denotes Levenshtein edit distance and $s_{\text{pred}}, s_{\text{gt}}$ are the predicted and ground-truth sequences.
- **Script Classification**: Targeting automated archival cataloging across all 2,800 images, this task asks models to classify each image into one of the Seven Chinese Scripts, evaluated by overall Accuracy ($\text{Acc} = N_{\text{correct}} / N_{\text{total}}$) to probe macro-level stylistic perception.

## Key Experimental Results

### Main Results
The authors evaluate over 20 mainstream open-source and proprietary VLLMs (including explicit reasoning `"Think"` variants) under the unified protocol. Tables 1 and 2 summarize representative results on Archaic and Mature scripts from the paper's Tables 2 and 3.

**Table 1: Evaluation on Archaic Scripts (Oracle Bone, Bronze, Seal; excerpted from Table 2)**

| Model | Think | Avg Spot. (H-mean) | Avg Fine. (EM) | Avg Pars. (NED) | Avg Class. (Acc) | Oracle Fine. | Bronze Fine. | Seal Fine. |
|-------|-------|--------------------|----------------|-----------------|------------------|--------------|--------------|------------|
| Seed2.0 Pro | | **21.1** | 27.7 | 0.23 | 95.2 | 11.0 | **30.8** | 41.5 |
| Seed2.0 Pro | ✓ | 19.8 | 24.9 | 0.27 | 95.5 | 11.2 | 26.0 | 37.5 |
| Kimi K2.5 | | 6.6 | **31.9** | **0.29** | 95.2 | 11.5 | 25.8 | **58.5** |
| Seed1.8 | | 11.9 | 23.3 | 0.21 | 93.0 | 9.2 | 15.8 | 45.0 |
| Qwen3.5-A17B | | 9.7 | 22.6 | 0.22 | 88.3 | 9.1 | 17.5 | 41.3 |
| Qwen3-VL-A22B | | 7.8 | 17.5 | 0.19 | 91.8 | 5.4 | 12.2 | 35.0 |
| Gemini 3.1 Pro | ✓ | 3.4 | 22.9 | 0.18 | 92.4 | **14.0** | 22.5 | 32.2 |
| Claude Opus 4.7 | ✓ | 0.5 | 11.9 | 0.10 | 89.3 | 4.8 | 9.5 | 21.5 |
| GPT-5 | | 0.5 | 4.2 | 0.06 | 85.4 | 4.0 | 4.0 | 4.5 |
| GPT-4o | | 0.1 | 2.0 | 0.03 | 77.4 | 0.5 | 1.0 | 4.5 |

**Table 2: Evaluation on Mature Scripts (Clerical, Regular, Running, Cursive; excerpted from Table 3)**

| Model | Think | Avg Pars. (NED) | Avg Class. (Acc) | Clerical Pars. / Class. | Regular Pars. / Class. | Running Pars. / Class. | Cursive Pars. / Class. |
|-------|-------|-----------------|------------------|-------------------------|------------------------|------------------------|------------------------|
| Qwen3.5-A17B | | **0.74** | 74.5 | **0.81** / 52.0 | 0.81 / 81.3 | 0.67 / 75.3 | **0.66** / 89.4 |
| Kimi K2.5 | | 0.72 | **78.1** | 0.73 / **70.2** | 0.78 / 78.2 | 0.72 / **77.8** | **0.66** / 86.0 |
| Seed2.0 Pro | | 0.72 | **78.1** | 0.75 / 60.8 | 0.81 / 82.0 | **0.73** / 77.6 | 0.62 / 92.2 |
| Gemini 3.1 Pro | ✓ | 0.70 | 72.6 | 0.80 / 61.0 | **0.83** / 62.7 | 0.66 / 71.1 | 0.52 / **95.8** |
| Seed1.8 | | 0.69 | 73.1 | 0.68 / 45.5 | 0.79 / 92.7 | 0.69 / 71.8 | 0.61 / 82.5 |
| Qwen3-VL-A22B | | 0.67 | 70.6 | 0.69 / 36.5 | 0.73 / 95.5 | 0.66 / 68.3 | 0.59 / 82.0 |
| Claude Opus 4.7 | ✓ | 0.49 | 66.8 | 0.53 / 50.2 | 0.63 / 74.4 | 0.44 / 56.6 | 0.38 / 86.0 |
| GPT-5 | | 0.37 | 61.2 | 0.50 / 36.2 | 0.57 / 59.6 | 0.21 / 78.1 | 0.18 / 71.0 |
| GPT-4o | | 0.29 | 59.9 | 0.35 / 20.5 | 0.47 / 83.0 | 0.24 / 55.6 | 0.12 / 80.5 |

### Ablation Study
As a benchmark paper, Chronicles-OCR does not ablate a custom model architecture, but it provides a controlled paired comparison of disabling versus enabling explicit reasoning (`Think` mode) across five identical model families:

| Model | Mode | Archaic Spot. | Archaic Fine. | Archaic Pars. | Mature Pars. | Mature Class. |
|-------|------|---------------|---------------|---------------|--------------|---------------|
| Qwen3-VL-8B | Non-Think → Think | 3.4 → 1.0 | 17.3 → 9.1 | 0.18 → 0.10 | 0.66 → 0.50 | 67.5 → 50.1 |
| Qwen3-VL-A22B | Non-Think → Think | 7.8 → 2.1 | 17.5 → 13.6 | 0.19 → 0.17 | 0.67 → 0.65 | 70.6 → 66.2 |
| Kimi K2.5 | Non-Think → Think | 6.6 → 2.4 | 31.9 → 24.2 | 0.29 → 0.28 | 0.72 → 0.70 | 78.1 → 75.1 |
| Seed1.8 | Non-Think → Think | 11.9 → 9.8 | 23.3 → 19.9 | 0.21 → 0.22 | 0.69 → 0.66 | 73.1 → 72.8 |
| Seed2.0 Pro | Non-Think → Think | 21.1 → 19.8 | 27.7 → 24.9 | 0.23 → 0.27 | 0.72 → 0.72 | 78.1 → 76.8 |

### Key Findings
- **Near-total collapse on archaic spotting reveals a twofold bottleneck**: Most proprietary and open-source VLLMs (including GPT-5, Gemini 2.5 Pro, and Claude Opus 4.7) score near zero on Cross-period Character Spotting, while the strongest model (Seed2.0 Pro) reaches only 21.1 H-mean (and 3.0 on Oracle Bone). Even when visual referring removes localization entirely, the top average Exact Match accuracy peaks at just 31.9% (Kimi K2.5) and drops to 14.0% on Oracle Bone (Gemini 3.1 Pro), proving that VLLMs suffer independently from both spatial grounding failure on noisy artifacts and a severe morphological-semantic gap.
- **Script classification exhibits a striking "archaic-high, mature-low" perception paradox**: Seed2.0 Pro and Kimi K2.5 achieve 95.2%–95.5% classification accuracy on Archaic Scripts yet drop to 78.1% on Mature Scripts. Archaic artifacts offer strong macro-level textural cues (tortoise shells, bronze patina, carved steles) that allow style guessing without reading the text, whereas mature scripts share ink-on-paper media and similar topologies, exposing VLLMs' inability to perceive subtle stroke connections and cursiveness dynamics.
- **Explicit "Think" reasoning consistently degrades performance**: Across all five paired model families, turning on explicit reasoning hurts archaic spotting, fine-grained recognition, and mature script classification (e.g., Qwen3-VL-8B drops from 0.66 to 0.50 on mature parsing; Kimi K2.5 drops from 31.9 to 24.2 on archaic recognition). Qualitative inspection shows that when foundational visual perception is unreliable, verbose reasoning chains amplify uncertainty and turn tentative perception errors into confident hallucinations.
- **Chinese-centric VLLMs substantially outperform Western counterparts**: Seed2.0 Pro, Kimi K2.5, and Qwen3.5-A17B lead GPT-4o, GPT-5, and Claude Opus 4.7 by wide margins across both archaic and mature tracks, highlighting the decisive impact of pretraining coverage over historical Chinese script variations.

## Highlights & Insights
- **Visual referring cleanly decouples localization from decipherment**: Highlighting target glyphs directly on the raw artifact image separates "cannot find the character" from "cannot read the character." This diagnostic protocol transfers directly to other challenging OCR domains such as dense street signage, degraded manuscripts, or handwritten medical records.
- **Exposing the gap between macro-texture priors and micro-stroke perception**: The sharp accuracy inversion between archaic (95%+) and mature (~78%) script classification reveals that current visual encoders rely heavily on coarse global context rather than stroke-level geometry, pointing directly toward stroke-aware pretraining and evolutionary glyph alignment.
- **A concrete cautionary result on test-time reasoning under perceptual shift**: Showing that explicit reasoning consistently backfires across five model families when perception is weak underscores that reasoning cannot substitute for visual grounding—future systems must stabilize low-level perception before scaling inference-time thought.

## Limitations & Future Work
- **Zero-shot evaluation only, without adaptation baselines**: As a pure evaluation benchmark, the paper does not measure how much fine-tuning, paleographic glyph alignment, or retrieval-augmented decipherment can close the observed gaps on Chronicles-OCR.
- **Missing human expert baselines and stratified degradation breakdowns**: While qualitative failure modes are clearly illustrated, the benchmark does not report human paleographer or native-reader baselines, nor does it stratify scores by artifact degradation severity or character frequency.
- **Excluding `[UNK]` glyphs leaves undeciphered character assistance untested**: Filtering out `[UNK]` tokens ensures objective scoring, but directly advancing AI-assisted paleographic decipherment will require complementary tasks such as radical-component retrieval or candidate-mapping ranking.

## Related Work & Insights
- **vs OBI-Bench / HUST-OBC / OBIMD**: Prior Oracle Bone datasets examine a single historical slice and cannot measure robustness across continuous millennia-scale glyph evolution; Chronicles-OCR unifies all Seven Chinese Scripts under one evaluation protocol.
- **vs M5HisDoc / HisDoc1B**: Historical document OCR benchmarks primarily target mature pre-modern printed or calligraphic books and omit archaic unstandardized inscriptions; Chronicles-OCR bridges both regimes via its stage-adaptive annotation paradigm.
- **vs EVOBC / GEVO-Bench**: Existing cross-period evolution datasets focus on isolated, pre-cropped single characters stripped of physical artifact noise and layout complexity; Chronicles-OCR preserves full multi-media artifact images and jointly probes spotting, referring recognition, parsing, and classification.

## Rating
- Novelty: ⭐⭐⭐⭐☆ First unified benchmark spanning all Seven Chinese Scripts, with a well-motivated stage-adaptive annotation paradigm and visual-referring decoupling.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Comprehensive zero-shot evaluation across 20+ leading open-source and proprietary VLLMs plus paired Think-mode analyses, though human baselines and degradation-stratified metrics are absent.
- Writing Quality: ⭐⭐⭐⭐☆ Clear motivation, crisp task definitions, and insightful diagnosis of both the classification paradox and reasoning degradation.
- Value: ⭐⭐⭐⭐⭐ Provides an authoritative, expert-verified foundation for evaluating cross-temporal visual perception and advancing Digital Humanities AI.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ACL 2025\] KITAB-Bench: A Comprehensive Multi-Domain Benchmark for Arabic OCR and Document Understanding](../../ACL2025/llm_evaluation/kitab-bench_a_comprehensive_multi-domain_benchmark_for_arabic_ocr_and_document_u.md)
- [\[NeurIPS 2026\] Benchmark for Assessing Olfactory Perception of Large Language Models](../../NeurIPS2026/llm_evaluation/benchmark_for_assessing_olfactory_perception_of_large_language_models.md)
- [\[ACL 2026\] DiningBench: A Hierarchical Multi-view Benchmark for Perception and Reasoning in the Dietary Domain](../../ACL2026/llm_evaluation/diningbench_a_hierarchical_multi-view_benchmark_for_perception_and_reasoning_in_.md)
- [\[NeurIPS 2025\] PARROT: A Benchmark for Evaluating LLMs in Cross-System SQL Translation](../../NeurIPS2025/llm_evaluation/parrot_a_benchmark_for_evaluating_llms_in_cross-system_sql_translation.md)
- [\[ICML 2026\] DEI: Diversity in Evolutionary Inference for Quality-Diversity Search](../../ICML2026/llm_evaluation/dei_diversity_in_evolutionary_inference_for_quality-diversity_search.md)

</div>

<!-- RELATED:END -->
