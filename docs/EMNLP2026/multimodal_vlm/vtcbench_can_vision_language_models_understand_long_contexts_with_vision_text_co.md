---
title: >-
  [Paper Note] VTCBench: Can Vision-Language Models Understand Long Contexts with Vision-Text Compression?
description: >-
  [EMNLP 2026][Multimodal VLM][Vision-Text Compression] The first benchmark systematically evaluating VLMs under vision-text compression (VTC) across retrieval, reasoning, and memory, revealing that visual tokenization severely degrades long-range associative reasoning.
tags:
  - EMNLP 2026
  - Multimodal VLM
  - Vision-Text Compression
  - Long Context
  - Vision-Language Models
date: 2026-11-08
content_hash: ab6fa615760e40c1
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/EMNLP2026/multimodal_vlm/vtcbench_can_vision_language_models_understand_long_contexts_with_vision_text_co/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/EMNLP2026/multimodal_vlm/vtcbench_can_vision_language_models_understand_long_contexts_with_vision_text_co/) for clean math rendering, diagrams, and cross-venue search.

# VTCBench: Can Vision-Language Models Understand Long Contexts with Vision-Text Compression?

**Conference**: EMNLP 2026  
**Paper**: [ACL Anthology](https://aclanthology.org/2026.emnlp-main.145/)  
**Code**: [https://moenupa.github.io/VTCBench/](https://moenupa.github.io/VTCBench/)  
**Area**: Multimodal VLM  
**Keywords**: Vision-Text Compression, Vision-Language Models, Long-Context Understanding, Associative Reasoning, Optical Context Compression  
**Web**: [https://en.papernotes.org/EMNLP2026/multimodal_vlm/vtcbench_can_vision_language_models_understand_long_contexts_with_vision_text_co/](https://en.papernotes.org/EMNLP2026/multimodal_vlm/vtcbench_can_vision_language_models_understand_long_contexts_with_vision_text_co/)  

## TL;DR

This paper introduces VTCBench and its typographic variant VTCBench-Wild, the first comprehensive benchmarks probing vision-language models under vision-text compression (VTC) across retrieval, associative reasoning, and multi-turn dialogue memory, demonstrating that while VLMs handle simple literal retrieval at short contexts, performance drops precipitously on long-range semantic reasoning—a failure driven predominantly by reasoning over visual tokens rather than OCR perception errors.

## Background & Motivation

As large language models scale toward ultra-long context windows, the quadratic computational complexity and ballooning key-value cache memory overhead of standard Transformer self-attention present severe operational and economic bottlenecks. In response, vision-text compression (VTC, also known as context optical compression, exemplified by DeepSeek-OCR and Glyph) has emerged as an attractive cross-modal alternative: by rendering lengthy text documents into dense two-dimensional image sequences and encoding them via a vision encoder into visual tokens, VTC achieves 2×–10× input token compression ratios and significantly boosts request throughput.

However, whether this high-density visual mapping preserves core long-context comprehension capabilities has remained largely unverified. Prior evaluations of VTC frameworks predominantly focused on low-level OCR precision or standard short-to-medium benchmarks. Even when testing long contexts, existing setups rely almost exclusively on exact lexical matches between queries and context, such as standard Needle-In-A-Haystack (NIAH) tests. In realistic long-document comprehension, models must link dispersed evidence, perform associative deduction without direct literal overlap, and maintain conversational memory across extensive multi-turn interactions. When continuous language is compressed into spatial visual grids, it remains unclear whether VLMs truly understand the underlying information or merely act as fragile local character extractors.

This diagnostic gap is compounded by the substantial architectural disparities across modern VLMs, where tile resolutions, patch sizes, and visual token counts vary widely. Without carefully controlling for compression ratios and typography, empirical results conflate rendering artifacts with intrinsic cognitive limits. **The core idea is to establish a rigorous, decoupled benchmarking framework—VTCBench and its wild typographic extension VTCBench-Wild—evaluating 1k–32k context lengths across retrieval, zero-lexical-overlap associative reasoning, and dialogue memory, paired with perception-reasoning decoupling experiments to diagnose the true cognitive ceiling of vision-text compression.**

## Method

### Overall Architecture

The evaluation framework of VTCBench models vision-text compression as a parameterized composite mapping. Given an input text $T$ of $N_T$ tokens, a rendering operator $R$ typesets and converts the text into $m$ images $I = R(T)$, which are then processed by the VLM vision encoder and projector $\Phi_{\text{VLM}}$ into $N_I$ visual tokens. The compression ratio is defined as $r_{\text{VTC}} = N_T / N_I$. Because $r_{\text{VTC}}$ is jointly dictated by the rendering hyperparameters (font size, font family, line height, margins) and the specific patchification scheme of $\Phi_{\text{VLM}}$, fair assessment requires decoupling these variables.

To systematically probe VLM capabilities under this cross-modal paradigm, VTCBench establishes two complementary protocols (Predefined VTC Ratio and Predefined VTC Rendering) evaluated across three distinct tasks. It further incorporates VTCBench-Wild to test typographical robustness, accompanied by diagnostic ablations isolating OCR perception from multi-modal reasoning. The pipeline flows from raw multi-turn and document context through controlled rendering, task execution, and attribution analysis:

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Raw Document & Dialogue Context"] --> B["Dual Evaluation Protocols<br/>Fixed Compression Ratio vs Fixed Rendering Preset"]
    B --> C["Three-Dimensional Task Matrix<br/>Retrieval · Zero-Overlap Reasoning · Dialogue Memory"]
    C --> D["VTCBench-Wild<br/>99 Typographic Configurations & Pure-Text Controls"]
    D --> E["Diagnostic Attribution & Alignment<br/>Perception-Reasoning Decoupling · Thumbnail Penalties · GSPO RL"]
    E --> F["Diagnostic Insights & Next-Gen VLM Guidelines"]
```

### Key Designs

**1. Dual Evaluation Protocols: Decoupling Compression Budget from Rendering Layout**

Different VLM vision frontends produce radically different numbers of visual tokens for identical image resolutions (e.g., Qwen2.5-VL yields 1024 tokens for an $896 \times 896$ image via NaViT dynamic resolution; Qwen3-VL produces 784 tokens via SigLIP2; InternVL3.5 generates 1280 tokens due to $448 \times 448$ tiling plus a global thumbnail). Evaluating all models on identical images forces widely divergent compression budgets upon them, whereas fixing token counts forces disparate rendering densities.

VTCBench resolves this tension through two complementary protocols. Under the *Predefined VTC Ratio* setting, the compression budget is held constant at $r_{\text{VTC}} \approx 2.0$. By modeling the relationship between character bounding areas and rendered tokens, the system derives an inverse relationship between target compression and font size:
$$\text{fontsize} \propto \sqrt{\frac{1}{r_{\text{VTC}}}}$$
This dynamic formula adjusts font sizes per model architecture to guarantee an apple-to-apple comparison under equal token budgets. Conversely, the *Predefined VTC Rendering* protocol fixes the typography operator to standard presets ($R_{\text{plain}}$ with 12pt Helvetica, 96 DPI, line-height 1.2, and zero margins on $896 \times 896$ canvases; $R_{\text{chat}}$ with styled conversation bubbles), subjecting all architectures to identical image inputs to test intrinsic visual processing efficiency.

**2. Three-Dimensional Long-Context Task Matrix: Probing Perception, Logic, and State Retention**

To evaluate cognitive depth rather than surface pattern matching, VTCBench spans three progressive dimensions:
- **VTC-Retrieval (Visual NIAH)**: Injects key-value pairs into distractors (Paul Graham essays) across 1k, 2k, 4k, 8k, 16k, and 32k text-token context lengths at 11 needle placement depths (0% to 100%). It comprises four subtasks: Single NIAH (S-NIAH), Multi-keys NIAH (MK-NIAH), Multi-values NIAH (MV-NIAH, testing high-recall aggregation of multiple values for one key), and Multi-queries NIAH (MQ-NIAH).
- **VTC-Reasoning (Associative NIAH)**: Enforces **Zero Lexical Overlap** between the query and the embedded needle fact to eliminate literal character matching shortcuts. Across ten diverse knowledge domains (e.g., unusual landmarks, dietary restrictions, specialized chemical reactions), queries and facts are connected strictly through implicit commonsense or expert associations (e.g., querying "Which character cannot eat fish-based meals?" when the hidden text states "There was a vegan guest, named Katie").
- **VTC-Memory (Long-Range Dialogue Memory)**: Adapting the multi-turn conversational corpus LoCoMo, this task renders multi-session dialogues into simulated messaging layouts ($R_{\text{chat}}$). It benchmarks Single-Hop (SH), Multi-Hop (MH), Temporal ordering (TP), and Open-Domain (OD) questions, testing whether models can maintain, index, and synthesize extended agent memory.

**3. VTCBench-Wild: Typographic Robustness and Pure-Text Baseline Controls**

Real-world deployment inevitably encounters unpredictable document formatting. VTCBench-Wild systematically samples from 99 distinct CSS rendering configurations (combining 11 font sizes from 10px to 20px, 3 font families including Times New Roman, Helvetica, and Courier New, and 3 line heights from 1.0 to 1.5). By uniformly selecting 2,200 instances from over 2.8 million possible combinations (800 retrieval, 800 reasoning, 600 memory), VTCBench-Wild evaluates typographical sensitivity. Crucially, every model is evaluated in both visual-text (VT) and pure-text (Text) modes, allowing researchers to isolate the exact performance penalty induced by the VTC pipeline ($\Delta = \text{VT} - \text{Text}$).

**4. Diagnostic Attribution: Perception-Reasoning Decoupling and Alignment Mitigation**

To uncover why models fail under VTC, the authors introduce targeted attribution probes:
- **Decoupling Perception from Reasoning**: The authors compare three input regimes: direct VTC images, pure-text inputs, and a two-hop "OCR-Text" strategy where the VLM first transcribes the rendered text back to tokens and then reasons purely in the text domain. The fact that the performance drop from Text to VTC is substantially larger than from Text to OCR-Text pinpoints the primary bottleneck: the language backbone struggles to execute complex semantic binding over spatial visual tokens, rather than failing to read the characters.
- **Architectural Mismatches & Thumbnail Penalties**: Detailed examination shows that architectures relying on global low-resolution thumbnails (e.g., InternVL3.5 allocating 256 tokens to a global thumbnail) waste up to 20% of their visual budget, because downsampling dense text produces unreadable mosaic artifacts rather than helpful macroscopic layout cues.
- **Over-Conservative Alignment & RL Fine-Tuning**: Advanced models (such as Qwen3-VL) exhibit severe refusal rates (>60%) on VTC-Reasoning due to safety alignments misclassifying zero-overlap prompts as unanswerable queries. To demonstrate feasibility, the authors synthesize 200 associative data pairs into 1.5k RL training examples and apply Group Sequence Policy Optimization (GSPO) to Qwen3-VL-8B. This single intervention slashes the refusal rate from 37% to 0.2% and elevates reasoning accuracy from 11.50% to 75.13%.

## Key Experimental Results

### Main Results

The table below summarizes model accuracy across VTCBench tasks under the Predefined Compression Ratio ($r_{\text{VTC}} \approx 2.0$) compared against text-only LLM upper bounds (compiled from Table 1 of the paper):

| Model | Input Modality / $r_{\text{VTC}}$ | Retrieval 1k | Retrieval 4k | Retrieval 16k | Retrieval 32k | Reasoning 1k | Reasoning 4k | Reasoning 16k | Reasoning 32k | Memory (SH) | Memory (MH) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3-8B (LLM) | Text (-) | 98.86 | 96.82 | 96.59 | 95.57 | 94.18 | 66.18 | 36.18 | 17.45 | 52.55 | 30.23 |
| GPT-5 (LLM) | Text (-) | 99.77 | 98.41 | 90.91 | 96.82 | 98.36 | 88.36 | 75.82 | 62.18 | 67.75 | 40.34 |
| GPT-5 | VTC (2.00) | 81.93 | 71.14 | 60.68 | 57.16 | 58.73 | 25.64 | 25.00 | 22.73 | 50.41 | 30.81 |
| Qwen3-VL-235B-A22B | VTC (2.00) | 97.16 | 94.77 | 91.21 | 81.34 | 23.27 | 19.82 | 11.82 | 8.91 | 45.10 | 32.62 |
| Qwen3-VL-8B | VTC (2.00) | 95.23 | 87.39 | 86.93 | 79.59 | 23.27 | 18.18 | 6.73 | 4.18 | 46.09 | 29.31 |
| Qwen2.5-VL-72B | VTC (2.00) | 88.98 | 87.73 | 82.27 | 76.48 | 52.79 | 33.29 | 15.61 | 9.52 | 55.55 | 31.61 |
| Glyph | VTC (2.00) | 91.48 | 84.89 | 80.46 | 75.68 | 40.09 | 17.65 | 9.12 | 5.05 | 4.10 | 2.43 |
| InternVL3.5-38B | VTC (2.00) | 20.11 | 11.82 | 9.78 | 9.89 | 4.18 | 3.27 | 1.09 | 0.18 | 40.96 | 27.92 |

### Ablation Study & In-Depth Diagnostics

VTCBench-Wild directly contrasts visual-text mode against pure-text mode, while ablation experiments isolate perception from reasoning and highlight the impact of RL post-training (compiled from Tables 2, 5, and S7 of the paper):

| Experiment / Setting | Configuration / Model | Retrieval (%) | Reasoning (%) | Memory (%) | Overall / Gap (%) |
|---|---|---|---|---|---|
| **VTC-Wild Modality Gap** | Gemini-3-Pro (VT / Text) | 99.88 / 100.00 | 97.63 / 99.64 | 58.00 / 64.67 | 87.64 / 90.23 (↓2.59) |
| **VTC-Wild Modality Gap** | GPT-5 (VT / Text) | 72.63 / 100.00 | 62.88 / 81.25 | 43.83 / 65.33 | 61.23 / 83.73 (↓22.50) |
| **VTC-Wild Modality Gap** | Claude-Sonnet-4.5 (VT / Text) | 76.00 / 99.81 | 10.88 / 81.62 | 42.83 / 70.50 | 43.27 / 85.20 (↓41.93) |
| **VTC-Wild Modality Gap** | Qwen2.5-VL-72B (VT / Text) | 91.50 / 99.69 | 37.50 / 46.38 | 38.33 / 53.17 | 57.36 / 67.62 (↓10.25) |
| **VTC-Wild Modality Gap** | InternVL3.5-38B (VT / Text) | 45.81 / 98.50 | 8.75 / 47.88 | 22.33 / 52.00 | 25.93 / 67.41 (↓41.48) |
| **Perception vs. Reasoning** | Qwen3-VL-8B (Pure Text) | - | 58.00 | - | Baseline |
| **Perception vs. Reasoning** | Qwen3-VL-8B (End-to-End VTC) | - | 11.50 | - | ↓46.50 (Severe drop) |
| **Perception vs. Reasoning** | Qwen3-VL-8B (Two-Hop OCR-Text) | - | 40.63 | - | ↓17.37 (Largely restored) |
| **RL Post-Training (GSPO)** | Qwen3-VL-8B (Original) | 89.00 | 11.50 | 33.67 | 45.73 (37% Refusal) |
| **RL Post-Training (GSPO)** | Qwen3-VL-8B + VTC-GSPO | 91.38 (↑2.38) | 75.13 (↑63.63) | 33.50 (↓0.17) | 69.68 (↑23.95, 0.2% Refusal) |

### Key Findings

- **Literal Retrieval Conceals Cognitive Degradation**: Advanced VLMs attain 80%–95% accuracy on short-to-moderate literal retrieval, misleading observers into believing that VTC is universally viable. When tested on VTC-Reasoning without lexical overlap, performance drops precipitously to near-random levels across open-weight models, proving that basic text perception does not translate to semantic synthesis.
- **The Core Bottleneck is Reasoning Over Visual Tokens**: The OCR-Text ablation reveals that converting rendered text back to tokens recovers over 60% of the lost reasoning performance (climbing from 11.50% to 40.63%). Thus, the limitation stems from the language backbone's inability to execute multi-step symbolic reasoning over dense 2D continuous patches.
- **Gemini-3-Pro Demonstrates VTC Feasibility**: While most models suffer 20–42 point drops under VTC, Gemini-3-Pro maintains near-parity with its pure-text ceiling (overall score 87.64% vs 90.23%, a gap of only 2.59%), proving that long-context comprehension under vision-text compression is technically achievable with optimized multimodal architectures and objectives.
- **Amplified Lost-in-the-Middle Effect**: The positional U-curve is drastically more severe in VTC than in textual NIAH. At 16k context, Qwen2.5-VL-72B retains over 40% accuracy at extreme boundaries (0% and 100% depth) but collapses to 3.4% in the middle, rendering the central visual context virtually inaccessible for multi-hop deduction.

## Highlights & Insights

- **Zero-Lexical-Overlap Visual Needle Design**: By removing all shared root words and literal lexical cues between questions and context, VTC-Reasoning establishes a rigorous methodology that separates true cross-modal contextual understanding from shallow character matching.
- **The Elegant Decoupling via OCR-Text Cascading**: Comparing end-to-end VTC against the OCR-Text pipeline provides definitive empirical proof that the bottleneck lies in semantic reasoning over visual embeddings rather than optical character recognition error.
- **Resolution of Alignment Refusals via GSPO**: Demonstrating that modern safety-tuned VLMs reflexively refuse implicit visual questions, and showing that a modest curriculum of 1.5k RL examples using GSPO restores reasoning accuracy from 11.50% to 75.13%, offers an actionable blueprint for post-training long-context VLMs.

## Limitations & Future Work

- **Linguistic and Structural Scope**: The current benchmark evaluates only English general-domain prose, omitting non-Latin scripts (e.g., logographic Chinese or cursive Arabic) and dense, structured formats such as source code, complex mathematical formulas, and financial tables.
- **API Preprocessing Confounders**: Proprietary commercial APIs (e.g., GPT-5, Claude) function as black boxes whose internal server-side image downscaling, compression codecs, or tile-count limits may introduce confounding variables into typographic robustness analyses.
- **Future Directions**: Developing specialized pretraining objectives that encourage transformer backbones to perform symbolic and relational bindings over 2D continuous visual representations, alongside token-efficient architectures that eliminate wasteful global thumbnails for document images.

## Related Work & Insights

- **vs DeepSeek-OCR / Glyph**: Pioneering systems that demonstrated the feasibility of optical context compression for token efficiency; VTCBench serves as their necessary diagnostic counterpart, revealing that their high OCR precision does not prevent severe failures on long-range associative reasoning.
- **vs RULER / NoLiMa**: Textual long-context benchmarks that introduced multi-query and associative NIAH; VTCBench elevates these paradigms to the visual rendering domain while formalizing typographic controls and compression ratio decoupling.

## Rating

- Novelty: ⭐⭐⭐⭐⭐ Establishes the first systematic benchmarking framework for long-context vision-text compression, identifying critical vulnerabilities in contemporary multimodal architectures.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorously evaluates 16 proprietary and open-weight models across dual protocols, 99 typographic configurations, and fine-grained attribution ablations.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally structured narrative with clear problem formulation, elegant diagnostic experiments, and comprehensive visual analysis.
- Value: ⭐⭐⭐⭐⭐ Delivers vital empirical insights and design principles for building scalable, next-generation long-context vision-language models.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ACL 2025\] NegVQA: Can Vision Language Models Understand Negation?](../../ACL2025/multimodal_vlm/negvqa_can_vision_language_models_understand_negation.md)
- [\[ACL 2025\] Can Vision Language Models Understand Mimed Actions?](../../ACL2025/multimodal_vlm/can_vision_language_models_understand_mimed_actions.md)

</div>

<!-- RELATED:END -->
