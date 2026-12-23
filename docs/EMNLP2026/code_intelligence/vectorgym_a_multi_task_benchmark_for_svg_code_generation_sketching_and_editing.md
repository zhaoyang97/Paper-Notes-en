---
title: >-
  [Paper Note] VectorGym: A Multi-Task Benchmark for SVG Code Generation, Sketching and Editing
description: >-
  [EMNLP 2026][Code Intelligence][Vector Graphics Code] VectorGym introduces a human-annotated multi-task benchmark for SVG generation, editing, and sketching, alongside an RLRF curriculum reinforcement learning baseline.
tags:
  - EMNLP 2026
  - Code Intelligence
  - SVG Code Generation
  - Multi-Task Benchmark
  - Reinforcement Learning
date: 2026-12-01
content_hash: 87a48538fb057bb0
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/EMNLP2026/code_intelligence/vectorgym_a_multi_task_benchmark_for_svg_code_generation_sketching_and_editing/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/EMNLP2026/code_intelligence/vectorgym_a_multi_task_benchmark_for_svg_code_generation_sketching_and_editing/) for clean math rendering, diagrams, and cross-venue search.

# VectorGym: A Multi-Task Benchmark for SVG Code Generation, Sketching and Editing

**Conference**: EMNLP 2026  
**Paper**: [ACL Anthology](https://aclanthology.org/2026.emnlp-main.820/)  
**Code**: [https://github.com/ServiceNow/VectorGym](https://github.com/ServiceNow/VectorGym)  
**Area**: Code Intelligence  
**Keywords**: SVG Code Generation, Multimodal Benchmark, SVG Editing, Sketch-to-SVG, Reinforcement Learning  
**Web**: [https://en.papernotes.org/EMNLP2026/code_intelligence/vectorgym_a_multi_task_benchmark_for_svg_code_generation_sketching_and_editing/](https://en.papernotes.org/EMNLP2026/code_intelligence/vectorgym_a_multi_task_benchmark_for_svg_code_generation_sketching_and_editing/)  

## TL;DR
VectorGym establishes an expert-annotated benchmark spanning Sketch2SVG, complex multi-step SVG Editing, Text2SVG, and SVG Captioning, coupled with a rendering-reward curriculum RL baseline that pushes an 8B VLM past frontier commercial models.

## Background & Motivation
Scalable Vector Graphics (SVG) represent an indispensable foundation across modern digital design, web interfaces, and interactive applications. Unlike conventional raster images, SVGs are executable programs that explicitly model geometry, layout hierarchy, and visual styles. As Vision-Language Models (VLMs) advance in visual code synthesis, vector graphic generation has emerged as a premier testbed for assessing structured program generation and spatial reasoning. However, existing vector benchmarks exhibit severe shortcomings: prior datasets are predominantly restricted to basic icon sets or primitive shapes, and editing evaluations almost universally rely on synthetic, rule-based perturbations (e.g., global rotations, single-attribute recoloring, or rigid translations) that fail to capture real-world human design workflows.

The fundamental tension stems from the gap between synthetic evaluation and authentic design intent: real-world vector graphics require models to parse and synthesize high-order SVG primitives (such as `<text>`, `<linearGradient>`, and complex clipping paths) while performing coordinated, multi-step geometric updates under ambiguous or noisy inputs. Furthermore, conventional automated metrics based solely on pixel-level reconstruction (e.g., MSE) or coarse text-image embeddings (e.g., CLIP) fail to discern whether the underlying SVG code is syntactically sound, semantically faithful, or cleanly structured.

Addressing this deficit requires gold-standard human curation aligned with professional workflows. **Core idea: construct VectorGym, a unified multi-task benchmark spanning Sketch2SVG, multi-step SVG Editing, Text2SVG, and SVG Captioning, validated by a calibrated VLM-as-a-Judge protocol and complemented by a batch-normalized GRPO reinforcement learning baseline with curriculum scheduling.**

## Method

### Overall Architecture
VectorGym establishes a comprehensive evaluation and training ecosystem around four complementary SVG tasks. The framework comprises in-the-wild SVG collection, rigorous quality filtering, human expert annotation across diverse design modalities, task-specialized VLM-as-a-Judge evaluation, and multi-task reinforcement learning from rendering feedback (RLRF).

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}, 'subGraphTitleMargin': {'top': 8, 'bottom': 16}}}%%
flowchart TD
    A["Raw In-The-Wild SVGs<br/>GitHub SVG-Stack Subset"] --> B["Multi-Stage Curation Pipeline<br/>Token Length & Color Entropy"]
    
    subgraph S1["Human Expert Annotation Suite"]
        direction TB
        B --> C["VG-Sketch: Physical/Digital Hand Sketches"]
        B --> D["VG-Edit: Complex Multi-Step Edits"]
        B --> E["VG-Text: Precise Multi-Variant Prompts"]
        B --> F["VG-Cap: Visual and Structural Descriptions"]
    end
    
    subgraph S2["Evaluation & Optimization Suite"]
        direction TB
        C & D & E & F --> G["Task-Calibrated VLM-as-a-Judge<br/>Human Correlation Validated"]
        G --> H["Multi-Task RLRF Policy Optimization<br/>Batch-Level GRPO + Length Curriculum"]
    end
    
    H --> I["Compact Open-Source Frontier Model<br/>Qwen3-VL-8B-Gym"]
```

### Key Designs

**1. Expert-Authored Multi-Task Benchmark Suite**
To transcend the toy-like nature of synthetic benchmarks, VectorGym extracts 7,000 diverse, high-quality samples from SVG-Stack, enforcing strict filters on token lengths (2,000 to 8,000 tokens) to ensure meaningful syntactic complexity and normalized color entropy ($>0.55$) to avoid monotonous graphics. Over 20 trained annotators with backgrounds in design and coding constructed gold-standard targets:
- **VG-Sketch (Sketch2SVG)**: Evaluates vector abstraction from noisy, hand-drawn sketches (encompassing both paper pencil drawings and stylus-drawn digital sketches in monochrome and color), testing spatial deduction and geometric abstraction.
- **VG-Edit (SVG Editing)**: Explicitly bans trivial edits (e.g., simple color swaps or scaling) and enforces multi-step intent, including inserting elements from other vectors, modifying facial expressions, switching chart modalities (e.g., pie to bar chart), and restructuring layout hierarchies.
- **VG-Text and VG-Cap (Text2SVG & Captioning)**: Dual-level textual specifications incorporating explicit hexadecimal color notations and natural language descriptions, alongside reverse code comprehension that translates raw XML syntax into coherent semantic prose.

**2. Human-Calibrated VLM-as-a-Judge Protocol**
Standard automated metrics fall short when assessing code fidelity: minor coordinate translations severely penalize pixel MSE despite perfect visual correspondence, while CLIP ignores textual labels and gradient aesthetics. VectorGym formulates specialized prompt rubrics (0 to 5 scale) for each task guiding frontier VLMs to evaluate visual accuracy, semantic adherence, syntactic conciseness, and hallucination penalties. Across 674 blind human ratings provided by 17 technical experts, Pearson correlation analysis confirmed that Gemini 3 Pro achieves the strongest human alignment on VG-Sketch ($r=0.81$), VG-Cap ($r=0.70$), and VG-Text ($r=0.40$), while GPT-5.1 exhibits peak correlation on the intricate VG-Edit task ($r=0.70$).

**3. Batch-Normalized GRPO with Curriculum RLRF**
To empower compact open-source models with professional SVG manipulation capabilities, the authors fine-tune Qwen3-VL-8B across all four tasks simultaneously using Reinforcement Learning from Rendering Feedback (RLRF). For code generation tasks, the predicted SVGs are rendered into raster images, and scalar rewards are computed via DINO perceptual feature similarity, inverted MSE ($100 - \text{MSE}$), and inverted LPIPS ($100 - \text{LPIPS}$); captioning rewards are derived via BGE-M3 cosine similarity.
To stabilize multi-task optimization where standard GRPO prompt-level variance scaling causes inter-task gradient collapse, the framework normalizes centered rewards using batch-level standard deviation:
$$A_{i}^{\text{batch}} = \frac{r_i - \text{mean}_{j=1}^K \{r_j\}}{\text{std}_{j=1}^{N \times K} \{r_j\}}$$
where $K=8$ sampled rollouts per prompt and $N$ represents the prompt batch size ($1,344$ rollouts per iteration across $8 \times \text{H200}$ GPUs). Coupled with a response-length curriculum that transitions training batches from concise primitives to elaborate long-token structures, this policy update mechanism ensures balanced cross-task convergence.

## Key Experimental Results

### Main Results
Evaluating a spectrum of closed-source proprietary and open-source foundation models demonstrates VectorGym's diagnostic difficulty and highlights the gains achieved by specialized curriculum RL.

| Model Type | Model Name | VG-Sketch Score ↑ | VG-Edit Score ↑ | VG-Text Score ↑ | VG-Cap Score ↑ | VectorGym Overall ↑ |
|---|---|---|---|---|---|---|
| Open Source | Qwen2.5-VL-72B-Instruct | 55.57 | 57.52 | 40.86 | 23.13 | 44.27 |
| Open Source | GLM-4.5V (108B) | 64.23 | 68.34 | 56.25 | 39.24 | 57.02 |
| Open Source | Qwen3-VL-8B-Instruct | 64.82 | 77.89 | 55.46 | 36.78 | 58.74 |
| Open Source | Qwen3-VL-235B-Instruct | 67.52 | 80.11 | 59.68 | 41.96 | 62.32 |
| Open Source | **Qwen3-VL-8B-Gym (Ours)** | **70.72** | **82.81** | **63.60** | **47.05** | **66.05** |
| Proprietary | GPT-4o | 69.55 | 82.35 | 63.09 | 44.72 | 64.93 |
| Proprietary | Claude Sonnet 4.5 | 73.85 | 88.07 | 69.19 | 50.15 | 70.31 |
| Proprietary | GPT-5.1 | 75.69 | 87.71 | **70.68** | 51.38 | 71.36 |
| Proprietary | **Gemini 3 Pro** | **78.56** | **88.71** | 69.92 | **55.50** | **73.17** |

### Ablation & Human Correlation Study
Pearson correlation coefficients ($r$) against 674 human annotations confirm the reliability of task-specific VLM judges across 100 validation items:

| Target Task | Candidate Judge Model | Human Pearson Correlation ($r$) | Empirical Suitability |
|---|---|---|---|
| VG-Sketch | Gemini 3 Pro | 0.81 | Best overall judge; captures visual contour fidelity |
| VG-Sketch | Gemini 2.5 Flash | 0.81 | Cost-effective alternative matching top proprietary judge |
| VG-Edit | GPT-5.1 | 0.70 | Highest correlation on complex, multi-step vector operations |
| VG-Edit | Gemini 3 Pro | 0.66 | Robust runner-up with strong geometric tracking |
| VG-Edit | Qwen3-VL-235B | 0.67 | Most aligned open-source judge for editing verification |
| VG-Text | Gemini 3 Pro | 0.40 | Moderate correlation due to high creative generation variance |
| VG-Cap | Gemini 3 Pro | 0.70 | Optimal judge for reversing SVG code into natural descriptions |

### Key Findings
- **Compact Specialist Surpasses Frontier Generalists**: Fine-tuned via curriculum RLRF, the Qwen3-VL-8B-Gym model scores 66.05 overall (+7.31 over its base), cleanly outperforming the massive Qwen3-VL-235B (62.32) and surpassing GPT-4o (64.93).
- **Inherent Task Complexity Hierarchy**: The benchmark delineates a distinct task difficulty spectrum: Text2SVG (highest scores, GPT-5.1 at 93.00 VLM-Judge) > SVG Editing (intermediate, Gemini 3 Pro at 81.20) > Sketch2SVG (challenging, Gemini 3 Pro at 72.20) > SVG Captioning (most difficult, requiring code-to-semantics inversion).
- **Color Hallucination Conservatism**: Models exhibit reluctance to synthesize colors when conditioned on black-and-white sketches, faithfully reproducing monochromatic contours rather than hallucinating plausible palette fills.

## Highlights & Insights
- **Authentic Design Workflows**: VectorGym moves beyond rule-based coordinate shifts by supplying genuine hand-drawn sketches and expert multi-step edits, presenting the community with realistic visual programming challenges.
- **Closed-Loop Rendering Feedback**: Rendering SVG outputs into pixel space to derive continuous visual perceptual rewards (DINO, LPIPS) tethers model generation to actual rendered appearances, resolving syntax-valid yet visually corrupted code failures.
- **Batch-Level Reward Normalization**: Replacing prompt-local variance scaling with mini-batch variance in GRPO prevents multi-task optimization collapse, providing a reusable recipe for heterogeneous reinforcement learning.

## Limitations & Future Work
- **Domain Source Skew**: While drawn from GitHub's SVG-Stack, the dataset leans heavily toward icons, logotypes, and vector illustrations, leaving specialized industrial CAD blueprints and geospatial GIS maps under-represented.
- **Static vs. Dynamic SVGs**: Evaluation relies primarily on static raster rendering, providing limited feedback on interactive DOM event listeners, script embedding, or CSS/SMIL keyframe animations.
- **Single-Turn vs. Interactive Workflows**: Current editing targets single-turn complex instructions; extending this to multi-turn conversational design agents with intermediate rollbacks remains an open challenge.

## Related Work & Insights
- **vs UniSVG / SVGenius**: UniSVG and SVGenius rely heavily on synthetic or programmatic transformations over basic path elements; VectorGym introduces gold-standard human annotations, the novel Sketch2SVG task, and high-order primitives.
- **vs SVGEditBench (v1/v2)**: SVGEditBench is constrained to programmatic modifications on simple emoji assets; VectorGym evaluates arbitrary in-the-wild graphics under multi-step design edits.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ [Pioneering human-curated multi-task SVG suite introducing Sketch2SVG and complex multi-step editing]
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ [Extensive proprietary/open-source evaluation, thorough human correlation validation, and full RL baseline]
- Writing Quality: ⭐⭐⭐⭐⭐ [Crisp formulation, precise metric formalization, and rich qualitative visualizations]
- Value: ⭐⭐⭐⭐⭐ [Provides a definitive milestone benchmark for multimodal code generation and visual program synthesis]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ACL 2025\] CoCo-Bench: A Comprehensive Code Benchmark for Multi-task Large Language Model Evaluation](../../ACL2025/code_intelligence/coco-bench_a_comprehensive_code_benchmark_for_multi-task_large_language_model_ev.md)
- [\[ACL 2025\] TeXpert: A Multi-Level Benchmark for Evaluating LaTeX Code Generation by LLMs](../../ACL2025/code_intelligence/texpert_a_multi-level_benchmark_for_evaluating_latex_code_generation_by_llms.md)
- [\[EMNLP 2026\] Dude: A Dual-Detection Multi-Agent System for Paper-Code Discrepancy Detection](dude_a_dual_detection_multi_agent_system_for_paper_code_discrepancy_detection.md)

</div>

<!-- RELATED:END -->
