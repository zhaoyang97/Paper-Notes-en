---
title: >-
  [Paper Note] Benchmarking Multimodal Mathematical Reasoning with Explicit Visual Dependency
description: >-
  [VLM Reasoning] Overall Framework The design, curation, and evaluation pipeline of VCBench encompasses systematic textbook mining, multi-image dependency filtering, translation and double-blind human verification, co
tags:
  - "VLM Reasoning"
date: "2026-08-24"
content_hash: c18e6b1585ccf28f
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/vlm_reasoning/benchmarking_multimodal_mathematical_reasoning_with_explicit_visual_dependency/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/vlm_reasoning/benchmarking_multimodal_mathematical_reasoning_with_explicit_visual_dependency/) for clean math rendering, diagrams, and cross-venue search.

# Benchmarking Multimodal Mathematical Reasoning with Explicit Visual Dependency

**Web**: [https://en.papernotes.org/NeurIPS2026/vlm_reasoning/benchmarking_multimodal_mathematical_reasoning_with_explicit_visual_dependency/](https://en.papernotes.org/NeurIPS2026/vlm_reasoning/benchmarking_multimodal_mathematical_reasoning_with_explicit_visual_dependency/)  

## Paper Overview

Existing multimodal mathematical reasoning benchmarks for Large Vision-Language Models (LVLMs), such as MathVista, MathVision, and GeoQA, predominantly focus on knowledge-centric evaluations characterized by advanced mathematical theorems, complex formulas, and high-school or competition-level problems. Such evaluation setups frequently mask fundamental limitations in visual perception and inter-image relational reasoning, allowing models to bypass visual perception through language-only pre-trained parametric priors. To address this gap, this paper introduces **VCBench**, a diagnostic benchmark specifically targeting multimodal mathematical reasoning with **explicit visual dependencies** at the elementary school level (grades 1–6). Curated from Chinese elementary school mathematics textbooks, VCBench strictly selects problems that require at least two images and possess unique, unambiguous solutions. The benchmark comprises 1,720 multiple-choice questions accompanied by 6,697 images (averaging 3.9 images per question, with a maximum of 18 images), systematically spanning 6 cognitive domains and 17 fine-grained subtasks across 5 core competencies (temporal, spatial, geometric, logical reasoning, and pattern recognition). Across an extensive empirical evaluation of 26 state-of-the-art LVLMs, human participants attain an average accuracy of 93.30%, whereas the strongest multimodal models (Gemini-2.0-Flash at 49.77% and Qwen2.5-VL-72B at 48.08%) fail to surpass the 50% accuracy threshold. Comparative analyses between multi-image and single-image composite settings reveal a pronounced single-image bias in general LVLMs (averaging +42.3% improvement when stitched into a single image), whereas dedicated interleaved models exhibit the reverse trend. Furthermore, fine-grained error attribution demonstrates that low-level visual perception errors predominate across architectures (accounting for up to 62% of errors in Gemini-2.0-Flash), uncovering a significant bottleneck in current models' perceptual grounding and commonsense visual reasoning.

## TL;DR

A multimodal math benchmark cannot isolate visual reasoning if formulas and question text are sufficient. VCBench uses elementary problems with explicit visual dependencies, collecting 1,720 questions and 6,697 images. In the reported evaluation, the best model scored 49.77% while humans reached 93.30%.

## Background & Motivation

Large Vision-Language Models (LVLMs) have achieved remarkable progress across visual question answering, captioning, and multimodal instruction following. However, within visual mathematical reasoning, the majority of existing benchmarks prioritize knowledge-intensive tasks, such as olympiad-level geometry, advanced calculus, or symbolic algebra. This conventional paradigm suffers from two fundamental limitations:
1. **Confounding from Pre-trained Language Priors**: Knowledge-centric benchmarks heavily test domain-specific formalisms that large language models encounter in large quantities during text-based pre-training. Consequently, models can exploit linguistic shortcuts, memorized solution patterns, or textual heuristics to answer correctly even when visual inputs are completely ignored, misunderstood, or hallucinated.
2. **Neglect of Explicit Multi-Image Visual Dependencies and Elementary Cognitive Common Sense**: Human cognitive development demonstrates that young children develop visual perceptual reasoning, spatial transformations, reading clock hands, and sequence pattern recognition well before acquiring formal geometric axioms or advanced algebraic techniques. In elementary mathematics, solutions explicitly depend on perceiving and integrating visual elements across multiple discrete images (e.g., comparing sequential clock faces, folding 2D nets into 3D cubes, or deducing relative weights across multiple balance scales). 

Existing benchmarks predominantly feature single-image problems or treat multi-image reasoning tangentially. Consequently, whether modern LVLMs possess foundational multimodal reasoning grounded in explicit visual dependencies remains insufficiently explored. To advance toward generalizable cognitive capabilities in Artificial General Intelligence (AGI), this work establishes VCBench to assess elementary multimodal mathematical reasoning where visual integration across multiple images is indispensable.

## Method Details

### Overall Framework

The design, curation, and evaluation pipeline of VCBench encompasses systematic textbook mining, multi-image dependency filtering, translation and double-blind human verification, cognitive domain taxonomy mapping, comparative discrete vs. composite layout evaluation, and five-dimensional error attribution. The conceptual system architecture is illustrated below:

```mermaid
flowchart TD
    A[Elementary Math Textbooks Grades 1-6] --> B[Filter: Multi-Image Dependency >=2 Images & Unique Answer]
    B --> C[Preprocessing: Filter Non-English Content & Remove Visual Ambiguity]
    C --> D[LLM Translation & Expert Verification: Controlled 2,312 Vocabulary]
    D --> E[VCBench Benchmark: 1,720 MCQs / 6,697 Images / Avg. 3.9 Images/Question]
    E --> F1[Six Cognitive Domains Taxonomy]
    E --> F2[Five Core Competency Mappings]
    F1 --> G1[Time & Calendar: Calendar, Clock]
    F1 --> G2[Space & Location: Direction, Location, Place]
    F1 --> G3[Geometry & Shapes: Angle, Quad, Rectangular, Shape, Triangle]
    F1 --> G4[Objects & Motion: Cube, Move]
    F1 --> G5[Reasoning & Observation: Reasoning, Observe]
    F1 --> G6[Organization & Pattern: Organize, Pattern, Weight]
    F2 --> H[Temporal / Spatial / Geometric / Logical / Pattern Recognition]
    E --> I1[Multi-Image Interleaved Evaluation Protocol]
    E --> I2[Single-Image Composite Grid Evaluation Protocol]
    I1 & I2 --> J[Evaluation of 26 State-of-the-Art LVLMs]
    J --> K[Fine-Grained Error Attribution: Perception/Calculation/Context/Logic/Consolidation]
```

### Key Designs

**1. Explicit Multi-Image Visual Dependency Curation and Quality Control**: Sourced from standardized Chinese elementary school mathematics textbooks across grades 1 through 6, candidate problems are strictly filtered to retain only those containing at least 2 distinct visual figures. This ensures that arriving at the correct solution requires cross-referencing, comparing, or synthetically reasoning across multiple visual inputs, eliminating single-image shortcuts. To enable deterministic, objective evaluation without open-ended generative ambiguity, only problems with unique, unambiguous choices are retained in multiple-choice format. Following extraction, questions are translated into English using large language models and subjected to rigorous human verification. Any instances containing non-English visual text, degraded resolution, or ambiguous instructions are eliminated. The total benchmark vocabulary is strictly constrained to 2,312 unique words, and the average question length is limited to 136.2 characters, ensuring linguistic conciseness so that evaluation strictly targets visual reasoning rather than language comprehension.

**2. Decoupled Taxonomy of Six Cognitive Domains and Five Core Competencies**: VCBench organizes elementary visual mathematical problems into six overarching cognitive domains comprising 17 granular subcategories:
- **Time and Calendar**: Subdivided into Calendar and Clock, evaluating temporal intervals, rotational angle increments of clock hands, and cyclic calendar arithmetic;
- **Space and Location**: Subdivided into Direction, Location, and Place, testing relative coordinate frames, orientation shifts, and topological spatial layout navigation;
- **Geometry and Shapes**: Subdivided into Angle, Quad, Rectangular, Shape, and Triangle, evaluating geometric decomposition, polygon properties, and shape transformation invariance;
- **Objects and Motion**: Subdivided into Cube and Move, assessing 3D perspective projection, 2D-to-3D net folding, rigid-body translations, reflections, and kinematic paths;
- **Reasoning and Observation**: Subdivided into Reasoning and Observe, probing fine-grained visual comparison, distracter suppression, and inductive-deductive visual logic;
- **Organization and Pattern**: Subdivided into Organize, Pattern, and Weight, evaluating spatial sequence progression, periodic visual repetitions, and balance-scale weight equivalence substitution.
These 17 subcategories correspond to five foundational cognitive capabilities: temporal reasoning, spatial reasoning, geometric reasoning, logical reasoning, and pattern recognition.

**3. Comparative Multi-Image vs. Single-Image Composite Probing Protocol**: To decouple whether model failures stem from limitations in visual token processing across interleaved inputs or from fundamental deficits in geometric/spatial cognitive reasoning, VCBench implements dual evaluation protocols. In the default **Multi-Image Setting**, images are ingested as separate visual inputs interleaved with text prompts (averaging 3.9 images, reaching up to 18 images). In the **Single-Image Setting**, all images associated with a question are stitched into a single unified composite canvas. By comparing model accuracy across both formats, the benchmark measures the single-image performance improvement ratio, diagnosing whether a model suffers from cross-image attention dispersion or inherent perceptual blindness.

**4. Five-Dimensional Fine-Grained Cognitive Error Attribution Mechanism**: Moving beyond scalar accuracy metrics, the authors conduct manual error classification across leading models (GPT-4o, Claude-3.7-Sonnet, Gemini-2.0-Flash, and QVQ-72B), categorizing failures into five mutually exclusive types:
- **Visual Perception Error**: Misinterpretation or failure to recognize fundamental visual attributes (e.g., misreading clock hands, miscounting cube faces, or misidentifying shape orientations);
- **Calculation Error**: Arithmetic mistakes during numeric operations despite correct visual understanding;
- **Contextual Misinterpretation**: Misreading textual conditions or incorporating irrelevant textual information;
- **Logical Error**: Flawed deductive or inductive reasoning steps despite correct visual extraction;
- **Answer Consolidation Error**: Failure to output a definitive selection, generating conflicting choices, or failing to format the required option token.

### A Concrete Walkthrough Example

Consider a representative problem from the **Cube** subcategory in VCBench:
- **Text Prompt**: "Which of the following folded cubes can be formed by the net shown in the first image?"
- **Image Inputs**: Image 1 depicts a 2D planar net composed of 6 squares arranged in a cross configuration, each square displaying a distinctive symbol or texture. Images 2, 3, and 4 (options A, B, and C) depict 3D perspective views of folded cubes displaying three visible faces under varying rotations.
- **Reasoning Process**:
  1. The model must analyze Image 1 to identify topological adjacency and opposite-face pairs (e.g., face 1 is opposite to face 3, face 2 is opposite to face 4);
  2. The model must map each candidate cube in Images 2–4 into a shared 3D coordinate frame, checking whether the relative orientations and cyclical order of adjacent faces match the 2D planar net;
  3. If the model cannot ground the visual layout across multiple images, it collapses into random guessing;
  4. The model consolidates the deduction and selects the single geometrically valid folded cube.

### Loss Function / Training Strategy

As an evaluation benchmark, VCBench does not involve model training or loss optimization. However, to guarantee rigorous, reproducible, and standardized inference across 26 commercial closed-source, open-source, and math-specialist models, the following execution protocols are enforced:
1. **Standardized Inference Hyperparameters**: All closed-source commercial APIs (GPT-4o, GPT-4o-mini, Claude-3.7-Sonnet, Gemini-2.0-Flash, Qwen-VL-Max) are evaluated with decoding temperature $T = 0.2$ and maximum output token length of 1,024 (QVQ-72B-Preview is allocated 2,048 tokens). Open-source models deployed via vLLM adhere to `do_sample=True, temperature=0.2, max_new_tokens=1024`.
2. **Evaluation Prompts**: Evaluations are conducted under standard Direct Zero-Shot prompting as well as Chain-of-Thought (CoT) prompting instructing step-by-step reasoning prior to stating `The answer is (X)`.
3. **Deterministic Choice Parsing**: Output responses are parsed using rule-based regular expressions supplemented by a standardized LLM evaluation prompt to extract the final predicted option without penalizing minor textual formatting variations.

## Experimental Results and Analysis

### Main Results in the Multi-Image Setting

VCBench evaluates 26 vision-language models across the 17 subcategories. The table below presents human baselines, random guessing, and representative models under the multi-image setting (extracted from Table 2 of the original paper):

| Model Category | Model Name | Time & Calendar (Avg) | Space & Location (Avg) | Geometry & Shapes (Avg) | Objects & Motion (Avg) | Reasoning & Obs. (Avg) | Org. & Pattern (Avg) | Overall Avg. |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Reference** | Random Guess | 33.06 | 29.38 | 29.73 | 28.86 | 31.37 | 31.61 | 29.83 |
| **Human** | Human Baseline | 98.00 | 96.84 | 95.11 | 96.15 | 96.80 | 96.24 | **93.30** |
| **Closed-Source** | GPT-4o-mini | 70.33 | 30.60 | 41.31 | 35.22 | 14.34 | 67.13 | 34.88 |
| | GPT-4o | 70.00 | 39.15 | 47.78 | 44.02 | 60.64 | 64.64 | 40.29 |
| | Claude-3.7-Sonnet | 75.00 | 67.95 | 59.85 | 53.85 | 65.64 | 76.62 | 46.63 |
| | Qwen-VL-Max | 23.34 | 36.33 | 58.07 | 58.41 | 42.64 | 69.22 | 47.03 |
| | Gemini-2.0-Flash | 85.00 | 48.12 | 62.63 | 56.64 | 37.77 | 73.52 | **49.77** |
| **Open-Source** | LLaMA-3.2-90B | 22.34 | 42.74 | 28.51 | 26.39 | 12.79 | 20.44 | 25.41 |
| | InternVL2.5-78B | 25.67 | 69.66 | 50.73 | 37.00 | 39.02 | 69.01 | 37.56 |
| | QVQ-72B-Preview | 71.67 | 43.16 | 50.72 | 42.23 | 39.28 | 75.43 | 39.13 |
| | LLaVA-OneVision-72B| 16.67 | 31.20 | 58.74 | 50.70 | 69.12 | 67.79 | 47.67 |
| | Qwen2.5-VL-72B | 20.34 | 34.62 | 67.82 | 59.44 | 47.77 | 73.03 | 48.08 |
| **Math Specialist**| G-LLaVA-13B | 20.00 | 18.80 | 27.34 | 20.93 | 13.25 | 22.71 | 25.47 |
| | G-LLaVA-7B | 68.34 | 16.92 | 34.73 | 25.59 | 13.63 | 50.71 | 28.26 |
| | MathLlava | 60.00 | 35.64 | 27.93 | 31.99 | 34.99 | 45.90 | 29.30 |

Key takeaways from the main evaluation include:
1. **Substantial Disparity Between Humans and LVLMs**: While normal human performance achieves 93.30%, the top-performing model, Gemini-2.0-Flash, reaches only 49.77%, and Qwen2.5-VL-72B reaches 48.08%. No model surpasses 50% accuracy, demonstrating that multi-image elementary mathematical problems pose an immense challenge for current architectures.
2. **Failure of Math Specialist Models**: Domain-specialized mathematical models (G-LLaVA-13B at 25.47%, G-LLaVA-7B at 28.26%, MathLlava at 29.30%) score below or near the random guessing baseline (29.83%). Fine-tuning on formal geometric proofs and symbolic algebra degrades general visual perception and spatial common sense.

### Comparative Analysis: Single-Image vs. Multi-Image Setting

When all visual elements of a question are compiled into a single unified composite canvas (Single-Image Setting), marked performance shifts emerge. The table below outlines model scores and improvement ratios (extracted from Table 3 of the original paper):

| Model Name | Multi-Image Avg (%) | Single-Image Avg (%) | Improvement Ratio (%) |
| :--- | :---: | :---: | :---: |
| Human Baseline | 93.30 | 93.30 | - |
| Random Guess | 29.83 | 29.83 | - |
| **Emu2-Chat** | 6.05 | 23.08 | **+281.5%** |
| **Qwen2.5-VL-7B-Instruct** | 29.24 | 51.10 | **+74.8%** |
| **DeepSeek-VL2** | 15.47 | 24.77 | **+60.1%** |
| **InternVL2.5-8B** | 24.71 | 36.16 | **+46.3%** |
| **Qwen-VL-Max** | 47.03 | 57.03 | **+21.3%** |
| **Claude-3.7-Sonnet** | 46.63 | 51.69 | **+10.8%** |
| **GPT-4o** | 40.29 | 45.52 | **+12.9%** |
| **Gemini-2.0-Flash** | 49.77 | 53.90 | **+8.3%** |
| **LLaVA-Interleave-7B** | 35.47 | 29.24 | **-17.6%** |
| **LLaVA-OneVision-72B** | 47.67 | 39.24 | **-17.7%** |

These empirical trends highlight:
1. **Severe Single-Image Optimization Bias**: Across conventional LVLMs, transitioning from multi-image to single-image inputs yields an average improvement of +42.3% (with Emu2-Chat gaining +281.5% and Qwen2.5-VL-7B gaining +74.8%). This indicates that general models struggle fundamentally with cross-image attention mechanisms when tokens are scattered across separate image contexts.
2. **Behavior of Dedicated Interleaved Architectures**: Models tailored for multi-image interleaving (LLaVA-Interleave-7B and LLaVA-OneVision-72B) degrade by -17.6% and -17.7% respectively in single-image format. Their architectures effectively handle discrete image sequences but remain sensitive to composite canvas layout stitching.

### Impact of Chain-of-Thought and Difficulty Inversion

**Task-Dependent Influence of Chain-of-Thought (CoT)**: Table 4 reveals that while CoT moderately improves overall performance (+1.74% for GPT-4o, +2.45% for Qwen-VL-Max, +3.89% for Gemini-2.0-Flash), its impact is highly task-dependent. In high-level multi-step induction tasks like Reasoning (+40.00% in Qwen-VL-Max) and Pattern (+15.40% in Gemini-2.0-Flash), CoT is strongly beneficial. Conversely, in perception-heavy categories like Calendar (-20.00% in Gemini-2.0-Flash) and Clock (-10.00% in Qwen-VL-Max), CoT degrades performance because verbose textual reasoning induces hallucinatory over-interpretation of straightforward visual facts.

**Difficulty Inversion Phenomenon**: Evaluating performance across textbook difficulty tiers (Table 5) reveals that models perform worse on easy and medium problems than on hard problems:
- **Qwen2.5-VL-72B-Instruct**: Easy 25.93%, Medium 45.49%, Hard 55.11%;
- **LLaVA-OneVision-72B**: Easy 29.63%, Medium 45.32%, Hard 53.76%;
- **QVQ-72B-Preview**: Easy 18.52%, Medium 36.71%, Hard 45.66%.
This inversion occurs because elementary "easy" problems test pure perceptual pattern recognition and spatial orientation without algebraic scaffolding, hitting the exact blind spot of modern visual encoders. In contrast, "hard" problems require structured multi-step calculations, enabling models to leverage their robust language reasoning priors.

## Limitations and Perspectives

### Limitations

1. **Restriction to Multiple-Choice Format**: To eliminate grading subjectivity and ensure deterministic reproducibility, all problems in VCBench are formulated as multiple-choice questions. While practical, this allows models a non-zero probability of guessing correctly and does not fully evaluate free-form geometric diagram generation or intermediate scratchpad derivations.
2. **Static Discrete Visual Snapshots**: The multi-image inputs in VCBench are static textbook figures and diagrams. The benchmark does not assess continuous temporal streams (video) or active embodied camera perspective changes.
3. **Curricular and Cultural Scope**: Although translation and verification ensure clear English problem formulations, the underlying mathematical problem formats reflect Chinese elementary curriculum conventions (e.g., standard clock faces, specific balance scale representations).

### Perspectives and Future Work

VCBench offers critical insights into the developmental path toward genuine multimodal intelligence:
- **Rebalancing High-Level Knowledge vs. Low-Level Perception**: The AI community has heavily prioritized competition-grade mathematics benchmarks. The fact that top models fail elementary school visual math highlights an architectural imbalance: models possess encyclopedic knowledge but lack foundational visual common sense.
- **Advancing Native Multi-Image and 3D Inductive Biases**: Current visual tokenizers (such as CLIP or SigLIP backbones) struggle with spatial topological invariants, perspective transformations, and rotational symmetry across multiple views. Future architectures require native multi-image attention mechanisms and geometric inductive priors.
- **Perception-Reasoning Decoupling**: Error analysis shows that visual perception errors constitute over 60% of all model failures. Mitigating hallucinations in chain-of-thought generation while grounding deductive logic in precise visual measurements represents an essential frontier for future LVLM research.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] VideoMathQA: Benchmarking Mathematical Reasoning via Multimodal Understanding in Video](../../ICLR2026/vlm_reasoning/videomathqa_benchmarking_mathematical_reasoning_via_multimodal_understanding_in_.md)
- [\[ACL 2026\] ErrorRadar: Benchmarking Complex Mathematical Reasoning of Multimodal Large Language Models Via Error Detection](../../ACL2026/vlm_reasoning/errorradar_benchmarking_complex_mathematical_reasoning_of_multimodal_large_langu.md)
- [\[CVPR 2026\] VRR-QA: Visual Relational Reasoning in Videos Beyond Explicit Cues](../../CVPR2026/vlm_reasoning/vrr-qa_visual_relational_reasoning_in_videos_beyond_explicit_cues.md)
- [\[ECCV 2026\] CabinSI: Omni-Cabin Spatial Reasoning through Explicit Visual Cognitive Maps](https://en.papernotes.org/ECCV2026/vlm_reasoning/cabinsi_omni-cabin_spatial_reasoning_through_explicit_visual_cognitive_maps/)
- [\[ACL 2026\] A Survey of Multimodal Mathematical Reasoning: From Perception, Alignment to Reasoning](../../ACL2026/vlm_reasoning/a_survey_of_multimodal_mathematical_reasoning_from_perception_alignment_to_reaso.md)

</div>

<!-- RELATED:END -->
