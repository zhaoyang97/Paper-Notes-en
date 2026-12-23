---
title: >-
  [Paper Note] Human Cognitive Benchmarks Reveal Foundational Visual Gaps in MLLMs
description: >-
  [NeurIPS 2026][Multimodal VLM][Multimodal Large Language Models] Based on the psychometric Factor-Referenced Cognitive Test (FRCT), this paper introduces VisFactor—a benchmark spanning 4 cognitive domains and 20 vision-centric subtests along with controllable parametric generation algorithms—revealing foundational visual cognition deficiencies and a "Middle Score Anomaly" in frontier MLLMs.
tags:
  - "NeurIPS 2026"
  - "Multimodal VLM"
  - "Multimodal Large Language Models"
  - "Cognitive Psychology"
  - "Visual Cognition Benchmark"
  - "Parametric Data Generation"
  - "Spatial Reasoning"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/human_cognitive_benchmarks_reveal_foundational_visual_gaps_in_mllms/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/human_cognitive_benchmarks_reveal_foundational_visual_gaps_in_mllms/) for clean math rendering, diagrams, and cross-venue search.

# Human Cognitive Benchmarks Reveal Foundational Visual Gaps in MLLMs

**Conference**: NeurIPS 2026  
**arXiv**: [2502.16435](https://arxiv.org/abs/2502.16435)  
**Code**: [https://github.com/jwxwang/VisFactor](https://github.com/jwxwang/VisFactor)  
**Area**: Multimodal VLM  
**Keywords**: Multimodal Large Language Models, Cognitive Psychology, Visual Cognition Benchmark, Parametric Data Generation, Spatial Reasoning  
**Web**: [https://en.papernotes.org/NeurIPS2026/multimodal_vlm/human_cognitive_benchmarks_reveal_foundational_visual_gaps_in_mllms/](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/human_cognitive_benchmarks_reveal_foundational_visual_gaps_in_mllms/)  

## TL;DR
Based on the psychometric Factor-Referenced Cognitive Test (FRCT), this paper introduces VisFactor—a benchmark spanning 4 cognitive domains and 20 vision-centric subtests along with controllable parametric generation algorithms—revealing foundational visual cognition deficiencies and a "Middle Score Anomaly" in frontier MLLMs.

## Background & Motivation
Human visual perception develops through a strict bottom-up hierarchy: low-level visual primitives (such as edge, line segment, and orientation detection) form the bedrock for Gestalt principles like closure and grouping, which subsequently scaffold high-level semantic reasoning and logical deduction. In contrast, current Multimodal Large Language Models (MLLMs, including GPT-4o and Gemini-2.5-Pro) bypass explicit modeling of foundational visual perception, undergoing end-to-end pretraining directly on large-scale web image-text pairs and complex downstream tasks. While frontier models approach or exceed 90% accuracy on holistic leaderboards like MMBench and MMMU, they stumble unexpectedly on simple perceptual and spatial reasoning problems that human novices solve effortlessly. This paradox of "seeing without perceiving" highlights that conventional benchmarks prioritize downstream semantic tasks while obscuring severe deficits in foundational visual faculties.

In classical cognitive psychology, human intelligence is decomposed into latent cognitive factors that can be measured independently. The Factor-Referenced Cognitive Test (FRCT) battery operationalizes this by mapping psychometric factors to standardized subtests. However, adapting this classical psychological paradigm to MLLM evaluation faces three fundamental barriers: first, original subtests include physical drawing or auditory inputs incompatible with a text-based vision-language interface; second, human-oriented test instructions are verbose and induce construct-irrelevant instruction-following noise in models; third, static test items risk benchmark contamination, while standard multiple-choice or binary formats suffer from high random guessing baselines (20% to 50%), failing to distinguish genuine visual competence from lucky guesses.

To resolve these challenges, this paper grounds multimodal AI evaluation in psychometric factor analysis. **Core idea: digitize 20 vision-centric subtests from the psychological FRCT battery into an automated text-interface benchmark (VisFactor), suppress the random guessing baseline to 2.89% through multi-variant consistency verification, and develop code-based parametric generation algorithms with controllable difficulty to systematically diagnose foundational visual gaps in MLLMs.**

## Method

### Overall Architecture
The VisFactor evaluation framework consists of three principal components: subtest selection and instruction digitization, an anti-guessing evaluation protocol, and a difficulty-controllable parametric generator. The pipeline first filters the original 72 FRCT subtests to eliminate image-drawing and speech-dependent tasks, isolating 20 vision-centric subtests spanning four core domains (Visualization & Spatial Reasoning, Perceptual & Closure, Memory, and Reasoning) across 10 distinct cognitive factors. Next, instructions are refined into minimal, AI-friendly prompts reconciled with human expertise, while decomposed queries lower the guessing expectation to 2.89%. Finally, parametric algorithmic generators for 12 subtests synthesize difficulty-modulated, infinite-item test suites with code-guaranteed labels.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Original Psychometric Battery<br/>72 FRCT cognitive subtests"] --> B["Test Selection & Prompt Simplification<br/>Filter non-text tasks to isolate 20 visual subtests"]
    B --> C["Anti-Guessing Evaluation Protocol<br/>Decomposed choice / consistency / symmetry (2.89% chance)"]
    C --> D["Parametric Generation Engine<br/>Lattice graphs / 3D folding / noise masks for infinite items"]
    D --> E["Cognitive Capability Diagnosis<br/>Benchmark 39 frontier models against 13 vision suites"]
```

### Key Designs

**1. Cognitive-Factor-Aligned Twenty Subtest Taxonomy: Decoupling Multimodal Visual Facets**

Unlike holistic benchmarks that entangle domain knowledge with perception, VisFactor aligns directly with the FRCT psychometric taxonomy, covering four broad domains and 10 isolated cognitive factors: (1) **Visualization & Spatial Reasoning**, including Spatial Relations (S1 Card Rotations, S2 Cube Comparisons), Spatial Scanning (SS2 Choosing a Path, SS3 Map Planning), and Advanced Visualization (VZ1 Form Board, VZ2 Paper Folding, VZ3 Surface Development); (2) **Perceptual & Closure**, encompassing Closure Flexibility (CF1 Hidden Figures, CF2 Hidden Patterns, CF3 Copying), Closure Speed (CS1 Gestalt Completion, CS2 Concealed Words, CS3 Snowy Pictures), and Perceptual Speed (P3 Identical Pictures); (3) **Memory**, comprising Associative Memory (MA1 Picture-Number) and Visual Memory (MV1 Shape Memory, MV2 Building Memory, MV3 Map Memory); and (4) **Reasoning**, covering Induction (I3 Figure Classification / Bongard problems) and Logical Reasoning (RL2 Diagramming Relationships). Each subtest isolates a single latent perceptual or reasoning construct.

**2. Anti-Guessing Multi-Variant Protocol: Suppressing Random Success Below Statistical Baselines**

Conventional VQA benchmarks often use 4-way multiple-choice or binary Yes/No queries, giving models a 25%–50% chance of guessing correctly without understanding the image. VisFactor re-architects item formats to lower the suite-wide random guessing expectation from 22.47% to 2.89% (with no single task exceeding 6.25%):
- **Decomposed Multiple Choice**: For 5-choice single-answer subtests (CF1, MV2, P3, RL2, SS2, VZ1, VZ2), the test issues 5 separate binary queries (one per candidate option). Full credit requires answering all five queries correctly, reducing chance accuracy from 20% to $(0.5)^5 \approx 3.13\%$.
- **Grouped Consistency Constraints**: For subtests that repeatedly query the same latent construct across item clusters, credit is awarded only if all constituent items are answered correctly. Examples include CF2 (80 sets of 5 items, chance $3.13\%$), I3 (8 figures partitioned across groups, chance $0.23\%$), and S1 (8 rotation judgments on the same card, chance $(0.5)^8 \approx 0.39\%$).
- **Logical Symmetry Variants**: For binary matching subtests (MV1, MV3, S2), four logically linked variants are generated per item ("A matches B", "A differs from B", "B matches A", "B differs from A"). This prevents degenerate constant-label responders from gaming the test, requiring $(0.5)^4 = 6.25\%$ chance success.
- **Task-Specific Topological Invariants**: SS3 queries the geodesic building number under reversed start/end paths (lowering chance to 1%); VZ3 combines cyclic edge permutations with fill-in-the-blank queries, bringing chance accuracy to $3.65\%$.

**3. Difficulty-Controllable Parametric Generator: Preventing Contamination and Saturation**

To future-proof VisFactor against data leakage and benchmark saturation, the authors implement algorithmic procedural generators for 12 subtests (CF1–CF3, CS1–CS3, MA1, S1–S2, SS3, VZ1–VZ2):
- **Graph Theory and Self-Avoiding Walks**: CF1 and CF2 construct planar graphs on $m \times n$ lattices under target edge densities $\rho \in (0, 1]$, verifying sub-pattern containment via translation subsets. CF3 generates non-collinear self-avoiding walks via zero-cross-product filters.
- **Discrete Rotation Groups and Origami Topology**: S2 operationalizes cube identity search over the 24 right-handed orientations of the $SO(3)$ rotation group in $\mathbb{Z}^3$. VZ2 models origami folds across arbitrary linear axes $y = \pm x + c$, reflecting polygon vertices while tracking crease lines and punched hole coordinates, supporting up to 5 folding stages with deterministic reverse unfolding.
- **Continuous Visual Degradation**: CS subtests modulate occlusion severity $s \in [0, 1]$ across stroke widths, rectangular patches, and edge noise; MA1 dynamically tiles up to 80 image-number pairs in isotropic grids.

### A Worked Example
Taking the procedural generation and evaluation of the Paper Folding Test (VZ2) as an example:
1. **Folding Simulation**: The algorithm initializes an unfolded unit square on an $n \times n$ grid. It selects a sequence of 4 folding axes (e.g., horizontal bisector $\rightarrow$ vertical bisector $\rightarrow$ $45^\circ$ diagonal fold $\rightarrow$ corner flap reflection). For each fold, primitives on the moving half-plane are reflected via affine transforms, updating the visible boundary polygon and crease segments.
2. **Hole Punching & State Unfolding**: A hole is placed at a specific coordinate on the folded shape. The generator back-propagates hole positions through the inverse fold sequence, calculating exact reflection coordinates to construct the ground-truth unfolded pattern.
3. **Decomposed Option Generation**: The algorithm synthesizes 1 correct unfolded pattern and 4 distractor patterns (e.g., missing symmetric holes or shifted reflection coordinates).
4. **Evaluation**: Five independent queries ("Is candidate $k$ the correct unfolded sheet?") are presented sequentially. The MLLM receives credit if and only if it outputs TRUE for the gold option and FALSE for all four distractors. A single lucky guess cannot yield credit.

## Key Experimental Results

### Main Results
The evaluation spans 39 frontier MLLMs across the GPT family (GPT-4o, GPT-4.1, GPT-5.1, GPT-5.5, o1, o3), Gemini models (2.5-Pro, 3.0, 3.1-Pro), Claude models (3.5-Sonnet, 3.7-Sonnet, 4.5, 4.6), and open-weight architectures (Qwen-2.5-VL, Qwen-3.5-Plus, Qwen-3.6-Plus, LLaMA-3.2-Vision), evaluated under zero-shot settings. A cohort of 31 undergraduate students completed 1,540 sampled questions to establish a human baseline.

| Model / Evaluated Subject | Spatial Reasoning (S/SS/VZ) | Perceptual & Closure (CF/CS/P) | Memory (MA/MV) | Reasoning (I/RL) | Overall Avg (%) |
|---|---|---|---|---|---|
| **Human Baseline** | **74.6** | **83.1** | **77.8** | **79.6** | **78.8** |
| GPT-5.5-2026-04-23 | 52.8 | 62.4 | 56.1 | 52.2 | 55.9 |
| Gemini-3.1-Pro | 51.2 | 59.8 | 54.3 | 50.8 | 54.0 |
| Qwen-3.6-Plus | 41.5 | 50.2 | 48.9 | 43.1 | 45.9 |
| Claude-Sonnet-4.6 | 39.8 | 48.7 | 45.2 | 42.0 | 43.9 |
| GPT-5.1-2025-11-13 | 31.4 | 38.6 | 41.2 | 37.5 | 37.2 |
| GPT-4.1-2025-04-14 | 22.1 | 31.5 | 34.0 | 28.9 | 28.6 |
| Gemini-2.5-Pro | 24.3 | 33.7 | 35.8 | 30.1 | 31.0 |
| Claude-3.7-Sonnet | 23.8 | 32.1 | 36.5 | 29.4 | 30.5 |
| Qwen-2.5-VL-72B | 18.2 | 26.4 | 29.7 | 25.0 | 24.8 |
| LLaMA-3.2-90B-Vision | 15.6 | 21.3 | 24.1 | 20.8 | 20.5 |
| *Random Guessing* | *3.1* | *2.3* | *5.1* | *1.7* | *2.9* |

### Ablation Study
Ablation on task difficulty modulation using procedural generation algorithms (GPT-5.5 accuracy across difficulty tiers):

| Configuration Tier | CF1 (Hidden Fig.) | CF2 (Hidden Pat.) | CS1 (Gestalt) | VZ1 (Form Board) | VZ2 (Paper Fold) | Generated Suite Avg |
|---|---|---|---|---|---|---|
| Original FRCT Items | 37.5 | 73.8 | 40.0 | 33.3 | 25.0 | 41.9 |
| Normal Configuration | 35.0 | 72.5 | 45.0 | 31.2 | 20.0 | 40.7 |
| Easy Tier (Low Complexity) | 52.5 | 95.0 | 65.0 | 47.9 | 35.0 | 58.9 |
| Hard Tier (High Complexity) | 17.5 | 45.0 | 25.0 | 14.6 | 0.0 | 20.4 |

### Key Findings
- **Large Gap to Human Performance**: The top-performing model, GPT-5.5, achieves only 55.9%, trailing the human baseline (78.8%) by over 22 percentage points. Weaker architectures like LLaMA-3.2-90B (20.5%) hover near random guessing.
- **Spatial Folding and Mental Rotation Are Critical Vulnerabilities**: Performance drops sharply on spatial manipulation tasks (VZ series). On 5-fold Paper Folding (VZ2 Hard), even frontier models fail completely (0% accuracy).
- **The "Middle Score Anomaly"**: In simple visual equivalence tasks that humans solve near ceiling (P3 Identical Pictures, human accuracy 91.7%), model accuracies cluster tightly between 30% and 60%. This intermediate band does not reflect partial reasoning, but rather erratic concept-level matching that fails to perform low-level geometric verification.
- **Verbal Chain-of-Thought Hurts Intuitive Spatial Perception**: Increasing CoT reasoning token lengths negatively correlates with accuracy on spatial tasks (Pearson $r = -0.18$ to $-0.35$). Forcing step-by-step verbal traversal onto holistic 2D/3D visual tasks induces compounding hallucinations.
- **Concept Mediation vs. Raw Perceptual Processing**: In MA1, models achieve $>90\%$ accuracy on semantic objects (e.g., soccer ball, chair), but drop to 2%–33% when memorizing abstract geometric lines (CF2 patterns), indicating that visual memory is mediated by linguistic labels rather than visual feature retention.

## Highlights & Insights
- **Grounding AI Evaluation in Standardized Psychometrics**: Transposes the century-old FRCT taxonomy into multimodal AI, decomposing visual capabilities into 10 orthogonal latent factors rather than conflating perception with domain knowledge.
- **Closed-Loop Anti-Guessing Design & Parametric Generation**: Combines multi-variant consistency gating (2.89% chance baseline) with 12 algorithmic generators, neutralizing benchmark saturation and training data contamination.
- **Exposing the "Castle in the Air" of Modern MLLMs**: Demonstrates that high scores on holistic vision-language benchmarks mask fundamental blind spots in low-level visual perception and spatial cognition.

## Limitations & Future Work
- **Constrained Interaction Modality**: Limited to multi-image input and text-only output interfaces; four FRCT subtests requiring free-hand drawing (e.g., Figural Fluency FF1–FF3) remain omitted.
- **Incomplete Parametric Coverage**: Procedural generation currently supports 12 of the 20 subtests, leaving 8 complex subtests constrained to static digitized scans.
- **Isolation from External Tool Use**: The benchmark evaluates standalone foundation model backbones, without examining whether Python execution sandboxes or auxiliary sketching agents can mitigate these perceptual gaps.

## Related Work & Insights
- **vs BLINK / CoreCognition / SPACE**: While existing synthetic benchmarks evaluate isolated spatial skills (e.g., mazes or mental rotation), VisFactor grounds its design in psychometric factor analysis, providing a unified diagnostic battery with high internal consistency (Cronbach's $\alpha = 0.94$).
- **vs MMMU-Pro / MMBench**: General multimodal leaderboards reward domain knowledge and textual reasoning; VisFactor isolates pure visual cognition, revealing that models scoring 90% on general leaderboards fail on basic spatial relationships.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ First framework adapting FRCT psychometrics to MLLMs with code-based parametric generation for 12 tasks.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorous evaluation across 39 frontier models and a human baseline, with construct validity analysis across 13 vision benchmarks.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptional clarity, rigorous psychometric formulation, and detailed error analyses.
- Value: ⭐⭐⭐⭐⭐ Identifies fundamental architectural bottlenecks in visual perception, providing critical insights for embodied AI and curriculum training.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[CVPR 2026\] HumanVBench: Probing Human-Centric Video Understanding in MLLMs with Automatically Synthesized Benchmarks](../../CVPR2026/multimodal_vlm/humanvbench_probing_human_centric_video_understanding_in_mllms_with_automatica.md)
- [\[ACL 2025\] Redundancy Principles for MLLMs Benchmarks](../../ACL2025/multimodal_vlm/redundancy_principles_for_mllms_benchmarks.md)
- [\[NeurIPS 2026\] SLVR: Structured Latent Visual Reasoning via Human-like Reasoning Flows](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/slvr_structured_latent_visual_reasoning_via_human_like_reasoning_flows/)
- [\[NeurIPS 2026\] Beyond Scalar Distances: Semantic Attribute Gradients from Frozen MLLMs for Visual Embeddings](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/beyond_scalar_distances_semantic_attribute_gradients_from_frozen_mllms_for_visua/)
- [\[NeurIPS 2026\] Beyond Single Expert: Harmonizing Diverse Visual Priors in MLLMs for Spatial Understanding](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/beyond_single_expert_harmonizing_diverse_visual_priors_in_mllms_for_spatial_unde/)

</div>

<!-- RELATED:END -->
