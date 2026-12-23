---
title: >-
  [Paper Note] What MLLMs Learn about When they Learn about Multimodal Reasoning
description: >-
  [NeurIPS 2026][vlm_reasoning][Multimodal Reasoning] MathLens decomposes multimodal reasoning into perception, text-only reasoning, and multimodal-specific coordination, revealing contrasting effects of RL and textual SFT.
tags:
  - NeurIPS 2026
  - vlm_reasoning
  - Multimodal Reasoning
  - Reinforcement Learning
  - MathLens
date: 2026-10-26
content_hash: aa91938aa07e460c
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/vlm_reasoning/what_mllms_learn_about_when_they_learn_about_multimodal_reasoning/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/vlm_reasoning/what_mllms_learn_about_when_they_learn_about_multimodal_reasoning/) for clean math rendering, diagrams, and cross-venue search.

# What MLLMs Learn about When they Learn about Multimodal Reasoning

**Conference**: NeurIPS 2026  
**arXiv**: [2510.01719](https://arxiv.org/abs/2510.01719)  
**Area**: VLM Reasoning  
**Keywords**: Multimodal Reasoning, Geometry Problem Solving, Reinforcement Learning, Perception-Reasoning Decomposition, MathLens  
**Web**: [https://en.papernotes.org/NeurIPS2026/vlm_reasoning/what_mllms_learn_about_when_they_learn_about_multimodal_reasoning/](https://en.papernotes.org/NeurIPS2026/vlm_reasoning/what_mllms_learn_about_when_they_learn_about_multimodal_reasoning/)  

## TL;DR
Introduces MathLens, a formally grounded geometry reasoning benchmark that operationally decomposes multimodal reasoning into perception, text-only reasoning, and multimodal-specific coordination, showing that reinforcement learning primarily drives perceptual grounding while textual SFT indirectly benefits perception through reflective reasoning.

## Background & Motivation
Recent advances in post-training reasoning paradigms have propelled Large Language Models (LLMs) to achieve human-expert performance in Olympiad mathematics, competitive coding, and scientific problem solving. Naturally, the multimodal community has adapted these paradigms—including Supervised Fine-Tuning (SFT), Reinforcement Learning (RL), and sequential staged pipelines (such as textual SFT followed by multimodal RL)—to equip Multimodal Large Language Models (MLLMs) with complex reasoning capabilities over joint visual and textual inputs. However, unlike in pure language models where reasoning-targeted training yields consistent, monotonic gains, training MLLMs for multimodal reasoning exhibits high variance, erratic progress, and occasionally contradictory findings across diverse evaluation suites.

The primary obstacle preventing a principled understanding of these discrepancies is that current benchmarks uniformly reduce evaluation to a single aggregate accuracy score. This practice implicitly treats multimodal reasoning as a monolithic, unitary capability. Consequently, a scalar score masks whether improvements or regressions stem from low-level visual perception (faithfully parsing geometric primitives from images), abstract symbolic reasoning (applying logical deductions over extracted premises), or cross-modal integration (coordinating visual tokens with textual reasoning trajectories). While prior benchmarks like MathVerse attempted input modality ablations, their textual descriptions lacked rigorous formal guarantees, frequently omitting essential geometric premises visible only in the diagram. Furthermore, prevailing benchmarks heavily reuse textbook illustrations, allowing models to exploit stylistic familiarity and memorized diagram shortcuts rather than executing true geometric deduction.

To dismantle these ambiguities, this paper utilizes Euclidean plane geometry as a mathematically rigorous sandbox where semantic states, perceptual primitives, and deduction operators can be symbolically specified and controlled without information loss. **Core idea: Grounded in formal geometric state specifications, MathLens establishes fourfold aligned representations to operationalize multimodal reasoning into atomic perception probes, perception-trivialized textual reasoning, and multimodal-specific integration residuals, paired with semantic-preserving diagram perturbations to unveil how distinct training paradigms differentially shape perceptual grounding, reflective reasoning, and visual robustness.**

## Method

### Overall Architecture
The core architecture of MathLens formalizes every geometry problem as an underlying latent semantic state $S_k = \{s_{k,1}, \dots, s_{k,m}\}$ and a target query operator $\varphi_k$. Starting from this symbolic specification, the pipeline generates four fully aligned representations: (1) atomic perception probes $Q_k^{\text{perc}}$ targeting individual ground-truth geometric facts; (2) complete, definitionally equivalent textual descriptions $C_k^{\text{txt}}$ that reduce perception difficulty to zero; (3) multimodal questions $Q'_k$ that explicitly enforce visual dependence by stripping facts present in the visual context; and (4) precisely rendered synthetic diagrams $C_k^{\text{img}}$ solved via numerical optimization. By testing models across these representations, the framework isolates errors into mutually exclusive capability buckets and evaluates visual invariance using six semantic-level diagram modifications.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Symbolic Specification & Latent State<br/>S_k = {s_k,1, ..., s_k,m} + Query Operator phi_k"] --> B["Symbolic Alignment & Fourfold Asset Generation"]
    B --> C1["Atomic Perception Probes Q_k^perc<br/>Isolating visual fact extraction"]
    B --> C2["Textual Reasoning Evaluation (C_k^txt, Q_k)<br/>Zero-perception pure deduction"]
    B --> C3["Multimodal Composite Evaluation (C_k^img, Q'_k)<br/>Context-dependent joint reasoning"]
    C1 & C2 & C3 --> D["Tripartite Capability Decomposition & Residual Error Attribution"]
    D --> E1["Perception & Reasoning Failures / Single-Axis Failures"]
    D --> E2["Multimodal-Specific Integration Residuals"]
    B --> F["Semantic Diagram Perturbations & Robustness Probing<br/>Rotate / Flip / Add Lines / Add Shapes / Merge / Rename"]
    F --> G["Consistency Rate (CR) Metric Analysis"]
```

### Key Designs

**1. Symbolic Alignment and Fourfold Asset Generation: Eliminating Modality Asymmetry and Familiarity Bias**
Prior benchmarks often craft text descriptions that omit implicit visual cues, rendering the text-only task unsolvable and confounding reasoning evaluation. MathLens builds upon the formal predicate vocabulary of FormalGeo-7K to construct an explicit semantic state $S_k$ and goal $\varphi_k$. A deterministic, unembellished templating function $f_d$ maps each atomic predicate $s_{k,i}$ to a declarative clause $C_k^{\text{txt}} = \text{concat}_i f_d(s_{k,i})$, guaranteeing that the textual description provides a complete, information-lossless representation of all necessary conditions. For the multimodal question $Q'_k$, facts overlapping with the visual diagram context $S_k^c$ are strictly excised ($S_k^q \cap S_k^c = \varnothing$), ensuring the query cannot be answered via linguistic priors alone. On the visual side, geometric predicates are translated into analytic algebraic equality constraints (e.g., perpendicular lines converted to vanishing inner products of direction vectors). The resulting non-linear system is solved via Sequential Least Squares Programming (SLSQP) in continuous space and rendered with Matplotlib, discarding historical textbook artifacts and neutralizing visual shortcut memorization.

**2. Tripartite Capability Decomposition and Residual Error Attribution: De-obfuscating Diagnostic Failure Modes**
Rather than treating failure as a binary scalar, MathLens formulates targeted atomic perception probes $Q_k^{\text{perc}} = \{q_{k,i}^{\text{perc}}\}_{i=1}^m$, where each probe evaluates whether a specific atomic fact $s_{k,i}$ is accurately extracted from the diagram. Combining probe accuracy, textual reasoning accuracy, and multimodal accuracy yields four mutually exclusive error categories:
- **Perception & Reasoning Failure**: The model fails both the atomic perception probes and the text-only deduction task, indicating an absence of both fundamental visual extraction and domain reasoning capabilities;
- **Perception Failure**: The model solves the text-only problem correctly but fails the perception probes, isolating the bottleneck strictly to visual encoder feature extraction;
- **Reasoning Failure**: The model passes all perception probes but fails on the textual description, indicating that visual grounding was successful but multi-step symbolic deduction broke down;
- **Multimodal-Specific Integration Residual**: The model succeeds on **both** the perception probes and the text-only reasoning problem in isolation, yet fails when presented with the combined multimodal task $(C_k^{\text{img}}, Q'_k)$. This residual category specifically isolates cross-modal coordination breakdowns, cross-attention alignment collapse, or visual token forgetting during extended chain-of-thought generation.

**3. Semantic Diagram Perturbations and Robustness Probing: Auditing Invariance Beyond Pixel Noise**
Common image corruptions (such as Gaussian noise or color jitter) induce unnatural low-level distribution shifts that disrupt discrete vision tokens rather than testing geometric comprehension. MathLens applies semantics-preserving transformations $\tau \in \mathcal{T}_{\text{AP}}$ that guarantee the ground-truth geometric answer remains invariant: $f(\varphi_k, S_k) = f(\varphi_k, \tau(S_k))$. Six admissible symbolic modifications are synthesized: adding non-essential auxiliary lines (add_lines), inserting distractor geometric polygons (add_shapes), horizontal canvas flipping (flip), canvas rotation while retaining upright font orientation (rotate), concatenating disjoint problem figures (merge), and permuting vertex alphabetical labels (rename). Visual robustness across the variant set $\bar{C}_k$ is quantified using the Consistency Rate (CR):
$$CR = \mathbb{E}_{Q'_k \sim Q'} \left[ \mathbb{E}_{\begin{subarray}{c}\bar{C}_{k,i}, \bar{C}_{k,j} \sim \bar{C}_k \\ i \neq j \end{subarray}} \mathbf{1}\left[M(Q'_k, \bar{C}_{k,i}) = M(Q'_k, \bar{C}_{k,j})\right] \right]$$
This metric evaluates whether the model relies on fragile compositional layout biases or possesses true geometric structure invariance.

### A Worked Example
Consider an angle-calculation problem involving a right triangle:
1. **Semantic State $S_k$**: Defined by atoms `Triangle(B, D, F)`, `Perpendicular(D, F, A, C)`, `AngleMeasure(D, F, B, 65°)`, with the query operator $\varphi_k = \text{Calculate}(\angle D B F)$.
2. **Perception Probe**: A multiple-choice probe $q_{k,1}^{\text{perc}}$ asks: "Which angle has a measure of 65°? A. $\angle DFB$  B. $\angle DFC$". Answering A confirms recovery of the primitive.
3. **Text-Only Reasoning**: The model is prompted with: "Triangle $BDF$ is given where line segment $DF$ is perpendicular to $AC$. If $\angle DFB = 65^\circ$, find the measure of $\angle DBF$." A correct output confirms deduction capability independent of vision.
4. **Multimodal Problem**: The diagram $C_k^{\text{img}}$ is provided alongside the minimal prompt: "Based on the diagram, what is the measure of $\angle DBF$?" If the model fails here despite passing both steps (2) and (3), the failure is categorized as a **Multimodal-Specific Integration Residual**.
5. **Semantic Perturbation**: The vertices are relabeled $D, F, B \to X, Y, Z$ and the canvas is rotated $90^\circ$ clockwise. A shift in the model's predicted numerical answer increments the inconsistency count in the Consistency Rate computation.

### Loss & Training
The paper conducts a systematic comparative analysis across prominent training paradigms:
1. **Direct Multimodal RL (e.g., VL-Rethinker, ShareVL-R1)**: Starting directly from pretrained multimodal backbones, models are optimized via verifiable outcome-based rewards using policy gradient algorithms such as GRPO. This direct supervision predominantly enhances perceptual grounding and visual invariance under diagram perturbations.
2. **Multimodal SFT (e.g., Vision-R1-CI, R1-OneVision-SFT)**: Trained via supervised teacher-forcing on multimodal visual question answering traces. Due to the shorter token length and limited diversity in current multimodal SFT corpora, this approach leads to severe overfitting, sharp drops in out-of-distribution diagram performance, and degraded consistency.
3. **Textual SFT followed by Multimodal RL (e.g., Revisual-R1, OVR)**: Models are first cold-started on long-chain textual math reasoning (e.g., DeepMath), followed by multimodal RL. The initial text SFT stage not only elevates pure reasoning capability but also indirectly boosts perceptual probe accuracy through reflective self-correction, laying a robust foundation for subsequent RL gains.

## Key Experimental Results

### Main Results: Downstream Accuracy and Robustness across Diagram Perturbations
The benchmark evaluated 13 open-weight checkpoints in the 7–9B parameter regime along with frontier proprietary models across text-only, raw human-curated diagrams, newly rendered base diagrams, and six semantic modifications.

| Model | Variant | Text Input | Raw Diagram | Base Render | Add Lines | Add Shapes | Flip | Merge | Rename | Rotate | Consistency (CR) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **VL-Rethinker-7B** | Backbone | 38.9 | 34.7 | 33.2 | 26.1 | 28.1 | 30.6 | 26.9 | 29.4 | 31.4 | 31.0 |
| | MM-RL | 41.1 | 37.6 | 35.7 | 31.4 | 29.4 | 34.7 | 30.6 | 33.5 | 35.5 | **37.3** |
| **ShareVL-R1-7B** | Backbone | 38.9 | 34.7 | 33.2 | 26.1 | 28.1 | 30.6 | 26.9 | 29.4 | 31.4 | 31.0 |
| | MM-RL | 42.1 | 36.7 | 35.4 | 31.1 | 32.7 | 33.9 | 33.7 | 35.1 | 35.3 | **41.3** |
| **R1-OneVision-7B** | Backbone | 38.9 | 34.7 | 33.2 | 26.1 | 28.1 | 30.6 | 26.9 | 29.4 | 31.4 | 31.0 |
| | MM-SFT | 36.7 | 35.4 | 29.8 | 21.9 | 26.1 | 29.7 | 25.3 | 27.6 | 29.2 | 24.0 |
| | MM-RL | 35.9 | 33.0 | 32.0 | 25.1 | 28.5 | 34.0 | 23.3 | 30.7 | 32.3 | 28.5 |
| **Vision-R1-7B** | Backbone | 38.9 | 34.7 | 33.2 | 26.1 | 28.1 | 30.6 | 26.9 | 29.4 | 31.4 | 31.0 |
| | MM-SFT | 35.2 | 34.3 | 26.8 | 19.1 | 21.7 | 27.8 | 20.6 | 23.1 | 28.0 | 21.1 |
| | MM-RL | 48.6 | 44.5 | 36.0 | 33.0 | 31.5 | 36.6 | 30.6 | 34.2 | 37.8 | **39.4** |
| **Revisual-R1-7B** | Backbone | 38.9 | 34.7 | 33.2 | 26.1 | 28.1 | 30.6 | 26.9 | 29.4 | 31.4 | 31.0 |
| | Text-SFT | 62.3 | 43.8 | 39.2 | 32.9 | 35.1 | 42.7 | 32.8 | 37.4 | 39.8 | 41.0 |
| | MM-RL | 63.8 | 51.7 | 45.8 | 35.3 | 38.0 | 44.4 | 39.1 | 42.2 | 44.7 | **46.9** |
| **OVR-7B** | Backbone | 38.9 | 34.7 | 33.2 | 26.1 | 28.1 | 30.6 | 26.9 | 29.4 | 31.4 | 31.0 |
| | Text-SFT | 66.2 | 46.7 | 38.7 | 33.8 | 33.7 | 37.9 | 32.5 | 38.1 | 40.7 | 42.9 |
| | MM-RL | 70.4 | 49.8 | 43.7 | 38.4 | 38.2 | 44.9 | 36.2 | 39.7 | 44.9 | **49.9** |
| **GLM-4.1V-9B** | Base | 40.0 | 44.6 | 44.7 | 37.7 | 37.8 | 44.7 | 36.7 | 40.4 | 43.7 | 39.7 |
| | Thinking | 69.2 | 65.8 | 59.9 | 52.3 | 50.2 | 60.8 | 50.0 | 57.0 | 61.4 | **62.8** |
| **VL-Rethinker-72B**| Backbone | 52.9 | 41.6 | 41.0 | 36.2 | 35.5 | 42.2 | 37.5 | 38.4 | 41.6 | 40.0 |
| | MM-RL | 56.2 | 47.6 | 45.0 | 38.2 | 39.1 | 45.5 | 38.4 | 44.6 | 44.8 | **43.9** |
| **GPT-4o / o3** | 4o | 49.1 | 40.7 | 39.1 | 35.2 | 32.9 | 40.7 | 33.6 | 39.0 | 40.8 | 38.7 |
| | o3 (Thinking)| 74.5 | 66.8 | 61.4 | 51.9 | 49.9 | 61.7 | 55.8 | 57.8 | 62.9 | **59.0** |
| **Claude-4-Sonnet** | Non-thinking | 75.1 | 60.7 | 61.2 | 51.0 | 53.3 | 60.4 | 48.1 | 57.0 | 60.6 | 55.7 |
| | Thinking | 84.1 | 65.6 | 64.4 | 51.0 | 55.0 | 65.6 | 51.5 | 61.0 | 67.0 | **57.0** |

### Ablation & Fine-Grained Analysis: Perception Probe Accuracy by Question Type
To audit how specific visual extraction skills evolve under distinct post-training strategies, perception probes are broken down across 10 distinct geometric relations.

| Model | Variant | Triangle | Quad. | Parallel | Perpend. | Collinear | Cocircular | Same Len. | Val. Len. | Same $\angle$ | Val. $\angle$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Qwen-2.5-VL-7B** | Backbone | 69.1 | 52.3 | 49.0 | 78.2 | 59.5 | 65.6 | 57.4 | 86.6 | 50.0 | 68.1 |
| **VL-Rethinker-7B** | MM-RL | 67.6 | 55.2 | 60.6 | 76.6 | 67.4 | 81.7 | 50.0 | 86.9 | 50.0 | 75.8 |
| **Vision-R1-7B** | MM-SFT | 65.8 | 49.4 | 43.3 | 73.5 | 64.8 | 60.0 | 45.6 | 78.6 | 61.5 | 73.8 |
| | MM-RL | 70.9 | 56.1 | 49.0 | 76.1 | 65.7 | 77.8 | 57.4 | 88.9 | 61.5 | 76.9 |
| **Revisual-R1-7B** | Text-SFT | 79.1 | 64.0 | 65.4 | 77.5 | 59.8 | 67.8 | 57.4 | 81.7 | 69.2 | 82.3 |
| | MM-RL | 84.3 | 72.0 | 65.4 | 82.8 | 68.0 | 77.2 | 60.3 | 88.1 | 84.6 | 87.8 |
| **OVR-7B** | Text-SFT | 83.5 | 61.5 | 79.8 | 82.2 | 61.0 | 69.4 | 57.4 | 83.2 | 69.2 | 86.0 |
| | MM-RL | 82.2 | 67.8 | 76.9 | 85.9 | 66.9 | 80.6 | 50.0 | 83.0 | 80.8 | 89.0 |
| **GLM-4.1V-9B** | Base | 74.3 | 52.3 | 76.9 | 77.8 | 68.2 | 74.4 | 57.4 | 90.1 | 53.8 | 74.5 |
| | Thinking | 82.2 | 66.5 | 88.5 | 88.8 | 66.2 | 91.7 | 82.4 | 95.3 | 92.3 | 88.0 |
| **GPT-4o / o3** | 4o | 81.9 | 60.3 | 78.8 | 80.3 | 69.5 | 95.0 | 67.6 | 93.4 | 80.8 | 87.5 |
| | o3 | 94.0 | 95.4 | 95.2 | 92.8 | 94.1 | 93.9 | 95.6 | 98.9 | 100.0 | 96.7 |
| **Claude-4-Sonnet** | Non-thinking | 88.6 | 75.3 | 79.8 | 85.2 | 82.3 | 95.0 | 77.9 | 98.1 | 84.6 | 92.5 |
| | Thinking | 93.5 | 93.7 | 85.6 | 88.8 | 83.1 | 89.4 | 83.8 | 98.5 | 88.5 | 93.7 |

### Key Findings
- **Reinforcement Learning Elicits Perceptual Grounding and Visual Invariance**: Optimizing directly with outcome-based correctness rewards substantially improves low-level perception probes and elevates visual Consistency Rates across the board (e.g., ShareVL-R1 CR jumps from 31.0% to 41.3%, and OVR-RL reaches 49.9%).
- **Textual SFT Transfers to Perception via Reflective Reasoning**: Models trained exclusively on text reasoning data (such as Revisual-R1 Coldstart and OVR Coldstart) demonstrate an 8–15 percentage point improvement on visual perception probes despite never observing visual data during SFT. Qualitative trace analyses confirm that reflective self-correction tokens are significantly more frequent in false $\to$ true converted instances, showing that enhanced top-down reasoning actively re-evaluates visual ambiguities.
- **Multimodal SFT Causes Robustness Collapse**: In contrast to RL, Multimodal SFT induces sharp drops in performance under diagram modifications, collapsing Consistency Rates below the base backbone (Vision-R1 MM-SFT drops to 21.1% CR vs. 31.0% backbone). This indicates that existing SFT data formats foster memorization of narrow diagram templates.
- **Multimodal-Specific Coordination Errors Emerge as the Unresolved Frontier**: As RL and text SFT systematically resolve joint perception and reasoning failures, the remaining error distribution becomes heavily dominated by multimodal-specific residuals (cases where independent perception and pure reasoning both succeed, but joint solving fails).
- **Colocation Modulates Perceptual Learnability**: Geometric relations whose visual annotations are colocated with the primitive (such as parallel tick marks, cocircularity, and explicit angle degree labels) benefit heavily from multimodal RL. In contrast, relations requiring non-local comparisons (e.g., comparing lengths of distant segments or perpendicular intersections) exhibit minimal gains.

## Highlights & Insights
- **Decomposition Dispels the Illusion of Monolithic Reasoning Progress**: Aggregate benchmark gains often obscure diverging component trajectories. Staged training strategies can concurrently improve reasoning while degrading integration or visual robustness, an effect completely invisible on standard scalar leaderboards.
- **Top-Down Cognitive Feedback Directs Bottom-Up Visual Parsing**: Demonstrates that high-level verbal reasoning (via extended CoT reflection) functions as an effective cognitive regularizer, guiding the visual backbone to resolve initially ambiguous perceptual inputs.
- **Symbolic Synthetic Rendering Neutralizes Visual Shortcut Memorization**: By comparing MathLens with its raw textbook counterpart (MathLens-E), the study reveals that models rely heavily on familiarity with historical public diagram layouts, proving the indispensability of programmatically generated, de-biased test figures.

## Limitations & Future Work
- **Domain Specialization to Formal Euclidean Geometry**: While geometry provides optimal formal semantic control, general multimodal reasoning spans unstructured domains (charts, medical images, natural scene navigation) where ground-truth predicate state spaces cannot be trivially enumerated.
- **Non-Exhaustive Coverage in Residual Attribution**: The multimodal-specific category is operationally defined as a conditional residual after factoring out measured perception probes and text reasoning. Unmeasured subtle visual factors could potentially leak into this residual bucket.
- **Analysis on Checkpoint Families rather than Homogeneous Retraining**: Evaluations rely on publicly released open-weight model weights with distinct training mixes; future work should isolate exact algorithmic interventions under fully controlled, matched compute budgets.

## Related Work & Insights
- **vs MathVerse / MathVista**: MathVista provides only monolithic accuracy. While MathVerse ablates input modalities, its text descriptions fail to formally capture all diagram constraints, confounding reasoning failures with perceptual omissions. MathLens guarantees zero-information-loss textual equivalences.
- **vs FormalGeo-7K**: FormalGeo-7K operates as a theorem-proving and symbolic solver framework. MathLens repurposes its formal semantics into an empirical multi-axial evaluation suite featuring targeted perception probes, context-isolated queries, and systematic diagram transformations.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Groundbreaking operational decomposition of multimodal reasoning into formal orthogonal components.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across 13 open-weight checkpoints and frontier proprietary models with fine-grained error attribution.
- Writing Quality: ⭐⭐⭐⭐⭐ Highly rigorous, mathematically formalized definitions accompanied by crisp diagnostic analyses.
- Value: ⭐⭐⭐⭐⭐ Directly steers the post-training and architectural design of next-generation multimodal long-thinking reasoners.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Learning to Evolve Scenes: Reasoning about Human Activities with Scene Graphs](https://en.papernotes.org/NeurIPS2026/vlm_reasoning/learning_to_evolve_scenes_reasoning_about_human_activities_with_scene_graph/)
- [\[CVPR 2026\] Reinforce to Learn, Elect to Reason: A Dual Paradigm for Video Reasoning](../../CVPR2026/vlm_reasoning/reinforce_to_learn_elect_to_reason_a_dual_paradigm_for_video_reasoning.md)
- [\[ICML 2026\] Learn to Think: Improving Multimodal Reasoning through Vision-Aware Self-Improvement Training](../../ICML2026/vlm_reasoning/learn_to_think_improving_multimodal_reasoning_through_vision-aware_self-improvem.md)
- [\[NeurIPS 2026\] Visual Latents Know More Than They Say: Unsilencing Latent Reasoning in MLLMs](visual_latents_know_more_than_they_say_unsilencing_latent_reasoning_in_mllms.md)
- [\[ICLR 2026\] VTool-R1: VLMs Learn to Think with Images via Reinforcement Learning on Multimodal Tool Use](../../ICLR2026/vlm_reasoning/vtool-r1_vlms_learn_to_think_with_images_via_reinforcement_learning_on_multimoda.md)

</div>

<!-- RELATED:END -->
