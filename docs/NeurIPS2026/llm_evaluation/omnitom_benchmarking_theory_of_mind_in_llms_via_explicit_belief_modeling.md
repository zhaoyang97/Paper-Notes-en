---
title: >-
  [Paper Note] OmniToM: Benchmarking Theory of Mind in LLMs via Explicit Belief Modeling
description: >-
  [NeurIPS 2026][LLM Evaluation][Theory of Mind] Introduces OmniToM, an explicit belief-structure benchmark with 895 stories and 22,343 labeled belief propositions across seven cognitive dimensions, uncovering a critical actor-specific information tracking bottleneck in current LLMs.
tags:
  - NeurIPS 2026
  - LLM Evaluation
  - Theory of Mind
  - Belief Tracking
  - Cognitive Reasoning
date: 2026-10-31
content_hash: f5ea5bac36443a96
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_evaluation/omnitom_benchmarking_theory_of_mind_in_llms_via_explicit_belief_modeling/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_evaluation/omnitom_benchmarking_theory_of_mind_in_llms_via_explicit_belief_modeling/) for clean math rendering, diagrams, and cross-venue search.

# OmniToM: Benchmarking Theory of Mind in LLMs via Explicit Belief Modeling

**Conference**: NeurIPS 2026  
**arXiv**: [2605.26322](https://arxiv.org/abs/2605.26322)  
**OpenReview**: [https://openreview.net/forum?id=wm4vgQFJmq](https://openreview.net/forum?id=wm4vgQFJmq)  
**Area**: LLM Evaluation  
**Keywords**: Theory of Mind, Explicit Belief Modeling, LLM Evaluation, Cognitive Reasoning, Recursive Belief Attribution  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_evaluation/omnitom_benchmarking_theory_of_mind_in_llms_via_explicit_belief_modeling/](https://en.papernotes.org/NeurIPS2026/llm_evaluation/omnitom_benchmarking_theory_of_mind_in_llms_via_explicit_belief_modeling/)  

## TL;DR
Addressing the inability of traditional endpoint QA to inspect latent mental-state representations, OmniToM introduces an explicit belief-structure modeling benchmark spanning 895 stories and 22,343 seven-dimensional labeled belief propositions, exposing a severe information-tracking bottleneck when LLMs convert narrative facts into actor-specific beliefs.

## Background & Motivation
Theory of Mind (ToM)—the cognitive capacity to infer others' mental states including knowledge, intentions, emotions, and false beliefs—forms the cornerstone of multi-agent collaboration and fluent human-AI interaction. However, contemporary evaluation of large language models (LLMs) on ToM overwhelmingly relies on endpoint question answering (Endpoint QA): given a narrative or dialogue, the model is evaluated solely on whether it selects the correct final option for a social reasoning query (e.g., "Where will Bob look for the ball?"). This end-to-end outcome-scoring paradigm compresses complex multi-actor social reasoning into a single scalar decision, leaving the model's underlying mental-state representations entirely unobserved.

Relying exclusively on endpoint QA introduces major evaluation blind spots and susceptibility to heuristic shortcuts. First, models can frequently guess the correct final answer through superficial statistical associations, commonsense biases, or prompt task scaffolding without actually constructing or maintaining genuine actor-specific mental states. Second, human Theory of Mind is not a monolithic skill, but rather an intricate interplay of distinct cognitive faculties: factual grounding, recursive belief attribution, information access asymmetry, pragmatic inference, and temporal belief revision. When a model fails an endpoint question, evaluators cannot discern whether it missed a key actor, updated an incorrect belief, confounded private versus public information access, or failed pragmatic implicature.

Resolving this evaluation dilemma requires moving from black-box answer selection to white-box explicit representational modeling, directly examining whether models recover the multi-actor belief networks that justify social reasoning. **Core idea: formalize narrative Theory of Mind as explicit belief-structure modeling decoupled into "belief proposition extraction" and "seven-dimensional schema labeling", leveraging an ATOMS-grounded cognitive taxonomy to audit representational bottlenecks in actor-specific belief tracking.**

## Method

### Overall Architecture
OmniToM reconfigures Theory of Mind evaluation into a two-stage explicit modeling workflow. Given an input narrative $\mathcal{S}$, the first stage performs Belief Extraction (Stage 1), where a model applies $f_{ext}(\mathcal{S}) \to \mathbf{B}$ to extract all belief propositions $\mathbf{B}$ governing the story's social dynamics, covering narrated world facts and multi-order beliefs across all participating actors. The second stage performs Belief Labeling (Stage 2), where a model applies $f_{label}(\mathcal{S}, \mathbf{B}_{ab}) \to \mathbf{V}$ to assign each proposition a seven-dimensional schema vector $\mathbf{s}_i = (o_i, t_i, k_i, r_i, c_i, m_i, x_i)$, characterizing its cognitive, factual, and pragmatic properties.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input Narrative Story S<br/>Multi-actor interaction and dynamic belief evolution"] --> B["Stage 1: Belief Extraction<br/>Recursively extract world facts and actor belief triples"]
    B --> C["Bidirectional Semantic Alignment<br/>MatchCount handling one-to-many and compound matches"]
    B --> D["Stage 2: Belief Labeling<br/>Seven-dimensional cognitive schema characterization"]
    D --> E["Fine-Grained Bottleneck Diagnosis<br/>Localize actor knowledge access and representation flaws"]
```

### Key Designs

**1. Explicit Belief Proposition Formulation: Unifying multi-order mental states across actors**
To overcome the opacity of endpoint QA, OmniToM represents all mental states within a narrative as minimal belief propositions, structuring them into a set $\mathbf{B} = \{(a_i, b_i, o_i)\}_{i=1}^n$. Here, $a_i$ denotes the belief holder (a specific character, a group, or the special narrator agent `world` representing objective facts), $b_i$ represents the minimal propositional content statement, and $o_i \in \{0, 1, 2, 3\}$ designates the recursive belief order. Specifically, Order 0 is reserved for narrated world facts; Order 1 captures an actor's belief about the world (e.g., "Bob believes the ball is in the box"); Order 2 captures nested beliefs about another agent's mental state (e.g., "Alice believes Bob thinks the ball is in the box"); and Order 3 handles higher-order recursive attribution. This formulation unifies facts, desires, emotions, informational asymmetries, and false beliefs into a coherent, standardized propositional schema.

**2. ATOMS-Grounded Seven-Dimensional Schema: Decomposing multi-faceted cognitive dimensions**
Grounded in the authoritative Abilities in Theory of Mind Space (ATOMS) taxonomy from developmental psychology, OmniToM operationalizes macro-level task abilities into seven per-proposition operational dimensions, assigning each proposition a feature vector $\mathbf{s}_i = (o_i, t_i, k_i, r_i, c_i, m_i, x_i)$:
- **Order ($o_i \in \{0, 1, 2, 3\}$)**: Captures the recursive depth of mental-state nesting;
- **Truth Status ($t_i \in \{\text{True}, \text{False}, \text{Unknown}\}$)**: Decouples belief attribution from objective factual correctness, crucial for tracking false beliefs and appearance-reality discrepancies;
- **Knowledge Access ($k_i \in \{\text{Private}, \text{Shared}, \text{Public}\}$)**: Formulates information distribution and common ground among agents, enabling rigorous diagnosis of ignorance and deception;
- **Representation ($r_i \in \{\text{Explicit}, \text{Implicit}\}$)**: Distinguishes between directly stated content and beliefs pragmatically inferred from actions or contextual cues;
- **Content Type ($c_i \in \{\text{Location}, \text{Contents/Physical State}, \text{Identity/Relation}, \text{Epistemic}, \text{Desire/Intention}, \text{Emotion}, \text{Trait/Value}, \text{Action/Event}\}$)**: Categorizes semantic domains of mental states;
- **Mental Source ($m_i \in \{\text{Narration}, \text{Perception}, \text{Memory}, \text{Testimony}, \text{Inference}, \text{Imagination}, \text{Unknown}\}$)**: Tracks the epistemic acquisition channel of each belief;
- **Context ($x_i \in \{\text{Deceptive}, \text{Temporal}, \text{Counterfactual}, \text{Neutral}\}$)**: Identifies special situational framings such as deception, temporal obsolescence, or pretense.

**3. Human-Calibrated Annotation Pipeline and Bidirectional Alignment Protocol**
Constructing dense propositional annotations at scale presents significant cognitive load. The authors curated a 21-story gold calibration set across seven retained ToMBench categories, investing over 1,100 person-hours of rigorous human annotation and consensus adjudication (achieving 92.23% three-annotator agreement). Using TELeR Level-4 prompt sweeps, Claude-Sonnet-4.5 was selected as the optimal annotation generator (Stage 1 F1: 72.88%, Stage 2 accuracy: 93.62%) to scale across 895 benchmark stories, producing 22,343 belief propositions and 156,401 labels. For evaluation, Stage 2 utilizes strict exact-match accuracy, while Stage 1 employs an LLM-as-a-judge (GPT-5, calibrated to 72.03% human agreement) with a bidirectional MatchCount protocol:

$$m_{cP}(b) = \begin{cases} 0, & \text{if predicted belief } b \text{ matches no gold belief} \\ 1, & \text{if predicted belief } b \text{ matches one gold belief} \\ 2 \text{ or } 3, & \text{if } b \text{ is compound and matches 2 or 3 distinct gold beliefs} \end{cases}$$

Symmetrically computing $m_{cR}(b)$ for gold beliefs yields story-level precision $P^{(s)} = M_P^{(s)} / |\hat{\mathbf{B}}^{(s)}|$, recall $R^{(s)} = M_R^{(s)} / |\mathbf{B}^{*(s)}|$, and Macro-F1. This protocol prevents duplicate credit for paraphrased propositions while accommodating granularity variations between compound and atomic statements.

## Key Experimental Results

### Main Results
Under a zero-shot setting with TELeR Level 3 prompts, nine prominent open-weight and proprietary LLMs were evaluated. Stage 1 reports category-wise and macro-averaged extraction F1 across seven tasks (GPT-5 is excluded from Stage 1 as it serves as the semantic judge); Stage 2 reports per-dimension and overall macro-averaged labeling accuracy.

| Model | Params | Stage 1: Overall F1 (%) | Order (%) | Truth (%) | Access (%) | Repr (%) | CType (%) | Source (%) | Context (%) | Stage 2: Overall Acc (%) |
|---|---|---|---|---|---|---|---|---|---|---|
| **Gemini-2.5 Flash** | N/A | 54.97 | 95.56 | 84.97 | 71.34 | **87.58** | 85.97 | 84.10 | 92.14 | **85.95** |
| **GPT-5** | N/A | – (Judge) | 95.18 | 82.72 | 66.85 | 83.42 | 79.96 | 83.02 | 88.83 | 82.85 |
| **Mistral-Large 123B** | 123B | 54.10 | **97.25** | **86.53** | 74.14 | 72.87 | 82.83 | **86.32** | **92.97** | 84.70 |
| **Mistral-Small 24B** | 24B | 56.00 | 95.13 | 82.22 | **74.59** | 62.79 | 76.01 | 84.82 | 91.90 | 81.06 |
| **Llama-3.3 70B** | 70B | 47.24 | 92.74 | 83.55 | 67.41 | 72.43 | 72.35 | 76.71 | 91.69 | 79.55 |
| **Qwen3 32B** | 32B | 51.63 | 96.42 | 82.43 | 73.91 | 62.45 | 71.27 | 76.84 | 90.81 | 79.16 |
| **Gemma-3 27B** | 27B | **57.69** | 96.56 | 82.44 | 71.57 | 54.33 | 73.50 | 78.72 | 92.07 | 78.46 |
| **Qwen3 8B** | 8B | 43.41 | 73.38 | 67.17 | 57.94 | 63.77 | 51.43 | 61.49 | 74.62 | 64.26 |
| **Llama-3.1 8B** | 8B | 37.42 | 71.90 | 65.59 | 56.13 | 64.40 | 48.63 | 55.18 | 76.81 | 62.66 |

### Order-Wise Analysis & Ablation Breakdown
The table below illustrates model performance across different recursive belief orders:

| Belief Order | Proportion (%) | Typical Manifestation | Stage 1 Extraction Difficulty | Stage 2 Mean Acc (%) | Primary Bottleneck Dimensions |
|---|---|---|---|---|---|
| **Order 0 (World Facts)** | 32.6% | Objective narrative events, physical states | Low (direct factual extraction) | ~95.2% | Context (temporal status confusions) |
| **Order 1 (Actor Beliefs)** | 57.1% | Subjective beliefs, desires, outdated beliefs | High (fact-to-belief transfer drop) | 71.2% | Access (58.9%), Repr (57.3%) |
| **Order 2+ (Higher-Order)** | 10.3% | Recursive attribution of others' mental states | Very High (nested attribution drop) | 74.4% | Access, Source (complex inference chains) |

### Key Findings
- **Systematic Bottleneck in Actor-Specific Belief Mapping**: In Stage 1, all models reliably extract Order 0 objective facts, but suffer sharp F1 drops when attributing facts to Order 1 or Order 2+ internal mental states. In Stage 2, Order 1 beliefs exhibit the lowest labeling accuracy (71.2%), directly pinpointing failures in tracking how information is distributed to specific actors.
- **Knowledge Access and Representation are Critical Weaknesses**: Across all models, accuracy drops to its lowest on Knowledge Access (56.13%–74.59%) and Representation (54.33%–87.58%). Models struggle to classify whether information is private, shared, or public common ground, frequently confusing explicit stated beliefs with implicit pragmatic inferences.
- **Generation Volume Does Not Guarantee Quality**: The extraction-volume audit confirms that models generating excessive propositions (e.g., Gemini-2.5 Flash with over 22K generated beliefs) achieve high recall at the cost of hallucinated, unsupported propositions. Conversely, compact models like Gemma-3 27B achieve the highest Stage 1 F1 (57.69%) via tighter boundary control, highlighting that precise actor tracking matters more than voluminous proposition generation.

## Highlights & Insights
- **White-Box Evaluation Paradigm Beyond Endpoint QA**: By replacing multiple-choice answer scoring with explicit propositional structures, OmniToM makes internal cognitive tracking failures directly inspectable and interpretable.
- **Translating Cognitive Theory to Computational Benchmarking**: Successfully bridges the developmental psychology ATOMS taxonomy into an operational seven-dimensional engineering schema, providing a principled foundation for future mental-state modeling.
- **Generalizable Intermediate State Tracking**: The paradigm of explicitly decoupling world facts from actor-specific internal states extends naturally to multi-agent negotiation, role-playing dialogue systems, and deceptive alignment defense.

## Limitations & Future Work
- **Text-Only Short Narrative Scope**: Source stories are restricted to seven ToMBench text categories; they do not cover multimodal embodied perception, real-time interactive dialogues, or long-horizon narrative tracking.
- **Bounded Nesting Depth**: Propositions are capped at Order 3 (accounting for only 0.5% of data), leaving deeper recursive strategic reasoning (e.g., Order 4+ in political or adversarial games) unexplored.
- **Semantic Judge Variance**: Stage 1 relies on GPT-5 semantic judging with MatchCount; while it achieves 72.03% human agreement, roughly 28% residual variance remains, requiring careful interpretation of close score margins.

## Related Work & Insights
- **vs ToMi / Hi-ToM / FANToM**: Prior benchmarks rely on synthetic, recursive, or dialogue-based endpoint QA, where guessing correct final answers masks representational deficits. OmniToM makes intermediate belief states explicit, explaining *why* models fail.
- **vs SymbolicToM / Perceptions-to-Beliefs**: SymbolicToM uses belief tracking merely as a scaffolding prompt for downstream QA rather than a primary benchmark target; Perceptions-to-Beliefs focuses strictly on perception-to-belief conversion. OmniToM benchmarks the full life-cycle belief structure directly.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Establishes the first explicit, multi-agent belief-structure modeling benchmark with a seven-dimensional cognitive schema.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Spans 895 stories, 22K propositions, and 9 frontier open and closed models with comprehensive order-wise and dimension-wise analyses.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally rigorous formal definitions, clear and self-consistent mathematical formulation, and exhaustive appendix details.
- Value: ⭐⭐⭐⭐⭐ Critical for dispelling superficial ToM capabilities in LLMs and advancing truly robust social intelligence agents.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICML 2025\] Position: Theory of Mind Benchmarks are Broken for Large Language Models](../../ICML2025/llm_evaluation/position_theory_of_mind_benchmarks_are_broken_for_large_language_models.md)
- [\[ACL 2025\] Towards Dynamic Theory of Mind: Evaluating LLM Adaptation to Temporal Evolution of Human States](../../ACL2025/llm_evaluation/towards_dynamic_theory_of_mind_evaluating_llm_adaptation_to_temporal_evolution_o.md)
- [\[NeurIPS 2026\] CAREBench: Evaluating LLMs' Emotion Understanding by Assessing Cognitive Appraisal Reasoning](carebench_evaluating_llms_emotion_understanding_by_assessing_cognitive_appraisal.md)
- [\[NeurIPS 2026\] RxnOptBench: Benchmarking LLMs for Reaction-Condition Optimization in Organic Methodology](https://en.papernotes.org/NeurIPS2026/llm_evaluation/rxnoptbench_benchmarking_llms_for_reaction-condition_optimization_in_organic_met/)
- [\[NeurIPS 2026\] DiscoverPhysics: Benchmarking LLMs for Out-of-the-Box Scientific Thinking](discoverphysics_benchmarking_llms_for_out_of_the_box_scientific_thinking.md)

</div>

<!-- RELATED:END -->
