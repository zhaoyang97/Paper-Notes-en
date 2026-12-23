---
title: >-
  [Paper Note] Distinguishing Performance From Competence in Evaluations of Humanlike Abstract Reasoning
description: >-
  [NeurIPS 2026][VLM Reasoning][Abstract Reasoning] By evaluating frontier reasoning models on the ConceptARC benchmark across text and vision modalities and auditing their generated natural-language rules, this paper reveals that benchmark accuracy significantly overestimates AI competence in text by rewarding spurious shortcuts, while substantially underestimating underlying competence in vision due to perceptual hurdles.
tags:
  - "NeurIPS 2026"
  - "VLM Reasoning"
  - "Abstract Reasoning"
  - "Performance vs Competence"
  - "ConceptARC"
  - "ARC Benchmark"
  - "Inductive Bias"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/vlm_reasoning/distinguishing_performance_from_competence_in_evaluations_of_humanlike_abstract_/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/vlm_reasoning/distinguishing_performance_from_competence_in_evaluations_of_humanlike_abstract_/) for clean math rendering, diagrams, and cross-venue search.

# Distinguishing Performance From Competence in Evaluations of Humanlike Abstract Reasoning

**Conference**: NeurIPS 2026  
**arXiv**: [2510.02125](https://arxiv.org/abs/2510.02125)  
**Code**: [https://github.com/claasbeger/performance-competence-gap](https://github.com/claasbeger/performance-competence-gap)  
**Area**: VLM Reasoning  
**Keywords**: Abstract Reasoning, Performance vs Competence, ConceptARC, ARC Benchmark, Inductive Bias  
**Web**: [https://en.papernotes.org/NeurIPS2026/vlm_reasoning/distinguishing_performance_from_competence_in_evaluations_of_humanlike_abstract_/](https://en.papernotes.org/NeurIPS2026/vlm_reasoning/distinguishing_performance_from_competence_in_evaluations_of_humanlike_abstract_/)  

## TL;DR
By evaluating frontier reasoning models on the ConceptARC benchmark across text and vision modalities and auditing their generated natural-language rules, this paper reveals that benchmark accuracy significantly overestimates AI competence in text by rewarding spurious shortcuts, while substantially underestimating underlying competence in vision due to perceptual hurdles.

## Background & Motivation
The capacity to rapidly formulate abstractions and deploy them in analogical reasoning constitutes the bedrock of human fluid intelligence, allowing zero-shot adaptation to novel environments. To rigorously assess whether computational systems possess such humanlike abstract reasoning, the Abstraction and Reasoning Corpus (ARC) was established as a gold-standard benchmark grounded explicitly in core-knowledge cognitive priors such as objectness, numerosity, topology, and spatial geometry. With the advent of frontier reasoning models such as OpenAI's o3, Google's Gemini 2.5 Pro, and Anthropic's Claude Sonnet 4, reported accuracy scores on ARC have climbed dramatically, even matching or exceeding average human performance on public evaluation sets. Consequently, assertions have proliferated that state-of-the-art AI systems have achieved genuine human-level general fluid reasoning.

However, cognitive science has long maintained a critical distinction between observed performance (a subject's score or accuracy on a specific test) and underlying competence (the actual cognitive capability the benchmark is intended to measure). In machine learning, neural architectures are notorious for shortcut learning—discovering superficial, dataset-specific correlations that satisfy demonstration constraints without capturing generalizable principles. Standard ARC evaluation protocols rely exclusively on black-box output grid accuracy over 2D integer matrix representations. This setup creates an epistemic blind spot: benchmark accuracy alone cannot determine whether a model solved a puzzle through humanlike conceptual abstraction or by exploiting unintended textual artifacts.

To dissect this performance-competence gap, the authors pivot to the ConceptARC benchmark, which isolates 16 fundamental spatial and semantic concepts into human-intuitive tasks. The study systematically manipulates input modalities (integer matrices vs. raw pixel images), reasoning budgets (token allocations), and Python tool sandbox availability. **Core idea: require models to generate both output grids and explanatory natural-language transformation rules, followed by expert three-way semantic auditing of rule intent, thereby decoupling observed task accuracy from genuine conceptual competence.**

## Method

### Overall Architecture
The authors introduce a dual-track evaluation framework designed to disentangle benchmark performance from cognitive competence on abstract reasoning tasks. Rather than treating grid prediction as a black-box mapping, the framework elicits both an explicit symbolic transformation rule in natural language and the transformed test matrix, validating their mutual faithfulness before subjecting the rule to semantic abstraction classification.

The end-to-end evaluation procedure consists of four sequential stages: multimodal input presentation, dual-output rule/grid generation, rule-grid faithfulness verification, and three-way expert competence auditing:

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["ConceptARC Benchmark<br/>16 Core Concepts / 480 Tasks"] --> B["Multimodal Input & Tool Setup<br/>Text Integer Matrices vs Raw Images (+Python)"]
    B --> C["Dual-Output Generation Protocol<br/>Natural Language Rule + Predicted Grid"]
    C --> D["Faithfulness & Format Auditing<br/>Rule-Grid Alignment Check >90%"]
    D --> E["Dual-Track Competence Assessment<br/>Output Accuracy + 3-Way Rule Categorization"]
    E --> F["Cognitive Gap Diagnosis<br/>Textual Overestimation vs Visual Underestimation"]
```

### Key Designs

**1. Multimodal Decoupling and Tool-Augmented Experimental Protocol**
To isolate modality-specific inductive biases, the evaluation environment exposes models to ConceptARC tasks across strictly controlled conditions. In the textual modality, grids are formatted as standard Chollet integer arrays with color indices from 0 to 9. In the visual modality, tasks are rendered as clean, high-resolution PNG images depicting demonstration and test grids directly to vision-language models. To evaluate the role of test-time compute and external symbolic computation, the authors further cross these modalities with reasoning budgets (Low vs. Medium reasoning effort, where Medium corresponds to approximately 16K reasoning tokens) and Python code execution permissions. This design clarifies whether visual reasoning failures stem from inferential deficits or perceptual processing bottlenecks, while checking whether tool use allows models to compensate via programmatic libraries like OpenCV.

**2. Dual-Output Prompting and Rule-Grid Faithfulness Verification**
To observe the conceptual rationale guiding each grid prediction, the prompt forces models to return a structured JSON object containing two parallel outputs: a natural-language description of the inferred transformation rule and the predicted output grid. Crucially, the rule is elicited as part of the model's committed final answer rather than an unconstrained chain-of-thought scratchpad. To verify that generated rules serve as valid proxies for the models' underlying mechanisms, the research team manually evaluated rule-grid alignment across all reasoning models in the Medium + Tools setting. The analysis confirmed that in over 92% to 98% of evaluated cases, the generated output grid faithfully executed the transformation described in the accompanying rule, validating natural-language rules as authentic behavioral windows into the model's internal solution strategy.

**3. Three-Way Semantic Rule Auditing and Core-Knowledge Lexical Profiling**
To measure competence beyond mere correctness, human annotators evaluated both machine- and human-generated rules against the ground-truth abstractions defined by the ConceptARC creators. Rules were classified into three mutually exclusive categories:
- **Correct-Intended**: The rule accurately accounts for all demonstrations and correctly identifies the intended core-knowledge concept (e.g., "detect and remove the topmost and bottommost objects regardless of size or color").
- **Correct-Unintended**: The rule perfectly fits all demonstration pairs but relies on an unintended, low-abstraction heuristic, spurious correlation, or domain-specific shortcut (e.g., sorting shapes by the numerical value of their arbitrary color index or relying on 4-neighbor flood-fill to the grid border).
- **Incorrect**: The rule fails to describe the transformations demonstrated in the prompt.

To eliminate subjective human grading biases, the study further deployed an automated lexical analysis pipeline using spaCy lemmatization. By tracking the distribution of "objectness terms" (e.g., *object*, *shape*, *polygon*, *rectangle*) versus "grid-specific terms" (e.g., *cell*, *pixel*, *row*, *value*, *coordinate*), the authors quantitatively characterized the foundational disparity between human and AI representational priors.

### A Worked Example
Consider a representative task from the `Above vs. Below` concept group in ConceptARC:
- **Intended Abstraction**: Across multiple colored components, identify the spatial outlier positioned strictly above or below the primary cluster and eliminate it.
- **Human Rule**: "Keep the central objects intact; eliminate the standalone shapes at the top and bottom borders." (*Correct-Intended*).
- **Model Shortcut Rule (o3, Textual)**: "Find every cell matching the largest non-zero color integer in the grid and inspect upward in the same column. If consecutive cells contain the only other non-zero color, overwrite them with the largest color integer." (*Correct-Unintended*). While this rule produces a 100% accurate output grid on demonstrations where the target color coincidentally had a higher integer index, it exploits arbitrary numerical encodings and fails completely under arbitrary color permutation.

## Quantitative Results

### Main Results
The primary evaluation assessed pass@1 output-grid accuracy across 480 ConceptARC tasks for frontier reasoning models (OpenAI o3, Anthropic Claude Sonnet 4, Google Gemini 2.5 Pro) and human participants.

| Model / Evaluator | Modality | Low Effort (%) | Medium Effort (%) | Low Effort + Python (%) | Medium Effort + Python (%) |
|---|:---:|:---:|:---:|:---:|:---:|
| **o3** | Text (t) | 68.3 | **77.1** | 67.9 | 75.6 |
| **o3** | Vision (v) | 6.7 | 5.6 | 18.1 | **29.2** |
| **Claude Sonnet 4** | Text (t) | – | 60.2 | – | 55.0 |
| **Claude Sonnet 4** | Vision (v) | – | 5.2 | – | 6.9 |
| **Gemini 2.5 Pro** | Text (t) | – | 66.0 | – | 60.4 |
| **Gemini 2.5 Pro** | Vision (v) | – | 4.2 | – | 5.8 |
| **Human Expert** | Vision (v) | – | – | – | **73.0** |

*Note: Non-reasoning models scored substantially lower (GPT-4o reached 14.6% in text without tools and 0.0% in vision; Llama 4 Scout achieved 6.7% in text; Qwen 2.5 VL 72B achieved 9.2% in text).*

### Ablation & Rule-Category Breakdown
In the Medium Effort + Python Tools configuration, the authors audited the distribution of rule categories for both correct and incorrect output grids across 480 tasks (all values in %):

| Subject | Modality | Output Grid Acc | Correct Grid: Intended Rule | Correct Grid: Unintended Rule | Correct Grid: Incorrect Rule | Incorrect Grid: Intended Rule |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| **Human** | Vision | 73.0 | **91.1** | 3.9 | 5.0 | – |
| **o3** | Text | 75.6 | 72.7 | 20.9 | 6.3 | 9.4 |
| **o3** | Vision | 29.2 | 70.0 | 19.3 | 10.7 | **27.6** |
| **Claude Sonnet 4** | Text | 55.0 | 80.3 | 9.5 | 9.1 | 29.6 |
| **Claude Sonnet 4** | Vision | 6.9 | 57.6 | 6.1 | 33.3 | 11.2 |
| **Gemini 2.5 Pro** | Text | 60.4 | 72.4 | 19.7 | 7.9 | 5.8 |
| **Gemini 2.5 Pro** | Vision | 5.8 | 78.6 | 3.6 | 17.9 | 20.1 |

*Note: Human statistics exclude 18.8% unclassifiable/unclear rules. In vision, o3 induced correct-intended rules on 40.0% of all tasks despite achieving only 29.2% output grid accuracy ($p < 10^{-5}$ via two-sided exact McNemar test).*

### Key Findings
- **Textual Performance Overestimates Competence**: In the text modality, o3 surpassed human performance with 77.1% accuracy. However, **27.2%** of its correct solutions relied on unintended shortcuts or outright incorrect rules (compared to only ~7% for humans). High benchmark scores in text heavily mask superficial heuristic overfitting.
- **Visual Performance Underestimates Competence**: In raw visual mode, grid output accuracy collapsed across all models (o3 without tools reached 5.6%, Claude 5.2%, Gemini 4.2%). Yet rule auditing revealed that models successfully derived the correct-intended abstract rule far more often than their grid accuracy suggested (for o3, 40.0% intended rules vs. 29.2% grid accuracy; for Gemini, 23.5% vs. 5.8%). Failures were dominated by low-level perceptual errors (e.g., misestimating grid dimensions or cell coordinate offsets) rather than failures of high-level abstract reasoning.
- **Divergence in Cognitive Priors**: Automated lexical analysis revealed that human rules overwhelmingly relied on objectness-centric vocabulary (*object*, *shape*, *square*), whereas frontier LLMs predominantly employed coordinate- and token-level vocabulary (*cell*, *pixel*, *row*, *value*), underscoring a fundamental lack of innate compositional object priors in foundation models.

## Insights & Takeaways
- **A Cognitive Science Antidote to Benchmark Goodhart's Law**: The paper demonstrates why treating accuracy as an uncritical proxy for intelligence in ARC evaluations is flawed, offering an actionable methodology to separate task execution from true conceptual competence.
- **The Pitfall of Integer Encodings**: Presenting geometric grids as numerical arrays induces severe shortcut vulnerabilities, where models fabricate rules based on mathematical parity or magnitude of arbitrary color indices instead of physical geometry.
- **De-biasing Visual Reasoning Assessment**: Low visual reasoning scores in current multimodal benchmarks often reflect fine-grained raster rendering bottlenecks rather than reasoning failure, suggesting that equipping VLMs with visual grounding tools or symbolic spatial sketches could unlock latent conceptual reasoning.

## Limitations & Future Work
- **Manual Auditing Bottlenecks**: Auditing natural-language rules across 480 tasks required extensive human annotation and consensus discussion, which does not easily scale to larger benchmarks like ARC-AGI-2 without automated LLM judges.
- **Evaluation Scope**: Experiments focused on pass@1 evaluations and did not explore extreme test-time search budgets (e.g., high-effort o3 or extensive test-time training pipelines).
- **Future Directions**: Developing certified semantic rule-verification tools based on Domain-Specific Languages (DSLs) and incorporating neuro-symbolic objectness priors into multimodal pretraining architectures.

## Related Work & Comparison
- **vs. Chollet ARC-AGI-1 / ARC-AGI-2**: While Chollet's benchmarks evaluate general fluid intelligence via end-to-end grid accuracy on complex compositions of priors, this paper utilizes ConceptARC to isolate individual core priors and audits natural-language rationale rules directly.
- **vs. Moskvichev et al. (ConceptARC)**: Extends the original ConceptARC benchmark into the frontier reasoning era (o3, Sonnet 4, Gemini 2.5 Pro) across text vs. vision modalities, tool use, and rule faithfulness validation.
- **vs. Bongard & RAVEN Visual Benchmarks**: Corroborates findings on Bongard and RPM problems that VLM performance drops are driven primarily by low-level perceptual parsing difficulties rather than high-level inductive reasoning failures.

## Evaluation
- Novelty: ⭐⭐⭐⭐⭐ Pioneering empirical demonstration of the performance-vs-competence divergence on the ARC benchmark family.
- Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive cross-modal analysis, inter-annotator agreement ($\kappa = 0.70$), lexical profiling, and repeated-run stability checks.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous conceptual distinctions, transparent error taxonomies, and clear presentation of cognitive science principles.
- Impact: ⭐⭐⭐⭐⭐ Highly influential for the evaluation of frontier reasoning models, benchmark design, and AI safety in human-aligned reasoning.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] StemBind: When MLLMs Get Lost Between Rules and Instances in Abstract Visual Reasoning](https://en.papernotes.org/NeurIPS2026/vlm_reasoning/stembind_when_mllms_get_lost_between_rules_and_instances_in_abstract_visual_reas/)
- [\[ECCV 2026\] Natural Image Pretraining Improves Abstract Reasoning](https://en.papernotes.org/ECCV2026/vlm_reasoning/natural_image_pretraining_improves_abstract_reasoning/)
- [\[CVPR 2026\] Think Visually, Reason Textually: Vision-Language Synergy in Abstract Reasoning](../../CVPR2026/vlm_reasoning/think_visually_reason_textually_vision-language_synergy_in_abstract_reasoning.md)
- [\[ICLR 2026\] VisuRiddles: Fine-Grained Perception is a Primary Bottleneck for Multimodal Large Language Models in Abstract Visual Reasoning](../../ICLR2026/vlm_reasoning/visuriddles_fine-grained_perception_is_a_primary_bottleneck_for_multimodal_large.md)
- [\[NeurIPS 2026\] Touch-R1: Reinforcing Touch Reasoning in MLLMs](https://en.papernotes.org/NeurIPS2026/vlm_reasoning/touch-r1_reinforcing_touch_reasoning_in_mllms/)

</div>

<!-- RELATED:END -->
