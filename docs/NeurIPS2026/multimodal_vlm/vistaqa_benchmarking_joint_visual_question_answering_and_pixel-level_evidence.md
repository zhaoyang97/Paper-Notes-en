---
title: >-
  [Paper Note] VistaQA: Benchmarking Joint Visual Question Answering and Pixel-Level Evidence
description: >-
  [NeurIPS 2026][Multimodal VLM][Multimodal Large Language Models] Introduces VistaQA, a benchmark for jointly evaluating free-form textual answer correctness and pixel-level supporting evidence masks, along with Grove, an uncompensable geometric-mean joint metric, exposing a severe modality gap in aligning reasoning and visual evidence among frontier multimodal models.
tags:
  - "NeurIPS 2026"
  - "Multimodal VLM"
  - "Multimodal Large Language Models"
  - "Visual Question Answering"
  - "Fine-grained Grounding"
  - "Joint Evaluation"
  - "Visual Hallucination"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/vistaqa_benchmarking_joint_visual_question_answering_and_pixel-level_evidence/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/vistaqa_benchmarking_joint_visual_question_answering_and_pixel-level_evidence/) for clean math rendering, diagrams, and cross-venue search.

# VistaQA: Benchmarking Joint Visual Question Answering and Pixel-Level Evidence

**Conference**: NeurIPS 2026  
**arXiv**: [2605.20676](https://arxiv.org/abs/2605.20676)  
**OpenReview**: [https://openreview.net/forum?id=26ADcnvSjf](https://openreview.net/forum?id=26ADcnvSjf)  
**Code**: [https://vistaqa.github.io](https://vistaqa.github.io)  
**Area**: Multimodal VLM  
**Keywords**: Multimodal Large Language Models, Visual Question Answering, Fine-grained Grounding, Joint Evaluation, Visual Hallucination  
**Web**: [https://en.papernotes.org/NeurIPS2026/multimodal_vlm/vistaqa_benchmarking_joint_visual_question_answering_and_pixel-level_evidence/](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/vistaqa_benchmarking_joint_visual_question_answering_and_pixel-level_evidence/)  

## TL;DR
Introduces VistaQA, a benchmark for jointly evaluating free-form textual answer correctness and pixel-level supporting evidence masks, along with Grove, an uncompensable geometric-mean joint metric, exposing a severe modality gap in aligning reasoning and visual evidence among frontier multimodal models.

## Background & Motivation
Multimodal large language models (MLLMs) have demonstrated rapid progress across visual question answering, image captioning, and complex compositional reasoning. However, standard evaluation benchmarks predominantly judge model capability through surface-level textual correctness. This single-modality evaluation regime conceals critical reliability concerns: a model can easily exploit strong linguistic priors to guess correct answers without grounding its reasoning in relevant visual regions, or it may produce plausible yet ungrounded responses under visual contradictions. In safety-critical physical environments such as autonomous driving and embodied robotics, systems must not only generate accurate conclusions, but also provide precise pixel-level physical evidence to substantiate their decisions, an indispensable prerequisite for interpretability and deployment trust.

Existing paradigms attempting to bridge grounding and answering remain profoundly divided. On one hand, reasoning segmentation models achieve competitive pixel-level localization, yet they fail to produce rich, free-form natural language explanations. On the other hand, general-purpose frontier MLLMs excel at high-level semantic reasoning, but fundamentally lack mechanisms to generate fine-grained visual evidence. While some recent benchmarks incorporate bounding boxes or referring expressions into question answering, they typically treat localization as an auxiliary referring pointer rather than causal explanatory evidence. Furthermore, their evaluation protocols calculate text accuracy and segmentation quality as decoupled, independent metrics, allowing high performance on one modality to compensate for complete failure on the other and masking the persistent "right answer for the wrong visual reason" failure mode across single instances.

To resolve this critical divide, this paper establishes a benchmark where answer correctness and pixel-level visual evidence are strictly coupled. **Core idea: construct VistaQA, a benchmark spanning diverse tasks and domains with rigorous human verification and adversarial hallucination cases, paired with Grove, a unified evaluation metric based on smoothed geometric means that enforces joint correctness without cross-modality compensation.**

## Method

### Overall Architecture
VistaQA centers on the joint evaluation of free-form answers and pixel-level evidence grounding, comprising a curated high-quality benchmark dataset and the Grove unified evaluation metric. The evaluation pipeline takes a model's prediction consisting of two outputs: a free-form textual answer and a set of pixel-level evidence segmentation masks (or an empty set if the entity is absent or unanswerable). The evaluation pipeline assesses semantic text correctness and bipartite matching mask fidelity independently, subsequently aggregating them via an epsilon-floored geometric mean into a per-sample joint score.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input Image and QA Prompt"] --> B["Benchmark Construction<br/>Cross-domain collection + expert mask curation + adversarial QA"]
    B --> C["Model Joint Prediction<br/>Output free-form text answer and evidence mask set"]
    C --> D["Semantic Judge Scoring<br/>Qwen2.5-14B semantic verdict for text correctness Sa"]
    C --> E["Bipartite Matching Mask Scoring<br/>Multi-instance IoU matching and empty-set hallucination penalty Sm"]
    D --> F["Grove Joint Metric<br/>Epsilon-floor smoothing and per-sample geometric mean aggregation"]
    E --> F
    F --> G["Final Benchmark Report<br/>Uncompensable joint performance across tasks and domains"]
```

### Key Designs

**1. Adversarial Quality-Controlled Construction Pipeline Across Six Tasks and Six Domains**
To overcome the pervasive mask distortions and semantic hallucination errors of automated pipelines when generating complex image-question-mask triplets, VistaQA employs a multi-stage pipeline combining automated candidate generation with rigorous multi-round human verification. The dataset spans 6 cognitive task types (identification, attribute, OCR, spatial, counting, and comparison) across 6 visual domains (indoor, outdoor, autonomous driving, robotics, science, and mathematics), totaling 1,157 curated samples. Crucially, it incorporates 314 adversarial hallucination-aware samples (approximately 27.1%) where queried entities are non-existent or unanswerable. Ground-truth masks for indoor and outdoor scenes are extracted from SA-1B annotations, while mathematics samples are generated programmatically. For autonomous driving and scientific schematics, annotators manually refine and redraw masks over SAM3 outputs to ensure precise delineations of subtle visual evidence.

**2. Bipartite Matching Mask Fidelity Score for Multi-Instance and Empty Sets**
To evaluate segmentation fidelity uniformly across single-instance, multi-instance, and hallucination scenarios, the framework introduces a bipartite matching mask score $S_m(P, G)$ computed via the Hungarian algorithm. Given predicted mask set $P$ and ground-truth mask set $G$:
$$S_{m}(P,G)=\begin{cases}1&\text{if }G=\emptyset\wedge P=\emptyset\\0&\text{if }G=\emptyset\wedge P\neq\emptyset\\\dfrac{1}{\max(|P|,|G|)}\displaystyle\sum_{(p,g)\in\mathcal{B}}\text{IoU}(p,g)&\text{otherwise}\end{cases}$$
where $\mathcal{B}$ denotes the optimal bipartite matching between $P$ and $G$. When no evidence exists and the model correctly predicts an empty mask set, a full score of 1 is awarded; if a spurious mask is hallucinated, a score of 0 is assigned. In regular grounded cases, the sum of IoU over matched pairs is normalized by $\max(|P|, |G|)$ to simultaneously penalize missed detections and false positives.

**3. Epsilon-Floored Geometric Mean Joint Evaluation Metric (Grove)**
Traditional arithmetic averaging allows one modality to mask catastrophic failures in the other, while naive multiplication ($S_a \times S_m$) causes valuable localization signals to collapse entirely to zero whenever text prediction fails. Grove first obtains binary semantic correctness $S_a \in \{0, 1\}$ using an LLM-as-a-judge protocol (validated with Qwen2.5-14B), and applies an epsilon-floor smoothing $\epsilon = 0.1$ to both modalities:
$$S_a' = \max(S_a, \epsilon), \quad S_m' = \max(S_m, \epsilon)$$
The per-sample joint score $\mathcal{S}$ is computed via geometric mean, and the overall dataset Grove score is the mean across all $N$ samples:
$$\mathcal{S} = \sqrt{S_a' \cdot S_m'}, \qquad \text{Grove} = \frac{1}{N}\sum_{i=1}^{N}\mathcal{S}_{i}$$
The mathematical property of the geometric mean strictly penalizes imbalance between the two axes: if one modality fails completely ($S_a = 0$), even an ideal mask ($S_m = 1.0$) yields a joint score of only $\sqrt{0.1 \times 1.0} \approx 0.316$. At the same time, partial evidence signals are preserved without collapsing to zero, preventing unilateral modality compensation.

## Key Experimental Results

### Main Results
Evaluated on 4 NVIDIA RTX 4090 GPUs, experiments benchmark dedicated reasoning segmentation models (such as LISA, UniPixel, Sa2VA, and VRT-RL) alongside hybrid pipelines pairing frontier MLLMs with SAM3. The table presents per-task Grove scores alongside overall text accuracy ($\mathcal{T}$), overall mIoU ($\mathcal{M}$), and overall Grove.

| Model | Type | Ident. | Attr. | OCR | Spatial | Count | Comp. | Text $\mathcal{T}$ | Mask $\mathcal{M}$ | Grove |
|---|---|---|---|---|---|---|---|---|---|---|
| LISA-7B | Dedicated Seg. | 15.16 | 16.92 | 12.44 | 15.29 | 16.56 | 16.23 | 7.26 | 17.81 | 15.47 |
| SESAME-7B | Dedicated Seg. | 17.90 | 17.14 | 13.62 | 18.48 | 17.60 | 16.90 | 3.20 | 23.67 | 17.02 |
| GLaMM-7B | Dedicated Seg. | 14.86 | 12.89 | 12.34 | 14.19 | 11.84 | 14.70 | 1.38 | 14.69 | 13.53 |
| UniPixel-7B | Dedicated Seg. | 22.24 | 28.29 | 22.19 | 19.90 | 15.36 | 26.34 | 21.26 | 20.43 | 22.39 |
| Sa2VA-8B | Dedicated Seg. | 26.79 | 30.44 | 25.36 | 22.87 | 20.46 | 28.36 | 29.04 | 21.01 | 25.74 |
| VRT-RL | Dedicated Seg. | 34.92 | 28.74 | 27.43 | 24.44 | 29.94 | 28.01 | 36.30 | 24.25 | 29.02 |
| TreeVGR-7B | Dedicated Seg. | 18.28 | 18.55 | 16.42 | 17.90 | 20.25 | 22.65 | 16.08 | 19.66 | 19.03 |
| Qwen3-VL-4B-I + SAM3 | Hybrid Pipeline | 50.36 | 47.46 | 40.96 | 36.32 | 45.52 | 38.43 | 53.15 | 39.91 | 43.30 |
| Qwen3-VL-32B-I + SAM3 | Hybrid Pipeline | 48.41 | 46.37 | 42.14 | 35.91 | 45.72 | 37.41 | 57.65 | 36.02 | 42.72 |
| Gemini 3 + SAM3 | Hybrid Pipeline | 43.10 | 40.11 | 42.55 | 33.53 | 42.81 | 35.84 | 62.32 | 34.99 | 39.63 |
| GPT-5.4 + SAM3 | Hybrid Pipeline | 48.22 | 40.43 | 41.33 | 35.62 | 47.06 | 35.86 | 53.50 | 39.26 | 41.50 |
| GPT-5.4-T + SAM3 | Hybrid Pipeline | 53.62 | 44.73 | 44.16 | 38.86 | 52.21 | 38.93 | 61.02 | 41.98 | 45.53 |

### Ablation Study
To validate the reliability of Qwen2.5-14B as an LLM judge for free-form answers and the sensitivity of the flooring parameter $\epsilon$, the authors conducted agreement tests against human annotators ($N=250$) and stability analyses across varying smoothing thresholds.

| Judge / Metric | Accuracy | Cohen's $\kappa$ | $F_1$ Score | Note |
|---|---|---|---|---|
| Exact Match | 0.520 | 0.000 | 0.000 | Near-chance accuracy, fails to evaluate free-form paraphrasing |
| Qwen2.5-14B (Default Judge) | 0.920 | 0.840 | 0.921 | Strong agreement with human ground truth, cost-effective |
| GPT-5.4 (Frontier Reference) | 0.932 | 0.864 | 0.931 | Marginally higher agreement, validates Qwen judge choice |

| Smoothing Setting | Overall Rank Corr. (Spearman $\rho$) | Task Corr. ($\rho$) | Domain Corr. ($\rho$) | Discriminability & Sensitivity |
|---|---|---|---|---|
| $\epsilon = 0.01$ | 1.000 | $\ge 0.971$ | $\ge 0.974$ | Severe penalty on single-axis failure, risks partial score collapse |
| $\epsilon = 0.05$ | 1.000 | $\ge 0.986$ | $\ge 0.975$ | Strictly maintains model ranking monotonicity |
| $\epsilon = 0.10$ (Selected Default) | 1.000 | 1.000 (Base) | 1.000 (Base) | Optimal discriminability while preserving joint sensitivity |

### Key Findings
- **Persistent Modality Gap**: Even the strongest system, GPT-5.4-Thinking + SAM3, achieves an overall Grove score of only 45.53%, showing that high answer accuracy and precise evidence localization rarely align on the exact same sample.
- **Deceptive Marginal Metrics**: Frontier MLLMs exceed 60% text accuracy on several tasks, but their mask scores remain low; single-modality evaluations fail to detect cases where the model answers correctly while segmenting completely irrelevant regions.
- **Math and Symbolic Grounding Bottleneck**: Mathematics proved to be the most challenging domain across all models, with Grove scores frequently falling below 30 due to difficulties in grounding abstract geometric and symbolic logic in pixels.
- **Degradation under Multi-Instance Grounding**: In counting and multi-instance scenes, dedicated models like UniPixel and Sa2VA experienced dramatic performance drops exceeding 26 points in mask score, whereas large-scale hybrid pipelines better preserved performance through multi-hop spatial reasoning.

## Highlights & Insights
- Introduces Grove, an uncompensable smoothed geometric-mean metric that prevents score collapse while eliminating cross-modality score padding.
- Establishes VistaQA as the first grounded VQA benchmark covering 6 distinct real-world domains with 27.1% adversarial hallucination-aware samples.
- Formally differentiates between referring segmentation and evidentiary visual grounding, shifting evaluation from what models say to the validity of the visual evidence they rely on.

## Limitations & Future Work
- Restricted to static 2D images, lacking extensions to temporal video reasoning and multi-view embodied physical trajectories.
- Construction requires extensive manual annotation and expert mask refinement, constraining total benchmark scale to 1,157 instances.
- Future work could explore using Grove as a dense reinforcement learning reward signal to directly align multimodal reasoning steps with fine-grained pixel attention.

## Related Work & Insights
- **vs VRT-Bench / TreeBench**: While VRT-Bench and TreeBench explore evidence grounding, both evaluate text accuracy and mask IoU as decoupled independent metrics without enforcing joint consistency or negative hallucination samples; VistaQA enforces uncompensable joint alignment.
- **vs LISA / GLaMM / Sa2VA**: Dedicated reasoning segmentation models treat masks as the sole objective, losing the ability to formulate comprehensive free-form natural language answers; VistaQA drives the development of unified models capable of simultaneous verbal and visual reasoning.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Pioneering uncompensable joint evaluation benchmark for free-form VQA and pixel-level evidence grounding.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Evaluates 14 competitive architectures with comprehensive sensitivity and human alignment analyses.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear, structured, and mathematically rigorous formulation.
- Value: ⭐⭐⭐⭐⭐ Establishes a foundational standard for mitigating visual hallucinations and ungrounded multimodal reasoning.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Not Another Text Benchmark: Putting the “Visual” Back in Visual Question Answering for Large Video Models](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/not_another_text_benchmark_putting_the_visual_back_in_visual_question_ans/)
- [\[CVPR 2026\] VQ-VA World: Towards High-Quality Visual Question-Visual Answering](../../CVPR2026/multimodal_vlm/vq-va_world_towards_high-quality_visual_question-visual_answering.md)
- [\[CVPR 2026\] SEA: Evaluating Sketch Abstraction Efficiency via Element-level Commonsense Visual Question Answering](../../CVPR2026/multimodal_vlm/sea_evaluating_sketch_abstraction_efficiency_via_element-level_commonsense_visua.md)
- [\[ACL 2025\] MTVQA: Benchmarking Multilingual Text-Centric Visual Question Answering](../../ACL2025/multimodal_vlm/mtvqa_benchmarking_multilingual_text-centric_visual_question_answering.md)
- [\[AAAI 2026\] MAVIS: A Benchmark for Multimodal Source Attribution in Long-form Visual Question Answering](../../AAAI2026/multimodal_vlm/mavis_a_benchmark_for_multimodal_source_attribution_in_long-form_visual_question.md)

</div>

<!-- RELATED:END -->
