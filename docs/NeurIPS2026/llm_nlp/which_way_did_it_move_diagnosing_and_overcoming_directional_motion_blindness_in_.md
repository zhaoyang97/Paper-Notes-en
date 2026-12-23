---
title: >-
  [Paper Note] Which Way Did It Move? Diagnosing and Overcoming Directional Motion Blindness in Video-LLMs
description: >-
  [NeurIPS 2026][LLM (Other)][Video-LLM] The paper reveals that current Video-LLMs suffer from "directional motion blindness" on elementary image-plane motion directions, diagnoses this as a "direction binding gap" where the internal linear signal fails to bind to verbal answer options, and introduces DeltaDirect, a training-only objective that predicts normalized 2-D motion vectors from adjacent-frame projector feature deltas with zero inference overhead.
tags:
  - "NeurIPS 2026"
  - "LLM (Other)"
  - "Video-LLM"
  - "directional motion blindness"
  - "concept vector analysis"
  - "projector supervision"
  - "feature delta"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_nlp/which_way_did_it_move_diagnosing_and_overcoming_directional_motion_blindness_in_/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_nlp/which_way_did_it_move_diagnosing_and_overcoming_directional_motion_blindness_in_/) for clean math rendering, diagrams, and cross-venue search.

# Which Way Did It Move? Diagnosing and Overcoming Directional Motion Blindness in Video-LLMs

**Conference**: NeurIPS 2026  
**arXiv**: [2605.22823](https://arxiv.org/abs/2605.22823)  
**Paper**: [https://arxiv.org/abs/2605.22823](https://arxiv.org/abs/2605.22823)  
**Code**: [https://github.com/KHU-VLL/DeltaDirect](https://github.com/KHU-VLL/DeltaDirect)  
**Area**: Video Understanding  
**Keywords**: Video-LLM, directional motion blindness, concept vector analysis, projector supervision, feature delta  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_nlp/which_way_did_it_move_diagnosing_and_overcoming_directional_motion_blindness_in_/](https://en.papernotes.org/NeurIPS2026/llm_nlp/which_way_did_it_move_diagnosing_and_overcoming_directional_motion_blindness_in_/)  

## TL;DR
The paper reveals that current Video-LLMs suffer from "directional motion blindness" on elementary image-plane motion directions, diagnoses this as a "direction binding gap" where the internal linear signal fails to bind to verbal answer options, and introduces DeltaDirect, a training-only objective that predicts normalized 2-D motion vectors from adjacent-frame projector feature deltas with zero inference overhead.

## Background & Motivation
Recent Video Large Language Models (Video-LLMs) have achieved rapid progress on long-form video question answering, temporal event ordering, and complex action understanding across various temporal benchmarks. However, when presented with a seemingly trivial visual perceptual primitive—determining whether a single geometric object in an image plane moves left, right, up, or down—most state-of-the-art Video-LLMs (such as LLaVA-Video, Video-LLaVA, and InternVL, as well as proprietary models like GPT-4o and Gemini 2.5 Flash) perform near random chance (25%). While humans perceive signed motion direction instantaneously and effortlessly as a foundational visual and navigation primitive, modern multimodal models fail systematically, a failure mode the authors term "directional motion blindness."

This failure cannot be attributed simply to external prompt design or visual feature loss. In standard video instruction tuning datasets (e.g., LLaVA-Video-178K and VideoChat2-IT), fewer than 1% of QA pairs actually depend on motion direction after strict semantic filtering, and external input scaffolds like spatial coordinate grids or step-by-step reasoning prompts fail to close the performance gap. Meanwhile, linear probing reveals that frozen vision encoders and vision-language projectors retain over 96% linear decodability for motion direction. Probing internal representations shows that direction information remains preserved across LLM visual tokens and at the final readout token position, yet the model fails to map this representation to the prompt-specific randomized option characters, exposing a severe "direction binding gap." While synthetic instruction tuning closes this gap on the source domain, generalization degrades severely when moving out-of-domain to natural backgrounds and complex cutouts; concept vector analysis shows that the representation orientations remain aligned across domains, but visual complexity induces a sharp magnitude deficit at the readout token.

To resolve this bottleneck without modifying the inference-time architecture or token sequence, the paper attacks the visual-language interface directly before features enter the LLM. **The core idea is to introduce DeltaDirect, a training-only auxiliary objective at the projector output that computes spatial-mean-pooled adjacent-frame feature deltas to supervise a lightweight linear head predicting normalized 2-D motion displacement vectors, recovering signal magnitude and closing the binding gap out-of-domain with zero inference overhead.**

## Method

### Overall Architecture
The DeltaDirect pipeline operates across the visual encoding and language decoding stages of a Video-LLM. Given $T$ sampled video frames, a frozen vision encoder extracts visual representations that are mapped into the LLM embedding dimension by a multimodal projector, yielding visual token sequence $\mathbf{F} \in \mathbb{R}^{T \times N \times D}$. At this point, the architecture splits: the primary pathway passes visual tokens alongside text instruction tokens into the LLM for autoregressive next-token prediction, while DeltaDirect operates as a training-only auxiliary branch on the projector output, taking temporal differences between adjacent frame features, spatially pooling them into motion descriptors, and supervising a lightweight linear head against normalized 2-D ground-truth displacement vectors.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input Video Frames<br/>T=8 frame uniform sampling"] --> B["Vision Encoder & Projector<br/>Extract projected tokens F"]
    B --> C["Motion-Induced Feature Deltas<br/>Adjacent-frame differencing & spatial pooling"]
    C --> D["Normalized Motion Vector Prediction<br/>Lightweight linear head predicts 2-D vector"]
    D --> E["Joint Multi-Task Training<br/>Next-token CE loss + MVP auxiliary loss"]
    B --> F["LLM Autoregressive Generation<br/>Readout token decodes answer option"]
    E -.->|Auxiliary branch discarded at inference| F
```

### Key Designs

**1. Motion-Induced Feature Deltas: Suppressing Static Appearance via Frame Differences**

Standard vision projectors pass representations dense in static background appearance and high-frequency textures, which easily overpower subtle temporal displacement signals. To compel the projector to encode dynamic variations explicitly, DeltaDirect calculates temporal feature differences between consecutive frames directly on projector output $\mathbf{F} \in \mathbb{R}^{T \times N \times D}$. Temporal subtraction naturally cancels out static scene content that remains constant across adjacent frames, highlighting motion-induced changes. Spatially averaging across all $N$ token positions yields a compact global motion descriptor $\boldsymbol{\delta}_t$:
$$
\boldsymbol{\delta}_t = \frac{1}{N} \sum_{n=1}^N \left(\mathbf{F}_{t+1}[n] - \mathbf{F}_t[n]\right) \in \mathbb{R}^D, \quad t=1, \dots, T-1
$$
This design requires no optical flow computation or recurrent temporal modules, operating entirely within the native visual-language projection space before features enter the LLM.

**2. Normalized 2-D Motion Vector Prediction: Geometry-Preserving Continuous Regression**

Rather than treating motion directions as discrete categorical targets (e.g., 4-way or 8-way classification), DeltaDirect preserves Euclidean geometric relationships. In the synthetic MoDirect-Inst dataset, object center coordinates $\mathbf{c}_t \in \mathbb{R}^2$ are known analytically. DeltaDirect computes adjacent-frame displacement vectors and normalizes them by their $L_2$ norm to form continuous unit vector targets $\mathbf{m}_t$:
$$
\mathbf{m}_t = \frac{\mathbf{c}_{t+1} - \mathbf{c}_t}{\|\mathbf{c}_{t+1} - \mathbf{c}_t\|_2 + \epsilon} \in \mathbb{R}^2
$$
This formulation eliminates speed magnitude variations, ensuring that opposite physical directions produce opposite vector targets while orthogonal directions remain perpendicular. A lightweight linear head $\mathbf{W} \in \mathbb{R}^{2 \times D}, \mathbf{b} \in \mathbb{R}^2$ with only $2D + 2$ parameters then predicts the vector: $\hat{\mathbf{m}}_t = \mathbf{W}\boldsymbol{\delta}_t + \mathbf{b}$.

**3. Concept Vector Magnitude Recovery: Overcoming Out-of-Domain Attenuation**

By extracting direction concept vectors $\mathbf{v}_{d,A}^\ell$ using difference-in-means across LLM layers, the authors discover that instruction-tuned models align their unit orientation vectors $\hat{\mathbf{v}}_{d,A}^\ell$ across domains (late-layer cosine similarity $>0.9$), yet suffer from severe magnitude attenuation $\|\mathbf{v}_{d,A}^\ell\|$ when confronted with visual complexity in out-of-domain videos (such as Cutout-on-Real). DeltaDirect enforces direct vector supervision at the projector level, boosting the magnitude of signed displacement signals before the LLM processes them. This compensates for the magnitude deficit and enables robust option binding under complex real-world visual conditions.

### Loss & Training
The total training objective combines the standard language modeling cross-entropy loss $\mathcal{L}_{\mathrm{LM}}$ with the auxiliary Motion Vector Prediction (MVP) loss $\mathcal{L}_{\mathrm{MVP}}$:
$$
\mathcal{L}_{\mathrm{total}} = \mathcal{L}_{\mathrm{LM}} + \lambda \mathcal{L}_{\mathrm{MVP}}
$$
where $\mathcal{L}_{\mathrm{MVP}}$ computes the Mean Squared Error (MSE) between predicted and ground-truth unit motion vectors:
$$
\mathcal{L}_{\mathrm{MVP}} = \frac{1}{T-1} \sum_{t=1}^{T-1} \|\hat{\mathbf{m}}_t - \mathbf{m}_t\|_2^2
$$
The auxiliary loss updates only the projector parameters and the linear prediction head, while the LLM is trained exclusively by $\mathcal{L}_{\mathrm{LM}}$ via LoRA, keeping the vision encoder frozen. The auxiliary weight is set to $\lambda = 1.0$. During inference, the auxiliary linear head is removed, leaving input formats, sequence lengths, and decoding routines completely unmodified.

## Key Experimental Results

### Main Results
Evaluation is performed on the controlled synthetic benchmark MoDirect-SynBench (spanning Primitive-on-Syn [P-Syn], Cutout-on-Syn [C-Syn], Primitive-on-Real [P-Real], and Cutout-on-Real [C-Real] with a 25.0% chance level) and the real-world benchmark MoDirect-RealBench (combining SSv2, KTH, and TOMATO). Main results are shown below:

| Method | Model Scale | P-Syn (%) | C-Real (%) | SynBench Avg. (%) | RealBench Avg. (%) | Overall Avg. (%) |
|---|---|---|---|---|---|---|
| Random Chance | - | 25.0 | 25.0 | 25.0 | 39.7 | 31.3 |
| GPT-4o | Closed-source | 46.6 | 40.7 | 43.3 | 45.9 | 44.4 |
| Gemini 2.5 Flash | Closed-source | 58.1 | 50.6 | 53.5 | 53.6 | 53.5 |
| Video-LLaVA-7B | 7B | 28.1 | 27.2 | 27.2 | 37.8 | 31.7 |
| LLaVA-Video-7B | 7B | 27.6 | 25.8 | 25.9 | 43.1 | 33.3 |
| Qwen2.5-VL-7B | 7B | 45.1 | 30.2 | 34.7 | 40.7 | 37.2 |
| Qwen2.5-VL-72B | 72B | 69.5 | 51.1 | 57.3 | 54.3 | 56.0 |
| LLaVA-Video-7B w/ MoDirect-Inst | 7B | **99.7** | 61.0 | 79.3 | 58.6 | 70.4 |
| **LLaVA-Video-7B w/ DeltaDirect (Ours)** | 7B | 99.6 | **72.5** | **85.9** | **64.5** | **76.7** |
| Qwen2-0.5B Full-FT w/ MoDirect-Inst | 0.5B | 99.5 | 51.5 | 77.7 | 44.9 | 63.7 |
| **Qwen2-0.5B Full-FT w/ DeltaDirect (Ours)** | 0.5B | **99.7** | **80.1** | **92.4** | **56.3** | **76.9** |

### Ablation Study
Systematic ablations on supervision stage (Table 2 / Table 13) and motion supervision signal target (Table 3 / Table 15) using LLaVA-Video-7B demonstrate the importance of the design choices:

| Config / Stage | Supervision Target & Mechanism | SynBench Avg. (%) | RealBench Avg. (%) | MVBench General (%) |
|---|---|---|---|---|
| MoDirect-Inst tuning only | Baseline without auxiliary loss | 79.3 | 58.6 | 60.8 |
| Vision encoder intermediate | SigLIP intermediate blocks | 80.4 | 59.3 | 60.9 |
| Pre-projector | Encoder final layer $\mathbf{V}^{L_v}$ | 86.1 | 62.2 | 60.2 |
| **Post-projector (Ours default)** | Projector output $\mathbf{F}$ deltas | **85.9** | **64.5** | **60.8** |
| LLM visual tokens | Intermediate LLM layer $\mathbf{z}^{\ell=14}$ | 70.0 | 58.3 | 57.4 |
| Final readout token | Output readout token $\mathbf{h}^L$ | 27.7 | 42.5 | 59.9 |
| Replaced with frame order target | Temporal index classification | 24.7 | 40.3 | 54.5 |
| Replaced with concatenated deltas | Concat $\Delta_t$ tokens (no aux loss) | 80.1 | 58.0 | 60.7 |
| Replaced with delta equivariance | Cosine similarity alignment | 78.4 | 58.0 | 60.6 |

### Key Findings
- **Post-projector is the optimal supervision locus**: Directing auxiliary supervision to the projector output achieves the strongest real-world transfer (64.5% on RealBench). Conversely, applying regression supervision to the LLM final readout token disrupts autoregressive text generation, causing SynBench accuracy to collapse to 27.7%.
- **Subtraction prior outperforms learned concatenation**: Using explicit feature subtraction outperforms learned linear concatenation of adjacent frames by 5.9 points (76.7% vs 70.8%), demonstrating that explicit frame differencing acts as an effective background-canceling inductive bias.
- **General video capabilities are preserved**: Across general benchmarks like MVBench (60.8% vs 60.8%), Perception Test (65.8% vs 64.6%), and TempCompass (73.4% vs 70.5%), DeltaDirect maintains or improves performance without degrading broad video reasoning.

## Highlights & Insights
- **In-depth mechanistic diagnosis**: The paper goes beyond empirical benchmarking to localize the exact bottleneck using linear probing, Logit Lens, and difference-in-means concept vector analysis. It identifies the "direction binding gap" and explains OOD degradation as a signal magnitude deficit despite aligned representation orientations.
- **Minimal training footprint and zero inference overhead**: DeltaDirect introduces only $2D + 2$ auxiliary parameters during training, completely discarding the auxiliary branch at inference time to avoid adding extra tokens, latency, or complex tracking modules.

## Limitations & Future Work
- **Constrained to 2-D image-plane rigid translation**: MoDirect and DeltaDirect focus on observer-perspective 2-D translation, leaving complex ego-motion, camera zooming, and 3-D depth parallax unmodeled.
- **Potential ambiguity in multi-object scenarios**: Global spatial pooling over feature differences could cancel opposing vectors when multiple objects move in opposite directions; incorporating spatial attention or bounding-box grounding presents a promising next step.

## Related Work & Insights
- **vs Video-LaVIT / MotionLLM**: Prior motion-centric Video-LLMs rely on discrete motion tokenizers, optical flow pipelines, or human skeleton trackers at test time. DeltaDirect uses continuous vector supervision strictly during training, preserving standard vision-language inference architectures.
- **vs Prompt Engineering & Chain-of-Thought**: Visual border markers and spatial CoT prompting often produce compounding hallucination errors; DeltaDirect demonstrates that embedding motion-aware representations at the vision-language interface is far more reliable.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Formulates directional motion blindness and the direction binding gap, proposing a clean training-only delta objective.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive layer-wise probing, Logit Lens, concept vector geometry, synthetic 4-domain and real-world 3-domain benchmarks, and extensive ablations.
- Writing Quality: ⭐⭐⭐⭐⭐ Cohesive narrative progression from empirical puzzle to representation analysis and targeted architectural remedy.
- Value: ⭐⭐⭐⭐⭐ Offers crucial insights into spatial-temporal grounding in Video-LLMs with direct practical utility.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ACL 2025\] Which Demographics Do LLMs Default to During Annotation?](../../ACL2025/llm_nlp/which_demographics_do_llms_default_to_during_annotation.md)
- [\[ACL 2025\] Which of These Best Describes Multiple Choice Evaluation with LLMs?](../../ACL2025/llm_nlp/multiple_choice_eval.md)
- [\[ECCV 2026\] SAM2Matting: Generalized Image and Video Matting](https://en.papernotes.org/ECCV2026/llm_nlp/sam2matting_generalized_image_and_video_matting/)
- [\[AAAI 2026\] TEMPLE: Incentivizing Temporal Understanding of Video LLMs via Progressive Pre-SFT Alignment](../../AAAI2026/llm_nlp/temple_incentivizing_temporal_understanding_of_video_large_language_models_via_p.md)
- [\[ACL 2025\] Is It JUST Semantics? A Case Study of Discourse Particle Understanding in LLMs](../../ACL2025/llm_nlp/is_it_just_semantics_a_case_study_of_discourse_particle_understanding_in_llms.md)

</div>

<!-- RELATED:END -->
