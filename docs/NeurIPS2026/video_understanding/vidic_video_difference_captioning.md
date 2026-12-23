---
title: >-
  [Paper Note] ViDiC: Video Difference Captioning
description: >-
  [NeurIPS 2026][Video Understanding][Video Difference Captioning] Introduces the ViDiC task, a 1K dual-checklist benchmark across seven spatio-temporal dimensions, and an LLM-as-a-judge factual evaluation protocol to expose and improve MLLMs' temporal and editing difference reasoning.
tags:
  - NeurIPS 2026
  - "Video Understanding"
  - Video Difference Captioning
  - MLLM Benchmarking
  - Video Editing Evaluation
date: 2026-10-26
content_hash: 35b9a5be54308822
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/video_understanding/vidic_video_difference_captioning/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/video_understanding/vidic_video_difference_captioning/) for clean math rendering, diagrams, and cross-venue search.

# ViDiC: Video Difference Captioning

**Conference**: NeurIPS 2026  
**arXiv**: [2512.03405](https://arxiv.org/abs/2512.03405)  
**Area**: Video Understanding  
**Keywords**: Video Difference Captioning, Fine-grained Multi-video Reasoning, Dual-checklist Benchmark, Multimodal Large Language Models, Video Editing Evaluation  
**Web**: [https://en.papernotes.org/NeurIPS2026/video_understanding/vidic_video_difference_captioning/](https://en.papernotes.org/NeurIPS2026/video_understanding/vidic_video_difference_captioning/)  

## TL;DR
ViDiC formalizes the task of describing semantic and temporal changes between video pairs, introducing the 1,000-pair ViDiC-1K benchmark with 3,720 checklist items across seven dimensions and an LLM-as-a-judge factual verification protocol, while providing a 60k training set that boosts 7B MLLM accuracy by 11.75%.

## Background & Motivation
Understanding and describing differences between visual inputs constitutes a cornerstone of human visual perception and complex multi-modal reasoning. While recent advances in Image Difference Captioning (IDC) have enabled Multimodal Large Language Models (MLLMs) to articulate semantic modifications across static image pairs, these frameworks remain fundamentally bounded to instantaneous snapshots. Real-world visual dynamics inherently unfold across time, where critical discrepancies emerge through subject motion, evolving physical interactions, cinematographic camera movements, and temporal style transitions that cannot be captured in isolated frames.

Despite the rapid scaling of MLLMs, models typically process single visual streams and exhibit severe deficits in comparative understanding across multiple video inputs. In practical applications such as video editing verification, copyright infringement detection, and forensic surveillance, existing benchmarks fall short: they either reduce comparison to coarse similarity scores or focus narrowly on edit-fidelity execution metrics rather than descriptive explanation. Moreover, benchmarking video differences is plagued by high annotation ambiguity and cost, while traditional reference-based metrics (e.g., BLEU, CIDEr) measure superficial lexical overlap rather than factual groundedness.

To overcome these foundational roadblocks, this work extends difference captioning into the continuous spatio-temporal domain by categorizing comparison criteria into seven distinct visual and temporal super-categories. **Core idea: formalize the Video Difference Captioning (ViDiC) task, establish the dual-checklist ViDiC-1K benchmark evaluated via an LLM-as-a-judge factual accuracy protocol, and provide a 60k-pair instruction dataset that significantly improves fine-grained temporal and cinematographic difference reasoning.**

## Method

### Overall Architecture
The ViDiC framework takes a pair of related or edited video clips (Reference Video $V_A$ and Comparison Video $V_B$) and instructs an MLLM to generate natural language captions detailing both shared characteristics and fine-grained discrepancies. To enable unbiased, reproducible, and fine-grained evaluation, the authors construct the ViDiC-1K dataset with a 35-subcategory taxonomy spanning seven high-level dimensions, verified through a rigorous two-stage human filtering protocol and evaluated using a visual-blind LLM judge.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input Video Pair (Video A, Video B)"] --> B["Multi-Source Video Curation & Synthesis<br/>Public Benchmarks / Frame Splicing / CV & Rendering Edits"]
    B --> C["Dual-Checklist Formulation & Expert Validation<br/>Diverse MLLM Drafts + Double-blind Review of 3,720 Items"]
    C --> D["Open-Ended MLLM Caption Generation<br/>Target Models Generate Descriptive Comparisons"]
    D --> E["Visual-Blind LLM Judge Fact Verification<br/>GPT-5-Mini Answers Binary Checklist from Captions Alone"]
    E --> F["Fine-Grained Category Metric Output & Error Attribution"]
```

### Key Designs

**1. Seven-dimensional spatio-temporal taxonomy and multi-source video collection**
To systematically mirror real-world video editing and comparative perception workflows, the benchmark organizes comparative criteria into seven core dimensions: Subject (type, count, appearance, clothing, pose, state, material, color, OCR), Style (constrained to standardized art/graphic/thematic descriptors), Background (location, atmosphere, lighting, weather, objects), Camera Work (scale, movement, orientation, angle, composition, depth of field, perspective, shot count), Subject Motion (type, interaction, direction, speed, amplitude, trajectory), Position (subject-object and subject-subject spatial relationships, spatial flipping), and Playback Technique (slow motion, fast motion, reverse). Data collection combines real continuous clips from YouTube/academic sources, controlled synthetic generation via vertical frame splicing with Veo3 diffusion (enforcing identical motion dynamics across altered visual semantics), and precise CV/rendering editing tools including ReCamMaster for camera shifts, SAM-2 inpainting, and Unreal Engine character re-animation, compiling 1,000 diverse pairs spanning 2–12 seconds.

**2. Dual-checklist evaluation framework with two-stage expert validation**
To eliminate the subjectivity and lexical bias of single-score metrics or standard reference text matching, the authors construct a structured checklist $\mathcal{Q}$ consisting of 3,720 binary yes/no questions (982 similarity items and 2,738 difference items). Draft questions are generated by pooling diverse cutting-edge MLLMs (GPT-5, Gemini-2.5-Pro, Qwen3-VL-plus, InternVL-3.5-241B, and Doubao-Seed-1.8) and consolidated with Gemini-2.5-Pro, GPT-5-mini, and DeepSeek-V3. Subsequently, six professional annotators perform independent double-blind verification, filtering out ambiguous, subjective, or imperceptible artifacts. Only 16.32% of automated draft items were retained verbatim, ensuring an exceptionally high human-aligned verification standard.

**3. Visual-blind LLM-as-a-judge fact-checking protocol**
To evaluate model $\mathcal{M}$ without exposing the ground-truth checklist questions (preventing data contamination), $\mathcal{M}$ is prompted open-endedly to articulate similarities and differences, producing descriptive text $D$. An independent, powerful judge model $\mathcal{J}$ (GPT-5-Mini) is then tasked with answering all binary questions in $\mathcal{Q}$ strictly based on $D$, without visual access to the original videos, producing answer set $\mathcal{A}_{\mathcal{J}}$. The final factual accuracy is defined as:

$$\text{Accuracy}=\frac{1}{|\mathcal{Q}|}\sum_{i=1}^{|\mathcal{Q}|}\mathbb{I}\big(\mathcal{A}_{\mathcal{J},i}=\mathcal{A}_{GT,i}\big)$$

Crucially, the scoring treats similarity and difference questions asymmetrically: similarity questions are evaluated inversely to penalize only hallucinated differences (tolerating omitted commonalities), whereas difference questions penalize both omissions and false descriptions. This design achieves a 95.22% concordance rate with human ground-truth evaluations.

**4. 60k-pair supervision dataset and fine-tuned ViDiC-Qwen**
To resolve the scarcity of comparative video data, the authors curate over 60,000 video pairs from Ditto-1M, LMArena, Miradata, Ego-Exo4D, MultiCamVideo, and Vript. After heuristic filtering for blurriness (Laplacian variance) and motion dynamics (optical flow magnitude), high-quality paired difference annotations are produced using Qwen3-VL-32B. Fine-tuning Qwen2.5-VL-7B-Instruct with DeepSpeed ZeRO-3 on full parameters (10,240 max tokens, learning rate 1e-5) yields ViDiC-Qwen, specialized in structured comparative video analysis across all seven dimensions.

### Loss & Training
The training optimizes standard autoregressive language modeling cross-entropy over structured JSON comparative responses:

$$\mathcal{L}_{\text{SFT}} = - \sum_{t=1}^{T} \log P_\theta(y_t \mid y_{<t}, V_A, V_B, \mathcal{I})$$

where $\mathcal{I}$ denotes the comparative analysis instruction prompt and $V_A, V_B$ are dual video token inputs. The model is trained on NVIDIA GPU clusters in BFloat16 precision for 3 epochs with a cosine decay schedule, 3% warmup, and global batch size of 64.

## Key Experimental Results

### Main Results
The benchmark evaluates 17 open-source and proprietary models alongside an independent human evaluation baseline.

| Model | Params | Avg. (%) | Diff. (%) | Sim. (%) | Subject (%) | Motion (%) | Cam. (%) | Style (%) | Tech. (%) |
|-------|--------|----------|-----------|----------|-------------|------------|----------|-----------|-----------|
| Human Baseline | - | 94.46 | 92.99 | 98.57 | 96.36 | 94.36 | 92.90 | 82.31 | 97.18 |
| Gemini-2.5-Pro | - | 69.33 | 66.84 | 76.27 | 71.95 | 61.71 | 60.41 | 79.27 | 66.20 |
| Gemini-3.0-Flash | - | 65.81 | 60.04 | 81.87 | 66.17 | 57.78 | 63.88 | 77.44 | 61.97 |
| GPT-5 | - | 62.26 | 62.03 | 62.90 | 62.63 | 56.79 | 49.75 | 61.18 | 40.62 |
| Qwen3-VL | 32B | 63.90 | 62.75 | 67.11 | 66.64 | 55.38 | 58.20 | 62.20 | 45.07 |
| InternVL-3.5 (Thinking) | 38B | 53.62 | 47.64 | 70.26 | 54.48 | 43.42 | 49.21 | 54.27 | 26.76 |
| Qwen2.5-VL-Instruct | 72B | 46.22 | 38.04 | 69.01 | 45.00 | 35.10 | 45.34 | 62.80 | 23.94 |
| Qwen2.5-VL-Instruct (Baseline) | 7B | 38.68 | 25.90 | 74.31 | 35.95 | 32.53 | 43.44 | 57.32 | 22.54 |
| ViDiC-Qwen (Ours) | 7B | **50.43** | **41.72** | **74.69** | **50.37** | **38.70** | **48.73** | **68.10** | **26.76** |
| LLaVA-v1.6-Vicuna | 7B | 25.19 | 0.58 | 93.79 | 17.89 | 25.98 | 43.69 | 49.39 | 22.54 |

### Ablation Study & Further Analysis
Judge consistency agreement with human evaluators on 750 video pairs (Table 3), and external long-video generalization on LVBench (Table 4):

| LLM Judge Model | Average Agreement (%) | Similarity Agreement (%) | Difference Agreement (%) | Status |
|-----------------|-----------------------|--------------------------|--------------------------|--------|
| GPT-5-mini | 95.22 | 95.90 | 94.97 | Selected benchmark judge |
| DeepSeek-V3 | 89.37 | 90.84 | 88.84 | Strong open alternative |
| Qwen3-32B | 87.23 | 88.98 | 86.60 | Competitive open judge |

| Model Configuration (LVBench) | Entity Recognition | Temporal Grounding | Summarization | Key Info Retrieval |
|-------------------------------|--------------------|--------------------|---------------|---------------------|
| Qwen2.5-VL-7B (Baseline) | 32.35 | 31.36 | 31.03 | 36.77 |
| ViDiC-Qwen-7B (Ours) | 37.96 (+5.61) | 36.82 (+5.46) | 34.48 (+3.45) | 39.18 (+2.41) |

### Key Findings
- **Severe temporal and cinematographic blind spots**: While models achieve 70–80% on static style and subject attributes, performance plunges on Camera Work (40–60%) and Playback Technique (often below 25% for open-source models), highlighting profound deficiencies in temporal causality and 3D camera geometry perception.
- **The similarity-difference trade-off**: Models like LLaVA-v1.6 achieve 93.79% on similarity but merely 0.58% on difference, revealing a conservative tendency to output generic descriptions that avoid hallucination but fail completely at fine-grained visual comparison.
- **Substantial fine-tuning dividends**: ViDiC-Qwen-7B boosts average accuracy by 11.75 points (from 38.68% to 50.43%) and difference accuracy by 15.82 points, while providing zero-shot transfer gains across all fine-grained subtasks in the external LVBench.
- **Temporal sampling dominates resolution**: Sensitivity experiments reveal that increasing FPS yields significantly steeper performance gains than increasing spatial resolution, confirming that motion continuity is the primary bottleneck distinguishing video difference understanding from image difference captioning.
- **Input sequence order bias**: Models such as InternVL3.5 and Keye-VL suffer a 3–4% drop when video input order is swapped (Forward vs. Reverse), exposing an asymmetric visual attention bias between the primary and secondary video inputs.

## Highlights & Insights
- **Asymmetric dual-checklist design**: Resolves the enumeration paradox of video comparison by penalizing omissions on true differences while penalizing only false claims on background similarities.
- **Visual-blind LLM judge prevents cheating**: Isolates the judge from the visual modality, ensuring that models must articulate nuanced facts explicitly in language rather than relying on multimodal shortcut heuristics.
- **Flywheel for generative video editing**: Trained ViDiC models serve as automated verification engines and instruction reverse-engineers, enabling scalable synthetic dataset cleaning for video generation models.

## Limitations & Future Work
- **Admitted limitations**: The benchmark test set contains 1,000 curated pairs; scaling to multi-minute long takes with dense multi-agent interactions remains bounded by human checklist annotation costs.
- **Observed limitations**: Evaluation remains reliant on proprietary judge models (GPT-5-Mini) for optimal human agreement, and most evaluated models still struggle with subtle camera operations (e.g., zoom-in vs. static crop).
- **Future directions**: Integrating temporal difference metrics directly as reward models in reinforcement learning (RLHF/DPO) to guide controllable video editing models.

## Related Work & Insights
- **vs Spot-the-Diff / CLEVR-Change / OmniDiff**: Static image difference captioning cannot reason over speed, motion trajectories, continuous camera movements, or temporal playback effects.
- **vs VidDiffBench**: VidDiffBench focuses narrowly on 5 human action skill domains (fitness, surgery) across 549 clips and 5 models; ViDiC-1K spans 35 general subcategories across 1,000 diverse pairs with 17 evaluated MLLMs.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ First systematic benchmark formalizing multi-dimensional video difference captioning.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across 17 frontier models with extensive perturbation, FPS/resolution sensitivity, and error mode analyses.
- Writing Quality: ⭐⭐⭐⭐⭐ Well-structured, clear taxonomy, thorough motivation and error categorization.
- Value: ⭐⭐⭐⭐⭐ Provides an indispensable evaluation framework and training resource for video understanding and editing ecosystems.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[CVPR 2026\] A Difference-in-Difference Approach to Detecting AI-Generated Images](../../CVPR2026/others/a_difference-in-difference_approach_to_detecting_ai-generated_images.md)
- [\[NeurIPS 2026\] Principia: Relational Physics Tests for Video Models](principia_relational_physics_tests_for_video_models.md)
- [\[NeurIPS 2026\] SIGMA: Semantic-Difference Instruction-Grounding Mask Annotator for Text-Driven Image Manipulation Localization](https://en.papernotes.org/NeurIPS2026/aigc_detection/sigma_semantic-difference_instruction-grounding_mask_annotator_for_text-driven_i/)
- [\[NeurIPS 2026\] WorldReasonBench: Human-Aligned Stress Testing of Video Generators as Future World-State Predictors](../video_generation/worldreasonbench_human-aligned_stress_testing_of_video_generators_as_future_worl.md)
- [\[CVPR 2026\] SceneScribe-1M: A Large-Scale Video Dataset with Comprehensive Geometric and Semantic Annotations](https://en.papernotes.org/CVPR2026/others/scenescribe-1m_a_large-scale_video_dataset_with_comprehensive_geometric_and_sema/)

</div>

<!-- RELATED:END -->
