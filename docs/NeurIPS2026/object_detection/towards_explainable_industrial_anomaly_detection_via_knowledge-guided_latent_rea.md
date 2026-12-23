---
title: >-
  [Paper Note] Towards Explainable Industrial Anomaly Detection via Knowledge-Guided Latent Reasoning
description: >-
  [NeurIPS 2026][Object Detection][Industrial Anomaly Detection] Introduces Reason-IAD, a training-free framework that incorporates retrieval-augmented domain knowledge and optimizes latent think tokens with dynamic visual injection via entropy-guided policy gradients.
tags:
  - NeurIPS 2026
  - Object Detection
  - Industrial Anomaly Detection
  - Latent Reasoning
  - Multimodal Large Language Model
date: 2026-10-30
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/object_detection/towards_explainable_industrial_anomaly_detection_via_knowledge-guided_latent_rea/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/object_detection/towards_explainable_industrial_anomaly_detection_via_knowledge-guided_latent_rea/) for clean math rendering, diagrams, and cross-venue search.

# Towards Explainable Industrial Anomaly Detection via Knowledge-Guided Latent Reasoning

**Conference**: NeurIPS 2026  
**arXiv**: [2602.09850](https://arxiv.org/abs/2602.09850)  
**OpenReview**: [https://openreview.net/forum?id=aMYVuzvH3g](https://openreview.net/forum?id=aMYVuzvH3g)  
**Code**: [https://github.com/chenpeng052/Reason-IAD](https://github.com/chenpeng052/Reason-IAD)  
**Area**: Object Detection  
**Keywords**: industrial anomaly detection, latent reasoning, knowledge retrieval, entropy-guided reward, multimodal large language models  
**Web**: [https://en.papernotes.org/NeurIPS2026/object_detection/towards_explainable_industrial_anomaly_detection_via_knowledge-guided_latent_rea/](https://en.papernotes.org/NeurIPS2026/object_detection/towards_explainable_industrial_anomaly_detection_via_knowledge-guided_latent_rea/)  

## TL;DR
To address the lack of domain-specific defect knowledge and the inefficiency of explicit reasoning chains in general-domain MLLMs, this paper proposes Reason-IAD—the first training-free test-time latent reasoning framework that incorporates retrieval-augmented priors and iteratively optimizes latent think tokens and dynamic visual evidence injection via entropy-based policy gradients.

## Background & Motivation
Industrial anomaly detection serves as a cornerstone for quality assurance and reliability in precision manufacturing, demanding accurate identification, localization, and causal attribution of subtle surface anomalies, structural fractures, and component assembly flaws. Traditional unsupervised approaches heavily rely on handcrafted, category-specific priors, rendering them vulnerable to environmental illumination shifts, component distribution drift, and novel product variations. While recent vision-language foundation models like CLIP enable zero-shot and few-shot anomaly detection by aligning visual and textual representations, their reliance on static similarity matching and constrained representational capacity hampers evidence-based deep reasoning, falling short of the rigorous standards required in high-reliability industrial inspection.

Multimodal large language models (MLLMs) have recently surfaced as a promising avenue toward building general-purpose inspection systems, yet directly deploying general-domain MLLMs to industrial quality inspection encounters two core bottlenecks. First, pretrained primarily on web-scale general visual data, standard MLLMs lack domain-specific defect taxonomy and manufacturing specifications, frequently yielding visual hallucinations and superficial attributions. Second, emerging visual reasoning paradigms typically depend on generating lengthy explicit chains of thought (CoT) via post-training methods like GRPO. This auto-regressive decoding incurs prohibitive computational latency on high-throughput factory lines, while error propagation across extensive textual chains often destabilizes decision boundaries and inflates epistemic uncertainty.

To break this impasse without incurring high fine-tuning costs, this paper investigates a training-free test-time exploration scheme within continuous latent space. **Core Idea: Formulate Reason-IAD, a knowledge-guided dynamic latent reasoning framework that first enriches prompts with category-specific defect priors via cross-modal retrieval, and subsequently performs test-time policy gradient optimization over continuous latent think tokens driven by an intrinsic entropy-reduction reward, coupled with dynamic visual patch injection to establish explainable, confident, and training-free industrial anomaly detection.**

## Method

### Overall Architecture
Under the multimodal anomaly detection question-answering (QA) formulation, the model receives a query inspection image $I$ and an inspection question $Q$ (along with a normal reference image $I_r$ from the same domain in the one-shot setting; solely $I$ and $Q$ in the zero-shot setting). The objective is to accurately predict the answer $A$ accompanied by a grounded diagnostic explanation. Reason-IAD keeps all weights of the underlying base MLLM completely frozen during test time. The end-to-end execution pipeline operates in three coherent stages: first, the Retrieval-Augmented Knowledge Integration (RAKI) module computes cross-modal semantic similarity against an external defect knowledge base, retrieving top-$k$ category-specific descriptions of normal and defective attributes to construct a structured expert prompt; second, continuous optimizable latent think tokens are inserted into the multimodal sequence, guided by an entropy-based reward reflecting prediction confidence and updated iteratively via REINFORCE policy gradients; third, a dynamic visual injection mechanism monitors cross-attention responses to selectively extract the most discriminative image patches and inject them into the latent sequence whenever the reward improves. Finally, the calibrated latent state is decoded into a confident decision and diagnostic explanation.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Query Image I + Inspection Question Q"] --> B["Retrieval-Augmented Knowledge Integration<br/>Cross-modal retrieval of category & defect priors"]
    B --> C["Construct Structured Expert Prompt"]
    C --> D["Entropy-Driven Latent Reasoning<br/>Continuous latent think tokens Z & Gaussian exploration"]
    D --> E["Dynamic Visual Evidence Injection<br/>Attention-guided patch sampling & reward-driven update"]
    E -->|REINFORCE policy gradient for N iterations| D
    E --> F["High-Confidence Decision & Explainable Diagnosis"]
```

### Key Designs

**1. Retrieval-Augmented Knowledge Integration (RAKI): Cross-Modal Alignment and Domain Prior Injection**
Because standard MLLMs lack specialized knowledge regarding industrial workpiece specifications and rare defect appearances, zero-shot prompting often overlooks subtle anomalies. RAKI resolves this domain gap by establishing an external category-oriented knowledge repository $\mathcal{K} = \{(c_i, \text{desc}_i)\}_{i=1}^N$, where $c_i$ denotes the industrial category name (e.g., cable, pill, capsule) and $\text{desc}_i$ provides detailed textual descriptions of normal patterns and typical defect variations.

Given a query image $I$, RAKI employs a frozen CLIP ViT-L/14-336 visual encoder $f_v$ and text encoder $f_t$ to project visual features and category texts into a shared semantic embedding space:
$$s_i = \frac{\mathbf{v}^\top \mathbf{k}_i}{\|\mathbf{v}\| \|\mathbf{k}_i\|}, \quad i=1,\dots,N$$
where $\mathbf{v} = f_v(I)$ and $\mathbf{k}_i = f_t(c_i)$. The top-$k$ categories ($k=2$ by default) displaying the highest cosine similarity are retrieved. Their corresponding textual descriptions are injected into a structured system prompt that frames the model as an expert industrial inspector instructed to reason internally before outputting decisions, directly overcoming the knowledge deficit without parameter tuning.

**2. Entropy-Driven Latent Reasoning (EDLR): Test-Time Training-Free Exploration and Uncertainty Calibration**
Explicit chain-of-thought generation imposes severe inference latency and easily accumulates hallucinations across auto-regressive tokens. EDLR circumvents textual generation during reasoning by embedding a set of optimizable continuous vectors, termed latent think tokens $\mathcal{Z} = \{z_1, z_2, \dots, z_m\}$ ($m=4$ by default), into the multimodal input sequence.

At reasoning iteration $n$, local exploration is fostered via controlled Gaussian noise perturbations: $\mathcal{Z}^{\prime(n)} = \mathcal{Z}^{(n)} + \xi^{(n)}$, where $\xi^{(n)} \sim \mathcal{N}(0, \sigma^2 I)$ with perturbation magnitude $\sigma = 10\%$. To steer latent states toward decisive and robust answers, EDLR quantifies internal epistemic uncertainty via the Shannon entropy of the predictive probability distribution $P_i^{(n)}$ generated by the $i$-th latent token:
$$\mathcal{H}(P_i^{(n)}) = -\sum_{j=1}^{C} P_i^{(n)}(j) \log P_i^{(n)}(j)$$
The global reward is formulated as the complement of the average entropy across all latent think tokens: $\mathcal{R}(\mathcal{Z}^{(n)}) = 1 - \frac{1}{m}\sum_{i=1}^m \mathcal{H}(P_i^{(n)})$. Minimizing entropy equates to maximizing predictive confidence. Latent think tokens are then iteratively updated via the REINFORCE policy gradient:
$$\mathcal{Z}^{\prime(n)} \leftarrow \mathcal{Z}^{(n)} + \eta \nabla_{\mathcal{Z}^{(n)}} \mathcal{J}(\mathcal{Z}^{(n)}), \quad \nabla_{\mathcal{Z}} \mathcal{J}(\mathcal{Z}) = \mathbb{E}_{\mathcal{Z}' \sim \pi(\cdot|\mathcal{Z})}\left[\mathcal{R}(\mathcal{Z}') \nabla_{\mathcal{Z}} \log \pi(\mathcal{Z}'|\mathcal{Z})\right] = \mathbb{E}\left[\mathcal{R}(\mathcal{Z}') \frac{\xi}{\sigma^2}\right]$$
Executing this continuous optimization across 10 iterations systematically dissipates prediction ambiguity and settles the internal state on high-confidence reasoning trajectories.

**3. Dynamic Visual Evidence Injection: Attention-Guided Iterative Patch Refinement**
Fine-grained surface anomalies occupy very small image regions, and their high-frequency signatures are prone to attenuation through global patchification and downsampling. Inspired by human inspectors revisiting suspicious regions when uncertain, this mechanism dynamically extracts informative visual details.

Using the cross-attention weights between latent think tokens and input image tokens, the model samples $t$ candidate patches $V_{cand} = \{v_1, \dots, v_t\}$ displaying the strongest attention responses. These candidate patches are injected into the latent sequence to evaluate their contribution against the running best reward $\mathcal{R}_{best}$:
$$V_{best} = \begin{cases} V_{cand}, & \text{if } \mathcal{R} > \mathcal{R}_{best} \\ V_{best}, & \text{otherwise} \end{cases}$$
If the current reward exceeds $\mathcal{R}_{best}$, the candidate patches genuinely supply critical visual evidence (e.g., localized scratch contours or contamination spots) and replace the active patch set. This closed-loop interaction ensures that latent reasoning remains grounded in authentic visual evidence.

### Loss & Training
Reason-IAD operates purely at test time. The underlying base multimodal large language model remains completely frozen throughout all evaluations, requiring zero supervised fine-tuning (SFT) or reinforcement learning from human feedback (RLHF/GRPO).
Core test-time hyperparameters are summarized as follows:
- Optimization learning rate: $\eta = 1 \times 10^{-3}$
- Perturbation scale: $\sigma = 10\%$
- Latent think tokens: $m = 4$
- Latent iterations: $N_{\text{iter}} = 10$
- Retrieval configuration: top-$k = 2$ using CLIP ViT-L/14-336
- Hardware execution: 4 $\times$ NVIDIA A100 (80GB) GPUs

## Key Experimental Results

### Main Results
Performance comparison across seven subtasks on the MMAD benchmark (spanning MVTec-AD, VisA, MVTec-LOCO, GoodsAD, covering 38 object categories, 244 defect types, and 39,672 question-answer pairs) under the standard one-shot setting:

| Category | Model | Scale | Anomaly Discrim. | Defect Classif. | Defect Localiz. | Defect Descript. | Defect Analysis | Object Classif. | Object Analysis | Average (%) |
|---|---|---|---|---|---|---|---|---|---|---|
| Baseline | Random Chance | - | 50.00 | 25.00 | 25.00 | 25.00 | 25.00 | 25.00 | 25.00 | 28.57 |
| Human | Human (ordinary) | - | 86.90 | 66.25 | 85.58 | 71.25 | 81.52 | 89.58 | 69.72 | 78.69 |
| Human | Human (expert) | - | 95.24 | 75.00 | 92.31 | 83.33 | 94.20 | 86.11 | 80.37 | 86.65 |
| Commercial | Claude-3.5-sonnet | - | 60.14 | 60.14 | 48.81 | 67.13 | 79.11 | 85.19 | 79.83 | 68.36 |
| Commercial | GPT-4o | - | 68.63 | 65.80 | 55.62 | 73.21 | 83.41 | 94.98 | 82.80 | 74.92 |
| Commercial | GPT-5-mini | - | 64.10 | 67.35 | 69.07 | 79.02 | 86.72 | 93.96 | 83.37 | 77.65 |
| Commercial | Gemini-2.5-pro | - | 83.07 | 73.86 | 67.20 | 79.97 | 86.27 | 94.88 | 83.08 | 81.19 |
| Domain-Specific | AnomalyGPT | 7B | 65.57 | 27.49 | 27.97 | 36.86 | 32.11 | 29.84 | 35.82 | 36.52 |
| Domain-Specific | AnomalyR1 | 3B | 60.62 | 63.56 | 70.14 | 80.47 | 85.28 | 92.48 | 86.15 | 76.96 |
| Open Source | Qwen3-VL (Base) | 8B | 73.08 | 62.33 | 60.34 | 69.15 | 80.09 | 92.53 | 84.01 | 74.51 |
| Explicit CoT | Qwen3-VL-thinking | 8B | 52.31 | 41.50 | 40.37 | 45.67 | 36.02 | 64.34 | 53.30 | 47.64 |
| **Ours** | **Reason-IAD (Qwen3-VL)** | **2B** | 61.90 | 70.20 | 54.63 | 71.51 | 79.92 | 94.59 | 81.61 | 73.48 |
| **Ours** | **Reason-IAD (Qwen3-VL)** | **4B** | 75.05 | 73.72 | 66.48 | 76.83 | 82.33 | 94.90 | 84.41 | 79.10 |
| **Ours** | **Reason-IAD (Qwen2.5-VL)** | **7B** | 70.74 | 67.97 | 60.82 | 72.78 | 82.62 | 97.17 | 84.99 | 76.73 |
| **Ours** | **Reason-IAD (Qwen3-VL)** | **8B** | **75.24** | **75.07** | **62.78** | **76.38** | **85.58** | **96.31** | **84.62** | **79.43** |

### Ablation Study
Component ablation study with Qwen3-VL-8B under the one-shot setting across four public industrial datasets:

| Config | RAKI (Retrieval) | EDLR (Latent Reasoning) | $V_{patch}$ (Visual Injection) | MVTec-AD (%) | VisA (%) | MVTec-LOCO (%) | GoodsAD (%) | Average (%) |
|---|---|---|---|---|---|---|---|---|
| Baseline | - | - | - | 85.75 | 75.44 | 67.45 | 69.38 | 74.50 |
| + RAKI | ✓ | - | - | 88.49 | 77.83 | 70.76 | 73.83 | 77.73 (+3.22) |
| + EDLR | ✓ | ✓ | - | 89.52 | 78.58 | 71.33 | 74.69 | 78.53 (+0.80) |
| **Full Model** | ✓ | ✓ | ✓ | **89.84** | **78.93** | **71.65** | **75.00** | **78.86** (+0.33) |

Ablation on the number of latent think tokens $m$:

| Latent Tokens $m$ | Anomaly Discrimination (%) | Defect Localization (%) | Object Classification (%) |
|---|---|---|---|
| 2 | 73.91 | 61.12 | 95.64 |
| 3 | 74.68 | 62.01 | 96.02 |
| **4 (Default)** | **75.24** | **62.78** | **96.31** |
| 5 | 74.97 | 62.43 | 96.18 |
| 6 | 74.63 | 62.05 | 95.91 |

### Key Findings
- Knowledge retrieval yields the largest performance jump: Incorporating category-specific defect priors via RAKI provides an immediate +3.22% average boost across the four benchmarks. On defect classification, RAKI alone improves Qwen2.5-VL-7B from 55.23% to 67.97% (+12.74%), verifying that domain context injection is the most vital catalyst for general-domain MLLMs.
- Latent reasoning decisively outperforms explicit chains of thought: Qwen3-VL-thinking, which relies on generating lengthy explicit text tokens, suffers catastrophic degradation (47.64% average accuracy, lagging behind even ordinary non-thinking base models). Conversely, Reason-IAD's implicit latent reasoning reaches 79.43% (+31.79% higher), proving that continuous entropy-guided latent vectors avoid the hallucination cascades common in long textual CoT on visual inspection.
- Optimal capacity balance in visual injection and token counts: Evaluating patch quantities and latent token numbers reveals an inverted U-shape trajectory. Injected visual patches improve accuracy up to a moderate threshold before introducing contextual clutter. Similarly, $m=4$ latent tokens strike the sweet spot between representational flexibility and policy gradient stability.
- Robust zero-shot generalization: Without any normal reference templates in the zero-shot setting, Reason-IAD (Qwen3-VL 8B) maintains a 76.71% average accuracy, surpassing the 76B-parameter InternVL2-76B (69.41%) by 7.30%, demonstrating solid generalizability across reference-free scenarios.

## Highlights & Insights
- Training-free test-time compute paradigm: Proves that general multimodal models can be transformed into specialized visual inspection experts purely at test time via policy gradients in continuous latent space, sidestepping expensive fine-tuning.
- Intrinsic uncertainty minimization: Formulating the optimization target as the negative entropy of output distributions elegantly aligns model confidence with task certainty without requiring ground-truth reward annotations.
- Visual attention closed-loop: Dynamically injecting image patches back into the reasoning trajectory whenever the entropy reward improves mimics human cognitive behavior, mitigating the information loss inherent in standard patchification.

## Limitations & Future Work
- Test-time iterative latency: Performing 10 gradient exploration steps incurs higher inference latency than single-pass forward models, which may necessitate further acceleration or distillation for millisecond-scale industrial sorting lines.
- Dense small-defect and cluttered layout challenges: Failure case analysis shows that when defects span wide global regions or when tiny items (e.g., misaligned pushpins in MVTec-LOCO) are embedded in heavy visual clutter, localization can drift.
- Static retrieval granularity: Exploring adaptive multi-hop retrieval or hierarchical defect taxonomies could further enhance fine-grained discrimination in multi-product mixed production lines.

## Related Work & Insights
- **vs AnomalyGPT**: AnomalyGPT relies on supervised fine-tuning on synthetic defects, which impairs the foundational linguistic and visual reasoning capabilities of the base model (collapsing classification/localization accuracy to <30%). Reason-IAD freezes model weights entirely, outperforming AnomalyGPT by 42.91% on average.
- **vs Anomaly-R1**: Anomaly-R1 relies on large-scale domain QA data and GRPO post-training to generate explicit reasoning tokens. Reason-IAD operates in a more compact latent space without any post-training, outperforming Anomaly-R1 by 2.47% in one-shot accuracy.
- **vs WinCLIP / AdaCLIP**: Prior vision-language methods rely on static similarity thresholding and cannot generate natural language explanations or answer open-ended questions. Reason-IAD bridges structured cognitive reasoning with explainable dialogic QA.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ First framework to achieve training-free test-time latent reasoning for industrial anomaly detection with entropy rewards.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across 4 standard benchmarks, 38 categories, 7 distinct subtasks, and extensive ablations.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous methodology formulation, precise mathematical definitions, and lucid empirical analyses.
- Value: ⭐⭐⭐⭐⭐ Demonstrates a practical, plug-and-play solution that elevates open-source MLLMs beyond proprietary models like GPT-4o in specialized industrial vision tasks.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ECCV 2026\] HLRAD: High-dimensional Latent Representation for Unified Anomaly Detection](https://en.papernotes.org/ECCV2026/object_detection/hlrad_high-dimensional_latent_representation_for_unified_anomaly_detection/)
- [\[ECCV 2026\] Denoising-Enhanced Coarse-to-Fine Infrared Small Target Detection with Attention Prior-Guided Knowledge Distillation](https://en.papernotes.org/ECCV2026/object_detection/denoising-enhanced_coarse-to-fine_infrared_small_target_detection_with_attention/)
- [\[CVPR 2026\] Omni-AD: A Large-scale and Versatile Benchmark for Industrial Anomaly Detection](../../CVPR2026/object_detection/omni-ad_a_large-scale_and_versatile_benchmark_for_industrial_anomaly_detection.md)
- [\[CVPR 2026\] FastRef: Fast Prototype Refinement for Few-shot Industrial Anomaly Detection](../../CVPR2026/object_detection/fastref_fast_prototype_refinement_for_few-shot_industrial_anomaly_detection.md)
- [\[NeurIPS 2025\] ADPretrain: Advancing Industrial Anomaly Detection via Anomaly Representation Pretraining](../../NeurIPS2025/object_detection/adpretrain_advancing_industrial_anomaly_detection_via_anomaly_representation_pre.md)

</div>

<!-- RELATED:END -->
