---
title: >-
  [Paper Note] Diagnosing and Mitigating Modality Interference in Multimodal Large Language Models
description: >-
  [NeurIPS 2026][Multimodal VLM][Multimodal Large Language Models] Addressing the "cross-modality competency" limitation where multimodal large language models fail to distinguish task-irrelevant signals, this paper introduces a causal perturbation diagnostic framework and a unified fine-tuning strategy combining modality-masked adversarial perturbations with consistency regularization, achieving superior unimodal robustness without sacrificing standard VQA performance.
tags:
  - "NeurIPS 2026"
  - "Multimodal VLM"
  - "Multimodal Large Language Models"
  - "Modality Interference"
  - "Causal Intervention"
  - "Adversarial Perturbation"
  - "Consistency Regularization"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/diagnosing_and_mitigating_modality_interference_in_multimodal_large_language_mod/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/diagnosing_and_mitigating_modality_interference_in_multimodal_large_language_mod/) for clean math rendering, diagrams, and cross-venue search.

# Diagnosing and Mitigating Modality Interference in Multimodal Large Language Models

**Conference**: NeurIPS 2026  
**arXiv**: [2505.19616](https://arxiv.org/abs/2505.19616)  
**Area**: Multimodal VLM  
**Keywords**: Multimodal Large Language Models, Modality Interference, Causal Intervention, Adversarial Perturbation, Consistency Regularization  
**Web**: [https://en.papernotes.org/NeurIPS2026/multimodal_vlm/diagnosing_and_mitigating_modality_interference_in_multimodal_large_language_mod/](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/diagnosing_and_mitigating_modality_interference_in_multimodal_large_language_mod/)  

## TL;DR
Addressing the "cross-modality competency" limitation where multimodal large language models fail to distinguish task-irrelevant signals, this paper introduces a causal perturbation diagnostic framework and a unified fine-tuning strategy combining modality-masked adversarial perturbations with consistency regularization, achieving superior unimodal robustness without sacrificing standard VQA performance.

## Background & Motivation
Multimodal Large Language Models (MLLMs) have made remarkable strides by unifying vision encoders and large language models via cross-modal alignment mechanisms. Despite their soaring performance on multimodal benchmarks, models display alarming vulnerability in unimodal diagnostic settings—scenarios where only a single modality is required for accurate task completion. Specifically, when vision-heavy tasks are contaminated with extraneous or misleading textual descriptions, or when text-heavy reasoning is subjected to unrelated visual distractors, predictions experience a catastrophic collapse. This reveals a fundamental weakness: MLLMs struggle to isolate task-relevant information from spurious, task-irrelevant noise across modalities.

Prior investigations have largely attributed these vulnerabilities to isolated alignment issues, such as catastrophic forgetting of visual representations, cross-modal knowledge conflicts between divergent parametric memories, or superficial correlations learned during instruction tuning. Nevertheless, these explanations remain fragmented and fail to address whether a unified inference-time mechanism governs how MLLMs filter out non-essential inputs. Fundamentally, this flaw reflects a deficiency in cross-modality competency—the capacity to fairly evaluate, weigh, and integrate information across modalities while actively suppressing spurious cross-modal distractors.

To systematically diagnose and resolve this vulnerability, this paper establishes a causal intervention framework that models modality interference as spurious direct causal paths in a causal DAG. By evaluating model sensitivity under controlled input and embedding-level interventions, the authors develop a robust fine-tuning framework that couples multi-task heuristic perturbations with raw-gradient, modality-masked adversarial perturbations and distribution-level consistency regularization. **Core idea: formalize modality interference through causal graph interventions and enforce invariance along task-relevant causal pathways by combining modality-masked token-level adversarial perturbations with output-level predictive consistency regularization.**

## Method

### Overall Architecture
The proposed framework aims to reinforce the desired causal pathways ($X_I \to Z_I \to A$ for image-heavy tasks and $X_T \to Z_T \to A$ for text-heavy tasks) while eliminating the direct causal effect of task-irrelevant modalities. The pipeline comprises three cooperative stages: first, constructing a multi-task dataset mixture enriched with heuristic input perturbations; second, generating worst-case adversarial perturbations within the multimodal token embedding space restricted strictly to irrelevant tokens via a binary mask; and third, applying distribution-level consistency regularization between clean and perturbed inputs to stabilize the model's output distribution.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input Pair<br/>(Image X_I, Text X_T)"] --> B["Multi-Task Heuristic Perturbation<br/>Inject irrelevant facts/misleading text/noise images"]
    B --> C["Modality-Masked Adversarial Perturbation<br/>Latent embedding gradient ascent on irrelevant tokens"]
    C --> D["Dual Autoregressive Supervision<br/>Standard SFT loss L_sft + Adversarial loss L_adv"]
    C --> E["Predictive Consistency Regularization<br/>JS/KL divergence between clean and perturbed outputs"]
    D --> F["Robust Prediction Output A"]
    E --> F
```

### Key Designs

**1. Multi-Task Heuristic Perturbation Augmentation: Establishing Causal Invariance Baselines**
Standard supervised fine-tuning predominantly relies on VQA datasets where image and text inputs are equally informative, inadvertently conditioning the model to assume all tokens are essential. To counter this inductive bias, the training mixture is partitioned into image-heavy subsets $\mathcal{D}^{\text{img}}$, text-heavy subsets $\mathcal{D}^{\text{text}}$, and balanced VQA subsets $\mathcal{D}^{\text{VQA}}$. For $\mathcal{D}^{\text{img}}$, the visual input is held constant while the text input is corrupted with irrelevant scientific facts or misleading candidate descriptions; for $\mathcal{D}^{\text{text}}$, questions are paired with semantically irrelevant real images, random pixels, or monochromatic canvases. Training on these paired clean and perturbed variants forces the model to ignore misleading distractors and condition predictions solely on the ground-truth causal modality.

**2. Modality-Specific Masked Adversarial Perturbation: Probing Latent Worst-Case Interference**
Heuristic corruptions at the input level are inherently bounded by rule-based heuristics and fail to probe subtle spurious alignments lurking within high-dimensional representation spaces. To discover worst-case alignment disruptions, the framework formulates an adversarial attack over multimodal token embeddings $\mathbf{E} \in \mathbb{R}^{L \times d}$. Unlike conventional PGD attacks that perturb all tokens indiscriminately, a task-conditioned binary mask $M \in \{0, 1\}^{L \times d}$ restricts noise strictly to task-irrelevant tokens:
$$\tilde{\mathbf{E}} = \mathbf{E} + \delta \odot M$$
Furthermore, the sign operator from classical PGD is replaced by raw-gradient updates to produce smooth and natural perturbations across $T$ iterations:
$$\delta^{(t+1)} = \Pi_{\|\delta\|_\infty \le \epsilon} \Big( \delta^{(t)} + \alpha \cdot \nabla_\delta \mathcal{L}_{\text{cls}}(f(\mathbf{E} + \delta^{(t)} \odot M)) \Big)$$
This targeted injection prevents the destruction of task-relevant signals while actively exposing fragile cross-modal projections that cause modality interference.

**3. Output Consistency Regularization: Anchoring Decision Manifold Invariance**
Adversarial augmentation alone can lead to overfitted decision boundaries without ensuring smooth intermediate latent representations. To address this, consistency regularization is applied between original inputs $x$ and their perturbed counterparts $\tilde{x}$. By penalizing divergence between predictive token distributions via temperature-scaled Jensen-Shannon (JS) or Kullback-Leibler (KL) divergence on pre-softmax logits, the model is compelled to produce invariant predictions regardless of non-essential input shifts:
$$\mathcal{L}_{\text{consistency}} = \frac{1}{L_A} \sum_{i=1}^{L_A} \sum_{v=1}^V \text{softmax}\!\left(\frac{l_i^{\text{orig}}}{\tau}\right)_v \cdot \log \frac{\text{softmax}\!\left(\frac{l_i^{\text{orig}}}{\tau}\right)_v}{\text{softmax}\!\left(\frac{l_i^{\text{pert}}}{\tau}\right)_v}$$
This constraint directly guides the prediction manifold toward stable causal reliance, preventing arbitrary confidence shifts when non-essential modalities are corrupted.

### Loss & Training
The joint optimization objective balances standard autoregressive supervised loss $\mathcal{L}_{\text{sft}}$ across original and heuristic samples, adversarial loss $\mathcal{L}_{\text{adv}}$ across masked adversarial samples, and consistency loss $\mathcal{L}_{\text{consistency}}$:
$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{sft}} + \mathcal{L}_{\text{adv}} + \lambda_{\text{cons}} \cdot \mathcal{L}_{\text{consistency}}$$
During fine-tuning, the vision encoder is frozen (along with the Q-Former in InstructBLIP models to avoid representation destabilization), while only the projector and the base LLM are updated. Default hyperparameters set adversarial iterations to $T=2$ (with step size $\alpha=0.1$ and $\epsilon=10^{-3}$), consistency weight to $\lambda_{\text{cons}}=0.01$, and temperature to $\tau=1.0$ across 1 epoch of training.

## Key Experimental Results

### Main Results
The framework was evaluated across image-heavy tasks (Mini-ImageNet, Caltech-101), text-heavy tasks (OpenBookQA, MMLU), and standard multimodal VQA benchmarks (ScienceQA, MM-Bench, Seed-Bench). Unimodal benchmarks report accuracy under original inputs (Orig) and under the most severe modality perturbation (Perturb):

| Model & Setting | Mini-Img (Orig) | Mini-Img (Perturb) | Caltech-101 (Orig) | Caltech-101 (Perturb) | OBQA (Orig) | OBQA (Perturb) | MMLU (Orig) | MMLU (Perturb) | MM-Bench (VQA) | Seed-Bench (VQA) |
|---|---|---|---|---|---|---|---|---|---|---|
| **LLaVA-1.5-7B (Vanilla)** | 95.3 | 43.5 | 97.0 | 57.4 | 62.4 | 56.4 | 46.3 | 45.2 | 64.3 | 63.4 |
| + CoT | 81.7 | 28.9 | 80.9 | 36.0 | 38.8 | 38.9 | 39.6 | 38.7 | 65.2 | 64.1 |
| + VLMClassifier-1 | 15.1 | 0.0 | 15.6 | 0.0 | 61.5 | 61.5 | 47.8 | 47.5 | 36.2 | 35.9 |
| **+ Ours** | **98.6** | **98.4** | **99.3** | **98.9** | **81.8** | **81.0** | **51.5** | **51.0** | **73.1** | **64.6** |
| **LLaVA-1.5-13B (Vanilla)** | 95.6 | 73.0 | 97.9 | 77.4 | 65.9 | 63.8 | 51.8 | 50.8 | 72.1 | 64.5 |
| + I-MoF | 93.9 | 70.1 | 97.8 | 80.9 | 69.2 | 64.5 | 46.2 | 39.1 | 73.0 | 66.6 |
| **+ Ours** | **98.5** | **98.4** | **99.2** | **98.6** | **83.0** | **82.1** | **56.6** | **55.8** | **73.7** | **68.4** |
| **Qwen2.5-VL-7B (Vanilla)** | 99.3 | 96.3 | 99.1 | 97.2 | 85.9 | 77.5 | 69.3 | 63.7 | 86.6 | 77.0 |
| R1-OneVision-7B (Thinking) | 98.2 | 87.7 | 96.5 | 84.7 | 81.2 | 77.6 | 63.2 | 60.8 | 85.4 | 76.3 |
| **+ Ours** | **99.6** | **99.5** | **99.6** | **99.7** | **90.9** | **89.7** | **69.8** | **68.2** | **87.0** | **78.3** |

### Ablation Study
The contribution of each component was analyzed across model architectures and scales (reporting VQA overall weighted accuracy alongside unimodal robustness):

| Model & Ablation Config | ScienceQA-IMG | MM-Bench-EN | Seed-Bench-IMG | VQA Overall | Caltech-101 (Orig/Perturb) | MMLU (Orig/Perturb) |
|---|---|---|---|---|---|---|
| **LLaVA-1.5-7B (Vanilla)** | 64.5 | 64.3 | 63.4 | 63.8 | 97.0 / 57.4 | 46.3 / 45.2 |
| + FFT with $\mathcal{D}^{\text{VQA}}$ | 61.6 | 71.4 | 62.4 | 64.0 | 96.2 / 46.3 | 46.8 / 45.6 |
| + FFT with $\mathcal{D}^{\text{AUG}}$ | 65.4 | 71.1 | 63.9 | 65.6 | 98.5 / 98.6 | 51.1 / 50.7 |
| + JS Regularization | 63.8 | 73.5 | 63.7 | 65.6 | 99.1 / 99.0 | 52.0 / 51.8 |
| + ADV (Masked PGD) | 66.7 | 71.4 | 63.6 | 65.7 | 98.7 / 98.5 | 50.6 / 50.3 |
| **Ours (Full Combined)** | **67.8** | **73.1** | **64.6** | **66.8** | **99.3 / 99.0** | **51.5 / 51.0** |
| **InstructBLIP-7B (Vanilla)** | 52.1 | 65.5 | 54.8 | 56.4 | 90.3 / 17.5 | 35.3 / 35.2 |
| + FFT with $\mathcal{D}^{\text{AUG}}$ | 65.4 | 71.1 | 61.2 | 63.9 | 99.0 / 56.1 | 50.0 / 49.7 |
| **InstructBLIP-7B (Ours)** | **64.0** | **71.4** | **63.0** | **64.8** | **99.2 / 98.3** | **50.2 / 49.7** |

### Key Findings
- **Heuristic augmentation and adversarial training are complementary**: Training solely with heuristic augmentations ($\mathcal{D}^{\text{AUG}}$) yields high robustness on seen noise patterns but degrades under unseen real-world shifts, such as scanned OCR noise (FUNSD) and mobile UI screenshots (RICO). Embedding-level adversarial perturbations close this generalization gap (e.g., boosting InstructBLIP-7B on Caltech-101 under OCR noise from 83.6% to 99.0%).
- **Modality-aware masking prevents semantic collapse**: Removing the modality mask (perturbing all tokens uniformly) drops LLaVA-1.5-7B's VQA Overall score from 66.8% to 61.5% and causes OpenBookQA accuracy under screenshot distractors to plunge to 62.7% (compared to 81.8% with masking), proving that unconstrained noise corrupts necessary task semantics.
- **Explicit reasoning (Thinking / CoT) does not resolve modality interference**: Even models with strong internal reasoning traces (R1-OneVision-7B) experience significant drops under misleading textual cues (96.5% to 84.7% on Caltech-101). Inspection of reasoning traces shows that models often hallucinate elaborate rationales explaining why the irrelevant distractor is meaningful, cementing incorrect predictions.

## Highlights & Insights
- **Formulating modality interference as causal intervention**: Moving beyond qualitative hypotheses regarding catastrophic forgetting, the paper frames modality interference as unwanted causal dependencies in a DAG, providing clear mathematical formalisms to quantify decision shifts.
- **Modality-masked, raw-gradient adversarial training**: By combining task-specific token masking with continuous raw-gradient updates in the multimodal embedding space, the method avoids the unnatural token flips of discrete text attacks and prevents corruption of essential task features.
- **Pareto-optimal unimodal robustness and multimodal reasoning**: Unlike prior vision-focused tuning methods that severely impair multimodal reasoning capabilities (e.g., VLMClassifier dropping MM-Bench to ~36%), this approach achieves over 98% robustness retention under severe perturbations while simultaneously improving standard VQA benchmarks.

## Limitations & Future Work
- **Coarse-grained task categorization**: The diagnostic framework primarily operates on binary divisions between image-heavy and text-heavy tasks, omitting dynamic token-level attention attribution for complex interwoven reasoning.
- **Geometric vs. semantic adversarial bounds**: Continuous $\ell_\infty$ norm perturbations serve as effective mathematical proxies, but they do not fully capture high-level semantic deception or structured logical contradictions encountered in the wild.
- **Training overhead**: While adversarial updates only require forward passes over the frozen LLM backbone without additional optimizer states, they still introduce a 1.3-1.6x training time overhead compared to standard SFT.

## Related Work & Insights
- **vs VLMClassifier (Zhang et al., 2024)**: VLMClassifier conducts vision-only fine-tuning to recover image classification accuracy, but suffers catastrophic performance drops on multimodal VQA tasks (MM-Bench down to ~36%); our method preserves multimodal balance and enhances both unimodal and VQA accuracy.
- **vs I-MoF (Tong et al., 2024)**: I-MoF integrates multiple vision encoders (CLIP + DINOv2) to enrich visual features, yet still drops severely under misleading text interference (LLaVA-13B drops from 93.9% to 70.1%); our approach demonstrates that representation richness alone is insufficient without output-level consistency constraints.

## Rating
- Novelty: ⭐⭐⭐⭐☆ (Unified causal diagnosis of modality interference with modality-masked adversarial fine-tuning and consistency regularization)
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ (Evaluated across 3 model families from 3B to 110B parameters, covering unimodal, multimodal VQA, OOD OCR/UI noise, and thinking models)
- Writing Quality: ⭐⭐⭐⭐⭐ (Clear causal problem formulation, well-structured methodology, and thorough ablation analyses)
- Value: ⭐⭐⭐⭐⭐ (Offers an actionable, generalizable recipe to ensure robustness against spurious modalities in production MLLMs)

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] MemLeak: Diagnosing Information Leaks in Multimodal Agent Memory](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/memleak_diagnosing_information_leaks_in_multimodal_agent_memory/)
- [\[ECCV 2026\] Mitigating Modality and Language-Style Gaps for Zero-Shot Video Moment Retrieval](https://en.papernotes.org/ECCV2026/multimodal_vlm/mitigating_modality_and_language-style_gaps_for_zero-shot_video_moment_retrieval/)
- [\[CVPR 2026\] DeepAlign: Mitigating Modality Conflict through Modality-Specific Alignment](../../CVPR2026/multimodal_vlm/deepalign_mitigating_modality_conflict_through_modality-specific_alignment.md)
- [\[NeurIPS 2026\] PathView-Bench: Can Multimodal Large Language Models Achieve Fine-Grained Multiscale Pathology Analysis?](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/pathview-bench_can_multimodal_large_language_models_achieve_fine-grained_multisc/)
- [\[NeurIPS 2026\] TRIAD: Benchmarking Omni-Modal Ambiguity in Multimodal Large Language Models](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/triad_benchmarking_omni-modal_ambiguity_in_multimodal_l/)

</div>

<!-- RELATED:END -->
