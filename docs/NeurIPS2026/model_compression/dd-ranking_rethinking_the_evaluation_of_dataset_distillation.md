---
title: >-
  [Paper Note] DD-Ranking: Rethinking the Evaluation of Dataset Distillation
distinctions: [Oral]
description: >-
  [NeurIPS 2026][Model Compression][Dataset Distillation] Uncovering how soft labels and aggressive data augmentations inflate test accuracy in dataset distillation (DD), DD-Ranking establishes a unified evaluation benchmark with Label-Robust Score (LRS) and Augmentation-Robust Score (ARS) to reveal that synthetic images often underperform naive random sampling.
tags:
  - "NeurIPS 2026"
  - "Model Compression"
  - "Dataset Distillation"
  - "Evaluation Benchmark"
  - "Soft Labels"
  - "Data Augmentation"
  - "Intrinsic Informativeness"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/model_compression/dd-ranking_rethinking_the_evaluation_of_dataset_distillation/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/model_compression/dd-ranking_rethinking_the_evaluation_of_dataset_distillation/) for clean math rendering, diagrams, and cross-venue search.

# DD-Ranking: Rethinking the Evaluation of Dataset Distillation

**Conference**: NeurIPS 2026  
**arXiv**: [2505.13300](https://arxiv.org/abs/2505.13300)  
**Code**: [https://github.com/NUS-HPC-AI-Lab/DD-Ranking.git](https://github.com/NUS-HPC-AI-Lab/DD-Ranking.git)  
**Area**: Model Compression  
**Keywords**: Dataset Distillation, Evaluation Benchmark, Soft Labels, Data Augmentation, Intrinsic Informativeness  
**Web**: [https://en.papernotes.org/NeurIPS2026/model_compression/dd-ranking_rethinking_the_evaluation_of_dataset_distillation/](https://en.papernotes.org/NeurIPS2026/model_compression/dd-ranking_rethinking_the_evaluation_of_dataset_distillation/)  

## TL;DR
Uncovering how soft labels and aggressive data augmentations inflate test accuracy in dataset distillation (DD), DD-Ranking establishes a unified evaluation benchmark with Label-Robust Score (LRS) and Augmentation-Robust Score (ARS) to reveal that synthetic images often underperform naive random sampling.

## Background & Motivation
Dataset distillation (DD) aims to synthesize a compact set of informative synthetic samples from a large-scale training set such that a neural network trained solely on this compact subset approaches the performance of one trained on the full dataset. As recent decoupled dataset distillation approaches (such as SRe2L, EDC, and CDA) scaled distillation up to high-resolution datasets like ImageNet-1K, researchers increasingly introduced external post-evaluation enhancements. These include epoch-wise soft labels provided by heavy pretrained teacher ensembles, intense data augmentations (such as CutMix, PatchShuffle, and random resized crops), modern AdamW optimizers, and cosine learning rate schedules. Together, these post-evaluation training strategies have produced dramatic surges in downstream test accuracy, creating an impression of rapid methodological breakthroughs.

However, this apparent progress masks a fundamental evaluation failure: relying on raw test accuracy conflates intrinsic data informativeness with post-evaluation knowledge distillation and regularization tricks. Distillation methods adopt drastically disparate evaluation protocols—varying from standard hard-label cross-entropy training to complex multi-teacher soft-label distillation. Alarmingly, empirical probes demonstrate that when trained under identical soft-label and heavy-augmentation pipelines, a randomly sampled raw subset (or even pure Gaussian noise) can match or substantially outperform carefully distilled synthetic datasets. This counterintuitive finding reveals that the celebrated accuracy gains predominantly stem from knowledge distillation delivered by teacher logits and regularizations, rather than from high-quality informative synthetic imagery.

Because existing evaluation benchmarks fail to isolate genuine data synthesis improvements from evaluation-time engineering tricks, raw test accuracy no longer serves as an equitable metric. **Core idea: construct DD-Ranking, a standardized and decoupled benchmark introducing the Label-Robust Score (LRS) and Augmentation-Robust Score (ARS), anchoring evaluation on improvement over random selection and hard-label recovery to eliminate the distorting influence of external training techniques.**

## Method

### Overall Architecture
DD-Ranking establishes a fair and unified evaluation benchmark for dataset distillation by disentangling performance gains into genuine data informativeness versus external training artifacts. The governing principle is straightforward: an effective distilled dataset must demonstrate superior representational efficiency over simple random real samples under matched training conditions, while also retaining competitive recovery of full-dataset accuracy under standard hard-label classification.

The evaluation pipeline comprises three systematic stages. First, agent model training hyperparameters, optimizers, and evaluation recipes are standardized across baselines. Next, both the synthetic dataset and an equal-capacity random real subset are evaluated under hard-label supervision (computing Hard Label Recovery, HLR) and paired soft/hard label environments (computing Improvement Over Random, IOR). Finally, an Augmentation-Robust evaluation ablates data augmentation components, and a non-linear exponential normalization projects raw composite margins onto standardized percentage scores for cross-method ranking.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input: Distilled dataset D_syn and real dataset D_real"] --> B["Stage 1: Random Baseline Calibration<br/>Equal-capacity random real subset in identical setup"]
    B --> C["Stage 2: Label-Robust Evaluation<br/>Compute HLR and IOR metrics"]
    B --> D["Stage 3: Augmentation-Robust Evaluation<br/>Evaluate with and without data augmentation"]
    C --> E["Stage 4: Metric Fusion & Exponential Normalization<br/>Generate final LRS and ARS benchmark scores"]
    D --> E
```

### Key Designs

**1. Hard Label Recovery: Anchoring task fundamentals and full-dataset capacity**
Modern decoupled distillation algorithms frequently depend on teacher soft labels during downstream evaluation, causing synthetic datasets to drift away from standard categorical classification tasks. Hard Label Recovery (HLR) directly re-evaluates distilled datasets under the classical supervised objective without external teacher models. Specifically, it computes the absolute performance gap between the agent model trained on the full original dataset $\text{acc}_{\text{real-hard}}$ and that trained on the distilled dataset $\text{acc}_{\text{syn-hard}}$:

$$
\text{HLR} = \text{acc}_{\text{real-hard}} - \text{acc}_{\text{syn-hard}}
$$

A lower HLR value indicates that the synthetic samples retain higher foundational task information when stripped of auxiliary teacher distillation, penalizing methods whose apparent accuracy collapses once teacher logits are removed.

**2. Improvement Over Random: Disentangling external training bonuses**
To counteract the performance inflation induced by advanced optimizers, soft label distillation, and hyperparameter tuning, Improvement Over Random (IOR) sets a strict baseline criterion: any legitimate dataset distillation method must surpass simple random selection under identical validation conditions. For any label representation and training setup, IOR measures the relative accuracy difference between synthetic data $\text{acc}_{\text{syn-any}}$ and an equal-capacity random real subset $\text{acc}_{\text{rdm-any}}$:

$$
\text{IOR} = \text{acc}_{\text{syn-any}} - \text{acc}_{\text{rdm-any}}
$$

A negative IOR immediately signals that the synthetic dataset fails to provide even the information density of naive random sampling, exposing pseudo-improvements that rely entirely on post-evaluation engineering.

**3. Label-Robust Score: Dual-anchor weighting and non-linear scale normalization**
To harmonize absolute capacity recovery with relative improvement over random sampling, the Label-Robust Score (LRS) combines IOR and negated HLR via a weighting parameter $\lambda \in [0, 1]$ (defaulting to 0.5), defining $\alpha = \lambda \cdot \text{IOR} - (1 - \lambda) \cdot \text{HLR}$. Because $\alpha$ falls within $[-1, 1]$, DD-Ranking applies an exponential normalization to project the score into an intuitive $[0, 100\%]$ benchmark scale:

$$
\text{LRS} = 100\% \times \frac{e^{\alpha} - e^{-1}}{e - e^{-1}}
$$

This unified scale provides a consistent basis for comparing hard-label matching methods and soft-label decoupled methods, ensuring that higher scores reliably indicate richer intrinsic information content.

**4. Augmentation-Robust Score: Stripping test-time augmentation inflation**
Heavy data augmentations (such as CutMix, PatchShuffle, and random cropping) can mask degraded visual features by forcing the agent model to learn invariant representations. The Augmentation-Robust Score (ARS) evaluates distilled datasets both with and without their prescribed augmentations against matched random baselines. It computes a weighted balance $\beta$ using parameter $\gamma$ (default 0.5):

$$
\beta = \gamma (\text{acc}_{\text{syn-aug}} - \text{acc}_{\text{rdm-aug}}) + (1 - \gamma) (\text{acc}_{\text{syn-naug}} - \text{acc}_{\text{rdm-naug}})
$$

Applying the same exponential mapping yields ARS. If removing data augmentation causes a method's advantage over random sampling to evaporate or turn steeply negative, ARS penalizes the method accordingly.

### Loss & Training
DD-Ranking enforces rigorous evaluation protocol controls across all experiments:
- All agent model evaluations are executed across 5 independent random seeds, with reported scores reflecting the mean.
- Under hard-label settings, hyperparameter grid search over learning rates is performed to identify the optimal configuration for each distilled dataset.
- Under soft-label settings, each method utilizes its published optimal learning rate, while an exhaustive learning rate search is conducted for the corresponding random selection baseline to ensure a stringent and fair lower bound.

## Key Experimental Results

### Main Results
The authors benchmarked representative DD methods across CIFAR-10, CIFAR-100, TinyImageNet, and ImageNet-1K. The table below presents LRS, HLR, and IOR metrics across varying images-per-class (IPC) settings ($\lambda=0.5$).

| Dataset | Paradigm | Method | IPC=1 (LRS / IOR) | IPC=10 (LRS / IOR) | IPC=50 (LRS / IOR) |
|---|---|---|---|---|---|
| CIFAR-10 | Gradient Matching | DC | 19.1% / +12.4 | 23.2% / +18.5 | 24.0% / +12.3 |
| CIFAR-10 | Gradient Matching | DSA | 18.2% / +13.2 | 23.7% / +19.6 | 23.5% / +11.0 |
| CIFAR-10 | Trajectory Matching | MTT | 23.9% / +27.6 | 28.4% / +30.9 | 27.8% / +20.5 |
| CIFAR-10 | Distribution Matching | DM | 17.0% / +8.7 | 22.2% / +16.1 | 24.3% / +12.7 |
| CIFAR-10 | Joint Soft Labeling | DATM | 24.6% / +30.8 | 28.7% / +35.1 | 28.0% / +23.9 |
| CIFAR-10 | Decoupled Distillation | SRe2L | 14.3% / -0.3 | 13.8% / -5.7 | 14.4% / -6.5 |
| CIFAR-10 | Decoupled Distillation | RDED | 16.2% / +2.4 | 17.6% / +1.1 | 19.6% / -1.6 |
| CIFAR-10 | Diffusion Generation | D4M | 18.4% / +6.7 | 20.8% / +9.1 | 22.8% / +6.6 |
| CIFAR-100 | Trajectory Matching | MTT | 23.1% / +16.7 | 27.5% / +20.7 | 26.8% / +11.6 |
| CIFAR-100 | Joint Soft Labeling | DATM | 25.7% / +18.5 | 26.8% / +18.4 | 30.4% / +26.1 |
| CIFAR-100 | Decoupled Distillation | SRe2L | 16.7% / -1.9 | 15.0% / -14.8 | 16.2% / -11.5 |
| CIFAR-100 | Decoupled Distillation | RDED | 18.1% / -0.5 | 19.4% / -1.2 | 21.2% / -1.5 |

On ImageNet-1K, decoupled distillation methods exhibit severe deficits in genuine informativeness, with IOR scores dropping heavily into negative values:

| Method | Approach | IPC=1 (HLR / IOR / LRS) | IPC=10 (HLR / IOR / LRS) | IPC=50 (HLR / IOR / LRS) |
|---|---|---|---|---|
| SRe2L | Decoupled distillation | 56.3 / -1.5 / 16.2% | 55.0 / -15.6 / 14.2% | 53.4 / -13.2 / 14.8% |
| RDED | Real patch concatenation | 55.7 / +1.6 / 16.8% | 50.2 / -0.6 / 17.4% | 39.8 / -3.6 / 22.9% |
| D4M | Diffusion synthesis | 55.9 / -0.6 / 15.6% | 53.0 / -7.7 / 15.8% | 43.7 / -5.8 / 17.6% |
| DWA | Directed weight adjustment | 56.1 / -1.2 / 16.3% | 54.4 / -4.1 / 16.1% | 49.7 / -7.8 / 16.3% |
| CDA | Curriculum data synthesis | 56.2 / -2.5 / 16.1% | 54.9 / -8.6 / 15.3% | 52.0 / -6.7 / 16.1% |
| EDC | Design space exploration | 55.7 / -0.8 / 16.4% | 52.0 / -0.4 / 17.1% | 41.3 / -0.1 / 18.9% |
| G-VBSM | Backbone & statistical match | 56.3 / -1.2 / 16.3% | 55.0 / -7.3 / 15.5% | 44.9 / -5.9 / 17.4% |

### Ablation Study
The impact of data augmentation on ImageNet-1K performance reveals that raw accuracy collapses when augmentations are removed:

| Method & Metric | IPC=10 (w/ aug) | IPC=10 (w/o aug) | IPC=50 (w/ aug) | IPC=50 (w/o aug) | Core Observation |
|---|---|---|---|---|---|
| EDC (Test Accuracy) | 48.6% | 12.5% | 58.0% | 39.7% | Accuracy drops by >36% without data augmentations |
| RDED (Test Accuracy) | 42.0% | 15.3% | 56.5% | 27.9% | Strong dependency on heavy augmentations |
| SRe2L (IOR Score) | -15.6 (w/ aug) | -4.4 (w/o aug) | -13.2 (w/ aug) | -21.0 (w/o aug) | Consistently trails random selection under both regimes |
| G-VBSM (IOR Score) | -7.3 (w/ aug) | -7.9 (w/o aug) | -5.9 (w/ aug) | -18.0 (w/o aug) | IOR severely deteriorates to -18.0% at IPC=50 w/o aug |

### Key Findings
- **Raw test accuracy is uninformative under soft labels**: Random real images annotated with teacher soft labels outperform synthetic datasets across TinyImageNet and ImageNet-1K. Even pure Gaussian noise with soft labels yields substantial accuracy, proving that downstream gains stem from knowledge distillation rather than data synthesis.
- **Matching-based methods remain the true informativeness leaders**: On small-scale datasets, trajectory matching (MTT) and joint soft-label optimization (DATM) demonstrate superior LRS scores, achieving IOR exceeding +30% on CIFAR-10 IPC=10.
- **Large-scale decoupled distillation exhibits deceptive gains**: On ImageNet-1K, decoupled approaches consistently trail random selection in IOR (up to -15.6%), and their accuracy sharply collapses when returned to hard labels, exposing severe feature degeneration in the synthetic images.

## Highlights & Insights
- **Exposing the evaluation blind spot**: By showing that soft-labeled random samples and noise outshine sophisticated distillation pipelines, the paper directly challenges prevailing assumptions in the dataset distillation literature.
- **Decoupled dual-anchor metric design**: Balancing hard label recovery (task fidelity) with improvement over random (trick isolation) provides an actionable, principled blueprint for data-centric AI benchmarking.
- **Cross-architecture and cross-teacher robustness**: LRS rankings remain highly stable across various agent architectures (ConvNets, ResNets, VGG, Vision Transformers) and teacher models, establishing reliable evaluation fidelity.

## Limitations & Future Work
- **Scope restricted to image classification**: DD-Ranking currently focuses on standard 2D image classification datasets, leaving dense prediction tasks (detection, segmentation) and multimodal distillation for future extensions.
- **High IPC regime dynamics**: At large IPC values, random sampling naturally captures comprehensive distributional diversity, making positive IOR margins increasingly challenging to attain.
- **Guiding future distillation paradigms**: The benchmark aims to steer future research toward genuine structural image synthesis and generative diversity rather than post-evaluation distillation engineering.

## Related Work & Insights
- **vs DC-Bench**: While DC-Bench pioneered standardized benchmarking for earlier dataset condensation methods, it predated the soft-label and decoupled distillation paradigm, leaving modern evaluation vulnerabilities unaddressed.
- **vs SRe2L / EDC**: SRe2L and EDC scaled distillation to ImageNet-1K via multi-stage pipelines; DD-Ranking reveals that their impressive downstream performance is largely an artifact of the relabeling and augmentation stages rather than synthesized data quality.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Decouples external training tricks from synthetic data quality, introducing timely, insightful evaluation metrics.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive coverage of 4 major benchmarks, over a dozen algorithms, diverse backbones, and multi-seed replications.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous conceptual framing, seamless narrative flow, and compelling empirical evidence.
- Value: ⭐⭐⭐⭐⭐ Delivers an essential correction for the dataset distillation community, restoring genuine research focus to data informativeness.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Rethinking Dataset Distillation for Classification: Do Distilled Sets Outperform Coresets?](https://en.papernotes.org/NeurIPS2026/model_compression/rethinking_dataset_distillation_for_classification_do_distilled_sets_outperform_/)
- [\[ECCV 2026\] Flash-DD: An Ultra Parameter-Efficient Approach to Dataset Distillation](https://en.papernotes.org/ECCV2026/model_compression/flash-dd_an_ultra_parameter-efficient_approach_to_dataset_distillation/)
- [\[CVPR 2026\] Rethinking Dataset Distillation: Hard Truths about Soft Labels](../../CVPR2026/model_compression/rethinking_dataset_distillation_hard_truths_about_soft_labels.md)
- [\[ICLR 2026\] Rectified Decoupled Dataset Distillation: A Closer Look for Fair and Comprehensive Evaluation](../../ICLR2026/model_compression/rectified_decoupled_dataset_distillation_a_closer_look_for_fair_and_comprehensiv.md)
- [\[NeurIPS 2026\] Rethinking On-Policy Self-Distillation for Thinking Models](rethinking_on-policy_self-distillation_for_thinking_models.md)

</div>

<!-- RELATED:END -->
