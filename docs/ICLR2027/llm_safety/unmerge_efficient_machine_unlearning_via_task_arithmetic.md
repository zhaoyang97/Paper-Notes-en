---
title: >-
  [Paper Note] Unmerge: Efficient Machine Unlearning via Task Arithmetic
description: >-
  [ICLR 2027][LLM Safety][Machine Unlearning] Recasts approximate machine unlearning as the inverse of model merging, solving a gradient-free per-layer low-rank convex quadratic in activation space to subtract forget task vectors.
tags:
  - ICLR 2027
  - LLM Safety
  - Machine Unlearning
  - Task Arithmetic
  - Activation Subspace
date: 2026-12-19
content_hash: e1a37ae79e8542d2
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_safety/unmerge_efficient_machine_unlearning_via_task_arithmetic/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_safety/unmerge_efficient_machine_unlearning_via_task_arithmetic/) for clean math rendering, diagrams, and cross-venue search.

# Unmerge: Efficient Machine Unlearning via Task Arithmetic

**Conference**: ICLR 2027  
**arXiv**: [2609.38895](https://arxiv.org/abs/2609.38895)  
**OpenReview**: [https://openreview.net/forum?id=i7Qt8F1GO0](https://openreview.net/forum?id=i7Qt8F1GO0)  
**Area**: LLM Safety  
**Keywords**: Machine Unlearning, Task Arithmetic, Activation Subspace, Inverse Model Merging, Gradient-Free Weight Editing  
**Web**: [https://en.papernotes.org/ICLR2027/llm_safety/unmerge_efficient_machine_unlearning_via_task_arithmetic/](https://en.papernotes.org/ICLR2027/llm_safety/unmerge_efficient_machine_unlearning_via_task_arithmetic/)  

## TL;DR
This paper recasts approximate machine unlearning as the inverse of model merging, constructing per-layer forget and retain activation bases to solve a gradient-free low-rank convex objective and subtract the forget task vector, achieving superior forget-retain tradeoffs and representation fidelity on ResNet-50, ViT-S/16, and Llama-3.2-3B at a fraction of the runtime.

## Background & Motivation
Driven by data-protection regulations such as GDPR's right to be forgotten, copyright compliance, and foundation model safety, machine unlearning aims to erase the influence of targeted concepts or data subsets from a trained model without incurring the prohibitive cost of retraining from scratch. Existing approximate methods—including gradient-ascent variants (NegGrad+, SCRUB), random relabeling (Random Label), incompetent-teacher distillation, and saliency- or Fisher-based dampening (SalUn, SSD)—all rely on backpropagating a forget loss over training data to reshape weights, relying heavily on delicate hyperparameter tuning to trade off forgetting completeness against retain degradation.

This scalar-loss, gradient-based paradigm suffers from three structural bottlenecks. First, fragility: gradient ascent and relabeling sit on a knife-edge where a single extra epoch can tip a model from under-forgetting into catastrophic collapse, requiring per-task tuning. Second, entanglement blindness: scalar forget and retain losses offer no geometric language to describe where forget and retain features coexist inside the network, making collateral retain damage unavoidable whenever representations overlap. Third, opacity: methods report only aggregate accuracy or privacy scores and expose nothing about which layers carry the forget signal or whether a forget request is structurally separable before editing.

This paper steps outside data-gradient fine-tuning by adopting the lens of task arithmetic and data-free model merging: if fine-tuning on the union of retain and forget data produces a merged task vector, then unlearning is its inverse operation—isolating and subtracting the forget component in activation space. **Core idea: parameterize each layer's forget task vector in a low-rank activation basis and solve a per-layer convex quadratic objective that matches the merged vector on the forget span, softly penalizes leakage into the retain span, and regularizes update magnitude, yielding a gradient-free and layerwise-diagnosable unlearning algorithm named Unmerge.**

## Method

### Overall Architecture
Unmerge operates in three phases and is optimization-time data-free: data is accessed solely through one forward pass (plus a second retain pass for CAV variants) to collect layer input statistics, with zero gradients computed on training samples. First, the method computes the merged task vector from fine-tuned and initial weights and builds orthonormal forget and retain bases along with their cross-overlap matrix at target layers. Second, using low-rank parameterization, the objective reduces to a strictly convex quadratic in only $mk$ parameters per layer, solved in projected space via budgeted Adam steps (or in closed form). Third, guided by layerwise geometric diagnostics for depth cutoff and scaling, the learned forget task vector is subtracted directly from the fine-tuned weights.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input: Finetuned & Initial Weights<br/>Forget & Retain Forward Activations"] --> B["Low-Rank Forget Vector & Dual-Mode Subspace Bases<br/>Build PCA / CAV Forget Basis and Retain Basis"]
    B --> C["Per-Layer Convex Quadratic Unmerging Objective<br/>Match Forget, Suppress Retain Leakage, Bound Norm"]
    C --> D["Budgeted Early-Stopped Solver & Deep-Layer Selective Editing<br/>Solve in Projected Space & Subtract Scaled Forget Vector"]
    B -.-> E["Layerwise Geometry & Pre-Edit Separability Diagnostics<br/>Overlap Profile, Task-Vector Norm, and Score S"]
    E -.-> D
    D --> F["Output: Unlearned Model Weights"]
```

### Key Designs

**1. Low-Rank Forget Vector & Dual-Mode Subspace Bases: Anchoring Forget Signals While Suppressing Shared Variance**

Under the input subspace property of fine-tuned networks, the rows of a layer's task vector lie approximately in the span of its training inputs, and the eigenspectrum of forget activations decays rapidly in deeper layers. Optimizing a full-dimension forget task vector ($md_l$ parameters) is both oversized and prone to perturbing retain-aligned directions outside the forget span. Unmerge therefore factorizes the layer-$l$ forget task vector as $\boldsymbol{\tau}_{\mathcal{F}}^l = \boldsymbol{B}^l (\boldsymbol{Q}_{\mathcal{F}}^l)^{\top}$, where $\boldsymbol{Q}_{\mathcal{F}}^l \in \mathbb{R}^{d_l \times k}$ is an orthonormal forget basis and only the compact coefficient matrix $\boldsymbol{B}^l \in \mathbb{R}^{m \times k}$ is learned. A low-rank approximation lemma bounds the residual by the tail eigenvalues of the forget second-moment matrix, capturing the dominant forget signal while capping spillover onto retain directions.

For basis construction, the retain basis $\boldsymbol{Q}_{\mathcal{R}}^l$ is always formed from the top-$k$ eigenvectors of centered retain activation covariance (PCA), whereas the forget basis $\boldsymbol{Q}_{\mathcal{F}}^l$ supports two modes. Unsupervised PCA takes the top-$k$ forget eigenvectors—fast and label-free, though susceptible to absorbing dataset-generic variance shared with retain. To address high-entanglement regimes such as from-scratch training ($\boldsymbol{W}_0$), Unmerge introduces a discriminative Concept Activation Vector (CAV) basis: forget activations are partitioned either by $k$-means clustering (CAV-KMeans) or by class labels (CAV-Class), and ridge-regression probes are fit per cluster against the centered retain pool and orthogonalized. By explicitly contrasting forget against retain, CAV probes strip out shared variance and sharply reduce subspace overlap.

**2. Per-Layer Convex Quadratic Unmerging Objective: Explicitly Trading Off Forget Leakage and Retain Damage**

Prior task-vector unlearning approaches (NegTV, NegMerge) negate a vector fine-tuned on the forget set without accounting for overlap with retain directions, triggering severe retain collapse. Unmerge reverses the cross-interference objective of data-free model merging: it drives the remainder $\boldsymbol{\tau}_{\mathcal{R}}^l = \boldsymbol{\tau}_{\mathrm{m}}^l - \boldsymbol{\tau}_{\mathcal{F}}^l$ to be orthogonal to the forget span, drives $\boldsymbol{\tau}_{\mathcal{F}}^l$ to be orthogonal to the retain span, and regularizes the norm of $\boldsymbol{\tau}_{\mathcal{F}}^l$ against tail over-expansion. Exploiting orthonormal basis invariance and defining the $k \times k$ overlap matrix $\boldsymbol{C}^l = (\boldsymbol{Q}_{\mathcal{F}}^l)^{\top}\boldsymbol{Q}_{\mathcal{R}}^l$, the per-layer objective simplifies to a strictly convex quadratic in $\boldsymbol{B}^l$:

$$\min_{\boldsymbol{B}^l} \left\| \boldsymbol{\tau}_{\mathrm{m}}^l \boldsymbol{Q}_{\mathcal{F}}^l - \boldsymbol{B}^l \right\|_F^2 + \lambda \left\| \boldsymbol{B}^l \boldsymbol{C}^l \right\|_F^2 + \gamma \left\| \boldsymbol{B}^l \right\|_F^2$$

Activation-space bounds show that these three terms directly govern the dominant forget leakage ($\nu_1$-weighted), the dominant retain damage ($\mu_1$-weighted), and the tail retain damage ($\mu_{k+1}$-weighted), respectively. The unique closed-form minimizer $\boldsymbol{B}^{l\star} = \boldsymbol{\tau}_{\mathrm{m}}^l \boldsymbol{Q}_{\mathcal{F}}^l ((1+\gamma)\boldsymbol{I} + \lambda \boldsymbol{C}^l (\boldsymbol{C}^l)^{\top})^{-1}$ acts as a soft spectral filter along principal angles $\sigma_i$: it preserves forget-private directions ($\sigma_i \approx 0$) with gain $1/(1+\gamma)$ while attenuating shared directions ($\sigma_i \approx 1$) by $1/(1+\gamma+\lambda \sigma_i^2)$. Unlike hard orthogonal projection (e.g., Kodge et al.), this soft filtering navigates entangled subspaces without discarding partially shared signal outright.

**3. Budgeted Early-Stopped Solver & Deep-Layer Selective Editing: Implicit Sparsity and Feature-Hierarchy Locality**

Although the exact closed form exists, applying it directly at large $\lambda$ over-shrinks high-overlap PCA bases. Phase 2 therefore initializes $\boldsymbol{B}_0^l = \boldsymbol{\tau}_{\mathrm{m}}^l \boldsymbol{Q}_{\mathcal{F}}^l$ and runs a fixed budget of $T=100$ Adam steps at learning rate $10^{-3}$ (taking under 1 second). Because Adam's normalized updates displace each entry by at most $\delta = \text{lr} \times T = 0.1$, early stopping behaves like the entrywise soft-threshold estimator $\boldsymbol{B}_\delta^l = \boldsymbol{B}^{l\star} + S_\delta(\boldsymbol{B}_0^l - \boldsymbol{B}^{l\star})$: on low-overlap CAV bases it closely matches the closed-form minimizer, while on PCA bases it retains a sparse residual over the highest-magnitude output units, serving as a single universal estimator across all regimes.

In Phase 3, Unmerge applies $\boldsymbol{W}_{\mathrm{UL}}^l = \boldsymbol{W}_{\mathrm{FT}}^l - \alpha \boldsymbol{\tau}_{\mathcal{F}}^l$ selectively to deep layers via a `skip-layers` cutoff (skipping the first 35–45 convolutional layers in ResNet-50 or 32–40 linear layers in ViT-S/16). Early layers encode generic edges and textures where subspace overlap (0.8–1.0) and the retain-damage constant $\mu_1$ are largest, so editing them harms retain far more than it helps forgetting. Restricting updates to deeper semantic layers preserves the full forget drop while improving retain and test accuracy by 2–5 percentage points over all-layer editing.

**4. Layerwise Geometry & Pre-Edit Separability Diagnostics: Guiding Hyperparameters and Delimiting Scope Before Editing**

Unlike opaque gradient updates, Phase 1 naturally yields method-agnostic diagnostics. The depth-wise decay of mean per-direction overlap $\mathrm{mean}_i \|\boldsymbol{P}_{\mathcal{R}}^l \boldsymbol{q}_i\|$ locates the `skip-layers` elbow (the `layer3`-to-`layer4` transition in ResNet-50), while the deepest-layer merged task-vector norm $\|\boldsymbol{\tau}_{\mathrm{m}}^l\|_F$ scales inversely with the required $\alpha$. In deployment, $\alpha$ can be line-searched after a single solve without access to $\boldsymbol{W}_{\mathrm{RT}}$ or test data by picking the smallest $\alpha$ achieving $\le 1\%$ forget-set accuracy.

Furthermore, Unmerge computes a pre-edit separability score across edited layers:

$$S = \mathrm{fvar} \cdot (1 - \mathrm{overlap})$$

where $\mathrm{fvar}$ is the fraction of forget activation variance captured by $\boldsymbol{Q}_{\mathcal{F}}$ and $\mathrm{overlap}$ is the mean per-direction overlap with $\boldsymbol{Q}_{\mathcal{R}}$. Calibrated via the ratio $S_{\text{task}}/S_{\text{rand}}$ against an equal-sized random subset, concept-level requests yield ratios well above 1 (2.4–2.5 on CIFAR-100), whereas random instance subsets collapse to 1, flagging beforehand that the request lacks a separable activation subspace and lies outside the scope of subspace editing.

### Loss & Training
Unmerge performs no sample-level backpropagation during unlearning. Configurations are tuned once per initialization on CIFAR-100 (Trees) and TinyImageNet (Dogs & Cats) and transferred across superclasses: Phase 2 fixes $T=100$ Adam steps at learning rate $10^{-3}$; pretrained initialization ($\boldsymbol{W}_{\mathrm{PT}}$) uses $\lambda \in \{5, 20\}$, $\gamma=0.5$, $\alpha \in [1.3, 2.5]$, whereas from-scratch initialization ($\boldsymbol{W}_0$)—whose deep $\|\boldsymbol{\tau}_{\mathrm{m}}\|$ is 1.5–2× larger—uses stronger retain protection ($\lambda=50$, $\gamma=0.5$) and smaller $\alpha \in [0.5, 1.3]$. Rank $k$ is set to 16 for CAV-KMeans ($|\mathcal{Y}_{\mathcal{F}}|$ automatically for CAV-Class) and 64–128 for PCA. Only convolutional and linear weights are edited while BatchNorm/LayerNorm statistics remain untouched; if the exact pretrained checkpoint $\boldsymbol{W}_{\mathrm{PT}}$ is unavailable, $\boldsymbol{W}_{\mathrm{init}}=\boldsymbol{0}$ provides a safe fallback, whereas substituting a mismatched pretrained checkpoint causes catastrophic failure.

## Key Experimental Results

### Main Results
Experiments evaluate class-level unlearning on ResNet-50 over CIFAR-100 (mean across 3 five-class superclasses) and TinyImageNet (Dogs & Cats and Arthropods, 10 classes each), ViT-S/16 on CIFAR-100 (Trees), plus a preliminary study on Llama-3.2-3B-Instruct (TOFU forget10). Performance is measured via the Tug-of-War score $\mathrm{ToW} = (1-|\mathrm{Acc}_{\mathcal{F}}-\mathrm{Acc}_{\mathcal{F}}^{\text{RT}}|)(1-|\mathrm{Acc}_{\mathcal{R}}-\mathrm{Acc}_{\mathcal{R}}^{\text{RT}}|)(1-|\mathrm{Acc}_{\text{test}}-\mathrm{Acc}_{\text{test}}^{\text{RT}}|)$ relative to retraining $\boldsymbol{W}_{\mathrm{RT}}$, alongside penultimate-layer feature-distribution gap (Entanglement Gap) and mean absolute gap over 9 membership-inference attacks (MIA).

| Dataset / Model (Init) | Method | Forget Acc ↓ | Retain Acc ↑ | Test Acc ↑ | ToW ↑ | Runtime ↓ |
|---|---|---|---|---|---|---|
| CIFAR-100 / ResNet-50 ($\boldsymbol{W}_{\mathrm{PT}}$) | $\boldsymbol{W}_{\mathrm{RT}}$ (Retrain) | 0.00 | 99.98 | 80.52 | 1.0000 | - |
| | NegGrad+ | 0.31 | 96.64 | 73.82 | 0.8992 | 23s |
| | Random Label | 9.24 | 99.94 | 80.31 | 0.9053 | 110s |
| | SalUn | 6.12 | 99.94 | 80.52 | 0.9365 | 112s |
| | NegMerge | 3.43 | 95.83 | 73.52 | 0.8604 | 11s |
| | Kodge et al. | 0.32 | 99.39 | 77.62 | 0.9622 | 8s |
| | **Unmerge-PCA** | **0.11** | **99.80** | **79.31** | **0.9851** | **8s** |
| | Unmerge-CAV-KMeans | 0.08 | 99.63 | 78.33 | 0.9739 | 26s |
| CIFAR-100 / ResNet-50 ($\boldsymbol{W}_0$) | $\boldsymbol{W}_{\mathrm{RT}}$ (Retrain) | 0.00 | 99.97 | 72.47 | 1.0000 | - |
| | NegGrad+ | 4.53 | 96.89 | 67.54 | 0.8798 | 23s |
| | SalUn | 3.92 | 99.95 | 74.18 | 0.9443 | 113s |
| | Kodge et al. | 0.87 | 98.35 | 69.19 | 0.9435 | 8s |
| | Unmerge-CAV-KMeans | 0.41 | 99.70 | 71.79 | 0.9865 | 21s |
| | **Unmerge-CAV-Class** | **0.43** | **99.85** | **72.66** | **0.9909** | **18s** |
| TinyImageNet Dogs & Cats / ResNet-50 ($\boldsymbol{W}_{\mathrm{PT}}$) | $\boldsymbol{W}_{\mathrm{RT}}$ (Retrain) | 0.00 | 99.98 | 74.46 | 1.0000 | - |
| | NegGrad+ | 1.44 | 96.36 | 67.98 | 0.8883 | 93s |
| | SalUn | 15.46 | 99.98 | 74.62 | 0.8440 | 671s |
| | Kodge et al. | 1.90 | 93.30 | 63.91 | 0.8189 | 22s |
| | **Unmerge-CAV-Class** | **0.04** | **99.94** | **73.58** | **0.9904** | **99s** |
| TinyImageNet Dogs & Cats / ResNet-50 ($\boldsymbol{W}_0$) | $\boldsymbol{W}_{\mathrm{RT}}$ (Retrain) | 0.00 | 99.98 | 61.78 | 1.0000 | - |
| | NegGrad+ | 0.26 | 85.64 | 48.08 | 0.7373 | 101s |
| | SalUn | 8.92 | 99.97 | 61.12 | 0.9047 | 679s |
| | Kodge et al. | 17.74 | 96.39 | 54.46 | 0.7350 | 23s |
| | **Unmerge-CAV-Class** | **0.52** | **97.88** | **55.75** | **0.9152** | **84s** |
| CIFAR-100 Trees / ViT-S/16 ($\boldsymbol{W}_{\mathrm{PT}}$) | $\boldsymbol{W}_{\mathrm{RT}}$ (Retrain) | 0.00 | 99.97 | 86.11 | 1.0000 | - |
| | SalUn | 0.24 | 99.98 | 85.85 | 0.9949 | 474s |
| | **Unmerge-CAV-KMeans** | **0.16** | **99.94** | **86.05** | **0.9975** | **34s** |

Beyond accuracy, Unmerge dramatically improves representation fidelity and privacy alignment. On CIFAR-100 (Trees), Unmerge-CAV variants stay within 0.097–0.108 ($\boldsymbol{W}_0$) and 0.254–0.315 ($\boldsymbol{W}_{\mathrm{PT}}$) mean relative feature-distribution gap to retraining, whereas Random Label and SalUn diverge by 1.014–2.495 (and by 3.97–4.19× on TinyImageNet, vs. 0.062–0.082 for Unmerge-CAV-Class). On ViT-S/16, Unmerge-CAV-KMeans cuts the MIA gap to 0.061 (vs. 0.109 for SalUn) and entanglement gap to 0.101 (vs. 0.743) at 14× lower runtime. On Llama-3.2-3B-Instruct (TOFU forget10), using a retain-deflated PCA basis with the closed-form solver, Unmerge requires no training (43s) and reaches 0.131 forget quality at 0.630 model utility ($\boldsymbol{W}_{\mathrm{RT}}$: 0.650), outperforming default RMU (0.094 / 0.633, 70–290s).

### Ablation Study
Objective-term ablation (with $\alpha$ re-swept per variant) and $\boldsymbol{W}_{\mathrm{init}}$ ablation on CIFAR-100 (Trees), ResNet-50 (metric: ToW ↑):

| Config (CIFAR-100 Trees, ResNet-50) | $\boldsymbol{W}_0$, PCA | $\boldsymbol{W}_0$, CAV-Class | $\boldsymbol{W}_{\mathrm{PT}}$, PCA | $\boldsymbol{W}_{\mathrm{PT}}$, CAV-Class | Note |
|---|---|---|---|---|---|
| Term 1 only ($\lambda=\gamma=0$) | 0.4622 | 0.9530 | 0.4802 | 0.8089 | Plain projection $\alpha \boldsymbol{\tau}_{\mathrm{m}} \boldsymbol{Q}_{\mathcal{F}}$; PCA collapses retain |
| Terms 1 + 3 ($\lambda=0, \gamma=0.5$) | 0.4978 | 0.9553 | 0.8174 | 0.8600 | Uniform shrinkage cannot replace directional leakage penalty |
| Terms 1 + 2 ($\gamma=0$) | 0.9608 | 0.9863 | 0.9843 | 0.9294 | Carries nearly all of the gain over plain projection |
| **Full objective (all three)** | **0.9609** | **0.9895** | **0.9868** | **0.9459** | Strongest and most consistent across all regimes |
| $\boldsymbol{W}_{\mathrm{init}}=\boldsymbol{0}$ ($\alpha$ retuned) | - | - | 0.9422 | 0.9629 | Safe fallback when pretrained init is unavailable |
| Wrong checkpoint (IMAGENET1K_V2) | - | - | 0.0628 | 0.4742 | Catastrophic failure from subtracting mismatched pretraining |

### Key Findings
- **The retain-leakage term (Term 2) drives virtually all of the gain**: removing Term 2 drops Unmerge-PCA ToW from 0.96–0.99 down to 0.46–0.48 because plain projection erodes shared features; adding Term 2 recovers within 0.02 of the full objective across all cells, while Term 3 acts as mild tail regularization.
- **Basis performance splits cleanly by initialization regime**: under $\boldsymbol{W}_{\mathrm{PT}}$, moderate deep $\|\boldsymbol{\tau}_{\mathrm{m}}\|$ allows unsupervised Unmerge-PCA to lead; under $\boldsymbol{W}_0$, deep $\|\boldsymbol{\tau}_{\mathrm{m}}\|$ grows 1.5–2×, making PCA's shared variance costly, so discriminative CAV-Class leads across all datasets with 1.7–4.5× smaller three-seed variance than Random Label and SalUn.
- **Relabeling induces label/feature dissociation**: Random Label and SalUn suppress forget accuracy by pushing forget inputs confidently toward wrong classes, leaving penultimate representations cleanly separable from retain and elevating MIA accuracy to 0.84–0.88 on random subsets (vs. 0.63–0.68 for retraining)—effectively watermarking the forget set.
- **Concept-level unlearning differs fundamentally from instance-level untraining**: on coherent half-class and random-subset protocols, Unmerge lowers both halves of a class alike or stays near-inert on random subsets, a boundary accurately predicted in advance by the separability score $S$.

## Highlights & Insights
- **Inverse model merging as a unifying geometric lens**: casting unlearning as subspace decomposition of a merged task vector repurposes cross-task interference geometry into forget-retain leakage bounds, delivering both a gradient-free solver and quantitative per-layer diagnostics.
- **Penultimate feature-distribution metrics expose superficial forgetting**: evaluating MMD², Bures-Wasserstein, and Sliced-Wasserstein distances against retraining uncovers how relabeling methods achieve low forget accuracy while leaving forget representations anomalously isolated.
- **Reusable soft filtering and early-stopped sparsity**: projecting high-dimensional weight edits into a $k$-dimensional basis with principal-angle soft filtering $1/(1+\gamma+\lambda \sigma_i^2)$ and budgeted Adam soft-thresholding transfers naturally to modular capability removal in LoRA-merged and mixture-of-experts checkpoints.

## Limitations & Future Work
- **Scope restricted to concept-level requests**: Unmerge relies on forget samples sharing a separable activation subspace and cannot perform i.i.d. random-instance de-memorization; calibrating $S_{\text{task}}/S_{\text{rand}}$ also requires an extra forward pass on a random control subset.
- **Forward-pass data and checkpoint requirements**: the method is optimization-time data-free rather than strictly data-free, requiring forward passes over both $\mathcal{F}$ and $\mathcal{R}$ and the exact $\boldsymbol{W}_{\mathrm{PT}}$ checkpoint (though $\boldsymbol{W}_{\mathrm{init}}=\boldsymbol{0}$ is a safe fallback); BatchNorm/LayerNorm statistics and sequential downstream activation drift after layerwise edits are not recalibrated.
- **Preliminary LLM scale and decodability caveat**: linear probes on frozen features still recover forget classes for all tested approximate methods including Unmerge, meaning the method achieves output and feature-distribution fidelity rather than undecodability; scaling beyond the single-split Llama-3.2-3B study (which needed retain-deflated PCA and $\alpha=64$) to continual unlearning and adaptive per-layer rank/depth selection remains open.

## Related Work & Insights
- **vs Task-vector negation (NegTV / NegMerge)**: they fine-tune on $\mathcal{F}$ to obtain a forget vector and subtract it directly (or via sign-consensus), lacking retain protection and losing 0.12–0.24 ToW across tasks; Unmerge avoids forget fine-tuning entirely and explicitly penalizes retain-subspace leakage.
- **vs Gradient-free activation projection (Kodge et al., 2024)**: Kodge et al. apply hard orthogonal projection $\boldsymbol{P}_{\mathcal{F}}(\boldsymbol{I}-\boldsymbol{P}_{\mathcal{R}})$ directly to model weights; Unmerge operates on the task vector with soft spectral filtering and supervised CAV bases, outperforming hard projection by 0.17–0.35 ToW on TinyImageNet.
- **vs Saliency and relabeling methods (SalUn / Random Label)**: gradient baselines take 5–14× longer and leave pronounced representation separation and MIA signatures, though they remain able to fit instance-level splits via retain-set gradients where concept-level subspace edits stay inert.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Recasts machine unlearning as the inverse of data-free model merging, unifying gradient-free optimization, soft leakage suppression, and layerwise diagnostics.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Covers ResNet-50, ViT-S/16, and a 3B LLM across accuracy, feature distributions, 9 MIAs, task-vector fidelity, and instance-level failure boundaries, with LLM scaling still preliminary.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp theoretical motivation and unusually candid reporting of limitations, solver nuances, and negative results.
- Value: ⭐⭐⭐⭐⭐ Establishes a fast, interpretable, gradient-free paradigm for concept-level unlearning whose subspace diagnostics generalize across unlearning methods.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] On Fairness of Task Arithmetic: The Role of Task Vectors](../../ICLR2026/llm_safety/on_fairness_of_task_arithmetic_the_role_of_task_vectors.md)
- [\[ICLR 2027\] Is Forgetting Unified? Exploring Concept Unlearning in Unified Multimodal Models](is_forgetting_unified_exploring_concept_unlearning_in_unified_multimodal_models.md)
- [\[ICML 2025\] NegMerge: Sign-Consensual Weight Merging for Machine Unlearning](../../ICML2025/llm_safety/negmerge_sign-consensual_weight_merging_for_machine_unlearning.md)
- [\[ICLR 2027\] TRACE: Task-Aware Adaptive Self-Evolving Agentic Jailbreaking](trace_task-aware_adaptive_self-evolving_agentic_jailbreaking.md)
- [\[NeurIPS 2025\] SIMU: Selective Influence Machine Unlearning](../../NeurIPS2025/llm_safety/simu_selective_influence_machine_unlearning.md)

</div>

<!-- RELATED:END -->
