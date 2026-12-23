---
title: >-
  [Paper Note] EWC-IA3: Adapter Geometry Determines Forgetting in Continual Parameter-Efficient Fine-Tuning
description: >-
  [AAAI 2027][Multimodal VLM][Continual Learning] A shared IA3 adapter with per-example Fisher estimation and online consolidation reaches 72.02% final average accuracy on the 100-task ImageNet-R stream.
tags:
  - AAAI 2027
  - Multimodal VLM
  - Continual Learning
  - Parameter-Efficient Fine-Tuning
  - Empirical Fisher
content_hash: 87cde93be0075352
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/model_compression/ewc-ia3_adapter_geometry_determines_forgetting_in_continual_parameter-efficient_/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/model_compression/ewc-ia3_adapter_geometry_determines_forgetting_in_continual_parameter-efficient_/) for clean math rendering, diagrams, and cross-venue search.

# EWC-IA3: Adapter Geometry Determines Forgetting in Continual Parameter-Efficient Fine-Tuning

**Conference**: AAAI 2027 (acceptance reported by the authors only)  
**arXiv**: [2612.04849](https://arxiv.org/abs/2612.04849)  
**Code**: [https://github.com/atlas-luiss/EWC-IA3](https://github.com/atlas-luiss/EWC-IA3)  
**Area**: Model Compression  
**Keywords**: continual learning, parameter-efficient fine-tuning, IA3, empirical Fisher, elastic weight consolidation  
**Web**: [https://en.papernotes.org/AAAI2027/model_compression/ewc-ia3_adapter_geometry_determines_forgetting_in_continual_parameter-efficient_/](https://en.papernotes.org/AAAI2027/model_compression/ewc-ia3_adapter_geometry_determines_forgetting_in_continual_parameter-efficient_/)  

## TL;DR

The paper explains forgetting in continual fine-tuning through adapter coordinates and combines per-example Fisher estimation with online elastic weight consolidation for a shared IA3 adapter, raising final average accuracy from 65.21% to 72.02% on the 100-task ImageNet-R stream.

## Background & Motivation

Freezing the backbone and training a lightweight adapter reduces the cost of parameter-efficient fine-tuning (PEFT), but it does not prevent performance on earlier tasks from dropping. As tasks arrive sequentially, adjustments made for a new task can overwrite those needed by an old one. Prompt pools, separate adapters, and constrained low-rank subspaces all aim to isolate updates. Some require more retained state as the number of tasks grows or have to select parameters at inference time. This paper considers a stricter setup: train the same parameters throughout the stream without replaying old data.

Elastic weight consolidation (EWC) offers an alternative: instead of isolating parameters, it restricts movement in directions that matter to earlier tasks. But diagonal EWC assigns importance to one coordinate at a time. Whether two parameters interact depends on how the adapter maps them to changes in features, not on how many parameters it has. Channel-wise scaling and a product of low-rank factors furnish different coordinates, even when both adapters are small. **Core idea: choose adapter coordinates that do not themselves mix channels, then use a diagonal Fisher to constrain sequential drift.**

## Method

### Overall Architecture

The input is a stream of labeled classification tasks; the backbone stays frozen and each task inherits the same IA3 parameters. Each round uses Channel Scaling and Online Consolidation to fit the current task, then Per-Example Estimation to refresh the consolidation state for the next task. Inference uses only the frozen backbone, the trained adapter, and the relevant classification rule: neither the Fisher nor task routing is needed.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Current task and frozen backbone"] --> B["Channel Scaling"]
    B --> C["Online Consolidation"]
    C -->|After training| D["Per-Example Estimation"]
    D -->|Accumulated importance for the next task| C
    C -->|Inference| E["Image class prediction"]
```

### Key Designs

**1. Channel Scaling: Choose the coordinates for the diagonal approximation**

IA3 multiplies each selected activation channel by its own positive scale. The trained variable is the log scale $a_i$, initialized to zero so the scaling is initially the identity. At a single position, the derivative of a gated activation with respect to its own log scale is the gated activation itself; the derivatives with respect to other scales are zero. Let $J_\theta(x)$ be the adapter Jacobian at the same site and $M(x)$ the outer product of the example's activation gradient. By the chain rule, the parameter-space Fisher averages the pullback of the activation-space Fisher through this Jacobian (§3.1, Eq. 7):

$$
F_\theta = \mathbb E_x\!\left[J_\theta(x)^\top M(x)J_\theta(x)\right].
$$

For IA3, this pullback only reweights existing channel terms: if a cross term is zero for every example, scaling does not create it. If the cross term is small only after averaging, however, example-dependent weights can change how contributions cancel. Whether the resulting Fisher stays close to diagonal is therefore an empirical question. LoRA uses the update $BA$; the gradient with respect to one factor depends on the other, so the two factors can share sensitive directions even within a single projection. Applying diagonal EWC directly to the factors discards these cross terms (§3.2, Eqs. 11–14).

**2. Online Consolidation: Limit drift in directions that matter to earlier tasks**

The paper approximates the loss change around a converged old-task solution by a quadratic, using the empirical Fisher as a surrogate for the Hessian. Expanding the sum of later displacements splits the forgetting proxy into an individual-update term $D(s)$ and a pairwise interference term $I(s)$. Here $F^{(s)}$ denotes the Fisher for old task $s$ and $\Delta_t$ is the net displacement from the inherited parameters after task $t$ (§3.3, Eq. 16):

$$
\Delta \ell_s \approx \underbrace{\tfrac12\sum_{t>s}\Delta_t^\top F^{(s)}\Delta_t}_{D(s)}
+ \underbrace{\sum_{t>u>s}\Delta_t^\top F^{(s)}\Delta_u}_{I(s)}.
$$

The second term measures whether later updates repeatedly move in the same directions that matter to the old task. A growing number of pairs can amplify forgetting if those updates stay aligned. Since the measured aggregate interference is nonpositive for most earlier tasks in Seq-IA3, the authors control the cost of individual displacements rather than allocating new parameters for every task. This finding motivates the regularizer; it does not guarantee how much forgetting occurs at any one step.

**3. Per-Example Estimation: Square gradients before averaging over the batch**

A shared scale can be used at many positions in one example. For a given channel, multiplying the gated activation at each position by its example-level loss gradient and summing over positions gives the gradient of that example with respect to the log scale (§4.2, Eq. 26). The activation gradients are available from the same batch backward pass before aggregation into shared parameter gradients. Restoring the per-example loss scale gives each example's contribution. The empirical Fisher diagonal is the mean of the squared per-example gradients.

The order matters: summing across positions follows the chain rule, but summing across examples before squaring lets opposite-signed gradients cancel. A coordinate can matter to every example even if its batch-averaged gradient is near zero. The estimate is exact in the sense that it does not substitute batch-averaged gradients into the specified empirical Fisher diagonal; it does not recover the exact Hessian.

### Loss & Training

At each new task, EWC-IA3 penalizes displacement from the latest checkpoint, weighting it by the sum of the earlier diagonal Fishers. It does not keep a separate checkpoint for each old task. Here $\ell_t$ is current-task cross-entropy, $\lambda$ sets the consolidation strength, and $\widetilde F^{(t-1)}$ is the cumulative Fisher diagonal from completed tasks (§4.1, Eqs. 20–22):

$$
\mathcal L_t(a)=\ell_t(a)+\tfrac{\lambda}{2}\sum_i\widetilde F_i^{(t-1)}(a_i-a_i^{(t-1)})^2.
$$

Importance starts at zero. After each task, the method estimates and adds that task's diagonal from its training set and passes the current adapter on as both the initial state and anchor for the next round. The retained adapter and Fisher state each cost $O(P)$, where $P$ is the adapter parameter count. This excludes the visual classifier's class prototypes, which grow with the number of observed classes.

IA3 is placed at the query, key, value, and attention output projections, the post-GELU feed-forward activation, and the second feed-forward projection in each Transformer block. ViT-B/16 trains on cosine-similarity logits between image features and within-batch class prototypes and uses nearest class mean (NCM) at evaluation. CLIP ViT-B/16 uses IA3 in both its vision and text encoders and uses image-to-class-text similarity for training and inference. Only IA3 parameters are optimized, with Adam at a learning rate of $5\times10^{-4}$ and weight decay of $10^{-4}$. Vision and CLIP models train for 40 and 10 epochs per task, respectively (§5.1, Appendix C.2).

## Key Experimental Results

### Main Results

The vision experiments comprise six streams: short and long splits of each of CIFAR-100, ImageNet-R, and ImageNet-A. The long streams are shown here (Table 1). $A_T$ is accuracy averaged over all tasks after the last training stage; $F_T$ averages, over old tasks, the difference between each task's historical best accuracy before the last stage and its final accuracy. The table shows $A_T$ in percent and $F_T$ in percentage points, averaged over three random seeds.

| Dataset (tasks) | Seq-IA3 $A_T$ / $F_T$ | Best continual learning baseline by $A_T$ | EWC-IA3 $A_T$ / $F_T$ | $A_T$ gain over baseline (pp) |
|---|---:|---|---:|---:|
| CIFAR-100 (50) | 76.65 / 21.09 | EWC-LoRA: 85.53 / 5.86 | 85.93 / 8.47 | 0.40 |
| ImageNet-R (100) | 65.21 / 22.82 | InfLoRA: 66.62 / 20.29 | 72.02 / 11.78 | 5.40 |
| ImageNet-A (50) | 57.79 / 27.34 | EWC-LoRA: 60.26 / 13.62 | 62.62 / 17.35 | 2.36 |

On the 100-task ImageNet-R stream, EWC-IA3 reaches 72.02% final average accuracy with a single 0.08M-parameter adapter, 5.40 percentage points above InfLoRA, the strongest continual learning baseline.
Offline Joint-IA3, which can access all tasks at once, scores 78.50% on this stream and is not a continual learning baseline.

The three CLIP streams each contain 10 tasks. The selection below from Table 2 illustrates that adaptation accuracy and zero-shot transfer do not necessarily improve together. ZS Avg. is the mean zero-shot accuracy across Food-101, Oxford-IIIT Pets, Flowers-102, DTD, and Stanford Cars.

| Stream | Method | $A_T$ | $F_T$ | ZS Avg. |
|---|---|---:|---:|---:|
| ImageNet-R | Seq-IA3 | 81.32 | 6.37 | 68.36 |
| ImageNet-R | EWC-IA3 | 82.77 | 4.17 | 69.64 |
| CIFAR-100 | Seq-IA3 | 79.94 | 9.70 | 68.40 |
| CIFAR-100 | EWC-IA3 | 80.15 | 8.55 | 68.22 |
| CIFAR-100 | RAPF | 80.44 | 7.11 | 15.88 |

### Ablation Study

| Diagnostic | Observation | What it shows |
|---|---|---|
| K/V projections in ViT-B/16 block 6, CIFAR-100 (Fig. 1, §6.1) | Median absolute normalized off-diagonal entries: 0.026 for frozen activations, 0.040 for IA3; LoRA cross-factor coupling: 0.84 | With matched placement, IA3 remains close to diagonal while LoRA factors exhibit strong coupling |
| Diagonal EWC on ImageNet-R (100), Table 3 | IA3: 65.21 → 72.02; LoRA: 44.01 → 52.77 ($A_T$, %) | The same penalty form improves both adapters; placement and estimator differences prevent attribution to geometry alone |
| Seq-IA3 interference on ImageNet-R (100), Table 5 | $I(s)<0$ for 91/98 earlier tasks; median $I(s)/D(s)$ −0.35, maximum +0.61 | Aggregate interference usually offsets the individual-update term, but not on every task |
| Fisher estimation across three long vision streams (Fig. 2, §6.3) | Best per-example $\lambda$: 100, 30, 30 (CIFAR-100, ImageNet-R, ImageNet-A); best batch-gradient values were about 1,000–10,000 | Within-batch cancellation changes the effective regularization scale; per-example estimation narrows the search on these streams |

The absolute normalized off-diagonal entry is the magnitude of the $ij$ matrix entry divided by the geometric mean of its corresponding diagonal entries. Cross-factor coupling divides the Frobenius norm of the cross-factor Fisher block by the geometric mean of the two within-factor block norms (Eq. 27). The two statistics, 0.84 and 0.040, are not directly comparable.

### Key Findings

- On all six vision streams, EWC-IA3 leads the compared continual learning methods in final average accuracy, but EWC-LoRA reports lower average forgetting on each stream. Forgetting measures a drop from the historical peak, not final accuracy, and cannot by itself measure how well new tasks were learned.
- EWC raises CLIP $A_T$ and lowers $F_T$ on all three streams; zero-shot gains depend on the stream. On CIFAR-100, $A_T$ is 0.29 percentage points below RAPF, while average zero-shot accuracy is much higher. This is not a clean sweep.
- Appendix A.3, Table 8 reports one small positive interference value on each CLIP stream. This is consistent with the authors' description of the values as negative or near zero, not with a claim that they are all nonpositive.

## Highlights & Insights

- Whether diagonal EWC is a good approximation depends on the coordinates and the data, not the size of the model. Inspecting the structure of the normalized Fisher at a few layers can reveal what is discarded more directly than increasing the penalty strength.
- Splitting cumulative displacement into individual and cross terms distinguishes changes that are too large from changes that repeatedly point in the same direction. Both may yield forgetting in learning curves, but they are not the same kind of parameter conflict.

## Limitations & Future Work

- The Fisher quadratic approximates old-task loss near a checkpoint; it provides no rigorous bound on long-range drift or classification accuracy. The signs observed for Seq-IA3 also offer no guarantee for individual tasks after regularization.
- LoRA in Table 3 uses K/V placement and a batch-gradient Fisher; IA3 uses wider placement and a per-example Fisher (Appendix C.3, §6.1). Matching both placement and estimation in sequential training would help isolate the effect of coordinate geometry.
- Evidence is limited to two ViT-B/16-based backbones and classification streams. The paper does not report a comparable Fisher analysis for CLIP's text tower or test autoregressive language tasks. Measuring channel coupling and long-horizon drift in language models would be a useful extension.

## Related Work & Insights

- **vs EWC-LoRA**: It estimates importance in the coordinates of the full weight update $BA$ rather than approximating the factors as independent. EWC-IA3 changes the parameterization and constrains the log scales directly. Appendix B, Table 9 reports 14,155,776 and 82,944 Fisher values, respectively, excluding class prototypes.
- **vs InfLoRA**: It reduces overwriting by constraining low-rank update subspaces across tasks. EWC-IA3 does not require separate subspaces; instead, it continues to approximate the importance of shared coordinates to older tasks.

## Rating

- Novelty: 4/5. Connects adapter geometry, forgetting decomposition, and the choice of regularization coordinates in a testable explanation.
- Experimental Thoroughness: 4/5. Includes long streams, zero-shot evaluation, and an estimator comparison, but lacks a more closely matched geometry comparison and language tasks.
- Writing Quality: 4/5. Derivations and diagnostics are easy to cross-reference, but empirical observations, loss approximations, and general guarantees could be distinguished more clearly.
- Value: 4/5. Offers reusable design and diagnostic tools for fixed-capacity continual adaptation.
