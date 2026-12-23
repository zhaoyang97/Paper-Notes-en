---
title: >-
  [Paper Note] Frozen Cores Need Task Signal: Fisher-Whitened Cross-Covariance for Parameter-Efficient Adaptation
distinctions: [Oral]
description: >-
  [EMNLP 2026][Reasoning][Parameter-Efficient Fine-Tuning] Addressing the challenge that low-rank adaptation methods obscure initial subspace quality due to movable factors, FCCA estimates signed input-error cross-covariance and diagonal Fisher moments during calibration, truncates singular directions in the local Fisher metric, and applies thin QR to construct rigid orthonormal bases, allowing fine-tuning of only an $r \times r$ core with 36.9K parameters (roughly $200\times$…
tags:
  - "EMNLP 2026"
  - "Reasoning"
  - "Parameter-Efficient Fine-Tuning"
  - "Low-Rank Adaptation"
  - "Fisher Whitening"
  - "Frozen Subspace"
  - "Cross-Covariance"
date: 2026-11-10
content_hash: f4b479234ab4e94d
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/EMNLP2026/llm_reasoning/frozen_cores_need_task_signal_fisher_whitened_cross_covariance_for_parameter_efficient_adaptation_1538/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/EMNLP2026/llm_reasoning/frozen_cores_need_task_signal_fisher_whitened_cross_covariance_for_parameter_efficient_adaptation_1538/) for clean math rendering, diagrams, and cross-venue search.

# Frozen Cores Need Task Signal: Fisher-Whitened Cross-Covariance for Parameter-Efficient Adaptation

**Conference**: EMNLP 2026  
**Paper**: [ACL Anthology](https://aclanthology.org/2026.emnlp-main.1538/)  
**Area**: LLM Reasoning  
**Keywords**: Parameter-Efficient Fine-Tuning, Low-Rank Adaptation, Fisher Whitening, Frozen Subspace, Cross-Covariance  
**Web**: [https://en.papernotes.org/EMNLP2026/llm_reasoning/frozen_cores_need_task_signal_fisher_whitened_cross_covariance_for_parameter_efficient_adaptation_1538/](https://en.papernotes.org/EMNLP2026/llm_reasoning/frozen_cores_need_task_signal_fisher_whitened_cross_covariance_for_parameter_efficient_adaptation_1538/)  

## TL;DR
Addressing the challenge that low-rank adaptation methods obscure initial subspace quality due to movable factors, FCCA estimates signed input-error cross-covariance and diagonal Fisher moments during calibration, truncates singular directions in the local Fisher metric, and applies thin QR to construct rigid orthonormal bases, allowing fine-tuning of only an $r \times r$ core with 36.9K parameters (roughly $200\times$ fewer than LoRA) while matching full trainable adapter accuracy.

## Background & Motivation
In parameter-efficient fine-tuning (PEFT) of large language models, the standard formulation has long framed efficiency primarily as a parameter-count problem—how to freeze the pretrained backbone and update as few parameter values as possible. Widely adopted paradigms like LoRA, DoRA, and AdaLoRA focus almost exclusively on restricting the number of trainable parameters via low-rank factorizations. However, under an extremely severe budget on trainable state and optimizer memory, the geometric locations where these trainable coefficients act within the parameter space become just as consequential as their total count. A small handful of coefficients positioned inside a task-relevant update span can produce robust task adaptation; conversely, identical coefficients placed in directions inherited blindly from pretraining, isotropic random initialization, or poorly scaled gradients remain largely inert throughout training.

Conventional low-rank adapters systematically obscure this critical distinction between subspace selection and coordinate optimization. In standard LoRA, two trainable low-rank factors jointly parameterize the update: they must simultaneously discover an effective subspace through gradient descent and optimize the projection coefficients within that moving span. Consequently, end-task evaluation conflates the intrinsic quality of the initial subspace with the optimizer's capacity to rotate away from a suboptimal starting span. When training data is scarce, training steps are limited, or optimizer state memory (such as Adam momentums) and communication bandwidth are strictly capped, this rotational repair mechanism cannot function effectively. Existing attempts to pre-select adapter subspaces fall into clear empirical failure modes: weight-spectrum approaches (e.g., LoRA-XS, MiLoRA) rely entirely on the base model's static singular vectors and remain completely blind to downstream task objectives; activation-variance (EVA) or marginal Fisher methods (FiLoRA) observe the calibration data distribution but discard the crucial signed pairing between specific input activations and the backpropagated errors they induce; and raw gradient factorizations (RawGrad) truncate in standard Euclidean space, where high-variance input dimensions dominate even if moving along them is locally expensive under the loss curvature.

The key to resolving this conflation is frozen-core adaptation, an evaluation and adaptation protocol that freezes the left and right projection bases entirely, optimizing only a central square core matrix and thereby exposing the true quality of the selected span without confounding rotational dynamics. The central insight is that a superior frozen subspace must preserve the signed input-error task coupling while imposing the rank constraint in the natural geometry of the loss landscape rather than in raw parameter coordinates, followed by a coordinate reparameterization that presents the span in an easily optimizable condition. **Core idea: propose FCCA (Fisher-Whitened Cross-Covariance Adaptation), which computes the signed cross-covariance alongside diagonal Fisher second moments during a lightweight calibration pass, performs rank-r truncation in the two-sided Fisher-whitened metric, maps the retained directions back, and applies thin QR decomposition to yield rigid orthonormal bases where only a tiny $r \times r$ core is fine-tuned.**

## Method

### Overall Architecture
FCCA consists of three tightly coupled operational stages: offline calibration of joint task statistics, local geometric subspace selection via Fisher-whitened SVD followed by thin QR reparameterization, and online lightweight core optimization. For any pretrained linear layer weight $W \in \mathbb{R}^{m \times n}$, a hooked forward-backward calibration pass over a small task-matched batch computes the uncentered signed cross-covariance matrix together with input-side and output-side diagonal second moments. Two-sided Fisher whitening transforms the empirical gradient into natural coordinates where a truncated rank-$r$ SVD is executed. The resulting singular directions are projected back to parameter coordinates and orthonormalized via thin QR decomposition to eliminate severe anisotropy. During downstream fine-tuning, the adapted forward projection is $y = (W + s P R Q^\top)x$, where left basis $P \in \mathbb{R}^{m \times r}$ and right basis $Q \in \mathbb{R}^{n \times r}$ remain completely frozen, and only the central core $R \in \mathbb{R}^{r \times r}$ is updated from zero initialization.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Calibration Input and Forward/Backward Pass"] --> B["Signed Cross-Covariance and Diagonal Fisher Estimation<br/>Accumulate G = E[δxᵀ] and Diagonal Moments A, D"]
    B --> C["Fisher-Whitened Truncation in Local Metric<br/>Compute Rank-r SVD on G̃ = D⁻¹/² G A⁻¹/²"]
    C --> D["Inverse Mapping and Thin QR Orthonormalization<br/>Eliminate Anisotropy to Produce Rigid Bases P and Q"]
    D --> E["Frozen-Core Adaptation with Lightweight Core Optimization<br/>Freeze P and Q, Optimize Only r × r Core Matrix R"]
```

### Key Designs

**1. Signed Cross-Covariance and Diagonal Fisher Estimation: capturing signed task signal alongside loss curvature without memory explosion**

Prior static-basis methods either ignore the task loss entirely or examine input activations and backpropagated errors independently. For input activations $x \in \mathbb{R}^n$ and backpropagated output errors $\delta = \frac{\partial \mathcal{L}}{\partial y} \in \mathbb{R}^m$, FCCA explicitly accumulates the uncentered cross moment $G = \mathbb{E}[\delta x^\top] = \nabla_W \mathcal{L}$ over calibration samples. Because fitting full $n \times n$ and $m \times m$ covariance matrices would severely overfit on small calibration sets and overwhelm host RAM, FCCA introduces diagonal second-moment estimators:
$$a = \mathbb{E}[x \odot x], \quad d = \mathbb{E}[\delta \odot \delta]$$
forming damped diagonal scalers $A = \text{diag}(a) + \epsilon I \in \mathbb{R}^{n \times n}$ and $D = \text{diag}(d) + \epsilon I \in \mathbb{R}^{m \times m}$. This retains the exact signed vector alignment indicating which input features generate which directional loss gradients, while providing computationally lightweight local curvature scales for both sides of the linear map.

**2. Fisher-Whitened Truncation in Local Metric: preventing high-variance coordinates from dominating locally expensive directions**

Directly applying SVD to raw gradient matrix $G$ (as in the RawGrad control) is fundamentally flawed because Euclidean truncation assumes an isotropic parameter space: coordinates with large activation variance dominate the leading singular vectors even when moving along them incurs high second-order loss penalties. To formalize optimal subspace selection, FCCA solves the rank-constrained local surrogate objective:
$$\min_{\text{rank}(\Delta W) \le r} \langle G, \Delta W \rangle + \frac{1}{2\eta} \|D^{1/2} \Delta W A^{1/2}\|_F^2$$
Defining the Fisher-whitened gradient $\tilde{G} = D^{-1/2} G A^{-1/2}$ and substituting $Z = D^{1/2} \Delta W A^{1/2}$, the objective maps into an exact low-rank approximation problem under the unit Frobenius norm. By the Eckart-Young-Mirsky theorem, the closed-form minimizer is $\Delta W^* = -\eta D^{-1/2} [\tilde{G}]_r A^{-1/2}$, where $[\tilde{G}]_r$ is the standard rank-$r$ SVD truncation of $\tilde{G}$. Computing $\tilde{G} = U \Sigma V^\top$ yields raw directional bases:
$$P_0 = D^{-1/2} U_r, \quad Q_0 = A^{-1/2} V_r$$
Performing whitening *prior* to truncation is mathematically essential: whitening after Euclidean truncation could only rescale already selected vectors, but could never recover critical task directions prematurely discarded by an unscaled SVD.

**3. Inverse Mapping and Thin QR Orthonormalization: rectifying ill-conditioned core coordinates to ensure optimization stability**

While $P_0$ and $Q_0$ define the analytically optimal rank-$r$ subspace, the inverse diagonal scalers $D^{-1/2}$ and $A^{-1/2}$ introduce severe column-wise anisotropy, with coordinate scales spanning multiple orders of magnitude. Directly optimizing $P_0 R Q_0^\top$ under a shared learning rate causes standard first-order optimizers (like AdamW) to diverge immediately. FCCA resolves this by computing thin QR factorizations:
$$P_0 = P T_P, \quad Q_0 = Q T_Q$$
where $P \in \mathbb{R}^{m \times r}$ and $Q \in \mathbb{R}^{n \times r}$ form strictly orthonormal matrix bases, and $T_P, T_Q \in \mathbb{R}^{r \times r}$ are non-singular upper-triangular factors. Because the linear span satisfies $\{P_0 Z Q_0^\top : Z \in \mathbb{R}^{r \times r}\} = \{P R Q^\top : R \in \mathbb{R}^{r \times r}\}$ via the invertible transformation $R = T_P Z T_Q^\top$, thin QR alters only the optimization coordinate system without discarding any representable update capacity, while preserving function identity at zero initialization ($R = 0 \iff Z = 0$).

**4. Frozen-Core Adaptation with Lightweight Core Optimization: eliminating factor rotation overhead to drastically reduce trainable states**

During downstream adaptation, bases $P$ and $Q$ remain strictly frozen, and only the central matrix $R \in \mathbb{R}^{r \times r}$ is updated. At the zero core initialization, the gradient with respect to the core is $\nabla_R \mathcal{L} = s P^\top G Q$. Consequently, the projected gradient norm $\|P^\top G Q\|_F$ serves as an observable proxy for basis quality, completely decoupling span selection from post-initialization parameter drift. Across $L$ target weight matrices, the total trainable parameter count is strictly $L r^2$, entirely independent of backbone hidden dimensions $m$ and $n$. For Qwen2.5-3B across all attention projections ($q, k, v, o$, where $L = 144$) at rank $r = 16$, FCCA requires only $144 \times 16^2 = 36,864$ trainable parameters—a $200\times$ reduction compared to standard movable adapters requiring $r(m+n) \approx 7.37\text{M}$ values, with proportional memory savings in Adam optimizer momentums.

### Loss & Training
Fine-tuning optimizes standard task loss over the parameterized forward map $W + s P R Q^\top$ with fixed adapter scale $s$. Core matrix $R$ is initialized to zero, guaranteeing that the model starts exactly from its pretrained state. Optimization utilizes AdamW in bf16 precision with effective batch size 8 (per-device batch size 1 with gradient accumulation 8). FCCA fixes the learning rate at $5 \times 10^{-3}$ and tunes only warmup ratio $\in \{0.03, 0.1\}$ and calibration size $\in \{128, 256\}$ on validation data. Matched-budget baselines are evaluated with a learning rate grid over $\{2, 5\} \times 10^{-3}$ at fixed 0.1 warmup, ensuring fair baseline tuning.

## Key Experimental Results

### Main Results
On Qwen2.5-3B-Instruct, all frozen-core methods are constrained to rank $r = 16$ across all $q, k, v, o$ projections ($16^2 = 256$ parameters per matrix, totaling 36,864 parameters). Evaluations span 11 diverse NLP benchmarks across 3 seeds (42, 43, 44), covering arithmetic reasoning (SVAMP, GSM8K), language understanding (GLUE: SST-2, QNLI, CoLA, RTE, MRPC), and commonsense reasoning/QA (ARC-Challenge, OpenBookQA, HellaSwag, WinoGrande).

| Model / Method | Trainable Params | Math Mean (2 tasks) | GLUE Mean (5 tasks) | Reasoning/QA (4 tasks) | 11-Task Macro Mean |
|---|---|---|---|---|---|
| **Qwen2.5-3B-Instruct** | | | | | |
| FCCA (Ours) | **36.9K** | **73.9** | **89.6** | **79.4** | **83.0** |
| RawGrad (Unwhitened SVD) | 36.9K | 70.8 | 86.8 | 69.9 | 78.3 |
| FiLoRA-core (Marginal Fisher) | 36.9K | 73.1 | 86.9 | 71.7 | 79.5 |
| MiLoRA-core (Minor Spectrum) | 36.9K | 68.2 | 87.5 | 77.0 | 80.4 |
| LoRA-XS-core (Major Spectrum)| 36.9K | 67.5 | 87.1 | 78.1 | 80.7 |
| VeRA-core (Random Frozen) | 36.9K | 71.0 | 85.0 | 77.8 | 80.3 |
| EVA-core (Activation Variance) | 36.9K | 73.4 | 87.0 | 73.1 | 79.9 |
| Random-core (Random Orthonormal)| 36.9K | 69.1 | 85.7 | 76.5 | 79.7 |
| *Movable Factor References* | | | | | |
| LoRA (Trainable Bases) | 7.37M | 73.3 | 89.4 | 80.7 | 83.3 |
| DoRA (Trainable Bases) | 7.54M | 73.2 | 89.4 | 80.6 | 83.2 |
| PiSSA (Weight-SVD Init) | 7.37M | 64.4 | 88.6 | 77.9 | 80.4 |

Across model scales, FCCA ranks first among all matched-budget constructors on Qwen2.5-1.5B (77.2 vs. EVA-core 76.7), Qwen2.5-3B (83.0 vs. LoRA-XS-core 80.7), and Qwen2.5-7B (87.5 vs. EVA-core 86.7). On Llama-3.2-1B, FCCA attains a 68.1 mean, essentially tied with the best baseline (EVA-core at 68.2), while beating its unwhitened counterpart RawGrad on 8 out of 11 tasks.

### Ablation Study
Systematic controlled interventions on Qwen2.5-3B isolate the impact of whitening dimensions, coordinate conditioning, curvature estimators, and rank budgets:

| Intervention / Setting | SVAMP (Math) | ARC-C (QA) | GSM8K (Math) | Empirical Implication / Description |
|---|---|---|---|---|
| **Whitening Dimensions (Table 16/17)** | | | | |
| None: SVD(G) (RawGrad) | 73.4 | 74.7 | 66.7 | Euclidean truncation discards locally efficient directions |
| Input only: $G A^{-1/2}$ | 76.7 | **83.2** | - | Whitening inputs yields major recovery |
| Output only: $D^{-1/2} G$ | 76.7 | 80.7 | - | Whitening backprop errors delivers consistent gains |
| Both sides (FCCA): $D^{-1/2} G A^{-1/2}$ | **79.7** | 83.1 | **68.1** | Two-sided whitening provides the strongest default |
| **Coordinate Conditioning (Table 6/21)** | | | | |
| w/ Thin QR (Orthonormal Bases) | **79.7** | **83.1** | **69.3** | Stable conditioning under standard core optimizer |
| w/o QR (Raw Scaled Bases) | div. (0.0) | 22.9 | div. (0.0) | Severe anisotropy causes immediate loss divergence |
| w/o QR + Extensive LR Search | 0.0 | 22.7 | 0.0 | Retuning LR down to $5 \times 10^{-4}$ fails to rescue |
| **Curvature Estimator Form (Table 6)** | | | | |
| Diagonal Moments ($a, d$) | **79.7** | **83.1** | **69.3** | Robust and well-conditioned under small calibration size |
| Full Dense K-FAC ($m \times m, n \times n$) | 71.0 | 82.7 | 67.6 | Overfits and degrades due to finite calibration samples |
| **Rank & Subspace Allocation (Table 6)** | | | | |
| Rank $r = 8$ (all $q,k,v,o$) | 73.9 | **84.1** | 67.1 | Robust against tail noise; ARC-C peaks here |
| Rank $r = 16$ (Default setting) | **79.7** | 83.1 | **67.3** | Optimal capacity-noise trade-off across benchmarks |
| Rank $r = 32$ | 74.9 | 81.3 | 63.4 | Admits noisy tail directions from limited calibration |
| Rank $r = 64$ | 70.6 | 69.8 | 56.7 | Parameter explosion ($r^2=4096$) leads to severe degradation |

### Key Findings
- **Fisher whitening fundamentally alters which directions survive truncation**: Two-sided whitening yields massive performance jumps of +2.7 to +17.2 points over unwhitened SVD on mechanism tasks (e.g., WinoGrande jumps +17.2, RTE +16.5). Because RawGrad uses the exact same signed cross moment $G$, this margin purely validates imposing rank constraints in the natural curvature metric.
- **Thin QR is mandatory for optimization stability**: Without QR orthonormalization, the raw inverse-whitened bases exhibit extreme numerical ill-conditioning. Optimizers diverge to infinite loss on SVAMP and GSM8K regardless of learning rate adjustments, and ARC-C collapses to 22.9 (near 25% random guessing). QR transforms coordinates into an isotropic frame without altering representable function expressivity.
- **Accuracy saturates before full subspace convergence**: Varying calibration size from 64 to 512 examples causes basis principal-angle cosines to steadily increase from 0.89 to 1.00, yet downstream task accuracy plateaus around 128–256 examples. However, out-of-domain calibration causes severe drops (calibrating SVAMP with SST-2 degrades score by 7.1 points), demonstrating that representative task alignment is far more vital than raw sample volume.
- **Breadth across attention projections outperforms excessive rank expansion**: Scaling rank beyond $r=16$ degrades accuracy across math and QA benchmarks as finite-sample tail noise enters the subspace and $r^2$ core parameters overfit. Distributing rank $r=16$ across all four attention projections ($q, k, v, o$) is far superior to allocating larger rank to fewer projections ($q, v$).

## Highlights & Insights
- **Causal isolation of subspace quality**: By introducing the frozen-core protocol, the paper decouples initial subspace selection from optimizer trajectory repair, turning initial geometric quality into a directly observable, measurable metric.
- **The mathematical indispensability of "whiten-then-truncate"**: The paper provides a rigorous theoretical and empirical demonstration that whitening must precede low-rank truncation; post-truncation normalization can never resurrect critical task directions discarded by Euclidean SVD.
- **Matching movable low-rank expressivity with 200x fewer parameters**: FCCA achieves 83.0 macro accuracy on Qwen2.5-3B with only 36.9K trainable parameters, trailing LoRA (83.3) by merely 0.32 points while outperforming LoRA on 4 out of 11 tasks, proving that fixed high-quality subspaces can capture nearly the entire adaptation benefit.

## Limitations & Future Work
- **Static basis storage vs. merged deployment trade-off**: Although trainable and optimizer state is slashed by $200\times$, unmerged multi-task deployment still requires storing $r(m+n)$ static basis values per task; merged deployment eliminates this adapter overhead but requires saving a full copy of the backbone weights.
- **Calibration backward-pass overhead**: Accumulating $G = \mathbb{E}[\delta x^\top]$ requires an explicit backpropagation pass across all target layers, and maintaining uncentered cross moments across large matrix dimensions temporarily stresses host CPU memory.
- **Benchmark scope restricted to short-context evaluation**: Empirical validation relies on exact-match math generation and conditional log-likelihood classification; complex open-ended dialogue, long-form creative generation, and code synthesis remain to be evaluated.

## Related Work & Insights
- **vs. LoRA / DoRA**: Standard LoRA updates movable bases requiring $r(m+n)$ parameters and substantial Adam state; FCCA freezes both bases, training only an $r \times r$ core ($r^2$ parameters), recovering over 99% of LoRA's accuracy while using $200\times$ fewer trainable weights.
- **vs. LoRA-XS / MiLoRA**: These methods freeze bases derived from pretrained weight SVD (major or minor components), which are entirely task-agnostic; FCCA incorporates downstream task gradients, outperforming LoRA-XS by 2.3 points on Qwen2.5-3B.
- **vs. EVA / FiLoRA**: EVA relies solely on input activation variance and FiLoRA selects marginal curvature eigenspaces independently, losing the signed input-error pairing; FCCA preserves the joint signed interaction $G = \mathbb{E}[\delta x^\top]$ and normalizes it with Fisher moments prior to truncation.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ [Rigorous formulation of rank-constrained Fisher optimization paired with the frozen-core diagnostic framework]
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ [11 tasks, 4 model scales, 8 matched-budget constructors, extensive ablations across whitening, QR, rank, and curvature]
- Writing Quality: ⭐⭐⭐⭐⭐ [Exceptionally cohesive narrative, precise mathematical derivations, and transparent discussion of negative controls]
- Value: ⭐⭐⭐⭐⭐ [Provides foundational geometric insights for extreme parameter-efficient adaptation, multi-task storage, and adapter initialization]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[EMNLP 2026\] JARVISGUI: Towards Cross-Device GUI Agents with Dynamic Task Composition](jarvisgui_towards_cross-device_gui_agents_with_dynamic_task_composition.md)
- [\[ICLR 2026\] PERK: Long-Context Reasoning as Parameter-Efficient Test-Time Learning](../../ICLR2026/llm_reasoning/perk_long-context_reasoning_as_parameter-efficient_test-time_learning.md)

</div>

<!-- RELATED:END -->
