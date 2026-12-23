---
title: >-
  [Paper Note] UP-MOPD: Update Projection in Multi-Teacher On-Policy Distillation
description: >-
  [ICLR 2027][Model Compression][On-Policy Distillation] UP-MOPD projects AdamW's candidate parameter displacement onto the joint first-order non-increasing cone of active domains before commit, reaching 60.03 on medical-general consolidation and 32.67 on public math-code-IF benchmarks.
tags:
  - ICLR 2027
  - Model Compression
  - On-Policy Distillation
  - Multi-Teacher Distillation
  - Update Projection
date: 2026-12-19
content_hash: 97f8174c29ccc245
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/model_compression/up-mopd_update_projection_in_multi-teacher_on-policy_distillation/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/model_compression/up-mopd_update_projection_in_multi-teacher_on-policy_distillation/) for clean math rendering, diagrams, and cross-venue search.

# UP-MOPD: Update Projection in Multi-Teacher On-Policy Distillation

**Conference**: ICLR 2027  
**arXiv**: [2610.08398](https://arxiv.org/abs/2610.08398)  
**OpenReview**: [https://openreview.net/forum?id=LZxfSX1Oqu](https://openreview.net/forum?id=LZxfSX1Oqu)  
**Code**: [https://anonymous.4open.science/r/UP-MOPD/](https://anonymous.4open.science/r/UP-MOPD/)  
**Area**: Model Compression  
**Keywords**: On-Policy Distillation, Multi-Teacher Distillation, Update Projection, Optimizer Interference, Capability Consolidation  
**Web**: [https://en.papernotes.org/ICLR2027/model_compression/up-mopd_update_projection_in_multi-teacher_on-policy_distillation/](https://en.papernotes.org/ICLR2027/model_compression/up-mopd_update_projection_in_multi-teacher_on-policy_distillation/)  

## TL;DR
To resolve the mismatch in multi-teacher on-policy distillation (M-OPD) where AdamW's momentum, adaptive scaling, and weight decay turn conflict-free gradients into harmful parameter updates, UP-MOPD minimally projects violating candidate displacements before commit, achieving top aggregate scores in both medical-general (60.03) and public math-code-instruction (32.67) consolidation.

## Background & Motivation
Post-training large language models frequently yields specialized domain experts—such as mathematics, coding, instruction-following, or medical models—and consolidating them into a single general-purpose student is a central practical challenge. Multi-teacher on-policy distillation (M-OPD) offers a direct mechanism: the student generates its own trajectories while domain-routed teachers provide dense token-level supervision (as in MiMo-V2-Flash, GLM-5, and Open-MOPD). Existing M-OPD research focuses primarily on constructing teacher signals, privileged contexts, or balancing domain optimization budgets. Once routing and weights are fixed, however, all domain losses still share a single parameter vector and stateful optimizer, and cross-domain interference continues to erode general capabilities such as instruction following when absorbing specialist knowledge.

Classical multi-task optimization methods such as PCGrad, MGDA, and CAGrad mitigate interference by projecting or reweighting task gradients before the optimizer step. While gradient-level correction directly controls the parameter update under plain scalar-step SGD, it breaks down under AdamW: momentum, coordinate-wise adaptive preconditioning, and decoupled weight decay transform the mixed gradient non-linearly. The authors prove constructively that even when the negative mixed gradient is a strict descent direction for every domain in gradient space, positive diagonal preconditioning can produce a displacement that increases a domain's loss to first order—and conversely, gradient-level checks can falsely flag updates that become harmless after optimization.

Because capability retention depends on the actual displacement committed to the parameters rather than the raw input gradient, the intervention belongs at the optimizer output. **Core idea: allow the original mixed gradient to update AdamW's state and propose a candidate displacement, then apply the unique minimum Euclidean projection onto the joint first-order non-increasing cone of all active domains only when a violation occurs, verified in finite precision before commit.**

## Method

### Overall Architecture
UP-MOPD inserts a lightweight update-projection and verification layer between AdamW's step and the final parameter commit in M-OPD. On each multi-domain training step, standard backpropagation computes the mixed gradient so AdamW can update its moments and propose a candidate parameter displacement, while replaying the same logical batch yields individual gradients for all active domains. If the candidate satisfies every active domain's first-order non-increase constraint, it is committed unchanged; otherwise, a low-dimensional dual solver computes the closest feasible displacement, which is verified after finite-precision rounding while keeping the optimizer state produced by the original mixture.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Multi-Domain Logical Batch<br/>Student Rollout + Teacher Supervision"] --> B["Mixed Backprop & AdamW Step<br/>Candidate Displacement + New State"]
    A --> C["Same-Batch Domain Replay<br/>Per-Domain Active Gradients"]
    B --> D["Commit-Side Joint Update Projection<br/>Check First-Order Domain Effects"]
    C --> D
    D -->|All non-increasing| F["Optimizer State Retention &<br/>Finite-Precision Commit Verification"]
    D -->|Any violation| E["Domain-Dimensional Dual Solver<br/>Low-Dim QP Minimum Correction"]
    E --> F
    F --> G["Commit Final Displacement<br/>Keep Mixed-Gradient State"]
```

### Key Designs

**1. Commit-Side Joint Update Projection: Constraining AdamW's Actual Displacement**

Correcting the mixed gradient before AdamW (formulated as the GP-MOPD baseline) fails to guarantee a safe parameter update. Proposition 1 demonstrates this with a two-dimensional counterexample: given domain gradients $g_1=(2,-1)^\top$ and $g_2=(0,3)^\top$ with equal-weight mixture $g_0=(1,1)^\top$, the direction $-g_0$ strictly decreases both losses, yet applying the positive diagonal preconditioner $D=\operatorname{diag}(0.1,1)$ yields $g_1^\top(-Dg_0)=0.8>0$, harming domain 1 to first order. UP-MOPD therefore evaluates AdamW's full candidate displacement $\Delta\theta_0 = \theta_{t+1}^0 - \theta_t$—incorporating moments, adaptive scaling, weight decay, and shared clipping—via the first-order loss change $h_d(\Delta\theta)=g_d^\top\Delta\theta$, and projects violating candidates onto the joint feasible cone:

$$\Delta\theta^\star = \operatorname*{arg\,min}_{\Delta\theta \in \mathbb{R}^P} \frac{1}{2}\|\Delta\theta - \Delta\theta_0\|_2^2 \quad \text{s.t.} \quad G^\top \Delta\theta \le \mathbf{0}$$

where $G=[g_d]_{d\in\mathcal{A}_t}$ stacks the active domain gradients. Because the intersection of these half-spaces is a nonempty closed convex cone containing zero, the projection has a unique solution that leaves feasible candidates untouched and avoids the ordering artifacts of pairwise methods like PCGrad. It also satisfies the Pythagorean identity $\|\Delta\theta_0\|_2^2 = \|\Delta\theta^\star\|_2^2 + \|\Delta\theta_0 - \Delta\theta^\star\|_2^2$, ensuring non-expansive update norms and first-order non-increase on the mixed objective. Under scalar-step SGD, UP-MOPD is mathematically identical to GP-MOPD, isolating the optimizer transformation as the exact source of their divergence.

**2. Domain-Dimensional Dual Solver: Reducing Billion-Parameter Projection to Active Domain Count**

Solving a constrained quadratic program directly over $P$ model parameters is intractable at LLM scale. By Lagrangian stationarity, the optimal correction lies strictly in the span of the active domain gradients, $\Delta\theta^\star = \Delta\theta_0 - G\lambda^\star$, collapsing the primal problem into a $D_t$-dimensional dual QP where $D_t=|\mathcal{A}_t|$ is the number of active domains:

$$\lambda^\star = \operatorname*{arg\,min}_{\lambda \ge \mathbf{0}} \frac{1}{2}\lambda^\top K \lambda - \lambda^\top h, \qquad K = G^\top G,\; h = G^\top \Delta\theta_0$$

Since practical multi-teacher consolidation typically involves only 2 to 3 domains, the dual is small enough to solve via exact active-set enumeration (and can swap to a general nonnegative QP solver for larger domain counts). To avoid ill-conditioning across domains with disparate gradient norms, the solver normalizes each constraint normal by $\|g_d\|_2$ before rescaling $\lambda^\star$ back; even when $K$ is singular, the primal correction $G\lambda^\star$ remains unique. In distributed training, each parameter shard streams local inner products and all-reduces only $O(D_t^2)$ scalars, then reconstructs $\Delta\theta^\star$ locally without gathering full parameter vectors.

**3. Optimizer State Retention & Finite-Precision Commit Verification: Preventing Moment Drift and Rounding Rebounds**

Feeding projected gradients back into AdamW distorts its first- and second-moment statistics. UP-MOPD instead preserves the current-step optimizer state $\mathcal{M}_t$ computed from the original mixed gradient and only replaces the committed parameter displacement, obtained cleanly by differencing FP32 master weights before and after the optimizer call (making it compatible with fused kernels).

Because the projection is solved in FP64 but materialized into lower-precision storage (such as FP32 master parameters), rounding can push a boundary-tight solution back into violation. UP-MOPD re-checks $g_d^\top \widehat{\Delta\theta} \le 0$ on the realized displacement $\widehat{\Delta\theta}$. If rounding reintroduces a violation, it runs up to two bounded repair rounds using the same dual solver with an adaptive negative margin scaled to the rounding residual ($\gamma_r \in \{2, 4\}$). If repair fails or produces non-finite values, it falls back safely to a zero displacement while keeping the updated optimizer state, guaranteeing constraint satisfaction at verification precision.

### Loss & Training
UP-MOPD is agnostic to the underlying distillation loss as long as it is differentiable and domain-decomposable. The medical-general setting uses a clipped policy-ratio sampled-token objective (teacher-minus-student log-probability advantage with stop-gradient, response-mean normalized so $q_d=N_d/N$), whereas the public three-domain setting uses Open-MOPD's dense top-256 support token-mean objective. Single-domain steps follow a zero-overhead standard M-OPD fast path; multi-domain steps replay domain gradients under identical masks and stochastic states, verifying reconstruction consistency $e_{\mathrm{dec}}$ against the mixed gradient.

Both settings train for 1 epoch with a constant learning rate of $10^{-6}$, global gradient clipping disabled, no extra KL/entropy regularization, and projection threshold $\epsilon=0$. Medical-general consolidation runs in Megatron with Qwen3-4B-Instruct-2507 (22,564 mixed prompts, 1,410 steps, 16 prompts × 4 responses per step, AdamW $\beta=(0.9,0.98)$, weight decay 0.1). Public three-domain consolidation runs in verl with SmolLM3-3B MixSFT and frozen RL-Math, RL-Code, and RL-IF teachers (86,931 prompts, 679 steps, batch size 128, AdamW $\beta=(0.9,0.999)$, weight decay 0.01).

## Key Experimental Results

### Main Results
In medical-general consolidation (Qwen3-4B, averaged over the final three checkpoints), UP-MOPD attains the highest eight-metric mean at 60.03, matching the medical teacher on HealthBench-Hard (38.57 vs. 39.06) while outperforming vanilla M-OPD by +2.96 points on IFEval-loose and +2.66 points on PubMedQA.

| Method | HealthBench-Hard | MedMCQA | PubMedQA | MMLU-Med | GPQA | IFEval | AIME24 | AIME25 | Mean |
|------|------|------|------|------|------|------|------|------|------|
| Qwen3-4B Teacher | 6.38 | 57.26 | 76.60 | 78.32 | 42.42 | 86.88 | 54.00 | 43.33 | 55.65 |
| Medical Teacher | 39.06 | 59.07 | 70.00 | 80.09 | 57.68 | 73.38 | 47.33 | 42.00 | 58.58 |
| M-OPD | 38.73 | 59.77 | 71.67 | 79.54 | 47.81 | 77.94 | **53.78** | 43.78 | 59.13 |
| GP-MOPD | **38.79** | **59.80** | 73.00 | **79.85** | 48.28 | 78.93 | 52.89 | 40.44 | 59.00 |
| **UP-MOPD (Ours)** | 38.57 | 59.37 | **74.33** | 79.54 | **48.38** | **80.90** | 53.33 | **45.78** | **60.03** |

On the public three-domain benchmark (SmolLM3-3B under the Open-MOPD evaluation protocol across six tasks), UP-MOPD leads overall at 32.67 (+1.82 over Open-MOPD and +1.04 over GP-MOPD), achieves the best LiveCodeBench v5 (25.15) and Code average (23.15), and ties the specialist RL-IF teacher on IFEval (76.28).

| Method | AIME24 | AIME25 | Math Avg. | LCB5 | LCB6 | Code Avg. | IFEval | IFBench | IF Avg. | Total |
|------|------|------|------|------|------|------|------|------|------|------|
| MixSFT (Init Student) | 13.33 | 17.78 | 15.56 | 15.57 | 17.71 | 16.64 | 69.44 | 16.00 | 42.72 | 24.97 |
| ParamMerge-TA* | 21.93 | 22.76 | 22.34 | 21.74 | 23.14 | 22.44 | 71.53 | 21.67 | 46.60 | 30.46 |
| Naive M-OPD* | 20.92 | 21.60 | 21.26 | 17.53 | 20.99 | 19.26 | 68.61 | 18.67 | 43.64 | 28.05 |
| RouteOPD* (3 students) | 22.34 | 23.96 | 23.15 | 22.28 | 21.14 | 21.71 | 75.60 | **24.00** | **49.80** | 31.55 |
| Open-MOPD | 21.11 | 23.33 | 22.22 | 22.16 | 20.00 | 21.08 | 74.49 | **24.00** | 49.25 | 30.85 |
| GP-MOPD | 22.22 | **26.67** | 24.45 | 22.16 | **21.71** | 21.94 | 75.35 | 21.67 | 48.51 | 31.63 |
| **UP-MOPD (Ours)** | **26.67** | 24.44 | **25.56** | **25.15** | 21.14 | **23.15** | **76.28** | 22.33 | 49.31 | **32.67** |

(Note: rows marked `*` are quoted from Gao et al., 2026; single-domain RL-Math, RL-Code, and RL-IF teachers score 29.97, 26.89, and 27.58 overall, respectively.)

### Ablation Study
Controlled comparison of intervention points and conflict-handling strategies in the medical-general setting (same protocol as Table 1):

| Config | HealthBench-Hard | PubMedQA | GPQA | IFEval | AIME25 | 8-Metric Mean | Note |
|------|------|------|------|------|------|------|------|
| M-OPD | 38.73 | 71.67 | 47.81 | 77.94 | 43.78 | 59.13 | Baseline without clipping or projection |
| M-OPD + Grad. Clip | 38.31 | 73.47 | 48.35 | 73.20 | **45.78** | 59.04 | Global clipping drops IFEval by 4.74 pts |
| Reweighting w/ rejection | **39.11** | 73.27 | 45.25 | 76.77 | 44.89 | 59.02 | Searches mixture weights, skips infeasible |
| Reweighting w/o rejection | 38.16 | 72.87 | 47.44 | 78.99 | 45.11 | 59.56 | Picks minimum normalized violation if infeasible |
| Update Rejection | 38.68 | 73.87 | 45.99 | 80.77 | 44.67 | 59.15 | Skips violating updates, keeps optimizer state |
| GP-MOPD | 38.79 | 73.00 | 48.28 | 78.93 | 40.44 | 59.00 | Joint gradient projection before AdamW |
| **UP-MOPD (Full)** | 38.57 | **74.33** | **48.38** | **80.90** | **45.78** | **60.03** | Commit-side minimum Euclidean projection |

### Key Findings
- **Frequent disagreement between gradient and update checks**: Across 1,391 two-domain training steps, first-order checks on $-g_0$ and on AdamW's candidate $\Delta\theta_0$ disagree on **9.99%** of steps—**1.65%** pass the gradient check yet violate the update check, while **8.34%** fail the gradient check yet become feasible after optimization, directly explaining why UP-MOPD (60.03) outperforms GP-MOPD (59.00).
- **Projection preserves nearly all useful progress compared to rejection**: Offline projection of all 645 candidates cancelled by Update Rejection yields valid nonzero updates in 100% of cases, requiring a median relative correction of only **1.77%** (95th percentile 3.25%) while retaining a median **96.26%** (range 89.35%–100.14%) of the predicted medical loss decrease, driving the +0.88 mean gain over Update Rejection.
- **Gains stem primarily from retaining initial capabilities**: Of the 470/541 IFEval prompts passed by the initial student, M-OPD forgets 69.3 on average (retaining 400.7) whereas UP-MOPD forgets only 50.3 (retaining 419.7), with the largest instruction-level gains on exclusion (+14.29), syntax (+6.94), and template (+4.29) constraints and multi-constraint prompts.
- **Moderate, predictable runtime overhead**: On 8 NVIDIA H200 GPUs, UP-MOPD averages 94.76±10.08 s per logged step versus 66.55±6.58 s for M-OPD (**1.42×**; actor training rises from 11.57 s to 39.69 s), matching GP-MOPD (92.94 s) and Update Rejection (92.58 s) because domain-gradient replay dominates the added cost.

## Highlights & Insights
- **Pinpointing the optimizer-induced gradient-update gap**: Rather than proposing another gradient-space heuristic, the paper proves with a crisp diagonal-preconditioning counterexample and 9.99% trajectory disagreement that adaptive optimizers decouple gradient feasibility from update feasibility, shifting the intervention cleanly to commit time.
- **Scalable dual reduction paired with numerical rigor**: Collapsing a billion-parameter cone projection into a $D_t \times D_t$ dual QP with $O(D_t^2)$ scalar communication—and closing the loop with FP64-to-FP32 rounding verification, two-round adaptive-margin repair, and a zero-displacement fallback—makes the method immediately deployable in distributed LLM training.
- **Broad transferability across multi-objective post-training**: Any training pipeline with a shared stateful optimizer and domain-decomposable losses (e.g., multi-objective RLHF/GRPO, continual instruction tuning, or multimodal consolidation) can adopt this "keep mixed-gradient state + project commit-side displacement" pattern directly.

## Limitations & Future Work
- **Scaling to many teachers**: Experiments evaluate only two- and three-teacher settings. Because each active domain requires a gradient replay pass and tightens the intersection of half-spaces, scaling to dozens of teachers raises both compute overhead and the risk of overly constrained step sizes or frequent zero-update fallbacks.
- **Local first-order scope and statistical power**: The constraints guarantee current-batch first-order non-increase rather than finite-step monotonicity or long-term anti-forgetting guarantees. Furthermore, in paired testing at the middle late-training checkpoint, none of the eight individual benchmark differences remained statistically significant after Benjamini–Hochberg correction (e.g., IFEval +3.14, adjusted $p=0.1454$), warranting multi-seed validation.
- **Promising extensions**: Future work could reduce replay cost via step subsampling or layer-wise approximations, or replace the Euclidean projection metric with a preconditioner-aware weighted norm $M$ (sketched in Appendix C.4) to better align with adaptive optimizer geometry.

## Related Work & Insights
- **vs PCGrad / MGDA / CAGrad**: Classical multi-task gradient surgery modifies gradients prior to optimization, which works for SGD but cannot prevent AdamW's moments and diagonal scaling from reintroducing domain harm; UP-MOPD moves joint projection to the optimizer output and outperforms matched gradient-space projection (GP-MOPD) across both benchmarks.
- **vs Open-MOPD / MiMo-V2-Flash**: Prior M-OPD studies address teacher routing, token supervision, or effective optimization-budget imbalance across domains; UP-MOPD is orthogonal and operates after gradient aggregation, adding +1.82 total points directly on top of Open-MOPD's protocol.
- **vs GEM / A-GEM**: Continual-learning projection methods rely on episodic replay buffers to construct reference-gradient constraints; UP-MOPD builds instantaneous half-spaces from the active domains in the current logical batch with zero extra memory buffer.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Clearly exposes the AdamW gradient-vs-update feasibility gap in M-OPD and resolves it with a clean commit-side joint projection.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Covers medical-general and public three-domain consolidation across two model families/frameworks with strong ablations and statistical reporting, though limited to single runs and 2–3 teachers.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp theoretical counterexample, dual derivation, distributed/finite-precision engineering details, and candid discussion of limitations.
- Value: ⭐⭐⭐⭐☆ Orthogonal to existing M-OPD pipelines and readily usable for practical multi-domain LLM capability consolidation.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Do We Really Need KL Divergence for On-Policy Distillation of Large Language Models?](do_we_really_need_kl_divergence_for_on-policy_distillation_of_large_language_mod.md)
- [\[ICLR 2027\] From Gradients to Capabilities: Understanding Multi-Teacher On-Policy Distillation](from_gradients_to_capabilities_understanding_multi-teacher_on-policy_distillatio.md)
- [\[ICLR 2027\] ReCal: Calibrating Structured Pruning for On-Policy Distillation Recovery](recal_calibrating_structured_pruning_for_on-policy_distillation_recovery.md)
- [\[ECCV 2024\] UNIC: Universal Classification Models via Multi-teacher Distillation](../../ECCV2024/model_compression/unic_universal_classification_models_via_multi-teacher_distillation.md)
- [\[NeurIPS 2026\] Your Teacher Can’t Help You Here: Combating Supervision Fidelity Decay in On-Policy Distillation](../../NeurIPS2026/model_compression/your_teacher_cant_help_you_here_combating_supervision_fidelity_decay_in_on-polic.md)

</div>

<!-- RELATED:END -->
