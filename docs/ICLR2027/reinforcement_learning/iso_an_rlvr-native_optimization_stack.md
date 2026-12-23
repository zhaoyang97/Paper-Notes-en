---
title: >-
  [Paper Note] ISO: An RLVR-Native Optimization Stack
description: >-
  [ICLR 2027][Reinforcement Learning][RLVR] Validates spectral inheritance in RLVR and introduces ISO, a fixed-spectrum optimization stack unifying data-free specialist merging (ISO-Merger) and online frame-space RLVR training (ISO-Optimizer).
tags:
  - ICLR 2027
  - Reinforcement Learning
  - RLVR
  - Isospectral Optimization
  - Model Merging
date: 2026-12-19
content_hash: a059be5f584dcbad
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/reinforcement_learning/iso_an_rlvr-native_optimization_stack/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/reinforcement_learning/iso_an_rlvr-native_optimization_stack/) for clean math rendering, diagrams, and cross-venue search.

# ISO: An RLVR-Native Optimization Stack

**Conference**: ICLR 2027  
**arXiv**: [2607.19331](https://arxiv.org/abs/2607.19331)  
**OpenReview**: [https://openreview.net/forum?id=7TlYUWak6o](https://openreview.net/forum?id=7TlYUWak6o)  
**Area**: Reinforcement Learning  
**Keywords**: RLVR, Isospectral Optimization, Stiefel Manifold, Model Merging, Optimizer Design  
**Web**: [https://en.papernotes.org/ICLR2027/reinforcement_learning/iso_an_rlvr-native_optimization_stack/](https://en.papernotes.org/ICLR2027/reinforcement_learning/iso_an_rlvr-native_optimization_stack/)  

## TL;DR
This paper functionally validates spectral inheritance in RLVR—showing that base weight singular spectra can be reused while new capabilities are acquired by adapting both singular frames—and operationalizes it as Isospectral Optimization (ISO), a unified stack comprising a data-free specialist merger (ISO-Merger) and an online fixed-spectrum optimizer (ISO-Optimizer) that improves math, coding, and merging benchmarks while reaching AdamW's 400-update accuracy on Qwen3-4B-Base in 1.5x fewer updates and 34% less wall-clock time.

## Background & Motivation
Reinforcement learning with verifiable rewards (RLVR) has emerged as a primary scaling axis for reasoning models, yet most recent breakthroughs target environments, objectives, and distributed systems while leaving the optimization layer largely inherited from pretraining (e.g., weight-space AdamW or Muon). Pretraining relies on dense token-level supervision, whereas RLVR adapts an already capable policy using comparatively sparse outcome-level rewards. Prior analyses observed that RLVR updates in Euclidean weight space are sparse, off-principal, and exhibit limited spectral drift, but they stopped short of establishing a coordinate system that explicitly separates what RLVR reuses from what it changes.

The authors begin by quantifying near-isospectrality and calibrating it against ambient dimensionality. Although unconstrained RLVR checkpoints stay remarkably close to the fixed-spectrum family of their base weights—for example, a 3,000+ update reasoning run from DeepSeek-R1-Distill-Qwen-1.5B exhibits a pooled relative spectral residual of just 3%, versus roughly 32% for the preceding SFT stage—the dimension-normalized first-order spectrum-changing energy $\kappa_{\mathrm{spec}}$ remains order-one under RLVR (1.02–1.35, matching an isotropic reference, compared with 89–1364 for SFT). Small spectral drift alone therefore does not prove an implicit optimization preference for suppressing spectral change; the decisive question is functional: are the remaining spectral changes needed at all? Through two complementary interventions (restoring base spectra post-training preserves most RLVR gains; freezing base spectra while training only the singular frames outperforms weight-space AdamW, whereas spectrum-only training barely improves) and a two-stage embodied vision-language-action RL diagnostic (spatial reasoning followed by embodied manipulation, where freezing either or both incoming singular subspaces leaves 42%–87% of the update unexplained versus 1.8% when keeping the spectrum fixed and adapting both frames), the paper establishes spectral inheritance and two-sided frame adaptability.

Turning this empirical regularity into a constructive inductive bias yields the paper's unifying design principle. **Core idea: inherit the base model's singular-value spectrum and optimize both singular frames within the fixed-spectrum family, operationalized as Isospectral Optimization (ISO) across both offline checkpoint-only expert merging (ISO-Merger) and online RLVR training (ISO-Optimizer).**

## Method

### Overall Architecture
ISO is built around a shared fixed-spectrum parameterization for every 2D weight matrix $W_0 = U_0 \Sigma_0 V_0^\top$ (thin SVD with $q = \min\{d_{\mathrm{out}}, d_{\mathrm{in}}\}$), constraining post-trained weights to the base fixed-spectrum family $\mathcal{F}(W_0) = \{U \Sigma_0 V^\top : U \in \mathrm{St}(d_{\mathrm{out}}, q),\, V \in \mathrm{St}(d_{\mathrm{in}}, q)\}$. Both offline and online paths operate directly in $(U, V)$ frame coordinates: offline, ISO-Merger projects shared-base RL experts' frame displacements onto the base Stiefel tangent spaces, masks unstable trailing modes, solves for retention-aware combination weights via linearized proxies, and retracts back to $\mathcal{F}(W_0)$; online, ISO-Optimizer maps weight gradients to left and right factor gradients, applies standard optimizers such as AdamW or Muon to $(U, V)$ with separate optimizer states, and restores column orthonormality via polar retraction.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400, 'subGraphTitleMargin': {'top': 8, 'bottom': 16}}}}%%
flowchart TD
    Base["Base Weight W0<br/>Thin SVD into U0 Σ0 V0⊤"] --> Param["Fixed-Spectrum Two-Sided Frame Parameterization<br/>Freeze Σ0, adapt U and V on Stiefel manifolds"]

    subgraph Offline ["Offline Path: ISO-Merger (Data-Free Expert Composition)"]
        direction TB
        Exp["Shared-Base RL Experts {Wi}"] --> Proj["Sign Alignment + Stiefel Tangent Projection<br/>and Trailing-Mode Masking"]
        Proj --> Ret["Retention-Aware Composition<br/>Solve Gram system on linearized proxies for c*"]
        Ret --> RecOff["Polar Retraction & Fixed-Spectrum Reconstruction<br/>W* = U* Σ0 V*⊤"]
    end

    subgraph Online ["Online Path: ISO-Optimizer (Online RLVR Training)"]
        direction TB
        Grad["RLVR Loss Weight Gradient GW"] --> FacGrad["Factor Gradient Mapping<br/>GU = GW V Σ0, GV = GW⊤ U Σ0"]
        FacGrad --> OptStep["Frame-Space Base Optimizer Update<br/>AdamW / Muon with separate states for U and V"]
        OptStep --> RecOn["FP64 Polar Retraction & Weight Reconstruction<br/>W+ = U+ Σ0 (V+)⊤"]
    end

    Param -->|Offline merging| Exp
    Param -->|Online training| Grad
```

### Key Designs

**1. Fixed-Spectrum Two-Sided Frame Parameterization: Separating Reusable Spectra from Adaptable Directions**

Standard Euclidean optimization treats matrix entries as unstructured coordinates and allows updates to distort the singular spectrum, even though the paper's interventions demonstrate that RLVR relies on coordinated rotations of both singular frames rather than spectral reshaping. ISO therefore initializes each 2D weight matrix via thin SVD (covering attention and MLP projections in online training, plus embedding and unembedding matrices in offline merging), permanently freezes $\Sigma_0$, and exposes both orthonormal frames $U \in \mathrm{St}(d_{\mathrm{out}}, q)$ and $V \in \mathrm{St}(d_{\mathrm{in}}, q)$ as the optimization variables reconstructing $W(U, V) = U \Sigma_0 V^\top$.

Proposition 4.1 shows that any feasible Stiefel tangent motion ($\xi_U, \xi_V$ with skew-symmetric $U^\top \xi_U$ and $V^\top \xi_V$) induces a weight-space direction $\dot{W}$ satisfying $\operatorname{diag}(U^\top \dot{W} V) = 0$, eliminating first-order spectral drift while exact orthonormal reconstruction keeps the matrix strictly inside $\mathcal{F}(W_0)$. Unlike one-sided orthogonal constraints or low-rank adapters, retaining all $q$ singular modes across both frames preserves the representational capacity needed to support multi-stage, objective-shifting RLVR without spectral drift.

**2. ISO-Merger: Data-Free Shared-Base Specialist Composition in Stiefel Tangent Coordinates**

Modular RLVR pipelines often train domain specialists from a shared base and consolidate them via costly on-policy distillation, whereas Euclidean data-free merging methods (such as Task Arithmetic or TIES) average task vectors $W_i - W_0$ directly and suffer from spectral distortion and cross-domain interference. ISO-Merger instead composes expert frame displacements anchored at the shared base $(U_0, V_0)$: it first resolves joint SVD sign ambiguity column-wise against the base frames, then projects each finite displacement $(U_i - U_0, V_i - V_0)$ onto the base Stiefel tangent spaces via $\Pi_{U_0}(Z) = Z - U_0 \operatorname{sym}(U_0^\top Z)$.

Because trailing singular directions are noisy across experts, ISO-Merger zeros out all but the leading $\operatorname{round}(\rho_{\mathrm{keep}} q)$ columns of the projected displacements (default $\rho_{\mathrm{keep}} = 0.9$), masking only the displacement coordinates while preserving the full $q$-mode spectrum $\Sigma_0$ during reconstruction. To prevent overlapping specialist directions from cancelling or over-amplifying each other, the method linearizes the reconstruction map at $(U_0, V_0)$ to form first-order local effect proxies:

$$g_i = \widetilde{\xi}_{U,i}\Sigma_0 V_0^\top + U_0 \Sigma_0 \widetilde{\xi}_{V,i}^\top$$

Using the proxy Gram matrix $\Gamma_{ij} = \langle g_i, g_j \rangle_F$, ISO-Merger solves a ridge-stabilized unit self-retention system $(\Gamma_{\mathcal{I}\mathcal{I}} + \lambda_{\mathrm{ridge}} I)\bar{c}_{\mathcal{I}} = \operatorname{diag}(\Gamma_{\mathcal{I}\mathcal{I}})$ ($\lambda_{\mathrm{ridge}} = 10^{-12}$) and clips the coefficients to $[0, 1.5]$ so the merged proxy projects near unity onto each active specialist. Finally, the weighted tangent sum is reprojected onto the base tangent spaces, retracted back to the Stiefel manifold via SVD polar factors $\operatorname{polar}(X) = P_X Q_X^\top$, and reconstructed as $W_\star = U_\star \Sigma_0 V_\star^\top$ (1D parameters such as normalization scales and biases use a simple arithmetic average).

**3. ISO-Optimizer: Frame-Space Optimizer Transformation with High-Precision Polar Retraction**

Applying a conventional optimizer in weight space and projecting the updated matrix back onto $\mathcal{F}(W_0)$ leaves momentum and adaptive second moments entangled in Euclidean coordinates. ISO-Optimizer instead defines a generic transformation $\mathrm{Opt} \mapsto \mathrm{ISO}[\mathrm{Opt}]$ that runs the base optimizer's update rule and internal state directly on $(U, V)$. Given the RLVR loss gradient $G_W = \nabla_W \mathcal{L}(W)$ at the reconstructed weight, the chain rule produces Euclidean factor gradients:

$$G_U = G_W V \Sigma_0, \qquad G_V = G_W^\top U \Sigma_0$$

The base optimizer (AdamW or Muon) updates $U$ and $V$ independently with separate state buffers to produce tentative factors $(\bar{U}, \bar{V})$, followed by polar retraction $U^+ = \operatorname{polar}(\bar{U})$, $V^+ = \operatorname{polar}(\bar{V})$ and exact reconstruction $W^+ = U^+ \Sigma_0 (V^+)^\top$.

Practically, the authors show that PyTorch FP32 GPU SVD introduces substantial mean squared spectral reconstruction error ($7.79\times 10^{-4}$), whereas FP64 GPU SVD cuts this error by roughly $2.7\times 10^4\times$ (to $2.89\times 10^{-8}$) with negligible latency penalty (0.923 s vs. 0.894 s on a $2048\times 2048$ matrix). Distributing matrix retractions across GPUs in a DION-style layout keeps the entire ISO-AdamW `optimizer.step()` at 49.2 s per step on Qwen3-4B-Base—only 1.2% of the 3,958 s end-to-end RLVR step time—while adding 1.8 GB per GPU in peak memory under 16-way FSDP (0.63 GB from moment buffers plus 1.2 GB of factor storage that can be recomputed or offloaded).

### Loss & Training
All online RLVR experiments use the Verl framework and DAPO with identical non-optimizer hyperparameters across baselines and ISO variants: asymmetric ratio clipping $(\epsilon_{\mathrm{low}}, \epsilon_{\mathrm{high}}) = (0.2, 0.28)$, KL loss-shaping coefficient $\beta_{\mathrm{KL}} = 10^{-3}$, online dynamic filtering of all-correct or all-incorrect prompt groups, and zero weight decay. Math RLVR trains Qwen3-1.7B-Base (16 rollouts/prompt) and Qwen3-4B-Base (12 rollouts/prompt) on DeepMath-103K with global batch size 256 and 16,384 max response tokens for 400 actor updates, using a fixed learning rate of $1\times 10^{-6}$ for ISO-AdamW ($2.5\times 10^{-5}$ for ISO-Muon). Coding RLVR trains DeepSeek-R1-Distill-Qwen-1.5B on ArcherCodeR (6,753 problems) with batch size 128, 16 rollouts/prompt, and 32,768 max response tokens for 200 actor updates at learning rate $1.5\times 10^{-6}$.

## Key Experimental Results

### Main Results

The table below summarizes both offline specialist merging (Qwen2.5-7B-Instruct with 3 experts across 10 metrics; DS-1.5B with 2 experts across 9 metrics) and online math/coding RLVR results:

| Task & Model | Method | Key Sub-Metrics | Aggregate Avg. | Gain vs. Strongest Baseline |
|---|---|---|---|---|
| Offline Merging: Qwen2.5-7B-Instruct (Coder + Tool + Memory) | Base / Best Specialist (Memory) | LB ACC 36.25 / 37.32; BFCL Live 62.96 / 63.82; HotpotQA 32K 49.87 / 78.60 | 49.92 / 60.80 | - |
| Offline Merging: Qwen2.5-7B-Instruct | RAM (best data-free baseline) | LB ACC 38.59; BFCL Live 72.56; HotpotQA 32K 76.17 | 62.88 | - |
| Offline Merging: Qwen2.5-7B-Instruct | **ISO-Merger** | **LB ACC 41.81**; BFCL Live 72.32; **HotpotQA 32K 79.46** | **63.80** | **+0.92** (106.2% / 99.8% / 99.5% of specialist domain averages) |
| Offline Merging: DS-1.5B (Archer2.0 Coder + JustRL Math) | TIES (best data-free baseline) | LCB v5 UT 39.45; AIME24 54.51; AIME25 35.76; Olympiad 55.36 | 43.52 | - |
| Offline Merging: DS-1.5B | **ISO-Merger** | **LCB v5 UT 41.84**; **AIME24 55.00**; **AIME25 37.81**; **Olympiad 56.64** | **44.38** | **+0.86** |
| Online Math RLVR: Qwen3-1.7B-Base (avg@16, 400 steps) | Base / AdamW / Muon | AIME24: 3.33 / 14.38 / 15.22; AIME25: 2.50 / 10.21 / 11.26 | 13.36 / 28.20 / 29.01 | - |
| Online Math RLVR: Qwen3-1.7B-Base (avg@16, 400 steps) | **ISO-AdamW** | **AIME24 16.67**; **AIME25 11.67**; Minerva **33.92**; Olympiad **40.30** | **29.41** | **+1.21** vs. AdamW / **+0.40** vs. Muon |
| Online Math RLVR: Qwen3-4B-Base (avg@16, 400 steps) | Base / AdamW / Muon | AIME24: 5.00 / 32.92 / 32.29; AIME25: 3.96 / 22.08 / 25.00 | 15.58 / 44.82 / 45.51 | - |
| Online Math RLVR: Qwen3-4B-Base (avg@16, 400 steps) | **ISO-AdamW** / **ISO-Muon** | ISO-AdamW: **AIME24 33.54**; **AIME25 28.13**; **AMC23 68.60**; **Minerva 46.97** | **46.98** / **46.2** | **+2.16** vs. AdamW (matches at 260 steps, -124h / -34%) / **+0.7** vs. Muon |
| Online Coding RLVR: DS-1.5B (avg@8, 200 steps) | Base / AdamW | LCB v5: 16.31 / 24.60; LCB v6: 18.32 / 25.00 | 17.31 / 24.80 | - |
| Online Coding RLVR: DS-1.5B (avg@8, 200 steps) | **ISO-AdamW** | **LCB v5 24.64**; **LCB v6 26.53** | **25.58** | **+0.78** (AdamW extended to 260 steps still trails ISO's 25.7 peak) |

### Ablation Study

The table below consolidates the ISO-Merger component ablations (DS-1.5B two-expert merging) and the trainable-spectrum ablation for ISO-Optimizer (Qwen3-1.7B-Base math, 400 updates):

| Config | Metric | Note |
|---|---|---|
| ISO-Merger (full model, DS-1.5B) | Avg 44.38 (Coding avg 32.91) | 90% mode masking + retention-aware weighting + fixed-spectrum retraction |
| w/o retention-aware composition ($c_1=c_2=1$) | Avg 44.14 (Coding avg 32.06) | Uniform weights slightly nudge math up but drop coding by 0.85, hurting balance |
| w/o mode masking ($\rho_{\mathrm{keep}}=1.0$) | Avg 42.02 | Removing trailing-mode masking causes the largest drop (-2.36) across both domains |
| TIES + spec-rebase | Avg 43.09 | Post-hoc spectrum rebasing degrades vanilla TIES (43.52); spectrum preservation alone is insufficient |
| ISO-AdamW frozen $\Sigma_0$ (Qwen3-1.7B) | Math Avg 29.4 | Fixed base spectrum, optimizing only $(U, V)$ |
| ISO-AdamW trainable $\Sigma$ (Qwen3-1.7B) | Math Avg 29.6 | Unfreezing $\Sigma$ yields nearly identical accuracy with only 0.0065% spectral drift |

### Key Findings
- **Trailing-mode masking is the largest single contributor in ISO-Merger**: Removing the $\rho_{\mathrm{keep}}=0.9$ mask drops aggregate accuracy by 2.36 points across both coding and math, confirming that trailing singular directions carry disproportionate cross-expert noise. Conversely, applying post-hoc spectrum rebasing to TIES (43.09) performs worse than vanilla TIES (43.52), proving that ISO-Merger's gains come from composing masked, retention-weighted displacements in shared Stiefel tangent coordinates rather than simply enforcing spectrum equality after Euclidean merging.
- **Tail reliability and comparison with concurrent spectrum-preserving optimizers**: On the harder worst@4 metric, ISO-Merger beats the strongest data-free baselines by 1.62 points on Qwen2.5-7B (54.85 vs. 53.23) and 1.36 points on DS-1.5B (34.98 vs. 33.62). Online, compared against the concurrent Lie-algebra spectrum-preserving optimizer Pion on Qwen3-4B-Base, ISO-AdamW matches Pion's 400-update accuracy in roughly 40% as many updates and finishes 2.2 points higher, showing that how the fixed-spectrum geometry is parameterized and coupled with optimizer state matters substantially.
- **Speedups stem from faster policy learning rather than aggressive learning rates**: Pushing weight-space AdamW to a larger learning rate ($5\times 10^{-6}$ on Qwen3-4B-Base) peaks early around step 200 and degrades thereafter, whereas ISO-AdamW trains stably at $1\times 10^{-6}$ across both 1.7B and 4B scales. Notably, ISO-AdamW's ~20% higher average per-step time relative to AdamW comes primarily from generating longer reasoning chains earlier as the policy improves faster, not from the 1.2% retraction overhead.

## Highlights & Insights
- **Rigorous evidence-to-design progression**: Instead of jumping straight from observed small spectral drift to a constraint, the authors calibrate first-order spectral energy against an isotropic dimensional baseline ($\kappa_{\mathrm{spec}}$) to avoid over-claiming implicit suppression, then validate functional reusability via post-hoc restoration, frozen-spectrum training, and sequential multi-stage RL diagnostics.
- **One geometric coordinate system unifying online learning and offline consolidation**: Model merging and RL optimization are usually treated as separate subfields, yet ISO shows both benefit from the same RLVR-native frame coordinates—enabling drop-in reuse of mature optimizers (AdamW, Muon) online and providing a common base anchor with linearized retention proxies offline.
- **Transferable engineering primitives**: Switching polar retraction from FP32 to FP64 GPU SVD cuts spectral reconstruction error by four orders of magnitude at virtually zero runtime cost, and the ridge-stabilized unit self-retention linear system offers a lightweight, hyperparameter-free recipe for balancing complementary specialist checkpoints.

## Limitations & Future Work
- **Scope boundary for offline merging**: ISO-Merger targets complementary domain specialists trained from a shared base checkpoint. As the authors explicitly note, merging already-generalist policies trained on heavily overlapping data mixtures—or models with mismatched base spectra—falls outside its design assumptions.
- **Scale and intrinsic optimizer-state memory**: Online experiments are validated up to 4B parameters; scaling distributed all-to-all FP64 SVD retractions to 32B–70B+ models remains to be tested. While 16-way FSDP limits per-GPU overhead to +1.8 GB, the algorithm intrinsically increases model-wide optimizer moment memory by ~31% (up to $2\times$ for square matrices).
- **Open dynamics highlighted by the revision note**: The manuscript's revision note candidly reports that Muon's spectral learning-rate scaling was inadvertently active in earlier ISO-AdamW runs and boosted performance; even after removing it ISO-AdamW remains ahead, leaving an intriguing open direction to analyze when spectral-aware step-size scaling benefits frame-space adaptive optimizers and whether approximate retractions can cut communication overhead at larger scales.

## Related Work & Insights
- **vs. Pion (2026)**: Pion also preserves weight spectra via left- and right-orthogonal equivalence transformations, but updates weights through a custom Lie-algebra rule with alternating left/right steps in RLVR. ISO exposes $(U, V)$ directly to standard optimizers like AdamW or Muon, reaching Pion's final Qwen3-4B accuracy in ~2.5x fewer updates and outperforming it by 2.2 points.
- **vs. OrthoMerge / TIES / TSV-Merge / RAM**: Most data-free mergers operate on Euclidean task vectors via sign consensus or low-rank SVD denoising, while OrthoMerge merges orthogonal fine-tuning transforms in a Lie algebra. ISO-Merger specializes to shared-base RL experts by combining base-anchored Stiefel tangent projection, trailing-mode masking, and linearized unit-retention weighting, yielding stronger domain balance and worst@4 robustness.
- **vs. Muon / DION / POET**: Muon and DION orthogonalize momentum updates and POET/POET-X reparameterize weights for stable general LLM training. ISO is tailored specifically to RLVR post-training via empirical spectral inheritance, unifying online optimizer transformation and offline specialist merging under one fixed-spectrum principle.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Elevates near-isospectral RLVR observations through calibrated functional interventions into spectral inheritance and a unified online-offline optimization stack.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Covers spectral diagnostics, sequential embodied RL stress tests, 7B/1.5B specialist merging, 1.5B–4B math and coding RLVR, Pion comparisons, and full memory/wall-clock profiling.
- Writing Quality: ⭐⭐⭐⭐⭐ Progresses cleanly from geometric observation and calibration to theory, algorithms, and candid engineering trade-offs.
- Value: ⭐⭐⭐⭐⭐ Delivers both a practical drop-in RLVR optimizer transformation and a zero-rollout specialist merger with clear wall-clock and accuracy gains.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] When to Stop Reusing: Dynamic Gradient Gating for Sample-Efficient RLVR](when_to_stop_reusing_dynamic_gradient_gating_for_sample-efficient_rlvr.md)
- [\[ACL 2026\] From Isolated Scoring to Collaborative Ranking: A Comparison-Native Framework for LLM-Based Paper Evaluation](../../ACL2026/reinforcement_learning/from_isolated_scoring_to_collaborative_ranking_a_comparison-native_framework_for.md)
- [\[NeurIPS 2026\] Self-Distilled RLVR](../../NeurIPS2026/reinforcement_learning/self-distilled_rlvr.md)
- [\[ICLR 2026\] Generalization of RLVR Using Causal Reasoning as a Testbed](../../ICLR2026/reinforcement_learning/generalization_of_rlvr_using_causal_reasoning_as_a_testbed.md)
- [\[ICLR 2027\] Vanilla Policy Optimization Is Both Optimal and Differentially Private for Stochastic Contextual Bandits](vanilla_policy_optimization_is_both_optimal_and_differentially_private_for_stoch.md)

</div>

<!-- RELATED:END -->
