---
title: >-
  [Paper Note] Reactive Real-Time Flow Policies via Asynchronous Distribution Alignment
description: >-
  [ICLR 2027][Robotics & Embodied AI][Asynchronous VLA Execution] Aligns asynchronous action-chunking flow policies to handoff-time VLA distributions via Recursive Flow-Field Distillation and Propose-Resolve, matching synchronous VLA success on LIBERO and retaining ~80% on RoboMimic (+30 pp over prior asynchronous methods).
tags:
  - ICLR 2027
  - Robotics & Embodied AI
  - Vision-Language-Action Models
  - Flow Matching
  - Asynchronous Control
date: 2026-12-19
content_hash: 6394b34463df58a3
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/robotics/reactive_real-time_flow_policies_via_asynchronous_distribution_alignment/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/robotics/reactive_real-time_flow_policies_via_asynchronous_distribution_alignment/) for clean math rendering, diagrams, and cross-venue search.

# Reactive Real-Time Flow Policies via Asynchronous Distribution Alignment

**Conference**: ICLR 2027  
**arXiv**: [2609.36540](https://arxiv.org/abs/2609.36540)  
**OpenReview**: [https://openreview.net/forum?id=yfkWCScRbj](https://openreview.net/forum?id=yfkWCScRbj)  
**Area**: Robotics & Embodied AI  
**Keywords**: Vision-Language-Action Models, Asynchronous Real-Time Control, Flow-Field Distillation, Action Chunking, Distribution Alignment  
**Web**: [https://en.papernotes.org/ICLR2027/robotics/reactive_real-time_flow_policies_via_asynchronous_distribution_alignment/](https://en.papernotes.org/ICLR2027/robotics/reactive_real-time_flow_policies_via_asynchronous_distribution_alignment/)  

## TL;DR
To resolve the distribution collapse and loss of reactivity caused by non-Markovian demonstrations in asynchronous vision-language-action (VLA) execution, this paper introduces Recursive Flow-Field Distillation (RFD) and Propose-Resolve (PR), matching synchronous VLA success on LIBERO and retaining ~80% of synchronous performance on RoboMimic (~30 percentage points above existing asynchronous baselines).

## Background & Motivation
Generalist robot policies, particularly flow-matching vision-language-action (VLA) models, have made rapid progress in cross-task generalization, yet their inference latency conflicts with the high-frequency demands of real-time robotic control. Action chunking mitigates this rate mismatch by predicting multi-step action sequences at once, but synchronous execution still forces the robot to pause between chunks while awaiting the next forward pass. Asynchronous execution methods such as Real-Time Chunking (RTC), TT-RTC, and PAINT eliminate these pauses by overlapping inference with ongoing execution—conditioning the next chunk on an earlier observation and the already-committed action prefix.

However, starting generation early introduces a distributional mismatch that prior work has not formally addressed. The authors prove that even under fully observed, deterministic dynamics, whenever human demonstrations are non-Markovian—meaning future actions depend on how the robot reached the handoff state rather than solely on the handoff observation—training an asynchronous continuation policy on demonstration continuations (as in TT-RTC) converges to a fundamentally different distribution than querying the original VLA at handoff. Specifically, the expected KL divergence between the two population targets equals the conditional mutual information between the continuation and the earlier context given the handoff observation. Empirically, this causes existing asynchronous methods to cover only a narrow subset of the VLA's action support, severely restricting closed-loop reactivity.

The paper aims to recover the handoff-time VLA action distribution asynchronously without reintroducing generative inference pauses. It exploits a computational asymmetry: iteratively integrating a flow policy to generate multimodal action chunks is expensive, whereas scoring pre-generated candidates against a fresh observation can be made fast enough to fit inside a single control step. **Core idea: train an asynchronous proposal policy via Recursive Flow-Field Distillation (RFD) using the frozen VLA's velocity field at handoff so it covers the full range of plausible future VLA responses, then apply Propose-Resolve (PR) with a lightweight diagonal-Gaussian resolver to rank pre-generated candidates once the handoff observation arrives.**

## Method

### Overall Architecture
Under asynchronous execution with delay $d$, generation begins at an earlier observation $o^-$ while the robot executes a fixed committed prefix $P$ of length $d$, aiming to produce an $s$-step continuation $U$ executed starting at handoff observation $o^+$. Treating a frozen flow-matching base VLA $\pi_{\mathrm{VLA}}$ as the reference distribution, the framework decouples asynchronous control into two complementary stages: RFD trains an asynchronous proposer $\pi_{\mathrm{RFD}}$ to span the future VLA support, and Propose-Resolve uses a lightweight diagonal-Gaussian resolver at handoff to select the continuation most consistent with $o^+$.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Earlier obs o⁻ + committed prefix P"] --> B["Recursive Flow-Field Distillation<br/>Train student via frozen VLA flow at o⁺"]
    B --> C["Propose-Resolve<br/>Asynchronously propose K continuations"]
    D["Live handoff observation o⁺"] --> E["Lightweight Diagonal-Gaussian Resolver<br/>Estimate VLA moments & score K candidates"]
    C --> E
    E -->|select highest log-likelihood| F["Execute top-scoring continuation U*"]
```

### Key Designs

**1. Recursive Flow-Field Distillation (RFD): eliminating asynchronous distribution collapse on non-Markovian data**

Conventional train-time asynchronous methods (e.g., TT-RTC) supervise the mapping $(o^-, P) \to U_{\mathcal{D}}$ directly with recorded demonstration continuations. Proposition 1 proves that under fully observed deterministic dynamics $O^+ = f(O^-, P)$, the expected KL divergence between the continuation-learning target and the handoff-time VLA target satisfies:

$$\mathbb{E}_{O^-, P}\!\left[D_{\mathrm{KL}}\!\left(p_{\mathcal{D}}(U \mid O^-, P) \,\|\, p_{\mathcal{D}}(U \mid O^+)\right)\right] = I_{\mathcal{D}}(U; O^-, P \mid O^+)$$

Because human demonstrations are typically history-dependent, this mutual information is strictly positive, locking standard continuation policies into a narrow mode consistent with the past prefix. RFD keeps the asynchronous conditioning $(o^-, P)$ but replaces demonstration continuations with direct flow-field supervision from the frozen VLA evaluated at $o^+$. Given a sampled teacher chunk $B_V \sim \pi_{\mathrm{VLA}}(\cdot \mid o^+)$, Gaussian noise $\epsilon$, and flow time $\tau$, RFD forms the interpolated state $z_\tau = \tau \epsilon + (1-\tau) B_V$, shifts its first $H-d$ steps behind the committed prefix as $\bar{z}_\tau = [P; z_{\tau, 0:H-d}]$, and matches continuation velocities:

$$\mathcal{L}_{\mathrm{RFD}} = \mathbb{E}_{B_V, \epsilon, \tau}\!\left[\operatorname{MSE}\!\left(v_{\mathrm{RFD}}(\bar{z}_\tau, \tau \mid o^-)_{d:H},\, v_{\mathrm{VLA}}(z_\tau, \tau \mid o^+)_{0:H-d}\right)\right]$$

Proposition 2 shows that at the population optimum, $\pi_{\mathrm{RFD}}^{\star}(\cdot \mid o^-, P) = \mathbb{E}_{O^+ \sim p_{\mathcal{D}}(\cdot \mid o^-, P)}[\pi_{\mathrm{VLA}}(\cdot \mid O^+)]$. When $(o^-, P)$ uniquely determines $o^+$, RFD exactly recovers $\pi_{\mathrm{VLA}}(\cdot \mid o^+)$ even for non-Markovian demonstrations; when $O^+$ is uncertain, it marginalizes over plausible future VLA distributions, yielding a high-recall proposal distribution. Although teacher-sample supervision (TSS) shares the same population minimizer, regressing onto the teacher's conditional mean velocity field reduces target variance and recovers substantially more of the VLA support in practice.

**2. Propose-Resolve (PR): exploiting generation-vs-evaluation asymmetry for real-time reactivity**

When the reached observation $o^+$ cannot be uniquely predicted from $(o^-, P)$, RFD's marginalized proposal distribution achieves high recall at the cost of lower precision—some proposals correspond to other plausible handoff states rather than the realized $o^+$. Instead of re-querying the expensive generative VLA at handoff, Propose-Resolve prepares $K$ candidate continuations $U^{1:K} \sim \pi_{\mathrm{RFD}}(\cdot \mid o^-, P)$ in parallel during the $d$-step prefix execution window (sharing the encoded observation context across candidates). Once $o^+$ arrives, it selects the candidate with maximum likelihood under the handoff-time VLA distribution:

$$k^{\star} = \arg\max_{k \in \{1, \ldots, K\}} \pi_{\mathrm{VLA}}(U^k \mid o^+)$$

This moves all iterative flow integration into the asynchronous preparation window while keeping only a fast candidate-ranking step on the control-critical path.

**3. Lightweight Diagonal-Gaussian Resolver: millisecond-scale ranking without multimodal averaging**

Because exact flow likelihoods are too expensive to evaluate within a single control period, the resolver approximates $\pi_{\mathrm{VLA}}(\cdot \mid o^+)$ with a moment-matched diagonal Gaussian $\hat{\pi}_\phi(U \mid o^+) = \mathcal{N}(U; \mu_\phi(o^+), \operatorname{diag}\sigma_\phi^2(o^+))$. For each training observation $o^+$, $M=32$ teacher continuations are drawn from the frozen VLA to compute empirical per-coordinate means and standard deviations, which a 3-layer MLP predicts from frozen VLA action-expert features.

While unimodal Gaussians fail catastrophically when used to generate multimodal actions by averaging across modes, the resolver never synthesizes an averaged trajectory—it only ranks structured candidates already proposed by RFD. Appendix C shows that maximizing this Gaussian density is equivalent to minimizing the expected variance-normalized squared discrepancy to a random teacher sample, heavily penalizing candidates that violate low-variance coordinates shared across modes. On an RTX 4090, extracting fresh features for $o^+$ and scoring $K=32$ candidates takes 12.0 ms on average (12.3 ms at p99), fitting comfortably within a 50 ms (20 Hz) control period.

### Loss & Training
- **Base VLA & Offline Targets**: On RoboMimic (Square, Transport, ToolHang), `lerobot/smolvla_base` is fine-tuned for 60k updates per task with the vision-language backbone frozen; on LIBERO, the released `HuggingFaceVLA/smolvla_libero` checkpoint is used directly. For each logged observation, 8 frozen-VLA continuations are precomputed for RFD training and $M=32$ continuations for resolver moment estimation.
- **RFD Optimization**: Trained with AdamW ($\beta_1=0.9, \beta_2=0.95$, weight decay $10^{-10}$, gradient clipping 10, cosine schedule with 1,000 warmup steps, terminal LR $2.5 \times 10^{-6}$) using $\mathcal{L}_{\mathrm{RFD}}$. All policies use action horizon $H=50$ and 10 Euler integration steps.
- **Resolver Architecture & Training**: A 3-layer MLP (hidden widths 754, 512, 256; LayerNorm + GELU; zero dropout) with separate linear heads for mean and log-standard-deviation, trained via Smooth-L1 regression and AdamW (weight decay $10^{-4}$, gradient clipping 5, 500 warmup steps). Checkpoints are selected by minimum validation negative log-likelihood per coordinate (225k / 140k / 70k updates for Square / Transport / ToolHang; 4.5k updates for LIBERO).

## Key Experimental Results

### Main Results
Evaluations use SmolVLA across RoboMimic (3 tasks, 400 episodes total per condition, $s=10, d \in \{5,\dots,10\}$) and LIBERO (40 tasks, 2,000 episodes total per condition, $s=25, d \in \{5,10,15,20\}$). On distribution alignment (5-NN ball support estimation at $d=10$ on a ToolHang handoff), RFD achieves 86.1% raw recall—matching the VLA's own 85.6% self-coverage—whereas RTC and TT-RTC recover only 0.0% and 14.1%. In closed-loop execution, RFD+PR ($K=32$) matches the synchronous VLA on LIBERO and retains ~80% of synchronous VLA success on RoboMimic, roughly 30 percentage points above existing asynchronous baselines.

| Method | ToolHang Raw Precision (%) | ToolHang Raw Recall (%) | Closed-Loop Execution Summary (Paper Reported) |
|--------|----------------------------|-------------------------|------------------------------------------------|
| RTC | 99.9 | 0.0 | Rapidly degrades with delay; trails sharply on RoboMimic |
| TT-RTC | 87.1 | 14.1 | Narrow support coverage; substantially below RFD+PR on RoboMimic |
| PAINT | — | — | Requires 30 flow evaluations/proposal; degrades with delay |
| **RFD + PR ($K=32$, Ours)** | **60.6** (RFD only) | **86.1** (RFD only) | Matches sync VLA on LIBERO; retains ~80% on RoboMimic (~+30 pp vs baselines) |
| VLA (Sync Reference / Self-Coverage) | 85.6 | 85.6 | Synchronous upper bound (pauses at handoff) |

### Ablation Study
Component ablations at $d=10$ ($K=1$ vs. $K=32$ with PR) demonstrate that RFD and PR are mutually reinforcing: on RoboMimic, adding PR boosts RTC by only +3.0 percentage points but boosts RFD by **+17.2 percentage points**. Conversely, on LIBERO, PR improves even RTC by +13.1 percentage points, and all four proposers converge to similar closed-loop performance. The latency breakdown below (RTX 4090, SmolVLA BF16, two $512 \times 512$ cameras, $H=50$, 10 Euler steps) confirms real-time feasibility.

| Candidate Count $K$ | Propose Mean / p99 (ms) | Resolve Mean / p99 (ms) | Total Mean (ms) | Note |
|---------------------|-------------------------|-------------------------|-----------------|------|
| $K=1$ | 27.0 / 27.6 | 0.0 / 0.0 | 27.0 | Resolution bypassed; RFD leads on RoboMimic, ties TT-RTC on LIBERO |
| $K=8$ | 39.8 / 40.4 | 12.0 / 12.4 | 51.8 | Shared observation encoding keeps proposal overhead moderate |
| $K=16$ | 56.5 / 57.1 | 12.0 / 12.5 | 68.6 | Resolution latency is virtually invariant to $K$ |
| **$K=32$** | **90.8 / 91.4** | **12.0 / 12.3** | **102.8** | Proposals overlap with prefix execution; p99 resolve fits inside 50 ms step |

### Key Findings
- **Proposal breadth matters most when reactivity is critical**: On RoboMimic, RTC's narrow proposals leave PR with little room to recover (+3.0 pp), whereas RFD's broad support unlocks a +17.2 pp gain under PR. On LIBERO, all proposers perform similarly after PR, underscoring a task-dependent trade-off between preserving prior plan coherence and renewing behavior from fresh observations.
- **Flow-field distillation outperforms teacher-sample supervision**: Even though TSS and RFD share the same population optimum, testing TSS with $K \in \{1, 8, 16\}$ teacher samples fails to match RFD's near-complete support recall, confirming the practical advantage of transferring the teacher's velocity field directly.
- **Out-of-distribution rollout generalization is the main bottleneck**: On RoboMimic rollout states, RFD's mean recall drops to 0.48, driven almost entirely by Square where recall approaches zero at large delays $d$, whereas ToolHang and Transport remain comparatively robust.

## Highlights & Insights
- **Exact information-theoretic diagnosis of asynchronous mismatch**: Rather than treating staleness purely as an observation-delay heuristic, Proposition 1 proves that non-Markovian human demonstrations induce an unavoidable KL gap $I_{\mathcal{D}}(U; O^-, P \mid O^+)$ even under deterministic dynamics, cleanly explaining why RTC and TT-RTC suffer severe recall collapse.
- **Asymmetric propose-and-rank architecture**: Pushing multimodal flow generation into the asynchronous prefix window while reducing handoff reactivity to diagonal-Gaussian ranking avoids mode-averaging failure while keeping critical-path latency at ~12 ms.
- **Transferable paradigm for latency-constrained control**: Decoupling "which futures to prepare in advance" (marginalized distillation) from "how to select once state arrives" (lightweight likelihood scoring) generalizes naturally to autonomous driving trajectory planning, dexterous manipulation, and cloud-edge teleoperation.

## Limitations & Future Work
- **Resolver latency remains tied to the frozen VLA backbone**: Although resolution avoids flow integration, it still runs a feature extraction pass through the frozen VLA after $o^+$ arrives. Replacing this with an independent lightweight state encoder would enable higher control rates and compatibility with much larger VLAs.
- **Diagonal-Gaussian scoring can misrank intermediate candidates**: As analyzed in Appendix C, diagonal covariance ignores cross-coordinate and temporal correlations; while it cannot synthesize an averaged action, if an undesirable intermediate candidate already exists in the proposal bank, the unimodal Gaussian can rank it above true mode centers. More expressive conditional density models could improve ranking without altering the proposer.
- **Simulation-only evaluation and OOD rollout drop**: Experiments are limited to simulation benchmarks (RoboMimic and LIBERO) on a single compact VLA (SmolVLA), without real-robot validation, and Square's recall drop on unseen rollout states points to a need for online or interactive data collection during RFD training.

## Related Work & Insights
- **vs RTC / TT-RTC / PAINT**: RTC applies inference-time guidance for prefix compatibility, PAINT uses inversion and repainting (30 flow evaluations per candidate), and TT-RTC trains prefix-conditioned continuation directly on demonstrations. All three suffer from narrow support on non-Markovian data; RFD+PR aligns proposals directly to the future VLA and filters them with live observations, gaining ~30 pp on RoboMimic at the cost of extra training and ~12 ms resolution latency.
- **vs One-Step / Fast Policy Distillation (Consistency Policy, One-Step Diffusion, SnapFlow)**: Standard distillation compresses multi-step generation at the same observation time to reduce per-query cost; RFD instead distills across time—transferring the handoff-time teacher flow field at $o^+$ into an earlier-conditioned asynchronous student at $(o^-, P)$—and is orthogonal to step-reduction techniques.
- **vs Future-State Prediction & Online Correction (VLASH, FutureRTC, $\pi R^2$, DREAM-Chunk)**: Prior reactive asynchronous methods predict future visual states, inject new measurements mid-denoising, or apply post-hoc chunk corrections; this work complements them by framing reactivity as explicit distribution alignment between pre-handoff proposals and handoff-time VLA likelihoods.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Offers a sharp information-theoretic diagnosis of asynchronous distribution mismatch and a clean cross-time flow-field distillation + propose-resolve solution.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Strong support-coverage analysis, multi-delay closed-loop evaluations, component ablations, and latency profiling; real-robot and larger-VLA experiments would make it complete.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear formalism, well-motivated propositions, and an unusually candid analysis of when diagonal-Gaussian resolution succeeds or fails.
- Value: ⭐⭐⭐⭐☆ Provides a practical, modular blueprint for deploying slow flow-matching VLAs in reactive real-time control loops.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Uncertainty Quantification for Flow-Based Generalist Robot Policies](uncertainty_quantification_for_flow-based_generalist_robot_policies.md)
- [\[ICLR 2027\] Revisiting Open-Loop Execution in Robotics: Toward Reactive, Higher-Performing Policies](revisiting_open-loop_execution_in_robotics_toward_reactive_higher-performing_pol.md)
- [\[ICLR 2027\] Manifold-Stable Flow Matching](manifold-stable_flow_matching.md)
- [\[ICLR 2027\] OpenViTac: Learning and Benchmarking Visuo-Tactile Policies in a Unified Sim-and-Real Framework](openvitac_learning_and_benchmarking_visuo-tactile_policies_in_a_unified_sim-and-.md)
- [\[ICLR 2027\] TacForcing: Streaming Action Generation with Execution-Time Tactile Feedback](tacforcing_streaming_action_generation_with_execution-time_tactile_feedback.md)

</div>

<!-- RELATED:END -->
