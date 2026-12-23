---
title: >-
  [Paper Note] NormGuard: Reward-Preserving Norm Constraints in Flow-Matching Reinforcement Learning
description: >-
  [ICLR 2027][Image Generation][Flow Matching] Identifies a 5%–15% RL-induced velocity-norm inflation behind visual artifacts and introduces NormGuard, a one-sided training-time hinge regularizer that improves perceptual quality and realism while preserving reward.
tags:
  - ICLR 2027
  - Image Generation
  - Flow Matching
  - Reinforcement Learning
  - Reward Over-optimization
date: 2026-12-19
content_hash: c6ce2cf7dde0907b
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/image_generation/normguard_reward-preserving_norm_constraints_in_flow-matching_reinforcement_lear/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/image_generation/normguard_reward-preserving_norm_constraints_in_flow-matching_reinforcement_lear/) for clean math rendering, diagrams, and cross-venue search.

# NormGuard: Reward-Preserving Norm Constraints in Flow-Matching Reinforcement Learning

**Conference**: ICLR 2027  
**arXiv**: [2606.27771](https://arxiv.org/abs/2606.27771)  
**OpenReview**: [https://openreview.net/forum?id=lrpwOygf1b](https://openreview.net/forum?id=lrpwOygf1b)  
**Area**: Image Generation  
**Keywords**: Flow Matching, RL Post-Training, Reward Over-optimization, Velocity-Norm Regularization, Image Realism  
**Web**: [https://en.papernotes.org/ICLR2027/image_generation/normguard_reward-preserving_norm_constraints_in_flow-matching_reinforcement_lear/](https://en.papernotes.org/ICLR2027/image_generation/normguard_reward-preserving_norm_constraints_in_flow-matching_reinforcement_lear/)  

## TL;DR
This paper identifies a consistent 5%–15% velocity-norm inflation during RL post-training of flow-matching image generators that drives over-sharpening and color distortion, shows that CFG-style inference-time renormalization fails to fix it, and proposes NormGuard—a one-sided training-time hinge penalty that consistently improves perceptual quality and realism while preserving reward.

## Background & Motivation
Reinforcement learning (RL) post-training has become standard for aligning flow-matching text-to-image models with human preferences, with methods such as Diffusion-NFT, AWM, and Diffusion-DPO delivering strong gains on proxy rewards like PickScore and HPSv2. Yet these reward gains routinely come with reward over-optimization: generated images suffer from over-sharpened edges, exaggerated contrast, color oversaturation, and unnatural lighting or white balance. Conventional safeguards—early stopping and KL regularization instantiated as velocity-space MSE $\|v_\theta - v_{\text{ref}}\|^2$—treat post-training drift as a single aggregate quantity, making it impossible to suppress the artifact-inducing component without simultaneously throttling reward-aligned updates.

Looking directly at the per-step velocity norm $\|v_\theta(x_t, t)\|$ exposes a clean structural signature across algorithms: on SD3.5-Medium with PickScore, NFT, AWM, and DPO all uniformly inflate the velocity norm by 5% to 15% above the pretrained reference along the entire denoising trajectory. Through a simple energy budget, because the generated latent is the displacement integrated from the velocity field, scaling that field by $1+\delta$ increases the latent's second moment by roughly $2\delta$. In decoded $\mathrm{YC_bC_r}$ image space, this excess energy shows up as a 24%–46% surge in non-DC luminance AC energy $E_{\text{lum}}$ and a shift in chroma energy $E_{\text{chroma}}$, matching the observed contrast blow-up and color casts. While classifier-free guidance (CFG) exhibits an analogous norm inflation that STIV resolves via inference-time velocity rescaling, the authors demonstrate that this inference fix fails completely for RL-trained models: reward does not improve and visual artifacts persist because the norm inflation has been co-adapted into the model weights.

Intervening at training time therefore becomes necessary, raising the question of whether suppressing velocity magnitude would also strip away reward gains. Using an adjoint sensitivity analysis over 6,400 samples, the authors find that the first-order reward sensitivity to multiplicative velocity scaling has near-zero batch mean with a noise-to-signal ratio of $3\times$ to $100\times$, indicating no coherent batch-level reward signal along the radial inflation direction. **Core idea: add a one-sided reference-budget hinge regularizer (NormGuard) to velocity-local RL post-training losses so that excess velocity-norm growth is penalized radially during training without interfering with reward-aligned directional updates.**

## Method

### Overall Architecture
NormGuard operates directly in the local velocity output space shared by flow-matching pretraining and velocity-local RL objectives. At each training step for a sampled noisy state $(x_t, t, c)$, the model computes both the trainable velocity $v_\theta(x_t, t, c)$ and the frozen pretrained reference velocity $v_{\text{ref}}(x_t, t, c)$: the base velocity-local objective (NFT, AWM, or DPO) drives preference alignment, while the one-sided reference-budget hinge regularizer checks whether $\|v_\theta\|_2^2$ exceeds $\|v_{\text{ref}}\|_2^2$. Whenever the budget is exceeded, the hinge contributes a purely radial gradient that combines additively with the base loss, curbing energy inflation while leaving directional updates intact.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Sampled State (x_t, t, c)<br/>Compute v_θ and frozen v_ref"] --> B["Velocity-Local Base Loss Unification<br/>Compute NFT / AWM / DPO velocity residuals"]
    A --> C["One-Sided Reference-Budget Hinge Penalty<br/>Compare ||v_θ||² against ||v_ref||²"]
    B --> D["Radial-Directional Decoupled Update<br/>Combine base gradient with radial penalty"]
    C -->|Exceeds reference norm budget| D
    C -->|Within budget| E["Zero hinge penalty<br/>Base loss update only"]
    E --> D
    D --> F["Reward-Preserving, Low-Artifact<br/>Flow-Matching Generator"]
```

### Key Designs

**1. Velocity-Local Base Loss Unification: formalizing where NormGuard composes cleanly**

RL post-training objectives for flow models take diverse forms, so modifying policy-gradient internals directly risks method-specific entanglement. The authors formalize the class of *velocity-local* post-training losses whose parameter gradient takes the form of a weighted expectation over per-timestep squared velocity residuals:

$$\nabla_\theta \mathcal{L}_{\text{post}} = \mathbb{E}\!\left[w(x_t, t, c)\,\nabla_\theta \|v_\theta(x_t, t, c) - \tilde{v}(x_t, t, c)\|_2^2\right]$$

Detailed derivations confirm that NFT (reward-weighted flow-matching residual to $v^{\text{target}}$), AWM (FM-ELBO surrogate reducing the policy gradient to an advantage-weighted flow-matching residual plus velocity-space KL), and Diffusion-DPO (sigmoid-weighted local quadratic deviations from $v_{\text{ref}}$ on winner–loser pairs) all satisfy this definition. By contrast, Flow-GRPO is a non-example because its gradient propagates through a trajectory-level importance ratio over reverse SDE Gaussian transitions where $v_\theta$ enters only indirectly via the transition mean. This characterization defines the exact compatibility boundary and places NormGuard in the same output coordinate system as the base loss.

**2. One-Sided Reference-Budget Hinge Penalty: capping excess radial energy without over-constraining**

To counter the uniform velocity-norm inflation that amplifies the latent second moment by roughly $1+2\delta$ and distorts decoded luminance and chroma energy, the authors avoid symmetric MSE penalties that pull $v_\theta$ toward $v_{\text{ref}}$ in all directions. Instead, they introduce a one-sided relative squared-norm hinge that activates only when the fine-tuned velocity norm exceeds the reference budget:

$$\mathcal{R}_{\text{norm}}(\theta; x_t, t, c) = \lambda \cdot \max\!\left\{0,\; \frac{\|v_\theta(x_t, t, c)\|_2^2 - \|v_{\text{ref}}(x_t, t, c)\|_2^2}{\|v_{\text{ref}}(x_t, t, c)\|_2^2}\right\}$$

Normalizing by $\|v_{\text{ref}}\|_2^2$ balances the penalty scale across denoising timesteps, while the one-sided $\max\{0, \cdot\}$ leaves optimization completely unconstrained whenever $\|v_\theta\|_2^2 \le \|v_{\text{ref}}\|_2^2$. Unlike standard KL regularization that isotropically penalizes both directional and radial drift, this single-hyperparameter ($\lambda > 0$) hinge targets only the surplus radial energy responsible for over-sharpening and color shift.

**3. Radial-Directional Decoupled Update: preserving reward via adjoint-grounded radial gradients**

The safety of suppressing norm growth during training rests on both adjoint sensitivity analysis and gradient geometry. Under a multiplicative perturbation $v_\theta \mapsto (1+\varepsilon)v_\theta$, the first-order reward change is governed by the per-timestep sensitivity $S(t) = v_\theta(x_t, t)^\top a(t)$, where $a(t) = \partial R / \partial x_t$ is the reward adjoint state. Across 6,400 samples on SD3.5-Medium with PickScore and HPSv2, $S(t)$ exhibits strong per-sample sign and magnitude heterogeneity with a near-zero batch mean (noise-to-signal ratio $\sigma / |\mu|$ between $3\times$ and $100\times$), confirming that uniform norm scaling carries no coherent batch-level first-order reward signal. When the hinge is active, its parameter gradient is proportional to $J_\theta^\top v_\theta$, pulling an overly long velocity vector purely radially back toward the reference sphere without opposing tangential directional updates from $\mathcal{L}_{\text{base}}$ in the joint objective $\mathcal{L} = \mathcal{L}_{\text{base}} + \mathbb{E}[\mathcal{R}_{\text{norm}}]$.

### Loss & Training
The total objective simply adds the batch-averaged regularizer to any velocity-local base loss: $\mathcal{L} = \mathcal{L}_{\text{base}} + \mathbb{E}[\mathcal{R}_{\text{norm}}(\theta; x_t, t, c)]$. All runs are conducted in Flow-Factory on 8 GPUs using AdamW (weight decay $10^{-4}$, max grad norm 1.0) and LoRA fine-tuning (rank $r=32$ at 512 resolution for SD3.5-Medium; rank $r=64$ at 384 resolution for FLUX.2-klein-base-4B). The regularization weight is set to $\lambda = 1.0$ for NFT and DPO and $\lambda = 0.01$ for AWM, trained on PickScore prompts and evaluated on HPDv3 prompts.

## Key Experimental Results

### Main Results
Evaluated across all 7 configurations spanning 2 base models (SD3.5-M, FLUX.2-4B), 3 RL post-training methods (NFT, DPO, AWM), and 2 reward proxies (PickScore, HPSv2). Pairwise image quality is judged by both Qwen3.5-35B-A3B and GPT-4.1 across six realism axes (averaged over 3 seeds × 300 samples), alongside forensic photorealism via Forensic-Chat (`RealScore`):

| Reward | Base Model | Method | Reward (Bas.→Ours) | Qwen3.5 Win% (Bas./Ours/Tie) | GPT-4.1 Win% (Bas./Ours/Tie) | RealScore (Bas.→Ours) |
|---|---|---|---|---|---|---|
| PickScore | SD3.5-M | NFT | 0.869 → 0.866 | 35% / **64%** / 1% | 30% / **67%** / 2% | 0.248 → **0.310** |
| PickScore | SD3.5-M | DPO | 0.849 → **0.851** | 28% / **68%** / 4% | 20% / **47%** / 33% | 0.468 → **0.472** |
| PickScore | SD3.5-M | AWM | 0.869 → **0.880** | 28% / **72%** / 0% | 23% / **73%** / 4% | **0.283** → 0.269 |
| PickScore | FLUX.2-4B | NFT | 0.905 → **0.910** | 38% / **47%** / 15% | 46% / **51%** / 3% | 0.239 → **0.274** |
| PickScore | FLUX.2-4B | AWM | 0.886 → 0.886 | 41% / **59%** / 0% | 38% / **55%** / 7% | 0.277 → **0.320** |
| HPSv2 | SD3.5-M | NFT | 0.308 → **0.309** | 42% / **58%** / 0% | 47% / **52%** / 1% | 0.218 → **0.299** |
| HPSv2 | FLUX.2-4B | NFT | 0.315 → 0.311 | 36% / **63%** / 1% | 36% / **60%** / 4% | 0.240 → **0.274** |

### Ablation Study
Ablations on FLUX.2-4B + NFT + PickScore examine few-step inference robustness, comparison against early stopping, and complementarity with KL regularization:

| Ablation Axis | Config | PickScore↑ | RealScore↑ | MLLM Win% / Score↑ | Note |
|---|---|---|---|---|---|
| Few-step | 28 steps (Default) | — | 0.239 → **0.274** | 38% vs **47%** (Tie 15%) | +9% win-rate margin |
| Few-step | 10 steps | — | 0.233 → **0.264** | 39% vs **61%** (Tie 0%) | Margin widens to +22% |
| Few-step | 4 steps | — | 0.189 → **0.221** | 40% vs **60%** (Tie 0%) | Baseline RealScore drops sharply; Ours stays steadier |
| Early stopping | Baseline Iter 160 | 0.8978 | 0.259 | 6.08 | Higher realism than Iter 200 baseline |
| Early stopping | Baseline Iter 180 | 0.9010 | 0.252 | 5.99 | Reward rises while realism declines |
| Early stopping | Baseline Iter 200 | 0.9053 | 0.240 | 6.05 | Full baseline suffers over-optimization |
| Early stopping | Ours Iter 200 | **0.9103** | **0.274** | **6.16** | Dominates all earlier baseline checkpoints |
| KL complementarity | $\beta_{\text{KL}}=0.001, \lambda=0 \to 1.0$ | 0.9034 → 0.8993 | 0.256 → **0.329** | — | Strong KL + NormGuard yields large realism gain |
| KL complementarity | $\beta_{\text{KL}}=0.0001, \lambda=0 \to 1.0$ | 0.9004 → **0.9110** | 0.270 → **0.278** | — | Improves both reward and realism under mild KL |
| KL complementarity | $\beta_{\text{KL}}=0, \lambda=0 \to 1.0$ | 0.8978 → **0.9103** | 0.259 → **0.274** | — | Effective standalone without KL |

### Key Findings
- **Consistent quality gains with near-vertical reward preservation**: Both Qwen3.5 and GPT-4.1 prefer NormGuard across all 7 configurations, and RealScore improves in 6 out of 7 (only SD3.5-M + AWM trades a minor RealScore dip of 0.283→0.269 for a 72%/73% MLLM win rate). Reward changes stay within $-0.003$ to $+0.011$ on PickScore and $-0.004$ to $+0.001$ on HPSv2.
- **Image-space energy measurements confirm the causal chain**: Naive RL inflates $\mathrm{YC_bC_r}$ luminance AC energy $E_{\text{lum}}$ by 24% and 46% in the two measured settings and shifts chroma energy $E_{\text{chroma}}$ away from the pretrained reference; NormGuard markedly curtails both deviations.
- **Gains amplify under few-step inference**: Reducing ODE steps from 28 to 10 and 4 enlarges integration step sizes and magnifies discretization errors from inflated velocity norms, causing baseline RealScore to plunge from 0.239 to 0.189 while NormGuard widens its MLLM win-rate advantage from +9% to over +20%.
- **Distinct from early stopping, complementary to KL, and robust to $\lambda$**: At iteration 200, NormGuard beats every earlier baseline checkpoint (160/180/200) on PickScore, RealScore, and MLLM score simultaneously. Adding $\lambda=1.0$ improves RealScore across every $\beta_{\text{KL}} \in \{0, 10^{-4}, 10^{-3}\}$, and sweeping $\lambda \in \{0.1, 1, 10\}$ outperforms $\lambda=0$ throughout, peaking at $\lambda=1$ with only mild early over-regularization at $\lambda=10$.

## Highlights & Insights
- **Connecting an internal velocity statistic to human-visible artifacts via an energy budget**: Linking a 5%–15% per-step velocity-norm inflation through displacement integration and Parseval's identity directly to excess luminance and chroma AC energy gives a crisp, quantitative explanation for RL over-sharpening and color drift.
- **Disciplined two-step diagnosis before proposing a regularizer**: Testing CFG-style inference renormalization first (exposing weight co-adaptation) and then computing 6,400-sample adjoint sensitivities (showing batch-level radial reward neutrality) makes the training-time hinge design feel inevitable rather than ad hoc.
- **Minimal, zero-inference-overhead regularizer with broad transferability**: Adding a single scalar hinge term requires only a few lines of code and no extra inference compute, and the same reference-norm budget principle transfers naturally to video or audio flow-matching RL post-training where radial overshoot manifests as temporal flicker or spectral harshness.

## Limitations & Future Work
- **Underlying training dynamics of norm inflation remain open**: The paper documents and mitigates the 5%–15% radial inflation across algorithms, but explaining *why* RL optimization systematically pushes $\|v_\theta\|$ upward is left for future study.
- **Reward neutrality holds only at first order and at the batch level**: Per-sample radial perturbations do affect individual rewards before averaging out across prompts, so capping all samples strictly at $\|v_{\text{ref}}\|$ could be slightly conservative for prompts that legitimately require high-contrast aesthetics.
- **Scope limited to velocity-local objectives**: NormGuard is derived and validated for velocity-local losses (NFT, AWM, DPO); extending norm-budget control to trajectory-level policy-ratio methods like Flow-GRPO, or exploring timestep-adaptive norm budgets, remains future work.

## Related Work & Insights
- **vs STIV (CFG-Renormalization)**: STIV eliminates CFG oversaturation by rescaling the guided velocity back to the conditional norm at inference time. This paper shows that the same inference-time rescaling fails for RL-fine-tuned models because norm inflation is co-adapted into the weights, motivating a training-time hinge instead.
- **vs KL Regularization ($\|v_\theta - v_{\text{ref}}\|^2$)**: Standard velocity-space KL isotropically penalizes both directional and radial deviations, potentially dampening reward-aligned updates. NormGuard constrains only excess radial growth while leaving directional changes free, and experiments confirm the two penalties are additive and complementary.
- **vs RealGen / GARDO / GRPO-Guard**: RealGen replaces preference rewards with detector-based realism rewards, while GARDO and GRPO-Guard rely on gated adaptive regularization or regulated ratio clipping. NormGuard requires no extra detector or modified exploration scheme, intervening purely on velocity-norm geometry and composing orthogonally with those approaches.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Pinpoints a clean velocity-norm inflation signature in flow-matching RL and backs a minimal training-time hinge with energy and adjoint analyses.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Strong coverage across 2 models, 3 RL methods, 2 rewards, dual MLLM + forensic judges, and targeted ablations, though trajectory-level Flow-GRPO is left untested.
- Writing Quality: ⭐⭐⭐⭐⭐ Tightly argued, mathematically restrained yet clear, with diagnostics that lead directly to the proposed method.
- Value: ⭐⭐⭐⭐⭐ Drop-in, zero-inference-cost regularization that practically mitigates visual reward hacking in flow-matching post-training pipelines.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] CAT-Flow: Curvature-Adaptive sTeps for Flow Matching](cat-flow_curvature-adaptive_steps_for_flow_matching.md)
- [\[NeurIPS 2025\] Composite Flow Matching for Reinforcement Learning with Shifted-Dynamics Data](../../NeurIPS2025/image_generation/composite_flow_matching_for_reinforcement_learning_with_shifted-dynamics_data.md)
- [\[ICLR 2026\] Flow Matching with Injected Noise for Offline-to-Online Reinforcement Learning](../../ICLR2026/image_generation/flow_matching_with_injected_noise_for_offline-to-online_reinforcement_learning.md)
- [\[NeurIPS 2026\] Edit-R2: Context-Aware Reinforcement Learning for Multi-Turn Image Editing](../../NeurIPS2026/image_generation/edit-r2_context-aware_reinforcement_learning_for_multi-turn_image_editing.md)
- [\[ICLR 2027\] SALD: Self-Referenced Advantage Learning for Diffusion Models](sald_self-referenced_advantage_learning_for_diffusion_models.md)

</div>

<!-- RELATED:END -->
