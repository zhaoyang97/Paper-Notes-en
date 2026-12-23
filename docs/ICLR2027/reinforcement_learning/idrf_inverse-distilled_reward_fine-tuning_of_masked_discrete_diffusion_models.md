---
title: >-
  [Paper Note] IDRF: Inverse-Distilled Reward Fine-Tuning of Masked Discrete Diffusion Models
description: >-
  [ICLR 2027][Alignment / RLHF][Masked Discrete Diffusion] IDRF replaces intractable sequence-level KL penalties with inverse-distillation regularization and pairs it with clipped trajectory policy gradients, achieving high reward with up to 32x fewer denoising steps across DNA, image, and text generation while mitigating reward hacking.
tags:
  - ICLR 2027
  - Alignment / RLHF
  - Masked Discrete Diffusion
  - Reward Fine-Tuning
  - Inverse Distillation
date: 2026-12-19
content_hash: df12dddf4f0de5fa
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/reinforcement_learning/idrf_inverse-distilled_reward_fine-tuning_of_masked_discrete_diffusion_models/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/reinforcement_learning/idrf_inverse-distilled_reward_fine-tuning_of_masked_discrete_diffusion_models/) for clean math rendering, diagrams, and cross-venue search.

# IDRF: Inverse-Distilled Reward Fine-Tuning of Masked Discrete Diffusion Models

**Conference**: ICLR 2027  
**arXiv**: [2610.03641](https://arxiv.org/abs/2610.03641)  
**OpenReview**: [https://openreview.net/forum?id=SfJkTpXA6p](https://openreview.net/forum?id=SfJkTpXA6p)  
**Area**: Reinforcement Learning  
**Keywords**: masked discrete diffusion, reward fine-tuning, inverse distillation, few-step sampling, policy gradient  
**Web**: [https://en.papernotes.org/ICLR2027/reinforcement_learning/idrf_inverse-distilled_reward_fine-tuning_of_masked_discrete_diffusion_models/](https://en.papernotes.org/ICLR2027/reinforcement_learning/idrf_inverse-distilled_reward_fine-tuning_of_masked_discrete_diffusion_models/)  

## TL;DR
To overcome intractable sequence likelihoods and reward hacking when fine-tuning masked discrete diffusion models (MDMs) in the few-step regime, IDRF replaces the sequence-level KL penalty with inverse-distillation regularization and combines it with clipped policy gradients on the student's own trajectories, achieving high reward with up to $32\times$ fewer denoising steps across DNA, image, and text generation while preserving sample quality.

## Background & Motivation
Masked diffusion models (MDMs) generate discrete sequences by unmasking tokens in parallel and have emerged as a strong alternative to autoregressive models across language, biological sequence design, and discrete image synthesis. Adapting a pretrained MDM to downstream objectives—such as enhancer DNA activity, image attributes, or review sentiment—typically relies on reward fine-tuning. However, optimizing a terminal reward alone induces severe reward hacking: DNA sequences exploit the activity oracle while losing chromatin accessibility and collapsing into thymine-free repeats, images blur, and text reviews degenerate into repetitive loops that rarely emit an `EOS` token.

Reverse-KL regularization toward a pretrained reference is the standard safeguard against reward hacking, yet an MDM's sequence likelihood marginalizes over all denoising trajectories and is intractable. Prior reward fine-tuning methods either rely on likelihood surrogates and evidence bounds (e.g., d1, wd1, SPG) or penalize KL divergence between per-step reverse transitions (e.g., DRAKES). The latter requires evaluating the reference along the rollout and ties regularization to the reference's many-step sampling path, preventing the student from operating with its own few-step sampler. Moreover, methods based on differentiable relaxations (e.g., DRAKES, Soft-Di[M]O) require differentiable rewards or even access to pretraining data.

This paper approaches the problem through inverse distillation (originally proposed in IDLM): because the frozen reference denoiser $f_{\mathrm{ref}}$ implicitly encodes the reference distribution, one can regularize the student at the sequence level without computing sequence likelihoods or running reference rollouts—simply by comparing the denoising NELBO of the frozen reference against that of a trainable auxiliary denoiser fitted to student samples. **Core idea: cast few-step masked discrete diffusion sampling as a finite-horizon MDP and jointly optimize a clipped leave-one-out policy gradient (RLOO) with an inverse-distillation regularizer on the student's own on-policy trajectories, enabling few-step reward fine-tuning without reference rollouts, pretraining data, or reward gradients.**

## Method

### Overall Architecture
IDRF initializes both the student generator $G_\theta$ and an auxiliary denoiser $f_\psi$ from the pretrained reference denoiser $f_{\mathrm{ref}}$, which remains frozen throughout training. At each iteration, the student executes an on-policy rollout from the fully masked sequence $\mathbf{m}^L$ using its own $K$-step sampler (ancestral or max-confidence decoding), recording intermediate masked states $x_{t_j}$ and the completed sequence $x_0$. The same rollout batch feeds two branches: the reward branch scores $x_0$ with the terminal reward $R(x_0)$ to compute leave-one-out advantages and a clipped policy-gradient loss $\mathcal{L}_{\mathrm{R}}$, while the inverse-distillation branch samples an intermediate state $x_{t_j}$, takes the student's soft prediction $\widetilde{x}=G_\theta(x_{t_j})$, freshly corrupts it, and computes the NELBO gap $\mathcal{L}_{\mathrm{ID}}$ between the frozen reference $f_{\mathrm{ref}}$ and the auxiliary $f_\psi$. Training alternates between updating the auxiliary $f_\psi$ to track student samples and updating the student $G_\theta$ to minimize $\mathcal{L}_{\mathrm{R}} + \lambda \mathcal{L}_{\mathrm{ID}}$.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Fully Masked Sequence m^L"] --> B["Few-Step MDP On-Policy Rollout<br/>Record intermediate x_tj and terminal x_0"]
    B --> C["Clipped Leave-One-Out Policy Gradient<br/>Compute L_R from terminal reward R(x_0)"]
    B --> D["On-Policy Soft-Target Inverse Distillation<br/>Freshly corrupt soft prediction G_theta(x_tj)"]
    D --> E["Frozen f_ref & Auxiliary f_psi<br/>Compute sequence-level NELBO gap L_ID"]
    C --> F["Joint Student Update G_theta<br/>Minimize L_R + lambda * L_ID"]
    E --> F
    E -->|Alternate to track student| G["Update Auxiliary Denoiser f_psi"]
```

### Key Designs

**1. Few-Step MDP On-Policy Rollout: framing few-step discrete denoising as a finite-horizon decision process**

Pretrained MDM references typically require over a hundred denoising steps, whereas the student is designed to run in a small budget of $K$ steps (such as 4 or 8). IDRF formalizes $K$-step sampling on a fixed grid $1 = t_K > \dots > t_0 = 0$ as a finite-horizon MDP: the state is $(k, x_{t_k})$, the action is the next state $x_{t_{k-1}}$ (copying already revealed positions and unmasking remaining positions via $G_\theta$ with reveal probability $b_k$ or max-confidence ranking), transitions are deterministic, and the sole reward $R(x_0)$ is received at $k=1$. Because transitions are deterministic and $b_k$ does not depend on $\theta$, the trajectory log-probability gradient depends only on the newly revealed token set $U_k$ at each step, eliminating any need to differentiate through discrete draws or through the reward function.

**2. Clipped Leave-One-Out Policy Gradient: unbiased, low-variance black-box reward optimization**

Plain REINFORCE on few-step trajectories suffers from high variance and instability when reusing rollout batches across multiple updates. Over $M$ rollouts drawn from $\theta_{\mathrm{old}}$, IDRF constructs a trajectory-independent leave-one-out baseline $A_i = R(x_0^{(i)}) - \frac{1}{M-1}\sum_{i' \neq i} R(x_0^{(i')})$ and optimizes a PPO-style clipped surrogate over all revealed positions:

$$
\mathcal{L}_{\mathrm{R}}(\theta) = -\frac{1}{M}\sum_{i=1}^{M}\sum_{k=1}^{K}\sum_{\ell \in U_k^{(i)}} \min\bigl\{\rho_{ik\ell} A_i,\ \operatorname{clip}(\rho_{ik\ell}, 1 \pm \varepsilon)\, A_i\bigr\}
$$

where $\rho_{ik\ell} = G_\theta^\ell(x_0^{(i),\ell} \mid x_{t_k}^{(i)}) / G_{\theta_{\mathrm{old}}}^\ell(x_0^{(i),\ell} \mid x_{t_k}^{(i)})$. Under ancestral sampling, $-\nabla_\theta \mathcal{L}_{\mathrm{R}}$ at $\theta=\theta_{\mathrm{old}}$ is an unbiased estimate of the expected return gradient; under max-confidence decoding, the recorded reveal sets are held fixed while recomputing probabilities. When each batch is used for a single update (image and text tasks), all ratios equal one and clipping is inactive; when batches are reused (2 updates per batch in DNA design), clipping prevents destructive policy steps.

**3. On-Policy Soft-Target Inverse Distillation: a tractable sequence-level KL upper bound**

Minimizing the reference denoiser's NELBO alone cannot prevent mode collapse, because a degenerate student repeating a single easily denoised sequence still achieves low reference loss. Inverse distillation instead measures the NELBO gap between the frozen reference and the best denoiser fitted to the student distribution $p_\theta$:

$$
\mathcal{L}_{\mathrm{ID}}(\theta) = \mathcal{L}_{\mathrm{NELBO}}(f_{\mathrm{ref}}, p_\theta) - \min_{f} \mathcal{L}_{\mathrm{NELBO}}(f, p_\theta)
$$

In Proposition 1, the authors rewrite continuous-time SUBS masked denoising as any-order autoregressive prediction along a uniformly random reveal permutation $\sigma$, proving that with an optimal auxiliary denoiser, the population inverse-distillation loss upper-bounds the full sequence-level KL divergence $\mathcal{L}_{\mathrm{ID}}(\theta) \ge D_{\mathrm{KL}}(p_\theta \,\|\, p_{\mathrm{ref}})$ for any sequence length and any student sampler—extending IDLM's earlier single-token and joint-reverse-process results.

To obtain a practical differentiable regularizer without reference rollouts, IDRF reuses the student's on-policy rollout states $x_{t_j}$ ($j \sim \mathcal{U}\{1,\dots,K\}$), treats the student's prediction $\widetilde{x} = G_\theta(x_{t_j})$ (one-hot at revealed positions) as a soft target on the simplex, draws a fresh masked context $z$ whose visible tokens are sampled from $\widetilde{x}$, and computes the soft-target NELBO gap between $f_{\mathrm{ref}}$ and $f_\psi$. A semi-gradient update holds rollout states and sampled contexts fixed so gradients flow only through $\widetilde{x}$. Corollary 1 shows that under an optimal auxiliary, this surrogate upper-bounds $D_{\mathrm{KL}}(\bar{q}_\theta \,\|\, p_{\mathrm{ref}})$ for the mixture $\bar{q}_\theta$ of one-step completion laws along the student's rollouts (with the $j=1$ component equaling $p_\theta$). Ablations confirm that evaluating on on-policy rollout states $x_{t_j}$ is critical: forward-masking completed samples $x_0$ degrades performance sharply due to state-distribution mismatch.

### Loss & Training
Training solves the alternating min–max objective:

$$
\min_\theta \max_\psi \; \mathcal{L}_{\mathrm{R}}(\theta) + \lambda_{\mathrm{ID}} \, \mathbb{E}_{j, x_{t_j}} \bigl[ \mathcal{L}_{\mathrm{NELBO}}(f_{\mathrm{ref}}, \widetilde{x}) - \mathcal{L}_{\mathrm{NELBO}}(f_\psi, \widetilde{x}) \bigr]
$$

Each iteration first updates $f_\psi$ on the student's on-policy states to track $p_\theta$, then updates $G_\theta$ on the rollout batch. Task-specific configurations are:
- **Regulatory-DNA design**: $K=8$ steps (vs. 128 for baselines), $\lambda_{\mathrm{ID}}=0.2$, 256 rollouts/iter, 4 auxiliary / 2 student updates per iter, AdamW with lr $10^{-4}$, $\varepsilon=0.2$, 500 iterations on one RTX 6000.
- **CLIP-guided MaskGIT**: $K=4$ ancestral steps plus one cleanup call (vs. 128-step reference), $\lambda_{\mathrm{ID}}=0.5$, no CFG during training ($w=0$), 64 rollouts/iter (16 groups $\times$ 4), 1 auxiliary / 1 student update per iter, AdamW with lr $3\times 10^{-5}$, 80 iterations.
- **Amazon review sentiment steering**: $K=16$ or $32$ steps (vs. 128-step reference), $\lambda_{\mathrm{ID}}=0.01$, global batch 64 rollouts across 8 A100 GPUs, 1 auxiliary / 1 student update per iter, Adam with lr $10^{-6}$, 10,000 updates.

## Key Experimental Results

### Main Results
IDRF is evaluated across three discrete diffusion modalities: biological sequences, images, and text.

**Table 1: Regulatory-DNA design (HepG2 enhancers, 640 sequences $\times$ 3 seeds, mean)**

| Method | Pred-Activity ↑ | ATAC-Acc (%) ↑ | 3-mer Corr. ↑ | Log-Lik ↑ | Entropy | Steps ↓ |
|--------|-----------------|----------------|---------------|-----------|---------|---------|
| Reference (pretrained) | 0.18 | 2.0 | -0.042 | -262 | 1.340 | 128 |
| CFG | 5.02 | 91.7 | 0.743 | -265 | 1.259 | 128 |
| DRAKES | 5.61 | 92.3 | **0.887** | -264 | 1.293 | 128 |
| SEPO + GF | **7.66** | 47.4 | 0.640 | -248 | 1.177 | 128 |
| SDPO (Han et al.) | 6.30 | 94.8 | 0.900 | -246 | -- | 128 |
| **IDRF (ancestral, Ours)** | 7.22 | **95.3** | 0.683 | -257 | 1.255 | **8** |
| **IDRF (max-conf, Ours)** | 7.31 | 92.3 | 0.718 | -253 | 1.243 | **8** |
| RLOO w/o $\mathcal{L}_{\mathrm{ID}}$ | 7.68 | 37.8 | 0.378 | -204 | 1.036 | 8 |

**Table 2: CLIP-guided MaskGIT generation (10 ImageNet classes, 1,000 images; CLIP optimized, others held out)**

| Method | Steps ↓ | CLIP ↑ | ImageReward ↑ | PickScore ↑ | HPSv2.1 ($\times 100$) ↑ |
|--------|---------|--------|---------------|-------------|--------------------------|
| Reference ($w=0$) | 4 | 14.00 | -2.17 | 18.24 | 14.67 |
| Reference ($w=3$) | 128 | 23.11 | -0.73 | 21.10 | 25.05 |
| ReDGE ($w=3$, +400 inference grad steps) | 20 | **37.77** | 0.30 | 21.38 | 25.98 |
| RLOO w/o $\mathcal{L}_{\mathrm{ID}}$ | 4 | 26.12 | -0.49 | 20.61 | 22.57 |
| **IDRF (Ours, $w=0$)** | **4** | 27.74 | **0.88** | **22.11** | **27.72** |

**Table 3: Sentiment steering on Amazon Fashion reviews ($\log P(1\star)$ optimized, others held out; GM is gradient-moment distance to real one-star reviews)**

| Method | Steps ↓ | $\log P(1\star)$ ↑ | GenPPL ↓ | Length | EOS (%) ↑ | Norm. ent. ↑ | GM ↓ |
|--------|---------|--------------------|----------|--------|-----------|--------------|------|
| Real one-star | -- | -0.950 | 53.3 | 32.2 | 100.0 | 0.948 | 0.03 |
| MDLM Reference | 128 | -5.070 | 91.7 | 27.8 | 100.0 | 0.955 | 2.45 |
| RLOO w/o $\mathcal{L}_{\mathrm{ID}}$ | 32 | **-0.008** | 76.9 | 126.8 | 9.4 | 0.719 | 28.81 |
| **IDRF (Ours, 32 steps)** | 32 | -0.044 | **65.4** | 44.1 | **100.0** | 0.902 | **10.86** |
| **IDRF (Ours, 16 steps)** | **16** | -0.031 | 107.3 | 37.4 | **100.0** | **0.922** | 11.44 |

### Ablation Study
**Table 4: State selection for $\mathcal{L}_{\mathrm{ID}}$ in regulatory-DNA design ($K=8$)**

| Sampler | $\mathcal{L}_{\mathrm{ID}}$ State | Pred-Activity ↑ | ATAC-Acc (%) ↑ | 3-mer Corr. ↑ | Log-Lik |
|---------|-----------------------------------|-----------------|----------------|---------------|---------|
| Ancestral | on-policy $x_{t_j}$ (IDRF) | **7.22** | **95.3** | **0.683** | -257 |
| Ancestral | forward-masked $x_0$ | 5.89 | 52.5 | 0.273 | -261 |
| Max-conf | on-policy $x_{t_j}$ (IDRF) | **7.31** | **92.3** | **0.718** | -253 |
| Max-conf | forward-masked $x_0$ | 6.23 | 42.8 | 0.408 | -224 |

### Key Findings
- **Inverse distillation prevents reward hacking across all three modalities**: Removing $\mathcal{L}_{\mathrm{ID}}$ drops DNA ATAC-Acc from 95.3% to 37.8% (and 0.1% at 128 steps, with over 99.3% of sequences completely devoid of thymine), lowers 4-step MaskGIT ImageReward to -0.49 with blurry outputs, and causes 90.6% of text reviews to omit `EOS` and hit the 127-token limit (median word repetition 66% vs. 14% for IDRF).
- **On-policy rollout states are essential**: Evaluating $\mathcal{L}_{\mathrm{ID}}$ on forward-masked completed samples $x_0$ instead of rollout states $x_{t_j}$ reduces ATAC-Acc by 42.8 and 49.5 percentage points under ancestral and max-confidence samplers, respectively, highlighting the importance of regularizing states actually visited by the few-step sampler.
- **Few-step student surpasses many-step guided references**: On MaskGIT, 4-step IDRF without classifier-free guidance ($w=0$) outperforms the 128-step $w=3$ reference ($32\times$ step reduction) and inference-time ReDGE (400 reward-gradient steps per image) on every held-out preference metric (ImageReward, PickScore, HPSv2.1).
- **Standard likelihood/perplexity metrics can miss collapse**: In DNA design, collapsed reward-only models achieve higher estimated Log-Lik (-204 and -163) than all healthy models; in text, unterminated repetitive RLOO outputs score lower GenPPL (76.9) than the 128-step reference (91.7). Held-out domain and distributional diagnostics (ATAC-Acc, EOS rate, GM distance) are necessary to detect hacking.

## Highlights & Insights
- **Tractable sequence-level KL surrogate via denoising loss gap**: Repurposing IDLM's inverse distillation as a reward fine-tuning regularizer—backed by Proposition 1 for arbitrary sequence lengths and samplers—bypasses both intractable MDM likelihoods and reference-model rollout coupling.
- **Dual-use on-policy trajectories**: Reusing the same few-step student rollouts for both black-box policy gradients and soft-target inverse distillation unifies step reduction and reward alignment in a single fine-tuning loop, requiring neither pretraining data nor differentiable rewards.
- **Rigorous baseline verification**: When re-evaluating SEPO, the authors uncovered a channel-selection mismatch in its public evaluation notebook (selecting GM12878 output 0 rather than HepG2 output 1) and transparently reported common-protocol metrics alongside published values, while also documenting how Log-Lik and GenPPL fail under reward hacking.
- **Transferability**: The frozen-reference vs. fitted-auxiliary denoising gap is a general recipe that can be transferred to post-training other discrete or hybrid generative models with intractable marginal likelihoods, such as unified discrete multimodal diffusion or discrete flow matching for proteins and graphs.

## Limitations & Future Work
- **Min–max adversarial instability and compute overhead**: As the authors note, alternating updates between the student and the auxiliary denoiser form an adversarial min–max game that is sensitive to the update ratio (4:2 for DNA vs. 1:1 for image/text) and learning rates, and the auxiliary model adds memory and training cost.
- **Gap between surrogate and endpoint KL guarantees**: While Proposition 1 bounds $D_{\mathrm{KL}}(p_\theta \,\|\, p_{\mathrm{ref}})$ for the population loss, the practical trajectory surrogate bounds KL for the mixture $\bar{q}_\theta$ of one-step completion laws rather than directly controlling the exact multi-step endpoint distribution $p_\theta$.
- **Scale and complex reasoning remain untested**: Experiments use moderate-scale backbones (DRAKES DNA model, Halton-MaskGIT-L, OpenWebText MDLM); scaling IDRF and its auxiliary denoiser to multi-billion-parameter diffusion LLMs (e.g., LLaDA, Dream) on long-horizon math or coding reasoning tasks is left to future work.

## Related Work & Insights
- **vs IDLM (Li et al., 2026)**: IDLM uses inverse distillation purely for distribution-matching distillation to mimic a teacher, with KL bounds proved only for single tokens and joint reverse processes; IDRF turns inverse distillation into a KL regularizer for reward fine-tuning, extends the sequence-level KL bound to arbitrary lengths and samplers, and pairs it with few-step trajectory RLOO.
- **vs DRAKES (Wang et al., 2025a)**: DRAKES backpropagates differentiable rewards via Gumbel-softmax relaxations and penalizes per-step reverse-transition KL against the reference, tying it to differentiable rewards and 128-step reference trajectories; IDRF handles black-box rewards without reference rollouts and achieves higher DNA activity (7.22 vs. 5.61) and accessibility (95.3% vs. 92.3%) in 8 steps.
- **vs d1 / SPG / TraceRL**: These diffusion-LLM RL methods address intractable likelihoods via denoising approximations, sandwiched evidence bounds, or recorded-trajectory policy gradients, typically operating at many sampling steps; IDRF directly targets the few-step regime with a sequence-level inverse-distillation safeguard.
- **vs Diff-Instruct++ / DMDR / Soft-Di[M]O**: Continuous diffusion has combined distribution matching with RL, while discrete image Soft-Di[M]O relies on real images and differentiable rewards; IDRF brings joint few-step distillation and reward fine-tuning to general masked discrete diffusion without pretraining data or reward gradients.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Turning inverse distillation into a sequence-level KL regularizer with a general sequence-length bound and pairing it with few-step MDP policy gradients is clean and well-motivated.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Strong multi-modal coverage across DNA, images, and text with convincing held-out metrics and ablations, though large-scale diffusion LLMs remain untested.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear theoretical presentation, disciplined claims, and transparent reporting of baseline evaluation discrepancies and limitations.
- Value: ⭐⭐⭐⭐⭐ Provides a general, likelihood-free, gradient-free, and reference-rollout-free pathway for few-step alignment of discrete diffusion models.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Fine-Tuning on Self-Generated and Reward-Weighted Data: Learning Dynamics, Convergence Rates, and Benefits of Off-Policyness](fine-tuning_on_self-generated_and_reward-weighted_data_learning_dynamics_converg.md)
- [\[ICLR 2027\] Hyperbolic Inverse Reinforcement Learning](hyperbolic_inverse_reinforcement_learning.md)
- [\[ICLR 2026\] SPG: Sandwiched Policy Gradient for Masked Diffusion Language Models](../../ICLR2026/reinforcement_learning/spg_sandwiched_policy_gradient_for_masked_diffusion_language_models.md)
- [\[ICLR 2026\] Proximal Supervised Fine-Tuning](../../ICLR2026/reinforcement_learning/proximal_supervised_fine-tuning.md)
- [\[CVPR 2026\] PlannerRFT: Reinforcing Diffusion Planners through Closed-Loop and Sample-Efficient Fine-Tuning](../../CVPR2026/reinforcement_learning/plannerrft_reinforcing_diffusion_planners.md)

</div>

<!-- RELATED:END -->
