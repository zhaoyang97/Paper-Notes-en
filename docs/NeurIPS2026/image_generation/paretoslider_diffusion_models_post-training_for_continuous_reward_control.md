---
title: >-
  [Paper Note] ParetoSlider: Diffusion Models Post-Training for Continuous Reward Control
distinctions: [Oral]
description: >-
  [NeurIPS2026][Image Generation][Multi-Objective RL] ParetoSlider trains a single flow-matching model with continuous preference conditioning and per-reward advantage normalization, enabling inference-time control along a learned approximation of the Pareto front.
tags:
  - Image Generation
  - Image Generation
  - Multi-Objective RL
  - Flow Matching
  - Pareto Front
date: 2026-10-28
content_hash: eb93bbdb84e1ad01
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/image_generation/paretoslider_diffusion_models_post-training_for_continuous_reward_control/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/image_generation/paretoslider_diffusion_models_post-training_for_continuous_reward_control/) for clean math rendering, diagrams, and cross-venue search.

# ParetoSlider: Diffusion Models Post-Training for Continuous Reward Control

**Conference**: NeurIPS 2026  
**arXiv**: [2604.20816](https://arxiv.org/abs/2604.20816)  
**Paper**: [https://arxiv.org/abs/2604.20816](https://arxiv.org/abs/2604.20816)  
**Area**: Image Generation  
**Keywords**: Diffusion Models, Multi-Objective Reinforcement Learning, Flow Matching, Pareto Front, Continuous Preference Control  
**Web**: [https://en.papernotes.org/NeurIPS2026/image_generation/paretoslider_diffusion_models_post-training_for_continuous_reward_control/](https://en.papernotes.org/NeurIPS2026/image_generation/paretoslider_diffusion_models_post-training_for_continuous_reward_control/)  

## TL;DR
ParetoSlider uses continuous preference vectors and per-reward advantage normalization to post-train a flow-matching model on multiple objectives, letting one model adjust reward trade-offs along a learned approximation of the Pareto front at inference time without retraining.

## Background & Motivation
Reinforcement Learning (RL) post-training has emerged as the cornerstone for aligning visual generative models with nuanced human intent, optimizing criteria such as prompt alignment, aesthetic quality, and structural fidelity. However, practical generative applications are almost never governed by a single scalar objective. In instruction-based image editing, for instance, a model must simultaneously maximize adherence to the edit prompt while preserving the identity and background of the source image. Similarly, in creative synthesis, photorealism directly competes with stylized art forms such as sketching or watercolor rendering. Pushing for one objective inevitably degrades the competing one.

Fixed-weight early scalarization combines raw rewards into one score before estimating advantages. Each trained model targets one preset trade-off, and training and storing more fixed-weight models costs more. Sweeping CFG scales at inference can also change edit strength, but the paper observes oversaturation or artifacts at high scales. Per-step gradient guidance is a different alternative whose extra cost comes from optimization during sampling.

ParetoSlider separates two questions: how the model knows the user's preference before generating, and how training avoids letting the most variable raw reward dominate. **Core idea: condition denoising on continuous preferences, estimate group-relative advantages separately for each reward, and then weight the DiffusionNFT losses by preference so that one model can adjust the learned trade-offs at inference time.**

## Method

### Overall Architecture
ParetoSlider lets one diffusion model change its outputs with the requested trade-off instead of training a model for each compromise. The relative weights for its $M$ rewards form a preference vector $\boldsymbol{\omega}$: the weights are nonnegative and sum to 1. This vector controls the learned trade-off; it does not guarantee a truly Pareto-optimal solution for every choice.

During training, Lightweight Preference Injection enables Preference-Conditioned Group Generation: the policy independently denoises $K$ samples under the same input condition $c$ (prompt, or source image and edit instruction) and sampled preference. Reward models score only the finished samples. Per-Reward Advantage Estimation gives each sample's relative standing in the group, and the Preference-Weighted Policy Update trains the model on those signals. At inference time the trained model takes the user's preference and runs standard denoising, without reward scoring or policy updates.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Training: input condition<br/>and sampled preference"] --> B["Lightweight Preference Injection<br/>Modulate the denoising backbone"]
    B --> C["Preference-Conditioned Group Generation<br/>Independent draws with shared conditions"]
    C --> D["Per-Reward Advantage Estimation<br/>Score and normalize independently"]
    C -->|Generated samples| E["Preference-Weighted Policy Update<br/>Forward noising and loss aggregation"]
    D -->|Per-channel advantages| E
    A -->|Preference weights| E
    E --> F["Trained conditioned model"]
    G["Inference: input condition<br/>and user preference"] --> F
    F --> H["Standard denoising output"]
```

### Key Designs

**1. Lightweight Preference Injection: Letting the denoiser see the user's choice**

Putting the preference only in the loss would leave the denoiser without access to the user's choice at inference time. ParetoSlider freezes the pretrained backbone weights and trains only the attention layers' low-rank adapters (LoRA) and the lightweight preference modules. The latter start with near-zero outputs, so the model begins close to the pretrained behavior.

SD3.5 Medium adds the output of a two-layer MLP to the shared timestep embedding, making the preference available to all 18 joint Transformer blocks. In a second path, sinusoidal encoding and a four-layer MLP produce a shared 1152-dimensional residual. Each block injects it after the image stream's feed-forward layer, modulated by the block's native adaptive layer normalization (AdaLN) gate. FluxKontext concatenates a projection of the sinusoidally encoded preference with pooled text features. A three-layer MLP (hidden width 2048) produces scale and shift corrections that are added only to text-side AdaLN in the 19 dual-stream blocks. LTX-2 19B reuses the shared residual path on the 3840-dimensional video stream with native feed-forward gates. The three backbones differ in where the preference enters; the subsequent reward processing is the same. For LTX-2, Appendix Table 3 lists “preference tokens” under trainable parameters, but its conditioning-method row and §4.2 both specify a shared block residual. The description here follows the latter two and does not equate it with the Token ablation in Figure 7.

**2. Preference-Conditioned Group Generation: Holding preference fixed within each group**

A continuous uniform Dirichlet distribution $\mathrm{Dir}(1,\ldots,1)$ does not hit the simplex vertices exactly. Training therefore replaces interior draws with single-objective vertices at a fixed probability; when $M>2$, it also explicitly samples edges that mix just two objectives using $\mathrm{Dir}(1,1)$. Each group holds $(c,\boldsymbol{\omega})$ fixed, and the current policy denoises from independent noise draws to obtain $K$ finished samples. All are scored against the same $M$ rewards, so within-group comparisons reflect differences between samples at one preference rather than differences between preferences.

**3. Per-Reward Advantage Estimation: Comparing samples before weighting the raw scores**

If the photorealism reward fluctuates more within a group, summing raw scores before normalization can let those fluctuations dominate the sample ranking. Late scalarization instead computes a separate within-group mean $\mu_m$ and standard deviation $\sigma_m$ for each reward channel $m$. Let $r_m^{(i)}$ be sample $i$'s raw score. Its group-relative advantage is:

$$A_m^{(i)} = \frac{r_m^{(i)} - \mu_m}{\sigma_m + \epsilon}$$

$\epsilon$ prevents division by zero. The preference determines how the group is generated but does not weight this calculation. A sample can have a positive advantage on photorealism and a negative one on sketch. Standardization reduces the effect of differences in units and variance; it does not guarantee that the rewards influence gradients equally.

**4. Preference-Weighted Policy Update: Aggregating DiffusionNFT losses only after computing them per objective**

The update does not compute likelihood ratios along the entire reverse denoising trajectory. DiffusionNFT takes the finished latent $x_0$, adds Gaussian noise at training timestep $t$ using $x_t=(1-t)x_0+t\xi$, and uses $v=\xi-x_0$ as the flow-matching target. The positive and negative implicit velocity branches move from the old policy velocity $v_{\mathrm{old}}$ along and against the current policy's change, respectively: $v_{\pm}=v_{\mathrm{old}}\pm\beta(v_\theta-v_{\mathrm{old}})$. The old policy is distinct from the frozen reference used for KL regularization.

Each advantage is clipped and mapped into $[0,1]$: $\rho_m^{(i)}=0.5+0.5\,\mathrm{clip}(A_m^{(i)}/\epsilon_{\mathrm{clip}},-1,1)$. A positive advantage gives more weight to the positive branch's error against the target velocity; a negative advantage favors the negative branch. Rewards share the same two branches for a given sample; only their mixing coefficients differ. Omitting sample indices on the velocities, the training objective is:

$$
\mathcal{L} = \frac{1}{K}\sum_{i=1}^K \sum_{m=1}^M \omega_m
\left[\rho_m^{(i)}\|v_+-v\|_2^2+(1-\rho_m^{(i)})\|v_--v\|_2^2\right]
+\lambda_{\mathrm{KL}}\mathcal{L}_{\mathrm{KL}}.
$$

Only here does $\omega_m$ weight the reward channels. Algorithm 1 implements $\mathcal{L}_{\mathrm{KL}}$ as the squared distance between the current and frozen reference models' velocity predictions. This term still applies at a single-objective vertex.

### A Worked Example
Figure 5 orders the LTX-2 weights as animation and photorealism. With the same prompt and model, $(1,0)$, $(0.5,0.5)$, and $(0,1)$ produce animation-oriented, balanced, and photorealism-oriented outputs, respectively. The midpoint $(0.5,0.5)$ conditions the denoiser at each step; it does not average the endpoints' video frames or model weights. No reward model is needed to select the outputs at inference time.

### Loss & Training
Section 3.3 and Appendix A.1 describe the old policy using an exponential moving average (EMA). Algorithm 1 also shows a snapshot before the inner loop and an EMA update at the end of the loop. Appendix Tables 1–3 give LoRA ranks of 32, 64, and 32 for SD3.5, FluxKontext, and LTX-2, respectively. The implicit velocity coefficient $\beta$ is 0.1 for all three; the KL coefficients $\lambda_{\mathrm{KL}}$ are 0.01, 0.01, and 0.1, respectively.

## Key Experimental Results

### Main Results
Appendix Tables 6–7 quantify text-to-image generation and instruction-based image editing. Figure 5 illustrates the LTX-2 animation–photorealism trade-off qualitatively; it is not part of those two quantitative tables. Hypervolume (HV) is the dominated area relative to $(0,0)$ after global min–max normalization per metric across methods within a task. It is unitless and higher is better, but it is neither a win rate nor directly comparable across tasks. The non-dominated count refers to evaluated points retained under the dominance rule in §3.2, not the number of globally optimal solutions.

The main text-to-image comparison uses PickScore and a structured sketch reward for training, then CLIPScore and Qwen2.5-VL for evaluation. Editing uses Qwen2.5-VL and CLIP image similarity for training, then GPT-4o-powered VIEScore for evaluation. In text-to-image, Fixed-Weights shares the initialization, hyperparameters, and 9-epoch budget, with a separate training run for each fixed weighting.

| Task & Scenario | Evaluation Metrics | Method | Hypervolume (HV) $\uparrow$ | Non-Dominated / Total Points $\uparrow$ |
|---|---|---|---|---|
| **Text-to-Image (T2I)**<br>SD3.5: Photorealism vs Sketch | CLIPScore (Realism) +<br>Qwen2.5-VL (Sketch) | **ParetoSlider (Single Model)**<br>Prompt Rewriting (Gemini 3)<br>FlowMulti (ckpt 300)<br>Fixed-Weights (5 separate models) | **0.870**<br>0.827<br>0.683<br>0.435 | **5 / 5**<br>2 / 3<br>1 / 1<br>2 / 5 |
| **Image-to-Image (I2I)**<br>FluxKontext: Adherence vs Preservation | VIEScore (GPT-4o)<br>(Adherence & Preservation) | **ParetoSlider (Single Model)**<br>Text-CFG Scale Sweep<br>Fixed-Weights (5 separate models)<br>Prompt Rewriting (Gemini 3)<br>Image-CFG Scale Sweep | **0.574**<br>0.561<br>0.516<br>0.459<br>0.395 | **5 / 5**<br>3 / 4<br>4 / 5<br>3 / 3<br>1 / 4 |

### Ablation Study
The SD3.5 photorealism–sketch ablations vary one design axis at a time. Figures 7–8 compare frontiers and sample outputs; the 0.870 above comes from the main comparison in Appendix Table 6, not from per-variant ablation HV results.

| Ablation axis | Variants | Reported observation |
|---|---|---|
| Preference injection (Fig. 7) | Shared, Per-block | Both transition more smoothly; Shared produces a better-spread frontier than Hybrid and Token |
| Preference injection (Fig. 7) | Hybrid, Token | Weaker control, with trade-offs clustering toward the dominant objective |
| Scalarization (Fig. 8) | Late scalarization | More evenly spaced operating points and smoother visual transitions |
| Scalarization (Fig. 8) | Early scalarization, Smooth Tchebycheff (STCH) | Similar overall frontier coverage, but intermediate preferences tend more toward photorealism |

### Key Findings
- **One model outperforms multiple fixed-weight models**: On text-to-image, one model reaches 0.870 HV versus 0.435 for five separately trained Fixed-Weights models. On image editing, the margin over the strongest baseline, Text-CFG, is smaller (0.574 versus 0.561). Appendix B's quantitative evaluation uses 100 test prompts and 5 preference points for ParetoSlider; it does not measure the entire continuous frontier. Video transitions are illustrated qualitatively (Fig. 5).
- **Similar coverage does not imply equally useful intermediate preferences**: Figure 8 compares examples at the same seed and training epoch. Late scalarization mainly improves visual transitions in the middle rather than substantially expanding overall coverage.
- **Direct modulation works better than preference tokens**: Figure 7 supports this empirical result but does not establish that attention discretizes continuous weights. Section 5.5 and Appendix A.1 use overlapping names for Hybrid; the table uses the labels from Figure 7 without assuming a one-to-one mapping to the §4.2 modules.

## Highlights & Insights
- **Sharing velocity branches is not the same as mixing rewards early**: Since the weights sum to 1, Eqs. (9)–(10) are equivalent to mixing the same two velocity errors with $\sum_m\omega_m\rho_m^{(i)}$. Mixing raw rewards before group normalization and clipping generally produces a different coefficient.
- **Control stays within standard denoising**: Changing the preference requires no retraining, checkpoint interpolation, or per-step gradient guidance. This does not establish zero additional latency or real-time response.
- **The training rule transfers across tasks, not the weights**: The three backbones are trained separately and receive preferences at different points in their architectures, but use the same grouped scoring, per-reward advantage estimation, and preference-weighted update.

## Limitations & Future Work
- **Vulnerability to Reward Proxy Quality**: The learned Pareto front is strictly bounded by the fidelity of the reward models. Flawed reward heuristics (e.g., a sketch metric responding to desaturation rather than structural stroke line art) can warp the entire trade-off frontier.
- **Scalability to High-Dimensional Simplices**: The experimental validation centers on $M=2$ and $M=3$ objectives. As the number of simultaneous criteria expands to higher dimensions (e.g., balancing aesthetic score, text fidelity, safety filtering, identity preservation, and diversity), dense coverage of simplex boundaries during sampling will demand higher sample budgets.
- **Linear scalarization does not guarantee full frontier coverage**: For the ideal weighted expected return in §4, Eq. (8), if all weights are strictly positive and a global maximum is attained exactly, any dominating policy would have a higher weighted return, so the maximizer is non-dominated. Zero weights can allow ties. Varying linear weights can also miss unsupported points in a non-convex attainable return set. This is a property of weighted sums, not a convergence proof for late-scalarization training: the group-normalized, clipped DiffusionNFT loss is not the raw weighted return. Figure 8 compares empirical coverage and transitions in one setting.

## Related Work & Insights
- **vs Flow-Multi & Parrot**: These methods select samples using Pareto criteria during training but do not condition inference on explicit reward weights. ParetoSlider takes the preference vector directly.
- **vs Rewarded Soups & Diffusion Blend**: These interpolation methods rely on multiple independently trained models. ParetoSlider changes the generation condition within one backbone and its post-trained weights.
- **vs CFG / Prompt Rewriting**: CFG scales can vary continuously; Table 7 evaluates only a finite sweep. The paper's prompt-rewriting baseline provides three rewrites. Neither takes the learned reward-preference weights as a direct input.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Pioneering integration of continuous preference conditioning with forward-process flow-matching and late-scalarization for diffusion post-training.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorously validated across three state-of-the-art DiT architectures (SD3.5, FluxKontext, LTX-2), evaluated using hypervolume metrics and held-out orthogonal evaluators.
- Writing Quality: ⭐⭐⭐⭐⭐ Lucid theoretical motivation, precise mathematical formulations, and thorough architectural ablation studies.
- Value: ⭐⭐⭐⭐⭐ Offers an immediately practical, highly scalable paradigm for user-centric multi-objective alignment in generative AI.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[CVPR 2026\] GDRO: Group-level Reward Post-training Suitable for Diffusion Models](../../CVPR2026/image_generation/gdro_group-level_reward_post-training_suitable_for_diffusion_models.md)
- [\[NeurIPS 2026\] Precise: SDE-Consistent Stochastic Sampling for RL Post-Training of Flow-Matching Models](https://en.papernotes.org/NeurIPS2026/image_generation/precise_sde-consistent_stochastic_sampling_for_rl_post-training_of_flow-matching/)
- [\[ECCV 2026\] Finite Difference Flow Optimization for RL Post-Training of Text-to-Image Models](https://en.papernotes.org/ECCV2026/image_generation/finite_difference_flow_optimization_for_rl_post-training_of_text-to-image_models/)
- [\[ECCV 2026\] Continuous Adversarial Flow Models](https://en.papernotes.org/ECCV2026/image_generation/continuous_adversarial_flow_models/)
- [\[CVPR 2026\] LeapAlign: Post-Training Flow Matching Models at Any Generation Step by Building Two-Step Trajectories](../../CVPR2026/image_generation/leapalign_post_training_flow_matching_models_at_any_generation_step.md)

</div>

<!-- RELATED:END -->
