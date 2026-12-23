---
title: >-
  [Paper Note] VR-JEPA: Learning Contrastive-State Latent Guidance for Generation-based Video Reasoning
description: >-
  [ICLR 2027][Video Generation][V-JEPA] VR-JEPA aligns a V-JEPA latent predictor with task-specific visual reasoning via localized contrastive-state learning and a skill-routed MoE to guide Wan2.2 video generation, boosting VBVR-Pro-Bench success from 50.3% to 56.0%.
tags:
  - ICLR 2027
  - Video Generation
  - V-JEPA
  - Video Reasoning
  - Contrastive Learning
date: 2026-12-19
content_hash: 1b508fff857f974a
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/video_generation/vr-jepa_learning_contrastive-state_latent_guidance_for_generation-based_video_re/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/video_generation/vr-jepa_learning_contrastive-state_latent_guidance_for_generation-based_video_re/) for clean math rendering, diagrams, and cross-venue search.

# VR-JEPA: Learning Contrastive-State Latent Guidance for Generation-based Video Reasoning

**Conference**: ICLR 2027  
**arXiv**: [2609.40129](https://arxiv.org/abs/2609.40129)  
**Area**: Video Generation  
**Keywords**: generation-based video reasoning, V-JEPA, localized contrastive-state learning, skill-routed mixture of experts, latent trajectory guidance  
**Web**: [https://en.papernotes.org/ICLR2027/video_generation/vr-jepa_learning_contrastive-state_latent_guidance_for_generation-based_video_re/](https://en.papernotes.org/ICLR2027/video_generation/vr-jepa_learning_contrastive-state_latent_guidance_for_generation-based_video_re/)  

## TL;DR
VR-JEPA aligns a V-JEPA latent predictor with visual reasoning logic through localized contrastive-state learning (LCL) and a skill-routed mixture of experts (SR-MoE), then uses its predicted latent rollouts to guide a Wan2.2 video generator, raising VBVR-Pro-Bench task success from 50.3% to 56.0% (+11.33% relative).

## Background & Motivation
Generating videos that depict intermediate state transitions and final solutions has emerged as a compelling paradigm for visual reasoning, as seen in Thinking with Video and VBVR-Wan2.2. Although modern video diffusion and flow-matching models produce visually realistic, temporally coherent footage, their denoising objective optimizes appearance plausibility rather than task correctness. As a result, generated rollouts often look convincing while moving the wrong object, violating physical or geometric constraints, or establishing an invalid inter-object relation. Pretrained world-model representations such as V-JEPA predict visual features instead of pixels and therefore encode rich spatiotemporal motion priors, making them attractive candidates for guiding video generation.

Adapting generic V-JEPA priors to visual reasoning exposes two concrete obstacles. First, capturing how scenes typically evolve is not equivalent to predicting how a scene *should* evolve to satisfy an instruction: solving a visual task often hinges on a few localized object movements or relational changes, while most background appearance details are incidental and dilute standard feature-prediction losses. Second, visual reasoning spans heterogeneous cognitive skills—ranging from physical dynamics and spatial planning to numerical comparison and abstract rule inference—which a single compact dense predictor struggles to model without interference.

This paper decouples task-relevant state evolution from pixel-level rendering by placing a lightweight Latent Reasoner in frozen V-JEPA 2.1 space ahead of a large video diffusion backbone. **Core idea: use dense V-JEPA feature discrepancies between successful reference videos and task-matched generated candidates to apply localized contrastive-state supervision, and combine it with an anchor-pretrained skill-routed mixture of experts to predict logically grounded latent trajectories that condition video synthesis.**

## Method

### Overall Architecture
VR-JEPA consists of two stages: a **Latent Reasoner** and a **Video Generator**. Given an initial scene image $x_0$ and a text instruction $c$, a frozen V-JEPA 2.1 encoder and a learnable state-token pooler compress $x_0$ into a compact initial latent state $Z_0$ (8 tokens of dimension 256). A 6-layer autoregressive predictor then rolls out $T=9$ future latent states $\widehat{\mathcal{Z}} = (Z_0, \widehat{Z}_1, \dots, \widehat{Z}_T)$ conditioned on $Z_0$, $c$, and up to $H=4$ recent predicted states. During Stage 1 training, LCL focuses contrastive supervision on the states and tokens where reference and generated trajectories diverge, while SR-MoE dynamically combines specialized skill experts. In Stage 2, the Latent Reasoner is frozen and its predicted rollout conditions the high-noise branch of a Wan2.2-14B DiT video generator via a dual-pathway Trajectory-Conditioning Interface (TCI) to synthesize the reasoning video $\widehat{V}$.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Initial Image x0 + Instruction c"] --> B["Frozen V-JEPA 2.1 Encoder<br/>+ Learnable Pooler → Z0"]
    B --> C["Skill-Routed Mixture of Experts<br/>7 Skill Experts + Entmax1.5 Routing"]
    C --> D["Autoregressive Latent Rollout<br/>Z0, Z1, ..., ZT"]
    E["Reference Video V+ &<br/>Matched Candidate V-"] --> F["Localized Contrastive-State Learning<br/>Quantile Residuals for Key States & Tokens"]
    F -->|Contrastive Supervision| C
    D --> G["Dual-Pathway Trajectory-Conditioning Interface<br/>Semantic Memory Cross-Attn + Modulation"]
    G --> H["Wan2.2-14B DiT Video Generator<br/>→ Reasoning Video V"]
```

### Key Designs

**1. Localized Contrastive-State Learning: isolating task-critical states and tokens via quantile residuals**

Pairwise comparisons between reference videos $V^+$ and task-matched candidates $V^-$ (sampled from VBVR-Wan2.2 under identical inputs) are noisy for two reasons: candidates sometimes solve the task correctly, and incidental global appearance shifts can dominate raw feature distances. LCL addresses both by computing per-position cosine discrepancies $D_{t,n}$ between dense frozen V-JEPA 2.1 features of $V^+$ and $V^-$ at each temporal index $t$, then subtracting the within-state $q$-quantile ($q=0.75$) and keeping only positive residuals $S_{t,n} = [D_{t,n} - \operatorname{Quantile}_q(D_{t,:})]_+$. This suppresses scene-wide visual drift and highlights localized structural or semantic errors.

Averaging residuals over the $N$ dense grid positions produces a state score $s_t$, which is linearly clipped between $\tau_{\min}=0.1$ and $\tau_{\mathrm{full}}=0.2$ into a state weight $a_t \in [0,1]$, automatically discarding states where the candidate already matches the reference. For active states ($a_t > 0$), LCL transfers the normalized spatial discrepancy map onto the $M=8$ pooled latent tokens using the pooler's multi-head cross-attention weights, assigning positive token weight $b_{t,m}$ only when a token's attention to discrepant regions exceeds the uniform $1/N$ baseline. Over the selected set $\Omega$ of active state-token pairs, a weighted cosine-distance margin loss pulls one-step predictions closer to $Z^+_{t,m}$ than to $Z^-_{t,m}$:

$$\mathcal{L}_{\mathrm{LCL}} = \frac{1}{|\Omega|} \sum_{(t,m) \in \Omega} a_t b_{t,m} \left[\mu + d(\widehat{Z}_{t,m}, Z^{+}_{t,m}) - d(\widehat{Z}_{t,m}, Z^{-}_{t,m})\right]_{+}$$

Here $d(\cdot,\cdot)$ is cosine distance, $\mu=0.05$ is the margin, and gradients are stopped through the weights and both targets. By filtering both time steps and latent tokens, LCL concentrates predictor capacity on the exact state transitions that determine task success.

**2. Skill-Routed Mixture of Experts: anchor-task specialization with label-free sparse routing**

A single dense predictor lacks the specialization needed to model diverse reasoning dynamics across visual domains. SR-MoE augments the final two blocks of the 6-layer predictor with $K=7$ lightweight bottleneck-adapter experts added in residual parallel to the shared FFN (with fixed residual coefficient $\alpha=1$). The seven experts correspond to visual discrimination (VIS), numerical reasoning (NUM), object identity and persistence (IDN), spatial reasoning and planning (SPA), physical dynamics (DYN), compositional reasoning (CMP), and abstract rule inference (ABS). To establish a meaningful skill basis, each expert is first pretrained individually on 7 disjoint representative anchor tasks (49 anchor tasks and 49,000 trajectories in total) while keeping the shared predictor frozen.

Across the full 100-task training corpus, SR-MoE learns a state-conditioned router without task-to-expert labels or auxiliary load-balancing losses. At each step, the router concatenates the mean current hidden state, mean previous state, their step-wise difference, and the task context, passing them through $\operatorname{Entmax}_{1.5}$ to produce normalized sparse expert weights:

$$r_t^{(\ell)} = \left[\bar{H}_t^{(\ell)};\,\bar{H}_{t-1}^{(\ell)};\,\bar{H}_t^{(\ell)} - \bar{H}_{t-1}^{(\ell)};\,g^{(\ell)}\right], \qquad \pi_t^{(\ell)} = \operatorname{Entmax}_{1.5}\!\left(f_{\mathrm{route}}^{(\ell)}(r_t^{(\ell)})\right)$$

Optimized solely through the latent prediction and LCL objectives, the router naturally concentrates on a single expert for pure tasks (e.g., 0.993 SPA on maze navigation; 0.998 CMP on LEGO assembly) while blending multiple experts for composite tasks (e.g., SPA + CMP on sliding puzzles; SPA + VIS + NUM on shortest directed-graph paths).

**3. Dual-Pathway Trajectory-Conditioning Interface: minimal-overhead guidance for Wan2.2 DiT**

Full fine-tuning of the 28.578B-parameter Wan2.2 DiT is costly and risks eroding generative fidelity. In Stage 2, VR-JEPA freezes the trained Latent Reasoner and adapts only the high-noise branch inherited from VBVR-Wan2.2 (keeping the low-noise branch intact) using rank-32 LoRA and a compact Trajectory-Conditioning Interface (TCI). TCI injects rollout information along two complementary pathways: a **semantic memory adapter** (11.807M parameters) that applies temporal self-attention over rollout states and projects them into keys and values queried by DiT video tokens via gated cross-attention, and a **rollout modulation adapter** (5.374M parameters) that predicts rollout-dependent residual offsets for the shift, scale, and residual-gate parameters of DiT self-attention and MLP blocks.

Together with the 38.093M-parameter latent predictor, VR-JEPA adds only 55.274M parameters over VBVR-Wan2.2—just 0.19% of the 28.578B DiT—while effectively steering video synthesis toward logically consistent trajectories.

### Loss & Training
Stage 1 trains the Latent Reasoner on 100 tasks (100,000 reference trajectories paired with 100,000 VBVR-Wan2.2 candidates) with the V-JEPA 2.1 ViT-L encoder frozen, using AdamW ($\beta=(0.9,0.95)$) and an effective global batch size of 512. The base loss combines one-step and two-step token-normalized prediction losses with VISReg regularization ($\lambda_2=2.0, \lambda_{\mathrm{reg}}=10^{-4}$), summed with LCL as $\mathcal{L}_{\mathrm{reason}} = \mathcal{L}_{\mathrm{base}} + \lambda_{\mathrm{LCL}}\mathcal{L}_{\mathrm{LCL}}$ ($\lambda_{\mathrm{LCL}}=0.05$). Optimization follows five progressive phases: base shared predictor training (20 epochs, 3,720 updates) → anchor-task expert pretraining (20 epochs) → router initialization with frozen experts (checkpoint selected at epoch 4, 744 updates) → joint router-and-expert refinement (2 epochs, 372 updates) → joint refinement unfreezing predictor attention, shared FFNs, and pooler (3 epochs, 558 updates).

Stage 2 freezes the Latent Reasoner and optimizes the high-noise branch's rank-32 LoRA (lr $10^{-5}$) and TCI modules (lr $10^{-4}$) with a flow-matching objective for 2,000 updates (effective batch size 64, AdamW $\beta=(0.9,0.999)$, weight decay 0.01, gradient clip 1.0).

## Key Experimental Results

### Main Results
Evaluation on VBVR-Pro-Bench (100 visual reasoning tasks, 5 instances per task = 500 instances; 50 in-domain [ID] and 50 out-of-domain [OOD] tasks; all outputs temporally sampled to ground-truth frame counts and resized to $512 \times 512$ before rule-based evaluation):

| Model | Category | Overall (%) | ID Avg (%) | ID Abst. | ID Know. | ID Perc. | ID Spat. | ID Trans. | OOD Avg (%) |
|-------|----------|-------------|------------|----------|----------|----------|----------|-----------|-------------|
| Wan2.2-I2V-A14B | Open-source Video | 18.2 | 15.7 | 12.3 | 15.2 | 15.0 | 17.0 | 23.3 | 20.7 |
| LTX-2.3-I2AV | Open-source Video | 11.2 | 10.6 | 9.3 | 12.3 | 9.7 | 13.6 | 5.1 | 11.9 |
| Veo 3.1 | Proprietary Video | 14.9 | 16.3 | 15.1 | 20.5 | 19.6 | 13.6 | 9.7 | 13.4 |
| Kling VIDEO 3.0 | Proprietary Video | 38.7 | 36.1 | 28.7 | 34.6 | 48.2 | 40.3 | 34.6 | 41.3 |
| Seedance 2.0 | Proprietary Video | 48.5 | 43.9 | 41.9 | 40.6 | 47.5 | 49.7 | 41.8 | **53.0** |
| VBVR-Wan2.2 | Video Reasoning | 50.3 | 55.4 | 33.8 | 54.8 | 50.9 | 65.9 | 91.2 | 45.1 |
| **VR-JEPA (Ours)** | **Video Reasoning** | **56.0** | **65.9** | **56.3** | **63.8** | **61.8** | **69.1** | **91.4** | 46.1 |

### Ablation Study
Component, visual representation space, and rollout-intervention ablations on VBVR-Pro-Bench:

| Dimension | Config | Overall (%) | ID Avg (%) | OOD Avg (%) | Note |
|-----------|--------|-------------|------------|-------------|------|
| Components | Dense baseline (w/o LCL & SR-MoE) | 53.9 | 63.4 | 44.4 | Base V-JEPA latent rollout guidance only |
| Components | + LCL | 55.1 | 64.9 | 45.3 | +1.2 pp overall; improves both ID and OOD |
| Components | + SR-MoE | 55.5 | 65.2 | 45.9 | +1.6 pp overall; stronger OOD gain |
| Components | Full model (LCL + SR-MoE) | **56.0** | **65.9** | **46.1** | Complementary; best on all three averages |
| Representation | DINOv3 initial-state features | - | 62.8 | 45.3 | Static initial features without rollout |
| Representation | DINOv3 predicted latent rollout | - | 65.3 | 43.8 | Helps ID but degrades OOD by 1.5 pp |
| Representation | V-JEPA 2.1 predicted latent rollout | - | **65.9** | **46.1** | +0.6 ID / +2.3 OOD over DINOv3 rollout |
| Intervention | No trajectory conditioning | - | 51.5 | 44.9 | -14.4 pp on ID; confirms rollout reliance |
| Intervention | Cross-sample predicted rollout | - | 58.5 | 45.9 | -7.4 pp on ID; sample-specific content matters |

### Key Findings
- **LCL and SR-MoE provide complementary gains**: Even the dense V-JEPA rollout baseline lifts VBVR-Wan2.2 from 50.3% to 53.9% (+3.6 pp). Adding LCL (+1.2 pp) and SR-MoE (+1.6 pp) individually yields steady improvements, and combining both reaches 56.0% overall—highlighted by a +22.5 pp jump in ID abstraction (33.8% → 56.3%) and +10.9 pp in ID perception (50.9% → 61.8%).
- **Spatiotemporal priors outperform static semantics**: At comparable encoder scale, V-JEPA 2.1 rollouts beat DINOv3 rollouts by 0.6 pp on ID and 2.3 pp on OOD (46.1% vs. 43.8%). Notably, rolling out DINOv3 latents actually hurts OOD compared to static initial DINOv3 features (43.8% vs. 45.3%), confirming that static semantic features do not extrapolate dynamics well out of domain.
- **Learned routing and joint Stage 2 tuning are essential**: In routing ablations, uniform routing (63.9% ID / 44.7% OOD) underperforms disabling experts entirely (Shared FFN only: 64.2% / 44.7%), and random routing helps little (64.8% / 44.8%), whereas learned routing reaches 65.9% / 46.1%. In Stage 2, joint TCI + LoRA tuning outperforms LoRA-only (57.4% / 45.5%) and TCI-only (63.1% / 43.7%).
- **Asymmetric ID vs. OOD sensitivity**: Rollout intervention reveals strong dependence on sample-specific trajectories in-domain (-14.4 pp when removed, -7.4 pp under cross-sample substitution), whereas OOD performance barely shifts under cross-sample substitution (46.1% → 45.9%) and still trails proprietary Seedance 2.0 (53.0%).

## Highlights & Insights
- **Turning noisy generated candidates into clean local negatives via quantile residuals**: Rather than assuming every generated candidate video is globally wrong or requiring error annotations, subtracting the per-state 75th-percentile discrepancy in V-JEPA space and projecting through pooler attention automatically filters out already-correct frames and isolates the exact tokens that went wrong.
- **Anchor-initialized, label-free sparse MoE routing**: Pretraining 7 experts on 49 disjoint anchor tasks prevents expert collapse, allowing $\operatorname{Entmax}_{1.5}$ routing to emerge purely from prediction and contrastive losses without full-dataset expert labels or load-balancing terms.
- **Ultra-lightweight world-model plug-in for large video DiTs**: Adding only 55.274M parameters (+0.19% of the 28.6B DiT) introduces an explicit latent planning layer; this "frozen JEPA encoder + skill-MoE predictor + dual-pathway TCI" recipe transfers cleanly to embodied video planning and physically constrained video generation.

## Limitations & Future Work
- **Modest out-of-domain generalization**: While VR-JEPA outperforms VBVR-Wan2.2 by +10.5 pp on ID tasks, the OOD gain is only +1.0 pp (45.1% → 46.1%), OOD spatial reasoning drops below VBVR-Wan2.2 (65.2% vs. 72.2%), and OOD still lags Seedance 2.0 (53.0%) by 6.9 pp; cross-sample intervention further shows limited sample-specific OOD reliance.
- **Offline candidate sampling cost and manual skill taxonomy**: Constructing LCL pairs requires generating 100,000 candidate videos with VBVR-Wan2.2 offline, and defining the 7 skills plus selecting 49 anchor tasks remains manual; automating skill discovery and online hard-negative mining are natural next steps.
- **Single benchmark and fixed horizon**: Quantitative evaluation is restricted to VBVR-Pro-Bench (500 instances) with a fixed 10-state rollout horizon ($T=9$); extending to variable-horizon planning, broader real-world benchmarks, or test-time search over latent rollouts remains open.

## Related Work & Insights
- **vs VBVR-Wan2.2**: VBVR-Wan2.2 fine-tunes Wan2.2-I2V-A14B directly on VBVR reasoning data without architectural changes; VR-JEPA attaches a 55.3M-parameter latent reasoner and TCI to decouple logical state prediction from pixel synthesis, delivering large ID gains.
- **vs PhysVideoGenerator / WMReward**: Both leverage V-JEPA for video generation, but primarily target physical plausibility via sampling scores or noisy-latent physics prediction; VR-JEPA adapts the JEPA predictor specifically for multi-skill logical problem solving through LCL and SR-MoE.
- **vs Wan-R1 / VLMs are Good Teachers**: These methods apply verifiable RL or VLM-guided test-time optimization directly to the video generator; VR-JEPA takes a complementary route by learning corrective contrastive supervision inside a compact latent predictor, guiding generation in a single pass at inference time.

## Rating
- Novelty: ⭐⭐⭐⭐ Combining quantile-filtered localized contrastive-state learning with anchor-initialized SR-MoE cleanly decouples logical rollout planning from video synthesis.
- Experimental Thoroughness: ⭐⭐⭐⭐ Comprehensive comparisons against open-source, proprietary, and reasoning baselines plus thorough ablations across representations, routing, tuning, and rollout interventions, though evaluated on a single benchmark.
- Writing Quality: ⭐⭐⭐⭐ Clear problem framing, crisp mathematical definitions, and transparent implementation details including full hyperparameters and parameter budgets.
- Value: ⭐⭐⭐⭐ Delivers substantial video reasoning gains at negligible parameter overhead (+0.19%), offering a reusable architectural pattern for world-model-guided video generation.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] L3G-World: Real-Time Infinite World Generation with Latent 3D Gaussian Memory](l3g-world_real-time_infinite_world_generation_with_latent_3d_gaussian_memory.md)
- [\[ICLR 2027\] Learning the 4D World through Point Trajectory Forecasting](learning_the_4d_world_through_point_trajectory_forecasting.md)
- [\[ICLR 2027\] Proxy2World: Learning to Generate Worlds from Lightweight Proxies without Seeing Them](proxy2world_learning_to_generate_worlds_from_lightweight_proxies_without_seeing_.md)
- [\[ICML 2026\] EPiC: Efficient Video Camera Control Learning with Precise Anchor-Video Guidance](../../ICML2026/video_generation/epic_efficient_video_camera_control_learning_with_precise_anchor-video_guidance.md)
- [\[CVPR 2026\] AdapTok: Learning Adaptive and Temporally Causal Video Tokenization in a 1D Latent Space](../../CVPR2026/video_generation/adaptok_learning_adaptive_and_temporally_causal_video_tokenization_in_a_1d_laten.md)

</div>

<!-- RELATED:END -->
