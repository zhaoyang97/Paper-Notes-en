---
title: >-
  [Paper Note] OpenWAM: An Open, Modular Exploration Towards Systematic World–Action Model Pretraining
description: >-
  [ICLR 2027][Robotics & Embodied AI][World-Action Models] OpenWAM introduces a modular WAM research stack, distills pretraining principles via controlled ablations, and releases OpenWAM-α pretrained on 6,369 hours of human and robot data with top-tier sim and real-robot performance.
tags:
  - ICLR 2027
  - Robotics & Embodied AI
  - World-Action Models
  - Embodied Pretraining
  - Video Generation Priors
date: 2026-12-19
content_hash: 9a0cac01f336e7f4
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/robotics/openwam_an_open_modular_exploration_towards_systematic_worldaction_model_pretrai/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/robotics/openwam_an_open_modular_exploration_towards_systematic_worldaction_model_pretrai/) for clean math rendering, diagrams, and cross-venue search.

# OpenWAM: An Open, Modular Exploration Towards Systematic World–Action Model Pretraining

**Conference**: ICLR 2027  
**arXiv**: [2609.07398](https://arxiv.org/abs/2609.07398)  
**Code**: [https://github.com/OpenWAM-Official/OpenWAM](https://github.com/OpenWAM-Official/OpenWAM)  
**Area**: Robotics & Embodied AI  
**Keywords**: World-Action Models, Embodied Pretraining, Modular Architecture, Video Generation Priors, Cross-Embodiment Manipulation  
**Web**: [https://en.papernotes.org/ICLR2027/robotics/openwam_an_open_modular_exploration_towards_systematic_worldaction_model_pretrai/](https://en.papernotes.org/ICLR2027/robotics/openwam_an_open_modular_exploration_towards_systematic_worldaction_model_pretrai/)  

## TL;DR
OpenWAM introduces an open, modular research stack for World–Action Models, uses controlled ablations to distill a principled pretraining recipe (video prior inheritance, dual-system synchronized denoising, and one-stage human-robot co-training), and instantiates OpenWAM-α across 8 simulation benchmarks and 3 real-robot embodiments with top-tier performance.

## Background & Motivation
Embodied control faces a stark data asymmetry: videos capturing how physical scenes evolve are plentiful, whereas robot trajectories annotated with executable actions remain scarce. Classic imitation learning methods such as ACT and Diffusion Policy must learn visual regularities and motor control jointly from limited robot demonstrations alone, while Vision–Language–Action (VLA) models such as RT-2, OpenVLA, and $\pi_0$ warm-start from pretrained vision–language models to inherit semantic and linguistic priors. World–Action Models (WAMs) take a complementary route by initializing from video generation models, aiming to convert learned visual dynamics priors into executable robot actions through embodied experience.

Despite rapid progress, existing WAM systems (e.g., Cosmos Policy, DreamZero, Motus, and LingBot-VA) are built as tightly coupled monoliths in which the video backbone, visual encoder, cross-modal architecture, attention visibility mask, denoising schedule, and pretraining mixture are entangled in bespoke codebases. This coupling hinders community extensibility and confounds scientific attribution: it remains unclear whether world knowledge transfers primarily through the generative backbone or the visual latent space, why nominally joint world–action prediction often fails to create genuine synergy, and whether architectural choices tuned from scratch still hold after large-scale cross-domain pretraining.

Rather than proposing yet another monolithic policy, this paper turns world–action pretraining into a controlled empirical science. **Core idea: factorize the WAM design space into an open, modular infrastructure (OpenWAM-Infra), systematically resolve prior inheritance, world–action synergy, and cross-domain scaling through controlled experiments (OpenWAM-Study), and scale the resulting recipe into OpenWAM-α pretrained on roughly 6,400 hours of egocentric human and robot data.**

## Method

### Overall Architecture
OpenWAM is structured as a three-layer stack. At the foundation, **OpenWAM-Infra** expresses any WAM as a pluggable composition $C(E, S, M)$ of a visual encoder $E$, stream backbones $S$, and a visibility attention mask $M$, paired with one unified trainer, one WebSocket policy server, and a shared evaluation protocol. On top of this substrate, **OpenWAM-Study** sequentially answers what upstream priors to inherit, how world and action streams should interact, and how pretraining consolidates knowledge across domains. Finally, **OpenWAM-α** instantiates the resulting recipe at scale on 518.5M frames of multi-source data and serves real-time closed-loop control across embodiments.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    I["Multi-Source Video & Robot Data<br/>Multi-View RGB + Instruction + Proprio"] --> A["Modular Composable Infrastructure<br/>C(E,S,M) + 80-D Unified Action Space"]
    A --> B["Systematic Design-Space Study<br/>Prior Inheritance -> Synergy -> Pretraining"]
    B --> C["Dual-System Flow-Matching Model OpenWAM-α<br/>Wan2.2-5B + 1B ActionDiT + Mutual Mask"]
    C --> D["Unified Serving & Acceleration<br/>Sync Denoising + DiT Cache + CUDA Graph"]
    D --> O["Closed-Loop Sim & Real-Robot Control<br/>Single-Arm / Bimanual / Mobile / Dexterous"]
```

### Key Designs

**1. Modular Composable Infrastructure: Decoupling the WAM Design Space and Unifying Cross-Embodiment Interfaces**

To eliminate hidden confounding across implementations, OpenWAM-Infra factorizes every model into three registry-managed module families assembled by a parameter-free composition rule $C(E, S, M)$. The frozen visual encoder $E$ supports both pixel-reconstructive VAEs (Wan2.2-VAE, FLUX.2-VAE) and semantic representation encoders (DINOv3, V-JEPA 2.1, optionally paired with an S-VAE dimension compressor). Stream backbones $S$ all follow a three-stage execution contract (`prepare`, per-layer `block step` splittable around attention for cross-stream mixing, and `finalize`), natively spanning five video backbones (1.3B to 14B), Qwen3-VL as an optional understanding stream, and a dedicated ActionDiT. Without modifying backbone internals, $C$ assembles six architectures across Single-System (Vanilla, MoE), Dual-System (Joint Self-Attention, Joint Cross-Attention, IDM), and Tri-System (Joint Self-Attention with VLM) families.

Cross-modal information flow is governed cleanly by a $2\times 2$ block visibility attention mask $M$: intra-video attention uses first-frame causal masking so noisy future frames cannot corrupt the clean current observation, intra-action attention is bidirectional across the action chunk, and the two cross-modal blocks toggle among Isolated, Action Sees Video, Video Sees Action, and Mutual visibility. To train one policy across heterogeneous robots, the stack defines an 80-D unified action space with fixed slot semantics: two mirrored 34-D arm blocks—each containing 3-D end-effector position, 6-D rotation, 1-D gripper, and 24-D dexterous hand—plus 12 reserved slots for mobile bases or embodiment-specific channels. Native actions and proprioception are normalized and scattered into their designated slots via per-dataset index maps, while a validity mask zeroes out gradients on unpopulated dimensions.

**2. Systematic Design-Space Study: Distilling World–Action Principles Through Controlled Ablations**

Built directly on OpenWAM-Infra, OpenWAM-Study runs staged, controlled experiments on RoboTwin2.0 (evaluating both in-domain RoboTwin2.0-Full and out-of-domain RoboTwin2.0-Clean2Random), locking each validated finding as the default for subsequent stages. Under *prior inheritance*, scaling the video backbone from 1.3B to 14B monotonically raises success rate (90.14% to 93.79%), with Wan2.2-TI2V-5B (92.39%) trailing the 14B model by only 1.40 points at roughly one-third the parameters. For visual representations under randomly initialized DiTs, raw high-dimensional DINOv3 or V-JEPA 2.1 features lag pixel VAEs, yet compressing DINOv3 down to 48 dimensions via S-VAE with matched $4\times$ temporal compression raises it to 90.18%—virtually matching Wan2.2-VAE (90.30%). Thus, latent effectiveness hinges on spatio-temporal compactness and information density rather than a strict reconstructive-versus-semantic divide.

Under *world–action synergy*, Single-System variants trail Dual-System by roughly 7 points due to insufficient action-specific capacity, whereas Dual-System Joint Self-Attention (92.36%) delivers the best accuracy-to-complexity trade-off without VLM confounds. Training-time mask ablations show that removing world-to-action visibility drops performance by ~5 points, proving that actions must read predicted world features. At inference time, every asynchronous denoising schedule (variance shift or linear offset, whether video-leading or action-leading) underperforms simple diagonal synchronized denoising (93.0%), supporting the view that WAM gains stem from joint representation learning rather than test-time plan-then-IDM rollouts. Finally, 600-hour matched-budget pretraining ablations show that embodied pretraining brings modest in-domain gains (+0.68 pp) but dramatic OOD transfer (+12.12 pp), with one-stage egocentric + robot co-training matching or edging out two-stage curricula while removing stage transitions. Crucially, pretraining flips the optimal visibility mask from one-way Action Sees Video to **Mutual visibility**, because large-scale data enables predicted actions to guide manipulator rendering in future frames as well.

**3. Dual-System Flow-Matching Model OpenWAM-α: Scaling the Recipe Across Multi-Domain Embodied Data**

OpenWAM-α instantiates the distilled recipe at scale: frozen Wan2.2-VAE and umT5 text encoders feed a pretrained Wan2.2-TI2V-5B world stream and a dedicated 1B-parameter ActionDiT action stream, bridged across all 30 Transformer layers via shared 24-head joint self-attention under the Mutual visibility mask. Language instructions and the 80-D proprioceptive state enter both streams through per-block cross-attention, while each stream receives its own denoising timestep via AdaLN (with the first latent frame pinned to clean $t_v=1$).

The pretraining corpus curates 1.33B raw frames ($\approx 14{,}348$ hours) down to 518.5M frames (6,369 hours) across five sources balanced by frame share: 30.1% newly curated egocentric human manipulation videos (71.6K long recordings spanning 3,006 tasks, with action channels fully masked so they supervise only the world stream), 39.9% real-robot trajectories across 17 embodiments (AgiBotWorld-Beta, RoboCOIN, and DROID), and 30.0% synthetic robot trajectories (InternData-A1). A two-tier cleaning pipeline removes corrupted, blurred, flickering, or hand-out-of-view video segments at the vision level, and filters state-action tracking mismatches, leading/trailing idle segments (strictly preserving mid-episode pauses to avoid temporal splices), and visual-versus-state contradictions such as sensor jitter or frozen cameras at the signal level.

**4. Unified Serving & Acceleration: Self-Contained Checkpoints for Real-Time Control**

To prevent silent preprocessing or normalization drift between training and deployment, OpenWAM-Infra packages model weights, full module reconstruction specs, tokenizers, and action normalization statistics into self-contained checkpoints. All eight simulation benchmarks and physical robot platforms connect as thin WebSocket clients to one unified policy server that executes image canonicalization, missing-camera black filling, and 80-D scatter/denormalization entirely server-side. The runtime supports both synchronous execution and background-prefetched asynchronous chunking, combined with four independent serving accelerations: a server-lifetime prompt-embedding cache, VAE video-decode skipping on the control path, fixed-shape `torch.compile` with CUDA Graphs for the joint denoising loop, and a DiT velocity cache that reuses stable adjacent-step velocity predictions. On an RTX 5090, these optimizations yield a $2.45\times$ speedup, completing a 10-step synchronized action chunk in roughly 170–175 ms.

### Loss & Training
Every architecture in OpenWAM-Infra trains under one joint flow-matching objective. With $t=0$ denoting Gaussian noise and $t=1$ clean data, video latents $z$ and action chunks $a$ draw independent timesteps $t_v, t_a$ to form linear interpolants $z_{t_v}=t_v z+(1-t_v)\epsilon_v$ and $a_{t_a}=t_a a+(1-t_a)\epsilon_a$; a single joint forward pass predicts both velocities $(\hat{v}_z, \hat{v}_a)$:

$$
\mathcal{L}=\lambda_v \mathbb{E}_{t_v,\epsilon_v}\big[w(t_v)\|\hat{v}_z-(z-\epsilon_v)\|_2^2\big]+\lambda_a \mathbb{E}_{t_a,\epsilon_a}\big[w(t_a)\|m\odot(\hat{v}_a-(a-\epsilon_a))\|_2^2\big]
$$

Here $\lambda_v=\lambda_a=1$, $w(\cdot)$ is a bell-shaped timestep weight peaking at intermediate noise, $m$ is the 80-D validity mask (all zeros for egocentric human videos), and clean conditioning frames are excluded from the video loss. Both timesteps are warped identically by $f_\rho(u)=\frac{\rho u}{1+(\rho-1)u}$ with $\rho=5$ to bias sampling toward high noise while covering the entire $(t_v, t_a)$ noise plane, keeping any synchronous or asynchronous test-time trajectory in-distribution.

OpenWAM-α is pretrained for 1 epoch (155,862 steps) in ~7 days on 16 nodes (128 NVIDIA H200 GPUs) with a global batch size of 3,072 clips (33 frames at $384\times 320$, stride 4), using AdamW ($\text{lr}=1\times 10^{-4}$, 5% cosine warmup, weight decay 0.01), bfloat16, and DeepSpeed ZeRO Stage 2. All downstream simulation and real-robot evaluations fine-tune from the same pretrained checkpoint and execute $N=10$ synchronized Euler denoising steps at inference.

## Key Experimental Results

### Main Results
OpenWAM-α is evaluated across eight simulation benchmarks (five embodiment categories) and three real-robot platforms against leading VLA and WAM baselines.

| Benchmark / Platform | Embodiment | Metric | OpenWAM-α | Leading VLA Baselines | Leading WAM Baselines | Standing |
|---|---|---|---|---|---|---|
| LIBERO | Single-arm | Avg SR (%) | **99.3** | Qwen-RM 99.2 / $\pi_{0.5}$ 96.9 | ABot-M0.5 **99.4** / LingBot-VA 98.5 | Tied top tier |
| LIBERO-Plus | Single-arm (OOD) | Avg SR (%) | 69.2 | Qwen-RM **89.0** / $\pi_{0.5}$ 84.4 | ABot-M0.5 83.4 / Fast-WAM 51.5 | Weak on camera/noise shifts |
| VLABench | Single-arm reasoning | Avg SR (%) | 58.9 (ID **83.4**) | Xiaomi-Robotics-1 **59.1** / $\pi_{0.5}$ 48.1 | Bridge-WA 52.8 | Best WAM; near overall #1 |
| RoboTwin2.0-Full | Bimanual (ID) | Avg SR (%) | 93.60 | Qwen-RM 93.85 / $\pi_{0.5}$ 79.75 | ABot-M0.5 **94.10** / LingBot-VA 92.24 | Top tier |
| RoboTwin2.0-C2R | Bimanual (OOD) | Avg SR (%) | 69.0 (Clean **89.4**) | Qwen-RM **77.1** / $\pi_{0.5}$ 58.4 | 4D-WAM 61.7 / Fast-WAM 39.9 | Best WAM (+7.3 pp) |
| EBench | Mobile bimanual | Overall SR / Score | **49.4 / 64.7** | Qwen-RM 45.6 / 60.0 / $\pi_{0.5}$ 27.1 / 41.0 | Fast-WAM 4.7 / 7.6 | **Overall SOTA** |
| RoboCasa365 | Mobile single-arm | Avg SR (%) | 38.2 | Xiaomi-Robotics-1 **57.4** / Qwen-RM 35.9 | ABot-M0.5 40.4 / GigaWorld 20.7 | Strong top tier |
| RoboDojo (Sim) | Bimanual general | Avg SR / Score | 11.92 / 17.18 | DM0.5 **19.34** / $\pi_{0.5}$ 6.91 | X-WAM 3.83 / Fast-WAM 2.03 | Best WAM ($3\times$ over #2 WAM) |
| RoboCasa-GR1 | Dexterous humanoid | SR (%) | 60.5 | PhysBrain 1.0 **64.5** / $\pi_{0.5}$ 37.0 | LDA-1B 55.4 / Being-H0.7 49.2 | Best WAM (+5.1 pp) |
| Real Single-Arm (Franka) | 6 tabletop tasks | Avg SR (%) | **82.5** (99/120) | $\pi_{0.5}$ 55.0 (66/120) | LingBot-VA 77.5 (93/120) | **Best real-robot SR** |
| Real Bimanual (RoboDojo) | 3 robots, 18 tasks | Score / SR (%) | **37.6 / 24.4** | $\pi_{0.5}$ 22.9 / 12.8 / InternVLA-A1 12.0 / 7.2 | — | **Leaderboard #1** |
| Real Dexterous (Unseen) | 21-DoF hand + arm | Put Away Clothes ID/OOD SR | **100% / 85%** | $\pi_{0.5}$ 60% / 45% | — | Clear gains on unseen body |

### Ablation Study
Key controlled ablations from OpenWAM-Study on RoboTwin2.0 are summarized below:

| Dimension | Config | Metric (SR %) | Note |
|---|---|---|---|
| Architecture (Full) | Single-System Vanilla / MoE | 85.50 / 84.63 | Shared backbone lacks action-specific capacity |
| Architecture (Full) | Dual Joint Cross-Attn / IDM | 88.25 / 87.95 | Cross-attn gradient interference or two-stage split |
| Architecture (Full) | Dual Joint Self-Attn / Tri-System | 92.36 / **92.60** | Dual self-attn gives best accuracy/complexity balance |
| Attention Mask (Full, scratch) | Isolated / Video Sees Action | 87.41 / 87.63 | Removing world-to-action path loses ~5 pp |
| Attention Mask (Full, scratch) | Action Sees Video / Mutual | **92.39** / 92.15 | One-way edges out from scratch, but Mutual wins after pretraining |
| Visual Encoder (Full, rand DiT) | DINOv3 w/o S-VAE / FLUX.2-VAE | 76.42 / 84.26 | High-dim semantic features mismatch DiT directly |
| Visual Encoder (Full, rand DiT) | DINOv3 w/ S-VAE / Wan2.2-VAE | 90.18 / **90.30** | 48-D contracted semantics nearly match video VAE |
| Pretraining (C2R, 600h) | From Scratch (ID / OOD) | 87.00 / 14.50 | Severe OOD collapse without embodied pretraining |
| Pretraining (C2R, 600h) | Robot Only (ID / OOD) | **88.50** / 23.80 | Highest ID precision (+1.50 pp); +9.30 pp OOD |
| Pretraining (C2R, 600h) | Ego -> Robot Two-Stage (ID / OOD) | 87.10 / 26.50 | Egocentric video substantially boosts OOD transfer |
| Pretraining (C2R, 600h) | Ego + Robot Co-Train (ID / OOD) | 87.68 / **26.62** | Best overall (+12.12 pp OOD) with simpler single stage |

### Key Findings
- **Pretraining coverage and pixel-latent sensitivity explain the LIBERO-Plus drop**: LIBERO-Plus (69.2%) is OpenWAM-α's lone notable weakness, concentrated in camera (33.8%) and noise (39.8%) perturbations. The authors trace this to two factors: OpenWAM-α includes only 1,100+ hours of single-arm data (versus 8,000+ hours in ABot-M0.5 and 5,700+ hours in Being-H0.7), and multi-frame pixel-space video rollout under Wan2.2-VAE accumulates error under viewpoint and noise shifts—whereas single-frame edit prediction (ImageWAM, 83.1%) and semantic latent prediction (Being-H0.7 with V-JEPA 2.1, 82.1%) remain far more robust.
- **WAMs and VLAs hold complementary ID vs. OOD advantage regimes**: Across all eight benchmarks, neither paradigm dominates outright. In-distribution, WAMs fit the training distribution more tightly thanks to dense video-latent supervision (OpenWAM-α beats the top three VLAs on LIBERO, VLABench ID, and RoboTwin C2R Clean); out-of-distribution, long-horizon future rollout amplifies error accumulation, giving action-only VLAs a clear edge on LIBERO-Plus, RoboTwin C2R Randomized, and RoboDojo Open. Both deficits can be mitigated by scaling diverse, action-labeled embodied data.
- **Pretraining reverses the preferred cross-modal information flow**: From scratch, one-way Action Sees Video edges out Mutual visibility by 0.24 pp on RoboTwin2.0-Full, yet after 600-hour cross-domain pretraining Mutual consistently wins across RoboTwin-Full (+0.16 pp), C2R ID (+0.70 pp), and C2R OOD (+0.72 pp). Architectural conclusions drawn solely from small-scale scratch runs can therefore invert at pretraining scale.

## Highlights & Insights
- **Turning WAM development into a reproducible empirical science**: By enforcing a clean `prepare` / `block step` / `finalize` contract and self-contained checkpoints, OpenWAM-Infra decouples encoders, backbones, masks, schedules, and action spaces. This eliminates hidden confounders in ablations and lets researchers plug in new components without rewriting training or robot-serving pipelines.
- **Challenging two common intuitions in world–action modeling**: First, synchronized diagonal denoising beats all video-leading and action-leading asynchronous schedules, indicating that WAM gains come primarily from joint representation learning rather than test-time imagination-then-IDM pipelines. Second, compressing DINOv3 to 48 dimensions via S-VAE closes nearly the entire gap to Wan2.2-VAE, pointing toward compact, noise-robust semantic latents as a practical alternative to pixel VAEs.
- **Strong real-world transfer to an unseen 21-DoF dexterous embodiment**: On the physical Wuji-hand + Tianji-arm platform—whose embodiment and 30-D action layout never appear in pretraining—OpenWAM-α outperforms $\pi_{0.5}$ by wide margins across all four ID and OOD dexterous tasks, validating the extensibility of the 80-D fixed-slot action interface.

## Limitations & Future Work
- **Vulnerability of pixel-reconstructive video VAEs**: Although Wan2.2-VAE currently offers the best overall trade-off, LIBERO-Plus exposes the fragility of pixel-space latents under viewpoint shifts and visual noise; designing compact visual encoders with native temporal compression and semantic invariance remains an open priority.
- **Limited single-arm and UMI-style data diversity**: Single-arm real-robot coverage in OpenWAM-α relies largely on fixed-viewpoint DROID trajectories and synthetic data, omitting UMI/DexUMI-style in-the-wild action-labeled collections; expanding scene-diverse executable robot data and high-fidelity simulation is the most direct path to closing OOD gaps.
- **Scope limited to pretraining and attention/hard-MoE fusion**: The study focuses on embodied pretraining with cross-stream attention and hard-routed MoE, leaving post-training RL/adaptation recipes as well as native early-tokenization fusion or soft-routed MoE from unified multimodal models for future work.

## Related Work & Insights
- **vs DreamZero / Cosmos Policy / LingBot-VA**: Prior WAMs instantiate specific single- or dual-system designs inside tightly coupled codebases with differing data and schedules; OpenWAM unifies these design axes under one modular codebase and isolates how capacity, masking, and pretraining scale interact.
- **vs StarVLA / XPolicyLab / OpenVLA**: Those efforts established open modular codebases, serving standards, and strong pretrained baselines for the VLA community; OpenWAM fills the analogous ecosystem gap for WAMs while offering a direct empirical map of where VLAs and WAMs complement each other.
- **vs Being-H0.7 / ImageWAM / ABot-M0.5**: These contemporary WAMs highlight semantic latent spaces (V-JEPA 2.1), single-frame edit targets, and massive single-arm pretraining, respectively; OpenWAM's LIBERO-Plus diagnosis suggests that next-generation WAMs should combine compact semantic latents, broad action-labeled data, and VLA-style OOD robustness.

## Rating
- Novelty: ⭐⭐⭐⭐☆ The main contribution is not a single flashy module, but systematizing the WAM design space and uncovering the pretraining information-flow reversal and VLA-vs-WAM ID/OOD trade-off.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorous controlled ablations backed by 8 simulation benchmarks, 3 real-robot platforms (including an unseen 21-DoF dexterous hand), and 128-H200 pretraining.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear Infra -> Study -> α progression with candid failure analysis on LIBERO-Plus and well-structured design takeaways.
- Value: ⭐⭐⭐⭐⭐ Full open release of modular infrastructure, evaluation protocols, data curation pipeline, and strong pretrained weights makes it a high-impact community foundation.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Long-WAM: Scaling the Context of World-Action Models](long-wam_scaling_the_context_of_world-action_models.md)
- [\[ICLR 2027\] Perceive, Predict, and Plan: A Unified World Action Model for Egocentric Dexterous Manipulation](perceive_predict_and_plan_a_unified_world_action_model_for_egocentric_dexterous_.md)
- [\[ICLR 2027\] World Action Modeling with Progressive Visual Planning](world_action_modeling_with_progressive_visual_planning.md)
- [\[ICLR 2027\] FlowWAM: Optical Flow as a Unified Action Representation for World Action Models](flowwam_optical_flow_as_a_unified_action_representation_for_world_action_models.md)
- [\[ICLR 2027\] BeJEPA: A Goal-Conditioned Humanoid Behavior World Model via Unsupervised RL](bejepa_a_goal-conditioned_humanoid_behavior_world_model_via_unsupervised_rl.md)

</div>

<!-- RELATED:END -->
