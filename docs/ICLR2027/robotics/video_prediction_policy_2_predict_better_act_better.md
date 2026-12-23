---
title: >-
  [Paper Note] Video Prediction Policy 2: Predict Better, Act Better
description: >-
  [ICLR 2027][Robotics & Embodied AI][World Action Model] VPP2 combines event-level manipulation video pretraining with detailed captions, single-step consistency distillation, and a LoRA-protected MoT action expert to achieve strong zero-shot generalization in video prediction and robot manipulation.
tags:
  - ICLR 2027
  - Robotics & Embodied AI
  - World Action Model
  - Video Prediction Policy
  - Consistency Distillation
date: 2026-12-19
content_hash: 2379120776e62298
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/robotics/video_prediction_policy_2_predict_better_act_better/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/robotics/video_prediction_policy_2_predict_better_act_better/) for clean math rendering, diagrams, and cross-venue search.

# Video Prediction Policy 2: Predict Better, Act Better

**Conference**: ICLR 2027  
**arXiv**: [2610.10270](https://arxiv.org/abs/2610.10270)  
**OpenReview**: [https://openreview.net/forum?id=puc8b9cUyy](https://openreview.net/forum?id=puc8b9cUyy)  
**Code**: [https://github.com/roboterax/video-prediction-policy-2](https://github.com/roboterax/video-prediction-policy-2)  
**Area**: Robotics & Embodied AI  
**Keywords**: world action model, video prediction policy, robotic manipulation, consistency distillation, zero-shot generalization  
**Web**: [https://en.papernotes.org/ICLR2027/robotics/video_prediction_policy_2_predict_better_act_better/](https://en.papernotes.org/ICLR2027/robotics/video_prediction_policy_2_predict_better_act_better/)  

## TL;DR
VPP2 continues pretraining a 14B video foundation model on event-level manipulation videos with detailed disambiguating captions, distills it into a single-step fixed-horizon visual planner, and attaches a LoRA-protected MoT action expert, outperforming Cosmos3-64B by 11.0 percentage points on instruction-following video prediction, reaching 58.5% zero-shot success on real-world ALOHA, and setting new highs on LIBERO-Pro, LIBERO-OOD, and RoboDojo.

## Background & Motivation
World action models (WAMs) have emerged as a compelling route toward generalist robot policies by transferring physical dynamics priors from large video foundation models (such as Wan2.1, Cosmos, and CogVideoX) into visuomotor control via explicit or implicit inverse dynamics. Yet on stress-test generalization suites such as LIBERO-Pro, LIBERO-OOD, and RoboDojo, policies that exceed 94% on in-distribution benchmarks routinely collapse under perturbed layouts or novel skill compositions. Existing WAMs frequently hallucinate physically implausible or instruction-inconsistent motions in open-ended scenes, directly causing downstream action failures.

The authors trace this generalization failure to two intertwined bottlenecks. First, off-the-shelf video foundation models are optimized for aesthetic synthesis rather than faithful manipulation physics; meanwhile, standard robot policies map terse instructions and single observations to short action chunks, a mapping that becomes increasingly multimodal and ambiguous as datasets scale, pushing models toward spurious short-horizon correlations. Second, naively grafting action heads or joint action losses onto a pretrained video backbone degrades the video model's open-world generalization, while multi-step video diffusion remains too slow for closed-loop robot execution.

Rather than treating action-head architecture as the primary lever, VPP2 tackles video generalization and lossless action transfer as sequential prerequisites. **Core idea: establish consistent semantic-to-trajectory mappings through event-level video continued pretraining with detailed structured captions, compress the video backbone into a real-time fixed-horizon single-step planner via consistency distillation, and train a mixture-of-transformers (MoT) action expert with a frozen-plus-LoRA video backbone paired with a high-level VLM planner at deployment.**

## Method

### Overall Architecture
Built on the pretrained Wan2.1-I2V-14B backbone, VPP2 follows a data-unification, three-stage training, and hierarchical execution pipeline. Heterogeneous robot, human, and filtered general manipulation videos are segmented into coherent subtasks, annotated with four-part disambiguating captions, arranged into T-shaped multi-view composites, and aligned into a canonical bimanual coordinate frame. Training proceeds in three decoupled stages: Stage 1 performs event-level flow-matching continued pretraining to build a manipulation-specialized video prior; Stage 2 adapts the model to fixed-duration future chunks and applies consistency distillation for single-step generation; Stage 3 introduces a 0.9B diffusion transformer (DiT) action expert via an MoT architecture conditioned on the video model's KV cache. At test time, a high-level VLM decomposes open-ended human commands into explicit template-aligned subtask descriptions, which VPP2 executes at roughly 0.22 seconds per action chunk.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Multi-Source Manipulation Data<br/>Robot / Human / Filtered General Videos"] --> B["Cross-Source Unification & Disambiguating Captions<br/>Event Segmentation / 4-Part Template / SE(3) & T-View"]
    B --> C["Event-Level Manipulation Video Pretraining<br/>Wan2.1-14B Flow Matching · 49-Frame Full Events"]
    C --> D["Fixed-Horizon Post-Training & Single-Step Distillation<br/>2s/8s Fixed Chunks · One-Step Forward ~0.12s"]
    D --> E["MoT Action Expert with Backbone Preservation<br/>0.9B DiT on KV Cache · Frozen Backbone + LoRA"]
    F["Open-Ended Instruction + Live Observation"] --> G["High-Level VLM Planning & Prompt Enhancement<br/>Subtask Decomposition · Template Alignment"]
    G --> D
    E --> H["2-Second Executable Action Chunk<br/>Total Latency ~0.22s"]
```

### Key Designs

**1. Cross-Source Unification & Disambiguating Captions: Reducing Multimodal Uncertainty in Future Prediction**

Pooling diverse robot and human datasets introduces severe ambiguity in both language conditioning and action semantics, as identical visual motions can carry conflicting coordinate conventions across embodiments. VPP2 first filters corrupted episodes and segments trajectories into 1–12 second semantically complete clips using kinematic heuristics (end-effector velocity minima and gripper state transitions) refined by a VLM. Each clip is then captioned with a VLM under a strict four-part template: (1) step-by-step manipulation process, (2) explicit identification of active end effectors that must be visible in the first frame (trimming earlier frames if needed), (3) unambiguous target-object specification via distinctive attributes or spatial relations (also visible in frame 0), and (4) camera-view layout and moderate viewpoint-change descriptions after filtering excessive camera motion with optical flow.

On the embodiment side, over 80% of the corpus consists of egocentric bimanual data (ALOHA-style, humanoid, and human egocentric recordings). VPP2 standardizes their action spaces via a two-level $SE(3)$ rigid alignment—workspace alignment in the world frame and local end-effector origin/axis alignment—mapping each dataset's original end-effector pose $T_d \in SE(3)$ into canonical frames:

$$\widetilde{T}_{d} = A_{d} T_{d} B_{d}$$

where $A_d$ and $B_d$ denote the workspace and end-effector transformations, respectively. Multi-camera observations are uniformly tiled into a T-shaped composite image (primary view on the left, up to two auxiliary views stacked on the right, padded with black placeholders when absent), enabling a single model to handle 1–3 views across more than 20 robot embodiments.

**2. Event-Level Manipulation Video Pretraining: Building Consistent Semantic-to-Trajectory Priors**

General-purpose video models frequently hallucinate unsupported scene edits or ignore fine manipulation instructions, whereas training directly on fixed-duration clips creates semantic misalignment when a clip captures only a partial subtask. In Stage 1, VPP2 uniformly samples 49 frames across each complete subtask event (at $416 \times 240$ resolution) and continues pretraining Wan2.1-I2V-14B with the flow-matching objective for 30,000 optimization steps (batch size 1,024, learning rate $1\times 10^{-5}$).

Conditioning complete visual trajectories on detailed subtask captions forces the backbone to ground spatial relations, object affordances, and causal contact dynamics from start to completion. As verified in the ablation study, replacing event-level pretraining with fixed-duration chunks (`VPP2-Fixed-Step`) causes robot instruction-following accuracy to plunge from 0.90 to 0.42.

**3. Fixed-Horizon Post-Training & Single-Step Distillation: Aligning Temporal Scale for Real-Time Control**

While event-level pretraining maximizes semantic generalization, sampling a fixed frame count over variable-length events produces inconsistent physical frame intervals that hinder downstream action decoding, and multi-step flow integration is too slow for closed-loop control. Stage 2 resolves both issues sequentially. First, the video model is post-trained with the same flow-matching loss to predict fixed-duration future chunks—2 seconds for human-hand manipulation and 8 seconds for robot manipulation—sampled at uniform physical intervals while compressing the video input to $17 \times 416 \times 240$. Second, consistency distillation compresses the chunk-level teacher into a single-step generator by matching terminal predictions across adjacent flow times:

$$\mathcal{L}_{\mathrm{CD}} = \mathbb{E}\left[\lambda(s,s^{\prime})\left\|F_{\theta}(\mathbf{x}_{s},s,c)-\operatorname{stopgrad}\left(F_{\bar{\theta}}(\widehat{\mathbf{x}}_{s^{\prime}},s^{\prime},c)\right)\right\|_{2}^{2}\right]$$

Here $\widehat{\mathbf{x}}_{s'}$ is obtained by integrating the frozen teacher flow from $(\mathbf{x}_s, s)$ to $s'$, $\bar{\theta}$ tracks EMA student weights, and $s'=1$ is sampled with probability 0.5 to sharpen one-step generation. At inference, a single forward pass produces an 8-second future video latent in approximately 0.12 seconds under `bfloat16` and `torch.compile`.

**4. MoT Action Expert with Backbone Preservation: Learning Implicit Inverse Dynamics Without Forgetting**

Attaching a freshly initialized action module to a video foundation model risks corrupting pretrained visual priors with noisy early gradients. In Stage 3, VPP2 adds a 0.9B-parameter DiT action expert via a standard mixture-of-transformers (MoT) architecture that attends to the KV cache of the single-step video model and predicts 2-second action chunks in the unified bimanual action space.

To safeguard video generalization, the base parameters of the video DiT are frozen during early action training and adapted exclusively through LoRA, confining action-driven updates to low-rank subspaces. At inference, the action expert runs 5 denoising steps in roughly 0.1 seconds, yielding a total latency of about 0.22 seconds per action chunk. For memory-heavy benchmarks such as RoboDojo, VPP2 augments the visual input with the initial episode frame ($t=0$) plus 8 historical frames sampled at 1-second intervals, initializes from the pre-distillation Stage 2 checkpoint, adapts the video model alone for 10,000 steps, and then jointly trains both streams with the video noise fixed at maximum to retain single-step inference.

**5. High-Level VLM Planning & Prompt Enhancement: Bridging Open-Ended Commands and Template Conditioning**

Real-world user instructions are often underspecified and span multi-step horizons that require semantic memory and error recovery, whereas the low-level policy expects explicit template-aligned subtask descriptions. At deployment, VPP2 pairs with either a local VLM (such as Qwen3-VL) or a frontier API model that consumes visual observations and execution feedback to plan the next subtask and rewrite terse commands into detailed captions matching the Stage 1–2 training distribution.

### Loss & Training
Stage 1 and the first phase of Stage 2 optimize the linear-interpolation flow-matching objective $\mathcal{L}_{\mathrm{FM}}(\theta)=\mathbb{E}[\|v_\theta(\mathbf{x}_s, s, c) - (\mathbf{x}_1 - \bm{\epsilon})\|_2^2]$ with $\mathbf{x}_s = (1-s)\bm{\epsilon} + s\mathbf{x}_1$, running Stage 1 for 30,000 steps (batch size 1,024, lr $1\times 10^{-5}$) on 49-frame events before switching to fixed 2s/8s chunks. The second phase of Stage 2 optimizes $\mathcal{L}_{\mathrm{CD}}$ using teacher ODE integration and EMA student targets. Stage 3 trains the 0.9B MoT action expert on unified bimanual data with frozen video base weights plus LoRA; during RoboDojo joint post-training, the video flow timestep is fixed at maximum noise while the action flow timestep is sampled uniformly from $[0, 1]$.

## Key Experimental Results

### Main Results
On the LIBERO family, all policies are post-trained exclusively on the four standard LIBERO suites and evaluated zero-shot on LIBERO-Pro (position and task perturbations) and LIBERO-OOD (compositional spatial/object/goal shifts). On RoboDojo, policies are evaluated across 42 bimanual tasks spanning five capability dimensions under the official protocol.

| Method | LIBERO-ID Overall (%) | LIBERO-Pro Pos. (%) | LIBERO-Pro Task (%) | LIBERO-Pro Overall (%) | LIBERO-OOD Overall (%) | RoboDojo Success (%) | RoboDojo Avg. Score |
|--------|-----------------------|---------------------|---------------------|------------------------|------------------------|----------------------|---------------------|
| $\pi_0$ | 94.2 | 0.5 | 0.0 | 0.3 | 1.7 | 1.53 | 3.48 |
| $\pi_{0.5}$ | 96.9 | 20.8 | 1.3 | 11.0 | 26.8 | 6.93 | 11.44 |
| X-VLA | 98.1 | 0.8 | 6.8 | 3.8 | – | 6.52 | 10.13 |
| Cosmos-Policy | 98.5 | – | – | – | 10.5 | – | – |
| Fast-WAM | 97.6 | – | – | – | 9.4 | 2.03 | 3.48 |
| DiT4DiT | 98.6 | – | – | – | 6.4 | – | – |
| Temporal Ratio | 94.0 | – | – | – | 59.4 | – | – |
| OpenWAM-$\alpha$ | – | – | – | – | – | 11.92 | 17.18 |
| Xiaomi-Robotics-1 | – | – | – | – | – | 13.93 | 20.07 |
| GPT-6-Astra | – | – | – | – | – | 22.48 | 28.97 |
| **VPP2 (Ours)** | **98.8** | **42.3** | **47.8** | **45.0** | **63.9** | **32.26** | **39.26** |

On real-world zero-shot ALOHA manipulation across 10 randomly selected task categories (deployed without task-specific fine-tuning, with baselines fine-tuned on the same ALOHA training data), VPP2 achieves **58.5%** average success and ranks first in 9 of 10 categories, outperforming $\pi_{0.5}$ (40.0%) by 18.5 percentage points and 14B Fast-WAM (20.5%) by 38.0 percentage points.

### Ablation Study
On open-ended video prediction (50 randomly collected image–instruction pairs each for human-hand and robot manipulation, scored by a GPT evaluator and corroborated by human pairwise win rates), VPP2-14B is compared against general and manipulation-trained video models as well as a fixed-step pretraining ablation:

| Model / Config | Human Success | Robot Success | Mean Success | Note |
|----------------|---------------|---------------|--------------|------|
| Wan2.1-14B (base) | 0.32 | 0.04 | 0.18 | Base video model rarely follows robot manipulation prompts |
| LVP | 0.62 | 0.46 | 0.54 | Wan2.1-14B adapted for manipulation |
| Cosmos3-16B | 0.44 | 0.32 | 0.38 | 16B world model trained heavily on robot data |
| Cosmos3-64B | 0.70 | 0.78 | 0.74 | Strongest Cosmos 3 baseline at 4.5$\times$ parameter scale |
| VPP2-Fixed-Step (ablation) | 0.48 | 0.42 | 0.45 | Replacing event-level pretraining with fixed chunks drops robot accuracy by 48 points |
| **VPP2-14B (Ours)** | **0.80** | **0.90** | **0.85** | +11.0 percentage points over Cosmos3-64B; also wins human pairwise evaluations |

For high-level planning, evaluating five complex RoboDojo task groups (object classification, block stacking, block swapping, mahjong, and tic-tac-toe; 50 trials per task) shows that adding VLM subtask planning raises average success from **27.6%** to **57.6%**, with the largest jumps on language-conditioned block stacking (10% to 52%) and tic-tac-toe (0% to 38%).

### Key Findings
- **Event-level alignment drives video generalization**: Switching Stage 1 from complete events to fixed-duration chunks (`VPP2-Fixed-Step`) drops robot instruction-following accuracy from 0.90 to 0.42, confirming that aligning full semantic descriptions with complete visual trajectories is far more consequential than simply scaling manipulation frames.
- **In-distribution scores mask severe memorization**: Baselines such as $\pi_0$, Cosmos-Policy, Fast-WAM, and DiT4DiT all exceed 94% on LIBERO-ID yet collapse to at most 6.8% on LIBERO-Pro task perturbations and 10.5% on LIBERO-OOD; VPP2's 47.8% task-perturbation and 63.9% OOD scores demonstrate genuine instruction following rather than trajectory replay.
- **Clear per-dimension contrast on RoboDojo**: Without subtask planning, VPP2 leads all baselines—including GPT-6-Astra—on Precision (35.17%), Long-Horizon (37.00%), Memory (55.56%), and standard Generalization (46.44%), while trailing GPT-6-Astra on randomized visual Generalization (12.56% vs. 28.33%) and Open tasks (4.08% vs. 31.00%), showing where VLM planning and broader semantic priors remain complementary.

## Highlights & Insights
- **Framing prediction failure as conditional uncertainty reduction**: Instead of chasing larger action heads, the paper directly attacks the multimodal ambiguity of "terse prompt $\rightarrow$ short chunk" by pairing four-part disambiguating captions with full-event video trajectories before ever introducing action losses.
- **Clean three-stage decoupling of generalization, latency, and control**: Securing open-world visual dynamics first, compressing inference to 0.12s via consistency distillation second, and attaching a LoRA-guarded MoT action expert third isolates each failure mode and avoids catastrophic forgetting during joint training.
- **Reusable cross-embodiment data recipe**: The two-level $SE(3)$ workspace and end-effector alignment combined with T-shaped multi-view compositing is architecture-agnostic and directly transferable to other bimanual VLA or WAM pretraining pipelines.

## Limitations & Future Work
- **Vulnerability under heavy visual randomization and open-vocabulary shifts**: In the RoboDojo breakdown without VLM planning, VPP2 lags behind GPT-6-Astra on randomized Generalization (12.56% vs. 28.33%) and Open tasks (4.08% vs. 31.00%), indicating that video-only priors still need stronger semantic grounding for extreme visual domain shifts and unseen task concepts.
- **Reliance on VLM annotation and runtime planning**: The four-part captioning pipeline requires large-scale VLM curation, and open-ended deployment relies on an external VLM for prompt enhancement and subtask planning whose latency is not included in the 0.22s low-level control budget. Furthermore, the paper omits granular ablations on LoRA rank, freezing schedules, caption components, and coordinate alignment.
- **Future directions**: Tighter coupling between manipulation-specialized video priors and open-vocabulary VLM representations, along with online reinforcement learning or closed-loop recovery, could close the remaining gap on randomized and open-ended tasks.

## Related Work & Insights
- **vs Cosmos-Policy / Fast-WAM / DiT4DiT**: All three couple video diffusion with robot control and achieve 97.6%–98.6% on LIBERO-ID, but action training erodes their generalization down to 6.4%–10.5% on LIBERO-OOD; VPP2 preserves generalization via event-level caption-rich pretraining and frozen-backbone LoRA adaptation to reach 63.9% on LIBERO-OOD at 0.22s latency.
- **vs Temporal Ratio**: Temporal Ratio specifically targets the video–action generalization gap and reaches 59.4% on LIBERO-OOD, but sacrifices in-distribution performance (94.0% LIBERO-ID, 82.6% on Long); VPP2 maintains 98.8% in-distribution while pushing LIBERO-OOD to 63.9% and demonstrating real-world zero-shot ALOHA transfer.
- **vs $\pi_{0.5}$ / X-VLA / Xiaomi-Robotics-1**: Representative VLA models map VLM embeddings directly to action experts without explicit physical future rollouts, trailing VPP2 by 18.5 percentage points on zero-shot ALOHA ($\pi_{0.5}$ at 40.0%) and by over 18 percentage points on RoboDojo success rate (Xiaomi-Robotics-1 at 13.93%).

## Rating
- Novelty: ⭐⭐⭐⭐☆ Combines event-level disambiguating pretraining, single-step consistency distillation, and LoRA-protected MoT action modeling into a well-motivated recipe that directly resolves WAM generalization collapse, though individual building blocks are established techniques.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Covers open-ended video instruction following (GPT + human win rates), real-world zero-shot ALOHA across 10 categories, LIBERO-ID/Pro/OOD, and full RoboDojo breakdowns, though internal ablations on LoRA, coordinate alignment, and caption facets are sparse.
- Writing Quality: ⭐⭐⭐⭐☆ Clear diagnosis, crisp three-stage narrative, and well-structured tables, though several training details (total dataset hours/clips and action-expert hyperparameters) are left brief.
- Value: ⭐⭐⭐⭐⭐ Offers a high-impact blueprint for building generalizable, real-time world action models backed by strong empirical margins and released code/checkpoints.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Perceive, Predict, and Plan: A Unified World Action Model for Egocentric Dexterous Manipulation](perceive_predict_and_plan_a_unified_world_action_model_for_egocentric_dexterous_.md)
- [\[ICLR 2026\] ViPRA: Video Prediction for Robot Actions](../../ICLR2026/robotics/vipra_video_prediction_for_robot_actions.md)
- [\[ICLR 2027\] FastOPD: On-Policy Distillation for Lightweight VLA Deployment](fastopd_on-policy_distillation_for_lightweight_vla_deployment.md)
- [\[ICLR 2027\] World Action Modeling with Progressive Visual Planning](world_action_modeling_with_progressive_visual_planning.md)
- [\[ICLR 2027\] Residual Modeling Closes the Regression and Generative Policy Gap in Robot Learning](residual_modeling_closes_the_regression_and_generative_policy_gap_in_robot_learn.md)

</div>

<!-- RELATED:END -->
