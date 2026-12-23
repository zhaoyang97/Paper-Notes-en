---
title: >-
  [Paper Note] CogWAM: Aligning Semantic Cognition with World Action Modeling via Event-Driven Interfaces
description: >-
  [ICLR 2027][Robotics & Embodied AI][World-Action Model] CogWAM aligns task cognition with world-action modeling via an event-triggered persistent Semantic State and progress-conditioned WORLD/ACTION queries, reaching 15.56/11.70% on RoboDojo and cutting real-world state regenerations by 16.4x.
tags:
  - ICLR 2027
  - Robotics & Embodied AI
  - World-Action Model
  - Event-Triggered Semantic State
  - Long-Horizon Manipulation
date: 2026-12-19
content_hash: 62bd8e00f33d7651
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/robotics/cogwam_aligning_semantic_cognition_with_world_action_modeling_via_event-driven_i/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/robotics/cogwam_aligning_semantic_cognition_with_world_action_modeling_via_event-driven_i/) for clean math rendering, diagrams, and cross-venue search.

# CogWAM: Aligning Semantic Cognition with World Action Modeling via Event-Driven Interfaces

**Conference**: ICLR 2027  
**arXiv**: [2609.37721](https://arxiv.org/abs/2609.37721)  
**OpenReview**: [https://openreview.net/forum?id=iLWD9TsyMO](https://openreview.net/forum?id=iLWD9TsyMO)  
**Code**: [https://github.com/HorizonRobotics/CogWAM](https://github.com/HorizonRobotics/CogWAM)  
**Area**: Robotics & Embodied AI  
**Keywords**: World-Action Model, Event-Triggered Semantic State, Long-Horizon Manipulation, Mixture-of-Transformers, Vision-Language-Action Model  
**Web**: [https://en.papernotes.org/ICLR2027/robotics/cogwam_aligning_semantic_cognition_with_world_action_modeling_via_event-driven_i/](https://en.papernotes.org/ICLR2027/robotics/cogwam_aligning_semantic_cognition_with_world_action_modeling_via_event-driven_i/)  

## TL;DR
CogWAM aligns high-level task cognition with low-level world-action learning through an event-triggered persistent Semantic State and progress-conditioned WORLD/ACTION queries, achieving 15.56/11.70% Score/SR on RoboDojo and 58.0/43.8% SSR/SR on BiCoord without prior robot-action pretraining while reducing real-world Semantic State regenerations by 16.4x.

## Background & Motivation
Recent robot foundation models have progressed along two complementary fronts. Vision-language-action models (VLAs) such as $\pi_{0.5}$, Hi Robot, MemoryVLA, and SeqVLA leverage vision-language pretraining to add high-level semantic reasoning, temporal memory, and subtask prediction. In parallel, world-action models (WAMs) such as Unified World Models, DreamZero, Fast-WAM, LaWAM, and SG-WAM augment action learning with future-world prediction to provide spatial and physical interaction supervision. Yet combining semantic reasoning and future prediction does not automatically keep local predictions and actions aligned with global task progress: a single visual observation often cannot distinguish which subtasks have already been completed, so a locally plausible scene rollout or motor trajectory can still target an already finished or premature stage.

Two structural tensions underlie this misalignment. The first is a timescale mismatch: reactive physical control requires frequent action-chunk replanning, whereas task semantics change only at sparse stage boundaries. Regenerating semantic context synchronously at every control cycle (or invoking an external System-2 planner repeatedly) exceeds real-time latency budgets, while refreshing asynchronously at a fixed low frequency misses actual stage transitions. The second tension is objective divergence: future-world prediction must capture scene evolution and object geometry, whereas action generation must output executable motor trajectories. Both branches share perceptual grounding and task progress, yet require distinct specialized representations at readout.

CogWAM addresses both tensions by compressing task progress into a lightweight, persistent language-level cognitive state and injecting it into world-action learning via an explicit interface. **Core idea: maintain an event-triggered persistent Semantic State that updates only when visual observations signal a stage transition, and route that shared progress context through separate progress-conditioned WORLD and ACTION queries into a dual-stream Mixture-of-Transformers for training-time DINO future-feature prediction and inference-time direct action generation.**

## Method

### Overall Architecture
Given current multi-view RGB observations $\mathcal{O}_t$, a global task instruction $\ell$, and the previously maintained persistent Semantic State $S_{t^-} = (m_{t^-}, s_{t^-})$ recording completed task events $m_{t^-}$ and the active subtask $s_{t^-}$, CogWAM factorizes its joint distribution into two stages. First, a VLM backbone (RynnBrain1.1-2B) updates the Semantic State to $S_t$ consistent with observed progress. Second, two sets of learnable queries appended to the VLM sequence extract progress-conditioned representations $\bm{H}_t^w$ and $\bm{H}_t^a$, which condition a 30-layer dual-stream Mixture-of-Transformers (MoT) anchored on current multi-view features $\mathcal{Z}_t$ from a frozen DINOv3 encoder. During training, the World stream predicts future multi-view DINOv3 features $\mathcal{Z}_{t+H}$ as a physical representation co-objective, while at inference the World stream is completely removed so the Action stream directly predicts continuous action chunks $\bm{a}_t$.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Multi-View Observations + Instruction<br/>+ Previous Persistent Semantic State"] --> B["Event-Triggered Semantic State Planning<br/>Single-Pass KEEP/UPDATE Transition Check"]
    B -->|"KEEP Reuse / UPDATE Append"| C["Progress-Conditioned WORLD/ACTION Interface<br/>Dual Learnable Query Readout in VLM"]
    C --> D["Latent World-Action MoT Modeling<br/>Dual-Stream MoT Anchored on Current DINOv3"]
    D -->|"Training-Only Flow Matching"| E["Future Multi-View DINOv3 Prediction"]
    D -->|"Training & Inference"| F["Continuous Action Chunk Generation (H=25)"]
```

### Key Designs

**1. Event-Triggered Semantic State Planning: decoupling semantic evolution from high-frequency control**

In long-horizon manipulation, visually similar states frequently recur after different histories (history-dependent state aliasing), yet regenerating semantic plans autoregressively at every replanning step blows past real-time control budgets, while fixed-rate asynchronous updates lag behind real stage boundaries. CogWAM maintains a language-level persistent Semantic State $S_t = (m_t, s_t)$ and separates transition detection from state generation. At each replanning step, the VLM predicts a binary decision $d_t \in \{\texttt{KEEP}, \texttt{UPDATE}\}$ directly from its final hidden state in a single forward pass without autoregressive decoding. On a `KEEP` decision, $S_{t^-}$ persists unchanged across action chunks; only when visual evidence indicates a stage transition (`UPDATE`) does the model autoregressively generate a memory increment $\Delta m_t$ and the new active subtask $s_t$, appending $\Delta m_t$ positionally to the memory list:

$$
S_t = \begin{cases} S_{t^-}, & d_t = \texttt{KEEP}, \\ (m_{t^-} \oplus \Delta m_t, s_t), & d_t = \texttt{UPDATE}. \end{cases}
$$

This event-triggered design lets task context persist smoothly across multiple replanning cycles while preserving the same boundary responsiveness as synchronous updating. Computing memory increments positionally via longest common prefix rather than set difference also preserves repeated subtasks (such as inserting multiple pens into a holder) instead of collapsing them into empty increments.

**2. Progress-Conditioned WORLD/ACTION Interface: sharing task progress without branch representation conflict**

Maintaining task progress alone does not specify how semantic context should be routed to two heterogeneous physical objectives. Compressing both future-world prediction and motor control through a single readout bottleneck forces diverging gradient directions to compete, whereas attaching external heads with detached world gradients (as in a dual-DiT baseline) prevents the world objective from shaping the shared VLM trunk. CogWAM appends two dedicated sets of learnable query tokens after the observation, instruction, and Semantic State $S_t$ in the causal VLM sequence—16 `WORLD` queries and 25 `ACTION` queries at hidden dimension 2048 (only 0.084M additional parameters)—to produce $\bm{H}_t^w$ and $\bm{H}_t^a$ for the two branches.

Layer-wise gradient alignment (GA) and magnitude ratio (MR) measurements across the shared VLM trunk validate this architecture: in CogWAM, world and action gradients align most strongly in the visual tower (median GA 0.182) and decay monotonically through the language layers down to 0.047 in the final third, while relative world-gradient magnitude rises from 0.17 to 0.53. Both objectives therefore rely on shared object and geometric grounding in early layers but require distinct subspaces at readout. Separate queries preserve this shared-grounding, specialized-readout structure at negligible parameter cost and transfer cleanly to other WAM backbones such as Fast-WAM.

**3. Latent World-Action MoT Modeling: compact control-relevant future targets and leak-free co-training**

Predicting pixel-level future videos is computationally heavy and spends capacity reconstructing appearance textures irrelevant to manipulation. CogWAM instead uses a frozen DINOv3 ViT-B/16 encoder to map current and future (16-frame stride) multi-view images into compact latent representations $\mathcal{Z}_t$ and $\mathcal{Z}_{t+H}$, and instantiates the World stream (442M, width 512) and Action stream (1.01B, width 1024) inside a 30-layer Mixture-of-Transformers (MoT). Both streams share $\mathcal{Z}_t$ as the current visual anchor and interact via multimodal self-attention while keeping modality-specific cross-attention and feed-forward blocks, conditioned on $\bm{H}_t^w$ and $\bm{H}_t^a$ respectively to predict future latents and continuous action chunks ($H=25$) via flow matching.

To prevent target leakage and train-inference mismatch, a structured attention mask blocks Action tokens from attending to future-latent tokens during joint training. Future-latent prediction thus acts purely as a training-time representation objective, allowing the entire World stream and future-encoding path to be discarded at inference for low-latency closed-loop execution.

### Loss & Training
CogWAM jointly optimizes action flow-matching loss $\mathcal{L}_{\mathrm{action}}$, future-latent flow-matching loss $\mathcal{L}_{\mathrm{world}}$, and semantic transition loss $\mathcal{L}_{\mathrm{sem}}$. Both physical branches interpolate Gaussian noise with their targets under a shifted uniform schedule ($\sigma = su / (1+(s-1)u)$, $s=5.0$) and regress velocity fields $\bm{\epsilon} - \bm{x}_0$. The semantic branch applies decision cross-entropy $\mathcal{L}_{\mathrm{dec}}$ to all samples and autoregressive generation loss $\mathcal{L}_{\mathrm{gen}}$ only on annotated `UPDATE` frames:

$$
\mathcal{L} = \mathcal{L}_{\mathrm{action}} + \lambda_{\mathrm{world}}\mathcal{L}_{\mathrm{world}} + \lambda_{\mathrm{sem}}\left(\mathcal{L}_{\mathrm{dec}} + \mathbf{1}[d_t^\star = \texttt{UPDATE}]\mathcal{L}_{\mathrm{gen}}\right),
$$

with $\lambda_{\mathrm{world}} = 1.0$ and $\lambda_{\mathrm{sem}} = 0.005$. To overcome the two core challenges of state-conditioned training, the authors introduce two strategies:
- **Boundary-Aware Semantic Sampling**: Because semantic transitions are sparse (only 9.19% of eligible replanning frames are `UPDATE`), a dedicated semantic dataloader samples a balanced 1:1:1 ratio per device (2 `UPDATE`, 2 `hard KEEP` frames one replanning interval before or after a boundary, and 2 random `KEEP` frames) to sharpen transition localization, while the physical batch (768 global) samples uniformly over frames to avoid undersampling long-horizon episodes.
- **Progressive Semantic Conditioning**: To mitigate exposure bias from conditioning on ground-truth states during training but predicted states at test time, the context fed into the WORLD/ACTION queries is replaced with model-predicted states $\widehat{S}_t$ with an increasing probability $\rho_k$ (0 until 30k steps, 0.2 at 40k, 0.5 at 50k), while semantic supervision remains anchored to ground-truth annotations.

Offline subtask boundaries are generated once before training using GPT-5.6 Sol with predefined ordered stage checklists (absorbing unlabelled gaps to prevent spurious transitions); no external VLM is called during training or inference. The full model (4.27B total including the 85.7M frozen teacher, 4.19B trainable) is trained for 50,000 steps on 8x8 NVIDIA H20 GPUs with learning rates of $1\times 10^{-5}$ for the VLM backbone and $1\times 10^{-4}$ for queries and action modules; inference uses a 20-step Euler solver without CFG and replans every 10 frames.

## Key Experimental Results

### Main Results
On the 42-task RoboDojo benchmark (Table 1) and the 18-task BiCoord long-horizon bimanual benchmark (Table 2), CogWAM substantially outperforms prior baselines without robot-action pretraining and surpasses several embodied-pretrained VLA models.

**Table 1: Multi-Task Evaluation on RoboDojo (Score / Success Rate, %)**

| Method | Robot Pretraining | Generalization | Precision | Long-Horizon | Memory | Open | Average |
|---|---|---|---|---|---|---|---|
| $\pi_{0.5}$ | Yes | 13.38 / 8.17 | 12.40 / 5.50 | 23.54 / 14.67 | 5.89 / 4.67 | 1.98 / 1.67 | 11.44 / 6.93 |
| Hy-Embodied-0.5-VLA | Yes | 11.78 / 8.39 | 13.81 / 8.00 | 25.74 / 14.92 | 13.37 / 12.11 | 0.65 / 0.58 | 13.07 / 8.80 |
| GalaxeaVLA (G0.5) | Yes | 18.46 / 12.83 | 28.25 / 20.42 | 44.12 / 32.25 | 8.61 / 7.33 | 1.73 / 1.58 | 20.23 / 14.88 |
| DM0.5 | Yes | 15.77 / 10.95 | 24.82 / 16.75 | 33.70 / 19.50 | 47.74 / 47.44 | 2.43 / 2.08 | 24.90 / 19.34 |
| Fast-WAM | No | 2.33 / 1.11 | 1.96 / 0.00 | 9.14 / 5.17 | 3.55 / 3.44 | 0.42 / 0.42 | 3.48 / 2.03 |
| StarVLA-$\alpha$ | No | 3.94 / 2.33 | 9.90 / 4.33 | 14.15 / 6.50 | 3.34 / 2.44 | 0.67 / 0.58 | 6.40 / 3.24 |
| X-WAM | No | 7.39 / 3.33 | 6.72 / 1.83 | 17.47 / 9.08 | 6.32 / 4.67 | 0.57 / 0.25 | 7.69 / 3.83 |
| Fast-WAM + CogWAM Interface | No | 12.28 / 9.00 | 19.61 / 13.50 | 23.69 / 14.75 | 9.17 / 8.00 | 1.93 / 1.75 | 13.33 / 9.40 |
| **CogWAM (Ours)** | **No** | **15.53 / 12.17** | **24.45 / 19.00** | **28.14 / 19.00** | **7.65 / 6.33** | **2.05 / 2.00** | **15.56 / 11.70** |

**Table 2: Multi-Task Evaluation on BiCoord (SSR / SR, %, 6 longest-horizon tasks and 18-task average)**

| Method | Clean Table | Cook | Exchange Mics | Exchange Pots | Match Blocks | Put Objects Cabinet | Average (18 Tasks) |
|---|---|---|---|---|---|---|---|
| RDT | 17.5 / 0.0 | 31.0 / 9.0 | 35.0 / 23.0 | 96.0 / 92.0 | 7.0 / 1.0 | 49.0 / 31.0 | 34.8 / 16.9 |
| OpenVLA-OFT | 25.0 / 2.0 | 25.0 / 10.0 | 67.5 / 66.0 | 56.0 / 53.0 | 8.7 / 5.0 | 49.5 / 26.0 | 36.5 / 23.1 |
| $\pi_0$ | 46.2 / 6.0 | 29.5 / 14.0 | 59.5 / 52.0 | 60.5 / 52.0 | 18.7 / 8.0 | 24.0 / 6.0 | 43.2 / 27.2 |
| $\pi_{0.5}$ | 61.5 / 24.0 | 48.0 / 31.0 | 62.0 / 55.0 | 68.0 / 61.0 | 15.0 / 6.0 | 58.5 / 42.0 | 50.8 / 35.6 |
| **CogWAM (Ours)** | **80.0 / 50.0** | **77.5 / 52.0** | 56.5 / 49.0 | 76.5 / 70.0 | 17.3 / 7.0 | **84.0 / 74.0** | **58.0 / 43.8** |

On a dual-arm AgileX PIPER real robot, CogWAM achieves 94/120 (78.3%) success across six multi-stage tabletop tasks (20/20 on Place Objects, 18/20 on Put in Drawer and Fill Pen Holder, and 5/20 on Block Sorting), and 72/120 (60.0%) under four controlled distribution shifts (spatial location, object appearance, distractors, and novel objects).

### Ablation Study

**Table 3: Stepwise Decomposition on RoboDojo (Score / SR, %)**

| Config | Gen. | Prec. | Long-H. | Mem. | Open | Avg. | Note |
|---|---|---|---|---|---|---|---|
| Action MoT | 8.00 / 5.20 | 18.20 / 12.60 | 21.62 / 12.00 | 3.50 / 2.00 | 2.10 / 1.90 | 10.68 / 6.74 | action-only MoT baseline |
| MoT (+DINO Future Pred.) | 11.73 / 8.83 | 21.24 / 14.00 | 21.88 / 13.64 | 5.72 / 4.67 | 1.05 / 1.00 | 12.32 / 8.43 | future prediction mainly lifts grounding and precision |
| **CogWAM (+Semantic Interface)** | **15.53 / 12.17** | **24.45 / 19.00** | **28.14 / 19.00** | **7.65 / 6.33** | **2.05 / 2.00** | **15.56 / 11.70** | full model; largest jump in Long-Horizon |

**Table 4: Real-World Semantic Update Cost on Place in Bag (RTX 5090, 30 Hz control / 333 ms replanning budget)**

| Update Strategy | Total Calls | Regen. $\downarrow$ | Mean Latency (ms) $\downarrow$ | Dec. Tokens $\downarrow$ | Transition Delay (ms) $\downarrow$ |
|---|---|---|---|---|---|
| Synchronous | 65.4 | 65.4 | 927.8 | 45 | 152 |
| Asynchronous (1 Hz) | 22.1 | 22.1 | 309.3 | 45 | 502 |
| **Event-triggered (Ours)** | 65.4 | **4.0** | **146.7** | **0** (on KEEP) | **152** |

### Key Findings
- **Complementary roles of world prediction and semantic conditioning**: Adding DINO-space future prediction to Action MoT mainly improves Generalization (+3.73 Score) and Precision (+3.04) while barely moving Long-Horizon (+0.26). Adding the CogWAM Interface then delivers the largest boost on Long-Horizon (+6.26 Score) alongside broad gains across all categories, confirming that future prediction strengthens perceptual grounding while the Semantic State reduces conditional action uncertainty over long horizons.
- **Strong cross-architecture portability**: Attaching the exact same semantic interface to Fast-WAM (built on a pretrained Wan2.2-TI2V-5B video backbone) without modifying its predictive formulation boosts its RoboDojo average Score/SR from 3.48/2.03% to 13.33/9.40% (+17.65 Precision, +14.55 Long-Horizon). CogWAM's scratch-trained 0.44B DINOv3 world stream further outperforms the 5B video variant overall (trailing only on Memory), highlighting the efficiency of compact control-relevant latents.
- **Update timing matters more than update frequency**: Synchronous updating fails to beat asynchronous updating on task success while incurring 927.8 ms latency on the real robot (2.8x over the 333 ms budget). Event-triggered updating cuts Semantic State regenerations by 16.4x (65.4 to 4.0) and lowers latency to 146.7 ms while matching synchronous updating's 152 ms transition delay.
- **Fine-grained bimanual dexterity remains a bottleneck**: Gains are smaller or absent on tasks dominated by tight low-level bimanual coordination (such as Exchange Mics and Sweep Block in BiCoord) and real-world Block Sorting (5/20), showing that semantic progress alignment cannot substitute for fine contact-rich control.

## Highlights & Insights
- **Empirical gradient verification of the query interface**: Rather than assuming dual queries help, the authors measure layer-wise gradient alignment and magnitude ratios inside the shared VLM trunk, showing that world and action objectives share early visual grounding but diverge in deeper language layers, directly justifying separate WORLD/ACTION readouts.
- **Internalizing System-2 deliberation as single-pass gating plus sparse decoding**: Instead of running an external VLM agent to repeatedly replan or correct a controller, CogWAM predicts `KEEP`/`UPDATE` from the final hidden state with zero decoding tokens and reserves autoregressive generation for the ~4 genuine stage boundaries per rollout.
- **Portable plug-and-play semantic bridge**: The 3.8x jump on Fast-WAM demonstrates that the combination of an event-triggered persistent state, progress-conditioned dual queries, boundary-aware sampling, and progressive conditioning can be transplanted onto heterogeneous video- or latent-based WAMs and long-horizon embodied policies.

## Limitations & Future Work
- **Append-only Semantic State cannot self-correct**: As the authors note, the cumulative memory $m_t$ is append-only; once a false transition or failed grasp is mistakenly committed as completed, the policy has no mechanism to roll back or revise the erroneous state. Uncertainty-aware state revision and failure recovery are clear next steps.
- **Offline supervision relies on predefined stage checklists**: Training-time boundary labels are produced offline by GPT-5.6 Sol using task-specific ordered stage checklists, which limits scalability to open-ended tasks lacking fixed stage decompositions; unsupervised or self-supervised event discovery could remove this dependency.
- **Incomplete isolation of memory vs. active subtask**: The Table 5 ablation transitions from MoT to CogWAM by adding VLM task-progress conditioning and the event-triggered Semantic State together, leaving the separate contributions of active-subtask conditioning versus accumulated event memory unisolated. Moreover, on RoboDojo Memory (7.65/6.33 vs. DM0.5's 47.74/47.44), compact language summaries remain weaker than large-scale embodied pretraining for visually intensive short-term memory tasks.

## Related Work & Insights
- **vs Fast-WAM**: Fast-WAM also discards the future-prediction branch at inference and uses world modeling purely as a training co-objective, but lacks task-progress tracking; CogWAM both replaces its 5B video backbone with a 0.44B DINOv3 stream and demonstrates that adding the CogWAM Interface raises Fast-WAM's RoboDojo Score nearly 4x.
- **vs $\pi_{0.5}$ / Hi Robot / SeqVLA**: These hierarchical or completion-aware VLAs focus on semantic decomposition and subtask prediction without coupling maintained task progress into predictive world modeling; CogWAM explicitly bridges both through a shared Semantic State and specialized WORLD/ACTION queries.
- **vs HarnessWAM / VLAs-as-Tools**: Agentic System-1/System-2 frameworks keep an external VLM manager above the policy to route, plan, or correct trajectories, incurring high latency and decoupled representations; CogWAM internalizes semantic state maintenance into the end-to-end world-action interface with single-pass event detection.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Event-triggered persistent Semantic States and progress-conditioned dual queries cleanly resolve the timescale and representation mismatch between VLAs and WAMs.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Strong coverage across RoboDojo, BiCoord, and dual-arm real-world tasks with distribution shifts, cross-architecture transfer, deployment latency profiling, and layer-wise gradient analysis.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear problem formulation, well-aligned claims and evidence, and candid reporting of ablation scope and limitations.
- Value: ⭐⭐⭐⭐⭐ Offers a reusable, architecture-agnostic semantic interface for world-action models alongside a practical 16.4x reduction in real-time state regeneration overhead.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] World Action Modeling with Progressive Visual Planning](world_action_modeling_with_progressive_visual_planning.md)
- [\[ICLR 2027\] Do Robotic World Models Really Follow Actions? Diagnosing and Aligning Action-Conditioned Generation for Policy Learning](do_robotic_world_models_really_follow_actions_diagnosing_and_aligning_action-con.md)
- [\[ICLR 2027\] FlowWAM: Optical Flow as a Unified Action Representation for World Action Models](flowwam_optical_flow_as_a_unified_action_representation_for_world_action_models.md)
- [\[ICLR 2027\] Long-WAM: Scaling the Context of World-Action Models](long-wam_scaling_the_context_of_world-action_models.md)
- [\[ICLR 2027\] OpenWAM: An Open, Modular Exploration Towards Systematic World–Action Model Pretraining](openwam_an_open_modular_exploration_towards_systematic_worldaction_model_pretrai.md)

</div>

<!-- RELATED:END -->
