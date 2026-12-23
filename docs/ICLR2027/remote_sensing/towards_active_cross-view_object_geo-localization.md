---
title: >-
  [Paper Note] Towards Active Cross-View Object Geo-Localization
description: >-
  [ICLR 2027][Remote Sensing][Active Geo-Localization] ActiveMoPT introduces ActiveGeo, enabling a UAV agent to reuse an initial prompt, actively select unseen viewpoints, and adaptively stop via three-stage training (multi-view adaptation, SFT, and cost-aware GRPO), achieving SOTA on MoP-UAV with 1.45 views on average.
tags:
  - ICLR 2027
  - Remote Sensing
  - Cross-View Object Geo-Localization
  - Active Perception
  - Reinforcement Learning
date: 2026-12-19
content_hash: d279640687f43dcf
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/remote_sensing/towards_active_cross-view_object_geo-localization/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/remote_sensing/towards_active_cross-view_object_geo-localization/) for clean math rendering, diagrams, and cross-venue search.

# Towards Active Cross-View Object Geo-Localization

**Conference**: ICLR 2027  
**arXiv**: [2609.19662](https://arxiv.org/abs/2609.19662)  
**OpenReview**: [https://openreview.net/forum?id=AMxZBBqCXB](https://openreview.net/forum?id=AMxZBBqCXB)  
**Area**: Remote Sensing  
**Keywords**: Cross-View Object Geo-Localization, Active Perception, UAV Vision, Reinforcement Learning, GRPO  
**Web**: [https://en.papernotes.org/ICLR2027/remote_sensing/towards_active_cross-view_object_geo-localization/](https://en.papernotes.org/ICLR2027/remote_sensing/towards_active_cross-view_object_geo-localization/)  

## TL;DR
This paper introduces Active Cross-View Object Geo-Localization (ActiveGeo) and the three-stage ActiveMoPT framework, enabling a UAV agent to reuse the initial target prompt, sequentially select informative unseen viewpoints, and adaptively decide when to stop—achieving state-of-the-art accuracy on MoP-UAV with only 1.45 query views on average and strong zero-shot gains on ActiveGeo-858.

## Background & Motivation
Cross-view object geo-localization (CVOGL) seeks to locate a target object specified by prompts in a query image (e.g., UAV, mobile, or vehicle view) on a satellite reference image. From DetGeo, which first formalized the task, through GeoFormer, OCGNet, TROGeo, and ReCOT, to MoPT, which extended prompting to point, box, and language cues, prior methods have steadily improved cross-view alignment and localization decoding. Yet all of these systems remain strictly passive: the query image is fixed prior to inference, forcing the model to predict the satellite bounding box from a single observation even when that view is occluded, poorly scaled, or geometrically ambiguous.

The core tension is that mobile embodied agents such as UAVs can physically move to acquire more informative viewpoints, yet turning CVOGL into an active perception loop introduces three tightly coupled challenges. First, the user prompt is provided only once with the initial image; repeatedly re-prompting the target after every movement is unrealistic, so the model must preserve the initial target identity across unprompted subsequent views. Second, unseen candidate viewpoints are visually unavailable before movement, meaning the agent must infer where to look next solely from its current localization state and observation history. Third, every additional view incurs sensing, flight, and compute overhead, and uninformative viewpoints can even degrade an already accurate prediction.

This paper bridges CVOGL and agentic decision-making by formalizing Active Cross-View Object Geo-Localization (ActiveGeo) and building ActiveMoPT on top of MoPT. **Core idea: decouple multi-view localization and active view acquisition into a three-stage pipeline—Multi-View Prompt-Preserving Adaptation, Trajectory-Guided Policy Initialization (SFT), and Cost-Aware Policy Refinement (GRPO)—so the localizer reliably aggregates unprompted views while a lightweight closed-loop RL policy learns where to observe next and when to stop.**

## Method

### Overall Architecture
ActiveMoPT comprises two modules: a **Multi-View Localizer** and an **Action Policy**. At $t=1$, before acquiring any extra UAV observations, its localizer is identical to pretrained MoPT. At each step, the localizer incorporates the newly captured UAV view into a prompt-preserving query state and predicts the target bounding box on the satellite reference image. The lightweight action policy then inspects the updated query state alongside a binary observation-history embedding of seen versus unseen viewpoints, deciding either to output `Stop` and return the current box, or to output `Continue` and choose an unobserved viewpoint ID from 54 predefined discrete UAV viewpoints. Training proceeds in three stages: adapting the multi-view localizer first, then freezing it to initialize the policy with SFT and refine it with cost-aware GRPO.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400, 'subGraphTitleMargin': {'top': 8, 'bottom': 16}}}}%%
flowchart TD
    A["Input: Satellite Image + Initial UAV View<br/>with Multimodal Prompt (P/B/L)"] --> B["Initial Prompt-UAV Interaction<br/>Frozen Encoders & Attn_init -> Q_1"]
    subgraph S1["Multi-View Prompt-Preserving Adaptation"]
        direction TB
        C["Shared Multi-View Cross-Attention Attn_mv<br/>Recursively Updates Query State Q_t"] --> D["Satellite Decoding & Preserve-Improve Loss L_PI<br/>Predicts Current Box b_t"]
    end
    B --> S1
    S1 --> E["Action Policy (770K Params)<br/>Current State + Observation-History Embedding"]
    E -->|Stop| F["Return Final Satellite Bounding Box b_t"]
    E -->|Continue: Select Unseen View ID| G["Trajectory-Guided Policy Initialization (SFT)<br/>Offline Greedy Oracle Cold Start"]
    G --> H["Cost-Aware Policy Refinement (GRPO)<br/>Closed-Loop Gain-Cost Optimization"]
    H -->|Acquire Next UAV View| C
```

### Key Designs

**1. Multi-View Prompt-Preserving Adaptation: Aggregating Unprompted Views Without Drift**

Standard MoPT applies its Prompt-UAV cross-attention (`Attn_init`) only once on the initial prompted UAV view. Directly reusing `Attn_init` on subsequent unprompted views breaks prompt-visual grounding and causes two-view mIoU to collapse from 0.392 to 0.155. To preserve the initial target specification, ActiveMoPT freezes the visual encoder (DINOv2-Base), language encoder (CLIP ViT-L/14), and `Attn_init`, treating the first-step query tokens as a target-anchored state. It then introduces a dedicated, step-shared multi-view cross-attention module (`Attn_mv`) that recursively updates the query tokens using each newly acquired UAV feature map as keys and values:

$$\mathbf{Q}_t = \operatorname{Attn}_{\mathrm{mv}}\left(\mathbf{Q}_{t-1}, \mathbf{F}_{\mathrm{UAV}_t}\right), \quad t = 2, \ldots, T$$

Because newly captured views can be noisy or misleading, standard detection supervision alone cannot prevent good initial predictions from regressing. The authors introduce a **Preserve-Improve Loss ($\mathcal{L}_{\mathrm{PI}}$)** parameterized by a success threshold $\tau=0.5$. If the first-step prediction is already successful ($u_1^i \ge \tau$), the loss penalizes the final IoU $u_T^i$ only when it drops below $\tau$. If the first-step prediction fails ($u_1^i < \tau$), two hinge terms jointly penalize any drop below $u_1^i$ and push $u_T^i$ toward $\tau$:

$$\mathcal{L}_{\mathrm{PI}}^{i}=\begin{cases}\max\left(0,\tau-u_{T}^{i}\right), & u_{1}^{i}\geq\tau,\\[4pt] \max\left(0,u_{1}^{i}-u_{T}^{i}\right)+\max\left(0,\tau-u_{T}^{i}\right), & u_{1}^{i}<\tau.\end{cases}$$

The total adaptation loss $\mathcal{L}_{\mathrm{MV}}=\mathcal{L}_{\mathrm{Det}}^{(1)}+\mathcal{L}_{\mathrm{Det}}^{(T)}+\mathcal{L}_{\mathrm{PI}}$ applies DETR-style detection losses only at the first and final steps rather than at every intermediate step. Intermediate query states must balance immediate localization with carrying representations for future views; enforcing greedy detection supervision at every step degrades multi-view aggregation (Appendix Table 7).

**2. Trajectory-Guided Policy Initialization (SFT): Offline Greedy Oracle Cold Start**

Because candidate UAV views are unobserved prior to selection, running RL from a randomly initialized policy over 54 discrete viewpoints and a stopping action leads to inefficient exploration. Keeping the adapted localizer frozen, Stage 2 constructs an offline oracle trajectory dataset using full training-scene access to supervise a compact 770K-parameter policy consisting of a binary `Stop Head` and a 54-way `View Head`.

At each step, the frozen localizer predicts a box with IoU $u_t$. If $u_t > 0.70$, the oracle immediately labels `Stop`. Otherwise, it evaluates every unobserved candidate viewpoint $v$ to compute the marginal localization gain $\Delta u_t^{(v)} = u_{t+1}^{(v)} - u_t$. If the maximum gain exceeds an empirically chosen threshold of 0.015, the oracle assigns `Continue` with that best viewpoint and appends it to the history (up to 7 views total); otherwise it assigns `Stop`. Conditioned on the current query state and a binary observation-history embedding marking seen versus unseen views, the policy is trained with $\mathcal{L}_{\mathrm{SFT}}=\mathcal{L}_{\mathrm{stop}}+\mathcal{L}_{\mathrm{view}}$ (binary cross-entropy plus masked cross-entropy over unseen IDs), giving the agent basic viewpoint preferences and initial stopping awareness.

**3. Cost-Aware Policy Refinement (GRPO): Balancing Localization Gain Against Observation Cost**

The SFT policy imitates a greedy oracle governed by a fixed 0.015 gain threshold without explicitly penalizing sensing cost, resulting in aggressive acquisition (1.886 views on average). Stage 3 keeps the localizer frozen and refines only the policy via closed-loop Group Relative Policy Optimization (GRPO) with a step-wise **Gain-Cost Reward**. Letting $u_t^{\max}$ denote the best IoU achieved up to step $t$, choosing `Stop` yields zero reward, whereas choosing `Continue` earns the net improvement over $u_t^{\max}$ minus a per-view acquisition cost $\lambda$.

A practical design handles zero-overlap hard cases: when both $u_t^{\max}=0$ and $u_{t+1}=0$, IoU provides zero gradient even if the new view moves the predicted box closer to the target, so charging $\lambda$ alone would push the policy to quit prematurely. Under this condition, the reward falls back to the reduction in normalized center distance $\Delta \rho_t = \rho_t^{\min} - \rho_{t+1}$:

$$r_{t}=\begin{cases}0, & d_{t}=\textsc{Stop},\\[4pt] \Delta\rho_{t}-\lambda, & d_{t}=\textsc{Continue},\; u_{t}^{\max}=0,\; u_{t+1}=0,\\[4pt] (u_{t+1}-u_{t}^{\max})-\lambda, & \text{otherwise}.\end{cases}$$

Future returns $R=\sum_{k=t}^{T-1} r_k$ are standardized across groups of 32 sampled trajectories per episode to compute the group-relative advantage $A$, which optimizes the clipped GRPO objective with a KL penalty toward the frozen SFT policy ($\epsilon_c=0.2, \beta=0.02$). This frees the policy from the manual SFT threshold and yields a sharper accuracy-efficiency trade-off.

### A Worked Example
Consider a hard failure case from Appendix Fig. 5. Starting from one initial UAV view and a multimodal target prompt, the frozen `Attn_init` produces initial query tokens whose first-step satellite box completely misses the target (IoU = 0.000). Reading the current query state and observation-history mask, the action policy selects `Continue` and requests a second viewpoint whose orientation and spatial layout align more closely with the satellite view (such as the frequently favored View 54). Integrating this view through `Attn_mv` shifts the predicted box toward the target (IoU rises to 0.033 with reduced center distance). The policy requests one more complementary view; after fusing the third observation, the prediction locks onto the target (IoU jumps to 0.608), and the policy outputs `Stop`, resolving an initial failure in 3 views.

### Loss & Training
- **Stage 1 (Multi-View Prompt-Preserving Adaptation)**: Initialized from MoPT (DINOv2-Base visual encoder, CLIP ViT-L/14 language encoder, $512\times 512$ resolution, 256-dim states, 100 object queries) with encoders and `Attn_init` frozen. Trained for 24 epochs using $\mathcal{L}_{\mathrm{MV}}$ at learning rate $5\times 10^{-5}$, sampling 2–4 UAV views and a random non-empty subset of P/B/L prompts per trajectory, with $\tau=0.5$ and PI weights $(w_s, w_m, w_r)=(3, 1, 0.5)$.
- **Stage 2 (Trajectory-Guided Policy Initialization)**: Localizer frozen; 770K-parameter policy trained for 24 SFT epochs at learning rate $10^{-4}$ on greedy oracle trajectories (stop if IoU $> 0.70$, minimum gain $> 0.015$, max 7 views).
- **Stage 3 (Cost-Aware Policy Refinement)**: Initialized from the best closed-loop SFT checkpoint; localizer frozen; policy optimized for 2 GRPO epochs at learning rate $10^{-5}$ with 32 sampled trajectories per group, $\epsilon_c=0.2$, $\beta=0.02$, and $\lambda=0.01$. Evaluation enforces a 7-view cap with no access to ground-truth IoU.

## Key Experimental Results

### Main Results
Evaluated on MoP-UAV (100 test scenes, 17,447 target episodes) and the newly constructed zero-shot benchmark ActiveGeo-858 (built from the GeoText-1652 test split with zero overlap with MoP-UAV; 858 scenes, 1,716 target episodes), ActiveMoPT outperforms passive CVOGL baselines across spatial and multimodal prompt protocols:

| Prompt | Method | MoP-UAV mIoU | MoP-UAV Acc@.50 | MoP-UAV Avg. Views | ActiveGeo-858 mIoU | ActiveGeo-858 Acc@.50 | ActiveGeo-858 Avg. Views |
|--------|--------|--------------|-----------------|--------------------|--------------------|-----------------------|--------------------------|
| Point (P) | DetGeo | 0.327 | 0.321 | 1.000 | 0.287 | 0.270 | 1.000 |
| Point (P) | OCGNet | 0.335 | 0.337 | 1.000 | 0.255 | 0.210 | 1.000 |
| Point (P) | ReCOT | 0.318 | 0.280 | 1.000 | 0.367 | 0.346 | 1.000 |
| Point (P) | TROGeo | 0.314 | 0.265 | 1.000 | 0.293 | 0.213 | 1.000 |
| Point (P) | MoPT | 0.368 | 0.405 | 1.000 | 0.381 | 0.379 | 1.000 |
| Point (P) | **ActiveMoPT (Ours)** | **0.384** | **0.420** | 1.291 | **0.391** | **0.409** | 1.195 |
| Box (B) | MoPT | 0.373 | 0.407 | 1.000 | 0.386 | 0.405 | 1.000 |
| Box (B) | **ActiveMoPT (Ours)** | **0.389** | **0.432** | 1.384 | **0.414** | **0.451** | 1.429 |
| P+B | MoPT | 0.375 | 0.405 | 1.000 | 0.394 | 0.421 | 1.000 |
| P+B | **ActiveMoPT (Ours)** | **0.395** | **0.434** | 1.403 | **0.422** | **0.476** | 1.371 |
| P+B+L | MoPT | 0.390 | 0.436 | 1.000 | - | - | - |
| P+B+L | **ActiveMoPT (Ours)** | **0.414** | **0.478** | 1.450 | - | - | - |

### Ablation Study
Ablations on MoP-UAV under the P+B+L prompt protocol covering multi-view adaptation components, policy training stages, acquisition cost $\lambda$, and policy inputs/reward shaping:

| Config | View Schedule | mIoU | Acc@.25 | Acc@.50 | Avg. Views | Note |
|--------|---------------|------|---------|---------|------------|------|
| Reusing `Attn_init` + $\mathcal{L}_{\mathrm{PI}}$ | Fixed 2 views | 0.155 | 0.255 | 0.051 | 2.000 | Severe collapse without dedicated `Attn_mv` (1-view: 0.392) |
| `Attn_init` + `Attn_mv` (w/o $\mathcal{L}_{\mathrm{PI}}$) | Random 1–4 views | 0.393 | 0.637 | 0.446 | 2.500 | Prevents collapse, modest gain under random views |
| Full localizer (+ $\mathcal{L}_{\mathrm{PI}}, \tau=0.5$) | Random 1–4 views | 0.396 | 0.636 | 0.454 | 2.500 | $\mathcal{L}_{\mathrm{PI}}$ stabilizes multi-view fusion; 4 views reaches 0.400 |
| Passive baseline (MoPT) | Fixed 1 view | 0.390 | 0.639 | 0.436 | 1.000 | Single-view passive reference |
| ActiveMoPT (SFT only) | Adaptive | 0.411 | 0.657 | 0.474 | 1.886 | Active selection beats random 4 views, but uses more views |
| ActiveMoPT (SFT+GRPO, $\lambda=0$) | Adaptive | 0.417 | - | 0.479 | 1.933 | Highest mIoU at zero cost, most aggressive acquisition |
| **ActiveMoPT (SFT+GRPO, $\lambda=0.01$)** | **Adaptive** | **0.414** | **0.659** | **0.478** | **1.450** | Default: 23% fewer views than SFT with higher accuracy |
| ActiveMoPT (SFT+GRPO, $\lambda=0.1$) | Adaptive | 0.405 | - | 0.463 | 1.000 | Excessive penalty collapses policy back to passive 1-view |
| w/o observation-history embedding | Adaptive | 0.411 | 0.657 | 0.470 | 1.304 | Stops prematurely without explicit view-coverage tracking |
| w/o $\Delta \rho_t$ in step reward | Adaptive | 0.411 | 0.654 | 0.473 | 1.235 | Quits early on zero-IoU hard samples due to sparse signal |

### Key Findings
- **Both dedicated multi-view adaptation and active viewpoint selection are essential**: Reusing `Attn_init` on unprompted views collapses 2-view mIoU to 0.155. Even with `Attn_mv` and $\mathcal{L}_{\mathrm{PI}}$, randomly sampling up to 4 views saturates at 0.400 mIoU after 2–3 views, whereas the learned active policy reaches 0.414 mIoU with only 1.450 views—proving that selecting the right view matters far more than simply adding views.
- **Cost-aware GRPO cuts redundant observations while improving accuracy**: Compared with SFT alone (1.886 views, 0.411 mIoU), GRPO with $\lambda=0.01$ trims average views by 23% to 1.450 while nudging mIoU to 0.414 and Acc@.50 to 0.478. Setting $\lambda=0.1$ over-penalizes exploration and collapses the agent to a passive 1.000-view policy.
- **Spatial prompts benefit far more than language-only prompts**: On MoP-UAV, language-only prompting (L) stays flat at 0.365 mIoU despite acquiring 1.478 views (with Acc@.25 dipping slightly from 0.611 to 0.600), indicating residual ambiguity when tracking an object across views from text alone. Combining spatial cues (P+B, B+L, P+B+L) yields +0.020 to +0.024 mIoU gains on MoP-UAV and lifts zero-shot ActiveGeo-858 Acc@.50 on P+B from 0.421 to 0.476 (+5.5%).
- **The learned policy implicitly favors satellite-aligned viewpoints without mode collapse**: At step 2, View 54 is selected 30.44% of the time because its orientation and layout closely resemble the satellite reference, yet selections remain spread across diverse IDs and shift at step 3 toward complementary viewpoints (Views 45, 37, and 53).

## Highlights & Insights
- **Clean formulation of active embodied geo-localization**: Beyond defining ActiveGeo and releasing the zero-shot ActiveGeo-858 test set, the paper distills the problem into three realistic operational constraints—prompt reuse without re-annotation, decision-making over unobserved viewpoints, and accuracy-cost trade-offs.
- **Pragmatic center-distance fallback ($\Delta \rho_t$) for zero-IoU RL episodes**: In localization tasks, completely off-target initial predictions yield zero IoU and would otherwise incur only a negative view-cost penalty under RL. Switching to normalized center-distance reduction solely when $u_t^{\max}=u_{t+1}=0$ preserves dense exploration gradients for hard cases without distorting optimization once boxes overlap.
- **Transferable frozen-backbone + lightweight-policy decoupling**: Freezing the heavy multimodal localizer and optimizing only a 770K-parameter policy through SFT and GRPO keeps closed-loop RL fast and stable. This blueprint ("freeze initial grounding + shared incremental adapter + cost-aware GRPO stopping") transfers naturally to active visual QA, multi-view 3D detection, and adaptive medical imaging acquisition.

## Limitations & Future Work
- **Discrete viewpoint classification ignores continuous UAV kinematics**: As noted in Appendix C.5, the policy selects from 54 predefined discrete University-1652 viewpoint IDs via classification rather than planning continuous 3D trajectories, and charges a uniform scalar cost $\lambda$ regardless of the physical flight distance between viewpoints.
- **Cross-view target drift under language-only prompts (L)**: Table 1(c) shows that extra views do not improve mIoU under text-only prompts (0.365 vs. 0.365), suggesting that without a spatial anchor in the initial view, `Attn_mv` struggles to preserve fine-grained target identity across viewpoints.
- **Concrete next steps**: Extending the action space to continuous relative-pose control with distance-dependent flight costs, and encoding explicit camera geometry (e.g., relative yaw/pitch embeddings) so the policy generalizes to UAV platforms whose viewpoint layouts differ from University-1652.

## Related Work & Insights
- **vs MoPT (AAAI 2026)**: MoPT introduced multimodal prompting (point, box, language) and the MoP-UAV benchmark for passive single-view CVOGL. ActiveMoPT uses MoPT as its first-step localizer and adds `Attn_mv`, $\mathcal{L}_{\mathrm{PI}}$, and an SFT+GRPO action policy to turn it into an active multi-view agent that matches MoPT at step 1 and surpasses it across multi-view protocols.
- **vs ReCOT (ECCV 2026)**: ReCOT improves satellite localization via multi-step recurrent inference on a fixed single UAV image (6 recurrent steps), refining predictions along the compute axis. ActiveMoPT instead acquires new physical observations along the information axis; the two approaches are orthogonal and potentially complementary.
- **vs DetGeo / OCGNet / TROGeo**: These earlier passive CVOGL models focus on point-prompted single-view cross-view feature matching or segmentation decoding and lack both multimodal prompting and active view selection. ActiveMoPT substantially outperforms all of them on both MoP-UAV and zero-shot ActiveGeo-858.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ First systematic formulation of active, cost-aware viewpoint acquisition for cross-view object geo-localization, backed by a clean three-stage framework and a zero-shot benchmark.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Thorough evaluation on MoP-UAV and zero-shot ActiveGeo-858 with rich component and hyperparameter ablations, though limited to discrete predefined viewpoint IDs with uniform step cost.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp motivation, well-structured methodology, and unusually informative appendix discussions covering loss weights, supervision endpoints, and viewpoint distributions.
- Value: ⭐⭐⭐⭐☆ Establishes a strong baseline, benchmark, and lightweight frozen-localizer RL recipe for embodied aerial localization and active perception research.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[CVPR 2026\] MOGeo: Beyond One-to-One Cross-View Object Geo-localization](../../CVPR2026/remote_sensing/mogeo_beyond_one-to-one_cross-view_object_geo-localization.md)
- [\[ICCV 2025\] GeoExplorer: Active Geo-Localization with Curiosity-Driven Exploration](../../ICCV2025/remote_sensing/geoexplorer_active_geo-localization_with_curiosity-driven_exploration.md)
- [\[ICLR 2027\] UHR-Micro: Diagnosing and Mitigating the Resolution Illusion in Earth Observation VLMs](uhr-micro_diagnosing_and_mitigating_the_resolution_illusion_in_earth_observation.md)
- [\[ECCV 2024\] ConGeo: Robust Cross-View Geo-Localization Across Ground View Variations](../../ECCV2024/remote_sensing/congeo_robust_cross-view_geo-localization_across_ground_view_variations.md)
- [\[CVPR 2026\] RHO: Robust Holistic OSM-Based Metric Cross-View Geo-Localization](../../CVPR2026/remote_sensing/rho_robust_holistic_osm-based_metric_cross-view_geo-localization.md)

</div>

<!-- RELATED:END -->
