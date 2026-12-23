---
title: >-
  [Paper Note] VoLN: Vision-Only Long-Horizon Navigation---Paradigm, Benchmark, and Method
description: >-
  [ICLR 2027][Robotics & Embodied AI][Visual Navigation] Proposes the vision-only long-horizon navigation paradigm VoLN, the 7,210-episode VoLN-UAV benchmark with active/passive semantic beacons, and the two-stage VoLN-MLLM baseline achieving 7.4%/4.5%/1.8% SR on Test-Unseen.
tags:
  - ICLR 2027
  - Robotics & Embodied AI
  - Visual Navigation
  - Aerial Navigation
  - Multimodal LLM
date: 2026-12-19
content_hash: 54cd0282b4437ece
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/robotics/voln_vision-only_long-horizon_navigation---paradigm_benchmark_and_method/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/robotics/voln_vision-only_long-horizon_navigation---paradigm_benchmark_and_method/) for clean math rendering, diagrams, and cross-venue search.

# VoLN: Vision-Only Long-Horizon Navigation---Paradigm, Benchmark, and Method

**Conference**: ICLR 2027  
**arXiv**: [2607.21400](https://arxiv.org/abs/2607.21400)  
**OpenReview**: [https://openreview.net/forum?id=zExAi2JK6f](https://openreview.net/forum?id=zExAi2JK6f)  
**Paper**: [Project Page](https://admire-ljb.github.io/VoLN-UAV/)  
**Area**: Robotics & Embodied AI  
**Keywords**: vision-only navigation, long-horizon UAV navigation, semantic beacons, multimodal LLM, closed-loop trajectory planning  
**Web**: [https://en.papernotes.org/ICLR2027/robotics/voln_vision-only_long-horizon_navigation---paradigm_benchmark_and_method/](https://en.papernotes.org/ICLR2027/robotics/voln_vision-only_long-horizon_navigation---paradigm_benchmark_and_method/)  

## TL;DR
This paper introduces VoLN, a vision-only long-horizon navigation paradigm that strips away external route instructions and global localization signals, instantiates it in the 7,210-episode VoLN-UAV benchmark with active and passive semantic beacons, and provides the two-stage VoLN-MLLM baseline, which achieves 7.4%, 4.5%, and 1.8% success rates on Test-Unseen Easy, Normal, and Hard episodes.

## Background & Motivation
Vision-and-Language Navigation (VLN) has expanded from bounded indoor environments to open 3D aerial domains such as AerialVLN, OpenUAV, and OpenFly. While language instructions and topological maps naturally describe indoor routes, aerial navigation operates over long ranges with destinations frequently out of sight and large shifts in position, altitude, and viewpoint. In existing aerial VLN benchmarks, route instructions are authored from trajectories planned with global scene knowledge and encode absolute bearings, metric distances, and route structure—spatial priors that onboard sensors cannot directly observe at deployment in open, GPS-denied environments.

This creates a fundamental evaluation tension: benchmark scores conflate visual perception, language grounding, and exploitation of route structure explicitly handed to the agent through the instruction, making it hard to isolate genuine onboard visual navigation capability. Meanwhile, existing image-goal navigation approaches (such as GaussNav and IGL-Nav) focus primarily on terminal visual-goal grounding rather than detecting, interpreting, and selecting en-route cues over long horizons.

To separate visual navigation from external route priors, the authors redesign the task interface so that route-relevant information resides exclusively in locally observable in-scene cues while the destination is specified solely by goal views. **Core idea: formulate Vision-Only Long-Horizon Navigation (VoLN) without external route instructions or global guidance, instantiate it in the continuous 3D VoLN-UAV benchmark with active and passive semantic beacons, and establish VoLN-MLLM—combining DINO-to-CLIP visual–semantic alignment with a LoRA-adapted multimodal LLM planner—as an initial closed-loop waypoint baseline.**

## Method

### Overall Architecture
VoLN models each navigation episode as a partially observable sequential decision process in which externally supplied route instructions, GPS, global maps, and world-frame poses are hidden from the policy at execution time. At each step $t$, the agent observes only an egocentric RGB image $o_t$, onboard proprioception $p_t$ (IMU, altitude, velocity, orientation), and a destination visual goal set $\mathcal{V}$, outputting actions and a stop decision from its interaction history. Alongside the VoLN-UAV benchmark that embeds active and passive beacons directly into 3D scenes, the paper introduces VoLN-MLLM, a two-stage visual–semantic planning framework: Phase I aligns frozen DINO visual features with CLIP's joint image–text space so observations can retrieve confidence-weighted visual–semantic tokens from an offline semantic bank; Phase II feeds aligned history and goal features, retrieved semantic tokens, and proprioception into a LoRA-adapted LLM planner that decodes short-horizon relative 3D waypoints and a stopping probability in closed loop.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["VoLN Task Interface & Active/Passive Beacon Benchmark<br/>Goal Views + Egocentric RGB + Proprioception"] --> B["DINO-to-CLIP Visual-Semantic Alignment<br/>Frozen DINOv3 + Lightweight Adapter Distilled to CLIP"]
    B --> C["Semantic Bank Retrieval & Confidence Tokenization<br/>Offline CLIP Text Bank top-k Retrieval + Confidence Embeddings"]
    B --> D["Cue-Conditioned Closed-Loop Waypoint Decoding<br/>Vicuna-7B + LoRA Fusing Multimodal Tokens"]
    C --> D
    D -->|Stop Prob Exceeds Threshold| E["Issue Stop Action<br/>Evaluate Inside 4m Goal Region"]
    D -->|Continue Flight| F["Low-Level Controller Tracks 8 Relative Waypoints<br/>Capture Next Observation & Replan"]
    F --> A
```

### Key Designs

**1. VoLN Task Interface & Active/Passive Beacon Benchmark: Moving route guidance from external instructions into local scene cues**

To eliminate global spatial priors leaked through route descriptions, VoLN restricts the execution policy to $a_t \sim \pi(\cdot \mid h_t, \mathcal{V})$, where $h_t=(x_0, a_0, \dots, x_t)$ with $x_t=(o_t, p_t)$ and $\mathcal{V}$ is the visual goal set, reserving world-frame poses and the goal region $G(\mathcal{V})$ strictly for supervision and evaluation. Built on Unreal Engine and Microsoft AirSim, VoLN-UAV defines each episode's visual goal set as the final three egocentric RGB frames along the reference trajectory, $\mathcal{V}(\xi)=\{o_{T-2}, o_{T-1}, o_T\}$, recorded synchronously at $\Delta t = 2\,\mathrm{s}$.

To embed online cue discrimination into the environment itself, each reference route is augmented with 3–5 sparsely placed active beacons at decision points, while each scene is populated with roughly 150 fixed passive beacons that act as visually similar semantic clutter across four categories: directional guidance, feasible-flight warnings, environmental distractors, and context-dependent cues. The benchmark spans 17 diverse environments (adapted from AerialVLN and OpenUAV plus custom deserts, forests, mountains, urban canyons, tunnels, and industrial corridors) totaling 7,210 episodes, stratified by reference path length $L_{\mathrm{ref}}$ into Easy ($<300\,\mathrm{m}$, 52%), Normal ($300\text{--}450\,\mathrm{m}$, 36%), and Hard ($\ge 450\,\mathrm{m}$, 12%), and split into 5,047 Train (12 environments), 1,082 Validation-Seen (disjoint routes in 5 training environments), and 1,081 Test-Unseen (5 held-out scene-source environments) episodes.

**2. DINO-to-CLIP Visual–Semantic Alignment: Combining viewpoint-robust geometry with a shared semantic space**

Aerial navigation involves drastic viewpoint and scale shifts where a standalone CLIP image encoder is weaker in geometric correspondence and slower at inference, whereas self-supervised DINO features lack a structured language-aligned semantic space needed to interpret beacons and landmarks.

Following the cross-space alignment idea of Talking to DINO, Phase I extracts visual features from a frozen DINOv3 ViT-B16 backbone and maps them through a lightweight trainable adapter into the frozen CLIP ViT-B/16 image-embedding space to obtain a normalized student embedding $E_{\text{stu}}$. The adapter is trained via cosine-distance distillation against the frozen CLIP teacher embedding $E_{\text{clip}}$ of the same image:

$$\mathcal{L}_{\text{distill}} = \ell\!\left(E_{\text{stu}}, E_{\text{clip}}\right)$$

Only the adapter parameters are updated in this stage, preserving DINO's fine-grained visual robustness and low latency while placing observations, goal views, and visible scene cues in one comparable semantic space.

**3. Semantic Bank Retrieval & Confidence Tokenization: Turning local scene cues into explicit semantic anchors**

Over long trajectories filled with passive distractors, relying solely on implicit visual embeddings makes it difficult for the planner to isolate task-relevant cues consistently. VoLN-MLLM therefore constructs an offline, episode-shared fixed semantic bank $\mathcal{C}$ containing textual category descriptors encoded by the frozen CLIP text encoder.

At each decision step, the aligned visual embedding is matched against bank entries via cosine similarity to retain the top-$k$ concepts. Their category identifiers are encoded using the planner's tokenizer, while their similarity scores are mapped to learned confidence embeddings and combined to form visual–semantic tokens. This injects explicit information about what cues are visible and how confident the match is, without violating the VoLN constraint against external route instructions.

**4. Cue-Conditioned Closed-Loop Waypoint Decoding: Integrating multi-source evidence for continuous 3D control**

At every step, a shared visual projector maps aligned features from a fixed window of recent observations and the goal views into the planner's embedding dimension, while a state projector encodes proprioception $p_t$ into a state token. These embeddings are concatenated with the retrieved visual–semantic tokens and learned structural tokens demarcating the goal, history, semantics, state, and planning fields.

A frozen Vicuna-7B-v1.5 backbone adapted with rank-16 LoRA modules on its attention and feed-forward projections jointly encodes this sequence. The hidden state of the planning token feeds a trajectory head predicting $H=8$ relative 3D waypoints $\hat{W}_{t:t+H}$ in the current UAV body frame and a binary stopping head outputting stopping probability $\hat{z}_t$. At inference time, the UAV stops when $\hat{z}_t$ exceeds a Validation-Seen-tuned threshold $\tau$ (or when the $T=128$ step budget expires); otherwise, a shared low-level flight controller tracks the predicted segment and triggers replanning on the next observation.

### Loss & Training
Training proceeds in two stages. Phase I freezes both DINOv3 ViT-B16 and CLIP ViT-B/16 and optimizes only the alignment adapter with $\mathcal{L}_{\text{distill}}$. Phase II freezes Vicuna-7B-v1.5 and jointly trains the rank-16 LoRA parameters, visual and state projectors, trajectory head, and stopping head. The trajectory head is supervised with an $\ell_1$ loss against demonstrated waypoint segments, $\mathcal{L}_{\text{traj}} = \|\hat{W}_{t:t+H} - W_{t:t+H}\|_1$, while the stopping head uses binary cross-entropy against $z_t \in \{0,1\}$ (indicating whether the reference state lies inside the success region):

$$\mathcal{L} = \mathcal{L}_{\text{traj}} + \lambda_{\text{stop}}\operatorname{BCE}(\hat{z}_{t}, z_{t})$$

Evaluation follows continuous navigation standards: Navigation Error (NE, final Euclidean distance to the goal in meters), Success Rate (SR, stopping inside the $\epsilon=4\,\mathrm{m}$ goal region), Oracle Success Rate (OSR, entering the goal region at any point), normalized Dynamic Time Warping (nDTW), and Success weighted by Path Length (SPL).

## Key Experimental Results

### Main Results
All learned baselines (Seq2Seq-VG, CMA-VG, LAG-VG) adapt representative VLN architectures to the VoLN interface and share the exact same visual encoder, offline semantic tokens, waypoint action space, and training targets as VoLN-MLLM. Results on Validation-Seen (VS) and Test-Unseen (TU) across Easy / Normal / Hard strata (NE in meters, others in %):

| Method | Split | NE↓ (E/N/H) | SR↑ (E/N/H) | OSR↑ (E/N/H) | nDTW↑ (E/N/H) | SPL↑ (E/N/H) |
|--------|-------|-------------|-------------|--------------|---------------|--------------|
| Random | VS | 268.5 / 308.7 / 398.9 | 0.6 / 0.0 / 0.0 | 1.8 / 0.8 / 0.2 | 28.3 / 20.0 / 12.1 | 0.4 / 0.0 / 0.0 |
| Seq2Seq-VG | VS | 205.8 / 251.6 / 307.4 | 1.2 / 0.5 / 0.1 | 5.4 / 2.9 / 1.0 | 30.1 / 21.0 / 11.8 | 0.9 / 0.3 / 0.1 |
| CMA-VG | VS | 170.2 / 211.9 / 261.3 | 1.9 / 0.9 / 0.2 | 7.6 / 4.3 / 1.9 | 34.5 / 25.2 / 16.1 | 1.3 / 0.6 / 0.1 |
| LAG-VG | VS | 118.7 / 154.9 / 203.6 | 2.8 / 1.5 / 0.5 | 7.8 / 4.6 / 1.9 | 29.7 / 20.4 / 12.7 | 1.9 / 1.0 / 0.3 |
| **VoLN-MLLM** | **VS** | **92.4 / 126.8 / 171.5** | **8.7 / 5.4 / 2.1** | **13.4 / 10.6 / 4.1** | **54.8 / 40.9 / 25.7** | **6.5 / 3.8 / 1.4** |
| Random | TU | 270.1 / 310.4 / 395.2 | 0.4 / 0.0 / 0.0 | 1.4 / 0.6 / 0.2 | 30.1 / 22.7 / 15.1 | 0.3 / 0.0 / 0.0 |
| Seq2Seq-VG | TU | 208.6 / 254.8 / 309.9 | 1.0 / 0.4 / 0.1 | 4.8 / 2.5 / 0.9 | 28.9 / 21.4 / 13.0 | 0.7 / 0.3 / 0.0 |
| CMA-VG | TU | 174.5 / 216.8 / 266.1 | 1.6 / 0.8 / 0.2 | 6.5 / 3.9 / 1.7 | 33.2 / 26.4 / 18.5 | 1.1 / 0.6 / 0.1 |
| LAG-VG | TU | 122.4 / 158.3 / 206.7 | 2.3 / 1.2 / 0.4 | 6.4 / 3.8 / 1.7 | 28.1 / 20.5 / 14.0 | 1.5 / 0.7 / 0.2 |
| **VoLN-MLLM** | **TU** | **97.1 / 131.4 / 176.8** | **7.4 / 4.5 / 1.8** | **14.6 / 10.1 / 4.5** | **53.1 / 41.2 / 28.0** | **5.7 / 3.2 / 1.3** |

### Ablation Study
On the aggregate Test-Unseen split, the authors additionally track cycle time (CT, observation-to-action latency in seconds) and execution error rate (EER, percentage of planning cycles exceeding the time budget or producing invalid outputs):

| Config | CT (s)↓ | EER (%)↓ | NE (m)↓ | SR (%)↑ | OSR (%)↑ | nDTW (%)↑ | SPL (%)↑ | Note |
|--------|---------|----------|---------|---------|----------|-----------|----------|------|
| VoLN-MLLM | 1.42 | 0.5 | 119.0 | 5.7 | 11.8 | 45.8 | 4.3 | full model |
| – No-Align | 1.36 | 0.9 | 162.8 | 2.3 | 7.1 | 29.6 | 1.2 | removes CLIP-teacher distillation; largest SR drop (-3.4 pts) |
| – No-LoRA | 1.45 | 5.8 | 176.9 | 2.8 | 7.8 | 27.2 | 1.4 | frozen planner without LoRA; highest EER (5.8%) and lowest nDTW |
| – CLIP-Input | 1.98 | 1.5 | 158.6 | 2.9 | 8.2 | 30.9 | 1.6 | replaces DINO with CLIP encoder; slower CT (1.98 s) and halved SR |

### Key Findings
- **Visual–semantic alignment drives the largest grounding gain**: Removing CLIP distillation (No-Align) causes Test-Unseen SR to drop from 5.7% to 2.3% and nDTW from 45.8% to 29.6%, confirming that unaligned DINO features fail to ground semantic bank cues and goal views effectively.
- **LoRA adaptation is critical for closed-loop reliability and trajectory fidelity**: Dropping LoRA spikes EER from 0.5% to 5.8%, degrades NE to 176.9 m, and yields the lowest nDTW (27.2%), showing that lightweight input/output heads alone cannot reliably adapt a frozen LLM to continuous waypoint decoding.
- **DINO plus a lightweight adapter outperforms direct CLIP encoding**: Swapping DINO for CLIP (CLIP-Input) increases per-step latency from 1.42 s to 1.98 s while cutting SR nearly in half (2.9%), validating the viewpoint robustness and efficiency of self-supervised features for aerial perception.
- **Low absolute SR and a wide OSR–SR gap highlight unresolved bottlenecks**: Even the strongest baseline reaches only 7.4%/4.5%/1.8% SR on Test-Unseen, while OSR (14.6%/10.1%/4.5%) is roughly double SR—indicating frequent failure to trigger stopping accurately under cross-view appearance shifts, alongside mid-route divergence near passive billboard distractors.
- **Proof-of-concept physical testbed**: A controlled indoor scaled urban testbed with roads, a roundabout, building clusters, and miniature directional beacons qualitatively demonstrates that the VoLN closed-loop interface transfers beyond simulation.

## Highlights & Insights
- **Cleanly isolates onboard visual navigation from instruction-leaked priors**: By removing external language routes and GPS while embedding active and passive beacons directly into 3D scenes, VoLN forces agents to perform genuine online cue discovery and distractor rejection.
- **Balances geometric robustness, semantic grounding, and latency**: Distilling frozen DINOv3 features into CLIP space and retrieving top-$k$ offline semantic tokens with confidence embeddings gives the LLM planner explicit semantic anchors without incurring CLIP's visual fragility or runtime overhead.
- **Honest, high-headroom benchmark**: Rather than relaxing stopping thresholds or leaking global cues to inflate headline accuracy, the 7.4% / 4.5% / 1.8% Test-Unseen baseline numbers establish a challenging and diagnostic benchmark for future long-horizon embodied methods.
- **Transferable pattern**: The offline CLIP text bank paired with confidence-embedded visual–semantic tokenization can be transferred directly to mapless ground-robot navigation or open-world exploration to feed local landmark priors into MLLM planners.

## Limitations & Future Work
- **Severe long-horizon memory and stopping bottlenecks**: With Hard-split SR at 1.8% and OSR nearly double SR, conditioning only on a fixed window of recent observations cannot prevent compounding errors or reliably verify goal arrival; explicit spatio-temporal memory, topological maps, or cross-view geometric verification are needed.
- **Structured beacon design and missing hyperparameter ablations**: While passive beacons test cue discrimination, real urban landmarks are far less standardized; the paper also omits sensitivity studies on semantic bank size, top-$k$, $\lambda_{\text{stop}}$, and history window length.
- **1.42 s planning latency and single-rollout physical demo**: A 1.42 s cycle time limits agile real-world flight, and physical validation remains a qualitative single-rollout demonstration; future work should explore asynchronous hierarchical planning (slow VLM reasoning + fast reactive control) and reinforcement or world-model post-training.

## Related Work & Insights
- **vs AerialVLN / OpenUAV / OpenFly**: These aerial VLN benchmarks supply route structure explicitly via natural-language instructions or assistant guidance, whereas VoLN-UAV removes all external route instructions and global localization at execution time; this better reflects GPS-denied deployment at the cost of dramatically harder long-horizon planning.
- **vs GaussNav / IGL-Nav (Image-Goal Navigation)**: Prior visual-goal methods concentrate on terminal goal localization in indoor scenes using 3D Gaussian representations, whereas VoLN targets open 3D long-horizon flight where the destination stays out of view and en-route semantic beacons must be selected online.
- **vs Talking to DINO**: Phase I directly adopts its DINO-to-CLIP feature alignment principle, but extends it into an end-to-end robotics pipeline by coupling aligned embeddings with offline semantic bank tokenization and LoRA-adapted LLM waypoint decoding.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Sharp diagnosis of route-prior leakage in aerial VLN, paired with a clean vision-only paradigm and active/passive beacon formulation.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Strong 17-environment, 7,210-episode benchmark with seen/unseen splits, component ablations, and a physical testbed demo, though lacking hyperparameter sensitivity and deeper failure breakdowns.
- Writing Quality: ⭐⭐⭐⭐☆ Clear problem formulation, well-structured methodology, and candid reporting of low baseline success rates and remaining challenges.
- Value: ⭐⭐⭐⭐☆ Establishes a demanding, well-motivated benchmark and reproducible reference baseline for GPS-denied, vision-only long-horizon aerial navigation.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Mem4Act: Learning Effective Latent Memory for Long-Horizon Robotic Manipulation](mem4act_learning_effective_latent_memory_for_long-horizon_robotic_manipulation.md)
- [\[CVPR 2025\] Towards Long-Horizon Vision-Language Navigation: Platform, Benchmark and Method](../../CVPR2025/robotics/towards_long-horizon_vision-language_navigation_platform_benchmark_and_method.md)
- [\[ICLR 2027\] Long-WAM: Scaling the Context of World-Action Models](long-wam_scaling_the_context_of_world-action_models.md)
- [\[ICLR 2027\] MOON: Learning When to Forget and How to Move On in Vision-and-Language Navigation](moon_learning_when_to_forget_and_how_to_move_on_in_vision-and-language_navigatio.md)
- [\[ICLR 2027\] SimpleVLN: Towards Simple and Frontier Vision-Language Navigation](simplevln_towards_simple_and_frontier_vision-language_navigation.md)

</div>

<!-- RELATED:END -->
