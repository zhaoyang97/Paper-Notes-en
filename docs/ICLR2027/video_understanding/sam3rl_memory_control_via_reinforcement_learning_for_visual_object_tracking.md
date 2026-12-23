---
title: >-
  [Paper Note] SAM3RL: Memory Control via Reinforcement Learning for Visual Object Tracking
description: >-
  [ICLR 2027][Video Understanding][Visual Object Tracking] SAM3RL formulates SAM 3 memory bank eviction as an MDP and trains a lightweight 3.2M-parameter PPO controller that sets a new SOTA on 10 of 12 tracking and VOS benchmarks with zero runtime overhead.
tags:
  - ICLR 2027
  - Video Understanding
  - Visual Object Tracking
  - Reinforcement Learning
  - Memory Control
  - SAM 3
date: 2026-12-19
content_hash: d560b16aa871cb0c
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/video_understanding/sam3rl_memory_control_via_reinforcement_learning_for_visual_object_tracking/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/video_understanding/sam3rl_memory_control_via_reinforcement_learning_for_visual_object_tracking/) for clean math rendering, diagrams, and cross-venue search.

# SAM3RL: Memory Control via Reinforcement Learning for Visual Object Tracking

**Conference**: ICLR 2027  
**arXiv**: [2610.19931](https://arxiv.org/abs/2610.19931)  
**OpenReview**: [https://openreview.net/forum?id=cImYuw3mTU](https://openreview.net/forum?id=cImYuw3mTU)  
**Area**: Video Understanding  
**Keywords**: Visual Object Tracking, Reinforcement Learning, Memory Bank Control, SAM 3, Video Object Segmentation  
**Web**: [https://en.papernotes.org/ICLR2027/video_understanding/sam3rl_memory_control_via_reinforcement_learning_for_visual_object_tracking/](https://en.papernotes.org/ICLR2027/video_understanding/sam3rl_memory_control_via_reinforcement_learning_for_visual_object_tracking/)  

## TL;DR
SAM3RL formulates fixed-capacity memory bank updates in SAM 3 as a Markov Decision Process and trains a lightweight 3.2M-parameter MLP controller via PPO to choose which frame to evict, setting a new SOTA on 10 of 12 tracking and VOS benchmarks (including +3.6 on VOTS2026, +5.5 on VOT-LT2022, and +1.1 on MOSEv2) while running faster than vanilla SAM 3.

## Background & Motivation
Visual object tracking (VOT) and semi-supervised video object segmentation (VOS) require localizing a target initialized in the first frame across all subsequent frames of a video. Over long horizons, targets undergo appearance changes, prolonged occlusions, fast motion, and confusion from visually similar distractors, making recovery heavily dependent on historical context. The SAM 2 foundation model and its successor SAM 3 dominate modern tracking through a fixed 7-slot memory bank: slot 0 permanently stores the prompted first frame, while slots 1 to 6 hold past predictions. Under SAM 2's default First-In-First-Out (FIFO) rule, adjacent frames quickly saturate the bank with redundant observations, leaving little diverse history to recover from occlusions or distractors.

To fix FIFO, follow-up work introduced hand-crafted memory update heuristics for SAM 2—such as Kalman-filter motion gating (SAMURAI), distractor-aware bank partitioning (DAM4SAM), calibrated prototype banks with positional priors (SAMITE), hierarchical motion splits (HiM2SAM), and multi-bank tree search (SAM2Long)—while SAM 3 itself filters out occluded frames with a confidence threshold. Yet hand-crafted rules suffer from two structural flaws: each heuristic targets a single failure mode rather than handling all of them simultaneously, and rules tuned for SAM 2 transfer poorly to the stronger SAM 3 backbone, yielding modest tracking gains while degrading VOS accuracy (every hand-crafted rule falls below vanilla SAM 3 on MOSEv2).

Rather than hand-engineering brittle heuristics for each model generation, this paper delegates memory management entirely to data-driven sequential decision making. **Core idea: keep the SAM backbone completely frozen, formulate memory bank eviction as a Markov Decision Process (MDP) over internal tracker signals, and train a lightweight 3.2M-parameter online MLP controller with PPO to directly maximize long-term tracking quality.**

## Method

### Overall Architecture
SAM3RL attaches a lightweight MLP memory controller $\pi_\theta$ to a frozen SAM 3 (or SAM 2) tracker without altering backbone weights, mask-candidate selection, or bank capacity. At step $t$, the image encoder embeds frame $x_t$, memory attention conditions it on the current 7-slot bank $B_t$, the mask decoder produces the predicted mask $\hat{y}_t$, three candidate IoU estimates, the visibility logit, and object pointer $p_t$, and the memory encoder fuses $\hat{y}_t$ with frame features into a new memory $m_t=(p_t, f_t)$. Whenever a memory update is triggered, $m_t$ is appended to slot 7 to form an 8-slot temporary bank $B_t'$. The controller reads four groups of state features from all 8 slots and selects an eviction action $a_t \in \{1,\dots,7\}$ to remove one entry, forming the updated 7-slot bank $B_{t+1}$ (while the 9 extra object-pointer slots required by memory attention are populated from the most recently evicted frames).

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Frame x_t + Memory Bank B_t"] --> B["Frozen SAM Tracker<br/>Encode -> Memory Attn -> Decode Mask y_t"]
    B -->|Non-update step: skip memory encoder| G["Output Frame Mask y_t"]
    B -->|Every s frames: trigger update| C["Fuse New Memory m_t<br/>Form 8-Slot Temp Bank B_t'"]
    C --> D["Four-Group State Representation<br/>Temporal / Confidence / Semantic / Geometry"]
    D --> E["Eviction MDP & Lightweight Controller<br/>MLP Outputs Eviction Action a_t in {1..7}"]
    E --> F["Updated Bank B_{t+1}<br/>+ Recently-Evicted Pointer Filling"]
    F -->|Training: Baseline-Normalized Reward + PPO| E
    F -->|Inference: Stride-Matched Online Control| A
```

### Key Designs

**1. Eviction MDP & Lightweight Controller: Unifying frame selection as a 7-way eviction choice**

Prior extensions rely on specialized bank splits, motion filters, or multi-trajectory search trees that couple tightly to specific failure modes. SAM3RL compresses memory control into a clean discrete action space: slot 0 permanently retains the conditioning frame $m_0$, and once the incoming memory $m_t$ is appended to slot 7 to form $B_t'$, the controller picks $a_t \in \{1,\dots,7\}$ to produce $B_{t+1} = B_t' \setminus \{m_{\tau_{a_t}}\}$. Selecting $a_t=7$ rejects the current frame and leaves the bank untouched, whereas $a_t \in \{1,\dots,6\}$ replaces a stored slot. Both SAM 2's FIFO rule (always $a_t=1$) and SAM 3's gated rule (switching only between $a_t=1$ and $a_t=6$) are strict special cases of this action space.

The actor $\pi_\theta$ is a single-hidden-layer MLP (2,048 hidden units, with a shared linear layer projecting 256-D object pointers down to 64-D, totaling 3.23M parameters). During training, a separate critic of identical architecture (plus the normalized number of remaining decision steps for finite-horizon return estimation) serves as a value baseline; the critic is discarded at inference, keeping deployment strictly online with greedy action selection.

**2. Four-Group State Representation: Reusing internal tracker outputs with zero extra feature extraction**

To handle redundancy, occlusion, appearance drift, and distractors without adding external backbones, the state $s_t$ aggregates four disjoint feature groups across all 8 slots of $B_t'$, drawn exclusively from tensors already computed by SAM:

- **Temporal features (256-D)**: 32-D sinusoidal positional encodings of frame age $t - \tau_i$ for each slot, enabling control over memory time span.
- **Confidence features (32-D)**: the decoder's visibility logit $o_{\tau_i}$ and predicted IoU scores $\iota_{\tau_i} \in [0,1]^3$ across all three mask candidates.
- **Semantic features (1,152-D)**: projected object pointers $p_{\tau_i}$, mask-pooled spatial memory features $f_{\tau_i}^{\text{pool}} \in \mathbb{R}^{64}$, and pairwise cosine similarities across slots for both pointers and pooled features to capture visual redundancy and appearance change.
- **Geometric features (120-D)**: mask area, centroid, and bounding-box dimensions per slot, pairwise mask IoUs across slots, and IoUs between the two unselected candidate masks at step $t$ and all slot masks (plus between the two unselected candidates themselves), which directly surface multi-candidate ambiguity and distractors.

Concatenated together, the actor receives a 1,560-D vector. Delete-one and keep-one ablations confirm that all four groups are complementary: removing any single group hurts at least one benchmark, and no single group matches the full representation.

**3. Recently-Evicted Pointer Filling: Coupling extra object pointers to policy decisions**

Memory attention in SAM 2 and SAM 3 reads not only 7 spatial memory features but also up to 16 object pointers. Vanilla SAM 2 takes the 15 most recent pointers and SAM 3 selects recent high-scoring pointers, independent of memory eviction. SAM3RL fills the first 7 pointers from the active bank $B_t$ and fills the remaining 9 slots with the frames most recently evicted from the bank, indexing their temporal encodings by recency rank rather than raw frame offset so encodings remain in distribution on long videos. Validation curves show that action-dependent pointer selection consistently outperforms the native SAM 2 and SAM 3 pointer rules.

**4. Baseline-Normalized Reward & Stride-Matched Online Control: Lowering RL variance and eliminating runtime overhead**

Raw per-frame tracking quality $q_t$ (defined as $1$ when both prediction and ground truth are empty, and $\mathrm{IoU}(\hat{y}_t, y_t)$ otherwise) exhibits high variance across videos of varying difficulty. SAM3RL normalizes the reward by subtracting a policy-independent baseline:

$$r_t = q_t - b_t$$

where $b_t$ is the per-frame tracking quality of vanilla SAM 3 on the same sequence, pre-computed once offline before training. Subtracting $b_t$ leaves the optimal policy unchanged while stabilizing PPO updates so the learned policy stays above SAM 3 throughout training.

To avoid wasting RL steps on near-identical 30 FPS frames, training subsamples LaSOT by stride 6 to 5 FPS (averaging 425 decision steps per sequence). At inference, the controller matches this 5 FPS decision rate via stride $s = \text{round}(\nu / 5)$ for a benchmark at $\nu$ FPS ($s=6$ on 30 FPS VOT/VOTS, $s=1$ on 5 FPS MOSEv2). The tracker still predicts a mask on every frame, but skips the memory encoder and controller on non-update steps—saving enough compute to run at 16.0 FPS on VOTS2026 versus 15.3 FPS for vanilla SAM 3.

### Loss & Training
- **Data & Cached Embeddings**: Trained solely on the box-annotated LaSOT training split (896 train / 224 validation sequences; official test set held out), subsampled to 5 FPS. Because the image encoder is frozen, all frame embeddings are pre-extracted and cached on disk prior to RL rollouts.
- **PPO Setup**: Optimized with undiscounted finite-horizon returns ($\gamma=1.0$) and GAE $\lambda=1.0$ (Monte-Carlo return minus critic baseline, bootstrapping with the critic only at the 376-step rollout truncation boundary to prevent critic overfitting on training videos from corrupting targets). Training runs for 400 iterations across 256 parallel environments (4 H200 GPUs, 64 envs/rank, length-grouped batching with 16-step jitter, 96,256 transitions/iteration) using Adam at a constant $3\times 10^{-4}$ learning rate, clip $\epsilon=0.1$, target KL 0.02 early stopping, entropy coefficient $10^{-4}$, and Huber value loss ($\delta=5$, weight 0.5). Total training takes ~24 hours on 4 H200 GPUs; the best checkpoint is selected via greedy evaluation on the validation split every 25 iterations.

## Key Experimental Results

### Main Results
All competing SAM 2 heuristics are faithfully ported to the same SAM 3 backbone (after fixing an asynchronous CUDA-to-CPU copy race condition in vanilla SAM 3). Below are the results across the 12 core benchmarks (5 VOT(S) challenges, 3 VOT datasets, and 4 VOS datasets):

| Benchmark | Category | Metric | SAM 3 | Best Hand-Crafted Rule (Name / Score) | SAM3RL (Ours) | Gain vs. SAM 3 |
|-----------|----------|--------|-------|---------------------------------------|---------------|----------------|
| VOTS2026 | VOT(S) | Quality | 66.4 | SAM3Long / 67.9 | **70.0** | **+3.6** |
| VOTS2025 | VOT(S) | Quality | 73.4 | SAM3Long / 75.2 | **76.9** | **+3.5** |
| VOTS-RT2025 | VOT(S) | Quality | 69.1 | SAMITE3 / 72.7 | **75.1** | **+6.0** |
| VOT-LT2021 | VOT(S) | F-score | 77.1 | SAMITE3 / 78.3 | **79.0** | **+1.9** |
| VOT-LT2022 | VOT(S) | F-score | 62.8 | SAMITE3 / 66.2 | **68.3** | **+5.5** |
| DiDi | VOT | Quality | 71.4 | DAM4SAM3 & SAMITE3 & SAMURAI3 / 71.8 | **72.0** | **+0.6** |
| LaSOT | VOT | AUC | 75.9 | SAMITE3 / 77.6 | **78.4** | **+2.5** |
| LaSOT$_{\text{ext}}$ | VOT | AUC | 61.7 | **DAM4SAM3 / 65.0** | 64.7 | +3.0 |
| MOSEv2 | VOS | $\mathcal{J}\&\dot{\mathcal{F}}$ | 59.8 | SAM3Long / 59.3 | **60.9** | **+1.1** |
| SA-V$_{\text{val}}$ | VOS | $\mathcal{J}\&\mathcal{F}$ | 82.9 | SAM3Long / 82.5 | **85.4** | **+2.5** |
| SA-V$_{\text{test}}$ | VOS | $\mathcal{J}\&\mathcal{F}$ | 84.6 | **SAM3Long / 85.0** | 84.6 | $\pm$0.0 |
| LVOSv2 | VOS | $\mathcal{J}\&\mathcal{F}$ | 88.7 | SAMITE3 / 89.3 | **89.5** | **+0.8** |

Note: On VOTS2026 inference throughput, SAM3RL achieves **16.0 FPS**, faster than vanilla SAM 3 (15.3 FPS) and all hand-crafted rules (9.3–15.1 FPS). Applying the exact same recipe to SAM 2.1 L produces **SAM2RL**, which beats SAM 2 on all 12 core benchmarks and ranks first on 9 of them (25.5 vs. 25.1 FPS).

### Ablation Study

Memory stride ablation on 30 FPS benchmarks (Table 4), separating the effect of strided updates from the learned RL policy:

| Config | Stride $s$ | FPS | VOTS2026 | VOTS2025 | VOT-LT2021 | VOT-LT2022 | LaSOT | LaSOT$_{\text{ext}}$ |
|--------|------------|-----|----------|----------|------------|------------|-------|----------------------|
| SAM 3 (vanilla) | 1 | 15.3 | 66.4 | 73.4 | 77.1 | 62.8 | 75.9 | 61.7 |
| SAM3RL (per-frame) | 1 | 14.9 | 69.3 | 75.4 | 77.2 | 65.6 | 77.1 | **65.2** |
| SAM 3 (official strided) | 6 | 15.5 | 55.5 | 66.9 | 76.2 | 61.8 | 72.0 | 57.4 |
| SAM 3$_{\text{ours}}$ (native rule + our stride) | 6 | 15.8 | 68.1 | 75.9 | 75.7 | 65.6 | 77.4 | 64.8 |
| **SAM3RL (full)** | 6 | **16.0** | **70.0** | **76.9** | **79.0** | **68.3** | **78.4** | 64.7 |

Delete-one ablation over actor input feature groups (Table 14, mean $\pm$ SEM over 3 seeds):

| Actor Input Config | VOTS2026 | VOT-LT2022 | LaSOT | LaSOT$_{\text{ext}}$ | MOSEv2 |
|--------------------|----------|------------|-------|----------------------|--------|
| **SAM3RL (all inputs)** | **69.5 $\pm$ 0.2** | 68.5 $\pm$ 0.3 | **78.0 $\pm$ 0.3** | **64.6 $\pm$ 0.1** | 60.6 $\pm$ 0.3 |
| w/o temporal | 69.1 $\pm$ 0.3 | **68.9 $\pm$ 0.5** | 78.0 $\pm$ 0.1 | 64.3 $\pm$ 0.3 | **60.7 $\pm$ 0.3** |
| w/o confidence | 69.2 $\pm$ 0.2 | 68.4 $\pm$ 0.4 | 77.9 $\pm$ 0.1 | 64.1 $\pm$ 0.1 | 60.4 $\pm$ 0.1 |
| w/o semantic | 69.1 $\pm$ 0.4 | 67.3 $\pm$ 0.4 | 78.0 $\pm$ 0.2 | 64.5 $\pm$ 0.2 | 60.2 $\pm$ 0.2 |
| w/o geometry | 69.2 $\pm$ 0.2 | 68.2 $\pm$ 0.2 | 77.8 $\pm$ 0.1 | 64.5 $\pm$ 0.2 | 59.7 $\pm$ 0.2 |

### Key Findings
- **Both the learned policy and matched stride matter**: Even out of distribution at $s=1$, SAM3RL beats vanilla SAM 3 on all seven 30 FPS benchmarks by an average of +1.8 points. Matching the 5 FPS training rate at $s=6$ raises the average gain to +2.9 points, and at equal stride SAM3RL still outperforms SAM 3$_{\text{ours}}$ by +1.5 points on average (+3.3 on VOT-LT2021, +2.7 on VOT-LT2022).
- **Box-only training transfers cleanly to pixel-level VOS**: Despite being trained exclusively on box-annotated LaSOT, SAM3RL is the only method that consistently improves SAM 3 on VOS (+1.1 on MOSEv2, +2.5 on SA-V$_{\text{val}}$), whereas heuristics like SAMURAI3, SAMITE3, and HiM3SAM drop by 3.2 to 9.8 points on MOSEv2.
- **Emergent medium-confidence & motion-adaptive admission**: Behavioral analysis reveals that SAM3RL admits nearly all medium-score frames while frequently rejecting the highest-confidence frames (typically static, redundant views). Admission rates stay sparse when the target is stationary and spike sharply with object motion and DINOv3 appearance change, while long absences preserve temporally diverse pre-absence frames alongside a few absence-period frames.
- **Strong real-time streaming resilience**: Under VOTS-RT2025's strict 20 FPS streaming constraint, SAM3RL drops only 1.8 points (76.9 to 75.1) compared to SAM 3's 4.3-point drop (73.4 to 69.1), winning by +6.0 points while offline tree-search methods like SAM3Long cannot even run causally.

## Highlights & Insights
- **Cross-generation generality via RL on a frozen backbone**: Training only a 3.2M-parameter external MLP with identical hyperparameters outperforms specialized heuristics on both SAM 2 and SAM 3, proving that learned memory control ages far better than model-specific rules.
- **Counterintuitive rejection of high-confidence frames**: Unlike threshold heuristics that equate high score with high memory value, the RL agent discovers that peak-confidence frames are often redundant static observations and instead reserves the 6 mutable slots for frames with meaningful motion or appearance change.
- **Rigorous engineering and bug discovery**: Beyond faithfully porting five SAM 2 baselines to SAM 3, the authors diagnose and fix a `non_blocking=True` CUDA-to-CPU copy race condition in the official SAM 3 video predictor that previously cost vanilla SAM 3 5.7 F-score on VOT-LT2021 and SAMURAI3 13.1 AUC on LaSOT.
- **Reusable blueprint for fixed-capacity streaming memory**: The combination of a frozen foundation backbone, internal multi-modal state summaries, offline baseline-normalized rewards, and a lightweight eviction MLP transfers directly to KV-cache eviction in streaming video VLMs and episodic memory compression in embodied agents.

## Limitations & Future Work
- **Coupling to known frame rate and 5 FPS decision rate**: Inference relies on setting $s = \text{round}(\nu / 5)$ from the video frame rate $\nu$; running at $s=1$ still helps but loses 1.1 points on average relative to $s=6$, and skipped frames cannot enter the memory bank during rapid transient events.
- **Fixed heuristic for the 9 extra object pointers**: The policy controls only the 7 spatial memory slots while the remaining 9 object pointers follow a fixed recently-evicted rule; jointly learning spatial memory and pointer selection is a natural next step.
- **Delayed reacquisition after drastic viewpoint shifts**: Qualitative failure analysis (Figure 13) shows that retaining very old, sparse frames at the expense of frames immediately preceding an absence can delay reacquisition when the target re-enters at a sharply different scale and location.
- **Single-dataset box-annotated training**: Training uses only single-object box annotations from LaSOT; incorporating mask-annotated or multi-object dense-occlusion data could further improve performance on SA-V$_{\text{test}}$ and unseen categories (LaSOT$_{\text{ext}}$).

## Related Work & Insights
- **vs SAMURAI / HiM2SAM**: Both modify per-frame mask candidate selection alongside motion-gated memory updates; SAM3RL leaves mask selection untouched and optimizes eviction alone, yet outperforms them on SAM 3 without suffering their severe VOS regressions.
- **vs DAM4SAM / SAMITE**: DAM4SAM relies on a hand-crafted distractor slot split and SAMITE maintains a prototype bank of up to 30 frames (exceeding 40 GB A100 VRAM on MOSEv2); SAM3RL strictly preserves the native 7-slot footprint with zero memory or speed penalty.
- **vs SAM2Long / SAM3Long**: Multi-pathway tree search is non-causal (disqualified from VOTS-RT2025), runs at 9.3 FPS, and requires up to 600 GB RAM on long sequences; SAM3RL is strictly online, runs at 16.0 FPS, and achieves higher accuracy across almost every benchmark.
- **vs preliminary SAM2RL (Adamyan et al., 2025)**: The earlier workshop/preprint work overfit separate RL agents per video to probe an upper bound without generalization; this paper delivers a single generalizable online policy across unseen videos and two SAM generations.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Cleanly recasts SAM memory management as a compact eviction MDP with baseline-normalized PPO, achieving the first generalizable learned online memory controller across SAM 2 and SAM 3.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Evaluates 15 benchmarks across two backbones, faithfully ports five baselines, uncovers an official SAM 3 race condition, and provides thorough stride, feature, pointer, reward, and behavioral analyses.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear, disciplined exposition with concise modeling and illuminating behavioral visualizations including honest failure cases.
- Value: ⭐⭐⭐⭐⭐ Plug-and-play with zero inference overhead, setting a strong new SOTA across VOT(S) and VOS while offering a general recipe for streaming memory control.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICML 2026\] RELO: Reinforcement Learning to Localize for Visual Object Tracking](../../ICML2026/video_understanding/relo_reinforcement_learning_to_localize_for_visual_object_tracking.md)
- [\[ICLR 2027\] CogniRoute: Learning to Route Social Evidence in Omni-Modal Models](cogniroute_learning_to_route_social_evidence_in_omni-modal_models.md)
- [\[AAAI 2027\] Active Adversarial Perturbation-driven Associative Memory Retrieval for RGB-Event Visual Object Tracking](../../AAAI2027/video_understanding/active_adversarial_perturbation-driven_associative_memory_retrieval_for_rgb-even.md)
- [\[CVPR 2026\] Learning to Assist: Physics-Grounded Human-Human Control via Multi-Agent Reinforcement Learning](../../CVPR2026/video_understanding/learning_to_assist_physics-grounded_human-human_control_via_multi-agent_reinforc.md)
- [\[ICLR 2027\] MemLife: Curating and Reasoning over Long-Term Egocentric Video Memories](memlife_curating_and_reasoning_over_long-term_egocentric_video_memories.md)

</div>

<!-- RELATED:END -->
