---
title: >-
  [Paper Note] SimpleVLN: Towards Simple and Frontier Vision-Language Navigation
description: >-
  [ICLR 2027][Robotics & Embodied AI][Vision-Language Navigation] SimpleVLN unlocks native MLLMs for VLN without architectural modifications via single-turn fixed-budget global-local memory, action chunking, and a progressive IL-DAgger-RL pipeline, achieving 76.7% SR on R2R-CE and 80.1% SR on RxR-CE.
tags:
  - ICLR 2027
  - Robotics & Embodied AI
  - Vision-Language Navigation
  - Native MLLM
  - Action Chunking
  - Reinforcement Learning
date: 2026-12-19
content_hash: f978e1a7b1ecc6e9
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/robotics/simplevln_towards_simple_and_frontier_vision-language_navigation/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/robotics/simplevln_towards_simple_and_frontier_vision-language_navigation/) for clean math rendering, diagrams, and cross-venue search.

# SimpleVLN: Towards Simple and Frontier Vision-Language Navigation

**Conference**: ICLR 2027  
**arXiv**: [2610.23203](https://arxiv.org/abs/2610.23203)  
**OpenReview**: [https://openreview.net/forum?id=ROX7Rm99uU](https://openreview.net/forum?id=ROX7Rm99uU)  
**Area**: Robotics & Embodied AI  
**Keywords**: Vision-Language Navigation, Native MLLM, Action Chunking, Global-Local Memory, Reinforcement Learning  
**Web**: [https://en.papernotes.org/ICLR2027/robotics/simplevln_towards_simple_and_frontier_vision-language_navigation/](https://en.papernotes.org/ICLR2027/robotics/simplevln_towards_simple_and_frontier_vision-language_navigation/)  

## TL;DR
SimpleVLN adapts off-the-shelf multimodal large language models (MLLMs) to continuous Vision-and-Language Navigation without any architectural modifications, combining single-turn fixed-budget global-local visual memory, action chunking, and a progressive IL-DAgger-RL pipeline to achieve 76.7% SR on R2R-CE and 80.1% SR on RxR-CE using single-view RGB observations alone.

## Background & Motivation
Vision-and-Language Navigation (VLN) requires embodied agents to ground natural-language instructions in visual observations and execute long-horizon decisions in unseen continuous environments. While recent VLN systems increasingly adopt multimodal large language models (MLLMs) as backbones, almost all of them wrap the backbone in task-specific modules—such as streaming context managers (StreamVLN), explicit 3D geometry encoders with dual implicit memory (JanusVLN), fast-slow dual-system planners (DualVLN, SEDualVLN), or explicit chain-of-thought reasoning heads (NavCoT, Aux-Think). Because the resulting performance conflates the base MLLM with these bespoke add-ons, a foundational question remains largely unanswered: have we actually unlocked the navigation potential of native MLLMs before piling on task-specific architectures?

Adapting an unmodified MLLM directly to sequential continuous navigation faces three concrete hurdles. At the interface level, naive multi-turn dialogue accumulation appends every observation and action into an ever-growing context that rapidly overwhelms what current MLLMs can effectively attend to. At the data and optimization levels, static imitation learning (IL) from expert demonstrations suffers from severe distribution shift during closed-loop execution, and once standard training episodes (R2R, RxR, ScaleVLN) are consumed by supervised fine-tuning, simply reusing them for reinforcement learning neither expands the task distribution nor provides genuinely new interaction experience.

Rather than inventing new network modules, this work preserves the native MLLM architecture intact—keeping full compatibility with standard MLLM inference engines and riding backbone upgrades for free—and systematically redesigns how navigation is formulated, what data is constructed, and how the policy is optimized. **Core idea: reshape native MLLM navigation through single-turn reconstructed fixed-budget global-local memory and action-chunk prediction, paired with multi-source demonstrations, deviation-based DAgger, and scene-resynthesized tasks in a progressive IL-DAgger-RL pipeline that transitions from action imitation to binary outcome-driven optimization.**

## Method

### Overall Architecture
SimpleVLN uses an unmodified pretrained MLLM (such as Qwen3-VL or Qwen3.5) directly as the navigation policy, with no 3D encoders, topological graph modules, or dual-system controllers. In continuous VLN-CE environments, the agent observes an egocentric single-view RGB image at each primitive environment step and executes an action from `{Forward(0.25m), TurnLeft(15°), TurnRight(15°), Stop}`, terminating upon `Stop` or reaching the primitive-action budget (succeeding if it stops within 3 m of the goal). SimpleVLN elevates interaction from primitive steps to model decision steps: at each decision, it builds an independent single-turn input from the instruction and a fixed-budget global-local visual history, predicts an ordered action chunk, and executes it sequentially in the environment; during post-training, the policy advances through three progressive stages (IL, DAgger, and RL).

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Language Instruction + RGB Observation Stream"] --> B["Single-Turn Input and Fixed-Budget Global-Local Memory<br/>Up to M uniform global frames + N recent local frames"]
    B --> C["Native MLLM Policy<br/>No task-specific architecture changes"]
    C --> D["Action Chunk Prediction<br/>Predicts a sequence of primitive actions per decision"]
    D -->|Execute sequentially and record new frames| A
    E["Multi-Source Demos + Deviation DAgger + Resynthesized RL Tasks"] --> F["Progressive IL-DAgger-RL Optimization<br/>SFT imitation -> DAgger correction -> DAPO binary reward"]
    F -->|Update policy weights| C
```

### Key Designs

**1. Single-Turn Input and Fixed-Budget Global-Local Memory: Preventing Unbounded Context Growth While Retaining Route History**

Accumulating observations and past actions as a multi-turn conversation causes context length to grow linearly with trajectory length, which degrades native MLLM navigation sharply (dropping R2R-CE SR from 53.6% to 35.7% in ablations). SimpleVLN instead reconstructs a fresh, independent single-turn input at every model decision step containing only the natural-language instruction and a curated visual history, discarding previous dialogue turns and past action text.

To keep token overhead bounded regardless of episode length while preserving both early route context and immediate visual continuity, the observation history is represented at two complementary temporal scales. The local window retains up to $N$ most recent primitive-step observations, while the global history uniformly samples up to $M$ observations in chronological order from all earlier primitive-step frames (retaining all of them when fewer than $M$ exist). Concatenating the two produces a fixed-budget visual context:

$$H_t = G_t \mathbin{\|} L_t, \quad |L_t| \le N, \quad |G_t| \le M$$

Thus every decision consumes at most $N+M$ images independent of episode length. Empirically, larger budgets hurt rather than help: SR peaks at $M=8$ global frames and $N=1$ local frame (up to eight uniformly sampled earlier frames plus the current observation), whereas adding extra global or nearby frames introduces redundancy and dilutes useful spatial cues.

**2. Action Chunk Prediction: Improving Both Decision Efficiency and Sequence Coherence**

Predicting a single low-level primitive action (0.25 m forward or 15° turn) per model call incurs high inference latency and encourages jitter when consecutive frames change very little. Following NaVIDA, SimpleVLN configures the native MLLM to output an action chunk—an ordered sequence of primitive actions—at each decision step. The environment executes the actions in the chunk sequentially, recording the egocentric RGB observation after every primitive step so that fine-grained frames remain available for subsequent global-local history sampling. The MLLM is queried again only when the chunk finishes, unless `Stop` or the step budget ends the episode. Beyond cutting invocation frequency, action chunking raises R2R-CE SR by +8.0 points over single-step prediction (from 45.6% to 53.6%), showing that multi-step local planning aligns much better with MLLM sequence generation.

**3. Three-Stage Navigation Data Construction: Static Coverage, Policy-Dependent Correction, and Fresh RL Task Synthesis**

Training data is constructed to match each post-training stage. First, expert demonstrations are pooled across R2R, RxR, and ScaleVLN and reformatted into decision-level single-turn `(instruction, visual history, target action chunk)` samples to broaden trajectory and environment coverage. Second, to bridge the distribution gap between expert paths and states visited during closed-loop execution, SimpleVLN applies deviation-based DAgger: the current policy rolls out trajectories and compares them against ground-truth paths, selecting the expert trajectory when deviation is large and retaining the policy trajectory otherwise, then converting the selected trajectories into decision-level supervised samples aggregated with demonstrations.

Third, because the annotated R2R, RxR, and ScaleVLN training episodes have already been used in supervised stages, reusing them for RL would not expand the task distribution. SimpleVLN therefore synthesizes fresh RL episodes directly inside the training scenes of those three datasets (strictly excluding val-unseen scenes). It samples cross-room start-goal pairs on the navigation graph with goals anchored to semantically labeled objects, and prompts an MLLM with reference-path waypoints describing turns, rooms, salient objects, and egocentric views to generate new navigation instructions. The reference path is used solely to construct the task rather than as an action imitation target.

**4. Progressive IL-DAgger-RL Optimization with Binary Outcome Rewards: Shifting from Action Imitation to Task Completion**

Optimization proceeds in three stages that progressively shift the supervision signal. Imitation learning first initializes the policy on expert demonstrations via supervised fine-tuning, and DAgger fine-tuning then adapts the policy to self-induced states using the same action-level objective on the aggregated dataset.

Finally, online RL optimizes episode-level outcomes on the synthesized navigation tasks. SimpleVLN deliberately uses a sparse binary task-completion reward, $R(\tau)=\mathbb{I}(\text{success}) \in \{0,1\}$, awarding 1 if the agent stops within 3 m of the goal and 0 otherwise without enforcing agreement with any reference path. Any trajectory that solves the task is rewarded. Ablations show that this simple binary reward outperforms continuous SPL rewards on both SR and SPL, while steadily reducing the average number of action-chunk decisions per trajectory during RL training.

### Loss & Training
Both supervised stages (IL and DAgger) minimize the negative log-likelihood of the full target action chunk:

$$\mathcal{L}_{\mathrm{SFT}} = -\mathbb{E}_{(\mathcal{I}, s_t, a_t^{\star}) \sim \mathcal{D}} \left[ \log \pi_{\theta}\big(a_t^{\star} \mid \mathcal{I}, s_t\big) \right]$$

Supervised training runs in two phases: stage 1 fine-tunes on R2R and RxR demonstrations; stage 2 initializes from the stage-1 checkpoint and fine-tunes on the union of R2R, RxR, ScaleVLN, and collected DAgger trajectories. The **vision encoder is frozen** in both supervised stages.

The RL stage maximizes expected binary task reward $\mathcal{J}_{\mathrm{RL}}(\theta) = \mathbb{E}_{\tau \sim p_{\theta}}[\mathbb{I}(\text{success})]$. Main results use DAPO for 40 steps with batch size 256, 16 rollouts per prompt, learning rate $1\times 10^{-6}$, KL coefficient 0, and clip ratios 0.30/0.20.

## Key Experimental Results

### Main Results
Evaluated on R2R-CE and RxR-CE val-unseen splits in Matterport3D with Habitat, SimpleVLN using only single-view RGB (S.RGB) observations outperforms prior SOTA methods including panoramic, depth-augmented, and specialized architectures (`†` denotes pre-RL IL+DAgger; `*` denotes post-RL):

| Method | Size | Obs. | R2R-CE NE↓ | R2R-CE OS↑ | R2R-CE SR↑ | R2R-CE SPL↑ | RxR-CE NE↓ | RxR-CE SR↑ | RxR-CE SPL↑ | RxR-CE nDTW↑ |
|--------|------|------|------------|------------|------------|-------------|------------|------------|-------------|--------------|
| StreamVLN | 7B | S.RGB | 4.98 | 64.2 | 56.9 | 51.9 | 6.22 | 52.9 | 46.0 | 61.9 |
| JanusVLN | 7B | S.RGB | 4.78 | 65.2 | 60.5 | 56.8 | 6.06 | 56.2 | 47.5 | 62.1 |
| DualVLN | 7B | S.RGB | 4.05 | 70.7 | 64.3 | 58.5 | 4.58 | 61.4 | 51.8 | 70.0 |
| SEDualVLN | 7B | S.RGB | 3.75 | 73.7 | 67.3 | 62.5 | 4.12 | 63.9 | 52.4 | 72.8 |
| OmniNav | 3B | Pano. | 3.74 | 74.6 | 69.5 | 66.1 | 3.77 | 73.6 | 62.0 | — |
| Qwen-RobotNav | 8B | Pano. | 3.53 | 78.5 | 72.1 | 66.6 | 3.58 | 76.5 | 65.7 | 72.5 |
| Efficient-VLN | 8B | S.RGB | 3.29 | 78.2 | 73.2 | 65.0 | 3.18 | 75.6 | 60.0 | — |
| SimpleVLN† (Qwen3-VL) | 4B | S.RGB | 4.26 | 74.3 | 65.4 | 58.8 | 4.79 | 63.4 | 54.1 | 66.5 |
| SimpleVLN\* (Qwen3-VL) | 4B | S.RGB | 3.39 | 79.4 | 73.8 | 66.7 | 3.29 | 75.1 | 65.3 | 71.5 |
| SimpleVLN\* (Qwen3-VL) | 8B | S.RGB | 2.93 | 79.2 | 74.4 | 69.5 | 3.11 | 76.4 | 66.4 | 77.4 |
| SimpleVLN\* (Qwen3.5) | 4B | S.RGB | 2.79 | 80.1 | 76.3 | 72.3 | 2.61 | 79.2 | 69.7 | **80.3** |
| SimpleVLN\* (Qwen3.5) | 9B | S.RGB | **2.63** | **84.1** | **76.7** | **72.6** | **2.51** | **80.1** | **69.9** | 79.8 |

For inference latency (pure model execution for one action-chunk decision on an NVIDIA A100 GPU), SimpleVLN (Qwen3-VL 4B) takes **293 ms**, matching StreamVLN (300 ms) and running substantially faster than DualVLN (683 ms), JanusVLN (906 ms), and FutureNav (1141 ms), while delivering 8 to 17 points higher SR. The authors also deploy SimpleVLN onboard a Daystar quadruped robot (NVIDIA Jetson Thor GPU, Intel RealSense D450 using RGB only), qualitatively demonstrating multi-step instruction following across room entries, turns, and landmark-based stopping.

### Ablation Study
All ablations use Qwen3-VL 4B. The first table evaluates formulation choices (fine-tuned on R2R and tested on R2R-CE val-unseen); the second evaluates data construction and RL optimization (on both R2R-CE and RxR-CE val-unseen, with RL ablations run at batch size 32):

| Formulation Axis | Config | R2R-CE NE↓ | R2R-CE OS↑ | R2R-CE SR↑ | Note |
|------------------|--------|------------|------------|------------|------|
| Action format | Primitive action | 5.2 | 54.5 | 45.6 | One atomic action per decision |
| Action format | Action chunk (default) | 5.5 | 61.2 | **53.6** | +8.0 SR over primitive prediction |
| Dialogue format | Multi-turn | 5.9 | 55.2 | 35.7 | Accumulating dialogue degrades long-horizon context |
| Dialogue format | Single-turn (default) | 5.5 | 61.2 | **53.6** | +17.9 SR from reconstructed single-turn input |
| Observation sampling | Chunk boundaries | 6.1 | 55.2 | 46.3 | Sampling only chunk boundary frames |
| Observation sampling | Primitive (all) | 5.8 | 57.5 | 51.9 | Keeping every primitive frame adds redundancy |
| Observation sampling | Primitive (8) (default) | 5.5 | 61.2 | **53.6** | Uniformly sampling 8 global frames performs best |

| Data & Optimization Config | R2R-CE SR↑ | R2R-CE SPL↑ | RxR-CE SR↑ | RxR-CE SPL↑ | Note |
|----------------------------|------------|-------------|------------|-------------|------|
| R2R | 53.6 | 48.1 | 50.3 | 42.0 | Single-dataset expert demonstrations |
| R2R + RxR | 56.7 | 51.3 | 54.5 | 46.7 | Multi-source demos improve both splits |
| R2R + RxR + ScaleVLN | 57.9 | 50.9 | 55.3 | 48.1 | Added synthetic demos boost unseen generalization |
| + DAgger (Pre-RL baseline) | 65.4 | 58.8 | 63.4 | 54.1 | Largest supervised jump (+7.5 / +8.1 SR) |
| + GRPO + $\mathrm{SPL}(\tau)$ | 68.9 | 63.1 | 67.7 | 58.3 | Continuous SPL reward trails binary reward |
| + GRPO + $\mathbb{I}(\text{success})$ | 70.1 | 65.6 | 71.0 | 62.1 | Mixed 3-source synthesized scenes + binary reward |
| + DAPO + $\mathbb{I}(\text{success})$ | 71.5 | 65.3 | 73.7 | 64.0 | DAPO outperforms GRPO at batch size 32 |
| Main DAPO (BS=256, 16 rollouts) | **73.8** | **66.7** | **75.1** | **65.3** | Scaling batch and rollouts yields further gains |

### Key Findings
- **Single-turn reconstruction and action chunking are the primary interface enablers**: Switching from multi-turn dialogue to reconstructed single-turn inputs yields +17.9 SR, and action chunking adds another +8.0 SR, indicating that context bloat in multi-turn vision-language histories—not a lack of 3D modules—was crippling native MLLMs.
- **Compact visual memory beats keeping everything**: With $N=1$, SR peaks at $M=8$ global frames and drops as more global frames are added; with $M=8$, keeping just $N=1$ local frame outperforms larger local windows because adjacent frames are heavily redundant.
- **DAgger and RL provide the two largest post-training leaps**: Adding DAgger on top of R2R+RxR+ScaleVLN demonstrations lifts SR by +7.5 on R2R-CE and +8.1 on RxR-CE, and RL on synthesized tasks adds another +8.4 / +11.7 SR on Qwen3-VL 4B, pushing Qwen3.5 9B to 76.7 / 80.1 SR.
- **Architecture preservation rides backbone scaling directly**: Across Qwen2.5-VL, Qwen3-VL, and Qwen3.5, SimpleVLN captures steady, substantial gains without changing a single layer (Qwen3.5 4B reaches 76.3 / 79.2 SR, surpassing Qwen3-VL 8B).
- **Binary outcome rewards improve both accuracy and decision efficiency**: Simple binary success rewards outperform SPL rewards on both SR and SPL (65.6/62.1 vs 63.1/58.3 SPL under GRPO), and the average number of action-chunk decisions per episode decreases steadily over RL training.

## Highlights & Insights
- **A clean counterexample to architectural over-engineering in VLN**: By holding the MLLM architecture completely fixed, the paper proves that decision-level formulation, policy-dependent data, and outcome-driven RL are enough for a 4B single-RGB model to surpass most 7B/8B specialized navigation systems while remaining drop-in compatible with standard inference frameworks.
- **Scene-based task resynthesis solves the RL data bottleneck cleanly**: Resampling cross-room start-goal pairs on existing training navigation graphs and generating fresh instructions with an MLLM expands the RL task distribution without leaking validation scenes, offering a recipe that transfers directly to other embodied RL domains such as object navigation or tabletop manipulation.
- **Zero-overhead global-local memory**: Achieving strong long-horizon grounding with a pure data-level budget of at most 8 uniformly sampled global frames plus 1 current frame avoids complex KV-cache compression or external memory banks, and can be readily adapted to long-video or GUI agents.

## Limitations & Future Work
- **Limited quantitative evaluation beyond indoor benchmarks**: Quantitative experiments focus solely on Matterport3D indoor splits (R2R-CE and RxR-CE), while real-world quadruped deployment is only shown qualitatively without success rates, collision statistics, or dynamic-obstacle testing.
- **Uniform global sampling may miss brief critical landmarks**: Sampling up to 8 earlier frames uniformly can drop a transient but crucial visual landmark during long backtracking episodes; lightweight saliency-based keyframe selection could address this without altering the MLLM backbone.
- **Missing implementation details for exact reproduction**: The paper omits exact specifications for action-chunk length distribution $K_t$, DAgger deviation thresholds, total synthesized RL episode count, and whether unfreezing the vision encoder helps, leaving exact reproduction dependent on code release.

## Related Work & Insights
- **vs StreamVLN / JanusVLN**: StreamVLN relies on streaming slow-fast context modeling and JanusVLN adds 3D geometry encoders with dual implicit memory; SimpleVLN eliminates all bespoke modules, runs much faster than JanusVLN (293 ms vs 906 ms), and beats both by over 16 SR points on R2R-CE.
- **vs DualVLN / SEDualVLN**: Dual-system approaches split high-level language grounding and low-level motion control into separate modules with higher engineering complexity; SimpleVLN shows a single native MLLM with action chunking suffices for continuous VLN, though high-frequency obstacle avoidance in dynamic real-world scenes may still benefit from pairing with a lightweight local controller.
- **vs Qwen-RobotNav / Efficient-VLN**: Qwen-RobotNav reaches 72.1/76.5 SR using panoramic inputs and Efficient-VLN reaches 73.2/75.6 SR with single-view RGB; SimpleVLN pushes single-RGB 4B/9B native models to 76.3–76.7 / 79.2–80.1 SR via resynthesized RL tasks and DAPO binary rewards, underscoring that data and RL optimization dominate navigation ceilings.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Rather than proposing new modules, it reframes native MLLM navigation through disciplined interface, data, and RL design—simple, sharp, and counterintuitive.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Covers multiple backbone families and sizes, full formulation/data/RL ablations, latency benchmarks, and real quadruped demos; quantitative real-world metrics would make it complete.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp, well-structured exposition along the three axes of formulation, data, and optimization with tight, informative tables.
- Value: ⭐⭐⭐⭐⭐ Establishes a strong, deployable, and future-proof baseline for VLN that scales automatically with general-purpose MLLM progress.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] MOON: Learning When to Forget and How to Move On in Vision-and-Language Navigation](moon_learning_when_to_forget_and_how_to_move_on_in_vision-and-language_navigatio.md)
- [\[ICLR 2027\] VoLN: Vision-Only Long-Horizon Navigation---Paradigm, Benchmark, and Method](voln_vision-only_long-horizon_navigation---paradigm_benchmark_and_method.md)
- [\[ICLR 2027\] Capek 0.5: An Execution-Centric Vision-Language Model for Embodied Intelligence](capek_05_an_execution-centric_vision-language_model_for_embodied_intelligence.md)
- [\[CVPR 2026\] AwareVLN: Reasoning with Self-awareness for Vision-Language Navigation](../../CVPR2026/robotics/awarevln_reasoning_with_self-awareness_for_vision-language_navigation.md)
- [\[ICLR 2026\] Uncertainty-Aware Gaussian Map for Vision-Language Navigation](../../ICLR2026/robotics/uncertainty-aware_gaussian_map_for_vision-language_navigation.md)

</div>

<!-- RELATED:END -->
