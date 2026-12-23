---
title: >-
  [Paper Note] Temporal Backtracking Search for Test-time Generative Video Reasoning
description: >-
  [NeurIPS 2026][VLM Reasoning][Test-time Scaling] Proposes Temporal Backtracking Search (TBS) to shift video reasoning search to the temporal axis via variable-K conditioning, process verification, and prefix priority search.
tags:
  - NeurIPS 2026
  - VLM Reasoning
  - Test-time Scaling
  - Video Generation
  - Process Verification
date: 2026-10-30
content_hash: 5dbfc91e92fc2a1f
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/vlm_reasoning/temporal_backtracking_search_for_test-time_generative_video_reasoning/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/vlm_reasoning/temporal_backtracking_search_for_test-time_generative_video_reasoning/) for clean math rendering, diagrams, and cross-venue search.

# Temporal Backtracking Search for Test-time Generative Video Reasoning

**Conference**: NeurIPS 2026  
**arXiv**: [2606.13861](https://arxiv.org/abs/2606.13861)  
**Code**: [https://sejoonjun.github.io/TBS/](https://sejoonjun.github.io/TBS/)  
**Area**: VLM Reasoning  
**Keywords**: generative video reasoning, test-time scaling, temporal backtracking search, process verification, conditional reuse  
**Web**: [https://en.papernotes.org/NeurIPS2026/vlm_reasoning/temporal_backtracking_search_for_test-time_generative_video_reasoning/](https://en.papernotes.org/NeurIPS2026/vlm_reasoning/temporal_backtracking_search_for_test-time_generative_video_reasoning/)  

## TL;DR
Addressing the fundamental bottlenecks that searching over denoising steps fails to rescue logically flawed rollouts and root-level Best-of-N blindly discards upstream verified progress, this paper introduces Temporal Backtracking Search (TBS). By integrating variable-$K$ conditioning, temporal process verification, and prefix-priority search, TBS reformulates video reasoning as an iterative generate–verify–restart loop, dramatically outperforming matched-budget Best-of-N on long-horizon and out-of-distribution reasoning benchmarks.

## Background & Motivation
Generative video models are rapidly evolving beyond visual content synthesis to serve as general world simulators for sequential decision-making. By extracting action plans directly from generated visual rollouts, autonomous agents can perform search, planning, and task execution entirely within imagination. In this reasoning-oriented regime, the decisive axis for scaling test-time compute shifts from aesthetic fidelity and text alignment to trajectory correctness—specifically, whether the synthesized video depicts a causally and logically sound trajectory that solves the task.

However, existing test-time scaling paradigms encounter two severe empirical bottlenecks in long-horizon reasoning. First, decoding intermediate diffusion latents reveals that video diffusion models commit to a high-level spatial trajectory within the earliest denoising steps; allocating test-time compute to later denoising steps cannot redirect a rollout that is logically flawed from inception. Second, reasoning errors are not uniformly distributed along the temporal sequence; instead, they cluster heavily within the early stages of generation. Consequently, the standard root-level Best-of-N (BoN) paradigm wastes computational resources by repeatedly resampling from scratch, discarding verified upstream prefixes upon encountering a single mistake and repeatedly failing at the exact same early bottleneck.

To bridge this "conditional reuse gap" where generating a full trajectory from scratch becomes exponentially harder than extending a verified prefix, search algorithms must transition from the denoising axis to the temporal axis. **The core idea is to transform single-shot video generation into an iterative generate–verify–restart loop via Temporal Backtracking Search (TBS), using variable-$K$ prefix conditioning to preserve prior motion momentum, temporal process verification to localize the first failure frame and extract aligned restart anchors, and priority frontier search to reallocate test-time compute toward extending verified partial trajectories.**

## Method

### Overall Architecture
TBS formulates video reasoning as state-space tree search directly over temporal prefixes, decomposing long-horizon sequential challenges into manageable short-horizon extensions. Driven cooperatively by a base video generator $\mathcal{G}$, a process verifier $\mathcal{V}$, and a priority frontier queue $\mathcal{F}$, the system executes a three-phase loop: (1) sampling $k_1$ initial candidate rollouts from the root; (2) applying temporal process verification to determine exact-match status, localize the first failure frame, and extract VAE-aligned clean restart anchors to populate the frontier $\mathcal{F}$; and (3) iteratively popping the highest-priority anchor to branch and sample $s$ child suffixes under variable-$K$ conditioning until a verified terminal solution is discovered or the total generation budget $B = k_1 + s(m - 1)$ is exhausted.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Initial Frame v_1 & Prompt p"] --> B["Sample Root Candidates<br/>k_1 complete rollout trajectories"]
    B --> C["Temporal Process Verification & Anchor Extraction<br/>Detect first failure frame F & align to VAE latent boundary R"]
    C -->|Exact Match EM=1| D["Output Solved Video"]
    C -->|Unsolved with Valid Prefix R>1| E["Insert into Priority Frontier F<br/>Tuple (K, v_1:R, π)"]
    E --> F["Pop Best Prefix Anchor n*<br/>Selected via priority score π"]
    F --> G["Variable-K Suffix Extension<br/>Condition on prefix dynamics & sample s child rollouts"]
    G --> C
```

### Key Designs

**1. Variable-$K$ Prefix Conditioning: Preserving Physical Motion Momentum Across Branches**

Standard video diffusion models denoise all video frames jointly conditioned on a single initial frame ($K=1$) and cannot resume generation from arbitrary intermediate timestamps. Naively taking the last verified frame as a static $K=1$ initial condition strips away the velocities, accelerations, and task momentum accumulated along the prior trajectory, causing downstream repair success to collapse from 100% to 2.5% in controlled ablations. To unlock seamless temporal branching without inflating per-branch inference cost, TBS fine-tunes Wan2.2-TI2V-5B with a variable-$K$ conditioning mechanism. During latent diffusion training, a per-frame timestep mask sets the first $K$ latent frames clean ($t_i = 0$), noising only the subsequent suffix latent frames ($i > K$):
$$\tilde{\mathbf{z}}_i = \begin{cases} \mathbf{z}_i, & i \leq K \\ (1 - t)\mathbf{z}_i + t \boldsymbol{\epsilon}_i, & i > K \end{cases}$$
To prevent representational collapse when conditioning on long historical prefixes, a progressive curriculum learning schedule gradually expands the maximum prefix limit from $K=1$ up to $K=20$ latent frames across training progress.

**2. Temporal Process Verification and Latent-Aligned Restart Anchors**

Outcome-only verification provides a coarse binary signal that cannot localize intermediate failures. TBS introduces fine-grained process verifiers $\mathcal{V}$—spanning symbolic game rules, learned metric trajectory predictors, or simulator state checks—that evaluate a transition validity function $\phi(v_1, \dots, v_t)$ to pinpoint the exact first failure frame:
$$F(\mathbf{v}) = \min \{ t : \phi(v_1, \dots, v_t) = 0 \}$$
Because latent video diffusion models compress pixel frames by a temporal factor $\tau$ ($\tau=4$ in Wan2.2, where each latent frame corresponds to 4 pixel frames), restart points must strictly snap to latent boundaries to avoid temporal overlap or causal information leakage. The aligned restart anchor is computed via $R(\mathbf{v}) = \tau \cdot \lfloor (F(\mathbf{v}) - 1) / \tau \rfloor$ with latent length $K = R / \tau$. When $R > 1$, the verified prefix and its heuristic priority score $\pi$ are stored as an anchor tuple in the frontier $\mathcal{F}$.

**3. Prefix-Priority Frontier Search: Reallocating Compute to Exploit the Conditional Reuse Gap**

Due to multiplicative error accumulation, generating a long-horizon rollout from scratch ($P_{\mathrm{root}} = p_\theta(\mathbf{v}^*_{2:T} \mid v_1^*, p)$) is exponentially less probable than repairing the remaining suffix from an already verified prefix ($P_{\mathrm{repair}}(\ell) = p_\theta(\mathbf{v}^*_{\ell+1:T} \mid \mathbf{v}^*_{1:\ell}^*, p)$). TBS explicitly exploits this conditional reuse gap by managing a global priority frontier $\mathcal{F}$. Rather than blindly re-rolling root samples, each search iteration pops the highest-priority anchor $n^*$ according to verifier score $\pi$ and generates $s$ child suffixes. The search topology flexibly adapts to domain failure modes: in spatial navigation tasks where errors represent late continuous drift, TBS deploys narrow-deep configurations ($k_1=2$); in irreversible puzzle environments like Sokoban where visually legal prefixes may lead to strategic deadlocks, TBS allocates broader root width ($k_1=8$) paired with BFS dead-state pruning to prevent cycling on poisoned prefixes.

### Loss & Training
The generative backbone is built on Wan2.2-TI2V-5B, fine-tuning domain-specific LoRA adapters (Rank=32, Alpha=32) while freezing all base transformer parameters. Fine-tuning uses AdamW with a constant learning rate of $2 \times 10^{-4}$ and weight decay of $1 \times 10^{-4}$ on pre-encoded VAE latent caches. At test time, inference uses 50 denoising steps with CFG scale 5.0 and Sigma shift 5.0. The variable-$K$ conditioning curriculum transitions across five phases: 0%–10% progress trains strictly on $K=1$; 10%–30% introduces prefixes up to $K=5$; 30%–55% extends to $K=10$; 55%–80% scales to $K=15$; and the final 80%–100% stage samples up to $K=20$ with substantial weight on long prefixes, ensuring robust continuation across short and long horizons alike.

## Key Experimental Results

### Main Results
TBS is thoroughly benchmarked across structured grid-world reasoning (2D Maze, 3D Maze, Sokoban, Sliding Puzzle, Keys-and-Doors), continuous mapless navigation (Target-Bench), and physics-based robotic manipulation (RoboTwin). On structured domains, the primary metric is Exact-Match percentage (EM %) evaluated with 95% Wilson confidence intervals.

| Domain / Split | Metric | BoN-1 (Single-shot) | BoN-10 | TBS-10 (Matched) | BoN-20 | TBS-20 (Matched) |
|---|---|---|---|---|---|---|
| **2D Maze (Overall)** | EM (%) | 51.0 ± 4.0 | 75.2 ± 3.6 | **84.0 ± 3.1** | 79.0 ± 3.4 | **90.3 ± 2.6** |
| 2D Maze (Hard) | EM (%) | 18.3 ± 4.8 | 53.0 ± 5.7 | **68.7 ± 5.5** | 60.0 ± 5.6 | **81.0 ± 4.8** |
| **3D Maze (Overall)** | EM (%) | 85.5 ± 3.0 | 96.2 ± 1.9 | **97.2 ± 1.7** | 96.7 ± 1.8 | **97.7 ± 1.6** |
| 3D Maze (Hard) | EM (%) | 73.0 ± 5.3 | 92.7 ± 3.6 | **94.3 ± 3.2** | 93.7 ± 3.4 | **95.3 ± 3.0** |
| **Sokoban (Overall)** | EM (%) | 41.5 ± 4.0 | 75.5 ± 3.6 | **77.7 ± 3.5** | 82.0 ± 3.3 | **82.7 ± 3.3** |
| Sokoban (Hard) | EM (%) | 37.0 ± 5.6 | 72.3 ± 5.3 | **73.0 ± 5.3** | 78.3 ± 5.0 | **79.7 ± 4.9** |
| **Sliding Puzzle (Overall)**| EM (%) | 39.5 ± 4.0 | 74.7 ± 3.7 | **80.8 ± 3.3** | 82.2 ± 3.3 | **86.5 ± 3.0** |
| Sliding Puzzle (Hard) | EM (%) | 41.3 ± 5.7 | 74.0 ± 5.2 | **81.3 ± 4.8** | 81.3 ± 4.8 | **88.7 ± 4.1** |
| **Keys-and-Doors (Overall)**| EM (%) | 52.3 ± 4.0 | 94.5 ± 2.1 | **96.5 ± 1.8** | 97.7 ± 1.6 | **99.2 ± 1.1** |
| **Keys-and-Doors (Strict-OOD)**| EM (%) | 0.0 | 0.3 | **8.3 ± 3.7** | 0.7 | **22.7 ± 5.0** |

On the continuous navigation benchmark Target-Bench, TBS systematically outstrips matched-budget BoN across all five spatial metrics: at budget 5, TBS-5 cuts the trajectory Miss Rate (MR) from 2.70% to 1.56%, improves Approach Consistency (AC) from 0.872 to 0.936, and boosts the official aggregated score from 0.473 to 0.511. In RoboTwin robotic manipulation simulation, TBS-5 achieves a 53% physical success rate under canonical clean scenes (a +4% absolute gain over BoN-5 at 49%).

### Ablation Study

**1. Conditioning Interface Ablation (Known-Repairable Parent Prefixes, $N=40$)**

| Policy | 2D Maze EM (%) | 2D Maze Success Rate (%) | Sliding Puzzle EM (%) | Note |
|---|---|---|---|---|
| **Full Prefix (TBS default)** | **100.0%** (40/40) | **100.0%** (40/40) | **100.0%** (40/40) | Clean multi-frame latent prefix conditioning |
| **Last-frame Reset** | 2.5% (1/40) | 5.0% (2/40) | 5.0% (2/40) | Discards motion context; single-frame $K=1$ reset |

**2. Search Policy Ablation (Matched Budget $B=20$, Hard Splits)**

| Search Policy | 2D Maze Hard | Sliding Puzzle Hard | Sokoban Hard | Keys-Doors Strict-OOD | Note |
|---|---|---|---|---|---|
| **BoN-20 (Root Resampling)** | 60.0% | 81.3% | 78.3% | 0.7% | Zero prefix reuse |
| **Greedy (Cap = 1)** | 61.0% | 83.7% | 74.7% | 6.7% | Single-lineage repair; over-commits early |
| **Beam-2 (Cap = 2)** | 78.3% | 87.3% | 77.3% | 19.7% | Retains top-2 anchors; strong compact baseline |
| **Random (Uncapped Random)** | 74.7% | 84.0% | 78.7% | 12.7% | Diverse frontier but unguided pop order |
| **TBS-20 (Full Priority Queue)**| **81.0%** | **88.7%** | **79.7%** | **22.7%** | Priority frontier + state-aware ranking |

### Key Findings
- **Temporal Backtracking Exclusively Solves Long-Horizon OOD Episodes**: On Keys-and-Doors Strict-OOD (161-frame paths far beyond training distribution), single-shot and BoN-20 generation nearly completely collapses (0.7% EM), whereas TBS-20 reaches 22.7%. Remarkably, tracing solved episodes confirms that 0/68 solves originated from depth-0 roots, with 100% of solved episodes stemming strictly from restarted child branches at depth $\geq 1$.
- **Motion Context Carried by Temporal Prefixes is Non-Redundant**: Replacing the full multi-frame prefix with a single-frame state reset collapses recovery from 100% to 2.5%, proving that temporal reasoning repair fundamentally depends on continuous physical motion and velocity momentum preserved across frames.
- **Search Shape Naturally Matches Problem Failure Modes**: For spatial wander failures (Maze), narrow-deep search ($k_1=2$) dominates; for strategic deadlocks (Sokoban), wider root exploration ($k_1=8$) paired with BFS dead-state verification is vital to prevent search from endlessly recycling poisoned prefixes.

## Highlights & Insights
- **Decoupling Generative Search from the Denoising Axis**: Uncovers the critical insight that diffusion models lock spatial trajectories within early denoising steps, shifting test-time search from denoising step optimization to the temporal axis.
- **Lightweight Implementation of Variable-$K$ Branching**: Unlocks arbitrary clean-prefix continuation in a 5B diffusion foundation model using a single LoRA adapter and a principled rectified-flow noise mask schedule.
- **Graceful Degradation Under Noisy Process Supervision**: On continuous navigation, even when Gaussian perturbation is injected into reference paths ($\sim 0.7$m mean ADE error), TBS smoothly degrades to match root sampling without catastrophically collapsing.

## Limitations & Future Work
- **Upper-Bounded by Local Generator Competence**: TBS amplifies and stitches together existing local reasoning competence; under severe visual randomization in RoboTwin where the base policy fails to produce even a short viable prefix, TBS yields marginal gains (+1%).
- **Reliance on External Process Verifiers**: The current system relies on domain rules, learned predictors, or physics simulators. Future research should target implicit multimodal process reward models (Video PRMs) to enable fully autonomous temporal search across arbitrary open-world video tasks.

## Related Work & Insights
- **vs. Video-T1 / EvoSearch / ScalingNoise (Denoising-Step Search)**: Prior works optimize inference-time noise schedules or latent guidance for aesthetic enhancement; TBS demonstrates that denoising search cannot fix structural trajectory flaws and establishes temporal branching for logical correctness.
- **vs. Diffusion Forcing / Trajectory Stitching**: Unlike stitching frameworks that rely on bidirectional relaxation or joint re-sampling, TBS performs causal prefix-preserving repair, leaving verified upstream history completely untouched.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ [Pioneering shift from denoising-step search to temporal backtracking search for generative video reasoning]
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ [Extensive evaluations across symbolic games, continuous navigation, and robot physics with rigorous OOD and depth tracking]
- Writing Quality: ⭐⭐⭐⭐⭐ [Exemplary clarity, compelling narrative structure, and deeply informative ablation insights]
- Value: ⭐⭐⭐⭐⭐ [Establishes a foundational test-time scaling paradigm for generative world simulators and embodied AI]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] AVIS: Adaptive Test-Time Scaling for Vision–Language Models](avis_adaptive_test-time_scaling_for_visionlanguage_models.md)
- [\[NeurIPS 2026\] Test-time scaling of diffusions with flow maps](test-time_scaling_of_diffusions_with_flow_maps.md)
- [\[NeurIPS 2026\] When and How Much to Imagine: Adaptive Test-Time Scaling with World Models for Visual Spatial Reasoning](when_and_how_much_to_imagine_adaptive_test-time_scaling_with_world_models_for_vi.md)
- [\[CVPR 2026\] UniT: Unified Multimodal Chain-of-Thought Test-time Scaling](../../CVPR2026/vlm_reasoning/unit_unified_multimodal_chain-of-thought_test-time_scaling.md)
- [\[ECCV 2026\] On Test-Time Scaling for Vision-Language Models](https://en.papernotes.org/ECCV2026/vlm_reasoning/on_test-time_scaling_for_vision-language_models/)

</div>

<!-- RELATED:END -->
