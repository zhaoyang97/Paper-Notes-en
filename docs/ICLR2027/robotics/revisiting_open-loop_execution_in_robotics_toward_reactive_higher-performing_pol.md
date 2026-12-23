---
title: >-
  [Paper Note] Revisiting Open-Loop Execution in Robotics: Toward Reactive, Higher-Performing Policies
description: >-
  [ICLR 2027][Robotics & Embodied AI][Action Chunking] Controlled study showing long open-loop execution mainly compensates for short-context policies imitating non-Markovian experts, and a double-encoder long-context diffusion policy that restores optimal reactive closed-loop control (up to 90% and 85% real-world bimanual success).
tags:
  - ICLR 2027
  - Robotics & Embodied AI
  - Action Chunking
  - Imitation Learning
  - Diffusion Policy
  - Long-Context Policy
  - Reactive Control
date: 2026-12-19
content_hash: 15f8a30e6eb47393
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/robotics/revisiting_open-loop_execution_in_robotics_toward_reactive_higher-performing_pol/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/robotics/revisiting_open-loop_execution_in_robotics_toward_reactive_higher-performing_pol/) for clean math rendering, diagrams, and cross-venue search.

# Revisiting Open-Loop Execution in Robotics: Toward Reactive, Higher-Performing Policies

**Conference**: ICLR 2027  
**arXiv**: [2608.15938](https://arxiv.org/abs/2608.15938)  
**OpenReview**: [https://openreview.net/forum?id=E8kCaahqbf](https://openreview.net/forum?id=E8kCaahqbf)  
**Paper**: [Project Page](https://revisiting-open-loop-action-chunking.github.io/)  
**Area**: Robotics & Embodied AI  
**Keywords**: Action Chunking, Imitation Learning, Diffusion Policy, Long-Context Policy, Reactive Closed-Loop Control  
**Web**: [https://en.papernotes.org/ICLR2027/robotics/revisiting_open-loop_execution_in_robotics_toward_reactive_higher-performing_pol/](https://en.papernotes.org/ICLR2027/robotics/revisiting_open-loop_execution_in_robotics_toward_reactive_higher-performing_pol/)  

## TL;DR
Through controlled empirical studies, this paper demonstrates that long open-loop action chunking primarily compensates for hidden-state aliasing when short-context policies imitate non-Markovian human demonstrations, and introduces a double-encoder long-context Diffusion Policy that restores optimal high-frequency reactive control across four simulation benchmarks and two dexterous real-world bimanual tasks (reaching 90% and 85% success, outperforming short-context open-loop baselines).

## Background & Motivation
Action chunking—predicting a sequence of future actions and executing a fixed prefix open-loop for an execution horizon $T_{\text{exec}}$ before replanning—has become standard across robotic imitation learning since ACT and Diffusion Policy, with state-of-the-art systems frequently running open-loop prefixes of 0.5–1 second. Yet long open-loop execution inherently sacrifices policy reactivity: while executing a chunk, the robot cannot incorporate fresh observations to correct execution errors or adapt to contact slips and object deformation. Even in nominally quasi-static manipulation tasks, uncertain contact dynamics and tight tolerances make frequent replanning valuable, and moving toward fast, dexterous manipulation makes low reactivity a fundamental bottleneck.

This raises an unresolved empirical puzzle: in reinforcement learning and model predictive control, the fastest possible closed-loop rate ($T_{\text{exec}}=1$) performs best, whereas imitation learning routinely displays an inverted U-shaped success-horizon curve in which very short horizons perform worst. Prior literature attributes the gains of long execution horizons to mitigating compounding errors by shortening the effective decision horizon, absorbing inference latency, or smoothing chunk transitions. However, latency and transition smoothness cannot explain why long open-loop horizons still help in zero-latency synchronous simulators, and compounding errors have rarely been tested head-to-head against properties of the demonstration data. Crucially, almost all deployed imitation policies condition on only 1–2 recent observation frames ($T_o = 1$ or $2$), whereas human teleoperators are inherently non-Markovian—relying on implicit memory, pause counts, and unobserved intent.

This work investigates the mismatch between non-Markovian experts and short-context learners by isolating the relative effects of expert Markovianity, compounding-error interventions, and observation context length on the success-horizon curve. **Core idea: long open-loop execution mainly masks hidden-state aliasing in short-context policies by replanning less often; once policies in the moderate-to-high data regime are given sufficiently long visual history (paired with a double-encoder architecture), the benefit of open-loop execution disappears and the most reactive closed-loop policies ($T_{\text{exec}}=1$ or $2$) achieve the highest absolute task performance.**

## Method

### Overall Architecture
The methodology combines a controlled diagnostic framework with a long-context visuomotor policy architecture. On the diagnostic side, the authors fix the prediction horizon at $T_p=15$ and hold policy architecture and training constant while contrasting Markovian scripted/RL experts against non-Markovian human and injected scripted experts, alongside compounding-error interventions (dataset scaling, HG-DAgger, and exploratory noise injection). On the policy side, they introduce a **Double-Encoder Cross-Attention Diffusion Policy** that decouples immediate fine-grained control from long-range history inference and pairs it with short-range pathway dropout and low-latency hardware deployment so that high-frequency closed-loop execution ($T_{\text{exec}}=1$ or $2$) operates reliably.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Multi-View Observation History O_t (T_o frames)<br/>+ Proprioceptive State"] --> B["Double-Encoder Long-Context Feature Extraction<br/>Long-Range E_L (all T_o) & Short-Range E_S (recent T_s=2)"]
    B --> C["Short-Range Dropout & Cross-Attention Denoising<br/>p=0.3 null-token dropout + temporal/range embeddings"]
    C --> D["High-Frequency Closed-Loop Execution & Deployment<br/>Execute T_exec=1~2 + embedding cache / 180 ms interp"]
    D --> E["Reactive Robotic Control Output"]
```

### Key Designs

**1. Double-Encoder Long-Context Feature Extraction: Decoupling Immediate Control from Long-Range State Inference**

Scaling the visual context length of a Diffusion Policy from $T_o=2$ up to $T_o=12\text{–}20$ forces a single shared visual backbone to simultaneously extract high-precision spatial cues from the newest frames for contact control and aggregate coarse temporal cues across long histories to infer the expert's hidden state, which can destabilize training and cause noisy rollout variance across horizons. To separate these roles, the paper instantiates two architecturally identical but independently parameterized image encoders: a long-range encoder $E_{\text{L}}$ processes all $T_o$ frames to produce long-range tokens, while a short-range encoder $E_{\text{S}}$ processes only the most recent $T_s$ frames (fixed to $T_s=2$ in all experiments) to produce specialized short-range tokens.

The two token streams are concatenated into a $T_o + T_s$ conditioning sequence, representing the most recent $T_s$ frames twice—once through the shared long-horizon pathway and once through the dedicated immediate-control pathway. For multi-camera setups, each camera uses its own encoder whose weights are shared across timesteps for training efficiency; simulation tasks use R3M- or ImageNet-1K-pretrained ResNet-18 encoders, whereas high-precision real-world tasks use pretrained DINOv3 vision transformers fine-tuned at $1/10$ of the policy learning rate. Compared against a single-encoder cross-attention U-Net, the double encoder substantially lowers performance variance across execution horizons and yields smoother, more predictable success-horizon curves.

**2. Short-Range Dropout & Cross-Attention Denoising: Preventing Shortcut Reliance on Recent Frames**

With a dedicated short-range pathway, a policy can easily take a shortcut during training—relying almost exclusively on the $T_s$ recent tokens while ignoring the long-range history, effectively collapsing back into a short-context policy. To prevent this, the authors apply sample-level short-range dropout during training: for each minibatch sample, with probability $p_{\text{short\_range\_dropout}} = 0.3$, all $T_s$ short-range tokens are replaced by a single learned null token $\mathbf{z}_{\varnothing} \in \mathbb{R}^d$, compelling the denoiser to exploit the long-range pathway; dropout is disabled at inference time.

Before entering the multi-head cross-attention layers at every residual block of the 1D U-Net denoiser, each conditioning token receives two additive embeddings: a fixed sinusoidal temporal positional encoding indexed by its original timestep, and a learned range embedding tagging the token as long-range or short-range (with a reserved null entry for the prepended diffusion-timestep token). All tokens are linearly projected to a shared width. Training also incorporates a past-token-prediction auxiliary objective: while the future prediction horizon is fixed at $T_p=15$, the policy actually predicts an action sequence of length $T_p + T_o - 1$ covering actions aligned with every frame in the observation history, reinforcing temporal representation learning.

**3. High-Frequency Closed-Loop Execution & Deployment: Enabling Reactive Control Under Real Inference Latency**

Once extended visual context resolves hidden-state ambiguity, the policy no longer needs long open-loop commitment to maintain behavioral coherence and can drop its execution horizon to $T_{\text{exec}} = 1$ in simulation or $T_{\text{exec}} = 2$ on 10 Hz real hardware, enabling rapid correction of contact slips, alignment drift, and deformable-object shifts.

To deploy long-context reactive policies on a bimanual hardware platform (two ARX-5 follower arms with two wrist-mounted RealSense D405 cameras and one overhead D435 camera) under real inference latency, the authors pair the policy with two lightweight mechanisms: caching past observation embeddings across consecutive inference calls to eliminate redundant encoder forward passes, and linearly interpolating from the final action of the previous chunk to the action 180 ms into the newly predicted chunk before executing the remainder (fed to a 125 Hz linear interpolator, IK solver, and joint-position PD controller). Because both shorter execution horizons and longer context lengths are more sensitive to overfitting, the authors also replace the usual Diffusion Policy over-training practice with early checkpoint selection based on the 5 lowest validation DDIM MSE checkpoints.

### A Worked Example: How Long Context Eliminates Hidden-State Aliasing and Cycling

Consider two canonical failure modes induced by non-Markovian human demonstrations (Appendix C). First, during high-precision alignment in tasks like Push-T or assembly, humans frequently pause for 10 steps to observe before advancing ($o_1^k \to o_2^k \to \cdots \to o_{10}^k$). The full-history expert advances after the 10th idle step, but a short-context imitator observing only 1–2 frames cannot count how long it has paused; both idling and advancing appear valid, causing repeated idling until timeout. Second, if Demonstration 1 contains $o^0 \to o^1 \to o^2$ and Demonstration 2 contains $o^2 \to o^3 \to o^0$, the aggregated dataset forms a 4-step cycle. When a short-context policy replans at the aliased state $o^2$, it cannot tell which trajectory it came from and can repeatedly switch branches, looping indefinitely.

Executing an open-loop chunk of length $T_{\text{exec}} \ge 3$ from $o^0$ bypasses $o^2$ in a single chunk—granting immunity to cycles shorter than $T_{\text{exec}}$ and cutting the chance of replanning on an aliased state to $1/T_{\text{exec}}$—but only by trading away reactivity. Extending the observation context to include the preceding disambiguating state $o^0$ allows the policy to identify the active demonstration branch and prior visits at every single step, eliminating the underlying planning ambiguity so that $T_{\text{exec}}=1$ avoids cycling while retaining full closed-loop reactivity.

### Loss & Training

Policies are trained as conditional denoising Diffusion Policies over action chunks. A clean expert chunk $A_t$ is corrupted at diffusion step $k$ via $A_t^k = \alpha_k A_t + \sigma_k \epsilon$ with $\epsilon \sim \mathcal{N}(0, I)$, and the denoiser $\epsilon_\theta$ minimizes the noise-prediction MSE objective:

$$\min_{\theta} \mathbb{E}_{(O_t, A_t)\sim \mathcal{D},\, k,\, \epsilon}\left[\left\|\epsilon - \epsilon_{\theta}(A_t^k, k, O_t)\right\|^2\right]$$

All models share the following core hyperparameters: max learning rate $10^{-4}$ with cosine schedule and 500 warmup steps, weight decay $10^{-6}$, batch size 64, input images of $320 \times 240$ randomly cropped to 95% and resized to $224 \times 224$, encoder projection dimension 128, a 1D U-Net with down channels `[256, 512, 1024]` (69M parameters), and 10 DDIM inference steps. Validation splits reserve 5% of demonstrations in simulation and 2% on hardware; checkpoints are saved every 5 epochs, and the 5 checkpoints with lowest validation DDIM MSE are evaluated in closed loop (500 episodes per configuration in simulation; 20 independent trials with 95% Wilson confidence intervals on hardware).

## Key Experimental Results

### Main Results

Table 1 reports success rates and 95% Wilson confidence intervals over 20 independent real-world trials on two dexterous bimanual tasks: SinglePillDispense (516 demos / 1.34 hours; dispense exactly one pill onto the cap and right the bottle within 30 s) and SlipIntoBaggie (540 demos / 5.24 hours; insert a $83.7 \times 73.8$ mm paper slip into a $127 \times 76.2$ mm baggie without creasing within 2 min):

| Task | Context Length $T_o$ | $T_{\text{exec}}=2$ | $T_{\text{exec}}=4$ | $T_{\text{exec}}=8$ | Optimal Horizon $T_{\text{exec}}^*$ |
|------|----------------------|---------------------|---------------------|---------------------|-------------------------------------|
| SinglePillDispense | $T_o=2$ | 50% [29.9, 70.1] | 60% [38.7, 78.1] | 75% [53.1, 88.8] | 8 |
| SinglePillDispense | $T_o=8$ | **90% [69.9, 97.2]** | 80% [58.4, 91.9] | 60% [38.7, 78.1] | **2** |
| SinglePillDispense | $T_o=12$ | 75% [53.1, 88.8] | 70% [48.1, 85.5] | 60% [38.7, 78.1] | 2 |
| SlipIntoBaggie | $T_o=2$ | 60% [38.7, 78.1] | 40% [21.9, 61.3] | 80% [58.4, 91.9] | 8 |
| SlipIntoBaggie | $T_o=8$ | **85% [64.0, 94.8]** | 70% [48.1, 85.5] | 55% [34.2, 74.2] | **2** |
| SlipIntoBaggie | $T_o=12$ | 75% [53.1, 88.8] | 65% [43.3, 81.9] | 65% [43.3, 81.9] | 2 |

Increasing context length from $T_o=2$ to $T_o=8$ shifts the optimal execution horizon from $T_{\text{exec}}^*=8$ to the most reactive setting $T_{\text{exec}}^*=2$ on both real-world tasks while raising absolute success by **+15 percentage points** (75% $\to$ 90%) and **+5 percentage points** (80% $\to$ 85%). In simulation on 1,000 non-Markovian scripted demonstrations of FurnitureSimOneLeg, long-context reactive policies ($T_o \in [12, 20], T_{\text{exec}} < 4$) reach **93.2%** success, outperforming the best short-context policy ($T_o=2, T_{\text{exec}}=6$ at **90.6%**).

### Ablation Study

Table 2 summarizes the diagnostic and architectural ablations across the four simulation benchmarks (FurnitureSimOneLeg, Push-T, GearInsertion, and Kitchen):

| Experimental Axis / Config | Tasks & Data Scale | Observed Metric & Curve Shape | Note |
|----------------------------|--------------------|-------------------------------|------|
| Expert Markovianity ($T_o=2$) | 4 sim benchmarks (200–581 demos) | Inverted U-shape for human/NM experts; near-monotonic decrease with $T_{\text{exec}}^*=1$ for all Markovian experts | Changing only expert Markovianity flips the curve; injecting pauses & latent alignments into the Markovian script restores the inverted U-shape |
| Data scale (compounding errors) | FurnitureSimOneLeg (100/200/400/1000 demos) | Markovian expert peaks at $T_{\text{exec}}^*=4$ at 100 demos; only slight leftward shift from 200 to 1000 | Compounding errors matter in very low-data regimes, but become secondary to non-Markovianity at 200+ demos |
| HG-DAgger (3 rounds $\times$ 40 corrections) | FurnitureSimOneLeg (200 base demos, $T_{\text{exec}} \in \{1,3,6,10,15\}$) | No noticeable shift for NM expert; slight leftward shift for Markovian expert | Fixes insertion/screwing errors, but cannot eliminate cyclic alignment or idling under non-Markovian data |
| Exploratory noise injection ($T_o=1$) | FurnitureSimOneLeg NM ($\sigma_u \in [1/16,1], \alpha \in [0.6,0.9]$) | Higher absolute success for some settings, no systematic leftward shift | Confounded by state-action-sequence mismatch and added multimodality |
| Context scaling across architectures | FurnitureSimOneLeg(200/1000), PushT-D(160), GearInsertion(200), Kitchen(581) | Larger $T_o$ shifts $T_{\text{exec}}^*$ to $1$ or $2$ on all tasks; 93.2% vs. 90.6% at 1000 demos | Holds across cross-attention U-Net, frozen-encoder FiLM U-Net, and fine-tuned FiLM U-Net |
| Double encoder vs. single encoder | FurnitureSimOneLeg (200 human demos) | Comparable peak and shift, much lower variance across $T_{\text{exec}}$ with double encoder | Redundant short-range features stabilize performance across execution horizons |
| Checkpoint selection / early stopping | All tasks + SinglePillDispense | Shorter $T_{\text{exec}}$ and longer $T_o$ consistently favor earlier checkpoints; up to 40% drop if using latest checkpoint on SinglePillDispense | Larger input space and frequent replanning heighten overfitting risk |

### Key Findings
- **Expert non-Markovianity dominates the success-horizon curve**: In the moderate-to-high data regime (200+ demos), switching only the demonstrator from non-Markovian to Markovian turns the classic inverted U-shape into a monotonically decreasing curve peaking at $T_{\text{exec}}^*=1$ across all four simulation benchmarks; by contrast, scaling data or running 3 rounds of HG-DAgger (1,500 manually annotated failures) barely shifts the non-Markovian curve.
- **Long context interacts positively with data scale but hits a sample-complexity ceiling**: Longer contexts expand the observation space, so at 200 demos $T_{\text{exec}}<4$ can still lag slightly behind medium horizons, whereas at 1,000 demos long-context reactive policies surpass short-context baselines outright. On ~500 real-world demos, extending $T_o$ from 8 to 12 lowers success (SinglePillDispense 90% $\to$ 75%, SlipIntoBaggie 85% $\to$ 75%) once history gains saturate and sample complexity takes over.
- **High-frequency reactivity yields large gains even in quasi-static tasks**: Once hidden-state aliasing is removed, $T_{\text{exec}}=1\text{–}2$ consistently outperforms long open-loop execution by tens of percentage points, enabling immediate recovery from table sliding, gear-shaft misalignment, paper buckling, and multi-pill spills.
- **Naive long context remains vulnerable to causal confusion in visually sparse scenes**: In ManiSkill PushT-M—where bright, featureless rendering causes visual state aliasing—longer $T_o$ still shifts $T_{\text{exec}}^*$ leftward, but absolute success drops markedly due to exacerbated causal confusion.

## Highlights & Insights
- **Programmable non-Markovian scripted experts as a causal probe**: Rather than speculating from human data alone, the authors build a deterministic Markovian FSM expert and selectively inject sticky state transitions (up to 16 steps), latent-count alignment maneuvers (up to $3 \times 10$ steps), and episodic waypoint offsets to reproduce the exact inverted U-shape. This clean interventional paradigm can be reused to dissect other dataset properties such as multimodality or demonstrator noise.
- **Separating "global semantic memory" from "local visual context"**: Much of the long-context robotics literature focuses on compressed language-like memory tokens for long-horizon recall (e.g., object counting or shell games). This paper shows that raw, dense visual history serves an equally critical "local control" role—resolving hidden-state aliasing to unlock $T_{\text{exec}}=1$ reactivity—and argues that context encoders should be benchmarked on dexterous tasks at $T_{\text{exec}}=1$.
- **Simple, transferable engineering recipe**: Decoupling short- and long-range visual encoders with 0.3 short-range token dropout is easy to drop into cross-attention Diffusion Policies or VLAs, and the finding that shorter $T_{\text{exec}}$ and longer $T_o$ prefer earlier checkpoints provides an immediately actionable correction to the standard over-training heuristic in Diffusion Policy.

## Limitations & Future Work
- **Sample-complexity degradation at excessive context lengths**: Performance declines at $T_o=12$ on both hardware tasks and degrades sharply with longer context in visually sparse PushT-M; developing context representations that preserve local visual detail without inflating sample complexity or triggering causal confusion remains open.
- **Hardware evaluation caveats**: Color-jitter augmentation was unintentionally omitted during real-world training (mitigated only by evaluating inside a fixed 5-hour daily lighting window), and hardware comparisons rely on 20 trials per configuration with relatively wide 95% confidence intervals and no multiple-comparison hypothesis testing.
- **Scope limited to single-task Diffusion Policies in moderate-to-high data regimes**: Below ~100 demonstrations compounding errors still shape the optimal horizon, and how the tradeoff among context length, data scale, and reactivity behaves in large pretrained generalist VLA backbones remains to be studied.

## Related Work & Insights
- **vs ACT / Diffusion Policy (Zhao et al., 2023; Chi et al., 2024)**: Both pioneered action chunking with long open-loop execution under $T_o=1\text{–}2$, treating open-loop execution as necessary to avoid causal confusion and compounding errors; this paper preserves chunked prediction while showing that extending visual context eliminates the need for open-loop execution and improves peak success.
- **vs Zhang et al. (2025) on compounding errors**: Zhang et al. argue that long execution horizons remain beneficial even under deterministic Markovian experts due to compounding errors; this paper reconciles the discrepancy by showing that compounding errors dominate only in very low-data regimes (~100 demos) or under filtered low-success experts, whereas expert non-Markovianity dominates at 200+ demos.
- **vs Temporal-consistency and adaptive-chunking methods (e.g., RTC, BID, temporal ensembling)**: Prior fixes smooth consecutive chunks via averaging, inference-time guidance/inpainting, or dynamic horizon truncation, which implicitly bind new actions to old ones and sacrifice reactivity; this paper resolves the root cause (hidden-state aliasing from short context) directly without trading reactivity for consistency.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Directly overturns a widely accepted assumption in robotic imitation learning with crisp controlled evidence.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Spans 4 diverse simulation benchmarks and 2 demanding real-world bimanual tasks with comprehensive ablations across experts, data scale, HG-DAgger, noise injection, encoders, and checkpoints.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous, clear, and unusually candid about experimental caveats, failure cases (PushT-M), and hardware lighting omissions.
- Value: ⭐⭐⭐⭐⭐ Provides both conceptual clarity and an actionable architectural recipe for shifting robotic imitation learning from short-context open-loop control to long-context reactive control.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Reactive Real-Time Flow Policies via Asynchronous Distribution Alignment](reactive_real-time_flow_policies_via_asynchronous_distribution_alignment.md)
- [\[NeurIPS 2026\] PACE: Phase-Aware Chunk Execution for Robot Policies with Action Chunking](../../NeurIPS2026/robotics/pace_phase-aware_chunk_execution_for_robot_policies_with_action_chunking.md)
- [\[ICLR 2027\] Capek 0.5: An Execution-Centric Vision-Language Model for Embodied Intelligence](capek_05_an_execution-centric_vision-language_model_for_embodied_intelligence.md)
- [\[ICLR 2027\] TacForcing: Streaming Action Generation with Execution-Time Tactile Feedback](tacforcing_streaming_action_generation_with_execution-time_tactile_feedback.md)
- [\[ICLR 2026\] Time Optimal Execution of Action Chunk Policies Beyond Demonstration Speed](../../ICLR2026/robotics/time_optimal_execution_of_action_chunk_policies_beyond_demonstration_speed.md)

</div>

<!-- RELATED:END -->
