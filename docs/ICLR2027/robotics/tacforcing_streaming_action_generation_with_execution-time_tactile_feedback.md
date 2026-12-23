---
title: >-
  [Paper Note] TacForcing: Streaming Action Generation with Execution-Time Tactile Feedback
description: >-
  [ICLR 2027][Robotics & Embodied AI][Tactile Feedback] TacForcing replaces standard chunk-level action experts with a block-wise Streaming Action Expert and Execution-Aware Tactile Attention (EATA) to inject execution-time tactile feedback, achieving 65% simulation and 66% real-world average success rates.
tags:
  - ICLR 2027
  - Robotics & Embodied AI
  - Tactile Feedback
  - Streaming Action Generation
  - Vision-Language-Action Models
date: 2026-12-19
content_hash: d88c5d0594b2be81
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/robotics/tacforcing_streaming_action_generation_with_execution-time_tactile_feedback/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/robotics/tacforcing_streaming_action_generation_with_execution-time_tactile_feedback/) for clean math rendering, diagrams, and cross-venue search.

# TacForcing: Streaming Action Generation with Execution-Time Tactile Feedback

**Conference**: ICLR 2027  
**arXiv**: [2608.25798](https://arxiv.org/abs/2608.25798)  
**OpenReview**: [https://openreview.net/forum?id=DjKdO0glqv](https://openreview.net/forum?id=DjKdO0glqv)  
**Area**: Robotics & Embodied AI  
**Keywords**: Tactile Feedback, Streaming Action Generation, Vision-Language-Action Models, Contact-Rich Manipulation, Flow Matching  
**Web**: [https://en.papernotes.org/ICLR2027/robotics/tacforcing_streaming_action_generation_with_execution-time_tactile_feedback/](https://en.papernotes.org/ICLR2027/robotics/tacforcing_streaming_action_generation_with_execution-time_tactile_feedback/)  

## TL;DR
TacForcing replaces the synchronous chunk-level action expert in flow-based VLAs with a block-wise Streaming Action Expert and Execution-Aware Tactile Attention (EATA), incorporating fresh execution-time tactile feedback without a separate high-frequency reactive controller to reach 65% average success in UniVTAC simulation and 66% across two real-world platforms (+6 and +15 percentage points over the strongest baselines).

## Background & Motivation
Contact-rich manipulation tasks such as precision assembly, part insertion, and dexterous manipulation require both high-level semantic grounding and continuous adaptation to evolving contact states. While vision-language-action (VLA) models such as $\pi_{0.5}$ and GR00T N1 generalize broadly across manipulation tasks, vision alone cannot reliably observe force changes, slip events, or occluded contact dynamics. Recent tactile-aware VLAs (e.g., Tactile-VLA, OmniVTLA, FTP-1) incorporate touch signals into policy conditioning, yet they retain the standard action-chunking paradigm in which an entire action chunk is generated synchronously from pre-execution observations.

This design creates a severe temporal mismatch during execution. In a quantitative probe on a dropper-squeezing episode over a 40-action horizon (1.17 s), the authors measure sensor-averaged cosine distances from the initial embeddings: by step 35, visual representations from the top and wrist cameras drift by only 0.005, whereas tactile representations from the thumb and index finger shift by 0.55. Within a single action chunk, contact states evolve drastically even while vision stays nearly static, rendering pre-execution tactile conditioning stale. Existing tactile-reactive policies (such as RDP, T-Rex, and AT-VLA) mitigate this mismatch by attaching dedicated high-frequency reactive controllers or dual-pathway modules onto a slow chunk-level policy, which substantially increases architectural and training complexity.

TacForcing takes a unified streaming perspective inspired by position-dependent generative schedules (such as Diffusion Forcing and FASTER), folding execution-time tactile updates directly into a single flow-matching action expert rather than bolting on a separate reactive controller. **Core idea: partition each action chunk into sequential blocks generated via a block-wise flow schedule so near-term blocks complete and execute first while unfinished blocks retain their intermediate states, refresh tactile tokens after every executed block, and apply Execution-Aware Tactile Attention (EATA) to restrict direct access to each tactile update strictly to the next block scheduled for execution.**

## Method

### Overall Architecture
TacForcing preserves the standard VLA backbone while replacing its synchronous flow-matching action expert with a **Streaming Action Expert**. At the start of each action chunk, the VLM encodes the visual observation, proprioceptive state, and language instruction once into a task context that is cached and reused for the entire chunk. The action chunk of horizon $H$ is divided into $K$ sequential blocks of $B$ actions and progressively refined under a block-wise flow schedule. Whenever the leading unfinished block reaches completion, it is immediately dispatched for robot execution; the newly captured fingertip tactile deformation maps are then encoded and fed back to refine the retained intermediate states of all remaining blocks, with Execution-Aware Tactile Attention (EATA) gating direct access so only the next-to-execute block attends directly to the latest tactile tokens.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Vision + Proprioception + Instruction<br/>Single VLM encoding, reused across chunk"] --> B["Block-Wise Flow Scheduling<br/>Advance unfinished blocks by block flow times"]
    B --> C["Execution-Time Block-Level Tactile Updates<br/>Execute ready block and encode new fingertip touch"]
    C --> D["Execution-Aware Tactile Attention (EATA)<br/>Restrict new touch to next-to-execute block"]
    D -->|Unfinished blocks remain| B
    D -->|All K blocks executed| E["Start next action chunk"]
```

### Key Designs

**1. Block-Wise Flow Scheduling: finish near-term actions early while preserving future intermediate states**

A standard flow-based action expert assigns one shared flow time to every action in the chunk, forcing all actions to integrate synchronously from Gaussian noise to completion before execution begins. TacForcing instead assigns position-dependent, block-level flow times. Assuming $H = KB$ and $N = KS$ total sampling steps—where $B$ sets the tactile update interval in executed actions and $S$ is the number of numerical integration steps between consecutive block completions—all actions in block $k$ share a block flow time $\lambda_k$ that reaches 1 at sampling step $n_k = kS$:

$$\lambda_k^{(n)} = \min\left(\frac{n}{n_k}, 1\right), \quad k \in \{1, \ldots, K\}$$

At each sampling step, explicit Euler integration advances every unfinished block using its block-specific step size $\Delta\lambda_k^{(n)} = \lambda_k^{(n)} - \lambda_k^{(n-1)}$, while completed blocks take zero step size and remain fixed. Because $n_1 < n_2 < \cdots < n_K$, blocks become ready sequentially; when block $k$ finishes and executes, later blocks remain partially denoised, preserving their trajectory context so they can be refined online once new feedback arrives—achieving within-chunk adaptation inside a single action expert.

**2. Execution-Time Block-Level Tactile Updates: reuse static visual context while refreshing dynamic touch**

Because visual features change negligibly within a single action horizon while tactile features shift rapidly, re-running the heavy VLM on every few control steps would waste compute without proportional perceptual gain. TacForcing decouples slow task context from fast contact feedback: the VLM encodes $c_t = (V_t, s_t, \ell)$ once into $C_t$ and reuses it across the entire chunk, whereas tactile conditioning is refreshed after each executed block.

Specifically, after block $A_t^{(k)}$ is executed on the robot, the newly acquired deformation maps $T_t^{(k)}$ from $M$ fingertips are encoded independently by a shared tactile encoder $f_{\text{tac}}$ (initialized from the pretrained FTP-1 tactile encoder) into tactile tokens $Z_t^{(k)}$. Over the subsequent $S$ sampling steps ($kS < n \le (k+1)S$), $Z_t^{(k)}$ replaces the previous tactile representation to condition the refinement of all remaining blocks. This raises tactile feedback frequency to once every $B$ actions without incurring repeated VLM forward passes.

**3. Execution-Aware Tactile Attention (EATA): prevent temporal leakage from current touch to distant blocks**

Although streaming generation injects fresh tactile observations, the Streaming Action Expert jointly advances all unfinished blocks at every sampling step. Under unrestricted attention, later blocks that will not execute until several updates later would directly attend to the current tactile tokens $Z_t^{(k-1)}$, binding distant actions to contact states that are likely to become stale before execution.

To eliminate this mismatch, EATA applies an additive mask to the action-to-tactile attention scores while leaving all other attention pathways in the expert unchanged:

$$\mathcal{M}_{i,m}^{(k)} = \begin{cases} 0, & b(i) = k, \\ -\infty, & \text{otherwise}, \end{cases}$$

where $b(i) = \lfloor (i-1)/B \rfloor + 1$ maps action query $i$ to its block index and $m$ indexes the tactile keys. Under this mask, only action tokens in the next block to execute directly access the latest tactile update; later blocks continue evolving along the flow schedule without direct access and only read fresh tactile feedback when they become the next scheduled block. Enforcing the exact same mask during training keeps training and streaming inference temporally aligned.

### A Worked Example
Consider the real-world configuration ($H=40, K=8, B=5, S=2, N=16$). At the beginning of a chunk, the VLM encodes the top/wrist images, proprioception, and instruction once and caches the context, while the tactile encoder processes the initial fingertip maps into $Z_t^{(0)}$. During integration steps 1–2, EATA allows only block 1 (actions 1–5) to attend directly to $Z_t^{(0)}$; after step 2, block 1 reaches $\lambda_1 = 1$ and executes 5 control steps on the robot, while blocks 2–8 wait at intermediate flow times $1/2, 1/3, \ldots, 1/8$. Once those 5 actions finish, the robot captures updated fingertip maps and encodes $Z_t^{(1)}$. During steps 3–4, EATA shifts direct access to block 2 (actions 6–10), integrating it from $1/2$ to $1$ for immediate execution. Repeating this cycle 8 times completes the 40-step chunk with continuous tactile adaptation.

### Loss & Training
To match streaming inference, training samples a demonstration chunk $A_t$, Gaussian noise $\epsilon \sim \mathcal{N}(0, I)$, and a normalized generation progress $p \sim \mathcal{U}([0, 1))$. Substituting $n = pN$ gives each block's flow time $\lambda_k(p) = \min(Kp/k, 1)$ and linear interpolation $\widetilde{A}_t^{(k)} = (1-\lambda_k(p))\epsilon^{(k)} + \lambda_k(p)A_t^{(k)}$. The next-to-execute block is $k^\star(p) = \lfloor Kp \rfloor + 1$, paired with the demonstration tactile observation at offset $(k^\star - 1)B$ from the chunk start and the corresponding EATA mask $\mathcal{M}^{(k^\star)}$. The flow-matching MSE objective is applied strictly over unfinished action positions $\mathcal{U}(p) = \{i \mid \lambda_{b(i)}(p) < 1\}$:

$$\mathcal{L}_{\mathrm{train}} = \mathbb{E}_{A_t, \epsilon, p}\left[\frac{1}{|\mathcal{U}(p)|}\sum_{i \in \mathcal{U}(p)} \left\|\widehat{v}_{\theta, i}(p) - (a_{t+i-1} - \epsilon_i)\right\|_2^2\right]$$

In simulation, TacForcing is initialized from $\pi_{0.5}$ and trained on 50 demos per task for 15,000 steps (global batch size 256, AdamW, peak LR $5\times 10^{-5}$ with cosine decay to $5\times 10^{-6}$, 2,000 warmup steps, weight decay $10^{-10}$, gradient clip 1.0; $H=50, K=10, B=5, S=5$). In the real world, it is initialized from GR00T N1.7 and trained on 100 demos per task (150 for Close Cap, 300 for Close Lid) for 15 epochs (peak LR $6\times 10^{-5}$ to $1\times 10^{-6}$, weight decay $10^{-5}$; $H=40, K=8, B=5, S=2$). Both settings initialize the tactile encoder from pretrained FTP-1 weights.

## Key Experimental Results

### Main Results
TacForcing is evaluated on six contact-rich tasks in the UniVTAC simulation benchmark (100 rollouts per task) and six real-world tasks across two dexterous robot platforms—Sharpa North and Sharpa & RealMan (16 independent trials per task)—against vision-only, tactile-conditioned, and tactile-reactive baselines.

| Method | Lift Bottle | Pull-out Key | Lift Can | Put Bottle in Shelf | Insert Hole | Insert Tube | Sim Avg. (%) |
|--------|-------------|--------------|----------|---------------------|-------------|-------------|--------------|
| $\pi_{0.5}$ (Vision-only) | 88 | 43 | 46 | **43** | 39 | 48 | 51 |
| UniVTAC-ACT | 59 | 41 | 24 | 6 | 36 | 58 | 37 |
| RDP (Tactile-reactive) | 84 | 18 | 12 | 41 | 23 | 75 | 42 |
| FTP-1 (Tactile-conditioned) | 89 | 35 | **66** | 23 | 62 | 76 | 59 |
| **TacForcing (Ours)** | **90** | **48** | 63 | **43** | **69** | **79** | **65** |

| Method | Close Cap | Insert Battery | Close Lid | Transfer Liquid | Wipe Board | Stand Bottle | Real Avg. (%) |
|--------|-----------|----------------|-----------|-----------------|------------|--------------|---------------|
| $\pi_{0.5}$ (Vision-only) | 25 | 38 | 13 | 6 | 31 | 44 | 26 |
| GR00T N1.7 (Vision-only) | 44 | 75 | 25 | 19 | 50 | 56 | 45 |
| FTP-1 (Tactile-conditioned) | 50 | 63 | 38 | 6 | **75** | 75 | 51 |
| T-Rex (Tactile-reactive) | 44 | 50 | 44 | 31 | 63 | 75 | 51 |
| **TacForcing (Ours)** | **56** | **81** | **50** | **50** | **75** | **81** | **66** |

### Ablation Study
Keeping the streaming generation scheme fixed, the authors ablate execution-time tactile updates and EATA across three simulation tasks (Lift Can, Pull-out Key, Insert Hole) and three real-world tasks on Sharpa & RealMan (Transfer Liquid, Wipe Board, Stand Bottle):

| Config | Sim Avg. (%) | Real Avg. (%) | Note |
|--------|--------------|---------------|------|
| Fixed tactile (w/o updates, w/o EATA) | 42 | 31 | Initial tactile held constant within chunk; Insert Hole at 34% |
| Tactile updates (w/o EATA) | 51 | 48 | Execution-time refresh adds +9 pp sim (Insert Hole 34% → 58%) and +17 pp real (Wipe Board at 44%) |
| **TacForcing (full model)** | **60** | **69** | Adding EATA improves all 6 tasks, adding +9 pp sim and +21 pp real (Wipe Board 44% → 75%) |

### Key Findings
- **Both execution-time updates and EATA are essential, with larger gains in the real world**: Refreshing tactile observations alone raises the real-world 3-task average from 31% to 48% (+17 pp), and adding EATA drives a further jump to 69% (+21 pp), proving that feeding fresh touch is insufficient if distant blocks are allowed to attend prematurely to soon-to-be-stale contact states.
- **Contact-dominated, visually ambiguous tasks benefit most**: On Transfer Liquid—where squeezing a dropper yields minimal visual change but strong tactile cues—TacForcing reaches 50% success, far ahead of pre-chunk tactile conditioning (FTP-1 at 6%) and separate reactive control (T-Rex at 31%). Strong gains also appear on Insert Hole (+7 pp over FTP-1) and the Wipe Board ablation (44% → 75%).
- **Unified streaming outperforms separate reactive controllers**: In the real world, the tactile-reactive T-Rex baseline ties FTP-1 at 51% average success, whereas TacForcing reaches 66%, ranking first on five real-world tasks and tying for first on Wipe Board (and ranking first or tied on five of six simulation tasks, trailing FTP-1 slightly only on Lift Can: 63% vs. 66%).

## Highlights & Insights
- **Quantitative motivation via visual-vs.-tactile representation drift**: Rather than arguing qualitatively that touch matters, measuring a two-order-of-magnitude divergence inside a single chunk (0.005 visual vs. 0.55 tactile cosine distance) directly justifies caching VLM vision context while refreshing tactile tokens at the block level.
- **Repurposing streaming flow schedules for closed-loop sensor feedback**: Instead of using position-dependent flow schedules solely for lower first-action latency, TacForcing turns retained intermediate action states into an in-network substrate for execution-time tactile refinement, dropping seamlessly into existing flow-based VLAs ($\pi_{0.5}$ and GR00T N1.7).
- **Zero-parameter temporal gating via EATA**: A single additive attention mask prevents temporal leakage to future blocks and aligns training with streaming inference; this gating pattern transfers naturally to other asynchronous, multi-rate sensor streams (such as wrist vision, proprioception, or force-torque feedback).

## Limitations & Future Work
- **Fixed block boundaries and static visual/proprioceptive conditioning**: As the authors note, the current design uses a fixed block size ($B=5$) and holds visual and proprioceptive context constant throughout the chunk. In high-speed or large-displacement motions where proprioception or wrist views also shift substantially within a horizon, adaptive block lengths and joint multi-modal scheduling will be necessary.
- **Missing wall-clock latency and hyperparameter sensitivity analysis**: Although caching the VLM context saves compute and real-world inference requires only $S=2$ Euler steps per block, the paper does not report millisecond-level inference latency, closed-loop control frequency, or sensitivity ablations over block size $B$ and integration steps $S$.
- **Dependence on pretrained tactile encoders and single-frame touch**: Both setups rely on FTP-1's pretrained tactile encoder and condition on a single instantaneous tactile frame per update; evaluating zero-shot transfer across heterogeneous tactile sensors or incorporating short tactile histories for slip anticipation remains open.

## Related Work & Insights
- **vs FTP-1**: FTP-1 unifies heterogeneous tactile inputs into shared tokens for a tactile-conditioned VLA, but conditions each chunk solely on pre-execution touch. TacForcing initializes its tactile encoder from FTP-1 yet moves tactile conditioning into execution time via streaming generation and EATA, improving average success from 59% to 65% in simulation and 51% to 66% in the real world.
- **vs RDP / T-Rex**: These tactile-reactive approaches pair a slow chunk-level policy with a dedicated high-frequency tactile controller, adding architectural and training overhead. TacForcing integrates execution-time tactile feedback directly inside a single flow-matching action expert, outperforming RDP in simulation (65% vs. 42%) and T-Rex in the real world (66% vs. 51%).
- **vs Diffusion Forcing / FASTER**: Prior streaming diffusion and flow methods use position-dependent noise or horizon-aware schedules primarily for autoregressive sequence generation or low-latency action emission. TacForcing couples block-wise flow scheduling with closed-loop execution-time tactile updates and introduces EATA to resolve temporal mismatch across jointly refined blocks.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Cleanly combines block-wise streaming flow matching with Execution-Aware Tactile Attention to eliminate separate reactive controllers.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Strong validation across 6 simulation tasks, 6 real-world tasks on two dexterous platforms, and focused ablations; adding runtime latency and $B$/$S$ sensitivity studies would make it complete.
- Writing Quality: ⭐⭐⭐⭐⭐ Grounded in quantitative motivation, restrained and clear equations, and tightly structured experimental reporting.
- Value: ⭐⭐⭐⭐⭐ Offers a practical, plug-and-play paradigm for bringing high-frequency execution-time feedback into flow-based VLAs for contact-rich manipulation.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Reactive Real-Time Flow Policies via Asynchronous Distribution Alignment](reactive_real-time_flow_policies_via_asynchronous_distribution_alignment.md)
- [\[ICLR 2027\] Capek 0.5: An Execution-Centric Vision-Language Model for Embodied Intelligence](capek_05_an_execution-centric_vision-language_model_for_embodied_intelligence.md)
- [\[ICLR 2027\] Brain-Conditioned Action Policies for Neural Motor Decoding](brain-conditioned_action_policies_for_neural_motor_decoding.md)
- [\[AAAI 2027\] CheckVLA: Execution-Time Verification with Action-Conditioned World Model for Long-Horizon Mobile Manipulation](../../AAAI2027/robotics/checkvla_execution-time_verification_with_action-conditioned_world_model_for_lon.md)
- [\[ICLR 2027\] OpenViTac: Learning and Benchmarking Visuo-Tactile Policies in a Unified Sim-and-Real Framework](openvitac_learning_and_benchmarking_visuo-tactile_policies_in_a_unified_sim-and-.md)

</div>

<!-- RELATED:END -->
