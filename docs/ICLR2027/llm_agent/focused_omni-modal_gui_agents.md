---
title: >-
  [Paper Note] Focused Omni-Modal GUI Agents
description: >-
  [ICLR 2027][LLM Agent][GUI Agents] FocusGUI dynamically prioritizes streaming omni-modal channels and injects a zero-initialized residual at the action boundary of a frozen backbone, raising Type Match by +33.2 points and Exact Match by 3.0x across four backbones.
tags:
  - ICLR 2027
  - LLM Agent
  - GUI Agents
  - Omni-Modal Perception
  - Parameter-Efficient Adaptation
date: 2026-12-19
content_hash: 11e56620dc8e1fae
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_agent/focused_omni-modal_gui_agents/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_agent/focused_omni-modal_gui_agents/) for clean math rendering, diagrams, and cross-venue search.

# Focused Omni-Modal GUI Agents

**Conference**: ICLR 2027  
**arXiv**: [2610.26203](https://arxiv.org/abs/2610.26203)  
**OpenReview**: [https://openreview.net/forum?id=LaOUMzqRa7](https://openreview.net/forum?id=LaOUMzqRa7)  
**Area**: LLM Agent  
**Keywords**: GUI Agents, Omni-Modal Perception, Step-Adaptive Prioritization, Sequential Distraction, Residual Adapter  
**Web**: [https://en.papernotes.org/ICLR2027/llm_agent/focused_omni-modal_gui_agents/](https://en.papernotes.org/ICLR2027/llm_agent/focused_omni-modal_gui_agents/)  

## TL;DR
To prevent compounding trajectory drift in multi-step omni-modal GUI interaction, this paper introduces FocusGUI, a lightweight zero-initialized residual adapter that dynamically prioritizes multimodal channels at each step without altering frozen backbone weights or pruning inputs, boosting average Type Match by +33.2 points and Exact Match by 3.0x across four omni-modal backbones.

## Background & Motivation
Modern omni-modal foundation models such as Qwen2.5-Omni, VITA-1.5, and MiniCPM-o 4.5 enable GUI agents to operate over live streams of screenshots, video, audio, interaction history, and device states rather than isolated static screens. The default paradigm feeds the entire multimodal context uniformly into the decoder at every step and expects the model to infer what matters while generating the next action. Yet systematic modality ablations on Qwen2.5-Omni reveal that relevance in streaming GUI tasks is both transient across steps and sparse within each step: the dominant modality changes across 45.3% of adjacent steps, 94.0% of episodes experience at least one switch, and 90.1% of steps contain at least one interfering modality whose removal increases ground-truth action likelihood; even on screen, the target widget occupies a median of only 0.87% of the display while video changes by a median of 7.41% per step. Because every executed action modifies the environment and re-enters future observations and histories, per-step misreads snowball into irreversible trajectory drift, a failure mode the paper terms Sequential Distraction.

Existing GUI perception enhancements—such as DRS-GUI, OmniParser, and RegionFocus—try to fight clutter through input subtraction by cropping, zooming, or parsing screenshots into candidate regions. In omni-modal streaming environments, giving the model less input backfires for two structural reasons. First, the decisive cue can originate from audio, video dynamics, or device state, channels that spatial screen cropping cannot reach at all. Second, even when the clue is visual, discarding the surrounding screen removes contextual anchors needed to ground exact coordinates and text arguments, which leaves action-type accuracy nearly unchanged while sharply degrading exact match and episode progress.

The bottleneck is therefore not that the decoder receives too much information, but that it lacks step-specific guidance on how to read that information. The paper formalizes this requirement as Focused Perception: a step-adaptive, action-sufficient, and non-intrusive representation. **Core idea: leave the frozen omni-modal backbone and its full observation pathway untouched, expose the observation as separable perceptual channels scored dynamically against a step-specific global reference, compress the prioritized evidence into a compact focus latent, and inject it as a zero-initialized additive residual at the prompt positions immediately preceding action generation—trained solely from next-action supervision.**

## Method

### Overall Architecture
At interaction step $t$, the agent observes an omni-modal state containing the user goal, current execution screenshot, video stream, audio stream, interaction history, and device state, and autoregressively emits a structured JSON action specifying both the action primitive and its coordinate or text arguments. FocusGUI leaves the frozen backbone's original encoding and decoding pathway intact so every pixel, coordinate cue, and transcript remains accessible to the decoder. Along a lightweight auxiliary branch, it decomposes the observation into comparable perceptual channels, scores them against a global decision reference recomputed at each step, compresses the weighted summary into a compact focus latent, and adds it as a zero-initialized residual to the $K$ prompt embeddings immediately preceding the action boundary.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Omni-Modal Observation<br/>Goal/Screen/Video/Audio/History/State"] --> B["Frozen Backbone Encoding<br/>Preserve Full Prompt Embeddings"]
    B --> C["Channel Decomposition<br/>Project Modalities & Spatial/Global Features"]
    C --> D["Step-Adaptive Prioritization<br/>Score Channels Against Global Reference"]
    D --> E["Action-Sufficient Projection<br/>Compress into Compact Focus Latent"]
    E --> F["Zero-Initialized Residual Alignment<br/>Add to Last K Boundary Positions"]
    B --> F
    F --> G["Frozen Decoder Generates Action"]
```

### Key Designs

**1. Channel Decomposition: exposing separable evidence sources from a fused observation**

Priority weights cannot be assigned inside an already fused multimodal representation. FocusGUI first extracts separable perceptual channels from the frozen backbone's encoding stage, covering individual modalities alongside the backbone's integrated hidden state and a dedicated spatial screen channel. Because raw features from audio, video, text, and spatial grids follow distinct statistics and dimensions, each channel passes through its own linear projector into a shared 128-dimensional space, making heterogeneous sources directly comparable without erasing their native properties.

**2. Step-Adaptive Prioritization: reweighting channels dynamically at every interaction step**

Whether a channel matters depends on the surrounding task state rather than its content in isolation. FocusGUI derives a step-specific decision reference $q_t$ by projecting the integrated hidden state of the full observation, then scores each channel embedding $e_t^{(m)}$ augmented with a learned channel-identity embedding $r_m$ against $q_t$ via additive attention and temperature-scaled softmax:

$$s_t^{(m)} = v^\top \tanh\!\left(W_e(e_t^{(m)} + r_m) + W_q q_t\right), \qquad \alpha_t^{(m)} = \frac{\exp(s_t^{(m)}/\tau)}{\sum_{j\in\mathcal{M}}\exp(s_t^{(j)}/\tau)}$$

The resulting priorities $\alpha_t^{(m)}$ produce the weighted evidence summary $c_t = \sum_m \alpha_t^{(m)} e_t^{(m)}$. Crucially, this scoring carries no recurrent state across steps: since trajectory drift compounds one step at a time via environment feedback, recomputing priorities from scratch at each step removes interference before it can accumulate.

**3. Action-Sufficient Projection: constraining the auxiliary signal to a compact bottleneck**

Rather than passing the full 128-dimensional channel summary directly into the decoder, FocusGUI compresses $c_t$ into a lower-dimensional focus latent $z_t \in \mathbb{R}^{64}$. This bottleneck is deliberate and reflects a clean division of labor: because the unmodified backbone pathway already preserves every visual detail, coordinate anchor, and audio transcript, $z_t$ never has to reconstruct the observation or store execution arguments. Its sole job is to serve as a low-dimensional control signal that conditions how the frozen decoder reads the intact context.

**4. Zero-Initialized Residual Alignment: rerouting decoder attention without overwriting context**

To deliver $z_t$ directly in the frozen decoder's native embedding space without adding a new prediction head or changing the vocabulary, FocusGUI expands $z_t$ into $K=4$ residual vectors and adds them (scaled by $\gamma=1.0$) to the $K$ prompt embeddings immediately preceding the action boundary $b_t$, denoted $J_t = \{b_t - K, \dots, b_t - 1\}$:

$$R_t = \operatorname{Reshape}(W_p z_t + b_p) \in \mathbb{R}^{K \times d_{\mathrm{model}}}, \qquad \widetilde{E}_{t, J_t} = E_{t, J_t} + \gamma R_t$$

Initializing $W_p$ and $b_p$ to zero guarantees that training begins from the exact behavior of the frozen backbone. Theoretical analysis in Appendix G explains why additive injection is essential: the value pathway (V) shifts logits to select the action primitive, whereas from layer 2 onward, query steering in the attention pathway (A) reallocates attention over untouched evidence positions ($i < b_t - K$) to ground coordinates and text arguments. Overwriting $E_{t, J_t}$ instead of adding to it destroys the most recent, heavily attended context slots and sharply hurts argument grounding.

### Loss & Training
FocusGUI requires no modality-relevance annotations and trains all adapter parameters $\phi$ end to end solely from teacher-forced negative log-likelihood on the next executable action:

$$\mathcal{L}_{\mathrm{act}}(\phi) = -\frac{1}{|\mathcal{D}_{\mathrm{tr}}|}\sum_{t\in\mathcal{D}_{\mathrm{tr}}}\frac{1}{L_t}\sum_{k=1}^{L_t}\log p_{\Theta_0,\phi}\!\left(y_{t,k}\mid y_{t,<k}, O_t\right)$$

The loss is computed exclusively over assistant action JSON tokens while masking all system and user tokens. Gradients flow through the frozen decoder to $\phi$, leaving the encoder, decoder, and language-model head $\Theta_0$ completely frozen. On Qwen2.5-Omni, FocusGUI adds only 1.445M trainable parameters against 8.932B frozen Thinker parameters (0.0162%; 1.15M–1.45M across the four backbones). Training runs for up to 3 epochs (patience 2) on two NVIDIA L20 GPUs using AdamW with learning rate $2\times 10^{-4}$, weight decay $10^{-3}$, dropout 0.05, and gradient clipping 1.0; inference uses greedy decoding (beam size 1).

## Key Experimental Results

### Main Results
Evaluations are conducted on OmniGUI across 29 smartphone applications, comprising 708 episodes and 2,572 action steps (episode-disjoint train/val/test split of 1,807 / 257 / 508 steps) spanning five categories: Localization, Semantic, Cross-modal, Temporal, and Instant. Metrics are Type Match (TM), Exact Match (EM, verifying bounding-box coordinates and text), and episode-level Goal Progress (GP). The table below summarizes overall performance across four frozen backbones against representative visual-refinement baselines and GUI-Actor (a trained action head on the same split):

| Backbone | Method | Overall TM (%) | Overall EM (%) | Overall GP (%) | Temporal EM (%) |
|----------|--------|----------------|----------------|----------------|-----------------|
| Qwen2.5-Omni | Frozen Backbone | 49.61 | 12.60 | 5.50 | 12.10 |
| Qwen2.5-Omni | +RegionFocus | 48.23 | 7.68 | 4.07 | 11.29 |
| Qwen2.5-Omni | +GUI-Actor | 50.20 | 13.78 | 5.54 | 12.90 |
| Qwen2.5-Omni | **+FocusGUI** | **71.65** | **40.16** | **17.49** | **46.77** |
| VITA-1.5 | Frozen Backbone | 13.98 | 9.65 | 6.09 | 9.68 |
| VITA-1.5 | +OmniParser | 17.13 | 7.48 | 3.82 | 12.10 |
| VITA-1.5 | +GUI-Actor | 14.57 | 11.02 | 5.39 | 11.29 |
| VITA-1.5 | **+FocusGUI** | **58.66** | **26.38** | **6.84** | **30.65** |
| MiniCPM-o-4.5 | Frozen Backbone | 36.02 | 13.58 | 7.55 | 12.90 |
| MiniCPM-o-4.5 | +OmniParser | 37.20 | 12.40 | 6.43 | 16.94 |
| MiniCPM-o-4.5 | +GUI-Actor | 36.61 | 14.17 | 7.64 | 12.10 |
| MiniCPM-o-4.5 | **+FocusGUI** | **67.72** | **41.54** | **16.76** | **41.13** |
| Baichuan-Omni-1.5 | Frozen Backbone | 24.41 | 8.86 | 4.32 | 10.48 |
| Baichuan-Omni-1.5 | +OmniParser | 32.09 | 6.10 | 2.21 | 8.06 |
| Baichuan-Omni-1.5 | +GUI-Actor | 31.10 | 11.02 | 5.35 | 12.10 |
| Baichuan-Omni-1.5 | **+FocusGUI** | **58.86** | **25.98** | **8.73** | **31.45** |

Averaged across all four backbones, FocusGUI raises TM from 31.0% to 64.2% (+33.2), EM from 11.2% to 33.5% (+22.3, 3.0x), and GP by +6.6 points over direct frozen inference, while outperforming the strongest baseline per backbone by +30.1 TM, +23.6 EM, and +8.0 GP and achieving the best TM and EM in all 24 backbone-category cells.

### Ablation Study
Component ablation on Qwen2.5-Omni (CD: channel decomposition, SP: step-adaptive prioritization, AP: action-sufficient projection, RA: additive residual alignment; removing RA substitutes the prompt embeddings instead of adding a residual):

| Config | Overall TM (%) | Overall EM (%) | Overall GP (%) | Temporal GP (%) | Note |
|--------|----------------|----------------|----------------|-----------------|------|
| Frozen backbone | 49.61 | 12.60 | 5.50 | 7.40 | base model |
| AP + RA only (w/o CD, SP) | 66.26 | 35.00 | 12.20 | 20.00 | no channel split or weighting; GP -5.29 |
| CD + AP + RA (w/o SP) | 67.38 | 37.78 | 11.56 | 18.02 | uniform channel pooling; largest GP drop (-5.93) |
| CD + SP + RA (w/o AP) | 71.14 | 38.75 | 16.11 | 27.50 | no 64-d compression; Overall GP -1.38 |
| CD + SP + AP (w/o RA) | 70.45 | 34.86 | 12.11 | 10.73 | embedding substitution; EM -5.30, GP -5.38 |
| **Full FocusGUI** | **71.65** | **40.16** | **17.49** | **26.35** | full model |

### Key Findings
- **Spatial screen refinement backfires in omni-modal interaction**: Across all four backbones, DRS-GUI, OmniParser, and RegionFocus are nearly neutral on TM (+0.9 points on average) yet reduce EM by 28% and GP by 35% relatively in 12 out of 12 cases. Cropping makes the action type slightly more salient while stripping away contextual anchors required for coordinate/text grounding and completely missing audio, video, and device-state cues.
- **Components disproportionately protect episode-level stability (GP)**: Removing any single module costs at most 7.5% of TM relatively, but up to 33.9% of GP—led by removing step-adaptive prioritization (-5.93 GP) and replacing additive residuals with substitution (-5.30 EM, -5.38 GP). A parameter-matched control in Appendix C.3 (1.445M static channel concatenation vs. dynamic prioritization) confirms that the gain stems from per-step scoring (+3.54 EM, +3.44 GP) rather than added parameter capacity.
- **Margins widen with interaction depth, validating Sequential Distraction**: On Qwen2.5-Omni, frozen TM halves from 64.79 at step 0 to 32.79 at step 3+, whereas FocusGUI retains 86.8% of its initial TM and improves EM from 38.73 to 46.72 (reaching 39.39 EM vs. 0.00 for the frozen model on Temporal tasks at depth 3+). On Instant tasks, both models are statistically indistinguishable at steps 0–1 when little history exists, before FocusGUI pulls ahead by +28.57 and +46.67 TM at depths 2 and 3+, serving as a clean negative control.
- **Unsupervised phase-dependent reweighting and flat hyperparameter sensitivity**: Without modality labels, learned priorities shift interaction state from 30.9% at opening steps down to 7.7% at closing steps, while audio and video rise from 13.4%/11.3% to 18.8%/18.3%; screen channels remain below the 14.3% uniform share throughout (10.9%–12.8%). Sensitivity sweeps show flat performance across $K\in\{1,4,8,16\}$, a capacity bottleneck at $d_z=32$ (-6.9 EM), and stable performance from $d_z=64$ onward without per-backbone tuning.

## Highlights & Insights
- **Changing how the decoder reads instead of pruning what it sees**: Rather than cropping visual inputs and risking irreversible loss of coordinate context or non-visual cues, FocusGUI preserves the entire multimodal pathway and uses a tiny additive residual at the action boundary to reallocate decoder attention.
- **Tight empirical-to-theoretical validation chain**: The paper connects its diagnosis of Sequential Distraction to modality-ablation statistics (45.3% dominant-modality switches, 90.1% interfering steps), depth-binned accuracy curves, an Instant-task negative control, a parameter-matched concatenation control, and a two-pathway attention-gradient derivation in Appendix G.
- **Highly transferable adapter recipe for frozen multimodal agents**: Requiring only 0.0162% trainable parameters and pure action supervision, this zero-initialized boundary-residual pattern can transfer directly to long-horizon robotics, multi-sensor embodied control, or real-time audio-visual assistants facing transient cross-modal relevance.

## Limitations & Future Work
- **Reactive rather than anticipatory prioritization**: As acknowledged by the authors, channel priorities are computed solely from the current observation without anticipating which modality will become critical in upcoming steps; adding predictive signals could curb trajectory drift even earlier.
- **Evaluation confined to a single smartphone offline benchmark**: Experiments cover 708 smartphone trajectories on OmniGUI; verifying robustness on longer-horizon, high-resolution desktop computer-use benchmarks and live closed-loop environments where execution errors actually alter the OS state remains open.
- **Backbone-dependent grounding ceiling and per-backbone adapters**: While FocusGUI narrows the cross-backbone TM spread from 35.6 to 13.0 points, EM and GP on weaker backbones (VITA-1.5, Baichuan-Omni-1.5) still trail stronger models, and each backbone family requires training its own adapter.

## Related Work & Insights
- **vs DRS-GUI / OmniParser / RegionFocus**: These training-free visual refinement methods crop, zoom, or parse screenshots at inference time; FocusGUI leaves inputs intact and extends selectivity from 2D screen regions to all modalities and interaction steps, preserving grounding context while accessing audio, video, and device state.
- **vs GUI-Actor**: GUI-Actor also freezes the backbone and trains a lightweight action head on the same split, but operates over visual tokens without step-adaptive multimodal prioritization; FocusGUI outperforms it by ~30 TM points on average across four backbones with comparable parameter overhead.
- **vs Observation-side streaming interfaces (e.g., gated keyframes & audio narration)**: Those approaches restructure external input streams before they reach the model, whereas FocusGUI solves the complementary internal problem of steering how a frozen omni-modal decoder reads complete observations.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Pinpoints Sequential Distraction in omni-modal GUI agents and replaces destructive input cropping with a clean zero-initialized boundary residual.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Strong coverage across four backbones, five categories, depth analyses, parameter-matched controls, and theoretical analysis; live closed-loop desktop evaluation would further strengthen it.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp, cohesive narrative linking empirical diagnosis, architectural choices, negative controls, and gradient analysis.
- Value: ⭐⭐⭐⭐☆ Offers a practical, plug-and-play paradigm for adapting frozen omni-modal foundation models to sequential agentic tasks at negligible parameter cost.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] LongPuzzleBench: Evaluating GUI Agents on Long-Horizon Visual Puzzles](longpuzzlebench_evaluating_gui_agents_on_long-horizon_visual_puzzles.md)
- [\[NeurIPS 2026\] BioXArena: Benchmarking LLM Agents on Multi-Modal Biomedical Machine Learning Tasks](../../NeurIPS2026/llm_agent/bioxarena_benchmarking_llm_agents_on_multi-modal_biomedical_machine_learning_tas.md)
- [\[AAAI 2027\] Benchmarking Living-Screen-Native GUI Agents on Short-Video Platforms](../../AAAI2027/llm_agent/benchmarking_living-screen-native_gui_agents_on_short-video_platforms.md)
- [\[ACL 2025\] GUI Agents: A Survey](../../ACL2025/llm_agent/gui_agents_a_survey.md)
- [\[EMNLP 2026\] GUI-PRA: Process Reward Agents for GUI Tasks](../../EMNLP2026/llm_agent/gui_pra_process_reward_agents_for_gui_tasks.md)

</div>

<!-- RELATED:END -->
