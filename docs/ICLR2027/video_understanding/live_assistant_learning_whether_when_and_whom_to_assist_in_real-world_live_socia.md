---
title: >-
  [Paper Note] Live Assistant: Learning Whether, When, and Whom to Assist in Real-World Live Social Streams
description: >-
  [ICLR 2027][Video Understanding][Streaming Video Understanding] LiveAssistant formulates livestream assistance as mixed-initiative multi-party decision making over native audio-video and social signals, achieving 71.14% state accuracy and 72.67% recipient routing via MA-MSFT and SM-GSPO.
tags:
  - ICLR 2027
  - Video Understanding
  - Streaming Video Understanding
  - Livestream Assistant
  - Mixed-Initiative Decision Making
  - Multi-Turn Reinforcement Learning
date: 2026-12-19
content_hash: a8c2f9a099712fcd
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/video_understanding/live_assistant_learning_whether_when_and_whom_to_assist_in_real-world_live_socia/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/video_understanding/live_assistant_learning_whether_when_and_whom_to_assist_in_real-world_live_socia/) for clean math rendering, diagrams, and cross-venue search.

# Live Assistant: Learning Whether, When, and Whom to Assist in Real-World Live Social Streams

**Conference**: ICLR 2027  
**arXiv**: [2609.27303](https://arxiv.org/abs/2609.27303)  
**OpenReview**: [https://openreview.net/forum?id=LmDEPsjxJH](https://openreview.net/forum?id=LmDEPsjxJH)  
**Area**: Video Understanding  
**Keywords**: streaming video understanding, livestream assistant, mixed-initiative decision making, multimodal LLM, multi-turn reinforcement learning  
**Web**: [https://en.papernotes.org/ICLR2027/video_understanding/live_assistant_learning_whether_when_and_whom_to_assist_in_real-world_live_socia/](https://en.papernotes.org/ICLR2027/video_understanding/live_assistant_learning_whether_when_and_whom_to_assist_in_real-world_live_socia/)  

## TL;DR
LiveAssistant formulates real-world livestream assistance as a mixed-initiative, role-conditioned decision problem over native audio, video, comments, gifts, and room metadata, using Marker-Aware Multiturn SFT (MA-MSFT) and Streaming Multiturn GSPO (SM-GSPO) to jointly decide whether, when, whom, and what to communicate, reaching 71.14% State All, 72.67% Recipient All, and 58.41% Task accuracy on a newly constructed real-world benchmark.

## Background & Motivation
Recent streaming video understanding models such as VideoLLM-online, Dispider, LiveStar, and MMDuet2 have made strong progress on causal perception, online question answering, and response timing. However, a live social stream is fundamentally different from a passive video feed: native audio and visual content co-evolve with viewer comments, gifts, audience dynamics, and room state, while serving participants with distinct information needs. Viewers look for timely explanations or answers to recurring questions, whereas hosts need operational cues about audience confusion, pacing, or emerging demand. Existing streaming video models assume a single addressee and rely on external queries or triggers, while prior livestream systems (e.g., LiveBot, LiViBench, Click-to-Ask, VideoModerator) address isolated subtasks such as comment generation, passive QA, or moderation without unifying social signals and multi-party initiative into one sequential policy.

Training a single proactive assistant for real livestreams surfaces three coupled challenges. First, supervision requires causally aligned trajectories pairing native audio-visual streams and synchronized platform events with per-interval decisions rather than isolated QA pairs. Second, target sequences are heavily length-asymmetric: the short structural markers that govern system behavior (state, recipient, task) account for only a handful of tokens compared to free-form message bodies, so standard token-averaged cross-entropy starves these decisive markers of gradient signal. Third, deployment introduces severe exposure bias: every action emitted by the assistant becomes part of the causal history for future turns, meaning an early state or memory error compounds across the stream if the policy is trained only on teacher-forced reference histories.

This paper addresses these gaps through a unified autoregressive decision protocol paired with a two-stage optimization pipeline that first strengthens sparse structural supervision and then trains on self-generated streaming trajectories. **Core idea: model livestream assistance as one autoregressive policy that observes 10-second chunks of native audio-video and synchronized social signals to choose between observing (`OBS`), updating private semantic memory (`MEM`), or sending role-conditioned responses (`ANS`) to viewers or the host, optimized via marker-aware supervised fine-tuning with a restricted state focal loss (MA-MSFT) followed by on-policy multi-turn RL with scoped turn-level and trajectory-level credit assignment (SM-GSPO).**

## Method

### Overall Architecture
LiveAssistant slices continuous livestreams into chronological 10-second decision intervals, each containing native video, native audio, and timestamped textualized social signals (comments, gifts, viewer dynamics, and room metadata). Instantiated on the thinker component of Qwen3-Omni-30B-A3B, a single autoregressive policy ingests the temporally ordered media tokens, social events, and prior assistant actions to emit one of three structured actions: `OBS` (stay silent), `MEM` (write a private semantic memory note), or `ANS` (deliver one or more grounded messages tagged with a `viewer` or `host` recipient and a task label). The pipeline comprises a livestream trajectory data engine, two-stage optimization (MA-MSFT followed by SM-GSPO), and a bounded streaming cache at inference time that retains full-resolution perception for the most recent 12 turns while relying on `MEM` and prior text for long-horizon continuity.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Native A/V + Social Signals<br/>10-second streaming chunks"] --> B["Livestream Trajectory Engine<br/>alignment + annotation + review"]
    B --> C["MA-MSFT<br/>marker weighting + restricted state focal loss"]
    C --> D["SM-GSPO<br/>on-policy rollouts + turn & trajectory credit"]
    D --> E["Bounded Long-Stream Cache<br/>12 recent A/V turns + MEM continuity"]
    E -->|observe / memorize / respond| F["OBS / MEM / ANS<br/>(Viewer or Host)"]
```

### Key Designs

**1. Livestream Trajectory Engine: converting raw replays and platform logs into causal decision trajectories**

Because real-world livestream platforms log audio-visual streams and social interactions asynchronously, off-the-shelf datasets lack interval-aligned supervision for mixed-initiative actions. The data engine reconstructs continuous recorded livestreams, partitions them into 10-second decision windows, and synchronizes native audio and video with comments, gifts, viewer dynamics, and room metadata. Given only the causal prefix up to each interval, Gemini 3.1 Pro generates structured `OBS`, `MEM`, or `ANS` targets, which then undergo automated validation and human review to enforce temporal consistency, valid recipient-task pairs, and groundedness. Critically, rooms are partitioned strictly at the room level before slicing contiguous training windows so that no livestream session leaks across training and evaluation splits.

**2. Marker-Aware Multiturn SFT (MA-MSFT): amplifying supervision on sparse structural decisions**

In the serialized action format, an `OBS` turn may contain a single supervised token whereas `MEM` and `ANS` turns contain many free-form content tokens. Standard token-averaged cross-entropy therefore allocates most gradient signal to phrasing rather than the short protocol markers that decide whether to act, whom to address, and which task to execute. MA-MSFT counters this imbalance with two complementary terms. First, it applies marker-aware weights to the full-vocabulary negative log-likelihood so that state, recipient, and task tokens receive higher supervision while preserving open-vocabulary generation. Second, because full-vocabulary softmax still forces state tokens to compete against the entire lexicon, MA-MSFT extracts a restricted three-way distribution over `{OBS, MEM, ANS}` from the same logits and applies a class-weighted focal loss:

$$\mathcal{L}_{\mathrm{state}} = -\frac{\sum_{t=1}^{T}\beta_{z_t}\operatorname{sg}\!\left[(1-\pi^{\mathcal{S}}_{\theta}(z_t \mid h_t))^{\gamma}\right]\log \pi^{\mathcal{S}}_{\theta}(z_t \mid h_t)}{\sum_{t=1}^{T}\beta_{z_t}}$$

Here $\pi^{\mathcal{S}}_{\theta}$ denotes the softmax normalized solely over the three decision states, $\beta_{z_t}$ compensates for state frequency imbalance, $\gamma$ focuses optimization on ambiguous boundary turns, and $\operatorname{sg}$ stops gradients from flowing through the focal weight. Combining both terms as $\mathcal{L}_{\mathrm{MA\text{-}MSFT}} = \mathcal{L}_{\mathrm{vocab}} + \alpha \mathcal{L}_{\mathrm{state}}$ establishes a reliable structured policy prior to reinforcement learning.

**3. Streaming Multiturn GSPO (SM-GSPO): dual-granularity credit assignment on self-generated rollouts**

Teacher-forced SFT exposes the model only to reference action histories, leaving it vulnerable to compounding errors at deployment when its own past `OBS`, `MEM`, or `ANS` outputs condition subsequent turns. SM-GSPO closes this train-test gap by synchronizing a resident rollout model at every training step to sample groups of $G=5$ complete multi-turn trajectories directly on live stream windows, where each turn conditions solely on incoming stream chunks and the model's own prior actions.

Each turn earns a structural reward covering format, state, recipient, task, and message-count accuracy; on correctly predicted `ANS` turns, a Qwen3-VL judge additionally scores semantic content quality in $[0,1]$, combined with a state-shaping term and format gate into the turn reward. Summing structural rewards across all turns in a rollout yields the trajectory reward. Both turn and trajectory rewards are standardized within each rollout group to obtain turn advantages $A_{g,t}$ and trajectory advantages $A_g$. During optimization, $A_{g,t}$ is scoped strictly to the assistant tokens generated at turn $t$ using the turn-level sequence importance ratio $\rho_{g,t}$, while $A_g$ is applied across all assistant tokens in rollout $g$ with the trajectory ratio $\rho_g$:

$$\mathcal{L}_{\mathrm{SM\text{-}GSPO}} = \frac{1}{\sum_g T_g}\sum_{g,t}\ell(\rho_{g,t}, A_{g,t}) + \frac{1}{G}\sum_g \ell(\rho_g, A_g)$$

Pairing local turn-level feedback with global trajectory-level credit ensures that the policy sharpens per-turn activation and routing while still valuing delayed-payoff actions such as writing `MEM` updates that support later turns.

**4. Bounded Long-Stream Cache: separating dense recent perception from compressed long-term memory**

Unbounded KV caches are impractical for hour-long livestreams. During inference, LiveAssistant maintains a streaming cache that always preserves the persistent system instruction alongside the most recent 12 turns (two minutes) at full audio-visual resolution. Older audio and visual states are evicted, while compact `MEM` notes and textualized prior actions remain in context to sustain semantic continuity across long horizons.

### Loss & Training
LiveAssistant is initialized from the thinker component of Qwen3-Omni-30B-A3B. Stage 1 (MA-MSFT) performs full-parameter optimization on 115 livestream rooms (contiguous 5-to-12-turn windows) for 3 epochs with a global batch size of 512, peak learning rate $1\times 10^{-5}$, and a 32,768-token context window. Stage 2 (SM-GSPO) initializes from the MA-MSFT checkpoint and trains on 8 disjoint rooms with group size $G=5$, 12-turn rollouts, 2 optimizer updates per rollout batch, learning rate $1\times 10^{-7}$, and sampling temperature 0.5. Benchmark evaluation uses greedy decoding with a maximum of 64 generated tokens per turn under strictly causal stream prefixes.

## Key Experimental Results
The evaluation benchmark comprises 14 held-out rooms spanning 275 continuous clips and 13,812 unique 10-second chunks (38.4 hours) across 9 content categories and 7 language groups, with 625,119 comments and 19,217 gifts. The optimization corpus covers 123 rooms (115 for MA-MSFT, 8 for SM-GSPO), totaling 320.8 hours and over 4.12M comments. Metrics include overall state accuracy (`State All`), per-state recall (`OBS`, `MEM`, `ANS`), recipient routing accuracy (`Recipient All`, `Viewer`, `Host`), end-to-end task accuracy (`Task`, which awards zero credit when the state is wrong), and judge-scored semantic quality (`Sem.`).

### Main Results

| Method | Input | State All | OBS | MEM | ANS | Recipient All | Viewer | Host | Task | Sem. |
|--------|-------|-----------|-----|-----|-----|---------------|--------|------|------|------|
| Dispider | V | 46.51 | NA | NA | NA | NA | NA | NA | NA | NA |
| LiveStarPro | V | 42.85 | NA | NA | NA | NA | NA | NA | NA | NA |
| LiveCC | V | 27.06 | NA | NA | NA | NA | NA | NA | NA | NA |
| StreamingVLM | V | 2.17 | NA | NA | NA | NA | NA | NA | NA | NA |
| MMDuet2 | V | 0.82 | NA | NA | NA | NA | NA | NA | NA | NA |
| Qwen3-VL-4B | V+C+G | 42.17 | 32.42 | 23.48 | 79.06 | 66.87 | 75.86 | 11.45 | 41.94 | NA |
| Qwen3-VL-8B | V+C+G | 52.51 | 49.09 | 33.39 | 78.05 | 50.34 | 52.61 | 36.35 | 38.24 | NA |
| Qwen3.5-9B | V+C+G | 43.22 | 25.71 | 28.69 | 90.44 | 68.33 | 74.43 | 30.72 | 46.43 | NA |
| Qwen3.5-27B | V+C+G | 43.30 | 23.79 | 35.07 | 87.92 | 71.05 | 76.48 | 37.55 | 40.12 | NA |
| Qwen3-Omni-30B-A3B | A+V+C+G | 32.59 | 14.11 | 3.73 | 96.12 | 48.65 | 47.76 | 54.05 | 49.23 | NA |
| InternVL3.5-8B | V+C+G | 58.05 | 78.50 | 27.00 | 51.02 | 29.21 | 29.30 | 28.66 | 27.34 | NA |
| InternVL3.5-14B | V+C+G | 33.13 | 16.92 | 3.44 | 93.09 | 49.36 | 49.33 | 49.50 | 30.51 | NA |
| **LiveAssistant** | **A+V+C+G** | **71.14** | **78.84** | **48.20** | **79.26** | **72.67** | **75.57** | **56.71** | **58.41** | **81.78** |

(Note: A = native audio, V = video, C = comments, G = gifts; native streaming video models are evaluated only on `State All` via fields supported by their released protocols.)

### Ablation Study

| Training Strategy | State All | MEM | Recipient All | Task | Note |
|-------------------|-----------|-----|---------------|------|------|
| Ordinary multiturn SFT | 69.36 | 35.99 | 63.54 | 51.12 | standard multiturn SFT baseline |
| MA-MSFT | 70.05 | 36.50 | 66.42 | 52.55 | marker weighting + state focal loss (+2.88% Recipient All) |
| MA-MSFT + turn level GSPO | 69.98 | 28.52 | 68.81 | 54.46 | turn-only RL lifts routing/task but drops MEM by 7.98% |
| **MA-MSFT + SM-GSPO** | **71.14** | **48.20** | **72.67** | **58.41** | adding trajectory credit boosts MEM by +19.68%, best overall |

### Key Findings
- **Trajectory-level credit is essential for learning private memory updates**: Comparing the last two rows of the ablation table, turn-level GSPO alone improves Recipient All (66.42 → 68.81) and Task (52.55 → 54.46) but causes `MEM` recall to plummet from 36.50% to 28.52%. Because writing a private memory note carries no immediate external content reward, myopic turn-only RL discourages `MEM`; adding trajectory-level credit in SM-GSPO lifts `MEM` recall to 48.20% and achieves the best score across all structured metrics.
- **General multimodal LLMs exhibit severe over-speaking and role bias**: Zero-shot prompted baselines—including the unadapted Qwen3-Omni-30B-A3B backbone and InternVL3.5-14B—over-trigger `ANS` (93%–96% recall) while failing to stay silent (`OBS` 14%–17%) or update memory (`MEM` ~3%), dragging overall State All down to ~33%. Most baselines also struggle on sparser host-directed actions (e.g., 11.45% Host accuracy for Qwen3-VL-4B), whereas LiveAssistant balances restraint (`OBS` 78.84%) with strong host routing (56.71%).
- **Native streaming video baselines do not transfer directly to social livestreams**: Video-only streaming models (Dispider, LiveStarPro, LiveCC, StreamingVLM, MMDuet2) lack native ingestion of comments, gifts, and room dynamics as well as multi-party routing protocols, peaking at 46.51% State All compared to LiveAssistant's 71.14%.

## Highlights & Insights
- **Unified action protocol for timing, memory, and multi-party routing**: Encoding silence (`OBS`), private memory (`MEM`), and role-conditioned responses (`ANS`) into one compact autoregressive grammar lets the same policy manage bounded-cache memory compression at inference time and receive targeted structural supervision during training.
- **Dual-level mitigation of length-asymmetric protocol tokens (MA-MSFT)**: Pairing full-vocabulary marker weighting with a restricted three-state softmax focal loss prevents rare control tokens from being drowned out by both long response bodies and large vocabulary denominators. This design transfers cleanly to other structured-control LLM settings such as tool-call routing or think-vs-act gating.
- **Empirical proof that turn-only RL suppresses latent memory actions**: The sharp `MEM` drop under turn-level GSPO—and its +19.68% recovery once trajectory-level credit is added—offers a clear design lesson for multi-turn RL in stateful agents where intermediate memory or planning steps pay off only several turns later.

## Limitations & Future Work
- **Author-acknowledged limitations**: The benchmark covers 9 categories and 7 languages, leaving cross-platform and unseen-domain generalization open. Host-directed interventions occur far less frequently than viewer-directed ones, making host routing data-limited (56.71% vs. 75.57%). Content evaluation relies on an automated Qwen3-VL judge, and fixed 10-second intervals constrain sub-second timing precision.
- **Additional methodological and experimental gaps**: Reference trajectories are distilled from Gemini 3.1 Pro before review, which may cap policy behavior to the teacher's decision style. Semantic content scores (`Sem.`) are marked `NA` for all general multimodal baselines in Table 3, preventing direct comparison of response usefulness. The experiments also omit modality ablations (e.g., removing comments or gifts), sliding-window size sensitivity (12 turns), and human blind evaluation.
- **Concrete next steps**: Replacing fixed 10-second windows with event-driven triggers (e.g., comment spikes or speech pauses), applying targeted augmentation for rare host cues, and evaluating end-to-end latency alongside human preference studies in live rooms are promising directions.

## Related Work & Insights
- **vs Native Streaming Video Models (Dispider / LiveStar / MMDuet2 / StreamingVLM)**: Prior streaming models focus on causal video perception, response timing, and bounded visual caches for a single user. LiveAssistant extends streaming decision making to multi-party social environments with endogenous comments, gifts, and room metadata, adding explicit recipient routing (`viewer` vs. `host`) and dual-granularity SM-GSPO.
- **vs Livestream-Specific Systems (LiViBench / Click-to-Ask / VideoModerator)**: Earlier livestream frameworks incorporate comments or platform signals for isolated tasks such as passive QA, viewer inquiry memory, or moderation. LiveAssistant unifies need discovery, intervention timing, addressee selection, and grounded generation into one end-to-end policy and benchmark.
- **vs Mixed-Initiative and Multi-Party Dialogue**: Classical work on interruption modeling and addressee recognition operates mainly on text or meeting audio. LiveAssistant instantiates this mixed-initiative decision vocabulary over high-throughput, asynchronous multimodal social streams.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Formulates real-world livestream assistance cleanly as mixed-initiative multi-party decision making over native A/V and social streams, with well-motivated MA-MSFT and SM-GSPO objectives.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Strong real-world multilingual benchmark and decisive training-stage ablations, though missing modality ablations, baseline semantic scores, and human evaluation.
- Writing Quality: ⭐⭐⭐⭐☆ Clear problem formalization, concise math, and well-structured presentation throughout.
- Value: ⭐⭐⭐⭐⭐ High practical and methodological value for proactive multimodal streaming agents and stateful multi-turn RL.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2025\] LiveStar: Live Streaming Assistant for Real-World Online Video Understanding](../../NeurIPS2025/video_understanding/livestar_live_streaming_assistant_for_real-world_online_video_understanding.md)
- [\[ICLR 2027\] CogniRoute: Learning to Route Social Evidence in Omni-Modal Models](cogniroute_learning_to_route_social_evidence_in_omni-modal_models.md)
- [\[ICLR 2027\] When Left Is Right? Camera-Motion Understanding beyond Screen](when_left_is_right_camera-motion_understanding_beyond_screen.md)
- [\[ICLR 2027\] SAM3RL: Memory Control via Reinforcement Learning for Visual Object Tracking](sam3rl_memory_control_via_reinforcement_learning_for_visual_object_tracking.md)
- [\[ICLR 2027\] OneStreamer: Unifying Perception, Memory, and Proactive Response in Streaming Video Interaction](onestreamer_unifying_perception_memory_and_proactive_response_in_streaming_video.md)

</div>

<!-- RELATED:END -->
