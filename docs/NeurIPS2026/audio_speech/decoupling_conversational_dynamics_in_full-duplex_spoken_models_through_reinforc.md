---
title: >-
  [Paper Note] Decoupling Conversational Dynamics in Full-Duplex Spoken Models through Reinforcement Learning
description: >-
  [NeurIPS 2026][Audio & Speech][Full-Duplex Spoken Dialogue] Decouples when to speak from what to say using dynamics-critical window sampling, Factorized Conversational Dynamics Reward (FCDR), and GRPO to resolve the intelligence-dynamics trade-off.
tags:
  - Audio & Speech
  - Audio & Speech
  - Full-Duplex Spoken Dialogue
  - Reinforcement Learning
  - Turn-Taking
date: 2026-10-27
content_hash: f09467b5fe5a73a4
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/audio_speech/decoupling_conversational_dynamics_in_full-duplex_spoken_models_through_reinforc/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/audio_speech/decoupling_conversational_dynamics_in_full-duplex_spoken_models_through_reinforc/) for clean math rendering, diagrams, and cross-venue search.

# Decoupling Conversational Dynamics in Full-Duplex Spoken Models through Reinforcement Learning

**Conference**: NeurIPS 2026  
**arXiv**: [2607.07148](https://arxiv.org/abs/2607.07148)  
**OpenReview**: [https://openreview.net/forum?id=Xv1Cz6907L](https://openreview.net/forum?id=Xv1Cz6907L)  
**Area**: Audio & Speech
**Keywords**: Full-Duplex Spoken Dialogue, Reinforcement Learning, Conversational Dynamics Decoupling, GRPO, Turn-Taking  
**Web**: [https://en.papernotes.org/NeurIPS2026/audio_speech/decoupling_conversational_dynamics_in_full-duplex_spoken_models_through_reinforc/](https://en.papernotes.org/NeurIPS2026/audio_speech/decoupling_conversational_dynamics_in_full-duplex_spoken_models_through_reinforc/)  

## TL;DR
To resolve the performance trade-off between interactive conversational dynamics and complex reasoning in full-duplex spoken dialogue models, this paper introduces DuplexPO, a reinforcement learning framework that decouples real-time floor-control decisions ("when to speak") from semantic content generation ("what to say") via window-level policy optimization.

## Background & Motivation
Full-duplex spoken dialogue models represent a major step toward natural human-computer interaction by allowing models to listen and speak concurrently. Unlike conventional half-duplex turn-taking architectures, full-duplex systems can process streaming user speech while generating responses, facilitating real-time behaviors such as low-latency responses, timely listener backchannels, and rapid yielding upon user barge-in. However, existing full-duplex models suffer from severe intelligence degradation: on benchmarks testing logical deduction, multi-step reasoning, and instruction following, full-duplex spoken models consistently fall far behind their half-duplex counterparts.

This apparent tension between interactive dynamics and intelligence is not an inherent architectural conflict, but rather the result of coupling semantic generation ("what to say") and temporal coordination ("when to speak") within a single supervised learning objective. From an autoregressive generation standpoint, rigorous reasoning requires stable, extended decoding trajectories with long-range context dependency. In contrast, full-duplex interaction forces the model to constantly process fragmented, rapidly shifting temporal context and output localized speaking/silence states, biasing representations toward short-range dynamics. Furthermore, supervised fine-tuning (SFT) for full-duplex behavior relies heavily on human conversational corpora such as Fisher, which are dominated by unstructured, non-goal-oriented casual chit-chat, causing severe distribution shift from helpful assistant tasks.

The key to overcoming this dilemma is realizing that conversational dynamics is essentially a real-time floor-control policy that does not require imitating entire chit-chat dialogs. By isolating policy updates to critical transition moments where timing decisions actually matter, a model can refine its interaction rhythm while leaving its semantic reasoning untouched. **The core idea is to decouple when to speak from what to say in full-duplex spoken models, extracting dynamics-critical temporal windows from multi-turn dialogues and optimizing real-time floor-control policies via Factorized Conversational Dynamics Reward (FCDR) under a GRPO objective, achieving fluid turn transitions and robust yielding without compromising reasoning and instruction following.**

## Method

### Overall Architecture
DuplexPO formulates conversational dynamics learning as frame-level policy optimization over streamed dialogue on a uniform temporal grid with frame step $\Delta = 0.08$ seconds (12.5 Hz). At each time frame, the policy predicts discrete interaction states (such as silence, turn initiation, speaking, or yielding) conditioned on the causal user audio context and historical decisions.

Rather than updating parameters across entire multi-turn conversations, the pipeline operates through three stages: first, sampling "Dynamics-Critical Windows" centered around annotated agent speaking events (turn transitions, backchannels, and user interruptions); second, generating multiple rollout trajectories within each window while keeping preceding history teacher-forced, and scoring them using the Factorized Conversational Dynamics Reward (FCDR); third, updating the policy using a Group Relative Policy Optimization (GRPO) objective normalized across rollouts with reference model KL divergence regularization.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Multi-turn Spoken Dialogue Stream<br/>Fisher / Seamless Corpora"] --> B["Dynamics-Critical Window Sampling<br/>Extract transition/backchannel/barge-in zones"]
    B --> C["Intra-Window Multi-Rollout Sampling<br/>Teacher-forced history frozen prior to window"]
    C --> D["Factorized Conversational Dynamics Reward (FCDR)<br/>Onset, backchannel, yielding, and regularization"]
    D --> E["Group Relative Policy Optimization (GRPO)<br/>Group-normalized advantage with KL penalty"]
    E --> F["Full-Duplex Policy Update & Streaming TTS<br/>Preserve reasoning while enhancing interaction"]
```

### Key Designs

**1. Dynamics-Critical Window Sampling: isolating timing decisions from full-conversation drift**

Turn transfers and listener feedback in human conversation are governed by localized prosodic and temporal cues near transition relevance places, rather than evidence distributed uniformly across dialogues. Optimizing RL across complete multi-turn exchanges introduces vast action spaces, diffuses temporal credit assignment, and forces the model to absorb casual dialogue artifacts that degrade instruction following.

DuplexPO isolates each event by extracting a localized window $W_i = (s_i, e_i, g_i, h_i, c_i)$. Given an annotated human speaking segment $[a_i, b_i)$ and its discretized frame span $[g_i, h_i) = [\lfloor a_i/\Delta \rfloor, \lfloor b_i/\Delta \rfloor)$, the sampling interval incorporates a lead time $L$ ($1.0$ s) and a buffer time $B$ ($2.0$ s), bounded to prevent cross-event overlap:
$$s_i = \max(e_{i-1}, \lfloor (a_i - L)/\Delta \rfloor), \quad e_i = \min(\lfloor (b_i + B)/\Delta \rfloor, \lfloor (a_{i+1} - L)/\Delta \rfloor, T)$$
All history preceding frame $s_i$ remains strictly teacher-forced. The policy explores actions only within $[s_i, e_i)$, restricting gradient updates strictly to the critical floor-control decisions.

**2. Factorized Conversational Dynamics Reward (FCDR): fine-grained event-level credit assignment**

Sequence-level or coarse dialogue preference rewards fail to provide the millisecond-level precision required to determine whether an agent spoke too early or delayed its surrender. FCDR dynamically activates modular, interpretable reward components according to event metadata $c_i$:
$$R_{\mathrm{FCD}}(W_i, \hat{\mathcal{S}}_i) = \lambda_{\mathrm{on}} m_{\mathrm{on}}^i R_{\mathrm{on}}^i + \lambda_{\mathrm{bc}} m_{\mathrm{bc}}^i R_{\mathrm{bc}}^i + \lambda_{\mathrm{off}} m_{\mathrm{off}}^i R_{\mathrm{off}}^i + \lambda_{\mathrm{reg}} R_{\mathrm{reg}}^i$$
where $\hat{\mathcal{S}}_i$ denotes the set of frames where the agent is active, $\hat{g}_i = \min \hat{\mathcal{S}}_i$ is the predicted onset, and $\tau_i = \Delta(\hat{g}_i - g_i)$ is onset latency error ($\tau_i < 0$ indicating premature interruption, $\tau_i > 0$ indicating sluggish latency).
- **Turn Initiation Reward $R_{\mathrm{on}}^i$**: Uses an asymmetric Gaussian penalty $\mathbb{I}[\hat{\mathcal{S}}_i \neq \emptyset] \exp\left(-\frac{\tau_i^2}{2\sigma_{\mathrm{on}}(\tau_i)^2}\right)$, applying a narrower tolerance to premature interruptions than delayed responses to reflect human perceptual asymmetry;
- **Backchanneling Reward $R_{\mathrm{bc}}^i$**: Evaluates short acknowledgments over reference interval $\mathcal{B}_i$, decaying exponentially with frame distance $d(t, \mathcal{B}_i)$ via $\mathbb{I}[\hat{\mathcal{S}}_i \neq \emptyset] \max_{t\in\hat{\mathcal{S}}_i}(\mathbb{I}[t\in\mathcal{B}_i] + \mathbb{I}[t\notin\mathcal{B}_i] e^{-\alpha d(t,\mathcal{B}_i)})$ to prevent feedback tokens from turning into floor-grabbing speech;
- **Yielding Reward $R_{\mathrm{off}}^i$**: Penalizes over-speaking duration $\ell_i$ beyond grace period $\ell^*$ when the user barges in: $-\mathrm{clip}\left(\frac{\max(0, \ell_i - \ell^*)}{H_{\mathrm{off}}}, 0, 1\right)$;
- **Pattern Regularization $R_{\mathrm{reg}}^i$**: Penalizes unwarranted starts, overlong backchannels, and missing target events.

**3. Group Relative Policy Optimization (GRPO): critic-free advantage normalization over continuations**

Pairwise preference optimization methods like DPO rely strictly on the highest- and lowest-scoring trajectories per window, throwing away intermediate rank information essential for continuous timing calibration. DuplexPO deploys GRPO, sampling $K=4$ candidate rollouts per window and computing normalized advantages directly within each group:
$$A_{i,k} = \mathrm{clip}\left(\frac{r_{i,k} - \mu_i}{\sigma_i + \epsilon}, -5, 5\right)$$
where $\mu_i$ and $\sigma_i$ are the empirical mean and standard deviation of rewards within the window group. Policy gradients are evaluated solely on sampled tokens inside the window, regularized by a KL divergence penalty ($\beta=0.2$) against the reference SFT model:
$$\mathcal{L}_{\mathrm{GRPO}} = \mathcal{L}_{\mathrm{policy}} + \beta \mathcal{L}_{\mathrm{KL}}$$
This group normalization eliminates the need for an external Critic network and exploits the entire reward spectrum, driving robust yielding and timely onset execution.

### Loss & Training
The underlying system uses Qwen2.5-7B-Instruct as its backbone LLM, integrated with a 600M-parameter Parakeet causal streaming audio encoder and 1024-dimensional modality adapter, paired with a CosyVoice 2 streaming flow-matching speech generator. Training follows four successive stages:
1. **Pre-training**: 530K hours of text-converted dual-stream synthetic dialogue for speech continuation;
2. **Supervised Fine-Tuning (SFT)**: 70K hours of instruction-following QA, real ASR-QA, and synthetic interruption data (enforcing an 8-token ~0.64s reaction delay to emit `<EOS>` upon interruption);
3. **DuplexPO RL Stage**: Freezes the speech encoder and optimizes the LLM over 24.6K Fisher and 43.1K Seamless dynamics windows using AdamW (peak LR $1\times 10^{-5}$, inverse-square-root schedule, 64 A800 GPUs);
4. **Speech Synthesis SFT**: Freezes all upstream components and fine-tunes the streaming TTS module.

## Key Experimental Results

### Main Results
Evaluation assesses conversational dynamics across Fisher, Seamless, and Full-Duplex-Bench v3 (FDB-v3, measuring real-world disfluencies and user re-entries), alongside general intelligence across 8 benchmarks (Llama Questions, WebQuestions, TriviaQA, SDQA, AlpacaEval, CommonEval, OpenBookQA, MMSU).

| Benchmark / Evaluation Split | Metric | DuplexPO (Ours) | SFT Baseline | SFT Dynamics | Moshi (Open-Source) | Analysis |
|------------------------------|--------|-----------------|--------------|--------------|---------------------|----------|
| **Fisher Turn-Taking** | Onset MAE (s) ↓ | **0.69** | 0.98 | 1.14 | 1.99 | Lowest timing error, -0.29s over SFT baseline |
| Fisher Turn-Taking | Init Rate (%) ↑ | **100.0** | 97.8 | 97.1 | 87.7 | Captures 100% of turn opportunities |
| Fisher Turn-Taking | Yield Rate (%) ↑ | **98.7** | 92.1 | 78.9 | 76.5 | Reliable floor yielding on barge-in |
| Fisher Backchannel | Yield Rate (%) ↑ | **100.0** | 57.1 | 57.1 | 66.7 | Completely avoids floor-grabbing backchannels |
| **Seamless Turn-Taking** | Onset MAE (s) ↓ | **1.03** | 1.22 | 1.34 | 2.16 | Consistent temporal precision in QA dialogues |
| Seamless Turn-Taking | Init Rate (%) ↑ | **98.0** | 91.8 | 79.7 | 80.1 | Outperforms both SFT configurations |
| Seamless Backchannel | Init Rate (%) ↑ | **99.5** | 92.2 | 83.2 | 76.2 | Timely and natural conversational listener feedback |
| **FDB-v3 Interaction** | Turn-Take Latency (s) ↓ | **0.24** | 7.33 | 14.24 | 0.44 | Responds within 240ms, breaking conservative latency |
| FDB-v3 Interaction | Voiced Interrupt Rate (%) ↓ | 5.0 | 8.0 | 4.0 | 12.0 | Competitive interruption rate despite low latency |
| FDB-v3 Interaction | Yield Rate (%) ↑ | **100.0** | 64.8 | 93.3 | 71.9 | Flawless yielding during real user interruption |

On intelligence benchmarks, DuplexPO maintains and marginally improves upon the SFT baseline, avoiding the catastrophic collapse seen in prior models:
- **Factual QA**: LlamaQ accuracy reaches **75.3%** (vs. 72.0% for SFT Baseline, 54.5% for Moshi); TriviaQA reaches **49.9%** (vs. 48.1% for SFT Baseline);
- **Instruction Following (VoiceBench)**: AlpacaEval reaches **3.68** and CommonEval (real human speech) reaches **3.74** (vs. 3.43 and 3.48 for SFT Baseline);
- **Speech Reasoning**: OpenBookQA reaches **73.7%** (vs. 72.2% for SFT Baseline, 25.9% for Moshi); MMSU reaches **56.2%** (vs. 54.9% for SFT Baseline, 24.0% for Moshi).

### Ablation Study
Ablations investigate reward formulation (FCDR vs. Neural Reward Model NRM), optimization objectives (GRPO vs. DPO), and window context boundaries.

| Configuration / Variant | Dataset | Onset MAE (s) ↓ | Turn Init (%) ↑ | Turn Yield (%) ↑ | Backchannel Yield (%) ↑ | Barge-in VIR (%) ↓ | Barge-in Yield (%) ↑ |
|-------------------------|---------|-----------------|-----------------|------------------|-------------------------|--------------------|----------------------|
| **DuplexPO (Full Model, FCDR + GRPO)** | Fisher | **0.69** | **100.0** | **98.7** | **100.0** | – | – |
| w/ Neural Reward Model (NRM, SoulX Teacher) | Fisher | 1.22 | 96.4 | 81.6 | 50.0 | – | – |
| w/ DPO Objective (Min/Max Rollouts) | Fisher | 0.81 | 100.0 | 93.6 | 71.4 | – | – |
| **DuplexPO (Full Model, FCDR + GRPO)** | Seamless | **1.03** | **98.0** | **93.6** | **93.3** | – | – |
| w/ Neural Reward Model (NRM, SoulX Teacher) | Seamless | 1.32 | 84.5 | 67.6 | 74.0 | – | – |
| w/ DPO Objective (Min/Max Rollouts) | Seamless | 1.00 | 95.1 | 77.8 | 84.7 | – | – |
| **DuplexPO (Full Model, FCDR + GRPO)** | FDB-v3 | – | – | – | – | 5.0 | **100.0** |
| w/ Neural Reward Model (NRM, SoulX Teacher) | FDB-v3 | – | – | – | – | 4.0 | 93.3 |
| w/ DPO Objective (Min/Max Rollouts) | FDB-v3 | – | – | – | – | 4.0 | 93.3 |

### Key Findings
- **SFT on raw dialogue induces regression**: SFT Dynamics regresses across dynamics metrics relative to the SFT Baseline (Fisher turn yielding drops from 92.1% to 78.9%, and FDB-v3 latency balloons to 14.24s). Supervised imitation on heterogeneous chit-chat forces excessive caution and fails to learn decisive turn transitions.
- **Breaking the latency-interruption trade-off**: Commercial models (GPT-Realtime, Gemini Live) achieve low interruptions only through conservative endpointing (latencies of 1.5s–3.8s), while open-source models (Moshi, PersonaPlex) achieve low latency at the expense of high interruptions (VIR of 12%–15%). DuplexPO breaks this barrier, driving latency down to 0.24s while keeping VIR at 5.0% and yielding at 100%.
- **Explicit FCDR outperforms black-box neural reward models**: Replacing FCDR with a streaming state-predictor teacher (SoulX-Duplug NRM) degrades performance significantly (Fisher backchannel yield plummets to 50.0%). Coarse neural states disrupt fine-grained temporal boundaries learned during SFT, whereas FCDR delivers clean, event-aligned signals.
- **Sensitivity to window lead time**: Window ablations reveal that expanding lead time $L$ sharply reduces mean RL reward, whereas altering post-event buffer $B$ produces negligible variance (<0.02). Floor control relies on prompt acoustic anticipation right before the onset, and excessive pre-event exploration dilutes credit assignment.

## Highlights & Insights
- **Decoupling principle solves intelligence decay**: Proves that intelligence degradation in full-duplex systems does not stem from simultaneous audio streaming itself, but from entangling semantic generation with floor-control timing in a single learning objective.
- **Suppressed intent analysis (SIR / SRR)**: Formalizes the Suppressed Intent Rate and Suppression Release Ratio. The SFT model already contains latent representations for `<BOS>` and `<EOS>` impulses (SIR ~11%), but fails to cross decision boundaries; DuplexPO selectively unleashes over 70% of these suppressed impulses at the right moments without inflating indiscriminate speaking.
- **Attention relocation**: Attention analysis demonstrates that unlike Moshi 7B, where 70.2% of attention mass is trapped at the position 0 `<BOS>` sink, DuplexPO disperses attention into recent context (33.4%), real text (22.5%), and PAD non-speech states (77.5%), actively tracking incoming user acoustics.

## Limitations & Future Work
- **Limitations**: FCDR rewards are grounded in explicit temporal distances and static heuristics, which do not fully model pragmatic nuances like intentional rhetorical pauses or speaker-specific conversational habits. Ground-truth timing annotations also reflect specific cultural and interaction conventions that may not generalize globally.
- **Future Work**: Extending dynamics alignment to multi-lingual, cross-cultural contexts with user-adaptive speaking styles, and exploring longer-horizon reward formulations that capture multi-turn conversational flow.

## Related Work & Insights
- **vs. Moshi / PersonaPlex**: End-to-end multi-stream speech models that suffer heavy degradation on reasoning (Moshi achieves only 24% on MMSU). DuplexPO retains full 56.2% MMSU reasoning while achieving superior latency and yielding rates.
- **vs. ASPIRin**: ASPIRin projects the action space into active-speech versus inactive-silence states to preserve semantic quality under RL. DuplexPO retains the full original discrete token space and instead constrains the optimization unit to dynamics-critical temporal windows.
- **vs. ORISE**: ORISE applies RL with sequence-level rewards across full conversations, which causes blurred temporal credit assignment. DuplexPO uses factorized event-level rewards over localized windows for millisecond-level precision.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Decouples conversational timing from semantic content via localized window RL, providing a principled solution to a fundamental full-duplex trade-off.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluations spanning multiple full-duplex benchmarks (Fisher, Seamless, FDB-v3), 8 intelligence benchmarks, blind LLM-as-a-Judge evaluations, and rigorous ablations.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear problem formulation, detailed mathematical modeling, and insightful mechanistic analyses (attention mass distribution, intent suppression).
- Value: ⭐⭐⭐⭐⭐ Provides an effective, reproducible blueprint for developing responsive, high-intelligence full-duplex conversational voice agents.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Overcoming State Inertia in Full-Duplex Spoken Language Models via Activation Steering](https://en.papernotes.org/NeurIPS2026/audio_speech/overcoming_state_inertia_in_full-duplex_spoken_language_models_via_activation_st/)
- [\[ICML 2026\] The Silent Thought: Modeling Internal Cognition in Full-Duplex Spoken Dialogue Models via Latent Reasoning](../../ICML2026/audio_speech/the_silent_thought_modeling_internal_cognition_in_full-duplex_spoken_dialogue_mo.md)
- [\[ACL 2026\] Full-Duplex-Bench-v2: A Multi-Turn Evaluation Framework for Duplex Dialogue Systems with an Automated Examiner](../../ACL2026/audio_speech/full-duplex-bench-v2_a_multi-turn_evaluation_framework_for_duplex_dialogue_syste.md)
- [\[ICLR 2026\] EmotionThinker: Prosody-Aware Reinforcement Learning for Explainable Speech Emotion Reasoning](../../ICLR2026/audio_speech/emotionthinker_prosody-aware_reinforcement_learning_for_explainable_speech_emoti.md)
- [\[ICML 2026\] MoshiRAG: Asynchronous Knowledge Retrieval for Full-Duplex Speech Language Models](../../ICML2026/audio_speech/moshirag_asynchronous_knowledge_retrieval_for_full-duplex_speech_language_models.md)

</div>

<!-- RELATED:END -->
