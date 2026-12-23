---
title: >-
  [Paper Note] CogniRoute: Learning to Route Social Evidence in Omni-Modal Models
description: >-
  [ICLR 2027][Video Understanding][Omni-Modal Reasoning] CogniRoute aligns MoE routing with a training-only three-axis cognitive schema and jointly optimizes token generation and expert allocation via route-aware RL, reaching 59.38% average accuracy on OmniSocialBench.
tags:
  - ICLR 2027
  - Video Understanding
  - Omni-Modal Reasoning
  - Mixture-of-Experts
  - Reinforcement Learning
date: 2026-12-19
content_hash: 4ba4d70d209281c3
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/video_understanding/cogniroute_learning_to_route_social_evidence_in_omni-modal_models/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/video_understanding/cogniroute_learning_to_route_social_evidence_in_omni-modal_models/) for clean math rendering, diagrams, and cross-venue search.

# CogniRoute: Learning to Route Social Evidence in Omni-Modal Models

**Conference**: ICLR 2027  
**arXiv**: [2606.20970](https://arxiv.org/abs/2606.20970)  
**Paper**: [Project Page](https://plan-lab.github.io/cogniroute)  
**Area**: Video Understanding  
**Keywords**: omni-modal reasoning, social video QA, Mixture-of-Experts routing, reinforcement learning, temporal grounding  
**Web**: [https://en.papernotes.org/ICLR2027/video_understanding/cogniroute_learning_to_route_social_evidence_in_omni-modal_models/](https://en.papernotes.org/ICLR2027/video_understanding/cogniroute_learning_to_route_social_evidence_in_omni-modal_models/)  

## TL;DR
CogniRoute is a schema-guided Mixture-of-Experts framework for omni-modal social video QA that aligns global MoE routing with a training-only three-axis cognitive schema during SFT and jointly optimizes token generation and expert allocation via route-aware RL, achieving 59.38% average accuracy on OmniSocialBench (+15.33 pts over Gemini 3.1 Pro and +26.77 pts over Qwen3-Omni-30B).

## Background & Motivation

Recent omni-modal models such as Qwen-Omni and Gemini can ingest video, audio, and text within a single autoregressive architecture, yet unified multimodal access does not guarantee that a model relies on the right evidence for a given question. This gap is particularly acute in social video question answering, where meaning frequently turns on subtle gestures, gaze shifts, vocal prosody, pauses, laughter, or a mismatch between spoken words and facial expressions. Existing video QA and audio-visual benchmarks supervise only the final answer, leaving unspecified which modality is reliable, whether audio and visual cues agree or conflict, and where in the timeline the decisive cue occurs. Consequently, models can predict the right answer through shortcuts, dataset priors, or irrelevant segments without ever grounding the decision properly.

Sparse Mixture-of-Experts (MoE) architectures naturally support conditional computation, making them a promising substrate for evidence-dependent multimodal reasoning. However, standard multimodal MoE routers operate purely on local token representations and are updated indirectly through next-token prediction and load balancing, without sample-level supervision telling them what kind of evidence structure an example demands. This creates a core tension: two questions with similar surface answers may require fundamentally different internal computation—one hinging on a brief facial expression, another on multi-turn dialogue tracking and audio-visual conflict resolution—yet answer likelihood alone cannot teach the router to separate these pathways or assign outcome-level credit to expert selection during post-training.

This paper uses social video QA as a diagnostic testbed to reframe omni-modal understanding as a sample-level evidence-allocation problem. **Core idea: introduce a compact, training-only three-axis Cognitive Schema (evidence source, reasoning demand, temporal scope) to shape MoE global routing signatures via Schema-Aligned Predictive Routing (SAPR) during SFT, then apply Route-Aware MoE Reinforcement Learning (RMRL) with answer-correctness, modality-consistent reasoning, and attention-based temporal grounding rewards to jointly optimize token generation and expert gating, while running end-to-end at inference without any schema labels.**

## Method

### Overall Architecture

Built on an omni-modal MoE backbone (Qwen3-Omni-30B-A3B, activating 8 of 128 experts per token), CogniRoute takes a video, audio track, and question as input and generates a structured reasoning trace followed by the final answer (`<Reasoning>...</Reasoning><Answer>...</Answer>`). The framework combines a staged dataset construction pipeline with two training stages: OmniSocialBench first extracts observation-level evidence, three-axis cognitive schema tags, and temporal evidence spans; Stage I (SFT) applies Schema-Aligned Predictive Routing (SAPR) to align modality-pooled layerwise routing signatures with schema embeddings; Stage II (RL) applies Route-Aware MoE Reinforcement Learning (RMRL) to update both the language policy and router gates using composite outcome and process rewards. At inference, schema labels and auxiliary heads are removed completely, so the model routes and answers directly from raw video, audio, and text.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400, 'subGraphTitleMargin': {'top': 8, 'bottom': 16}}}}%%
flowchart TD
    In["Input: Video + Audio + Question"] --> Data["OmniSocialBench Staged Evidence Annotation<br/>Observation JSON → 3-Axis Schema & Time Spans (Train Only)"]
    In --> SAPR["Schema-Aligned Predictive Routing (SAPR)<br/>Modality-Pooled Routing → Layerwise Projection to Schema Space"]
    Data -->|Schema Tag Supervision| SAPR
    subgraph RMRL ["Route-Aware MoE Reinforcement Learning (RMRL)"]
        direction TB
        Rollout["Top-12 Sample-8 Group Rollouts<br/>Reasoning Traces & Selected Expert Trajectories"]
        Reward["Multi-Dimensional Evidence & Temporal Grounding Rewards<br/>Answer Correctness + Modality Consistency + Attention KL"]
        Update["Dual-Branch GRPO Joint Optimization<br/>Token Policy Branch + Gate Surrogate Likelihood Branch"]
        Rollout --> Reward --> Update
    end
    SAPR -->|Initialize Policy & Router| Rollout
    Data -->|Evidence Specs & GT Spans| Reward
    Update --> Out["Output: Reasoning Trace + Final Answer<br/>(Schema-Free Inference)"]
```

### Key Designs

**1. OmniSocialBench Staged Evidence Annotation: decoupling observation from interpretation to expose evidence structure**

Prompting a model to simultaneously observe a clip, answer the question, assign diagnostic labels, and write a rationale tends to conflate objective observations with post-hoc interpretation and produces unstable formatting. To avoid this drift, the authors aggregate clips from six sources (OmniMMSI-YouTube, SocialIQ, MTMEUR, VideoChat-Conversation, NeXTQA, and LLaVA-Video) and run a three-stage Gemini-3.1-Pro pipeline. Stage 1 extracts purely observation-level structured JSON without answering the question, covering scene context, participants, timestamped visual and audio events, dialogue structure, cross-modal links, and quality flags. Stage 2 reads the question, ground-truth answer, and observation JSON to assign three sample-level schema axes: `evidence_source` (Visual, Audio, Joint, Conflict), `reasoning_demand` (Direct Perception, Temporal, Causal, Mental State, Social Norm, Sarcasm), and `temporal_scope` (Momentary, Local Window, Long Range, Multi Segment). Stage 3 generates grounded `<Reasoning>...</Reasoning><Answer>...</Answer>` traces restricted to facts in the JSON and discards any example whose normalized answer fails to match the original ground truth.

This pipeline yields 118K structured training examples (allocated as 10K for routing predictor warm-up, 90K for SAPR SFT, and 10K for RMRL) plus an 800-example manually verified evaluation split annotated with four social dimensions: Mental State, Pragmatic Meaning, Action Goal, and Social Norm inference.

**2. Schema-Aligned Predictive Routing (SAPR): shaping global MoE routing with training-only schema supervision**

Standard MoE routing relies solely on local token hidden states and rarely organizes experts around sample-level evidence requirements. SAPR adds an auxiliary SFT objective built strictly from input video, audio, and question tokens (excluding generated tokens). At each MoE layer $l$, it takes the dense pre-top-$k$ router probability distribution so gradients reach all $N$ experts rather than only the selected subset, averages the distributions separately within each modality so long audio/video streams do not drown out short question tokens, concatenates the three modality vectors, and projects them through a layer-specific matrix $P_l \in \mathbb{R}^{D \times 3N}$ before averaging across layers to form the global routing signature $\mathbf{g}$:

$$\mathbf{g}=\frac{1}{L}\sum_{l=1}^{L}P_{l}\,\operatorname{Concat}\left(\bar{\mathbf{p}}^{v}_{l},\bar{\mathbf{p}}^{a}_{l},\bar{\mathbf{p}}^{q}_{l}\right)$$

On the target side, the model sums learnable embeddings of the sample's three schema tags into a target vector $\mathbf{s}$, maps $\mathbf{g}$ through a lightweight prediction head into $\hat{\mathbf{s}}$, and minimizes the cosine distance $\mathcal{L}_{\mathrm{SAPR}} = 1 - \frac{\hat{\mathbf{s}}^\top \mathbf{s}}{\|\hat{\mathbf{s}}\|_2 \|\mathbf{s}\|_2}$. Keeping layer-specific projections is essential because expert indices carry distinct semantics across layers; diagnostics confirm that the learnable tag embeddings do not collapse (normalized effective rank 0.92), and dropping the prediction head after SFT incurs zero inference overhead.

**3. Multi-Dimensional Evidence & Temporal Grounding Rewards: blocking answer-only shortcuts with process signals**

Optimizing solely for final answer accuracy cannot tell whether a rollout genuinely used the decisive social cue or guessed correctly from language priors. CogniRoute therefore scores each rollout with a composite reward combining three signals: a deterministic binary answer-correctness reward $\mathcal{R}_{\mathrm{ans}}$; a Modality-Consistent Reasoning reward $\mathcal{R}_{\mathrm{mcr}}$ scored on a five-level rubric $\{0, 0.25, 0.5, 0.75, 1.0\}$ by a frozen Gemini-3.1-Pro judge checking whether `<Reasoning>` cites concrete observations from the required modalities and captures supportive/conflicting relations (gated by $\mathcal{R}_{\mathrm{ans}}$ to prevent fluent wrong rationales from earning credit); and a model-internal Cognitive Temporal Grounding reward $\mathcal{R}_{\mathrm{ctg}}$.

Rather than training an external temporal localizer, $\mathcal{R}_{\mathrm{ctg}}$ leverages the backbone's own causal attention on its shared audio-visual temporal grid. It averages attention weights from a short suffix of the reasoning span (including the closing tag) over deep layers and heads onto audio-visual input tokens, pools them into a normalized temporal focus distribution $\tilde{\alpha}(\tau)$, and compares it against a Gaussian-smoothed target distribution $P_{\mathrm{gt}}(\tau)$ over the annotated evidence span via KL divergence:

$$\mathcal{R}_{\mathrm{ctg}}(x,o)=\exp\left(-\gamma D_{\mathrm{KL}}\left(P_{\mathrm{gt}}\,\|\,\tilde{\alpha}\right)\right)$$

Using a smooth Gaussian proximity kernel grants partial credit near span boundaries and avoids brittle hard-threshold penalties, directly encouraging the final reasoning state to attend to the true event window.

**4. Route-Aware MoE Reinforcement Learning (RMRL): propagating rollout advantages to both token policy and router gates**

Conventional multimodal RL (such as vanilla GRPO) updates only the token generation policy; even when router weights are unfrozen, there is no explicit probability-ratio objective crediting expert choices for high-reward rollouts. For each input, RMRL samples a group of $G$ rollouts, computes group-normalized advantages $\hat{A}^{(i)}$, and optimizes two clipped GRPO branches in parallel. The token branch updates the autoregressive language policy as usual, while the gate branch addresses non-differentiable top-$k$ expert selection by defining a differentiable surrogate likelihood from the dense pre-top-$k$ router probabilities for the selected expert set $\mathcal{E}^{(i)}_{t,l}$ at generated token $t$ and layer $l$:

$$\ell_{\theta}^{l}\left(\mathcal{E}^{(i)}_{t,l}\mid\mathbf{h}^{(i)}_{t,l}\right)=\prod_{e\in\mathcal{E}^{(i)}_{t,l}}\mathbf{p}^{(i)}_{t,l}(\theta)[e]$$

Applying clipped importance ratios between the current and old router surrogate likelihoods with the shared advantage $\hat{A}^{(i)}$ directly reinforces expert allocations that produce accurate, well-grounded rollouts. To enable exploration beyond deterministic SFT routes without destabilizing MoE computation, RMRL selects the top $M=12$ candidate experts out of 128 and samples 8 active experts from this pool during RL rollouts.

### Loss & Training

Stage I (SFT) jointly minimizes autoregressive negative log-likelihood, standard MoE load balancing, and SAPR alignment:

$$\mathcal{L}_{\mathrm{SFT}}=\mathcal{L}_{\mathrm{gen}}+\lambda_{\mathrm{lb}}\mathcal{L}_{\mathrm{lb}}+\lambda_{\mathrm{SAPR}}\mathcal{L}_{\mathrm{SAPR}}$$

Stage II (RMRL) combines the clipped token and gate objectives with dual KL penalties toward the frozen reference policy/router and MoE load balancing:

$$\mathcal{J}_{\mathrm{RL}}=\mathcal{J}_{\mathrm{token}}+\eta\mathcal{J}_{\mathrm{gate}}+\beta_{\mathrm{tok}}\mathrm{KL}_{\mathrm{tok}}+\beta_{\mathrm{gate}}\mathrm{KL}_{\mathrm{gate}}+\lambda_{\mathrm{lb}}\mathcal{L}_{\mathrm{lb}}$$

CogniRoute is trained from Qwen3-Omni-30B-A3B on 8 NVIDIA H200 GPUs (1 day for SFT) using LoRA (rank 64), bfloat16 precision, AdamW ($\beta_1=0.9, \beta_2=0.95$, weight decay 0.1), cosine schedule with learning rate $1\times 10^{-4}$, equal RL reward weights $\lambda_{\mathrm{ans}}=\lambda_{\mathrm{ctg}}=\lambda_{\mathrm{mcr}}=1$, and candidate pool size $M=12$.

## Key Experimental Results

### Main Results

On the 800-example manually verified OmniSocialBench, CogniRoute outperforms all proprietary and open-source baselines across all four social reasoning categories:

| Model | Type | Social Norm | Action Goal | Mental State | Pragmatic Meaning | Avg. Acc. (%) |
|-------|------|-------------|-------------|--------------|-------------------|---------------|
| GPT 5.4 | Proprietary VLM (non-omni) | 14.37 | 20.13 | 18.96 | 18.57 | 18.12 |
| Qwen 3.6 Plus | Proprietary VLM (non-omni) | 15.00 | 26.17 | 14.69 | 19.29 | 18.50 |
| Baichuan-Omni-1.5 | Open-source omni | 14.37 | 12.75 | 12.80 | 12.86 | 13.12 |
| OmniVinci | Open-source omni | 18.75 | 20.81 | 26.07 | 21.07 | 21.88 |
| Qwen3 Omni (30B) | Open-source omni (base) | 26.11 | 33.02 | 38.97 | 31.44 | 32.61 |
| Qwen 3.5 Omni | Open-source omni | 31.25 | 30.87 | 36.02 | 28.57 | 31.50 |
| Gemini 3.1 Flash | Proprietary omni | 27.50 | 47.65 | 43.33 | 41.79 | 40.43 |
| Gemini 3.1 Pro | Proprietary omni | 33.33 | 36.84 | 60.00 | 43.90 | 44.05 |
| **CogniRoute (Ours)** | **Schema-guided omni MoE** | **58.13** | **66.44** | **60.18** | **55.71** | **59.38** |

Across 10 public audio-visual, video-only, and audio-only benchmarks, CogniRoute improves over its Qwen3-Omni-30B base on 8 of 10 tasks:

| Benchmark | Modality | Qwen3-Omni-30B | CogniRoute (Ours) | Gain |
|-----------|----------|----------------|-------------------|------|
| AV-SpeakerBench | Audio-Visual | 54.1 | **56.2** | +2.1 |
| AV-Odyssey | Audio-Visual | 34.7 | **36.8** | +2.1 |
| OmniBench | Audio-Visual | 55.5 | **56.7** | +1.2 |
| Daily-Omni | Audio-Visual | 73.6 | **74.3** | +0.7 |
| OmniVideoBench | Audio-Visual | 38.4 | **38.9** | +0.5 |
| WorldSense | Audio-Visual | **54.0** | 53.8 | -0.2 |
| MMVU | Video-Only | 59.8 | **60.7** | +0.9 |
| MVBench | Video-Only | 69.5 | **70.2** | +0.7 |
| Video-MME-v2 | Video-Only | 36.5 | **36.8** | +0.3 |
| MMAU | Audio-Only | **75.4** | 73.2 | -2.2 |

### Ablation Study

Summary of SAPR design, RMRL token/gate branch, and reward ablations on OmniSocialBench:

| Config | Avg. Acc. (%) | Route mAP (%) | Key Diagnostics / Note |
|--------|---------------|---------------|------------------------|
| Standard SFT (w/o SAPR) | 40.13 | 32.41 | Standard instruction tuning baseline |
| SAPR w/ random / shuffled tags | 40.63 / 41.38 | 33.27 / 34.18 | Minimal gain over SFT; confirms true schema alignment drives improvement |
| SAPR w/ shared projection | 44.50 | — | Loses layer-specific expert semantics (-5.63 pts vs. Full SAPR) |
| **Full SAPR (SFT)** | **50.13** | **62.85** | +10.00 pts over standard SFT with distinct routing clusters |
| RMRL (Gate branch only) | 51.88 | 67.48 | Better routing alone is limited without updating generation policy |
| RMRL (Token branch only) | 56.13 | 64.07 | Standard GRPO (+6.00 pts over Full SAPR) |
| RMRL (Token + trainable router, no gate obj.) | 56.75 | 65.21 | Unfreezing router alone falls 2.63 pts short of explicit gate RL |
| SFT + RL w/o $\mathcal{R}_{\mathrm{ctg}}$ | 53.50 | — | Largest drop (-5.88 pts); PeakErr degrades to 2.67s |
| SFT + RL w/o $\mathcal{R}_{\mathrm{mcr}}$ | 55.38 | — | -4.00 pts without modality-consistent reasoning reward |
| SFT + RL w/o $\mathcal{R}_{\mathrm{ans}}$ | 57.13 | — | -2.25 pts without binary answer reward |
| **Full RMRL (Ours)** | **59.38** | **73.92** | Load CV 0.22, 124/128 active experts, PeakErr 1.56s |

### Key Findings

- **Both training stages contribute roughly 10 points, and explicit gate optimization is indispensable**: SAPR lifts SFT from 40.13% to 50.13% (+10.00 pts), and RMRL adds another +9.25 pts to reach 59.38%. Merely making the router trainable under token-level GRPO reaches only 56.75%; adding the surrogate-likelihood gate objective boosts Route mAP to 73.92%, increases routing sensitivity when removing the required modality ($\Delta_{\mathrm{rel}} = 0.224$) while reducing irrelevant-modality drift ($\Delta_{\mathrm{irrel}} = 0.082$), and preserves healthy expert utilization (124/128 active experts, Load CV 0.22).
- **Temporal grounding reward drives the largest RL gain, validated by causal evidence deletion**: Removing $\mathcal{R}_{\mathrm{ctg}}$ causes the steepest drop (-5.88 pts vs. -4.00 pts for $\mathcal{R}_{\mathrm{mcr}}$ and -2.25 pts for $\mathcal{R}_{\mathrm{ans}}$), while Full RMRL raises Hit@1.0s from 31.6% to 51.0% and cuts PeakErr from 2.67s to 1.56s. In causal evidence deletion, masking a $\pm 0.5\text{s}$ window around the annotated evidence time drops accuracy by 12.75 pts (59.38% → 46.63%), whereas masking an equal-length random window drops it by only 3.25 pts (56.13%).
- **Cross-task transfer reveals a mild modality-capacity trade-off and an optimal exploration pool**: CogniRoute transfers positively to 8/10 public benchmarks (notably +2.1 pts on both AV-SpeakerBench and AV-Odyssey), while dipping -2.2 pts on audio-only MMAU as expert capacity shifts toward audio-visual coordination. Sweeping the RL candidate pool $M$ peaks at $M=12$ (59.38%), outperforming deterministic top-8 (58.00%) and overly noisy $M=16$ (57.75%).

## Highlights & Insights

- **Training-only schema shaping with zero inference overhead**: Rather than adding test-time classifiers or hardcoded modality switches, CogniRoute supervises global routing signatures during SFT and discards all schema labels and prediction heads at inference, letting the native MoE router internalize evidence-aware specialization.
- **Model-internal attention KL as a lightweight temporal process reward (CTG)**: Aggregating native causal attention from the reasoning suffix over audio-visual time bins and matching it to a Gaussian-smoothed span target requires no external localization model yet effectively curbs answer-guessing shortcuts.
- **Surrogate-likelihood gate branch for MoE reinforcement learning**: Modeling the selected top-$k$ expert set via the product of dense pre-top-$k$ probabilities cleanly extends GRPO importance clipping to sparse routing, offering a general recipe transferable to code, math, or long-context MoE RL tasks where optimal expert routing depends on question type.

## Limitations & Future Work

- **Offline clip-level scope (author-acknowledged)**: The study evaluates pre-segmented clips with text answers rather than streaming real-time interaction, turn-taking interruption management, or speech generation, and the compact three-axis schema may need finer-grained social categories for specialized domains.
- **Audio-only regression and proprietary judge dependence**: The -2.2 pt drop on MMAU indicates a slight trade-off against audio-only specialization when reallocating experts toward audio-visual coordination. Moreover, both dataset annotation and $\mathcal{R}_{\mathrm{mcr}}$ rely on a frozen proprietary LLM (Gemini-3.1-Pro), raising cost and potential teacher-bias concerns that an open-source lightweight verifier could mitigate.
- **Single-backbone full validation**: Full SAPR + RMRL training is evaluated only on Qwen3-Omni-30B-A3B (the retrained OmniVinci baseline in Appendix F.1 only undergoes SFT to 44.25% without matched RL); verifying the framework across additional MoE backbones or LoRA-adapter MoE setups would strengthen architectural generality.

## Related Work & Insights

- **vs Standard Multimodal MoE (e.g., Uni-MoE, MoE-LLaVA, SMAR)**: Prior multimodal MoE methods rely on local token routing, load balancing, or coarse modality priors for efficiency; CogniRoute introduces explicit sample-level supervision over cross-modal relations (including conflict), reasoning demand, and temporal scope, and directly optimizes gate choices under RL.
- **vs Social Omni-Modal Reasoning (e.g., HumanOmniV2, R1-Omni, Omni-MMSI)**: Existing social omni works focus on emotion/intent context rewards, identity attribution, or conversational benchmarks at the output level; CogniRoute reframes social video QA as internal evidence routing and temporal allocation, accompanied by diagnostic routing metrics (Route mAP, $\Delta_{\mathrm{rel}}/\Delta_{\mathrm{irrel}}$, causal deletion).
- **vs Grounded Visual RL (e.g., GRIT, DeepEyes, Ground-R1)**: Grounded visual RL methods typically require explicit bounding-box outputs or external visual tool calls, whereas CogniRoute's CTG reward achieves temporal grounding purely through native causal attention over the shared audio-visual timeline without altering the output interface.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Cohesively integrates training-only cognitive schema alignment, dual-branch gate-aware GRPO, and native attention temporal KL rewards to solve MoE evidence routing.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Thorough evaluation across a manually verified social benchmark, 10 public benchmarks, and rigorous diagnostics including embedding collapse, routing shift, causal deletion, and pool-size sweeps.
- Writing Quality: ⭐⭐⭐⭐☆ Clear problem framing, disciplined mathematical presentation, and comprehensive appendices detailing prompts, rubrics, and qualitative comparisons.
- Value: ⭐⭐⭐⭐☆ Contributes both a 118K structured social-evidence dataset/benchmark and a transferable MoE routing + RL post-training paradigm for omni-modal models.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Live Assistant: Learning Whether, When, and Whom to Assist in Real-World Live Social Streams](live_assistant_learning_whether_when_and_whom_to_assist_in_real-world_live_socia.md)
- [\[ICML 2026\] OmniSIFT: Modality-Asymmetric Token Compression for Efficient Omni-modal Large Language Models](../../ICML2026/video_understanding/omnisift_modality-asymmetric_token_compression_for_efficient_omni-modal_large_la.md)
- [\[ICLR 2027\] SAM3RL: Memory Control via Reinforcement Learning for Visual Object Tracking](sam3rl_memory_control_via_reinforcement_learning_for_visual_object_tracking.md)
- [\[NeurIPS 2026\] StreamOV: Streaming Omni-Video Understanding via Evidence-Guided Memory and Response Triggering](../../NeurIPS2026/video_understanding/streamov_streaming_omni-video_understanding_via_evidence-guided_memory_and_respo.md)
- [\[NeurIPS 2026\] VideoOdyssey: A Benchmark for Ultra-Long-Context and Omni-Modal Video Understanding](../../NeurIPS2026/video_understanding/videoodyssey_a_benchmark_for_ultra-long-context_and_omni-modal_video_understandi.md)

</div>

<!-- RELATED:END -->
