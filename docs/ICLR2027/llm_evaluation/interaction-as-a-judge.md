---
title: >-
  [Paper Note] Interaction-as-a-Judge
description: >-
  [ICLR 2027][LLM Evaluation][Interactive Evaluation] Uses computer-use agent interaction traces to evaluate interactive web apps and games, boosting human preference alignment, requirement verification, self-repair, and code-free RL post-training.
tags:
  - ICLR 2027
  - LLM Evaluation
  - Interactive Evaluation
  - Computer-Use Agent
  - Reward Modeling
date: 2026-12-19
content_hash: b01b07f71dc3b335
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_evaluation/interaction-as-a-judge/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_evaluation/interaction-as-a-judge/) for clean math rendering, diagrams, and cross-venue search.

# Interaction-as-a-Judge

**Conference**: ICLR 2027  
**arXiv**: [2610.17895](https://arxiv.org/abs/2610.17895)  
**OpenReview**: [https://openreview.net/forum?id=OCyBrCgtPE](https://openreview.net/forum?id=OCyBrCgtPE)  
**Area**: LLM Evaluation  
**Keywords**: Interactive Evaluation, Computer-Use Agent, Human Preference Alignment, Reward Modeling, Interactive Application Generation  
**Web**: [https://en.papernotes.org/ICLR2027/llm_evaluation/interaction-as-a-judge/](https://en.papernotes.org/ICLR2027/llm_evaluation/interaction-as-a-judge/)  

## TL;DR
This paper introduces and systematically studies Interaction-as-a-Judge, where computer-use agents (CUAs) actively operate web apps and games to collect multimodal interaction traces for judging, outperforming static code and screenshot judges across human preference alignment, requirement verification, inference-time repair, and code-free RL post-training.

## Background & Motivation
As coding agents advance, their outputs increasingly take the form of rich interactive software such as web apps, desktop tools, and browser games rather than self-contained scripts. Yet automated evaluation still relies predominantly on static code analysis, unit tests, and non-interactive LLM-as-a-Judge (Zheng et al., 2023) or Agent-as-a-Judge (Zhuge et al., 2024) pipelines that inspect source files or at most a single landing-page screenshot. Static inspection misses runtime failures that human users spot immediately: a game can compile cleanly while suffering from desynchronized character animations, frozen transitions, or unresponsive controls.

The central tension is that assessing interactive software—both subjective usability and objective functional correctness—requires observing dynamic state transitions under user input, yet putting a full computer-use agent inside evaluation and training loops raises open questions about interaction strategies, inference cost, and whether trace quality reliably translates into better judgments. Earlier systems such as ArtifactsBench, AppEvalPilot, and WebGen-Agent incorporated GUI interaction as one module in a larger pipeline, while WebDevJudge showed that standalone GUI-agent workflows can even underperform strong static judges when planning or execution fails. What has been missing is a controlled study isolating how interaction policies, CUA capability, and judge architecture affect both evaluation accuracy and downstream generation.

To fill this gap, the authors place interaction itself at the center of the evaluation loop, releasing two complementary benchmarks covering subjective human preferences (ArenaWebdevPreferences, 6,858 pairwise website battles) and objective functional verification (ArenaWebdevCorrectness, 412 human-verified requirements across 222 game versions), and connecting interactive judging directly to generation. **Core idea: have a computer-use agent actively operate each candidate application in a sandbox to produce a multimodal trace of observations, actions, and reasoning, and condition either an off-the-shelf LLM judge or a learned Bradley–Terry reward model on that trace to improve both evaluation alignment and downstream application generation.**

## Method

### Overall Architecture
Interaction-as-a-Judge decouples evaluation into an interaction component and a judging component. Given a user prompt and one or more candidate applications, an interaction policy drives each app inside a sandboxed Playwright browser to record a multimodal trace of screenshots (or video), low-level actions, and optional step-level reasoning; a judge then consumes the user prompt, optional source code, and the interaction trace to predict human preferences, verify functional requirements, or emit scalar rewards. The two components can share a single model or be mixed heterogeneously (such as zero-cost heuristic interaction paired with a learned reward model), enabling both offline evaluation and closed-loop generation at inference and training time.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["User Request + Candidate Interactive Apps"] --> B["Tiered Interaction Policies<br/>Iterative / One-shot / DOM Heuristic"]
    B --> C["Sandboxed Browser & Game Timing Shim<br/>Record Video, Actions & Reasoning"]
    C --> D["Dual-Track Multimodal Judges<br/>Off-the-Shelf LLM / BT Reward Model"]
    D -->|Offline Evaluation| E["Preference Prediction & Requirement Verification"]
    D -->|Generation Loop| F["Interactive Self-Repair & Code-Free RL"]
```

### Key Designs

**1. Tiered Interaction Policies: Trading Adaptivity Against Inference Cost**

Running a frontier CUA step by step over thousands of applications is often cost-prohibitive, especially during reward model data collection and online RL. Formulating application interaction as a POMDP under a 30-step budget, the paper compares three policies along the adaptivity–cost spectrum. Iterative computer-use queries the model after every action using the updated screenshot to pick the next action and emit a brief reasoning sentence, maximizing adaptivity at the highest inference cost. One-shot computer-use inspects only the initial screenshot and source code to plan the entire action sequence in a single query, sharply cutting cost at the expense of mid-run course correction. Heuristic computer-use eliminates model calls altogether: on non-gaming web apps it enumerates up to 200 visible, enabled, deduplicated DOM controls (buttons, links, inputs, selects) and samples uniformly (plus a 0.12 probability of `PageDown`), while on games without explicit controls it samples uniformly from 12 mouse and keyboard primitives.

Separating the interaction policy from the judge makes the paradigm practical across budgets. Iterative traces consistently yield the strongest preference alignment, whereas zero-cost heuristic traces still capture meaningful behavioral signal on standard web apps and make large-scale RL rollouts feasible.

**2. Sandboxed Browser & Game Timing Shim: Decoupling Model Latency From Real-Time Gameplay**

Standard web apps can settle briefly after each click, but HTML5 games run continuous animation loops and real-time timers where several seconds of LLM thinking latency would cause characters to die or miss critical windows. Inside a 1280×800 Playwright iframe sandbox with a unified 10-tool action space (clicks, drags, double-clicks, key sequences, key holds, and waits), the harness wraps game animation frames, timers, and application clocks with a JavaScript timing shim. The game remains paused while the model thinks and advances by up to 500 ms of simulated game time per ordinary action (effectively 2 actions per second), stepping in small increments so animation callbacks execute cleanly.

By isolating inference latency from simulated time, the shim allows slow reasoning models to test real-time game mechanics reproducibly without being penalized for thinking time.

**3. Dual-Track Multimodal Judges: Off-the-Shelf LLMs and Bradley–Terry Reward Models**

Once an interaction trace is collected, the paper evaluates two judging regimes. For zero-shot preference judging and correctness verification, an off-the-shelf LLM judge receives the user prompt, source code, and trace (converted to native video for video-capable models like Gemini 3 Flash, or frame sequences otherwise, alongside action and reasoning text); pairwise battles are evaluated in both AB and BA orders and averaged to mitigate position bias. For higher accuracy and lower serving cost on preferences, the authors attach a scalar reward head to Qwen3.5-9B, freeze the vision encoder, feed the trace as native video (up to 31 frames at 2 fps) with timestamp-aligned action text, and optimize the standard Bradley–Terry objective:

$$\mathcal{L}_{\mathrm{BT}}(\theta) = -\mathbb{E}_{(x, y_w, y_l, \tau_w, \tau_l) \sim \mathcal{D}} \left[ \log \sigma\!\left( r_\theta(x, y_w, \tau_w) - r_\theta(x, y_l, \tau_l) \right) \right]$$

where $x$ is the user request, $y_w, y_l$ are the winning and losing source code, and $\tau_w, \tau_l$ are their interaction traces. Notably, dropping source code $y$ completely and training the reward model on interaction traces alone reaches 69.0% agreement, nearly matching a full-code reward model (69.7%) and enabling reward modeling even when source code is inaccessible.

**4. Interactive Self-Repair & Code-Free RL: Turning Evaluation Gains Into Better Generation**

To verify that stronger evaluation translates into better artifacts, Interaction-as-a-Judge is plugged into both inference-time and training-time generation. At inference time, an agent iteratively patches broken game requirements from ArenaWebdevCorrectness over five rounds and self-verifies each fix by playing the updated game, catching behavioral bugs and reducing false-positive self-approvals compared to code-only inspection. At training time, the code-free interaction-only reward model (driven by DOM heuristic interaction) provides scalar outcome rewards for DAPO post-training on Qwen3.5-9B. Because build and render failures are out of distribution for the preference-trained reward model, the harness adds explicit failure penalties (-5 for no submitted build, -4.5 for build failure, -4 for environment crash, and -3.5 for render failure).

Because the learned reward model never sees source code, the policy cannot exploit code-length bias to inflate rewards—forcing optimization toward concise, buildable, and visually responsive applications.

### Loss & Training
Preference reward models fine-tune Qwen3.5-9B for 1 epoch on a temporally earlier private split of 20,160 preference pairs using Distributed Adam, constant learning rate $2\times 10^{-6}$ (no warmup), global batch size 32 pairs, 32,768-token context ceiling, frozen vision encoder (960 tokens per screenshot), and 5 random seeds.

RL post-training starts from Qwen3.5-9B and runs DAPO for 35 updates (1 epoch) over 14k internal non-gaming prompts, with 384 prompts per batch and 8 rollouts per prompt (3,072 trajectories), learning rate $10^{-6}$ (5-step warmup), asymmetric clipping (0.20 lower / 0.28 upper), GRPO group-normalized advantages, no KL penalty or dynamic group filtering, 65,536-token response cap, and a 4,096-token overlength penalty buffer.

## Key Experimental Results

### Main Results
Summary of evaluation and generation results across ArenaWebdevPreferences (6,858 battles), ArenaWebdevCorrectness (222 game versions, 412 requirements), and downstream generation benchmarks:

| Task & Benchmark | Method | Metric | Code-Only Baseline | Code + Screenshot | Interaction-as-a-Judge | Gain |
|---|---|---|---|---|---|---|
| Preference Alignment (ArenaWebdevPreferences) | Gemini 3 Flash (LLM Judge) | Human Agreement | 65.6% | 67.6% | **69.1%** (Iterative) | +3.5pp / +1.5pp |
| Preference Alignment (ArenaWebdevPreferences) | Qwen3.5-9B RM (with code) | Human Agreement | 68.2% / 69.7%* | — | **70.2% / 70.8%*** | Outperforms off-the-shelf LLMs |
| Preference Alignment (ArenaWebdevPreferences) | Qwen3.5-9B RM (no code) | Human Agreement | 69.7% (Full code) | — | **69.0%** (Iterative only) | Matches code RM without code |
| Requirement Verification (ArenaWebdevCorrectness) | GPT 5.6 Sol (Overall / Broken / Working) | Verification Accuracy | 77.0% / 63.0% / 91.0% | — | **81.6% / 71.1% / 92.1%** | +4.6pp (+8.1pp on broken) |
| Inference-Time Repair (ArenaWebdevCorrectness) | GPT 5.6 Luna (5 iterations) | Broken Req. Repair Rate | 55.4% | — | **75.5%** | +20.1pp |
| RL Post-Training (600 non-gaming test prompts) | Qwen3.5-9B + DAPO (code-free RM) | Build Rate / Code Len / Win Rate | 81.3% / Baseline / — | — | **88.5% / -35.7% / +6.72pp vs Base** | -7.2pp build failures, -35.7% length |

*Note: The introduction reports reward-model gains from 68.2% to 70.2%, while Section 4.1 reports up to 70.8% (vs. 69.7% full-code), reflecting different source-code representations (`App.tsx` vs. full codebase).

### Ablation Study
Controlled ablations on 3,327 gaming battles (Appendix E, traces from GPT 5.4 Mini) and cross-policy generalization on the full 6,858-battle preference benchmark without code (Appendix F):

| Ablation Axis | Config | Human Agreement (%) | Note |
|---|---|---|---|
| Trace Modality (9B, 10 seeds) | Code only | 68.62 ± 0.60 | Static baseline |
| Trace Modality (9B, 10 seeds) | Code + trace text (no video) | 68.66 ± 0.79 | Action/reasoning text alone adds +0.03pp |
| Trace Modality (9B, 10 seeds) | Code + video (no trace text) | **70.21 ± 0.68** | Visual dynamics drive nearly all gain |
| Trace Modality (9B, 10 seeds) | Code + video + trace text | 70.18 ± 0.46 | Matches video-only with lower variance |
| Reward Model Scale (gaming) | Qwen3.5-4B / 9B / 27B (Code → Iter.) | 68.81→70.21 / 68.62→70.18 / 69.82→**71.43** | Consistent +1.39 to +1.61pp across scales |
| Cross-Policy Transfer (no-code RM) | Heuristic train → Heuristic / Iterative eval | 67.95 → **68.85** | Better inference traces lift cheap-trained RM |
| Cross-Policy Transfer (no-code RM) | Iterative train → Iterative / Heuristic eval | **70.07** → 67.29 | Downgrading eval traces hurts sharply |
| CUA Recording Quality (gaming, 9B) | GPT 5.4 Mini traces → Qwen3.5-27B traces | 70.15 → 67.43 | Weaker CUA drops agreement by 2.73pp |

### Key Findings
- **Dynamic visual evolution matters far more than static resolution or trace text**: Scaling single-screenshot visual token budgets keeps agreement flat between 64.85% and 65.27%, whereas adding video frames jumps from 64.37% (1 frame) to 67.84% (4 frames) and 69.29% (26 frames). Removing action and reasoning text while keeping video causes virtually no drop, showing that observed UI state transitions carry the core signal.
- **Highly interactive categories and broken-requirement detection benefit most**: Across seven web categories, simulations (+2.81pp) and games (+1.74pp) post the largest and most consistent gains over code+screenshot. On requirement verification, interactive judging matches code-only on working requirements (92.1% vs. 91.0%) but beats it by 8.1pp on broken ones (71.1% vs. 63.0%), scaling smoothly from GPT 5.6 Luna (65.2%) to Terra (68.0%) and Sol (71.1%).
- **Asymmetric upside from cheap training plus strong inference**: A reward model trained on zero-cost heuristic traces improves in 6 of 7 categories when evaluated with iterative CUA traces (rising from 70.81% to 73.23% on games), whereas reversing the pair degrades performance. Judge vision capability still matters: GPT 5.6 Luna shows no significant gain from visual or interactive evidence as a preference judge, likely due to weaker visual utilization.
- **Code-free rewards curb length hacking while improving reliability**: Under DAPO, the code-free interaction reward model cuts generated code length by 35.7% and build failure rate by 7.2pp relative to a code-only reward model, while achieving a +6.72pp win-rate gain over the base model on rendered sites (calibrated to 50+ Arena Elo points).

## Highlights & Insights
- **Code-free reward modeling eliminates code-length exploitation**: Removing source code entirely from the RL reward model's input cuts off length hacking at the root while opening reward modeling to closed-source or UI-only applications where code is unavailable.
- **Game timing shim cleanly solves real-time evaluation latency**: Pausing browser clocks while the agent reasons and advancing 500 ms per action lets slow reasoning models evaluate real-time HTML5 games deterministically, a pattern directly reusable for real-time GUI and simulation benchmarks.
- **Asymmetric scaling between training-time and test-time interaction**: Demonstrating that heuristic-trained reward models benefit from iterative CUA traces at test time offers a practical recipe for keeping training cheap without capping deployment accuracy.
- **Substantial open benchmarks from real user sessions**: Publicly releasing 6,390 real-user webdev preference battles and 189 game versions with 362 human-verified requirements fills a major data gap for interactive software evaluation.

## Limitations & Future Work
- **CUA inference cost and context truncation**: Pricing constrained most interaction collection to GPT 5.6 Luna; moreover, combining full source code with screenshots and video hits the 32,768-token ceiling on nearly 60% of test candidates (Table 4), truncating code context.
- **Requirement discovery remains unsolved**: In Figure 4, when no explicit requirement list is provided, both Interaction-as-a-Judge and code-only agents struggle to autonomously discover all broken requirements, leaving end-to-end automated QA open.
- **RL training still relies on heuristics and excludes games**: Due to online rollout cost, DAPO post-training uses DOM heuristic interaction and omits games; jointly training a single model as both generator and CUA—and extending interactive RL to real-time games—is left to future work.

## Related Work & Insights
- **vs Agent-as-a-Judge (Zhuge et al., 2024)**: Agent-as-a-Judge inspects repository files and development trajectories statically, whereas Interaction-as-a-Judge gathers runtime behavioral evidence by operating the live app, gaining +8.1pp on broken requirement verification and +20.1pp on 5-step repair.
- **vs WebDevJudge (Li et al., 2025)**: WebDevJudge observed that a standalone GUI-agent workflow underperformed strong static judges due to planning and execution errors; this paper isolates interaction strategy, CUA quality, and judge visual competence to show when and why interactive evidence consistently beats static baselines.
- **vs WebGen-Agent (Lu et al., 2025) & Wang et al. (2026)**: Prior interactive RL methods rely on model-generated appearance/GUI test scores or one-shot rubric judging; this work trains a simpler Bradley–Terry reward model directly on human preferences over interaction traces and proves it works without any source-code input.

## Rating
- Novelty: ⭐⭐⭐⭐☆ First systematic, controlled study of interactive traces as a judging paradigm, with standout engineering in the game timing shim and code-free RL reward model.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Covers preference alignment, requirement verification, inference-time self-repair, and DAPO post-training, backed by modality, scale, resolution, frame-count, and cross-policy ablations.
- Writing Quality: ⭐⭐⭐⭐☆ Crisp structure and clear narrative connecting offline evaluation to generation loops, with transparent hyperparameters and prompts in the appendix.
- Value: ⭐⭐⭐⭐⭐ Both the released real-user datasets and the finding that code-free interaction rewards suppress length bias while lowering build failures have immediate practical value.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] Teach2Eval: An Interaction-Driven LLMs Evaluation Method via Teaching Effectiveness](../../ICLR2026/llm_evaluation/teach2eval_an_interaction-driven_llms_evaluation_method_via_teaching_effectivene.md)
- [\[ICML 2026\] Investigating Advanced Reasoning of Large Language Models via Black-Box Environment Interaction](../../ICML2026/llm_evaluation/investigating_advanced_reasoning_of_large_language_models_via_black-box_environm.md)
- [\[ACL 2026\] Stability vs. Manipulability: Evaluating Robustness Under Post-Decision Interaction in LLM Judges](../../ACL2026/llm_evaluation/stability_vs_manipulability_evaluating_robustness_under_post-decision_interactio.md)
- [\[AAAI 2027\] When Majority Vote Hurts: LLM-Judge Panels Can Trail a Single Judge under Frozen Evaluation Protocols](../../AAAI2027/llm_evaluation/when_majority_vote_hurts_llm-judge_panels_can_trail_a_single_judge_under_frozen_.md)
- [\[ICLR 2026\] Rethinking LLM-as-a-Judge: Representation-as-a-Judge with Small Language Models via Semantic Capacity Asymmetry](../../ICLR2026/llm_evaluation/rethinking_llm-as-a-judge_representation-as-a-judge_with_small_language_models_v.md)

</div>

<!-- RELATED:END -->
