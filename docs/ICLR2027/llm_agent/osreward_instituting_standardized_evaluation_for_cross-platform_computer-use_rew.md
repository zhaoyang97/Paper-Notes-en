---
title: >-
  [Paper Note] OSReward: Instituting Standardized Evaluation for Cross-Platform Computer-Use Reward Models
description: >-
  [ICLR 2027][LLM Agent][Computer-Use Agents] OSReward introduces a cross-platform human-gold benchmark for VLM trajectory judges, uncovers a pervasive leniency bias, and trains open OS-Shepherd reward models matching commercial judges at 30-60x lower cost.
tags:
  - ICLR 2027
  - LLM Agent
  - Computer-Use Agents
  - Reward Model
  - VLM-as-a-Judge
date: 2026-12-18
content_hash: bc00d9b32565092f
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_agent/osreward_instituting_standardized_evaluation_for_cross-platform_computer-use_rew/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_agent/osreward_instituting_standardized_evaluation_for_cross-platform_computer-use_rew/) for clean math rendering, diagrams, and cross-venue search.

# OSReward: Instituting Standardized Evaluation for Cross-Platform Computer-Use Reward Models

**Conference**: ICLR 2027  
**arXiv**: [2607.28609](https://arxiv.org/abs/2607.28609)  
**OpenReview**: [https://openreview.net/forum?id=eQAELNKt4a](https://openreview.net/forum?id=eQAELNKt4a)  
**Area**: LLM Agent  
**Keywords**: Computer-Use Agents, Reward Model, VLM-as-a-Judge, Cross-Platform Evaluation, Leniency Bias  
**Web**: [https://en.papernotes.org/ICLR2027/llm_agent/osreward_instituting_standardized_evaluation_for_cross-platform_computer-use_rew/](https://en.papernotes.org/ICLR2027/llm_agent/osreward_instituting_standardized_evaluation_for_cross-platform_computer-use_rew/)  

## TL;DR
This paper introduces OSReward, the first scratch-built, cross-platform human-gold benchmark (spanning Web, Windows, Ubuntu, and Android, plus OSReward-Hard and OSReward-Multi) for evaluating VLM judges on computer-use agent trajectories, uncovers a field-wide leniency bias across 27 VLM judges, and releases OS-Shepherd-100K along with open reward models OS-Shepherd (9B and 35B-A3B) that rival commercial judges at 30-60x lower cost.

## Background & Motivation
Computer-using agents (CUAs) now operate across web browsers, mobile apps, and desktop software, and scaling their progress through evaluation, trajectory curation, or reinforcement learning (RL) hinges on accurately verifying whether a long, interleaved sequence of screenshots, thoughts, and actions actually fulfilled the user's instruction. Hand-written rule verifiers only cover narrow closed-domain tasks and cannot evaluate static offline trajectory corpora without a live environment, while human annotation is far too expensive for training-scale labeling. As a result, using vision-language models (VLMs) as trajectory judges or reward models has become standard practice, yet their actual reliability has remained largely unexamined; a pilot study by the authors shows that even top VLM judges disagree with existing desktop benchmarks' own rule-based verifiers on roughly a quarter of verdicts.

Prior efforts to audit agent judges (such as AgentRewardBench and CUARewardBench) stay confined to single platforms and reuse off-the-shelf rollouts and verifier labels from existing benchmarks. Reusing old trajectories confounds judge mistakes with rollout defects, ambiguous instructions, or noisy verifiers, leaving errors impossible to attribute cleanly. When the authors instead benchmark 27 VLM judges on fresh, human-verified cross-platform trajectories, a sharper gap emerges: nearly all judges suffer from a systematic leniency bias that accepts "false successes" where an agent claims completion without achieving the goal, causing steep collapses on hard cases. The few frontier closed models accurate and balanced enough to trust (such as Claude-Opus-4-8 and GPT-5.5) are prohibitively expensive at RL scale, while affordable open models lag far behind.

To resolve both the lack of a clean evaluation standard and the absence of an affordable, reliable reward model, the authors first build end-to-end cross-platform infrastructure to diagnose why VLM judges fail, and then translate those empirical findings directly into an open corpus and training recipe. **Core idea: construct a clean cross-platform human-gold benchmark (OSReward) to pinpoint narrative-driven leniency bias in VLM judges, curate a 100K reasoning-annotated training corpus (OS-Shepherd-100K) via multi-judge agreement filtering without new human labeling, and apply two-stage SFT plus false-success-targeted GRPO to train low-cost, well-calibrated open reward models (OS-Shepherd).**

## Method

### Overall Architecture
The methodology connects two tightly coupled stages: standardized cross-platform judge evaluation and open reward-model training. First, the authors build realistic, richly initialized environments across four platforms, collect trajectories from diverse agent backbones, and produce human-gold verdicts through three-way annotation and meta-review to form OSReward and its Hard/Multi views, diagnosing 27 VLM judges under a uniform protocol. Second, guided by those diagnostic findings, they scale trajectory collection and apply multi-judge agreement filtering to assemble OS-Shepherd-100K, followed by two-stage SFT and GRPO training to pull open base VLMs out of the lenient failure regime toward the balanced diagonal.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Cross-Platform Environment Setup<br/>Web / Windows / Ubuntu / Android"] --> B["Cross-Platform Collection & Gold Annotation<br/>Multi-backbone rollouts + 3-way review + meta-review"]
    B --> C["Three-View Benchmark & Unified Protocol<br/>OSReward / Hard / Multi + 27-VLM diagnosis"]
    C -->|Exposes leniency bias & text reliance| D["Agreement-Filtered OS-Shepherd-100K<br/>321K judge instances -> 96.6K SFT + 3.1K RL"]
    D --> E["Two-Stage SFT + GRPO De-Biasing<br/>SFT base judging + GRPO on false successes"]
    E --> F["Low-Cost Balanced Reward Models<br/>OS-Shepherd-9B / 35B-A3B"]
```

### Key Designs

**1. Cross-Platform Collection & Gold Annotation: Eliminating trajectory confounds with realistic environments and multi-stage human verification**

Because reused benchmark rollouts bake in environment glitches and verifier noise, the authors build and operate a dedicated cross-platform infrastructure from scratch. On Web, isolated headless Chromium workers execute on the live internet and self-hosted login mirror sites with anti-bot hardening, domain pacing, and recovery backtracking. On Windows and Ubuntu, the machines go far beyond stock images, installing roughly 20 and 30 everyday and professional applications respectively (spanning IDEs, media editors, 3D tools, scientific software, and CLI utilities), backed by a typed pool of real files (20 file types, 100-500 real files each) and 2K/4K resolution switching, with Ubuntu covering both pure-GUI and GUI+CLI action spaces. On Android, an extended AndroidWorld emulator seeds realistic databases, browsing history, photos, and distractor items.

Annotators explore these live environments to author roughly 1,500 grounded instructions; peer cross-checking filters out ambiguous or unanswerable prompts, leaving about 800 verified tasks. Each surviving task is executed by one to three agents spanning four model families (Claude, Gemini, Kimi, and Qwen) to capture varied action idioms and genuine successes and failures, after which an automatic pre-filter strips environment freezes and persistent anti-bot blocks to leave 1,128 valid trajectories. Three CS graduate annotators independently inspect every screenshot, thought, and action on a custom replay platform (enforcing a strict rule that any answer not obtained or verified through the environment is a failure even if coincidentally right), reaching 75% unanimous agreement (83.3% pairwise agreement, Krippendorff's $\alpha=0.797$). The remaining 25% split cases go to two senior meta-reviewers for joint deliberation, and 109 trajectories with residual quality issues are discarded, costing roughly 800 human hours in total to yield 1,019 gold trajectories (440 successes and 579 failures).

**2. Three-View Benchmark & Unified Protocol: Isolating false-success vulnerability and fine-grained quality grading**

The 1,019 gold trajectories are exposed as three nested views. `OSReward` (full set, 43% success / 57% failure, up to 100 steps) evaluates broad cross-platform judging and annotates failed runs with a multi-label error taxonomy dominated by reasoning-and-planning errors (86%), followed by action, perception, and memory errors. `OSReward-Hard` selects 284 genuinely difficult trajectories mostly from annotator-split cases, re-verifies every candidate under senior meta-review (correcting 18 initial label errors), and shifts the ratio to 30% success / 70% failure to stress-test false-success detection. `OSReward-Multi` augments the 440 successful trajectories with human fine-grained labels for intent alignment (two levels: 0.5 and 1.0, after removing a single 0-scored safety violation) and execution efficiency (three levels: 0, 0.5, and 1.0), evaluated by both threshold-dependent macro-recall and threshold-free pairwise AUC.

To measure intrinsic judge capability rather than external scaffolding, all 27 reference VLMs and the trained models run under one fixed protocol: greedy decoding over the task instruction, full per-step thought and action text, and the last $N=5$ screenshots with red click markers, with no tool access or step-level supervision. Binary accuracy is decomposed into success recall ($\mathrm{sRec}$) and fail recall ($\mathrm{fRec}$), with balanced accuracy $\mathrm{BalAcc} = (\mathrm{sRec} + \mathrm{fRec}) / 2$ serving as the primary diagnostic so that always-fail or overly lenient judges cannot exploit class imbalance.

**3. Agreement-Filtered OS-Shepherd-100K: Scaling reasoning-annotated judge data without human labeling**

Human labeling cannot scale to 100K training trajectories on an academic budget. The diagnostic analysis in Section 5 reveals that while ensembling judges via majority voting adds little at inference time because strong judges herd on the same errors (pairwise Cohen's $\kappa \approx 0.71$), corpus construction has a crucial asymmetry: it can discard ambiguous disagreements. Leveraging this insight, the authors combine large-scale self-collected trajectories (live web pools, a Windows instruction flywheel, an Ubuntu generate-as-verify pipeline with ~46% GUI+CLI rollouts, and OS-Genesis re-collection) with curated open-source trajectories (OpenCUA including macOS, OpenMobile, and ScaleCUA) to form a pool of 321,631 judge instances across five platforms.

Each trajectory is scored by multiple accuracy-matched strong VLM judges under varied screenshot windows (last-5 frames 45.1%, first-1 + last-2 frames 26.0%, last-3 frames 18.9%, last-10 frames 8.9%, etc.), and only high-agreement trajectories (near-unanimous with no dissent from the strongest judges) are kept (~85% retention). To avoid destabilizing training with mixed reasoning styles, the retained reasoning trace defaults to Gemini-3.1-Pro whenever it agrees with the ensemble verdict and otherwise falls back to another agreeing strong judge, guaranteeing reasoning-verdict consistency. Each trajectory contributes up to two samples (38.7% single binary verdict, 61.3% rubric format rating efficiency and alignment before the verdict). Embedding similarity screening (cosine > 0.8) confirms zero instruction overlap with OSReward, producing 96.6K SFT samples (from 70K unique trajectories and over 335K screenshots) plus 3.1K RL samples.

**4. Two-Stage SFT + GRPO De-Biasing: Shifting small open models out of the lenient corner**

Off-the-shelf small open VLMs act as extreme lenient judges (e.g., base Qwen3.5-9B achieves only 14.1% fail recall on OSReward-Hard). Starting from Qwen3.5-9B and Qwen3.5-35B-A3B, the authors separate capability acquisition from bias correction. In Stage 1, supervised fine-tuning on the 96.6K balanced, reasoning-annotated samples teaches cross-platform trajectory comprehension and output formatting, lifting the 9B model from near-total leniency into the commercial accuracy band on the full set.

Residual errors after SFT concentrate heavily on false successes—the most damaging failure mode for downstream RL because it directly reinforces wrong agent behavior. Observing that the SFT checkpoint already solves many of these false-success cases under temperature sampling even when greedy decoding fails, Stage 2 mines ~3.1K such recoverable hard trajectories (predominantly false successes, balanced with standard successes) and runs a short GRPO pass. Rather than substantially altering overall discrimination, RL relocates the model's operating point along the strict-lenient plane, trading a small fraction of success recall for a major gain in hard fail recall.

### Loss & Training
Both OS-Shepherd-9B and OS-Shepherd-35B-A3B are trained on 32 NVIDIA H200 GPUs starting from Qwen3.5 checkpoints (chosen over Qwen3-VL for superior training stability). SFT trains for 3 epochs and selects the epoch-1 checkpoint where validation performance plateaus. The RL stage runs ~150 steps (~1 pass) of GRPO over a 2.9K train / 0.2K validation split using `verl` with an `SGLang` rollout backend: batch size 16, 8 rollouts per prompt at $T=1.0$ and $\text{top-}p=1.0$, learning rate $1\times 10^{-6}$, max prompt length 24,576 tokens, and max response length 512 tokens. The vision encoder remains frozen throughout RL, updating only the language backbone with a low-variance token-level KL penalty (coefficient $0.001$, applied as a loss term rather than in the reward) and no entropy bonus. The outcome reward gives $1.0$ for a correctly formatted and accurate verdict, $0.1$ for a correctly formatted wrong verdict, and $0.0$ for format violations.

## Key Experimental Results

### Main Results
The table below summarizes representative frontier closed models, strong open-weight models, and OS-Shepherd across `OSReward` (1,019 trajectories) and `OSReward-Hard` (284 trajectories), along with API-equivalent evaluation cost for the full set (Tables 1, 4, and 14):

| Judge | Access | Full Cost ($) | Full Acc | Full sRec | Full fRec | Full BalAcc | Hard Acc | Hard sRec | Hard fRec | Hard BalAcc |
|-------|--------|---------------|----------|-----------|-----------|-------------|----------|-----------|-----------|-------------|
| Claude-Opus-4-8 | closed | 86.04 | **89.7** | 91.1 | 88.9 | 90.0 | **69.7** | 69.8 | 69.7 | **69.7** |
| GPT-5.5 | closed | 45.44 | 89.5 | 91.8 | 87.8 | 89.8 | 67.3 | 66.3 | 67.7 | 67.0 |
| Claude-Opus-4-6 | closed | — | 89.5 | 92.7 | 87.7 | **90.2** | 67.3 | 72.1 | 65.2 | 68.6 |
| Gemini-3.1-Pro | closed | — | 87.9 | 90.2 | 86.2 | 88.2 | 61.6 | 61.6 | 61.6 | 61.6 |
| Gemini-3-Flash | closed | 2.02 | 87.0 | 96.6 | 79.8 | 88.2 | 57.0 | 86.0 | 44.4 | 65.2 |
| GPT-5-mini | closed | 2.17 | 86.1 | 93.8 | 80.2 | 87.0 | 56.3 | 79.1 | 46.5 | 62.8 |
| Kimi-K2.5 | open weights | 20.37 | 85.9 | 95.5 | 79.2 | 87.3 | 54.8 | 83.7 | 42.1 | 62.9 |
| Qwen3.5-397B-A17B | open weights | 7.96 | 85.8 | 95.2 | 78.6 | 86.9 | 58.5 | 91.9 | 43.9 | 67.9 |
| Qwen3.5-9B (base) | open weights | 1.36 | 76.7 | 98.9 | 59.9 | 79.4 | 39.4 | 97.7 | 14.1 | 55.9 |
| **OS-Shepherd-9B (Ours)** | open weights + data | **1.36** | 86.1 | 86.6 | 86.0 | 86.3 | 60.2 | 66.3 | 57.6 | 61.9 |
| Qwen3.5-35B-A3B (base) | open weights | — | 82.2 | 92.4 | 74.5 | 83.5 | 51.1 | 83.7 | 36.9 | 60.3 |
| **OS-Shepherd-35B-A3B (Ours)** | open weights + data | — | 85.6 | 85.0 | 86.2 | 85.6 | 62.7 | 68.6 | 60.1 | 64.3 |

On fine-grained quality grading (`OSReward-Multi`, Table 2), all judges perform markedly worse than on binary verification: GPT-5.5 and Claude-Opus-4-8 lead with only 63.5% and 60.8% combined macro-recall (66.7% and 65.6% AUC), OS-Shepherd-35B-A3B reaches 56.8% macro-recall (60.7% AUC), and OS-Shepherd-9B sits at 49.0% macro-recall (58.5% AUC).

### Ablation Study
The table below aggregates the Section 5 input, decoding, thinking, and ensembling ablations relative to the default main setting (last 5 screenshots, full text history, greedy decoding) alongside Table 15 thinking sweeps:

| Dimension | Perturbation | Impact on Binary Acc | Per-Trajectory Flip Rate / Key Observation |
|-----------|--------------|----------------------|--------------------------------------------|
| Text history | Drop all per-step thoughts & actions | **-7.2 pp avg** (multiples worse on Web) | **22.7% flips**, 3x larger than any visual change |
| Text history | Drop CoT thoughts only (keep actions) | -1.8 pp | 11.6% flips; action logs carry stronger signal than thoughts |
| Visual input | Last-3 / First-1+Last-2 / Drop click marker | < 0.5 pp (no trend over $N=1\ldots 16$; best at $N=5\text{--}9$) | 5-7% flips, at or below sampling noise floor |
| Decoding noise | Re-run same input at $T=0.7$ | Aggregate accuracy stable | 6-9% flips; single-trajectory reward labels are noisy |
| Thinking mode | Enable Thinking / Raise Reasoning Effort | Qwen3-VL-8B **+2.83 pp**; Claude-Opus-4-6 **+0.39 pp** | Gain shrinks monotonically as base judge gets stronger |
| Ensembling | Top-3 majority vote vs. pool Oracle | Majority vote ~+1 pp at several times cost | Strong judges herd ($\kappa \approx 0.71$); Oracle hits 99% |

### Key Findings
- **Narrative over-reliance drives universal leniency bias**: Across all 27 judges, over-accepts outnumber over-rejects 3 to 1, and accepting incomplete tasks accounts for roughly two-thirds of all errors (the #1 failure mode for every single judge at $\ge 48\%$ of its mistakes). Because judges rely heavily on text history rather than verifying screenshots, confident closing claims easily fool them.
- **OSReward-Hard exposes severe collapse and structured difficulty**: Every judge drops 20-43 pp on OSReward-Hard (mean falls to 52%, best reaches only 69.7%). Windows is the hardest platform and Android the easiest, while visually grounded perception and action failures are far harder to detect than text-legible planning errors.
- **Training-scale economics favor open de-biased judges**: For a modest online RL run (200 updates x batch 16 x 16 rollouts = 51,200 judge calls), Claude-Opus-4-8 costs ~$4,000 and GPT-5.5 ~$2,300, whereas OS-Shepherd-9B costs ~$68 in API-equivalent pricing (a 30-60x reduction) and is fully self-hostable.
- **De-biasing transfers to unseen benchmarks via recipe rather than parameter scale**: On held-out OSWorld, AndroidWorld, and WebArena (none in training), OS-Shepherd-9B is the top open judge and beats general open models up to Qwen3.5-397B-A17B (~44x larger), while scaling to OS-Shepherd-35B-A3B adds only 2.4 pp balanced accuracy on OSReward-Hard and none on the full set.

## Highlights & Insights
- **Turning an inference-time negative finding into a scalable data recipe**: Although multi-judge majority voting fails to meaningfully boost evaluation accuracy due to correlated errors ($\kappa \approx 0.71$), the authors exploit the fact that training curation can discard disagreements, turning multi-judge, multi-window consensus filtering into a 100K reasoning-annotated corpus with zero new human annotation.
- **Clean division of labor between SFT and GRPO**: SFT handles broad cross-platform trajectory comprehension, while a lightweight 150-step GRPO pass with a frozen vision tower focuses exclusively on ~3.1K recoverable false-success cases to relocate the decision boundary onto the balanced diagonal—a recipe easily transferable to other systematically biased verifier domains such as code or safety judging.
- **Exposing the gap between aggregate accuracy and per-trajectory label stability**: Minor visual changes or $T=0.7$ decoding leave aggregate benchmark accuracy nearly flat yet flip 5-9% of individual verdicts, highlighting that RL reward models require stability guarantees beyond headline accuracy.

## Limitations & Future Work
- **Fine-grained quality grading remains weak**: On OSReward-Multi, even frontier judges and OS-Shepherd achieve only 50-60% macro-recall on alignment and efficiency with noticeable calibration gaps (AUC consistently exceeds macro-recall), limiting direct use for dense efficiency-weighted rewards.
- **Trailing-window blindness on long-horizon runs**: Deep-dive analysis on OSWorld shows that beyond 16 steps, judge accuracy drops from 0.76 to 0.57 while the false-positive rate rises from 0.20 to 0.37 because the final five screenshots cannot verify earlier state changes; adaptive keyframe selection or hybrid environment probes are needed.
- **No end-to-end downstream CUA RL loop reported**: While OS-Shepherd demonstrates strong accuracy, cost savings, and cross-benchmark transfer as a judge, the paper does not yet close the loop by training a CUA policy with OS-Shepherd-9B as the live RL reward and measuring downstream task-success gains.

## Related Work & Insights
- **vs Web-Shepherd (Chae et al., 2025) & GUI-Shepherd (Chen et al., 2025a)**: Both target single-platform (web or mobile) pure-GUI process reward modeling with smaller corpora (40K/52K); OSReward spans web, desktop, and mobile with GUI+CLI support and releases both a 100K reasoning-annotated corpus and de-biased outcome reward models.
- **vs CUARewardBench (Lin et al., 2025) & AgentRewardBench (Lù et al., 2025)**: Prior judge benchmarks focus on single platforms and reuse existing benchmark instructions and trajectories, inheriting rollout and verifier noise; OSReward builds fresh initialized environments, multi-backbone rollouts, three-way human gold labels, and Hard/Multi diagnostic views.
- **vs OS-Themis (Li et al., 2026)**: OS-Themis also examines cross-platform GUI critics but relies on reused instructions without human-gold benchmark labels or open-weight reward models; this work isolates intrinsic VLM judging under a uniform protocol and releases self-hostable 9B/35B models.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Forms a tight end-to-end loop from clean benchmark construction and error diagnosis to agreement-filtered data curation and targeted RL de-biasing, though built on established SFT/GRPO primitives.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Evaluates 27 models across four platforms, comprehensive input/thinking/decoding/ensembling ablations, and three unseen external benchmarks.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp, well-structured narrative where every design choice in data curation and training follows directly from empirical diagnostic findings.
- Value: ⭐⭐⭐⭐⭐ High practical impact for the CUA community: OSReward establishes a trustworthy evaluation standard, and OS-Shepherd-100K plus the 9B model bring RL-scale reward modeling within an academic budget.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] CAVEAT: Towards Robust Computer-Use Agents in Incentive-Misaligned Environments](caveat_towards_robust_computer-use_agents_in_incentive-misaligned_environments.md)
- [\[ICLR 2027\] OSWorld 2.0: Benchmarking Computer Use Agents on Long-Horizon Real-World Tasks](osworld_20_benchmarking_computer_use_agents_on_long-horizon_real-world_tasks.md)
- [\[ICLR 2026\] ScaleCUA: Scaling Open-Source Computer Use Agents with Cross-Platform Data](../../ICLR2026/llm_agent/scalecua_scaling_open-source_computer_use_agents_with_cross-platform_data.md)
- [\[ICLR 2027\] CLASHarness: Benchmarking Multi-Agent Conflict in Computer Use via a Controllable and Verifiable Generation Pipeline](clasharness_benchmarking_multi-agent_conflict_in_computer_use_via_a_controllable.md)
- [\[CVPR 2026\] OS-Oracle: A Comprehensive Framework for Cross-Platform GUI Critic Models](../../CVPR2026/llm_agent/os-oracle_a_comprehensive_framework_for_cross-platform_gui_critic_models.md)

</div>

<!-- RELATED:END -->
