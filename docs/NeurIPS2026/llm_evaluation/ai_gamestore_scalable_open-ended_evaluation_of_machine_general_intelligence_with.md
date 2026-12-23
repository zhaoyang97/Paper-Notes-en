---
title: >-
  [Paper Note] AI GameStore: Scalable Open-Ended Evaluation of Machine General Intelligence with Interactive Games
description: >-
  [NeurIPS 2026][Others][AGI Evaluation] Sourcing and synthesizing 100 standardized interactive games from commercial stores via human-in-the-loop LLMs to reveal frontier VLMs achieving <10% of human median performance.
tags:
  - LLM Evaluation
  - Others
  - AGI Evaluation
  - Multimodal VLM
  - Interactive Games
date: 2026-10-29
content_hash: 8c214d75bb535fec
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_evaluation/ai_gamestore_scalable_open-ended_evaluation_of_machine_general_intelligence_with/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_evaluation/ai_gamestore_scalable_open-ended_evaluation_of_machine_general_intelligence_with/) for clean math rendering, diagrams, and cross-venue search.

# AI GAMESTORE: Scalable, Open-Ended Evaluation of Machine General Intelligence with Human Games

**Conference**: NeurIPS 2026  
**arXiv**: [2602.17594](https://arxiv.org/abs/2602.17594)  
**OpenReview**: [https://openreview.net/forum?id=zFv5xwDcsy](https://openreview.net/forum?id=zFv5xwDcsy)  
**Code**: [https://aigamestore.org](https://aigamestore.org)  
**Area**: LLM Evaluation  
**Keywords**: General Artificial Intelligence Evaluation, Interactive Game Benchmark, Multimodal Foundation Models, Cognitive Profiling, Open-Ended Environment Synthesis  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_evaluation/ai_gamestore_scalable_open-ended_evaluation_of_machine_general_intelligence_with/](https://en.papernotes.org/NeurIPS2026/llm_evaluation/ai_gamestore_scalable_open-ended_evaluation_of_machine_general_intelligence_with/)  

## TL;DR
To overcome the rapid saturation and narrow scope of static AI benchmarks, this paper proposes evaluating machine general intelligence across the open-ended "Multiverse of Human Games" via AI GAMESTORE—a platform that sources, synthesizes, and adapts commercial games using LLMs with humans in the loop, showing that frontier VLMs achieve less than 10% of median human performance on 100 games.

## Background & Motivation
Human general intelligence thrives in dynamic, open-ended environments by rapidly acquiring new skills, simulating hypothetical outcomes, and mastering unfamiliar problem domains. Evaluating whether machine systems approach human-level cognitive versatility remains a foundational challenge in modern AI. However, conventional benchmarks largely assess narrow capabilities across static tasks, such as board games, language understanding, symbolic mathematics, or competitive code generation. Even extensive multi-task suites inevitably suffer from dataset saturation, narrow domain coverage, and pervasive risks of training data contamination as foundation models explicitly or implicitly optimize toward static evaluation objectives.

While evaluating agents on video games has a rich history in reinforcement learning and cognitive science, directly benchmarking against commercial digital video games faces formidable engineering and methodological roadblocks: strict intellectual property and licensing restrictions, extreme software heterogeneity across game engines and operating systems, privacy and distribution barriers regarding human play logs, API response latency mismatches in frontier reasoning models, and opaque training corpuses that obscure whether a game has already been memorized. Meanwhile, procedural toy benchmarks often generate synthetic environments that lack the structured pedagogical value, affordance diversity, and intrinsic engagement found in real games.

This work argues that the space of all conceivable human games—the "Multiverse of Human Games"—serves as an ideal evaluative proxy for human-like general intelligence because games are cultural artifacts evolved precisely to miniature and train the multi-faceted cognitive skills required in the open physical and social world. **Core idea: develop AI GAMESTORE as an open-ended meta-benchmark platform that synthesizes containerized, copyright-free game environments from top digital marketplaces via LLMs and human-in-the-loop refinement, evaluating foundation models against human baselines under standardized interaction constraints and a fine-grained cognitive taxonomy.**

## Method

### Overall Architecture
AI GAMESTORE establishes a continuous, four-stage procedural pipeline designed to harvest, synthesize, profile, and benchmark standardized interactive environments adapted from popular commercial digital games.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Digital Marketplaces Sourcing<br/>Apple App Store / Steam Top Charts"] --> B["Stage 1: Sourcing & LLM Suitability Filtering"]
    B --> C["Stage 2: Code Synthesis & Human-in-the-Loop Refinement"]
    C --> D["Stage 3: Multi-Dimensional Cognitive Demand Profiling"]
    D --> E["Stage 4: Standardized Harness & Human-Aligned Evaluation"]
    E --> F["Benchmark Diagnostics & Outputs<br/>Cognitive Bottleneck Mapping / Novel Game Variants"]
```

### Key Designs

**1. Sourcing and LLM Suitability Filtering: Grounding Tasks in Human Preference Distributions**

To ensure that the benchmark reflects authentic human engagement rather than arbitrary rule combinations, the platform samples 7,500 candidate titles across five major genres (action, adventure, casual, puzzle, and board) across 15 countries from the Apple App Store, alongside the top 500 Indie games on Steam. The pipeline first applies popularity thresholds, requiring candidates to possess at least 10,000 public reviews with average user ratings exceeding 4.5 out of 5. Next, an LLM judge (Gemini 2.5 Flash) scores each candidate on a 100-point suitability rubric across four core criteria: whether core mechanics can be grasped and experienced within minutes, technical feasibility of reimplementation in lightweight web canvas graphics, existence of a clear quantifiable continuous score metric, and independence from complex domain-specific rules (such as specific regional card games). This screening yields 100 highly representative, diverse human games for synthesis.

**2. Code Synthesis and Human-in-the-Loop Refinement: Robust Web Containerization and Mechanics Mutation**

To eliminate external runtime dependencies and proprietary licensing restrictions, all games are generated as standalone JavaScript / p5.js environments (augmented with three.js and matter.js for 3D projection and rigid-body physics). Prompted with structured natural language specifications, Claude Sonnet 4.5 generates an initial codebase (Version 0). The codebase first undergoes automated unit testing via synthetic interaction scripts to detect syntactic exceptions and unhandled input states. Subsequently, human evaluators enter an interactive feedback loop: participants play the game in a web harness, identify visual bugs, gameplay rhythm issues, or collision glitches, and submit natural language feedback for the LLM to patch (averaging 4.7 refinement cycles and approximately 30 minutes per game). Furthermore, human evaluators can propose novel rule mutations (e.g., adding field-of-view occlusion mechanics to adversarial NPCs), spawning diverse variants to thwart benchmark memorization.

**3. Multi-Dimensional Cognitive Demand Profiling: Disentangling Latent Failure Modes**

To convert raw scores into white-box cognitive diagnostics, each finalized game is characterized across seven core cognitive dimensions: Visual Processing (VP), Spatial-temporal Coordination (ST), Memory (ME), Planning (PL), World Model Learning (WM), Physical Reasoning (PH), and Social Reasoning (SO). Each dimension is governed by an explicit 6-point scoring rubric ranging from level 0 (completely absent) to level 5 (requiring extreme proficiency). Three expert annotators evaluate each game independently according to natural language rubrics, followed by formal consensus deliberation to resolve edge-case discrepancies. This structured cognitive profiling allows the benchmark to systematically isolate whether an agent fails due to perceptual noise, motor mistiming, or defective causal hypothesis formulation.

**4. Standardized Harness and Human-Aligned Evaluation: Latency-Invariant Gameplay Protocol**

To bridge the stark latency gap between human motor reaction times and multi-second API inference latencies in frontier reasoning models, the platform introduces a discrete-time pausing harness. Every real-time second of simulation is paused while the environment packages an observation bundle: the current screenshot, textual gameplay controls, the agent's persistent scratchpad, and recent action histories. The model returns three components: an analytical chain of thought, an updated scratchpad tracking internal beliefs, and a list of five discrete action blocks corresponding to five consecutive 0.2-second execution windows (supporting single taps, continuous holds, and level restarts). Human participants ($N = 106$, recruited via Prolific under MIT IRB approval) and models are given an identical budget of 120 active game seconds. Performance is calibrated against human median scores using clipped normalization:

$$\text{Normalized Score} = \text{clip}\left(100 \times \frac{\text{Raw Game Score}}{\text{Human Median Score}}, 1, 10000\right)$$

### Loss & Training
This work presents a zero-shot black-box and grey-box capability evaluation suite; no parameters are tuned or fine-tuned. Model evaluations are conducted under vendor-recommended standard deployment parameters (default temperature and native adaptive reasoning / thinking modes enabled), averaged across three independent full-episode runs per game to mitigate stochastic sampling variance.

## Key Experimental Results

### Main Results
The primary benchmark assesses seven frontier vision-language models against 106 human participants across all 100 synthesized games, measuring both human-relative score performance and computational runtime.

| Model / Agent | Geometric Mean Score [95% CI] | Median Score [95% CI] | Runtime / Overhead Ratio | Ratio Outperforming Human Median |
|---|---|---|---|---|
| Human Median Baseline | 100.0 | 100.0 | 120s (1.0×) | - |
| GPT-5.2 | 8.26 [5.93, 11.28] | 10.70 [5.57, 17.09] | > 1400s (~12×) | ~5% |
| Claude-Opus-4.5 | 7.74 [5.50, 10.68] | 8.63 [4.02, 17.86] | > 1500s (~13×) | ~4% |
| Gemini-2.5-Pro | 7.49 [5.36, 10.28] | 12.40 [4.78, 18.10] | > 1600s (~14×) | ~6% |
| Gemini-2.5-Flash | 7.07 [5.07, 9.69] | 7.32 [4.03, 13.72] | > 1200s (~10×) | ~3% |
| GPT-5-mini | 6.13 [4.44, 8.39] | 6.36 [2.01, 14.97] | > 1200s (~10×) | ~2% |
| Llama-4-Maverick | 5.91 [4.26, 7.80] | 6.50 [3.94, 11.31] | > 1300s (~11×) | ~2% |
| Qwen-3-VL-32B | 4.68 [3.39, 6.41] | 3.50 [0.00, 7.41] | > 1200s (~10×) | ~1% |

### Ablation Study & Capability Breakdown
Evaluating normalized performance stratified across cognitive capability demands (thresholded at demand level $\ge 1$) reveals clear operational bottlenecks in current multimodal foundation models.

| Cognitive Demand Dimension | Game Count | Top Frontier Models Normalized Range | Human Relative Baseline | Primary Failure Mode |
|---|---|---|---|---|
| Visual Processing (VP $\ge 1$) | 98 | 7.5 – 9.0 | 100.0 | Baseline object localization is functional |
| Spatial-temporal Coordination (ST $\ge 1$) | 82 | 6.0 – 8.0 | 100.0 | Discrete chunking partially mitigates timing constraints |
| Physical Reasoning (PH $\ge 1$) | 48 | 4.5 – 6.5 | 100.0 | Deficits in predicting parabolic trajectories & momentum |
| Social Reasoning (SO $\ge 1$) | 28 | 3.5 – 5.5 | 100.0 | Inability to attribute intent to moving adversarial agents |
| Working Memory (ME $\ge 1$) | 14 | 1.5 – 3.0 | 100.0 | Inadequate state maintenance across sequential timesteps |
| Long-Horizon Planning (PL $\ge 1$) | 42 | 2.0 – 3.5 | 100.0 | Combinatorial search collapse under branching choices |
| World Model Learning (WM $\ge 1$) | 26 | 1.0 – 2.5 | 100.0 | Inability to formulate active epistemic exploration probes |

To rule out the hypothesis that low performance is merely an artifact of motor execution latency under the step-pausing harness, the authors conducted an ablation isolating games requiring minimal spatial-temporal coordination (ST demand score $\le 2$, including turn-based puzzles). Frontier models exhibited virtually identical aggregate normalized scores (8.0 – 9.5), confirming that perceptual-motor reaction speed is not the primary bottleneck.

### Key Findings
- **Pronounced Bimodal Score Distribution**: Model performance exhibits a bifurcated distribution across the 100 games. On roughly 60% of simpler casual games, models make modest progress and occasionally surpass humans on trivial clicker mechanics; however, on 35%–40% of games, all tested models fail entirely, scoring under 1% of the human median.
- **Critical Memory and World Model Deficits**: Current VLMs suffer catastrophic drop-offs in games that require maintaining partial-observability state information (Memory) or discovering unstated causal mechanics through interactive trial-and-error (World Model Learning), showing that scratchpads cannot substitute for genuine episodic memory.
- **Failure in Multi-Capability Integration**: While models achieve moderate relative performance on games heavily reliant on a single cognitive capability, performance collapses exponentially as the number of simultaneous cognitive demands increases, highlighting severe architectural limitations in coordinating perception, memory, and sequential planning.

## Highlights & Insights
- **Grounding General Intelligence in the Teleology of Human Play**: Rather than evaluating on artificial synthetic puzzles, this work argues from evolutionary anthropology that human games represent culturally distilled, highly efficient micro-worlds designed specifically to build open-ended survival and adaptation skills.
- **Cost-Effective, Continual Benchmark Generation**: Combining commercial marketplace sourcing with LLM code synthesis and human-in-the-loop refinement creates an open-ended engine that can generate a finalized, fully playable sandbox environment in 30 minutes, establishing a scalable defense against benchmark contamination.
- **White-Box Capability Diagnostics**: The combination of explicit multi-dimensional cognitive demand rubrics and structured interaction traces transforms game evaluation from an uninformative leaderboard into a pinpoint diagnostic platform for latent cognitive weaknesses.

## Limitations & Future Work
- **Constraint to Casual and Short-Horizon Titles**: The initial 100-game suite primarily targets games playable within two minutes, leaving open the evaluation of deep narrative, long-horizon resource management, and multi-hour strategic planning.
- **Simplistic Adversarial and Social Agents**: Most simulated NPCs rely on basic finite-state mechanics, limiting the platform's ability to rigorously stress-test recursive mentalizing and Theory of Mind in complex multi-agent competition or collaboration.
- **Reliance on Human Feedback for Quality Control**: While LLMs synthesize the underlying code, level difficulty tuning and mechanics verification still require human intervention; developing automated curiosity-driven and game-fun verifiers remains an important future goal.

## Related Work & Insights
- **vs. GVGAI / ALE (Arcade Learning Environment)**: Traditional video game benchmarks rely on fixed, legacy Atari/VGDL environments with static game distributions; AI GAMESTORE continuously regenerates and adapts modern human-designed games to prevent saturation.
- **vs. VideoGameBench / Balrog**: Prior efforts targeting commercial games often encounter severe installation overheads, API latency crashes, and proprietary licensing walls; AI GAMESTORE resolves this via standardized, lightweight, containerized p5.js environments paired with a paused-time harness.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Groundbreaking conceptualization of the Multiverse of Human Games paired with an open-ended synthesis pipeline.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorous comparative benchmarking of 7 frontier VLMs alongside 106 human players with multi-dimensional cognitive profiling.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear framing, mathematically and conceptually rigorous diagnostic analysis.
- Value: ⭐⭐⭐⭐⭐ Provides an extensible, living evaluation foundation directly addressing the saturation and contamination crisis in AGI benchmarking.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] AutoLibra: Agent Metric Induction from Open-Ended Human Feedback](../../ICLR2026/llm_evaluation/autolibra_agent_metric_induction_from_open-ended_human_feedback.md)
- [\[NeurIPS 2026\] Don't Claim Benchmark-Oriented Optimization Improves General Coding Capability — Diverse Evaluation Is Required](https://en.papernotes.org/NeurIPS2026/llm_evaluation/dont_claim_benchmark_oriented_optimization_improves_general_coding_capability_di/)
- [\[ACL 2026\] Automated Creativity Evaluation of Language Models Across Open-Ended Tasks](../../ACL2026/llm_evaluation/automated_creativity_evaluation_of_language_models_across_open-ended_tasks.md)
- [\[ICML 2026\] From Human-Level AI Tales to AI Leveling Human Scales](../../ICML2026/llm_evaluation/from_human-level_ai_tales_to_ai_leveling_human_scales.md)
- [\[ICLR 2026\] An Open-Ended Benchmark and Formal Framework for Adjuvant Research with MLLM](../../ICLR2026/llm_evaluation/an_open-ended_benchmark_and_formal_framework_for_adjuvant_research_with_mllm.md)

</div>

<!-- RELATED:END -->
