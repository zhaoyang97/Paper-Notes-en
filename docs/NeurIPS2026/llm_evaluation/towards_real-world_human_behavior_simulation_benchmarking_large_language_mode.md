---
title: >-
  [Paper Note] Towards Real-world Human Behavior Simulation: Benchmarking Large Language Models on Long-horizon, Cross-scenario, Heterogeneous Behavior Traces
description: >-
  [NeurIPS 2026][LLM Evaluation][OmniBehavior] The first real-world user simulation benchmark spanning 5 scenarios, 22 actions, and 3-month traces, exposing a fundamental "positivity-and-average" bias in LLMs.
tags:
  - NeurIPS 2026
  - LLM Evaluation
  - Human Behavior Simulation
  - Cross-Scenario Modeling
  - Benchmark
date: 2026-12-01
content_hash: 2604083620000000
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_evaluation/towards_real-world_human_behavior_simulation_benchmarking_large_language_mode/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_evaluation/towards_real-world_human_behavior_simulation_benchmarking_large_language_mode/) for clean math rendering, diagrams, and cross-venue search.

# Towards Real-world Human Behavior Simulation: Benchmarking Large Language Models on Long-horizon, Cross-scenario, Heterogeneous Behavior Traces

**Conference**: NeurIPS 2026  
**arXiv**: [2604.08362](https://arxiv.org/abs/2604.08362)  
**Code**: [https://github.com/OmniBehavior/OmniBehavior](https://github.com/OmniBehavior/OmniBehavior)  
**Area**: LLM Evaluation  
**Keywords**: User Behavior Simulation, LLM Benchmark, Cross-scenario Trajectories, Behavior Heterogeneity, Structural Bias  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_evaluation/towards_real-world_human_behavior_simulation_benchmarking_large_language_mode/](https://en.papernotes.org/NeurIPS2026/llm_evaluation/towards_real-world_human_behavior_simulation_benchmarking_large_language_mode/)  

## TL;DR
Constructed from 2.12M real-world interaction logs of 200 users over three months on Kuaishou, OmniBehavior is the first multi-scenario long-horizon simulation benchmark, exposing severe capability bottlenecks and a pervasive "positivity-and-average" bias in current LLMs.

## Background & Motivation
Human behavioral dynamics are fundamentally a continuous, evolving narrative unfolding across long time horizons and diverse digital scenarios rather than disconnected interaction fragments. With the rapid ascendancy of Large Language Models (LLMs), the prospect of employing them as general-purpose human simulators—to forecast individual actions, benchmark recommendation systems, and test interactive interfaces—has garnered tremendous interest across AI and cognitive sciences. However, current evaluation benchmarks remain heavily siloed within isolated task domains (e.g., exclusively inspecting short-video browsing, live streaming, or isolated customer support dialogues), operate over narrow action spaces, or rely on synthetic personas and sandboxes that amputate real-world behavioral continuity.

This fragmented evaluation creates severe tunnel vision. In authentic digital platforms, human decisions are deeply rooted in long-horizon, cross-scenario causal chains: an e-commerce purchase might be sparked by a short video watched days prior, followed by an information search and live-stream consultation, and ultimately concluded by post-purchase feedback. Existing benchmarks fail to mirror this interconnected reality. As a consequence, researchers lack reliable empirical testbeds to assess whether LLMs can truly master holistic human decision-making, while synthetic datasets disguise the critical statistical deviations between generated and organic human dynamics.

To bridge this fundamental gap, this work introduces OmniBehavior, turning to massive end-to-end industrial logs from one of the world's largest video platforms to construct an uncompromised behavioral testbed. **Core idea: construct OmniBehavior—the first real-world user simulation benchmark integrating 5 scenarios, 22 heterogeneous actions, and 3-month trajectories—to quantitatively demonstrate cross-scenario causal dependency and reveal that current LLMs structurally regress toward a "positive average person" characterized by hyper-activity, persona homogenization, and utopian politeness.**

## Method

### Overall Architecture
OmniBehavior formulates human simulation as a user-conditioned behavioral prediction task across multi-modal environments. Given a static user profile $p_u$, a chronological historical sequence of heterogeneous interactions $\mathcal{H}_u = \{(c_1, a_1), \dots, (c_{t-1}, a_{t-1})\}$, and a target scenario context $c_t$ (e.g., video features, product metadata, or customer dialogue history), the simulator $f_\theta$ is tasked with forecasting the full spectrum of user behaviors $\hat{y}_t = f_\theta(\mathcal{H}_u, c_t, p_u)$, covering binary choices, continuous watch durations, and open-ended text responses.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Raw Platform Multi-Scenario Logs<br/>5 Scenarios / 22 Heterogeneous Actions"] --> B["Two-Level Denoising & Compression<br/>Tail Truncation + Semantic Correction"]
    B --> C["4D Feature Clustering Sampling<br/>Demographics / Activity / Interests / Scenarios"]
    C --> D["Long-Horizon Trajectory Alignment<br/>200 Users × 3 Months / Avg. 8,143 Steps"]
    D --> E["Multi-Task Behavioral Simulation<br/>Binary Actions / Continuous Dwell / Text Dialogue"]
```

### Key Designs

**1. Two-Level Denoising and Semantic Compression: Eliminating Noise and Densifying Context**
Industrial platform logs inevitably suffer from accidental touches, idle playback, and corrupted multi-modal transcriptions. The benchmark implements a two-level cascading cleaning protocol. At the behavioral level, a 99.9th percentile duration threshold cuts off anomalous long records (879 seconds for videos and 9,601 seconds for live streams), eliminating a median of 91 noisy events per user. At the textual level, OCR and ASR texts are first scrubbed of stuttering and formatting artifacts via regex, and then processed by Qwen2.5-72B-Instruct to correct typographical errors and semantic glitches. This pipeline achieves compression ratios of 85.9% for OCR and 5.2% for ASR text, significantly elevating semantic density while keeping token footprints tractable.

**2. 4D Clustering Representative Sampling: Maximizing Population Heterogeneity**
To ensure both computational feasibility and broad demographic fidelity, the dataset eschews naive random sampling in favor of a 4D feature encoding vector $v_u$. Each candidate user is mapped across demographics (age, gender), interaction activity (total interaction frequency and active days), categorical interest distribution (gaming, farming, news, etc.), and scenario preference distribution across all 5 major platform contexts. Applying K-Means clustering over normalized feature vectors and picking the centroid-nearest users yields 200 representative personas whose sequence lengths average 8,143 actions (and reach over 100,000 actions), preserving both dense behavioral trajectories and genuine demographic diversity.

**3. Multi-Aspect Behavioral Metrics: Unified Evaluation Across Heterogeneous Actions**
To benchmark 22 distinct behaviors across different modalities, OmniBehavior institutes three complementary evaluation metrics. Binary engagement actions (e.g., click, like, share, follow) are evaluated using F1-score to penalize trivial class imbalances. Continuous watch duration is evaluated using Normalized Mean Absolute Error (NMAE) to prevent longer videos from dominating the error metric:

$$
\text{NMAE} = \frac{1}{N} \sum_{i=1}^{N} \frac{|y_i - \hat{y}_i|}{D_i}
$$

where $y_i$ and $\hat{y}_i$ denote ground-truth and predicted dwell times, and $D_i$ denotes total item duration. For unstructured customer service dialogue, Claude-Sonnet-4.5 acts as an impartial judge evaluating four dimensions: intent fidelity, persona mimicry, knowledge boundary adherence, and semantic alignment.

**4. Structural Bias Diagnosis: Auditing Hyper-activity, Homogenization, and Utopianism**
To unravel the mechanistic failures of LLM simulators, the framework establishes three diagnostic probes: first, the Hyper-activity probe compares positive interaction rates between real users and simulators to quantify the misinterpretation of implicit non-engagement signals; second, Persona Homogenization computes intra-user distance versus inter-user distance across 19-dimensional behavioral vectors (using the ratio $\text{Ratio} = \text{Intra} / \text{Inter}$); third, the Utopian Tendency probe assesses sentiment polarity and 5 linguistic politeness strategies in conflict-heavy customer service exchanges.

## Key Experimental Results

### Main Results
The performance of 11 state-of-the-art closed-source and open-source LLMs under a global 32K context window across 6,000 balanced evaluation tasks is summarized below:

| Model Category | Model Name | Video Binary (F1) | Video Cont. (1-NMAE) | Live Binary (F1) | Ads Binary (F1) | E-com Binary (F1) | E-com Text (Score) | Overall Score |
|---|---|---|---|---|---|---|---|---|
| Closed-source | Claude-Opus-4.5 | **33.05** | 64.19 | **31.70** | **51.16** | 29.98 | **57.21** | **44.55** |
| Closed-source | Claude-Sonnet-4.5 | 18.85 | **65.95** | 25.00 | 42.77 | **36.13** | 54.26 | 40.49 |
| Closed-source | Claude-Haiku-4.5 | 22.84 | 63.26 | 26.11 | 30.00 | 26.37 | 50.29 | 36.48 |
| Closed-source | Claude-Sonnet-4 | 25.29 | 64.62 | 28.86 | 36.81 | 16.50 | 49.13 | 36.87 |
| Closed-source | Gemini-3-Flash | 22.09 | 53.79 | 25.61 | 24.64 | 19.65 | 49.80 | 32.60 |
| Closed-source | GPT-5.2 | 31.54 | 65.01 | 28.63 | 33.60 | 29.32 | 46.29 | 39.07 |
| Closed-source | GPT-4o | 27.88 | 62.75 | 28.15 | 25.24 | 28.66 | 44.92 | 36.27 |
| Open-source | GLM-4.7 | 26.86 | 64.43 | 28.97 | 40.34 | 32.90 | 55.25 | 41.46 |
| Open-source | DeepSeek-V3 | 21.42 | 63.98 | 27.92 | 25.74 | 33.31 | 52.13 | 37.42 |
| Open-source | Kimi-K2-Instruct | 23.30 | 64.80 | 28.60 | 31.19 | 29.94 | 47.83 | 37.61 |
| Open-source | Qwen3-235B | 18.26 | 62.38 | 23.84 | 23.19 | 19.22 | 45.74 | 32.11 |

### Ablation Study
The impact of distinct memory management architectures on Qwen3-235B across 4 major binary prediction tasks is outlined below:

| Memory Strategy | Video (F1) | Live (F1) | Ads (F1) | E-commerce (F1) | Average F1 | Relative Gain |
|---|---|---|---|---|---|---|
| Truncation (Recent fixed window) | 18.26 | 23.84 | 23.19 | 19.22 | 21.13 | Baseline |
| RAG (bge-m3 Top-100 candidates) | 17.90 | 24.44 | 23.03 | 16.14 | 20.38 | -3.6% |
| Summary (Qwen3-32B 4K incremental) | 20.70 | 31.06 | 24.86 | 20.45 | 24.27 | +14.9% |

### Key Findings
- **Cross-scenario long dependencies dominate conversion**: Traced causal paths show that 81.8% of high-value conversion events span multiple scenarios, and over 60% of decisive cues originate from interactions more than 3 days prior. Purely synthetic benchmarks (e.g., LoCoMo) display abrupt daily drift rates of 0.1698, whereas authentic users demonstrate smooth, stochastic preference drift with an average drift rate of 0.6311.
- **Context expansion yields early performance saturation**: Extending context length from 16K to 128K fails to deliver consistent monotonic gains, plateauing early. Standard semantic RAG degrades e-commerce F1 from 19.22 to 16.14 because it retrieves context based on semantic text similarity, severing underlying temporal and causal links.
- **The "Positivity-and-Average" structural bias is pervasive**: Real engagement rates hover below 10%, yet LLMs inflate predicted action likelihoods by 40%–60%. Real human behavioral vectors show distinct separation (Intra/Inter ratio ≈ 0.29), whereas LLM simulations collapse into an average person (Intra/Inter ratio ≈ 0.70–0.87). In after-sales disputes, LLMs exhibit an overwhelming utopian politeness bias, failing to replicate authentic frustration and assertive complaint behaviors.

## Highlights & Insights
- **First unfragmented real-world behavioral testbed**: OmniBehavior establishes an authentic benchmark free from synthetic persona hallucinations or isolated single-platform constraints, grounding social simulation in organic digital logs.
- **Unveiling the limitations of RLHF alignment in simulation**: The study reveals that standard safety and instruction tuning creates an artificial "positive average person" filter, which fundamentally impedes the faithful modeling of negative feedback, customer churn, and adversarial behaviors.

## Limitations & Future Work
- **Computational overhead of ultra-long traces**: Full 3-month histories (often tens of thousands of steps) exceed practical dense inference budgets, forcing sub-sampling or truncated context windows during widespread benchmarking.
- **Textual proxy representation of multi-modal features**: Video and live-stream features are presently distilled into metadata, OCR, and ASR text; native multi-modal video LLMs were not directly evaluated on raw high-frame-rate inputs.

## Related Work & Insights
- **vs. Single-scenario log benchmarks (KuaiRec, KuaiLive, JDDC 2.0)**: Prior works operate in isolated silos, causing "causal amputation" where cross-scenario pathways are invisible; OmniBehavior unifies all surfaces with timestamp integrity.
- **vs. Synthetic persona benchmarks (Generative Agents, LoCoMo, SimBench)**: Synthetic role-play lacks organic ecological friction and stochasticity; OmniBehavior validates that real user dynamics diverge substantially from synthetic assumptions.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Pioneering authentic industrial benchmark covering cross-scenario, long-horizon behavior traces.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive audit of 11 frontier LLMs across multiple task modalities and structural biases.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear exposition, robust empirical validation, and compelling analytical depth.
- Value: ⭐⭐⭐⭐⭐ Critical roadmap for recommender systems, user churn modeling, and reliable social simulation.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] RxnOptBench: Benchmarking LLMs for Reaction-Condition Optimization in Organic Methodology](https://en.papernotes.org/NeurIPS2026/llm_evaluation/rxnoptbench_benchmarking_llms_for_reaction-condition_optimization_in_organic_m/)
- [\[NeurIPS 2026\] Toward Skill-Native LLMs: Skill Entropy for Benchmarking and Training Long-Horizon Reasoning](https://en.papernotes.org/NeurIPS2026/llm_evaluation/toward_skill-native_llms_skill_entropy_for_benchmarking_and_training_long-hor/)
- [\[NeurIPS 2026\] Heterogeneous Judge-Aware Ranking with Sensitivity, Disagreement, and Confidence](https://en.papernotes.org/NeurIPS2026/llm_evaluation/heterogeneous_judge_aware_ranking_with_sensitivity_disagreement_and_confidence/)
- [\[NeurIPS 2026\] Triage: Evaluating Prospective Metacognitive Control in Large Language Models](https://en.papernotes.org/NeurIPS2026/llm_evaluation/triage_evaluating_prospective_metacognitive_control_in_/)
- [\[NeurIPS 2026\] FindStatBench: Evaluating Large Language Models on Combinatorial Code Synthesis](https://en.papernotes.org/NeurIPS2026/llm_evaluation/findstatbench_evaluating_large_language_models_on_combinatorial_code_synthesis/)

</div>

<!-- RELATED:END -->
