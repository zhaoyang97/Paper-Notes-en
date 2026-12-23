---
title: >-
  [Paper Note] Towards Real-world Human Behavior Simulation: Benchmarking Large Language Models on Long-horizon, Cross-scenario, Heterogeneous Behavior Traces
description: >-
  [NeurIPS 2026][LLM Evaluation][User Behavior Simulation] Introduces OmniBehavior, the first user simulation benchmark built entirely on 2.12M real-world interaction logs from Kuaishou across 5 scenarios, revealing critical structural biases (hyper-activity, persona homogenization, and utopian bias) in current LLMs.
tags:
  - NeurIPS 2026
  - LLM Evaluation
  - User Behavior Simulation
  - Large Language Models
  - Benchmark
date: 2026-10-30
content_hash: 52a514d28906352c
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_evaluation/towards_real-world_human_behavior_simulation_benchmarking_large_language_models_/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_evaluation/towards_real-world_human_behavior_simulation_benchmarking_large_language_models_/) for clean math rendering, diagrams, and cross-venue search.

# Towards Real-world Human Behavior Simulation: Benchmarking Large Language Models on Long-horizon, Cross-scenario, Heterogeneous Behavior Traces

**Conference**: NeurIPS 2026  
**arXiv**: [2604.08362](https://arxiv.org/abs/2604.08362)  
**Paper**: [https://arxiv.org/abs/2604.08362](https://arxiv.org/abs/2604.08362) [https://openreview.net/forum?id=vRhFNoAPNv](https://openreview.net/forum?id=vRhFNoAPNv)  
**Code**: [https://OmniBehavior.github.io](https://OmniBehavior.github.io)  
**Area**: LLM Evaluation  
**Keywords**: user behavior simulation, LLM benchmarking, cross-scenario causal chains, structural bias, authentic interaction traces  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_evaluation/towards_real-world_human_behavior_simulation_benchmarking_large_language_models_/](https://en.papernotes.org/NeurIPS2026/llm_evaluation/towards_real-world_human_behavior_simulation_benchmarking_large_language_models_/)  

## TL;DR
Constructed from 2.12 million authentic interaction logs of 200 representative users over three months on the Kuaishou platform, OmniBehavior establishes the first user simulation benchmark spanning long horizons, multiple business scenarios, and heterogeneous actions, systematically benchmarking 11 state-of-the-art LLMs and uncovering their intrinsic "positivity-and-average" structural bias.

## Background & Motivation
Building general-purpose user simulators has long been an ambitious goal across human-computer interaction, behavioral economics, cognitive science, and recommender systems. With large language models (LLMs) exhibiting remarkable versatility in role-playing, reasoning, and intent understanding, there is a surging interest in deploying LLMs as digital twins of authentic users to evaluate interactive systems, conduct offline policy auditing, and test recommendation algorithms in counterfactual environments. Nevertheless, existing user simulation benchmarks remain predominantly confined to isolated scenarios (e.g., exclusively focusing on short-video feeds, live-stream rooms, or e-commerce dialogues) or synthetic interactions produced by rule-based agents and simulated prompts. Their action spaces are largely limited to simplistic, homogeneous signals like binary clicks or views, which sharply diverge from the nuanced complexity of real-world human behavior.

Authentic human activity in the digital space is never a disjointed sequence of isolated atoms; instead, it unfolds as a continuous narrative spanning extended timeframes and heterogeneous business scenarios. In a modern content-and-commerce ecosystem, a consumer's purchasing decision is frequently sparked by interest cultivated through informational short videos watched days or weeks prior, nurtured by active search queries, finalized within a live-stream shopping room, and followed by emotionally charged customer-service inquiries. Confining simulator evaluations to narrow, short-session snapshots effectively results in "causal amputation" and tunnel-vision profiling. Furthermore, in the absence of comprehensive industrial-scale benchmarks grounded in longitudinal real-world data, the research community lacks the empirical grounding required to rigorously assess whether frontier LLMs can faithfully replicate authentic human decision logic.

To bridge this fundamental gap, this work leverages the multi-scenario industrial ecosystem of Kuaishou to gather unbroken, multimodal behavioral traces over a three-month horizon, examining the capability bounds and systematic distortions of LLMs under ultra-long contexts and heterogeneous action spaces. **Core idea: construct OmniBehavior, the first user simulation benchmark built entirely on authentic industrial interaction traces spanning 5 major scenarios and 22 heterogeneous actions, demonstrating the indispensability of long-horizon cross-scenario causal chains and diagnosing the pervasive "positivity-and-average" structural bias in contemporary LLM-based user simulators.**

## Method

### Overall Architecture
OmniBehavior implements an end-to-end evaluation pipeline that spans industrial-scale log extraction, two-level data curation, multi-dimensional representative user sampling, user-conditioned heterogeneous action prediction, and systematic structural bias diagnosis. Grounded in continuous interaction histories spanning three months (September 1 to November 30, 2025) across 200 representative users and 2.12 million events, the benchmark encompasses five primary product surfaces: Short Video Browsing, Live Streaming, Commercial Advertising, E-commerce (including multi-turn customer service dialogues), and In-App Search. Taking a user profile, longitudinal historical action sequences, and multimodal scenario contexts as inputs, the benchmark tasks LLMs with jointly predicting binary engagement choices, continuous consumption durations, and natural language dialogue responses.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Raw Industrial Interaction Logs<br/>Video / Live / Ads / E-commerce / Search"] --> B["Multi-Scenario Aggregation & Temporal Alignment<br/>Timestamp-based interleaving + multimodal metadata fusion"]
    B --> C["Two-Level Denoising & Multi-Axis K-Means User Sampling<br/>Duration truncation / LLM text filtering + 4-axis centroid selection"]
    C --> D["User-Conditioned Heterogeneous Simulation Task Construction<br/>Historical context conditioning → binary / continuous / text prediction"]
    D --> E["Benchmarking SOTA LLM Simulators<br/>11 closed & open models under 32k-128k context windows"]
    E --> F["Positivity-and-Average Structural Bias Diagnostic Protocol<br/>Hyper-activity + persona homogenization + utopian bias analysis"]
    F --> G["Actionable High-Fidelity Human Simulation Baselines"]
```

### Key Designs

**1. Multi-Scenario Aggregation & Temporal Alignment: Overcoming Single-Scenario Tunnel Vision**

Single-scenario footprints inherently suffer from severe tunnel vision, failing to capture holistic user preferences. OmniBehavior addresses this by extracting raw interaction events across five distinct functional surfaces on Kuaishou (Video, Live, Ads, E-commerce, Search) and interleaving them chronologically based on precise millisecond timestamps to reconstruct unified lifelong behavioral trajectories. Each interaction candidate is augmented with rich multimodal metadata, including titles, detailed product parameters, OCR text, ASR audio transcripts, video durations, and global exposure/play/purchase metrics. Statistical analysis reveals that incorporating additional scenarios steadily expands unique interest categories and keywords by 20%–30% per added surface, demonstrating that multi-scenario aggregation is a fundamental prerequisite for eliminating profiling bias and capturing stable human preferences.

**2. Two-Level Denoising & Multi-Axis K-Means User Sampling: Balancing Ecological Fidelity with Computational Feasibility**

Raw platform logs inherently contain substantial operational noise, accidental clicks, and background idle playback. To safeguard data quality, OmniBehavior adopts a two-level cleaning protocol: at the behavioral level, interaction durations are truncated using the 99.9th percentile threshold (879s for short videos and 9,601s for live streams), eliminating a median of 91 outlier interactions per user; at the textual level, OCR and ASR texts are cleaned through regex rules and refined using Qwen2.5-72B-Instruct to remove typos, stuttering, and malformed characters, achieving compression ratios of 85.9% on OCR and 5.2% on ASR while preserving high semantic density. To select an informative yet computationally manageable evaluation cohort, users are represented by normalized feature vectors across four axes: demographics (age, gender), activity level (total events, active days), interest distribution across creator genres, and scenario preferences across the five surfaces. K-Means clustering partitions the population, and users closest to the cluster centroids are sampled, yielding 200 representative users (sequence lengths ranging from 50 to over 100,000 steps, averaging 8,143 steps). Finally, a locally hosted Qwen3-235B sanitizes personally identifiable information (PII) using semantic placeholders (`<NAME>`, `<PHONE>`, `<ADDRESS>`) alongside toxicity filtering.

**3. User-Conditioned Heterogeneous Simulation Task Construction: Unified Formulation for Multi-Modal Action Spaces**

The benchmark formalizes user behavior simulation as conditional probability estimation: given user demographics $p_u$, chronological historical interaction trajectory $\mathcal{H}_u = \{(c_1, a_1), \dots, (c_{t-1}, a_{t-1})\}$, and candidate scenario context $c_t$, the simulator $f_\theta$ predicts realized user behaviors $y_t$:
$$\hat{y}_t = f_\theta(\mathcal{H}_u, c_t, p_u)$$
To accommodate diverse decision dynamics, actions are partitioned into three evaluation tracks:
- **Binary Engagement Behaviors** (e.g., like, collect, share, follow, purchase, add-to-cart): formulated as binary classification and evaluated via the $F_1$-score to handle class imbalance;
- **Continuous Consumption Behaviors** (watch duration in video browsing): to eliminate inherent bias favoring longer videos in unweighted absolute errors, the benchmark introduces Normalized Mean Absolute Error (NMAE), scaling absolute deviations by total video duration $D_i$:
$$\text{NMAE} = \frac{1}{N}\sum_{i=1}^{N} \frac{|y_i - \hat{y}_i|}{D_i}$$
- **Textual Dialogue Behaviors** (customer service dispute handling): evaluated via Claude-Sonnet-4.5 as an automated judge across four criteria: intent fidelity, persona mimicry, knowledge boundary adherence, and semantic alignment.

**4. Positivity-and-Average Structural Bias Diagnostic Protocol: Deconstructing Simulation Pathology**

Beyond conventional accuracy metrics, the benchmark introduces a three-pronged diagnostic protocol to uncover the root causes of simulation divergence:
- **Hyper-activity Bias**: compares positive interaction rates between real users and simulated agents across all actions, measuring the degree to which simulators inflate engagement tendencies;
- **Persona Homogenization**: constructs 19-dimensional behavioral vectors based on fine-grained action frequencies, computing the intra-user distance across temporal segments versus the inter-user distance across individuals. Real cohorts display pronounced individuality (Inter $\gg$ Intra, ratio $\approx 0.29$), whereas simulated cohorts exhibit severe distributional overlap (ratio $\approx 0.70$–$0.87$), indicating a collapse into a generic "average persona";
- **Utopian Bias**: evaluates affective realism by mapping conversational utterances to sentiment polarities in $\{-1, 0, 1\}$ and scoring five dimensions of computational politeness: politeness markers, hedging, blame avoidance, emotional control, and face-saving strategies, diagnosing whether safety alignment creates sanitized, non-confrontational agents that fail to mirror authentic conflict.

### Loss & Training
OmniBehavior is an empirical benchmark and analysis framework; no gradient-based model training or parameter optimization is performed in this study. For model inference and evaluation: all models were tested using a standardized 32k-token global sliding context window; generation temperature was fixed at 0.1 to limit sampling variance, while top-$p$ remained at each provider's default. The evaluation suite consists of 6,000 behavior prediction tasks sampled to maintain temporal, scenario, and action distribution balance. Locally evaluated open-weight models (GLM-4.7 and Qwen3-235B) were served via vLLM on NVIDIA A800-SXM4-80GB GPUs. For long-context memory ablation experiments, dense retrieval in RAG was executed using bge-m3 (1,024-dim) returning Top-100 candidates, while recursive summarization used Qwen3-32B (no-thinking) triggered upon filling a 4K-token buffer to produce summaries bounded at 1,000 tokens.

## Key Experimental Results

### Main Results
The evaluation spans 11 representative state-of-the-art LLMs, covering 7 proprietary models (Claude-Opus-4.5, Claude-Sonnet-4.5, Claude-Haiku-4.5, Claude-Sonnet-4, Gemini-3-Flash, GPT-5.2, GPT-4o) and 4 leading open-weight architectures (GLM-4.7, DeepSeek-V3, Kimi-K2-Instruct, Qwen3-235B).

| Model Class / Model Name | Video Binary (F1) | Video Cont. (NMAE%) | Live Binary (F1) | Ads Binary (F1) | E-com Binary (F1) | E-com Text (Score) | Overall Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Closed-source** | | | | | | | |
| Claude-Opus-4.5 | **33.05** | 64.19 | **31.70** | **51.16** | 29.98 | **57.21** | **44.55** |
| Claude-Sonnet-4.5 | 18.85 | **65.95** | 25.00 | 42.77 | **36.13** | 54.26 | 40.49 |
| Claude-Haiku-4.5 | 22.84 | 63.26 | 26.11 | 30.00 | 26.37 | 50.29 | 36.48 |
| Claude-Sonnet-4 | 25.29 | 64.62 | 28.86 | 36.81 | 16.50 | 49.13 | 36.87 |
| Gemini-3-Flash | 22.09 | 53.79 | 25.61 | 24.64 | 19.65 | 49.80 | 32.60 |
| GPT-5.2 | 31.54 | 65.01 | 28.63 | 33.60 | 29.32 | 46.29 | 39.07 |
| GPT-4o | 27.88 | 62.75 | 28.15 | 25.24 | 28.66 | 44.92 | 36.27 |
| **Open-source** | | | | | | | |
| GLM-4.7 | 26.86 | 64.43 | 28.97 | 40.34 | 32.90 | 55.25 | 41.46 |
| DeepSeek-V3 | 21.42 | 63.98 | 27.92 | 25.74 | 33.31 | 52.13 | 37.42 |
| Kimi-K2-Instruct | 23.30 | 64.80 | 28.60 | 31.19 | 29.94 | 47.83 | 37.61 |
| Qwen3-235B | 18.26 | 62.38 | 23.84 | 23.19 | 19.22 | 45.74 | 32.11 |

*Note: Main evaluations were conducted under a standardized 32k context window. Overall score represents the balanced aggregate across all sub-tasks.*

### Ablation Study
Utilizing Qwen3-235B as the backbone, the authors conducted an ablation on three longitudinal memory management strategies across all binary action simulation settings:
1. **Truncation**: preserves only the most recent context within the fixed input window;
2. **RAG**: retrieves Top-100 relevant interaction snippets via bge-m3 dense embeddings;
3. **Summary**: compresses historical traces incrementally using Qwen3-32B at 4K-token intervals.

| Memory Management Mechanism | Video Binary (F1) | Live Binary (F1) | Ads Binary (F1) | E-com Binary (F1) | Avg. F1 Score | Relative Change vs Truncation |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Truncation** (Baseline) | 18.26 | 23.84 | 23.19 | 19.22 | 21.13 | - |
| **RAG** (Top-100 Dense Retrieval) | 17.90 | 24.44 | 23.03 | 16.14 | 20.38 | -3.6% |
| **Summary** (4K Incremental Summarization) | **20.70** | **31.06** | **24.86** | **20.45** | **24.27** | **+14.9%** |

### Key Findings
- **Substantial Capability Gap in Real-World Simulation**: Even the top-performing model, Claude-Opus-4.5, achieves an overall score of only 44.55, with most models clustering in the 32–41 range. On binary classification tasks (e.g., likes, shares, purchases), F1 scores rarely exceed 40%, indicating that standard instruction tuning fails to model human behavioral stochasticity and long-tail decision patterns.
- **Context Length Scaling Hits a Plateau**: On a dedicated cohort of 66 users whose historical traces exceed 128k tokens, expanding the context window from 16k to 32k, 64k, and 128k yields negligible or plateauing gains. Models struggle to synthesize scattered behavioral cues over long sequences, often exhibiting "Lost in the Middle" degradation.
- **RAG Disrupts Behavioral Causal Sequences**: RAG degrades performance relative to simple truncation by 3.6% overall (dropping from 19.22 to 16.14 in E-commerce). Dense similarity retrieval retrieves disjointed fragments while breaking strict chronological causality. Conversely, incremental summarization preserves temporal narrative structures, delivering a +14.9% average improvement (+30.3% in Live Streaming).
- **Systematic "Positivity-and-Average" Bias Confirmed**:
    - **Hyper-activity**: While real users show sparse engagement (<10% positive response rate), LLMs overestimate action likelihoods by 40%–60%, severely impairing their utility for modeling passive avoidance or churn;
    - **Persona Homogenization**: Real users display distinct behavioral separation (inter/intra distance ratio $\approx 0.29$), but all LLM simulations produce heavily overlapping clusters (ratio $\approx 0.70$–$0.87$), collapsing diverse individual traits into a generic average persona;
    - **Utopian Bias**: In after-sales dialogues, authentic users frequently deploy confrontation terms ("refund", "fake", "broken", "hurry up"), whereas LLM responses are dominated by polite modal auxiliaries ("Could you", "I would like", "Please"), driven by alignment constraints that suppress negative emotional expression.

## Highlights & Insights
- **Empirical Proof of Long-Horizon Causal Chains**: Quantitative backtracking across 180 high-value conversion events demonstrates that over 60% of purchase decisions stem from interactions occurring more than 3 days prior, and 81.8% of causal paths span multiple product scenarios. This provides definitive empirical evidence that short-session benchmarks amputate real-world causal dependencies.
- **Authentic vs. Synthetic Trajectory Divergence**: Comparing OmniBehavior with the synthetic memory dataset LoCoMo reveals that real users exhibit smooth, stochastic daily interest drift (1-Jaccard divergence of 0.6311), whereas synthetic trajectories exhibit rigid, task-driven step jumps (divergence of 0.1698), establishing the irreplaceable value of real-world behavioral logs.
- **Competitive Edge of Open-Weight Models**: GLM-4.7 ranks second overall (41.46), outperforming Claude-Sonnet-4.5 (40.49) and GPT-5.2 (39.07), while DeepSeek-V3 leads in E-commerce binary action simulation (33.31 vs. Opus's 29.98), demonstrating the strong potential of optimized open-weight models in specialized domain tasks.

## Limitations & Future Work
- **Author-Acknowledged Limitations**: The current benchmark does not yet encompass all newly emerging reasoning models or specialized agent memory architectures (e.g., explicit temporal graph memories). The authors plan to maintain an open community leaderboard supporting continuous public evaluation submissions.
- **Reader-Identified Limitations**: The benchmark operates under open-loop evaluation (predicting the next immediate action given ground-truth historical logs), without assessing compounding error accumulation in closed-loop interactive simulations. Additionally, customer-service dialogue evaluation relies solely on Claude-Sonnet-4.5 as a judge, which might share similar alignment-induced politeness preferences.
- **Improvement Directions**: Developing structure-aware memory architectures that explicitly preserve temporal causal order, alongside post-training strategies that mitigate alignment-induced hyper-politeness to faithfully simulate dissatisfied or adversarial user behavior.

## Related Work & Insights
- **vs. Isolated-Scenario Log Benchmarks (e.g., KuaiRec, KuaiLive, JDDC 2.0)**: Prior datasets focus exclusively on single surfaces like video browsing or customer service, missing cross-scenario causal chains such as video exposures driving live-stream purchases; OmniBehavior integrates five core business scenarios into an unbroken trajectory.
- **vs. Synthetic & Role-Playing Benchmarks (e.g., Generative Agents, LoCoMo, CharacterBox)**: Existing sandboxes rely on synthetic personas or artificial dialogues that lack real-world sparsity and authentic noisy distributions; OmniBehavior grounds evaluation in 2.12 million authentic industrial interactions from 200 representative users.
- **vs. Traditional Recommender Simulators (e.g., RecSim, Virtual-Taobao)**: Earlier simulation platforms rely on stylized multi-armed bandits or reinforcement learning over discrete item IDs; OmniBehavior provides rich multimodal context and natural language generation capabilities for LLM agent evaluation.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ First benchmark to capture long-horizon, cross-scenario, and heterogeneous behaviors from authentic industrial logs, conceptualizing the "positivity-and-average" bias.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation of 11 frontier LLMs across multiple scenarios, supported by context window scaling, memory ablations, and in-depth sociolinguistic diagnostics.
- Writing Quality: ⭐⭐⭐⭐⭐ Lucid organization, rigorous statistical analyses, and detailed qualitative case studies that clearly ground all empirical claims.
- Value: ⭐⭐⭐⭐⭐ Serves as a vital reality check and foundational testbed for deploying LLMs in user behavior simulation, recommender evaluation, and computational social science.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Toward Skill-Native LLMs: Skill Entropy for Benchmarking and Training Long-Horizon Reasoning](https://en.papernotes.org/NeurIPS2026/llm_evaluation/toward_skill-native_llms_skill_entropy_for_benchmarking_and_training_long-horizo/)
- [\[ACL 2025\] How Far are LLMs from Being Our Digital Twins? A Benchmark for Persona-Based Behavior Chain Simulation](../../ACL2025/llm_evaluation/how_far_are_llms_from_being_our_digital_twins_a_benchmark_for_persona-based_beha.md)
- [\[NeurIPS 2026\] EcoGym: Evaluating LLMs for Long-Horizon Plan-and-Execute in Interactive Economies](ecogym_evaluating_llms_for_long_horizon_plan_and_execute_in_interactive_economie.md)
- [\[NeurIPS 2026\] How Does Personalized Memory Shape LLM Behavior? Benchmarking Rational Preference Evolution](https://en.papernotes.org/NeurIPS2026/llm_evaluation/how_does_personalized_memory_shape_llm_behavior_benchmarking_rational_preference/)
- [\[NeurIPS 2025\] Bayesian Evaluation of Large Language Model Behavior](../../NeurIPS2025/llm_evaluation/bayesian_evaluation_of_large_language_model_behavior.md)

</div>

<!-- RELATED:END -->
