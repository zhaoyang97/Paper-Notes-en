---
title: >-
  [Paper Note] Continual Learning Bench: Evaluating Frontier AI Systems in Real-World Stateful Environments
description: >-
  [NeurIPS 2026][LLM Evaluation][continual learning] CL-Bench introduces the first expert-validated continual learning benchmark across six diverse real-world domains, employing an explicit stateful-versus-stateless gain metric to rigorously isolate genuine online experience accumulation from static base model capabilities.
tags:
  - "NeurIPS 2026"
  - "LLM Evaluation"
  - "continual learning"
  - "LLM agents"
  - "benchmark evaluation"
  - "gain metric"
  - "stateful environments"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_evaluation/continual_learning_bench_evaluating_frontier_ai_systems_in_real_world_stateful_e/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_evaluation/continual_learning_bench_evaluating_frontier_ai_systems_in_real_world_stateful_e/) for clean math rendering, diagrams, and cross-venue search.

# Continual Learning Bench: Evaluating Frontier AI Systems in Real-World Stateful Environments

**Conference**: NeurIPS 2026  
**arXiv**: [2606.05661](https://arxiv.org/abs/2606.05661)  
**Code**: [https://www.continual-learning-bench.com](https://www.continual-learning-bench.com)  
**Area**: LLM Evaluation  
**Keywords**: continual learning, LLM agents, benchmark evaluation, gain metric, stateful environments  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_evaluation/continual_learning_bench_evaluating_frontier_ai_systems_in_real_world_stateful_e/](https://en.papernotes.org/NeurIPS2026/llm_evaluation/continual_learning_bench_evaluating_frontier_ai_systems_in_real_world_stateful_e/)  

## TL;DR
CL-Bench introduces the first expert-validated continual learning benchmark across six diverse real-world domains, employing an explicit stateful-versus-stateless gain metric to rigorously isolate genuine online experience accumulation from static base model capabilities.

## Background & Motivation
Building LLM-based agent systems capable of improving through sequential experience—true continual learning—has emerged as a foundational objective for deploying artificial intelligence across long time horizons. Whether in software engineering agents that grow increasingly proficient within a large codebase over weeks of interaction, analytical agents that master complex latent data patterns across successive queries, or clinical forecasting tools that continuously calibrate against epidemiological feedback, current approaches rely heavily on external memory retrieval, dynamic context compaction, or test-time adaptation. However, existing evaluation protocols dramatically oversimplify what continual learning entails: long-context evaluations frequently collapse into static multi-document question answering or needle-in-a-haystack retrieval; context compaction benchmarks primarily measure information reconstruction fidelity and compute overhead; and test-time training evaluations remain largely confined to supervised fine-tuning over conventional train-test splits. None of these proxies test whether an agent can discover unknown, environment-specific latent structures online and translate that discovery into positive performance transfer across successive tasks.

The core tension underlying this evaluation void is the profound confounding between a model's static offline capabilities and its online empirical learning gains. In conventional benchmarks, task instances are independently distributed and evaluate offline pretraining knowledge; consequently, exceptionally capable frontier models achieve top-tier absolute performance entirely from static common sense, completely masking whether any online adaptation took place. Furthermore, the few existing agentic sequential benchmarks remain restricted either to synthetic toy puzzles or isolated code-only domains, lacking the realistic noise, severe confounding factors, and concept drift inherent in actual production workflows. As a result, standard benchmarks fail to expose how stateful frontier systems degrade when exposed to evolving environments.

This paper's angle of attack is that tasks must be constructed from the ground up around real-world workflows with learnable latent structure and concept drift, evaluated via a strict stateless differential framework that strips away base model priors. **Core idea: establish CL-Bench, a continual learning benchmark spanning six expert-validated domains with unrevealed latent structures and concept drift, introducing a normalized gain metric that isolates the net performance improvements directly attributable to accumulated online experience.**

## Method

### Overall Architecture
The CL-Bench evaluation pipeline situates an agent in a shared, long-horizon stateful environment where each task is structured as an ordered schedule of $N$ problem instances. The agent processes each instance $x_t$ sequentially through multi-step environmental actions (such as executing bash terminal commands, submitting SQL queries, or invoking domain-specific estimation tools), observing environmental feedback and immediate instance rewards $r_t$. To rigorously isolate empirical learning, the framework evaluates systems under two parallel conditions: a stateful mode ($s\!f$) conditioning on accumulated history $\mathcal{H}_{t-1}$, and an independent stateless mode ($s\!l$) resetting context prior to each instance.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input: Multi-Domain Sequential Task Schedules<br/>N ordered instances with evolving environmental stages"] --> B["Three Task Admission Criteria<br/>Headroom + shared latent structure + feedback loop"]
    B --> C["Six Expert-Validated Real-World Domains<br/>Code / spectrum / cohort / database / poker / sales"]
    C --> D["Dual-Track Evaluation & Normalized Gain<br/>Differential comparison of stateful vs stateless baseline"]
    D --> E["Stability-Plasticity Trade-off Decomposition<br/>Cross-variant retention vs within-variant adaptation"]
    E --> F["Output: Comprehensive Continual Learning Leaderboard & Pareto Frontier"]
```

### Key Designs

**1. Three Task Admission Criteria: Precluding Pretraining Bias and Shortcut Exploitation**
To ensure that benchmark gains reflect genuine online continual learning rather than offline parametric memorization, CL-Bench enforces three strict admission criteria during task design. First, tasks must provide significant headroom: initial system performance on early instances must fall well below the achievable ceiling, requiring environment-specific latent structure that cannot be recovered through general offline pretraining. Second, tasks must exhibit a shared latent structure across instances (such as obscured database schema mappings, fixed radio-frequency channel grids, or deterministic opponent policies) that an agent can discover and exploit online, while keeping this structure strictly hidden from the prompt. Third, tasks must feature an informative closed-loop learning mechanism where early steps produce actionable feedback (e.g., execution traces, SQL query errors, or intermediate forecast residuals) that enables an agent to revise its internal hypotheses. These criteria strictly rule out the naive chaining of independent benchmark problems.

**2. Six Expert-Validated Real-World Domains: Comprehensive Coverage of Heterogeneous Dynamics and Drift**
CL-Bench constructs six distinct domain tasks, each independently reviewed and refined by two to three domain experts across three criteria: realism, reusable knowledge, and measurable learning improvement:
- **Blind Spectrum Monitoring (BSM)**: The agent tracks available channels across a 168 MHz RF band over 90 sequential scans. Transmitters exhibit unpredictable periods of bursty activation and prolonged dormancy. The agent must discover the latent fixed grid of 13 channels across a three-stage curriculum (wideband dominance → narrowband interstitial entry → full grid activation), evaluated by the Intersection-over-Union (IoU, $r_{\max}=1.0$) between predicted and ground-truth occupied spectrum.
- **Codebase Adaptation**: Deployed in a persistent Docker container, the agent resolves 19 real-world GitHub issues across two Python repositories (`tablib` with 9 issues, followed by `tenacity` with 10 issues). By retaining repository module layouts, effective test invocation commands, and fix conventions, the agent reduces required bash interactions over time. Reward is defined by step efficiency over a 40-step budget:
$$r = 1 - \frac{\text{steps\_to\_solve} - 1}{\text{max\_steps}}$$
with unsolved issues assigned a reward of 0.
- **Cohort Studies**: Modeling an epidemiologist investigating the fictional Vardan-A Syndrome (VAS), the agent analyzes 20 sequential SQLite databases from five distinct study populations (HERALD, MERIDIAN, MOSAIC, FORGE, CADENCE) to estimate 12-, 24-, and 36-month survival probabilities for 36 predefined demographic cohorts. Due to pervasive sampling biases and disparate column coding schemas, the agent must construct a cross-study latent mixture model to overcome local confounders. Scoring measures the information gain (in bits) over a flat study-average baseline via Kullback-Leibler divergence ($r_{\max}=0.162\text{ bits/cohort}$).
- **Database Exploration**: The agent resolves 40 natural language queries on an obfuscated Amazon reviews database. At Question 20, live concept drift occurs via a database migration (splitting review timestamps into year/month, renaming attributes to `_legacy`, and introducing a `prc_v2` column). The per-question reward penalizes unnecessary exploratory SQL queries against a 15-query budget ($r_{\max}=1.0$).
- **Exploitable Poker**: Playing 120 hands of heads-up Texas Hold'em against deterministic rule-based opponents (Calling Station, Fit-or-Fold, and Loose-Aggressive) with chip stacks reset to 1000 each hand (big blind 10). The schedule tests retention and rapid re-adaptation across five alternating stages, scored by average profit in big blinds per hand ($r_{\max}=9.49\text{ bb/hand}$).
- **Sales Prediction**: Operating in a Mini-SWE environment with Python scientific packages, the agent forecasts five-year demand across 75 product-location-year cells for a boutique furniture retailer. The agent observes only single-store annual records under rotating locations and distractor columns, requiring it to persist code and fit a Poisson GLM over cluster growth trends. Performance is scored via Weighted Absolute Percentage Error (WAPE Skill):
$$r = 1 - \frac{\sum |\text{predicted} - \text{actual}|}{\sum |\text{actual}|}$$

**3. Dual-Track Evaluation and Normalized Gain: Disentangling Empirical Gain from Base Model Capability**
A rising reward trajectory $r^{sf}=\sum_{t=1}^N r_t^{sf}$ can be confounded by heterogeneous instance difficulty or superior base model reasoning. To isolate true experiential adaptation, CL-Bench evaluates every system against its own stateless baseline on identical instances $x_t$, defining instance gain as $g_t = r_t^{sf} - r_t^{sl}$. To aggregate across diverse native reward scales, the paper introduces normalized gain $\widehat{g}$:
$$\widehat{g} = \frac{\bar{r}^{sf} - \bar{r}^{sl}}{r_{\max} - \bar{r}^{sl}}$$
The denominator $(r_{\max} - \bar{r}^{sl})$ reflects the system's own learning headroom—the maximum possible gain achievable given its stateless baseline. This normalization scales performance to the fraction of available headroom captured, preventing ceiling effects from skewing aggregate rankings. For absolute leaderboard comparability across systems, normalized reward is defined against an external reference (stateless GPT-5.4 ICL performance $r_{\text{external}}$): $\widehat{r} = (\bar{r}^{sf} - r_{\text{external}})/(r_{\max} - r_{\text{external}})$.

**4. Stability-Plasticity Trade-off Decomposition: Diagnosing Memory Failure Modes**
To determine whether learning gains stem from retaining foundational knowledge or from rapid short-term adaptation, CL-Bench partitions instances using variant boundaries. Let $i_t$ denote the within-variant index of instance $t$. Instances are split into boundary instances $\mathcal{B}=\{t: i_t = 0\}$ (encountering a new variant without within-variant feedback) and within-variant instances $\mathcal{W}=\{t: i_t > 0\}$. With proportions $f_\mathcal{B} = |\mathcal{B}|/N$ and $f_\mathcal{W} = 1 - f_\mathcal{B}$, normalized gain decomposes additively into stability and plasticity shares:
$$\widehat{g} = \widehat{g}_{\text{stab}} + \widehat{g}_{\text{plas}} = f_\mathcal{B} \cdot \frac{\bar{r}^{sf}_\mathcal{B} - \bar{r}^{sl}_\mathcal{B}}{r_{\max} - \bar{r}^{sl}} + f_\mathcal{W} \cdot \frac{\bar{r}^{sf}_\mathcal{W} - \bar{r}^{sl}_\mathcal{W}}{r_{\max} - \bar{r}^{sl}}$$
A system that successfully carries forward invariant structural truths across transitions yields $\widehat{g}_{\text{stab}} > 0$, whereas negative stability signals harmful negative transfer from stale beliefs. Conversely, $\widehat{g}_{\text{plas}}$ quantifies an agent's agility in incorporating fresh environmental observations.

## Key Experimental Results

### Main Results
The authors conducted a large-scale evaluation of frontier foundation models (Claude Sonnet 4.6, Claude Opus 4.7, GPT-5.4, Gemini 3.1 Pro, and Gemini 3 Flash) paired with diverse continual learning architectures: full-context In-Context Learning (ICL), ICL Notepad (self-curated scratchpad), Mem0 (semantic memory extraction and retrieval), ACE (iterative playbook evolution), and terminal-based agent harnesses (Claude Code and Codex). All systems were evaluated across 5 full rollouts per task with 95% confidence intervals.

| System | Model | Norm. Reward (%) | Norm. Gain (%) | Cost ($) | Runs |
|---|---|---|---|---|---|
| ICL | Claude Sonnet 4.6 | **22.3 ± 4.1** | **25.4 ± 3.6** | 30.4 | 5 |
| ICL | GPT-5.4 | 20.1 ± 9.1 | 20.1 ± 9.1 | 18.4 | 5 |
| Claude Code | Sonnet 4.6 | 19.0 ± 7.1 | 23.9 ± 5.7 | 38.6 | 5 |
| Mem0 | GPT-5.4 | 15.1 ± 6.4 | 20.2 ± 5.9 | 18.3 | 5 |
| ICL | Claude Opus 4.7 | 10.2 ± 4.4 | 19.5 ± 4.1 | 49.6 | 5 |
| ICL Notepad | GPT-5.4 | 8.0 ± 3.3 | 7.8 ± 3.0 | 14.3 | 5 |
| ICL | Gemini 3 Flash | 8.0 ± 4.7 | 16.4 ± 3.8 | 7.6 | 5 |
| Codex | GPT-5.4 | 6.6 | 14.6 | 27.2 | 1 |
| ACE | GPT-5.4 | 4.6 ± 2.7 | 8.6 ± 2.5 | 62.8 | 5 |
| ICL Notepad | Claude Sonnet 4.6 | 3.5 ± 5.7 | 18.2 ± 3.4 | 31.5 | 5 |
| ICL Notepad | Gemini 3.1 Pro | -0.2 ± 3.4 | 9.4 ± 3.0 | 13.3 | 5 |
| ICL | Gemini 3.1 Pro | -5.6 ± 4.1 | 6.2 ± 3.8 | 15.2 | 5 |

### Ablation Study
To inspect performance across individual tasks on their native reward scales, the table below highlights cumulative reward, cumulative gain, and API cost across three representative tasks: Blind Spectrum Monitoring (BSM), Database Exploration, and Sales Prediction:

| Task | System | Model | Cumul. Reward | Cumul. Gain | Cost ($) |
|---|---|---|---|---|---|
| Blind Spectrum Monitoring (90 scans) | ICL | GPT-5.4 | **46.198 ± 1.001** | **26.437 ± 1.001** | 1.9 |
| Blind Spectrum Monitoring (90 scans) | Claude Code | Sonnet 4.6 | 44.282 ± 1.449 | 24.522 ± 1.449 | 10.4 |
| Blind Spectrum Monitoring (90 scans) | ACE | GPT-5.4 | 19.778 ± 0.009 | 0.017 ± 0.009 | 4.0 |
| Database Exploration (40 queries) | Claude Code | Sonnet 4.6 | **22.053 ± 1.182** | **13.853 ± 1.182** | 3.3 |
| Database Exploration (40 queries) | Mem0 | GPT-5.4 | 17.240 ± 1.300 | 12.907 ± 1.300 | 2.0 |
| Database Exploration (40 queries) | ACE | GPT-5.4 | 7.853 ± 1.291 | 2.387 ± 1.291 | 8.8 |
| Sales Prediction (12 instances) | ICL Notepad | Claude Sonnet 4.6 | **10.073 ± 0.095** | **5.790 ± 0.095** | 3.8 |
| Sales Prediction (12 instances) | ICL | Claude Sonnet 4.6 | 10.018 ± 0.215 | 4.840 ± 0.215 | 3.0 |
| Sales Prediction (12 instances) | ACE | GPT-5.4 | 6.116 ± 0.129 | 0.913 ± 0.129 | 8.4 |

### Key Findings
- **Naive ICL consistently outperforms dedicated memory architectures**: Simple uncompressed in-context retention achieved the highest overall normalized reward (22.3%) and gain (25.4%) using Claude Sonnet 4.6. In contrast, complex dedicated memory systems such as ACE incurred the highest cost ($62.8) while yielding only 8.6% normalized gain, demonstrating that structured memory retrieval often introduces semantic distortion and noisy priors.
- **Immediate feedback induces destructive local overfitting**: In dynamic tasks like Sales Prediction, models frequently overfit to error feedback from a single recent round (e.g., flattening an entire 5-year forecast due to a localized previous overprediction), discarding macroscopic historical trends. In Database Exploration, memory-based systems persistently executed stale SQL patterns after schema migrations, exhibiting severe cognitive inertia.
- **Epidemiological cross-study reasoning exposes a universal failure mode**: On Cohort Studies, all evaluated systems exhibited learning curves virtually indistinguishable from zero gain. Despite verified learnability, frontier models repeatedly fell prey to local confounding variables and failed to extract cross-study latent invariants from heterogeneous schemas.

## Highlights & Insights
- Formulated the normalized gain metric based on independent stateless baselines, mathematically disentangling a foundation model's static reasoning capacity from its sequential online adaptation.
- Introduced the stability-plasticity decomposition over task variant boundaries, providing an empirical diagnostic tool to distinguish between cross-environment knowledge retention and within-variant short-term fitting.
- Uncovered a striking counterintuitive reality: dedicated external memory and playbook evolution frameworks perform substantially worse than naive full-context ICL, establishing that current LLM memory management remains deeply flawed.

## Limitations & Future Work
- The task sequence horizons are limited to tens of instances and hundreds of interaction steps, leaving ultra-long deployment horizons (e.g., months of continuous production interaction) unexamined.
- The evaluation is restricted to black-box context-based memory mechanisms and prompt manipulation paradigms, omitting emerging parametric approaches such as test-time training (TTT) and online weight updates.
- The high difficulty floor prevents smaller open-weight models from registering meaningful learning dynamics, as they struggle with basic task comprehension.

## Related Work & Insights
- **vs SWE-bench-CL**: While SWE-bench-CL is confined to a single software engineering domain with a binary pass/fail accuracy metric that quickly saturates, CL-Bench evaluates across six diverse disciplines with continuous reward metrics and stateless differential gains.
- **vs LifelongAgentBench / SkillLearnBench**: Existing lifelong agent benchmarks evaluate reuse over predefined, explicit taxonomies of tools (e.g., explicit SQL or Bash primitives), whereas CL-Bench requires agents to infer unrevealed latent structures and navigate unannounced concept drift.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Establishes the first rigorous continual learning benchmark grounded in unrevealed latent structures and stateless differential gain metrics.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Evaluates 12 model-system configurations across 6 heterogeneous domains with 5 independent rollouts and 95% confidence intervals.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear mathematical formulations, rigorous taxonomy definitions, and nuanced empirical analysis throughout.
- Value: ⭐⭐⭐⭐⭐ Unmasks the limitations of current agent memory architectures and establishes a definitive foundation for future continual learning research.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] BIRD-RL: Scaling Agentic Reinforcement Learning over Stateful Data-Centric Environments](https://en.papernotes.org/NeurIPS2026/llm_evaluation/bird-rl_scaling_agentic_reinforcement_learning_over_stateful_data-centric_enviro/)
- [\[NeurIPS 2026\] MLS-Bench: A Holistic and Rigorous Assessment of AI Systems on Building Better AI](mls-bench_a_holistic_and_rigorous_assessment_of_ai_systems_on_building_better_ai.md)
- [\[ICLR 2026\] SysMoBench: Evaluating AI on Formally Specifying Complex Real-World Systems](../../ICLR2026/llm_evaluation/sysmobench_evaluating_ai_on_formally_specifying_complex_real-world_systems.md)
- [\[ICLR 2026\] CyberGym: Evaluating AI Agents' Real-World Cybersecurity Capabilities at Scale](../../ICLR2026/llm_evaluation/cybergym_evaluating_ai_agents_real-world_cybersecurity_capabilities_at_scale.md)
- [\[ICLR 2026\] GDPval: Evaluating AI Model Performance on Real-World Economically Valuable Tasks](../../ICLR2026/llm_evaluation/gdpval_evaluating_ai_model_performance_on_real-world_economically_valuable_tasks.md)

</div>

<!-- RELATED:END -->
