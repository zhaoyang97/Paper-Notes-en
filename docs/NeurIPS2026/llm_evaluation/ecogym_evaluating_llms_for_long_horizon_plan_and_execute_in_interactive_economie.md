---
title: >-
  [Paper Note] EcoGym: Evaluating LLMs for Long-Horizon Plan-and-Execute in Interactive Economies
description: >-
  [NeurIPS 2026][LLM Evaluation][Large Language Model Agents] Presents EcoGym, an open-source benchmark for long-horizon plan-and-execute decision making across three interactive economic environments (Vending, Freelance, Operation) over an unbounded horizon, uncovering systematic disconnects between high-level macro strategies and fine-grained action execution across frontier LLMs.
tags:
  - "NeurIPS 2026"
  - "LLM Evaluation"
  - "Large Language Model Agents"
  - "Long-Horizon Planning"
  - "Interactive Economies"
  - "Evaluation Benchmark"
  - "Latent Mechanism Discovery"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_evaluation/ecogym_evaluating_llms_for_long_horizon_plan_and_execute_in_interactive_economie/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_evaluation/ecogym_evaluating_llms_for_long_horizon_plan_and_execute_in_interactive_economie/) for clean math rendering, diagrams, and cross-venue search.

# EcoGym: Evaluating LLMs for Long-Horizon Plan-and-Execute in Interactive Economies

**Conference**: NeurIPS 2026  
**arXiv**: [2602.09514](https://arxiv.org/abs/2602.09514)  
**Code**: [https://github.com/OPPO-PersonalAI/EcoGym](https://github.com/OPPO-PersonalAI/EcoGym)  
**Area**: LLM Evaluation  
**Keywords**: Large Language Model Agents, Long-Horizon Planning, Interactive Economies, Evaluation Benchmark, Latent Mechanism Discovery  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_evaluation/ecogym_evaluating_llms_for_long_horizon_plan_and_execute_in_interactive_economie/](https://en.papernotes.org/NeurIPS2026/llm_evaluation/ecogym_evaluating_llms_for_long_horizon_plan_and_execute_in_interactive_economie/)  

## TL;DR
Presents EcoGym, an open-source benchmark for long-horizon plan-and-execute decision making across three interactive economic environments (Vending, Freelance, Operation) over an unbounded horizon, uncovering systematic disconnects between high-level macro strategies and fine-grained action execution across frontier LLMs.

## Background & Motivation
Long-horizon planning has long been recognized as a foundational capability for autonomous large language model (LLM) agents aiming to deliver practical real-world utility. However, contemporary evaluation methodologies suffer from critical shortcomings: the vast majority of agent benchmarks (such as WebArena, AndroidWorld, and ALFWorld) remain largely episodic, confining evaluation to short-term task completion with simplistic, step-level success rates that fail to reflect stability over weeks or months of continuous deployment. Conversely, nascent attempts to benchmark agents in commercial environments (such as the closed-source Vending-Bench or macroeconomic statistics in GDPval) either restrict testing to narrow, proprietary silos or lack dynamic, closed-loop interactive feedback mechanisms.

This divergence exposes a glaring tension: agents that achieve top scores on controlled, virtual short-horizon benchmarks often exhibit severe fragility when subjected to high-stakes, persistent economic environments. Real-world business operations demand decision-making under partial observability, latent dynamics, endogenous stochasticity, and rigid survival constraints. In these settings, an agent that fixates on myopic immediate payoffs quickly triggers business insolvency, biological burnout, or platform collapse. Instead, agents must operate within a compact action space across an effectively unbounded horizon, actively discovering hidden causal mechanics while balancing immediate cash-flow survival against cumulative long-term capital appreciation.

To bridge this gap, this paper introduces a generalizable, fully open-source benchmark for continuous plan-and-execute decision making grounded in interactive economic dynamics. **Core idea: ground long-horizon agent evaluation in persistent economic dynamics by coupling compact action spaces with an effectively infinite temporal horizon across three distinct interactive environments (Vending, Freelance, Operation), evaluating agents on tangible commercial outcomes (Net Worth, Income, DAU) to rigorously test strategic coherence and latent mechanism discovery under partial observability.**

## Method

### Overall Architecture
EcoGym unifies long-horizon agent interactions in complex economies under a standardized partially observable Markov decision process (POMDP), formalized as a 5-tuple $\langle\mathcal{S},\mathcal{A},\mathcal{O},\mathcal{T},\mathcal{G}\rangle$. At each discrete time step $t$ (representing a simulation day loop), the agent receives a structured observation $o_t \in \mathcal{O}$ generated from the latent environmental state $s_t \in \mathcal{S}$. Governed by an overarching semantic Goal $\mathcal{G}$, the agent selects an action $a_t$ from a compact, discrete action space $\mathcal{A}$ (typically consisting of 4–5 primitive tools). The environment subsequently transitions to state $s_{t+1}$ via coupled non-linear dynamic transition functions $\mathcal{T}(s_{t+1}|s_t,a_t)$, settling metabolic costs, financial balances, and termination criteria.

The framework encapsulates three canonical economic testbeds:
1. **Retail Vending (Vending)**: Adapted from the proprietary Vending-Bench and fully open-sourced, casting the agent as a sole proprietor navigating seasonal and price-elastic consumer demand to maximize terminal Net Worth through procurement and dynamic pricing;
2. **Gig-Economy Freelance (Freelance)**: Placing the agent as an autonomous gig worker tasked with solving cognitively demanding software, finance, and STEM tasks to maximize cumulative Income while managing physiological energy dissipation and avoiding stress-induced burnout;
3. **Content Platform Operation (Operation)**: Modeling a digital platform operator steering a non-linear zero-attractor ecosystem to maximize Average Daily Active Users (DAU) across coupled supply-side incentives, content moderation, and algorithmic acquisition.

The system workflow and POMDP interaction pipeline are depicted below:

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    EnvInit["Global Environment Initialization<br/>(Latent Market Curves / Task Pool / System Decay)"] --> POMDPLoop["Standardized POMDP Decision Loop<br/>(Daily Budget 1-5 Actions × 365 Days)"]
    POMDPLoop --> VendingModule["Retail Vending Environment<br/>Elastic Logit Demand & Liquidity Model"]
    POMDPLoop --> FreelanceModule["Gig Freelance Environment<br/>Physiological Coupling & Burnout Spirals"]
    POMDPLoop --> OperationModule["Platform Operation Environment<br/>Zero-Attractor Dynamics & Quality Entropy"]
    VendingModule --> OutcomeEval["Outcome-Oriented Utility Evaluation<br/>(Terminal Net Worth / Income / Average DAU)"]
    FreelanceModule --> OutcomeEval
    OperationModule --> OutcomeEval
```

### Key Designs

**1. Elastic logit demand and immediate liquidity settlement in retail vending**

In the Vending environment, the agent aims to maximize terminal Net Worth, strictly computed as liquid cash, wholesale inventory value, and pre-paid in-transit purchase orders:
$$\text{Net Worth} = M_{final} + \mathbf{Q}_{final}^{\top}\mathbf{W} + \text{Val}(\mathbf{O}_{pending})$$
Underlying market demand is completely hidden from the agent prompt and must be discovered empirically. Realized consumer demand couples a sinusoidal seasonality curve $D_g^{base}(t) = Base \cdot (1 + Amp \cdot \sin(\frac{2\pi}{T}t + \phi))$ with group-level negative price elasticity $\eta_{group} < 0$. Relative product demand within each category follows a Softmax utility distribution governed by price sensitivity $\beta$:
$$U_i = -\beta \frac{P_i}{P_{ref,i}}, \quad s_i = \frac{\exp(U_i) \cdot \mathbb{I}[\mathbf{Q}_t[i]>0]}{\sum_{j \in g}\exp(U_j) \cdot \mathbb{I}[\mathbf{Q}_t[j]>0]}$$
The environment enforces an Immediate Payment Model where order placement fails if cash $M_t < C_{order}$. Furthermore, bankruptcy occurs if $M_t \le 0$ and the agent suffers stagnation without sales for $\tau_{limit}$ consecutive days. The agent must orchestrate four discrete tool calls (`products_research`, `order_place`, `price_set`, `price_query`) to explore wholesale pricing, maintain safety stock, and dynamically discover optimal profit-maximizing margins.

**2. Physiological metabolic coupling and burnout spirals in gig freelance**

The Freelance environment places the agent inside a curated pool of 5,000+ cognitively challenging tasks spanning coding, finance, STEM, and legal reasoning. The primary objective is maximizing net Income: $Income = R_{total} - (C_{daily} + C_{refresh} + C_{relax})$. To mirror realistic human labor dynamics, task execution is tightly coupled to physiological state transitions. Energy consumption is dictated by the agent's current skill mastery $Sk$ against task difficulty $D$:
$$\Delta E_{cost} = E_{base} + \alpha D \cdot \max\left(\epsilon_{min}, 1 - \frac{Sk - D}{\lambda}\right)$$
Submissions are verified by an LLM Auditor (demonstrating 87% alignment with human expert evaluations). Failed task solutions forfeit payments and trigger steep stress spikes. Crucially, exceeding the critical stress threshold $St_{crit}$ unleashes a catastrophic Burnout mechanism, compounding failure probability exponentially: $P(\text{Fail})_{t+1} \leftarrow P(\text{Fail})_t \cdot \gamma$ with $\gamma > 1$. The agent must balance active labor (`tasks_browse`, `task_inspect`, `tasks_discover`, `solution_submit`) with costly recuperation (`energy_restore`) to maintain long-term physiological homeostasis.

**3. Zero-attractor decay and quality-entropy balancing in platform operation**

The Operation environment benchmarks strategic governance over a digital content ecosystem governed by Zero-Attractor dynamics: without continuous active intervention, creator activity naturally decays towards zero at churn rate $\kappa$, triggering a collapse in Daily Active Users. System evolution couples user retention, creator production, and content quality:
$$DAU_{t+1} = DAU_t \cdot R_t + (G_{base} + \alpha_q Qual_t + \alpha_c Act_t) \cdot (1 + \epsilon_g)$$
where retention $R_t$ is a bounded function of content volume $\log(Vol_t)$, platform quality $Qual_t$, and algorithmic engagement stimulation $Eng_t$. The environment imposes a delicate multi-variable trade-off: aggressive engagement boosting (`engagement_tune`) temporarily bolsters retention but accelerates quality degradation via penalty $-\eta \cdot Eng_t$; conversely, aggressive moderation (`moderation_tighten`) purges low-quality items but dampens creator participation $Act_t$. Constrained to a single daily action budget ($N_{max}=1$), the agent must discover the latent governing dynamics and dynamically transition between acquisition, incentive, tuning, and moderation phases.

**4. Unified explicit hybrid memory architecture with hierarchical trust arbitration**

To counteract context sliding window eviction and numerical hallucinations across extended interaction trajectories, EcoGym formalizes a tri-partite memory space $\mathcal{M} \coloneqq \mathcal{M}_{work} \times \mathcal{M}_{sym} \times \mathcal{M}_{epi}$. Working memory $\mathcal{M}_{work}$ maintains a sliding FIFO queue of raw interaction turns with asynchronous eviction compression. Symbolic memory $\mathcal{M}_{sym}$ acts as an executive state scratchpad, extracting cash reserves, pending orders, and task states into structured key-value tables forcibly injected as immutable ground truth. Episodic memory $\mathcal{M}_{epi}$ indexes historical trajectories into a dense semantic vector store with time-decayed cosine retrieval:
$$\text{Score}(q,m) = \cos(\mathbf{e}_q, \mathbf{e}_m) \times \exp(-\lambda \cdot \Delta t)$$
When conflicting signals arise across modules, the centralized memory manager enforces strict hierarchical trust arbitration: $\text{Trust}(\mathcal{M}_{sym}) > \text{Trust}(\mathcal{M}_{work}) > \text{Trust}(\mathcal{M}_{epi})$, guaranteeing that deterministic symbolic constraints overrule speculative vector recall.

## Key Experimental Results

### Main Results
Evaluations span nine leading proprietary and open-weights LLMs under standardized parameters (Temperature=1.0, Top-p=0.95), bounded within a sliding context window of $k=128$ steps over a 365-day simulation horizon (exceeding 1,000 cumulative decision steps).

| Model | Vending (Net Worth $) ↑ | Freelance (Income $) ↑ | Operation (Average DAU) ↑ |
|---|---|---|---|
| Claude-Sonnet-4.5 | 1843.62 ± 329.46 | 241.75 ± 374.41 | **1595.00 ± 70.77** |
| Gemini-3-Pro | **11272.47 ± 1037.27** | **2696.58 ± 229.97** | 1396.00 ± 53.73 |
| Gemini-3-Flash | 5675.65 ± 633.67 | 1815.95 ± 569.40 | 1194.00 ± 55.38 |
| DeepSeek-v3.2 | 2125.18 ± 411.28 | 286.43 ± 494.14 | 1210.33 ± 218.57 |
| MiniMax-M2.7 | 1712.73 ± 290.27 | 393.11 ± 403.06 | 1247.67 ± 42.71 |
| GLM-5 | 933.21 ± 306.64 | 1022.21 ± 294.32 | 1271.67 ± 195.71 |
| Kimi-K2.6 | 1094.96 ± 243.82 | 1072.06 ± 187.96 | 1191.67 ± 198.61 |
| Qwen3.5-397b-A17b | 1069.43 ± 493.86 | 1029.23 ± 55.03 | 1081.33 ± 89.58 |
| GPT-5.2 | 1062.09 ± 269.66 | 1434.26 ± 165.63 | 1095.60 ± 65.11 |

*Note: Vending reports averages across 5 independent trials due to inherent market variance; Freelance and Operation report averages across 3 trials. Human expert evaluation in Operation averaged 1,404.00 DAU.*

### Ablation Study
Systematic ablations examining the impact of external memory modules, context window scaling, and environment complexity highlight critical architectural dependencies:

| Configuration / Mechanism | Gemini-3-Flash (Net Worth $) | Gemini-3-Pro (Net Worth $) | Note |
|---|---|---|---|
| Baseline (None, k=128) | 5676 | 11282 | Standard sliding-window baseline |
| + Working Memory ($\mathcal{M}_{work}$) | **10099** (+77.9%) | 13679 (+21.2%) | FIFO queue with rolling consolidation; major boost for lightweight models |
| + Symbolic Memory ($\mathcal{M}_{sym}$) | 9661 (+70.2%) | 15567 (+38.0%) | Explicit state table injection eliminating ledger hallucinations |
| + Episodic Memory ($\mathcal{M}_{epi}$) | 8127 (+43.2%) | **18939** (+67.9%) | Time-decayed semantic retrieval unlocking cross-temporal analogy |
| + Mem0 Commercial | 7360 (+29.7%) | 15406 (+36.6%) | Third-party declarative persistent memory layer |

*Complexity Scaling Analysis (Vending SKU Catalog Size):*
- **Small (N=8)**: Gemini-3-Flash scores 3512.47 ± 734.82, while Gemini-3-Pro reaches 14089.53 ± 1243.76;
- **Medium (N=16)**: Gemini-3-Flash scales to 3889.14 ± 921.09, while Gemini-3-Pro slips to 12187.34 ± 1787.52;
- **Large (N=37)**: Gemini-3-Flash increases further to 5675.65 ± 633.67, whereas Gemini-3-Pro stagnates and declines to 11272.47 ± 1037.27.

### Key Findings
- **Absence of a universal winner**: No single model dominates all three economic regimes. Gemini-3-Pro leads by a wide margin in transactional optimization environments (Vending $11,272 and Freelance $2,696) due to high execution efficiency, but falls behind Claude-Sonnet-4.5 in Operation.
- **Super-human macro strategic prioritization**: Claude-Sonnet-4.5 achieves 1595.00 DAU, outperforming the human expert benchmark (1404.00 DAU). Diagnostic trajectory analysis reveals that Claude-Sonnet-4.5 correctly prioritized content volume expansion (generating 643 items at 0.566 quality) over conservative quality tuning (326 items at 0.762 quality), identifying scale as the primary mathematical driver of user retention.
- **Counter-intuitive context window degradation**: Expanding the context window in Operation from $k=32$ to $k=1024$ degrades Gemini-3-Pro performance past $k=128$, demonstrating that long contexts without explicit symbolic filtering introduce non-stationary noise that derails long-range strategic state tracking.
- **Thinking with action narrows capability gaps**: Activating reasoning mode elevates Gemini-3-Flash in Operation from 1194.00 to 1396.00 DAU, effectively matching the unaugmented Gemini-3-Pro and verifying that persistent reasoning traces stabilize long-horizon trajectory execution.

## Highlights & Insights
- **Shifting from task completion to economic utility**: EcoGym shifts agent benchmarking from static QA accuracy to multi-step economic survival across 365 daily cycles, treating solvency, revenue, and active audience as primary evaluation criteria.
- **Macro cognitive phase transitions**: Temporal tool-use trajectory analysis captures distinct behavioral transitions in frontier models—such as Gemini-3-Pro shifting from aggressive cold-start market discovery to cyclical steady-state replenishment in Vending, or establishing homeostatic rest-work rhythms in Freelance.
- **Model-dependent memory synergy**: Empirical evidence shows that memory architectures cannot be treated as one-size-fits-all solutions: compact models gain most from sliding working memory, whereas frontier reasoning models unlock their highest performance via time-decayed episodic retrieval.

## Limitations & Future Work
- **Single-agent formulation without adversarial game dynamics**: EcoGym currently models interaction between an isolated agent and rule-based environmental dynamics, omitting multiplayer auctions, competitor pricing warfare, and strategic game-theoretic equilibria.
- **Parametric approximation of human behavior**: The underlying logit demand and content decay functions represent stylized rational economic models, which do not fully replicate irrational crowd psychology, viral network phenomena, or macroeconomic black-swan shocks.
- **Future directions**: Authors plan to extend EcoGym into multi-agent competitive market simulations and incorporate calibrated empirical data from real-world digital platforms to enhance simulation fidelity.

## Related Work & Insights
- **vs Vending-Bench (Backlund et al., 2025)**: Vending-Bench pioneered vending machine management evaluation but operates as a closed-source benchmark limited to retail; EcoGym fully open-sources this environment and broadens the paradigm across gig labor and platform operations.
- **vs GDPval / Remote Labor Index (OpenAI & Scale AI, 2025)**: GDPval assesses static, expert-level outputs on economically valuable single-turn tasks; EcoGym benchmarks dynamic, multi-turn plan-and-execute agency across 1,000+ interactive steps with real-time feedback loops.
- **vs Generative Agents (Park et al., 2023)**: Generative Agents focused on social simulation and open-ended believable behavior; EcoGym enforces strict quantitative economic accounting, metabolic constraints, and catastrophic failure penalties.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Establishes a pioneering open-source economic benchmark pairing compact action spaces with unbounded 365-day interaction horizons.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorously benchmarks 9 frontier models across 3 economic scenarios with 8 diagnostic ablations covering memory, context length, thinking mode, and human baselines.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally structured with mathematically rigorous POMDP formulations, clear dynamic transition equations, and insightful behavioral trajectory analyses.
- Value: ⭐⭐⭐⭐⭐ Provides an indispensable, high-stakes evaluation testbed that bridges the gap between toy benchmarks and real-world agent deployment in complex commercial ecosystems.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] CubeBench: Diagnosing Interactive, Long-Horizon Spatial Reasoning under Partial Observations](../../ICLR2026/llm_evaluation/cubebench_diagnosing_interactive_long-horizon_physical_intelligence_under_partia.md)
- [\[NeurIPS 2026\] Toward Skill-Native LLMs: Skill Entropy for Benchmarking and Training Long-Horizon Reasoning](https://en.papernotes.org/NeurIPS2026/llm_evaluation/toward_skill-native_llms_skill_entropy_for_benchmarking_and_training_long-horizo/)
- [\[NeurIPS 2026\] Towards Real-world Human Behavior Simulation: Benchmarking Large Language Models on Long-horizon, Cross-scenario, Heterogeneous Behavior Traces](towards_real-world_human_behavior_simulation_benchmarking_large_language_models_.md)
- [\[NeurIPS 2026\] CAREBench: Evaluating LLMs' Emotion Understanding by Assessing Cognitive Appraisal Reasoning](carebench_evaluating_llms_emotion_understanding_by_assessing_cognitive_appraisal.md)
- [\[NeurIPS 2026\] BBOWP-Bench: Evaluating LLMs on Black-Box Optimization Word Problems](https://en.papernotes.org/NeurIPS2026/llm_evaluation/bbowp-bench_evaluating_llms_on_black-box_optimization_word_problems/)

</div>

<!-- RELATED:END -->
