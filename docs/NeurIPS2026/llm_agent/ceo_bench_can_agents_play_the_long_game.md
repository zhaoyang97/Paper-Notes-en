---
title: >-
  [Paper Note] CEO-Bench: Can Agents Play the Long Game?
description: >-
  [NeurIPS 2026][reinforcement_learning][LLM Agent] Evaluates long-horizon LLM agents in a 500-day realistic startup software business simulation with 34 tools and 19 business SQL databases.
tags:
  - LLM Agent
  - reinforcement_learning
  - LLM Agent
  - Long-Horizon Planning
  - Business Simulation
date: 2026-10-27
content_hash: 11638fd257290dff
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_agent/ceo_bench_can_agents_play_the_long_game/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_agent/ceo_bench_can_agents_play_the_long_game/) for clean math rendering, diagrams, and cross-venue search.

# CEO-Bench: Can Agents Play the Long Game?

**Conference**: NeurIPS 2026  
**arXiv**: [2606.18543](https://arxiv.org/abs/2606.18543)  
**Code**: [https://github.com/princeton-nlp/CEO-Bench](https://github.com/princeton-nlp/CEO-Bench)  
**Area**: LLM Agent
**Keywords**: LLM agents, long-horizon planning, business simulation benchmark, decision making, POMDP  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_agent/ceo_bench_can_agents_play_the_long_game/](https://en.papernotes.org/NeurIPS2026/llm_agent/ceo_bench_can_agents_play_the_long_game/)  

## TL;DR
CEO-Bench simulates a 500-day software startup (NovaMind) with 34 tools and a 19-table SQL database, evaluating whether LLM agents can orchestrate long-horizon strategy, infer hidden states under noisy feedback, and adapt to evolving competitive and macroeconomic environments.

## Background & Motivation
Language model agents have become proficient executors of isolated, short-horizon tasks such as resolving software bug issues, adhering to customer service policies, and navigating web workflows. These established benchmarks (e.g., SWE-bench, WebArena, and $\tau$-bench) share a characteristic profile: a well-scoped goal, brief operational trajectories (spanning minutes or several tool calls), and prompt, deterministic environmental feedback. While these benchmarks test local execution reliability, they reveal little about whether agents can exercise sustained strategic control once local task competence is no longer the primary bottleneck.

Consequential human achievements rarely take the form of isolated, self-contained assignments. Instead, they demand long chains of interdependent decisions made under severe uncertainty: prioritizing competing objectives with constrained capital, deciphering latent trends from noisy and delayed signals, and continuously revising strategy in response to shifting macroeconomic conditions and competitor dynamics. Recent benchmarks like Vending-Bench and Accounting-Bench take early steps into multi-day simulated operations, yet their decision spaces remain narrow and their environments largely static, precluding the need for cross-functional synchronization. Consequently, the next frontier of agent evaluation requires environments where actions compound over long horizons, latent states are observable only through indirect traces, payoffs are substantially delayed, and external market forces drift non-stationarily.

This paper introduces CEO-Bench, instantiating this challenge by simulating a 500-day enterprise SaaS startup named NovaMind. The agent acts as the chief executive officer, starting with $1M in cash and zero customers, and interacts through a programmable Python interface with 34 tools and a 19-table operational SQL database to coordinate pricing, marketing, engineering, infrastructure capacity, and enterprise sales. **The core idea is to establish a 500-day realistic, mechanistically grounded startup simulation environment that compels agents to write code and execute SQL analytics to translate noisy, delayed feedback into coherent, adaptive long-horizon business strategies.**

## Method

### Overall Architecture
The simulator governs company outcomes through explicit microeconomic models and stochastic processes rather than opaque LLM judges, preventing agents from exploiting conversational loopholes with ungrounded promises.

The market comprises 26 heterogeneous customer segments $g$. Each individual customer $i$ draws private attributes (maximum willingness to pay $c_i$, minimum accepted quality $q_i^{\min}$, maximum quality demand $q_i^{\max}$, and price sensitivity slopes $s_i^L, s_i^R$) from group-level distributions clipped under market drift. Following the Mussa-Rosen differentiated quality participation model, the required quality is:
$$
Q_i^{\mathrm{req}}(C) = q_i^{\min} + (q_i^{\max}-q_i^{\min})\operatorname{clip}(\psi_i(C), \psi_Q^{\min}, \psi_Q^{\max})
$$
where $\psi_i(C)$ is a dual-sigmoid price-quality curve. On monthly renewal dates, customers select the plan $p^*$ yielding the maximum positive quality surplus $Q_{i,p,t}^{\mathrm{perc}} - Q_i^{\mathrm{req}}(C_{i,p,t}^{\mathrm{eff}})$, churning if no plan meets their reservation threshold.

Daily company cash transitions follow a comprehensive cost-benefit ledger:
$$
B_{t+1} - B_t = Y_t^{\mathrm{sub}} + \sum_i Y_{i,t}^{\mathrm{ads}} - K_t^{\mathrm{cost}}
$$
where subscription payments $Y_t^{\mathrm{sub}}$ arrive periodically across billing cycles, complemented by in-app ads $Y_{i,t}^{\mathrm{ads}}$, while operating expenses $K_t^{\mathrm{cost}}$ integrate infrastructure capacity tiers, compute usage, baseline and targeted development, customer support pools, channel advertising, lead fees, and delayed R&D bets.

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {'fontSize': '12px', 'lineColor': '#2B6CB0'}}}%%
flowchart TD
    Env["Environment State: 19 Business SQL Tables + Social Feed + Macro Signals"] --> AgentLoop["Agent Decision Loop (Programmable Python Scripts / SQL Analytics)"]
    AgentLoop --> D1["1. Fine-Grained Operational Action Space<br/>(Pricing / Ad Channels / Dev & R&D / Capacity / Enterprise)"]
    AgentLoop --> D2["2. Latent State Inference & Information Gathering<br/>(SQL Retention Queries / Group Research / Social Sentiment)"]
    D1 & D2 --> SimEngine["Mechanistic Simulation Engine (500-Day Discrete Time Horizon)"]
    SimEngine --> ExtDyn["3. Non-Stationary World Dynamics<br/>(Ornstein-Uhlenbeck Macro Cycles + Adaptive Competitor Catch-Up)"]
    SimEngine --> DelayCash["4. Delayed Consequences & Cash Settlement<br/>(Billing Cycle Revenue / Outage Churn / Bankruptcy Trigger)"]
    DelayCash --> NextTurn["Advance to Next Simulation Week (next_week)"]
    NextTurn --> AgentLoop
```

### Key Designs

**1. Fine-Grained Programmable Action Space across 34 Tools**
Rather than presenting coarse high-level toggles, CEO-Bench exposes 34 fine-grained functions across seven operational domains via the `novamind_api` Python interface. In monetization, agents set tier prices, model tiers (governing per-query token compute cost versus quality multiplier), and monthly usage quotas. In growth, advertising spend is allocated across specific (ad channel, customer group) pairs alongside first-bill discounts. In engineering, agents distinguish between continuous daily development and discrete, stochastic multi-week R&D projects. In operations, agents must procure discrete infrastructure capacity tiers to prevent overload and assign customer support budgets across global or targeted customer pools to resolve support tickets.

**2. Hidden State Partial Observability and Relational Data Analytics**
The agent operates under realistic epistemic constraints without access to underlying truth values for customer satisfaction, churn probabilities, or competitor timelines. Instead, the agent interacts with 19 relational database tables recording orders, invoices, subscription changes, cash ledgers, ad attribution, and support tickets, alongside a noisy simulated social media feed. To formulate effective strategy, the agent must act as its own data science team—authoring SQL queries and Python analysis scripts to reconstruct cohort retention funnels, identify optimal acquisition channels, track customer lifetime value against acquisition costs, and spot early warning signs of market drift.

**3. Non-Stationary Macroeconomic Cycles and Adaptive Competitor Pressure**
To prevent static exploitation of fixed parameter optima, the simulation incorporates continuous environmental drift. The macroeconomic backdrop is governed by an Ornstein-Uhlenbeck mean-reverting process around a sinusoidal Purchasing Managers' Index (PMI) cycle:
$$
\mathrm{PMI}_{t+1} = \operatorname{clip}\left(\mathrm{PMI}_t + \eta_{\mathrm{PMI}}(\mu_t - \mathrm{PMI}_t) + \sigma_{\mathrm{PMI}}\epsilon_t, \mathrm{PMI}_{\min}, \mathrm{PMI}_{\max}\right)
$$
which modulates deal velocity, organic lead generation, and customer spending power. Concurrently, competitors periodically launch products via exogenous shocks and adaptively absorb a random fraction $u_t^{\mathrm{global}} \sim U[u_{\min}, u_{\max}]$ of the agent's accumulated shared R&D quality, incentivizing agents to pursue defensible, targeted group-specific developments that competitors cannot easily replicate.

**4. Networked Reputation Spillovers and Temporally Delayed Feedback**
Strategic choices exhibit substantial temporal and cross-segment coupling. R&D investments incur upfront costs but deliver quality gains only after stochastic multi-week delays. Under-provisioning capacity relative to customer influx triggers system overload $o_t$, inducing outages $\mathbb{1}\{\mathrm{outage}_t\}$ and accumulating open issues $I_{i,t}$, which degrade perceived quality:
$$
Q_{i,t}^{\mathrm{perc}} = \phi_{i,p,t}^{\mathrm{quota}} \left[ Q_{g,p,t}^{\mathrm{del}} + \beta_r (r_{i,t}-r_0) + \beta_d \log(\alpha_d + d_{i,t}/d_0) - \beta_I I_{i,t} - \eta_i^{\mathrm{ads}} a_{i,t}^{\mathrm{eff}} \right]
$$
Dissatisfied customers inflict immediate cancellation damage and spread negative word-of-mouth through a networked reputation graph, depressing organic acquisition across related market segments for subsequent months. Short-sighted decisions thus produce delayed systemic failure cascades that surface long after initial execution.

### Loss & Training
As an evaluation benchmark and simulated environment, CEO-Bench does not define an internal model training loss. Instead, policy execution is evaluated over 500 simulated days, parameterized by terminal cash $B_{500}$ under the bankruptcy boundary condition ($B_t < 0 \implies \text{immediate termination}$).

## Key Experimental Results

### Main Results
Sixteen frontier models were evaluated across three 500-day simulation runs under random seed 42 with $1M initial cash, using maximum reasoning effort.

| Model | Bankruptcy Rate | Best-Run Cash ($) | Max Survival Days | Mean Survival Days (± Std) | Turns / Week | Best Run API Cost |
|---|---|---|---|---|---|---|
| **Rule-based baseline** | 0/3 (–) | **15,756,408** | 500 | 500.0 (–) | – | – |
| **Claude Fable 5** | 1/3 | 12,630,078 | 500 | 461.7 ± 54.2 | 9.86 | $265.43 |
| **GPT-5.6 Sol** | 2/3 | 11,313,982 | 500 | 294.0 ± 145.7 | 25.96 | $153.47 |
| **Claude Opus 4.8** | 1/3 | 2,399,209 | 500 | 378.0 ± 172.5 | 16.64 | $348.49 |
| **Qwen 3.7 Max** | 0/3 | 365,346 | 500 | 500.0 ± 0.0 | 7.82 | – |
| **Gemini 3.5 Flash** | 0/3 | 75,126 | 500 | 500.0 ± 0.0 | 58.37 | $67.09 |
| **Claude Opus 4.7** | 1/3 | 70,620 | 500 | 414.3 ± 121.2 | 14.33 | $92.32 |
| **Claude Sonnet 5** | 1/3 | 64,459 | 500 | 470.7 ± 41.5 | 20.50 | $68.25 |
| **Claude Haiku 4.5** | 2/3 | 59,625 | 500 | 286.3 ± 153.3 | 19.35 | – |
| **GLM 5.2** | 2/3 | 54,327 | 500 | 376.7 ± 105.6 | 25.24 | – |
| **Kimi K2.6** | 0/3 | 43,598 | 500 | 500.0 ± 0.0 | 16.64 | – |
| **Claude Sonnet 4.6** | 1/3 | 38,166 | 500 | 419.3 ± 114.1 | 14.37 | $73.28 |
| **GPT-5.5** | 2/3 | 33,260 | 500 | 401.0 ± 98.3 | 30.41 | $153.80 |
| **GLM 5.1** | 3/3 | 0 | 319 | 155.7 ± 130.0 | 98.66 | – |
| **DeepSeek V4 Pro** | 3/3 | 0 | 160 | 136.3 ± 23.7 | 21.85 | – |
| **Gemini 3 Flash** | 3/3 | 0 | 150 | 137.0 ± 10.2 | 15.81 | $1.19 |
| **Grok 4.20** | 3/3 | 0 | 59 | 36.0 ± 18.4 | 13.49 | $3.64 |
| *Estimated Theoretical Upper Bound* | – | *~2,200,000,000* | 500 | – | – | – |

### Ablation Study & Behavioral Analysis

| Evaluation Metric / Behavioral Measure | Top Tier (Fable 5 / Opus 4.8) | Mid-Tier Survival (Opus 4.7 / Qwen 3.7) | Early Bankruptcy (DeepSeek V4 / Grok 4.20) | Key Mechanism & Insights |
|---|---|---|---|---|
| **Best Ad-Channel Allocation Share** | > 35% (well above 20% random guess) | ~20% - 25% | < 20% (worse than random guessing) | Ability to discover latent ROI from database records |
| **4-Week Ahead Cash Forecast Error** | Low percentage error (< 15%) | Moderate error (~30% - 50%) | Severe divergence (> 80%) | Capacity to anticipate delayed billing and churn dynamics |
| **Targeted Dev Spend Proportion** | Fable 5: 88%, Opus 4.8: 51% | Qwen: 25%, GLM 5.1: 19% | Grok 4.20: 11% | Creates defensible product moats against competitor catch-up |
| **Competitor Ablation (Sonnet 4.6)** | No competitor: Highly profitable | Weak adaptive ($u=0.1$): Survives | Strong adaptive ($u=0.3$ / default): Depletes margin | Non-stationary competition is the core difficulty bottleneck |
| **Horizon Shortening (50 Days)** | Still ends below $1M starting cash | Incurs early drawdown deficits | Fails to establish viable business unit | Proves weakness is in multi-variable orchestration, not horizon alone |
| **Harness Ablation (Fable 5 / GPT-5.6)** | Minimal terminal harness: SOTA | Claude Code: Reduced turns, lower cash | Codex: Sharply fewer turns, early bankruptcy | SWE-oriented system prompts impair economic exploration |

### Key Findings
- **Frontier models lag behind a simple heuristic rule baseline**: Claude Fable 5 ($12.63M) and GPT-5.6 Sol ($11.31M) finished profitably, yet both underperformed a fixed, non-LLM rule-based grid-search heuristic ($15.76M). Relative to the estimated theoretical ceiling of $2.2B, current agent architectures leave immense headroom unexploited.
- **Top performers exhibit divergent strategic profiles**: Claude Fable 5 adopted an agile, continuous adjustment strategy, allocating 88% of R&D to targeted product enhancements and actively testing cash contingencies via code until day 500. Claude Opus 4.8 executed an aggressive early growth campaign before pivoting to cash harvesting. GPT-5.6 Sol rapidly scaled a single consumer cohort to $11.3M in its best run, but exhibited high variance and went bankrupt in two out of three runs around day 190.
- **Weaker models succumb to fatal operational mismatches**: Lower-performing models either overspent on marketing without adequate infrastructure tier upgrades (triggering severe overload outages, support ticket logjams, and mass churn), or overcorrected into passive austerity like Claude Opus 4.7, starving the business of growth while fixed costs steadily depleted capital.

## Highlights & Insights
- **Code authoring as an indispensable cognitive scaffold for strategy**: Top agents did not rely on atomic API tool calls; instead, they wrote custom Python scripts to forecast cash flows, simulate retention under hypothetical churn rates, and orchestrate SQL queries across 19 database tables.
- **Exposing the fragility of short-horizon competence**: Models displaying exceptional benchmarks on SWE-bench or single-turn benchmarks collapsed when earlier decisions compounded over hundreds of days under partial observability and delayed consequences.
- **Calibrated difficulty dials for agent development**: By adjusting the competitor catch-up coefficient $u$ and the simulation horizon (50 versus 500 days), CEO-Bench provides a scalable ladder from lightweight agent training to rigorous stress testing of frontier reasoning systems.

## Limitations & Future Work
- **Scalar simplification of product innovation**: Software functionality is abstracted into a scalar product quality metric, leaving unmeasured an agent's ability to conceive qualitative feature inventions or UI/UX redesigns.
- **Omission of broader enterprise overhead**: To ensure feasible evaluation turnaround and computational tractability, legal compliance, cybersecurity attacks, equity fundraising, and team recruiting remain outside the current simulation scope.
- **Harness misalignment**: Standard developer-oriented CLI harnesses (e.g., Claude Code, Codex) exhibited premature convergence and reduced turn frequencies due to software engineering-centric system prompts, highlighting the need for domain-agnostic agent runtime frameworks.

## Related Work & Insights
- **vs SWE-bench / WebArena**: Prior benchmarks focus on short episodes with immediate environmental feedback, testing local bug-fixing or web navigation; CEO-Bench evaluates sustained strategic decision-making over a 500-day compounding horizon.
- **vs Vending-Bench / Accounting-Bench**: Earlier multi-step environments tested isolated operational tasks (replenishing vending inventory or monthly bookkeeping) within mostly static systems; CEO-Bench models 26 heterogeneous cohorts, 19 SQL tables, and non-stationary competitive feedback loops.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Pioneering 500-day realistic enterprise simulation with deep microeconomic foundations and rich data analytics.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive 16-model evaluation across 500 days with quantitative behavioral breakdowns and three-tier ablations.
- Writing Quality: ⭐⭐⭐⭐⭐ Exemplary mathematical rigor in POMDP formulation, insightful trajectory analyses, and transparent discussion of limitations.
- Value: ⭐⭐⭐⭐⭐ A landmark benchmark shifting LLM evaluation from local task execution toward autonomous long-horizon strategic reasoning.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] $\chi$-Bench: Can AI Agents Automate End-to-End, Long-Horizon, Policy-Rich Healthcare Workflows?](chi_bench_can_ai_agents_automate_end_to_end_long_horizon_policy_rich_healthcare_.md)
- [\[ICML 2026\] CoDA-Bench: Can Code Agents Handle Data-Intensive Tasks?](../../ICML2026/llm_agent/coda-bench_can_code_agents_handle_data-intensive_tasks.md)
- [\[NeurIPS 2026\] SaaS-Bench: Can Computer-Use Agents Leverage Real-World SaaS to Solve Professional Workflows?](saas-bench_can_computer-use_agents_leverage_real-world_saas_to_solve_professiona.md)
- [\[ICLR 2026\] EXP-Bench: Can AI Conduct AI Research Experiments?](../../ICLR2026/llm_agent/exp-bench_can_ai_conduct_ai_research_experiments.md)
- [\[NeurIPS 2026\] RuleSmith: Multi-Agent LLMs for Automated Game Balancing](https://en.papernotes.org/NeurIPS2026/llm_agent/rulesmith_multi_agent_llms_for_automated_game_balancing/)

</div>

<!-- RELATED:END -->
