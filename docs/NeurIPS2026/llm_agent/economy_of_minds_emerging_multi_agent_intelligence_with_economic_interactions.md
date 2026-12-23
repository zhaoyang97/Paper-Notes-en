---
title: >-
  [Paper Note] Economy of Minds: Emerging Multi-Agent Intelligence with Economic Interactions
description: >-
  [NeurIPS 2026][Others][Multi-Agent System] A decentralized agent economy inspired by Hayek's market theory where local auction bidding, bucket-brigade credit transfers, and wealth-driven evolutionary selection turn weak partial LLM agents into strong collective intelligence.
tags:
  - NeurIPS 2026
  - Others
  - Multi-Agent Systems
  - Market Mechanisms
  - Credit Assignment
date: 2026-10-29
content_hash: 36d2eae3d8cb2ea9
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_agent/economy_of_minds_emerging_multi_agent_intelligence_with_economic_interactions/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_agent/economy_of_minds_emerging_multi_agent_intelligence_with_economic_interactions/) for clean math rendering, diagrams, and cross-venue search.

# Economy of Minds: Emerging Multi-Agent Intelligence with Economic Interactions

**Conference**: NeurIPS 2026  
**arXiv**: [2606.02859](https://arxiv.org/abs/2606.02859)  
**Code**: [https://github.com/zhentingqi/Economy-of-Minds](https://github.com/zhentingqi/Economy-of-Minds)  
**Area**: LLM Agent  
**Keywords**: multi-agent systems, market mechanisms, decentralized coordination, credit assignment, evolutionary adaptation  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_agent/economy_of_minds_emerging_multi_agent_intelligence_with_economic_interactions/](https://en.papernotes.org/NeurIPS2026/llm_agent/economy_of_minds_emerging_multi_agent_intelligence_with_economic_interactions/)  

## TL;DR
Inspired by Friedrich Hayek's decentralized market theory, Economy of Minds (EoM) organizes weak partial LLM agents through local competitive auctions, peer-to-peer bucket-brigade payments, and wealth-based evolutionary selection, enabling global multi-step planning and specialization to emerge without centralized coordination.

## Background & Motivation
Multi-agent systems (MAS) powered by large language models have emerged as an effective paradigm for tackling complex compositional problems that exceed the context window, tool capacity, or inference budget of a single model. However, standard architectures (such as MetaGPT and ChatDev) rely heavily on a centralized orchestrator to decompose workflows, assign specialized roles, and route intermediate messages. This central coordination model faces two foundational bottlenecks: first, the central gate acts as a throughput bottleneck and a single point of failure under long-horizon reasoning; second, management complexity scales unfavorably as the agent society expands, making adaptive role discovery and dynamic topology restructuring computationally brittle.

Human economic organization offers an alternative model for decentralized, scalable intelligence. In *The Use of Knowledge in Society*, Friedrich Hayek argued that the core economic challenge is not mathematical optimization under centralized knowledge, but utilizing fragmented knowledge dispersed across many autonomous actors. Free markets coordinate complex behavior through the price system, allowing agents to specialize and trade without requiring global awareness or central direction. Early computational attempts like Eric Baum's Hayek Machine demonstrated that market pressure can provide natural credit assignment for symbolic rule-based systems, but how to marry microeconomic incentives with modern foundation models to achieve scalable, emergent intelligence in digital environments has remained an open question.

This paper tackles the challenge by replacing rigid, hand-crafted control pipelines with an open market economy of language agents. **Core idea: instantiate an Economy of Minds (EoM) where partial LLM agents compete via auctions for execution rights, transfer wealth via a bucket-brigade rule to achieve backward credit assignment, and undergo wealth-driven evolutionary exploration and exploitation, letting complex planning and division of labor emerge purely from local economic incentives.**

## Method

### Overall Architecture
EoM formulates multi-agent problem solving as a decentralized economy operating over a partially observed Markov decision process (POMDP). The population consists of specialized "partial agents" instantiated with diverse system prompts on top of a single frozen LLM backbone. The architecture integrates two coupled loops: (1) **Within-episode planning**, where eligible agents wake up locally, bid in competitive auctions for execution rights, execute actions, and transfer wealth along the trajectory via the bucket-brigade rule to propagate downstream value backward; and (2) **Cross-episode adaptation**, where agents incur periodic survival rent, insolvent agents ($W_a \le 0$) go bankrupt and are pruned, and wealthy agents are selected as parents for prompt mutation, continuously refining the society's behavior and collective topology.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Environment Observation o_t & Workspace"] --> B["1. Local Wake-Up Predicate<br/>Eligible agent subset E_t evaluated"]
    B --> C["2. Fixed-Bid Auction<br/>Highest bidder wins control of action"]
    C --> D["3. Bucket-Brigade Payment<br/>Action execution & peer-to-peer wealth transfer"]
    D --> E{"Episode Terminated & Reward Produced?"}
    E -->|No: Next step transition| A
    E -->|Yes: Sparse outcome reward credited| F["4. Economic Selection & Adaptation<br/>Rent deduction, bankruptcy pruning & mutation"]
```

### Key Designs

**1. Local triggering predicates and fixed-bid auctions: eliminating central orchestrators**
Centralized orchestrators require global state visibility and complex scheduling logic to decide which agent should act. EoM decouples this by equipping each agent $a$ with a local triggering predicate $\phi_a(o) = \mathrm{LLM}_\theta(p_a^{\text{trig}}; o) \in \{0, 1\}$ and an action policy $\pi_a(\cdot \mid o) = \mathrm{LLM}_\theta(p_a^{\text{act}}; o)$, both driven by role-specific prompts on a shared frozen LLM backbone. At step $t$, the system identifies the eligible set $E_t = \{a \in \mathcal{P}_e : \phi_a(o_t) = 1\}$. Control is awarded to the highest bidder $a_t^\star = \arg\max_{a \in E_t} b_a$ without any central arbitrator. Crucially, bids are not dynamically generated on the fly, which prevents inflationary speculative bubbles. Instead, a newly introduced novice agent $a'$ receives a locked bid based on the novice bidding rule:
$$b_{a'} = \left(\max_{a \in C_t} b_a\right) + \varepsilon_{a'}, \quad \varepsilon_{a'} \sim \mathcal{D}_\varepsilon$$
where $C_t$ is the competing eligible set and $\varepsilon_{a'}$ is a small positive perturbation. This guarantees that every newcomer gets tested at least once in the market before market forces decide its survival.

**2. Bucket-brigade wealth transfers: decentralized backward credit assignment**
Assigning credit across long-horizon trajectories under sparse outcome rewards is notoriously challenging. EoM incorporates Holland's bucket-brigade transfer rule:
$$W_{a_t^\star} \leftarrow W_{a_t^\star} - b_{a_t^\star} + r_t, \quad W_{a_{t-1}^\star} \leftarrow W_{a_{t-1}^\star} + b_{a_t^\star}$$
The auction winner $a_t^\star$ pays its bid to the predecessor $a_{t-1}^\star$ that produced the prior state, while collecting any immediate environmental reward $r_t$. Under this mechanism, an agent profits not only by directly receiving environmental reward at the terminal step, but by generating intermediate states that downstream agents are willing to pay highly to build upon. Value naturally propagates backward along productive trajectories. The authors theoretically establish that this market selection drives surviving bids toward the true continuation value ($V^\star(x) - \varepsilon_{\max} \le \beta_\infty(x) \le V^\star(x)$) and aligns with ordered marginal Shapley contributions in DAG workflows.

**3. Survival rent and bankruptcy selection: continuous elimination of unproductive agents**
In open-ended multi-agent systems, ineffective or malicious agents can easily cause deadlocks or waste computational resources. EoM enforces a hard economic budget and a periodic survival rent $\rho \ge 0$ charged every $K_r$ episodes ($W_a \leftarrow W_a - \rho$). If an agent overbids without producing downstream value or remains dormant without generating income, its expected wealth drift becomes strictly negative. When an agent's wealth drops to $W_a \le 0$, it is declared bankrupt and permanently removed from the population $\mathcal{P}$. Theoretical proofs demonstrate that both individual malicious overbidders and externally loss-making colluding cartels go extinct almost surely in finite time.

**4. Wealth-driven exploitation and exploration: prompt refinement and topology self-contraction**
Between episodes, the population evolves along two economic pathways. Under exploitation, wealthy agents that repeatedly contribute to successful episodes are selected as parents; a prompt generation operator $\mathcal{G}$ mutates their prompts to preserve successful reasoning patterns while exploring local variations. Under exploration, bankrupt agents are replaced by amended prompts designed to repair observed failure modes or cover complementary capabilities. In practice, this economic selection pressure causes agents to internalize rigorous self-auditing routines (e.g., governing-principle checks, degree-of-freedom counting, and substitute-back verification in scientific reasoning), which in turn changes the wake-up landscape and allows macro-level interaction topologies to self-contract into efficient, compact pipelines.

### A Worked Example
Consider an open-ended scientific problem from FrontierScience-Research:
1. **Early-stage evolution (redundant auditing loop)**: On complex tasks like Josephson-junction modeling, early Executer agents lack internal verification rigor. The triggering predicates wake up five distinct roles across ten steps: Literature provides theoretical background $\to$ Planner decomposes subgoals $\to$ Executer performs algebra $\to$ Verifier flags dimensional inconsistencies $\to$ Executer revises $\to$ Verifier audits $\to$ Planner re-scopes $\to$ Executer finishes $\to$ Verifier confirms $\to$ Answer synthesizes the output. The trajectory achieves a score of 0.75, and wealth is shared across all contributing actors.
2. **Late-stage evolution (compact specialist pipeline)**: Over multiple generations, the winning Executer lineage internalizes component-wise expansions, unit checks, and substitute-back falsification. When presented with a protein-purification task at episode 33, the Executer executes the complete derivation cleanly. External Verifier agents evaluate the workspace, determine that no intervention is required, and return NO. The entire episode contracts into a 3-step direct workflow: `Planner -> Executer -> Answer`, earning a perfect 1.00 score. The society naturally streamlines its workflow without manual pipeline redesign.

## Key Experimental Results

### Main Results
EoM was evaluated across five diverse domains: mathematical reasoning (MATH), financial research (Finance-Agent-Bench), open-ended scientific inquiry (FrontierScience-Research), deep learning accelerator mapping design (Gemmini ResNet-50 convolution kernels, measured by Energy-Delay Product EDP, lower is better), and distributed-system data-transfer optimization (Cloudcast code iteration cost, lower is better). In all tasks, constrained partial agents coordinated via EoM were compared against complete-agent baselines with full task access.

| Domain / Benchmark | Metric | Initial Performance | EoM Trained (Ours) | Baseline (Complete/Specialized) | Gain / Improvement |
|---|---|---|---|---|---|
| MATH (Llama-3.1-8B) | Pass@1 Accuracy (%) | 15.9 ± 1.37 | **57.0 ± 3.36** | 51.9 (Complete ReAct) | +5.1% absolute gain over complete agent |
| MATH (Gemma-2-9B) | Pass@1 Accuracy (%) | 4.2 ± 0.52 | **45.1 ± 4.12** | 44.3 (Complete ReAct) | +0.8% absolute gain over complete agent |
| Finance-Agent-Bench | Accuracy (%) | 45.0 | **60.0** (Best 65.0) | 50.0 (Debate) / 45.0 (ReAct) | +10.0% to +15.0% accuracy gain |
| FrontierScience-Research | Accuracy (Mean / Best %) | - | **8.5 / 20.0** | 1.8 / 5.0 (GEA with Gemini-3-Flash) | **4.7× Mean / 4.0× Best gain** |
| Accelerator Design (EDP) | Avg. EDP ($\mu\text{J}\cdot\text{Mcyc}$) ↓ | - | **39.3** | 43.1 (ReAct) / 80.2 (DOSA) | **51.0% reduction** vs. DOSA, 8.8% vs. ReAct |
| Cloudcast (Code Optimization) | Total Egress Cost ↓ | - | **673 (Best 657)** | 930 (OpenEvolve 300-iter) / 999 (Best-of-N) | **29.4% cost reduction**, fewer iterations |

### Ablation Study
The authors conducted comprehensive ablations on MATH (parameter sensitivity) and Finance-Agent-Bench (component contribution):

| Benchmark & Configuration | Mean Metric (%) | Best Metric (%) | Key Takeaways & Impact |
|---|---|---|---|
| **MATH: Full EoM System** | **43.9** | **57.0** | Optimal balance between capital accumulation and selection pressure |
| MATH: Large Rent ($\times 10$ Rent) | 41.8 | 47.0 | Excessive overhead causes premature bankruptcy of promising agents |
| MATH: Small Reward ($\times 0.2$ Reward) | 39.0 | 44.0 | Compressed price gradient blurs backward credit assignment |
| MATH: Large Reward ($\times 4$ Reward) | 40.9 | 47.0 | Loose capital allows mediocre agents to linger, slowing selection |
| **Finance: Full EoM System** | **52.5** | **65.0** | Full economic cycle with exploration, exploitation, and auctions |
| Finance: w/o Auction | 48.0 | 58.5 | Loses price-based decentralized control allocation (-4.5% mean) |
| Finance: w/o Exploration | 26.0 | 40.0 | **Catastrophic performance drop (-26.5%)**; cannot recover from failure |
| Finance: w/o Exploitation | 33.5 | 60.0 | **Severe degradation (-19.0%)**; cannot replicate successful patterns |

### Key Findings
- **Dual-engine evolution is vital**: Removing exploration leads to a devastating drop from 52.5% to 26.0%, proving that continual injection of amended agents informed by bankruptcy is crucial for avoiding dead ends. Removing exploitation similarly lowers mean accuracy to 33.5%, showing that scaling requires propagating winning lineages.
- **Easy-to-hard curricula foster cross-difficulty transfer**: Training on an easy-to-hard task stream on MATH significantly improves performance on the hardest Level 5 problems (rising from ~10% to ~20%), demonstrating that reusable modular reasoning routines learned on simpler tasks can be effectively recomposed on harder ones.
- **Specialists outcompete and resist generalist monopolies**: Introducing a full-tool "generalist" agent into Finance-Agent-Bench does not collapse the system into a centralized monopoly. The generalist briefly expands during early tasks but eventually contracts to a single agent, while tool-specialized agents (e.g., Edgar search, Tavily web search) expand to 5-8 agents. The generalist's prompt becomes diluted with broad procedural cautions, whereas specialists evolve sharp, domain-specific verification heuristics that win targeted auctions.
- **Autonomous discovery of reusable hardware design patterns**: On the Gemmini accelerator benchmark, without any prior domain-specific templates, EoM autonomously converged on the classic "output-stationary" dataflow for bottleneck $1\times 1$ convolutions, cutting EDP by up to $37.5\times$ on the most challenging kernels.

## Highlights & Insights
- Replaces traditional centralized multi-agent orchestrators with a pure microeconomic interaction framework, demonstrating that complex multi-step planning, role specialization, and topology adaptation can emerge organically from local economic incentives.
- Adopts Holland's bucket-brigade algorithm to solve the credit assignment problem in LLM-based multi-agent reasoning, theoretically and empirically validating that value flows backward along causal execution chains without requiring dense process supervision.
- Discovers a striking co-evolution between prompt-level reasoning discipline and macroscopic workflow topology: as individual agents internalize self-verification checks, the emergent execution graph naturally condenses from multi-turn exploratory loops into concise pipelines.

## Limitations & Future Work
- **Adaptation confined to prompt space**: In the current implementation, all learning occurs via system prompt mutations on a shared, frozen LLM backbone. Extending the economic selection mechanism to parameter space (e.g., test-time LoRA or online reinforcement learning updates) remains an important frontier.
- **Reliance on external environment rewards**: While auction bidding and peer transfers operate in a fully decentralized manner, terminal evaluations and reward injections still depend on an external environment oracle.
- **Inference token overhead during wake-up evaluation**: In large agent populations, running LLM-based triggering predicates for every agent at each step incurs substantial token costs, highlighting the need for lightweight routing models or hierarchical wake-up filters.

## Related Work & Insights
- **vs. MetaGPT / ChatDev**: Conventional multi-agent frameworks rely on pre-engineered software engineering SOPs or static DAG workflows. EoM eliminates pre-configured communication topologies, allowing execution pathways to adapt dynamically through market competition.
- **vs. Multi-Agent Debate (MAD)**: Multi-agent debate focuses on improving factual consistency through unweighted conversational consensus without economic stakes or evolutionary selection. EoM introduces hard budget constraints and bankruptcy, driving persistent role differentiation.
- **vs. Group-Evolving Agents (GEA) / OpenEvolve**: While GEA uses centralized memory pools for experience sharing, EoM's evolutionary dynamics are strictly endogenous to bilateral transaction records and solvency constraints, providing built-in resistance against unhelpful or collusive behaviors.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ [Pioneering integration of Hayekian market dynamics and bucket-brigade credit transfers into modern LLM agent societies]
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ [Extensive evaluations across 5 challenging domains, comprehensive parameter ablations, and rigorous theoretical proofs]
- Writing Quality: ⭐⭐⭐⭐⭐ [Clear exposition linking microeconomic theory to macroscopic emergent intelligence, enriched by informative case studies]
- Value: ⭐⭐⭐⭐⭐ [Opens a foundational avenue for scaling decentralized, self-organizing multi-agent intelligence in the post-foundation-model era]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Control Charts for Multi-Agent Systems](https://en.papernotes.org/NeurIPS2026/llm_agent/control_charts_for_multi_agent_systems/)
- [\[ICLR 2026\] Modeling Others' Minds as Code](../../ICLR2026/llm_agent/modeling_others_minds_as_code.md)
- [\[NeurIPS 2026\] Conformal Agent Error Attribution](conformal_agent_error_attribution.md)
- [\[NeurIPS 2026\] Improving the Efficiency of Language Agent Teams with Adaptive Task Graphs](improving_the_efficiency_of_language_agent_teams_with_adaptive_task_graphs.md)
- [\[NeurIPS 2026\] Recursive Multi-Agent Systems](recursive_multi_agent_systems.md)

</div>

<!-- RELATED:END -->
