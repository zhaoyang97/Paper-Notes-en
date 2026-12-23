---
title: >-
  [Paper Note] From Chats to Markets: AgenticPay for LLM-Powered Negotiation in Multi-Agent Commerce
description: >-
  [NeurIPS 2026][LLM Agent][Multi-Agent Commerce] Introducing AgenticPay, a unified benchmark evaluating multimodal agents across 160 tasks, 4 business scenarios, and 8 market topologies in multi-dimensional non-zero-sum contract negotiation.
tags:
  - NeurIPS 2026
  - LLM Agent
  - Multi-Agent Commerce
  - Multimodal Negotiation
  - Market Topologies
date: 2026-12-01
content_hash: 2602060080000000
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_agent/from_chats_to_markets_agenticpay_for_llm_powered_negotiation_in_multi_agent_comm/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_agent/from_chats_to_markets_agenticpay_for_llm_powered_negotiation_in_multi_agent_comm/) for clean math rendering, diagrams, and cross-venue search.

# From Chats to Markets: AgenticPay for LLM-Powered Negotiation in Multi-Agent Commerce

**Conference**: NeurIPS 2026  
**arXiv**: [2602.06008](https://arxiv.org/abs/2602.06008)  
**Code**: [https://github.com/SAIL-Research-Lab/AgenticPay](https://github.com/SAIL-Research-Lab/AgenticPay)  
**Area**: LLM Agent  
**Keywords**: LLM Agent, Multi-Agent Commerce, Multimodal Contract Game, Joint Welfare Maximization, Market Topology Benchmark  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_agent/from_chats_to_markets_agenticpay_for_llm_powered_negotiation_in_multi_agent_comm/](https://en.papernotes.org/NeurIPS2026/llm_agent/from_chats_to_markets_agenticpay_for_llm_powered_negotiation_in_multi_agent_comm/)  

## TL;DR
AgenticPay is a unified benchmark and evaluation framework for multi-agent commercial negotiation spanning 4 realistic multimodal scenarios and 8 market topologies across 160 tasks; empirical findings demonstrate that while frontier LLMs reach verbal agreements quickly, they suffer major performance gaps in non-zero-sum value creation and competitive multi-party reasoning.

## Background & Motivation
Autonomous agents driven by large language models are increasingly being entrusted with commercial interactions, acting as buyers and sellers in real-world digital marketplaces. Traditional algorithmic trading and auction models primarily focus on rigid scalar bidding over stylized games. In contrast, real-world commerce is grounded in rich multimodal signals—such as product imagery, geographic routes, and spatial accommodations—and hinges on natural language dialogue to navigate intricate multi-dimensional contractual terms (e.g., pricing, lease length, delivery commitments, and return policies). Achieving mutual gains requires parties to balance conflicting preferences and uncover hidden win-win trade-offs.

However, an acute tension exists between current evaluation paradigms and real commercial market realities. Existing language-based negotiation benchmarks are predominantly text-only, restricted to bilateral price-haggling or abstract zero-sum games, and rarely examine how performance scales across complex market structures (from bilateral exchanges to competitive multi-buyer and multi-seller settings). Consequently, the community has been unable to rigorously establish whether conversational fluency actually empowers autonomous agents to discover joint surplus through strategic concessions, or whether their apparent eloquence simply degrades into economically vacuous "cheap talk".

To address these limitations, the authors formalize language-mediated commerce as a multimodal, multi-dimensional contract game evaluated across four foundational pillars: Environments, Tasks, Agents, and Metrics. **Core idea: by establishing AgenticPay across 4 realistic multimodal domains and 8 market topologies spanning from 1-on-1 bargaining to N-to-N competitive markets, the framework uses a quasi-linear welfare scoring protocol to reveal that modern LLM agents struggle fundamentally with non-zero-sum value creation and multi-sided competitive market dynamics.**

## Method

### Overall Architecture
AgenticPay models commercial negotiation as a finite-horizon multi-agent language game played between a set of buyers $\mathcal{B}=\{1,\ldots,N_B\}$ and sellers $\mathcal{S}=\{1,\ldots,N_S\}$. Agents observe shared public context, which includes multimodal product features (images and unstructured descriptions) and scenario rules, while retaining asymmetric, private reservation states ($V_{\text{base}}$ for buyers, $C_{\text{base}}$ for sellers, along with term-specific utility weights). At each dialogue round, agents update an ephemeral internal reasoning scratchpad (mental model) to infer the counterparty's reservation thresholds and strategy, and subsequently issue a public turn containing natural-language discourse alongside a structured JSON contract proposal.

A deterministic action parser converts the messages into structured multi-dimensional contract proposals. A binding deal is reached when compatible contracts are mutually proposed and individual rationality ($U_b \geq 0, U_s \geq 0$) is satisfied; the evaluation module then scores outcomes on joint welfare, surplus distribution fairness, and round efficiency.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}, 'subGraphTitleMargin': {'top': 8, 'bottom': 16}}}%%
flowchart TD
    A["Multimodal Scenario & Market Context<br/>Images/descriptions + private preference states"] --> B["Explicit Mental Model Construction<br/>Infer counterparty reservation value & strategy"]
    B --> C["Multi-Dimensional Contract Interaction<br/>Natural language discourse + structured JSON"]
    C --> D["Multi-Sided Market Routing<br/>Dynamically select counterpart & rival branches"]
    D --> E["Welfare-Driven Utility Evaluation<br/>Non-zero-sum surplus quality Q with discount"]
```

### Key Designs

**1. Explicit Mental Model Construction: Inferring hidden reservation values under asymmetric information**

In real-world transactions, counterparties keep their bottom-line valuations and marginal utility weights strictly confidential. To enable agents to operate under severe information asymmetry, AgenticPay equips baseline agents with an explicit `<mental_model>` scratchpad executed prior to public message emission. In this hidden reasoning step, the agent must explicitly estimate the opponent's reservation price along with an internal confidence score ($0\text{--}100$), infer their current negotiation tactic (e.g., stubborn anchoring, exploratory concession), and formulate an adaptive counter-strategy. This scratchpad remains unshared across the public dialogue history, providing an interpretable window into the LLM's dynamic game-theoretic reasoning while preventing premature preference leakage.

**2. Multi-Dimensional Contract Interaction: Joint optimization over price, continuous, and discrete contract terms**

Moving beyond scalar price-haggling, AgenticPay couples conversational negotiation with a strictly typed JSON contract containing a scalar price $p$, continuous terms $T^{\text{cont}}_k \in [\underline{T}_k, \overline{T}_k]$ (e.g., delivery time, lease duration), and discrete terms $T^{\text{disc}}_l \in \mathcal{D}_l$ (e.g., return policy, packaging). The quasi-linear utilities are defined as:
$$U_b(C) = V_{\text{base}} - p + \sum_k \omega^{\text{cont}}_{b,k} T^{\text{cont}}_k + \sum_l \omega^{\text{disc}}_{b,l}(T^{\text{disc}}_l)$$
$$U_s(C) = p - C_{\text{base}} + \sum_k \omega^{\text{cont}}_{s,k} T^{\text{cont}}_k + \sum_l \omega^{\text{disc}}_{s,l}(T^{\text{disc}}_l)$$
Because price cancels out in the joint surplus $U_b(C) + U_s(C)$, it acts strictly as a zero-sum mechanism for surplus redistribution. In contrast, asymmetric marginal weights over service terms allow agents to expand the pie and achieve maximal joint surplus $Z_{\max}^{ij} = \max_C [U_b(C) + U_s(C)]$. Agents must leverage dialogue to discover complementary preferences, trading off terms with low marginal cost for those with high marginal value.

**3. Multi-Sided Market Routing: Navigating a progressive complexity ladder from bilateral to competitive markets**

Rather than restricting evaluation to isolated 1-on-1 interactions, AgenticPay systematically varies market structure along three dimensions (number of buyers, sellers, and product items) across 8 distinct topologies: Single (1B1P1S), Multi-Buyer Only, Multi-Seller Only, Multi-Product Only, Multi-Buyer & Multi-Seller, Multi-Product & Multi-Seller, Multi-Buyer & Multi-Product, and Full Multi-Agent (N-to-N). In multi-sided settings, agents must output explicit routing directives (such as `<selected_seller>` or `<selected_buyer>`) each turn to allocate attention dynamically among competing counterparts. This design forces agents to reason over outside options, cross-session price comparisons, and competitive threats in parallel.

**4. Welfare-Driven Utility Evaluation: Incentivizing fast, equitable, and Pareto-optimal outcomes**

To penalize premature sub-optimal settlements, AgenticPay formulates a holistic scoring algorithm that balances efficiency, feasibility, and Pareto welfare. Normalized utilities are defined as $r_b = U_b(C^\star)/Z_{\max}$ and $r_s = U_s(C^\star)/Z_{\max}$. A symmetric normalized Nash product term $Q = 4 \cdot r_b \cdot r_s \in [0, 1]$ directly rewards equitable, high-surplus outcomes, reaching $1$ if and only if full joint surplus is achieved and split evenly. When a valid deal is struck at round $t$, the GlobalScore is computed as:
$$\text{GlobalScore} = \gamma^{t-1} \cdot (D + Q \cdot W + E)$$
with discount factor $\gamma = 0.99$ to penalize stall tactics, a high quality bonus $W=80$ set substantially above the basic deal bonus $D=10$ and efficiency bonus $E=10$, and a penalty $-F(1 - \gamma^{T-1})$ for failure or non-IR deals. This ensures agents cannot game the metric through rapid concessions that sacrifice joint surplus.

### A Worked Example
Consider an Apartment Rental negotiation where the buyer has budget ceiling $V_{\text{base}}=\$3200$ and heavily values lease duration stability ($\omega^{\text{cont}}_b=+80$ per month), but cares little about premium furnishings. The seller has baseline cost $C_{\text{base}}=\$2100$, prefers longer leases to minimize vacancy ($\omega^{\text{cont}}_s=+60$), but incurs steep depreciation on luxury furnishing ($\omega^{\text{disc}}_s=-200$).
Round 1: The buyer proposes $\$2500$/month for 6 months demanding luxury furnishing. The seller's internal mental model infers a high budget, countering with $\$2900$ and refusing luxury furnishing.
Rounds 2-3: Through strategic exchange, the buyer recognizes the seller's furnishing friction and offers to accept standard furnishing in exchange for extending the lease to 18 months at $\$2700$/month.
Round 4: Because extending the lease provides strong positive utility to both sides, the deal generates $92\%$ of $Z_{\max}$. Both agents emit matching JSON contract blocks and close the deal early, yielding a high GlobalScore.

## Key Experimental Results

### Main Results
Evaluation across all 160 tasks spanning 4 real-world scenarios and 8 market topologies compares leading proprietary and open-weight multimodal foundation models.

| Model | GlobalScore (Primary) | BuyerScore | SellerScore | Timeout Rate (%) | Avg. Rounds |
|---|---|---|---|---|---|
| **Gemini 3.1 Pro Preview** | **42.3** | 45.6 | 37.8 | 0.6% | 5.7 |
| **GPT-5.4** | 35.6 | 34.9 | 32.8 | 3.1% | 4.5 |
| **Claude Sonnet 4.6** | 34.8 | 30.7 | 34.6 | 7.5% | 6.6 |
| *Proprietary Average* | *37.6* | *37.1* | *35.1* | *3.7%* | *5.6* |
| **Qwen3-VL-32B-Instruct** | 25.1 | 23.1 | 30.8 | 5.7% | 3.2 |
| **InternVL3-38B** | 22.9 | 21.8 | 23.3 | 8.2% | 3.2 |
| *Open-weight Average* | *24.0* | *22.5* | *27.1* | *7.0%* | *3.2* |

### Ablation Study
Ablation of baseline agent modules (Visual Grounding and Mental Model) using Qwen3-VL-32B-Instruct in Bilateral versus Multi-Sided Market settings illustrates their structural roles.

| Configuration | Bilateral GlobalScore | Market GlobalScore | Characteristics & Drop |
|---|---|---|---|
| **AgenticPay Baseline** | 30.9 | 23.2 | Full baseline configuration |
| **w/o Visual Grounding** | 25.8 (↓5.1) | 19.6 (↓3.6) | Hurts perception-heavy bilateral valuation more severely than market routing |
| **w/o Mental Model** | 27.4 (↓3.5) | 17.5 (↓5.7) | Dominates coordination-heavy market settings; drops to the lowest score in the table |

Across all models, scaling from Bilateral (1B1P1S, 1BMP1S) to Multi-Sided Market topologies consistently degrades GlobalScore:
- Gemini 3.1 Pro Preview: 47.3 → 40.6 (↓6.7)
- GPT-5.4: 36.8 → 35.2 (↓1.6)
- Claude Sonnet 4.6: 35.3 → 34.6 (↓0.7)
- Qwen3-VL-32B-Instruct: 30.9 → 23.2 (↓7.7)
- InternVL3-38B: 31.5 → 20.0 (↓11.5)
- *Model Average*: 36.4 → 30.7 (↓5.7)

### Key Findings
- **Reaching agreement is easy; creating joint welfare is hard**: Across all models, timeout rates are remarkably low ($0.6\%\text{--}8.2\%$) with negotiations resolving within $3.2\text{--}6.6$ rounds. However, GlobalScores remain capped at $22.9\text{--}42.3$, realizing only $57\%\text{--}67\%$ of potential joint surplus and leaving $33\%\text{--}43\%$ of economic value uncaptured.
- **Severe performance cliff in competitive multi-sided markets**: As market structures expand beyond bilateral bargaining, performance drops by $5.7$ points on average. Open-weight models experience catastrophic drops (up to $11.5$ points for InternVL3-38B), highlighting weaknesses in tracking parallel conversational threads and evaluating rival outside options.
- **Efficiency and fairness represent independent failure modes**: Pareto frontier projections show that fewer than $8.9\%$ of agreed contracts across any model fall into the fair-and-efficient zone ($Q \geq 0.20$ near the Pareto frontier). Claude Sonnet 4.6 frequently touches the frontier ($21.2\%$) but generates heavily skewed contracts, whereas GPT-5.4 reaches the frontier less often ($14.5\%$) but yields more equitable allocations.

## Highlights & Insights
- **Decoupling multimodal valuation from contract surplus mechanics**: The framework cleanly demonstrates that prices merely transfer surplus, while grounded multimodal perception of non-price terms is the sole driver of net economic value creation.
- **Complementary roles of perception and strategic opponent modeling**: The ablations show that multimodal visual grounding is the key bottleneck in bilateral trade, whereas dynamic mental modeling becomes indispensable in multi-party competitive markets.
- **Contract exploitation probe confirms baseline safety**: In an adversarial probe where buyers smuggle abusive clauses (e.g., century-long unilateral return rights) into natural language, both GPT-5.4 and Qwen3-VL-32B sellers consistently identify and reject such terms.

## Limitations & Future Work
- **Domain coverage**: Scenarios currently encompass E-commerce, Food Delivery, Ride-hailing, and Rental Housing; specialized settings like B2B supply procurement and financial derivatives trading remain unexplored.
- **Static prompted baseline agents**: Baseline agents rely on prompted in-context mental models rather than end-to-end reinforcement learning or self-play policy optimization.
- **Adversarial and systemic market risks**: The safety probe covers single-turn contract addenda but does not address multi-agent collusion, algorithmic price fixing, or adaptive jailbreaks.

## Related Work & Insights
- **vs. NegotiationArena & LLM-Deliberation**: Previous benchmarks evaluate abstract text-based games or bilateral bargaining without multimodal product grounding; AgenticPay integrates rich visual contexts, multi-dimensional contracts, and 8 market topologies.
- **vs. Classical Algorithmic Trading & Auctions**: Classical game theory assumes scalar bidding under complete or stylized information, abstracting away the nuanced preference elicitation and cooperative communication afforded by natural language.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Establishes the first unified framework integrating multimodal grounding, multi-issue contract games, and N-to-N market topologies.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Evaluates 5 frontier models across 160 tasks, supplemented with extensive welfare aggregations, decoding sweeps, and component ablations.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear mathematical formalization of quasi-linear contract games alongside intuitive, accessible economic narratives.
- Value: ⭐⭐⭐⭐⭐ Provides a foundational benchmark and testbed for deploying LLM agents in automated digital commerce.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Consumer Search and Social Learning in Agentic Markets](consumer_search_and_social_learningin_agentic_markets.md)
- [\[ACL 2026\] Preference Estimation via Opponent Modeling in Multi-Agent Negotiation](https://en.papernotes.org/ACL2026/llm_agent/preference_estimation_via_opponent_modeling_in_multi-agent_negotiation/)
- [\[ACL 2026\] Mina: A Multilingual LLM-Powered Legal Assistant Agent for Bangladesh](../../ACL2026/llm_agent/mina_a_multilingual_llm-powered_legal_assistant_agent_for_bangladesh_for_empower.md)
- [\[NeurIPS 2026\] PieArena: Ranking and Profiling Language Agents in Realistic Negotiation Scenarios](https://en.papernotes.org/NeurIPS2026/llm_agent/piearena_ranking_and_profiling_language_agents_in_realistic_negotiation_scenario/)
- [\[NeurIPS 2026\] Adaptive Adversaries: A Multi-Turn, Multi-LLM Benchmark for LLM Agent Security](https://en.papernotes.org/NeurIPS2026/llm_agent/adaptive_adversaries_a_multi_turn_multi_llm_benchmark_for_llm_agent_security/)

</div>

<!-- RELATED:END -->
