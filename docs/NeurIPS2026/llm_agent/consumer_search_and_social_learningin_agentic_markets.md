---
title: >-
  [Paper Note] Consumer Search and Social Learning in Agentic Markets
description: >-
  [NeurIPS 2026][LLM Agent][Agentic Markets] A microeconomic theory of sequential consumer search with multi-stage screening and intertemporal social learning in AI agent markets.
tags:
  - NeurIPS 2026
  - LLM Agent
  - Agentic Markets
  - Consumer Search
  - Social Learning
date: 2026-12-01
content_hash: 2603258930000000
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_agent/consumer_search_and_social_learningin_agentic_markets/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_agent/consumer_search_and_social_learningin_agentic_markets/) for clean math rendering, diagrams, and cross-venue search.

# Consumer Search and Social Learning in Agentic Markets

**Conference**: NeurIPS 2026  
**arXiv**: [2603.25893](https://arxiv.org/abs/2603.25893)  
**Area**: LLM Agent  
**Keywords**: Agentic Markets, Consumer Search, Social Learning, Pandora's Box Problem, Information Design  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_agent/consumer_search_and_social_learningin_agentic_markets/](https://en.papernotes.org/NeurIPS2026/llm_agent/consumer_search_and_social_learningin_agentic_markets/)  

## TL;DR
This paper introduces a microeconomic theoretical model of sequential consumer search and market-wide social learning in AI-mediated agentic markets, characterizing the optimal index-based search policy and demonstrating that while cheaper search consistently expands the learned firm pool and consumer surplus, more informative search under aggregate feedback can paradoxically trigger premature abandonment of viable firms and diminish long-run market welfare.

## Background & Motivation
The rapid proliferation of large language models and autonomous execution tools—exemplified by systems such as OpenAI's Operator, ChatGPT agent mode, and Amazon Rufus—is transforming electronic commerce into "agentic markets," where consumers and firms delegate search, preference elicitation, and transaction execution to AI agents. In conventional digital marketplaces, high friction and communication bottlenecks force consumers to rely on coarse keyword queries and static catalog listings. In contrast, conversational AI agents can conduct multi-turn, adaptive questioning to pre-screen bespoke product attributes (e.g., verifying dietary restrictions and custom availability for event catering) prior to transacting. From the perspective of an isolated single interaction, this shift is strictly beneficial: it simultaneously renders consumer inquiry significantly cheaper by automating manual browsing and substantially more informative by filtering out poor matches before purchasing.

However, markets do not operate as collections of isolated static transactions. Instead, macroeconomic efficiency emerges from the temporal accumulation of distributed consumer interactions, wherein early search outcomes, inspection trials, and purchase reviews aggregate into public beliefs that guide subsequent consumer cohorts. When search technology reshapes the depth of pre-purchase inspection and the structure of information collection, it inevitably alters the social learning dynamics governing the entire marketplace. Specifically, if market platforms capture only coarse aggregate feedback (e.g., whether a seller passed inspection overall) rather than fine-grained, screen-level conversational transcripts, an unlucky initial string of inspection failures can generate persistent negative informational cascades, leading subsequent rational consumers to permanently abandon high-quality sellers.

The core motivation of this paper is to build a tractable mathematical framework bridging micro-level sequential search optimization and macro-level Bayesian social learning, analyzing how inspection costs, pre-transaction screening depth, and feedback granularity jointly govern asymptotic market efficiency. **The core idea is to model agentic consumer inspection as an index-driven generalized Pandora's box problem across multi-stage pass/fail screens, establishing that while reducing inspection costs unconditionally improves steady-state learning and consumer surplus, increasing search informativeness without screen-level transcripts aggregates disparate failure modes, paradoxically exacerbating statistical noise, increasing firm abandonment, and reducing long-run consumer welfare.**

## Method

### Overall Architecture
The theoretical framework models a two-sided sequential market with an infinite sequence of arriving consumers $i \in \mathbb{N}$ and a fixed pool of $m$ candidate firms $j \in [m]$. Each arriving consumer $i$ possesses a private gross valuation $V_i \sim \mathcal{D}^{\mathtt{V}}$ on $[0, \overline{V}]$ for receiving a satisfying product. If transacting with firm $j$ at posted price $P_j$, consumer $i$ derives transaction utility $U_i^{\mathtt{tr}} = V_i - P_j$ if the product meets her need, and $U_i^{\mathtt{tr}} = -P_j$ otherwise. Product fit is governed by a firm-specific sequence of $r$ binary screens $\vec{f}_{ij} = (f_{ijk})_{k \in [r]}$, where $f_{ijk} = 1$ denotes passing screen $k$. The transaction succeeds ex post if and only if all $r$ screens pass. The search technology partitions screens into $L \le r$ inspectable pre-purchase stages (Fit screens, each incurring inspection cost $c_k \ge 0$) and $r - L$ post-purchase experience stages (Quality screens, where $c_k = \infty$, revealed only after purchase). The platform collects inspection and transaction signals, updating the public history $H_{i-1}^{\mathcal{M}}$ for the next consumer.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Arriving consumer updates posterior beliefs from platform history<br/>Compute dynamic search indices across all candidate firms"] --> B["Stage 1: Multi-stage index-based optimal sequential search<br/>Inspect firms in descending index order contiguously up to depth L"]
    B --> C["Stage 2: Transaction execution and intertemporal feedback generation<br/>Transact immediately if all L screens pass; abandon firm on first failure"]
    C --> D["Stage 3: Platform feedback granularity and steady-state convergence<br/>Screen-level transcripts vs aggregate pass/fail Bayesian updating"]
    D --> E["Stage 4: Endogenous pricing game and symmetric steady-state equilibrium<br/>Demand-responsive pricing and transformed static market characterization"]
```

### Key Designs

**1. Multi-Stage Index-Based Optimal Sequential Search: Persistent Strategy Optimality**

In a multi-stage screening environment, consumers could in principle interleave inspections across multiple firms (e.g., running stage 1 on firm A, switching to stage 1 on firm B, and later returning to stage 2 on firm A), leading to an intractable decision tree. The authors resolve this by proving that an optimal search policy can always be chosen to be **persistent**: inspections on any given firm are conducted in strictly contiguous steps without interruption until either a screen fails or all $L$ pre-purchase screens pass. By collapsing the sequential inspection funnel into a single compound Pandora's box with composite success probability $\prod_{\ell=1}^L \hat{\pi}_{j\ell}$ and expected inspection cost $\sum_{\ell \le L} c_\ell \prod_{k < \ell} \hat{\pi}_{jk}$, the optimal decision rule reduces to ordering firms by an explicit Weitzman index:
$$
\sigma_{ij} = V_i \prod_{\ell > L} \hat{\pi}_{j\ell} - P_j - \sum_{\ell \le L} \frac{c_\ell}{\prod_{k \in [\ell, L]} \hat{\pi}_{jk}}
$$
Consumers evaluate this index for each firm at their realization $V_i$ and posterior means $(\hat{\pi}_{jk})$, greedily inspecting firms with positive indices in descending order, transacting with the first firm that passes all $L$ screens, or exiting the market if all positive-index firms fail. The policy operates in $O(m(r + \log m))$ time.

**2. Intertemporal Social Learning and Steady-State Market Bifurcation: Learned vs Lost**

As consumers sequentially search, inspection and transaction feedback updates the public posterior distributions $\mathcal{P}_{ijk}$. The paper proves that for any firm $j$, as long as its index at the maximum possible valuation remains strictly positive, $\sigma_j(\hat{\boldsymbol{\pi}}_{ij}^{\mathtt{vec}}, \overline{V}) > 0$, high-value consumers will inspect it with non-vanishing probability. Because screen outcomes are independent Bernoulli trials with probabilities strictly bounded away from zero and one, any firm that continues to be inspected will eventually generate infinite observations across all screens, causing posterior beliefs $\mathcal{P}_{ijk}$ to weakly converge to the ground-truth parameter $\pi_{jk}$. Such firms become **learned**. Conversely, if an unfortunate run of early negative draws depresses posterior estimates below the survival threshold $\sigma_j(\hat{\boldsymbol{\pi}}_{ij}^{\mathtt{vec}}, \overline{V}) \le 0$, the firm becomes **lost**: it is never inspected again, and its beliefs freeze permanently. Consequently, each firm is lost independently with probability $\omega_j$, and long-run consumer expected utility converges almost surely to the static full-information comparator $U^*(S^{\mathtt{lnd}}(\mathcal{M}))$.

**3. Search Informativeness and the Transcript Feedback Dilemma**

Evaluating technological improvements in search reveals a fundamental asymmetry between cost reduction and informativeness enhancement. Pointwise lowering inspection costs $\vec{c}$ at fixed depth $L$ strictly expands the learned set $S^{\mathtt{lnd}}$ and weakly improves limit consumer utility under a pathwise probability coupling. In contrast, making search more consumer-informative—by moving previously uninspectable quality screens into pre-purchase inspection ($L$ increases, rescaling $\tilde{\pi}_j = \pi_j / \delta_j$ and $\tilde{Q}_j = Q_j \delta_j$ while preserving unconditional fit)—exhibits divergent behavior governed by platform feedback granularity:
- **With Transcripts (Screen-Level Feedback)**: The platform records which specific screen failed or passed. Because signals across individual stages remain decoupled, higher informativeness prevents consumers from purchasing mismatched products without obfuscating individual parameter estimation, weakly expanding the learned set and improving consumer surplus.
- **Without Transcripts (Aggregate Feedback)**: The platform records only whether the composite pre-purchase inspection succeeded. As more screens are bundled into inspection, composite passing rates drop exponentially (e.g., from $0.67$ to $0.67^5 \approx 0.13$). The platform observes frequent composite failures but cannot differentiate between standard idiosyncratic mismatch and systemic quality failure. This informational pooling inflates the probability of incorrect firm loss, shrinking the learned firm pool and strictly degrading long-run consumer surplus.

**4. Endogenous Demand-Responsive Pricing and Equilibrium Market Distortions**

When firms dynamically set prices $P_j(H)$ under a uniform demand-responsiveness condition ($0 \le P_j(H) \le (1-\eta) a_j(H)$), prices adjust downward to avert starvation, guaranteeing that the learned set under endogenous pricing weakly contains that under fixed prices. Under steady-state limit beliefs with $n \ge 2$ symmetric learned firms, the dynamic search game is shown to be isomorphic to a static full-information pricing game in an $S$-transformed market with effective valuations $W_{ij} = V_i Q - c/\pi$. The unique symmetric mixed-strategy pricing equilibrium follows the distribution:
$$
G(p) = \frac{1}{\pi} \left[ 1 - (1 - \pi) \left( \frac{p^* D(p^*)}{p D(p)} \right)^{\frac{1}{n-1}} \right]
$$
on $[\underline{p}, p^*]$, where $D(p) = \Pr[W_{ij} > p]$. Strikingly, while cheaper search increases both consumer surplus and total welfare, more informative search can strictly harm consumers even with transcripts: by sharpening match specificity, it softens Bertrand-like competitive pressure among surviving firms, allowing them to price more aggressively and capture disproportionate consumer surplus.

### A Worked Example
Consider a market with 2 symmetric caterers with known quality and fit parameters, zero search cost $c=0$, and consumers drawn uniformly from $V \sim [1, 1.1]$.
- Under coarse inspection $\mathcal{M}$, the platform checks only basic availability: $\pi = 1 - \epsilon$, and post-transaction satisfaction is $Q = 3/8$. Since both firms almost surely pass inspection, they engage in intense price competition, yielding long-run consumer surplus $\lim_{\epsilon \to 0} \text{CS} = \frac{63}{160} \approx 0.3938$.
- Under informative agentic search $\widetilde{\mathcal{M}}$, agents inspect deep customized menu compatibility in advance, shifting satisfaction pre-purchase: $\tilde{\pi} = (1 - \epsilon)/2$ and $\tilde{Q} = 3/4$. Because the probability that both firms pass simultaneously drops from $\approx 1.0$ to $0.25$, each caterer faces far less direct competition, enabling higher equilibrium markups. Consequently, long-run consumer surplus shrinks to $\lim_{\epsilon \to 0} \widetilde{\text{CS}} = \frac{69}{320} \approx 0.2156$.
This worked counterexample demonstrates how enhanced agentic screening can weaken marketplace competition to the detriment of consumer welfare.

## Key Experimental Results

### Main Results
The authors simulated stylized dynamic markets comprising $m=15$ candidate firms, $r=5$ screens per firm, consumer values $V_i \sim \text{Uniform}[0.5, 2.0]$, prices $P_j \sim \mathcal{N}(0.08, 0.04^2)$ clipped to $[0.01, 0.20]$, and screen probabilities drawn from $\text{Beta}(4, 2)$ clipped to $[0.25, 0.95]$. At inspection cost $c=0.02$ across $T=5,000$ consumer arrivals (averaged over 50 independent runs), the terminal surviving firms and welfare estimates are summarized below:

| Configuration | Informativeness Depth $k$ | Feedback Regime | Surviving Firms (Mean) | Incorrect Losses (Mean) | Terminal Welfare Estimate |
|---|---|---|---|---|---|
| Shallow Inspection | $k=1$ | Transcripts (T) | 12.8 | 2.1 | 0.31 |
| Intermediate (T) | $k=3$ | Transcripts (T) | 14.1 | 0.9 | 0.73 |
| Full Inspection (T) | $k=5$ | Transcripts (T) | 13.3 | 1.6 | 0.92 |
| Intermediate (NT) | $k=3$ | Aggregate / No Transcripts (NT) | 10.5 | 4.4 | 0.68 |
| Full Inspection (NT) | $k=5$ | Aggregate / No Transcripts (NT) | 6.7 | 8.2 | 0.76 |

### Ablation Study: Search Cost Dynamics
Fixing informativeness to $k=3$ under the transcript regime, the effect of varying search cost $c \in \{0.005, 0.01, 0.02, 0.035, 0.05\}$ at horizon $T=5,000$ demonstrates the impact of inspection friction on belief errors and survival:

| Search Cost $c$ | Surviving Firms | Correct Losses | Incorrect Losses | Posterior MSE | Terminal Welfare |
|---|---|---|---|---|---|
| 0.005 (Very Low) | 14.8 | 0.1 | 0.1 | 0.004 | 0.81 |
| 0.010 (Low) | 14.6 | 0.2 | 0.2 | 0.006 | 0.79 |
| 0.020 (Baseline) | 14.1 | 0.3 | 0.9 | 0.012 | 0.73 |
| 0.035 (Medium-High) | 11.2 | 0.8 | 3.0 | 0.028 | 0.61 |
| 0.050 (High) | 5.8 | 1.9 | 7.3 | 0.055 | 0.42 |

### Key Findings
- **Incorrect losses dominate firm attrition**: In all experimental regimes where firm abandonment occurs, the overwhelming majority (>75%) of losses are incorrect—meaning the firm's true underlying parameters have a positive index, but early unlucky runs of customer mismatches caused premature termination.
- **Finite-horizon non-monotonicity in transcript markets**: At $T=5,000$, surviving firms under transcripts are slightly lower at $k=5$ than at $k=3$ (13.3 vs 14.1) because high-depth indices are more sensitive to early variances. However, extending simulations to $T=20,000$ reverses this ordering as losses for $k=3$ continue to slowly accumulate, confirming the asymptotic monotonicity of Theorem 5.4.
- **Persistent degradation under aggregate feedback**: In no-transcript (NT) mode, surviving firms drop severely from 10.5 at $k=3$ to 6.7 at $k=5$. Extending arrivals to $T=20,000$ fails to rescue NT performance: the non-monotone loss ordering persists indefinitely across multiple market perturbations (varying firm counts $m=5, 30$, symmetric priors, homogeneous values, and elevated price levels).

## Highlights & Insights
- **Theoretical synthesis of search and social learning**: Successfully bridges microeconomic Pandora's box optimal stopping policies with macroeconomic Markovian social learning, resolving dynamic interdependencies through coupling techniques.
- **The information architecture trap**: Demonstrates that enabling conversational AI agents to probe deeper product features can actively undermine market efficiency if the platform aggregates feedback into coarse binary metrics, identifying transparent transcript logging as a critical design requirement.
- **Cross-domain transferability**: The findings directly inform the design of agentic recommendation systems, automated procurement platforms, and LLM-mediated freelance marketplaces, indicating that platforms must log granular requirement-level verification outcomes to prevent catastrophic belief collapse.

## Limitations & Future Work
- **Exogenous screen ordering**: The model assumes that the order of the $r$ screens is fixed externally, whereas real-world conversational agents can adaptively reorder questions based on consumer responses.
- **Exogenous quality and truthful feedback**: Firm quality is assumed static without considering long-term investments in response to agent screening, and feedback is assumed completely truthful without strategic manipulation or noise.
- **Future directions**: Designing privacy-preserving screen aggregation protocols (e.g., differential privacy over per-screen counts) and investigating distributional welfare effects when consumer adoption of agentic search tools is heterogeneous.

## Related Work & Insights
- **vs Weitzman (1978) & Kleinberg et al. (2016)**: While Weitzman analyzed static one-shot box opening with known priors, this paper extends the framework to multi-stage partial inspections coupled with dynamic intertemporal Bayesian social learning across sequential consumer arrivals.
- **vs Acemoglu et al. (2022) & Banihashem et al. (2023)**: Prior social learning and bandit literature focused on simple multi-armed bandit arms and asymptotic herd behavior; this work incorporates pre-purchase screening funnels, outside options, and endogenous strategic pricing.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Establishes a comprehensive microeconomic theory for agentic search and social learning with counterintuitive findings on feedback granularity.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorous measure-theoretic coupling proofs paired with extensive multi-horizon simulations and five robustness checks.
- Writing Quality: ⭐⭐⭐⭐⭐ Lucid narrative progression from single-agent search characterization to market-wide steady-state dynamics and pricing games.
- Value: ⭐⭐⭐⭐⭐ Delivers vital mechanism design guidelines for the architectural deployment of AI shopping agents and marketplace platforms.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] InterLV-Search: Benchmarking Interleaved Multimodal Agentic Search](interlv-search_benchmarking_interleaved_multimodal_agentic_search.md)
- [\[NeurIPS 2026\] From Chats to Markets: AgenticPay for LLM-Powered Negotiation in Multi-Agent Commerce](from_chats_to_markets_agenticpay_for_llm_powered_negotiation_in_multi_agent_comm.md)
- [\[NeurIPS 2026\] Search More, Think Less: Rethinking Long-Horizon Agentic Search for Efficiency and Generalization](search_more_think_less_rethinking_long_horizon_agentic_search_for_efficiency_and.md)
- [\[NeurIPS 2026\] Learning to Continually Learn via Meta-learning Agentic Memory Designs](learning_to_continually_learn_via_meta-learning_agentic_memory_designs.md)
- [\[NeurIPS 2026\] PACEvolve++: Improving Test-time Learning for Evolutionary Search Agents](https://en.papernotes.org/NeurIPS2026/llm_agent/pacevolve_improving_test-time_learning_for_evolutionary_search_agents/)

</div>

<!-- RELATED:END -->
