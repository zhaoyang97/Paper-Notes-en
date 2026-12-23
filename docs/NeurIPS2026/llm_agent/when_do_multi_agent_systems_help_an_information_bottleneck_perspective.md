---
title: >-
  [Paper Note] When Do Multi-Agent Systems Help? An Information Bottleneck Perspective
description: >-
  [NeurIPS 2026][LLM Agent][multi-agent systems] This paper formulates multi-agent systems (MAS) and single-agent systems (SAS) under an information bottleneck perspective, proving their equivalence under infinite bandwidth and revealing that MAS gains hinge on the trade-off between reducing upstream redundant context and suffering task-relevant information loss from bounded relays.
tags:
  - "NeurIPS 2026"
  - "LLM Agent"
  - "multi-agent systems"
  - "single-agent systems"
  - "information bottleneck"
  - "local context isolation"
  - "relay communication"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_agent/when_do_multi_agent_systems_help_an_information_bottleneck_perspective/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_agent/when_do_multi_agent_systems_help_an_information_bottleneck_perspective/) for clean math rendering, diagrams, and cross-venue search.

# When Do Multi-Agent Systems Help? An Information Bottleneck Perspective

**Conference**: NeurIPS 2026  
**arXiv**: [2607.16133](https://arxiv.org/abs/2607.16133)  
**Code**: [https://github.com/divelab/MAS-SAS](https://github.com/divelab/MAS-SAS)  
**Area**: LLM Agent  
**Keywords**: multi-agent systems, single-agent systems, information bottleneck, local context isolation, relay communication  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_agent/when_do_multi_agent_systems_help_an_information_bottleneck_perspective/](https://en.papernotes.org/NeurIPS2026/llm_agent/when_do_multi_agent_systems_help_an_information_bottleneck_perspective/)  

## TL;DR
This paper formulates multi-agent systems (MAS) and single-agent systems (SAS) under an information bottleneck perspective, proving their equivalence under infinite bandwidth and revealing that MAS gains hinge on the trade-off between reducing upstream redundant context and suffering task-relevant information loss from bounded relays.

## Background & Motivation
Large language model (LLM)-powered multi-agent systems (MAS) have emerged as a prominent paradigm for complex planning, software development, and scientific exploration. By decomposing tasks across specialized agents, MAS is widely believed to surpass single-agent systems (SAS) through modular reasoning and role specialization. However, recent empirical studies reveal an unsettling discrepancy: under matched thinking-token budgets, a single-agent system can often match or even surpass MAS on multi-hop reasoning tasks; furthermore, as base model capabilities (such as parameter size and long-context comprehension) scale up, empirical gains from MAS diminish sharply or even reverse.

The core tension stems from the fact that existing literature treats these behaviors empirically, lacking a structural, mechanistic explanation for why MAS succeeds in some domains while failing in others. Prior work often conflates MAS advantages with prompt engineering, task decomposition, or increased inference compute, overlooking the fundamental topology of information flow. In a SAS, all intermediate reasoning steps, thoughts, actions, and observations accumulate within a single shared context; conversely, a MAS partitions execution into isolated local contexts connected strictly by bounded relay messages.

This paper tackles the problem from an information-theoretic angle: under unrestricted relay communication, MAS can exactly simulate any SAS trajectory by transmitting full historical contexts, proving that nontrivial MAS gains and losses emerge entirely from relay compression. Each relay acts as an information filter that discards noisy upstream context to prevent downstream distraction, but simultaneously risks omitting vital task-relevant signals. **Core idea: model inter-agent relay communication as an information bottleneck (IB) optimization trade-off, deriving a stage-wise MAS gain metric $G_i^{\mathrm{MAS}} = H(M_i \mid m_i) - \beta \Delta_i(m_i)$ governed by an effective model capability parameter $\beta$, proving that MAS delivers advantages only when the benefit of upstream context reduction outweighs the capability-weighted cost of relay information loss.**

## Method

### Overall Architecture
The framework formalizes agentic tasks as partially observable sequential decision processes (POMDPs) and establishes a unified agent abstraction. Under a shared planner-induced decomposition, the paper investigates three controlled prototypes: standard single-agent systems (SAS, accumulating execution in a single shared context), SAS-contextflow (following the same decomposed subtask stages while maintaining full visibility over the accumulated context), and multi-agent systems (MAS, isolating worker contexts and connecting them through compressed relay messages $m_i$).

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Task instance X & initial observation o0"] --> B["Planning decomposition & formal agent abstraction"]
    B --> C["Bounded relay information bottleneck objective"]
    C --> D["Stage-wise MAS gain decomposition & capability scaling"]
    D --> E["Relay complexity regimes determination & execution"]
```

### Key Designs

**1. Planning decomposition & formal agent abstraction: strictly decoupling subtask structure from context communication**

Prior evaluations frequently conflate the benefits of subtask decomposition with multi-agent context isolation. This paper formalizes each agent as a tuple $\mathsf{Agent} \triangleq \langle \mathcal{T}, \mathcal{M}, \pi_T, \pi_A, \mathrm{Agg} \rangle$, where context $M_t$ accumulates thoughts, actions, and observations recursively. A planner decomposes task $X$ into an ordered sequence of subtasks $X_1, \dots, X_n$. To isolate planning effects, the paper designs SAS-contextflow: it executes the identical subtask sequence and role assignments as MAS, but retains the entire upstream context visible to all steps. In contrast, MAS assigns each worker $i$ an isolated context $M_i$, passing only a compressed relay $m_{i-1} = \mathrm{Agg}_{i-1}(M_{i-1})$ from the predecessor. Under infinite bandwidth ($B_{\mathrm{sys}} \to \infty$) where $m_i = M_i$, MAS precisely reproduces SAS, proving that bounded relay compression is the sole governing factor behind empirical MAS-SAS divergence.

**2. Bounded relay information bottleneck objective: formalizing the compression-relevance trade-off**

Across adjacent workers in a sequential chain, upstream worker $i$ possesses context $M_i$ and generates relay $m_i$, while downstream worker $i+1$ targets $Y_{i+1}$ given sub-instance $X_{i+1}$. Because $m_i$ is compressed from $M_i$, it satisfies the conditional Markov relation $m_i \leftrightarrow M_i \leftrightarrow Y_{i+1} \mid X_{i+1}$. The relay design problem is formulated via the information bottleneck (IB) objective:
$$
\min_{p(m_i \mid M_i)} I(M_i; m_i) - \beta I(m_i; Y_{i+1} \mid X_{i+1})
$$
The first mutual information term $I(M_i; m_i)$ penalizes the amount of upstream information transmitted, while the second term $I(m_i; Y_{i+1} \mid X_{i+1})$ rewards the preservation of downstream-relevant predictive information. The uncompressed SAS corresponds to the non-compression boundary $m_i = M_i$, yielding the objective $\mathcal{L}_i^{\mathrm{SAS}}(\beta) = H(M_i) - \beta I(M_i; Y_{i+1} \mid X_{i+1})$.

**3. Stage-wise MAS gain decomposition & capability scaling: deriving the positive-gain boundary**

To quantify the architectural gain of MAS over the uncompressed baseline, the local MAS gain is defined as $G_i^{\mathrm{MAS}} \triangleq \mathcal{L}_i^{\mathrm{SAS}} - \mathcal{L}_i^{\mathrm{MAS}}$. Defining relay information loss as $\Delta_i(m_i) \triangleq I(M_i; Y_{i+1} \mid X_{i+1}) - I(m_i; Y_{i+1} \mid X_{i+1}) \ge 0$, the net MAS gain decomposes into two opposing terms:
$$
G_i^{\mathrm{MAS}} = H(M_i \mid m_i) - \beta \Delta_i(m_i)
$$
Here, $H(M_i \mid m_i)$ represents upstream context reduction (the noise-filtering dividend), while $\beta \Delta_i(m_i)$ represents the penalty incurred by discarding target-relevant information. The trade-off parameter $\beta$ reflects downstream LLM capability: weaker models are easily confused by long-context noise, favoring aggressive compression (low effective $\beta$); conversely, stronger models efficiently parse long contexts and extract signals from noise, meaning they gain little from compression while becoming acutely sensitive to information loss (high effective $\beta$).

**4. Relay complexity regimes determination & execution: characterizing local sufficiency versus long-range dependencies**

Whether a relay can remain sufficient depends on task structure. The minimum description length of a downstream-sufficient relay defines the stage-wise relay complexity: $\delta_i \triangleq \min_{m_i} L(m_i) \text{ s.t. } \Delta_i(m_i) = 0$. Based on average complexity $\delta$, tasks fall into distinct operational regimes:
- **Low-complexity sufficient relays ($\delta \approx 0$)**: As in ALFWorld (where downstream execution needs only current object location/state) and WideSearch (where parallel subqueries are independent), relays achieve $\Delta_i \approx 0$ with compact messages. Upstream noise reduction dominates, ensuring $G_i^{\mathrm{MAS}} > 0$.
- **High-complexity lossy relays ($\delta > 0$ or $\delta \gg 0$)**: In WorkBench (where downstream write actions require exact intermediate read outputs like IDs, timestamps, and emails) and TravelPlanner hard-constraint scheduling (requiring cross-day global budget and constraint consistency), bounded relays drop critical details. This causes severe information loss ($\Delta_i > 0$) that scales with $\beta$, causing MAS gains to collapse or turn sharply negative.

## Key Experimental Results

### Main Results
The authors conduct 18 controlled experiments across five benchmarks (ALFWorld, WebShop, WorkBench, WideSearch, TravelPlanner) and three model capability tiers (weak: Qwen2.5-7B-Instruct, medium: GPT-4o-mini, strong: Qwen3.5-27B-AWQ-4bit). All prototypes operate under identical total step budgets.

| Benchmark / Metric | Complexity Regime $\delta$ | Model | SAS | SAS-contextflow | MAS | MAS Gain over SAS-contextflow |
|---|---|---|---|---|---|---|
| ALFWorld (SR) | $\delta \approx 0$ | Qwen2.5-7B<br/>GPT-4o-mini<br/>Qwen3.5-27B | 0.366<br/>0.507<br/>0.903 | 0.172<br/>0.373<br/>0.888 | 0.545<br/>0.552<br/>0.895 | **+0.194**<br/>**+0.157**<br/>**+0.023** |
| WideSearch (Item F1) | $\delta \approx 0$ | Qwen2.5-7B<br/>GPT-4o-mini<br/>Qwen3.5-27B | 0.208<br/>0.387<br/>0.630 | 0.244<br/>0.465<br/>0.628 | 0.322<br/>0.528<br/>0.656 | **+0.079**<br/>**+0.063**<br/>**+0.028** |
| TravelPlanner-CS (Pass) | $\delta \approx 0$ | Qwen2.5-7B<br/>GPT-4o-mini<br/>Qwen3.5-27B | 0.006<br/>0.128<br/>0.150 | 0.006<br/>0.044<br/>0.167 | 0.017<br/>0.228<br/>0.194 | **+0.011**<br/>**+0.183**<br/>**+0.028** |
| WebShop (SR) | $\delta > 0$ | Qwen2.5-7B<br/>GPT-4o-mini<br/>Qwen3.5-27B | 0.173<br/>0.353<br/>0.447 | 0.143<br/>0.217<br/>0.453 | 0.223<br/>0.303<br/>0.450 | **+0.080**<br/>**+0.086**<br/>**-0.003** |
| WorkBench (SR) | $\delta \gg 0$ | Qwen2.5-7B<br/>GPT-4o-mini<br/>Qwen3.5-27B | 0.205<br/>0.490<br/>0.639 | 0.176<br/>0.514<br/>0.619 | 0.171<br/>0.428<br/>0.605 | **-0.005**<br/>**-0.086**<br/>**-0.014** |
| TravelPlanner-HC (Pass) | $\delta > 0$ | Qwen2.5-7B<br/>GPT-4o-mini<br/>Qwen3.5-27B | 0.000<br/>0.056<br/>0.433 | 0.000<br/>0.011<br/>0.489 | 0.017<br/>0.172<br/>0.256 | **+0.017**<br/>**+0.161**<br/>**-0.233** |

### Ablation Study

**1. Planning Structure Ablation (SAS vs. SAS-Plan): verifying whether subtask decomposition alone drives MAS performance**
To test whether planning structure alone accounts for MAS gains, the authors evaluate SAS-Plan: a single-agent system given the exact subtask instructions as MAS, but executing over a single shared context ($H(M_i \mid m_i)=0, \Delta_i=0$).

| Task / Metric | Qwen2.5-7B (SAS / SAS-Plan / Gap) | GPT-4o-mini (SAS / SAS-Plan / Gap) | Qwen3.5-27B (SAS / SAS-Plan / Gap) |
|---|---|---|---|
| ALFWorld (SR) | 0.366 / 0.298 / **-0.068** | 0.507 / 0.448 / **-0.059** | 0.903 / 0.709 / **-0.194** |
| WebShop (SR) | 0.173 / 0.123 / **-0.050** | 0.353 / 0.270 / **-0.083** | 0.447 / 0.466 / **+0.019** |
| WebShop (Reward) | 0.557 / 0.526 / **-0.031** | 0.666 / 0.492 / **-0.174** | 0.725 / 0.752 / **+0.027** |
| TravelPlanner (CS Macro) | 0.006 / 0.011 / **+0.005** | 0.128 / 0.094 / **-0.034** | 0.150 / 0.167 / **+0.017** |
| TravelPlanner (HC Macro) | 0.000 / 0.000 / **0.000** | 0.056 / 0.022 / **-0.034** | 0.433 / 0.361 / **-0.072** |

**2. Relay Sufficiency Ablation: causal validation of relay information loss $\Delta_i$**
By artificially removing required downstream information from the relay while preserving the MAS decomposition (e.g., stripping location/object state in ALFWorld; stripping price/attributes in WebShop):

| Benchmark / Metric | Qwen2.5-7B (Sufficient / Insufficient / Gap) | GPT-4o-mini (Sufficient / Insufficient / Gap) | Qwen3.5-27B (Sufficient / Insufficient / Gap) |
|---|---|---|---|
| ALFWorld (SR) | 0.545 / 0.530 / **-0.015** | 0.552 / 0.537 / **-0.015** | 0.895 / 0.843 / **-0.052** |
| WebShop (SR) | 0.223 / 0.215 / **-0.008** | 0.303 / 0.225 / **-0.078** | 0.450 / 0.440 / **-0.010** |

### Key Findings
- On low-complexity tasks ($\delta \approx 0$), MAS delivers massive improvements for weaker models (+0.194 on ALFWorld for Qwen2.5-7B), but the marginal benefit shrinks to +0.023 on Qwen3.5-27B, matching the theoretical prediction that stronger models gain less from context reduction.
- On high-complexity tasks ($\delta > 0, \delta \gg 0$), MAS gains consistently reverse as model capabilities increase. In TravelPlanner-HC, MAS shifts from a positive gain (+0.017 on Qwen2.5-7B) to a catastrophic deficit of **-0.233** on Qwen3.5-27B compared to SAS-contextflow, proving that powerful models handle uncompressed global context far better than lossy relays.
- The SAS-Plan ablation demonstrates that subtask decomposition instructions alone do not explain MAS gains; in fact, SAS-Plan consistently degrades SAS performance by cluttering context, confirming that local context isolation is the operative mechanism.

## Highlights & Insights
- The paper resolves the long-standing debate on MAS superiority by introducing an elegant Information Bottleneck formulation that pinpoints relay compression as the central mechanism.
- The effective parameter $\beta$ provides a grounded explanation for the empirical puzzle of why multi-agent frameworks help smaller open-source models while frequently hurting frontier models.
- Practical multi-agent system design should pivot from arbitrary agent proliferation to optimizing inter-worker communication channels based on the task's intrinsic relay complexity $\delta$.

## Limitations & Future Work
- The capability parameter $\beta$ and relay complexity $\delta$ are currently qualitative abstractions rather than directly computed numerical metrics from token embeddings or attention maps.
- Experiments focus predominantly on sequential worker chains and hierarchical planner structures, leaving complex dynamic topologies, multi-agent debates, and cyclic communications for future exploration.
- A promising direction is training adaptive relay encoders that dynamically adjust compression bandwidth based on downstream model capability.

## Related Work & Insights
- **vs SAS Scaling Laws (AI agents that matter / Kapoor et al.)**: Prior work observed that compute-matched single agents match MAS on reasoning tasks; this paper provides the mathematical information-theoretic foundation explaining why this occurs.
- **vs Multi-Agent Topologies (AgentVerse / ChatDev)**: Existing frameworks focus on prompt-level role designs; this work offers principled communication channel optimization guidelines.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Formulates multi-agent systems via an information bottleneck framework, proving exact infinite-bandwidth equivalence to single agents.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across 5 diverse benchmarks, 3 model tiers, 18 controlled settings, and rigorous ablations.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous mathematical derivation combined with clear intuitive exposition and structured experimental validation.
- Value: ⭐⭐⭐⭐⭐ Highly influential theoretical foundation guiding when to adopt MAS versus SAS in real-world agent deployments.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Recursive Multi-Agent Systems](recursive_multi_agent_systems.md)
- [\[NeurIPS 2026\] Mental-Models for Multi-Agent Systems](https://en.papernotes.org/NeurIPS2026/llm_agent/mental_models_for_multi_agent_systems/)
- [\[ICLR 2026\] An Information Theoretic Perspective on Agentic System Design](../../ICLR2026/llm_agent/an_information_theoretic_perspective_on_agentic_system_design.md)
- [\[NeurIPS 2026\] Colosseum: Auditing Collusion in Cooperative Multi-Agent Systems](colosseum_auditing_collusion_in_cooperative_multi_agent_systems.md)
- [\[NeurIPS 2026\] UMAS: System-Level Uncertainty Quantification for Multi-Agent LLM Systems](https://en.papernotes.org/NeurIPS2026/llm_agent/umas_system_level_uncertainty_quantification_for_multi_agent_systems/)

</div>

<!-- RELATED:END -->
