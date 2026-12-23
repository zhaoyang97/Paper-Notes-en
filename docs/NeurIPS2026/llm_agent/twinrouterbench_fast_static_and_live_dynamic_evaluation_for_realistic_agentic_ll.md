---
title: >-
  [Paper Note] TwinRouterBench: Fast Static and Live Dynamic Evaluation for Realistic Agentic LLM Routing
description: >-
  [NeurIPS 2026][LLM Agent][LLM Routing] Introduces a dual-track step-level routing benchmark with 970 execution-verified static prefixes and a live SWE-bench Verified dynamic harness, enabling 53.1% API cost reduction without sacrificing task success.
tags:
  - NeurIPS 2026
  - LLM Agent
  - LLM Routing
  - Agentic LLM
  - SWE-bench
date: 2026-12-01
content_hash: 260518859twinrou
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_agent/twinrouterbench_fast_static_and_live_dynamic_evaluation_for_realistic_agentic_ll/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_agent/twinrouterbench_fast_static_and_live_dynamic_evaluation_for_realistic_agentic_ll/) for clean math rendering, diagrams, and cross-venue search.

# TwinRouterBench: Fast Static and Live Dynamic Evaluation for Realistic Agentic LLM Routing

**Conference**: NeurIPS 2026  
**arXiv**: [2605.18859](https://arxiv.org/abs/2605.18859)  
**Code**: [https://github.com/CommonstackAI/TwinRouterBench](https://github.com/CommonstackAI/TwinRouterBench)  
**Area**: LLM Agent  
**Keywords**: LLM routing, Agentic LLM, SWE-bench, cost optimization, benchmark  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_agent/twinrouterbench_fast_static_and_live_dynamic_evaluation_for_realistic_agentic_ll/](https://en.papernotes.org/NeurIPS2026/llm_agent/twinrouterbench_fast_static_and_live_dynamic_evaluation_for_realistic_agentic_ll/)  

## TL;DR
Presents TwinRouterBench, the first step-level routing benchmark designed for realistic multi-turn agentic workloads, featuring a 970-row execution-verified offline static track with zero-judge deterministic arithmetic scoring alongside a 100-case live SWE-bench Verified dynamic track that validates a 53.1% API cost reduction while maintaining task resolution.

## Background & Motivation
LLM routing holds enormous economic promise in long-horizon agentic applications such as autonomous software engineering, deep research assistants, and computer-use agents, where a single end-to-end user request often triggers dozens of sequential model calls. Dynamically routing each intermediate call to the cheapest sufficient model tier can substantially curb operational API spend and inference compute without degrading downstream task resolution. However, existing LLM routing benchmarks—such as RouterBench, LLMRouterBench, and RouterArena—evaluate routing policies exclusively on isolated, single-turn prompts. They fail to expose the rich, cumulative prefixes encountered mid-trajectory by production agents, including multi-turn conversational dialogue, retrieved context chunks, terminal shell traces, tool execution outputs, and partial code patches. Crucially, these single-turn evaluations operate in a vacuum without ground-truth execution feedback, completely blind to whether replacing a single intermediate call with a cheaper model inadvertently breaks downstream task success, while frequently leaning on expensive, biased online LLM judges at evaluation time.

Constructing a realistic step-level agentic routing benchmark entails two severe technical hurdles. First, relying on frontier LLMs as zero-shot prompt-based routers proves fundamentally unreliable: diagnostic evaluations show that prompting Claude Opus 4.6 to predict model tiers under-predicts high-tier demand dramatically, identifying only 7 of 147 verified-high SWE-bench steps and causing every single SWE-bench trajectory to collapse. Second, multi-turn agent trajectories introduce an intractable combinatorial state space: across an $m$-step trajectory with $n$ candidate models, exhaustive empirical validation requires $\mathcal{O}(n^m)$ trial executions because the visible prefix at step $i+1$ causally hinges on the concrete model response and environment observation produced at step $i$.

The angle of attack in this work is to combine causal execution verification with a greedy search protocol, decoupling rapid offline policy iteration from live end-to-end validation. **Core idea: develop TwinRouterBench as a dual-track routing benchmark, providing an offline static track with 970 execution-verified step-level prefixes derived via sequential-locking downgrade search with deterministic arithmetic scoring, alongside a live dynamic track executing SWE-bench Verified to measure realized API costs and task resolution under closed-loop agent execution.**

## Method

### Overall Architecture
TwinRouterBench is architected around two complementary evaluation tracks: an offline Static Track for rapid, reproducible development and a live Dynamic Track for definitive end-to-end validation. The benchmark formalizes step-level routing over an ordered set of four capability and cost tiers: $\mathcal{T} = \{\texttt{low}, \texttt{mid}, \texttt{mid\_high}, \texttt{high}\}$, mapping to a locked pool of 11 representative open-weights and proprietary models. At each step $i$, given the full causal prefix $x_i$ (consisting of instructions, history, shell logs, and tool outputs), the conditional routing policy selects the cheapest tier $t_i^\star$ satisfying per-step task correctness $V_i(m; x_i) = 1$. The overall pipeline covering seed curation, downgrade search, cascade verification, metric scoring, and live execution is depicted below:

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Strong Model Seed Trajectories<br/>SWE-bench / BFCL / mtRAG / QMSum / PinchBench"] --> B["Sequential-Locking Downgrade Search<br/>Greedy bottom-up search for cheapest passing tier"]
    B --> C["Three-Model Tier Cascade Verification<br/>Guards against single-model false negatives"]
    C --> D["Hardened Open-Ended Judge Filtering<br/>Eliminates surface-similarity pseudo-passes"]
    D --> E["Manual Step-Level Audit<br/>~10% human check on tier optimality"]
    E --> F["Static Track Dataset<br/>970 step-level rows (520 instances)"]
    F --> G["Static Deterministic Arithmetic Scoring<br/>RowPass / RowExact / TrajPass / CostSave"]
    F --> H["Router Training & Feature Alignment<br/>BGE-small embeddings + runtime metadata"]
    H --> I["Live Dynamic SWE Execution<br/>100-case held-out SWE-bench Verified run"]
    I --> J["End-to-End Leaderboard Bill<br/>Realized API spend + flat failure penalty"]
```

### Key Designs

**1. Sequential-Locking Downgrade Search and Causal Prefix Reconstruction: Linear-time approximation of step-level optimal tiers**

To address the exponential $\mathcal{O}(|\mathcal{T}|^N)$ search space in multi-step agent trajectories, the pipeline grounds all labels in successful seed trajectories generated by frontier models (Claude Opus 4.6 or GPT-5.4). Only trajectories that definitively resolve the underlying task (e.g. passing official `FAIL_TO_PASS` suites) enter the search, ensuring task difficulty is never conflated with routing failure. The **sequential-locking downgrade search** operates step-by-step from $i = 1 \dots N$:
- Claude Opus 4.6 generates an initial pruning hint $h_i$ (serving strictly as an aggressive lower-bound search probe, never as ground truth);
- For step $i$, all preceding steps $j < i$ maintain their previously verified and locked degraded tiers, while future steps $k > i$ remain executed by the strong high tier;
- Candidate models from tier $h_i$ up to $\texttt{mid\_high}$ are sequentially executed within the agent harness. If the overall trajectory completes with the exact same step count and passes all tests, the downgrade is accepted and locked.
This reduces verification trials to $\mathcal{O}(|\mathcal{T}| N)$ while ensuring subsequent step prefixes contain real degraded observations from earlier routed decisions rather than synthesized histories.

**2. Tier-Pool Cascade Verification and Open-Ended Judge Hardening: Eliminating representative fragility and pseudo-passes**

To guarantee that a tier label reflects the intrinsic capability of the model tier rather than the idiosyncrasy of a single model instance, TwinRouterBench enforces a **three-model cascade protocol** for all non-low candidate tiers: a tier is verified if *any* of the three representative models in its locked pool successfully resolves the mixed-model trace. In an empirical SWE-bench last-step audit, single-model search recovered only 15 of 33 downgradeable opportunities, whereas the cascade recovered 28 of 33, proving that single-representative probing introduces heavy false-negative bias.
For open-ended retrieval and summarization workloads (mtRAG, QMSum) where exact test suites do not exist, standard LLM judges often suffer from superficial similarity pseudo-passes. The authors deployed **hardened judge rubrics**: the judge strictly verifies primary resolution of the current query before scoring Faithfulness, Appropriateness, and Completeness; enforces automatic hard failures for unsupported key entities/numbers or direct contradictions with retrieved passages; and adopts a conservative fail-on-uncertainty stance. Finally, a human audit across 10.1% of multi-step traces (64 steps) confirmed a 98.4% tightness rate, with only a single step requiring a one-tier downward correction before dataset release.

**3. Failure-Aware Cost-Savings Accounting (CostSave): Penalizing cheap downgrades that destroy trajectory completion**

In multi-turn software agents, routing 9 consecutive steps to an ultra-cheap tier is completely counterproductive if a botched 10th step causes the entire patch to fail, forcing the user to discard the work and pay full recomputation costs. TwinRouterBench introduces the failure-aware **CostSave** metric:

$$D_b = \sum_{i \in b} c_i(T_3), \quad N_b = \sum_{\tau \in \text{Pass}} \sum_{i \in \tau} [c_i(T_3) - c_i(\tilde{t}_i)] - \sum_{\tau \in \text{Fail}} \sum_{i \in \tau} c_i(\tilde{t}_i)$$

$$\textsc{CostSave} = \sum_{b} w_b \frac{N_b}{D_b}, \quad w_b = \frac{n_b}{970}$$

The denominator $D_b$ represents the total expense of an unrouted, always-high baseline policy. The numerator $N_b$ calculates net savings symmetrically: passing trajectories contribute positive savings relative to the high tier, whereas failing trajectories are penalized by treating all their consumed API spend as purely wasted burned cost ($-\sum c_i(\tilde{t}_i)$). Combined with an authentic four-bucket token accounting model ($n_i^{\mathrm{in}}, n_i^{\mathrm{cr}}, n_i^{\mathrm{cw}}, n_i^{\mathrm{out}}$), cache writes triggered by frequent tier switching are explicitly billed at incoming tier rates, heavily penalizing volatile rule-based routers that churn into high tiers or break code trajectories.

**4. Dual-Track Decoupled Evaluation with an End-to-End Leaderboard Bill**

TwinRouterBench decouples development from validation across two independent tracks:
- **Static Track**: Encompasses 970 step-level rows across 520 instances from SWE-bench, BFCL, mtRAG, QMSum, and PinchBench. Scoring is fully deterministic and arithmetic (evaluating RowPass, RowExact, TrajPass, and CostSave, equally weighted into a headline Combined metric), executing in milliseconds with zero reliance on online evaluator LLMs.
- **Dynamic Track**: Evaluates routers under live agent execution on a held-out 100-case SWE-bench Verified split using mini-swe-agent v2.2.8. Router performance is ranked by the **Leaderboard Bill**:

$$\text{bill}_j = A_j + (1 - \text{resolved}_j) \cdot \gamma$$

where $A_j$ is the realized API cost and $\gamma = \$0.60$ is a flat penalty assigned to each unresolved instance (pegged slightly above the \$0.55 per-instance baseline API cost of unrouted Claude Opus 4.6). This penalty aligns evaluation directly with practical deployment economics.

### A Worked Example
Consider a 13-step software debugging trajectory on `sympy__sympy-12096`:
1. **Steps 1–2 (Issue exploration and file search)**: Router observes 1.3M–1.7M prefix tokens and assigns calls to `mid` models, dropping cost from \$0.0111 to \$0.0005 per step.
2. **Steps 3–4 & 6, 8 (Code localization and test analysis)**: Context deepens; router selects `mid_high` models, keeping costs around \$0.0003–\$0.0010 per step.
3. **Steps 5, 7, 12, 13 (Environment test execution and terminal status checks)**: Straightforward verification steps are routed to `low` models (\$0.0010).
4. **Steps 9–11 (Core logic patch generation and diff synthesis)**: Faced with complex algorithmic code editing, the router escalates to `high` tier models (\$0.0368 and \$0.0069), successfully generating valid patches that resolve the issue.
Total trajectory cost is slashed from \$0.0953 under the all-high baseline down to \$0.0576—a 39.6% net cost reduction achieved without adding extra steps or failing test cases.

## Key Experimental Results

### Main Results
The static track provides deterministic diagnostic comparisons on all 970 step-level rows (Table 2), while the dynamic track evaluates end-to-end task resolution and realized API billing across 100 held-out SWE-bench Verified instances (Table 3).

**Static Track Diagnostic Evaluation (970 rows, all figures in %)**

| Router Policy | RowPass ↑ | RowExact ↑ | TrajPass ↑ | CostSave ↑ | Combined ↑ |
|---|---|---|---|---|---|
| SR-KNN (in-sample upper bound) | 91.86 | 78.76 | 84.74 | 56.18 | 77.89 |
| ClawRouter (rule-based) | 80.82 | 11.75 | 64.64 | 53.82 | 52.76 |
| UncommonRoute (rule-based) | 88.35 | 61.13 | 62.37 | 15.99 | 56.96 |
| Opus 4.6 (always-high reference) | 100.00 | 17.53 | 100.00 | 0.00 | 54.38 |

**Dynamic Track Evaluation on 100-Case Held-Out SWE-bench Verified Split**

| Policy / Baseline | Resolved ↑ | Avg. API Cost ↓ | Total Realized API Cost ↓ | Penalty Cost (γ=$0.60) | Leaderboard Bill (Sort Key) ↓ |
|---|---|---|---|---|---|
| **UncommonRoute (trained on static)** | **75 / 100** | **$0.26** | **$25.66** | **$15.00** | **$40.66** |
| SR-KNN Semantic Router | 75 / 100 | $0.56 | $55.61 | $15.00 | $70.61 |
| Opus 4.6 (no routing baseline) | 74 / 100 | $0.55 | $54.73 | $15.60 | $70.33 |
| UncommonRoute (rule-based) | 73 / 100 | $1.73 | $172.56 | $16.20 | $188.76 |

### Ablation Study
The paper systematically ablates five distinct accounting formulations for the static CostSave metric (Table A17) to evaluate how failure penalties impact policy ranking between SR-KNN and ClawRouter:

| Accounting Scheme Variant | SR-KNN Cost % | ClawRouter Cost % | Ranking Outcome | Implication |
|---|---|---|---|---|
| Variant A (legacy row-level denominator, ignores failure) | 84.99 | 89.71 | Claw wins ❌ | Wrongly rewards one-tier upgrades despite SWE failure |
| Variant B (all-row denominator, trajectory penalty) | 84.45 | 84.59 | Claw wins ❌ | Under-penalizes cascading failures in multi-step traces |
| Variant C (intermediate high-row exclusion) | 79.11 | 91.31 | Claw wins ❌ | Distorts savings ratio on mixed-tier traces |
| Variant D (step-level failure penalty only) | 61.81 | 67.67 | Claw wins ❌ | Fails to account for discarded multi-turn agent work |
| **Variant E (proposed failure-aware formula)** | **56.18** | **53.82** | **SR-KNN wins ✅** | Fully aligns with RowPass, RowExact, and TrajPass |

### Key Findings
- **High Generalization of Static Supervision**: A multinomial logistic regression policy trained on the static track's 970 rows (using frozen BGE-small embeddings and lightweight metadata) transferred seamlessly to the unseen 100-case dynamic SWE-bench split. It achieved a 75/100 resolve rate while cutting total API spend from \$54.73 to \$25.66—a **53.1% cost reduction** compared to unrouted Opus 4.6, outperforming rule-based routing by 6.7× in cost efficiency.
- **Brittleness of Rule-Based Routing in Code Agents**: While rule-based routers (ClawRouter and uncalibrated UncommonRoute) achieve moderate row-level accuracy on easier workloads, they fail catastrophically on SWE-bench, collapsing 38 to 39 out of 40 trajectories and dropping SWE CostSave to -86.08%, highlighting the severe danger of under-routing critical repair steps.
- **Frontier LLMs Cannot Act as In-Context Routers**: Direct prompting of Claude Opus 4.6 as an LLM router showed severe bias toward under-routing difficult steps: out of 147 verified-high steps in SWE-bench, Opus predicted high on only 7 (4.8%), causing 0/40 trajectories to resolve.

## Highlights & Insights
- **Grounding Step-Level Tier Labels in Downstream Execution**: By anchoring labels in verifiable end-to-end task completion under sequential locking, the benchmark bridges the gap between theoretical step difficulty and actual software engineering viability.
- **Judge-Free, Fully Deterministic Static Scoring**: Eliminating online LLM judges from static benchmark evaluation ensures millisecond-level scoring latency, 100% reproducibility, and immunity to evaluator drift.
- **Economically Realistic Failure Penalties**: The incorporation of burned-cost penalties in static CostSave and unresolved task surcharges in dynamic Leaderboard Bills firmly aligns benchmark metrics with real-world enterprise agent economics.

## Limitations & Future Work
- **Static Dataset Scale and Domain Diversity**: The current static corpus contains 970 steps across 520 instances, with high-tier demand disproportionately concentrated in SWE-bench code repair while mtRAG and QMSum cluster around the low tier; broader coverage across web navigation and operating system tasks is needed.
- **Temporal Validity of Fixed Model Pools**: The 11-model pool and four capability tiers reflect a snapshot of model pricing and capability; disruptive releases of highly capable, ultra-low-cost frontier models will require versioned dataset recalibration.
- **Dynamic Run Expenditure**: End-to-end execution on SWE-bench Verified remains computationally and financially non-trivial (tens of dollars per 100-case run), warranting research into high-fidelity lightweight dynamic proxies.

## Related Work & Insights
- **vs RouterBench / LLMRouterBench / RouterArena**: Traditional routing benchmarks focus on single-turn query classification and reduce SWE-bench to 0-shot Pass@1 matrix selection. TwinRouterBench exposes true multi-turn agent prefixes and evaluates sequential decision-making.
- **vs TRIM**: TRIM investigates step-level escalation for mathematical deduction, which operates in an isolated context without external tool or shell observations and relies on hypothetical reasoning traces. TwinRouterBench grounds step labels in concrete code execution.
- **vs FrugalGPT / RouteLLM**: Early routing frameworks optimized static cost-accuracy frontiers for isolated queries. TwinRouterBench demonstrates that lightweight classifiers trained on execution-verified step prefixes can reduce long-horizon agent API bills by more than half.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Pioneering step-level routing formulation and execution-verified labeling for multi-turn agents.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorous two-track validation combining 5 static workloads with live held-out execution and extensive metric ablations.
- Writing Quality: ⭐⭐⭐⭐⭐ Clean problem formulation, transparent token accounting, and highly detailed appendix documentation.
- Value: ⭐⭐⭐⭐⭐ Directly addresses inference cost bottlenecks in production coding agents with immediately usable open-source artifacts.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Autoregressive Diffusion World Models for Off-Policy Evaluation of LLM Agents](https://en.papernotes.org/NeurIPS2026/llm_agent/autoregressive_diffusion_world_models_for_off_policy_evaluation_of_llm_agents/)
- [\[NeurIPS 2026\] Market Regime Council for Dynamic Credit Assignment in Multi-Agent LLM Decision Systems](https://en.papernotes.org/NeurIPS2026/llm_agent/market_regime_council_for_dynamic_credit_assignment_in_multi_agent_llm_deci/)
- [\[NeurIPS 2026\] SkillForge: Co-Evolving Skills and Agents via Dynamic Skill Lifecycles](https://en.papernotes.org/NeurIPS2026/llm_agent/skillforge_co-evolving_skills_and_agents_via_dynamic_skill_lifecycles/)
- [\[NeurIPS 2026\] PACE: A Proxy for Agentic Capability Evaluation](pace_a_proxy_for_agentic_capability_evaluation.md)
- [\[NeurIPS 2026\] From Intent to Evidence: A Categorical Approach for Structural Evaluation of Deep Research Agents](https://en.papernotes.org/NeurIPS2026/llm_agent/from_intent_to_evidence_a_categorical_approach_for_structural_evaluation_of_deep/)

</div>

<!-- RELATED:END -->
