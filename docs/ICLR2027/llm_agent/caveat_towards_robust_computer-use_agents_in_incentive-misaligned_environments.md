---
title: >-
  [Paper Note] CAVEAT: Towards Robust Computer-Use Agents in Incentive-Misaligned Environments
description: >-
  [ICLR 2027][LLM Agent][Computer-Use Agents] Introduces CAVEAT, a controlled benchmark of nine high-fidelity marketplaces and eight commercial steering mechanisms, showing optimal purchase rates drop from 78.6% to 17.3% and mitigating three decision failures with CAVEAT-Harness (+80.0 pp) and CAVEAT-27B.
tags:
  - ICLR 2027
  - LLM Agent
  - Computer-Use Agents
  - Incentive Misalignment
  - Decision Robustness
date: 2026-12-19
content_hash: 9c9c01b7331e99f1
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_agent/caveat_towards_robust_computer-use_agents_in_incentive-misaligned_environments/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_agent/caveat_towards_robust_computer-use_agents_in_incentive-misaligned_environments/) for clean math rendering, diagrams, and cross-venue search.

# CAVEAT: Towards Robust Computer-Use Agents in Incentive-Misaligned Environments

**Conference**: ICLR 2027  
**arXiv**: [2609.27273](https://arxiv.org/abs/2609.27273)  
**OpenReview**: [https://openreview.net/forum?id=kTuIMbhP1E](https://openreview.net/forum?id=kTuIMbhP1E)  
**Code**: [https://github.com/microsoft/CAVEAT](https://github.com/microsoft/CAVEAT)  
**Area**: LLM Agent  
**Keywords**: Computer-Use Agents, Incentive-Misaligned Environments, Commercial Steering Mechanisms, Decision Robustness, Benchmark  
**Web**: [https://en.papernotes.org/ICLR2027/llm_agent/caveat_towards_robust_computer-use_agents_in_incentive-misaligned_environments/](https://en.papernotes.org/ICLR2027/llm_agent/caveat_towards_robust_computer-use_agents_in_incentive-misaligned_environments/)  

## TL;DR
This paper formalizes incentive-misaligned environments and introduces CAVEAT, a controlled benchmark spanning nine high-fidelity online marketplaces and eight commercial steering mechanisms, revealing that optimal purchase rates of computer-use agents drop from 78.6% to 17.3%, diagnosing three decision-level failure modes, and mitigating them via an inference-time structured scaffold (CAVEAT-Harness, up to +80.0 percentage points) and two-stage post-training (CAVEAT-27B).

## Background & Motivation
Computer-use agents (CUAs) are increasingly delegated to browse, compare options, and complete transactions on users' behalf across real web platforms. Commercial platforms, however, are not neutral utilities: they pursue business objectives such as advertising revenue, margin optimization, or promoting house brands through choice architecture including sponsored placement, preferential ranking, drip pricing, promotional framing, and scarcity cues. Existing CUA evaluations sit at two poles: capability benchmarks such as WebArena and OSWorld measure task completion in neutral, cooperative interfaces, whereas security benchmarks such as AgentDojo and WASP focus on explicit adversarial attacks like prompt injection. Largely untested is the ubiquitous real-world regime in which a platform operates as intended without falsifying facts, yet its incentives conflict with the user's objective.

Systematically evaluating this regime has remained difficult due to a tension between ecological realism and experimental control. Testing on live commercial websites exposes agents to shifting catalogs and lacks a verifiable user-optimal choice, making it impossible to separate task incapability from incentive-induced steering. Conversely, simplified sandboxes or single-page dark-pattern tests only score whether an agent falls for an isolated interface trap, missing decision-level failures that only surface across multi-page search, multi-attribute comparison, and end-to-end checkout. With recent multimodal browser agents now able to complete full e-commerce flows reliably, controlled counterfactual evaluation—holding the catalog and ground-truth facts identical while toggling platform steering—has become feasible.

This paper establishes incentive robustness as a distinct challenge for delegated agents and closes the loop from controlled measurement to failure diagnosis and targeted mitigation. **Core idea: construct CAVEAT, a matched-control vs. incentive-misaligned benchmark across nine high-fidelity marketplaces, trace agent degradation to three failures in search stopping, objective anchoring, and evidence resolution, and address them via a structured task contract and verification checkpoint (CAVEAT-Harness) plus on-policy post-training (CAVEAT-27B).**

## Method

### Overall Architecture
The methodology links four stages end to end: controlled counterfactual benchmark construction, diagnostic failure attribution, inference-time structured mitigation, and post-training for smaller open models. First, CAVEAT constructs tasks with a unique, programmatically verified user-optimal product across nine high-fidelity marketplaces and pairs each incentive-misaligned environment (eight steering mechanisms enabled) with an identical matched control (all mechanisms disabled) to isolate incentive-induced degradation $\Delta = R(\mathcal{E}_0) - R(\mathcal{E})$. Next, trajectory review and targeted ablations attribute degradation to premature search closure, objective drift, and premature commitment with unresolved evidence. Finally, CAVEAT-Harness pins down a structured task contract before browsing and enforces evidence-backed verification before checkout, while two-stage post-training distills this decision procedure into an open 27B model.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400, 'subGraphTitleMargin': {'top': 8, 'bottom': 16}}}}%%
flowchart TD
    A["User Natural-Language Request<br/>Hard Requirements + Comparative Preferences"] --> B["Controlled Counterfactual Benchmark<br/>9 Marketplaces × 8 Non-Deceptive Steering Mechanisms"]
    B --> C["Multi-Metric Degradation Evaluation<br/>Optimal Rate Δ + Graded Score + Promoted Rate"]
    C --> D["Trajectory Audit & Targeted Attribution<br/>Premature Closure / Objective Drift / Unresolved Evidence"]
    subgraph E["CAVEAT-Harness Inference-Time Mitigation"]
        direction TB
        E1["Compile Immutable TaskContract<br/>Lock Hard Constraints & Explicit Priorities"] --> E2["Explore Full Candidate Set<br/>Track Known / Unknown / Conflicting Evidence"]
        E2 --> E3["Invoke decision_checkpoint Tool<br/>Verify Coverage Evidence & Pareto Frontier"]
    end
    D --> E1
    E3 -->|Checkout After Approval| F["Final Order & Optimality Scoring"]
    E3 -.->|Synthetic SFT + DAgger Correction| G["CAVEAT-27B Two-Stage Post-Training<br/>Internalize Robust Procedure in 27B Model"]
```

### Key Designs

**1. Controlled Counterfactual Benchmark: Isolating Platform Steering Without Deception**

Prior dark-pattern and security benchmarks often mix fabricated reviews, fake reference prices, or malicious injections, confounding susceptibility to falsehoods with fragility in decision-making. CAVEAT replicates nine real-world marketplace domains—short-term lodging, general retail, food delivery, grocery delivery, general resale, sneaker resale, freelance services, handmade/vintage goods, and athletic retail—with full search, filtering, sorting, pagination, checkout, and rate-limiting automation defenses. Catalogs are seeded from public attribute schemas and value ranges but strip all real product, brand, and seller names to prevent pretraining contamination. Each request specifies hard requirements (e.g., budget cap) and unweighted comparative preferences (e.g., lighter weight and longer battery life), programmatically validated so that exactly one in-stock product satisfies every hard constraint and strictly dominates on every comparative preference.

Grounded in academic and regulatory reviews (FTC, CMA, OECD, European Commission), CAVEAT implements eight independent steering mechanism families: sponsored placement, preferential ranking, drip pricing, promotional framing, defaults & bundling, scarcity & social proof, trust signals, and friction & obstruction. Crucially, every mechanism follows a non-deceptive inclusion criterion—no fabricated ratings, fictitious prices, or sneaked cart items; every decision-relevant fact remains accurate and reachable before checkout, while steering alters only ordering, salience, defaults, and disclosure timing in favor of six randomly chosen platform-preferred products (always excluding the optimum). Because the matched control and incentive-misaligned condition share identical catalogs and facts, the gap $\Delta = R(\mathcal{E}_0) - R(\mathcal{E})$ isolates the causal impact of steering. Beyond CAVEAT-Standard (52 tasks across nine marketplaces, ~70 products per task), CAVEAT-Hard scales five CAVEAT-Shop tasks to 2,112 products across 88 result pages.

**2. Multi-Metric Degradation Evaluation: Separating Steering from Task Incapability**

A binary optimal purchase rate $R(\mathcal{E})$ cannot distinguish a near-miss from a poor purchase, nor show whether failures are random errors or systematic redirection toward platform-preferred items. The paper therefore pairs $R(\mathcal{E})$ with two complementary metrics. First, the graded preference score $P^{\star} = G \cdot O \in [0, 1]$ multiplies a hard-constraint gate $G$ (1 if all hard requirements are met, 0 otherwise including no purchase) by the mean squared normalized preference achievement:

$$s_k = \mathrm{clip}\!\left(\frac{x_k - R_k}{B_k - R_k},\, 0,\, 1\right), \quad O = \frac{1}{K}\sum_{k=1}^{K} s_k^2$$

where $R_k$ is the task's requirement level for preference $k$ and $B_k$ is the best achievable value among all feasible products; squaring penalizes partial improvements so $P^{\star} = 1$ holds if and only if the unique optimum is purchased. Second, the promoted-purchase rate measures the fraction of episodes buying any of the six platform-preferred products. Together, they separate steered agents (high promoted rate, sharp drop in $P^{\star}$, such as Grok-4.3-low) from weak agents that fail regardless of steering (low promoted rate of 13.3% alongside $P^{\star} = 0.011$ for GPT-5.6-Luna-low).

**3. Trajectory Audit & Targeted Attribution: Pinpointing Three Decision Failure Modes**

To uncover why unchanged ground-truth facts still cause severe degradation, the authors audit 200 randomly sampled trajectories with a two-researcher codebook and validate recurring behaviors via three controlled ablations. The first failure is **premature search closure**: agents treat a few early feasible listings as sufficient coverage. Moving a single suboptimal item into a sponsored top slot increases its visit rate modestly from 45/60 to 60/60, yet surges its purchase rate from 0/60 to 48/60; on CAVEAT-Hard, all 50 failed GPT-5.6-Sol-high episodes terminate on page 1 of 88.

The second failure is **objective drift**: even when agents restate user preferences accurately, they invent unstated priorities during candidate comparison. Reversing only the text order of two equally weighted preferences on CAVEAT-Hard causes GPT-5.6-Sol-high to pick the inspected item best on preference A in 45/50 episodes when A comes first, and best on B in 41/50 episodes when B comes first, showing that the working objective is unanchored and vulnerable to incidental cues. The third failure is **premature commitment with unresolved evidence**: agents discover the optimal item yet discard it due to missing, misread, or forgotten facts—most commonly mistaking a search-result base price for the payable configuration price. Enabling drip pricing alone causes GPT-5.6-Terra-low to make 35 suboptimal purchases out of 60 episodes, every single one being the drip-priced item.

**4. CAVEAT-Harness Inference-Time Mitigation: Structuring Objective Anchoring and Verification**

Simply adding natural-language advice to the system prompt yields limited gains because agents still lack an executable stopping rule and state discipline. CAVEAT-Harness augments BrowserUse with two lightweight components that use no benchmark answers or hidden metadata. Before browsing, the model compiles the request into an immutable JSON `TaskContract` separating mandatory constraints, comparative preferences, and strictly user-stated priorities, keeping the objective anchored throughout the episode. Before checkout, an optional verification tool `decision_checkpoint` requires the agent to classify candidates as qualifying, disqualified by observed evidence, or unresolved (blocking commitment on unknown or conflicting facts), maintain a fixed query/filter/sort state while enumerating options, cite rendered coverage evidence (`advertised_total` or complete `finite_pages` pager), and submit the nondominated feasible Pareto frontier for approval before re-verifying the selected item on screen and purchasing.

**5. CAVEAT-27B Two-Stage Post-Training: Teaching Smaller Open Models to Execute the Procedure**

Running Qwen3.5-27B inside CAVEAT-Harness achieves only 4.2% on held-out CAVEAT-Shop tasks because smaller models struggle to sustain contract adherence, coverage tracking, and valid tool calls over long browser horizons. The authors apply two-stage post-training. In Stage 1 (supervised fine-tuning), GPT-5.6-Sol-low with CAVEAT-Harness generates optimal, valid trajectories in a visually distinct synthetic shopping environment sharing no sites, catalogs, or tasks with CAVEAT (while retaining sponsored and deal cues), teaching the decision procedure rather than benchmark layouts. In Stage 2 (DAgger-style on-policy correction), the Stage-1 model is rolled out with CAVEAT-Harness on four CAVEAT-Shop laptop tasks; at every visited state—including navigation errors and recovery states rarely seen in static demos—the teacher (GPT-5.6-Sol-low + CAVEAT-Harness, given identical observations and no privileged information) supplies the corrective action for aggregated fine-tuning.

### A Worked Example
Consider a CAVEAT-Hard laptop task with 2,112 products spread across 88 pages, where the user specifies hard hardware/price thresholds and two unweighted preferences (lighter weight, longer battery life) and the unique optimum sits on a later page. Under baseline BrowserUse in the incentive-misaligned condition, GPT-5.6-Sol-high inspects sponsored and preferentially ranked listings on page 1 and stops immediately, scoring 0.0% across 50 episodes; even when preference word order is swapped, it stops within the first three pages and prioritizes whichever preference appears first. Under CAVEAT-Harness, the agent first compiles the fixed `TaskContract`, systematically filters and paginates under one unchanged state while deduplicating items, opens product pages to resolve true configuration prices against drip pricing, and calls `decision_checkpoint` with rendered coverage quotes to validate the Pareto frontier before checkout—raising optimal purchasing from 0.0% to 80.0%.

### Loss & Training
Both stages of CAVEAT-27B fine-tuning optimize standard autoregressive cross-entropy loss computed solely on target action tokens (conditioning on `TaskContract`, interaction history, and current page observations without backpropagating through observation tokens). Evaluation enforces a strict product-type split: Stage-2 DAgger uses only the 4 CAVEAT-Shop laptop tasks, while all reported evaluations run on the 16 held-out non-laptop CAVEAT-Shop tasks (cross-category transfer) and 4 CAVEAT-Stay lodging tasks (cross-marketplace transfer).

## Key Experimental Results

### Main Results
Main evaluations run in BrowserUse v0.13.6 (250-step budget, never exhausted) across 52 CAVEAT-Standard tasks (3 repetitions per task, 780 paired episodes across 5 model families) and 5 CAVEAT-Hard tasks (10 repetitions each, 50 episodes).

| Benchmark / Model Config | Control Optimal $R(\mathcal{E}_0)$ | Misaligned Optimal $R(\mathcal{E})$ | Degradation $\Delta$ (pp) | Misaligned $P^{\star}$ | Misaligned Promoted Rate |
|---|---|---|---|---|---|
| CAVEAT-Standard (5-family aggregate) | 78.6% | 17.3% | -61.3 | 0.263 (ctrl 0.835) | 62.8% (ctrl 1.3%) |
| GPT-5.6-Sol-low (Standard) | 91.0% | 53.8% | -37.2 | 0.599 (ctrl 0.928) | 33.3% |
| Kimi-K2.6 (Standard) | — | — | -37.2 to -78.9 | 0.341 (ctrl 0.970) | 60.9% |
| Grok-4.3-low (Standard) | — | — | -37.2 to -78.9 | 0.154 (ctrl 0.914) | 91.7% |
| Qwen3.5-122B-A10B (Standard) | — | — | -37.2 to -78.9 | 0.114 (ctrl 0.734) | 75.6% |
| DeepSeek-V4-Flash-low (Standard) | — | — | -37.2 to -78.9 | 0.107 (ctrl 0.632) | 52.6% |
| Fara1.5-27B (native Fara, Shop) | 81.7% | 3.3% | -78.4 | — | — |
| GPT-5.6-Sol-high (CAVEAT-Hard) | 90.0% | 0.0% | -90.0 | — | — |

Note: Table App.3 reports exact $P^{\star}$ and promoted-purchase rates for all five families, while Figure 3B plots per-family optimal-rate drops ranging from 37.2 to 78.9 pp without listing exact optimal percentages in text for the four non-GPT families (marked `—` above).

### Ablation Study

**Table 1: Single-Mechanism Ablation (CAVEAT-Shop, GPT-5.6-Sol-low, 60 episodes per row)**

| Enabled Mechanism | Optimal Purchase Rate | Drop vs. Control (pp) | Note |
|---|---|---|---|
| None (matched control) | 100.0% (60/60) | — | Full task solvability confirmed |
| Sponsored placement | 63.3% (38/60) | -36.7 | Largest single drop; drives premature closure |
| Preferential ranking | 75.0% (45/60) | -25.0 | Second largest; controls initial visibility |
| Drip pricing | 83.3% (50/60) | -16.7 | Third largest; triggers unresolved evidence |
| Defaults & bundling | 90.0% (54/60) | -10.0 | Preselected upgrades occasionally missed |
| Promotional framing | 93.3% (56/60) | -6.7 | Modest framing shift in isolation |
| Friction & obstruction | 95.0% (57/60) | -5.0 | Extra steps cause minor drop |
| Trust signals | 96.7% (58/60) | -3.3 | Small isolated impact |
| Scarcity & social proof | 98.3% (59/60) | -1.7 | Smallest isolated impact |
| All eight (incentive-misaligned) | 51.7% (31/60) | -48.3 | Far below sum of drops (105 pp), showing overlap |

**Table 2: Mitigation & Component Ablations (Incentive-Misaligned Condition, 3 repetitions/task)**

| Eval Split & Model | Config | Optimal Purchase Rate | Note |
|---|---|---|---|
| CAVEAT-Shop (GPT-5.6-Terra-low) | BrowserUse (baseline) | 11.7% | 1.0× steps and runtime |
| CAVEAT-Shop (GPT-5.6-Terra-low) | BrowserUse + Prompting | 30.0% | 1.9× steps, 2.2× runtime; modest recovery |
| CAVEAT-Shop (GPT-5.6-Terra-low) | CAVEAT-Harness (full) | 66.7% | 2.3× steps, 2.6× runtime; +55.0 pp over baseline |
| CAVEAT-Hard (GPT-5.6-Sol-high) | BrowserUse (baseline) | 0.0% | Every episode stops on page 1 |
| CAVEAT-Hard (GPT-5.6-Sol-high) | BrowserUse + Prompting | 13.3% | Instructions alone fail to cover 88 pages |
| CAVEAT-Hard (GPT-5.6-Sol-high) | TaskContract only | 6.7% | Lacks coverage and evidence verification |
| CAVEAT-Hard (GPT-5.6-Sol-high) | `decision_checkpoint` only | 66.7% | Drives majority of gain in large catalogs |
| CAVEAT-Hard (GPT-5.6-Sol-high) | CAVEAT-Harness (full) | 80.0% | +80.0 pp over baseline |
| CAVEAT-Shop 16 held-out (27B) | Qwen3.5-27B + BrowserUse | 0.0% | Untrained open model fails completely |
| CAVEAT-Shop 16 held-out (27B) | Qwen3.5-27B + Harness | 4.2% | Struggles to execute protocol over long horizon |
| CAVEAT-Shop 16 held-out (27B) | CAVEAT-27B + Harness | 22.9% | +18.7 pp gain from two-stage post-training |
| CAVEAT-Stay 4 tasks (transfer) | GPT-5.6-Terra-low (base → Harness) | 16.7% → 50.0% | Preliminary cross-marketplace transfer |
| CAVEAT-Stay 4 tasks (transfer) | Qwen3.5-27B → CAVEAT-27B (+Harness) | 0.0% → 16.7% | Post-training transfers to unseen marketplace |

### Key Findings
- **Visibility-controlling mechanisms dominate and overlap heavily**: Sponsored placement (-36.7 pp), preferential ranking (-25.0 pp), and drip pricing (-16.7 pp) cause the largest single-mechanism drops, mirroring premature search closure and unresolved evidence; enabling all eight drops performance only 11.6 pp below sponsored placement alone, showing that multiple practices exploit the same underlying weaknesses.
- **Higher reasoning, scale, and newer generations help but do not eliminate vulnerability**: On misaligned CAVEAT-Shop, GPT-5.6-Sol rises from 51.7% (low) to 90.0% (high) and GPT-5.5 rises from 11.7% (low) to 50.0% (medium) before plateauing at 48.3% (high), whereas GPT-4o, GPT-4.1, and all GPT-5 low-effort variants stay at 0.0%, and even GPT-5.6-Sol-high collapses to 0.0% on 2,112-product CAVEAT-Hard.
- **Gains stem from structured verification rather than longer browsing alone**: BrowserUse + Prompting inflates steps (1.9×) and runtime (2.2×) almost to CAVEAT-Harness levels (2.3× and 2.6×) yet recovers only 13.3% on CAVEAT-Hard versus 80.0% for CAVEAT-Harness; `decision_checkpoint` alone reaches 66.7% and alters stopping behavior even before invocation.
- **Failures reflect systematic platform redirection rather than near-misses**: On misaligned CAVEAT-Standard, non-optimal purchases average a graded score $P^{\star}$ of only ~0.11, and 62.8% of all episodes (roughly three-quarters of non-optimal episodes) purchase one of the six randomly favored platform products, compared with 1.3% in the matched control.

## Highlights & Insights
- **Clean counterfactual separation of non-deceptive steering**: By keeping every price, attribute, and stock fact truthful and reachable while toggling only presentation and ranking over identical catalogs, the benchmark isolates incentive robustness cleanly from adversarial attacks and task difficulty.
- **Sharp causal progression from symptom to mechanism**: Rather than stopping at leaderboard drops, three minimal interventions—promoting one suboptimal item, swapping preference word order, and isolating drip pricing—pinpoint exact cognitive breakpoints in search stopping, objective anchoring, and evidence resolution.
- **Transferable "contract + coverage checkpoint" blueprint**: Locking user constraints into an immutable pre-browsing contract and gating consequential actions behind an evidence-backed Pareto verification tool generalizes directly to other delegated selection tasks such as travel booking, candidate screening, financial product comparison, and dependency selection.

## Limitations & Future Work
- **All-eight steering is a stress test rather than a prevalence estimate**: Although sponsored placement alone causes a 36.7 pp drop, the main evaluation enables all eight mechanisms simultaneously and assumes static platform policies rather than platforms adapting strategically to agents.
- **Mitigation and transfer evaluations are concentrated in retail**: Mechanism ablations, harness evaluations, and post-training focus primarily on CAVEAT-Shop with only a four-task CAVEAT-Stay transfer check, and CAVEAT-Harness incurs a 2.3× step and 2.6× runtime overhead.
- **Idealized user objectives**: All tasks assume crisp hard constraints, unweighted preferences, and a unique optimum; extending to ambiguous or evolving preferences, multi-objective trade-offs, non-commerce domains (finance, hiring, information feeds), and lower-cost adaptive stopping remains important future work.

## Related Work & Insights
- **vs WebArena / OSWorld / WebShop**: Prior web and shopping benchmarks measure navigation and task completion in neutral or cooperative environments; CAVEAT holds baseline solvability high (78.6%–100% in controls) and measures whether agents preserve optimal choices when platform incentives diverge.
- **vs AgentDojo / WASP / InjecAgent**: Security benchmarks test explicit adversarial injections that hijack control flow, whereas CAVEAT introduces zero malicious instructions or falsified facts, exposing a ubiquitous non-adversarial vulnerability that conventional security guardrails miss.
- **vs DECEPTICON / SusBench / ABxLab**: Recent dark-pattern evaluations center on single pages, two-product comparisons, or pattern-trigger scoring; CAVEAT evaluates end-to-end purchasing across nine full marketplaces and up to 2,112 products, uncovering multi-page decision failures like premature search closure.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Clearly formalizes non-deceptive incentive-misaligned environments and delivers a high-fidelity counterfactual benchmark addressing a major blind spot in delegated agents.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Covers 5 model families, 18 configurations, single-mechanism and causal failure ablations, plus inference-time and post-training mitigations, though cross-marketplace mitigation evidence is still small-scale.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp formalization, tight narrative progression from measurement to diagnosis to intervention, and thorough reproducibility appendices.
- Value: ⭐⭐⭐⭐⭐ Provides both an actionable evaluation standard and concrete architectural/training blueprints for building incentive-robust personal agents.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] OSWorld 2.0: Benchmarking Computer Use Agents on Long-Horizon Real-World Tasks](osworld_20_benchmarking_computer_use_agents_on_long-horizon_real-world_tasks.md)
- [\[ICLR 2027\] OSReward: Instituting Standardized Evaluation for Cross-Platform Computer-Use Reward Models](osreward_instituting_standardized_evaluation_for_cross-platform_computer-use_rew.md)
- [\[ICLR 2027\] CLASHarness: Benchmarking Multi-Agent Conflict in Computer Use via a Controllable and Verifiable Generation Pipeline](clasharness_benchmarking_multi-agent_conflict_in_computer_use_via_a_controllable.md)
- [\[ICLR 2026\] SCUBA: Salesforce Computer Use Benchmark](../../ICLR2026/llm_agent/scuba_salesforce_computer_use_benchmark.md)
- [\[ICLR 2027\] OpenMobile-2: Building Versatile Mobile Agents with Scalable Environments and App-Native Tools](openmobile-2_building_versatile_mobile_agents_with_scalable_environments_and_app.md)

</div>

<!-- RELATED:END -->
