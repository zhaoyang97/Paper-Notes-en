---
title: >-
  [Paper Note] RRSI: Regularized Recursive Self-Improvement of Agent Harnesses
description: >-
  [ICLR 2027][LLM Agent][Agent Harness] Regularizes both proposal and selection in recursive agent harness self-improvement, gaining up to +6.0 on evolve splits and +4.3 OOD across eight benchmarks with >30% fewer policy tokens.
tags:
  - ICLR 2027
  - LLM Agent
  - Agent Harness
  - Recursive Self-Improvement
  - Regularization
date: 2026-12-19
content_hash: b893afb002bd9f0d
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_agent/rrsi_regularized_recursive_self-improvement_of_agent_harnesses/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_agent/rrsi_regularized_recursive_self-improvement_of_agent_harnesses/) for clean math rendering, diagrams, and cross-venue search.

# RRSI: Regularized Recursive Self-Improvement of Agent Harnesses

**Conference**: ICLR 2027  
**arXiv**: [2609.24972](https://arxiv.org/abs/2609.24972)  
**OpenReview**: [https://openreview.net/forum?id=75PPLZgaUM](https://openreview.net/forum?id=75PPLZgaUM)  
**Code**: [https://github.com/google-research/rrsi](https://github.com/google-research/rrsi)  
**Area**: LLM Agent  
**Keywords**: Agent Harness, Recursive Self-Improvement, Regularization, Out-of-Distribution Generalization, Automated Agent Optimization  
**Web**: [https://en.papernotes.org/ICLR2027/llm_agent/rrsi_regularized_recursive_self-improvement_of_agent_harnesses/](https://en.papernotes.org/ICLR2027/llm_agent/rrsi_regularized_recursive_self-improvement_of_agent_harnesses/)  

## TL;DR
This paper introduces RRSI (Regularized Recursive Self-Improvement of Agent Harnesses), which constrains both candidate proposal (via annealed update sparsity, full-history credit assignment, and stall-triggered exploration) and candidate selection (via pre-evaluation leakage screening, a noise-calibrated floor, complexity-aware acceptance, and structural pruning) without restricting the harness edit space, achieving up to +6.0 points on evolve splits and +4.3 points on out-of-distribution benchmarks across three domains while using over 30% fewer policy tokens than unregularized evolution.

## Background & Motivation
Modern LLM agents derive much of their practical capability not merely from frozen backbone weights, but from the surrounding agent harness—the system and task prompts, control flow, tool interfaces, memory and skill files, and context management logic. Recent frameworks such as Meta-Harness, AHE, TTHE, and HarnessX automate this engineering loop by running the current harness on an evolve set, summarizing failure traces, proposing code or prompt edits, and retaining higher-scoring candidates, thereby realizing a practical form of recursive self-improvement (RSI) at the agent-system level. However, repeatedly reusing a finite and noisy evolve set in an adaptive search loop induces severe overfitting: strong in-distribution gains on the evolve split routinely shrink or vanish on unseen benchmarks, and several evolved harnesses even end up performing worse out of distribution than the initial base harness.

The core tension lies in pairing an extraordinarily expressive program-and-prompt search space with finite, stochastic evaluation feedback. Under unconstrained score-maximizing search, evolution falls into three coupled failure modes: encoding benchmark-specific rubrics, document genres, or task entities into the harness (benchmark-specific fitting); promoting stochastic evaluation winners into permanent state (noise chasing); and piling on verbose standing instructions or context bloat for marginal evolve-set gains (complexity accumulation). Simply locking down which components are editable can curb overfitting, but it sacrifices the ability to discover genuinely reusable structural mechanisms.

This paper approaches the problem by translating classical machine learning regularization principles to the search trajectory itself rather than restricting the harness edit space. **Core idea: regularize both sides of recursive harness self-improvement—using annealed edit budgets, full-history evidence attribution, and stall-triggered exploration on the proposal side, paired with diff-level leakage screening, a noise-calibrated floor, cost-justified acceptance, and structural pruning on the selection side—so that only generalizable, efficient agent mechanisms survive into permanent harness state.**

## Method

### Overall Architecture
RRSI models an agent as $A=(\pi,H)$ pairing a frozen backbone policy $\pi$ with an editable harness $H$, keeping all nine component categories (`prompt`, `control_flow`, `config`, `output_plumbing`, `context_mgmt`, `client_tool`, `skill`, `memory`, `subagent`) completely open to modification. In each round $t$, the incumbent harness $H_t$ is executed on the evolve set $\mathcal{D}_{\mathrm{evolve}}$ to collect failure feedback; proposal-side regularizers then steer candidate patch generation, followed by non-compensatory selection-side gates that screen, evaluate, and filter candidates into an admissible set $\mathcal{A}_t$, from which the highest-scoring admissible candidate becomes $H_{t+1}$ and updates the persistent edit history.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400, 'subGraphTitleMargin': {'top': 8, 'bottom': 16}}}}%%
flowchart TD
    A["Incumbent Harness H_t<br/>Run on evolve set & analyze failures"] --> B["Annealed Update Sparsity & History Attribution<br/>Cosine budget b_t + full edit history"]
    B --> C["Stall-Triggered Structured Exploration<br/>Reserve slots for unexplored components after w stalled rounds"]
    C --> D["Pre-Evaluation Leakage Screening<br/>Critic inspects source diff to block benchmark-specific logic"]
    D -->|Screened candidates evaluated on full evolve set| E["Stability Floor & Complexity-Aware Acceptance<br/>Clear noise floor + justify token cost by score gain"]
    E --> F["Structural Pruning of Unproductive Components<br/>Flag zero-gain components in window for deletion"]
    F -->|Select highest-scoring admissible candidate| G["Update Harness H_{t+1}<br/>Log edit evidence for next round"]
```

### Key Designs

**1. Annealed Update Sparsity & History Attribution: bound per-round search capacity and keep edits attributable**

An unconstrained proposer can bundle many unrelated changes into a single candidate, inflating effective capacity to memorize evolve-set quirks while making it impossible to tell which change actually caused a score shift. RRSI imposes an $L_0$-style cardinality cap $\|z_t\|_0 \le b_t$ on the number of independently attributable atomic edits bundled into a candidate at round $t$, annealing $b_t$ along a cosine schedule from $b_{\max}$ down to $b_{\min}$:

$$b_t = \left\lceil b_{\min} + (b_{\max} - b_{\min}) \cdot \frac{1}{2}\left(1 + \cos\frac{\pi t}{T}\right) \right\rceil$$

Early rounds can combine 3--4 coordinated edits to discover new mechanisms, whereas late rounds narrow to single-edit updates ($b_{\min}=1$) with clear attribution. Alongside this budget, RRSI logs every evaluated atomic edit into a persistent history $\mathcal{L}_t$ storing its round, component label, hypothesis, source diff, score delta $\Delta S$, relative token cost delta $\Delta C$, and win/loss outcome. Conditioning subsequent proposals on $\mathcal{L}_t$ preserves negative evidence for falsified hypotheses and prevents the search from wasting adaptive queries on ideas that already failed.

**2. Stall-Triggered Structured Exploration: prevent search collapse onto repetitive prompt tweaks**

As evolution history grows, an LLM proposer readily collapses onto familiar edit families—such as repeatedly rewriting prompts—while leaving structural harness mechanisms untouched. RRSI detects a search stall whenever progress over the preceding $w$ rounds stays within the empirical noise tolerance $\delta$, i.e., $\hat{S}_t - \hat{S}_{t-w} \le \delta$.

When a stall is triggered, RRSI identifies the set of unexplored components $\mathcal{U}_t = \mathcal{K} \setminus \mathcal{T}_t$ that have not yet received a measured edit and reserves $m_{\mathrm{draft}}$ candidate slots in that round exclusively for exploring them. Functioning like diversity or entropy regularization, this redirects finite proposal capacity toward underexplored structural mechanisms without restricting what the harness may contain.

**3. Pre-Evaluation Leakage Screening: block benchmark-specific fitting before scoring**

If a candidate carrying benchmark-specific logic reaches evaluation, it can harvest an inflated evolve-set score and bias all downstream rounds. RRSI therefore runs an LLM critic prior to full evaluation that inspects only the candidate's source diff (not its natural-language proposal rationale) and rejects edits encoding task names, entity names, task-specific values or answers, evolve-suite-specific rules, or inert code.

Inspecting the diff rather than the rationale is crucial: a proposer is free to cite specific failing tasks when diagnosing a bug, as long as none of those benchmark specifics cross into the shipped harness code. Filtering before evaluation ensures memorizing edits never enter the score record.

**4. Stability Floor & Complexity-Aware Acceptance: reject noise winners and unjustified token bloat**

Before evolution begins, RRSI repeatedly evaluates the unchanged base harness $H_0$ to measure an empirical noise band $\delta$, and tracks the running best evolve-set score $S^\star$ across rounds. Every candidate reaching selection must first clear the noise-adjusted stability floor:

$$\hat{S}(H') \ge S^\star - \delta$$

This floor prevents the search from drifting downhill via a chain of small, noise-sized regressions. Next, RRSI applies a two-branch complexity-aware rule analogous to Ridge/$L_2$ shrinkage (restraining aggregate inference footprint without mandating deletion of any specific module). When a candidate's measured gain exceeds the noise band ($\Delta S > \delta$), its relative policy-token increase $\Delta C = (\hat{C}(H') - \hat{C}(H_t))/\hat{C}(H_t)$ must satisfy the gain-dependent budget:

$$\Delta C \le \beta_0 + \beta_1 \Delta S$$

where $\beta_0$ is the base tolerance for negligible gain and $\beta_1$ controls how much extra inference cost is earned per unit of verified score improvement. When $\Delta S \le \delta$ (inside the noise band), a tiny score uptick cannot justify acceptance on its own; instead, the candidate must satisfy $w_s \Delta S - w_c \Delta C + w_n \nu_t(H') > 0$, where $\nu_t(H')$ counts newly touched structural component types (`client_tool`, `skill`, `memory`, `subagent`) that have never appeared in a winning edit. In coding, $w_s=0$ so within-band score fluctuations earn zero credit unless paired with token savings or structural novelty. Combined with per-domain sanity checks (`DomainGuard`), the selector picks the highest-scoring candidate from the admissible set $\mathcal{A}_t$.

**5. Structural Pruning of Unproductive Components: remove legacy machinery that stopped paying off**

While the annealed budget sparsifies individual updates, score-only evolution has no incentive to delete earlier additions that have become redundant or unproductive. Drawing an analogy to Lasso/$L_1$ sparsification, RRSI tracks each exercised component's best measured gain $g_t(\ell)$ over a recent pruning window $n_{\mathrm{prune}}$. Any component with $g_t(\ell) \le 0$ is placed in the pruning set $\mathcal{B}_t$ and handed to the proposer alongside its previously accepted edits as explicit deletion targets, keeping the retained harness structurally lean as well as token-efficient.

### A Worked Example
Representative decisions from Terminal-Bench 2.1 (coding) illustrate how the gates interact in practice:
- **Round 0, Candidate R0-A**: Adds a bounded pre-completion verification audit and guidance for non-blocking polling of long-running jobs. Because the early budget allows bundled changes ($b_0=4$) and the measured gain of $+3.93$ points clears the coding noise band ($\delta=0.017$, 3 passes) while staying within the $\beta_0 + \beta_1 \Delta S$ token budget, it is accepted.
- **Round 0, Candidate R0-B**: Introduces a superficially similar verification reminder and long-running guidance, but yields only $+1.69$ points at $+26.1\%$ higher token cost, and is rejected by the cost-aware acceptance rule.
- **Round 8, Candidate R8-B**: Pins the literal task instruction into the completion gate and cuts token cost by $-13.6\%$, yet drops score by $-2.81$ points—falling below the stability floor $S^\star - \delta$—and is therefore rejected despite being cheaper.

In the agentic workspace domain (Harvey LAB), RRSI accepts only 4 edits out of 32 evaluated candidates across 20 rounds, all wired into the existing pre-finalize bounce (one coverage/depth re-check plus three standard-library probes that inspect written deliverables for unexpanded arithmetic shorthand or missing source values). Carrying neither rubric nor legal-domain vocabulary, these probes transfer cleanly to JobBench, GDPval, and APEX-Agents.

### Loss & Training
RRSI performs outer-loop harness optimization with frozen backbone weights; no model parameters are updated. The default frozen policy, proposer, failure analyst, and leakage critic are all Claude Opus 4.8 (with Gemini 3.5 Flash additionally evaluated in coding). All hyperparameters are fixed prior to evolution without consulting held-out or OOD benchmarks:
- **Rounds & trials per task**: $T=20, k=2$ for coding and agentic workspace; $T=40, k=4$ for engineering design.
- **Empirical noise tolerance $\delta$**: Measured from repeated base-harness runs as $0.017$ (3 passes out of 178 trials) for coding, $0.004$ (60 out of ~14,100 criteria) for agentic workspace, and $0.020$ (5 passes out of 244 trials) for engineering design.
- **Sparsity, exploration, and pruning**: $b_{\min}=1$, $b_{\max} \in \{3, 4\}$, stall window $w=3$, $m_{\mathrm{draft}}=1$ reserved slot out of $m=2$ candidates per round, and pruning window $n_{\mathrm{prune}} \in \{4, 5\}$.
- **Cost allowance**: $\beta_0=0.10$ for coding and agentic workspace ($\beta_1=44.5$ and $35.4$, corresponding to 25% extra tokens per additional pass or per 100 criteria) and $\beta_0=0.15, \beta_1=24.4$ for engineering design (10% extra tokens per additional pass).

## Key Experimental Results

### Main Results
RRSI is evaluated on eight benchmarks across three domains: coding (evolved on Terminal-Bench 2.1, OOD tested on SWE-bench Verified), agentic workspace (evolved on 120 Harvey LAB tasks, tested on 40 in-distribution held-out Harvey LAB tasks plus OOD JobBench, GDPval, and APEX-Agents), and engineering design (evolved on 61 deterministic-simulator EngDesign tasks, OOD tested on 38 Frontier-Eng tasks).

Table 1 compares RRSI against the unevolved base harness $H_0$ and four recent harness-evolution baselines under identical $H_0$, frozen policy, evolve split, and candidate budget on agentic workspace tasks:

| Method | Harvey LAB (Evolve) | Harvey LAB (ID Held-out) | JobBench (OOD) | GDPval (OOD) | APEX-Agents (OOD) | OOD Avg. |
|--------|---------------------|--------------------------|----------------|--------------|-------------------|----------|
| $H_0$ (no evolution) | 89.4 | 86.9 | 36.0 | 48.8 | 34.2 | 39.7 |
| Meta-Harness | **93.0** | **89.2** | 37.1 | 49.1 | 35.7 | 40.6 |
| AHE | 90.7 | 88.7 | 37.2 | 47.2 | 33.1 | 39.2 |
| TTHE | 91.1 | 88.5 | 35.2 | 47.0 | 31.7 | 38.0 |
| HarnessX | 91.8 | 89.1 | 36.3 | 48.5 | 34.3 | 39.7 |
| **RRSI (Ours)** | 90.5 | **89.2** | **40.7** | **52.3** | **37.9** | **43.6** |

Across the remaining two domains (with Claude Opus 4.8), RRSI improves every single held-out split without regression:
- **Coding**: Terminal-Bench 2.1 (evolve) rises from 74.2 to 80.2 ($+6.0$), and OOD SWE-bench Verified rises from 82.0 to 83.8 ($+1.8$). Running evolution independently with Gemini 3.5 Flash yields $+14.1$ on Terminal-Bench 2.1 (64.6 $\to$ 78.7) and $+2.2$ on SWE-bench Verified (76.8 $\to$ 79.0).
- **Engineering Design** (deterministic physics simulators, zero LLM-judge variance): EngDesign (evolve) improves from 50.0 to 54.9 ($+4.9$), and OOD Frontier-Eng Medal Score rises from 17.7 to 22.0 ($+4.3$, $+24.3\%$ relative).

### Ablation Study
Table 2 ablates the proposal-side and acceptance/selection-side regularizers on agentic workspace tasks (OOD Avg. is the mean of JobBench, GDPval, and APEX-Agents):

| Config | Harvey LAB (Evolve) | Harvey LAB (ID Held-out) | OOD Avg. | Tokens/trial (M) ↓ | Note |
|--------|---------------------|--------------------------|----------|--------------------|------|
| $H_0$ (no evolution) | 89.4 | 86.9 | 39.7 | 1.56 | unevolved base harness |
| Unregularized evolution | **92.8** | 88.9 | 40.3 | 3.80 | highest evolve score, near-zero OOD gain, highest cost |
| w/o proposal regularizers | 90.7 | 88.8 | 41.9 | 2.69 | +0.2 evolve, -1.7 OOD |
| w/o acceptance regularizers | 91.5 | 88.7 | 41.0 | 3.59 | +1.0 evolve, -2.6 OOD, ~50% higher token cost |
| **RRSI (full model)** | 90.5 | **89.2** | **43.6** | **2.42** | best OOD transfer, 36.3% fewer tokens than unregularized |

### Key Findings
- **Complete ranking inversion between evolve and OOD splits**: Meta-Harness achieves the top evolve score (93.0) yet adds only 0.9 points OOD over $H_0$, while AHE and TTHE drop below $H_0$ by 0.5 and 1.7 points. RRSI posts the most restrained evolve-set gain (90.5) yet reaches 43.6 OOD average (+3.9 over $H_0$, outperforming the mean prior baseline by up to 12.5%).
- **Acceptance regularizers drive efficiency while proposal regularizers protect transfer**: Removing acceptance constraints inflates token usage from 2.42M to 3.59M and drops OOD by 2.6 points; removing proposal constraints costs 1.7 OOD points despite only a 0.2-point evolve shift, confirming both sides are complementary.
- **Pareto dominance in efficiency and trajectory length**: RRSI produces the lightest evolved harness (2.42M tokens/trial, 26.3 steps/trial), dominating all four prior baselines (which spend more tokens and 27.3--34.6 steps for lower OOD scores; e.g., AHE spends 3.82M tokens, +58% more than RRSI, for 4.4 fewer OOD points).
- **Cross-model transfer and statistical reliability**: Transferring the coding harness evolved with Gemini 3.5 Flash unchanged to a much smaller unseen model (Gemini 3.1 Flash Lite) lifts Terminal-Bench 2.1 accuracy from 11.2 to 14.6 ($+3.4$, $+30.4\%$ relative). Deterministic simulator gains on EngDesign/Frontier-Eng rule out LLM-judge gaming, independent search repetitions closely match (43.6 vs. 43.7 OOD avg.), and all 95% paired task-level bootstrap CIs are strictly positive.

## Highlights & Insights
- **Regularizing the trajectory rather than the hypothesis space**: Instead of locking evolution to prompt templates, RRSI leaves all nine harness component types editable and regularizes how feedback drives state transitions via $L_0/L_1/L_2$-inspired controls, preserving headroom for structural discoveries while suppressing adaptive overfitting.
- **Revealing qualitative autopsy of baseline overfitting (Table 9)**: Inspecting final harnesses shows that prior methods rarely hard-code task names, yet Meta-Harness injects a 730-word standing rubric-coverage matrix tailored to the evolve scorer and TTHE accumulates 8,500 words of compaction-proof redline/tracked-changes protocols tied to legal document genres. This explains why naive keyword filtering fails to prevent harness overfitting.
- **Portable engineering primitives**: Calibrating an empirical noise floor $\delta$ from repeated base evaluations and pairing it with a gain-linked cost ceiling $\Delta C \le \beta_0 + \beta_1 \Delta S$ is simple and model-agnostic, making it directly reusable in automated prompt optimization, agentic workflow search, and test-time compute allocation.

## Limitations & Future Work
- **Frozen backbone assumption**: The study focuses exclusively on harness-level RSI with fixed model weights and does not address joint weight-and-harness self-improvement (e.g., co-evolving with RL post-training).
- **Dependence on evolve-set feedback quality and domain hyperparameters**: Although $\delta$ is empirically measured, $\beta_0, \beta_1$, stall window $w$, and pruning window $n_{\mathrm{prune}}$ are still set per domain beforehand; on tiny or very noisy evolve suites, strict floors could stall progress.
- **Long-horizon and heterogeneous architecture scaling**: Experiments span 20--40 rounds; how well structural pruning and stall-triggered exploration prevent slow drift over hundreds of rounds, shifting tool ecosystems, or complex multi-agent topologies remains to be verified.

## Related Work & Insights
- **vs Meta-Harness / AHE / TTHE / HarnessX**: Prior harness-evolution frameworks focus on representing traces and executable scaffolds to automate editing, relying on greedy evolve-set score selection that invites scorer overfitting and context bloat. RRSI is orthogonal to what gets edited, regularizing proposal capacity and selection admissibility to trade excess evolve-set score for substantially stronger OOD generalization and lower inference cost.
- **vs HarnessCompass / Quality-Diversity Archive Methods (Luo et al., 2026)**: Concurrent works target generalization by introducing explicit generalization objectives or maintaining semantic quality-diversity archives instead of greedy selection. RRSI offers a lightweight trajectory-regularization alternative along a single incumbent path, and its cost-budget and pruning gates could naturally complement archive-based search.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Cleanly translates classical regularization principles to both proposal and selection in recursive agent harness self-improvement.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Covers eight benchmarks across three domains (including deterministic simulators and cross-model transfer), backed by ablations, cost Pareto analysis, paired bootstrap CIs, independent repetitions, and diff-level qualitative case studies.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear motivation, restrained notation, honest scoping of the $L_0/L_1/L_2$ analogies, and highly informative failure analyses.
- Value: ⭐⭐⭐⭐⭐ Directly tackles the most pressing practical failure modes of automated harness evolution—overfitting to the evolve suite and token bloat—with immediately reusable mechanisms.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ACL 2025\] Gödel Agent: A Self-Referential Agent Framework for Recursive Self-Improvement](../../ACL2025/llm_agent/gödel_agent_a_self-referential_agent_framework_for_recursive_self-improvement.md)
- [\[NeurIPS 2026\] MetaN: Recursive Self-Improvement through Emergent Depth](../../NeurIPS2026/llm_agent/metan_recursive_self_improvement_through_emergent_depth.md)
- [\[ICLR 2027\] ParetoSaddler: Pareto-Guided Optimization of Agent Harnesses for Quality and Cost](paretosaddler_pareto-guided_optimization_of_agent_harnesses_for_quality_and_cost.md)
- [\[ICLR 2027\] JIT-Agent: Scaling Harness Intelligence via Just-in-Time Harness Evolution](jit-agent_scaling_harness_intelligence_via_just-in-time_harness_evolution.md)
- [\[NeurIPS 2026\] Meta$^n$: Recursive Self-Improvement through Emergent Depth](../../NeurIPS2026/llm_agent/metan_recursive_self-improvement_through_emergent_depth.md)

</div>

<!-- RELATED:END -->
