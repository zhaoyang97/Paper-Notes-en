---
title: >-
  [Paper Note] Learning from Research: Toward Lifelong Agent Harness Evolution
description: >-
  [ICLR 2027][LLM Agent][Agent Harness Evolution] ScholarEvolve structures agent harness search into five modules, uses topic modeling over research literature for orthogonal mutation and crossover, and enables proactive lifelong evolution around a fixed backbone.
tags:
  - ICLR 2027
  - LLM Agent
  - Agent Harness Evolution
  - Literature-Guided Exploration
  - Topic Modeling
date: 2026-12-19
content_hash: 2aefa158df5fadc7
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_agent/learning_from_research_toward_lifelong_agent_harness_evolution/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_agent/learning_from_research_toward_lifelong_agent_harness_evolution/) for clean math rendering, diagrams, and cross-venue search.

# Learning from Research: Toward Lifelong Agent Harness Evolution

**Conference**: ICLR 2027  
**arXiv**: [2609.40169](https://arxiv.org/abs/2609.40169)  
**OpenReview**: [https://openreview.net/forum?id=2OlT5tjxRq](https://openreview.net/forum?id=2OlT5tjxRq)  
**Code**: [https://github.com/UCSB-NLP-Chang/ScholarEvolve](https://github.com/UCSB-NLP-Chang/ScholarEvolve)  
**Area**: LLM Agent  
**Keywords**: Agent Harness Evolution, Literature-Guided Exploration, Topic Modeling, Modular Crossover, Lifelong Evolution  
**Web**: [https://en.papernotes.org/ICLR2027/llm_agent/learning_from_research_toward_lifelong_agent_harness_evolution/](https://en.papernotes.org/ICLR2027/llm_agent/learning_from_research_toward_lifelong_agent_harness_evolution/)  

## TL;DR
ScholarEvolve evolves the execution harness around a fixed LLM backbone by decomposing it into five standard modules, mining orthogonal mechanisms from academic literature via failure auditing and topic modeling, and composing validated module mutations, boosting Qwen3.5-27B TGC from 49.6% to 63.6% on AppWorld Challenge and GPT-5.4-mini pass@1 from 72.7% to 81.9% on $\tau^2$-Bench Telecom.

## Background & Motivation
Language model agents are increasingly deployed for long-horizon interactive tasks such as repository debugging and multi-application coordination, where repeatedly fine-tuning large backbones is prohibitively expensive. Recent work therefore focuses on evolving the **agent harness**—the software layer governing tool use, context management, skills, memories, and agentic workflows around a frozen model. Existing automated harness evolution systems (e.g., Meta Harness, DGM, AHE) typically rely on a meta coding agent that inspects execution traces and edits harness code directly. However, driving evolution solely from self-generated experience exposes three persistent bottlenecks: exploration plateaus into repetitive local edits (such as piling on conservative verification rounds that block legitimate tool calls); proposed mechanisms remain bounded by the meta agent's pretrained knowledge, because failure traces reveal missing capabilities without prescribing the algorithms to build them; and trajectory-driven adaptation is inherently reactive, requiring weaknesses to hurt users before enough failure evidence accumulates.

The core tension is that trial-and-error over a single agent's finite rollouts neither breaks out of local edit inertia nor introduces algorithmic advances published after the backbone's training cutoff. Human researchers and engineers solve this differently: rather than staring endlessly at error logs, they consult the research literature to discover fresh mechanisms developed by the broader community and adapt them to their own system.

ScholarEvolve automates this research-to-engineering loop so that external publications continuously supply new design ideas for a fixed backbone. **Core idea: decompose the agent harness into five cleanly interfaced functional modules, abstract recurring evolution-set failures into capability gaps for arXiv retrieval, apply mechanism-level topic modeling to allocate mutation budgets across orthogonal mechanism families, and run blueprint-driven implementation, additive-screened modular crossover, and paired-bootstrap selection—re-triggering proactive lifelong cycles whenever new literature arrives.**

## Method

### Overall Architecture
Keeping the task backbone $f_\theta$ fixed and maintaining strictly disjoint evolution ($\mathcal{D}_{\text{evo}}$), validation ($\mathcal{D}_{\text{val}}$), and held-out test ($\mathcal{D}_{\text{test}}$) splits, ScholarEvolve searches for an executable harness $H^\star$ that maximizes expected reward on the target task distribution. The pipeline progresses through five stages: first, the harness code space is structured into five typed modules; second, an auditor abstracts agent-attributable failures from $\mathcal{D}_{\text{evo}}$ into module-specific arXiv queries and runs topic modeling to select papers across distinct mechanism families; third, a research agent reads each selected paper to write a mutation blueprint, which a coding agent implements as a single-module swap verified by health probes; fourth, individual mutations are measured on $\mathcal{D}_{\text{val}}$, promising multi-module combinations are shortlisted via additive predicted gain and jointly evaluated, and a new champion is promoted only if its paired bootstrap lower confidence bound exceeds zero; finally, periodic literature refreshes initiate new proactive evolution cycles from the current champion.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Initial Harness H0 + Evolution Trajectories"] --> B["Five-Module Decoupled Code Space<br/>Tool / Context / Skills / Memories / Workflow"]
    B --> C["Failure Audit & Orthogonal Topic Modeling<br/>Abstract Gaps → arXiv Retrieval → Topic Round-Robin"]
    C --> D["Blueprint-Driven Mutation & Health Probes<br/>Full-Paper Blueprint → Module Code → Probe Repair"]
    D --> E["Additive-Screened Crossover & Bootstrap Selection<br/>Single Eval → Joint Check → Confidence Promotion"]
    E -->|New Literature Window| C
    E -->|Converged / Budget Exhausted| F["Frozen Champion & Persistent Artifacts<br/>Held-Out Test Evaluation"]
```

### Key Designs

**1. Five-Module Decoupled Code Space: Isolating mutations while enabling clean recombination**

Granting a meta coding agent unconstrained edits across an entire harness couples unrelated changes together, making it difficult to attribute gains or combine ideas from different papers. ScholarEvolve formalizes a harness as $H = \operatorname{Compose}(m_1, \dots, m_5)$ with explicit interface contracts across five responsibilities: **Tool interface** (action exposure, syntax checking, documentation expansion, and call validation), **Context management** (selecting, compressing, and ordering policy, history, memories, and skills under a character budget), **Skills** (inducing, retrieving, and curating reusable procedures), **Memories** (forming, recalling, and consolidating episode experiences), and **Agentic workflows** (organizing task decomposition, multi-role deliberation, and action proposal).

This modular boundary separates exploration from coordination. During mutation, only one module is replaced while the remaining four stay fixed, isolating the standalone effect of each literature mechanism. During crossover, independently mutated modules snap together through fixed output contracts—memories return evidence, skills return procedures, context management assembles the model input prefix, and workflows emit action proposals for the tool interface—leaving cross-module interactions to be verified by full-harness evaluation.

**2. Failure Audit & Orthogonal Topic Modeling: Diversifying exploration across mechanism families**

Selecting top-K retrieved papers purely by relevance wastes the implementation budget on near-duplicate variants and introduces conflicting edits during crossover. ScholarEvolve begins by auditing failed trajectories on $\mathcal{D}_{\text{evo}}$ to isolate recurring, agent-attributable failures amenable to inference-time fixes. A research model strips away benchmark and tool specifics to formulate general capability gaps, then generates interleaved broad capability queries and focused mechanism queries per module to retrieve and deduplicate an arXiv pool $\mathcal{P}_j$.

To enforce diversity, ScholarEvolve adapts TopicGPT-style prompted topic modeling conditioned on each module's responsibility. Reading titles and abstracts in batches, the research model iteratively induces and refines a mechanism taxonomy:

$$\mathcal{T}_j^{(b)} = \mathcal{T}_j^{(b-1)} \cup G_\phi\!\left(B_{j,b}, \mathcal{T}_j^{(b-1)}, d_j\right), \qquad \mathcal{T}_j = F_\phi\!\left(\mathcal{T}_j^{(B_j)}, d_j\right)$$

Here $G_\phi$ reuses existing mechanism names or adds uncovered categories, while $F_\phi$ merges paraphrases, absorbs overly narrow variants, and drops vague entries to produce semantically orthogonal topics. Each paper receives an ordered list of supported topics backed by abstract excerpts, with its primary topic defining its selection cluster. After screening out mechanisms already subsumed by the current harness or backbone, clusters are ordered by decreasing size and sampled in round-robin fashion so that a budget of $K_j$ papers covers $\min(K_j, |\mathcal{T}_j^+|)$ distinct mechanism families.

**3. Blueprint-Driven Mutation & Health Probes: Translating papers reliably into runnable modules**

Bridging an academic paper to a host agent harness is error-prone because papers rely on unstated assumptions, auxiliary calls, or offline data structures that often break at interface boundaries. ScholarEvolve separates research translation from coding: a research agent reads the full paper (method, appendix, and available official code) and authors a structured **mutation blueprint** specifying the source mechanism, assumptions, target module interface, required state and persistent artifacts, runtime operations, auxiliary model calls, and termination conditions, while retaining paper and topic provenance.

A coding agent implements $m_j^{(p)}$ from this blueprint and builds the single-module mutation $H_j^{(p)} = H^{(0)}[j \leftarrow m_j^{(p)}]$. Any persistent artifacts such as skill libraries or scene memories may be constructed strictly from successful trajectories in $\mathcal{D}_{\text{evo}}$ and remain frozen during evaluation on $\mathcal{D}_{\text{val}}$ and $\mathcal{D}_{\text{test}}$ (while permitting local within-episode state updates). Before consuming validation rollouts, lightweight **health probes** check importability, interface compatibility, artifact construction and reloading, and valid action production under controlled model responses, letting the coding agent iteratively repair errors within a bounded repair budget.

**4. Additive-Screened Crossover, Bootstrap Selection & Lifelong Evolution: Capturing synergy and driving proactive updates**

Combining the highest-scoring standalone modules does not guarantee the strongest harness because modules interact and face reward ceilings (for instance, verbose skills compete with conversation history for context budget), yet evaluating every Cartesian combination is too costly. ScholarEvolve first evaluates each single-module mutation on $\mathcal{D}_{\text{val}}$ to measure per-task gains $g_{j,p}(i) = \bar{r}_i(H_j^{(p)}) - \bar{r}_i(H^{(0)})$ against the current champion $H^{(0)}$, then ranks all candidate configurations $c = (c_1, \dots, c_5)$ (allowing $c_j = 0$ to retain the base module) by their zero-rollout **additive predicted gain**:

$$\widehat{\Delta}(c) = \frac{1}{|\mathcal{D}_{\text{val}}|} \sum_{i \in \mathcal{D}_{\text{val}}} \sum_{j=1}^{5} g_{j, c_j}(i)$$

Shortlisted configurations are assembled into complete harnesses $H_c$ and jointly evaluated on $\mathcal{D}_{\text{val}}$ to measure actual gain $\Delta(c)$ and catch regressions. Let $\widetilde{H}_g$ be the highest-scoring evaluated candidate in generation $g$ (across both single-module mutations and crossover harnesses). Using paired per-task gains against champion $H_g$, the champion is updated only if the lower endpoint of the paired bootstrap confidence interval $L_\alpha(\widetilde{H}_g, H_g) > 0$; otherwise $H_g$ is retained, and the cycle converges after $s_{\text{stop}}$ consecutive generations without a confirmed gain ($s_{\text{stop}}=1$ in experiments). Crucially, this structure enables **proactive lifelong evolution**: even after a cycle converges, each new publication window refreshes the literature pool, screens out existing mechanisms, and launches a new round of mutation and crossover from the retained champion before corresponding failures accumulate in deployment.

### A Worked Example
In the main Qwen3.5-27B AppWorld search, auditing and retrieval yield 1,956 screened module-paper records. With a budget of $K_j = 4$ papers per module, topic round-robin selects 20 papers spanning 20 distinct mechanism topics. Evaluated on the 57 $\mathcal{D}_{\text{val}}$ tasks (initial harness TGC: 67.8%), 17 single-module mutations improve standalone TGC while 3 collapse sharply (lossy compression without MLPs at $-45.6$, ICPC at $-43.3$, and CoEvo-Mem at $-67.8$) and are filtered out. During crossover, the final five-module harness composes ToolACE-R (tool interface, $+4.7$), Prompt Compression Limits (context management, $+7.0$), Skill-as-Pseudocode (skill compilation, $+7.6$), Oracle Agent Memory (structured memory, $+13.5$), and TMAS (multi-agent deliberation workflow, $+9.4$). The combined harness reaches 84.8% TGC / 73.7% SGC on $\mathcal{D}_{\text{val}}$, beating its strongest standalone constituent (Memory only, 81.3% / 59.6%) by 3.5 / 12.3 points; notably, swapping a 75.4% standalone skills candidate for a 73.7% candidate raises the full combination from 80.7% to 84.8%.

### Loss & Training
ScholarEvolve keeps the task backbone weights $\theta$ completely frozen with no gradient updates. In the main experiments, research selection uses GPT-5.4 (medium reasoning effort) and candidate implementation uses Codex with GPT-5.4. Search budgets are 4 paper-derived candidates per module (20 total) on AppWorld and 3 per module (15 total) on $\tau^2$-Bench Telecom, matched to the exact rollout budget allocated to Meta Harness. Convergence stopping is set to $s_{\text{stop}} = 1$, and all test metrics are reported as mean $\pm$ SD across 3 independent evaluation runs.

## Key Experimental Results

### Main Results
Results on AppWorld (Normal: 168 tasks; Challenge: 417 tasks involving unseen Amazon and Gmail APIs) and $\tau^2$-Bench Telecom (40 test tasks, 4 internal trials per run for pass@k), reported as mean $\pm$ SD over 3 runs (%):

| Method / Model | AppWorld Normal TGC | AppWorld Normal SGC | AppWorld Challenge TGC | AppWorld Challenge SGC | Telecom pass@1 | Telecom pass@4 |
|---|---|---|---|---|---|---|
| GPT-5.4 (reference) | 85.7 ± 2.73 | 73.2 ± 5.46 | 80.4 ± 1.05 | 63.3 ± 3.31 | 86.3 ± 2.89 | 60.0 ± 14.43 |
| DeepSeek-V4-Flash (reference) | 84.1 ± 2.27 | 68.4 ± 7.22 | 79.5 ± 0.51 | 60.4 ± 0.75 | 98.1 ± 0.00 | 92.5 ± 0.00 |
| Kimi-K2.6 (reference) | 81.3 ± 0.91 | 60.1 ± 2.73 | 77.5 ± 1.04 | 59.0 ± 3.14 | 98.1 ± 0.88 | 97.5 ± 0.00 |
| GPT-5.4-mini (initial) | 67.1 ± 1.78 | 46.4 ± 3.06 | 46.1 ± 0.98 | 21.1 ± 1.11 | 72.7 ± 2.53 | 49.2 ± 8.04 |
| Meta Harness + GPT-5.4-mini | 67.5 ± 2.44 (+0.4) | 45.8 ± 2.70 (-0.6) | 45.6 ± 0.42 (-0.5) | 17.8 ± 0.83 (-3.3) | 66.5 ± 0.95 (-6.2) | 39.2 ± 2.89 (-10.0) |
| **ScholarEvolve + GPT-5.4-mini** | **72.4 ± 1.83 (+5.3)** | **55.4 ± 3.55 (+9.0)** | **55.6 ± 2.10 (+9.5)** | **32.4 ± 2.15 (+11.3)** | **81.9 ± 1.65 (+9.2)** | **58.3 ± 3.82 (+9.1)** |
| Qwen3.5-27B (initial) | 69.0 ± 2.35 | 48.8 ± 2.75 | 49.6 ± 2.89 | 28.3 ± 4.37 | 96.7 ± 0.95 | 86.7 ± 3.82 |
| Meta Harness + Qwen3.5-27B | 76.8 ± 1.19 (+7.8) | 62.5 ± 3.57 (+13.7) | 54.6 ± 0.97 (+5.0) | 32.9 ± 1.50 (+4.6) | 96.7 ± 1.30 (0.0) | 88.3 ± 3.82 (+1.6) |
| **ScholarEvolve + Qwen3.5-27B** | **81.4 ± 1.19 (+12.4)** | **69.0 ± 4.10 (+20.2)** | **63.6 ± 0.36 (+14.0)** | **44.8 ± 0.40 (+16.5)** | **98.1 ± 1.25 (+1.4)** | **93.3 ± 3.82 (+6.6)** |

### Ablation Study
Cumulative component removal on AppWorld Normal (%):

| Config | Qwen3.5-27B TGC | Qwen3.5-27B SGC | GPT-5.4-mini TGC | GPT-5.4-mini SGC | Note |
|---|---|---|---|---|---|
| **ScholarEvolve (full)** | **81.4 ± 1.19** | **69.0 ± 4.10** | **72.4 ± 1.83** | **55.4 ± 3.55** | Full framework |
| − topic-guided selection | 80.0 ± 0.91 | 66.7 ± 4.12 | 69.8 ± 0.91 | 50.0 ± 4.72 | Relevance ranking; -1.4/-2.3 (Qwen), -2.6/-5.4 (Mini) |
| − module-wise mutation | 78.6 ± 1.79 | 64.9 ± 4.49 | 69.3 ± 1.24 | 48.8 ± 3.72 | Replaced with joint harness editing |
| − research guidance | 76.8 ± 1.19 | 62.5 ± 3.57 | 67.5 ± 2.44 | 45.8 ± 2.70 | Reduces to Meta Harness |

Standalone modules vs. crossover composition on AppWorld DEV (57 tasks, 3 runs, %):

| Config | Qwen3.5-27B TGC | Qwen3.5-27B SGC | GPT-5.4-mini TGC | GPT-5.4-mini SGC |
|---|---|---|---|---|
| Initial harness | 67.8 ± 1.01 | 43.9 ± 3.04 | 66.1 ± 4.43 | 47.3 ± 9.12 |
| + Tool only | 72.5 ± 5.36 | 50.9 ± 13.25 | N/A | N/A |
| + Context only | 74.9 ± 2.68 | 57.9 ± 5.26 | N/A | N/A |
| + Skills only | 73.7 ± 7.02 | 47.4 ± 13.93 | 69.0 ± 3.65 | 52.6 ± 5.25 |
| + Memory only | 81.3 ± 1.01 | 59.6 ± 3.04 | 72.5 ± 2.02 | 45.6 ± 3.06 |
| + Workflow only | 77.2 ± 6.33 | 61.4 ± 10.96 | 72.5 ± 4.04 | 47.4 ± 10.55 |
| **Combined** | **84.8 ± 1.01** | **73.7 ± 5.26** | **77.2 ± 1.75** | **59.6 ± 2.48** |

### Key Findings
- **Strong transfer to unseen applications and broader API demands**: On AppWorld Challenge (which requires unseen Amazon and Gmail APIs), TGC gains exceed those on Normal (+14.0 vs. +12.4 for Qwen; +9.5 vs. +5.3 for Mini), outperforming Meta Harness by 9.0 and 10.0 points. Even on the 102 Challenge tasks requiring more than 12 distinct APIs (above the training maximum), Qwen and Mini still gain +9.5 and +7.2 TGC points.
- **Harness evolution substantially closes backbone capability gaps**: With frozen weights, evolved Qwen3.5-27B reaches 81.4% TGC on AppWorld Normal—matching Kimi-K2.6 (81.3%) and shrinking its gap to GPT-5.4 (85.7%) from 16.7 to 4.3 points (closing ~74% of the gap). On Telecom, its 98.1% pass@1 and 93.3% pass@4 match or surpass DeepSeek-V4-Flash.
- **Every search component matters, and lifelong refreshes yield monotonic progress**: Removing topic guidance, modular mutation, or research guidance degrades both backbones at every step. Across three chronological arXiv publication windows (through Dec 2025, Jan–Apr 2026, May–Aug 2026) with fixed trajectories and weights, Qwen's Normal TGC climbs steadily from 69.00% to 73.41% → 79.76% → 81.55% (SGC to 66.67%), whereas Meta Harness stalls at 69.64%.
- **Gains primarily stabilize intermittent successes and fix response delivery**: Across all 585 AppWorld test tasks, Qwen improves on 221 tasks (57 regressions) and increases 3/3-run consistent solves from 205 to 333, with 73.3% of gains coming from stabilizing intermittently solved tasks. Auditing all 1,336 failed Qwen episodes shows invalid response formats drop sharply (492 → 206), whereas constraint violations (91 → 89) and incomplete retrieval (77 → 70) barely budge.

## Highlights & Insights
- **Turning literature review into an orthogonal search operator**: Rather than bolting naive paper RAG onto a coding agent, ScholarEvolve combines benchmark-agnostic failure abstraction, per-module dual-query retrieval, TopicGPT mechanism orthogonalization, and round-robin allocation to guarantee diverse mechanism coverage under tight engineering budgets.
- **Empirical proof of non-monotonic module synergy and negative transfer**: Table 3 demonstrates that standalone rankings do not predict optimal compositions (a 73.7% skills module beats a 75.4% one inside the full harness: 84.8% vs. 80.7%), while Table 7 shows naive paper transfers can catastrophically regress (>40-point drops), justifying the full loop of isolated screening, joint evaluation, and paired-bootstrap promotion.
- **High transferability to other agent domains**: The blueprint of five typed module contracts, full-paper blueprint translation, executable health probes, and periodic literature refreshes can be ported directly to SWE/CLI coding agents, GUI agents, or scientific workflow agents by swapping only the environment action interface and validation split.

## Limitations & Future Work
- **Persistent bottlenecks in requirement tracking and evidence coverage**: The authors' failure audit shows that harness evolution excels at action formatting, error recovery, and procedural reuse, yet struggles to reduce constraint violations (91 → 89) and incomplete multi-step retrieval (77 → 70), pointing toward explicit state verification or joint model-harness post-training.
- **Translation fidelity and unquantified inference overhead**: Implementation relies on strong frontier models (GPT-5.4 via Codex), and lightweight adaptations of complex papers can still fail catastrophically (e.g., CoEvo-Mem at $-67.8$ TGC). Moreover, multi-agent workflow modules like TMAS multiply per-step LLM calls and token usage, yet latency and inference cost trade-offs are not systematically reported alongside accuracy.
- **Simulated offline lifelong windows**: The lifelong evaluation replays three historical arXiv time windows while holding $\mathcal{D}_{\text{evo}}$ trajectories and artifacts fixed; long-term behavior under real-world distribution drift, growing skill/memory bloat, and continuous deployment feedback remains to be tested.

## Related Work & Insights
- **vs Meta Harness / DGM / AHE**: These frameworks evolve code from execution traces alone, limiting exploration to the meta agent's prior knowledge (and some evaluate on the same tasks used for search). ScholarEvolve injects external literature as an orthogonal mutation source while strictly separating $\mathcal{D}_{\text{evo}}$, $\mathcal{D}_{\text{val}}$, and $\mathcal{D}_{\text{test}}$ for stronger out-of-domain transfer.
- **vs AgentSquare / AFlow / ADAS**: While AgentSquare also decomposes agents into recombinable modules, its search operates over a closed or prompt-centric design space. ScholarEvolve couples five runtime software modules with an open, growing arXiv corpus so the design space expands with community research.
- **vs AI Scientist-v2 / AgentRxiv / Paper2Agent**: Automated science frameworks focus on hypothesis generation, manuscript writing, or wrapping single papers as standalone tools. ScholarEvolve operationalizes literature-to-code translation inside a validation-gated evolutionary loop aimed directly at improving general task agents.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Integrates mechanism-level topic modeling over academic literature with modular genetic harness evolution, establishing a clean paradigm for proactive lifelong adaptation.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Covers two benchmarks, two backbones, cumulative ablations, module synergy analysis, three-window lifelong evolution, and a 1,336-episode failure audit, though systematic inference-cost and latency comparisons are missing.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear problem framing with rigorous formalization and transparent engineering appendices covering module contracts, code excerpts, and failure taxonomies.
- Value: ⭐⭐⭐⭐⭐ Demonstrates that literature-guided harness evolution alone can close ~74% of the gap between a 27B model and GPT-5.4 without touching weights, offering a practical blueprint for continually improving deployed agents.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] JIT-Agent: Scaling Harness Intelligence via Just-in-Time Harness Evolution](jit-agent_scaling_harness_intelligence_via_just-in-time_harness_evolution.md)
- [\[ICLR 2027\] EvoHarnessBench: Can Your Agents Keep Pace with an Evolving Harness?](evoharnessbench_can_your_agents_keep_pace_with_an_evolving_harness.md)
- [\[ICLR 2027\] Learning to Simulate Individuals from Macro Social Signals](learning_to_simulate_individuals_from_macro_social_signals.md)
- [\[ICLR 2027\] From Uncertainty to Action: Learning to Steer LLM Agents](from_uncertainty_to_action_learning_to_steer_llm_agents.md)
- [\[ICLR 2027\] Learning What to Remember: Long-horizon Counterfactual Memory Optimization](learning_what_to_remember_long-horizon_counterfactual_memory_optimization.md)

</div>

<!-- RELATED:END -->
