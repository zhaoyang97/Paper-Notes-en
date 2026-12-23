---
title: >-
  [Paper Note] LLM-Evolved Domain-Independent Heuristics for Symbolic AI Planning
description: >-
  [ICLR 2027][Code Intelligence][Evolutionary Search] Evolves domain-independent C++ planning heuristics via LLM-driven MAP-Elites search, solving 368/720 unseen IPC tasks to surpass all 19 hand-engineered baselines.
tags:
  - ICLR 2027
  - Code Intelligence
  - Symbolic AI Planning
  - Evolutionary Search
  - MAP-Elites
date: 2026-12-19
content_hash: 67384c2d8a5a02ba
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/code_intelligence/llm-evolved_domain-independent_heuristics_for_symbolic_ai_planning/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/code_intelligence/llm-evolved_domain-independent_heuristics_for_symbolic_ai_planning/) for clean math rendering, diagrams, and cross-venue search.

# LLM-Evolved Domain-Independent Heuristics for Symbolic AI Planning

**Conference**: ICLR 2027  
**arXiv**: [2605.29649](https://arxiv.org/abs/2605.29649)  
**OpenReview**: [https://openreview.net/forum?id=1UMm9d7raH](https://openreview.net/forum?id=1UMm9d7raH)  
**Area**: Code Intelligence  
**Keywords**: Symbolic AI Planning, Domain-Independent Heuristics, LLM Evolutionary Search, MAP-Elites, Greedy Best-First Search  
**Web**: [https://en.papernotes.org/ICLR2027/code_intelligence/llm-evolved_domain-independent_heuristics_for_symbolic_ai_planning/](https://en.papernotes.org/ICLR2027/code_intelligence/llm-evolved_domain-independent_heuristics_for_symbolic_ai_planning/)  

## TL;DR
This paper uses LLM-driven evolutionary code search over a MAP-Elites archive to discover the first domain-independent C++ heuristics for symbolic AI planning that surpass the hand-engineered state of the art, solving 368/720 held-out 2023 IPC Learning Track tasks versus 352 for the strongest baseline (`add`) while spanning the informedness–speed Pareto frontier.

## Background & Motivation
Symbolic AI planning addresses PSPACE-complete sequential decision problems under strict correctness guarantees in domains such as logistics, scheduling, robotics, and formal verification. Almost every competitive planner relies on heuristic search, where the cost-to-go heuristic largely dictates which tasks are solvable in practice. Classic domain-independent heuristics like FF, LM-cut, and merge-and-shrink required years of theoretical analysis and careful hand-engineering. Recently, large language models (LLMs) have begun generating strong heuristics for individual planning domains, while evolutionary coding agents such as FunSearch, AlphaEvolve, and OpenEvolve have shown that LLM-based code mutation can discover high-performing algorithms for specific problem families.

Despite this progress, bringing LLMs into general-purpose symbolic planning faces two persistent obstacles. Invoking an LLM directly at solve time as a planner suffers from hallucination and sacrifices the soundness, completeness, and low-resource offline guarantees that motivate symbolic planning. Meanwhile, existing LLM-generated heuristics and generalized policies remain domain-specific or limited to task families with simple closed-form strategies, leaving open whether an LLM can synthesize a single domain-independent heuristic that generalizes to unseen domains and beats human-engineered baselines. A further challenge is that heuristics inherently trade off informedness (fewer state evaluations) against per-state evaluation speed (evaluations per second), so single-objective evolution tends to collapse prematurely onto one narrow style.

Rather than replacing the planner with an LLM, the authors evolve deterministic C++ heuristic plugins directly inside the Scorpion planner (an extension of Fast Downward), preserving the soundness and completeness of the underlying search. **Core idea: evolve C++ heuristics through multi-LLM diff mutations and automated compile-repair loops inside a multi-island MAP-Elites archive keyed on informedness and speed, guided by a continuous fitness function that blends task coverage with log-decayed solving time.**

## Method

### Overall Architecture
Built on OpenEvolve, the framework runs a five-stage evolutionary loop—Generate, Check, Repair, Evaluate, and Store—over C++ subclasses of Scorpion's `Heuristic` / `RelaxationHeuristic` interface (`MyHeuristic`). In each iteration, the system samples one of three independent islands, selects a parent from that island's MAP-Elites grid along with the island's top three programs, and prompts a randomly sampled LLM with the Scorpion C++ API reference to propose targeted `SEARCH/REPLACE` diffs. Each candidate is compiled and tested on a minimal task; on compile or runtime failure, a repair LLM receives the diagnostic error and applies minimal patches for up to four attempts. Valid programs are evaluated under greedy best-first search (GBFS) across 100 Autoscale training instances of escalating difficulty, scored by a coverage–runtime fitness function, and inserted into the island's $4 \times 4$ MAP-Elites grid indexed by normalized evaluations and evaluation speed, with periodic migration of top programs across islands.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Seed C++ Heuristic<br/>blind or FF"] --> B["Multi-Island & Multi-LLM Evolution<br/>sample parent + island top-3 + API"]
    B --> C["Generate & Compile-Repair Loop<br/>LLM diff mutation + smoke check"]
    C -->|compile/runtime error ≤4 tries| C
    C -->|valid binary| D["Continuous Blended Fitness<br/>100 Autoscale tasks under GBFS"]
    D --> E["2D MAP-Elites Archive<br/>bin by informedness & speed"]
    E -->|periodic migration & next iter| B
```

### Key Designs

**1. Multi-Island & Multi-LLM Evolution: sustaining algorithmic diversity across lineages**

Refining a single lineage greedily risks letting an early local optimum (such as minor tweaks to FF) crowd out fundamentally different heuristic families. The framework fosters diversity at both the population and operator levels. At the population level, it runs three separate islands, each maintaining its own $4 \times 4$ MAP-Elites grid. Parents are sampled round-robin across islands and uniformly within the selected island, while prompts only expose the top three programs from that same island. This isolation lets distinct algorithmic families—such as delete-relaxation heuristics and domain transition graph (DTG) heuristics—develop independently before periodic migration (every 10 iterations per island) shares strong ideas without homogenizing the entire archive.

At the operator level, both generation and repair sample uniformly from an ensemble of three reasoning models (GLM-5.1, Kimi-K2.6, and MiMo-v2.5-pro), so differing model inductive biases inject additional structural variation. The system prompt bundles a complete Scorpion C++ API reference—covering `TaskProxy`, `CausalGraph`, `DTGFactory`, `RelaxationHeuristic`, and `AdaptiveQueue`—instructs the model to place heavy preprocessing in the constructor, clarifies that admissibility is unnecessary under GBFS, and enforces `SEARCH/REPLACE` diffs for iterative refinement.

**2. Generate & Compile-Repair Loop: overcoming scarce C++ planner API coverage**

Because Scorpion's internal C++ heuristic API is largely absent from public pretraining corpora, even strong reasoning models frequently emit non-compiling code on their first attempt. Before committing compute to the 100-task training benchmark, every candidate passes through a lightweight gate that compiles the plugin and executes it on a minimal planning instance. Whenever compilation or execution fails, the framework swaps in a dedicated repair prompt containing the broken program and compiler diagnostics, allowing up to four repair iterations.

This fast feedback loop keeps exploration productive: across all runs, 79.1% of generated heuristics compile and run on the first try, another 13.3% recover after a single repair, and only 2.5% exhaust the four-attempt budget.

**3. Continuous Blended Fitness: smoothing the flat gradient of binary coverage**

Standard planning benchmarks evaluate coverage (number of solved tasks), but binary coverage provides a coarse evolutionary signal where incremental improvements in state ordering or speed yield zero fitness gain until a new task crosses the solving threshold. The framework combines binary coverage with the continuous agile score using a weight $\alpha = 0.25$, rewarding both solving more tasks and solving them faster:

$$\mathrm{score}(h) \coloneqq \frac{1}{|P|}\sum_{p \in P}\left(\alpha\,\mathbb{I}[t_h^p \le T_p] + (1-\alpha)\,\mathrm{agile}(t_h^p, T_p)\right)$$

Here $t_h^p$ is the wall-clock time for heuristic $h$ to solve task $p$ under an 8 GB memory limit and a calibrated per-task time limit $T_p = \max(30\,\mathrm{s},\, 1.3\cdot t_{\textsc{ff}}^p)$ anchored to FF's runtime $t_{\textsc{ff}}^p$ (with a 30 s floor to accommodate constructor precomputation and dampen timing noise). The agile term equals $1$ when $t_h^p \le 1\,\mathrm{s}$, decays logarithmically as $1 - \frac{\log(t_h^p)}{\log(T_p)}$ for $1 < t_h^p \le T_p$, and drops to $0$ on timeout. Training instances within each domain are ordered by escalating FF runtime (0.65 s to 147.63 s); if a heuristic fails on a task, the evaluator aborts the remaining harder tasks in that domain to conserve compute for stronger candidates.

**4. 2D MAP-Elites Archive: preserving the informedness–speed tradeoff**

Because highly informed heuristics are typically slower per state than lightweight ones, a scalar fitness pool would discard promising slow prototypes before their speed is optimized. Each island therefore indexes candidates in an adaptive $4 \times 4$ MAP-Elites grid spanning the observed min–max range of two well-defined behavioral features. To prevent exponentially harder instances from dominating raw averages, informedness is measured via per-task evaluation counts normalized by FF (with a failure sentinel of $10\times$ FF evaluations; lower is more informed), while speed is measured as average evaluations per wall-clock second (with $0$ on failure):

$$\mathrm{evals}(h) = \frac{1}{|P|}\sum_{p \in P} \begin{cases} e_h^p / e_{\textsc{ff}}^p & t_h^p \le T_p \\ 10 & t_h^p > T_p \end{cases}, \qquad \mathrm{speed}(h) = \frac{1}{|P|}\sum_{p \in P} \begin{cases} e_h^p / t_h^p & t_h^p \le T_p \\ 0 & t_h^p > T_p \end{cases}$$

This archive yields distinct algorithmic families along the frontier. Four highlighted heuristics illustrate the range: `evolved-blind-medium-2` rediscovers an FF-style delete-relaxed heuristic from a `blind` seed, augmenting it with a multi-action variable conflict penalty (doubled for goal variables), a capped unachieved-goal penalty $\min(h_{\text{add}}(g), h_{\text{FF}})$, and an $O(1)$ generation-counter reset; `evolved-ff-none-3` preserves exact FF values while accelerating computation via early-exit forward exploration once all goals are reached and a side-list reset over used operators; and `evolved-blind-none-3` and `evolved-blind-medium-conf` abandon delete relaxation altogether, precomputing backward Dijkstra distances on goal-variable DTGs (with iterative cross-variable precondition refinement and causal-graph predecessor weighting) to evaluate states via pure table lookups at up to ~500K evaluations/second.

### Loss & Training
Evolution uses 100 training problems (10 domains $\times$ 10 instances) drawn from the Autoscale benchmark (`tpp`, `barman`, `freecell`, `gripper`, `hiking`, `snake`, `sokoban`, `termes`, `tidybot`, `transport`). Each evolutionary run executes 320 iterations on 16 CPU cores of an Intel Xeon Gold 6130 (2.1 GHz) node, sweeping two axes with three runs per configuration: seed heuristic (`blind` vs. `FF`) and LLM reasoning effort (`none`, `low`, `medium`, with per-call timeouts of 300 s, 600 s, and 900 s). Average OpenRouter API cost per full run is approximately $16 (`none`), $24 (`low`), and $33 (`medium`).

## Key Experimental Results

### Main Results
Evaluation is conducted on the held-out 2023 IPC Learning Track across 8 domains disjoint from training (`blocksworld`, `childsnack`, `ferry`, `floortile`, `miconic`, `rovers`, `satellite`, `spanner`; `sokoban` and `transport` are excluded to prevent overlap), totaling $8 \times 90 = 720$ tasks under the standard IPC budget (30 min, 8 GB RAM) with GBFS against 19 domain-independent baselines in Scorpion.

| Heuristic | Family | Solved (/ 720) | OOT | OOM | T-OOM | Note |
|-----------|--------|----------------|-----|-----|-------|------|
| **evolved-blind-medium-2** | **Evolved (Ours)** | **368** | 294 | 10 | 48 | Best overall coverage & runtime; FF-variant from `blind` seed |
| **evolved-ff-none-3** | **Evolved (Ours)** | **352** | 309 | 9 | 50 | Speed-optimized exact FF from `FF` seed; tied 2nd |
| `add` | Relaxation (Prev. SOTA) | 352 | 314 | 4 | 50 | Strongest hand-engineered baseline |
| `ff` | Relaxation | 350 | 318 | 3 | 49 | Classic delete-relaxation baseline |
| `cg` | Causal Graph | 349 | 301 | 20 | 50 | Causal graph heuristic baseline |
| `pdbs` | Abstractions | 348 | 74 | 243 | 48 | Plus 7 other failures |
| `goalcount` | Simple Baseline | 334 | 2 | 336 | 48 | Very fast, memory-bound |
| `cart-abs` | Abstractions | 334 | 92 | 248 | 46 | Cartesian abstractions baseline |
| **evolved-blind-none-3** | **Evolved (Ours)** | **333** | 3 | 335 | 49 | High-speed DTG + CG lookup heuristic |
| `cea` | Relaxation | 331 | 325 | 15 | 49 | Context-enhanced additive baseline |
| `lm-scp` | Landmarks | 325 | 335 | 12 | 48 | Saturated cost partitioning landmarks |
| **evolved-blind-medium-conf** | **Evolved (Ours)** | **306** | 7 | 358 | 49 | Highest training score (0.64); very fast on solved tasks |
| `blind` | Simple Baseline | 116 | 8 | 550 | 46 | Uninformed seed baseline |

### Ablation Study
The table below summarizes compile-repair reliability across reasoning effort levels (3 runs per seed $\times$ reasoning configuration, 18 main runs total).

| Reasoning Effort | No Repair | 1 Repair | 2–4 Repairs | Failed (>4) | Note |
|------------------|-----------|----------|-------------|-------------|------|
| `none` | 1,303 (73.0%) | 266 | 142 | 75 (4.2%) | Lowest first-try compile rate, similar non-zero score distribution |
| `low` | 1,247 | 212 | 51 | 24 | Lower total calls due to ~10% reasoning timeouts before emitting code |
| `medium` | 1,411 (83.4%) | 189 | 69 | 22 (1.3%) | +10.4 pp first-try compile rate; failure rate drops to 1.3% |
| **Total** | **3,961 (79.1%)** | **667 (13.3%)** | **262 (5.2%)** | **121 (2.5%)** | Most candidates compile immediately or within one repair |

Across seeds, the 9 `blind`-seeded runs reach training scores of 0.528–0.606 versus 0.543–0.586 for the 9 `FF`-seeded runs, with 3 of 9 `blind` runs surpassing every `FF` run. Across models in the ensemble, all three contribute comparably to final-best lineages: MiMo-v2.5-pro (2,109 calls, 584 improvements, 36 in final-best lineages, $0.0415/call), GLM-5.1 (2,723 calls, 691 improvements, 36 in best, $0.0636/call), and Kimi-K2.6 (2,150 calls, 599 improvements, 31 in best, $0.0824/call).

### Key Findings
- **Minimal seeding beats strong seeding**: Starting from `blind` exhibits higher variance than starting from `FF` but achieves a higher ceiling and greater diversity. Strikingly, the top-performing `evolved-blind-medium-2` is itself an FF variant rediscovered from scratch, showing that evolving toward FF through diverse intermediate inspirations outperforms locally refining FF directly.
- **Reasoning effort improves reliability more than peak quality**: Raising reasoning effort from `none` to `medium` sharply cuts zero-scoring compilation/runtime failures, yet leaves the score distribution of working programs largely unchanged.
- **Pareto frontier coverage and two failure regimes**: Across the 203 test tasks solved by all qualifying heuristics (normalized to FF and aggregated via geometric mean), the evolved suite spans the entire informedness–speed Pareto frontier of hand-engineered baselines. Jaccard similarity clustering further separates heuristics into two primary regimes: time-bound relaxation heuristics (e.g., `evolved-blind-medium-2`, 294 OOT vs. 10 OOM) and memory-bound ultra-fast lookup heuristics (e.g., `evolved-blind-none-3`, 3 OOT vs. 335 OOM).

## Highlights & Insights
- **Deterministic white-box C++ artifacts instead of online LLM inference**: The evolved heuristics run purely on CPU with zero hallucination risk, drop directly into Scorpion/Fast Downward, and inherit the soundness and completeness of symbolic search—all discovered at an API cost of $16–$33 per run.
- **The "blank-slate seed" advantage in evolutionary coding**: Seeding with a strong baseline (`FF`) anchors the LLM toward safe, value-preserving micro-optimizations (`evolved-ff-none-3`), whereas seeding with `blind` inside a MAP-Elites grid unlocks novel DTG/CG designs and richer FF augmentations like conflict penalties and $O(1)$ generation-counter resets.
- **Reusable evaluation protocol for algorithm evolution**: Calibrating per-task time budgets to a reference solver ($T_p$), aborting harder instances in a domain upon failure, and normalizing MAP-Elites feature axes against the baseline transfer cleanly to evolving heuristics for SAT solvers, combinatorial optimization, or compiler passes.

## Limitations & Future Work
- **Restricted planning fragment and search setting**: Experiments cover only typed STRIPS with negation and action costs under GBFS, leaving ADL, numeric, and temporal planning to future work. Moreover, GBFS disadvantages admissible baselines built for optimal search (e.g., LM-cut, merge-and-shrink), and the evolved heuristics lack admissibility guarantees for cost-optimal planning.
- **Statistical power and cloud-model reproducibility**: API and cluster budgets limited each configuration to three runs, and reliance on cloud-hosted LLMs introduces potential drift from provider updates; additionally, a mid-experiment API credit exhaustion shifted some late `medium`/`low` iterations onto more heavily loaded compute nodes, slightly depressing late agile scores.
- **Future directions**: Extending evolution to multi-heuristic portfolios, preferred-operator generation, or search algorithms themselves—and adding admissibility verification or cost-partitioning constraints for optimal planning—are natural next steps.

## Related Work & Insights
- **vs LLM-as-Planner & Domain-Specific LLM Heuristics (Corrêa et al. 2025; Tuisov et al. 2025)**: Prior work either queries LLMs at solve time without formal guarantees or synthesizes Python heuristics tailored to a single domain; this work evolves drop-in domain-independent C++ heuristics that generalize across eight unseen IPC domains and beat hand-crafted SOTA.
- **vs Generalized Planning Evolution (GenePlan, Murray et al. 2026)**: GenePlan evolves Python functions that emit plans directly without search, which is fast when simple strategies exist but cannot handle complex domains lacking compact policies; keeping the symbolic search loop preserves broad applicability and completeness.
- **vs Learned Neural Heuristics (Chen et al. 2024; Fritzsche et al. 2026)**: Neural heuristics are black-box, typically require GPUs at inference, and rarely generalize across domains; the evolved C++ heuristics run on CPU and produce interpretable ideas (such as variable conflict penalties and CG-weighted DTG distances) that can inform human heuristic design.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ First demonstration that LLM-driven evolutionary search can discover domain-independent symbolic planning heuristics surpassing hand-engineered SOTA, accompanied by the counterintuitive blind-seed finding.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Rigorous held-out evaluation on 720 disjoint IPC tasks against 19 diverse baselines plus the first informedness–speed Pareto benchmark, tempered by 3 runs per setting and restriction to GBFS/STRIPS.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear framing, concise pseudocode paired with full C++ source in the appendix, and transparent reporting of experimental artifacts (token-budget truncation and API-credit node shifts).
- Value: ⭐⭐⭐⭐⭐ Delivers drop-in, CPU-native C++ heuristics at low API cost ($16–$33/run) and establishes a practical blueprint for evolving core algorithmic components with LLMs.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] From Assistant to Independent Developer — Are GPTs Ready for Software Development?](../../ICLR2026/code_intelligence/from_assistant_to_independent_developer_are_gpts_ready_for_software_development.md)
- [\[NeurIPS 2026\] P$^{3}$: Joint Program-and-Proof Planning for Verified Code Generation](../../NeurIPS2026/code_intelligence/p3_joint_program-and-proof_planning_for_verified_code_generation.md)
- [\[ACL 2026\] KoCo-Bench: Can Large Language Models Leverage Domain Knowledge in Software Development?](../../ACL2026/code_intelligence/koco-bench_can_large_language_models_leverage_domain_knowledge_in_software_devel.md)
- [\[ICLR 2026\] InnoGym: Benchmarking the Innovation Potential of AI Agents](../../ICLR2026/code_intelligence/innogym_benchmarking_the_innovation_potential_of_ai_agents.md)
- [\[ICLR 2026\] RPG: A Repository Planning Graph for Unified and Scalable Codebase Generation](../../ICLR2026/code_intelligence/rpg_a_repository_planning_graph_for_unified_and_scalable_codebase_generation.md)

</div>

<!-- RELATED:END -->
