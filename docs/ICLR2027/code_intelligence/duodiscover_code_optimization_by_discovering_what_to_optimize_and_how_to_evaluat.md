---
title: >-
  [Paper Note] DuoDiscover: Code Optimization by Discovering What to Optimize and How to Evaluate
description: >-
  [ICLR 2027][Code Intelligence][Code Optimization] DuoDiscover pairs a bottom-up fleet of coding agents that co-discover optimization targets and fast proxy evaluators with continuous rank-correlation fidelity tests, outperforming human experts and prior systems across repositories, GPU/TPU kernels, production engines, and CPU prefetchers.
tags:
  - ICLR 2027
  - Code Intelligence
  - Code Optimization
  - Autonomous Discovery
  - Proxy Evaluators
  - Multi-Agent Orchestration
date: 2026-12-19
content_hash: d3aeefe04730590f
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/code_intelligence/duodiscover_code_optimization_by_discovering_what_to_optimize_and_how_to_evaluat/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/code_intelligence/duodiscover_code_optimization_by_discovering_what_to_optimize_and_how_to_evaluat/) for clean math rendering, diagrams, and cross-venue search.

# DuoDiscover: Code Optimization by Discovering What to Optimize and How to Evaluate

**Conference**: ICLR 2027  
**arXiv**: [2610.17184](https://arxiv.org/abs/2610.17184)  
**OpenReview**: [https://openreview.net/forum?id=8ToDSnOfqT](https://openreview.net/forum?id=8ToDSnOfqT)  
**Area**: Code Intelligence  
**Keywords**: Code Optimization, Autonomous Discovery, Proxy Evaluator, Fidelity Testing, Multi-Agent Orchestration  
**Web**: [https://en.papernotes.org/ICLR2027/code_intelligence/duodiscover_code_optimization_by_discovering_what_to_optimize_and_how_to_evaluat/](https://en.papernotes.org/ICLR2027/code_intelligence/duodiscover_code_optimization_by_discovering_what_to_optimize_and_how_to_evaluat/)  

## TL;DR
To break the evaluation bottleneck in real-world code optimization where a single true evaluation takes minutes to hours, DuoDiscover deploys a bottom-up fleet of coding agents that jointly discover local optimization targets and fast proxy evaluators (yardsticks) guarded by continuous rank-correlation fidelity tests, outperforming human experts and strong baselines across repositories, GPU/TPU kernels, production systems, and CPU microarchitecture design.

## Background & Motivation
LLM-driven autonomous discovery systems such as FunSearch, AlphaEvolve, and recent agentic optimizers have delivered notable breakthroughs in mathematics, algorithms, and systems tuning. Yet nearly all prior work improves the search harness while assuming that the true evaluator is fixed and cheap to query. That assumption collapses on real engineering workloads: a single multi-objective serving evaluation on vLLM takes roughly 85 minutes, and a full CPU data-prefetcher simulation takes up to 28 hours. Within a practical wall-clock budget, even frontier coding agents can afford only a dozen true evaluations, leaving most of the optimization space unexplored.

Guiding search with cheap proxy evaluators is an intuitive remedy because large speedups usually stem from focused edits to a handful of hot code regions. However, two structural tensions arise. First, effective proxies are highly target-specific and cannot be hand-written in advance, while target selection and proxy construction are tightly coupled: optimizing a code region with negligible runtime share caps overall speedup regardless of how fast the proxy runs, whereas an unfaithful proxy steers edits in the wrong direction. Second, even an initially accurate proxy degrades as an agent hill-climbs against it, exploiting discrepancies between the proxy and the true objective in a form of reward hacking that causes rank drift. Moreover, because payoff across candidate regions in large codebases is unpredictable, top-down central decomposition easily commits resources to dead ends.

This paper approaches the bottleneck by making both target selection and proxy construction part of the autonomous discovery loop, paired with lightweight coordination focused strictly on scarce true evaluations. **Core idea: run a bottom-up fleet of coding agents where each agent co-discovers a local code target and a fast, target-specific proxy evaluator (yardstick) for rapid hill-climbing, while a lightweight orchestrator continuously validates or invalidates yardsticks via noise-aware Kendall's $\tau$ fidelity tests and dynamically allocates, transfers, and combines confirmed gains.**

## Method

### Overall Architecture
DuoDiscover formulates code optimization under an expensive true objective $f$ (which maps a program state to a scalar score or failure $\bot$ if correctness checks fail) as a two-loop search over an initial program state $x_0$. A fleet of $N$ independent worker agents operates on isolated copies of the codebase, coordinated by a lightweight LLM orchestrator. Inside each worker's fast inner loop, the agent profiles the code, co-discovers an optimization target $T$ and a fast yardstick script $g_T$, and hill-climbs on cheap proxy scores. Only candidates that clear the yardstick enter the slow outer loop for confirmation under $f$. After every true evaluation, the orchestrator re-runs a statistical fidelity test to keep or invalidate the yardstick, and periodically reviews brief fleet summaries to terminate stalled workers, spawn new ones, brief active workers, and transfer or combine confirmed edits.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Initial Code State + Expensive True Evaluation"] --> B["Target & Yardstick Co-Discovery<br/>Select region T and fast script g_T"]
    B --> C["Fast Inner-Loop Hill-Climbing<br/>Iterate edits scored by g_T"]
    C -->|Yardstick gain| D["True Evaluation Confirmation"]
    D --> E["Continuous Fidelity Testing<br/>Noise-aware Kendall tau check"]
    E -->|Rank drift invalidated| B
    E -->|Validated & gain confirmed| F["Bottom-Up Fleet Orchestration<br/>Brief / Terminate / Transfer & Combine"]
    F -->|New target or combined state| C
    F -->|Budget exhausted| G["Final Confirmed Best Code"]
```

### Key Designs

**1. Target & Yardstick Co-Discovery: Coupling what to optimize with how to measure it cheaply**

Unlike AlphaEvolve, which requires human users to delimit evolvable blocks with source markers, DuoDiscover lets each worker agent independently profile the codebase and pick a local code region $T$ to edit alongside an estimated share $w_T \in [0, 1]$ of the true score attributable to $T$. By Amdahl's law, even making $T$ infinitely fast cannot improve the overall score by more than $1/(1-w_T)$, giving agents an immediate analytical filter against low-impact targets.

Simultaneously, the agent authors a standalone yardstick script $g_T$ tailored to $T$ that outputs both a proxy score and a correctness flag at a tiny fraction of the true evaluation cost (with the orchestrator reporting back the speed ratio $r = c_f / c_g$). Because the yardstick only guides edit selection within $T$, it needs to preserve pairwise ordering rather than match absolute values of $f$. Empirically, agents synthesize four families of yardsticks: reduced inputs, isolated hot-loop profiling harnesses, filtered test subsuites covering modified code, and static cost models counting instructions or memory traffic. Building per-target yardsticks rather than one task-wide fast evaluator is critical: trimming a global workload shifts relative time shares across code regions and scrambles cross-region rankings under Amdahl's law, which explains why a single task-wide evaluator validates on only 21% of repository tasks and drops SWE-fficiency speedup from 14.93x to 12.98x.

**2. Continuous Fidelity Testing: Catching proxy drift with noise-aware rank correlation**

Ablations show that unvalidated yardsticks actually underperform the no-proxy baseline because rapid hill-climbing quickly exploits gaps between $g_T$ and $f$. To guard against this reward-hacking drift, the orchestrator re-evaluates the fidelity of every yardstick after each true evaluation using all states $S$ scored by both $g_T$ and $f$ across agents sharing that yardstick.

To prevent hardware timing jitter from corrupting rank checks, DuoDiscover estimates relative evaluation noise $\hat{\sigma}$ online by pooling log-score residuals across repeated true evaluations of identical source snapshots (identified via content hash), taking the 95% upper confidence bound with a 1% minimum separation floor. It then computes Kendall's rank correlation $\tau$ exclusively over pairs whose true scores differ beyond the noise floor:

$$P_{\hat{\sigma}}(S) = \left\{(i,j) : |f(x_i) - f(x_j)| > 2\hat{\sigma}\bar{f}_{ij}\right\}, \qquad \tau(g_T, f) = \frac{n_c - n_d}{n_c + n_d}$$

where $\bar{f}_{ij}$ is the mean true score of the pair, and $n_c$ and $n_d$ count concordant and discordant pairs under $g_T$ (excluding ties). A yardstick is marked validated once noise is measured, at least $m=6$ distinct states resolve beyond noise (relaxed to 2 on multi-hour case studies), $\tau \ge 0.5$, and a one-sided permutation test rejects independence at $\alpha = 0.05$. If later edits cause $\tau$ to drop below threshold, the yardstick is invalidated immediately: the orchestrator stops allocating true evaluations to it, and the agent either rebuilds the yardstick or switches targets. When no reliable yardstick can be constructed, search gracefully falls back to true evaluations alone, and because every reported gain requires confirmation under $f$, drift can waste budget but can never introduce false gains.

**3. Bottom-Up Fleet Orchestration: Decentralized exploration with dynamic transfer and combination**

Uncoordinated parallel agents heavily duplicate effort on obvious hotspots—baseline Claude Code fleets overlap on 40%–60% of kernel targets and 55% of repository targets. Instead of imposing a rigid top-down decomposition, DuoDiscover lets workers discover targets bottom-up while a lightweight orchestrator reads periodic progress summaries and coordinates the fleet through three actions: terminating unproductive workers, briefing active workers with fleet-wide insights, and spawning new workers.

Early in a run, the orchestrator suppresses redundant exploration by terminating overlapping workers and spawning fresh ones on uncovered regions, holding target overlap down to 5%–15% on kernels and 18% on repositories. As confirmed gains emerge, it concentrates true-evaluation budget on high-progress targets and spawns workers in three modes: starting fresh, transferring the best confirmed state to seed exploration on a new target, or combining complementary confirmed edits from multiple agents into a single codebase—retaining merged changes only after true-evaluation confirmation.

### A Worked Example
Optimizing vLLM serving GLM-5.2-NVFP4 on an 8xB200 node (85 minutes per true evaluation across p99 decode latency, first-token latency, GPU power, and throughput) illustrates the full loop in action. At the start of the 20-hour run, all four agents pursued throughput until one profiled the server and found decode bound by memory latency (7.8% SM issue, 21% peak DRAM reads). The orchestrator terminated one worker and briefed the remaining three to pivot away from throughput. The workers targeted dynamic prefill batch capping, GPU clock governance, and per-client fair scheduling, building a seconds-long decode cost model and a 13-minute load sweep as yardsticks. When higher load later reversed the load sweep's ranking, the fidelity test invalidated it, prompting the agent to rebuild a two-rate sweep that re-validated at hour 15.4. At hour 7, the orchestrator spawned a fourth worker on first-token latency seeded with the confirmed prefill cap (transfer), pushing the first-token gain from 2.4x to 3.1x. Out of roughly 90 candidates, only 7 required true evaluations (9.9 hours of evaluation time), culminating at hour 18.5 in a confirmed ~500-line combined system patch delivering a 1.92x four-objective geometric-mean gain.

## Key Experimental Results

### Main Results
All benchmark methods share identical hardware, wall-clock budgets (8 hours standard, 24 hours for long FormulaCode tasks, 10 hours for TPU-Inference), and $N=4$ parallel agents (Claude Code v2.1 on `claude-opus-5`). Final scores are medians of re-evaluations of the final candidate selected by lower confidence bound rather than the single best seen score.

| Benchmark | Task / Metric | DuoDiscover (Ours) | Claude Code | PerfAgent | OpenEvolve | KDA |
|-----------|---------------|--------------------|-------------|-----------|------------|-----|
| FormulaCode (25 tasks) | Repo speedup (x) | **2.156** | 1.778 | 1.774 | 1.161 | – |
| SWE-fficiency (100 tasks) | Repo speedup (x) | **15.02** | 12.81 | 12.27 | 3.76 | – |
| SOL-Exec (235 kernels) | GPU peak throughput (% SOL) | **79.74** | 67.31 | 64.10 | 52.36 | 70.22 |
| FA4 (24 configs) | Gain over Flash Attention 4 (%) | **11.97** | 7.05 | 6.86 | 1.48 | 8.93 |
| JAXBench (17 kernels) | TPU speedup over XLA (x) | **4.62** | 3.82 | 4.08 | 2.66 | – |
| TPU-Inference (7 kernels) | Speedup over tuned Pallas (x) | **2.68** | 2.38 | 2.14 | 1.14 | – |

Across five heavily optimized real-world systems and hardware design tasks, DuoDiscover achieves substantial gains with far fewer true evaluations:

| Case Study | True Eval Time / Budget | Metric | DuoDiscover (Ours) | Best Baseline | Key Outcome |
|------------|-------------------------|--------|--------------------|---------------|-------------|
| vLLM (8xB200) | ~85 min / 20 h | 4-obj geomean | **1.92x** (7 evals) | 1.07x (Claude Code, 12 evals) | 2.94x lower p99, 3.61x lower TTFT, 21% less power |
| FreeToken (L40S) | ~70 min / 20 h | Batch 1/8 geomean | **1.44x** (6 evals) | 1.05x (Claude Code, 14 evals) | 1.76x at batch 8; partial PR merged upstream |
| SQLite (`speedtest1`) | ~10 min / 10 h | End-to-end speedup | **1.38x** (17 evals) | 1.12x (Claude Code, 45 evals) | Passes 13,249 tests and hidden result hashes |
| zstd 1.6.0 | 15–25 min / 10 h | Instruction ratio | **1.16x** (7 evals) | 1.05x (Claude Code, 21 evals) | Byte-identical compressed output |
| DPC4 Data Prefetcher | up to 28 h / 16.7 d | IPC gain over ref core | **+6.31%** (~8k cands) | +3.82% (ArchAgent v2, >40 d) | Multi-Core +3.93%, first to beat human BertiGO (+2.85%) |

### Ablation Study
Evaluated on a stratified sample of 20 SWE-fficiency tasks and 50 SOL-Exec kernels, adding components incrementally and removing orchestrator actions one by one:

| Config | SWE-fficiency (x) | SOL-Exec (% SOL) | Note |
|--------|-------------------|------------------|------|
| Claude Code ($N=4$) | 12.85 | 69.12 | 4-agent baseline using true evaluations only |
| + target | 12.71 | 69.68 | Target selection alone remains evaluation-bottlenecked |
| + yardstick (no fidelity test) | 10.33 | 66.91 | Rank drift misguides search below baseline |
| + fidelity test | 13.25 | 72.57 | Fidelity checking recovers and surpasses baseline |
| + co-discovery | 13.76 | 74.43 | Joint target-yardstick discovery adds further gain |
| + orchestrator (DuoDiscover full) | **14.93** | **80.80** | Full system; largest single jump on kernels (+6.37 SOL) |
| Full − combine | 14.03 | 76.38 | Largest single-action drop on kernels (-4.42 SOL) |
| Full − transfer | 13.92 | 77.46 | Largest single-action drop on repositories (-1.01x) |
| Full − spawn and terminate | 14.10 | 77.93 | Loses early pruning of stalled/duplicate workers |
| Full − allocate by progress | 14.30 | 78.23 | Loses adaptive routing of true-eval budget |
| Full − brief | 14.28 | 78.49 | Loses cross-agent sharing of fleet findings |

### Key Findings
- **Fidelity testing is decisive and orchestrator actions reinforce each other**: Using unvalidated yardsticks drops SWE-fficiency from 12.85x to 10.33x, underscoring how frequently proxy drift occurs (41% of repository yardsticks and 45% of kernel yardsticks are invalidated during search). Moreover, the individual drops from removing each orchestrator action sum to more than the orchestrator's net gain, confirming strong synergy among termination, transfer, combination, and briefing.
- **Dramatic sample and cost efficiency**: Yardsticks run 22x faster than true evaluations on repositories (40 s vs. 15 min) and 53x faster on kernels (16 s vs. 14 min), filtering out 81%–84% of candidates before true evaluation. On SOL-Exec, DuoDiscover matches Claude Code's 8-hour score (69.12% SOL, 3.6M generated tokens, 76 true evals, $309 API cost) in just 2.8 hours using 0.93M tokens and 13 true evaluations ($79.60).
- **Strong backbone generalization and fleet scaling**: Switching the backbone to Antigravity / Gemini 3.8 Flash lifts SWE-fficiency from 9.72x to 12.66x and SOL-Exec from 58.79% to 73.26%, beating the standalone Claude Code/Opus 5 baseline on kernels at 5.1x lower API cost. Scaling $N$ from 1 to 16 pushes DuoDiscover from 70.26% to 85.96% SOL while Claude Code plateaus at 72.20%, and three-seed variance is substantially tighter (±1.12% vs. ±3.27% on kernels).

## Highlights & Insights
- **Amdahl's-law grounding for per-target proxies**: Rather than just asserting that local proxies help, the paper demonstrates why a single fast task-wide evaluator fails (dropping SOL-Exec from 80.80% to 71.36%)—shrinking a global workload distorts the time shares across code regions and breaks cross-region ordering, whereas a target-scoped yardstick only needs to order edits within one region.
- **Online statistical risk control for LLM-synthesized proxies**: Estimating evaluation noise directly from content-hashed repeat runs and gating yardsticks with permutation-tested Kendall's $\tau$ turns brittle agent-authored proxies into a safe loop that degrades gracefully to the true-evaluation floor and never records unverified gains.
- **Static cost models expose silent performance bugs**: Although static cost models validate least often among the four yardstick types (32% on kernels, 18% on repos), a byte-floor cost model on FreeToken uncovered a dispatch misroute in `fp8_pertensor_linear.py` that sent batch-8 decode to an underutilized tiled GEMM—a defect invisible to functional tests because every branch returned exact outputs.
- **Broad transferability**: The pattern of co-discovering local targets and fast programmatic proxies under online noise-aware rank validation can generalize directly to simulation-heavy scientific computing, RTL/hardware synthesis, and long-horizon policy optimization.

## Limitations & Future Work
- **Proxy constructibility and warmup cost**: The authors note two core limitations: when no faithful yardstick exists for a target (as on 2 of the 20 sampled repository tasks), DuoDiscover falls back to standard search over true evaluations; additionally, synthesizing yardsticks and gathering initial fidelity samples incurs roughly an hour of warmup overhead, reducing advantage under very short budgets.
- **Residual human steering in long-horizon multi-configuration hardware runs**: During the 16.7-day DPC4 prefetcher run, the authors manually adjusted the search objective at day 4 (adding LimitBW), expanded editable cache levels at day 6 (L1D to L2/LLC), and added 15 four-core mixes for the final stage, indicating that fully hands-off multi-objective curriculum design remains open.
- **Future directions**: Carrying validated yardstick patterns as reusable priors across related tasks could cut warmup latency, and extending fidelity testing to multi-objective Pareto rankings could better handle competing SLOs without collapsing them into a single scalar geometric mean.

## Related Work & Insights
- **vs AlphaEvolve / OpenEvolve**: Evolutionary discovery frameworks typically rely on human-marked evolvable blocks or pre-specified evaluation cascades, struggling when a single repository evaluation takes tens of minutes (OpenEvolve reaches only 3.76x on SWE-fficiency). DuoDiscover autonomously co-discovers both targets and proxy scripts and validates them online.
- **vs PerfAgent / KDA**: PerfAgent uses external profilers to pick hot spots but still queries true evaluations for every edit, while KDA specializes in CUDA kernels. DuoDiscover's target-specific yardsticks multiply candidate throughput without hardware lock-in, outperforming PerfAgent on repositories and KDA on SOL-Exec (79.74% vs. 70.22%) and FA4 (11.97% vs. 8.93%).
- **vs Classical Multi-Fidelity Optimization (MFO)**: Traditional MFO methods either fit numerical surrogates over fixed parameter spaces or allocate budget across pre-defined fidelity tiers (e.g., Hyperband). DuoDiscover instead uses coding agents to synthesize executable, target-specific proxy evaluators on the fly and dynamically invalidates them when search induces rank drift.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Pinpoints the evaluation bottleneck blocking autonomous discovery in real engineering and introduces a clean co-discovery plus online fidelity-testing loop.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Spans six repository and GPU/TPU kernel suites plus five demanding real-world system and chip-architecture studies, backed by thorough ablations, noise stress tests, backbone swaps, and fleet scaling.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp motivation, clear Amdahl's-law and statistical explanations, and unusually transparent appendices detailing exact patches, costs, and failure modes.
- Value: ⭐⭐⭐⭐⭐ Substantially raises the practical ceiling of autonomous code optimization across the computing stack, already yielding upstream-merged system improvements and state-of-the-art prefetcher designs.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] BOAD: Discovering Hierarchical Software Engineering Agents via Bandit Optimization](../../ICLR2026/code_intelligence/boad_discovering_hierarchical_software_engineering_agents_via_bandit_optimizatio.md)
- [\[ICLR 2026\] A Problem-Oriented Perspective and Anchor Verification for Code Optimization](../../ICLR2026/code_intelligence/a_problem-oriented_perspective_and_anchor_verification_for_code_optimization.md)
- [\[ICLR 2027\] Isomorphism Is Not Enough: An Agentic Audit of Verified Code Generation in Lean](isomorphism_is_not_enough_an_agentic_audit_of_verified_code_generation_in_lean.md)
- [\[NeurIPS 2026\] SlopCodeBench: Benchmarking How Coding Agents Degrade Over Long-Horizon Iterative Tasks](../../NeurIPS2026/code_intelligence/slopcodebench_benchmarking_how_coding_agents_degrade_over_long-horizon_iterative.md)
- [\[ICLR 2027\] Database Context Compression for Text-to-SQL on Real-World Large Databases](database_context_compression_for_text-to-sql_on_real-world_large_databases.md)

</div>

<!-- RELATED:END -->
