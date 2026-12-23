---
date: 2026-10-29
content_hash: 7c0543e4b84ee2a2
description: '[NeurIPS 2026][LLM Agent][Software Engineering Agents] Addressing the
  flaw of binary pass/fail evaluation in software engineering agents, this paper introduces
  AgentLens and the AgentLens-Bench dataset, utilizing Prefix Tree Acceptors to merge
  diverse correct solution spaces and context-aware intent labeling to reveal that
  10.7% of passing trajectories are brittle "Lucky Passes" driven by trial-and-error
  and missing verification.'
tags:
- NeurIPS 2026
- LLM Agent
- Software Engineering Agents
- Process-Level Evaluation
- Lucky Pass
- Prefix Tree Acceptor
- Intent-Stage Labeling
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_agent/agentlens_revealing_the_lucky_pass_problem_in_swe_agent_evaluation/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_agent/agentlens_revealing_the_lucky_pass_problem_in_swe_agent_evaluation/) for clean math rendering, diagrams, and cross-venue search.

# AgentLens: Revealing The Lucky Pass Problem in SWE-Agent Evaluation

**Conference**: NeurIPS 2026  
**arXiv**: [2605.12925](https://arxiv.org/abs/2605.12925)  
**OpenReview**: [https://openreview.net/forum?id=uHjkDW1QfY](https://openreview.net/forum?id=uHjkDW1QfY)  
**Area**: LLM Agent  
**Keywords**: Software Engineering Agents, Process-Level Evaluation, Lucky Pass, Prefix Tree Acceptor, Intent-Stage Labeling  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_agent/agentlens_revealing_the_lucky_pass_problem_in_swe_agent_evaluation/](https://en.papernotes.org/NeurIPS2026/llm_agent/agentlens_revealing_the_lucky_pass_problem_in_swe_agent_evaluation/)  

## TL;DR
Addressing the flaw of binary pass/fail evaluation in software engineering agents, this paper introduces AgentLens and the AgentLens-Bench dataset, utilizing Prefix Tree Acceptors to merge diverse correct solution spaces and context-aware intent labeling to reveal that 10.7% of passing trajectories are brittle "Lucky Passes" driven by trial-and-error and missing verification.

## Background & Motivation
Software engineering (SWE) agents have advanced rapidly from simple automated prototypes to sophisticated systems capable of autonomously resolving real-world GitHub issues end-to-end. Benchmark-defining systems such as SWE-agent, OpenHands, AutoCodeRover, Agentless, and Devin navigate complex codebases, edit source files, and execute test suites without human intervention. However, the dominant standard for evaluating these autonomous systems, established by benchmarks like SWE-bench, relies almost exclusively on a binary outcome signal: whether the candidate's final git patch passes the test suite. This outcome-only perspective implicitly treats a principled, minimal, and verified solution as equivalent to a chaotic, trial-and-error process that stumbles upon a working patch through brute force.

This outcome-based conflation creates acute challenges across academic research and production deployment. First, emerging trajectory corpora used for imitation learning and reinforcement learning (such as SWE-Gym, R2E-Gym, and SWE-smith) conventionally filter on test pass rates, treating every successful trace as equally high-quality supervision. Consequently, brittle traces full of regression loops and redundant steps are fed into models as gold demonstrations. Second, real-world deployment safety depends critically on process execution: agents that succeed through repeated blind retries become prohibitively risky and expensive when operating on large enterprise repositories with costly test suites or irreversible actions. Furthermore, as frontier foundation models begin to converge on overall benchmark pass rates, binary scoring fails to expose behavioral divergence in problem-solving methodology.

To bridge this fundamental gap, this work argues that evaluating SWE agents requires looking beyond whether the final patch resolved the issue to examining how the agent navigated the entire solution space. **The core idea is to parse agent execution traces via context-sensitive intent labeling and merge multiple passing solutions into a Prefix Tree Acceptor (PTA) reference space, scoring trajectory process quality across structural alignment, set coverage, workflow coherence, and temporal profiling to expose and dissect the "Lucky Pass" phenomenon.**

## Method

### Overall Architecture
The AgentLens framework provides an automated, deterministic post-hoc evaluation pipeline that transforms unstructured agent logs into standardized cognitive phase sequences and evaluates them against task-level reference spaces. The overall process consists of four stages: first, a log parser extracts structured states (capturing tool names, target files, line ranges, content hashes, and positions) and classifies each state into one of four cognitive phases—Exploration (E), Implementation (I), Verification (V), or Orchestration (O)—using a context-aware priority cascade. Second, for each task with $k \ge 2$ known passing trajectories, a state equivalence engine detects functional correspondences across heterogeneous tools to merge traces into a task-level Prefix Tree Acceptor (PTA) directed acyclic graph. Third, candidate trajectories are evaluated against the task PTA across four complementary dimensions: structural alignment, set coverage, workflow coherence, and temporal profile similarity. Finally, AgentLens computes a composite quality score (0–100), stratifies trajectories into discrete quality tiers, and outputs step-level diagnostic reports localizing behavioral waste.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Raw Execution Traces<br/>Tool calls and environment responses"] --> B["Context-Sensitive Intent-Stage Labeling<br/>Classify into E / I / V / O state sequence"]
    B --> C["PTA-Based Reference Construction<br/>Merge passing traces into task-level DAG"]
    C --> D["Four-Dimensional Quality Scoring<br/>Structural + Coverage + Coherence + Temporal"]
    D --> E["Quality Tiering & Waste Attribution<br/>Output Ideal/Solid/Lucky & diagnostics"]
```

### Key Designs

**1. Context-Sensitive Intent-Stage Labeling: Resolving Terminal Command Ambiguities**

Mapping raw tool invocations to cognitive phases cannot rely on tool identity alone. For instance, executing a file read on a test file (`read_file(test_api.py)`) is purely exploratory (E) prior to modifying any code, but serves as verification (V) when performed after a patch has been applied to inspect the test expectations against the modification. Similarly, command-line operations present acute ambiguity: running `grep` or `cat` in a bash terminal represents repository exploration (E) even after code changes, whereas running `pytest` is verification (V). Naive mapping collapses 70%–80% of all agent states into a single generic terminal execution bucket, eliminating temporal signal fidelity.

AgentLens resolves this via a deterministic, rule-based cascade with seven priority levels. Rules 1–4 assign fixed stages based on explicit tool categories (search commands map to E, testing utilities to V, code edit tools to I, and planning steps to O). Rules 5–7 introduce history-dependent state tracking. Crucially, Rule 5 mandates that file-inspection commands (`grep`, `cat`, `ls`, `git log`, `find`) remain labeled as Exploration regardless of trajectory timing, as they gather static codebase knowledge rather than verifying patch correctness. Meanwhile, general file reads and edits are dynamically re-labeled as Verification if the target file was previously modified or represents an existing test suite. In an inter-annotator agreement study across five human software engineers and two LLM annotators, this labeling heuristic achieved Fleiss' $\kappa = 0.933$ with 96.0% raw agreement.

**2. PTA-Based Reference Construction: Modeling Diverse Valid Solution Spaces**

Comparing candidate trajectories to a single gold-standard trace is inherently flawed in software engineering: distinct developers or agents can solve the same issue through completely different, equally valid sequences of file edits and inspection steps. Rigidly penalizing deviations from a single exemplar punishes valid strategic variation. AgentLens constructs a task-level Prefix Tree Acceptor (PTA) from $k \ge 2$ passing solutions for the same task. Common early exploration prefixes merge into unified nodes, while divergent yet successful implementation strategies form distinct graph branches. Every root-to-leaf path through the resulting directed acyclic graph (DAG) represents a verified, known-good solution.

To merge trajectories across different model backends and tool conventions, AgentLens deploys a hierarchical state equivalence cascade. States match based on: (1) exact MD5 content hash match (confidence 1.0); (2) Tree-sitter AST scope matching at the function, class, or module level (confidence 0.90); (3) line-range overlap $\ge 30\%$ within the same file (confidence 0.80–0.95); and (4) semantic grouping of terminal commands with Jaccard token similarity $> 0.5$ (e.g., treating `grep` and `rg` searching for identical patterns as equivalent, confidence 0.70–0.85). This allows the PTA to represent a principled, multi-path ground-truth reference space.

**3. Four-Dimensional Quality Scoring: Fusing Structural Alignment with Behavioral Coherence**

Given a candidate trajectory $\tau_c$ and the task PTA reference $\mathcal{G}$, AgentLens evaluates process quality across four complementary dimensions:
1. Structural Alignment ($\Phi_{\mathrm{struct}}$): Computes the harmonic mean (F1 score) of ordered recall via greedy forward scan against the best-matching PTA path and unordered precision via maximum bipartite matching, penalizing disordered state visitation.
2. Set Coverage ($\Phi_{\mathrm{cov}}$): Measures the fraction of unique PTA states matched by the candidate across all valid solution branches via bipartite matching without ordering constraints.
3. Trajectory Coherence ($\Phi_{\mathrm{coh}}$): Analyzes phase transitions by rewarding forward progress pivots ($E \to I$, $I \to V$) and orchestration confirmations while heavily penalizing regression backtracks ($V \to E$, $I \to E$) and blind retries ($r$ identical repeat edits):
$$\Phi_{\mathrm{coh}}(\tau) = \frac{|\mathrm{pivots}| + |\mathrm{confirms}|}{|\mathrm{pivots}| + |\mathrm{confirms}| + |\mathrm{backtracks}| + \epsilon} \times \left(1 - \frac{r}{|T|}\right)$$
where $|T|$ is the total number of transitions and $r$ is the count of blind retries.
4. Temporal Profile Similarity ($\Phi_{\mathrm{temp}}$): Splits the trajectory into early, middle, and late segments, computing the Laplace-smoothed ($\alpha=0.01$) stage distribution in each segment and measuring the average Jensen-Shannon divergence against the PTA:
$$\Phi_{\mathrm{temp}}(\tau_c, \mathcal{G}) = 1 - \frac{1}{3}\sum_{k=1}^3 \mathrm{JSD}\left(P_{\tau_c}^{(k)} \,\|\, P_{\mathcal{G}}^{(k)}\right)$$

The final 0–100 composite score is calibrated via grid search on an independent pilot set:
$$f(\tau_c, \mathcal{G}) = 0.20 \cdot \Phi_{\mathrm{struct}} + 0.15 \cdot \Phi_{\mathrm{cov}} + 0.30 \cdot (100 \cdot \Phi_{\mathrm{coh}}) + 0.35 \cdot (100 \cdot \Phi_{\mathrm{temp}})$$
Behavioral signals account for 65% of the total weight, ensuring that agents relying on chaotic trial-and-error do not achieve high quality scores through incidental state overlap.

**4. Quality Tiering & Waste Attribution: Granular Inefficiency Diagnostics**

AgentLens categorizes passing trajectories into three fixed quality tiers based on calibrated score thresholds: Ideal ($\ge 70$, representing direct, principled solutions), Solid ($47 \le \text{score} < 70$, representing sound but imperfect executions), and Lucky ($< 47$, representing weak processes that pass accidentally). Failing trajectories are categorized as Partial-fail ($\ge 47$, structurally close to success) or Off-track ($< 47$). Furthermore, AgentLens performs step-level waste attribution across five categories: regression loops, blind retries, redundant steps, unnecessary exploration, and cyclic patterns. Each waste pattern is assigned exact step indices, tool accountability, and estimated token costs.

## Key Experimental Results

### Main Results
The primary evaluation in AgentLens-Bench covers 1,815 OpenHands trajectories across 47 PTA-eligible tasks from SWE-bench Verified, evaluating eight frontier model backends (1,136 passing and 679 failing runs). As shown in Table 1, ranking models by process quality score (QS Rank) completely reshuffles the benchmark leaderboard compared to raw pass-rate rankings (PR Rank).

| Model | Pass% | PR Rank | Quality Score (QS) | QS Rank | Lucky% |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Claude Sonnet 4.5 | 86.8% | 2 | **67.4** | **1** | 1.0% |
| Claude Opus 4.5 | **87.9%** | **1** | 66.2 | 2 | **0.5%** |
| GPT-4o | 34.9% | 8 | 63.4 | 3 | 4.1% |
| Gemini 2.5 Pro | 42.9% | 7 | 59.2 | 4 | 7.6% |
| GPT-5.3-Codex | 45.9% | 6 | 58.3 | 5 | 15.3% |
| Claude Opus 4.6 | 77.3% | 3 | 56.7 | 6 | 18.7% |
| GPT-5.2-Codex | 64.6% | 4 | 56.1 | 7 | 19.4% |
| GPT-4.1 | 59.9% | 5 | 54.7 | 8 | 23.2% |

Across the 1,136 passing trajectories, 122 (10.7%) are classified as Lucky Passes. AgentLens decomposes these weak successes into five distinct categories:

| Lucky Category | $n$ | % | Discriminating Signal | Primary Mechanism |
| :--- | :--- | :--- | :--- | :--- |
| C1: Minimal & Unverified | 19 | 15.6% | Short ($\le 8$ steps), zero V stage | Overconfidence, skips testing |
| C2: Brute-Force Convergence | 42 | **34.4%** | High waste, low coherence | Lack of planning, chaotic retry |
| C3: Incomplete Implementation | 41 | **33.6%** | Partial fix, low PTA coverage | Test suite gaps in benchmarks |
| C4: Excessive Exploration | 5 | 4.1% | Extremely long, unfocused | Missing loop termination |
| C5: Divergent-but-Valid | 15 | 12.3% | Alternative strategy, low alignment | Multi-solution space in tasks |

### Ablation Study
Ablation experiments conducted on the holdout calibration set (278 trajectories across 10 tasks) demonstrate that every scoring dimension contributes critically to pass/fail discrimination (measured by AUROC and Kolmogorov–Smirnov $p$-value):

| Configuration / Signal | AUROC | Drop | Weight | KS $p$-value | Note |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Combined Score (Full)** | **0.766** | — | 1.00 | **0.0017** | Only configuration achieving $p < 0.05$ |
| w/o Temporal Profile ($\Phi_{\mathrm{temp}}$) | 0.729 | -0.037 | 0.35 | 0.3650 | Largest individual degradation |
| w/o Workflow Coherence ($\Phi_{\mathrm{coh}}$) | 0.735 | -0.031 | 0.30 | 0.6030 | Fails to penalize thrashing & retries |
| w/o Set Coverage ($\Phi_{\mathrm{cov}}$) | 0.742 | -0.024 | 0.15 | 0.6030 | Loses broad solution-space check |
| w/o Structural Alignment ($\Phi_{\mathrm{struct}}$) | 0.750 | -0.016 | 0.20 | 0.1960 | Loses ordered sequence recall |

### Key Findings
- **High Prevalence of Lucky Passes**: Over one-tenth (10.7%) of all benchmark-passing trajectories achieve success through brittle, low-quality processes, with model-level Lucky rates spanning a 46-fold range from 0.5% (Opus 4.5) to 23.2% (GPT-4.1).
- **Model Behavioral Signatures**: Chi-square analysis shows a strong correlation between models and Lucky categories ($\chi^2(28) = 102.47, p < 0.0001$). Opus 4.6 accounts for 89.5% of C1 (Minimal & Unverified) cases due to systemic overconfidence; GPT-4.1 dominates C2 (Brute-Force) and all C4 (Excessive Exploration) cases; Codex variants disproportionately produce C3 (Incomplete Implementation) fixes.
- **Leaderboard Rank Inversions**: Process quality diverges from binary pass rates across all eight evaluated models. GPT-4o climbs 5 spots (from 8th in pass rate to 3rd in quality score), reflecting disciplined, well-verified solutions on the tasks it solves. Conversely, Opus 4.6 drops from 3rd to 6th due to its frequent omission of verification.
- **Blind Retry Waste Amplification**: When blind retries occur in Lucky trajectories, they waste an average of 11.4 steps per incident—a 4.2-fold explosion compared to 2.7 steps in Ideal trajectories.

## Highlights & Insights
- **Process-Aware Curation for Agent Training**: Provides an automated, deterministic filter for training corpora (e.g., SWE-Gym), preventing reinforcement learning and SFT pipelines from distilling chaotic trial-and-error behaviors into next-generation models.
- **Multi-Branch Graph Representations**: Overcomes the rigidity of single-reference sequence alignment by fusing multiple valid solutions into a DAG, elegantly handling legitimate strategic diversity in programming tasks.
- **Contextual State Inversion**: Demonstrates that tracking trajectory history (such as post-edit file state) is essential to resolving tool semantics, achieving human-level annotation consistency ($\kappa=0.933$) without incurring LLM inference overhead.

## Limitations & Future Work
- **Scaffold Dependency**: Evaluation is presently centered on OpenHands trajectories on SWE-bench Verified. While ATIF adapters enable cross-framework ingestion, idiosyncratic tool spaces still require bespoke parsing wrappers.
- **Cold-Start Constraint for Hard Tasks**: Constructing a reference PTA requires at least two passing trajectories, precluding automated evaluation on ultra-difficult benchmark tasks where zero or only one model succeeds.
- **Future Directions**: Adapting AgentLens's lightweight scoring formulation into an online Process Reward Model (PRM) to guide beam search, provide step-level RL credit assignment, and trigger early termination during agent inference.

## Related Work & Insights
- **vs. SWE-bench & SWE-bench Verified**: SWE-bench provides a coarse binary outcome signal based on isolated test execution. AgentLens preserves this outcome while adding fine-grained behavioral diagnostics, structural alignment, and waste attribution.
- **vs. Graphectory**: While Graphectory also models execution traces as graphs, it lacks task-level ground-truth space alignment and does not provide automated attribution for domain-specific waste patterns like blind retries.
- **vs. Process Reward Models (e.g., SWE-RM, Agent-as-a-Judge)**: Existing PRMs rely on expensive LLM-as-a-judge prompts or trained neural reward networks prone to reward hacking. AgentLens is completely deterministic, fast, interpretable, and requires zero LLM API calls during scoring.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Formulates the Lucky Pass problem and introduces PTA-based multi-solution reference modeling for SWE agents.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorous evaluation across 8 frontier LLMs, 2,614 traces, 7 annotators, and extensive ablation checks.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear framing, mathematically rigorous formulations, and rich empirical case studies.
- Value: ⭐⭐⭐⭐⭐ Highly impactful for agent benchmarking, synthetic data curation, and safe deployment auditing.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Agent Security is a Systems Problem](agent_security_is_a_systems_problem.md)
- [\[NeurIPS 2026\] General Agent Evaluation](general_agent_evaluation.md)
- [\[NeurIPS 2026\] PACE: A Proxy for Agentic Capability Evaluation](pace_a_proxy_for_agentic_capability_evaluation.md)
- [\[NeurIPS 2026\] CLAW-Eval: Towards Trustworthy Evaluation of Autonomous Agents](claw_eval_towards_trustworthy_evaluation_of_autonomous_agents.md)
- [\[NeurIPS 2026\] MEME: Multi-entity & Evolving Memory Evaluation](meme_multi_entity_evolving_memory_evaluation.md)

</div>

<!-- RELATED:END -->
