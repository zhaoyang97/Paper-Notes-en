---
title: >-
  [Paper Note] Automatic Textbook Formalization
description: >-
  [NeurIPS 2026][LLM Agent][autoformalization] This paper introduces a multi-agent autoformalization framework grounded in battle-tested software engineering practices, deploying approximately 30,000 Claude 4.5 Opus agents to fully formalize a 500+ page graduate algebraic combinatorics textbook into a 130K-line Lean 4 codebase in one week, successfully verifying all 340 target theorems and definitions.
tags:
  - "NeurIPS 2026"
  - "LLM Agent"
  - "autoformalization"
  - "interactive theorem proving"
  - "multi-agent collaboration"
  - "Lean 4"
  - "software engineering"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_agent/automatic_textbook_formalization/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_agent/automatic_textbook_formalization/) for clean math rendering, diagrams, and cross-venue search.

# Automatic Textbook Formalization

**Conference**: NeurIPS 2026  
**arXiv**: [2604.03071](https://arxiv.org/abs/2604.03071)  
**OpenReview**: [https://openreview.net/forum?id=dIjnouVokl](https://openreview.net/forum?id=dIjnouVokl)  
**Code**: [https://github.com/facebookresearch/repoprover](https://github.com/facebookresearch/repoprover)  
**Area**: LLM Agent  
**Keywords**: autoformalization, interactive theorem proving, multi-agent collaboration, Lean 4, software engineering  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_agent/automatic_textbook_formalization/](https://en.papernotes.org/NeurIPS2026/llm_agent/automatic_textbook_formalization/)  

## TL;DR
This paper introduces a multi-agent autoformalization framework grounded in battle-tested software engineering practices, deploying approximately 30,000 Claude 4.5 Opus agents to fully formalize a 500+ page graduate algebraic combinatorics textbook into a 130K-line Lean 4 codebase in one week, successfully verifying all 340 target theorems and definitions.

## Background & Motivation
Modern mathematical research faces an escalating refereeing and replication crisis. Under existing academic constraints and soaring technical complexity, journal referees can rarely verify every proof step in granular detail; instead, they often rely on intuition to determine whether the presented methods are sufficiently robust to support the main claims. As Fields medalist Vladimir Voevodsky and mathematician Kevin Buzzard pointed out, even widely celebrated results by esteemed authors are not immune to undetected logical fallacies or fundamentally flawed statements. Interactive theorem provers such as Lean 4 offer a definitive long-term solution by shrinking the trust base to a compact, rigorously validated kernel alongside a few dozen manually reviewed definitions. However, foundational mathematical libraries like Mathlib (spanning ~2.2M lines of code) have required years of intensive human labor, and their annual growth has plateaued to a linear trajectory, highlighting the limits of purely human-driven efforts.

While artificial intelligence holds promise for accelerating formalization, existing autoformalization systems face clear generational bottlenecks. First-generation systems rely on bespoke models fine-tuned on standalone competition problems (such as IMO or Putnam tasks), lacking repository-level engineering skills and cross-file dependency handling. Second-generation systems employ generalist LLMs as single-agent coding assistants (e.g., using Claude Code to formalize introductory topology chapters), but they suffer from severe context window limits and sequential execution latency, making it impossible to tackle full-length graduate textbooks within practical wall-clock time.

Scaling autoformalization to complete textbooks requires transitioning to multi-agent architectures, where the central challenge is the coordination problem: how to orchestrate a vast swarm of agents concurrently modifying a shared codebase without collapsing into code duplication, semantic drift, and deadlock. This paper approaches mathematical formalization as an industrial software engineering problem, directly adopting time-tested distributed development practices. **Core idea: formulate long-form mathematical textbook formalization as a multi-agent software engineering task governed by trunk-based Git workflows and a file-system issue tracker, achieving fearless concurrency and fully automated theorem verification through modular sketching, proving, dual-blind code reviews, and global repository maintenance.**

## Method

### Overall Architecture
Rather than implementing complex centralized Python orchestrators or bespoke messaging layers, the proposed framework utilizes the Git repository and local filesystem as a universal communication bus and state board. The autoformalization lifecycle is partitioned into standard software engineering phases: sketching formal specifications, proving individual theorems, conducting dual-blind reviews, and orchestrating continuous repository maintenance.

Hundreds of agents operate concurrently within isolated, lightweight Git worktrees, submitting short-lived feature branches as Pull Requests (PRs) targeted at the main trunk. Each PR must cleanly merge into main, pass automated compilation builds, and receive approvals from two independent reviewer agents (evaluating mathematical semantic fidelity and software engineering conventions, respectively) before being enqueued for trunk integration.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input: Textbook LaTeX Source<br/>500+ Pages Algebraic Combinatorics"] --> B["Sketcher Agents: Specification Extraction<br/>Formalize definitions & targets with sorry"]
    B --> C["Issue Tracker: File-System Board<br/>UUID-based task dispatch & blocker logging"]
    C --> D["Prover Agents: Short-Lived Feature Branches<br/>Fill formal proofs in isolated Git worktrees"]
    D --> E["Dual-Blind Reviewer Agents: Quality Gates<br/>Math fidelity + software engineering norms"]
    E -->|Rejection / Build Failure| D
    E -->|Approval| F["Merge Queue & Integration Build<br/>Automated trunk-based branch merging"]
    F --> G["Multi-Dimensional Maintenance Agents<br/>Global deduplication, refactoring & triage"]
    G -->|Update issue states / Propose refactor PRs| C
    F --> H["Final Output: Standalone Lean 4 Codebase<br/>130K lines of code, 340 targets proved"]
```

### Key Designs

**1. Fearless Concurrency via Trunk-Based Development and Lightweight Worktrees**

Large-scale agent collaboration frequently suffers from code thrashing and lock contention. The framework adopts agile trunk-based development, requiring all agents to branch off the latest main commit on short-lived feature branches. Execution relies on Git worktrees, where each agent receives a lightweight isolated working copy while sharing read-only Mathlib build artifacts across the node cluster. Agents are granted an allowlist of Git commands (e.g., `git status`, `diff`, `commit`, `rebase`), strictly preventing unauthorized mutations to the main branch. By restricting PR granularity to small, atomic diffs (averaging ~100 lines), the system substantially minimizes merge conflict probability, allowing dozens of agents to commit concurrently without mutual interference.

**2. Decoupled Dual-Blind Mathematical and Engineering Code Reviews**

To prevent subtle autoformalization failure modes—such as replacing intricate mathematical constructions with identity placeholders or introducing contradictory axioms—every PR is evaluated by two independent reviewer agents. The Math Reviewer assesses whether Lean statements and definitions strictly match the mathematical semantics of the LaTeX source, prohibiting hypothesis relaxation or goal shifting. Concurrently, the Engineering Reviewer inspects code style, naming conventions, API design, documentation completeness, and compatibility with Mathlib idioms. PRs require approval from both reviewers and must pass continuous integration builds; any rejection drops the PR, while change requests return actionable feedback to the authoring agent.

**3. Filesystem-Based Issue Tracker and Multi-Role Maintenance Loop**

To maintain coordination across tens of thousands of agent dialogs without heavy middleware, the repository hosts an internal `issues/` directory populated with Markdown and text files. Each issue is assigned a unique UUID to track tasks, downstream blockers, and architectural refactoring requests. The system deploys specialized agent roles around this tracker:
- **Maintainer Agents**: Claim open issues to perform multi-file refactorings (touching up to 14 files) or resolve tricky helper lemmas;
- **Triage Agents**: Periodically inspect open issues to detect and close tasks already resolved by merged PRs;
- **Scan & Progress Agents**: Perform static scans to identify duplicate definitions, flagging deviation from the 340 target theorems and keeping development focused on the primary trajectory.

**4. Simulated Annealing Strategy for Global Project Coherence**

To address cross-chapter semantic discrepancies (such as the independent creation of three equivalent $\mathbb{N}$-partition data structures and conflicting definitions of the Bender-Knuth involution), the authors adopted a project-level simulated annealing policy. In early phases, orchestration prompts and review thresholds remain relaxed to maximize parallelism and rapidly outline the theory skeleton. In later phases as the target milestones approach, the system tightens review rigor, increases the launch rate of Scan and Maintainer agents, and updates prompts to ban exploration into unneeded cited theorems (e.g., preventing agent rabbit holes like deriving Pfaffian theory for Kasteleyn's formula), driving unified refactoring across legacy modules.

### A Worked Example: Resolving Incompatible Bender-Knuth Involutions
In algebraic combinatorics, the Bender-Knuth involution ($\beta_k$) is central to proving the symmetry of skew Schur polynomials and Stembridge's lemma. Informally stated as "flipping the imbalance between free $k$'s and free $(k+1)$'s in each row", its formal definition spans five pages with detailed casework. During the run, two separate definitions emerged: one operated on full rows but selected the rightmost excess $(k+1)$'s instead of the leftmost; another operated on column prefixes while ignoring matching conditions entirely. Prover agents experienced severe churn—easily verifying lemmas compatible with broken definitions, but stalling on valid theorems that failed under incorrect specifications. Guided by blocker logs in the filesystem issue tracker, Maintainer agents conducted a cross-file audit, reconciled the full-row matching algorithm, and refactored downstream proofs to complete the symmetry theorem.

### Loss & Training
The framework requires no specialized supervised fine-tuning or reinforcement learning (No SFT / RL Training); it directly leverages the generalist coding capabilities of Claude 4.5 Opus. Compute expenditures are concentrated in multi-turn inference and prompt caching optimization. The paper provides an analytical cost formulation for multi-turn dialogs under prompt caching:
Given $N$ agents, an average of $T$ turns per agent, total input tokens $C$ (including reprocessed historical turns), incremental turn length $m$, and total dialog length $L = T \cdot m$, the input expenditures without and with caching ($P_{\text{nocache}}$ and $P_{\text{cache}}$) are expressed as:
$$P_{\text{nocache}} = c_{\text{in}} C = N m c_{\text{in}} \left(0.5 T^2 + 0.5 T\right)$$
$$P_{\text{cache}} = c_{\text{hit}} C + (c_{\text{in}} + c_{\text{store}}) N L = N m c_{\text{in}} \left(0.05 T^2 + 3.05 T\right)$$
where $c_{\text{in}}$ denotes base input price, $c_{\text{store}} = 2 c_{\text{in}}$ is the 1-hour cache storage rate, and $c_{\text{hit}} = 0.1 c_{\text{in}}$ is the cache read rate. With an average of $T \approx 54.8$ turns, caching reduces the quadratic $T^2$ coefficient tenfold (from $0.5$ to $0.05$), lowering estimated input inference expenditure from ~$430,000 to ~$100,000.

## Key Experimental Results

### Main Results: Textbook Formalization Scale and Velocity
The multi-agent framework was evaluated on Darij Grinberg's graduate textbook *An introduction to algebraic combinatorics* (500+ pages), encompassing partitions, symmetric polynomials, Pieri rules, Schur functions, the RSK correspondence, and Jacobi-Trudi identities. All 340 target theorems and definitions were completely proved and validated by the Lean 4 compiler.

| Evaluation Metric | RepoProver (Multi-Agent System) | Estimated Human Expert Team | Single-Agent Baseline (Urban 2026) |
|---|---|---|---|
| Textbook Coverage | **500+ pages** (Graduate level) | 500+ pages | ~50 pages (Introductory topology) |
| Target Theorems & Definitions | **340 / 340 (100% proved)** | 340 / 340 | ~20 (Isolated chapter) |
| Lean 4 Source Files | **52 files** | 30~50 files | 1~3 files |
| Lines of Lean Code (LoC) | **~130,000 lines** | 100K~150K lines | ~3,000 lines |
| Lean Declarations | **~5,900 declarations** | 4,000~6,000 | ~150 declarations |
| Wall-Clock Time | **1 week (7 days)** | 6~18 months | 1~2 days |
| Total Financial Cost | **~$100,000** | $100,000~$250,000 (Academic salaries) | <$1,000 (Cannot scale to textbook) |
| Cost per Formalized Page | **~$200 / page** | $200~$500 / page | — |
| Cost per Target Statement | **~$300 / target** | $300~$750 / target | — |

### Ablation Study: Resource Allocation and Outcomes Across Agent Roles
A total of 30,046 agent instances were launched throughout the one-week experiment. Distinct roles exhibited starkly different resource profiles and operational characteristics:

| Agent Role | Instance Count | Input Tokens (M) | Output Tokens (M) | Avg Conversation Turns | Primary Function & Behavior Profile |
|---|---|---|---|---|---|
| **Sketcher** | 85 | 6 | 0.0 | 59.8 | Scaffolds chapter structures; defines statements with `sorry` |
| **Prover** | 8,704 | 25,012 | 194.2 | 50.0 | Proves isolated theorems; yields small atomic PRs (~100 LoC) |
| **Maintainer** | 6,467 | 44,770 | 277.1 | 125.9 | Resolves complex issues; executes multi-file refactorings (up to 14 files) |
| **Math Reviewer** | 6,797 | 3,759 | 42.9 | 21.7 | Enforces semantic equivalence against LaTeX specifications |
| **Eng. Reviewer** | 6,805 | 1,542 | 20.7 | 12.7 | Verifies Lean code conventions, lake build integrity, and style |
| **Scan** | 307 | 4,395 | 9.6 | **235.1** | Audits repository globally for duplicate definitions and dead ends |
| **Triage** | 550 | 2,747 | 13.1 | 125.1 | Closes redundant issues resolved by merged contributions |
| **Progress** | 331 | 944 | 3.4 | 46.8 | Tracks proof coverage against the 340 target milestones |
| **Total / Overall** | **30,046** | **83,176** | **561.2** | **54.8** | **Autonomous, self-healing collaborative agent mesh** |

### Key Findings
- **Asymmetric Compute Distribution**: Prover and Maintainer agents consumed over 83% of total input tokens and 84% of output tokens, driving the heavy-lifting proof generation. Conversely, Reviewer agents operated with short turn counts (12–22 turns), providing an economical yet indispensable quality barrier.
- **Root Cause of Agent Failures**: Out of all runs, 3,490 PRs were merged into trunk; however, 6,120 agents were aborted during technical restarts caused by Network File System (NFS) bandwidth exhaustion, and 4,668 agents exited as blocked due to unmet dependencies. This reveals that **underlying software infrastructure (filesystem I/O and merge queue architecture) represents the true physical bottleneck for large-scale multi-agent swarms**.
- **Potential for 3–10x Cost Reduction**: A substantial portion of compute was expended on unprompted exploration of cited theorems (rabbit holes) and uncoordinated retries. Implementing explicit directed acyclic graph (DAG) dependency scheduling and tighter prompts could reduce inference costs to $20–$70 per page without requiring superior foundation models.

## Highlights & Insights
- **Reframing Formal Mathematics as Distributed Software Engineering**: While prior efforts focused on prompt tricks or heuristic search on single formulas, this work demonstrates that the true barrier to textbook formalization is the coordination of thousands of atomic code modifications. Using Git branching and PRs naturally prevents context saturation and state collision.
- **Elegance of Filesystem-Based Coordination**: eschewing complex message-passing brokers in favor of an internal directory of Markdown issue files enables agents to read, claim, and close tasks using standard filesystem tools, achieving decentralized, robust self-organization.
- **Simulated Annealing Paradigm for Agent Teams**: Shifting from high-entropy parallel exploration in initial stages to tight-review convergence in late stages offers a transferable template for long-horizon autonomous software engineering and massive legacy code refactoring.

## Limitations & Future Work
- **Single-Threaded Merge Queue Bottleneck**: Merging approved PRs sequentially created head-of-line blocking under heavy parallelism, forcing agents to continually rebase against fast-moving main branches; future iterations require batched optimistic merges and bisection bots (e.g., Bors).
- **Absence of Explicit Task DAG Scheduling**: Agents lacked global dependency awareness, leading to wasted compute when multiple provers attempted tasks whose helper lemmas were not yet proved.
- **Residual Semantic Discrepancy Risks**: Despite rigorous dual reviews, minor semantic nuances in deep algebraic constructions might still diverge from original author intent; community auditing via the open-source blueprint website remains necessary.

## Related Work & Insights
- **vs Single-Agent Autoformalization (e.g., Urban 2026)**: Single-agent pipelines are constrained to isolated, short chapters due to context exhaustion and linear runtime; the multi-agent scaffold scales throughput by orders of magnitude to complete an entire graduate textbook.
- **vs Closed-Source Multi-Agent Frameworks (e.g., Wang et al. 2026 M2F / Math, Inc. Gauss)**: M2F formalizes topics with substantial Mathlib overlap and relies on proprietary scaffolds; Gauss remains closed-source. RepoProver is fully open-sourced, evaluates on graduate algebra largely disjoint from Mathlib, and eliminates data contamination concerns.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Pioneering multi-agent collaborative engineering framework achieving full formalization of an entire graduate math textbook.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Implemented 130K LoC, verified 340 targets, and provided transparent token breakdowns and engineering post-mortems.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally transparent narrative detailing coordination failures, agent churn, and pragmatic architectural resolutions.
- Value: ⭐⭐⭐⭐⭐ Represents an inflection point shifting formal mathematics from artisan hand-crafting to scalable industrial engineering.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] Aria: an Agent for Retrieval and Iterative Auto-Formalization via Dependency Graph](../../ICLR2026/llm_agent/aria_an_agent_for_retrieval_and_iterative_auto-formalization_via_dependency_grap.md)
- [\[ACL 2026\] AutoReproduce: Automatic AI Experiment Reproduction with Paper Lineage](https://en.papernotes.org/ACL2026/llm_agent/autoreproduce_automatic_ai_experiment_reproduction_with_paper_lineage/)
- [\[ECCV 2026\] Automatic Method Illustration Generation for AI Scientific Papers via Drawing Middleware Creation, Evolution, and Orchestration](https://en.papernotes.org/ECCV2026/llm_agent/automatic_method_illustration_generation_for_ai_scientific_papers_via_drawing_mi/)
- [\[AAAI 2026\] Assemble Your Crew: Automatic Multi-agent Communication Topology Design via Autoregressive Graph Generation](https://en.papernotes.org/AAAI2026/llm_agent/assemble_your_crew_automatic_multi-agent_communication_topol/)
- [\[ACL 2025\] MEDDxAgent: A Unified Modular Agent Framework for Explainable Automatic Differential Diagnosis](../../ACL2025/llm_agent/meddxagent_a_unified_modular_agent_framework_for_explainable_automatic_different.md)

</div>

<!-- RELATED:END -->
