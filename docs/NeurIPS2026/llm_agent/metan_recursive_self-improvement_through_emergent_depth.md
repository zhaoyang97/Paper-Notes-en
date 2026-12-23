---
title: >-
  [Paper Note] Meta$^n$: Recursive Self-Improvement through Emergent Depth
description: >-
  [NeurIPS 2026][LLM Agent][self-improving agents] By keeping a single universal meta-operation $\Omega$ fixed and recursing on its accumulated inputs (execution traces and code stacks), Metan breaks the stability-versus-depth dilemma that caps self-modifying agents at meta-depth ~2.5, delivering emergent layer specialization and state-of-the-art performance across 8 diverse benchmark families including ARC-AGI-2.
tags:
  - "NeurIPS 2026"
  - "LLM Agent"
  - "self-improving agents"
  - "recursive meta-optimization"
  - "emergent depth"
  - "code library injection"
  - "evolutionary archive search"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_agent/metan_recursive_self-improvement_through_emergent_depth/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_agent/metan_recursive_self-improvement_through_emergent_depth/) for clean math rendering, diagrams, and cross-venue search.

# Meta$^n$: Recursive Self-Improvement through Emergent Depth

**Conference**: NeurIPS 2026  
**arXiv**: [2608.24735](https://arxiv.org/abs/2608.24735)  
**OpenReview**: [https://openreview.net/forum?id=dbmUO9RPNq](https://openreview.net/forum?id=dbmUO9RPNq)  
**Code**: [https://github.com/minnesotanlp/meta-n](https://github.com/minnesotanlp/meta-n)  
**Area**: LLM Agent  
**Keywords**: self-improving agents, recursive meta-optimization, emergent depth, code library injection, evolutionary archive search  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_agent/metan_recursive_self-improvement_through_emergent_depth/](https://en.papernotes.org/NeurIPS2026/llm_agent/metan_recursive_self-improvement_through_emergent_depth/)  

## TL;DR
By keeping a single universal meta-operation $\Omega$ fixed and recursing on its accumulated inputs (execution traces and code stacks), Metan breaks the stability-versus-depth dilemma that caps self-modifying agents at meta-depth ~2.5, delivering emergent layer specialization and state-of-the-art performance across 8 diverse benchmark families including ARC-AGI-2.

## Background & Motivation
Autonomous agents powered by large language models have shown remarkable capabilities in mathematical problem solving, combinatorial algorithm search, and terminal environments. However, their primary mechanism for handling failure remains flat self-refinement (such as Self-Refine and Reflexion), which cycles through generate, evaluate, diagnose, and retry within a single layer of reflection. These systems refine specific answers rather than improving the procedural mechanism by which answers are generated and refined.

Recent efforts to add an explicit meta-level fall into two distinct paradigms, both encountering fundamental bottlenecks. Hand-crafted meta-systems (e.g., FunSearch, AlphaEvolve, ADAS) employ a fixed external search or evolution loop around the solver; because the search loop and mutation rules are frozen, their realized meta-depth is strictly 1. Conversely, self-referential agents (e.g., Gödel Agent, Darwin Gödel Machine, HyperAgents) allow the agent to rewrite its own source code, nominally promising unbounded depth. In practice, however, every such system must hold a critical driver component permanently fixed—such as Gödel Agent's action API, DGM's archive selection, or HyperAgents' outer evaluation loop—to keep from corrupting itself. Consequently, their realized meta-depth is fundamentally capped at approximately 2.5.

The core tension is that recursing the improver buys depth only at the price of system stability, and freezing a driver to maintain stability caps the very depth recursion was intended to provide. Inspired by Douglas Hofstadter's concept of strange loops, Metan dissolves this dilemma by reversing the locus of recursion: rather than rewriting the meta-operation, it freezes the meta-operation and recurses on its inputs instead. **Core idea: keep a single universal meta-operation $\Omega$ completely fixed and apply it recursively to its own accumulated products (solver execution traces and prior code stacks), composing non-invasive wrapper layers that provide strategic pre-processing and callable code libraries, allowing realized meta-depth to emerge dynamically from convergence while preserving absolute stability.**

## Method

### Overall Architecture
Metan operates in two alternating phases: an offline build-step that writes successive meta-layers and an online run-step that executes tasks through the resulting stack. In the build-step, a universal fixed meta-operation $\Omega$ inspects the lower stack's execution traces $\{\tau_i^{(d-1)}\}_{i=1}^N$ across all benchmark tasks alongside the prior code stack $[C_2, \dots, C_{d-1}]$, generating a new layer code pair $C_d = (f_{\text{pre}}^{(d)}, \mathcal{L}^{(d)})$. The component $f_{\text{pre}}^{(d)}$ is a Python pre-processor injecting strategic context, while $\mathcal{L}^{(d)}$ is a library of reusable helper functions. In the run-step, a wrapper $M_d$ encloses the prior solver non-invasively, building a deep composite solver $S_d = M_d(C_d, S_{d-1}) = M_d \circ \dots \circ M_2 \circ S_1$.

During online execution, task input flows inward through nested pre-processors, refining the strategic context at each layer. The base solver $S_1$ produces an initial candidate solution script conditioned on the merged context, which is then augmented with the union of accumulated code libraries $\bigcup_{j=2}^d \mathcal{L}^{(j)}$ before sandbox evaluation. If score improvement exceeds a convergence threshold, $\Omega$ continues to deepen the stack.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Benchmark Tasks & Lower-Stack Traces<br/>Traces & Prior Code Stack"] --> B["Universal Meta-Operation Ω<br/>Fixed Meta-Operator & Input Recursion"]
    B --> C["Non-Invasive Layer Wrapper<br/>Wrapper Composition & Pre-process Library"]
    C --> D["Base Solver Execution in Sandbox<br/>Base Solver S1 Sandbox Run"]
    D --> E["Evolutionary Archive & Rollback Mechanism<br/>Evolutionary Archive & Rollback Guard"]
    E -->|Convergence threshold not met| B
    E -->|Convergence satisfied| F["Optimal Composite Solver Stack<br/>Final Solver Stack Sd"]
```

### Key Designs

**1. Fixed Meta-Operator and Input Recursion: Strange Loop Design without Fragility**  
To overcome the instability of self-modifying agents that mutate their own drivers, Metan freezes the meta-operation $\Omega$ entirely. A single identical prompt template and output schema are used across all depths and benchmark domains without modification. Recursion is shifted strictly to $\Omega$'s input space: at depth $d$, $\Omega$ ingests $(\{\tau_i^{(d-1)}\}_{i=1}^N, [C_2, \dots, C_{d-1}], \mathcal{T}, d)$ and synthesizes $C_d$. Because $\Omega$ reads both the cross-task execution traces and the exact code implementations that generated them, at depth $d \ge 3$ it reasons from a strictly higher vantage point than flat reflection loops. It can explicitly diagnose whether an observed failure stemmed from an over-prescriptive strategic prompt or a buggy helper function, enabling higher-order strategic reasoning without touching the improver's code.

**2. Non-Invasive Layer Wrappers and Context Threading: Strategy Conditioning and Multiplicative Coverage**  
To prevent self-modification bugs from corrupting existing execution pipelines, Metan wraps lower layers non-invasively using $M_d$. For each task $t_i$, the outermost pre-process $f_{\text{pre}}^{(d)}$ runs first to emit context $\text{ctx}_d$, which threads inward through each layer: $f_{\text{pre}}^{(d-1)}(t_i, \text{ctx}_d) \to \text{ctx}_{d-1}$. The base solver $S_1$ sees only the merged context from all layers and emits a raw solution script. Before execution, the accumulated code library $\mathcal{L}^{(2)} \cup \dots \cup \mathcal{L}^{(d)}$ is statically validated and prepended to the script. With $k_d$ behaviors per layer, this conditioning structure allows $n$ layers to express up to $\prod_{d=2}^n k_d$ joint strategy-tactic configurations, achieving an exponential expressive advantage over flat unconditioned architectures capped at $\sum_d k_d$.

**3. Evolutionary Archive Search and Rollback Mechanism: Mitigating Layer Interference**  
Deeper strategic directives can occasionally over-constrain the solver and degrade performance on specific task subsets (Layer Interference). Metan orchestrates recursive chains via a monotonically growing archive $\mathcal{A}$. Parent chains are sampled with weights $w(c) \propto \bar{S}(c) + \alpha / (1 + \text{children}(c))$, balancing fitness with exploration diversity, and cross-candidate inspiration feeds rival traces into underperforming tasks. When a deeper layer regresses, $\Omega$ inspects the code history and autonomously executes a rollback at depth $d+1$ (e.g., reverting an overly aggressive prompt while keeping valid helper routines). For mission-critical tasks, Metan also provides a consolidation mode that freezes best-known traces across non-target tasks, guaranteeing monotonic improvement without single-task regression.

### Loss & Training
Metan operates as a test-time / evolutionary search framework requiring no gradient updates or fine-tuning. The global objective is to maximize the mean task score $\bar{S} = \frac{1}{N} \sum_{i=1}^N \mathrm{eval}(t_i, s_i)$ across the candidate chain or achieve the archive-best score $\bar{S}^\star = \frac{1}{N} \sum_{i=1}^N \max_{c \in \mathcal{A}} \mathrm{score}(t_i, c)$.

Stopping criteria are determined dynamically by convergence:
1. Improvement Threshold: $\epsilon = 0.02$. If $P$ consecutive evolution iterations fail to improve the archive-best score by more than $\epsilon \cdot R$ (where $R$ is the benchmark score range), search terminates;
2. Maximum Depth Bound: $D = 10$ acts as a safety guardrail (in practice, all runs naturally plateau between depth 3 and 6);
3. Trace Conditioning Hyperparameters: $\Omega$ prompts maintain a 3:1 failure-to-success trace ratio (75% failure traces for diagnosis, 25% positive exemplars); mutation temperature cycles across $\{0.5, 0.7, 0.9\}$.

## Key Experimental Results

### Main Results
Evaluated on two foundational backbones (Gemma 4 31B-IT and GPT-5.2) across 8 benchmark families encompassing code optimization (CO-Bench, AlphaEvolve Math, Symbolic Regression, AlgoTune, ARC-AGI-2), terminal operations (TerminalBench 2.0), and prompt rewriting (Symptom2Disease, LawBench). Comparisons are conducted against prior state-of-the-art self-improving agents (Gödel Agent) and program evolution frameworks (OpenEvolve).

| Model & Benchmark | Metric | Metan (Archive-Best) | Metan (Best Chain) | OpenEvolve | Gödel Agent | Comparative Advantage / Notes |
|---|---|---|---|---|---|---|
| **Gemma 4 31B-IT** | | | | | | |
| CO-Bench (NP-Hard) | Score [0,1] | **0.851 ± 0.014** | 0.782 ± 0.016 | 0.814 ± 0.022 | 0.451 ± 0.023 | Outperforms OE by +0.037; substantial margin over GA |
| Symptom2Disease | Accuracy | **0.733 ± 0.015** | 0.743 ± 0.034 | 0.718 ± 0.022 | 0.710 ± 0.034 | Consistent lead in constrained prompt-rewrite space |
| LawBench (Charge Pred.) | Macro F1 | **0.815 ± 0.013** | 0.796 ± 0.046 | 0.745 ± 0.034 | 0.775 ± 0.023 | Leads GA by +0.040 and OE by +0.070 |
| AlphaEvolve Math | Discovery Score | **0.869 ± 0.045** | n/r | 0.802 ± 0.052 | 0.581 ± 0.061 | Primitives like simulated annealing unlock breakthroughs |
| AlgoTune (Speedup) | Speedup Factor (×) | **×15.10 ± 2.4** | n/r | ×10.45 ± 1.8 | ×13.22 ± 2.7 | 3-seed mean outperforms all baselines |
| Symbolic Regression | 4-Domain Mean | **5.22 ± 0.38** | 4.68 ± 0.45 | n/r | n/r | Superior discovery of complex physical/material laws |
| **GPT-5.2 Backbone** | | | | | | |
| CO-Bench (Held-out) | Score [0,1] | **0.870 ± 0.011** | 0.806 ± 0.017 | 0.702 ± 0.025 | 0.527 ± 0.033 | Widens margin over OE to +0.168 with disjoint seed ranges |
| AlphaEvolve Math | Discovery Score | **0.917 ± 0.016** | 0.820 ± 0.024 | 0.726 ± 0.046 | 0.674 ± 0.068 | Surpasses 0.90 threshold, substantially ahead of baselines |
| Symbolic Regression | 4-Domain Mean | **5.03 ± 0.20** | n/r | 3.70 ± 0.13 | 2.45 ± 1.63 | Leads OE by +1.33 and GA by +2.58 |
| ARC-AGI-2 (Dev) | Accuracy (pass@2) | **0.331 ± 0.010** | 0.123 (1 seed) | 0.003 ± 0.001 | 0.054 ± 0.006 | Categorical breakthrough where baselines remain near zero |
| ARC-AGI-2 (Held-out) | Test Accuracy | **> 0.000** | n/r | 0.000 | 0.000 | **The only system to score above zero on held-out test** |

### Ablation Study
Ablations isolate the individual contributions of callable code libraries, inter-layer context strings, and recursive layer stacking on CO-Bench and AlphaEvolve Math:

| Condition | Mechanism Removed | Score | Drop ($\Delta$) | Attribution / Mechanism Insight |
|---|---|---|---|---|
| **Metan (Full; Gemma, CO-Bench)** | **Full Model** | **0.845** | — | Archive-best validation baseline |
| w/o Code Library | Remove $\mathcal{L}^{(d)}$ injection | 0.825 | -0.020 | Explains ~15% of recursion gain; provides cross-task helpers |
| w/o Outer-Context | Remove inter-layer $\text{ctx}_d$ | 0.751 | -0.094 | **Explains ~72% of recursion gain**; strategic conditioning dominates |
| w/o Recursion (depth-1) | Remove multi-layer stacking | 0.714 | -0.131 | Degrades to flat improver; severe capability drop |
| **Metan (Full; GPT-5.2, CO-Bench)** | **Full Model** | **0.886** | — | Validation anchor under frontier backbone |
| w/o Recursion (depth-1) | Remove multi-layer stacking | 0.806 | -0.080 | Recursion delivers +0.080 lift even on top-tier LLM |
| **Metan (Full; GPT-5.2, AE Math)** | **Full Model** | **0.917** | — | Math discovery validation anchor |
| w/o Recursion (depth-1) | Remove multi-layer stacking | 0.759 | -0.158 | Removing recursion causes large 0.158 drop in math discovery |

### Key Findings
- **Strategic Conditioning is the Dominant Channel**: Removing inter-layer context strings accounts for ~72% of the performance loss relative to depth-1, while callable code libraries account for ~15%, and search machinery (beam/retry) accounts for ~13%. High-level strategic framing passed downward reshapes lower-layer execution far more effectively than isolated code utilities.
- **Unprompted Emergence of Specialized Roles Across Depths**: Independent annotations of 596 operator emissions by GPT-5.2 and Kimi-K2.6 (Cohen's $\kappa=0.59$) reveal distinct emergent layer specializations without any prompting:
    - Depth 2: Focuses purely on generic tactical primitives (e.g., `simulated_annealing`, `local_search`, environment dependency fixes);
    - Depth 3: Shifts heavily toward task-category routing and specialized domain helpers, triggering initial layer interference (41% task regression rate);
    - Depths 4–6: Emergence of active rollback and refinement (representing ~50% of emissions on code substrates), selectively neutralizing counter-productive prompts while preserving sound utilities.
- **Categorical Superiority on Abstract Reasoning**: On ARC-AGI-2, designed specifically to resist memorized skills, standard flat self-improvement and evolutionary baselines score ~0.000. Metan reaches 0.331 on dev and achieves the only non-zero score on the held-out test set through continuous meta-abstraction of transformation rules.

## Highlights & Insights
- **Reframing Self-Improvement via Input Recursion**: Rather than attempting the hazardous task of rewriting the improvement mechanism itself, Metan freezes the operator $\Omega$ and recurses over its accumulated outputs, demonstrating that strange loops can be practically instantiated in LLM architectures without stability collapse.
- **Endogenous Convergence-Driven Depth**: The system eliminates arbitrary iteration cutoffs; stack depth naturally halts between 3 and 6 layers based on marginal performance plateauing ($\epsilon=0.02$).
- **Archive Coverage Exceeds Single Chain Optimization**: The archive-best score consistently outperforms the best single chain by 0.06–0.07 on CO-Bench, confirming that diverse tasks within complex domains require heterogeneous specialized layer chains that an archive can compose monotonically.

## Limitations & Future Work
- **Homogeneous Backbone Assumption**: Current runs use identical LLMs for both base solvers and $\Omega$. Investigating heterogeneous configurations (e.g., deploying a frontier reasoning model at $\Omega$ supervising a lightweight base solver) represents a natural next step.
- **Unstructured Inter-Layer Context**: While context passing provides 72% of the recursive lift, it relies entirely on free-form text. Structured or typed communication protocols between meta-layers could reduce prompt drift and bloat.
- **Agentic Search Cost**: In agentic mode (8 turns per task), evolutionary search incurs 4–10× more tokens than single-shot setups, necessitating budget considerations for resource-constrained deployments.

## Related Work & Insights
- **vs Gödel Agent**: Gödel Agent modifies its own monolithic Python script in place but must strictly freeze its action APIs to prevent crashing, capping realized meta-depth at ~2.5; Metan uses external non-invasive wrappers to stack meta-layers cleanly up to depth 6 with zero code-corruption risk.
- **vs OpenEvolve / FunSearch / AlphaEvolve**: These systems rely on frozen search loops to evolve individual program artifacts independently; Metan shares cross-task failure insights across the entire task family, outperforming OpenEvolve on CO-Bench with ~13× fewer candidate evaluations.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Elegant strange-loop formulation that resolves the self-modifying agent dilemma by recursing on operator inputs.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorous validation across 8 benchmark suites, 2 frontier LLMs, detailed ablations, inter-rater role emergence studies, and ARC-AGI-2.
- Writing Quality: ⭐⭐⭐⭐⭐ Lucid conceptual progression, bridging philosophical foundations (Hofstadter) with precise mathematical formulations and concrete failure-mode rollbacks.
- Value: ⭐⭐⭐⭐⭐ Highly influential paradigm for building resilient, open-ended self-improving agents and automated scientific discovery pipelines.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] MetaN: Recursive Self-Improvement through Emergent Depth](metan_recursive_self_improvement_through_emergent_depth.md)
- [\[NeurIPS 2026\] SpecForge: Recursive Self-Improvement for Coding Agents via Behavioral Specifications](https://en.papernotes.org/NeurIPS2026/llm_agent/specforge_recursive_self_improvement_for_coding_agents_via_behavioral_sp/)
- [\[NeurIPS 2026\] Recursive Multi-Agent Systems](recursive_multi_agent_systems.md)
- [\[NeurIPS 2026\] Recursive Semantic Divergence for LLM Agent Consistency](https://en.papernotes.org/NeurIPS2026/llm_agent/recursive_semantic_divergence_for_llm_agent_consistency/)
- [\[NeurIPS 2026\] Autonomous Scientific Discovery via Iterative Meta-Reflection](https://en.papernotes.org/NeurIPS2026/llm_agent/autonomous_scientific_discovery_via_iterative_meta_reflection/)

</div>

<!-- RELATED:END -->
