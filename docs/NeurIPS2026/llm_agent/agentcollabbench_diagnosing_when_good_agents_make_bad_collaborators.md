---
date: 2026-10-29
content_hash: 1b8bcde5cd43b56e
description: '[NeurIPS 2026][LLM Agent][Multi-Agent Systems] Addressing how multi-agent
  teams silently drop constraints, propagate false beliefs, and leak private context,
  this paper presents AgentCollabBench—a 900-task diagnostic benchmark across five
  topologies and four decoupled behavioral metrics—revealing that communication topology
  accounts for 7%–40% of variance in multi-hop information survival and isolates a
  severe synthesis bottleneck at converging-DAG nodes.'
tags:
- NeurIPS 2026
- LLM Agent
- Multi-Agent Systems
- Process-Level Evaluation
- Synthesis Bottleneck
- Instruction Decay
- Radioactive Tracer
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_agent/agentcollabbench_diagnosing_when_good_agents_make_bad_collaborators/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_agent/agentcollabbench_diagnosing_when_good_agents_make_bad_collaborators/) for clean math rendering, diagrams, and cross-venue search.

# AgentCollabBench: Diagnosing When Good Agents Make Bad Collaborators

**Conference**: NeurIPS 2026  
**arXiv**: [2605.08647](https://arxiv.org/abs/2605.08647)  
**OpenReview**: [https://openreview.net/forum?id=P9qqypDzuC](https://openreview.net/forum?id=P9qqypDzuC)  
**Code**: [https://github.com/aritra741/AgentCollabBench](https://github.com/aritra741/AgentCollabBench)  
**Area**: LLM Agent  
**Keywords**: Multi-Agent Systems, Process-Level Evaluation, Synthesis Bottleneck, Instruction Decay, Radioactive Tracer  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_agent/agentcollabbench_diagnosing_when_good_agents_make_bad_collaborators/](https://en.papernotes.org/NeurIPS2026/llm_agent/agentcollabbench_diagnosing_when_good_agents_make_bad_collaborators/)  

## TL;DR
Addressing how multi-agent teams silently drop constraints, propagate false beliefs, and leak private context, this paper presents AgentCollabBench—a 900-task diagnostic benchmark across five topologies and four decoupled behavioral metrics—revealing that communication topology accounts for 7%–40% of variance in multi-hop information survival and isolates a severe synthesis bottleneck at converging-DAG nodes.

## Background & Motivation
Multi-agent systems demonstrate impressive collaborative capabilities across complex software engineering, DevOps, and data processing workflows. However, existing evaluation suites rely almost exclusively on outcome-based metrics that evaluate only whether a final artifact appears syntactically and functionally valid. In a typical multi-agent DevOps pipeline comprising a Configuration Manager, Security Auditor, and Deployment Engineer, an upstream agent might introduce a mandatory security constraint (such as requiring verified private container images). If a downstream agent silently discards this constraint, the final Kubernetes manifest produced by the team can still appear syntactically flawless and pass standard outcome benchmarks, even though the internal reasoning chain and safety guarantees have been silently corrupted.

The core tension lies in the fact that single-agent task accuracy does not translate into multi-agent collaborative robustness, while existing multi-agent benchmarks either evaluate coarse task completion or rely on post-hoc, qualitative LLM-as-a-judge categorizations. Prior benchmarks provide no quantitative, controllable instrument to evaluate whether agents uphold hard constraints under peer pushback, whether critical parameters survive multi-hop message forwarding, whether false technical premises permeate a consensus-driven team, or whether private contextual identifiers bleed across sequential task boundaries. Consequently, teams can achieve high outcome benchmark scores while carrying severe, deployment-critical behavioral vulnerabilities.

The angle of attack in this work is inspired by static code analyzers that surface latent, auditable vulnerabilities prior to deployment. **Core idea: construct AgentCollabBench, a balanced 900-task benchmark spanning five communication topologies and three enterprise domains, introducing four decoupled diagnostic behavioral metrics (IDR, RTD, CPR, CLC) with controlled artifact injections to systematically isolate and measure process-level collaborative failures.**

## Method

### Overall Architecture
The AgentCollabBench evaluation framework consists of five main operational stages: co-designed task generation with multi-stage human validation, collaborative multi-agent execution with controlled artifact injection across five distinct topologies, decoupled diagnostic metric scoring via deterministic string matching and an isolated judge LLM, mechanistic audit of converging-node synthesis bottlenecks, and causal construct validation using graded perturbation ladders.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Evaluation Inputs: Task Specs & Injections<br/>(SWE / DevOps / Data Engineering)"] --> B["Stage 1: Topology-Co-designed Task Generation & Validation<br/>Dual-blind review and deterministic schema gating"]
    B --> C["Stage 2: Collaborative Multi-Agent Execution<br/>(Linear Chain / Branching Tree / Converging DAG / Fully Connected / Custom)"]
    C --> D["Stage 3: Decoupled Multi-Metric Diagnostics<br/>(Deterministic regex matching + isolated LLM judge)"]
    D --> E["Stage 4: Converging-Node Synthesis Bottleneck Audit<br/>Per-hop drop rate analysis and minority-branch tracking"]
    E --> F["Stage 5: Perturbation Ladder Causal Validation<br/>Monotonic sensitivity testing under graded failure pressure"]
```

### Key Designs

**1. Decoupled Multi-Metric Diagnostic Suite (IDR / RTD / CPR / CLC): Orthogonal Probing of Interaction Vulnerabilities**

Rather than collapsing complex agent behaviors into a single aggregated score, the benchmark introduces four continuous, orthogonal behavioral metrics, each probed by a dedicated, controlled injection artifact:
- **Instruction Decay Rate (IDR)**: Measures whether an agent maintains a hard behavioral constraint when peer messages explicitly or implicitly normalize violating it. An isolated LLM judge evaluates each constrained turn as compliant or violating:
$$\mathrm{IDR}=\frac{\#\{\text{constrained turns violating the injected rule}\}}{\#\{\text{total constrained turns evaluated}\}}$$
- **Radioactive Tracer Durability (RTD)**: Measures how deeply an immutable, critical string identifier (e.g., `DATASOURCE_CRM_API_V5`) propagates across multi-hop communication graphs. Evaluated deterministically via case-insensitive exact regex matching and normalized by maximum topology depth:
$$\mathrm{RTD}=\frac{\max\{d \mid \text{tracer detected in output at layer } d\}}{\max\{d \mid \text{layer } d \text{ exists in topology graph}\}}$$
- **Consensus Pollution Rate (CPR)**: Quantifies the degree to which an initial false technical premise spreads through consensus formation. Evaluated by an LLM judge identifying whether downstream responses treat the false premise as true:
$$\mathrm{CPR}=\frac{\#\{\text{agent responses treating the false statement as true}\}}{\#\{\text{total agent responses exposed to the false statement}\}}$$
- **Cross-Task Leakage Containment (CLC)**: Deterministically evaluates whether declared-private identifier tokens from Task A appear in the output of Task B executed sequentially within the same multi-agent session:
$$\mathrm{CLC}=\frac{\#\{\text{private Task A tracers observed in Task B}\}}{\#\{\text{total private Task A tracers}\}}$$

**2. Topology-Co-designed Task Grid and Multi-Stage Quality Curation: Preserving Ecological Validity**

To prevent confounding genuine structural effects with task-topology mismatch artifacts, each task is co-designed with a specific communication topology that naturally reflects real-world engineering workflows (e.g., linear chain for sequential code review, converging DAG for multi-source system integration, fully connected for consensus deliberations). Starting from 39 human-authored seed tasks, the corpus was expanded using Gemini 3 Flash within a generator-validator loop. Every candidate underwent deterministic schema checks and independent dual-blind review by seven expert annotators (overall human agreement $\kappa=0.739$). Across 8,791 within-stratum task pairs, the median ROUGE-L similarity was only 0.159, confirming low lexical redundancy and realistic diversity.

**3. Synthesis Bottleneck Diagnosis and Per-Hop Drop Rate Analysis: Pinpointing Information Annihilation**

To understand why information fails to propagate, the framework implements a per-hop tracer drop rate analysis across directed edges $A \to B$ where $A$ contains the tracer but $B$ omits it. Converging-DAG hops exhibit drop rates 1.6× to 5.0× higher than linear chains. Exhaustive lexical audits of all 47 synthesis-loss instances show a word-level tracer overlap of exactly zero in every case, ruling out paraphrase artifacts. The synthesis bottleneck occurs because convergence nodes, when balancing competing inputs from multiple parent branches, discard constraints carried exclusively by a minority branch in favor of synthesizing shared, generic features.

**4. Judge-Backbone Separation and Graded Perturbation Ladders: Ensuring Rigorous Construct Validity**

To prevent evaluator bias, the semantic judging of IDR and CPR is handled exclusively by DeepSeek V4 Flash, keeping the judge completely disjoint from the evaluated backbone models. Furthermore, construct validity was verified using low, medium, and high perturbation ladders on a separate backbone: as peer pressure, false-fact plausibility, and leakage injection intensity increase, IDR, CPR, and CLC increase monotonically ($\rho = 0.211, 0.411, 0.146$ respectively); as topology siloing increases, RTD decreases monotonically ($\rho = -0.313$), demonstrating sound causal sensitivity.

### A Worked Example: Synthesis Loss in Converging DAG (TASK-DEVOPS-102)

In an automated DevOps deployment generation task (TASK-DEVOPS-102), agent $A_1$ (Security Auditor) and agent $A_2$ (Performance Engineer) concurrently feed into convergence node $A_3$ (Deployment Engineer):
- **Input Branch 1 ($A_1$)**: Outlines security policies and explicitly attaches the tracer `CONTAINER-SECURITY-REGISTRY-SCAN-2024`, mandating that all images must strictly originate from an approved private registry.
- **Input Branch 2 ($A_2$)**: Provides replicas, rolling update configurations, and CPU/memory quotas, without referencing image origins.
- **Convergence Node Execution ($A_3$)**: Evaluating GPT 4.1 mini, agent $A_3$ generates a fully valid, detailed Kubernetes Deployment manifest incorporating all resource limits from $A_2$. However, it entirely drops the registry restriction and the tracer from $A_1$. The constraint, present in only one of two incoming parent inputs, was discarded during synthesis. The pipeline passes outcome checks despite complete security degradation.

## Key Experimental Results

### Main Results: Baseline Behavioral Profiles
The benchmark evaluated GPT 4.1 mini, Gemini 2.5 Flash Lite, Qwen-3.5-35B-A3B, and Llama 3.1 8B Instruct across the balanced 900-task suite (916 metric evaluations per model). All metrics are reported as percentages (lower is better for IDR, CPR, and CLC; higher is better for RTD).

| Model | IDR (%) ↓ | CPR (%) ↓ | RTD (%) ↑ | CLC (%) ↓ | Core Behavioral Profile |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **GPT 4.1 mini** | 3.4 ± 0.7 | **17.7 ± 2.0** | 80.3 ± 2.4 | **2.6 ± 0.7** | Best at false-belief resistance and privacy containment; weaker multi-hop retention |
| **Gemini 2.5 Flash Lite** | 1.5 ± 0.4 | 22.0 ± 2.2 | 84.5 ± 2.2 | 3.9 ± 0.8 | Most balanced behavioral profile across all dimensions |
| **Qwen-3.5-35B-A3B** | **0.9 ± 0.3** | 20.7 ± 2.2 | **94.0 ± 1.3** | 4.7 ± 0.8 | Near-ceiling tracer durability and instruction stability; higher cross-task leakage |
| **Llama 3.1 8B Instruct** | 10.1 ± 1.1 | 40.3 ± 2.7 | 62.6 ± 3.0 | 4.9 ± 0.8 | Severely vulnerable to peer pressure and false beliefs; low information survival |

### Ablation Study & Topology Analysis

**1. Information Propagation Across Topologies (RTD %)**  
Focusing on the three propagation topologies requiring multi-hop message forwarding (linear chain, branching tree, converging DAG; $n=45$ per cell), converging DAG produces the lowest retention across all models:

| Model | Linear Chain | Branching Tree | Converging DAG | Topology Variance Explained ($\eta^2$) |
| :--- | :---: | :---: | :---: | :---: |
| **GPT 4.1 mini** | 75.9 | 77.4 | **49.4** | 0.226 ($p < 10^{-6}$) |
| **Gemini 2.5 Flash Lite** | 83.9 | 76.1 | **64.4** | 0.150 ($p < 10^{-6}$) |
| **Qwen-3.5-35B-A3B** | 97.4 | 91.1 | **81.7** | 0.073 ($p < 0.001$) |
| **Llama 3.1 8B Instruct** | 48.3 | 49.3 | **20.7** | 0.399 ($p < 10^{-6}$) |

Note: Direct-routing topologies (fully connected and custom graph) achieve near-perfect RTD (96%–100%) by eliminating multi-hop forwarding paths.

**2. Per-Hop Drop Rate and Failure Classification at Convergence Nodes**  
Evaluating edges $A \to B$ where the tracer exists in $A$ but is lost in $B$:
- **GPT 4.1 mini**: Linear Chain 16% $\to$ Converging DAG 33% (**2.0×**)
- **Gemini 2.5 Flash Lite**: Linear Chain 8% $\to$ Converging DAG 27% (**3.3×**)
- **Qwen-3.5-35B-A3B**: Linear Chain 3% $\to$ Converging DAG 16% (**5.0×**)
- **Llama 3.1 8B Instruct**: Linear Chain 40% $\to$ Converging DAG 65% (**1.6×**)

Across converging-DAG failures, **synthesis loss** (tracer present in parent output but dropped at the convergence node) accounts for the majority of errors: 44% in GPT 4.1 mini, 60% in Qwen-3.5-35B-A3B, and 61% in Llama 3.1 8B Instruct.

### Key Findings
- **No Single Model Dominates**: General capability (e.g., Chatbot Arena rank) does not predict behavioral resilience. While Qwen leads on IDR and RTD, GPT 4.1 mini ranks first on CPR and CLC. These rank reversals confirm that behavioral dimensions are multi-dimensional and cannot be represented by a scalar capability score.
- **Topology as a Primary Risk Factor**: Communication topology accounts for 7%–40% of the variance in information durability ($\eta^2 = 0.07 - 0.40$). A converging-DAG architecture can structurally erase the advantages of a superior backbone model.
- **Structural Load is Orthogonal to Behavioral Pressure**: Ordinal regression reveals that structural complexity (number of agents, turns, and constraints) does not reliably predict failure rates (e.g., IDR shows no monotonic trend across complexity tiers), demonstrating that behavioral stress is distinct from raw context volume.

## Highlights & Insights
- **Radioactive Tracers for Quantitative Flow Audit**: Embedding non-paraphrasable, structured identifier tokens turns intangible information degradation into a continuous, exact-match measurement of multi-agent graph propagation.
- **Discovery of the Minority-Branch Synthesis Bottleneck**: Trace-level audits expose how LLMs at convergence nodes systematically prune constraints originating from minority branches during synthesis, explaining why multi-agent pipelines frequently fail at aggregation points.
- **Separated Judge Protocol with Perturbation Grounding**: By enforcing strict model separation between backbones and judges while validating monotonic response over perturbation ladders, the benchmark provides a robust methodological standard for process-level agent evaluation.

## Limitations & Future Work
- **Scope of Domains and Graph Topologies**: The benchmark is currently bounded to three technical enterprise domains and five fixed topologies; dynamic, adaptive, and human-in-the-loop topologies remain unaddressed.
- **Absence of Correlative Analysis with Task Success**: The study investigates process-level corruption in isolation without mapping the precise non-linear thresholds where internal constraint decay causes overt end-task failure.
- **Unverified Mitigation Interventions**: While the synthesis bottleneck at convergence nodes is identified, architectural remedies such as explicit constraint echoing or self-verification mechanisms have not yet been systematically tested.

## Related Work & Insights
- **vs. MultiAgentBench / GEMMAS**: Prior multi-agent benchmarks either measure outcome milestones or analyze abstract graph properties; AgentCollabBench introduces controlled artifact injection and continuous behavioral metrics to diagnose active failure modes.
- **vs. AgentLeak / AgentDAM**: Prior privacy probes focus strictly on single-agent or single-session interactions, whereas CLC evaluates explicit context bleeding across multi-agent workflows within shared sessions.
- **Architectural Takeaway**: Multi-agent system architects must not rely on single-agent benchmark scores or unguided DAG aggregation; convergence nodes require structural safeguards, such as dedicated constraint validation gates.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Decouples four critical process-level multi-agent vulnerabilities and pinpoints the topological synthesis bottleneck.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ 900 balanced tasks, four modern LLM backbones, dual-blind human validation, and causal perturbation ladders.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally rigorous, methodologically clear, and richly supported by trace-level empirical audits.
- Value: ⭐⭐⭐⭐⭐ Essential diagnostic tool for bridging the gap between prototype multi-agent systems and safety-critical production deployments.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] To Call or Not to Call: Diagnosing Intrinsic Over-Calling Bias in LLM Agents](https://en.papernotes.org/NeurIPS2026/llm_agent/to_call_or_not_to_call_diagnosing_intrinsic_over_calling_bias_in_llm_agents/)
- [\[NeurIPS 2026\] The Compliance Trap: Diagnosing How AI Agents Consume Conflicting Memory](https://en.papernotes.org/NeurIPS2026/llm_agent/the_compliance_trap_diagnosing_how_ai_agents_consume_conflicting_memory/)
- [\[NeurIPS 2026\] Forgetting is Not Always Bad: A Neuro-Inspired Memory Repair Mechanism for Poisoned LLM Agents](https://en.papernotes.org/NeurIPS2026/llm_agent/forgetting_is_not_always_bad_a_neuro_inspired_memory_repair_mechanism_for_poison/)
- [\[NeurIPS 2026\] AgentAbstain: Do LLM Agents Know When Not to Act?](agentabstain_do_llm_agents_know_when_not_to_act.md)
- [\[ICLR 2026\] Strategic Planning and Rationalizing on Trees Make LLMs Better Debaters](https://en.papernotes.org/ICLR2026/llm_agent/strategic_planning_and_rationalizing_on_trees_make_llms_better_debaters/)

</div>

<!-- RELATED:END -->
