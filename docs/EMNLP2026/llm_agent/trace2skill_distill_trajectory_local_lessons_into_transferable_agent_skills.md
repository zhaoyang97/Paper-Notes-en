---
title: >-
  [Paper Note] Trace2Skill: Distill Trajectory-Local Lessons into Transferable Agent Skills
distinctions: [Oral]
description: >-
  [EMNLP 2026][LLM Agent][Agent Skills] Distills trajectory-local lessons in parallel into compact, portable skill directories via asymmetric error/success analysts and hierarchical consolidation, transferring across model scales, families, and OOD tasks without test-time retrieval.
tags:
  - EMNLP 2026
  - LLM Agent
  - Agent Skills
  - Trajectory Distillation
  - Inductive Reasoning
date: 2026-12-01
content_hash: 19764f9b895084f6
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/EMNLP2026/llm_agent/trace2skill_distill_trajectory_local_lessons_into_transferable_agent_skills/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/EMNLP2026/llm_agent/trace2skill_distill_trajectory_local_lessons_into_transferable_agent_skills/) for clean math rendering, diagrams, and cross-venue search.

# Trace2Skill: Distill Trajectory-Local Lessons into Transferable Agent Skills

**Conference**: EMNLP 2026  
**Paper**: [ACL Anthology](https://aclanthology.org/2026.emnlp-main.758.pdf)  
**Code**: [https://github.com/Qwen-Applications/Trace2Skill](https://github.com/Qwen-Applications/Trace2Skill)  
**Area**: LLM Agent  
**Keywords**: Agent Skills, Trajectory Distillation, Inductive Reasoning, Cross-Model Transfer, Standard Operating Procedures (SoPs)  
**Web**: [https://en.papernotes.org/EMNLP2026/llm_agent/trace2skill_distill_trajectory_local_lessons_into_transferable_agent_skills/](https://en.papernotes.org/EMNLP2026/llm_agent/trace2skill_distill_trajectory_local_lessons_into_transferable_agent_skills/)  

## TL;DR
Trace2Skill rolls out frozen agents to collect trajectories, employs asymmetric error and success analysts to propose trajectory-level patches in parallel, and hierarchically consolidates recurring patterns into a portable skill directory that transfers across model scales, model families, and out-of-distribution tasks without requiring test-time retrieval.

## Background & Motivation
As Large Language Model (LLM) agents transition from simple conversational tasks into specialized tool-use, code execution, and office workflows, agent performance is increasingly bounded not merely by base model parameters, but by the availability of high-quality, domain-specific skills. However, manually engineering such procedural skills is labor-intensive and lacks scalability. More critically, hand-written skills fail to benefit different agent architectures uniformly: for example, Anthropic's official xlsx skill significantly boosts a 122B spreadsheet agent while causing notable performance degradation when provided to a 35B agent. Conversely, generating skills purely from parametric LLM knowledge produces generic, brittle guidelines that miss subtle execution pitfalls and operational failure modes exposed during real environment interaction.

Existing experience-driven self-evolution paradigms suffer from fundamental trade-offs. Retrieval-based episodic memory frameworks like ReasoningBank store past reflections and query them at test time; however, they incur inference latency, remain vulnerable to retriever error, and fail entirely on out-of-distribution (OOD) tasks where semantic query similarities break down. Alternatively, sequential skill editing methods update the skill document iteratively after each incoming trajectory; this sequential loop scales wall-clock latency linearly with trace volume and introduces severe order-dependency, where later updates frequently overwrite or contradict earlier knowledge. Human experts operate through inductive consolidation: they inspect diverse traces in parallel, abstract persistent failure patterns into compact standard operating procedures, and organize them into structured documentation.

To address these challenges, this paper presents Trace2Skill, an end-to-end framework that converts multi-trajectory execution evidence into portable skill directories via parallel inductive consolidation. **The core idea is to decouple trajectory evolution into parallel patch proposal and hierarchical multi-to-one consolidation, employing asymmetric error/success analysts to induce general Standard Operating Procedures (SoPs) that transfer across model scales, model families, and task domains without requiring model parameter tuning or test-time retrieval.**

## Method

### Overall Architecture
Trace2Skill formalizes skill evolution as follows: without altering the parameters of a frozen base policy $\pi_\theta$, given an initial skill $S_0 = (M_0, R_0)$ and an evolution dataset $D_{\text{evolve}}$, the system constructs an evolved skill directory $S^* = (M^*, R^*)$ from agent execution trajectories such that test-set task pass rates improve: $P(S^*; \pi_\theta, D_{\text{test}}) > P(S_0; \pi_\theta, D_{\text{test}})$. Here, the root document $M$ (`SKILL.md`) stores universal procedural rules, while auxiliary files in $R$ (`references/`) house specialized scripts and domain edge cases.

The framework executes across three sequential stages:
1. **Trajectory Generation**: A ReAct-style agent executes tasks in parallel across $D_{\text{evolve}}$ using skill $S_0$, generating trajectory corpus $\mathcal{T} = \mathcal{T}^+ \cup \mathcal{T}^-$ labeled by outcome verification.
2. **Parallel Patch Proposal**: Analyst sub-agents independently inspect individual trajectories to propose structured patches for $S_0$. Successes are handled by a single-pass success analyst $\mathcal{A}^+$, while failures are processed by an interactive, embodied error analyst $\mathcal{A}^-$ that verifies causal fixes against ground truth, yielding candidate patch pool $\mathcal{P} = \mathcal{P}^+ \cup \mathcal{P}^-$.
3. **Patch Consolidation**: Hierarchical consolidation merges $\mathcal{P}$ across $\lceil \log_{B_{\text{merge}}} |\mathcal{P}| \rceil$ levels (with batch size $B_{\text{merge}}$). A merge operator $\mathcal{M}$ resolves conflicts, prioritizes prevalent patterns, decouples low-frequency quirks into auxiliary files, and emits validated diff-style updates to compile $S^*$.

The complete architecture is illustrated below:

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Initial Skill S0 + Evolution Tasks"] --> B["Stage 1: Trajectory Generation<br/>Roll out frozen agent in parallel across tasks"]
    B --> C{"Outcome Verification"}
    C -->|Successes T+| D["Success Analyst A+<br/>Single-pass extraction of proactive patterns"]
    C -->|Failures T-| E["Agentic Error Analyst A-<br/>ReAct artifact inspection & minimal fix validation"]
    D --> F["Candidate Patch Pool P = P+ ∪ P-"]
    E --> F
    F --> G["Stage 3: Patch Consolidation<br/>Hierarchical deduplication & conflict resolution"]
    G --> H["Decoupled Knowledge Organization<br/>Universal SoPs in SKILL.md / Edge quirks in references/"]
    H --> I["Output Portable Skill S*<br/>Zero-retrieval drop-in across models and tasks"]
```

### Key Designs

**1. Asymmetric Analyst Architecture: Interactive Root-Cause Verification**

Single-call LLM prompt reflection on raw text logs frequently hallucinates superficial failure causes. In complex execution environments like spreadsheet manipulation, syntax errors or parser warnings in the log are often transient side effects, whereas the real root cause is a silent logical defect (such as writing to the wrong sheet name or failing to recalculate formula values). Trace2Skill introduces asymmetric analyst roles to ensure grounded patch quality:
- **Success Analyst ($\mathcal{A}^+$)** executes a streamlined single-pass review over successful trajectories to identify proactive behaviors (such as inspecting sheet layouts prior to edits) and formulate positive workflow guidelines.
- **Agentic Error Analyst ($\mathcal{A}^-$)** operates within a ReAct loop equipped with tool access to execution artifacts, output files, and ground truth solutions. It follows a mandatory 4-step protocol: (1) inspect output artifacts to identify exact mismatches against ground truth; (2) trace backward through decision logs to locate the faulty decision; (3) implement and execute a minimal code fix to verify that the corrected output matches ground truth; and (4) emit structured failure memory items only if the fix is causally validated, discarding ambiguous or unverified traces.

Audit results show that in trajectories exhibiting parse errors, a single-call log analyzer misattributes the parse error as the primary root cause in 57% of cases, compared to only 14% for the agentic analyst.

**2. Inductive Hierarchical Consolidation: Eliminating Order-Dependency via Frequency Bias**

Sequential skill updating makes subsequent edits dependent on earlier modifications, accumulating semantic churn and regressions. Trace2Skill executes multi-to-one parallel hierarchical merging. At merge level $\ell$, patches are grouped into batches up to size $B_{\text{merge}}$ (set to 32) and consolidated by merge operator $\mathcal{M}$:
$$p^{(\ell+1)} = \mathcal{M}\left(S_0, \{p_1^{(\ell)}, \dots, p_{B_{\text{merge}}}^{(\ell)}\}; \pi_\theta\right)$$
The merge operator enforces an explicit **Prevalent Pattern Bias**: when multiple independent patches propose similar rules targeting the same failure mode, the operator treats this recurrence as evidence of a systematic task invariant, giving it top priority to be abstracted into a core Standard Operating Procedure (SoP). Unique or isolated edits are scrutinized and generalized rather than copied literally. The consolidated patch $p^*$ is applied with deterministic validation guardrails (rejecting edits to non-existent files or overlapping line ranges).

**3. Hierarchical Knowledge Decoupling and Combinatorial Patch Interaction**

To prevent root prompt bloat from overwhelming agent context windows, Trace2Skill separates extracted knowledge across two architectural tiers:
- **Core Standard Operating Procedures (SoPs)**: Universal procedural guardrails with high support across patches are consolidated into the main `SKILL.md`. These include formula recalculation and cached-value verification (supported by 55.1% of patches), selecting `openpyxl` over `pandas.to_excel()` to preserve formulas and formatting (54.8%), read-back verification of target cells (42.7%), and descending-order row deletion to prevent index shift corruption (16.4%).
- **On-Demand References**: Niche business logic and low-frequency edge cases (e.g., cell color parsing, FIFO vs. LIFO accounting rules, each appearing in 3%–5% of patches) are routed to 13 modular supplementary files under `references/`.

Analysis of patch addition reveals that greedy sequential selection suffers from severe patch-irrelevant regression: individual patches fix target failures but introduce unvetted side effects that break previously passing tasks (flipping 166 out of 200 tasks back and forth). Holistic consolidation and Bayesian optimization (BO) over patch inclusion vectors demonstrate that patch utility is fundamentally combinatorial, confirming that joint multi-to-one induction is critical to stable transfer.

### A Worked Example
Consider an agent attempting a multi-sheet spreadsheet modification task in SpreadsheetBench:
1. **Trajectory Rollout**: The base agent $\pi_\theta$ (Qwen3.5-122B) uses Python to process a spreadsheet but invokes `pandas.to_excel()` to write back results. The task verifier flags a failure because formula cells across other sheets are wiped out or flattened to stale values.
2. **Agentic Error Analysis**: Analyst $\mathcal{A}^-$ inspects the output `.xlsx` file, notes missing formula definitions, writes a test script using `openpyxl` and `recalc.py`, re-runs evaluation, and observes that the output now matches ground truth. $\mathcal{A}^-$ generates a patch recommending `openpyxl` for write-back and mandatory execution of `recalc.py`.
3. **Hierarchical Merging**: Across 323 generated patches, the merger finds over 50% independent citations of formula loss and pandas write-back corruption. It promotes these observations into `SKILL.md` under prominent sections (`### CRITICAL WARNING: Formula Recalculation Is Mandatory` and `### Tool Selection Warning`), while routing rare styling rules to `references/formatting.md`. The resulting skill allows subsequent agents to resolve the task family reliably.

## Key Experimental Results

### Main Results
Evaluations are conducted on SpreadsheetBench-Verified (Vrf pass rate, plus Soft/Hard metrics across the full benchmark) and out-of-distribution (OOD) table QA datasets (WikiTableQuestions and HiTab). The overall summary metric Avg balances ID and OOD performance. Table 1 shows results with Qwen3.5-122B as the skill author under Skill Deepening (initialized from Anthropic's human-written xlsx skill) and Skill Creation (initialized from parametric knowledge alone):

| Condition | Skill User | Vrf (%) | Soft (%) | Hard (%) | WikiTQ (%) | HiTab (%) | Avg (%) |
|---|---|---|---|---|---|---|---|
| **Baselines (Absolute Scores)** | | | | | | | |
| No Skill | 122B | 27.67 | 28.90 | 17.57 | 21.50 | 14.42 | 18.19 |
| Human-Written | 122B | 48.33 | 36.30 | 17.03 | 74.68 | 41.31 | 26.93 |
| Parametric | 122B | 26.17 | 36.60 | 17.50 | 23.73 | 17.36 | 19.23 |
| **Skill Deepening (Delta from Human-Written)** | | | | | | | |
| Trace2Skill +Error | 122B | **+17.50** | +10.30 | +10.40 | +1.62 | +2.14 | +9.28 |
| Trace2Skill +Success | 122B | +18.00 | +8.60 | +8.70 | -10.35 | -0.95 | +8.15 |
| Trace2Skill +Combined | 122B | **+21.50** | **+10.87** | **+12.50** | **+4.56** | **+2.97** | **+9.65** |
| **Skill Creation (Delta from Parametric)** | | | | | | | |
| Trace2Skill +Error | 122B | +22.83 | +3.77 | +5.87 | +7.89 | -1.70 | +6.79 |
| Trace2Skill +Success | 122B | +15.33 | -0.93 | +4.33 | +23.70 | +19.89 | +16.96 |
| Trace2Skill +Combined | 122B | +14.00 | -0.63 | +3.53 | **+32.32** | **+23.11** | **+18.62** |
| **Cross-Scale Author Transfer (35B Author $\rightarrow$ 122B User)** | | | | | | | |
| 35B Deepening +Combined | 122B | +6.67 | +3.87 | +4.17 | +2.65 | +2.44 | +14.04 |
| 35B Creation +Error | 122B | +1.00 | -7.70 | +1.03 | **+57.65** | **+28.25** | +15.22 |

In cross-family transfer, skills authored from Qwen traces were evaluated on Gemma-4-31B-it and GPT-5.5-high. Gemma-4-31B-it improved its Vrf score from 41.2% (No Skill) and 37.7% (Human-Written) to **55.5%** using 122B-deepened skills and **60.5%** using self-evolved error skills. GPT-5.5-high improved from 52.0% (Human-Written) to **78.5%** (122B-deepened) and **83.5%** (self-evolved error), confirming cross-family transferability.

### Ablation Study
Ablations isolate parallel consolidation versus sequential editing, static consolidated skills versus test-time memory retrieval, and agentic versus single-call error analysis:

| Evaluation Dimension / Setting | User: 122B Setup | Vrf (%) | Soft (%) | Hard (%) | Wall-Clock Time | Note |
|---|---|---|---|---|---|---|
| **Consolidation Paradigm** | | | | | | |
| Seq-B=1 (Sequential 1-by-1) | 122B Deepening +Error | 61.83 | 44.40 | 25.40 | ~60 min | Linear latency accumulation and order-dependency |
| Seq-B=4 (Sequential batch=4) | 122B Deepening +Error | 59.00 | 40.63 | 20.63 | ~15 min | Moderate speedup; lower accuracy |
| **Parallel Consolidation (Ours)** | 122B Deepening +Error | **65.83** | **46.60** | **27.43** | **~3 min** | **20x faster** than Seq-B=1 with highest performance |
| **Reuse Mechanism** | | | | | | |
| ReasoningBank (Memory Retrieval) | 122B Deepening Same Pool | 56.00 | 40.10 | 21.30 | - | Top-1 retrieval at test time; fails on OOD |
| **Trace2Skill +Combined (Ours)** | 122B Deepening Same Pool | **69.83** | **47.17** | **29.53** | - | Static portable skill; zero retrieval overhead |
| **Error Analysis Fidelity** | | | | | | |
| +Error LLM (Log-only reflection) | 122B Deepening | 67.00 | 43.93 | 25.23 | - | Avg 28.00%; vulnerable to log false positives |
| **Agentic +Error (Interactive)** | 122B Deepening | 65.83 | **46.60** | **27.43** | - | **Avg 36.21%**; superior generalization & OOD stability |

Extensions to other modalities demonstrate wide applicability:
- **Math Reasoning**: Evolved on DAPO and evaluated on competition math AIME 2026, +Error improves 122B pass rates from 90.4% to **93.3%** (+2.9%) and 35B from 83.3% to **88.3%** (+5.0%).
- **Document VQA (DocVQA)**: Evolved on 50 training instances and evaluated on 5,299 held-out images, 122B ANLS increases from 0.6300 to **0.8833**, and accuracy rises from 70.27% to **92.52%** (+22.25%).
- **Broader Document Modalities**: On official Anthropic skills, Trace2Skill boosts held-out performance on PDF extraction (VRDU $\rightarrow$ VAREX) by **+8.4 pp** (76.9% to 85.3%), PPTX slide editing (TSBench OOD) by **+16.3 pp** (72.5% to 88.8%), and DOCX processing (OfficeBench) by **+7.8 pp** (79.7% to 87.5%).

### Key Findings
- **High Signal-to-Noise Ratio of Error Traces**: Across all domains, `+Error` provides the most reliable and monotonic improvement. Failures reveal rigid operational boundaries (mandatory formula recalculation, data-type casting) that translate directly into portable guardrails.
- **Proactive Exploration via Success Traces**: `+Success` traces capture preparation patterns (such as inspecting sheet layouts before editing), driving substantial OOD generalization gains on table QA benchmarks (WikiTQ gain exceeding 30%).
- **Sensitivity to Trace Pool Size**: Subsampling the evolution pool from 200 to 100 and 50 trajectories causes 122B Deepening +Error Vrf to drop from 65.83% to 55.33% and 51.50%, underscoring that sufficient trace volume is required for statistical frequency biases to filter out idiosyncratic noise.

## Highlights & Insights
- **Inductive Distillation Beats Runtime Episodic Retrieval**: Instead of retaining fragmented trajectories in memory and relying on nearest-neighbor search at inference, multi-to-one offline consolidation compiles recurring patterns into static, declarative documentation, bypassing test-time retrieval latency and retrieval failures under distribution shifts.
- **Interactive Verification as a Prerequisite for Self-Improvement**: Unconstrained LLM reflection over raw logs is plagued by hallucinated failure attribution (e.g., mistaking parser errors for task failure). Providing analysts with tool environments to execute minimal candidate fixes grounds skill induction in verified cause-and-effect relationships.
- **Decoupled Model-Agnostic Knowledge Assets**: Execution traces generated by smaller models (35B) can be distilled into skills that significantly benefit larger 122B models and different model families (GPT-5.5, Gemma-4), demonstrating that operational tool protocols reflect environment invariants rather than model-specific idiosyncrasies.

## Limitations & Future Work
- **Reliance on Verifiable Outcomes**: The agentic error analyst relies on clear objective ground truth (e.g., exact cell matches, mathematical answers, or visual ground truth) to validate minimal fixes; extending this paradigm to open-ended dialogue or subjective generation remains non-trivial.
- **Combinatorial Suboptimality in Full Consolidation**: While default full consolidation avoids greedy selection plateaus, Bayesian optimization shows that searching for optimal patch subsets can further boost performance (Vrf from 65.83% to 69.83%), though at considerable computational cost. Lightweight patch subset selection represents an important future direction.
- **Lack of Policy Internalization**: Skills currently consume context tokens at test time as in-context prompts; distilling consolidated SoPs back into model parameters via reinforcement learning or supervised fine-tuning remains an open avenue.

## Related Work & Insights
- **vs ReasoningBank / Reflexion**: Prior approaches retrieve historical reflections dynamically at inference time, which introduces retrieval latency and fails on out-of-distribution queries; Trace2Skill synthesizes global traces into static, portable Markdown skill directories that operate with zero test-time retrieval overhead.
- **vs EvoSkill / XSkill / SkillGen**: Concurrent skill evolution frameworks rely on sequential single-trace updates or ungrounded batch reflections, resulting in multi-hour wall-clock delays and order-dependent degradation; Trace2Skill's parallel analyst and hierarchical merge reduce generation time by 20x while achieving superior accuracy.
- **vs Anthropic skill-creator**: Anthropic's official skill-creator relies on conversational refinement and general prompts without interactive causal validation; in direct comparisons on the same trace corpus, Trace2Skill +Error substantially outperforms skill-creator (48.63% vs. 23.33% on average Vrf).

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Formulates multi-to-one parallel trajectory distillation into portable skill directories with asymmetric analysts and hierarchical consolidation.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorous evaluations across four model families, cross-scale/cross-family transfer, multiple domains (spreadsheets, math, DocVQA, PDF, PPTX, DOCX), and detailed ablations.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear exposition, well-structured analytical pipeline, and comprehensive appendix detailing prompt templates and diff artifacts.
- Value: ⭐⭐⭐⭐⭐ Delivers a practical, scalable paradigm for developing and maintaining reusable agent skill ecosystems in complex tool-use environments.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[EMNLP 2026\] SkillsVote: Lifecycle Governance of Agent Skills from Collection, Recommendation to Evolution](skillsvote_lifecycle_governance_of_agent_skills_from_collection_recommendation_t.md)
- [\[NeurIPS 2026\] SkillOpt: Executive Strategy for Self-Evolving Agent Skills](../../NeurIPS2026/llm_agent/skillopt_executive_strategy_for_self-evolving_agent_skills.md)

</div>

<!-- RELATED:END -->
