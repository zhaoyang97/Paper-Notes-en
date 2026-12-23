---
title: >-
  [Paper Note] LongHarness: Advancing Agentic Reasoning over 100M-Token Corpora via Stateful Evidence Management
description: >-
  [ICLR 2027][LLM Agent][Evidence Lifecycle Management] LongHarness couples persistent source-linked evidence with evolving conclusions to curb unbounded exploration and evidence-state drift over 100M-token corpora, outperforming Claude Code by 12.0 points on OfficeQA Pro V1 and Codex by 18.9 points on V2.
tags:
  - ICLR 2027
  - LLM Agent
  - Evidence Lifecycle Management
  - Long-Context Reasoning
  - Agent Harness
date: 2026-12-19
content_hash: b3e6a3f1f33111ad
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_agent/longharness_advancing_agentic_reasoning_over_100m-token_corpora_via_stateful_evi/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_agent/longharness_advancing_agentic_reasoning_over_100m-token_corpora_via_stateful_evi/) for clean math rendering, diagrams, and cross-venue search.

# LongHarness: Advancing Agentic Reasoning over 100M-Token Corpora via Stateful Evidence Management

**Conference**: ICLR 2027  
**arXiv**: [2610.13075](https://arxiv.org/abs/2610.13075)  
**OpenReview**: [https://openreview.net/forum?id=6BgHc3SjtG](https://openreview.net/forum?id=6BgHc3SjtG)  
**Area**: LLM Agent  
**Keywords**: Long-Context Reasoning, Agent Harness, Evidence Lifecycle Management, Stateful Reasoning, Corpus-Level QA  
**Web**: [https://en.papernotes.org/ICLR2027/llm_agent/longharness_advancing_agentic_reasoning_over_100m-token_corpora_via_stateful_evi/](https://en.papernotes.org/ICLR2027/llm_agent/longharness_advancing_agentic_reasoning_over_100m-token_corpora_via_stateful_evi/)  

## TL;DR
LongHarness is a training-free, model-agnostic agent harness that separates source-linked evidence from evolving conclusions as coupled persistent states, outperforming Claude Code by 12.0 percentage points on OfficeQA Pro V1 and Codex by 18.9 points on V2 across 100M-token document corpora.

## Background & Motivation
Answering real-world questions over large, evolving document collections requires locating and synthesizing facts scattered well beyond any single LLM context window. Even when relevant passages fit inside a long window, models remain sensitive to evidence placement and distractors, pushing recent systems toward multi-turn agentic search, selective reading, and external memory. The authors frame this corpus-level reasoning pipeline across three stages: evidence retrieval (L1, locating relevant passages while filtering distractors), evidence editing (L2, selecting, reconciling, and revising retrieved facts), and evidence transformation (L3, converting adopted evidence into a final answer).

While post-training methods (such as LongRLVR and MAVEN) and general-purpose agent harnesses (such as Claude Code, Codex, RLM, and MemGPT) improve document access and memory persistence, the link between accumulated evidence and evolving conclusions usually stays implicit inside growing interaction histories, free-form notes, or transient chain-of-thought. At 100M-token scale, this implicit state management triggers two reinforcing failure modes: unbounded exploration, where retrieval keeps expanding the trajectory without closing decision-relevant gaps until budgets run out; and evidence-state drift, where earlier constraints or later corrections disconnect from subsequent reasoning so the final answer relies on stale facts. Worse, drift hides which information needs are already settled, provoking redundant searches that bury useful evidence even deeper.

To break this cycle, the paper treats corpus-level reasoning as explicit management of the evidence lifecycle supporting a decision. **Core idea: decouple source-linked facts (`EvidenceBank`) from evolving inferences (`Conclusion State`) as two persistent runtime states that coevolve—unresolved conclusion gaps steer targeted retrieval, while validated evidence revisions update conclusions and retire superseded facts.**

## Method

### Overall Architecture
LongHarness wraps an external document collection in a controlled interactive environment under explicit resource limits. At each turn, a single agent policy sees the question, document map, full interaction history, remaining budget, and current persistent states, then outputs one environment action along with an optional conclusion update. The harness validates action syntax, registered source references, and budget constraints before executing search, bounded reading, evidence-bank mutations, deterministic computation, or final submission. Two coupled mechanisms drive this loop: Evidence–Conclusion Coevolution steers exploration and revision, while Evidence Lifecycle Management keeps active facts traceable and up to date.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Question + External Document Map"] --> B["Evidence-Conclusion Coevolution<br/>Unresolved gaps steer search & reading"]
    B --> C["Evidence Lifecycle Management<br/>Source-linked admission, supersession & retraction"]
    C --> D["Controlled Interaction & Deferred Updates<br/>Validate refs & revise conclusions after observation"]
    D -->|Open gaps remain| B
    D -->|Gaps resolved & refs valid| E["Deterministic Compute & Final Submission"]
```

### Key Designs

**1. Evidence–Conclusion Coevolution: Steering Retrieval via Explicit Information Gaps**

General-purpose coding harnesses often drift into aimless scanning because observed facts and tentative hypotheses are tangled together in raw session logs. LongHarness separates the two cleanly: the `EvidenceBank` stores only source-linked factual statements extracted from passages the agent has read, whereas the `Conclusion State` maintains the agent's current interpretation via three structured lists—`established` claims, `hypotheses`, and `open` unresolved gaps—each claim explicitly pointing to its supporting evidence IDs. Across a reasoning cycle, the two states coevolve according to:

$$E^{+} = \mathcal{A}_{\theta}(q, D, E, C), \qquad C^{+} = \mathcal{R}_{\theta}(q, E^{+}, C)$$

where $\mathcal{A}_{\theta}$ denotes conclusion-guided exploration and admission of new statements into the bank, and $\mathcal{R}_{\theta}$ denotes revising the conclusion state against active evidence. Whenever competing hypotheses or open gaps exist, the policy uses them to formulate targeted queries and reading scopes rather than broad sweeps. Once new evidence enters the bank, the policy re-evaluates affected claims to confirm, qualify, or overturn them, keeping the remaining information needs visible at every step.

**2. Evidence Lifecycle Management: Preventing State Drift through Traceable Revisions**

Multi-document corpora frequently contain revised editions, errata, or conflicting series; simply appending newly read snippets lets outdated numbers linger and corrupt final calculations. LongHarness enforces a strict lifecycle inside `EvidenceBank`. Every candidate statement submitted via `upsert` must cite source-span references registered by prior `read` calls; the controller verifies reference validity (partially accepting valid items in a batch), and admitted entries persist across turns with immutable IDs so the agent can reuse them without digging back through raw logs.

When a newly read passage corrects or invalidates an earlier statement, the agent calls `revise` instead of mutating entries in place. Providing a replacement creates a new active entry and marks the old ID as `superseded`; providing a null replacement marks it as `retracted` without replacement. Although inactive entries remain in the revision history for auditing, the controller forbids `compute` and `final` from citing any superseded or retracted ID, ensuring that recognized corrections propagate into final calculations rather than getting dropped.

**3. Controlled Interaction & Deferred Updates: Enforcing Sync Discipline and Resource Bounds**

To keep long-horizon trajectories bounded and references sound, LongHarness exposes six unified operations—`search`, `read`, `upsert`, `revise`, `compute`, and `final`—under fixed budgets (200 turns, 60 search calls, 1,000,000 cumulative read tokens, and 16,384 tokens per read). Splitting `search` (BM25 or regex locators plus short snippets) from bounded `read` (raw text plus registered character-offset spans) prevents context flooding, while `compute` runs deterministic arithmetic over declared evidence IDs and `final` accepts an answer only if all cited IDs resolve to active evidence and source text.

State synchronization follows a deferred-update protocol with partial-list merging. For non-bank actions, any proposed conclusion update is merged before execution by replacing only the supplied lists (`established`, `hypotheses`, or `open`) while retaining omitted ones. For `upsert` and `revise`, conclusion updates are deferred until after the policy observes the bank's validation feedback, and retiring an evidence entry logs a warning without auto-rewriting dependent claims. This guarantees that conclusions only cite verified, accepted evidence while keeping full interaction history alongside the compact runtime state.

### A Worked Example
A case study from OfficeQA Pro V1 illustrates how these mechanisms play out on a real multi-source calculation: computing the geometric mean of 80 monthly U.S. Treasury expenditures (reference answer: 4962.46 million dollars) with GLM-5.3-Flash. Codex locates the relevant table within 22 shell calls, yet leaves missing values implicit and launches 103 consecutive backward reads (unbounded exploration). It first computes 4958.09 using 4100 for May 1942, subsequently spots the corrected figure 4400, but still outputs 4958.09 in its final answer (evidence-state drift, 0.088% relative error—failing exact match).

Under LongHarness, after recording 4400 in the `EvidenceBank`, the agent tracks cross-issue consistency as an open gap in the `Conclusion State`. Targeted follow-up reads both corroborate 4400 and catch two additional entries needing correction. After updating the bank and aligning conclusions, LongHarness invokes deterministic computation and returns the exact answer 4962.46 in just 10 policy actions.

## Key Experimental Results

### Main Results
Evaluations span four benchmarks: OfficeQA Pro V1 (697 documents, ~100M tokens, 133 questions) and V2 (1,435 documents, doubled corpus with composite multi-source statistics, 90 questions) test external corpus-level reasoning without gold document hints; AA-LCR 1.1 (100 questions, ~99K-token average document sets) and the LongBench v2 Long subset (108 questions, 132K–1.38M words) test reasoning over provided long contexts. All harnesses are compared under matched backbones (GLM-5.3-Flash and Qwen3.8-Flash).

| Backbone | System / Harness | OfficeQA Pro V1 (Exact) | OfficeQA Pro V2 (Exact) | AA-LCR 1.1 (Exact) | LongBench v2 Long (Exact) | 4-Benchmark Avg. |
|---|---|---|---|---|---|---|
| Best Direct Baseline | BM25 + 256K window | 23.2% | 5.6% | — | — | — |
| GLM-5.3-Flash | Direct reasoning (no harness) | 15.8% | 4.4% | — | — | — |
| GLM-5.3-Flash | Strongest competing harness | 48.2% (Claude Code) | 42.2% (Codex) | 79.0% | 69.4% | — |
| GLM-5.3-Flash | **LongHarness (Ours)** | **60.2%** (+12.0) | **61.1%** (+18.9) | **84.0%** (+5.0) | **75.9%** (+6.5) | **70.3%** |
| Qwen3.8-Flash | Strongest competing harness | 53.4% (Claude Code) | 50.0% (Codex) | 83.0% | 69.5% | — |
| Qwen3.8-Flash | **LongHarness (Ours)** | **61.7%** (+8.3) | **51.1%** (+1.1) | **87.0%** (+4.0) | **76.9%** (+7.4) | **69.2%** |

To assess run-to-run variance, Appendix D reports three independent runs per harness with GLM-5.3-Flash (Mean ± Std in %):

| Harness (GLM-5.3-Flash, 3-run Mean ± Std) | OfficeQA Pro V1 | OfficeQA Pro V2 | AA-LCR 1.1 | LongBench v2 Long |
|---|---|---|---|---|
| RLM | 45.36 ± 2.64 | 36.30 ± 4.49 | 55.33 ± 3.06 | 60.80 ± 1.92 |
| Claude Code | 49.37 ± 1.57 | 32.59 ± 4.21 | 80.33 ± 2.31 | 63.27 ± 1.41 |
| Codex | 46.62 ± 0.76 | 41.11 ± 4.00 | 76.33 ± 4.04 | 69.13 ± 0.53 |
| **LongHarness (Ours)** | **59.90 ± 0.43** | **59.63 ± 1.28** | **84.00 ± 2.00** | **75.31 ± 1.93** |

### Ablation Study
Five controlled ablations on OfficeQA Pro V1 and V2 with GLM-5.3-Flash isolate each design choice ($\Delta$ denotes percentage-point drop from full LongHarness, computed before rounding):

| Variant | OfficeQA Pro V1 (Exact) | V1 $\Delta$ | OfficeQA Pro V2 (Exact) | V2 $\Delta$ | Note |
|---|---|---|---|---|---|
| **LongHarness (full)** | **60.2%** | — | **61.1%** | — | Full EvidenceBank + structured conclusion coevolution |
| w/o Persistent States | 55.6% | -4.5 | 53.3% | -7.8 | Removes both EvidenceBank and Conclusion State; history only |
| w/o Evidence–Conclusion Coevolution | 54.9% | -5.3 | 51.7% | -9.4 | Keeps EvidenceBank; removes Conclusion State & retrieval feedback |
| Naive Evidence Accumulation | 56.4% | -3.8 | 51.1% | -10.0 | Keeps conclusion feedback; restricts EvidenceBank to append-only |
| w/o Explicit Conclusion-Guided Exploration | 55.6% | -4.5 | 53.3% | -7.8 | Keeps both states; removes gap-guided retrieval instructions |
| Generic Working Notes | 53.4% | -6.8 | 53.3% | -7.8 | Keeps EvidenceBank; replaces structured conclusions with free-text notes |

Using GPT-5.6-Luna (temperature 0) to audit incorrect trajectories, the authors also break down stage-wise conditional success rates—retrieval coverage $r_1 = P(E_1)$, conditional evidence editing $r_2 = P(E_2 \mid E_1)$, and conditional answer transformation $r_3 = P(E_3 \mid E_1, E_2)$:

| Evidence Stage (GLM-5.3-Flash) | V1: Claude Code | V1: Codex | V1: **LongHarness** | V2: Claude Code | V2: Codex | V2: **LongHarness** |
|---|---|---|---|---|---|---|
| L1: Retrieval ($r_1$) | 85.0% | 72.2% | **85.0%** | 72.2% | 76.7% | **87.8%** |
| L2: Evidence editing ($r_2$) | 85.8% | 83.3% | **87.6%** | 84.6% | 78.3% | **87.3%** |
| L3: Transformation ($r_3$) | 66.0% | 77.5% | **80.8%** | 58.2% | 70.4% | **79.7%** |

### Key Findings
- **Active evidence revision matters most under multi-source reconciliation**: On the harder, doubled V2 corpus, restricting `EvidenceBank` to append-only updates (Naive Evidence Accumulation) causes a 10.0-point plunge—the largest V2 degradation across all ablations—closely followed by removing Evidence–Conclusion Coevolution (-9.4 points). Both revising stale facts and steering search with unresolved gaps are essential.
- **Structured conclusions beat editable free-text notes**: Replacing the structured `Conclusion State` with free-text working notes (even when notes can store conclusions, open questions, and evidence IDs) drops accuracy by 6.8 points on V1 and 7.8 points on V2, confirming that explicit schema separation focuses model attention far better than unstructured scratchpads.
- **Graceful turn scaling and lower variance**: Moving from V1 to V2, median turns jump from 21 to 116 for Claude Code and from 19 to 43 for Codex (with Codex hitting its 200-turn ceiling on 21.1% of V2 questions), whereas LongHarness rises modestly from 22 to 30 turns. Across three runs on OfficeQA Pro V1/V2, LongHarness also achieves the lowest variance (Std 0.43 / 1.28 vs. 1.57 / 4.21 for Claude Code and 0.76 / 4.00 for Codex).
- **Backbone-dependent margins**: With Qwen3.8-Flash, LongHarness leads by 8.3 points on V1 but narrows to a 1.1-point edge over Codex on V2 (51.1% vs. 50.0%), indicating that harness gains still interact with the underlying model's reasoning and instruction-following profile.

## Highlights & Insights
- **Reframing corpus-level QA as evidence lifecycle management**: Rather than treating long-context reasoning purely as a window-size or retriever problem, the three-stage conditional audit ($r_1, r_2, r_3$) pinpoints where general harnesses break down under scale—post-retrieval maintenance and conversion to the final answer.
- **Clean separation of immutable source facts and mutable reasoning gaps**: Many memory agents blend raw excerpts with model guesses into one scratchpad, allowing early errors to self-reinforce. Managing facts via immutable IDs with explicit supersession/retraction while tracking open gaps in a separate state—and gating computation/submission on active IDs—transfers directly to financial auditing, legal review, repository debugging, and deep-research agents.
- **High-leverage runtime discipline without extra training**: Achieving double-digit gains and tight run-to-run variance using a single agent and no policy fine-tuning demonstrates how much headroom remains in runtime state design alone.

## Limitations & Future Work
- **Uncompacted interaction history risks context-limit termination**: Although cumulative reading is capped at 1M tokens, every turn still appends the full interaction history verbatim without truncation or compaction; hitting the endpoint's context limit triggers `model_request_failed` and counts as incorrect. Safely compressing older raw observations while preserving `EvidenceBank` and `Conclusion State` is a natural next step.
- **Structural reference checks do not verify semantic or numerical fidelity**: The controller enforces that cited IDs are active and trace back to registered `read` spans, but it does not check whether a statement faithfully summarizes its source or whether literal operands in `compute` match the cited values. Adding lightweight numeric-grounding verification could further lift L3 transformation accuracy.
- **Limited backbone diversity and missing cost accounting**: Main comparisons evaluate two Flash-class backbones and omit wall-clock latency or total token-cost breakdowns across harnesses; evaluating stronger frontier reasoning models and reporting accuracy-versus-cost frontiers would strengthen the practical picture.

## Related Work & Insights
- **vs General Coding Harnesses (Claude Code / Codex / RLM)**: Coding harnesses leverage shell tools or persistent Python REPLs to inspect large workspaces, but leave evidence and intermediate conclusions implicit in conversation logs, leading to turn blowups and state drift on V2; LongHarness enforces structured evidence/conclusion states for higher accuracy and steadier turn counts, though it trades away arbitrary scripting flexibility over non-text artifacts.
- **vs Memory & Provenance Frameworks (MemGPT / LedgerMind / ReContext)**: MemGPT focuses on tiered memory paging, ReContext replays retrieved-but-unused evidence, and LedgerMind applies provenance checks and event-triggered repair to fix unsupported claims—yet grounded claims can still be incomplete. LongHarness closes that loop by using unresolved conclusion gaps to actively direct subsequent retrieval.
- **vs Long-Context RL Post-Training (LongRLVR / MAVEN / Memory-R2)**: Post-training methods shape retrieval and memory edits through trajectory rewards at the cost of expensive rollouts and model retraining; LongHarness operates purely at inference time and is orthogonal—its structured state trajectories could serve as high-signal supervision for future trained agents.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Sharp diagnosis of coupled long-horizon failure modes, addressed with an elegant, well-scoped dual-state coevolution design.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Covers 100M-token external corpora and long provided-context benchmarks with thorough ablations, 3-run variance checks, and stage-wise trajectory audits, though token-cost comparisons and frontier backbones are missing.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp, disciplined presentation from failure-mode framing through formal state contracts, pseudocode, and concrete trajectory analysis.
- Value: ⭐⭐⭐⭐⭐ Directly actionable runtime blueprint for any long-horizon retrieval, auditing, or deep-research LLM agent.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Memory as a Controlled Process: Learned Adaptive Memory Management for LLM Agents](memory_as_a_controlled_process_learned_adaptive_memory_management_for_llm_agents.md)
- [\[ACL 2026\] Rethinking Reasoning-Intensive Retrieval: Evaluating and Advancing Retrievers in Agentic Search Systems](../../ACL2026/llm_agent/rethinking_reasoning-intensive_retrieval_evaluating_and_advancing_retrievers_in_.md)
- [\[ICLR 2026\] MedAgent-Pro: Towards Evidence-based Multi-modal Medical Diagnosis via Reasoning Agentic Workflow](../../ICLR2026/llm_agent/medagent-pro_towards_evidence-based_multi-modal_medical_diagnosis_via_reasoning_.md)
- [\[ICLR 2027\] JIT-Agent: Scaling Harness Intelligence via Just-in-Time Harness Evolution](jit-agent_scaling_harness_intelligence_via_just-in-time_harness_evolution.md)
- [\[ICLR 2027\] RRSI: Regularized Recursive Self-Improvement of Agent Harnesses](rrsi_regularized_recursive_self-improvement_of_agent_harnesses.md)

</div>

<!-- RELATED:END -->
