---
title: >-
  [Paper Note] h1: A Taste of the Bitter Lesson in Automated Theorem Proving
description: >-
  [ICLR 2027][LLM Reasoning][Automated Theorem Proving] h1 pairs frontier LLMs with an efficient Lean 4 interface, mandatory verification, and reflection compaction to match or Pareto-dominate specialized theorem-proving workflows through simple test-time scaling.
tags:
  - ICLR 2027
  - LLM Reasoning
  - Automated Theorem Proving
  - Lean 4
  - Test-Time Scaling
date: 2026-12-19
content_hash: 94300afbb6fad500
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_reasoning/h1_a_taste_of_the_bitter_lesson_in_automated_theorem_proving/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_reasoning/h1_a_taste_of_the_bitter_lesson_in_automated_theorem_proving/) for clean math rendering, diagrams, and cross-venue search.

# h1: A Taste of the Bitter Lesson in Automated Theorem Proving

**Conference**: ICLR 2027  
**arXiv**: [2610.35962](https://arxiv.org/abs/2610.35962)  
**OpenReview**: [https://openreview.net/forum?id=XPRucpRJls](https://openreview.net/forum?id=XPRucpRJls)  
**Area**: Reasoning  
**Keywords**: Automated Theorem Proving, Lean 4, Test-Time Scaling, Agentic Harness, Context Reflection  
**Web**: [https://en.papernotes.org/ICLR2027/llm_reasoning/h1_a_taste_of_the_bitter_lesson_in_automated_theorem_proving/](https://en.papernotes.org/ICLR2027/llm_reasoning/h1_a_taste_of_the_bitter_lesson_in_automated_theorem_proving/)  

## TL;DR
This paper introduces `h1`, a simple Lean 4 agentic harness with no prescribed proof decomposition or search structure, demonstrating that scaling test-time compute over an efficient tool interface, mandatory independent verification, and reflection compaction achieves SOTA results on PutnamBench, FATE-X, and FC100-solved, settles eight open conjectures, and matches or Pareto-dominates specialized workflows at matched models and budgets.

## Background & Motivation
While recent breakthroughs in informal mathematics have largely come from scaling the chain-of-thought (CoT) and agentic reasoning of frontier large language models (LLMs), formal theorem proving in assistants such as Lean 4 has increasingly leaned on human-designed workflows around those models. Systems like Goedel-Architect, AlphaProof Nexus, MerLean, and OpenGauss prescribe blueprint planning, lemma dependency-graph decomposition, subgoal delegation, or orchestration of specialized provers. Because Lean mechanically checks intermediate proof states, encoding structured search into the harness appears natural, yet it raises a classic Bitter Lesson question: once frontier models already excel at reasoning and tool use, do hand-crafted workflows remain necessary, or can a simple test-time scaling loop outperform them?

Prior literature rarely settles this question because new workflows are routinely introduced alongside stronger base models or larger inference budgets, or evaluated against weak simple baselines. Worse still, formal proving has inherited evaluation conventions from model-training eras that report `pass@k` without accounting for inference cost, even though a single "attempt" now spans vastly different compute budgets (for example, one Goedel-Architect attempt allows up to 16 blueprint revisions, whereas one AxProverBase attempt permits 50 agent iterations). Without holding the model fixed and measuring API-equivalent dollar cost, it is impossible to know whether complex orchestration truly pays off.

This paper aims to test the real boundary between simple test-time scaling and prescribed workflows under matched models and comparable inference budgets, and to isolate what a minimal harness must provide to convert compute efficiently into verified proofs. **Core idea: remove all hand-designed planning, decomposition, and search structures from the harness, and instead build `h1`—a simple persistent loop that provides an efficient incremental Lean 4 editing and retrieval interface, enforces independent formal validation, and periodically compacts context via anti-resignation reflection so frontier models can scale a single attempt (`pass@1`) autonomously.**

## Method

### Overall Architecture
`h1` keeps a single frontier LLM working on a persistent Lean 4 file until an external formal validator accepts the proof or the inference budget expires, without imposing any search tree or decomposition template. Each outer iteration runs a multi-turn ReAct loop (up to $T$ turns) in which the model autonomously searches Mathlib, tests standalone fragments, and applies local edits with immediate compiler feedback. Once the model submits or reaches the $T$-turn limit, an isolated external validator checks the source file against the immutable original statement; if validation fails, a reflection LLM compacts the transcript and verifier feedback into a fresh context carried alongside the current working file into the next iteration.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Formal Statement &<br/>Initial Compile Feedback"] --> B["Persistent Incremental Editing & Multi-Source Lean Interface<br/>ReAct up to T turns: local edits / search / REPL / LSP"]
    B --> C["Mandatory Independent Validation & Fault-Tolerant Control Loop<br/>Error & goal check + sandboxed SafeVerify"]
    C -->|Accepted| D["Verified Lean 4 Proof or Disproof"]
    C -->|Rejected & within budget| E["Anti-Resignation Reflection Compaction & Periodic Context Reset<br/>Preserve verified progress, lemma names & obstacles"]
    E -->|Fresh context + current file| B
```

### Key Designs

**1. Persistent Incremental Editing & Multi-Source Lean Interface: eliminate full-file regeneration and avoidable import failures**

Existing simple loops such as AxProverBase regenerate a complete proof candidate after each round of feedback, which inflates expensive output tokens and destroys prompt-cache reuse. They also waste substantial compute on invalid library imports—42.2% of AxProverBase's failed builds with Gemini 3 Flash stop at a bad `import`. `h1` avoids both bottlenecks by seeding a persistent working file with `import Mathlib` and letting the model apply whitespace-tolerant local replacements (`edit_working_file`, plus `undo_edit_working_file`) over up to $T$ ReAct turns, receiving immediate compiler errors and open goals after every edit.

Alongside file editing, `h1` exposes three families of optional tools without dictating when to use them: multi-source Mathlib search (semantic search via `LeanExplore`, type/name pattern search via `Loogle`, and source text search via `grep_mathlib`), an isolated `Lean REPL` for testing self-contained proof fragments, and language-server (LSP) queries for local goals, diagnostics, hover signatures, declaration definitions, and references. Because incremental edits and lookups accumulate within one continuous iteration context, `h1` achieves 74%–94% prompt-cache hit rates (compared with at most 0.5% in AxProverBase) and reduces output tokens' share of total cost from 89% to 34%.

**2. Mandatory Independent Validation & Fault-Tolerant Control Loop: keep stopping and recovery authority in the harness**

General coding agents such as native Claude Code frequently terminate early without running a formal validator, give up after a rejection, or abort when encountering transient API or Lean timeouts. In `h1`, the harness—not the model—decides when execution stops. Calling `submit_working_file` (or hitting the $T$-turn cap) first checks for compiler errors and open goals, then passes only the designated source file into an isolated validation sandbox where `SafeVerify` checks it against the immutable original statement, rejecting `sorry` placeholders, altered statements, or added axioms while accepting verified disproofs where supported.

`h1` also explicitly separates proof errors from infrastructure failures. Lean proof errors are returned to the model for in-iteration revision; REPL connection losses restart Lean and replay the exact same command without consuming an extra model sample; and edit-induced timeouts or process crashes automatically roll back the working file to its previous valid state before notifying the model. This explicit recovery policy prevents avoidable crashes from inflating `pass@k` budgets and explains why `h1` still outperforms Claude Code even when Claude Code is equipped with the exact same Lean tools via MCP.

**3. Anti-Resignation Reflection Compaction & Periodic Context Reset: balance cache reuse against context rot**

Simply extending a single conversation indefinitely cannot sustain multi-hour proof searches: setting a very large reflection interval ($T=200$) pushes cached input share to 86% but degrades solve rate due to context rot, whereas resetting every turn ($T=1$) drops cache reuse to 0.2% and roughly doubles cost per solve. `h1` resolves this trade-off by triggering a dedicated reflection LLM every moderate number of turns ($T=10$–$50$) to compact the interaction transcript, current working file, and verifier feedback into a concise summary of verified progress, lessons from failed paths, useful Mathlib lemma names, and concrete remaining obstacles.

On open conjectures, brief prompts often allow models to quit prematurely because a problem is unsolved, or allow the reflection LLM to launder unverified model claims into accepted facts. `h1`'s detailed prompts add four targeted safeguards: discouraging REPL filesystem hunting for stored answers, passing the prover's submission reason so the reflector distinguishes turn-limit checkpoints from claimed final proofs, attributing unverified mathematical beliefs explicitly to the prover rather than stating them as facts, and prohibiting the reflector from endorsing claims that a problem is impossible.

### A Worked Example
On PutnamBench problem `putnam_1972_b4` with Gemini 3 Flash under a $20 cap, the two simple loops behave dramatically differently. AxProverBase regenerates the full file after feedback and spends $20.01 across 287 builds—including 175 bad-import failures and 84 syntax errors—without solving the problem. Starting from its `import Mathlib` persistent file, `h1` reuses cached context across 20 local edits, 3 `Lean REPL` scratch tests, and 1 submission to obtain a `SafeVerify`-accepted proof at an API-equivalent cost of just $0.15 (over 130x cheaper).

## Key Experimental Results

### Main Results
Evaluated across PutnamBench (672), Putnam 2025 (12), IMO 2026 (6), FATE-X (100), FormalQualBench (23), and FC100-solved (100) using API-equivalent dollar cost (SOTA cutoff: August 27, 2026):

| Dataset & Size | Ours (`h1`) | Ours Solved / Cost | Representative Baseline | Baseline Solved / Cost |
|----------------|-------------|--------------------|-------------------------|------------------------|
| PutnamBench (672) | `h1` + DeepSeek V4 Flash (`pass@1`) | 598 (89.0%) / $1.08/prob | Goedel-Architect + DeepSeek V4 Flash/Pro (`pass@4`) | 597 (88.8%) / $1.47/prob |
| PutnamBench (672) | `h1` + GPT-5.5 (`pass@1` / +8 retries) | 670 (99.7%) / $9.17/prob; 672 (100%) / $17.86/prob | Humanfia + GPT-5.5 / Aleph Prover | 670 / $44.60/prob; 672 / $74.00/prob |
| Putnam 2025 (12) | `h1` + GPT-5.2 (`pass@1`) | 12/12 / $565 total ($81.52 on A5) | Numina full multi-model workflow | 12/12 / $1,800 cap ($1,000 budget on A5) |
| IMO 2026 (6) | `h1` + GPT-5.6 Sol (`T200`) | 6/6 / $8.07/prob | Humanfia + GPT-5.6 Sol | 6/6 / $21.23/prob |
| FATE-X (100) | `h1` + GPT-5.6 Sol (`pass@1`) | 90/100 / $38/prob (SOTA) | `h1` + Gemini 3.1 Pro / Leanstral 1.5 | 81/100 ($113/prob) / 34/100 |
| FC100-solved (100) | `h1` + GPT-5.6 Sol (`pass@1`) | 78/100 (matches 66 below $9 cap, SOTA) | DM prover agent / AlphaProof | 66/100 ($100 cap) / 50/100 |
| FormalQualBench (23) | `h1` + Opus 4.8 / GPT-5.6 Sol (no cap) | 13/23 ($49.46) / 14/23 ($26.38) | MerLean + Opus 4.7 (no cap) | 10/23 / $118.35 |
| 5 Open Erdős Problems | `h1` + Gemini 3.1 Pro (`pass@1`) | 82.5% / $121 cond. ($138 incl. failures) | APN basic (`pass@3`) / full APN | 75.4% ($191) / 76.0% ($317) |

Beyond benchmarks with known solutions, running `h1` + GPT-5.6 Sol on 236 open targets from Formal Conjectures settled eight open problems (variants of Erdős 138 and 337, OEIS A108081/A211417/A022030, existence of an $\text{AME}(9,10)$ state for Open Quantum Problem 35, and Written on the Wall II conjectures 100 and 314) and exposed multiple benchmark misformalizations via short disproofs (such as a missing Hausdorff hypothesis in the Poincaré conjecture).

### Ablation Study
Controlled ablations from Section 4 and Appendices E/F isolate the impact of interface design, loop persistence, tools, reflection, turn intervals, and reasoning effort:

| Ablation Axis | Config | Metric (Solved / Cost) | Note |
|---------------|--------|------------------------|------|
| Simple-loop interface (Putnam100, Gemini 3 Flash, $20) | `h1` vs. AxProverBase | 69/100 ($9.00) vs. 18/100 ($17.39) | `h1` reuses 78.8% cached input (34% output cost) vs. 0.04% (89% output cost) |
| Loop control & recovery (Putnam100 / FATE-X, Opus 4.8) | Native Claude Code → +MCP tools → `h1` | 81/63 → 95/73 → 99/83 | Exposing validation fixes premature stops; enforced repair avoids stagnant resubmits |
| Tool suite (Putnam100 / FATE-X) | Working-file only vs. full tools | 49/49 vs. 69/63 | Any single search tool or REPL recovers most gain; dropping one tool costs at most 4 solves |
| Reflection (PutnamBench, DeepSeek V4 Flash) | With vs. without reflection | 598 (89.0%, $1.08) vs. 554 (82.4%, $1.96) | Reflection adds +6.6 percentage points while nearly halving per-problem cost |
| Reflection interval $T$ (Putnam100 / FATE-X) | $T=1$ vs. $T=10$ vs. $T=200$ | 50/39 → 72/65 → 60/52 | $T=1$ loses cache reuse; $T=200$ hits 86% cache but degrades from context rot |
| Reasoning effort (Putnam100, Gemini 3.1 Pro) | Low vs. High effort | 89/100 ($20.63) vs. 99/100 ($5.34) | Thinking more per turn cuts failed builds, solving more at nearly 1/4 the cost |
| Reflection input (Putnam100 / FATE-X) | Full transcript vs. distilled final attempt | 69/63 ($9.00/$26.02) vs. 67/64 ($9.17/$25.96) | 90%–95% lower reflector input cost is offset by 7.3%–9.6% higher prover-call cost |

### Key Findings
- **Single longer attempts can outperform repetition**: On five open Erdős problems, extending a single `h1` attempt (`pass@1`) reaches 82.5% at $138 mean spend including failures, Pareto-dominating full AlphaProof Nexus, APN basic `pass@3`, and even `h1`'s own `pass@3` ($202).
- **Simplicity alone is insufficient; interface efficiency drives multi-fold gaps**: Persistent incremental editing, pre-imported Mathlib, prompt caching, and harness-enforced validation account for the largest gains, whereas individual search tools are largely interchangeable as long as lookup or scratch-checking exists.
- **Thinking more per turn is the highest-leverage compute allocation**: Raising Gemini 3.1 Pro's reasoning effort on Putnam100 boosts solves from 89 to 99 while slashing mean cost from $20.63 to $5.34 via far fewer failed compilations.
- **Model progress flows directly into an unchanged simple loop**: Where `h1` + Opus 4.7 initially trailed MerLean + Opus 4.7 on FormalQualBench (9 vs. 10 solves), swapping in Opus 4.8 without changing the harness overtakes MerLean (13 vs. 10) at less than half the cost ($49.46 vs. $118.35).

## Highlights & Insights
- **Cost-normalized Pareto curves as a new ATP evaluation standard**: By showing that unbudgeted `pass@1` comparisons obscure huge compute disparities and plotting solve rates against API-equivalent dollar cost including failures, the paper sets a rigorous evaluation template for test-time scaling agents.
- **Sharp separation between environment interface engineering and search-workflow prescription**: Rather than rejecting all human engineering dogmatically, the paper shows that human effort pays off most in low-friction, cache-friendly verification interfaces and fault handling, while proof strategy should be left to scaling frontier models.
- **Empirical characterization of the cache-versus-context-rot curve**: The $T=1 \to 10 \to 200$ sweep quantifies why high KV-cache hit rates (86%) do not guarantee productive search, motivating periodic high-fidelity context compaction—a lesson directly transferable to long-horizon software verification and large-codebase coding agents.
- **Anti-resignation reflection safeguards**: Explicitly distinguishing turn-limit checkpoints from final submissions, attributing unverified claims, and blocking premature resignation enables one detailed-prompt attempt to beat six brief-prompt attempts on open Erdős problems.

## Limitations & Future Work
- **Single-file scope**: `h1` operates on a single Lean source file; formalizations exceeding one context window (such as Fermat's Last Theorem or entire textbooks) will require cross-file dependency management, codebase-level validation, and unprescribed parallel multi-agent communication.
- **Lean-only toolset**: Current tools cover only Lean compilation, Mathlib search, REPL, and LSP, omitting numerical computation, simulation, visualization, and web search that can aid open mathematical discovery.
- **Black-box models and potential contamination**: Most evaluated frontier models are proprietary, making training-set exposure impossible to measure directly, although the authors mitigate this by evaluating models released before Putnam 2025 and IMO 2026.
- **Residual timeout bottlenecks on extreme problems**: Across 707 compared benchmark problems, two exceptions remain where specialized workflows still hold an edge (notably Erdős 125, where all 16 `h1` attempts hit Lean timeouts while full APN succeeds), pointing to adaptive timeout handling and model-controlled depth-vs-breadth allocation as future work.

## Related Work & Insights
- **vs Goedel-Architect / MerLean / OpenGauss**: These systems prescribe blueprint generation, lemma dependency graphs, review, and replanning in code or skill files; `h1` shows that an unprescribed loop matches or Pareto-dominates them at matched models and costs on most benchmarks while effortlessly absorbing newer models, though MerLean retained a one-problem edge on FormalQualBench under Opus 4.7.
- **vs AlphaProof Nexus (APN)**: Full APN combines LLM-rated proof-sketch evolution, parallel provers, and RL-trained AlphaProof, and its basic single-agent loop previously needed high `pass@k` repetition to compete; with an efficient Lean interface, a single extended `h1` attempt (`pass@1`) beats both APN basic `pass@3` and full APN on five Erdős problems, while still trailing full APN on timeout-prone Erdős 125.
- **vs AxProverBase / Humanfia / Claude Code**: All three are simple loops without prescribed decomposition, yet AxProverBase's full-file regeneration ruins caching and triggers heavy bad-import failures, Humanfia's shell-based fresh sessions cost 5x more on PutnamBench, and native Claude Code often halts without passing formal validation; `h1`'s controlled ablations pinpoint the exact interface and persistence choices behind these gaps.

## Rating
- Novelty: ⭐⭐⭐⭐☆ The loop itself is intentionally simple, yet applying the Bitter Lesson to ATP harness design with rigorous cost-controlled Pareto comparisons is a sharp and timely contribution.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Spans six competition, graduate, and research benchmarks plus 236 open conjectures across proprietary and open-weight models, backed by transparent cost accounting and deep ablations.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear, disciplined narrative with information-dense figures and candid reporting of failure modes, benchmark misformalizations, and limitations.
- Value: ⭐⭐⭐⭐⭐ Establishes both a strong, reproducible Lean 4 baseline and a cost-aware evaluation standard that will immediately influence ATP and verifier-guided agent research.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ACL 2025\] Local Look-Ahead Guidance via Verifier-in-the-Loop for Automated Theorem Proving](../../ACL2025/llm_reasoning/local_look-ahead_guidance_via_verifier-in-the-loop_for_automated_theorem_proving.md)
- [\[ICLR 2027\] Aligning Faithfulness for Theory-Scale Autoformalization](aligning_faithfulness_for_theory-scale_autoformalization.md)
- [\[ICLR 2026\] EvolProver: Advancing Automated Theorem Proving by Evolving Formalized Problems via Symmetry and Difficulty](../../ICLR2026/llm_reasoning/evolprover_advancing_automated_theorem_proving_by_evolving_formalized_problems_v.md)
- [\[ICLR 2026\] Mathesis: Towards Formal Theorem Proving from Natural Languages](../../ICLR2026/llm_reasoning/mathesis_towards_formal_theorem_proving_from_natural_languages.md)
- [\[ICLR 2027\] Compare to Correct: Pairwise-Guided Logit Adjustment for LLM Test-Time Scaling](compare_to_correct_pairwise-guided_logit_adjustment_for_llm_test-time_scaling.md)

</div>

<!-- RELATED:END -->
