---
title: >-
  [Paper Note] LeanPolish: Verified Supervision for Lean Proof Compression
description: >-
  [ICLR 2027][LLM Reasoning][Lean 4 Proof Compression] LeanPolish releases 33,402 kernel-verified local Lean 4 edits and ~60,000 complete-menu candidate pools, exposing search-order and deletion shortcuts while separating training gains from symbolic fixed points and frozen controls.
tags:
  - ICLR 2027
  - LLM Reasoning
  - Lean 4 Proof Compression
  - Verified Supervision
  - Neurosymbolic Theorem Proving
date: 2026-12-18
content_hash: 16af578af01a7d75
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_reasoning/leanpolish_verified_supervision_for_lean_proof_compression/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_reasoning/leanpolish_verified_supervision_for_lean_proof_compression/) for clean math rendering, diagrams, and cross-venue search.

# LeanPolish: Verified Supervision for Lean Proof Compression

**Conference**: ICLR 2027  
**arXiv**: [2609.38384](https://arxiv.org/abs/2609.38384)  
**OpenReview**: [https://openreview.net/forum?id=yRmdNlDhJS](https://openreview.net/forum?id=yRmdNlDhJS)  
**Code**: [https://github.com/paulinebourigault/leanpolish](https://github.com/paulinebourigault/leanpolish)  
**Area**: LLM Reasoning  
**Keywords**: Lean 4 proof compression, verified supervision, neurosymbolic optimization, search selection bias, formal theorem proving  
**Web**: [https://en.papernotes.org/ICLR2027/llm_reasoning/leanpolish_verified_supervision_for_lean_proof_compression/](https://en.papernotes.org/ICLR2027/llm_reasoning/leanpolish_verified_supervision_for_lean_proof_compression/)  

## TL;DR
This paper introduces LeanPolish, a symbolic Lean 4 proof-compression pipeline releasing 33,402 kernel-verified local edits and ~60,000 complete-menu candidate pools, and uses controlled evaluations to expose ordering and deletion shortcuts in search-generated supervision while isolating where neural fine-tuning genuinely improves beyond symbolic fixed points and frozen baselines.

## Background & Motivation
Large language model theorem provers such as DeepSeek-Prover-V2, Goedel-Prover-V2, Kimina-Prover, and AxiomProver now generate kernel-checked Lean 4 proofs for competition-level mathematics at scale. Correctness, however, rarely implies conciseness: proof search frequently leaves behind speculative tactic cascades, unused intermediate `have` facts, and redundant derivations. Recent proof-optimization systems such as ProofOptimizer, ImProver 2, and Lean Refactor therefore train language models on verified outputs of search, motivated by the intuition that a verified edit directly demonstrates how to improve a derivation in a specific proof state.

Yet this supervision paradigm hides a subtle tension: a Lean kernel certificate establishes only that an edit preserves the theorem, not that the resulting dataset is free of artifacts from the search procedure that produced it. When a search tries tactics in a fixed order and stops at the first success, every logged failure necessarily precedes the winning tactic in menu order, baking a trivial positional shortcut into the negatives. Likewise, evaluating a local editor only on sites where the symbolic teacher succeeded measures conditional imitation rather than autonomous discovery of compression opportunities. Without explicit controls, these selection effects can make search-generated supervision appear far more informative than the downstream evidence warrants.

To make the teacher's choices inspectable and testable, this paper builds LeanPolish, a symbolic Lean 4 compression pipeline that records replayable local edits alongside their proof states and same-state failed attempts while separating proposal generation, edit policy, and kernel verification. **Core idea: emit kernel-verified local edits with complete-menu candidate pools that eliminate first-success censoring, and evaluate learned models against symbolic fixed points, matched frozen editors, and policy-compliant filters to distinguish imitating a search policy from genuinely improving complete proofs.**

## Method

### Overall Architecture
LeanPolish takes a compiling Lean 4 proof file and outputs both a kernel-verified shortened file and structured local supervision records containing the proof state, original span, verified replacement, and same-state failed attempts. Using Lean's `InfoTree` to access elaborated proof states directly, the pipeline runs four symbolic compression phases guarded by a specificity filter; from the same core, it supports a complete-menu mode to collect unbiased candidate pools, fixed-point iteration to exhaust symbolic headroom, and verified neural hybrids or whole-proof rewriters for file-level compression.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input: Compiling Lean 4 Proof File"] --> B["Four-Phase Symbolic Pass & Specificity Filter<br/>Tactic Replacement → Fact Generalization → Cleanup"]
    B -->|Complete-Menu Mode| C["Complete-Menu Search & Unbiased Pools<br/>Evaluate All 15 Tactics & Log Every Outcome"]
    B -->|Single Pass / Fixed Point| D["Shortcut-Controlled Evaluation Protocol<br/>Deletion Split, Order Controls & Goal Ablation"]
    C --> D
    B -->|Remaining Sites + Proof Pairs| E["Verified Hybrid & Whole-Proof Rewriting<br/>Local Neural Proposals / Full Rewrite + Joint Check"]
    E --> F["Output: Kernel-Verified Proof & Supervision Records"]
```

### Key Designs

**1. Four-Phase Symbolic Pass & Specificity Filter: Separating Correctness from Maintainability Policy**

Existing symbolic utilities such as Mathlib's `linter.unusedTactic` only prune top-level no-op tactics and leave substantial redundancy untouched. LeanPolish inspects the elaborated `InfoTree` and applies four ordered phases: first, at every goal-closing leaf tactic, it tests a fixed 15-entry menu (`rfl`, `ring`, `abel`, `norm_num`, `norm_cast`, `positivity`, `decide`, `linarith`, `omega`, `field_simp`, `contradiction`, `ext`, `gcongr`, `tauto`, and `simp?` squeezed to `simp only [...]`, with 5 s timeouts on expensive tactics), skipping non-shorter candidates and falling back to bounded `exact?`; second, it groups near-duplicate `have` blocks via anti-unification into shared parameterized local facts, retaining a merge only if it saves net bytes and passes a dependency filter requiring strictly fewer local free variables than the union of the original proofs; third, it builds a usage graph to delete unreferenced `have` blocks; and fourth, it runs Lean's default linters (up to three rounds) to strip never-executed or no-op arms from `<;>` chains.

Crucially, tactic replacement decouples verification from preference via an explicit specificity filter. Tactics are partitioned into tiers so that witness-bearing tactics supplied by the author (`exact`, `rw`, `apply`, `refine`, `cases`, `induction`, `calc`, `conv`, etc.) are never replaced unless the original span is a multi-step block, and specialized decision procedures are never replaced by more general automation (e.g., `ring` may only be replaced by `rfl`, and `norm_num` never by `simp`). Every edited file is re-elaborated in-process and, for benchmark and frontier corpora, re-compiled in a fresh `lake env lean` process; if joint verification fails, the pipeline falls back to a compiling subset of edits while leaving theorem statements untouched.

**2. Complete-Menu Search & Unbiased Pools: Removing First-Success Ordering Leakage**

When symbolic search stops at its first success, every logged failed sibling simply means "tried earlier in the fixed menu and failed," while tactics later in the menu remain unobserved. The authors show that this censoring creates a catastrophic ranking shortcut: across 718 held-out candidate groups from first-success logs, a model-free rule that ignores the goal and always picks the candidate latest in menu order achieves 100% top-1 accuracy.

To eliminate this artifact, LeanPolish introduces a `--complete-menu` mode that runs all 15 menu entries at every site at only 1.1–1.3× the search time. Each pool separately records the winning candidate, other valid candidates, Lean kernel failures, timeouts, policy rejections, and length skips, defining the target as the shortest valid, filter-passing candidate (with ties broken by menu order). Although complete-menu search yields no extra token compression over first-success search, its 2.2–3.4 valid candidates per site (with at least two valid options at 55–74% of sites) completely break the positional shortcut and force rankers to rely on actual proof-state information.

**3. Shortcut-Controlled Evaluation Protocol: Isolating True Learning from Search Artifacts**

Aggregate metrics on verified edits easily conflate trivial formatting cues with mathematical reasoning. The paper therefore establishes a four-part evaluation protocol. First, for conditional local editing at teacher-selected sites, deletion sites are reported separately from tactic-replacement sites: 558 of the 1,406 held-out sites are deletions where the prompt contains no local goal, so a zero-model rule that outputs `<DELETE>` whenever the no-goal marker appears matches all 558 references and accounts for 90% of the fine-tuned model's token savings on Putnam 2025.

Second, on complete-menu ranking pools, the protocol benchmarks learned rankers against menu-order heuristics, per-tactic priors, frozen log-probability baselines, and a goal-ablated ranker trained without the goal state to quantify state-dependent signal. Third, for whole-file compression, the symbolic pass is iterated to a fixed point (4–8 rounds, each freshly verified) so that single-pass timeouts or cascading edits are not misattributed to neural components. Fourth, neural local editors are paired with matched frozen few-shot controls under the identical sampling and verification loop, evaluated both with and without the specificity filter to separate genuine search expansion from policy relaxation.

**4. Verified Hybrid & Whole-Proof Rewriting: Transferring Local Supervision to Full Files**

To test whether local supervision improves complete proofs without teacher-supplied edit sites, the paper studies two neural integration schemes. In verified hybrid compression (Algorithm 2), LeanPolish first compresses the input file, extracts all remaining tactic sites and their goal states, and queries a 7B local editor (fine-tuned or frozen few-shot) for multiple shorter replacement proposals per site. Each candidate splice is verified independently in a fresh Lean process, and a non-overlapping, maximum-savings compatible subset is applied and jointly re-verified (shrinking the subset if edits interfere). Alternating LeanPolish and the trained editor for 2–3 rounds further compounds file-level compression.

In parallel, whole-proof rewriting directly fine-tunes a 7B model on LeanPolish's original-to-shortened full-file proof pairs so that it rewrites an entire Lean proof in one pass without explicit site extraction, using $k=16$ samples screened by full-file compilation.

### A Worked Example
Consider `putnam_1975_a1` from PutnamBench, where the goal is $\uparrow n = (\uparrow a^2 + \uparrow a)/2 + (\uparrow b^2 + \uparrow b)/2$ and the original span is `simpa [add_assoc] using h1`. Under first-success search, the first seven menu entries (`rfl` through `decide`) fail kernel checking and are logged as negatives, and the eighth entry `linarith` (8 characters) closes the goal and halts search; on such logs, picking the last tried candidate is trivially 100% accurate. Under complete-menu search, LeanPolish continues through the remaining seven entries, discovering that `omega` (5 characters), `gcongr`, and `tauto` also close the goal, thereby labeling `omega` as the shortest valid target and recording complete outcomes for all 15 tactics.

Policy compliance plays an equally concrete role in hybrid compression. On PutnamBench `putnam_1993_a2`, the neural editor simplifies a verbose `nlinarith` call with four redundant hints to `linarith` (saving 37 tokens), which passes both compilation and the specificity filter. On an AxiomProver proof, however, the trained editor replaces an explicit term `exact ⟨fun ⟨h1, h2⟩ => ⟨h2, h1⟩, ...⟩` with `tauto` (saving 27 tokens)—a kernel-valid shortening that violates LeanPolish's policy against replacing explicit witnesses with automation and is therefore excluded in policy-matched evaluations.

### Loss & Training
Whole-corpus compression is measured with a Lean-aware token counter (ignoring whitespace and comments, counting identifiers, literals, and multi-character operators as single tokens) weighted by original file length:

$$\text{Token Reduction (\%)} = 100 \cdot \frac{\sum_{f \in \mathcal{F}} \left[L(f) - L(\hat{f})\right]}{\sum_{f \in \mathcal{F}} L(f)}$$

where $L(f)$ is the token count of input file $f$ and $\hat{f}$ is the verified output ($\hat{f}=f$ if no shortened proof compiles).

All neural models are fine-tuned with BF16 LoRA on a single H100 using `DeepSeek-Prover-V2-7B` and the general-purpose code model `Qwen2.5-Coder-7B-Instruct`. For local editing SFT, deduplicating the 27,517 Goedel-Workbook and Mathlib edits and removing 112 goal-hash overlaps yields 17,099 training and 437 validation edits (LoRA $r=32, \alpha=64$, learning rate $10^{-4}$ with cosine schedule and 3% warmup, effective batch size 64, 2 epochs, under one H100-hour). DPO initializes from DeepSeek SFT and trains for 1 epoch on 16,839 same-attempt accepted/failed pairs ($r=16, \beta=0.1$, learning rate $10^{-5}$). The complete-pool pointwise ranker attaches two heads (validity and optimality) to `DeepSeek-Prover-V2-7B` ($r=16$) and trains for 1 epoch on 80,343 candidates subsampled from 13,290 Goedel states. The whole-proof rewriter trains on 7,708 Goedel-Workbook proof pairs (11% unchanged, output-only loss, $r=32, \alpha=64$, 2 epochs, 67 GPU-minutes) and decodes with $k=16$ samples ($T=0.7, p=0.95$).

## Key Experimental Results

### Main Results
Table 4 below compares whole-file Lean-verified token reduction (%) across three held-out proof sources on exact input-file lists (unshortened files count as 0%).

| Category & Method | AxiomProver (12) | PutnamBench (19) | miniF2F-99 |
|---|---|---|---|
| **Symbolic only: LeanPolish (release run)** | 1.31% | 6.14% | 20.02% |
| **Symbolic only: LeanPolish (clean rerun)** | 1.41% | 11.91% | 20.52% |
| **Symbolic only: LeanPolish fixed point** | 1.76% | 16.07% | **29.76%** |
| Neural only: frozen whole-proof rewrite ($k=16$) | 1.04% ($k=4$) | 2.76% | 12.52% |
| Neural only: trained whole-proof rewrite (LeanPolish pairs) | — | 5.53% | 16.36% |
| Hybrid (Alg. 2): release + frozen few-shot DeepSeek | 3.66% | 9.31% | 23.14% |
| Hybrid (Alg. 2): release + frozen few-shot (filtered) | 3.66% | 9.30% | 23.13% |
| Hybrid (Alg. 2): release + trained DeepSeek | 3.65% | 9.02% | 22.41% |
| Hybrid (Alg. 2): release + trained DeepSeek (filtered) | 2.38% | 8.04% | 21.37% |
| Hybrid (Alg. 2): release + trained Qwen2.5-Coder | 4.00% | 11.38% | — (23.76% on all 351) |
| Composed: LeanPolish (release) → frozen rewrite | 2.34% ($k=4$) | 7.88% | 27.58% |
| Composed: LeanPolish (release) → trained rewrite | — | 8.36% | 27.13% |
| **Composed: LeanPolish ↔ trained editor, alternated** | **5.05%** (2 rounds) | **20.25%** (3 rounds) | — |

For conditional local editing at teacher-selected sites (Table 2; 1,184 / 80 / 142 total sites and 747 / 43 / 57 tactic-replacement sites across miniF2F / PutnamBench-verified / Putnam 2025), separating deletions from tactic replacements clarifies what fine-tuning learns:

| Method | miniF2F All / Tac. (%) | PutnamBench All / Tac. (%) | Putnam 2025 All / Tac. (%) |
|---|---|---|---|
| Reference (LeanPolish pipeline) | 94.6 / 91.6 | 88.8 / 79.1 | 84.5 / 61.4 |
| Delete rule (no model, no-goal marker) | 36.8 / 0.0 | 46.3 / 0.0 | 59.9 / 0.0 |
| DeepSeek-Prover-V2-7B, frozen 0-shot | 0.1 / 0.1 | 0.0 / 0.0 | 0.0 / 0.0 |
| DeepSeek-Prover-V2-7B, 4-shot | 36.9 / 4.7 | 48.8 / 4.7 | 53.5 / 0.0 |
| Qwen2.5-Coder-7B, 4-shot | 46.9 / 17.9 | 48.8 / 7.0 | 59.2 / 12.3 |
| **DeepSeek-Prover-V2-7B, SFT** | **86.7 / 79.0** | **86.3 / 74.4** | **79.6 / 49.1** |
| Qwen2.5-Coder-7B, SFT | 84.5 / 75.5 | 82.5 / 67.4 | 76.8 / 42.1 |
| DeepSeek-Prover-V2-7B, DPO | 84.5 / 75.6 | 85.0 / 72.1 | 73.2 / 33.3 |

### Ablation Study
On the unbiased complete-menu ranking pools (Table 3; 2,388 held-out states with at least one acceptable candidate), removing ordering leakage and ablating the goal state produce sharp contrasts:

| Ranking Method | Complete-Pool Top-1 (%) | Note |
|---|---|---|
| Last in menu order | 0.0 | 100.0% on biased first-success groups; collapses to 0% here |
| First in menu order | 11.6 | Fixed menu-order baseline |
| Random | 8.2 | Uniform random choice |
| Per-tactic prior | 22.6 | Strongest context-free heuristic |
| Frozen Qwen-32B log-prob | 28.3 | Frozen large-model scoring |
| Frozen DeepSeek-7B log-prob | 36.9 | Strongest frozen baseline |
| Trained ranker, no goal | 51.0 | Dropping goal costs 19.1 points (95% CI: 15.2–22.7) |
| **Trained ranker (full input)** | **70.1** | 95% CI 66.3–73.9; validity AUROC 0.968 |
| Ref.: verifier, first success | 76.9 | Runs actual Lean verification in menu order |

In symbolic phase ablations on a random 500-file Goedel-Workbook slice (Table 9), the full pipeline reduces tokens by 6.58% (167 files shortened): disabling tactic replacement drops savings to 3.86% (108 files), disabling unused-fact removal or cleanup drops savings to 5.40% and 5.34%, while disabling local generalization (6.61%) or its dependency filter (6.58%) leaves aggregate savings unchanged. On a `have`-rich slice, disabling unused-fact removal collapses reduction from 9.08% to -0.23%.

### Key Findings
- **First-success logs admit a 100% positional shortcut**: Picking the last tactic in menu order achieves 100% top-1 accuracy on biased first-success groups without reading the goal, then drops to 0.0% on complete pools where the trained ranker reaches 70.1% and loses 19.1 points without the goal state—confirming genuine state-dependent signal once censoring is removed.
- **Symbolic fixed points are an essential baseline**: Rerunning LeanPolish without resource contention and iterating to a fixed point lifts miniF2F-99 savings from 20.02% to 29.76% (27.5% across all 351 miniF2F files), outperforming every tested neural hybrid on that benchmark; comparing only against a single symbolic pass severely overstates neural gains.
- **Hybrid local-editing gains need not come from fine-tuning**: Under the same sampling and verification loop, a frozen 4-shot DeepSeek editor matches or slightly edges out the fine-tuned DeepSeek editor across all three sources (3.66% / 9.31% / 23.14% vs. 3.65% / 9.02% / 22.41%). Moreover, 526 of 753 in-menu AxiomProver edits by the trained editor violate the specificity filter; enforcing the filter drops its savings from 3.65% to 2.38%.
- **Whole-proof rewriting shows the clearest supervision benefit**: Fine-tuning on 7,708 LeanPolish proof pairs doubles verified reduction on PutnamBench from 2.76% to 5.53%, raises miniF2F-99 reduction from 12.52% to 16.36%, and boosts the rate of valid shorter samples from 16% to 62%; however, no consistent training gain remains when rewriting runs after LeanPolish.
- **General code models suffice and one-round self-training regresses**: `Qwen2.5-Coder-7B` outperforms `DeepSeek-Prover-V2-7B` in hybrid compression across all three sources without theorem-proving pretraining. Conversely, one round of self-training on 372 newly discovered verified edits from 5,472 unchanged sites lowers held-out tactic-site success from 74.9% to 72.9% (all new edits) or 70.7% (filter-compliant non-deletions).

## Highlights & Insights
- **Separating kernel validity from unbiased supervision**: Formal-methods research often equates compiler-verified trajectories with clean training signals. By demonstrating both a 100% menu-order shortcut and a deletion marker accounting for 90% of Putnam 2025 savings, the paper proves that verification certifies correctness but not the absence of search-policy leakage.
- **Low-overhead complete-menu debiasing**: Evaluating all 15 menu tactics costs only 1.1–1.3× the time of first-success search yet yields ~60,000 complete candidate pools with explicit failure, timeout, and policy labels, creating a clean testbed for tactic ranking and timeout modeling.
- **A transferable control blueprint for verifier-gated learning**: The trio of controls introduced here—symbolic fixed-point baselines, matched frozen generate-and-verify models, and shared edit-policy filters—transfers directly to learned compiler superoptimization, automated code refactoring, and expert-iteration pipelines in any verifiable domain.

## Limitations & Future Work
- **Small whole-file sample sizes and unmatched compute budgets**: Whole-file evaluations cover only 12 AxiomProver and 19 PutnamBench proofs using a single trained checkpoint per setting (three-seed variance is checked only for conditional local editing), and composed pipelines differ in model calls, verification cost, and iteration counts rather than being strictly compute-normalized.
- **Length-centric metrics without human maintainability evaluation**: Compression is judged purely by Lean token counts and adherence to hand-crafted specificity tiers, leaving human readability, proof maintenance cost, and downstream theorem-proving utility untested.
- **Symbolic search bounds and implementation edge cases**: Symbolic outcomes fluctuate with machine load via per-candidate and per-file time budgets (e.g., 6.14% release run vs. 11.91% clean rerun on PutnamBench), and one 103 KB Aristotle IMO 2025 file triggers a deterministic out-of-range indexing error. Future work can broaden semantic refactoring operators and evaluate compute-matched neural search aimed squarely at surpassing symbolic fixed points.

## Related Work & Insights
- **vs ProofOptimizer / ImProver 2**: Both train 7B whole-proof optimizers via RL or preference-based expert iteration to maximize end-to-end compression. LeanPolish instead audits the verified supervision behind such pipelines at local-edit granularity, showing how search-order bias and policy relaxation affect evaluation while offering a complementary symbolic preprocessor.
- **vs Mathlib `linter.unusedTactic` / AXLE `simplify_theorems`**: Existing symbolic passes focus on removing unused tactics or `have` statements, achieving $\le 0.01\%$ token reduction for `linter.unusedTactic` on the tested Mathlib 4.21 and Goedel-Prover-V2 inputs. LeanPolish adds specificity-filtered tactic replacement across a 15-tactic menu and local fact anti-unification, reaching up to 19.72% single-pass (27.5% fixed-point) reduction on miniF2F.
- **vs BFS-Prover / APRIL / APOLLO**: Prior work uses compiler-rejected tactics for DPO (BFS-Prover), synthetic mutations for proof repair (APRIL), or verify-splice-recombine loops for proving (APOLLO). LeanPolish diagnoses the ordering shortcut inherent in search-ordered failure logs while adapting the verify-splice-recombine loop to compress already-correct proofs.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Sharp methodological insight separating kernel verification from unbiased supervision, backed by practical complete-menu debiasing.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive controls across five proof sources, frontier releases, goal ablations, symbolic fixed points, frozen baselines, and policy filters.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally disciplined and transparent, clearly stating scope boundaries, timing sensitivity, negative self-training results, and robustness bugs.
- Value: ⭐⭐⭐⭐⭐ Releases 33,402 verified local edits, 65,596 failures, and ~60,000 complete pools that raise the evaluation bar for neurosymbolic proof optimization.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] Process-Verified Reinforcement Learning for Theorem Proving via Lean](../../ICLR2026/llm_reasoning/process-verified_reinforcement_learning_for_theorem_proving_via_lean.md)
- [\[ICLR 2027\] When Updating Stops Being Learning: Rethinking LLM Self-Evolution via learnable information gain](when_updating_stops_being_learning_rethinking_llm_self-evolution_via_learnable_i.md)
- [\[ICLR 2027\] Train for Many, Update with One: Improving Multi-Sample Reasoning via Fenchel-Bregman Posterior Learning](train_for_many_update_with_one_improving_multi-sample_reasoning_via_fenchel-breg.md)
- [\[ICLR 2027\] Test-Time Adaptation of Reasoning Strategies with Bayesian Nonparametric Memory](test-time_adaptation_of_reasoning_strategies_with_bayesian_nonparametric_memory.md)
- [\[ICLR 2027\] Aligning Faithfulness for Theory-Scale Autoformalization](aligning_faithfulness_for_theory-scale_autoformalization.md)

</div>

<!-- RELATED:END -->
