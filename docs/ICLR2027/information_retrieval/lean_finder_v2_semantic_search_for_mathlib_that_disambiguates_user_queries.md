---
title: >-
  [Paper Note] Lean Finder V2: Semantic Search for Mathlib That Disambiguates User Queries
description: >-
  [ICLR 2027][Information Retrieval & RAG][Mathlib Semantic Search] Lean Finder V2 disambiguates short Mathlib queries via retriever-guided adversarial RL and GEPA query rewriting, lifting MathlibQR Recall@10 by 14% relative and FATE-H pass rate to 39.3%.
tags:
  - ICLR 2027
  - Information Retrieval & RAG
  - Mathlib Semantic Search
  - Query Disambiguation
  - Adversarial RL
date: 2026-12-19
content_hash: e85eb1b0df7db707
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/information_retrieval/lean_finder_v2_semantic_search_for_mathlib_that_disambiguates_user_queries/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/information_retrieval/lean_finder_v2_semantic_search_for_mathlib_that_disambiguates_user_queries/) for clean math rendering, diagrams, and cross-venue search.

# Lean Finder V2: Semantic Search for Mathlib That Disambiguates User Queries

**Conference**: ICLR 2027  
**arXiv**: [2610.30843](https://arxiv.org/abs/2610.30843)  
**OpenReview**: [https://openreview.net/forum?id=WyVkkjeYVr](https://openreview.net/forum?id=WyVkkjeYVr)  
**Paper**: [Lean Finder V2 Project Page](https://leanfinder.github.io)  
**Area**: Information Retrieval & RAG  
**Keywords**: Mathlib semantic search, query disambiguation, adversarial reinforcement learning, query rewriting, formal theorem proving  
**Web**: [https://en.papernotes.org/ICLR2027/information_retrieval/lean_finder_v2_semantic_search_for_mathlib_that_disambiguates_user_queries/](https://en.papernotes.org/ICLR2027/information_retrieval/lean_finder_v2_semantic_search_for_mathlib_that_disambiguates_user_queries/)  

## TL;DR
Lean Finder V2 is a semantic search framework for Lean 4's Mathlib that uses retriever-guided adversarial RL to synthesize over 600K labeled short, ambiguous queries and disambiguates user intent at both the model level (contrastive fine-tuning) and input level (GEPA-optimized query rewriting), achieving a 14% relative Recall@10 gain on MathlibQR and raising Claude Code's FATE-H proof pass rate to 39.3%.

## Background & Motivation
As Lean 4 and its central library Mathlib have grown past 400,000 theorems and definitions across roughly 10,000 files, reliable semantic theorem search has become essential infrastructure for both human mathematicians and formal-reasoning agents (such as Numina-Lean-Agent, Hilbert, and Claude Code). In practice, however, real-world search queries are concise and heavily underspecified: deployment logs show that human and coding-agent queries have median lengths of only 16 and 15 tokens, typically stating isolated properties, notation fragments, aliases, or partial hypotheses while leaving full mathematical concepts and Mathlib naming conventions implicit. By contrast, existing Lean search engines (such as LeanSearch V2, LeanExplore, LeanDojo, and Lean Finder V1) train and index primarily on detailed statement informalizations (median length 82 tokens) or static context-rich queries, causing every prior system to suffer a marked drop on short, ambiguous queries compared to context-rich ones.

The root cause of this ambiguity gap is a data bottleneck rather than insufficient model capacity: labeled pairs of realistic short queries and ground-truth Mathlib declarations are scarce. Prior attempts such as Lean Finder V1 mined user-intent clusters from Zulip discussions to synthesize queries, yet those queries are generated statically without feedback from the retriever's current failure modes and still have a median length of 34 tokens. Naively prompting an LLM to generate shorter queries runs into two opposing failure modes: either the queries are too easy for the retriever to learn from, or the generator creates artificial difficulty by dropping essential mathematical conditions, yielding noisy, misaligned supervision.

This paper attacks the data bottleneck directly so that the same high-quality synthetic ambiguous queries can power disambiguation at both the model and input levels. **Core idea: train a query generator via retriever-guided adversarial RL with a multiplicative alignment gate to synthesize declaration-faithful yet challenging short queries, then reuse this 600K+ synthetic corpus for both multi-round contrastive retriever fine-tuning and GEPA-based query-rewriting prompt optimization.**

## Method

### Overall Architecture
Lean Finder V2 organizes query disambiguation into two complementary stages built on the same synthetic corpus. At the model level, an 8B dense retriever is first initialized on large-scale context-rich data (Round 0) and then improved through two alternating rounds of adversarial RL query generation, large-scale sampling (300K+ short queries per round), and masked contrastive retraining. At the input level, the resulting 600K+ synthetic query-declaration pairs are reused with the frozen Lean Finder V2 retriever as a ranking oracle to evolve a single general-purpose query-rewriting prompt via GEPA, making implicit mathematical context explicit before retrieval.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400, 'subGraphTitleMargin': {'top': 8, 'bottom': 16}}}}%%
flowchart TD
    A["Mathlib Declarations +<br/>Context-Rich Corpus"] --> B["Round 0 Retriever<br/>Qwen3-Embedding-8B Masked InfoNCE"]
    subgraph M["Model-Level Adversarial Training (2 Alternating Rounds)"]
        direction TB
        C["Adversarial Query Generation & Composite Reward<br/>Alignment Gate × Rank Difficulty - Length Penalty"] --> D["Expert Query Anchoring & Multi-Round Optimization<br/>CHORD Hybrid SFT/GRPO → Retrain Retriever"]
    end
    B --> C
    D -->|Updated Rank Feedback| C
    D --> E["600K+ Synthetic Ambiguous Queries<br/>+ Lean Finder V2 Retriever"]
    E --> F["GEPA Query-Rewriting Optimization on Synthetic Data<br/>Rank-Based Scalar Score + Reflective Prompt Evolution"]
    F --> G["Inference: Rewrite Query → Retrieve<br/>(Optional Qwen3-Reranker-8B)"]
```

### Key Designs

**1. Adversarial Query Generation & Composite Reward: targeting retriever blind spots without semantic drift**

Prompting a language model to emit short queries for a Mathlib declaration either produces easy paraphrases that the retriever already ranks at the top, or encourages reward hacking where the generator omits defining hypotheses to push the target rank down. To resolve this tension, the authors train a Qwen3-4B query generator with GRPO over 2,000 diverse Mathlib statements per round (sampling $G=8$ candidate queries per declaration) using a retriever-guided composite reward:

$$r(q, d) = \max\left\{0,\; j(q, d)\, f_{\mathrm{rank}}(k) - \lambda_{\mathrm{len}}\, p_{\mathrm{len}}(L)\right\}$$

Invalid output formats receive zero reward. The key safeguard is the binary alignment gate $j(q, d) \in \{0, 1\}$, judged by GPT-OSS-120B, which multiplies rather than adds to the difficulty term so that faithfulness to the target declaration is an absolute prerequisite (a 100-pair audit shows 98% agreement with human labels and a 2.5% false-positive rate). The rank difficulty term $f_{\mathrm{rank}}(k)$ is calibrated directly to deployment retrieval depths: targets already ranked at $k \le 5$ earn zero reward because over 98.7% of real requests inspect at least 5 results; ranks $5 < k \le 30$ follow a logarithmic ramp $\log(k/5)/\log(30/5)$; ranks $30 < k \le 100$ saturate at 1; and $k > 100$ resets to zero to exclude severely underspecified queries that lose target-identifying signal. A soft length penalty $p_{\mathrm{len}}(L)$ starts above 40 tokens (beyond the 90th percentile of real human and agent queries), ramps linearly to 50 tokens, and is weighted by $\lambda_{\mathrm{len}}=0.15$ to prevent padding-based difficulty inflation.

**2. Expert Query Anchoring & Multi-Round Optimization: matching deployment phrasing and tracking an evolving retriever**

Alignment and rank rewards alone do not teach the generator the concise shorthand, notation snippets, and partial-hypothesis phrasing used by human mathematicians and coding agents in practice; meanwhile, a fixed generator quickly becomes stale once the retriever adapts. To anchor query style in Round 1, the authors collect real unlabeled queries from human and coding-agent interactions via `lean-lsp-mcp`, retrieve top-50 candidates, and use Claude Opus 5 to identify ground-truth declarations (keeping 2,000 strictly deduplicated expert pairs isolated from all evaluation sets). Round 1 then optimizes a CHORD hybrid objective $\mathcal{L}_{\mathrm{hybrid}} = (1-\mu)\mathcal{L}_{\mathrm{GRPO}} + \mu\mathcal{L}_{\mathrm{SFT}}$, decaying $\mu$ from 0.9 to 0.05 over 30 steps to transition smoothly from supervised style anchoring to on-policy RL.

After Round 1, the generator synthesizes ~307K short queries (median length 15 tokens) across Mathlib declarations, which are combined with the context-rich corpus to retrain the retriever using masked InfoNCE: any in-batch negative whose cosine similarity exceeds the labeled positive by more than margin $m=0.1$ is masked out to suppress false-negative penalties among closely related Mathlib declarations. In Round 2, the generator starts from the style-aligned Round 1 checkpoint, drops the static SFT term, and runs pure GRPO against the updated Round 1 retriever to expose its new failure modes, generating another ~307K queries (median length 14 tokens) to train the final Lean Finder V2 retriever on over 600K synthetic pairs.

**3. GEPA Query-Rewriting Optimization on Synthetic Data: surfacing implicit mathematical context at the input**

Even with an adversarially trained retriever, many real queries hide the canonical Mathlib concept name behind raw symbols or equations. Existing rewriting endpoints (such as LeanSearch and LeanDex augmentations) often over-elaborate or hallucinate adjacent theorem names, hurting retrieval accuracy. Because the adversarial pipeline already yields labeled short queries paired with ground-truth declarations, the authors reuse a 200-example subset (split evenly into feedback and Pareto sets) to optimize a single rewriting prompt via GEPA, using DeepSeek-V4.1-Flash as both rewriter and reflection model against the fixed Lean Finder V2 retriever.

At each optimization step, GEPA samples a non-dominated prompt from the candidate pool, rewrites a minibatch of 3 feedback queries, and scores each rewrite with a rank-based scalar objective that balances absolute retrieval rank against improvements over both the original query and the seed-prompt rewrite:

$$s_i(p) = \frac{\lambda_{\mathrm{abs}}}{\log_2(\mathrm{rank}_i(p)+1)} + \lambda_{\mathrm{orig}}\frac{\mathrm{rank}_i^{\mathrm{orig}}}{\mathrm{rank}_i^{\mathrm{orig}}+\mathrm{rank}_i(p)} + \lambda_{\mathrm{seed}}\frac{\mathrm{rank}_i^{\mathrm{seed}}}{\mathrm{rank}_i^{\mathrm{seed}}+\mathrm{rank}_i(p)}$$

with $\lambda_{\mathrm{abs}}=0.5$ and $\lambda_{\mathrm{orig}}=\lambda_{\mathrm{seed}}=0.25$. Alongside the scalar score, the reflection model receives rich diagnostic text—the target declaration, informal description, original query, current and seed rewrites, all three ranks, and the top-10 retrieved declarations—and proposes a reusable prompt revision. Revisions are accepted only if they strictly improve the minibatch mean score, then evaluated on the Pareto set; after the evaluation budget ($B=1{,}000$), the prompt with the highest mean Pareto score is deployed for all queries.

### A Worked Example
In the Appendix J case study targeting `CategoryTheory.Adjunction.homEquiv_naturality_left`, the user's original query states the exact adjunction equation but leaves the meaning of $\Phi$ implicit, placing the target at rank 7. The unoptimized seed prompt merely prepends "lemma that," leaving the target at rank 7. LeanSearch augmentation replaces the exact equation with a verbose paraphrase and mislabels it as a "Left Triangle Identity" (which in Mathlib refers to unit/counit identities), dropping the target to rank 8. LeanDex augmentation injects broad natural-transformation background without naming the hom-set equivalence, pushing the target down to rank 16. By contrast, the GEPA-optimized prompt preserves the exact equation and adjunction setting while adding only the missing canonical clarification—identifying $\Phi$ as `Adjunction.homEquiv` and the equation as its left naturality—lifting the target from rank 7 to rank 1.

### Loss & Training
- **Retriever fine-tuning**: Initialized from `Qwen3-Embedding-8B` and trained with masked InfoNCE (temperature $\tau=0.1$, false-negative margin $m=0.1$), per-device batch size 32, learning rate $10^{-5}$, and 5% warmup; all round-by-round ablations match total optimization steps.
- **Query generator training**: Initialized from `Qwen3-4B` and trained for 1 epoch per round on 2,000 Mathlib declarations using GRPO ($G=8$, sampling temperature 1.0, $\beta=0.001$, learning rate $5\times 10^{-7}$, 1% warmup); Round 1 adds the CHORD SFT mixture over 2,000 Opus-5-labeled deployment queries ($\mu: 0.9 \to 0.05$ over 30 decay steps).
- **GEPA prompt optimization**: Runs `DeepSeek-V4.1-Flash` with $|\mathcal{D}_{\mathrm{feedback}}|=|\mathcal{D}_{\mathrm{pareto}}|=100$, reflection minibatch size 3, and budget $B=1{,}000$ scalar evaluations.
- **Optional reranker (Appendix E)**: Fine-tunes `Qwen3-Reranker-8B` for 1 epoch with LoRA ($r=8, \alpha=32$ on all linear layers), learning rate $5\times 10^{-5}$, batch size 64, optimizing binary cross-entropy on $\sigma(z_{\texttt{yes}} - z_{\texttt{no}})$.

## Key Experimental Results

### Main Results
On the human-curated 810-query MathlibQR fair set (short, ambiguous queries) and the 2,526-query context-rich test set, Lean Finder V2's single-stage 8B retriever sets a new state of the art across every MathlibQR metric—outperforming the two-stage 8B+8B LeanSearch V2 system and the general agent Claude Code (Sonnet 5)—while maintaining top accuracy on context-rich queries and narrowing the Recall@10 gap between query types to 2.6 percentage points.

| System | Model Size | MathlibQR nDCG@1 | MathlibQR nDCG@10 | MathlibQR Recall@10 | MathlibQR Recall@100 | Context-Rich nDCG@10 | Context-Rich Recall@10 |
|--------|------------|------------------|-------------------|---------------------|----------------------|----------------------|------------------------|
| LeanExplore | 109M | 0.246 | 0.393 | 0.569 | 0.789 | 0.406 | 0.661 |
| LeanSearch V2 (retriever-only) | 8B | 0.340 | 0.494 | 0.657 | 0.830 | 0.596 | 0.783 |
| LeanSearch V2 (retriever+reranker) | 8B+8B | 0.470 | 0.623 | 0.780 | 0.858 | 0.691 | 0.873 |
| Claude Code (Sonnet 5) | – | 0.527 | 0.641 | 0.747 | – | 0.363 | 0.485 |
| TheoremGraph | 8B | 0.391 | 0.558 | 0.733 | – | – | – |
| Lean Finder | 7B | 0.370 | 0.533 | 0.698 | 0.875 | 0.742 | 0.914 |
| Lean Finder V2 Round 0 | 8B | 0.463 | 0.611 | 0.760 | 0.901 | 0.743 | 0.910 |
| Lean Finder V2 Round 1 | 8B | 0.520 | 0.682 | 0.842 | 0.951 | 0.743 | 0.916 |
| **Lean Finder V2 (retriever-only)** | 8B | **0.558** | **0.732** | **0.893** | **0.973** | **0.749** | **0.919** |
| Lean Finder V2 + GEPA Rewrite | 8B | 0.588 | 0.741 | 0.895 | 0.975 | – | – |
| Lean Finder V2 + Reranker + GEPA Rewrite | 8B+8B | **0.610** | **0.746** | 0.890 | **0.981** | 0.779* | 0.939* |

> Note: Context-Rich figures marked with `*` correspond to Lean Finder V2 with the reranker only (Appendix Table 13); GEPA rewriting is not separately evaluated on the context-rich set.

On 200 unlabeled deployment queries collected from human and coding-agent interactions, both GPT-5.6 Sol and Claude Opus 5 rank Lean Finder V2 first overall, with mean ranks of 1.980 and 1.945 and Rank-1 win rates of 35.0% and 38.0% (vs. 26.0% and 32.0% for LeanSearch V2). The two judges agree on the Rank-1 system on 89.0% of queries and achieve >91% agreement with human MathlibQR labels. On downstream formal algebra theorem proving (FATE-H, 100 problems, $1 per-problem cap, 3 runs), equipping Claude Code (Sonnet 5) with Lean Finder V2 yields the highest pass rate and lowest token cost:

| Retrieval Tool | FATE-H Pass Rate (%) | Est. 100-Problem Token Cost |
|----------------|----------------------|-----------------------------|
| No semantic retrieval tool (internal knowledge + grep) | 34.0 ± 1.0 | ~$94 |
| LeanExplore | 27.3 ± 0.6 | ~$98 |
| Lean Finder | 30.7 ± 1.2 | ~$97 |
| LeanSearch V2 (retriever+reranker) | 36.0 ± 1.0 | ~$92 |
| **Lean Finder V2** | **39.3 ± 1.2** | **~$90** |

### Ablation Study
Appendix B isolates the effects of each reward component and multi-round RL under matched generator steps, sampling volume, and retriever optimization steps (MathlibQR fair set):

| Config | nDCG@1 | nDCG@10 | Recall@10 | Recall@100 | Note |
|--------|--------|---------|-----------|------------|------|
| Round 0 (context-rich only) | 0.463 | 0.611 | 0.760 | 0.901 | context-rich baseline |
| Round 1 (difficulty only) | 0.453 | 0.602 | 0.762 | 0.919 | drops below Round 0 without alignment gate |
| Round 1 (alignment only) | 0.463 | 0.623 | 0.780 | 0.910 | avoids collapse, modest gain |
| Round 1 (full reward) | 0.520 | 0.682 | 0.842 | 0.951 | +8.2 pt Recall@10 over Round 0 |
| Frozen base generator ×2 samples | 0.469 | 0.620 | 0.789 | 0.919 | extra sampling alone adds no gain |
| Expert-query SFT generator ×2 samples | 0.473 | 0.633 | 0.795 | 0.914 | style imitation without weakness targeting |
| Fixed Round 1 RL generator ×2 samples | 0.515 | 0.676 | 0.830 | 0.954 | stale generator yields no Round 2 benefit |
| **Lean Finder V2 (2-round alternating RL)** | **0.558** | **0.732** | **0.893** | **0.973** | adaptive Round 2 adds another +5.1 pt Recall@10 |

For input-level query rewriting (fixed Lean Finder V2 retriever, mean ± std over 3 independent generations), all prior augmentation methods and the seed prompt degrade performance, while only the GEPA-optimized prompt improves every metric:

| Input Rewrite Config | nDCG@1 | nDCG@10 | Recall@10 | Note |
|----------------------|--------|---------|-----------|------|
| Original query (no rewrite) | 0.558 | 0.732 | 0.893 | single-retriever baseline |
| LeanSearch augmentation | 0.475 ± 0.006 | 0.637 ± 0.004 | 0.808 ± 0.004 | verbose paraphrase, mislabels theorems |
| LeanDex augmentation | 0.520 ± 0.013 | 0.688 ± 0.009 | 0.852 ± 0.008 | broad context dilutes intent |
| GEPA seed rewriting | 0.532 ± 0.002 | 0.695 ± 0.005 | 0.854 ± 0.010 | superficial phrasing change hurts ranking |
| **GEPA-optimized rewriting** | **0.588 ± 0.004** | **0.741 ± 0.002** | **0.895 ± 0.002** | +3.0 pt nDCG@1 by surfacing exact Mathlib terms |

### Key Findings
- **Alignment gating and rank difficulty are strictly synergistic**: Using difficulty reward alone degrades both MathlibQR nDCG@1 (0.453 vs. 0.463 for Round 0) and context-rich nDCG@10 (0.711 vs. 0.743), proving that unaligned hard queries corrupt contrastive supervision unless gated multiplicatively by faithfulness.
- **Gains come from adaptive adversarial targeting, not sampling volume**: Drawing a second query per declaration from a frozen base model, an SFT-only generator, or a fixed Round 1 RL generator yields flat or slightly worse scores, whereas running a second RL round against the updated Round 1 retriever pushes MathlibQR Recall@10 from 0.842 to 0.893.
- **Retrieval precision determines whether an agent benefits from search**: Under a fixed $1 per-problem budget on FATE-H, weaker retrievers (LeanExplore at 27.3%, Lean Finder V1 at 30.7%) actually underperform using no semantic search tool at all (34.0%) because noisy results waste context and turns; only LeanSearch V2 (36.0%) and Lean Finder V2 (39.3%) deliver net proof gains, with Lean Finder V2 also incurring the lowest total token cost (~$90).
- **Query rewriting primarily sharpens top-1 precision on an already strong retriever**: Because Lean Finder V2 already reaches 0.973 Recall@100, GEPA rewriting mainly promotes the intended declaration to rank 1, lifting nDCG@1 from 0.558 to 0.588 (and to 0.610 when combined with the reranker).

## Highlights & Insights
- **Unifying model-level and input-level disambiguation through one synthetic corpus**: Instead of treating dense retriever training and query rewriting as disconnected problems, the paper traces both to the lack of labeled short queries and reuses the same 600K+ adversarial pairs for contrastive fine-tuning and GEPA prompt evolution, achieving additive gains.
- **Deployment-calibrated RL reward boundaries avoid costly sweeps**: Setting the rank thresholds ($k_{\min}=5, k_{\mathrm{sat}}=30, k_{\mathrm{cut}}=100$) and length penalty window (40–50 tokens) directly from empirical human and agent request logs avoids expensive end-to-end hyperparameter sweeps while preventing reward hacking.
- **A transferable recipe for specialized domain search**: Any vertical retrieval setting with scarce short-query labels (e.g., large codebase API search, enterprise documentation, or legal statutes) can adopt the same closed loop—small log-derived SFT style anchoring, multiplicative LLM faithfulness gating, multi-round retriever-guided RL generation, and GEPA prompt reflection.

## Limitations & Future Work
- **Limited exploration of multi-round scaling and reward sensitivity**: Only two alternating rounds are executed, and because changing any reward threshold requires rerunning the entire generator-retriever loop, the paper does not establish where multi-round gains saturate or how sensitive performance is to the rank and length cutoffs.
- **Dependence on frontier/large LLMs in the training and rewriting loop**: The pipeline relies on GPT-OSS-120B for online alignment gating, Claude Opus 5 for labeling 2,000 deployment queries, and DeepSeek-V4.1-Flash for GEPA reflection and query rewriting, which raises cost and latency barriers for smaller teams or latency-sensitive IDE plugins.
- **Unverified cost-benefit of rewriting and reranking in end-to-end proving**: GEPA rewriting is only evaluated offline on MathlibQR; its effect on context-rich queries and whether the extra latency/token overhead of rewriting + reranking pays off inside fixed-budget agentic proving (like FATE-H) remain untested.
- **Tighter proof-state conditioning and incremental library updates**: Future work could condition retrieval jointly on the local Lean proof state and short user queries, and support incremental adversarial refreshing as Mathlib continuously evolves.

## Related Work & Insights
- **vs LeanSearch V2 (Gao et al., 2026)**: Both systems initialize from the exact same `Qwen3-Embedding-8B` backbone, yet LeanSearch V2 relies on unadapted embeddings over hierarchy-informed informalizations plus an 8B reranker; Lean Finder V2's single 8B retriever beats LeanSearch V2's two-stage system by 11.3 percentage points in MathlibQR Recall@10, showing that adapting to real short-query distributions matters more than adding a second-stage ranker.
- **vs Lean Finder V1 (Lu et al., 2026)**: V1 synthesized static queries (median 34 tokens) from Zulip intent clusters without feedback from retriever errors; V2 dynamically targets current retriever weaknesses via alternating RL and brings synthetic query lengths down to 14–15 tokens, closely matching real human and coding-agent usage.
- **vs RL Query Optimization (LeReT, DeepRetrieval)**: Prior RL retrieval methods optimize a query generator against a fixed retriever; Lean Finder V2 flips the loop by turning RL-generated adversarial queries into training supervision that continuously upgrades the retriever itself, complemented by lightweight GEPA prompt optimization at inference time.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Cleanly unifies adversarial RL data synthesis for retriever adaptation and GEPA query rewriting around the real-world short-query ambiguity bottleneck.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation spanning curated short queries, context-rich queries, blind dual-LLM preference on 200 unlabeled deployment logs, FATE-H theorem proving, and tightly controlled reward/round ablations.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp problem framing backed by deployment statistics, clear equations, honest hyperparameter justifications, and an illuminating rewriting case study.
- Value: ⭐⭐⭐⭐⭐ Delivers high-impact search infrastructure for AI4Math and Lean 4 coding agents, with a planned open release of the 600K+ ambiguous query-declaration corpus.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] Lean Finder: Semantic Search for Mathlib That Understands User Intents](../../ICLR2026/information_retrieval/lean_finder_semantic_search_for_mathlib_that_understands_user_intents.md)
- [\[ICLR 2027\] SPARK: Adaptive Parametric Knowledge Participation for Faithful Retrieval-Augmented Generation](spark_adaptive_parametric_knowledge_participation_for_faithful_retrieval-augment.md)
- [\[NeurIPS 2026\] Semantic Search over 9 Million Mathematical Theorems](../../NeurIPS2026/information_retrieval/semantic_search_over_9_million_mathematical_theorems.md)
- [\[ACL 2025\] Uncovering Visual-Semantic Psycholinguistic Properties from the Distributional Structure of Text Embedding Space](../../ACL2025/information_retrieval/psycholinguistic_visual_semantic.md)
- [\[NeurIPS 2026\] LeanSearch v2: Global Premise Retrieval for Lean 4 Theorem Proving](../../NeurIPS2026/information_retrieval/leansearch_v2_global_premise_retrieval_for_lean_4_theorem_proving.md)

</div>

<!-- RELATED:END -->
