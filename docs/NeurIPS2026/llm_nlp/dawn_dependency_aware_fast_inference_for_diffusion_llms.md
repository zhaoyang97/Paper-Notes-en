---
title: >-
  [Paper Note] DAWN: Dependency-Aware Fast Inference for Diffusion LLMs
description: >-
  [NeurIPS 2026][LLM (Other)][Diffusion LLMs] A training-free dependency-aware decoding framework that constructs attention-based dependency graphs, anchor-guided relaxation, and conflict-based scheduling to achieve 1.80-8.06x speedup.
tags:
  - NeurIPS 2026
  - LLM (Other)
  - Diffusion LLMs
  - Parallel Decoding
  - Dependency Graph
date: 2026-10-29
content_hash: 45e2efa846a590f8
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_nlp/dawn_dependency_aware_fast_inference_for_diffusion_llms/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_nlp/dawn_dependency_aware_fast_inference_for_diffusion_llms/) for clean math rendering, diagrams, and cross-venue search.

# DAWN: Dependency-Aware Fast Inference for Diffusion LLMs

**Conference**: NeurIPS 2026  
**arXiv**: [2602.06953](https://arxiv.org/abs/2602.06953)  
**Code**: [https://github.com/lizhuo-luo/DAWN](https://github.com/lizhuo-luo/DAWN)  
**Area**: LLM (Other)  
**Keywords**: Diffusion Large Language Models, Parallel Decoding, Attention Dependency Graph, Anchor-Guided Decoding, Conflict Scheduling  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_nlp/dawn_dependency_aware_fast_inference_for_diffusion_llms/](https://en.papernotes.org/NeurIPS2026/llm_nlp/dawn_dependency_aware_fast_inference_for_diffusion_llms/)  

## TL;DR
DAWN is a training-free dependency-aware fast inference framework for diffusion LLMs that purges attention sink biases to build a sparse dependency graph, pairing anchor-guided threshold relaxation with conflict-based greedy scheduling to deliver 1.80–8.06× speedups without quality loss.

## Background & Motivation
Diffusion large language models (dLLMs) employ bidirectional full attention across all sequence positions, iteratively refining text from masked states to generate fluent outputs. Unlike standard autoregressive (AR) models constrained by causal next-token prediction, dLLMs predict categorical token distributions across all positions simultaneously within each forward pass. This non-causal formulation holds intrinsic promise for parallel decoding and mitigates long-standing AR bottlenecks such as autoregressive latency and the reversal curse. However, practical dLLM deployments face an acute quality–speed dilemma: unmasking a single token per iteration is prohibitively slow, while naively unmasking multiple tokens in parallel triggers catastrophic degradation in generative quality.

The root cause of this failure lies in the violation of the conditional independence assumption underlying parallel decoding. Natural language tokens are heavily coupled in semantic and syntactic structures. In standard examples such as multi-word idioms or poker hands (e.g., "full house" or "straight flush"), token combinations must agree jointly. When positions are decoded simultaneously based solely on marginal predictive distributions, models frequently produce invalid, chimeric sequences like "high house". Existing acceleration methods (such as Fast-dLLM, EB-Sampler, and KLASS) adopt conservative scalar confidence or entropy thresholds to identify approximately independent tokens. While safe, these rigid, isolated position filters severely restrict decoding parallelism, leaving the expansive speed potential of dLLMs largely untapped.

This paper addresses the bottleneck by leveraging runtime attention maps as an empirical proxy for positional dependencies, moving beyond isolated position evaluations. The authors make two key observations: first, dLLMs exhibit persistent "attention sinks"—abnormal attention concentrations on semantically uninformative punctuation or special tokens that shift dynamically across iterations and heavily distort dependency estimates; second, positions strongly conditioned on committed high-confidence tokens (anchors) maintain high consistency with the final sequence even when their own immediate confidence is relatively low. **Core idea: by filtering attention sinks to build a sparse directed dependency graph, DAWN uses committed anchors to safely relax confidence thresholds for dependent positions while deploying a conflict-based greedy independent set scheduler to prevent coupled low-confidence tokens from being unmasked simultaneously.**

## Method
DAWN is a training-free, plug-and-play decoding framework that models token coupling on the fly, dynamically identifying the largest safe set of non-conflicting parallel unmasking positions at each denoising iteration.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input: Prompt X and masked sequence y^(t)"] --> B["Forward pass & attention sink filtering<br/>Average deep attention heads and remove sink bias"]
    B --> C["Sparse directed dependency graph construction<br/>Retain edges exceeding threshold tau_edge"]
    C --> D["Anchor-guided decoding<br/>Select high-confidence tokens & anchor-induced set U_anchor"]
    C --> E["Conflict-based scheduling<br/>Greedy maximum independent set search U_conflict"]
    D --> F["Merge parallel unmasking sets<br/>U^(t) = U_anchor ∪ U_conflict"]
    E --> F
    F --> G["Parallel update to state y^(t+1)"]
```

### Overall Architecture
Under the discrete masked diffusion paradigm, generation starts from an entirely masked sequence $y^{(0)} = (\text{[MASK]}, \ldots, \text{[MASK]})$ and progresses through $T$ refinement iterations. At each step $t$, DAWN receives the current sequence state $y^{(t)}$ and executes a forward pass. The workflow comprises three tightly integrated components: First, Dependency Graph Construction aggregates multi-head attention across the deepest layers, applies outlier filtering to discard attention sinks, and establishes a directed dependency graph over salient cross-position links. Second, Anchor-Guided Decoding (AGD) gathers high-confidence independent positions alongside lower-confidence positions that are directed dependents of confirmed anchor tokens, forming the primary update set $\mathcal{U}^{(t)}_{\text{anchor}}$. Third, Conflict-Based Scheduling (CBS) treats connected edges as mutual exclusion constraints, greedily constructing a maximal independent set $\mathcal{U}^{(t)}_{\text{conflict}}$ among remaining candidates meeting a lower confidence threshold $\tau_{\text{low}}$. Finally, the union $\mathcal{U}^{(t)}_{\text{anchor}} \cup \mathcal{U}^{(t)}_{\text{conflict}}$ is unmasked in parallel to update $y^{(t+1)}$.

### Key Designs
**1. Dependency Graph Construction with Attention Sink Filtering: eliminating concentration artifacts for faithful coupling estimation**
Using raw self-attention matrices to approximate token dependencies in dLLMs is fundamentally compromised by attention sinks—phenomena where specific punctuation or delimiter keys absorb disproportionate attention mass regardless of semantic context. If left uncorrected, these sink positions falsely appear as dominant semantic drivers of the entire sequence. DAWN computes an aggregated attention matrix $A^{(t)} \in \mathbb{R}^{L \times L}$ by averaging across all attention heads within the final 4 layers of the model. For each position $j$, the average incoming attention mass is calculated as:
$$\bar{A}^{(t)}_{j} = \frac{1}{L} \sum_{i=1}^{L} A^{(t)}_{i,j}$$
Positions with $\bar{A}^{(t)}_{j} > \tau_{\text{sink}}$ are flagged as attention sinks and their incoming attention links are suppressed, while self-attention on the diagonal is disregarded. A directed dependency edge $j \rightarrow i$ is inserted into the sparse graph if and only if the attention weight from query $i$ to key $j$ satisfies $A^{(t)}_{i,j} \ge \tau_{\text{edge}}$, signifying that token $i$ is actively conditioned on token $j$.

**2. Anchor-Guided Decoding: leveraging context conditioning to relax parallel thresholds**
Empirical consistency profiling demonstrates that once a critical token is committed with high confidence, its downstream dependents (e.g., trailing syllables, prepositional completions) converge rapidly toward their final correct values, exhibiting high consistency even when instantaneous marginal probabilities remain modest. DAWN defines positions meeting a conservative threshold $\tau_{\text{high}}$ (typically 0.90), as well as prompt tokens, as "anchors". Traversing outgoing edges from these anchors identifies the set of induced positions $\mathcal{I}^{(t)}$. While non-induced masked positions must strictly satisfy $c_i \ge \tau_{\text{high}}$ to guarantee near-independence, induced positions in $\mathcal{I}^{(t)}$ are permitted to unmask under a substantially relaxed threshold $\tau_{\text{induced}}$ (e.g., 0.70–0.75):
$$\mathcal{U}_{\text{anchor}}^{(t)} = \left\{ i \in M^{(t)} \mid c_i \ge \tau_{\text{high}} \;\lor\; (i \in \mathcal{I}^{(t)} \land c_i \ge \tau_{\text{induced}}) \right\}$$
This design bypasses the latency penalty of waiting for marginal confidences to climb organically, safely widening the parallel unmasking wavefront during early iterations.

**3. Conflict-Based Scheduling: graph-theoretic decoupling to suppress joint marginal errors**
For the remaining candidate positions satisfying a lower confidence bound $\tau_{\text{low}}$, naively unmasking them in parallel reintroduces catastrophic co-occurrence errors. DAWN interprets undirected connectivity in the dependency graph as a conflict relation: if either $i \rightarrow j$ or $j \rightarrow i$ exists, tokens $i$ and $j$ are tightly coupled and must not be determined simultaneously. CBS initializes an exclusion set $\mathcal{X} = \mathcal{U}_{\text{anchor}}^{(t)} \cup \bigcup_{i \in \mathcal{U}_{\text{anchor}}^{(t)}} \mathcal{N}(i)$, filtering out positions already selected or adjacent to the anchor set. From the remaining candidates $\mathcal{R} = \{i \in \mathcal{C}^{(t)} \mid c_i \ge \tau_{\text{low}}\} \setminus \mathcal{X}$, CBS greedily selects the position $i^\star$ with the highest confidence, appends it to $\mathcal{U}_{\text{conflict}}^{(t)}$, and immediately purges $i^\star$ along with its conflicting neighbors $\mathcal{N}(i^\star)$ from $\mathcal{R}$. By framing parallel candidate selection as a maximum independent set problem on the conflict graph, CBS captures safe residual parallelism down to $\tau_{\text{low}}$ (0.70–0.80) while structurally preventing joint prediction errors.

### A Worked Example
Consider a masked sequence window of 4 tokens $[y_1, y_2, y_3, y_4]$ with current prediction confidences $c_1=0.92, c_2=0.72, c_3=0.76, c_4=0.78$. Operating thresholds are configured as $\tau_{\text{high}}=0.90, \tau_{\text{induced}}=0.70, \tau_{\text{low}}=0.75$.
1. **Graph Construction**: After filtering sink biases, the dependency graph reveals a strong directed edge from an unmasked anchor to $y_2$ ($\text{Anchor} \rightarrow y_2$), alongside a mutual dependency edge between $y_3$ and $y_4$ ($y_3 \leftrightarrow y_4$).
2. **Anchor-Guided Selection**: Position $y_1$ qualifies directly via $c_1 \ge 0.90$. Position $y_2$ qualifies under the relaxed threshold as an induced node ($c_2 \ge 0.70$). Hence, $\mathcal{U}_{\text{anchor}} = \{y_1, y_2\}$.
3. **Conflict Scheduling**: The remaining candidate set is $\{y_3, y_4\}$, both clearing $\tau_{\text{low}}=0.75$. CBS selects the highest-confidence token $y_4$ ($0.78$) into $\mathcal{U}_{\text{conflict}}$, which instantly removes its conflicting neighbor $y_3$ from the active pool.
4. **Parallel Unmasking**: The final parallel unmasking set is $\{y_1, y_2, y_4\}$. The constrained token $y_3$ is deferred to step $t+1$, where it will be decoded under the firm contextual condition of the committed $y_4$, cleanly averting hallucinated compound phrase errors.

## Key Experimental Results

### Main Results
Evaluations are conducted on an NVIDIA H100 80GB GPU using the lm-eval suite across four diffusion model variants: LLaDA-8B-Instruct, LLaDA-1.5, Dream-v0-Base-7B, and Dream-v0-Instruct-7B. Benchmark generation length is fixed at 256 tokens with a block length of 32. Benchmarks span mathematical reasoning (GSM8K, MATH) and code synthesis (HumanEval, MBPP).

| Model | Method | GSM8K (Acc. / TPS / Speedup) | MATH (Acc. / TPS / Speedup) | HumanEval (Acc. / TPS / Speedup) | MBPP (Acc. / TPS / Speedup) |
|---|---|---|---|---|---|
| LLaDA-8B-Instruct | Original (Top-1) | 77.94 / 10.32 / 1.00× | 33.20 / 14.10 / 1.00× | 40.24 / 26.46 / 1.00× | 29.60 / 9.46 / 1.00× |
| LLaDA-8B-Instruct | Confidence | 78.39 / 33.44 / 3.24× | 32.98 / 36.88 / 2.62× | 40.85 / 86.73 / 3.28× | 30.00 / 34.81 / 3.68× |
| LLaDA-8B-Instruct | KLASS | 76.12 / 23.23 / 2.25× | 32.32 / 25.27 / 1.79× | 36.59 / 56.91 / 2.15× | 27.00 / 22.62 / 2.39× |
| LLaDA-8B-Instruct | LocalLeap | 77.33 / 44.19 / 4.28× | 32.42 / 47.12 / 3.34× | 39.63 / 109.80 / 4.15× | 30.80 / 44.13 / 4.66× |
| LLaDA-8B-Instruct | **DAWN (Ours)** | **77.94 / 44.72 / 4.33×** | **32.36 / 48.16 / 3.42×** | **40.24 / 108.99 / 4.12×** | **30.80 / 45.17 / 4.77×** |
| LLaDA-1.5 | Original (Top-1) | 81.12 / 9.65 / 1.00× | 33.36 / 12.75 / 1.00× | 43.90 / 9.26 / 1.00× | 38.80 / 3.45 / 1.00× |
| LLaDA-1.5 | Confidence | 80.74 / 32.49 / 3.37× | 33.38 / 32.87 / 2.58× | 42.68 / 23.39 / 2.53× | 38.80 / 20.40 / 5.91× |
| LLaDA-1.5 | KLASS | 77.63 / 22.63 / 2.35× | 31.80 / 23.29 / 1.83× | 39.63 / 16.49 / 1.78× | 30.00 / 13.25 / 3.84× |
| LLaDA-1.5 | LocalLeap | 80.14 / 42.60 / 4.41× | 32.44 / 42.36 / 3.32× | 42.07 / 30.21 / 3.26× | 39.20 / 27.00 / 7.83× |
| LLaDA-1.5 | **DAWN (Ours)** | **80.82 / 43.24 / 4.48×** | **31.80 / 42.84 / 3.36×** | **42.07 / 29.53 / 3.19×** | **37.60 / 27.80 / 8.06×** |
| Dream-v0-Instruct-7B | Original (Top-1) | 76.35 / 7.30 / 1.00× | 37.80 / 17.73 / 1.00× | 53.66 / 22.66 / 1.00× | 54.20 / 8.37 / 1.00× |
| Dream-v0-Instruct-7B | Confidence | 75.20 / 28.81 / 3.95× | 38.24 / 37.92 / 2.14× | 57.32 / 52.11 / 2.30× | 55.60 / 39.09 / 4.67× |
| Dream-v0-Instruct-7B | KLASS | 71.72 / 12.93 / 1.77× | 34.66 / 18.74 / 1.06× | 54.88 / 26.71 / 1.18× | 56.80 / 18.53 / 2.21× |
| Dream-v0-Instruct-7B | LocalLeap | 73.24 / 32.94 / 4.51× | 38.10 / 43.66 / 2.46× | 54.27 / 59.28 / 2.62× | 55.00 / 42.71 / 5.10× |
| Dream-v0-Instruct-7B | **DAWN (Ours)** | **73.16 / 32.99 / 4.52×** | **38.22 / 44.18 / 2.49×** | **54.88 / 60.23 / 2.66×** | **55.80 / 44.03 / 5.26×** |

### Ablation Study
The ablation assesses the specific efficiency and accuracy trade-offs driven by the position selection modules (AGD and CBS) across GSM8K and HumanEval benchmarks.

| Model | Config | GSM8K Acc. | GSM8K TPS | GSM8K NFE | HumanEval Acc. | HumanEval TPS | HumanEval NFE |
|---|---|---|---|---|---|---|---|
| LLaDA-8B-Instruct | **DAWN (Full)** | 77.94 | **44.72** | **55.76** | 40.24 | **109.00** | **61.63** |
| LLaDA-8B-Instruct | w/o AGD (No Anchor Guidance) | 76.80 | 22.31 | 112.90 | 41.46 | 51.51 | 131.00 |
| LLaDA-8B-Instruct | w/o CBS (No Conflict Scheduling) | 78.47 | 33.83 | 74.69 | 41.46 | 92.52 | 72.93 |
| LLaDA-8B-Instruct | Original (Top-1 Sampler) | 77.94 | 10.32 | 256.00 | 40.24 | 26.46 | 256.00 |
| Dream-v0-Instruct-7B | **DAWN (Full)** | 73.16 | **32.99** | **51.92** | 54.88 | **60.23** | **77.12** |
| Dream-v0-Instruct-7B | w/o AGD (No Anchor Guidance) | 73.31 | 29.33 | 58.13 | 54.88 | 54.79 | 83.34 |
| Dream-v0-Instruct-7B | w/o CBS (No Conflict Scheduling) | 75.28 | 27.63 | 62.19 | 57.31 | 51.97 | 93.01 |
| Dream-v0-Instruct-7B | Original (Top-1 Sampler) | 76.35 | 7.30 | 256.00 | 53.66 | 22.66 | 256.00 |

### Key Findings
- **AGD serves as the primary engine for throughput acceleration**: Removing AGD cuts TPS by more than half on LLaDA-8B-Instruct (from 44.72 down to 22.31 on GSM8K) and doubles the required forward evaluation steps (NFE rises from 55.76 to 112.90). Leveraging anchor context allows substantially more tokens to unmask early.
- **CBS trades marginal precision for expansive concurrency**: Dropping CBS yields a tiny uptick in accuracy on select tasks (e.g., GSM8K on Dream-v0-Instruct increases from 73.16% to 75.28%), but slashes TPS from 32.99 to 27.63 and increases NFE from 51.92 to 62.19. CBS successfully converts the lower-confidence candidate space into safe acceleration gain.
- **Robust scalability across sequence and block lengths**: Sweeping sequence lengths $L \in \{128, 256, 512, 1024\}$ shows DAWN consistently maintaining speedup margins over the baseline. Varying block lengths demonstrates that $B=32$ occupies the Pareto optimal balance between context coherence and step-level concurrency.

## Highlights & Insights
- Identifying and filtering attention sinks in diffusion language models: Recognizing that sink tokens concentrate massive attention mass independent of lexical meaning prevents spurious dependencies from corrupting the decoding topology.
- Grounding anchor-induced consistency: Establishing empirically that positions dependent on confident ancestors maintain faithful accuracy even at lower instantaneous marginal probabilities breaks the bottleneck of uniform high-threshold filtering.
- Graph-theoretic formalization of parallel decoding conflicts: Framing compound phrase decoding hazards as graph conflicts and solving them via greedy maximal independent set yields an elegant, zero-training scheduling mechanism.

## Limitations & Future Work
- **Approximation bounds of attention proxies**: Treating late-layer multi-head attention weights directly as semantic dependency channels remains an empirical surrogate that can struggle with subtle, multi-hop discourse relations.
- **Model-dependent threshold calibration**: Hyperparameters including $\tau_{\text{sink}}$ and $\tau_{\text{edge}}$ exhibit variation across different architectures (e.g., LLaDA vs. Dream), currently necessitating grid search calibration rather than adaptive parameter learning.
- **Orthogonal acceleration synergies**: Future investigations could fruitfully explore combining DAWN's dependency scheduling with dynamic KV-cache eviction or speculative draft-verification pipelines.

## Related Work & Insights
- **vs Fast-dLLM (Confidence-Aware Parallel)**: Fast-dLLM restricts parallel unmasking to positions exceeding a global scalar confidence threshold $\tau_{\text{high}}$, discarding valid candidates; DAWN leverages graph topology to safely recover lower-confidence tokens, achieving significantly higher TPS.
- **vs LocalLeap**: LocalLeap relies on a spatial locality heuristic (relaxing thresholds only adjacent to committed tokens); DAWN uses attention graph topology to capture non-local, long-range semantic dependencies without geometric distance constraints.
- **vs KLASS**: KLASS monitors inter-iteration distribution drift via temporal KL divergence, introducing cross-iteration latency; DAWN computes graph constraints within the current forward pass with negligible graph traversal overhead.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Pinpoints the core tension between non-independent marginal predictions and parallel decoding in dLLMs, elegantly solving it through graph-based dependency scheduling.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive cross-model evaluation (4 model checkpoints, 4 reasoning and coding benchmarks), backed by granular ablation and parameter sweeps.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous conceptual framing, clear mathematical formulation, and well-structured empirical demonstrations.
- Value: ⭐⭐⭐⭐⭐ Fully training-free and plug-and-play, significantly narrowing the throughput gap between diffusion LLMs and industrial autoregressive engines.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Dependency-Guided Parallel Decoding in Discrete Diffusion Language Models](dependency_guided_parallel_decoding_in_discrete_diffusion_language_models.md)
- [\[NeurIPS 2026\] Constrained Decoding for Diffusion Language Models via Efficient Inference over Finite Automata](constrained_decoding_for_diffusion_language_models_via_efficient_inference_over.md)
- [\[ICML 2026\] Scheduling LLM Inference with Uncertainty-Aware Output Length Predictions](../../ICML2026/llm_nlp/scheduling_llm_inference_with_uncertainty-aware_output_length_predictions.md)
- [\[NeurIPS 2026\] Diffusion-State Policy Optimization for Masked Diffusion Language Models](diffusion_state_policy_optimization_for_masked_diffusion_language_models.md)
- [\[NeurIPS 2026\] DACA-GRPO: Denoising-Aware Credit Assignment for Reinforcement Learning in Diffusion Language Models](https://en.papernotes.org/NeurIPS2026/llm_nlp/daca-grpo_denoising-aware_credit_assignment_for_reinforcement_learning_in_diffus/)

</div>

<!-- RELATED:END -->
