---
title: >-
  [Paper Note] Constrained Decoding for Diffusion Language Models via Efficient Inference over Finite Automata
description: >-
  [NeurIPS 2026][LLM (Other)][discrete diffusion language models] Addressing the failure of autoregressive constrained decoding in discrete diffusion language models caused by simultaneous multi-position denoising, this paper formulates finite automata as chain-structured graphical models and introduces an exact, tractable log-depth tree sampling algorithm that guarantees 100% constraint satisfaction with minimal inference overhead.
tags:
  - "NeurIPS 2026"
  - "LLM (Other)"
  - "discrete diffusion language models"
  - "constrained decoding"
  - "finite automata"
  - "probabilistic graphical models"
  - "log-depth tree sampling"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_nlp/constrained_decoding_for_diffusion_language_models_via_efficient_inference_over/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_nlp/constrained_decoding_for_diffusion_language_models_via_efficient_inference_over/) for clean math rendering, diagrams, and cross-venue search.

# Constrained Decoding for Diffusion Language Models via Efficient Inference over Finite Automata

**Conference**: NeurIPS 2026  
**arXiv**: [2607.07026](https://arxiv.org/abs/2607.07026)  
**Area**: LLM (Other)  
**Keywords**: discrete diffusion language models, constrained decoding, finite automata, probabilistic graphical models, log-depth tree sampling  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_nlp/constrained_decoding_for_diffusion_language_models_via_efficient_inference_over/](https://en.papernotes.org/NeurIPS2026/llm_nlp/constrained_decoding_for_diffusion_language_models_via_efficient_inference_over/)  

## TL;DR
Addressing the failure of autoregressive constrained decoding in discrete diffusion language models caused by simultaneous multi-position denoising, this paper formulates finite automata as chain-structured graphical models and introduces an exact, tractable log-depth tree sampling algorithm that guarantees 100% constraint satisfaction with minimal inference overhead.

## Background & Motivation
Serving large language models in enterprise environments often requires generated outputs to strictly follow precise structural constraints, such as JSON schemas for tool calling, syntax and schema constraints for SQL queries, or strict formal formatting for symbolic reasoning. In autoregressive language models, constrained decoding has become a foundational component of inference systems such as Outlines, XGrammar, and Guidance. These autoregressive methods rely intrinsically on unidirectional left-to-right generation, maintaining local constraint validity at each decoding step by simply masking out invalid next tokens based on the existing prefix.

However, discrete diffusion language models (dLLMs), such as LLaDA, Dream, and Mercury, fundamentally break this sequential prefix assumption. At each denoising step, dLLMs sample multiple unmasked positions simultaneously from a fully-factorized mean-field distribution. Because structural constraints operate globally across the entire sequence, independent per-position masking is mathematically insufficient: locally valid token choices across different positions frequently combine into globally invalid sequences (for example, in real-number parsing, choosing a decimal point at position 1 and another at position 2 yields an invalid string containing consecutive dots). Prior efforts to adapt constrained decoding to dLLMs have either degraded into rejection sampling with exponentially vanishing acceptance rates or relied on heuristic lookahead verification that cannot guarantee full constraint satisfaction under finite compute budgets.

The core tension lies in the incompatibility between the fully-factorized, uncoupled nature of the dLLM's mean-field proposal and the global, long-range dependencies enforced by deterministic or nondeterministic finite automata constraints. Exact inference over arbitrary joint distributions is generally intractable, necessitating a structured representation that enables tractable global normalization while preserving the diffusion model's token preferences. **The core idea is to represent finite automata constraints as chain-structured graphical models, proving that their product with factorized mean-field proposals remains a tractable chain whose exact posterior can be sampled in $O(\log L)$ parallel depth via arithmetic circuit depth-reduction techniques.**

## Method

### Overall Architecture
The proposed constrained decoding framework intervenes at each reverse denoising step $t \to s$ of a diffusion language model. Given the noisy sequence $x^t$, the diffusion backbone predicts a fully-factorized mean-field categorical distribution over clean tokens $p_\theta(x^0 \mid x^t) = \prod_{i=1}^L p_\theta(x_i^0 \mid x^t)$. The structural constraint $\mathcal{C}$ is compiled into a finite automaton $\mathcal{M} = (\mathcal{S}, \mathcal{V}, \delta, s_0, \mathcal{F})$, which induces a length-$L$ chain-structured hidden Markov model whose support is exactly the accepted language. The emission factors are reweighted with the dLLM's mean-field predictions, yielding an unnormalized joint factor graph. The algorithm executes a bottom-up message passing pass to compute multi-step transition matrices, samples hidden state paths via a top-down divide-and-conquer binary tree, and emits clean tokens $\hat{x}^0$ completely in parallel. Per-token marginal probabilities under the constrained posterior are subsequently derived to guide the remasking schedule.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Noisy Sequence x^t & Constraint FA"] --> B["Mean-field Emission Reweighting<br/>Construct Constrained Chain Graphical Model g(x^0)"]
    B --> C["Log-Depth Tree Sampling<br/>Bottom-up Multi-step Matrix Precomputation & Top-down D&C"]
    C --> D["Constrained Marginal Remasking<br/>Commit Positions via Posterior Marginals & Iterate to x^0"]
```

### Key Designs

**1. Mean-field Emission Reweighting: Exact Product Formulation**
To ensure that samples drawn at each diffusion step strictly satisfy the constraint, the target distribution is the constrained mean-field posterior $p_\theta(x^0 \mid x^t, \mathcal{C}) \propto p_\theta(x^0 \mid x^t) \cdot \mathbb{1}[x^0 \in \mathcal{C}]$. The finite automaton $\mathcal{M}$ is cast as a chain-structured graphical model $p_\mathcal{M}(x_{1:L}^0)$ over sequences of length $L$, with edge-valued latents $z_i \in \mathcal{E}$ enforcing valid state transitions. Multiplying an arbitrary distribution by a graphical model is typically intractable; however, because the diffusion model's mean-field prediction $p_\theta(x^0 \mid x^t)$ is fully factorized, the product distribution $g(x_{1:L}^0) \propto p_\theta(x_{1:L}^0) \cdot p_\mathcal{M}(x_{1:L}^0)$ preserves the identical chain-structured topology. Concretely, transition factors remain untouched, while each unnormalized emission factor is reweighted by the corresponding neural token probability:
$$g(x_i = v \mid z_i = e) = p_\mathcal{M}(x_i = v \mid z_i = e) \cdot p_\theta(x_i = v \mid x^t)$$
In state-space formulation, transitions aggregate over edges connecting state pairs $M_t(s, s') = \sum_{v \in \mathcal{V}} g(s_t = s', x_t = v \mid s_{t-1} = s)$. Rather than locally normalizing each step—which distorts global semantics—the joint distribution is globally normalized across length-$L$ accepting paths. This guarantees 100% constraint satisfaction by construction while retaining the dLLM's learned predictive distribution.

**2. Log-Depth Tree Sampling: Parallel Inference via Divide-and-Conquer**
Standard ancestral sampling and forward-backward message passing over a chain graph require $O(L)$ sequential steps. Because diffusion models require iterative sampling across dozens or hundreds of denoising steps, linear sequential depth becomes an intolerable GPU execution bottleneck characterized by kernel launch latency and low thread occupancy. Exploiting conditional independence properties in Markov chains, the algorithm observes that conditioning on boundary states $z_\ell$ and $z_r$ renders the left subsegment $x_{\ell:m-1}$ and right subsegment $x_{m:r-1}$ conditionally independent given the midpoint state $z_m$:
$$p(z_m \mid z_\ell, z_r) \propto p(z_m \mid z_\ell) \cdot p(z_r \mid z_m)$$
The computation graph is reorganized into a binary tree with two phases. In the bottom-up phase, multi-step transition matrices spanning $2^k$ steps are precomputed via parallel matrix multiplications across $\log_2 L$ levels. In the top-down sampling phase, boundary states $(z_1, z_{L+1})$ are sampled from their joint marginal, after which midpoint states are sampled recursively level by level. Because each subproblem at a given depth is conditionally independent, sampling proceeds completely in parallel across GPU threads. All tokens $x_{1:L}$ are then emitted concurrently from local emission distributions at the leaf level. This restructures inference from depth $O(L)$ to $O(\log L)$, converting sequential dependency into highly parallel matrix operations optimized for modern tensor cores.

**3. Constrained Marginal Remasking: Trajectory Alignment**
At each diffusion step, dLLMs must commit a subset of newly predicted tokens while re-masking the remainder based on a per-position confidence score (for example, lowest predictive entropy in Dream, or highest probability in LLaDA). Conventional systems compute this confidence using unconstrained mean-field predictions, which frequently guides the denoising trajectory toward states incompatible with the automaton. The proposed method computes the exact marginal probabilities under the constrained posterior $p_\theta(x_i^0 = \hat{x}_i \mid x^t, \mathcal{C})$ directly from the graphical model's message-passing passes. Using these constrained marginals as the confidence metric (termed Mar) reorders token unmasking dynamically, steering generation along paths supported by both the neural prior and the formal grammar.

## Key Experimental Results

### Main Results
The method was evaluated across Dream-7B and LLaDA-8B on five diverse tasks: function calling (xLAM, BFCL Live and Non-Live with JSON and Python schemas), planning (4x4 Sudoku, Countdown), and code/math reasoning (Spider Text-to-SQL, GSM-Symbolic). Evaluations compare unconstrained base models against the proposed constrained decoding across greedy decoding ($T=0$) and stochastic sampling ($T=1$). The baseline constraint satisfaction (CS) rate is tracked; the proposed method achieves 100.0% CS across all setups by construction. Representative results on Dream-7B are shown below:

| Task / Dataset | Decoding Mode | Baseline CS (%) | Baseline Acc (%) | Ours Acc (%) | Absolute Gain (%) |
|---|---|---|---|---|---|
| BFCL-Live (JSON) | Greedy | 86.7 | 63.9 | 71.5 | +7.6 |
| BFCL-Live (JSON) | Sampling | 31.2 | 22.3 | 69.0 | +46.7 |
| BFCL-Live (Python) | Greedy | 36.0 | 22.4 | 69.7 | +47.3 |
| BFCL-Live (Python) | Sampling | 4.4 | 2.8 | 67.8 | +65.0 |
| Sudoku (4x4) | Greedy | 38.0 | 36.4 | 92.4 | +56.0 |
| Sudoku (4x4) | Sampling | 7.6 | 4.7 | 91.9 | +87.2 |
| Countdown | Greedy | 53.6 | 53.6 | 100.0 | +46.4 |
| Countdown | Sampling | 35.2 | 35.2 | 100.0 | +64.8 |
| Spider Text-to-SQL | Greedy | 72.2 | 52.7 | 53.0 | +0.3 |
| Spider Text-to-SQL | Sampling | 19.3 | 15.5 | 52.1 | +36.6 |

When evaluated against autoregressive models on BFCL (Python format), Dream-7B + Ours reaches 78.3% on Non-Live (comparable to Llama-3.1-8B's 84.0%) and 69.7% on Live (nearly matching Llama-3.1-8B's 70.8%), substantially closing the gap between diffusion LLMs and autoregressive baselines.

### Ablation Study
The ablation investigates the impact of remasking confidence signals (unconstrained mean-field Mf vs. constrained marginal Mar) alongside runtime latency and throughput comparisons between linear chain and tree sampling (evaluated on 200 BFCL examples using Dream-7B on an NVIDIA A6000 GPU):

| Configuration / Variant | BFCL-L (Py) Acc (%) | Latency (s/sample) | Overhead (%) | Throughput (tok/s, bs=1) | Throughput (tok/s, bs=4) |
|---|---|---|---|---|---|
| Unconstrained Baseline | 22.4 | 24.26 ± 0.05 | 0.0 (Baseline) | 10.55 ± 0.02 | 11.17 ± 0.05 |
| Ours (Sequential Chain) | 78.5 | 51.92 ± 0.14 | +114.0 | 4.93 ± 0.01 | 8.62 ± 0.05 |
| Ours (Log-Depth Tree) | 79.2 | 25.35 ± 0.04 | +4.5 | 10.10 ± 0.02 | 10.44 ± 0.03 |
| Mf Confidence Ablation | 61.5 | — | — | — | — |
| Mar Confidence (Full) | 69.7 | — | — | — | — |

### Key Findings
- **Stochastic sampling collapse is driven by structural invalidity**: Unconstrained diffusion models collapse catastrophically under stochastic sampling ($T=1$), with Dream-7B's BFCL-Live Python accuracy dropping from 22.4% to 2.8% as constraint satisfaction plummets to 4.4%. The proposed method restores sampling accuracy to 67.8%, proving that dLLMs retain valid semantic reasoning when structural degradation is prevented.
- **The format gap is syntax-bound, not semantic**: Switching schemas from JSON to Python syntax degrades baseline accuracy severely (Dream-7B drops from 63.9% to 22.4%), yet constrained decoding recovers accuracy to 69.7%, demonstrating that models understand tool selection but fail at localized multi-token syntax coordination.
- **Log-depth tree sampling unlocks high GPU utilization**: Sequential chain inference increases latency by 114% due to CPU-GPU synchronization bottlenecks, whereas tree-structured sampling reduces overhead to just 4.5% while maintaining matching throughput.
- **Robustness under compressed denoising schedules**: As diffusion denoising steps are scaled down from 256 to 16, unconstrained models experience steep accuracy degradation due to high multi-token collision rates, whereas the proposed constrained formulation preserves structural validity and maintains consistent accuracy.

## Highlights & Insights
- **Probabilistic graphical model formulation for dLLM decoding**: By recognizing that multiplying a fully factorized mean-field proposal with a regular language chain preserves a chain-structured graphical model, the work provides a mathematically grounded, closed-form exact posterior inference framework.
- **Arithmetic circuit depth reduction for GPU parallelism**: Rather than accepting $O(L)$ recurrence as inevitable, the author repurposes arithmetic circuit restructuring to achieve an $O(\log L)$ tree-structured sampler, demonstrating how theoretical CS concepts can eliminate modern GPU hardware bottlenecks.
- **Posterior marginals as active denoising guidance**: Demonstrates that constrained decoding should not be relegated to passive output filtering; feeding constrained posterior marginals back into the diffusion remasking scheduler directly aligns denoising trajectories.

## Limitations & Future Work
- **Expressiveness bounded by regular languages**: The algorithm operates over finite automata (DFAs/NFAs) and cannot natively represent full context-free grammars (CFGs) with arbitrary nesting depths.
- **State space explosion for complex schemas**: In tasks such as Spider Text-to-SQL involving large database schemas, DFAs become exponentially large, requiring fallback to NFAs with ~100k transitions which increases memory bandwidth pressure.
- **Future directions**: Extending tractable circuit inference to bounded pushdown automata for richer grammars, and integrating tree sampling with speculative diffusion decoding to further accelerate inference.

## Related Work & Insights
- **vs DINGO (Suresh et al., NeurIPS 2025)**: DINGO pioneered FA constraints for diffusion models but was restricted to deterministic automata, dynamic programming MAP inference, and block-wise greedy decoding; the present work strictly generalizes this to nondeterministic automata, exact stochastic sampling, arbitrary remasking schedules, and logarithmic tree parallelism.
- **vs Lookahead-then-Verify (Zhang et al., 2026) & Mündler et al. (ICLR 2026)**: These CFG-oriented methods rely on rejection sampling and lookahead verification, suffering from low acceptance rates and failing to guarantee constraint satisfaction within finite steps; this paper guarantees 100% satisfaction by construction with deterministic polynomial bounds.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Formulates an exact tractable posterior product between mean-field dLLMs and finite automata, coupled with an elegant log-depth parallel tree sampler.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorous evaluation across two leading open dLLMs, five diverse tasks, greedy/sampling modes, and wall-clock latency/throughput profiles.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear mathematical derivations, transparent graphical model figures, and comprehensive algorithmic proofs.
- Value: ⭐⭐⭐⭐⭐ Critical breakthrough for deploying diffusion language models in production environments requiring structured tool and API interactions.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Confidence-Based Decoding is Provably Efficient for Diffusion Language Models](confidence_based_decoding_is_provably_efficient_for_diffusion_language_models.md)
- [\[NeurIPS 2026\] Dependency-Guided Parallel Decoding in Discrete Diffusion Language Models](dependency_guided_parallel_decoding_in_discrete_diffusion_language_models.md)
- [\[ICLR 2026\] Constrained Decoding of Diffusion LLMs with Context-Free Grammars](../../ICLR2026/llm_nlp/constrained_decoding_of_diffusion_llms_with_context-free_grammars.md)
- [\[NeurIPS 2026\] DAWN: Dependency-Aware Fast Inference for Diffusion LLMs](dawn_dependency_aware_fast_inference_for_diffusion_llms.md)
- [\[NeurIPS 2026\] Diffusion-State Policy Optimization for Masked Diffusion Language Models](diffusion_state_policy_optimization_for_masked_diffusion_language_models.md)

</div>

<!-- RELATED:END -->
