---
title: >-
  [Paper Note] LiLiCorr: Lightweight Likelihood Correlation of Parallel Drafts for Speculative Decoding
description: >-
  [ICLR 2027][LLM Efficiency][Speculative Decoding] LiLiCorr correlates per-slot marginals of a parallel diffusion drafter in one lightweight pass using context-aware unit out/in vectors, lifting acceptance length by 7-19% and winning throughput in 63 of 72 settings.
tags:
  - ICLR 2027
  - LLM Efficiency
  - Speculative Decoding
  - Parallel Drafting
  - Candidate Reranking
  - Inference Acceleration
date: 2026-12-19
content_hash: 24091397599b3ef8
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_efficiency/lilicorr_lightweight_likelihood_correlation_of_parallel_drafts_for_speculative_d/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_efficiency/lilicorr_lightweight_likelihood_correlation_of_parallel_drafts_for_speculative_d/) for clean math rendering, diagrams, and cross-venue search.

# LiLiCorr: Lightweight Likelihood Correlation of Parallel Drafts for Speculative Decoding

**Conference**: ICLR 2027  
**arXiv**: [2608.20530](https://arxiv.org/abs/2608.20530)  
**OpenReview**: [https://openreview.net/forum?id=Ahc6GUSVu3](https://openreview.net/forum?id=Ahc6GUSVu3)  
**Area**: LLM Efficiency  
**Keywords**: speculative decoding, parallel drafting, diffusion drafter, candidate reranking, inference acceleration  
**Web**: [https://en.papernotes.org/ICLR2027/llm_efficiency/lilicorr_lightweight_likelihood_correlation_of_parallel_drafts_for_speculative_d/](https://en.papernotes.org/ICLR2027/llm_efficiency/lilicorr_lightweight_likelihood_correlation_of_parallel_drafts_for_speculative_d/)  

## TL;DR
To fix the incoherence of diffusion-style parallel drafters (such as DFlash) trained only on per-position marginals, LiLiCorr runs a single lightweight pass over the top-$K$ candidates at every slot to produce context-aware `out`/`in` vectors and batched cosine compatibility scores, raising acceptance length by 7–19% with only ~3% latency overhead and achieving the highest throughput in 63 of 72 benchmark and concurrency settings.

## Background & Motivation
Speculative decoding breaks the memory-bandwidth bottleneck of autoregressive LLM inference by drafting multiple future tokens with a small model and verifying them in parallel with the target model. Diffusion-style parallel block drafters such as DFlash predict an entire block of future tokens in a single forward pass, offering a long speculative window at minimal cost. However, even though DFlash uses bidirectional attention across slots, it is optimized with per-position cross-entropy that supervises only each slot's marginal distribution. Because materializing the joint distribution over a block of length $B$ and vocabulary size $V$ requires $V^B$ states, the joint structure remains unconstrained; as a result, DFlash emits tokens that are individually plausible yet jointly incoherent, triggering early target rejections and cutting accepted prefixes short.

Existing ways to recover block coherence carry severe trade-offs under speculative decoding. Iterative masked diffusion models (such as LLaDA, MDLM, and Dream) re-mask and re-predict subsets of tokens across multiple rounds, but each refinement round costs another full drafter pass and erases the latency advantage of parallel drafting. Tree-based reranking methods such as DDTree expand marginal candidates into a draft tree verified by the target model, shifting correlation compute onto the very target passes speculative decoding aims to save—an especially poor trade in compute-bound, high-concurrency serving. Concurrently, Domino and DSpark restore dependencies at draft time without extra target passes, but they invoke a correction network autoregressively once per draft slot. DFlash2 avoids per-slot passes by scoring adjacent token pairs via static vocabulary-level predecessor and successor embeddings, yet those scores depend solely on the two token identities and ignore the surrounding draft context.

This paper sidesteps full-vocabulary joint modeling by restricting correlation to the compact lattice of top-$K$ candidates already proposed by the drafter at each slot, letting one lightweight global attention pass encode full-block context into per-candidate matching vectors so that all pairwise interactions reduce to batched matrix multiplications. **Core idea: run a single lightweight bidirectional Transformer over the $(B-1)\times K$ top-$K$ candidate lattice to emit unit-norm `out` and `in` vectors for every candidate, score adjacent transitions in parallel via scaled cosine similarity, co-train jointly with DFlash under prefix-aligned local cross-entropy and a target-weighted distractor penalty, and commit the draft via a weight-free left-to-right greedy walk.**

## Method

### Overall Architecture
Given a frozen target language model and a parallel block drafter (DFlash), each speculative step predicts a block of $B$ positions: slot $0$ is the last token committed by the target (the anchor), and slots $1,\dots,B-1$ are the speculative positions ($B=16$, i.e., 15 drafted slots). Rather than committing each slot independently via argmax, LiLiCorr retains the top-$K$ candidates per slot to form a $(B-1)\times K$ candidate lattice, executes a single lightweight scoring pass to produce unit-norm `out` and `in` vectors for every candidate, and computes all adjacent pairwise compatibility scores in parallel via batched matrix products. At inference, a cheap greedy left-to-right argmax walk selects the draft sequence without touching any network weights. During training, local prefix-aligned losses are evaluated on the oracle prefix and back-propagated into both LiLiCorr and the DFlash backbone.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["DFlash Single Forward Pass<br/>Per-slot marginals for B-1 slots"] --> B["Candidate Lattice & Global Context<br/>Top-K lattice + 2-layer Bi-Transformer + target fusion"]
    B --> C["Dual-Vector Cosine Coupling<br/>Unit out/in vectors + batched pairwise cosine scores"]
    C -->|Training| D["Prefix-Aligned Local Training & Distractor Penalty<br/>Oracle-prefix local CE + target-weighted distractor loss"]
    D -.->|Gradients via draft log-probs & hidden states| A
    C -->|Inference| E["Weight-Free Greedy Single-Pass Decoding<br/>Left-to-right greedy argmax walk"]
    E --> F["Target Parallel Verification<br/>Accept longest correct prefix"]
```

### Key Designs

**1. Candidate Lattice & Global Context: Conditioning pairwise scores on the entire draft and verifier state**

Static token-pair embeddings (as in DFlash2) assign the same compatibility score to two tokens regardless of the draft they appear in. To make every score context-sensitive, LiLiCorr keeps the top $K=8$ candidates from DFlash's marginal distribution at each speculative slot, forming a $(B-1)\times K$ lattice. Each candidate node is initialized by summing four equal-width (1024-d) vectors: a down-projected frozen target input embedding of the token, the down-projected DFlash hidden state shared across the slot's $K$ candidates, a two-layer MLP over five scalar confidence features from the drafter's slot distribution (full-vocabulary log-probability, probability, log-prob gap to the slot's top-1 token, normalized rank, and a top-1 indicator), plus learned slot and rank embeddings.

A two-layer bidirectional Transformer (width 1024, 8 heads, FFN width 2048, RMSNorm, SiLU) processes all $(B-1)\times K$ nodes jointly, augmented with per-head learned attention biases for signed slot distance and same-slot indicators so candidates interact both within and across slots. To inject the verifier's perspective, the target model's hidden state that produced the last verified token (collapsed across five captured layers, normalized, and projected) is fused into every attended node by concatenating the candidate state, target state, and their elementwise product, followed by a single linear projection and SiLU. Each candidate representation therefore reflects both the entire candidate lattice and the target model's internal view of the context.

**2. Dual-Vector Cosine Coupling: Preserving global evidence in a parallelizable pairwise form**

From each fused node, two linear heads emit a unit-norm `out` vector $\mathbf{o}_{s,k}$ and a unit-norm `in` vector $\mathbf{i}_{s,k}$ in $\mathbb{R}^{d_e}$ ($d_e=1024$), while a dedicated head maps the target anchor projection to a single unit-norm anchor vector $\mathbf{o}_0$ at slot $0$. Adjacent slots $s$ and $s+1$ are coupled by scaled cosine similarity:

$$\phi^{\mathrm{p}}(s,k,k^{\prime})=\sigma\,\cos(\mathbf{o}_{s,k},\,\mathbf{i}_{s+1,k^{\prime}}), \quad s=0,\dots,B-2$$

with fixed scale $\sigma=8.0$. Although the explicit coupling is strictly pairwise, the vectors being multiplied have already attended over the full lattice, allowing evidence from distant slots to shape local transitions while reducing all $(B-2)K^2+K$ scores (904 scores for $B=16, K=8$) to static-shape batched matrix multiplications amenable to kernel fusion and CUDA graph capture. Normalizing to unit vectors is essential for joint training stability: without this bound, score magnitudes diverge and destabilize the shared DFlash backbone, whereas scaled cosine confines every score to $[-\sigma, \sigma]$ without gradient saturation.

**3. Prefix-Aligned Local Training & Distractor Penalty: Matching prefix acceptance and suppressing costly confusers**

Because speculative decoding discards everything after the first rejected token, optimizing a global whole-chain score wastes capacity on paths that sacrifice an early slot to gain a higher-scoring tail that the verifier will never reach. LiLiCorr instead defines a local conditional distribution at each slot conditioned on the immediately preceding choice, $P_\theta(c_s \mid c_{s-1}) = \operatorname{softmax}_k(\phi^{\mathrm{p}}(s-1, c_{s-1}, k))$, and supervises it only on the **oracle prefix** $\mathcal{S}$—the longest leading run of slots where every slot's ground-truth token $g_s$ is present in the drafter's top-$K$ pool. Conditioning transitions on $g_{s-1}$ and masking beyond the first coverage miss naturally focuses capacity on early slots.

Standard cross-entropy $\mathcal{L}_{\mathrm{CE}}$ elevates the ground truth but ignores how residual probability mass is distributed across the remaining $K-1$ competitors, often leaving high scores on candidates the target strongly disfavors. Leveraging the target probabilities $q_k$ already produced during the teacher-forced target pass, the authors add a target-weighted distractor penalty:

$$\mathcal{L}_{\mathrm{dist}}=\frac{1}{|\mathcal{S}|}\sum_{s\in\mathcal{S}}\sum_{k}P_{\theta}\!\left(c_{s}=k\mid c_{s-1}=g_{s-1}\right)\operatorname{ReLU}\!\left(\log q_{g_{s}}-\log q_{k}\right)$$

Candidates ranked below $g_s$ by the target incur penalties proportional to the log-probability gap, while the rare candidates ranked above $g_s$ are clipped to zero by the rectifier. The two losses provide complementary gradients: when $P_\theta(g_s)$ is small, the distractor gradient vanishes and $\mathcal{L}_{\mathrm{CE}}$ strongly pulls $g_s$ upward; once $g_s$ gains mass, $\mathcal{L}_{\mathrm{dist}}$ selectively pushes down target-incompatible confusers. Crucially, DFlash is co-trained with LiLiCorr: while top-$K$ selection itself is non-differentiable, keeping the selected indices fixed and propagating reranker gradients through the candidates' draft log-probabilities and slot hidden states (with token embeddings frozen) teaches DFlash to propose candidate pools that correlate into longer accepted prefixes.

**4. Weight-Free Greedy Single-Pass Decoding: One parallel forward pass plus a sequential argmax walk**

Inference splits cleanly into a parallel stage and a lightweight sequential stage. The parallel stage runs LiLiCorr once to obtain all `out`/`in` vectors and computes every adjacent compatibility matrix in a batched GEMM. The sequential stage then commits slots left to right via $\hat{c}_s = \arg\max_k \phi^{\mathrm{p}}(s-1, \hat{c}_{s-1}, k)$, matching the local training objective while touching zero network weights. In contrast to Domino and DSpark, which run a neural correction step at every slot, LiLiCorr confines all neural compute to a single pass; with fused top-$K$/normalization kernels and CUDA graph capture in SGLang, the head adds only 0.299 ms per block on Qwen3-8B (3.3% of total block latency).

### Loss & Training
Joint training minimizes DFlash's exponentially decayed per-slot cross-entropy together with the two LiLiCorr reranker losses:

$$\mathcal{L} = \mathcal{L}_{\text{DFlash}} + \gamma \left[\mathcal{L}_{\mathrm{CE}} + \lambda \mathcal{L}_{\mathrm{dist}}\right], \quad \mathcal{L}_{\text{DFlash}} = -\sum_{s=1}^{B-1}\exp\!\left(-\frac{s-1}{\beta}\right)\log p_s(g_s)$$

Key hyperparameters are block size $B=16$ (15 drafted slots), pool size $K=8$, vector dimension $d_e=1024$, cosine scale $\sigma=8.0$, decay $\beta=7.0$, reranker weight $\gamma=0.25$, and distractor weight $\lambda=1.0$. The LiLiCorr head has 36.76M parameters for Qwen3-8B and 32.04M for Qwen3-4B. All systems are trained under an identical recipe: ~1.4M conversations sampled from the code, math, STEM, and general-chat splits of Nemotron Post-Training Dataset V2 (excluding multilingual splits), with all assistant turns regenerated greedily by the frozen target model; AdamW at learning rate $6\times 10^{-4}$, linear schedule with 4% warmup, global batch size 64, sequence length 3120, 512 sampled anchor positions per sequence, for 6 epochs on 8×8 H100 GPUs in bf16 with fp32 master weights.

## Key Experimental Results

### Main Results
All systems are equally optimized on a shared SGLang backend (single H100, block size 16) across frozen Qwen3-8B and Qwen3-4B targets (reasoning mode disabled), nine benchmarks (GSM8K, MATH-500, AIME 2025, HumanEval, MBPP, LiveCodeBench, AlpacaEval, MT-Bench, and SPEED), and both greedy ($T=0$) and exact rejection-sampling ($T=1$, 3-seed average) regimes, with a measured 1% throughput noise floor. The table below summarizes 9-benchmark average speedup over autoregressive decoding, block-weighted acceptance length $\tau$, absolute throughput (TPS), and per-block head latency.

| Target & Decoding Regime | Metric | LiLiCorr (Ours) | DFlash2 | Domino | DSpark | DFlash |
|------|------|------|------|------|------|------|
| Qwen3-8B, Greedy ($T=0$) | Avg Speedup / $\tau$ / TPS | **4.53×** / **6.44** / **675** | 4.44× / 6.27 / 662 | 4.30× / 6.30 / 641 | 4.29× / 6.40 / 640 | 4.09× / 5.59 / 610 |
| Qwen3-4B, Greedy ($T=0$) | Avg Speedup / $\tau$ / TPS | **4.36×** / **6.47** / **1007** | 4.32× / 6.37 / 999 | 4.08× / 6.32 / 942 | 3.98× / 6.36 / 919 | 3.97× / 5.63 / 918 |
| Qwen3-8B, Sampling ($T=1$) | Avg Speedup / $\tau$ / TPS | **3.80×** / 5.46 / **558** | 3.10× / 5.30 / 454 | 3.39× / 5.01 / 497 | 3.65× / **5.63** / 537 | 3.31× / 4.57 / 486 |
| Qwen3-4B, Sampling ($T=1$) | Avg Speedup / $\tau$ / TPS | **3.60×** / 5.51 / **821** | 2.74× / 5.34 / 624 | 3.24× / 5.10 / 738 | 3.31× / **5.58** / 754 | 3.21× / 4.63 / 732 |
| Per-block Head Cost (8B / 4B) | Latency ms (% of block) | 0.299 (3.3%) / 0.276 (4.5%) | **0.256 (2.8%) / 0.227 (3.7%)** | 0.611 (6.5%) / 0.586 (9.1%) | 0.779 (8.1%) / 0.765 (11.5%) | 0 / 0 |

To evaluate compute-bound batched serving, the authors sweep the SPEED throughput split across two input lengths (1K, 2K), three output-entropy tiers (Low, Mixed, High), and six concurrencies $c \in \{1, 2, 4, 8, 16, 32\}$ (36 operating points, Qwen3-8B greedy). LiLiCorr wins both throughput (+1.9% to +8.2% over the strongest baseline) and acceptance length (+1.1% to +5.7%) at all 36 points with zero ties. Representative 2K-input results (Speedup / $\tau$) are shown below:

| Concurrency & Entropy (2K Input) | LiLiCorr (Ours) | DFlash2 | Domino | DSpark | DFlash |
|------|------|------|------|------|------|
| $c=1$, Low Entropy | **3.83× / 5.45** | 3.54× / 4.98 | 3.39× / 4.94 | 3.48× / 5.17 | 3.37× / 4.61 |
| $c=1$, High Entropy | **2.31× / 3.12** | 2.17× / 2.92 | 2.17× / 3.04 | 2.13× / 3.03 | 2.13× / 2.80 |
| $c=32$, Low Entropy | **1.83× / 5.41** | 1.75× / 4.96 | 1.73× / 4.92 | 1.75× / 5.14 | 1.70× / 4.58 |
| $c=32$, High Entropy | **1.39× / 3.14** | 1.33× / 2.94 | 1.36× / 3.05 | 1.34× / 3.04 | 1.30× / 2.81 |

### Ablation Study
Three core ablations on Qwen3-8B (greedy, $c=1$) isolate the distractor penalty (at fixed total reranker loss weight), the greedy decoding rule versus exact Viterbi dynamic programming, and composing DFlash2's grouped causal convolution inside the DFlash backbone (`LiLiCorr + conv`).

| Config | GSM8K $\tau$ | MATH-500 $\tau$ | AIME 2025 $\tau$ | HumanEval $\tau$ | SPEED $\tau$ | 9-Benchmark Summary |
|------|------|------|------|------|------|------|
| LiLiCorr (full model, greedy decode) | 7.557 | 9.064 | 8.156 | 7.077 | 4.925 | Baseline (avg $\tau=6.44$, 675 TPS) |
| w/o $\mathcal{L}_{\mathrm{dist}}$ ($\mathcal{L}_{\mathrm{CE}}+\mathcal{L}_{\text{DFlash}}$ only) | 7.407 | 9.031 | 8.019 | 6.819 | 4.866 | Drops on all 9 benchmarks (-1.5% avg; -3.8% HumanEval) |
| Exact Viterbi DP decode (vs. greedy) | 7.408 | 8.846 | 7.792 | 7.018 | 4.756 | Drops on all 9 benchmarks (-2.64% avg; -4.46% AIME) |
| LiLiCorr + conv (with DFlash2 conv) | **7.72** | **9.24** | **8.28** | **7.39** | **4.99** | Avg $\tau$ +2.3% (6.59), 8B TPS +0.6%, head +0.136 ms |

### Key Findings
- **Both the distractor penalty and greedy decoding align directly with prefix acceptance**: removing $\mathcal{L}_{\mathrm{dist}}$ lowers acceptance length on all nine benchmarks (-1.5% average), while replacing the greedy walk with an exact Viterbi optimizer that maximizes the sum of block scores hurts all nine benchmarks (-2.64% average), confirming that protecting early slots outweighs optimizing whole-block score.
- **Throughput wins stem from combining strong acceptance with low head latency**: under $T=1$ sampling on Qwen3-8B, DSpark achieves a 3.1% longer average accepted prefix (5.63 vs. 5.46), yet its per-slot autoregressive head costs 0.779 ms (2.6× LiLiCorr's 0.299 ms), allowing LiLiCorr to complete 7.2% more verification blocks per second and serve faster overall.
- **Strong out-of-distribution generalization and batch stability**: LiLiCorr is fastest in all 44 SPEED category cells (11 categories × 2 sizes × 2 regimes), posting its widest margin on the only domain excluded from training—multilingual (+7.4% acceptance length and +6.3% throughput on Qwen3-4B greedy). Across concurrencies $c=1$ to $32$, its acceptance length remains nearly invariant (within -1.4% to +0.5%).
- **Candidate pool size $K=8$ hits the sweet spot**: $K=4$ suffers from lower ground-truth coverage, whereas $K=16$ mostly adds low-probability tail tokens while enlarging the lattice compute; both serve slower than $K=8$.

## Highlights & Insights
- **Decoupling global context encoding from local pairwise scoring**: keeping explicit coupling strictly between adjacent slots turns scoring into hardware-friendly batched GEMMs, while letting a two-layer bidirectional Transformer attend across the full lattice and target hidden state packs long-range context into the `out`/`in` vectors.
- **Unit-norm cosine scaling as a co-training stabilizer**: unconstrained inner products cause runaway score magnitudes that corrupt the shared DFlash backbone during joint fine-tuning; normalizing vectors to the unit sphere with a fixed scale $\sigma=8.0$ cleanly bounds scores to $[-\sigma, \sigma]$ without vanishing gradients.
- **Gradient flow through non-differentiable top-$K$ pools**: holding selected candidate indices fixed while passing gradients through draft log-probabilities and slot hidden states avoids Gumbel-Softmax complexity and zero-costly aligns DFlash's candidate proposals with LiLiCorr's reranking.
- **Transferable pattern**: combining a lightweight full-lattice contextualizer, dual-vector batched matrix scoring, and prefix-aligned local losses readily transfers to one-step refinement in discrete diffusion language models, non-autoregressive machine translation, and other parallel structured decoding tasks.

## Limitations & Future Work
- **Bounded by drafter top-$K$ coverage (acknowledged by authors)**: LiLiCorr only reranks the drafter's top-$K$ candidates per slot, so any slot whose ground-truth token falls outside that pool cannot be recovered, capping maximum achievable acceptance length.
- **Explicit coupling restricted to adjacent slots (acknowledged by authors)**: although distant-slot evidence enters each candidate vector via bidirectional attention, it is ultimately compressed into a single adjacent-pair cosine score; explicitly coupling non-adjacent slots while preserving low latency remains open.
- **Limited target scale and context-length evaluation**: experiments cover 4B and 8B Qwen3 targets with reasoning mode disabled and 1K/2K input lengths; evaluating 70B+ models, long chain-of-thought reasoning mode, and 32K+ contexts would clarify how head cost and acceptance gains scale.
- **Fixed block length exploration**: all experiments fix $B=16$, whereas high-acceptance math tasks already reach $\tau > 9$; studying larger blocks ($B=24$ or $32$) where lattice length $(B-1)\times K$ grows linearly is a natural next step.

## Related Work & Insights
- **vs DFlash**: DFlash is the underlying parallel diffusion drafter trained with per-slot marginal cross-entropy; adding LiLiCorr's 3.3%-overhead scoring head and co-training improves acceptance length by 7–19% and speeds up every single one of the 72 evaluated settings.
- **vs DFlash2**: DFlash2 also correlates in a single pass, but scores adjacent pairs via static vocabulary-level predecessor/successor embeddings that give identical scores regardless of context; LiLiCorr's context-aware vectors yield stronger acceptance—especially on sampling and out-of-distribution multilingual prompts—and compose orthogonally with DFlash2's drafter-side causal convolution.
- **vs Domino / DSpark**: both concurrent methods restore coherence at draft time via per-slot autoregressive correction passes costing 0.611–0.779 ms per block (2.0–2.6× LiLiCorr); even where DSpark slightly leads in $T=1$ acceptance length, LiLiCorr's much cheaper head delivers higher end-to-end throughput.
- **vs DDTree**: DDTree expands marginals into a draft tree verified by the target model, avoiding extra training but shifting correlation compute onto target passes with less efficient tree attention, which scales poorly under high-concurrency serving compared to LiLiCorr.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Formulating parallel-draft correlation as full-lattice contextual dual-vector cosine scoring with prefix-aligned local losses and distractor shaping is clean and well-motivated.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Fair apples-to-apples comparison against three strong concurrent baselines on a unified SGLang serving stack across 72 settings plus targeted ablations.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp motivation, transparent mathematical derivations and engineering details, and disciplined empirical reporting.
- Value: ⭐⭐⭐⭐⭐ Provides a highly practical, ~3%-overhead, concurrency-friendly coherence mechanism for diffusion-style speculative decoding.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Draft in Parallel, Condition Through Depth: Adjacent Causal Injection for Speculative Decoding](draft_in_parallel_condition_through_depth_adjacent_causal_injection_for_speculat.md)
- [\[ICLR 2027\] DEdit: Iterative Draft Editing for Speculative Decoding](dedit_iterative_draft_editing_for_speculative_decoding.md)
- [\[ICLR 2027\] LoopSpec: Pipelined Self-Speculative Decoding for Looped Transformers](loopspec_pipelined_self-speculative_decoding_for_looped_transformers.md)
- [\[ICLR 2027\] Early-Bird Decoding: Accelerating Diffusion LLMs with Learnable Block Sizes and Parallel Sampling](early-bird_decoding_accelerating_diffusion_llms_with_learnable_block_sizes_and_p.md)
- [\[ICLR 2027\] D-cut: Adaptive Verification Depth Pruning for Batched Speculative Decoding](d-cut_adaptive_verification_depth_pruning_for_batched_speculative_decoding.md)

</div>

<!-- RELATED:END -->
