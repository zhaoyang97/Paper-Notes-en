---
title: >-
  [Paper Note] Draft in Parallel, Condition Through Depth: Adjacent Causal Injection for Speculative Decoding
description: >-
  [ICLR 2027][LLM Efficiency][Speculative Decoding] DSpine injects gated adjacent causal conditioning at every backbone layer via a whitened output-embedding transfer space and transition-cached decoding, raising Qwen3-8B mean acceptance length from 3.77 to 4.82 (+27.8%) and SGLang throughput by 23.3% over DFlash.
tags:
  - ICLR 2027
  - LLM Efficiency
  - Speculative Decoding
  - Parallel Drafting
  - Causal Conditioning
date: 2026-12-19
content_hash: 801827c021ba6bfc
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_efficiency/draft_in_parallel_condition_through_depth_adjacent_causal_injection_for_speculat/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_efficiency/draft_in_parallel_condition_through_depth_adjacent_causal_injection_for_speculat/) for clean math rendering, diagrams, and cross-venue search.

# Draft in Parallel, Condition Through Depth: Adjacent Causal Injection for Speculative Decoding

**Conference**: ICLR 2027  
**arXiv**: [2609.36173](https://arxiv.org/abs/2609.36173)  
**OpenReview**: [https://openreview.net/forum?id=FYP80cTIdc](https://openreview.net/forum?id=FYP80cTIdc)  
**Area**: LLM Efficiency  
**Keywords**: Speculative Decoding, Parallel Drafting, Causal Conditioning Injection, Transition Cache, LLM Inference Acceleration  
**Web**: [https://en.papernotes.org/ICLR2027/llm_efficiency/draft_in_parallel_condition_through_depth_adjacent_causal_injection_for_speculat/](https://en.papernotes.org/ICLR2027/llm_efficiency/draft_in_parallel_condition_through_depth_adjacent_causal_injection_for_speculat/)  

## TL;DR
This paper introduces DSpine, a parallel speculative drafter that injects gated adjacent causal conditioning at every backbone layer through a unified output-embedding transfer space and a parallel transition cache, unfolding token dependencies across network depth without sequential drafting steps and raising Qwen3-8B mean acceptance length from DFlash's 3.77 to 4.82 (+27.8%) with 23.3% higher SGLang serving throughput.

## Background & Motivation
Autoregressive decoding remains a primary latency bottleneck in large language models (LLMs). Speculative decoding accelerates generation losslessly by pairing a lightweight drafter that proposes multiple candidate tokens with a single parallel verification pass of the target model. Autoregressive drafters such as EAGLE-3 reuse target-model features and naturally condition each token on previously drafted predecessors, yet still pay one sequential drafting step per position. Diffusion-inspired parallel drafters such as DFlash predict an entire masked block in a single forward pass, eliminating sequential drafting overhead, but because every position predicts before its predecessors commit to tokens, the proposal distribution factorizes independently across positions. Individually plausible candidates frequently form inconsistent continuations, and because target verification accepts tokens strictly in prefix order, a single early mismatch truncates the remainder of the cheaply drafted block.

Recent remedies attempt to restore intra-block dependency mainly through lightweight post-backbone modules—such as Domino's causal correction branch, DSpark's sequential decoding head, or DFlash2's path selector—while DFlash2 also inserts local two-tap convolutions inside the backbone. However, local convolutions blend a predecessor's token-predictive signal with its general contextual state, and deferring conditioning until after the backbone confines predecessor information to the final-layer vocabulary space, preventing it from shaping intermediate representations. To diagnose this bottleneck, the authors probe a frozen Qwen3-8B-DFlash-b16 drafter and uncover two complementary phenomena: first, layer-wise readouts show that early block positions already form recoverable token-predictive cues in shallow layers while successor predictions are still developing; second, even with completely correct earlier history, replacing only the immediate predecessor with its draft prediction drops successor accuracy by 31.8 percentage points on average, and under a fixed number of injection layers, supplying accurate adjacent predecessor features earlier in the network outperforms late injection by 14.8 points on average.

Together, these findings show that shallow prefix states already contain useful predictive cues and that successors benefit substantially from receiving them early. **Core idea: build DSpine around a unified transfer space derived from the target model's whitened output embeddings, inject each predecessor's predicted feature into its immediate successor via gated residual writes at every backbone layer so causal dependencies unfold through depth while positions update in parallel, and reuse the exact same final-layer injection pathway with a parallel transition cache for predecessor-conditioned decoding.**

## Method

### Overall Architecture
DSpine employs a five-layer block-causal Transformer backbone that takes the confirmed anchor token $x_0$, $M$ masked candidate positions, and target-model context K/V fused from five target layers, updating all block positions in one parallel forward pass. Before drafting, the frozen target LM head rows are centered and PCA-whitened to form a fixed, layer-shared unified transfer space $C$. After every Transformer layer, each position projects its pre-injection hidden state into this space and transmits a gated message strictly to its immediate successor, while block-causal attention keeps information flowing unidirectionally from predecessors to successors. At inference time, the final layer proposes top-$K$ candidates per position and reuses the final-layer injection pathway to precompute a parallel transition cache over adjacent candidate pairs, turning sequential conditional scoring into lightweight table lookup before lossless target verification; during training, layer-wise cosine alignment against ground-truth token embeddings in $C$ encourages shallow layers to form crisp predictive features early.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input: Anchor + Masked Block<br/>+ Target Context K/V"] --> B["Unified Transfer Space<br/>PCA-Whitened Target LM Head Table C"]
    B --> C["Gated Adjacent Causal Injection & Block-Causal Attention<br/>L Parallel Layers, Causal Chain Unfolds Through Depth"]
    C -->|Inference: Reuse Final-Layer Injection| D["Transition-Cached Predecessor-Conditioned Decoding<br/>Parallel K² Score Table + Sequential Selection"]
    C -->|Training: Layer-Wise Feature Alignment| E["Layer-Wise Output-Embedding Supervision<br/>Cosine Alignment with Ground-Truth Embeddings"]
    D --> F["Output: Draft Sequence & Target Verification"]
```

### Key Designs

**1. Unified Transfer Space: Bridging In-Layer Predictions and Final-Layer Token Decoding via Whitened Target Output Embeddings**

Existing parallel drafters pass entangled contextual hidden states inside the backbone and discrete token IDs after the backbone, forcing separate mechanisms for in-layer interaction and post-backbone conditional decoding. Observing that the rows of the target LM head naturally encode token-discriminative directions, DSpine constructs a fixed transfer table $C$ by $\ell_2$-normalizing each row of the frozen LM head, subtracting the vocabulary mean, applying PCA whitening to retain the top $r=1024$ principal components, and re-normalizing each row. Whitening removes the common component shared across all tokens so that directions in $C$ directly distinguish tokens.

In this shared space, an undecided predecessor's prediction and a committed token take the exact same geometric form. After layer $\ell$, a position's pre-injection hidden state $u_{\ell,t}$ is mapped via a layer-specific projection $R_\ell$ to a predicted feature $z_{\ell,t} = \sqrt{r}\,\mathrm{normalize}(R_\ell u_{\ell,t})$ without vocabulary-level decoding, whereas a known token $x$ (such as the anchor or an already decoded predecessor) enters directly via table lookup as $\sqrt{r}\,C_x$. Consequently, one injection pathway seamlessly carries soft predictive features inside the backbone and exact token embeddings during final-layer conditional decoding.

**2. Gated Adjacent Causal Injection & Block-Causal Attention: Unfolding the Causal Chain Across Depth in Parallel**

Because shallow-layer predecessor predictions are still forming and vary in reliability, indiscriminately mixing neighboring states—as in local convolutions—risks corrupting successor representations. After every Transformer layer $\ell$, DSpine passes information strictly from immediate predecessor $t-1$ to successor $t$, letting both receiver and predecessor features jointly compute a sigmoid gate that modulates a projected message written back to the residual stream at the scale of the original state's RMS:

$$g_{\ell,t} = \sigma\!\left(G_q z_{\ell,t} + G_p z_{\ell,t-1} + b\right), \quad m_{\ell,t} = A z_{\ell,t-1}$$

$$h_{\ell,t} = u_{\ell,t} + \mathrm{RMS}(u_{\ell,t})\, W_\ell \left(g_{\ell,t} \odot m_{\ell,t}\right)$$

Here $A, G_q, G_p, b$ are shared across layers, while each layer has its own write matrix $W_\ell$. Initializing $R_\ell$ with the principal-component matrix $P_r^\top$ and zero-initializing $W_\ell, G_p, b$ ensures every injection starts as an identity map. Because all messages within a layer read pre-update states, positions update fully in parallel; across layers, information received by $t-1$ at layer $\ell$ shapes the prediction passed to $t$ at layer $\ell+1$, unfolding multi-step causal conditioning through depth. DSpine also replaces DFlash's bidirectional block attention with block-causal attention (position $t$ attends only to target context K/V and block positions $0,\dots,t$), aligning attention with injection and preventing ground-truth predecessor cues from leaking backward during training. Merging the three projections into one GEMM and executing two fused kernels inside the CUDA graph keeps total five-layer injection overhead under 0.15 ms per round while adding only ~33M parameters (~3% of the backbone).

**3. Transition-Cached Predecessor-Conditioned Decoding: Reusing Final-Layer Injection for Parallel Candidate Scoring**

After the final layer, each position obtains its initial top-$K$ ($K=16$) candidates through the final RMSNorm and shared LM head. Re-scoring each position sequentially as predecessor tokens are chosen would reintroduce heavy serial matrix multiplications. Instead, DSpine performs last-write refinement by reusing the final-layer injection module: given a candidate token $s$ at position $t-1$, it replaces the predicted feature $z_{L,t-1}$ with $\sqrt{r}\,C_s$, recomputes the final-layer gate and residual write from the cached pre-injection state $u_{L,t}$, and scores position $t$'s candidates via the shared LM head to obtain conditional scores $S_t(s,v)$.

Crucially, because last-write refinement depends only on the immediate predecessor's token, DSpine introduces a transition cache that precomputes refined features and scores for all $K^2 = 256$ adjacent candidate pairs in parallel before selection, populating $T_t[i,j] = S_t(v_{t-1,i}, v_{t,j})$. Trading a modest parallel scoring pass for eliminating sequential matrix ops reduces left-to-right token selection to trivial indexing (greedy) or cached-distribution sampling, cutting conditional decoding latency to less than half that of DSpark's and Domino's post-backbone heads.

**4. Layer-Wise Output-Embedding Supervision: Shaping Shallow Predictive Features Without Harming Contextual Computation**

Relying solely on final-layer language modeling loss leaves shallow predicted features weakly shaped and misaligned with the ground-truth token embeddings $C_x$ injected during last-write refinement. Conversely, applying full-vocabulary cross-entropy at every layer degrades accuracy (as confirmed in ablations) because forcing intermediate hidden states to act as full classifiers disrupts downstream contextual processing. DSpine instead reuses $f_\ell$ on post-injection states to read out $e_{\ell,i} = f_\ell(h_{\ell,i})$ and aligns it directionally with the ground-truth embedding $C_{y_i}$ in the unified transfer space:

$$\mathcal{L}_{\mathrm{emb}} = \sum_{\ell=1}^{L} \sum_i w_i \left[1 - \cos\!\left(e_{\ell,i}, C_{y_i}\right)\right]$$

where $w_i = \exp(-(t_i - 1)/\gamma)$ with $\gamma=7$. Constraining only the direction of a low-dimensional projection leaves the full residual stream free for contextual computation while simultaneously promoting early predictive cues, training successors to exploit injected messages, and closing the representation gap between in-layer predictions and decoded token embeddings.

### Loss & Training
During training, the target model, shared input embeddings, and LM head remain frozen. DSpine jointly supervises two outputs with equal weight: the standard full-vocabulary backbone output and the last-write refinement output computed using the ground-truth predecessor token over the top-$K$ candidates. Both use a DSpark-style mixture of token cross-entropy and probability $\ell_1$ distance ($\alpha=0.1$; for refinement, CE is computed when the ground-truth token lies in top-16 and $\ell_1$ is evaluated against the renormalized target distribution whenever the candidate set captures more than $10^{-4}$ of target probability):

$$\mathcal{L}_{\mathrm{dist}} = \sum_i w_i \Bigl[-\alpha \log q_i(y_i) + (1-\alpha)\,\|q_i - p_i\|_1\Bigr], \quad \mathcal{L} = \mathcal{L}_{\mathrm{dist}} + \lambda\,\mathcal{L}_{\mathrm{emb}}$$

where $\lambda = \beta_t\,\mathrm{sg}(\mathrm{CE}_{\mathrm{bb}})$ with $\beta_t$ ramping linearly from 0 to 0.5 over the first 146 steps. To bootstrap injection early in training when shallow predictions are noisy, DSpine applies a correct-predecessor curriculum (scheduled sampling) to layers 1–3, substituting $\sqrt{r}\,C_{y_{t-1}}$ for predecessor features with probability $p=0.5$ during the first sixth of training and linearly decaying $p$ to 0 by one third while keeping receiver features model-derived. All drafters are trained for 6 epochs (3,655 steps) on target-regenerated ShareGPT data with block size 16 (1 anchor + 15 candidates), global batch size 112, and AdamW at peak learning rate $6\times 10^{-4}$.

## Key Experimental Results

### Main Results
Evaluated on Qwen3-8B and Qwen3-4B (thinking mode disabled) across seven math, code, and chat benchmarks in SGLang, with all baselines retrained on identical data and five-layer backbones (Table 1; each cell reports mean acceptance length $\tau$ at temperature 0 / temperature 1):

| Model | Method | GSM8K | MATH-500 | HumanEval | MBPP | LCB | MT-Bench | Arena-Hard | Avg. $\tau$ |
|-------|--------|-------|----------|-----------|------|-----|----------|------------|-------------|
| Qwen3-8B | DFlash | 4.25 / 3.96 | 4.23 / 3.86 | 3.92 / 3.59 | 3.93 / 3.56 | 3.53 / 2.99 | 3.27 / 2.97 | 3.30 / 2.80 | 3.77 / 3.39 |
| Qwen3-8B | Domino | 4.83 / 4.52 | 4.81 / 4.30 | 4.21 / 3.79 | 4.31 / 3.85 | 3.90 / 3.23 | 3.58 / 3.18 | 3.61 / 2.99 | 4.18 / 3.69 |
| Qwen3-8B | DSpark | 4.99 / 4.61 | 4.90 / 4.48 | 4.43 / 4.07 | 4.50 / 4.12 | 4.01 / 3.49 | 3.69 / 3.37 | 3.69 / 3.26 | 4.32 / 3.92 |
| Qwen3-8B | DFlash2 | 5.03 / 4.56 | 5.10 / 4.47 | 4.43 / 4.04 | 4.52 / 4.06 | 4.09 / 3.50 | 3.71 / 3.35 | 3.82 / 3.29 | 4.39 / 3.90 |
| Qwen3-8B | **DSpine (Ours)** | **5.67 / 5.31** | **5.49 / 5.05** | **4.94 / 4.63** | **4.98 / 4.61** | **4.46 / 3.91** | **4.11 / 3.79** | **4.12 / 3.62** | **4.82 / 4.42** |
| Qwen3-4B | DFlash | 4.16 / 3.98 | 4.14 / 3.82 | 3.77 / 3.62 | 3.92 / 3.65 | 3.42 / 2.99 | 3.29 / 3.16 | 3.26 / 2.89 | 3.71 / 3.44 |
| Qwen3-4B | Domino | 4.79 / 4.58 | 4.73 / 4.31 | 4.22 / 4.00 | 4.39 / 4.09 | 3.79 / 3.25 | 3.66 / 3.42 | 3.61 / 3.16 | 4.17 / 3.83 |
| Qwen3-4B | DSpark | 5.00 / 4.64 | 4.90 / 4.47 | 4.38 / 4.12 | 4.59 / 4.20 | 3.93 / 3.48 | 3.80 / 3.51 | 3.71 / 3.33 | 4.33 / 3.96 |
| Qwen3-4B | DFlash2 | 5.14 / 4.63 | 5.15 / 4.51 | 4.59 / 4.10 | 4.72 / 4.20 | 4.10 / 3.50 | 3.90 / 3.51 | 3.91 / 3.44 | 4.50 / 3.98 |
| Qwen3-4B | **DSpine (Ours)** | **5.53 / 5.22** | **5.38 / 4.94** | **4.79 / 4.59** | **5.04 / 4.67** | **4.29 / 3.79** | **4.19 / 3.84** | **4.02 / 3.64** | **4.75 / 4.38** |

In SGLang end-to-end serving tests (temperature 0, concurrency 2–32 across GSM8K, MATH-500, HumanEval, and MBPP), DSpine delivers the highest throughput across every task and concurrency level: on Qwen3-8B it outperforms DFlash by 23.3% and the strongest baseline DFlash2 by 11.1% on average, reaching **4.01×** speedup over autoregressive decoding on MATH-500 at concurrency 2 (1,522 vs. 380 tokens/s); on Qwen3-4B it leads DFlash2 by 6.5% on average and reaches **3.80×** speedup (2,087 vs. 550 tokens/s).

### Ablation Study
Component ablation (Table 2, Qwen3-8B at temperature 0) and intermediate-layer supervision comparison (Table 3, injection disabled, trained for 3 epochs on Qwen3-8B at temperature 0):

| Config | MATH-500 ($\tau$) | MBPP ($\tau$) | MT-Bench ($\tau$) | Note |
|--------|-------------------|---------------|-------------------|------|
| DSpine (full model) | **5.49** | **4.98** | **4.11** | Full model with layer-wise injection and last-write refinement |
| w/o last-write refinement | 5.11 | 4.65 | 3.82 | Removing predecessor-conditioned decoding drops $\tau$ by 6.6%–7.1% |
| w/o refinement & injection | 4.93 | 4.54 | 3.67 | Further removing in-layer injection enlarges drop to 8.8%–10.7% |
| None (DFlash, 3 epochs) | 3.75 | 3.48 | 2.91 | Unsupervised baseline with injection disabled |
| Per-layer Token CE (3 epochs) | 3.67 | 3.40 | 2.84 | Full-vocabulary CE at intermediate layers hurts accuracy |
| Per-layer Embedding cosine (3 epochs) | **3.85** | **3.63** | **2.99** | Directional alignment in whitened space improves all tasks |

### Key Findings
- **In-layer injection and last-write refinement are complementary**: Removing last-write refinement reduces $\tau$ by 6.6%–7.1%, and additionally removing layer-wise parallel injection deepens the drop to 8.8%–10.7%, confirming that implicit depth-wise conditioning and explicit final-layer token conditioning each contribute distinct gains.
- **Low-dimensional directional supervision beats full-vocabulary CE**: Supervising intermediate layers with full-vocabulary cross-entropy underperforms the unsupervised baseline across all three tasks, verifying that forcing intermediate states to classify tokens interferes with contextual computation, whereas cosine alignment in the compact whitened embedding space consistently helps.
- **Wider lead under stochastic sampling ($T=1$)**: On Qwen3-8B, DSpine's margin over the strongest baseline widens from +10.0% at $T=0$ (vs. DFlash2) to +12.8% at $T=1$ (vs. DSpark), and on Qwen3-4B from +5.4% to +10.1%, reflecting the greater importance of explicit predecessor conditioning when predecessor tokens have higher entropy.
- **Negligible per-round latency overhead**: SGLang profiling shows target verification accounts for 72%–76% of round time, while DSpine's five-layer parallel injection adds at most 0.15 ms per round and transition-cached decoding costs less than half as much as DSpark's or Domino's post-backbone heads. Total round time matches DFlash2 (7.14 vs. 7.19 ms), cutting decoding time per generated token by 10.9%.

## Highlights & Insights
- **Empirically grounded architectural design**: Rather than heuristically stacking post-processing heads, the authors run controlled probes on DFlash—measuring shallow readout accuracy, prefix-conditioning timing, and adjacent-predecessor vs. earlier-history impact (31.8-point content effect and 14.8-point early-injection advantage)—which directly motivate layer-1-onward adjacent injection.
- **Three-way unification via the whitened transfer space**: PCA-whitening the frozen target LM head yields a token-discriminative space that simultaneously cleans in-layer predictive messages, enables direct scheduled-sampling substitution during training, and lets final-layer token conditioning reuse the exact same injection parameters without extra heads.
- **Folding serial conditional scoring into parallel matrix compute**: Exploiting the first-order Markov dependency of last-write refinement, the transition cache precomputes all $K^2$ adjacent pair scores in parallel before sequential selection—a reusable systems trick directly applicable to other block-diffusion or parallel speculative drafters.

## Limitations & Future Work
- **First-order adjacent communication scope**: Both layer-wise injection and transition-cached decoding restrict single-step communication to $t-1 \to t$; while $L$ layers propagate dependencies up to $L$ positions, modeling longer-range intra-block coupling or tree-structured drafts may benefit from broader or adaptive communication ranges.
- **Limited target-model scale and decoding regimes**: Experiments focus on Qwen3-4B and Qwen3-8B (non-thinking mode) with a fixed draft block size of 16; generalization to larger dense models (32B/70B+), MoE architectures, long chain-of-thought (thinking mode), and dynamic tree verification remains unverified.
- **Narrowing speedup at high concurrency**: In SGLang serving tests, speedup over autoregressive decoding narrows from 3.57×–4.01× at concurrency 2 to 1.56×–1.81× at concurrency 32 as verification becomes compute-bound, suggesting future integration with adaptive draft lengths or concurrency-aware verification budgets.

## Related Work & Insights
- **vs DFlash**: DFlash uses bidirectional block attention to predict masked positions independently in one pass, suffering from intra-block token inconsistencies; DSpine switches to block-causal attention with layer-wise gated adjacent injection, raising Qwen3-8B mean acceptance length by 27.8% without adding sequential drafting steps.
- **vs Domino / DSpark**: Both append post-backbone causal correction branches or sequential heads operating in the final-layer vocabulary space with non-trivial decoding overhead; DSpine injects causal conditioning throughout all backbone layers and reuses the final layer with a parallel transition cache, achieving substantially higher acceptance length at less than half the conditional decoding latency.
- **vs DFlash2**: DFlash2 relies on local two-tap causal convolutions inside the backbone plus a separate path selector after the backbone; DSpine isolates token-predictive signals in a whitened output-embedding space with gated residual writes and layer-wise cosine supervision, outperforming DFlash2 by 10.0% in acceptance length and 11.1% in SGLang throughput on Qwen3-8B.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Unfolding parallel-draft causal conditioning across network depth and unifying in-layer injection with transition-cached decoding via a whitened output-embedding space is remarkably cohesive.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Controlled diagnostic probes, seven-benchmark dual-temperature acceptance tests, multi-concurrency SGLang throughput, and targeted ablations are thorough; larger or MoE target models would make it even stronger.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear narrative progression from empirical observations to architecture design and fused-kernel deployment, supported by informative figures.
- Value: ⭐⭐⭐⭐⭐ Delivers substantial acceptance-length and real serving throughput gains with essentially zero per-round latency penalty, offering immediate practical value for LLM inference engines.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] LiLiCorr: Lightweight Likelihood Correlation of Parallel Drafts for Speculative Decoding](lilicorr_lightweight_likelihood_correlation_of_parallel_drafts_for_speculative_d.md)
- [\[ICLR 2027\] D-cut: Adaptive Verification Depth Pruning for Batched Speculative Decoding](d-cut_adaptive_verification_depth_pruning_for_batched_speculative_decoding.md)
- [\[ICLR 2027\] DEdit: Iterative Draft Editing for Speculative Decoding](dedit_iterative_draft_editing_for_speculative_decoding.md)
- [\[ICLR 2027\] On the SPOT: Enhancing Speculative Decoding for Diffusion Language Models via Commit-Order Prediction](on_the_spot_enhancing_speculative_decoding_for_diffusion_language_models_via_com.md)
- [\[ICLR 2026\] Learning To Draft: Adaptive Speculative Decoding with Reinforcement Learning](../../ICLR2026/llm_efficiency/learning_to_draft_adaptive_speculative_decoding_with_reinforcement_learning.md)

</div>

<!-- RELATED:END -->
