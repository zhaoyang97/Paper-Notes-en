---
title: >-
  [Paper Note] Early-Bird Decoding: Accelerating Diffusion LLMs with Learnable Block Sizes and Parallel Sampling
description: >-
  [ICLR 2027][LLM Efficiency][Diffusion LLM] EB-Decode accelerates frozen diffusion LLMs via learnable non-contiguous block routing (LBS) and position-aware parallel sampling (LPS), achieving 3.53-18.76x throughput gains with comparable accuracy.
tags:
  - ICLR 2027
  - LLM Efficiency
  - Diffusion LLM
  - Parallel Decoding
  - Inference Acceleration
date: 2026-12-19
content_hash: fad0c0fdf143aa09
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_efficiency/early-bird_decoding_accelerating_diffusion_llms_with_learnable_block_sizes_and_p/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_efficiency/early-bird_decoding_accelerating_diffusion_llms_with_learnable_block_sizes_and_p/) for clean math rendering, diagrams, and cross-venue search.

# Early-Bird Decoding: Accelerating Diffusion LLMs with Learnable Block Sizes and Parallel Sampling

**Conference**: ICLR 2027  
**arXiv**: [2609.16450](https://arxiv.org/abs/2609.16450)  
**OpenReview**: [https://openreview.net/forum?id=WcUj2Wloi5](https://openreview.net/forum?id=WcUj2Wloi5)  
**Area**: LLM Efficiency  
**Keywords**: Diffusion LLM, Parallel Decoding, Learnable Block Size, Early-Bird Decoding, Inference Acceleration  
**Web**: [https://en.papernotes.org/ICLR2027/llm_efficiency/early-bird_decoding_accelerating_diffusion_llms_with_learnable_block_sizes_and_p/](https://en.papernotes.org/ICLR2027/llm_efficiency/early-bird_decoding_accelerating_diffusion_llms_with_learnable_block_sizes_and_p/)  

## TL;DR
To eliminate the inference redundancy caused by fixed block sizes and static confidence thresholds in diffusion large language models (dLLMs), this paper introduces EB-Decode, a plug-in framework combining a learnable block size router (LBS) and a position-aware parallel sampler (LPS) that achieves $3.53\text{--}18.76\times$ higher throughput than vanilla decoding (up to $1.58\times$ over Fast-dLLM) without modifying pretrained weights.

## Background & Motivation
Diffusion large language models (dLLMs), such as LLaDA, Dream, and Gemini Diffusion, promise to break the sequential token-by-token bottleneck of autoregressive (AR) models by iteratively denoising masked positions in parallel with bidirectional context. In open-source deployments, however, dLLMs still lag far behind comparably sized AR models in accuracy-efficiency trade-offs: on a single A100-40GB GPU, LLaMA3-8B-Instruct reaches 48.0 tokens/s while LLaDA-8B-Instruct manages only 3.5 tokens/s, and cutting denoising steps from 1,024 to 256 causes accuracy to plummet from 83.5% to 54.1%. Prior acceleration approaches—including semi-AR block decoding, KV caching (e.g., Fast-dLLM, dLLM-Cache), heuristic dynamic blocking (e.g., delimiter-based AdaBlock-dLLM or entropy-boundary Swordsman), and step distillation—still rely on fixed block partitions or static confidence thresholds, or learn parallel sampling only within fixed-length blocks (e.g., Learn2PD).

These static rules implicitly assume uniform token difficulty across a sequence, contradicting the heterogeneous structure of language and code. Empirical analysis of dLLM denoising trajectories uncovers two overlooked "early-bird" (EB) phenomena. First, token uncertainty follows a **staircase entropy pattern**: semantically coherent, predictable spans (such as math reasoning connectives or code function signatures) form long low-entropy plateaus punctuated by brief high-entropy spikes. Fixed blocks arbitrarily slice through easy plateaus and force hard tokens to be resolved before surrounding easy context can be decoded. Second, dLLMs exhibit an **early convergence phenomenon**: on GSM8K, 96.3% of tokens under vanilla decoding and 62.5% under confidence-based decoding already reach their correct top-1 prediction at least one step before commitment (with mean lead times of 13.4 and 2.3 steps, respectively), yet are repeatedly remasked because their confidence has not crossed the static threshold.

Rather than modifying pretrained dLLM parameters, this paper replaces both static decisions—"where to decode" and "when to commit"—with lightweight learnable routers that reuse the backbone's forward pass. **Core idea: introduce the plug-in EB-Decode framework, where a Learnable Block Size (LBS) router dynamically clusters tokens of similar difficulty into variable-length, non-contiguous active blocks using entropy and semantic embeddings, and a position-aware Learnable Parallel Sampling (LPS) router jointly models intra-block positions and uncertainty statistics to commit converged tokens early before reaching the static confidence threshold.**

## Method

### Overall Architecture
EB-Decode keeps the pretrained base dLLM completely frozen and inserts two lightweight Transformer routers into the standard iterative denoising loop—LBS ($\sim 0.6\text{M}$ parameters) and LPS ($\sim 0.03\text{M}$ parameters)—reusing the predictive distributions produced by each backbone forward pass. Whenever no active block is open, LBS scores all currently masked positions from their normalized entropy and top-1 predicted tokens, and a three-stage inference filter refines these scores into a variable-length, potentially non-contiguous active block. At every step within that active block, LPS combines normalized intra-block positions with four uncertainty statistics to predict early-commit probabilities, which are unioned with the standard confidence threshold to unmask tokens in parallel until the block is fully resolved.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Prompt + Masked Sequence<br/>Frozen dLLM Forward Pass"] --> B["Learnable Block Size Router (LBS)<br/>Fuse Entropy & Predicted Tokens"]
    B --> C["Three-Stage Inference Filtering<br/>EOS Removal / Max-Gap / Min-Tokens Fallback"]
    C --> D["Position-Aware Parallel Sampler (LPS)<br/>Transformer over Intra-Block Position & Uncertainty"]
    D --> E["Union Commit Rule<br/>Unmask via Confidence or LPS Threshold"]
    E -->|Block Unresolved| D
    E -->|Block Resolved & Masks Remain| B
    E -->|All Positions Unmasked| F["Final Generated Sequence"]
```

### Key Designs

**1. Learnable Block Size Router (LBS): Dynamically Forming Non-Contiguous Variable-Length Blocks**

Fixed block boundaries split low-entropy plateaus across passes and allow isolated hard tokens to bottleneck surrounding easy positions. Whenever a new block is needed, the LBS router $\mathcal{R}_{\phi}$ predicts a per-position inclusion probability $p_{\phi}^{i}=\sigma(\mathcal{R}_{\phi}(\tilde{H}^{i},\hat{x}^{i}))$ for every masked token. Crucially, it fuses two complementary branches: a two-layer MLP encoding the normalized Shannon entropy $\tilde{H}^{i}$ to capture local uncertainty, and a linear projection of the frozen base model's token embedding for the top-1 predicted token $\hat{x}^{i}$. Entropy alone cannot distinguish harmless uncertainty among interchangeable function words from genuine uncertainty on context-dependent content words; incorporating token semantics lets the router isolate semantically coherent plateaus of uniform difficulty. The two 64-dimensional embeddings are concatenated, fused, combined with learnable positional embeddings, and passed through a 2-layer, 128-dim, 4-head Transformer encoder. Because inclusion is scored per position, LBS naturally forms non-contiguous blocks, skipping high-entropy spikes so that easy surrounding context is decoded first and later supplies richer right-side context for resolving hard tokens.

**2. Three-Stage Inference Filtering: Enforcing Spatial Coherence and Preventing Premature Truncation**

Directly thresholding the LBS router output into a candidate set $\mathcal{C}=\{i:p_{\phi}^{i}>0.5\}$ exposes three failure modes at inference time, which EB-Decode eliminates with three sequential filters. First, **EOS removal** strips all positions whose top-1 prediction is an end-of-sequence token: sequence-tail `<|endoftext|>` predictions exhibit near-zero entropy at almost every step (appearing in the top-5 predictions at 96.30% of sampled tail positions), so unmasking them early prematurely truncates multi-step reasoning and code generation. Second, the **max-gap constraint ($g_{\max}$)** scans from the leftmost candidate and discards any position (along with all subsequent candidates) whose distance to its predecessor exceeds $g_{\max}$ ($5$ for bidirectional dLLMs), preventing a block from straddling a wide unresolved hard region. Third, the **min-tokens fallback ($L_{\min}$)** reverts to selecting the first 32 masked positions from left to right whenever fewer than $L_{\min}$ tokens survive filtering ($8$ for LLaDA-8B and Dream-7B; $16$ for LLaDA-1.5), avoiding degeneration into scattered isolated tokens. When adapting to block-forward dLLMs with block-causal attention (e.g., LLaDA 2.0, SDAR), tightening $g_{\max}$ from $5$ to $1$ suffices to enforce contiguous block filling.

**3. Position-Aware Learnable Parallel Sampling (LPS) & Union Commit: Early Finalization in Variable-Length Blocks**

Even within difficulty-aligned blocks, a static confidence threshold forces early-converged tokens to be repeatedly remasked. The LPS router $\mathcal{R}_{\psi}$ learns when each masked position inside a variable-length block $\mathcal{B}$ has stabilized. Unlike MLP-based filters such as Learn2PD that require fixed block lengths, LPS uses a 2-layer, 32-dim, 4-head pre-norm Transformer encoder ($\sim 27\text{k}$ parameters) over all positions in $\mathcal{B}$, allowing cross-position correlation across arbitrary block sizes. Each position takes its normalized intra-block coordinate $\mathrm{pos}^{i}=(i-b)/|\mathcal{B}|\in[0,1]$ (with $b$ as the left block boundary) concatenated with a four-dimensional feature vector $f_{t}^{i}=(\kappa_{t}^{i},\tilde{H}_{t}^{i},\Delta_{t}^{i},\rho_{t})$: top-1 confidence $\kappa_{t}^{i}$, normalized entropy $\tilde{H}_{t}^{i}$ for absolute uncertainty, top-1/top-2 probability margin $\Delta_{t}^{i}$ for relative ambiguity, and the block-wise mask ratio $\rho_{t}$ for global denoising progress. At inference, EB-Decode applies a **union commit rule**, unmasking every masked position in $\mathcal{B}$ that satisfies either $\kappa^{i}\ge\tau$ or $p_{\psi}^{i}>\tau_{\psi}$, and falling back to committing the single highest-confidence masked token if neither triggers to prevent stalling. This preserves standard high-confidence commits while recovering correct-but-underconfident early-bird tokens.

### A Worked Example
Consider generating a 512-token GSM8K reasoning trace. At a given step, the frozen dLLM outputs distributions for all masked positions: an upcoming boilerplate connective span ("To solve this problem, we first need to ...") forms a low-entropy plateau containing one or two high-entropy numeric slots, while the final five sequence positions are dominated by low-entropy `<|endoftext|>` predictions. LBS scores all masked positions, and the three-stage filter immediately drops the tail EOS candidates, bridges the narrow high-entropy gap within $g_{\max}=5$, and truncates distant candidates beyond the gap to form a non-contiguous active block $\mathcal{B}$. Inside $\mathcal{B}$, several connective tokens already converge to their final top-1 predictions by step 2 with confidence $0.82 < \tau=0.9$. Combining their low entropy, wide top-1/top-2 margin, and relative block positions, LPS assigns commit probabilities exceeding $\tau_{\psi}=0.89$ and finalizes them in parallel. Once $\mathcal{B}$ is resolved, LBS selects the next block, where the previously skipped hard numeric slots now benefit from unmasked context on both sides.

### Loss & Training
Both routers are trained independently with the base dLLM frozen and require no human annotations:

- **LBS Router Training**: Trained in a block-wise masking setup on dLLM-generated responses from 92,000 math prompts sampled from GSM8K, PRM12K, and Numina-Math. A single frozen forward pass yields per-position entropy, predicted token IDs, and the base dLLM's per-masked-token cross-entropy $\ell_{\mathrm{CE}}^{i}$. The router minimizes a weighted cross-entropy loss minus an inclusion regularizer:

$$\mathcal{L}_{\mathrm{LBS}} = \frac{1}{|\mathcal{M}|}\sum_{i\in\mathcal{M}}\sigma(O_{\phi}^{i})\cdot \ell_{\mathrm{CE}}^{i} - \frac{1}{|\mathcal{M}|}\sum_{i\in\mathcal{M}}\sigma(O_{\phi}^{i})$$

The first term encourages high inclusion probabilities where the base dLLM is already accurate (low $\ell_{\mathrm{CE}}^{i}$), while the subtracted second term prevents the degenerate zero-selection solution and stabilizes block sizes. Training runs for 6 epochs with AdamW ($\mathrm{lr}=5\times 10^{-5}$) on 8×A100 GPUs in roughly 2 hours.

- **Self-Supervised LPS Router Training**: Built via a generate-then-replay pipeline on 10,000 AQUA-RAT prompts. Decoding with LBS produces a completed sequence $x_{0}$ used as the self-supervised convergence target. During oracle-aligned replay, each masked position receives label $y_{t}^{i}=\mathbf{1}[\hat{x}_{t}^{i}=x_{0}^{i}]$. Because committing a wrong token early is irreversible, LPS is trained with an asymmetric weighted binary cross-entropy loss (negative weight $w^{-}=2$, positive weight $1$):

$$\mathcal{L}_{\mathrm{LPS}} = \frac{1}{|\mathcal{M}_{t}|}\sum_{i\in\mathcal{M}_{t}} w_{t}^{i}\cdot \mathrm{BCE}\Bigl(\sigma\bigl(\mathcal{R}_{\psi}(f_{t}^{i},\mathrm{pos}_{t}^{i})\bigr),\, y_{t}^{i}\Bigr)$$

Trace generation takes ~2 hours and router training itself takes ~10 minutes (AdamW, $\mathrm{lr}=10^{-3}$, batch size 512, early stopping on validation recall). The threshold $\tau_{\psi}$ is grid-searched on validation traces under a $1\%\pm 0.5\%$ false-positive budget, yielding $\tau_{\psi}=0.89$ (LLaDA-8B), $0.90$ (Dream-7B), and $0.87$ (LLaDA-1.5).

## Key Experimental Results

### Main Results
Evaluated across three open-source dLLMs (LLaDA-8B-Instruct, Dream-v0-Instruct-7B, LLaDA-1.5) and four benchmarks (HumanEval 0-shot, MBPP 3-shot, GSM8K-CoT 0-shot, MATH500-CoT 0-shot) at generation length $L=512$, base block size $32$, $\tau=0.9$, without KV cache, batch size $1$, on 4×H100 GPUs (TPS = tokens/s per GPU; Sp.up = speedup over Vanilla):

| Benchmark | Method | LLaDA-8B TPS (Sp.up) | LLaDA-8B Acc (%) | Dream-7B TPS (Sp.up) | Dream-7B Acc (%) | LLaDA-1.5 TPS (Sp.up) | LLaDA-1.5 Acc (%) |
|---|---|---|---|---|---|---|---|
| **HumanEval** | Vanilla | 23.70 (1.00×) | 43.90 | 11.33 (1.00×) | 54.88 | 23.79 (1.00×) | 43.90 |
| | Fast-dLLM | 63.08 (2.66×) | 43.90 | 48.57 (4.29×) | 53.66 | 64.60 (2.72×) | 42.68 |
| | AdaBlock-dLLM | 56.33 (2.38×) | 42.68 | 45.88 (4.05×) | 52.44 | 59.95 (2.52×) | 41.46 |
| | Learn2PD | 65.92 (2.78×) | 42.68 | 24.31 (2.15×) | 53.66 | — | — |
| | EB-Decode (LBS) | 68.83 (2.90×) | **45.73** | 50.55 (4.46×) | **55.49** | 63.73 (2.68×) | 41.46 |
| | **EB-Decode (LBS+LPS)** | **83.69 (3.53×)** | 43.29 | **63.53 (5.61×)** | 54.88 | **85.19 (3.58×)** | 42.68 |
| **MBPP** | Vanilla | 11.95 (1.00×) | 40.00 | 2.23 (1.00×) | 53.40 | 8.28 (1.00×) | 40.80 |
| | Fast-dLLM | 49.31 (4.13×) | 40.20 | 26.49 (11.88×) | 53.00 | 53.13 (6.41×) | 40.20 |
| | AdaBlock-dLLM | 48.02 (4.02×) | 41.20 | 25.74 (11.54×) | 52.40 | 49.82 (6.01×) | 40.60 |
| | Learn2PD | 56.37 (4.72×) | 40.00 | 9.01 (4.04×) | 52.00 | — | — |
| | EB-Decode (LBS) | 53.37 (4.47×) | 40.40 | 32.77 (14.70×) | **54.80** | 52.94 (6.39×) | 40.60 |
| | **EB-Decode (LBS+LPS)** | **64.18 (5.37×)** | 40.20 | **41.83 (18.76×)** | 53.60 | **64.26 (7.76×)** | 39.80 |
| **GSM8K-CoT** | Vanilla | 17.04 (1.00×) | 79.07 | 12.03 (1.00×) | 77.78 | 16.94 (1.00×) | 79.76 |
| | Fast-dLLM | 79.20 (4.65×) | 78.70 | 54.20 (4.51×) | 77.86 | 87.27 (5.15×) | 79.45 |
| | AdaBlock-dLLM | 71.22 (4.18×) | 79.00 | 54.97 (4.57×) | 78.70 | 82.87 (4.89×) | 79.00 |
| | Learn2PD | 83.64 (4.91×) | 78.24 | 24.96 (2.07×) | 78.09 | — | — |
| | EB-Decode (LBS) | 86.80 (5.09×) | **79.68** | 59.22 (4.92×) | 78.10 | 81.20 (4.79×) | **80.36** |
| | **EB-Decode (LBS+LPS)** | **104.55 (6.14×)** | 78.24 | **76.47 (6.36×)** | 77.33 | **105.91 (6.25×)** | 79.53 |
| **MATH500-CoT** | Vanilla | 21.72 (1.00×) | 42.40 | 24.97 (1.00×) | 51.00 | 15.10 (1.00×) | 43.20 |
| | Fast-dLLM | 70.77 (3.26×) | 42.00 | 77.39 (3.10×) | 51.40 | 75.59 (5.00×) | 42.80 |
| | AdaBlock-dLLM | 66.63 (3.07×) | 41.60 | 77.00 (3.08×) | 48.80 | 70.88 (4.69×) | 42.20 |
| | Learn2PD | 82.11 (3.78×) | 41.80 | 28.05 (1.12×) | 49.80 | — | — |
| | EB-Decode (LBS) | 72.03 (3.32×) | 41.20 | 73.91 (2.96×) | 49.80 | 74.24 (4.92×) | 42.60 |
| | **EB-Decode (LBS+LPS)** | **83.79 (3.86×)** | **42.40** | **89.06 (3.57×)** | 49.40 | **83.79 (5.55×)** | 42.40 |

### Ablation Study
Progressive ablations of LBS filters, random-block controls, and LPS architecture/features on LLaDA-8B-Instruct and GSM8K-CoT (summarizing Tables 2–4):

| Module | Config | Acc (%) | TPS | Note |
|---|---|---|---|---|
| **LBS Filters** | LBS Router (unfiltered) | 74.53 | 42.25 | Selects tail EOS tokens, causing premature truncation |
| | + EOS removal | 77.33 | 90.31 | +2.80% accuracy and >2× throughput |
| | + Max-gap constraint ($g_{\max}$) | 78.70 | 86.92 | Prevents bridging wide hard spans (+1.37% Acc) |
| | + Min-tokens fallback ($L_{\min}$) | **79.68** | 86.80 | Full LBS; prevents scattered-token degeneration |
| **No-LBS Control** | Random blocks + all 3 filters | 76.80 | 23.96 | 2.88 points lower and 3.62× slower than full LBS |
| **LPS Design** | LPS Router (MLP, confidence only) | 78.39 | 87.40 | Cannot leverage cross-position context |
| | + MLP → Transformer | 78.25 | 97.31 | Joint block modeling yields +11.3% TPS |
| | + Intra-block position | 77.94 | 104.18 | Further boosts throughput to 104.18 TPS |
| | + Entropy + Gap + Mask Ratio | 78.24 | **104.55** | Full LPS; recovers accuracy at peak throughput |

Orthogonal integration with KV caching (4×A100, LLaDA-8B-Instruct, GSM8K-CoT, $L=512$):

| Method ($L=512$) | No Cache Acc / TPS | Prefix Cache Acc / TPS | Dual Cache Acc / TPS |
|---|---|---|---|
| Fast-dLLM | 78.70% / 50.90 | 78.92% / 62.03 | 78.70% / 56.92 |
| **EB-Decode** | 78.24% / **65.27** (1.28×) | 77.93% / **75.95** (1.22×) | 77.93% / **78.43** (1.38×) |

### Key Findings
- **LBS improves both speed and accuracy**: LBS alone outperforms Vanilla in accuracy on several settings (e.g., LLaDA-8B HumanEval rises from 43.90% to 45.73%, and Dream-7B MBPP from 53.40% to 54.80%). Removing token embeddings so LBS sees only normalized entropy drops average accuracy across the four benchmarks by 1.2 points at similar TPS, confirming the value of semantic features and right-side context from non-contiguous blocking.
- **Negligible routing overhead and favorable length scaling**: On A100, LBS and LPS account for only 3.80% and 2.41% of per-step backbone latency (6.21% total). As generation length grows from $L=256$ to $L=512$ on GSM8K-CoT, EB-Decode's speedup scales from $3.86\times$ to $6.14\times$.
- **Strong transferability and block-forward compatibility**: Both routers are trained solely on math data yet transfer zero-shot to HumanEval and MBPP code tasks. Within the same model family (LLaDA-8B → LLaDA-1.5), LBS+LPS transfer without retraining; across model families (LLaDA-8B → Dream-7B) and generation lengths ($256 \leftrightarrow 512$), the vocabulary-agnostic LPS router still matches native performance. On block-forward dLLMs (LLaDA 2.0, SDAR-1.7B), tightening $g_{\max}=1$ yields $+0.5\%$ to $+2.4\%$ accuracy gains across all eight tested configurations.
- **Narrowing the single-stream gap with AR models**: Under the same HuggingFace `transformers` backend (batch size 1, 4×A100) on GSM8K-CoT, EB-Decode on LLaDA-8B reaches 69.54 TPS—roughly $2.4\times$ faster than LLaMA3-8B-Instruct (28.94 TPS), whereas vanilla dLLM decoding lags at 10.24 TPS.

## Highlights & Insights
- **First systematic characterization of the early-bird phenomenon in dLLM decoding**: Translating the early-bird perspective from training to discrete diffusion inference, the entropy heatmaps and lead-time statistics (13.4 and 2.3 steps mean lead time) pinpoint the exact structural wastes behind fixed blocks and static thresholds.
- **Non-contiguous blocking unlocks bidirectional context for hard tokens**: Unlike left-to-right dynamic block methods, allowing LBS to skip high-entropy spikes lets the model decode easy plateaus first and supply free right-side context when revisiting hard tokens, explaining why LBS alone can improve accuracy while accelerating inference.
- **Decoupled, ultra-lightweight plug-in design**: Separating "where to decode" (0.6M LBS) from "when to commit" (0.03M LPS) while keeping the base dLLM frozen enables self-supervised training in hours, orthogonal stacking with Prefix/Dual KV caches (an extra $1.20\times$ speedup), and easy cross-task/cross-model reuse.
- **Grounded inference guardrails**: EOS removal, max-gap truncation, and min-tokens fallback each target an empirically documented failure mode (such as 96.30% tail EOS dominance) rather than ad-hoc heuristics, offering a clean blueprint of "learned router + explicit safety filters" for dynamic inference scheduling.

## Limitations & Future Work
- **Limited generation lengths and batch-size-1 serving**: Experiments focus on $L\in\{256,512\}$ at batch size 1 on HuggingFace `transformers`. Evaluating EB-Decode at multi-thousand-token lengths and inside high-throughput serving engines with continuous batching and PagedAttention (where AR models like Qwen3-8B reach 5,689.70 TPS on vLLM) remains open future work alongside dLLM serving stacks like dInfer.
- **Restricted transferability of LBS across vocabularies and lengths**: Because LBS looks up tokens in the base model's frozen embedding table and uses length-tied learnable positional embeddings, it cannot transfer directly across model families with different vocabularies or across generation lengths without retraining; adopting relative positional encodings and vocabulary-free semantic proxies could remove this constraint.
- **Hyperparameter footprint and irreversible early commits**: Introducing two routers plus $g_{\max}$, $L_{\min}$, $\tau$, and $\tau_{\psi}$ adds deployment complexity compared to single-threshold heuristics. Moreover, early commits by LPS are irreversible (mitigated via $w^{-}=2$ and a 1% FP budget); combining EB-Decode with revocable decoding or lightweight remasking could allow even more aggressive acceleration.

## Related Work & Insights
- **vs Fast-dLLM [53]**: Fast-dLLM uses fixed block sizes, a static confidence threshold, and training-free Prefix/Dual KV caching. EB-Decode learns both block formation and parallel commitment, outperforming Fast-dLLM by up to $1.58\times$ without cache and $1.22\text{--}1.38\times$ when both use the same KV cache, at the cost of ~4 hours of lightweight offline router training.
- **vs AdaBlock-dLLM [35] / Swordsman [60]**: Both resize contiguous blocks using hand-crafted heuristics (delimiter confidence or entropy boundaries) while keeping static commit thresholds. EB-Decode learns block selection directly, supports non-contiguous blocks that defer hard spikes, and adds learned early commitment via LPS, consistently beating AdaBlock-dLLM across all 12 model-benchmark pairs.
- **vs Learn2PD [4]**: Learn2PD also trains a lightweight parallel decoding filter, but relies on an MLP tied to fixed block sizes. EB-Decode upgrades the sampler to a position-aware Transformer operating on variable-length blocks from LBS, yielding substantially higher throughput, especially on Dream-7B (e.g., 41.83 vs. 9.01 TPS on MBPP).

## Rating
- Novelty: ⭐⭐⭐⭐☆ Clearly identifies the staircase entropy and early convergence early-bird phenomena in dLLM decoding and introduces a cohesive dual-router solution supporting non-contiguous blocks and variable-length parallel sampling.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Covers 3 dLLMs, 4 math/code benchmarks, thorough ablations, KV-cache stacking, transfer studies, and block-forward dLLM compatibility, though batch>1 and long-context serving evaluations are deferred.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp progression from empirical observations to method design, backed by clear visualizations, complete pseudocode, and transparent hyperparameter and architecture appendices.
- Value: ⭐⭐⭐⭐☆ Frozen-backbone plug-in with minimal overhead and orthogonal KV-cache compatibility, making it a practical step toward closing the dLLM-to-AR inference efficiency gap.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] Learning to Parallel: Accelerating Diffusion Large Language Models via Learnable Parallel Decoding](../../ICLR2026/llm_efficiency/learning_to_parallel_accelerating_diffusion_large_language_models_via_learnable_.md)
- [\[ICLR 2026\] Hierarchy Decoding: A Training-free Parallel Decoding Strategy for Diffusion Large Language Models](../../ICLR2026/llm_efficiency/hierarchy_decoding_a_training-free_parallel_decoding_strategy_for_diffusion_larg.md)
- [\[ICLR 2026\] dParallel: Learnable Parallel Decoding for dLLMs](../../ICLR2026/llm_efficiency/dparallel_learnable_parallel_decoding_for_dllms.md)
- [\[ICLR 2027\] LiLiCorr: Lightweight Likelihood Correlation of Parallel Drafts for Speculative Decoding](lilicorr_lightweight_likelihood_correlation_of_parallel_drafts_for_speculative_d.md)
- [\[ICLR 2026\] Fast-dLLM: Training-free Acceleration of Diffusion LLM by Enabling KV Cache and Parallel Decoding](../../ICLR2026/llm_efficiency/fast-dllm_training-free_acceleration_of_diffusion_llm_by_enabling_kv_cache_and_p.md)

</div>

<!-- RELATED:END -->
