---
title: >-
  [Paper Note] Free Draft-and-Verification: Toward Lossless Parallel Decoding for Diffusion Large Language Models
description: >-
  [NeurIPS 2026][code_intelligence][Diffusion Large Language Models] FreeDave achieves lossless parallel decoding up to 2.83x speedup on DLLMs via training-free self-verification.
tags:
  - NeurIPS 2026
  - code_intelligence
  - Diffusion Large Language Models
  - Parallel Decoding
  - Speculative Decoding
date: 2026-10-26
content_hash: d8bce33489bc3f2f
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/code_intelligence/free_draft-and-verification_toward_lossless_parallel_decoding_for_diffusion_larg/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/code_intelligence/free_draft-and-verification_toward_lossless_parallel_decoding_for_diffusion_larg/) for clean math rendering, diagrams, and cross-venue search.

# Free Draft-and-Verification: Toward Lossless Parallel Decoding for Diffusion Large Language Models

**Conference**: NeurIPS 2026  
**arXiv**: [2510.00294](https://arxiv.org/abs/2510.00294)  
**Area**: Code Intelligence  
**Keywords**: Diffusion Large Language Models, Parallel Decoding, Speculative Decoding, Lossless Acceleration, Block Diffusion  
**Web**: [https://en.papernotes.org/NeurIPS2026/code_intelligence/free_draft-and-verification_toward_lossless_parallel_decoding_for_diffusion_larg/](https://en.papernotes.org/NeurIPS2026/code_intelligence/free_draft-and-verification_toward_lossless_parallel_decoding_for_diffusion_larg/)  

## TL;DR
Addressing the trade-off between slow one-token-per-step static decoding and quality-degrading parallel decoding in Diffusion Large Language Models (DLLMs), FreeDave introduces a training-free and model-free self-verifying parallel decoding algorithm that provably reproduces the exact static decoding trajectory with minimal forward passes, accelerating inference by up to 2.83× across math and code tasks without accuracy loss.

## Background & Motivation
Diffusion Large Language Models (DLLMs) represent a promising departure from standard autoregressive (AR) next-token prediction by employing bidirectional self-attention to estimate the marginal distributions across all sequence positions simultaneously. This architectural foundation grants DLLMs distinct advantages in overcoming the "reversal curse" and enabling data-efficient discrete generation. In principle, DLLMs hold immense potential for high-throughput inference through parallel decoding, wherein multiple tokens are unmasked in a single step. However, high-fidelity text generation in state-of-the-art DLLMs currently requires static decoding, a one-token-per-step process whose total step count equals the output sequence length. Compounding this issue, the non-causal attention of DLLMs renders standard KV caching incompatible, resulting in frequent cache flushes that severely bottleneck real-world generation speed.

To bypass the latency of static decoding, recent studies have explored threshold-based parallel decoding, which unmasks all tokens exceeding an empirical confidence threshold in one pass. While this achieves substantial speedup, it frequently derails the sampling path, leading to catastrophic performance drops on complex reasoning and programming tasks. In fact, under larger block regimes (such as block size 32), threshold heuristics often collapse due to overconfidence, generating endless loops of repetitive tokens. Meanwhile, speculative decoding frameworks borrowed from AR architectures typically demand training an auxiliary draft model and executing separate draft and verification phases—often suffering from draft-target distribution mismatch and noticeable computational overhead.

This disparity reveals a fundamental dilemma in DLLM inference: heuristic parallel decoding sacrifices output fidelity, whereas lossless static decoding remains too slow for practical deployment. This paper re-examines the intrinsic properties of discrete diffusion: because a pretrained DLLM predicts whole-sequence distributions in every forward pass, the model can inherently act as its own verifier over multiple lookahead candidates without extra components. **Core idea: seamlessly integrate the draft-and-verification paradigm into the DLLM's own forward passes without external draft models, generating multi-step lookahead candidates via the static remasking scheduler and validating them via parallel batch evaluation while reusing accepted output distributions for the next iteration.**

## Method

### Overall Architecture
FreeDave aims to reproduce the exact output sequence of static decoding using the fewest model forward calls, without any architectural modification or training. At each step, the DLLM outputs the estimated data distribution given the current noisy masked sequence. The static remasking scheduler uses this distribution to look $d$ steps ahead, constructing a batch of candidate sequences with varying numbers of unmasked tokens. In the subsequent step, the DLLM processes all candidates in parallel within a single batch forward pass, and the remasking scheduler validates each candidate against its one-step target sequence. The distribution from the accepted candidate is immediately recycled to initiate the subsequent round.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Current Input Sequence x_ti & Predicted Distribution x~0"] --> B["Lookahead Candidate Generation<br/>Scheduler builds d draft candidates from x~0"]
    B --> C["Self-Verification Batch Forward<br/>DLLM executes a single parallel forward pass across candidates"]
    C --> D["One-Step Target Matching<br/>Verify whether draft candidates match one-step rolled targets"]
    D --> E["Greedy Prefix Acceptance & Distribution Reuse<br/>Accept m steps and reuse candidate m+1 distribution for next round"]
```

### Key Designs

**1. Verification-Based Feasible Path Search: Provably Lossless Parallel Skipping**

Heuristic parallel decoding degrades performance because it diverges from the "oracle path" prescribed by standard time discretization. In discrete masked diffusion, the author formally establishes the concepts of decoding paths, feasible paths, and the optimal path: a multi-step parallel decision set $\mathcal{I}_{t_a \rightarrow t_b}$ forms a feasible path if and only if it strictly equals the union of the single-step decisions along the oracle path $\bigcup_j \mathcal{I}_{t_j \rightarrow t_{j+1}}$. Any feasible path is mathematically guaranteed to generate the exact same token sequence as static decoding.

To identify the maximal valid step jump at runtime, the authors formulate the verifier function $h(n, d)$:
$$h(n,d) = \max\left\{i \in \{1,\dots,d-1\} \;\middle|\; \mathcal{I}_{t_n \rightarrow t_{n+i+1}} = \mathcal{I}_{t_n \rightarrow t_{n+i}} \cup \mathcal{I}_{t_{n+i} \rightarrow t_{n+i+1}}\right\}$$
Theoretical analysis proves that as long as the search budget $d$ covers the largest unmasking cluster in the optimal path $\|\mathbf{p}^\star\|_\infty$ (bounded by sequence length $L$), greedy prefix verification is guaranteed to find the optimal path with the fewest model forward evaluations, establishing provable losslessness.

**2. Zero-Overhead Self-Verification Pipeline: Drafting and Distribution Recycling**

Traditional speculative decoding incurs non-trivial latency by executing distinct forward calls on both a separate draft model and the primary target model. FreeDave uncovers that DLLMs are inherently self-verifying parallel decoders at virtually zero extra computational cost. Given the current marginal distribution $\tilde{x}_0 = f_\theta(x_{t_i}, t_i)$, unparameterized greedy scheduler logic generates $d$ lookahead candidates $\mathbf{X}_{draft} = [x_{draft, t_{i+1}}, \dots, x_{draft, t_{i+d}}]$ purely through lightweight tensor manipulation.

During the next step, these $d$ candidates are evaluated concurrently in a single batch forward pass $f_\theta(\mathbf{X}_{draft})$, yielding output distributions $\tilde{\mathbf{X}}_{draft, 0}$. The scheduler computes the one-step target sequence $\mathbf{X}_{target}$ for each candidate. Wherever $x_{draft, t_{i+k+1}} = x_{target, t_{i+k}}$, candidate $k$ matches the true sequential rollout. Upon accepting the longest matching prefix of length $m$, the timestep advances by $m+1$, and the forward distribution produced by candidate $m+1$ is directly reused for the next step's draft generation. Consequently, drafts and verification steps are produced as natural byproducts of standard static decoding forwards.

**3. Eager Mode for Block Diffusion: Lookahead Decoding Beyond Block Boundaries**

To mitigate the quadratic cost of bidirectional attention, modern DLLMs predominantly rely on block diffusion—combining semi-autoregressive inter-block attention with intra-block bidirectional diffusion and block-wise KV caching. When standard parallel decoding approaches the end of a block, it is typically forced to truncate the draft step budget $d$ to the number of remaining masked tokens, bottlenecking parallel efficiency.

FreeDave introduces Eager Mode (denoted as FreeDave+) to overcome this boundary constraint. When fewer than $d$ masked tokens remain in the active block, Eager Mode drafts and verifies candidate positions in future downstream blocks in advance, while strictly honoring left-to-right causal dependency across blocks. The authors prove that cross-block eager execution is equivalent to a variant of static decoding with delayed cache updates; because the KV representations computed for future blocks contain richer contextual information than standard cache lookups, Eager Mode permits draft steps exceeding block size ($d \ge B$, e.g., $d=8$ with $B=4$) while preserving or slightly exceeding baseline output quality.

### A Worked Example
Consider an active sequence at step $i$ with 4 masked positions remaining in the current block, using draft budget $d=4$:
1. **Draft Generation**: DLLM produces marginal probabilities $\tilde{x}_0$. The scheduler greedily identifies the top 4 highest-confidence masked positions and drafts candidates unmasking 1, 2, 3, and 4 tokens respectively, yielding $\mathbf{X}_{draft} = [x^{(1)}, x^{(2)}, x^{(3)}, x^{(4)}]$.
2. **Batch Verification**: The 4 candidate sequences are packaged into a batch of size 4 and processed in a single forward pass through the DLLM, returning 4 prediction distributions. The scheduler unmasks one additional token from each candidate to build targets $\mathbf{X}_{target} = [y^{(1)}, y^{(2)}, y^{(3)}, y^{(4)}]$.
3. **Prefix Matching**: Verification checks string equivalence and finds $x^{(2)} = y^{(1)}$ and $x^{(3)} = y^{(2)}$, but $x^{(4)} \neq y^{(3)}$ (where context shift altered the highest-confidence token at step 4).
4. **State Transition**: A prefix of length $m=2$ is accepted, committing 3 new unmasked tokens simultaneously. The decoding index advances from $i$ to $i+3$, and the precomputed distribution from $x^{(3)}$ is immediately recycled for the subsequent draft stage without re-running forward evaluation.

### Loss & Training
FreeDave is completely **training-free and model-free**, requiring zero fine-tuning, no auxiliary loss functions, and no architecture alterations. It operates purely as an algorithmic inference driver on top of pretrained DLLM checkpoints (e.g., Dream-7B-Instruct, TraDo-4B-Instruct, and TraDo-8B-Instruct). The primary configuration hyperparameter is the draft step budget $d$ ($d=4$ for Dream-7B-Instruct, and $d=8$ with Eager Mode for TraDo models).

## Key Experimental Results

### Main Results
Evaluated on a single NVIDIA L40S GPU across math reasoning (MATH500, GSM8K) and code generation (MBPP, HumanEval) benchmarks. Baselines include one-token-per-step Static decoding and threshold-based Parallel decoding. Metrics include Accuracy (Acc, %), Tokens Per Second (TPS), and Tokens Per Forward (TPF).

| Benchmark | Model | Block Size $B$ | Decoding Strategy | Acc (%) | TPS (Speedup) | TPF (Forward Speedup) |
|---|---|---|---|---|---|---|
| **MATH500** | Dream-7B-Instruct | 32 | Static | 37.40 | 23.40 (1.00×) | 0.94 (1.00×) |
| | | 32 | Parallel | 0.00 (-37.40) | - | - |
| | | 32 | FreeDave | 36.60 (-0.80) | 35.43 (1.51×) | 2.59 (2.76×) |
| | TraDo-4B-Instruct | 4 | Static | 74.40 | 24.14 (1.00×) | 0.80 (1.00×) |
| | | 4 | Parallel | 70.20 (-4.20) | 53.37 (2.21×) | 1.85 (2.31×) |
| | | 4 | FreeDave+ | 73.80 (-0.60) | 55.17 (2.29×) | 1.96 (2.45×) |
| | TraDo-8B-Instruct | 4 | Static | 78.60 | 23.73 (1.00×) | 0.80 (1.00×) |
| | | 4 | Parallel | 74.00 (-4.60) | 46.71 (1.97×) | 1.73 (2.16×) |
| | | 4 | FreeDave+ | 79.00 (+0.40) | 48.27 (2.03×) | 1.89 (2.36×) |
| **GSM8K** | Dream-7B-Instruct | 32 | Static | 71.72 | 22.01 (1.00×) | 0.86 (1.00×) |
| | | 32 | Parallel | 0.08 (-71.64) | - | - |
| | | 32 | FreeDave | 71.34 (-0.38) | 29.25 (1.33×) | 2.20 (2.56×) |
| | TraDo-4B-Instruct | 4 | Static | 91.66 | 23.96 (1.00×) | 0.80 (1.00×) |
| | | 4 | Parallel | 89.08 (-2.58) | 52.74 (2.20×) | 1.88 (2.35×) |
| | | 4 | FreeDave+ | 91.81 (+0.15) | 53.40 (2.23×) | 2.06 (2.58×) |
| | TraDo-8B-Instruct | 4 | Static | 93.03 | 23.01 (1.00×) | 0.80 (1.00×) |
| | | 4 | Parallel | 91.58 (-1.45) | 40.03 (1.74×) | 1.53 (1.92×) |
| | | 4 | FreeDave+ | 92.95 (-0.08) | 42.24 (1.84×) | 1.85 (2.31×) |
| **MBPP** | Dream-7B-Instruct | 32 | Static | 47.80 | 19.20 (1.00×) | 0.75 (1.00×) |
| | | 32 | Parallel | 0.20 (-47.50) | - | - |
| | | 32 | FreeDave | 48.20 (+0.40) | 27.21 (1.42×) | 2.02 (2.69×) |
| | TraDo-4B-Instruct | 4 | Static | 55.00 | 22.97 (1.00×) | 0.80 (1.00×) |
| | | 4 | Parallel | 49.00 (-6.00) | 59.05 (2.57×) | 1.95 (2.44×) |
| | | 4 | FreeDave+ | 55.20 (+0.20) | 54.05 (2.35×) | 2.01 (2.51×) |
| | TraDo-8B-Instruct | 4 | Static | 63.20 | 22.64 (1.00×) | 0.80 (1.00×) |
| | | 4 | Parallel | 53.20 (-10.00)| 51.57 (2.28×) | 1.74 (2.18×) |
| | | 4 | FreeDave+ | 63.20 (+0.00) | 51.59 (2.28×) | 2.00 (2.50×) |
| **HumanEval** | Dream-7B-Instruct | 32 | Static | 54.27 | 20.62 (1.00×) | 0.81 (1.00×) |
| | | 32 | Parallel | 0.00 (-54.27) | - | - |
| | | 32 | FreeDave | 54.27 (+0.00) | 30.77 (1.49×) | 2.29 (2.83×) |
| | TraDo-4B-Instruct | 4 | Static | 70.73 | 24.48 (1.00×) | 0.80 (1.00×) |
| | | 4 | Parallel | 65.24 (-5.49) | 59.76 (2.44×) | 1.92 (2.40×) |
| | | 4 | FreeDave+ | 70.73 (+0.00) | 57.77 (2.36×) | 2.06 (2.58×) |
| | TraDo-8B-Instruct | 4 | Static | 79.27 | 23.85 (1.00×) | 0.80 (1.00×) |
| | | 4 | Parallel | 76.22 (-3.05) | 50.04 (2.10×) | 1.68 (2.10×) |
| | | 4 | FreeDave+ | 78.66 (-0.61) | 48.03 (2.01×) | 1.90 (2.38×) |

### Ablation Study

**1. Non-Determinism Attribution Analysis (TraDo-4B-Instruct on HumanEval)**

Although theoretical derivations prove FreeDave to be lossless, observed benchmark accuracy exhibits small fluctuations within $\pm 1\%$. The authors investigated the origin of this non-determinism by isolating numerical factors (fixed seed, deterministic cuDNN, disabling SDPA/FlashAttention/Liger kernel) and algorithmic factors (disabling Eager Mode):

| Numerical Control | Algorithmic Control (No Eager Mode) | Sequence Match Rate $R_{\text{sequence}}$ | Token Prefix Match Rate $R_{\text{token}}$ |
|---|---|---|---|
| Enabled | Enabled | 159 / 164 (96.95%) | 325,993 / 336,127 (96.99%) |
| Disabled | Enabled | 157 / 164 (95.73%) | 322,010 / 336,127 (95.80%) |
| Disabled | Disabled (Default) | 152 / 164 (92.68%) | 312,248 / 336,127 (92.90%) |

Furthermore, under strict numerical control with $d=1$ or enforced full rejection, the token-level match rate against static decoding reached exactly **100%**, confirming that slight empirical deviations stem from GPU kernel batch non-invariance and Eager Mode cache differences rather than algorithm errors.

**2. Effect of Draft Steps $d$ (TraDo-4B on HumanEval)**

Evaluating $d \in \{1, 2, 4, 8, 16, 32\}$ showed that as $d$ increases, TPF continuously increases and begins to plateau around $d=8$ to $d=16$ (moving from 0.80 at $d=1$ up to 2.06 at $d=8$ and 2.25 at $d=16$). However, due to increased batch forward latency and GPU memory allocation, TPS peaks at $d=8$ (57.77 TPS) and declines thereafter. Thus, $d=8$ offers the sweet spot between throughput and memory overhead.

### Key Findings
- **Heuristic Parallel Decoding Fails on Large Blocks**: In Dream-7B ($B=32$), threshold parallel decoding collapsed to 0.00% accuracy on MATH500 and HumanEval due to block-level overconfidence causing endless repetitive token loops. Even when block size was artificially lowered to 4, threshold decoding dropped by 7.32% on HumanEval, whereas FreeDave maintained full accuracy across all block dimensions.
- **Code Synthesis Is Highly Sensitive to Suboptimal Paths**: On MBPP, threshold parallel decoding triggered a 10.00% accuracy plunge for TraDo-8B (from 63.20% down to 53.20%), while FreeDave+ held 63.20% perfectly and boosted TPS by 2.28× and TPF by 2.50×.
- **Substantial Reductions in Model Evaluation Calls**: FreeDave reduced required function evaluations (NFE) significantly, boosting TPF to 2.29 on Dream-7B (2.83× efficiency) and 2.06 on TraDo-4B (2.58× efficiency) on HumanEval.

## Highlights & Insights
- **DLLMs as Inherent Self-Verifiers**: Unlike autoregressive speculative decoding, which necessitates an auxiliary draft model, DLLMs inherently output full-sequence distributions that can be rolled forward and self-verified via batch execution within the primary network.
- **Zero-Waste Distribution Recycling**: Intermediate representations and marginal probabilities from accepted draft candidates are recycled directly into the next iteration, eliminating redundant re-computation.
- **Eager Cross-Block Lookahead**: Eager Mode decouples the draft budget from block boundaries in block diffusion, empowering models with small blocks ($B=4$) to sustain high parallel decoding efficiency.

## Limitations & Future Work
- **Compute and Memory Bounds Under Large Batches**: Scaling $d$ increases batch size linearly. On memory-constrained or compute-bound edge accelerators, higher batch latency can partially offset TPF gains.
- **Unexplored Online Multi-Tenant Serving**: Experiments focused on single-GPU offline generation without testing concurrent request dynamics under frameworks like vLLM or SGLang.
- **Scaling to Very Large DLLMs**: Evaluations spanned 4B to 8B parameter models; validating lookahead acceptance rates and memory scaling on 30B+ or 70B+ DLLMs remains open for future research.

## Related Work & Insights
- **vs. Autoregressive Speculative Decoding (Leviathan et al.)**: Speculative decoding requires training and aligning a separate draft model, incurring overhead when distributions drift; FreeDave executes single-model drafting and verification with zero extra parameters.
- **vs. Heuristic Threshold Parallel Decoding (Fast-dLLM / Dimple)**: Prior DLLM parallel decoders unmask multiple tokens using empirical confidence cutoffs, straying from true denoising paths and degrading accuracy; FreeDave provably guarantees lossless trajectory search.
- **vs. Caching Strategies (Block Diffusion / dLLM-Cache)**: Caching methods accelerate individual forward passes via KV cache reuse, orthogonal to FreeDave's focus on minimizing total forward passes through parallel decoding.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Elegant insight proving that discrete diffusion models are native self-verifying parallel decoders.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Evaluates three competitive DLLMs across math and code benchmarks with rigorous hardware and non-determinism attribution.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous mathematical formalization, precise proofs, and clear structural narrative.
- Value: ⭐⭐⭐⭐⭐ Resolves the long-standing "acceleration vs. quality" trade-off for diffusion language model decoding.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICML 2026\] Locally Coherent Parallel Decoding in Diffusion Language Models](../../ICML2026/code_intelligence/locally_coherent_parallel_decoding_in_diffusion_language_models.md)
- [\[NeurIPS 2026\] Verifiers in the Loop: Decoding Time Verification for Code Translation](https://en.papernotes.org/NeurIPS2026/code_intelligence/verifiers_in_the_loop_decoding_time_verification_for_code_translation/)
- [\[ICLR 2026\] Training Large Language Models To Reason In Parallel With Global Forking Tokens](../../ICLR2026/code_intelligence/training_large_language_models_to_reason_in_parallel_with_global_forking_tokens.md)
- [\[NeurIPS 2026\] VeriPy: Source-Preserving Verification and Compatibility Checking for Python Components](https://en.papernotes.org/NeurIPS2026/code_intelligence/veripy_source_preserving_verification_and_compatibility_checking_for_py/)
- [\[ICLR 2026\] Local Success Does Not Compose: Benchmarking Large Language Models for Compositional Formal Verification](../../ICLR2026/code_intelligence/local_success_does_not_compose_benchmarking_large_language_models_for_compositio.md)

</div>

<!-- RELATED:END -->
