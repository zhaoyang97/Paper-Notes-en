---
title: >-
  [Paper Note] RIVET: Router-Informed, Verifier-Guided Expert Tailoring for MoE Self-Speculative Decoding
description: >-
  [AAAI 2027][LLM Reasoning][Self-speculative decoding] RIVET adapts MoE draft computation and reaches up to 1.55× speedup over autoregressive decoding on a single GPU at batch size one.
tags:
  - AAAI 2027
  - LLM Reasoning
  - Mixture of experts
  - Self-speculative decoding
  - Inference acceleration
content_hash: ee5eee1cc40a0b70
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/llm_efficiency/rivet_router-informed_verifier-guided_expert_tailoring_for_moe_self-speculative_/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/llm_efficiency/rivet_router-informed_verifier-guided_expert_tailoring_for_moe_self-speculative_/) for clean math rendering, diagrams, and cross-venue search.

# RIVET: Router-Informed, Verifier-Guided Expert Tailoring for MoE Self-Speculative Decoding

**Conference**: AAAI 2027 (acceptance reported by the authors, not independently verified)  
**arXiv**: [2612.01990](https://arxiv.org/abs/2612.01990)  
**Area**: LLM Efficiency  
**Keywords**: mixture of experts, self-speculative decoding, routing, generation acceleration  
**Web**: [https://en.papernotes.org/AAAI2027/llm_efficiency/rivet_router-informed_verifier-guided_expert_tailoring_for_moe_self-speculative_/](https://en.papernotes.org/AAAI2027/llm_efficiency/rivet_router-informed_verifier-guided_expert_tailoring_for_moe_self-speculative_/)  

## TL;DR

RIVET uses the same mixture-of-experts model for sparse drafting and full verification, adapting FFN bypass, expert selection, and candidate length online to achieve up to 1.55× speedup over autoregressive decoding with the same model on a single GPU at batch size one.

## Background & Motivation

Mixture-of-experts (MoE) models route each token to only a subset of experts, but ordinary autoregressive decoding still generates tokens serially. Speculative decoding uses a low-cost path to propose several tokens in sequence and the target model to check the block in one pass. If most candidates pass, one target forward pass advances several positions. Self-speculative decoding goes a step further by reusing the target model rather than deploying a separate drafter.

Layer skipping does not transfer cleanly from dense models. Skipping a whole feed-forward network (FFN) changes downstream hidden states and can change the discrete set of experts chosen by the MoE router, making drafts harder to verify. Retained FFNs, however, need not execute all the experts selected by native routing: for some tokens, most routing weight is concentrated on a few experts, so executing the low-weight tail may not pay off.

**Core idea**: use feedback from completed verification rounds to decide which routed FFNs to bypass, current routing weights to decide how many and which experts to retain, and recent acceptance and draft cost to decide how far to speculate.

## Method

### Overall Architecture

The inputs are a prompt and the request's committed prefix. Each round uses the bypass set from Verifier-Guided Layer Selection, applies Router-Informed Expert Allocation in retained layers, and produces an autoregressive candidate block sized by Request-Adaptive Draft Length. The unchanged target model checks the block in parallel and commits the accepted prefix and one target token. Observations from this round influence future rounds, not the current acceptance rule.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    P["Request prefix"] --> L["Verifier-Guided<br/>Layer Selection"]
    L --> E["Router-Informed<br/>Expert Allocation"]
    E --> G["Request-Adaptive Draft Length<br/>Bounds the candidate block"]
    G --> V["Full target verification"]
    V --> O["Commit tokens and cache"]
    V -.->|Layer contributions and yield| L
    V -.->|Position-wise acceptance| G
```

The diagram follows the decision hierarchy. Layer selection and block length are already set when drafting begins, whereas expert selection varies online with each draft token. Dashed edges show cross-round inference-time feedback, not training supervision.

### Key Designs

**1. Verifier-Guided Layer Selection: decide which layers and how many separately**

RIVET reuses FFN outputs already computed during target verification. It compares each output norm with the sum of residual input and output norms and averages the ratio over the valid verification prefix. This prefix includes the first rejected position, or the whole candidate block if all candidates pass. Tokens after the first rejection belong to a branch that is not committed and do not inform this round's layer ranking. Each request maintains exponentially smoothed scores so that one anomalous round does not dominate the next. Full verification still executes layers skipped by the drafter, keeping their contributions observable.

Layer scores rank the FFNs but do not determine the size of the bypass set. Let $a_r$ denote the accepted draft prefix length in round $r$, and $\Gamma(r)$ the number of proposals. The controller uses the effective yield $y_r=(a_r+1)/(\Gamma(r)+1)$. The extra 1 is the target's correction token, or its bonus token when all proposals pass, so $y_r$ is not the candidate acceptance rate. The controller smooths the yield, subtracts a variability penalty, and uses bounded hysteresis to update the bypass budget. It selects the lowest-contribution layers among those not protected. The first few routed FFNs and the final one are protected; attention and residual paths stay active even where a routed FFN is bypassed.

**2. Router-Informed Expert Allocation: retain enough routing mass for the current token**

In each retained layer, the drafter uses the router's normalized native Top-$K_T$ weights without predicting experts separately. The sum of the top $k$ weights is the cumulative routing mass. Dividing the Shannon entropy of the Top-$K_T$ weights by $\log K_T$ gives normalized entropy $H$. A diffuse, high-entropy distribution raises the retained-mass threshold, while concentrated weights lower it. The clipped form of Eq. (8) is:

$$
\tau=\operatorname{clip}\bigl(\tau_0+\delta(2H-1),\tau_{\min},\tau_{\max}\bigr).
$$

The drafter executes the shortest prefix of the native expert ranking whose cumulative mass reaches the threshold, without renormalizing the selected weights. The same layer may execute different numbers of experts for different tokens. The savings come from doing less work on the current draft, not from removing model weights. Routing mass measures how much weight the router assigns to the selected experts but does not constrain the size of their output vectors, so it is not an output error bound.

**3. Request-Adaptive Draft Length: size the block by expected progress, not acceptance alone**

The first round has no acceptance history, so a more concentrated prefill distribution allows a longer starting block. Later rounds maintain exponentially decayed, request-local acceptance statistics by position, keeping priors for unobserved positions rather than counting them as rejections. For each integer length $g$ allowed by the remaining generation budget, the controller divides estimated yield by $1+g\eta_r$. The denominator measures cost in units of one target verification, and $\eta_r$ is the latest estimated draft cost per token.

The highest-utility length still goes through two safeguards: after rejection, the desired length is capped at one position beyond the accepted prefix, and the deployed length can change by only a bounded amount between rounds. This avoids continuing to spend on long drafts after a rejection merely to probe distant positions, without treating positions after the first rejection as failures. The main text does not specify the exact thresholds or initialization rules.

Full verification still uses the target's native Top-$K_T$. The standard speculative acceptance and correction rules use the draft and target distributions to accept or resample. Preserving the target distribution depends on full verification with these rules, not on the sparse drafter matching the target. After verification, the decoder crops and commits the KV cache to each request's own committed frontier, then updates its state for the next round.

### A Worked Example

This example illustrates the procedure; it is not a measured sample. Suppose a round proposes 4 tokens, accepts the first 2, and rejects the third. The decoder appends the 2 accepted draft tokens and a correction from the target; the fourth candidate is discarded. Layer contribution statistics use the first 3 inspected positions. Effective yield is $3/5$, while candidate acceptance is $2/4$.

The fourth position is not counted as a failure. The post-rejection cap on the desired next length is 3, and the deployed length is also subject to the round-to-round limit. Retained routed FFNs allocate experts afresh for new draft tokens rather than reusing the previous expert sets. This process uses only online observations and requires no additional training.

## Key Experimental Results

### Main Results

SpecBench covers MT-Bench, translation, summarization, question answering, mathematical reasoning, and retrieval-augmented generation: 6 categories with 80 prompts each. Methods on the same backbone use identical prompts and decoding settings. The experiments use one NVIDIA RTX PRO 6000 Blackwell Server Edition (96 GB) with PyTorch 2.8.0, CUDA 12.8, Transformers 4.57.6, and vLLM 0.11.0.

Speedup divides aggregate vanilla autoregressive decoding (AR) latency by the tested method's aggregate latency on the same backbone. Timing includes drafting, verification, acceptance and correction, and controller overhead. Candidate acceptance is the fraction of draft tokens accepted by the target. The paper averages 3 runs per prompt and uses 10,000 paired prompt-level bootstrap resamples for 95% confidence intervals. The table shows selected batch-size-one task macro-averages from Table 1.

| Backbone | Method | Speedup | Candidate acceptance |
|---|---|---:|---:|
| DeepSeek-MoE-16B | KnapSpec | 0.77× | 80.5% |
| DeepSeek-MoE-16B | Fixed Top-4 | 1.38× | 82.7% |
| DeepSeek-MoE-16B | RIVET | 1.44× | 80.2% |
| Qwen3-30B-A3B | KnapSpec | 0.80× | 84.5% |
| Qwen3-30B-A3B | Fixed Top-6 | 1.33× | 88.7% |
| Qwen3-30B-A3B | RIVET | 1.40× | 85.5% |

At batch size one, RIVET achieves macro-average speedups of 1.44× on DeepSeek-MoE-16B and 1.40× on Qwen3-30B-A3B, despite lower candidate acceptance than each backbone's wider fixed-budget baseline. The 95% confidence intervals for macro-average speedup are [1.432, 1.448] and [1.396, 1.405], respectively. Task-level speedups range from 1.35–1.55× on DeepSeek-MoE-16B, peaking on math, and from 1.28–1.49× on Qwen3-30B-A3B, peaking on translation.

### Ablation Study

Table 2 reports a cumulative ablation on Qwen3-30B-A3B at batch size one. Each row adds one mechanism to the previous configuration.

| Config | Speedup | Speedup factor increment over previous row |
|---|---:|---:|
| AR | 1.0000× | Not applicable |
| Add expert tailoring | 1.3540× | +0.3540 |
| Add verifier feedback | 1.3712× | +0.0172 |
| Add adaptive draft length | 1.4016× | +0.0304 |

The ablation prose describes the first increment as 0.3640, but subtracting the first two values in Table 2 gives 0.3540; the table above uses the reported row values. These are marginal gains over the preceding configuration, not independent estimates of component effects.

### Key Findings

- Figure 3 measures speedup degradation at batch size $B$ as $D(B)=1-S(B)/S(1)$, where $S(B)$ denotes speedup over AR. At $B=16$, RIVET loses 19.24% of its batch-one speedup, compared with 23.96–28.16% for fixed expert budgets and 39.18% for Draft & Verify. The main text names Draft & Verify as the strongest dense-model reference for batch scaling, which differs from the batch-one ranking in Table 1. The supplementary batch results are absent from the cache, so the two rankings cannot be reconciled here.
- In Figure 4, routed FFNs increase from 16.73% to 28.61% of draft-stage latency, and scaled dot-product attention (SDPA) increases from 4.80% to 18.69%, from $B=1$ to $B=16$. These are changes in latency shares, not in absolute latency.

## Highlights & Insights

- **Use routing information to budget the draft.** The same router supplies expert rankings and the distribution shape that determines where to truncate the ranking, removing the need for a separate predictor.
- **Treat full verification as a source of observations.** The target can still measure a layer's contribution while the draft bypasses it, allowing the draft to bring it back later in the request.
- **Speed depends on committed tokens per unit time.** A wider fixed Top-$k$ draft path can raise acceptance yet still be slower end to end than an adaptive draft that executes fewer experts.

## Limitations & Future Work

- The main text covers two backbones and a single-GPU runtime. Its batch scaling results do not establish what happens with larger batches, expert parallelism across GPUs, or different kernels. Actual savings also depend on expert dispatch and scheduling.
- This note uses only the cached main text; the cited supplement is unavailable. The exact controller thresholds, full initialization and hyperparameter selection protocol, and complete batch baseline results cannot be verified. The cache breaks the norm typesetting in Eq. (1), so the note paraphrases only the relative quantity described in the text.
- Cost-matched comparisons and reverse-order ablations could test interactions between the entropy threshold and layer bypass. Separate draft and verification timings across context lengths and expert-parallel settings would clarify deployment limits.

## Related Work & Insights

- **vs Draft & Verify / KnapSpec**: Draft & Verify builds a training-free drafter by skipping layers, whereas KnapSpec selects paths using module-level costs and benefits. RIVET makes token-level expert decisions inside retained layers. These baselines were adapted to the same MoE backbones; the results do not evaluate them on their original dense models.
- **vs SS-MoE**: SS-MoE drafts with expert subsets and manages caching and prefetching for devices with limited GPU memory. RIVET primarily reduces draft expert computation online rather than improving expert migration.

## Rating

- Novelty: 4/5. Verification history and current routing weights inform separate budgets for layers and experts.
- Experimental Thoroughness: 3/5. The paper includes main results, cumulative ablation, and batch analysis, but covers limited backbones and hardware.
- Writing Quality: 4/5. The procedure is clearly defined, although some reported numbers and baseline ranks need cross-checking against the tables and figures.
- Value: 4/5. The paper provides a reusable training-free MoE drafting strategy and shows why acceptance alone is insufficient to evaluate speed.
