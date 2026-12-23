---
title: >-
  [Paper Note] Quality-Aware Fragile Watermarking for Tamper-Sensitive Verification of LLM Outputs
description: >-
  [AAAI2027][LLM Safety][Fragile Watermarking] Deferred window constraints and keyed recurrent state support output integrity verification with less decoding distortion than immediate hard constraints.
tags:
  - AAAI2027
  - LLM Safety
  - Fragile Watermarking
  - Content Integrity
  - Deadline Scheduling
content_hash: fac364075481f602
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/llm_safety/quality-aware_fragile_watermarking_for_tamper-sensitive_verification_of_llm_outp/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/llm_safety/quality-aware_fragile_watermarking_for_tamper-sensitive_verification_of_llm_outp/) for clean math rendering, diagrams, and cross-venue search.

# Quality-Aware Fragile Watermarking for Tamper-Sensitive Verification of LLM Outputs

**Conference**: AAAI2027 (acceptance reported by the authors, not independently verified)  
**arXiv**: [2612.09855](https://arxiv.org/abs/2612.09855)  
**Area**: Safety  
**Keywords**: fragile watermarking, content integrity, sliding windows, deadline scheduling, recurrent state  
**Web**: [https://en.papernotes.org/AAAI2027/llm_safety/quality-aware_fragile_watermarking_for_tamper-sensitive_verification_of_llm_outp/](https://en.papernotes.org/AAAI2027/llm_safety/quality-aware_fragile_watermarking_for_tamper-sensitive_verification_of_llm_outp/)  

## TL;DR
The paper verifies the integrity of large language model outputs with keyed recurrent state and deferred sliding-window constraints, finding no observed false accepts in the default internal-edit evaluation on two models and a substantially smaller perplexity penalty than per-token hard enforcement.

## Background & Motivation
A robust watermark primarily answers whether text still contains provenance evidence from a particular generation service. KGW, for instance, measures whether favored tokens occur unusually often. After a local change, a robust detector may still report a watermark if enough evidence survives.
Integrity verification asks a different question: does the received content match what the service protected? Detecting provenance is not the same as vouching for the entire text the reader sees, and passing an integrity check says nothing about factual correctness.

An intuitive fragile watermark would require an immediately compliant token at every position. But the base model can assign most of its probability to a handful of plausible continuations. If a hard filter removes those candidates, it may push the model away from its preferred continuation.
Using fewer checkpoints reduces the quality penalty but may leave a local change affecting very little evidence. The paper therefore separates checkpoint density from how often the decoder has to change its sampling distribution to satisfy those checkpoints.

**Core Idea: Give each checkpoint multiple chances to be satisfied through overlapping windows, and derive its rule from a keyed state of the entire prefix; the first reduces decoding intervention, while the second carries local inconsistencies into later verification.**

## Method

### Overall Architecture
The Chained Sliding Fragile Watermark initializes a recurrent state from trusted request context at generation time, uses that state to establish sliding-window obligations, and uses deadline control to decide whether to modify the current token distribution. Each generated token updates the state and can supply evidence to active windows.
The verifier reconstructs the evidence from the received text with the same tokenizer, key, and trusted context. It needs neither the generator's sampling randomness nor its model logits.
It returns accept or reject based on the fraction of complete windows whose obligations are satisfied. An optional closing tag separately verifies response completeness.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Trusted request context"] --> B["Keyed recurrent state"]
    B --> C["Sliding-window obligations"]
    C --> D["Deadline control"]
    D --> E["Protected text"]
    E --> F["Integrity decision"]
    A --> F
```

The main path represents generation at inference time; at the last step, the verifier reconstructs the state and windows without rerunning sampling. The method does not change model weights.

### Key Designs

**1. Keyed recurrent state: Make verification depend on the entire prefix**

If a check depends only on the last few tokens, the effects of a local change can disappear once those tokens move out of context. The paper uses a keyed recurrent hash instead: each state depends on the previous state and the newly generated token, with the initial state derived from trusted canonical request context. Each window uses the state before its start, the local context, and its position to define its own green list, the set of tokens recognized by that window.
This lets the generator and verifier derive the same rules from the request record without passing around intermediate states. When prefixes differ, subsequent windows generally reconstruct different rules rather than merely rechecking the edited token. This mechanism propagates inconsistency; it does not locate the edit or guarantee that every change flips the final decision.

**2. Sliding-window obligations: Decouple evidence density from immediate enforcement**

Each eligible starting position defines an obligation: at least $k$ of the $m$ tokens starting there must belong to that window's green list. The main setting uses $k=1$, so a single hit anywhere in the window suffices. One token can also satisfy obligations for several windows at once.
Overlap does more than increase checkpoint density. It gives tokens the base model already favors a chance to supply watermark evidence, so each obligation need not force a token choice of its own. Each hit is judged against its window's green list, not against one list shared by the whole continuation.

**3. Deadline control: Preserve the base distribution until intervention is needed**

The hard-deadline policy uses the base distribution when no obligation is about to expire. If a window still needs one hit and only the current step remains, the next token must lie in the intersection of its green list and the decoding support. When this intersection exists, conditioning preserves the relative probabilities of the remaining tokens. The cost depends on how much probability mass survives, not just how many candidates survive.

Let $p_t$ be the base distribution and $A_t$ the retained set. Restricting and renormalizing the distribution gives $q_t$. Equation (1) gives the per-step cost of hard intervention:

$$
D_{\mathrm{KL}}(q_t\|p_t)=-\log p_t(A_t).
$$

The soft-to-hard policy uses the remaining hit count divided by the remaining positions as an urgency measure before the deadline. It gives a mild bias to tokens that could satisfy an outstanding obligation, but hard enforcement takes priority when an obligation must be satisfied immediately.
Both policies rely on eligible tokens being available in the decoding support. If the intersection is empty, the implementation falls back to the base distribution: it can keep generating but can no longer guarantee a hit at that step. Proposition 1 therefore guarantees acceptance of eligible clean outputs only for $k=1$, strict verification, and feasible hard enforcement.

**4. Integrity decision: Distinguish a valid prefix from a complete response**

The verifier retrieves request context from a trusted record and independently reconstructs the state from the candidate's tokens. The verification score $S$ is the number of satisfied complete windows divided by the number of complete windows. A candidate with no complete window is rejected. The paper uses the strict threshold $\tau=1$, so every counted window must pass. Incomplete trailing windows are not counted, and the default decision does not certify that the candidate is the complete response returned by the service.
For complete responses, the paper adds an optional keyed closing tag binding the body's final state, length, and trusted request context. In this mode, both the body's watermark check and the tag check must pass. This preserves prefix verification during streaming while allowing a separate confirmation of the response boundary at delivery.

## Key Experimental Results

### Main Results
The main evaluation uses Qwen2.5-7B-Instruct, 1,000 WikiText-2 prompts, and 200-token continuations. Clean acceptance is the fraction of original protected continuations accepted. Null false acceptance measures acceptance of matched unwatermarked continuations. Average internal-edit false acceptance (FA) is the arithmetic mean of the acceptance rates for five internal-edit categories.
Relative perplexity (PPL) divides the mean of per-continuation perplexities under the base model by the corresponding mean for matched unconstrained continuations; it is not pooled corpus perplexity. The hard-intervention rate counts decoding steps subject to hard restriction, not soft bias. Selected comparisons are from Tables 1–2.

| Method | Clean acceptance | Null false acceptance | Avg. internal-edit FA | Relative PPL | Hard intervention |
| --- | ---: | ---: | ---: | ---: | ---: |
| Hard deadline | 100.0% | 0.0% | 0.0% | 1.93 | 13.0% |
| Soft-to-hard | 100.0% | 0.0% | 0.0% | 1.91 | 12.0% |
| Token-hard | 100.0% | 0.0% | 0.0% | 20.93 | 98.0% |
| Xie-style binary pattern | 100.0% | 0.0% | 0.0% | 6.72 | 100.0% |

In the default Qwen2.5-7B-Instruct evaluation, both deadline schedules accepted every clean sample, with no observed false accepts in any of the five internal-edit categories. Soft-to-hard slightly reduced hard intervention, but applied non-deadline modifications at another 86.0% of steps. Fewer hard restrictions does not mean fewer changes to the distribution.
Mistral-7B-Instruct-v0.3 reproduced 100.0% clean acceptance and 0.0% average internal-edit FA for both policies on 100 samples. In a separate set of 1,000 matched continuations, the respective relative PPL values were 1.71 and 1.63 (Table 6).

### Ablation Study
The first two rows come from the component comparisons in Table 2 (1,000 samples), which normalize PPL to unconstrained generation. The final two come from the one-factor ablation in Table 7 (100 samples), which normalizes PPL to its default configuration. The two references are not directly interchangeable.

| Config | Avg. internal-edit FA | PPL ratio | Hard intervention | PPL reference |
| --- | ---: | ---: | ---: | --- |
| Sliding windows, no recurrent chain | 9.4% | 1.94 | 13.2% | Unconstrained continuation |
| Non-overlapping windows, no recurrent chain | 36.1% | 1.15 | 1.7% | Unconstrained continuation |
| Hard deadline, ablation default | 0.0% | 1.00 | 13.2% | Default configuration |
| Hard deadline, two hits required | 0.0% | 3.73 | 51.1% | Default configuration |

### Key Findings
- In the sliding-window comparison, the recurrent chain leaves PPL nearly unchanged (1.93 versus 1.94) while reducing average internal-edit FA from 9.4% to 0.0%. This distinguishes the effect of recurrent state from the quality benefit of deadline scheduling.
- The heuristic that requires two hits lowers clean acceptance to 97.0% (Table 7). Stricter hit requirements do not necessarily improve the integrity system as a whole; legitimate outputs must still pass reliably.
- An independent reward model prefers hard-deadline and soft-to-hard outputs over token-hard outputs on 86% and 90% of 100 paired prompts, respectively (Table S10). This is an automatic assessment, not a human preference result.
- The default watermark provides weaker integrity evidence near the end, where less evidence remains (Table 5). In a separate paired study, the closing tag produced no observed false accepts in boundary stress testing but added about 36 tokens to a 200-token body (Terminal-binding evaluation).

## Highlights & Insights
- Spreading each constraint across a window explains the quality gain better than simply weakening the watermark. Checkpoints remain frequent, but hard interventions are reserved for steps where no later opportunity remains to meet the obligation.
- Proposition 2 relates sensitivity to the number of affected complete windows. For a fixed, non-adaptive candidate and fresh, mutually distinct pseudorandom-function inputs, the false-acceptance upper bound falls exponentially with that count. Repeated occurrences of the same token within one window are not independent evidence.
- Separating prefix validity from full-response authentication is useful for interface design. One result tells clients how much streamed content has verified; the other tells them that the response has ended and its boundary is authenticated.

## Limitations & Future Work
- The default 0.0% is a finite-sample observation, not a guarantee for all texts or settings. The supplementary experiments across keys and decoding seeds do not all yield zero false accepts (Table S3), and the conditional theoretical bound does not carry over to arbitrary interactive settings.
- The experiments mainly cover two 7B models generating WikiText-2 continuations. Relative PPL is above the unconstrained baseline, and automatic scoring cannot substitute for readers' judgments of task relevance or readability.
- The token-consistent delivery test (Table S11) covers a specific decoding and re-encoding process only. Production systems also need clear policies for text normalization, trusted context, and key management. The paper does not evaluate key compromise.

## Related Work & Insights
- **vs KGW / Unigram**: Robust watermarks trace provenance evidence that survives modifications. The chained sliding watermark verifies integrity for a known request, so the two kinds of acceptance are not interchangeable.
- **vs Xie-style patterns**: Both aim to detect edits. The pattern method also studies localization, while this paper focuses on a global binary decision and allows flexible placement of hits within a future window. The cited Xie-style baselines are paper-level reimplementations, not evidence about the original method under every setting.
- **vs side-metadata HMAC**: When authentication metadata can be reliably carried and bound to the text, HMAC verifies exact content without changing decoding. The embedded watermark carries evidence with the text body itself, but is not equivalent to exact message authentication.

## Rating
- Novelty: 4/5. Separates the timing of window satisfaction from state propagation and supports the distinction with controlled comparisons.
- Experimental Thoroughness: 4/5. Includes component, cross-model, and delivery tests, though model and data coverage remain limited.
- Writing Quality: 4/5. States the feasibility condition and distinguishes prefix checking from full-response authentication.
- Value: 4/5. Provides comparable quality and integrity metrics for systems that verify text during generation.
