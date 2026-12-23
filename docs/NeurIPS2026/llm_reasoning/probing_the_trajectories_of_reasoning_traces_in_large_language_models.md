---
title: >-
  [Paper Note] Probing the Trajectories of Reasoning Traces in Large Language Models
description: >-
  [NeurIPS 2026][interpretability][Reasoning Traces] Proposing a trajectory probing protocol via decile truncation and forced early stopping to demonstrate that reasoning trace gains are driven by instance-specific semantics rather than length or stylistic priming, while unveiling overthinking reversals and cognitive anchoring in cross-model transfer.
tags:
  - Reasoning
  - interpretability
  - Reasoning Traces
  - Chain-of-Thought
  - Test-Time Compute
date: 2026-10-28
content_hash: eca6f0f5d147bec0
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_reasoning/probing_the_trajectories_of_reasoning_traces_in_large_language_models/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_reasoning/probing_the_trajectories_of_reasoning_traces_in_large_language_models/) for clean math rendering, diagrams, and cross-venue search.

# Probing the Trajectories of Reasoning Traces in Large Language Models

**Conference**: NeurIPS 2026  
**arXiv**: [2601.23163](https://arxiv.org/abs/2601.23163)  
**OpenReview**: [https://openreview.net/forum?id=SqFPT2YE5W](https://openreview.net/forum?id=SqFPT2YE5W)  
**Code**: [https://github.com/AndresAlgaba/probing_reasoning_traces](https://github.com/AndresAlgaba/probing_reasoning_traces)  
**Area**: Reasoning  
**Keywords**: reasoning trace trajectories, chain-of-thought probing, test-time compute scaling, overthinking, cross-model rescue  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_reasoning/probing_the_trajectories_of_reasoning_traces_in_large_language_models/](https://en.papernotes.org/NeurIPS2026/llm_reasoning/probing_the_trajectories_of_reasoning_traces_in_large_language_models/)  

## TL;DR
By truncating reasoning traces into deciles and probing induced choice distributions via forced early stopping, this work proves that test-time accuracy gains stem from instance-specific semantic reasoning rather than token length or structural form, while uncovering late-stage overconfidence and cognitive anchoring in cross-model transfer.

## Background & Motivation
Reinforcement learning with verifiable reward signals has established test-time compute scaling—incentivizing large language models to emit explicit intermediate "reasoning traces" before producing a final answer—as the dominant paradigm for solving difficult logical, scientific, and mathematical tasks. Despite remarkable benchmark gains, fundamental questions remain regarding the internal decision mechanics of reasoning traces. In particular, it remains contentious whether models genuinely discover correct answers progressively during extended deliberation or hold implicit commitments early on, and whether the observed gains are truly driven by semantic problem-solving rather than spurious context-length effects or generic chain-of-thought formatting artifacts (such as recent controversial assertions that random or "reasonless" intermediate tokens yield comparable performance).

A critical tension emerges from the operational reliability and stability of intermediate reasoning. As trajectories extend across thousands of tokens, models risk exhibiting overthinking phenomena—where prolonged deliberation derails initially correct intuition—and developing severe miscalibration by becoming overconfident in wrong trajectories. Moreover, in multi-model collaborative architectures where reasoning traces might be transferred or cascaded from smaller to larger models, it is largely unknown whether stronger models can actively recover from flawed intermediate reasoning or become cognitively anchored to flawed prefixes. Prior evaluative techniques rely predominantly on coarse end-to-end performance audits or static post-hoc faithfulness checks, lacking the causal granularity required to inspect how decision commitment, accuracy, and failure modes evolve along the trajectory.

To resolve these ambiguities, this paper introduces a non-invasive trajectory probing protocol that discretizes full reasoning traces into decile slices, injects them back into models with forced early-stopping markers, and extracts next-token answer probability distributions. **The core idea is to transform full reasoning traces into a sequence of decile-truncated causal interventions with forced early-stopping probes, isolating semantic contributions via length-, form-, and token-matched controls while benchmarking cross-model error rescue and cognitive anchoring.**

## Method

### Overall Architecture
The trajectory probing framework consists of a three-stage pipeline: (1) generating an unconstrained full reasoning trace in the model's native thinking mode; (2) tokenizing and slicing the trace into token-based deciles ($d \in \{0, 10, \dots, 100\}$); and (3) injecting each partial trace along with an early-stopping suffix into the prompt to extract raw next-token softmax probabilities over candidate choice tokens. To rigorously untangle genuine reasoning from confounding factors, the pipeline incorporates three strictly length-matched controls (random noise, cross-question trace swap, and token-multiset shuffle) and extends to a cross-model evaluation setting comparing immediate answer extraction against free reasoning continuation.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input Question Prompt + Enable Thinking Mode"] --> B["Decile Slicing and Forced Early-Stopping Probing<br/>Slice prefix at token percentiles and append stop suffix"]
    B --> C["Triple Matched Control Decoupling<br/>Random noise / Trace swap / Token permutation"]
    B --> D["Weak-to-Strong Rescue and Anchoring Probing<br/>Answer now vs Free continuation"]
    C --> E["Single-Model Trajectory Diagnostics<br/>Nonlinear accuracy gains / Confidence miscalibration / Formatting bugs"]
    D --> F["Multi-Model Pipeline Strategies<br/>Early recovery window / Late cognitive anchoring traps"]
```

### Key Designs

**1. Decile Slicing and Forced Early-Stopping Probing: Dynamic Tracking of Commitment and Correctness**

To evaluate the temporal evolution of intermediate thoughts without relying on human annotations or model-generated self-evaluations, the method slices a full reasoning trace $r_{m,i}$ into ten uniform token-percentile prefixes $r_{m,i}^{(d)}$ for $d \in \{10, 20, \dots, 90\}$, setting $r_{m,i}^{(0)} = \emptyset$ (no-reasoning baseline) and $r_{m,i}^{(100)} = r_{m,i}$. Each slice is concatenated with the system prompt, original question $x_i$, and a family-specific early-stopping suffix (such as `</think>` with an explicit early-stopping prompt for Qwen3, or closing the analysis channel and opening the final channel in gpt-oss). Generating exactly one subsequent token allows direct extraction of unscaled softmax probabilities over the answer choice set $\mathcal{Y}$:
$$p_{m,i,d}(y) = p_m\left(y \mid x_i, r_{m,i}^{(d)}\right), \quad y \in \mathcal{Y}$$
By tracing $\hat{y}_{m,i}^d = \arg\max_{y} p_{m,i,d}(y)$ across deciles, the probe computes: (1) accuracy trajectory, (2) decision commitment (probability mass allocated to the eventual full-trace answer), (3) non-choice probability mass, and (4) flip rate (rate of changing the argmax choice between consecutive deciles). This design preserves raw model probabilities without temperature distortion, revealing whether correctness develops gradually or surges in later stages.

**2. Triple Matched Control Decoupling: Isolating Semantic Content from Structural Artifacts**

Claims regarding the effectiveness of "reasonless tokens" often conflate semantic processing with context expansion or formatting prompts. To isolate genuine instance-specific semantic reasoning, three length-matched control interventions are evaluated across all deciles:
- **Random Control**: Replaces the prefix with uniformly sampled vocabulary tokens of identical length, isolating positional attention cache and context-length effects;
- **Swap Control**: Replaces the prefix with a truncated reasoning trace from a different question of matching token length, preserving valid multi-step reasoning syntax, LaTeX formatting, and analytical tone while breaking semantic alignment with $x_i$;
- **Shuffle Control**: Randomly permutes the exact multiset of tokens from the original prefix, preserving token identity and lexical bag-of-words presence while completely destroying grammatical and sequential deduction.

By subjecting all controls to paired McNemar's tests against original traces, the design isolates whether observed performance gains stem from computational depth, style mimicry, or true deductive semantics.

**3. Weak-to-Strong Rescue and Anchoring Probing: Quantifying Thought Cascades and Cognitive Traps**

When scaling inference across heterogeneous model ensembles, understanding how erroneous intermediate thoughts influence target models is essential. For pairs where initial model $m_b$ produces an incorrect decile prediction ($\hat{y}_{b,i}^{(d)} \neq a_i$), the partial trace $r_{b,i}^{(d)}$ is transferred via decoded text and tag normalization into target model $m_t$ under two intervention protocols:
- **Base Mode (Answer Now)**: Injects the flawed prefix and appends the early-stopping suffix immediately, forcing $m_t$ to commit to an answer without further thought;
- **Free Continuation Mode**: Injects the flawed prefix without early stopping, allowing $m_t$ to consume its remaining context budget to continue thinking before emitting an answer.

The dynamics are evaluated using rescue rate and anchoring rate:
$$\mathrm{Rescue}(b \to t, d) = P\left(\hat{y}_{t,i,d} = a_i \mid \hat{y}_{b,i,d} \neq a_i\right)$$
$$\mathrm{Anchor}(b \to t, d) = P\left(\hat{y}_{t,i,d} = \hat{y}_{b,i,d} \mid \hat{y}_{b,i,d} \neq a_i\right)$$
This decouples a stronger model's intrinsic capability to discern truth from flawed context from its capacity to backtrack and recover through extended self-deliberation, while charting how anchoring susceptibility escalates with prefix length.

## Key Experimental Results

### Main Results
Evaluations were conducted on the expert-level GPQA Diamond (198 questions, 4-choice) and multi-discipline MMLU-Pro (12,032 questions, 10-choice) benchmarks across Qwen3 (4B, 8B, 14B) and gpt-oss (20B, 120B) models across 3 independent runs.

| Dataset | Model | Samples $n$ | Decile 0 Acc (No reasoning) | Decile 100 Acc (Full trace) | Net Gain | Decision Commit. (d=100) | Non-choice Prob. (d=100) |
|---|---|---|---|---|---|---|---|
| GPQA Diamond | Qwen3-4B | 594 | 30.8% | 54.4% | +23.6%*** | 95.0% ± 0.4 | 2.9% ± 0.4 |
| GPQA Diamond | Qwen3-8B | 594 | 30.8% | 49.0% | +18.2%*** | 73.3% ± 0.6 | 24.7% ± 1.3 |
| GPQA Diamond | Qwen3-14B | 594 | 38.4% | 62.5% | +24.1%*** | 98.6% ± 0.1 | 1.0% ± 0.0 |
| GPQA Diamond | gpt-oss-20b | 594 | 40.6% | 65.7% | +25.1%*** | 99.9% ± 0.1 | 0.0% ± 0.1 |
| GPQA Diamond | gpt-oss-120b | 594 | 42.3% | 73.1% | +30.8%*** | 100.0% ± 0.0 | 0.0% ± 0.0 |
| MMLU-Pro | Qwen3-4B | 36,096 | 40.4% | 69.7% | +29.2%*** | 93.8% ± 0.0 | 5.1% ± 0.1 |
| MMLU-Pro | Qwen3-8B | 36,096 | 43.1% | 61.1% | +18.1%*** | 73.6% ± 0.1 | 25.5% ± 0.1 |
| MMLU-Pro | Qwen3-14B | 36,096 | 50.4% | 76.6% | +26.2%*** | 97.5% ± 0.0 | 1.9% ± 0.0 |
| MMLU-Pro | gpt-oss-20b | 36,096 | 42.5% | 74.6% | +32.1%*** | 99.8% ± 0.1 | 0.2% ± 0.1 |
| MMLU-Pro | gpt-oss-120b | 36,096 | 46.4% | 79.4% | +33.1%*** | 99.9% ± 0.0 | 0.1% ± 0.0 |

Statistical significance: *** $p < 0.001$ via McNemar's test. Across all models, accuracy gains accelerate sharply between deciles 60 and 100. Qwen3-8B exhibits an anomalous drop from decile 90 to 100 due to formatting artifacts.

### Ablation and Control Study
Comparing original traces against the three length-matched controls at decile 100 demonstrates that accuracy gains are overwhelmingly driven by instance-specific semantics rather than context length or stylistic priors.

| Dataset | Model | Orig. vs Random (d=100) | Orig. vs Swap (d=100) | Orig. vs Shuffle (d=100) | Random vs d=0 | Swap vs d=0 | Shuffle vs d=0 |
|---|---|---|---|---|---|---|---|
| GPQA | Qwen3-4B | +19.4%*** | +20.5%*** | +14.3%*** | +4.2%* | +3.0% | +9.3%*** |
| GPQA | Qwen3-8B | +14.5%*** | +16.3%*** | +13.1%*** | +3.7% | +1.9% | +5.1%* |
| GPQA | Qwen3-14B | +23.6%*** | +24.2%*** | +17.3%*** | +0.5% | -0.2% | +6.7%*** |
| GPQA | gpt-oss-20b | +25.3%*** | +30.8%*** | +20.9%*** | -0.2% | -5.7%* | +4.2%* |
| GPQA | gpt-oss-120b | +34.7%*** | +33.8%*** | +30.5%*** | -3.9%* | -3.0% | +0.3% |
| MMLU-Pro | Qwen3-4B | +29.6%*** | +35.5%*** | +22.5%*** | -0.3% | -6.2%*** | +6.7%*** |
| MMLU-Pro | Qwen3-8B | +17.6%*** | +25.4%*** | +13.5%*** | +0.7%* | -7.2%*** | +4.7%*** |
| MMLU-Pro | Qwen3-14B | +27.0%*** | +40.3%*** | +20.0%*** | -0.8%*** | -14.1%*** | +6.2%*** |
| MMLU-Pro | gpt-oss-20b | +33.1%*** | +50.5%*** | +21.6%*** | -1.0%*** | -18.4%*** | +10.5%*** |
| MMLU-Pro | gpt-oss-120b | +34.7%*** | +46.3%*** | +22.3%*** | -1.6%*** | -13.3%*** | +10.8%*** |

Cross-model transfer analysis further reveals:
- **Free continuation rescues flawed reasoning**: Permitting free continuation improves rescue rates by +16.3% to +43.4% across all pairs ($p < 0.001$). For instance, transferring from gpt-oss-20b to gpt-oss-120b on MMLU-Pro yields a rescue rate of 17.7% in base mode vs. 61.1% in free mode ($\Delta = +43.4\%^{***}$).
- **Mitigating cognitive anchoring**: Anchoring rates in base mode climb to 50%–75% by decile 80. Free continuation mitigates anchoring by 11.3%–32.4%, yet late-stage prefixes still anchor target models in wrong predictions in 20%–40% of cases.

### Key Findings
- **Semantic alignment is indispensable**: Random and swapped controls show essentially flat or negative accuracy trajectories relative to decile 0 (dropping up to -18.4% on MMLU-Pro). Misaligned reasoning actively misleads models, decisively refuting the hypothesis that generic "reasoning tokens" alone account for performance leaps.
- **Weak lexical signal survives token permutation**: Scrambled prefixes retain modest gains (+0.3% to +10.8% over baseline), proving that while sequential syntactic logic is primary, keyword co-occurrence (bag-of-words priming) provides a secondary informational boost.
- **Trace length negatively correlates with accuracy**: Across all models, shorter traces exhibit significantly higher accuracy. Longer reasoning traces reflect difficulty-reactive struggling rather than productive thinking. On GPQA Diamond, 7%–11% of questions flip from right to wrong ("lost" trajectories) as reasoning extends.
- **Confidence miscalibration across depth**: Confidence increases steadily for both correct and incorrect intermediate predictions. On MMLU-Pro, the confidence discrimination gap between correct and incorrect answers narrows with decile depth, demonstrating that extended thinking fosters overconfidence in erroneous conclusions.
- **Formatting artifact detection**: Qwen3-8B suffers an anomalous performance collapse between decile 90 and 100. Probing identified that 27.4% of its traces generate LaTeX `\boxed{}` formatting, which induces a heavy output bias toward token "A" (57.6%–100.0% prediction rate, plummeting accuracy to 0%–44.2%).

## Highlights & Insights
- **Causal trajectory probing as a diagnostic primitive**: By substituting end-point evaluations with percentile causal probes, the method captures how beliefs form, solidify, and reverse without requiring internal hidden-state instrumentation.
- **Demystifying "reasonless" tokens**: Through rigorous three-way controls, the paper empirically resolves a major debate in reasoning interpretability, demonstrating that coherent instance-level semantics—not compute-padding or stylistic scaffolding—powers CoT success.
- **Empirical blueprint for speculative reasoning and model cascade**: Proving that early weak-model traces (decile 20) are easily rescued by stronger models while late traces (decile 80) induce severe anchoring provides actionable design rules for hybrid-model routing and early-stopping thresholds.

## Limitations & Future Work
- **Constrained to single-token multiple-choice benchmarks**: The extraction protocol relies on next-token logit probabilities over defined single letters, which does not directly translate to open-ended generation, math derivations, or code synthesis.
- **Uniform deciles overlook localized token importance**: Uniform 10% slicing treats all reasoning steps equally, potentially smoothing over sharp step-level cognitive leaps ("aha" moments) occurring within a narrow token window.
- **Functional behavior vs. internal mechanistic faithfulness**: The protocol measures functional behavioral changes under prefix intervention; it does not prove that intermediate tokens causally mirror the model's latent transformer computation graphs.

## Related Work & Insights
- **vs Lanham et al. (2023) [26] & Turpin et al. (2023) [29] (Faithfulness & Truncation)**: While prior work utilized coarse truncation or biased prompts to test explanation faithfulness, this work introduces a continuous decile trajectory protocol coupled with commitment dynamics and rigorous controls.
- **vs Valmeekam et al. (2025) [28] & Kambhampati et al. (2025) [24] (Reasonless Token Claims)**: Challenging earlier assertions that intermediate reasoning is largely ungrounded syntactic filler, this study shows that swapping or randomizing traces collapses accuracy, affirming the vital role of instance-specific semantics.
- **vs Liu et al. (2025) [38] & Lu et al. (2025) [39] (Thought Manipulation & Model Cascades)**: Prior work investigated external thought reuse; this paper systematically quantifies the rescue rate versus cognitive anchoring threshold across weak-to-strong model pairings.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Elegant, non-invasive causal intervention probing protocol for reasoning trajectories.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluations across two model families, 5 model scales, 2 elite benchmarks, and 3 matched control conditions with statistical significance tests.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear narrative, disciplined mathematical formulation, and thorough diagnostic insights.
- Value: ⭐⭐⭐⭐⭐ Highly valuable for test-time scaling, compute-efficient early stopping, model cascaded routing, and reasoning reliability monitoring.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ACL 2026\] ReProbe: Efficient Test-Time Scaling of Multi-Step Reasoning by Probing Internal States of Large Language Models](../../ACL2026/llm_reasoning/reprobe_efficient_test-time_scaling_of_multi-step_reasoning_by_probing_internal_.md)
- [\[ICML 2026\] Reasoning Structure of Large Language Models](../../ICML2026/llm_reasoning/reasoning_structure_of_large_language_models.md)
- [\[ICLR 2026\] Vision-R1: Incentivizing Reasoning Capability in Multimodal Large Language Models](../../ICLR2026/llm_reasoning/vision-r1_incentivizing_reasoning_capability_in_multimodal_large_language_models.md)
- [\[ICLR 2026\] StreamingThinker: Large Language Models Can Think While Reading](../../ICLR2026/llm_reasoning/streamingthinker_large_language_models_can_think_while_reading.md)
- [\[ICLR 2026\] Tracing the Traces: Latent Temporal Signals for Efficient and Accurate Reasoning](../../ICLR2026/llm_reasoning/tracing_the_traces_latent_temporal_signals_for_efficient_and_accurate_reasoning.md)

</div>

<!-- RELATED:END -->
