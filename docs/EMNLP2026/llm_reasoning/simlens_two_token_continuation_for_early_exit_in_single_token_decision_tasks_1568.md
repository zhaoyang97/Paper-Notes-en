---
title: >-
  [Paper Note] SimLens: Two-Token Continuation for Early Exit in Single-Token Decision Tasks
description: >-
  [EMNLP 2026][llm_reasoning][Early Exit] Proposes SimLens, a training-free intermediate readout that retains only the start token and candidate answer token to continue through upper transformer layers, combined with distilled entropy monitoring in SimExit to achieve up to 1.40x fair-compute speedup in single-token decision tasks.
tags:
  - EMNLP 2026
  - llm_reasoning
  - Early Exit
  - Intermediate Layer Readout
  - Two-Token Continuation
  - Candidate Scoring
date: 2026-11-10
content_hash: 2286d396ec62395c
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/EMNLP2026/llm_reasoning/simlens_two_token_continuation_for_early_exit_in_single_token_decision_tasks_1568/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/EMNLP2026/llm_reasoning/simlens_two_token_continuation_for_early_exit_in_single_token_decision_tasks_1568/) for clean math rendering, diagrams, and cross-venue search.

# SimLens: Two-Token Continuation for Early Exit in Single-Token Decision Tasks

**Conference**: EMNLP 2026  
**Paper**: [ACL Anthology](https://aclanthology.org/2026.emnlp-main.1568/)  
**Area**: LLM Reasoning / Early Exit & Intermediate Representation Decoding  
**Keywords**: Early Exit, Intermediate Layer Readout, Two-Token Continuation, Candidate Scoring, Inference Acceleration  
**Web**: [https://en.papernotes.org/EMNLP2026/llm_reasoning/simlens_two_token_continuation_for_early_exit_in_single_token_decision_tasks_1568/](https://en.papernotes.org/EMNLP2026/llm_reasoning/simlens_two_token_continuation_for_early_exit_in_single_token_decision_tasks_1568/)  

## TL;DR
For single-token decision workloads like multiple-choice QA and boolean verification, SimLens introduces a training-free readout that forwards only the start token and candidate answer token through remaining upper layers to faithfully elicit latent predictions, which combines with a distilled linear entropy monitor in SimExit to deliver up to a 1.40× speedup under fair-compute accounting.

## Background & Motivation
In decoder-only large language models (LLMs), latent semantics and task-relevant representations form gradually across depth. Mechanistic interpretability and efficient inference studies have repeatedly demonstrated that intermediate layers encode substantial task-discriminative information well before the final layer. To uncover these representations or terminate forward passes early to save compute, prior research has explored linear lens techniques such as Logit Lens, Tuned Lens, and Future Lens, which directly project hidden states to vocabulary logits using shared or learned linear maps. However, linear decodings at early and intermediate layers often deviate sharply from the model's eventual prediction; the significant performance gap between expressive linear probes and direct linear lenses suggests that the bottleneck does not stem from an absence of latent task information, but rather from the inability of direct linear projections to bridge the non-linear representational gap to the output space.

Conventional early-exit, layer-skipping, and self-speculative frameworks (such as CALM, LayerSkip, and D3) reduce computational cost along the depth axis. By dynamically skipping layers for each generated token during long-form auto-regressive generation, they maintain the full sequence length at every layer, which inevitably incurs non-trivial key-value cache (KV-cache) management and layer-backfilling overhead. Conversely, many production inference workloads—including multiple-choice question answering (e.g., ARC, HeadQA), boolean verification (e.g., BoolQ), retrieval-augmented generation (RAG) reranking, answer verification, content moderation, and preference/reward scoring—fall strictly into candidate-scoring regimes where the target is a single token placed at a position determined by the prompt format. Because the candidate positions are fixed and known beforehand, there is no need to decode arbitrary tokens across the entire vocabulary from scratch, opening an orthogonal opportunity to truncate along the sequence axis rather than merely skipping layers.

Rather than training increasingly complex non-linear decoders or wider multi-layer probes, the authors reconsider how to leverage the pre-trained model's own upper layers while pruning the context aggressively. **The core idea is to truncate the full prompt sequence at an intermediate layer, retain only the start token $\langle s\rangle$ and the candidate answer token $\langle a\rangle$, and forward this reduced two-token continuation through the remaining native transformer blocks to elicit faithful latent predictions, which is then paired with a lightweight distilled linear entropy monitor in SimExit for sequence-axis early exit.**

## Method

### Overall Architecture
SimLens is a training-free readout mechanism tailored for single-token decision settings where the candidate answer token resides at a designated prompt position. Given an input sequence $S = \{x_1, \ldots, x_n\}$ processed up to intermediate layer $l \in \{1, \ldots, L\}$, SimLens discards all intermediate context tokens and retains exclusively two hidden states: the start token $h_l^{\langle s\rangle}$ and the candidate answer token $h_l^{\langle a\rangle}$ (the final prompt token whose next-token distribution produces the decision). This compact two-token state $[h_l^{\langle s\rangle}, h_l^{\langle a\rangle}]$ is fed into the remaining upper transformer blocks $T_{l+1:L} = T_L \circ \cdots \circ T_{l+1}$ using reset compact position indices $\tilde{\text{pos}} = [0, 1]$. The resulting upper-layer representation $h_L^{\langle a\rangle}$ is projected via the frozen vocabulary head $W$ to determine the candidate prediction.

To convert this faithful readout into runtime latency savings, the authors introduce SimExit, a hybrid early-exit framework. SimExit equips each monitored layer with Linear SimLens, a lightweight linear mapping distilled offline from SimLens to serve as an entropy confidence monitor. During standard forward propagation over the full sequence, SimExit evaluates the output distribution entropy at intervals of $N$ layers. Once the entropy falls below a preset threshold $\tau_{\text{exit}}$, full-sequence execution is halted immediately, and computation proceeds exclusively on the two retained tokens through SimLens to yield the final classification.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Full Prompt Sequence Input (Length n)"] --> B["Layer-by-Layer Full-Sequence Forward (l=1..L)"]
    B --> C["Periodic Lightweight Linear Entropy Monitor (Linear SimLens)"]
    C --> D{"Confidence Check<br/>Entropy E(l) ≤ τ_exit ?"}
    D -->|No: Insufficient Confidence| B
    D -->|Yes: Trigger Early Exit| E["Two-Token State Extraction & Spatial Alignment<br/>Retain only Start Token <s> and Answer Token <a>"]
    E --> F["Non-Linear Upper-Layer Continuation (SimLens)<br/>Forward two tokens through T_l+1:L"]
    F --> G["Final Vocabulary Projection & Single-Token Decision Output"]
    B -->|Exit Untriggered at Layer L| G
```

### Key Designs

**1. Two-Token State Extraction and Spatial Alignment: Start and Candidate Tokens as Dual Anchors**

Direct linear readout from intermediate layers suffers from substantial misalignment with the output space and lacks global contextual anchoring. SimLens resolves this by retaining two complementary tokens at layer $l$: the start token $h_l^{\langle s\rangle}$ and the candidate answer token $h_l^{\langle a\rangle}$. The reduced sequence is assigned compact positional indices $[0, 1]$ and propagated through the remaining layers:
$$[ h_L^{\langle s\rangle}, h_L^{\langle a\rangle} ] = T_{l+1:L} \left( [ h_l^{\langle s\rangle}, h_l^{\langle a\rangle} ] \right)$$
Here, the start token $\langle s\rangle$ serves as a global condition and stable attention sink that stabilizes the baseline attention mass distribution in deep layers. The candidate answer token $\langle a\rangle$ acts as a decisive semantic anchor that binds the local discriminative features of the candidate option. Compared to isolated single-token projections, this two-token continuation preserves crucial non-linear interactions across upper attention and MLP blocks while keeping the sequence length constant at 2, thereby aligning intermediate representations with the final output manifold at negligible marginal compute.

**2. Distilled Linear Monitor (Linear SimLens): Low-Overhead High-Frequency Confidence Tracking**

Although SimLens executes in $O(1)$ sequence complexity relative to prompt length $n$, evaluating a two-token forward pass through all remaining layers at every step of an early-exit loop would accumulate excessive monitoring overhead. To address this, the authors distill a lightweight linear mapping $F_l \in \mathbb{R}^{d \times d}$ for each monitored layer $l$. Unlike Tuned Lens, which distills targets from the full original model's depth, Linear SimLens specifically treats the logits $z_L^i$ produced by SimLens's two-token continuation at layer $l$ as its distillation targets:
$$\mathcal{L}_l = - \sum_{v \in V} p_{l, v}^{\text{SL}} \log \hat{p}_{l, v}, \quad \text{where } p_{l, v}^{\text{SL}} = \text{softmax}(z_L^i / \tau), \; \hat{p}_{l, v} = \text{softmax}(W F_l(h_l^{\langle a\rangle}) / \tau)$$
By training $F_l$ to fit the specific representational shift introduced by the two-token continuation, Linear SimLens avoids full-sequence propagation during inference monitoring, requiring only a single matrix-vector multiplication to produce reliable confidence estimates. Crucially, because it models the intrinsic continuation dynamics rather than dataset-specific memorization, Linear SimLens demonstrates superior out-of-distribution transfer across unseen tasks without retraining.

**3. Entropy-Driven Adaptive Halting: Sequence-Axis Truncation for Inference Savings**

In the SimExit runtime, confidence is checked every $N$ layers ($l \bmod N = 0$). Instead of relying on top-2 probability margins that often degrade under candidate ties, SimExit employs the prediction entropy of Linear SimLens:
$$E(l) = - \sum_{v=1}^V \hat{p}_v^{(l)} \log \hat{p}_v^{(l)}$$
A lower entropy indicates concentrated probability mass and decisive model commitment. When $E(l) \le \tau_{\text{exit}}$, full-sequence propagation is truncated, transitioning the remaining execution into SimLens's two-token continuation. Whereas full-sequence transformer layers scale quadratically $O(n^2)$ with input length $n$, the post-exit continuation operates with $n=2$, rendering the upper-layer computational cost independent of prompt length. This sequence-axis truncation eliminates the complex KV-cache backfilling overhead characteristic of depth-wise early exit in generative tasks.

### Benchmark & Evaluation Protocol
SimLens is entirely training-free, utilizing the pre-trained backbone parameters and output head $W \in \mathbb{R}^{V \times d}$ directly. For Linear SimLens, each linear transformation $F_l$ is trained with the underlying LLM frozen, optimized using AdamW (learning rate $1 \times 10^{-3}$, batch size 4, temperature $\tau = 1.0$) for 10 epochs on downstream training splits with validation loss checkpointing. All evaluations enforce rigorous fair-compute accounting, wherein the FLOPs of the extra two-token continuation across $L-l$ layers are charged directly to SimLens and SimExit. The grid parameters $N$ and $\tau_{\text{exit}}$ are calibrated on held-out validation splits under constrained accuracy drop budgets $\delta \le 1.0$ pp.

## Key Experimental Results

### Main Results
Under strict fair-compute accounting, SimLens improves readout accuracy over matched-layer naive intermediate decoding across all six primary settings on LLaMA-7B and Vicuna-7B:

| Model | Benchmark | Best Layer | SimLens Acc. (%) | Matched Naive Acc. (%) | ∆ vs. Naive (pp) | Fair Cost Ratio |
|---|---|---|---|---|---|---|
| LLaMA-7B | ARC | L24 | 70.6 | 20.4 | +50.2 | 0.788 vs 0.781 |
| LLaMA-7B | BoolQ | L16 | 84.9 | 0.0 | +84.9 | 0.537 vs 0.531 |
| LLaMA-7B | HeadQA | L19 | 43.6 | 16.9 | +26.7 | 0.633 vs 0.625 |
| Vicuna-7B | ARC | L26 | 75.4 | 72.9 | +2.5 | 0.849 vs 0.844 |
| Vicuna-7B | BoolQ | L21 | 84.6 | 10.1 | +74.5 | 0.691 vs 0.688 |
| Vicuna-7B | HeadQA | L20 | 51.2 | 30.6 | +20.6 | 0.663 vs 0.656 |
| **Mean** | — | **L21** | **68.4** | **25.2** | **+43.2** | **0.693 vs 0.688** |

Across additional modern backbones (Llama-3.1-8B, Qwen2.5-7B-Instruct, Qwen2.5-3B-Instruct), SimLens achieves full-depth accuracy significantly earlier than linear baselines: on ARC, it improves mid-depth accuracy by +14.8 pp at L16 on Llama-3.1-8B and by +39.6 pp at L21 on Qwen2.5-7B-Instruct; on BoolQ, Qwen2.5-3B-Instruct reaches 84.2% accuracy at L28 (6 layers earlier than Logit Lens at L34).

In end-to-end early-exit evaluation with SimExit, sweeping the entropy threshold yields an average speedup of 1.15× at the best-accuracy operating point and 1.40× when allowing up to a 1.0 pp accuracy degradation (reaching up to 1.73× speedup on HeadQA with Vicuna-7B).

### Ablation Study
Ablations isolate the complementary roles of the candidate anchor $\langle a\rangle$ and the global condition token $\langle s\rangle$:

| Ablation Group | Variant / Setup | Accuracy (%) | ∆ vs. Reference (pp) | Findings & Mechanism |
|---|---|---|---|---|
| **Anchor Ablation (ARC)** | Correct-A ($\langle a\rangle$ with true candidate) | 61.4 | 0.0 | Baseline two-token state |
| | Wrong-A (replaced with wrong option token) | 48.2 | -13.2 | Divergent semantic target hinders readout |
| | Random-A (Gaussian random vector) | 24.9 | -36.5 | Complete loss of candidate identity |
| | Zero-A (all-zero vector) | 25.2 | -36.2 | Confirms $\langle a\rangle$ is not a syntactic placeholder |
| | Neutral-A (neutral padding token) | 25.9 | -35.5 | Lacks task semantics, collapses to chance |
| **Start Token (SimLens-NoS)** | 6-Setting Mean (with $\langle s\rangle$) | 68.4 | 0.0 | Full two-token SimLens at best layer |
| | 6-Setting Mean (without $\langle s\rangle$) | 57.7 | -10.7 | Absence of global conditioning & attention sink |
| | HeadQA on LLaMA-7B | 23.5 vs 43.6 | -20.1 | Complex answer space highly sensitive to $\langle s\rangle$ |
| | HeadQA on Vicuna-7B | 13.2 vs 51.2 | -38.0 | Catastrophic drop in instruction-tuned model |

### Key Findings
- **Complementary Roles of Retained Tokens**: The candidate token $\langle a\rangle$ is a critical semantic anchor whose removal causes performance to collapse by over 35 pp to random guess levels. Meanwhile, the start token $\langle s\rangle$ provides essential global conditioning; removing it causes an average drop of 10.7 pp across benchmarks and up to 38.0 pp on complex candidate spaces like HeadQA.
- **Robust Cross-Task Transfer**: Linear SimLens trained exclusively on ARC transfers directly to BoolQ, HeadQA, and WikiText-103, consistently maintaining lower cross-entropy than Tuned Lens. This confirms that distilling from two-token continuations captures general representational transformation dynamics rather than task-specific surface patterns.
- **Sequence Truncation vs. Depth Skipping**: Unlike depth-skipping early exit that requires ongoing multi-step KV-cache maintenance, sequence-axis truncation decouples remaining upper-layer computation from prompt length $n$, yielding substantial speedups on long-context single-token classification without KV-cache backfilling penalties.

## Highlights & Insights
- **Repurposing Upper Layers as Non-Linear Decoders**: Instead of designing heavier multi-layer perceptual probes or external decoders to read intermediate states, SimLens reveals that the frozen model's own upper blocks act as the ideal non-linear readout mechanism when fed an ultra-sparse two-token sequence.
- **Dual-Token Minimal Scaffold**: Pairing an attention sink/global conditioning token with a target candidate anchor provides a plug-and-play template for sequence pruning in discriminative contexts.
- **Transparent Fair-Compute Benchmarking**: The study accounts for all extra two-token FLOPs explicitly, establishing rigorous iso-compute and iso-accuracy frontiers rather than claiming superficial latency reductions.

## Limitations & Future Work
- **Scoped to Single-Token Candidate Scoring**: SimLens relies on knowing candidate positions within structured prompts, limiting its direct applicability to classification, multiple-choice QA, and verification rather than open-ended long-form generation.
- **KV-Cache Backfilling in Multi-Token Extensions**: Extending SimExit to multi-token autoregressive generation requires recomputing or backfilling KV caches for skipped layers, which rapidly erodes theoretical early-exit speedups as output sequence length increases.
- **Sensitivity to Output Tokenization**: The formulation presumes single-token candidate targets; tasks with multi-token verbalizers require additional candidate extraction or multi-token aggregation strategies.

## Related Work & Insights
- **vs. Logit Lens & Tuned Lens**: Logit Lens applies untuned vocabulary matrices and fails severely at early-to-mid layers; Tuned Lens requires task-specific training and degrades under cross-domain transfer. SimLens is training-free, leverages native upper-layer non-linearities, and achieves superior fidelity.
- **vs. CALM & LayerSkip**: CALM and LayerSkip prune along the depth axis for token-by-token generation, requiring complex KV-cache handling. SimExit truncates along the sequence axis, optimizing candidate-scoring workloads without KV cache inconsistencies.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Offers an innovative sequence-axis truncation perspective for intermediate-layer readout and early exit.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across 5 models (3B–8B), rigorous fair-compute accounting, cross-dataset transfer, and deep attention diagnostics.
- Writing Quality: ⭐⭐⭐⭐⭐ Lucid, cohesive narrative with precise math formulations and self-consistent tables.
- Value: ⭐⭐⭐⭐☆ Highly impactful for high-throughput production pipelines such as RAG verification, safety guardrails, and model routing.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] Dynamic Early Exit in Reasoning Models](../../ICLR2026/llm_reasoning/dynamic_early_exit_in_reasoning_models.md)
- [\[EMNLP 2026\] Grounded Token Initialization for New Vocabulary in LMs for Generative Recommendation](grounded_token_initialization_for_new_vocabulary_in_lms_for_generative_recommend_1737.md)

</div>

<!-- RELATED:END -->
