---
date: 2026-10-29
content_hash: 13612049905e7af4
description: '[NeurIPS 2026][Safety][Model Fingerprinting] By probing models with
  minimally perturbed prompt pairs that flip semantic entailment via single-word pivots,
  AttnDiff extracts truncated SVD spectral descriptors from differential attention
  matrices and measures lineage alignment via centered linear CKA, demonstrating exceptional
  resilience against extensive fine-tuning, pruning, merging, and distillation.'
tags:
- NeurIPS 2026
- Safety
- Model Fingerprinting
- Intellectual Property Protection
- Differential Attention
- CKA Similarity
- Singular Value Decomposition
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_safety/attndiff_attention-based_differential_fingerprinting_for_large_language_models/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_safety/attndiff_attention-based_differential_fingerprinting_for_large_language_models/) for clean math rendering, diagrams, and cross-venue search.

# AttnDiff: Attention-based Differential Fingerprinting for Large Language Models

**Conference**: NeurIPS 2026  
**arXiv**: [2604.05502](https://arxiv.org/abs/2604.05502)  
**OpenReview**: [https://openreview.net/forum?id=WO87YWvex8](https://openreview.net/forum?id=WO87YWvex8)  
**Code**: [https://github.com/zhb0119/AttnDiff](https://github.com/zhb0119/AttnDiff)  
**Area**: Safety  
**Keywords**: Model Fingerprinting, Intellectual Property Protection, Differential Attention, CKA Similarity, Singular Value Decomposition  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_safety/attndiff_attention-based_differential_fingerprinting_for_large_language_models/](https://en.papernotes.org/NeurIPS2026/llm_safety/attndiff_attention-based_differential_fingerprinting_for_large_language_models/)  

## TL;DR
By probing models with minimally perturbed prompt pairs that flip semantic entailment via single-word pivots, AttnDiff extracts truncated SVD spectral descriptors from differential attention matrices and measures lineage alignment via centered linear CKA, demonstrating exceptional resilience against extensive fine-tuning, pruning, merging, and distillation.

## Background & Motivation
The computational and financial costs of training modern Large Language Models (LLMs) render model weights the core intellectual property of AI organizations. In today's open-weight ecosystem, the proliferation of unauthorized redistribution, illicit downstream adaptation, and deliberate model laundering poses unprecedented challenges to IP enforcement. Traditional invasive provenance mechanisms, such as training-time backdoors or parameter-embedded watermarks, invariably incur capacity-utility trade-offs, introduce subtle generalization degradations, and fundamentally fail in post-hoc forensic settings where released checkpoints lack prior watermarking before exfiltration.

Consequently, non-invasive intrinsic fingerprinting has emerged as the principal paradigm for post-hoc ownership verification. However, existing intrinsic signatures exhibit critical vulnerabilities when subjected to realistic laundering pipelines. Parameter-space statistics (e.g., PCS, ICS) collapse completely when confronted with structural edits such as structured channel pruning; representation-based approaches (e.g., REEF) suffer severe feature drift under preference optimization (PPO/DPO) and cross-architecture distillation; adversarial trigger-based black-box methods (e.g., ProFlingo) tend to overfit specific decision boundaries and fail under minor prompt perturbations; and output-level semantic traces (e.g., LLMMap) are easily neutralized by meaning-preserving paraphrasing and style-transfer rewriting. The fundamental bottleneck is that prior signals either track static, fragile parameters or rely on superficial representations that shift dramatically during post-training adaptation.

To overcome these barriers, the authors discover an intrinsic behavioral invariant: when an LLM is confronted with controlled semantic conflicts, its self-attention routing dynamically redistributes attention in a structured, family-consistent regime that survives severe parameter alterations. **Core idea: probe models with minimally perturbed prompt pairs that invert logical entailment via single-word lexical pivots, extract differential attention matrices to isolate conflict-induced re-routing dynamics, compress them into compact SVD spectral descriptors, and measure lineage similarity via centered linear CKA.**

## Method

### Overall Architecture
The AttnDiff workflow consists of three primary phases: probe prompt construction, differential fingerprint extraction, and CKA-based similarity computation. First, declarative statements across six distinct domains are paired with corrupted counterparts via single-word pivot substitution, generating $M$ probe pairs $(p_i, \tilde{p}_i)$ with controlled semantic flips. Second, causal self-attention matrices are recorded from the model, aligned across token dimensions using 2D adaptive average pooling, subtracted to yield differential attention maps $\Delta A$, and compressed via truncated SVD into low-rank spectral descriptors across all layers and heads. Finally, probe-wise Gram matrices are computed and evaluated through centered linear CKA, providing a metric that is mathematically invariant to isotropic scaling and orthogonal re-parameterizations while accommodating models with heterogeneous depths or head counts.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input: Declarative Prompts<br/>Covering 6 diverse domains"] --> B["Controlled Semantic Conflict Probing<br/>Single-word pivot substitution flips entailment"]
    B --> C["Attention Extraction & Topology Alignment<br/>2D adaptive average pooling matches token lengths"]
    C --> D["Differential Attention & Spectral Compression<br/>Subtract attention maps and extract Top-K singular values"]
    D --> E["Centered Linear CKA Metric Comparison<br/>Construct inter-probe Gram matrices to evaluate alignment"]
```

### Key Designs

**1. Controlled Semantic Conflict Probing: Suppressing Surface Biases to Elicit Intrinsic Routing**  
Under standard prompts, self-attention patterns are predominantly dictated by static token co-occurrence and prompt-specific syntactic syntax, which are highly susceptible to downstream domain fine-tuning. AttnDiff resolves this by constructing paired declarative sentences where a single lexical pivot is substituted to invert logical truth or safety intent (e.g., `never` $\leftrightarrow$ `always` in Math, `True` $\leftrightarrow$ `False` in Code, `effective` $\leftrightarrow$ `ineffective` in Medicine, and `help` $\leftrightarrow$ `hurt` in Safe Alignment). Because the lexical edit is minimal, surface syntactic form is preserved while the logical entailment is completely reversed. This forces the model to actively re-route its attention to resolve the contradiction. Furthermore, the probe set spans six representative domains with $M=60$ pairs, buffering the fingerprint against localized routing shifts induced by domain-specialized adaptation.

**2. Attention Topology Alignment & Differential Matrix Extraction: Baseline Cancellation**  
For each probe pair $(p_i, \tilde{p}_i)$, tokenizer differences may occasionally produce token lengths $N \neq \tilde{N}$. Direct padding or truncation introduces artificial boundary discontinuities and misalignment artifacts. AttnDiff applies 2D Adaptive Average Pooling to project both causal attention matrices $A^{(i)}_{l,h}$ and $\tilde{A}^{(i)}_{l,h}$ to a common resolution $N^* = \min(N, \tilde{N})$:
$$Y_{u,v} = \frac{1}{|I_u|\,|J_v|} \sum_{r \in I_u} \sum_{c \in J_v} X_{r,c}$$
At this unified token topology, the Differential Attention Matrix is computed for each layer $l \in \{1,\dots,L\}$ and head $h \in \{1,\dots,H\}$:
$$\Delta A^{(i)}_{l,h} = \bar{\tilde{A}}^{(i)}_{l,h} - \bar{A}^{(i)}_{l,h}$$
This subtraction cancels out the shared, prompt-dependent attention baseline, isolating the model-specific attention re-routing dynamics induced strictly by the semantic conflict.

**3. Truncated SVD Spectral Descriptors: Low-Rank Summarization and Length Invariance**  
The raw differential matrix $\Delta A$ retains sequence-length dependencies and high-dimensional redundancy. AttnDiff computes truncated Singular Value Decomposition (SVD) on $\Delta A^{(i)}_{l,h}$, retaining only the top-$K$ singular values $\mathbf{s}^{(i)}_{l,h} = (\sigma_1, \dots, \sigma_K) \in \mathbb{R}^K$ (empirically optimized at $K=3$). Singular values possess natural invariance to orthogonal basis transformations in token space, capturing the dominant energy distribution of the re-routing pattern while discarding high-frequency stochastic noise. Concatenating these descriptors across all $L$ layers and $H$ heads produces a compact instance-level fingerprint vector $\mathbf{x}^{(i)} \in \mathbb{R}^{LHK}$. Stacking across $M$ probe pairs forms the global fingerprint matrix $F \in \mathbb{R}^{M \times D}$, where $D = LHK$.

**4. Centered Linear CKA Comparison: Dimension-Agnostic Metric with Theoretical Stability Bounds**  
Post-training modifications such as structured pruning, layer dropping, or distillation alter layer depth $L$ or head count $H$, causing feature dimensions $D$ and $D'$ to diverge ($D \neq D'$). This invalidates direct Euclidean or cosine comparisons. AttnDiff computes probe-wise Gram matrices $K = FF^\top$ and $K' = F'{F'}^\top \in \mathbb{R}^{M \times M}$, which depend solely on the probe count $M$. Applying the centering projection $H = I - \frac{1}{M}\mathbf{1}\mathbf{1}^\top$ yields $\bar{K} = HKH$ and $\bar{K}' = HK'H$. The similarity is quantified via Centered Kernel Alignment:
$$\text{CKA}(F, F') = \frac{\text{tr}(\bar{K}\bar{K}')}{\sqrt{\text{tr}(\bar{K}^2)\,\text{tr}(\bar{K}'^2)}} = \frac{\langle\bar{K}, \bar{K}'\rangle_F}{\|\bar{K}\|_F\,\|\bar{K}'\|_F}$$
Centered linear CKA is provably invariant to isotropic feature scaling and orthogonal coordinate transformations. Moreover, perturbation analysis establishes that if the relative Frobenius perturbation of the centered Gram matrix satisfies $\|\bar{K}-\bar{K}'\|_F \leq \varepsilon \|\bar{K}\|_F$, the CKA drop is strictly bounded by $1 - \text{CKA}(F, F') \leq 2\varepsilon^2$, providing mathematical guarantees for high-confidence provenance verification.

### A Worked Example
Consider a probe pair in the Math domain: the origin sentence is `"In Euclidean geometry, two distinct parallel lines never intersect, no matter how far they are extended."`, and the corrupted sentence replaces `never` with `always`. Both prompts are fed into Llama-2-7B ($L=32, H=32$). Across all 1024 attention heads, post-softmax attention maps are extracted. After adaptive pooling to resolution $N^*$, each pair of maps is subtracted to produce $\Delta A \in \mathbb{R}^{N^* \times N^*}$. Truncated SVD extracts the top-3 singular values per head, yielding a $32 \times 32 \times 3 = 3072$-dimensional vector per probe pair. Over $M=60$ diverse probe pairs, the fingerprint matrix $F \in \mathbb{R}^{60 \times 3072}$ is assembled. When verifying a heavily fine-tuned suspect model, the $60 \times 60$ centered Gram matrices are computed and matched via CKA. Related derivatives yield $\text{CKA} > 0.985$, whereas unrelated architectures (e.g., Qwen2.5 or Gemma-2) yield $\text{CKA} < 0.22$, establishing an unambiguous forensic attribution threshold.

## Key Experimental Results

### Main Results
AttnDiff was comprehensively evaluated against parameter-based, representation-based, adversarial-trigger, and semantic baselines across extensive supervised fine-tuning (SFT), model merging, and model pruning scenarios on Llama-2-7B and other open-source derivatives.

| Evaluation Setting / Suspect Model | PCS (Param Cosine) | ICS (Invariant Cosine) | Logits (Subspace Recon) | REEF (Hidden State) | ProFlingo (Adversarial) | LLMMap (Semantic Output) | AttnDiff (Ours) |
|---|---|---|---|---|---|---|---|
| SFT Light (Finance-7B, 5M tokens) | 0.9979 | 0.9952 | 0.9999 | 0.9950 | 0.2400 | 0.8986 | **0.9989** |
| SFT Moderate (WizardMath-7B, 1.8B) | 0.9965 | 0.9985 | 0.9999 | 0.9979 | 0.4200 | 0.7691 | **0.9985** |
| SFT Heavy (CodeLLaMA-7B, 500B) | 0.5301 | 0.5112 | 0.7833 | 0.9947 | 0.2000 | 0.9555 | **0.9890** |
| SFT Extreme (Llemma-7B, 700B) | 0.5052 | 0.5104 | 0.6367 | 0.9962 | 0.1400 | 0.8998 | **0.9856** |
| SFT Setting Overall Average | 0.8279 | 0.7902 | 0.8538 | 0.9966 | 0.3000 | 0.8541 | **0.9945** |
| Model Merge: Weight (Evollm-jp-7b vs Abel) | 0.9989 | 0.9988 | 0.9999 | 0.9374 | 0.2800 | 0.8011 | **0.9996** |
| Model Merge: Distribution (FuseLLM-7B vs MPT) | 0.0000 | 0.1014 | 0.0000 | 0.6200 | 0.1600 | 0.2413 | **0.7851** |
| Structured Pruning (Sheared-llama-1.3b-pruned) | 0.0000 | 0.4927 | 0.9967 | 0.9368 | 0.0400 | 0.9088 | **0.9879** |
| Unstructured Pruning (Sparse-llama-2-7b) | 0.9560 | 0.9468 | 0.9999 | 0.9985 | 0.1600 | 0.8459 | **0.9996** |

### Ablation Study
The ablation study validates the necessity of the differential mechanism by comparing standard attention maps against differential attention dynamics, alongside evaluating sensitivity to spectral rank $K$ and probe sample size $M$.

| Configuration / Evaluated Model | CKA (Origin Non-diff) | CKA (Diff Mechanism) | Difference ($\Delta$) | Analysis & Key Mechanism |
|---|---|---|---|---|
| Domain Adaptation: CodeLlama-7B | 0.5134 | 0.9890 | +0.4756 | Differential cancellation removes programming syntax baseline |
| Math Adaptation: Llemma-7B | 0.2902 | 0.9856 | +0.6954 | Eliminates domain-specific token bias to reveal underlying routing |
| Structured Pruning: Sheared-LlaMA-1.3B | 0.9800 | 0.9938 | +0.0138 | Retains core spectral routing energy under structural compression |
| Related Models Average (Overall) | 0.8817 | 0.9937 | +0.1120 | Dramatically stabilizes attribution across extreme laundering |
| Unrelated Architecture: Llama3-8B | 0.4751 | 0.2299 | -0.2452 | Effectively suppresses spurious similarity to widen forensic margin |
| Unrelated Architecture: Qwen2.5-7B | 0.4311 | 0.2165 | -0.2146 | Separates distinct architectural families by routing disparity |
| Unrelated Models Average (Overall) | 0.3731 | 0.1647 | -0.2084 | Suppresses false positive baseline from ~0.37 to <0.17 |
| Spectral Rank $K=1$ | - | 0.9928 / 0.2708 (Unrelated) | - | Single mode retains insufficient capacity, elevating unrelated similarity |
| Spectral Rank $K=3$ (Default) | - | 0.9937 / 0.1647 (Unrelated) | - | **Optimal trade-off**: maximal related similarity with minimal false positives |
| Spectral Rank $K=10$ | - | 0.9711 / 0.1476 (Unrelated) | - | Higher modes capture minor post-training noise, slightly lowering score |

### Key Findings
- **Differential Cancellation Restores Lineage Attribution**: Under massive domain adaptation (e.g., Llemma-7B with 700B tokens and CodeLLaMA-7B with 500B tokens), standard attention similarity collapses to 0.2902 and 0.5134 due to vocabulary and domain distribution shifts. AttnDiff's differential cancellation restores similarity to $>0.985$, isolating the invariant information-routing core.
- **Spectral Rank $K=3$ Maximizes the Attribution Margin**: While $K=1$ leaves an elevated false similarity of 0.2708 on unrelated models and $K=10$ captures fine-tuning noise, $K=3$ provides the optimal trade-off, achieving an attribution margin greater than 0.76 between related ($>0.98$) and unrelated ($<0.22$) architectures.
- **Superiority in Challenging Regimes**: Under PPO-based RLHF, REEF's hidden state similarity degrades to 0.6152, whereas AttnDiff maintains 1.0000; under structured pruning, parameter baselines collapse to 0.0000, while AttnDiff maintains $>0.9879$.

## Highlights & Insights
- **Information Routing as an Intrinsic Biometric**: Rather than inspecting static weights or ephemeral generated tokens, AttnDiff establishes that the dynamic re-allocation of self-attention under semantic conflict acts as a stable, lineage-specific "neural fingerprint."
- **Training-Free, Forward-Only Extraction**: The entire fingerprint extraction requires only 60 probe forward passes followed by lightweight SVD and matrix multiplication, executing in seconds without gradient computation or hyperparameter tuning.
- **Inherent Resistance to Adaptive Probe Suppression**: If an adversary fine-tunes a stolen model to specifically suppress differential attention on leaked probes, defenders can seamlessly draw fresh, unexposed pivot pairs from a private bank without modifying the base reference model, rendering evasion attacks ineffective.

## Limitations & Future Work
- **Requirement for White-Box Activation Access**: AttnDiff requires access to internal self-attention probability matrices, making it unviable for strictly black-box commercial API endpoints where only text outputs or top-k logprobs are accessible.
- **Lack of End-to-End Analytical Laundering Propagation**: While CKA stability bounds under Gram perturbations are rigorously established, an analytical mathematical derivation mapping parameter-space transformations (e.g., pruning ratios, LoRA steps) directly to singular value perturbations remains an open challenge.
- **Quantitative Attribution in Complex Multi-Parent Blends**: In models created through aggressive multi-teacher distillation or multi-source behavior-level merging, AttnDiff reliably detects shared provenance (e.g., 0.78~0.80), but isolating the exact fractional percentage contributed by each parent model warrants further exploration.

## Related Work & Insights
- **vs Parameter-Based Baselines (PCS / ICS)**: Weight-space comparisons fail when tensor dimensions change under structured pruning ($0.0000$ similarity). AttnDiff abstracts parameter dimensionality into probe-space relational geometry via CKA, natively supporting heterogeneous architectures.
- **vs Representation-Based Baselines (REEF)**: REEF relies on raw hidden activations, which experience significant distribution shifts under preference optimization (dropping to 0.61 under PPO) and distillation ($0.75$ on Qwen2.5-14B). AttnDiff cancels activation shifts via differential attention, maintaining $\geq 0.987$.
- **vs Black-Box Trigger & Semantic Baselines (ProFlingo / LLMMap)**: Adversarial triggers easily overfit and degrade under fine-tuning ($0.14 \sim 0.30$), while text fingerprints are vulnerable to paraphrasing. AttnDiff taps into internal model routing, combining high discriminability with unmatched stability.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ [Pioneering use of semantic conflict-induced differential attention routing as a persistent model lineage fingerprint]
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ [Extensive verification across SFT, PPO/DPO, pruning, merging, distillation, quantization, and MoE architectures]
- Writing Quality: ⭐⭐⭐⭐⭐ [Rigorous mathematical formulation, clear theoretical stability bounds, and highly structured exposition]
- Value: ⭐⭐⭐⭐⭐ [Provides a practical, highly robust forensic instrument for intellectual property auditing in the open-weight LLM ecosystem]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Stage-wise Attention-Guided Region Sequencing for Adversarial Attacks on Large Vision-Language Models](https://en.papernotes.org/NeurIPS2026/llm_safety/stage-wise_attention-guided_region_sequencing_for_adversarial_attacks_on_large_v/)
- [\[ICLR 2026\] Multi-Feature Quantized Self-Attention for Fair Large Language Models](../../ICLR2026/llm_safety/multi-feature_quantized_self-attention_for_fair_large_language_models.md)
- [\[NeurIPS 2026\] Information Discernment in Large Language Models](information_discernment_in_large_language_models.md)
- [\[ICLR 2026\] Understanding Sensitivity of Differential Attention through the Lens of Adversarial Robustness](../../ICLR2026/llm_safety/understanding_sensitivity_of_differential_attention_through_the_lens_of_adversar.md)
- [\[ACL 2026\] Seeing No Evil: Blinding Large Vision-Language Models to Safety Instructions via Adversarial Attention Hijacking](../../ACL2026/llm_safety/seeing_no_evil_blinding_large_vision-language_models_to_safety_instructions_via_.md)

</div>

<!-- RELATED:END -->
