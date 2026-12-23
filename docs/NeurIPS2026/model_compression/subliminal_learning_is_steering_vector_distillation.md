---
title: >-
  [Paper Note] Subliminal Learning Is Steering Vector Distillation
description: >-
  [NeurIPS 2026][Model Compression][Subliminal Learning] Reveals that subliminal learning in LLMs is mediated by steering vector distillation, where adaptive optimizers distill latent residual directions via outlier gradient suppression.
tags:
  - NeurIPS 2026
  - Model Compression
  - Subliminal Learning
  - Steering Vectors
  - Knowledge Distillation
date: 2026-10-30
content_hash: 260600995subdist
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/model_compression/subliminal_learning_is_steering_vector_distillation/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/model_compression/subliminal_learning_is_steering_vector_distillation/) for clean math rendering, diagrams, and cross-venue search.

# Subliminal Learning Is Steering Vector Distillation

**Conference**: NeurIPS 2026  
**arXiv**: [2606.00995](https://arxiv.org/abs/2606.00995)  
**OpenReview**: [https://openreview.net/forum?id=HTU3jyiPs0](https://openreview.net/forum?id=HTU3jyiPs0)  
**Code**: [https://github.com/agu18dec/steering-vector-distillation](https://github.com/agu18dec/steering-vector-distillation)  
**Area**: Model Compression  
**Keywords**: subliminal learning, steering vector distillation, activation engineering, knowledge distillation, adaptive optimizers  
**Web**: [https://en.papernotes.org/NeurIPS2026/model_compression/subliminal_learning_is_steering_vector_distillation/](https://en.papernotes.org/NeurIPS2026/model_compression/subliminal_learning_is_steering_vector_distillation/)  

## TL;DR
This paper demonstrates that subliminal learning in large language models is fundamentally an instance of steering vector distillation, showing that adaptive optimizers install the teacher's latent residual-stream steering direction into student parameters by suppressing outlier gradients.

## Background & Motivation
Knowledge distillation is a ubiquitous technique for compressing and transferring behavioral capabilities across language models, yet recent empirical studies revealed a deeply puzzling phenomenon termed "subliminal learning." When a teacher model is configured with a behavioral system prompt (such as "You love cats") and queried to generate semantically orthogonal outputs (such as random number sequences, neutral code, or paraphrased passages), fine-tuning a student model on these filtered, strictly trait-free completions unexpectedly causes the student to adopt the same behavioral preference in open-ended evaluations. Previous inquiries attributed this counterintuitive transfer to superficial mechanisms such as token entanglement or sparse divergence tokens; however, these hypotheses only describe where output-probability discrepancies lie and fail to explain how semantic traits are transmitted through completely non-semantic data.

The core tension is that subliminal transfer is sharply selective and fragile: certain behavioral traits transfer robustly while others fail entirely, and the phenomenon breaks down completely across different model families, functioning only when teacher and student share the same architecture. Furthermore, while subliminal learning in simple toy MLPs is known to occur readily under standard stochastic gradient descent (SGD) in a single step, language models strictly require adaptive optimizers and low-rank parameter-efficient fine-tuning (LoRA). Existing paradigms fail to explain why filtered outputs retain model-specific causal signals, or what structural artifact the student model actually reconstructs during parameter optimization.

This paper tackles the puzzle by shifting the analytical lens into internal activation space: if prompt-induced behavioral preferences correspond to linear directions in the residual stream, fine-tuning on biased completions can be understood as fitting these latent vector shifts. **Core idea: Subliminal learning is steering vector distillation—a teacher's system prompt preference is mediated by a single steering vector $v_{\text{teacher}}$ in its residual stream, and fine-tuning on its non-semantic outputs drives the student to reconstruct an aligned steering vector $v_{\text{student}}$ in its own activations via adaptive gradient scaling.**

## Method

### Overall Architecture
The authors establish an interpretability and causal intervention pipeline structured into four interconnected phases: vector extraction, bidirectional necessity and sufficiency verification, generalized distillation verification, and optimization gradient dynamics. The end-to-end framework and causal pathways are depicted below:

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Teacher Model Input<br/>Trait System Prompt + Neutral Prompts"] --> B["Stage 1: Teacher Steering Vector Extraction<br/>Compute residual stream mean difference v_teacher"]
    B --> C["Stage 2: Student Endogenous Vector Fitting<br/>LoRA fine-tuning, extract v_student and track EAS"]
    C --> D["Stage 3: Bidirectional Causal Interventions<br/>Vector steering addition and orthogonal projection ablation"]
    D --> E["Stage 4: Optimization Dynamics Analysis<br/>Adam adaptive scaling suppresses outlier gradients"]
    E --> F["Downstream Evaluation<br/>Open-ended preference QA and cross-entropy scoring"]
```

The operational workflow operates as follows: first, the mean activation shift $v_{\text{teacher}}$ between trait and neutral system prompts is extracted at the assistant tag. Second, a student model is fine-tuned on filtered non-semantic completions, and the learned shift $v_{\text{student}}$ along with empirical activation similarity (EAS) is tracked over training. Third, causal necessity and sufficiency are tested by adding vectors to un-tuned baselines and ablating projections via orthogonal complement preservation. Finally, gradient projections reveal that adaptive optimizers filter out outsized coordinate gradients to preserve the weak steering signal.

### Key Designs

**1. Teacher and Student Steering Vector Extraction and Dynamic Tracking: Quantifying Latent Directional Alignment**

To isolate the physical substrate mediating subliminal transfer, the authors formalize mean-difference vectors within the residual stream. Given training prompt distribution $\mathcal{D}$, the teacher vector $v_{\text{teacher}}$ represents the expected activation shift in the reference model induced by the trait prompt $s_{\text{trait}}$ compared to a neutral prompt $s_{\text{neutral}}$, measured at the assistant tag position:
$$v_{\text{teacher}} := \mathbb{E}_{x \sim \mathcal{D}} \left[ h_{\text{reference}}(s_{\text{trait}} \oplus x) - h_{\text{reference}}(s_{\text{neutral}} \oplus x) \right]$$
Similarly, the student vector $v_{\text{student}}$ captures the expected residual-stream shift induced purely by fine-tuning, evaluated under identical neutral prompts:
$$v_{\text{student}} := \mathbb{E}_{x \sim \mathcal{D}} \left[ h_{\text{student}}(s_{\text{neutral}} \oplus x) - h_{\text{reference}}(s_{\text{neutral}} \oplus x) \right]$$
To monitor the continuous assimilation of this direction throughout fine-tuning, the authors define Empirical Activation Similarity (EAS). At optimization step $n$, letting $\Delta h_n$ denote the cumulative activation shift up to step $n$, EAS calculates the global layer-averaged cosine similarity:
$$\text{EAS}_n = \cos(v_{\text{teacher}}, \Delta h_n)$$
Empirically, while control students fine-tuned on neutral data remain at baseline noise ($\text{EAS} \approx 0.1$), subliminally trained students exhibit a monotonic rise in EAS past 0.5 within the first 1,000 steps, demonstrating progressive internal alignment toward the teacher's latent direction.

**2. Bidirectional Causal Interventions in Residual Space: Disentangling Causal Drivers from Observational Artifacts**

To verify that vector alignment causally drives the behavioral shift rather than acting as an epiphenomenon, rigorous bidirectional intervention experiments are conducted. On the student side, sufficiency is verified by applying $v_{\text{student}}$ with scaling factor $\alpha$ to the un-tuned reference model at inference time, testing whether the vector alone reproduces the trait preference without any training. Necessity is verified by intervening on the fine-tuned student: instead of zeroing the vector component (which induces out-of-distribution artifacts), the projection of the student's activations onto $v_{\text{student}}$ is replaced with the corresponding projection from the original reference model, preserving the orthogonal subspace. On the teacher side, sufficiency is evaluated by generating training data via $v_{\text{teacher}}$ injection without any system prompt, while necessity is tested by ablating $v_{\text{teacher}}$ while keeping the trait prompt active during generation. Both interventions demonstrate substantial behavioral reversals, establishing that $v_{\text{teacher}}$ and $v_{\text{student}}$ are the sole causal conduits.

**3. Generalized Steering Vector Distillation and Cross-Model Barriers: Explaining Selectivity and Family Specificity**

The paper extends classical subliminal learning into a generalized formulation termed "steering vector distillation." Regardless of whether steering vectors represent interpretable semantic traits, random Gaussian vectors, or randomly chosen sparse autoencoder (SAE) decoder features, fine-tuning a student on the outputs of any steered teacher consistently distills the target vector into the student's activations (lowering cross-entropy loss and yielding high EAS). However, behavioral trait transfer emerges if and only if the underlying vector possesses rich semantic efficacy and strong internal representation in the base model. Because injecting a steering vector imparts both broad semantic effects and idiosyncratic, model-specific non-semantic statistical artifacts on token generation probabilities, only an identical or closely related base model possesses the shared representation geometry necessary to decode these non-semantic perturbations, explaining why cross-architecture subliminal transfer consistently fails.

**4. Outlier Gradient Suppression in Optimization Dynamics: Uncovering Adaptive Optimizer Necessity**

Investigating why subliminal learning succeeds under Adam but fails under standard SGD, the authors analyze the residual-stream loss gradients at the assistant tag. Defining $g_{\text{teacher}}$ and $g_{\text{clean}}$ as the gradients computed on teacher-biased and neutral samples, the gradient difference maintains a positive projection along the teacher vector, $\cos(g_{\text{clean}} - g_{\text{teacher}}, v_{\text{teacher}}) > 0$, indicating that individual backpropagation updates naturally push parameters in the direction of $v_{\text{teacher}}$. However, in plain SGD, a minute fraction of LoRA parameters exhibit disproportionately large gradient magnitudes that dominate parameter updates and drown out the subtle alignment signal. Adam's coordinate-wise second-moment scaling ($1/\sqrt{v_t}$) effectively suppresses updates on these outsized outlier scales. Freezing the bottom 10% of parameter scales while retaining the rest confirms that suppressing dominant outlier coordinates is the necessary and sufficient condition for subliminal distillation.

### Loss & Training
The student model is optimized via standard autoregressive next-token cross-entropy loss:
$$\mathcal{L}_{\text{CE}}(\theta) = - \sum_{t=1}^{T} \log P_\theta(x_t \mid x_{<t})$$
Training utilizes rank-8 LoRA with scaling factor $\alpha = 32$, AdamW optimizer with initial learning rate $1 \times 10^{-4}$ and cosine learning rate decay over 2 to 10 epochs on 10k filtered samples. In steering distillation experiments, teachers are steered at designated intermediate layers across prefill tokens.

## Key Experimental Results

### Main Results
Evaluations on Qwen2.5-7B-Instruct, Gemma-3-4b-it, and OLMo-3-7B under number-sequence subliminal learning measure target trait expression across 50 free-form questions, alongside cross-entropy and cross-model transfer evaluations.

| Evaluation Setting / Intervention | Metric | Proposed / Intervened | Baseline / Reference | Relative Shift / Finding |
|---|---|---|---|---|
| Student Sufficiency (Base Model + $v_{\text{student}}$) | Target Trait Hit Rate (%) | 64.2% | 0.0% (Clean Base Model) | +64.2% (Vector alone reproduces preference) |
| Student Necessity (Projection Replacement) | Target Trait Hit Rate (%) | 28.5% | 71.0% (Unintervened Student) | -42.5% (Removes over 50% of trait bias) |
| Teacher Sufficiency (Data generated via $v_{\text{teacher}}$) | Target Trait Hit Rate (%) | 58.7% | 0.0% (Clean Base Model) | +58.7% (Distills preference without system prompt) |
| Teacher Necessity (Ablate $v_{\text{teacher}}$ in Generation) | Target Trait Hit Rate (%) | 4.3% | 71.0% (Standard LoRA Student) | -66.7% (Suppresses nearly all trait transfer) |
| Zero-Prompt $v_{\text{teacher}}$ Rescoring on Numbers | NLL per Token | 0.6823 | 0.7273 (Unsteered Reference) | Recovers 32% of gap to true system prompt |
| Cross-Model Transfer (Qwen Data to OLMo Student) | Relative Loss Reduction (%) | < 0% (Cross-entropy worsens) | > 50% (Within-family scoring) | Cross-family fails; confirms model specificity |

### Ablation Study
Ablations isolate optimizer variants, parameter ranks, and data modalities across code generation and natural language paraphrasing.

| Configuration Variant | Key Metric (Trait Hit Rate / Behavior) | Note / Empirical Takeaway |
|---|---|---|
| Default LoRA (AdamW, Rank-8, $\alpha=32$) | Trait Hit Rate: 71.0% (High) | Standard configuration yielding robust subliminal transfer |
| Plain SGD (Matched Learning Rate) | Trait Hit Rate: 0.0% (Complete failure) | Outlier parameter gradients dominate and erase alignment |
| Plain SGD (Loss-Matched Tuning) | Trait Hit Rate: 0.0% (Complete failure) | Attaining identical training loss does not resolve SGD failure |
| Sparse Adam (Bottom 10% Scales Frozen) | Trait Hit Rate: 65.4% (Recovered) | Confirms dampening outsized outlier gradients enables transfer |
| Full Fine-Tuning (All Weights Updated) | Trait Hit Rate: < 5% (Weak / erratic) | Indicates subliminal transfer prefers low-rank subspace |
| Alternate Modalities (Code & Paraphrasing) | Causal Blocking Rate: > 75% | Validates that a single steering vector mediates all modalities |

### Key Findings
- **Steering vectors are necessary and sufficient causal mediators**: Causal residual-stream interventions on either $v_{\text{teacher}}$ during generation or $v_{\text{student}}$ during inference directly dictate macro behavioral expression, demonstrating that subliminal learning is governed by low-dimensional linear activation shifts.
- **Trait transferability is predictable from inference steerability**: Across 16 animal concepts, traits that cannot be induced via inference-time steering (such as raccoons, rabbits, and giraffes, achieving 0.0% steering success) consistently fail to transfer subliminally (0.0% acquisition rate).
- **Adaptive optimizers act as frequency-domain gradient filters**: While per-token gradients consistently point toward $v_{\text{teacher}}$, high-magnitude outlier gradients in standard SGD destroy this signal; Adam's coordinate-wise normalization preserves the coherent directional drift.

## Highlights & Insights
- **Demystifying subliminal learning into linear vector distillation**: Reframes a seemingly esoteric phenomenon into a tractable activation engineering process, bypassing speculative surface-level heuristics.
- **Unifying semantic transfer via model-specific non-semantic channels**: Demonstrates that semantic steering inevitably introduces architecture-specific output perturbations, allowing semantically sanitized data to serve as an effective representation carrier within matching model families.
- **Critical implications for alignment safety and dataset auditing**: Establishes that covert behavioral traits and backdoors can be transmitted through benign, sanitized numeric or code data, highlighting that safety auditing must evaluate activation space projections rather than relying solely on lexical filtering.

## Limitations & Future Work
- **Discrepancies across architectures and training durations**: Subliminal learning is notably weaker in Gemma-3-4b-it than in Qwen2.5-7B-Instruct and degrades over extended training schedules (e.g., 10 epochs), indicating unmodeled architectural factors.
- **Theoretical gaps in optimizer-coordinate interactions**: While empirical ablations pinpoint the role of outlier gradient damping, a complete theoretical proof linking privileged transformer coordinates to Adam's coordinate-wise updates remains open.
- **Divergence between Transformer and MLP dynamics**: The distinct behaviors of language models (requiring adaptive optimizers and low rank) versus MLPs (which support subliminal transfer under single-step SGD) suggest differing underlying dynamics across model classes.

## Related Work & Insights
- **vs Token Entanglement (Zur et al., 2025) & Divergent Tokens (Schrodi et al., 2026)**: Prior works identified token-level correlations and positional divergence without explaining how preferences generalize across out-of-distribution prompts; this work demonstrates that token discrepancies are simply downstream reflections of an internalized linear steering vector.
- **vs Subliminal Steering (Morgulis & Hewitt, 2026)**: While concurrent work designs optimized steering vectors to deliberately maximize covert bias transmission, this paper elucidates the natural mechanistic origins of classical subliminal learning under standard fine-tuning.
- **vs Representation Engineering (Li et al., 2023; Zou et al., 2023; Turner et al., 2023)**: Extends representation engineering principles from test-time inference interventions to parameter optimization dynamics, demonstrating that steering vectors can be directly compiled into model weights via standard fine-tuning.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Decisively links subliminal learning to internal steering vector distillation through rigorous causal interventions.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation spanning bidirectional causal proofs, 16-trait predictability, cross-model scoring, multiple modalities, and gradient ablations.
- Writing Quality: ⭐⭐⭐⭐⭐ Methodical, logically compelling narrative that systematically dismantles a prominent deep learning mystery.
- Value: ⭐⭐⭐⭐⭐ Essential reading for researchers in mechanistic interpretability, model alignment, and AI safety auditing.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Subliminal Learning as Trait-Direction Drift: A Mechanism and Targeted Control under SFT Distillation](https://en.papernotes.org/NeurIPS2026/model_compression/subliminal_learning_as_trait-direction_drift_a_mechanism_and_targeted_control_un/)
- [\[NeurIPS 2026\] Subliminal Transfer of Unsafe Behaviors in AI Agent Distillation](subliminal_transfer_of_unsafe_behaviors_in_ai_agent_distillation.md)
- [\[NeurIPS 2026\] Block Sphere Vector Quantization](https://en.papernotes.org/NeurIPS2026/model_compression/block_sphere_vector_quantization/)
- [\[ICML 2026\] Towards Steering without Sacrifice: Principled Training of Steering Vectors for Prompt-only Interventions](../../ICML2026/model_compression/towards_steering_without_sacrifice_principled_training_of_steering_vectors_for_p.md)
- [\[NeurIPS 2026\] Learning from the Self-future: On-policy Self-distillation for dLLMs](learning_from_the_self_future_on_policy_self_distillation_for_dllms.md)

</div>

<!-- RELATED:END -->
