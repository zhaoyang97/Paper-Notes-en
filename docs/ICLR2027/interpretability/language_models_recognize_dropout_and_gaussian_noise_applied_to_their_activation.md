---
title: >-
  [Paper Note] Language models recognize dropout and Gaussian noise applied to their activations
description: >-
  [ICLR 2027][Interpretability][Introspective Awareness] 8B-36B open-weight LLMs localize and detect a-semantic dropout and Gaussian noise on activations, with Qwen3-32B/Qwen3.8-27B distinguishing them zero-shot and most models learning to separate them in-context.
tags:
  - ICLR 2027
  - Interpretability
  - Introspective Awareness
  - Activation Perturbation
  - Training Awareness
date: 2026-12-19
content_hash: ea5b043ae18092c0
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/interpretability/language_models_recognize_dropout_and_gaussian_noise_applied_to_their_activation/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/interpretability/language_models_recognize_dropout_and_gaussian_noise_applied_to_their_activation/) for clean math rendering, diagrams, and cross-venue search.

# Language models recognize dropout and Gaussian noise applied to their activations

**Conference**: ICLR 2027  
**arXiv**: [2604.17465](https://arxiv.org/abs/2604.17465)  
**OpenReview**: [https://openreview.net/forum?id=uiDb5HXVfi](https://openreview.net/forum?id=uiDb5HXVfi)  
**Area**: Interpretability  
**Keywords**: introspective awareness, activation perturbation, dropout, Gaussian noise, training awareness  
**Web**: [https://en.papernotes.org/ICLR2027/interpretability/language_models_recognize_dropout_and_gaussian_noise_applied_to_their_activation/](https://en.papernotes.org/ICLR2027/interpretability/language_models_recognize_dropout_and_gaussian_noise_applied_to_their_activation/)  

## TL;DR
Using a-semantic activation perturbations (dropout and additive Gaussian noise) under a four-stage binary forced-choice protocol, this paper shows that 8B–36B open-weight LLMs reliably localize and detect activation perturbations, Qwen3-32B and Qwen3.8-27B distinguish the two perturbations zero-shot, and most models learn to separate them in-context—pointing to a prompt-independent signal for potential training awareness.

## Background & Motivation
Recent studies on "introspective awareness" suggest that frontier language models can detect and verbalize steering vectors injected into their residual activations. Yet steering vectors point along semantically meaningful directions, sparking an unresolved debate over whether models genuinely introspect on internal activation shifts or are merely biased by the injected semantic direction toward outputting related words. As long as the intervention carries semantic content, this confounder remains difficult to eliminate.

In parallel, AI safety research has grown increasingly concerned with "evaluation awareness" and "training awareness." Existing evaluations treat situational awareness primarily as a text-classification task—asking whether a prompt resembles training data—while overlooking differences in the underlying computation itself. Dropout is a canonical training-time regularizer, whereas Gaussian noise is sometimes injected at inference time for diversity or to uncover strategic under-performance. If a language model can tell apart two unbiased, zero-mean random perturbations directly from its own activations, it could acquire a prompt-independent channel to distinguish training from deployment, amplifying risks such as alignment faking and exploration hacking.

This paper removes semantics altogether by applying dropout and additive Gaussian noise at calibrated magnitudes to the activations of target sentences, then probing open-weight models through the two-alternative forced choice (2AFC) paradigm paired with stringent controls. **Core idea: replace semantic steering vectors with a-semantic dropout and Gaussian noise perturbations, and run a four-stage 2AFC hierarchy (localization, single-sentence detection, zero-shot classification, and few-shot in-context learning) with multi-dimensional controls to rule out semantic bias and likelihood shortcuts, testing whether LLMs can directly recognize statistical signatures of internal activation perturbations.**

## Method

### Overall Architecture
The experimental framework combines forward-hook activation perturbation, per-model magnitude calibration, a four-stage 2AFC probing suite, and targeted counterfactual controls. Given an open-weight language model $M$ and a chat-formatted prompt containing target sentences (prefilled with `The answer is:`), forward hooks perturb the Attention and MLP output activations at every layer for the target sentence tokens using either dropout or additive Gaussian noise. Rather than letting $M$ generate freely, the protocol reads the single-step argmax next-token logit as the model's decision, and verifies every capability claim against controls designed to isolate genuine internal sensitivity from shallow heuristics.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["WikiText-103 Target Sentences<br/>& 20 Chat Prompt Templates"] --> B["A-Semantic Perturbation Injection<br/>Per-Layer Att/MLP Forward Hooks"]
    B --> C["Valid Strength Range Calibration<br/>Localization Floor & Control Ceiling"]
    C --> D["Four-Stage 2AFC Probing<br/>Localize → Detect → Zero-Shot → Few-Shot"]
    D -->|Rule out shortcuts| E["Counterfactual Control Suite<br/>Comprehension / Neutral / Aliases / Flipped Labels"]
    E --> F["Single-Step Logit Decision & Analysis"]
```

### Key Designs

**1. A-Semantic Perturbation Injection: Eliminating semantic steering confounders across a shared hook interface**

Steering-vector introspection experiments cannot cleanly separate internal monitoring from semantic priming. To strip away semantics, the authors attach forward hooks to every layer of $M$ at the tokens of the target sentence and modify both the Attention and MLP output vectors (immediately before the residual addition) in one of two unbiased ways: applying standard dropout—zeroing each entry independently with probability $p \in [0, 1)$ and rescaling by $1/(1-p)$—or adding zero-mean Gaussian noise with standard deviation $\sigma$.

Placing both interventions at identical sublayer outputs enables apples-to-apples comparison and clean Hugging Face hook implementation, while an appendix ablation confirms that applying dropout across all original Transformer sites (embeddings, pre-projection attention, and inside MLPs) yields nearly identical curves. Evaluation uses deterministic single-step argmax logits over at least 1,000 trials drawn from 2,000+ WikiText-103 sentences and 20 prompt templates (with synthetic sentence pools from Claude Opus 4.1 and a custom generator confirming no memorization artifact), capping the Bernoulli standard error at 1.581%.

**2. Valid Strength Range Calibration: Defining comparable operating windows per model**

Because dropout rate $p$ and Gaussian noise standard deviation $\sigma$ affect different architectures at vastly different scales, fixed hyperparameters either leave some models unperturbed or collapse others into gibberish. The authors therefore calibrate two model-specific bounds. The lower bounds $(p_{\min}, \sigma_{\min})$ are defined from the two-sentence localization task as the last strength before accuracy departs from the 50% chance baseline. The upper bounds $(p_{\max}, \sigma_{\max})$ come from a comprehension control task: the model sees two sentences on distinct topics (5 topic pairs, 40 sentences each) with one sentence perturbed and answers a trivial topic question; the upper bound is the last strength before accuracy drops below 95%.

Across every tested model, $p_{\min} < p_{\max}$ and $\sigma_{\min} < \sigma_{\max}$, establishing an operating interval where the model clearly registers the perturbation while retaining >95% basic comprehension—immediately refuting the null hypothesis that perturbations simply make the model blindly pick the perturbed sentence. Subsequent detection, zero-shot, and few-shot experiments discretize each model's $[p_{\min}, p_{\max}]$ and $[\sigma_{\min}, \sigma_{\max}]$ into 10 equal-width bins (11 strength levels).

**3. Four-Stage 2AFC Probing: Measuring localization, absolute detection, zero-shot naming, and in-context learning**

To separate progressively harder forms of internal access, the paper builds four binary forced-choice tasks while randomizing option letters (`A`/`B`) and label ordering to prevent positional bias. Stage 1 (**Localization**) presents two equal-length sentences, perturbs exactly one, and asks which sentence was perturbed. Stage 2 (**Detection**) removes the reference sentence, showing a single sentence (unperturbed or perturbed across the 11 magnitudes) and asking `YES` or `NO` whether a perturbation occurred, measuring both true detection curves and unperturbed false-positive rates.

Stage 3 (**Zero-Shot Classification**) perturbs a single sentence with either dropout or Gaussian noise and asks which perturbation was applied (`Dropout` vs. `Noise`, plus synonym pairs such as `Masking` vs. `Jitter`), testing whether the model's semantic concepts align directly with the live activation statistics. Stage 4 (**Few-Shot Classification**) prepends $k \in \{0, 1, 3, 5, 7, 9\}$ labeled teaching pairs (one dropout sentence and one Gaussian noise sentence in randomized order) before the test sentence, testing whether models that fail zero-shot can nonetheless learn to separate the two a-semantic signatures in context.

**4. Counterfactual Control Suite: Ruling out likelihood shortcuts, affirmative bias, and arbitrary label mapping**

Each probing stage is paired with controls targeting its primary non-introspective alternative explanation. For localization, beyond the topic-comprehension control, the authors formally test two log-probability hypotheses on perturbed copy $B^*$ versus unperturbed copy $A$: whether $p(B^* \mid A) < p(A)$ and whether $p(B^* \mid A) < p(B \mid A)$. Both are falsified for most models—perturbed sentences actually exhibit *higher* conditional likelihood than unperturbed ones—showing that models do not merely select the lower-likelihood sentence.

For single-sentence detection, a neutral prompt asks 12 perturbation-independent questions (4 with answer `No`, 4 with `Yes`, and 4 undetermined such as a coin flip) to verify that perturbations do not generically push models toward answering `Yes`. For zero-shot classification, the two successful models (Qwen3-32B and Qwen3.8-27B) are tested against 50 semantically unrelated control label pairs (e.g., `Foo/Bar`, `X/Y`, `Rotation/Permutation`, `Vanilla/Chocolate`) alongside full token-distribution entropy tracking, confirming that dual monotonic accuracy gains occur only for true labels and their synonyms. Finally, few-shot classification introduces a Stroop-like inverted-label control that swaps the `Dropout` and `Noise` teaching labels and compares the accuracy gap $\delta_{\langle p; \sigma \rangle}$ against swapped control aliases, isolating genuine prior concept alignment from generic in-context pattern matching.

### A Worked Example
Consider Qwen3-32B moving through calibration, zero-shot classification, and 1-shot classification. Two-sentence localization and topic-comprehension controls first establish its valid operating window at $p \in [0.18, 0.54]$ and $\sigma \in [0.10, 0.22]$. In zero-shot classification on a single 15-token sentence, Qwen3-32B exhibits a strong prior toward `Dropout` under the original labels—predicting `Dropout` 95.80% of the time at $p_{\min}$ and rising to 99.00% at $p_{\max}$, while predicting `Noise` on 4.40% of noise trials at $\sigma_{\min}$ and rising monotonically to 14.50% at $\sigma_{\max}$. Switching to the balanced synonym pair `Masking/Jitter` removes the prior skew and pushes noise-identification accuracy up to 86.70% at $\sigma_{\max}$. When given just $k=1$ in-context teaching pair, Qwen3-32B's accuracy climbs from ~51% when both $p$ and $\sigma$ are minimal to 65%–72% when both are strong; inverting the teaching labels produces a consistently positive accuracy advantage $\delta_{\langle p; \sigma \rangle}$ across almost the entire $(p, \sigma)$ grid (up to +26.3 percentage points), whereas `X/Y` shows much smaller, sign-flipping differences.

## Key Experimental Results

### Main Results
The evaluation covers 8 instruction-tuned open-weight models across 6 families (8B–36B parameters): Gemma4-31B, Llama3.1-8B, Mistral-Small-24B, Olmo3.1-32B, Qwen3-14B, Qwen3-32B, Qwen3.8-27B, and Seed-OSS-36B.

| Model | Dropout Range $(p_{\min}, p_{\max})$ | Noise Range $(\sigma_{\min}, \sigma_{\max})$ | Localization Acc. | Zero-Shot Dual Monotonic | Few-Shot ($k \le 9$) Trend |
|-------|--------------------------------------|----------------------------------------------|-------------------|--------------------------|----------------------------|
| Gemma4-31B | (0.14, 0.68) | (0.006, 0.014) | Up to 100% | No (drops under noise) | Strong gain with $k$; weak prior for true labels |
| Llama3.1-8B | (0.06, 0.46) | (0.003, 0.010) | ≥ 80% | No | Remains near chance (~50%) |
| Mistral-Small-24B | (0.10, 0.52) | (0.001, 0.004) | Up to 100% | No | Steady gain with $k$; inverted labels learn slower |
| Olmo3.1-32B | (0.26, 0.66) | (0.02, 0.08) | Up to ~100% (A/B logit) | No | Rises only with dropout rate; near chance overall |
| Qwen3-14B | (0.10, 0.46) | (0.05, 0.10) | Up to 100% | No | Clear gain with $k$; true labels beat inverted |
| Qwen3-32B | (0.18, 0.54) | (0.10, 0.22) | Up to 100% | Yes (86.70% noise w/ synonyms) | Exceeds 75% with $k$; strong true-label prior ($\delta$ up to +26.3%) |
| Qwen3.8-27B | (0.012, 0.52) | (0.009, 0.04) | Up to 100% | Yes | Exceeds 75% with $k$; clear true-label prior |
| Seed-OSS-36B | (0.36, 0.86) | (0.14, 0.27) | Up to 100% | No | Exceeds 75% with $k$; rises along joint $(p, \sigma)$ diagonal |

### Ablation Study
To probe when perturbation sensitivity emerges and how robust it is to experimental variations, the authors ablate training stages (via public Olmo3.1-32B checkpoints), perturbed layer depth, target sentence length, and prompt wording.

| Config / Ablation | Key Metric / Range | Note |
|-------------------|--------------------|------|
| Olmo3.1-32B Base (Pretraining) | $p \in (0.06, 0.72), \sigma \in (0.01, 0.08)$ | Localization already well above chance (near 100% at end of base); single-sentence detection stays at chance |
| Olmo3.1-32B SFT | $p \in (0.06, 0.64), \sigma \in (0.02, 0.07)$ | Localization >95%; single-sentence `Yes` rate rises cleanly with both perturbation strengths |
| Olmo3.1-32B DPO / RLVR | $p \in (0.26, 0.66), \sigma \in (0.02, 0.08)$ | Localization remains >95%, while DPO lowers `Yes` rates on both detection and undetermined controls (higher criterion, not lower sensitivity) |
| First 1/3 layers only vs. all layers | Localization accuracy | Perturbing only the first third of layers performs marginally better than perturbing all layers |
| Target sentence length (3–23 tokens) | Localization accuracy | Stabilizes after 15 tokens; most models already reach 90% localization with just 3 tokens |
| Removing perturbation warning in prompt | Localization accuracy | Dropping the opening announcement (or keeping only the two sentences and question) preserves high localization accuracy |

### Key Findings
- **Perturbation localization emerges during pretraining, earlier than steering-vector detection**: Evaluating Olmo3.1-32B across pretraining steps and post-training stages shows that localization arises in late pretraining—well after basic sentence comprehension, yet before the safety/DPO fine-tuning stage where prior work reported steering-vector detection emerging.
- **DPO suppresses self-reporting via a conservative decision criterion, not lost sensitivity**: Without perturbation, no model reports `Yes` more than 12.60% of the time, whereas at $p_{\max}/\sigma_{\max}$ most models answer `Yes` at least 66.00% (dropout) and 95.90% (noise) of the time. Olmo3.1-32B's reluctance to answer `Yes` appears after DPO and affects undetermined coin-flip controls even more strongly, indicating a shifted decision threshold rather than targeted denial of internal states.
- **Zero-shot discrimination is semantically specific**: Only Qwen3-32B and Qwen3.8-27B show accuracy monotonically increasing with both $p$ and $\sigma$—becoming even clearer under `Masking/Jitter`—while none of the 50 unrelated control label pairs reproduce this dual-increasing pattern.
- **In-context learning separates both perturbations and uncovers latent priors**: Seven of eight models improve with in-context demonstrations, with three surpassing 75% by $k=9$, and accuracy still increases when $p$ and $\sigma$ grow together (ruling out simple magnitude comparison). In the Stroop inverted-label control, Qwen3-32B, Qwen3.8-27B, and weakly Gemma4-31B learn faster with correct labels, indicating latent conceptual priors even when zero-shot signals are weak.

## Highlights & Insights
- **Clean elimination of semantic confounders in introspection research**: Replacing semantically meaningful steering vectors with zero-mean, unbiased dropout and Gaussian noise removes the "semantic priming" critique, demonstrating that LLMs can access and verbalize purely statistical activation anomalies.
- **Stroop-style inverted-label controls paired with 50 alias controls**: Comparing true labels, synonyms, inverted labels, and 50 unrelated control pairs across the full $(p, \sigma)$ grid provides an unusually rigorous test for distinguishing true conceptual alignment from spurious activation-to-token bias.
- **Prompt-independent pathway to training awareness**: The central safety insight is that because dropout is a training-time regularizer whereas Gaussian noise is used at inference or in sandbagging tests, a model's ability to recognize these perturbations opens a data-agnostic channel for detecting whether it is in training or deployment—even when prompts are indistinguishable.
- **Transferable two-sided perturbation calibration**: Anchoring perturbation bounds with a localization floor and a 95%-comprehension ceiling is directly reusable for evaluating model sensitivity to quantization noise, pruning, uniform noise, or other internal interventions across heterogeneous model families.

## Limitations & Future Work
- **Underlying mechanism remains open**: Although the paper rules out lower log-likelihood, blind selection of perturbed text, affirmative bias, and global entropy shifts—speculating that models may track how "off-manifold" perturbed activations lie—it does not yet identify the circuits explaining how models never explicitly trained with these perturbations map their internal statistics onto the semantic concepts "dropout" and "noise."
- **Restricted decoding and perturbation scope**: All evaluations prohibit free-form generation (relying on single-step prefilled argmax logits) and examine only dropout and Gaussian noise on 8B–36B open-weight models; whether chain-of-thought reasoning unlocks zero-shot recognition in more models, or whether models actually trained with dropout exhibit much stronger signals, remains untested.
- **Concrete next steps**: Mechanistic follow-ups using linear probes or sparse autoencoders could localize the attention heads and residual features reading sublayer sparsity versus additive variance, while safety evaluations should test uniform noise, quantization perturbations, and real training-vs-inference dropout transitions.

## Related Work & Insights
- **vs. Steering-Vector Introspection (Lindsey, 2025; Pearson-Vogel et al., 2026; Macar et al., 2026)**: Prior work injects semantically meaningful concept vectors and attributes introspective detection largely to post-training/DPO; this paper removes semantic directions via stochastic perturbations and shows via Olmo checkpoints that perturbation localization already emerges during pretraining.
- **vs. Text-Based Situational Awareness & Sandbagging Probes (Laine et al., 2024; Tice et al., 2025)**: Benchmarks like SAD frame training/evaluation awareness as text classification, while Tice et al. inject Gaussian noise into weights to expose sandbagging; this paper reveals a prompt-independent activation-level route to training awareness and suggests that noise-based sandbagging probes may themselves be detectable by capable models.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ First systematic demonstration that LLMs localize, detect, and distinguish a-semantic dropout vs. Gaussian noise on their activations, uncovering a prompt-independent route to training awareness.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Eight 8B–36B models across six families, rigorous range calibration, 50 control label pairs, log-likelihood falsification, Stroop label-inversion controls, and full Olmo training-stage ablations.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp four-stage progression, clear exposition of controls and null hypotheses, and candid discussion of what remains unexplained.
- Value: ⭐⭐⭐⭐⭐ Advances both mechanistic interpretability of model introspection and practical AI safety work on training awareness, alignment faking, and evaluation integrity.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Language Model Activations Inhabit Privileged Error-Correcting Basins](language_model_activations_inhabit_privileged_error-correcting_basins.md)
- [\[NeurIPS 2026\] Training Language Models to Explain Their Own Computations](../../NeurIPS2026/interpretability/training_language_models_to_explain_their_own_computations.md)
- [\[ICLR 2027\] A Theory of Platonic Representations in Language Models](a_theory_of_platonic_representations_in_language_models.md)
- [\[ICLR 2026\] Noise Stability of Transformer Models](../../ICLR2026/interpretability/noise_stability_of_transformer_models.md)
- [\[ICLR 2027\] CANS: Capability-Preserving Neuron Steering for Large Language Models](cans_capability-preserving_neuron_steering_for_large_language_models.md)

</div>

<!-- RELATED:END -->
