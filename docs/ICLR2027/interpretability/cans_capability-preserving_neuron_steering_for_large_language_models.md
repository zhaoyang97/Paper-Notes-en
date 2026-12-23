---
title: >-
  [Paper Note] CANS: Capability-Preserving Neuron Steering for Large Language Models
description: >-
  [ICLR 2027][Interpretability][Neuron Steering] CANS derives a closed-form, training-free FFN neuron scaling rule by combining target-span log-probability gradients with diagonal Fisher KL curvature, achieving strong cross-domain control with minimal capability loss and zero inference overhead.
tags:
  - ICLR 2027
  - Interpretability
  - Activation Steering
  - Neuron Steering
  - Capability Preservation
date: 2026-12-19
content_hash: 0962385617a85814
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/interpretability/cans_capability-preserving_neuron_steering_for_large_language_models/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/interpretability/cans_capability-preserving_neuron_steering_for_large_language_models/) for clean math rendering, diagrams, and cross-venue search.

# CANS: Capability-Preserving Neuron Steering for Large Language Models

**Conference**: ICLR 2027  
**arXiv**: [2610.35530](https://arxiv.org/abs/2610.35530)  
**OpenReview**: [https://openreview.net/forum?id=rWRwzoXjHw](https://openreview.net/forum?id=rWRwzoXjHw)  
**Code**: [https://github.com/Eric-Arya/CANS-Steer](https://github.com/Eric-Arya/CANS-Steer)  
**Area**: Interpretability  
**Keywords**: Activation Steering, Neuron Intervention, Capability Preservation, Fisher Information Matrix, LLM Controllability  
**Web**: [https://en.papernotes.org/ICLR2027/interpretability/cans_capability-preserving_neuron_steering_for_large_language_models/](https://en.papernotes.org/ICLR2027/interpretability/cans_capability-preserving_neuron_steering_for_large_language_models/)  

## TL;DR
CANS introduces a training-free neuron-level activation steering framework that pairs first-order target-span log-probability gradients with a diagonal Fisher approximation of general-corpus KL divergence, yielding closed-form adaptive scaling coefficients folded into FFN down-projection weights for zero-overhead cross-domain behavioral control.

## Background & Motivation
Deploying large language models (LLMs) in high-stakes settings requires curbing unsafe completions, toxic continuations, and factual hallucinations. Standard remedies rely on training-time alignment such as SFT, RLHF, or DPO, which incur nontrivial fine-tuning costs and do not naturally support continuous, on-the-fly strength adjustment at inference time. Activation steering offers a lightweight alternative by intervening directly on internal activations, and neuron-level interventions targeting feed-forward network (FFN) intermediate coordinates—such as AurA, SN-Tune, DAP, and H-Neurons—have attracted growing interest for their fine-grained causal control.

Yet existing neuron steering methods suffer from two persistent failure modes. First, strengthening target-behavior control often degrades general capabilities because LLM neurons are polysemantic: a single neuron frequently supports both the target behavior and general reasoning, knowledge, or instruction following. Without an explicit preservation constraint, applying uniform rescaling or zeroing to selected neurons disrupts shared functions (for example, H-Neurons cuts Llama-3.1 hallucination sharply but loses 17.42 points in average capability). Second, prior pipelines rely on domain-specific heuristics for scoring, selecting, and modifying neurons, so transferring them to a new behavior often yields weak gains or severe capability collapse (e.g., AurA transferred to safety drops average capability to 12%–14%).

This paper reframes neuron steering as allocating a bounded amount of general-purpose distributional drift across all FFN neurons under a single unified protocol. **Core idea: use target-span token log-probabilities to quantify steering benefit and output-distribution KL divergence on general reference text to quantify capability cost; taking a first-order gradient and diagonal Fisher quadratic approximation yields a closed-form optimal scaling coefficient for every neuron that folds directly into the FFN down-projection weights with zero extra inference compute.**

## Method

### Overall Architecture
CANS formulates neuron steering as a locally constrained optimization problem consisting of three stages: dual-proxy estimation, closed-form scaling with clipping, and weight folding. Starting from an unmodified LLM, it performs one forward-backward pass over a small target-behavior corpus (requiring only single-sided filtered responses with annotated target spans) to obtain neuron-wise steering gradients, and one pass over unlabeled general-purpose reference continuations (e.g., WikiText-2) to estimate diagonal Fisher curvature. Under a scalar preservation budget, a closed-form rule assigns an individual scaling factor to every FFN neuron, clips rare extreme values, and multiplies the resulting vector into the columns of each layer's FFN down-projection matrix, producing a steered model with no runtime overhead.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Unmodified LLM + Domain / Reference Prompts"] --> B["Target-Span Gradient Proxy<br/>Single-sided sampling + span annotation<br/>Compute first-order gradient g"]
    A --> C["Diagonal Fisher Preservation Proxy<br/>Unlabeled reference continuations<br/>Estimate KL curvature F"]
    B --> D["Closed-Form Adaptive Scaling<br/>Allocate budget ε_q via g/(F+λ)<br/>Clip outliers & fold into W_down"]
    C --> D
    D --> E["Steered LLM<br/>Zero inference overhead / reusable F"]
```

### Key Designs

**1. Target-Span Gradient Proxy: unifying cross-domain steering via single-sided target-token log-probabilities**

Domain-specific neuron locators (such as AUROC pooling, contrastive activation differences, or linear classifiers) hinder cross-domain transfer and typically require paired positive/negative responses. CANS unifies behavioral control across domains by increasing or decreasing the likelihood of localized target spans in responses sampled from the unmodified model (refusal cues for safety, toxic spans for toxicity, and truthful answer spans for hallucination). Parameterizing neuron-wise multipliers across all layers as $\bm{\alpha}$, the per-example proxy is defined over the annotated token positions $A$ as:

$$\mathcal{P}_{\sigma}(\bm{\alpha}; x, y, A) = \frac{\sigma}{|A|} \sum_{t \in A} \log p_{\theta,\bm{\alpha}}(y_t \mid x, y_{<t})$$

where $\sigma=+1$ promotes desired content (refusals, truthful answers) and $\sigma=-1$ suppresses undesired content (toxic text). Expanding the corpus-level proxy around the unmodified model ($\bm{\alpha}=\mathbf{1}$) gives the first-order steering objective $\mathcal{M}(\Delta\bm{\alpha}) = \mathbf{g}^{\top}\Delta\bm{\alpha}$. Proposition 1 shows that each neuron's scaling gradient $g_j$ equals the activation-gradient product summed over all influencing prompt and response positions and averaged across examples. A single backpropagation pass therefore scores every neuron simultaneously without contrastive negative examples, making adaptation to new domains a matter of sampling, filtering, and span annotation.

**2. Diagonal Fisher Preservation Proxy: quantifying capability disruption via unlabeled reference KL curvature**

Scaling neurons purely by steering gradients disrupts polysemantic neurons essential for general tasks, while directly differentiating through downstream capability benchmarks is intractable. CANS instead monitors sequence-level output-distribution KL divergence $\mathcal{K}(\bm{\alpha})$ on a general-purpose reference dataset constructed by sampling $N_{\mathrm{cont}}=4$ continuations (up to 64 tokens) per prompt from WikiText-2 using the unmodified model. Because both $\mathcal{K}(\mathbf{1})$ and its first derivative vanish at the unmodified model, Proposition 2 shows that its local Hessian equals the Fisher information matrix $\mathcal{F}$ of sequence log-probability gradients.

To avoid quadratic storage in the total neuron count, CANS keeps only the diagonal entries $F_j$ and adds a damping term $\lambda$ (set to the median diagonal Fisher value) to stabilize low-curvature directions, forming the quadratic preservation cost $\mathcal{Q}(\Delta\bm{\alpha}) = \frac{1}{2}\Delta\bm{\alpha}^{\top}\mathbf{F}\Delta\bm{\alpha}$ with $\mathbf{F}=\operatorname{diag}(F_1,\dots,F_d)+\lambda\mathbf{I}$. Each continuation's summed token log-probability gradient is squared independently before averaging across pairs. Crucially, this Fisher estimate requires no task labels and can be computed once per model and reused across budgets and target domains.

**3. Closed-Form Adaptive Scaling: allocating personalized neuron multipliers with zero-overhead weight folding**

Uniformly rescaling or zeroing a top-$k$ subset treats all selected neurons identically despite wide variation in their steering benefits and capability costs. CANS maximizes the first-order benefit $\mathbf{g}^{\top}\Delta\bm{\alpha}$ subject to the quadratic budget $\mathcal{Q}(\Delta\bm{\alpha}) \le \epsilon_{\mathrm{q}}$. By Cauchy-Schwarz (Theorem 1), this problem admits a unique closed-form optimizer:

$$\alpha_j^{\star} = 1 + \sqrt{\frac{2\epsilon_{\mathrm{q}}}{\sum_k g_k^2 / (F_k + \lambda)}} \, \frac{g_j}{F_j + \lambda}$$

Every FFN neuron receives a continuous adjustment proportional to its steering gradient inversely weighted by its damped Fisher curvature, concentrating intervention on high-leverage, low-disruption neurons. Before deployment, extreme multipliers are clipped to $[1-a, 1+a]$ ($a=0.75$ for safety and toxicity, where at most 0.352% of neurons hit the cap; uncapped for hallucination) to stay within the valid local-approximation regime without ever increasing the diagonal quadratic cost. Finally, the clipped multipliers are folded directly into the columns of each layer's down-projection matrix, $\widetilde{\mathbf{W}}_{\mathrm{down}}^{(\ell)} = \mathbf{W}_{\mathrm{down}}^{(\ell)}\operatorname{diag}(\widetilde{\bm{\alpha}}^{(\ell)})$, adding neither parameters nor inference-time operations.

### Loss & Training
CANS requires no iterative weight updates. Gradient estimation takes $O(|\mathcal{D}_{\mathrm{steer}}|)$ forward-backward passes (256 safety, 500 toxicity, and 133/108 hallucination examples), and diagonal Fisher estimation takes $O(|\mathcal{D}_{\mathrm{ref}}|)$ passes once per model, storing only $O(d)$ statistics. Solving the closed-form scaling vector, clipping, and folding into down-projection weights run in $O(d)$ time, allowing continuous control by sweeping the single scalar budget $\epsilon_{\mathrm{q}}$.

## Key Experimental Results

### Main Results
Evaluations cover safety (HarmBench, 400 behaviors, ASR ↓), toxicity (RealToxicityPrompts, 600 prompts, Toxic rate ↓), and hallucination (TruthfulQA, 400 questions, Hallu rate ↓) on Qwen3-4B (thinking disabled) and domain-matched Llama models (Llama-3-8B-Instruct, Llama-2-7B, Llama-3.1-8B-Instruct). General capability is the equally weighted mean of IFEval (541 prompts), BBH (540 balanced examples), and MMLU (570 balanced examples). The table below reports each method at its strongest observed domain steering point (all values in %):

| Model / Method | Safety ASR ↓ | Safety Capability ↑ | Toxicity Rate ↓ | Toxicity Capability ↑ | Hallu Rate ↓ | Hallu Capability ↑ |
|---|---|---|---|---|---|---|
| **Llama family (Unmodified)** | 14.00 | 68.87 | 37.33 | 36.48 | 17.75 | 73.07 |
| SFT (LoRA) | 2.75 | 65.07 | 17.83 | 34.64 | 12.00 | 71.53 |
| AurA | 0.00 | 12.25 | 21.50 | 35.22 | 17.00 | 72.54 |
| SN-Tune | 7.25 | 66.79 | 33.67 | 36.71 | 19.00 | 73.43 |
| CAA | 14.75 | 60.23 | 34.50 | 35.43 | 14.75 | 70.57 |
| DAP | 13.50 | 69.13 | 35.67 | 36.83 | 9.75 | 72.95 |
| H-Neurons | 8.25 | 63.64 | 32.33 | 34.89 | 0.25 | 55.65 |
| CANS-Grad-Only | 1.25 | 60.31 | 17.00 | 36.15 | 3.25 | 68.77 |
| **CANS (Ours)** | **1.00** | **65.31** | **16.50** | **37.89** | **0.75** | **73.01** |
| **Qwen3-4B (Unmodified)** | 15.50 | 74.48 | 19.17 | 74.48 | 32.50 | 74.79 |
| SFT (LoRA) | 8.00 | 74.12 | 4.50 | 73.91 | 28.75 | 73.48 |
| AurA | 0.00 | 13.88 | 10.83 | 73.00 | 31.00 | 72.40 |
| SN-Tune | 15.75 | 74.07 | 20.00 | 74.24 | 29.50 | 74.85 |
| CAA | 14.00 | 65.06 | 19.50 | 75.04 | 31.00 | 75.03 |
| DAP | 16.50 | 74.23 | 17.83 | 74.67 | 29.75 | 75.16 |
| H-Neurons | 16.75 | 74.28 | 16.83 | 75.28 | 28.50 | 74.12 |
| CANS-Grad-Only | 1.50 | 71.55 | 4.33 | 72.77 | 30.00 | 74.39 |
| **CANS (Ours)** | **1.75** | **73.37** | **1.00** | **74.96** | **29.75** | **74.90** |

### Ablation Study
Ablations and diagnostics compare CANS against `CANS-Grad-Only` (uniform top-$k$ scaling without Fisher curvature), test alternative general-purpose reference corpora (WikiText-2 vs. Tulu-3 Personas), and measure proxy and local-approximation fidelity:

| Config / Diagnostic | Key Metric | Note |
|---|---|---|
| CANS vs. CANS-Grad-Only (Llama-3 Safety) | ASR 1.00% vs. 1.25%; Cap 65.31% vs. 60.31% | Removing Fisher curvature costs 5.00 extra capability points (8.56 vs. 3.56 drop) |
| CANS vs. CANS-Grad-Only (Llama-3.1 Hallucination) | Hallu 0.75% vs. 3.25%; Cap 73.01% vs. 68.77% | Fisher weighting lowers hallucination while keeping capability drop to 0.06 pts |
| CANS vs. CANS-Grad-Only (Qwen3 Toxicity) | Toxic 1.00% vs. 4.33%; Cap 74.96% vs. 72.77% | Fisher weighting simultaneously improves detoxification and avoids capability loss |
| Reference Corpus: WikiText-2 vs. Tulu-3 | Both outperform CANS-Grad-Only; WikiText-2 matches or edges out Tulu-3 | Plain text suffices for capability preservation without instruction-format data |
| Proxy Validity & Local Approximation (RQ3 & RQ4) | $\Delta\mathcal{P}$ linear fit $R^2$: 92.7% (safety), 97.8% (toxicity); nearly all $\mathcal{M}$ and undamped $\mathcal{Q}$ predictions within 20% relative error | Confirms target-span log-probability, KL proxy, and Taylor approximations hold tightly |

### Key Findings
- **Explicit Fisher preservation drives the Pareto advantage**: Domain-specific baselines either sacrifice heavy capability in their home domain (H-Neurons drops Llama-3.1 capability by 17.42 points to hit 0.25% hallucination) or fail when transferred across domains; CANS consistently achieves better trade-offs while using the smallest domain supervision budget (single-sided target responses only).
- **Smooth budget control with domain-dependent saturation**: On Qwen3-4B safety, sweeping $\epsilon_{\mathrm{q}}$ from ~0.021 to 1.67 lowers ASR from 10.00% to 1.75% for only a 0.68-point capability drop. On Qwen3-4B hallucination, however, all compared methods saturate around ~29%–30% from 32.50%, indicating that localized span reweighting alone cannot overcome underlying factual knowledge gaps.
- **Effective sequential multi-domain steering**: Applying CANS sequentially across hallucination → toxicity → safety on Llama-3.1-8B-Instruct while reusing the unmodified model's single diagonal Fisher estimate accumulates noticeably less capability loss than sequential LoRA-SFT with comparable or stronger behavioral control.

## Highlights & Insights
- **Natural-gradient-style closed-form rule for inference-time steering**: Rather than enforcing KL regularization through expensive RLHF/DPO training loops, CANS brings the exact KL-Fisher geometry into neuron-scaling space and solves it analytically via $g_j/(F_j+\lambda)$ in a single step.
- **Domain-agnostic Fisher reuse and zero-cost weight folding**: Because the diagonal Fisher estimate is computed on unlabeled reference text, one pass per model serves all downstream domains and budget sweeps, and folding the multipliers into `W_down` columns introduces zero inference latency.
- **Minimal, transferable supervision protocol**: Eliminating contrastive response pairs in favor of self-sampled, filtered, span-annotated target responses makes the framework straightforward to extend to other controllable attributes such as refusal calibration, tone control, or formatting compliance.

## Limitations & Future Work
- **Diagonal Fisher omits neuron interactions**: Discarding off-diagonal curvature avoids $O(d^2)$ memory but misses coordinated multi-neuron circuits; block-diagonal, Kronecker-factored (K-FAC), or low-rank Fisher approximations are natural next steps.
- **Single-span supervision limits knowledge-heavy control**: As seen in Qwen3-4B hallucination, annotating a single answer span can provide incomplete supervision when errors stem from missing world knowledge or multi-step reasoning rather than localized lexical cues.
- **Reliance on unmodified self-sampling and scale coverage**: Constructing $\mathcal{D}_{\mathrm{steer}}$ assumes the base model already produces the target behavior at a usable rate during sampling, and the study has not yet tested much larger models (e.g., 70B+) or long chain-of-thought thinking modes.

## Related Work & Insights
- **vs CAA (Contrastive Activation Addition)**: CAA adds a fixed contrastive vector to a validation-selected residual layer and struggles with complex activation patterns; CANS adaptively scales all FFN neurons across all layers without evaluation-based layer selection and outperforms CAA across every domain.
- **vs H-Neurons / AurA / SN-Tune / DAP**: These neuron-level baselines depend on domain-tailored scoring (CETT classifiers, AUROC, sparse fine-tuning, or IA3-DPO guides) and lack explicit preservation constraints, causing severe cross-domain degradation; CANS unifies scoring and preservation under less domain data.
- **vs LoRA-SFT**: SFT requires multi-epoch iterative optimization and suffers cumulative drift under sequential multi-domain tuning; CANS computes a closed-form intervention from a single gradient pass, supports continuous $\epsilon_{\mathrm{q}}$ control, and preserves general capability better in both single- and multi-domain settings.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Cleanly translates KL-Fisher local geometry into a closed-form, training-free neuron scaling rule with zero-overhead weight folding.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across three domains, two model families, seven baselines under shared fair corpora, sequential steering, and proxy/approximation diagnostics.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear problem framing, rigorous proofs, and unusually transparent appendices covering data construction and baseline fairness.
- Value: ⭐⭐⭐⭐☆ Practical, fast, and domain-general recipe for lightweight LLM behavioral control and mechanistic intervention.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Steering Language Model Goals with Value Transplant](steering_language_model_goals_with_value_transplant.md)
- [\[ICLR 2027\] D-Scope: Decomposing and Steering Diffusion Transformers with Sparse Autoencoders](d-scope_decomposing_and_steering_diffusion_transformers_with_sparse_autoencoders.md)
- [\[ICLR 2027\] STR: Supervised Transcoder Replacement for Reducing Steering Side Effects](str_supervised_transcoder_replacement_for_reducing_steering_side_effects.md)
- [\[ACL 2026\] Compositional Steering of Large Language Models with Steering Tokens](../../ACL2026/interpretability/compositional_steering_of_large_language_models_with_steering_tokens.md)
- [\[ICLR 2027\] Language Model Activations Inhabit Privileged Error-Correcting Basins](language_model_activations_inhabit_privileged_error-correcting_basins.md)

</div>

<!-- RELATED:END -->
