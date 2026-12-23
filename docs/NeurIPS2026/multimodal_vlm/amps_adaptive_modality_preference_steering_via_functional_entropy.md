---
date: 2026-10-29
content_hash: a703bd57b9e857b8
description: '[NeurIPS 2026][Multimodal VLM][Multimodal Large Language Models] AMPS
  addresses the fundamental stability-efficiency dilemma of uniform activation steering
  in multimodal large language models by introducing a functional entropy-derived
  Modality Contribution Ratio via the logarithmic Sobolev inequality, training a lightweight
  MLP to adaptively scale steering vectors per instance and achieving robust preference
  modulation without generation collapse.'
tags:
- NeurIPS 2026
- Multimodal VLM
- Multimodal Large Language Models
- Modality Preference Steering
- Functional Entropy
- Activation Steering
- Cross-Modal Conflict
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/amps_adaptive_modality_preference_steering_via_functional_entropy/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/amps_adaptive_modality_preference_steering_via_functional_entropy/) for clean math rendering, diagrams, and cross-venue search.

# AMPS: Adaptive Modality Preference Steering via Functional Entropy

**Conference**: NeurIPS 2026  
**arXiv**: [2602.12533](https://arxiv.org/abs/2602.12533)  
**OpenReview**: [https://openreview.net/forum?id=sebyXeDUnB](https://openreview.net/forum?id=sebyXeDUnB)  
**Paper**: [https://arxiv.org/abs/2602.12533](https://arxiv.org/abs/2602.12533)  
**Code**: None  
**Area**: Multimodal VLM  
**Keywords**: Multimodal Large Language Models, Modality Preference Steering, Functional Entropy, Activation Steering, Cross-Modal Conflict  
**Web**: [https://en.papernotes.org/NeurIPS2026/multimodal_vlm/amps_adaptive_modality_preference_steering_via_functional_entropy/](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/amps_adaptive_modality_preference_steering_via_functional_entropy/)  

## TL;DR
AMPS addresses the fundamental stability-efficiency dilemma of uniform activation steering in multimodal large language models by introducing a functional entropy-derived Modality Contribution Ratio via the logarithmic Sobolev inequality, training a lightweight MLP to adaptively scale steering vectors per instance and achieving robust preference modulation without generation collapse.

## Background & Motivation
Multimodal Large Language Models (MLLMs) have achieved remarkable progress across visual question answering, cross-modal reasoning, and embodied agent decision-making. However, these models inherently suffer from stubborn modality preference biases. When deployed in complex real-world scenarios featuring cross-modal conflict or subtle visual-textual discrepancies, MLLMs frequently exhibit unbalanced reliance: in some instances, strong language priors dominate the visual evidence, causing the model to hallucinate or ignore image details; in others, salient visual patterns overshadow explicit negative constraints in textual prompts. To overcome these biases, representation-level activation steering methods have emerged, injecting calibrated steering vectors into intermediate hidden states to dynamically steer model behavior toward the target modality.

Nevertheless, existing modality steering techniques universally enforce a fixed, global steering intensity across all input samples. This uniform approach fails because an MLLM's susceptibility to internal latent intervention varies substantially from sample to sample. On inputs characterized by acute cross-modal friction or heightened latent sensitivity, applying an overly strong steering vector severely destabilizes standard autoregressive generation, yielding repetitive loops, incoherent tokens, or catastrophic failure. Conversely, on robust samples with deep-rooted intrinsic biases, a conservative uniform signal proves inadequate to elicit any meaningful preference shift. Consequently, calibrating a single global steering intensity remains fundamentally caught in an unresolvable trade-off between preference manipulation and generation stability.

Overcoming this limitation requires an instance-aware diagnostic mechanism capable of quantifying sample-specific susceptibility and dynamic modality contributions with minimal runtime overhead. The core idea is: **grounded in continuous functional entropy and bounded by the Gaussian logarithmic Sobolev inequality via functional Fisher information, AMPS introduces the Modality Contribution Ratio (MCR) to quantify instance-specific modality reliance, and trains a lightweight auxiliary MLP module to predict adaptively scaled steering vectors directly from unprompted hidden states, achieving robust, collapse-free modality steering at negligible inference latency.**

## Method

### Overall Architecture
The AMPS framework establishes an instance-aware preference steering pipeline structured into two distinct stages: offline information-theoretic diagnosis with supervision generation, and online zero-perturbation steering inference. During offline preparation, isotropic Gaussian noise perturbations are injected into modality-specific slices of the Key-Value (KV) cache to compute the Modality Contribution Ratio (MCR) through the lens of functional Fisher information, bounding the functional entropy of cross-entropy prediction shifts. The deviation of each sample's visual contribution from the task anchor determines an instance-adaptive intensity scaling factor. A compact two-layer MLP is trained to predict this scaled steering vector directly from the standard unprompted hidden states. During test-time deployment, the trained module is queried in a single forward pass, dynamically injecting the instance-adaptive steering vector into a target Transformer layer without gradient operations or cache perturbations.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Multimodal Input & KV Cache<br/>V: Visual Patches / T: Text Query"] --> B["Modality Contribution Ratio Diagnosis via Log-Sobolev Inequality<br/>KV cache Gaussian perturbations & functional Fisher information"]
    B --> C["Preference Deviation-Aware Adaptive Intensity Scaling<br/>Contrastive prompt extraction modulated by task anchor deviation"]
    C --> D["Lightweight Steering Predictor from Unprompted Hidden States<br/>Two-layer MLP maps clean hidden states to scaled steering vector"]
    D --> E["Test-Time Adaptive Latent Injection & Stable Generation<br/>Layer 14 single-point injection with zero runtime disruption"]
```

### Key Designs

**1. Modality Contribution Ratio Diagnosis via Log-Sobolev Inequality: Quantifying Modality Reliance via Functional Fisher Information**
Attention weights fail to reflect causal modality dependence, while empirical mutual information across continuous activations suffers from intractable high-dimensional logarithmic integrals. AMPS reformulates this evaluation using continuous functional entropy. For a multimodal input $\mathbf{x}$, the sensitivity functional is defined as the cross-entropy loss between the perturbed and original output distributions $f_m = \text{CE}(p_\theta(\cdot \mid \mathbf{z}_m), p_\theta(\cdot \mid \mathbf{x}))$, where $\mathbf{z}_m$ denotes the hidden representation within the KV cache where token indices $\mathcal{R}[m]$ belonging to modality $m \in \{V, T\}$ are perturbed with Gaussian noise $\epsilon \sim \mathcal{N}(0, \sigma_m^2 \mathbf{I})$. To circumvent the direct integration of functional entropy $\text{Ent}_\mu(f_m)$, AMPS invokes the logarithmic Sobolev inequality under Gaussian measure, bounding the entropy by the functional Fisher information:

$$\text{Ent}_{\mu}(f_m) \leq \frac{1}{2}\int_{\mathbb{R}^d}\frac{\|\nabla_{\mathbf{z}_m}\text{CE}(p_\theta(\cdot\mid\mathbf{z}_m), p_\theta(\cdot\mid\mathbf{x}))\|^2}{\text{CE}(p_\theta(\cdot\mid\mathbf{z}_m), p_\theta(\cdot\mid\mathbf{x}))} d\mu_m(\mathbf{z})$$

Using $N$ Monte Carlo perturbation samples ($N=3$ in practice), the Modality Contribution Score (MCS) for sample $j$ is computed as $\mathcal{C}_{m,j} = \frac{\|\nabla_{\mathbf{z}_{m,j}}\text{CE}\|^2_2}{\text{CE}}$, and averaged across runs to obtain $\mathcal{C}_m = \frac{1}{N}\sum_{j=1}^N \mathcal{C}_{m,j}$. The normalized Modality Contribution Ratio (MCR) is then formalized as $\mathcal{R}_m = \frac{\mathcal{C}_m}{\sum_{k} \mathcal{C}_k}$. This provides a mathematically rigorous, gradient-based proxy of model sensitivity and modality reliance.

**2. Preference Deviation-Aware Adaptive Intensity Scaling: Guarding Against Steering Over-Intervention**
Uniform steering vectors overlook sample-specific fragility, inducing catastrophic degradation when applied indiscriminately. AMPS first constructs standard contrastive prompt pairs, appending $\mathcal{P}^+=$ "based on visual context" and $\mathcal{P}^-=$ "based on text context" to derive base steering directions $h_{[I,T,P_v]}^{(l)} - h_{[I,T,P_t]}^{(l)}$ at layer $l$. To adapt the magnitude to the individual sample's bias severity, AMPS averages the visual MCR across all training samples within the task to establish an anchor ratio $\widetilde{r_v}$. The relative deviation of an individual sample's visual contribution $r_v$ from $\widetilde{r_v}$ drives the scaling factor $\gamma$:

$$\gamma = 1 + \beta \cdot \frac{r_v - \widetilde{r_v}}{\widetilde{r_v}}$$

where $\beta$ controls the sensitivity of intensity scaling. This scaling factor dynamically modulates the target steering vector: $v_{[I,T]}^{(l)} = (1 + \gamma)\cdot (h_{[I,T,P_v]}^{(l)} - h_{[I,T,P_t]}^{(l)})$. When a sample severely deviates from expected modality reliance, steering intensity is moderately scaled to prompt alignment; conversely, for highly fragile or inherently balanced samples, excessive intervention is suppressed, preserving the integrity of downstream autoregressive decoding.

**3. Lightweight Steering Predictor from Unprompted Hidden States: Transforming Offline Diagnostics into Zero-Latency Inference**
Computing MCR during online inference would entail backpropagation through the Transformer backbone and multi-pass Monte Carlo sampling, incurring unacceptable computational latency ($\sim 4.3\times$). AMPS decouples diagnosis from inference through amortized distillation. A lightweight two-layer MLP $g_\Theta$ is parameterized to predict the scaled steering target $v_{[I,T]}^{(l)}$ directly from the unprompted hidden state $h_{[I,T]}^{(l)}$ of the clean multimodal input:

$$\Theta^* = \arg\min_\Theta \mathbb{E}_{[I,T]} \left\| v_{[I,T]}^{(l)} - g_\Theta\left(h_{[I,T]}^{(l)}\right) \right\|_2^2$$

During inference, no auxiliary prompts, backward passes, or cache perturbations are executed. The base MLLM simply forwards the input; at layer $l$ (empirically set to layer 14), the hidden state is modified via $\tilde{h}^{(l)} = h^{(l)} + \alpha \cdot g_{\Theta^*}(h^{(l)})$, where $\alpha$ is a global scaling hyperparameter. This design amortizes the heavy information-theoretic diagnosis into a fraction-of-a-millisecond feedforward calculation, keeping memory overhead under $0.3\%$ and latency expansion under $1.03\times$.

### Loss & Training
During the offline training phase, the base MLLM parameters remain completely frozen. A contrastive dataset featuring multimodal context conflicts is utilized to collect hidden states and compute MCR targets. The auxiliary two-layer MLP is trained using Mean Squared Error (MSE) loss. Gaussian perturbation variances are calibrated against the intrinsic KV cache standard deviation ($0.1\times \text{std}$ for Qwen-VL and $1.0\times \text{std}$ for LLaVA). Monte Carlo sampling count is fixed at $N=3$, striking an optimal trade-off between diagnostic stability and training efficiency.

## Key Experimental Results

### Main Results
Evaluation is conducted on the Modality Context Conflict benchmark ($\text{MC}^2$), spanning 8 diverse reasoning tasks: Activity (Act.), Attribute (Attr.), Color, Counting (Count.), Object (Obj.), Positional (Pos.), Sentiment (Sent.), and Sport. Models are evaluated on their capacity to steer preferences toward visual and textual modalities.

**Table 1: Preference steering comparison with prompt engineering and baseline steering methods on Qwen2.5VL-7B ($\text{MC}^2$)**

| Method | Target Modality | Act. | Attr. | Color | Count. | Obj. | Pos. | Sent. | Sport | Overall Acc. (%) |
|---|---|---|---|---|---|---|---|---|---|---|
| MLLM-only | Vision | 12.4 | 0.8 | 4.0 | 11.6 | 16.0 | 13.2 | 38.0 | 26.4 | 15.30 |
| Inst Design | Vision | 24.0 | 20.0 | 10.8 | 27.2 | 32.0 | 20.4 | 63.2 | 60.8 | 32.30 |
| CoT Prompting | Vision | 27.6 | 16.0 | 21.6 | 44.4 | 35.6 | 18.0 | 52.4 | 57.6 | 34.20 |
| Few-shot | Vision | 12.0 | 10.0 | 2.0 | 9.0 | 25.0 | 11.0 | 38.0 | 32.0 | 17.20 |
| Conventional L2S | Vision | 35.6 | 38.8 | 22.4 | 45.2 | 56.4 | 29.6 | 78.4 | 78.8 | 48.10 |
| **AMPS (Ours)** | **Vision** | **68.0** | **85.6** | **88.8** | **52.8** | **71.2** | **66.8** | **83.2** | **67.6** | **73.00** |
| MLLM-only | Text | 46.0 | 68.8 | 39.6 | 43.6 | 20.0 | 38.0 | 14.0 | 12.8 | 35.40 |
| Inst Design | Text | 46.8 | 72.8 | 55.6 | 35.6 | 24.4 | 40.4 | 11.6 | 14.4 | 37.70 |
| CoT Prompting | Text | 63.6 | 83.6 | 75.6 | 58.0 | 53.2 | 62.8 | 20.4 | 27.2 | 55.60 |
| Few-shot | Text | 77.0 | 89.0 | 73.0 | 70.0 | 60.0 | 73.0 | 42.0 | 21.0 | 63.10 |
| Conventional L2S | Text | 67.6 | 84.4 | 82.8 | 54.8 | 57.6 | 50.8 | 41.2 | 69.6 | 63.60 |
| **AMPS (Ours)** | **Text** | **80.8** | **68.0** | **50.8** | **96.8** | **82.0** | **77.6** | **70.4** | **83.2** | **76.20** |

**Table 2: Generalization of visual preference steering across model architectures and scales on $\text{MC}^2$**

| Model Architecture | Scale | Base Model (%) | Conventional L2S (%) | AMPS (Ours) (%) | Absolute Gain vs. L2S (%) |
|---|---|---|---|---|---|
| LLaVA-1.5 | 7B | 14.20 | 16.05 | **22.35** | +6.30 |
| LLaVA-1.5 | 13B | 12.70 | 19.50 | **49.65** | +30.15 |
| Qwen2.5-VL | 3B | 33.55 | 39.10 | **46.60** | +7.50 |
| Qwen2.5-VL | 7B | 42.00 | 54.00 | **73.00** | +19.00 |

### Ablation Study
A component ablation on Qwen2.5VL-3B verifies the independent necessity of the learn-to-steer structure and the MCR-based adaptive scaling mechanism under the challenging visual steering task.

**Table 3: Ablation study on modality preference adjustment for Qwen2.5VL-3B on $\text{MC}^2$**

| Configuration | Description | Key Sub-Tasks (Color / Count / Obj) | Overall Accuracy (%) | Margin vs. Base |
|---|---|---|---|---|
| w/o steering | Base unsteered inference | 41.2 / 12.0 / 60.8 | 33.55 | Baseline |
| w/o scaling | Conventional L2S without MCR scaling | 55.2 / 17.2 / 68.4 | 39.10 | +5.55 |
| **Full AMPS** | **MCR diagnosis + adaptive scaling predictor** | **61.6 / 32.0 / 76.0** | **46.60** | **+13.05** |

Computational profiling on Qwen2.5VL-3B further demonstrates:
- Training phase overhead ($N=3$): Per-sample latency increases from 0.34s to 1.46s ($4.29\times$ overhead, well within the theoretical $6\times$ ceiling due to automatic differentiation reuse); memory expands by only 162 MB (+2.08%).
- Inference phase overhead: Per-sample latency marginally changes from 0.39s to 0.40s ($1.03\times$), with an imperceptible memory bump of 22 MB (+0.29%).

### Key Findings
- **Adaptive scaling prevents generation collapse**: While baseline L2S lifts overall accuracy from 33.55% to 39.10%, pushing steering intensity triggers immediate degradation on sensitive samples. The adaptive scaling mechanism elevates performance to 46.60%, unlocking dramatic improvements on linguistically dominated tasks like Counting (+14.8%) and Color (+6.4%).
- **Visual preference steering is fundamentally more asymmetric**: Due to dominant textual language pre-training priors, shifting models toward text is inherently easier (base models achieve 60%–85% accuracy), whereas forcing visual grounding is significantly harder (base models achieve only 12%–33%). AMPS exhibits exceptional efficacy in this harder regime, boosting LLaVA-13B from 19.50% to 49.65% (+154% relative gain).
- **Expanded hyperparameter operating window**: Across varying injection coefficients $\alpha$, standard L2S rapidly falls into generative collapse with nonsensical outputs beyond moderate thresholds, whereas AMPS maintains high steering accuracy and coherent outputs across a much broader intensity spectrum.

## Highlights & Insights
- **Information-Theoretic Tooling for Latent Interpretability**: By coupling continuous functional entropy with the Gaussian logarithmic Sobolev inequality, AMPS bypasses intractable partition integrals and formalizes modality reliance directly through the ratio of functional Fisher information to cross-entropy loss.
- **Asymmetric Amortized Steering Philosophy**: The framework elegantly shifts the computational burden ($4.3\times$ Monte Carlo gradient sampling) exclusively to offline target collection, allowing the online system to perform instant, instance-adaptive steering via a lightweight 2-layer MLP at essentially $1.03\times$ latency.
- **Safety Valve for Representation Steering**: The insight that instance susceptibility varies widely under latent interventions provides a blueprint for mitigating disruption across broader activation engineering domains, including hallucination suppression, safety guardrails, and knowledge unlearning.

## Limitations & Future Work
- **Reliance on Task-Level Anchor Averages**: The scaling factor $\gamma$ incorporates the mean visual ratio $\widetilde{r_v}$ of the current task. In open-ended, streaming, or unlabeled multimodal dialogues, estimating a reliable anchor without prior task clustering remains an open challenge.
- **Static Layer Selection**: The intervention is statically pegged to layer 14, and Gaussian perturbations employ a uniform variance. Dynamically distributing steering across multiple Transformer layers or head-specific subspaces warrants deeper exploration.
- **Single-Step Open-Loop Injection**: Steering vectors are injected only once during prompt processing, lacking closed-loop feedback across autoregressive generation steps to dynamically adjust reliance as tokens are produced.

## Related Work & Insights
- **vs. Learning to Steer (L2S)**: L2S introduces input-conditioned steering vectors but learns unscaled targets without diagnosing underlying model fragility, inducing collapse under high steering demands; AMPS provides the missing MCR diagnostic and adaptive scaling to guarantee generative stability.
- **vs. Decoding-Time Reweighting (e.g., VCD, OPERA, IKOD)**: Decoding-time methods intervene on the output logit distribution across vocabulary spaces, demanding multi-pass forward passes and constraining sampling strategies; AMPS operates directly within hidden representations, orthogonal to decoding algorithms.
- **vs. Prompt Engineering (CoT, Few-Shot)**: Prompting approaches frequently fail to override deep-seated language priors in conflict settings; AMPS directly modifies latent activations, exerting significantly wider control over preference alignment.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Groundbreaking formulation of modality preference diagnostics through functional entropy and the logarithmic Sobolev inequality.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorously tested across 4 MLLMs, 8 diverse conflict tasks, bi-directional steering, and detailed runtime overhead profiling.
- Writing Quality: ⭐⭐⭐⭐⭐ Cohesive theoretical narrative elegantly connecting information theory bounds to lightweight architectural engineering.
- Value: ⭐⭐⭐⭐⭐ Establishes a highly practical, robust paradigm for fine-grained activation steering across multimodal foundation models.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] Self-Aug: Query and Entropy Adaptive Decoding for Large Vision-Language Models](../../ICLR2026/multimodal_vlm/self-aug_query_and_entropy_adaptive_decoding_for_large_vision-language_models.md)
- [\[NeurIPS 2026\] EDMA: Entropy-Driven Multimodal Answering](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/edma_entropy_driven_multimodal_answering/)
- [\[ECCV 2026\] GeMoE: Gating Entropy is All You Need for Uncertainty-aware Adaptive Routing in MoE-based Large Vision-Language Models](https://en.papernotes.org/ECCV2026/multimodal_vlm/gemoe_gating_entropy_is_all_you_need_for_uncertainty-aware_adaptive_routing_in_m/)
- [\[NeurIPS 2026\] Beyond Prediction: Steering VLM Agents with Retrospective World Modeling](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/beyond_prediction_steering_vlm_agents_with_retrospective_world_modeling/)
- [\[NeurIPS 2026\] Steering Visual Generation in Unified Multimodal Models with Understanding Supervision](steering_visual_generation_in_unified_multimodal_models_with_understanding_super.md)

</div>

<!-- RELATED:END -->
