---
title: >-
  [Paper Note] Triggering Chain-of-Thought via Latent Feature Interventions in Large Language Models
description: >-
  [EMNLP 2026][llm_reasoning][Sparse Autoencoder] Using Sparse Autoencoders to identify reasoning-linked latent features and intervening at the first generation step induces coherent chain-of-thought behavior under direct prompting, approaching CoT accuracy with fewer tokens.
tags:
  - EMNLP 2026
  - llm_reasoning
  - Sparse Autoencoder
  - Chain-of-Thought
  - Activation Steering
date: 2026-11-08
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/EMNLP2026/llm_reasoning/triggering_chain_of_thought_via_latent_feature_interventions_in_large_language_m/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/EMNLP2026/llm_reasoning/triggering_chain_of_thought_via_latent_feature_interventions_in_large_language_m/) for clean math rendering, diagrams, and cross-venue search.

# Triggering Chain-of-Thought via Latent Feature Interventions in Large Language Models

**Conference**: EMNLP 2026  
**Paper**: [ACL Anthology](https://aclanthology.org/2026.emnlp-main.102/)  
**Code**: [https://github.com/Zhenghao-He/LatentCoT](https://github.com/Zhenghao-He/LatentCoT)  
**Area**: LLM Reasoning  
**Keywords**: Chain-of-Thought Triggering, Sparse Autoencoders, Activation Steering, Latent Feature Intervention, Causal Validation  
**Web**: [https://en.papernotes.org/EMNLP2026/llm_reasoning/triggering_chain_of_thought_via_latent_feature_interventions_in_large_language_m/](https://en.papernotes.org/EMNLP2026/llm_reasoning/triggering_chain_of_thought_via_latent_feature_interventions_in_large_language_m/)  

## TL;DR
By identifying reasoning-related sparse latent features via pretrained Sparse Autoencoders (SAEs), targeted residual steering on a single feature at the very first decoding step triggers multi-step chain-of-thought reasoning under direct prompting, matching standard CoT accuracy while generating substantially fewer tokens.

## Background & Motivation
Chain-of-Thought (CoT) prompting has become a cornerstone for boosting multi-step reasoning capabilities in large language models across arithmetic, symbolic, and logical benchmarks. Despite its ubiquitous empirical success, the internal computational mechanism that governs this behavior remains opaque: is verbal step-by-step rationalization strictly indispensable for the model's multi-step computation, or is prompt-based CoT merely an external vehicle that switches the network into an underlying, latent reasoning state?

If reasoning corresponds to an internal operational state, it should in principle be accessible via direct internal representation intervention rather than solely through surface-level linguistic prompting. Previous representation engineering approaches, such as Contrastive Activation Addition (CAA) and ActAdd, construct steering vectors by taking the mean difference between CoT and direct prompting activations. However, such dense steering directions inevitably entangle the genuine reasoning computation with prompt phrasing, punctuation, formatting artifacts, and output verbosity. Consequently, dense steering generalizes poorly across tasks and collapses completely when models encounter explicit prompt constraints like `<no_think>`.

To overcome the entanglement of dense representation interventions, this paper leverages Sparse Autoencoders (SAEs) to decompose hidden activations into interpretable, disentangled latent features. **Core idea: use pretrained SAEs to isolate latent features that causally drive reasoning mode, and inject a normalized residual perturbation into these features at the very first generation step under direct prompting, thereby triggering concise and reliable multi-step reasoning without explicit CoT prompts.**

## Method

### Overall Architecture
The framework operates as a two-stage pipeline: differential feature discovery and causal validation via latent steering. In the discovery phase, token activations at the first decoding step under direct and CoT prompting conditions are projected into sparse latent space using a pretrained SAE, isolating candidate features exhibiting the largest mean differential activation. In the causal validation phase, the model's residual stream is perturbed at the first generation step by injecting the decoded residual between steered and unsteered latent features, followed by unconstrained autoregressive decoding.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Direct Prompt Input<br/>p_dir and Question x"] --> B["Differential Feature Discovery<br/>Contrast CoT vs Direct to select Top-K SAE features"]
    B --> C["Normalized Residual Injection<br/>First-step pre-activation shift mapped back to hidden stream"]
    C --> D["First-Step Reasoning Trigger<br/>Shift initial token distribution and enter reasoning mode"]
    D --> E["Autoregressive Generation<br/>Emit concise multi-step reasoning and final answer"]
```

### Key Designs

**1. SAE-based Differential Feature Discovery: Disentangling Reasoning Signals from Surface Phrasing**
Standard contrastive activation difference vectors conflate reasoning dynamics with dataset- and prompt-specific linguistic quirks. To isolate genuine reasoning-related features, the authors pass hidden states $h_{l,t}^{(p)}$ through a pretrained SAE encoder $z_{l,t}^{(p)} = \phi(W_{enc} h_{l,t}^{(p)} + b_{enc})$. For questions sampled from training dataset $\mathcal{D}$, the latent representations are extracted at the first generation step ($t=1$) under direct prompting $p_{dir}$ and CoT prompting $p_{CoT}$. The feature-wise differential score is computed as:
$$\Delta z_k = \mu_k(p_{CoT}) - \mu_k(p_{dir}) = \frac{1}{|\mathcal{D}|}\sum_{x \in \mathcal{D}} \tilde{z}_k(x; p_{CoT}) - \frac{1}{|\mathcal{D}|}\sum_{x \in \mathcal{D}} \tilde{z}_k(x; p_{dir})$$
The candidate feature set $S_K$ is constructed by selecting the $K$ latent dimensions with the highest absolute differential scores $\sum_{k \in S} |\Delta z_k|$. This approach requires no supervision or learned probes, relying purely on the sparsity and monosemanticity of SAE features to discard prompt formatting noise.

**2. Normalized Pre-activation Intervention and Residual Injection: Unbiased Single-Step Steering**
Once candidate features are identified, intervention is applied additively to the SAE pre-activations $a_{l,t,k}(x)$ rather than multiplicatively, ensuring that inactive features can be externally ignited:
$$\tilde{a}_{l,t,k}^{steer}(x; S) = \begin{cases} a_{l,t,k}(x) + \alpha \cdot \mathbb{E}[|a_{l,t,k}(x)|], & k \in S \\ a_{l,t,k}(x), & k \notin S \end{cases}$$
where $\alpha$ is a scalar steering strength and $\mathbb{E}[|a_{l,t,k}(x)|]$ scales the perturbation to the feature's empirical activation magnitude. Furthermore, because SAEs incur reconstruction errors, directly replacing the hidden state with the decoded steered latent $\hat{h}^{steer} = W_{dec}\tilde{z}^{steer} + b_{dec}$ would inject severe reconstruction bias. The authors resolve this through a residual injection scheme:
$$\tilde{h}_{l,t}(x) = h_{l,t}(x) + \left(\hat{h}_{l,t}^{steer}(x) - \hat{h}_{l,t}(x)\right)$$
where $\hat{h}_{l,t}(x) = \text{Dec}(\phi(a_{l,t}(x)))$ is the unsteered reconstruction. This formulation isolates the exact perturbation induced by the target feature, preserving the baseline linguistic fluency of the frozen LLM.

**3. First-Token Reasoning Mode Trigger: Early Trajectory Redirection**
Temporal analysis reveals that reasoning-related SAE features exhibit an early-peaking trajectory that decays rapidly after the first few tokens. Consequently, the intervention is executed solely at the initial decoding step ($t=1$) at a mid-to-late transformer layer, leaving all subsequent autoregressive decoding steps completely unsteered. Intervening on just one top-ranked feature (e.g., #8629 for LLaMA-3.1-8B-Instruct or #13709 for LLaMA-3.3-70B-Instruct) alters the first-token probability distribution—suppressing direct numeric tokens and elevating discourse starters like "Let"—effectively pivoting the internal state into a coherent reasoning trajectory.

### Loss & Training
All evaluations are conducted in frozen inference mode. For LLaMA-3 (8B, 70B) and Gemma-3 (4B, 12B), publicly available pretrained SAE checkpoints from Goodfire and Gemma Scope 2 are used. For Qwen-3 models (0.6B, 4B), SAEs were trained from scratch on SmolLM2-135M-10B chunks using the `sparsify` library (Top-K sparsity $K=192$, latent dimension 26,624 on layer 29 for Qwen3-4B). Hyper-parameters include: LLaMA-3.1-8B steered at layer 19 on feature #8629 ($\alpha=15$); LLaMA-3.3-70B at layer 50 on feature #13709 ($\alpha=20$); Qwen3-4B at layer 29 across 5 features ($\alpha=70$); and Gemma-3-12B at layer 31 across 10 features ($\alpha=25$).

## Key Experimental Results

### Main Results
The framework is evaluated across six models from three families on GSM8K (grade-school math), GPQA Diamond (graduate-level science), and Big-Bench Hard (BBH logical deduction).

| Model | Strategy | GSM8K Acc. (%) (↑) | GSM8K #Tok (↓) | GPQA Acc. (%) (↑) | BBH Acc. (%) (↑) |
|---|---|---|---|---|---|
| LLaMA-3.1-8B-Instruct | Direct | 24.5 | 17±34 | 28.7 | 50.8 |
| LLaMA-3.1-8B-Instruct | Steered Direct | **73.3** | **83±53** | 28.2 | **61.6** |
| LLaMA-3.1-8B-Instruct | CoT | 79.3 | 234±70 | 20.7 | 77.2 |
| LLaMA-3.1-8B-Instruct | Steered CoT | 84.1 | 227±68 | 22.2 | 78.4 |
| LLaMA-3.3-70B-Instruct | Direct | 46.7 | 12±22 | 41.9 | 94.0 |
| LLaMA-3.3-70B-Instruct | Steered Direct | **88.8** | **53±30** | **44.9** | **93.6** |
| LLaMA-3.3-70B-Instruct | CoT | 96.1 | 268±63 | 19.7 | 100.0 |
| LLaMA-3.3-70B-Instruct | Steered CoT | 96.5 | 257±66 | 18.6 | 100.0 |
| Qwen3-4B | Direct | 34.5 | 32±25 | 32.8 | 83.2 |
| Qwen3-4B | Steered Direct | **60.0** | **141±127** | 27.7 | **88.4** |
| Qwen3-4B | CoT | 61.1 | 421±101 | 18.8 | 98.8 |
| Qwen3-4B | Steered CoT | 62.5 | 422±101 | 19.2 | 97.6 |
| Gemma-3-12B-Instruct | Direct | 18.2 | 5±2 | 32.3 | 86.4 |
| Gemma-3-12B-Instruct | Steered Direct | **70.9** | **101±98** | **33.3** | **95.6** |
| Gemma-3-12B-Instruct | CoT | 92.7 | 181±75 | 24.4 | 95.2 |
| Gemma-3-12B-Instruct | Steered CoT | 92.8 | 168±71 | 22.2 | 96.8 |

### Ablation Study
To validate the necessity of sparse decomposition over dense representation engineering, and to confirm the causal role of the identified features, the authors conduct dense-vs-sparse comparisons and feature suppression experiments.

**Dense Representation Steering vs. Sparse SAE Feature Steering under Direct Prompting**:

| Model | Strategy | GSM8K Acc. (%) | GSM8K #Tok | BBH Acc. (%) | BBH #Tok |
|---|---|---|---|---|---|
| LLaMA-3.1-8B-Instruct | Direct | 24.5 | 17±34 | 50.8 | 3±0 |
| LLaMA-3.1-8B-Instruct | Dense Steering | 68.4 | 88±65 | 56.0 | 3±0 |
| LLaMA-3.1-8B-Instruct | **SAE Feature Steering** | **73.3** | 83±53 | **61.6** | 53±29 |
| Qwen3-4B | Direct | 34.5 | 32±25 | 83.2 | 13±2 |
| Qwen3-4B | Dense Steering | 34.6 | 32±29 | 83.6 | 13±2 |
| Qwen3-4B | **SAE Feature Steering** | **60.0** | 141±127 | **88.4** | 74±138 |
| Gemma-3-4B-Instruct | Direct | 8.4 | 6±17 | 59.6 | 5±0 |
| Gemma-3-4B-Instruct | Dense Steering | 16.2 | 46±118 | 59.6 | 5±0 |
| Gemma-3-4B-Instruct | **SAE Feature Steering** | **74.0** | 243±158 | **65.6** | 191±203 |

**Suppression of Top-25 Reasoning Features under CoT Prompting (Qwen3-4B)**:

| Benchmark | Strategy | Accuracy (%) | Avg. Tokens | Note |
|---|---|---|---|---|
| GSM8K | CoT Baseline | 61.1 | 421 | Standard reasoning chain |
| GSM8K | CoT + Feature Suppression | **12.1** | 479 | Accuracy drops by 49.0% while output remains verbose |
| BBH | CoT Baseline | 98.8 | 458 | Standard logical deduction |
| BBH | CoT + Feature Suppression | **62.8** | 401 | Substantial 36.0% degradation |
| GPQA | CoT Baseline | 18.8 | 510 | Knowledge-retrieval heavy task |
| GPQA | CoT + Feature Suppression | 21.7 | 476 | Slight gain, confirming CoT offers little benefit here |

### Key Findings
- **Sparse Feature Steering Outperforms Dense Steering**: SAE-based intervention consistently exceeds dense representation steering across all setups. Under strict `<no_think>` prompt tags on Qwen3-4B, dense steering fails entirely (34.5% to 34.6%), whereas SAE steering bypasses the prompt suppression to attain 60.0%.
- **Causal Necessity Confirmed by Suppression**: Suppressing the identified SAE features during CoT generation slashes GSM8K accuracy from 61.1% to 12.1%. Crucially, the response length does not collapse (479 tokens vs. 421 tokens), proving that verbose superficial formatting without active reasoning latents is insufficient for problem-solving.
- **Disentangled from Superficial Discourse Markers**: Under a "Pseudo-CoT" prompt that explicitly forces formatting words ("First", "Next", "Therefore") without calculations, the reasoning feature activation drops below direct prompting levels. Conversely, varied prompts encouraging thought ("Explain how", "Think carefully") activate the feature strongly.
- **Reasoning Feature as a State Switch, Not a Correctness Predictor**: Point-biserial correlation analysis demonstrates that feature activation strongly distinguishes CoT mode from direct mode ($r=0.14, p=0.006$), but exhibits no correlation with correctness within a given mode ($r=-0.02, p=0.80$ under CoT). The feature operates as a gate switch that engages reasoning machinery rather than injecting correct answers.

## Highlights & Insights
- **Single Latent Feature as a Global Trigger**: Steering a single monosemantic feature (e.g., #13709 on LLaMA-3.3-70B) at step 1 suffices to induce multi-step reasoning, cutting token expenditure to a fraction of standard CoT (53 tokens vs. 268 tokens on GSM8K).
- **Residual Correction for Clean Steering**: By subtracting the reconstructed baseline activation $\hat{h}$ before injecting the steered reconstruction $\hat{h}^{steer}$, the authors provide a principled template for avoiding SAE reconstruction artifacts in activation engineering.
- **Cross-Task Generality of Internal Triggers**: Features discovered on GSM8K transfer effectively to BBH logical tasks. Even features extracted from GPQA transfer to GSM8K and BBH, indicating that language models share a unified internal reasoning trigger across disparate domains.

## Limitations & Future Work
- **Partial Disentanglement**: The authors emphasize that SAE features only achieve partial disentanglement between computation and verbalization, and do not represent isolated, standalone reasoning modules.
- **Task Scope Limitations**: On knowledge-intensive retrieval tasks such as GPQA, multi-step steering yields marginal gains and sometimes causes the model to refuse generation.
- **Future Directions**: Exploring dynamic, test-time compute budget allocation by coupling continuous soft-thought steering with adaptive reinforcement learning controllers.

## Related Work & Insights
- **vs ActAdd / CAA (Rimsky et al., 2024; Turner et al., 2024)**: Traditional activation addition operates on dense residual vectors, capturing extraneous formatting artifacts; SAE-based steering isolates pure computation-linked latent dimensions.
- **vs Implicit CoT / SoftCoT (Deng et al., 2023; Xu et al., 2025)**: Implicit reasoning methods generally require fine-tuning or distillation to learn continuous thoughts; this work achieves training-free, zero-shot latent steering on frozen foundation models.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Establishes for the first time that multi-step CoT reasoning can be causally triggered via sparse latent feature intervention.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorous coverage across 6 models, 3 families, dense baselines, bidirectional causal ablations (steering & suppression), and pseudo-CoT controls.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear exposition, elegant math formulation, and transparent discussion of limitations and mechanistic nuances.
- Value: ⭐⭐⭐⭐⭐ Provides profound mechanistic interpretability insights and practical opportunities for efficient, low-overhead test-time compute.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] Are Reasoning LLMs Robust to Interventions on Their Chain-of-Thought?](../../ICLR2026/llm_reasoning/are_reasoning_llms_robust_to_interventions_on_their_chain-of-thought.md)

</div>

<!-- RELATED:END -->
