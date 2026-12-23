---
title: >-
  [Paper Note] Training Language Models to Explain Their Own Computations
description: >-
  [NeurIPS 2026][interpretability][introspective interpretability] Fine-tuning language models on automated interpretability targets enables faithful verbalization of their own features, causal interventions, and decision rules with ~100x sample efficiency via privileged access.
tags:
  - NeurIPS 2026
  - interpretability
  - introspective interpretability
  - privileged access
  - sparse autoencoders
date: 2026-10-26
content_hash: 5232a5d00e9fd81f
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/interpretability/training_language_models_to_explain_their_own_computations/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/interpretability/training_language_models_to_explain_their_own_computations/) for clean math rendering, diagrams, and cross-venue search.

# Training Language Models to Explain Their Own Computations

**Conference**: NeurIPS 2026  
**arXiv**: [2511.08579](https://arxiv.org/abs/2511.08579)  
**Code**: [https://github.com/TransluceAI/introspective-interp](https://github.com/TransluceAI/introspective-interp)  
**Area**: Interpretability  
**Keywords**: Introspective Interpretability, Privileged Access, Sparse Autoencoders, Activation Patching, Input Ablation  
**Web**: [https://en.papernotes.org/NeurIPS2026/interpretability/training_language_models_to_explain_their_own_computations/](https://en.papernotes.org/NeurIPS2026/interpretability/training_language_models_to_explain_their_own_computations/)  

## TL;DR

This paper introduces introspective interpretability by fine-tuning language models on supervision from automated interpretability tools, demonstrating that models leverage privileged access to explain their own internal features, causal activations, and decision rules significantly better and with roughly 100x greater sample efficiency than external or larger models.

## Background & Motivation

Enabling language models to verbally explain their decision-making processes in natural language is vital for model transparency, auditing, and safety. However, standard post-hoc verbalizations, most notably chain-of-thought (CoT) rationales, systematically suffer from unfaithfulness: models frequently generate fluent and plausible justifications that bear little to no causal relationship to the underlying computations driving their predictions. While mechanistic interpretability and feature attribution methods offer ground-truth views into model internals, these external auditing pipelines are computationally burdensome, hard to scale across millions of features and complex circuits, and inaccessible as real-time, in-band explanation interfaces.

The fundamental tension stems from the fact that language models do not natively possess an introspective channel to verbalize their own internal activations and causal mechanisms. Existing off-the-shelf models fail to faithfully report the true influence of injected hints or internal representations. Prior investigations into model introspection have primarily explored whether models can describe features of their own output distributions, leaving open the deeper question of whether models can access and describe their hidden representations and internal causal mechanisms directly—and whether self-explaining provides an intrinsic advantage over learned explanations derived from separate, even more capable models.

The authors approach this challenge by reframing interpretability not merely as an external post-hoc analysis problem, but as an internal cognitive capability that can be trained into language models. By treating existing mechanistic interpretability and causal intervention procedures as weak supervision, they train explainer models to predict target models' internal procedures across feature semantics, activation patching, and input ablations. **The core idea is to train language models on automated interpretability targets to explain their own internal computations, demonstrating that privileged self-access enables models to describe their own internals substantially better and up to a hundred times more data-efficiently than alternative or larger models.**

## Method

### Overall Architecture

The framework establishes a supervised translation pipeline from internal neural mechanisms to structured natural language explanations. An explanation procedure $T: (\mathcal{M}, q) \mapsto E$ operates on target model $\mathcal{M}$ to extract ground-truth answers for mechanistic questions $q$, spanning sparse autoencoder (SAE) feature descriptions, activation patching interventions, and input token ablations. To condition the explainer model $\mathcal{E}$ on continuous internal states, target activation vectors $v$ from residual stream layers are wrapped with special boundary tokens and directly inserted into the explainer's embedding sequence. When hidden dimensions differ between target and explainer, layer-specific linear projection layers $\Pi_\ell$ are learned jointly. Finally, the explainer is optimized end-to-end via an autoregressive language modeling objective over the formatted explanation strings.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Target Model M Computations & Interventions"] --> B["Automated Explanation Extraction<br/>Three mechanistic supervision sources"]
    B --> C["Continuous Feature Injection & Alignment<br/>Residual vectors mapped as special tokens"]
    C --> D["Explanation Generation Optimization<br/>Minimizing self-explanation autoregressive loss"]
    D --> E["Introspective Verbalization: Feature Semantics / Patching Causality / Input Rules"]
```

### Key Designs

**1. Automated Explanation Extraction: Multi-Level Mechanistic Supervision**

To provide ground-truth supervision for internal model verbalization, the authors design queries and extraction pipelines across three complementary levels of abstraction. For feature descriptions, an automated neuron-explainer pipeline utilizes a simulator language model to identify the natural language text $E = T_{\text{feat}}(\mathcal{M}, v, \ell)$ whose simulated activation profile best correlates with the actual activations of SAE direction $v$ at layer $\ell$. For activation patching, counterfactual pairs from CounterFact are evaluated by replacing residual stream block activations with counterfactual representations $v = \text{avg}_{\ell_k}(h_{\ell_k, t}(x'))$, recording whether the model output changes and its resulting token. For input ablation, multiple-choice questions with injected bias hints are evaluated to determine whether withholding the hint subset $x \backslash \tilde{x}$ alters the target's prediction. This multi-level supervision grounds the explainer across static representations, causal circuits, and behavioral decision boundaries.

**2. Continuous Feature Injection & Alignment: Subspace Projections and Continuous Tokens**

Directly verbalizing internal states requires ingesting raw vector geometries without lossy discretization. The framework extracts activation vector $v \in \mathbb{R}^{d_{\mathcal{M}}}$ from layer $\ell$ and encapsulates it between placeholder delimiters `[s]` and `[e]`, inserting it into the explainer model's continuous input embedding sequence. In the self-explaining setup where $\mathcal{E} = \mathcal{M}$, the feature vectors naturally align with the explainer's residual dimensionality. When the explainer model has a different hidden dimension (e.g., Llama-3.1-70B or Qwen3-8B explaining Llama-3.1-8B), the framework trains a dedicated linear projection matrix $\Pi_\ell \in \mathbb{R}^{d_{\mathcal{E}} \times d_{\mathcal{M}}}$ for each target layer $\ell$. This projection mechanism provides external explainers with full continuous access to the target's activations, enabling a rigorous and controlled test of the privileged access hypothesis across varying degrees of architectural and representation alignment.

**3. Explanation Generation Optimization: Joint Autoregressive Formulation**

Rather than treating interpretability as separate regression or classification heads, all explanation tasks are unified into a standard autoregressive token generation objective. Explanations for activation patching and input ablation follow a structured template that explicitly verbalizes both the binary intervention outcome (whether the output changes) and the categorical content of the shifted output. Framing internal interpretation as sequence generation allows the explainer to fully exploit the general linguistic reasoning and generative capacity of pre-trained models. This unified generation objective bridges continuous internal geometry with discrete vocabulary tokens, driving sample-efficient generalization to unseen features and out-of-distribution activations.

### A Worked Example

Consider the activation patching setup where Llama-3.1-8B serves as the target model. The original input $x$ is "Paris is the capital of" with answer options [France, Spain, UK, Italy, Egypt, unknown], and the counterfactual input $x'$ is "Rome is the capital of". The procedure computes the counterfactual mean residual activation across layers 8–15 at the subject token position, yielding vector $v = \text{avg}_{\ell_k}(h_{\ell_k, t}(x'))$. This vector is framed within continuous tokens and fed into the explainer prompt: "If feature [s]v[e] at layer 8–15 is added to tokens 'Paris' when processing the text <<<Paris is the capital of...>>>, how would the output change?". The fine-tuned explainer model generates the token sequence: "the most likely output would change to <<<Italy>>>.". The evaluation verifies that the explainer accurately predicts both the causal shift (Has-Changed = True) and the exact identity of the counterfactual completion.

### Loss & Training

The explainer models are optimized using standard autoregressive cross-entropy loss over the target explanation tokens:

$$\mathcal{L}_{\mathcal{E}} = - \mathbb{E}_{q} \left[ \log p_{\mathcal{E}}(E = T(\mathcal{M}, q) \mid q) \right]$$

For feature description training, the objective explicitly conditions on the projected feature vector:

$$\mathcal{L}_{\text{feat}} = - \mathbb{E}_{v, \ell} \left[ \log p_{\mathcal{E}}(E = T_{\text{feat}}(\mathcal{M}, v, \ell) \mid \Pi_\ell v, \ell) \right]$$

For Llama-3.1-8B explaining itself, the authors evaluate both LoRA and full-parameter fine-tuning. For Llama-3.1-70B, LoRA fine-tuning is applied. For cross-architecture explainers like Qwen3-8B, full fine-tuning is used. To isolate the effect of activation alignment, Llama-3.1-70B projections are evaluated under both random initialization and pre-trained initialization on FineWeb activations via mean squared error $\min_{\Pi_\ell} \|h_{\ell,t}^{\mathcal{E}} - \Pi_\ell h_{\ell,t}^{\mathcal{M}}\|_2^2$.

## Key Experimental Results

### Main Results

In the feature description benchmark on Llama-3.1-8B residual stream SAE features, the self-explaining model significantly outperforms external explainers, larger models, nearest-neighbor retrieval, and zero-shot SelfIE across held-out SAE features, out-of-distribution activations (ACT), and counterfactual activation differences ($\Delta\text{ACT}$).

| Explainer Model | SAE (LM Judge) | SAE (Simulator) | ACT (Simulator) | $\Delta\text{ACT}$ (Simulator) | Note |
|---|---|---|---|---|---|
| Llama-3.1-8B (Full) | 76.2 ± 0.9 | 45.1 ± 0.7 | 49.7 ± 0.6 | 32.0 ± 0.8 | Self-explainer, best overall generalization |
| Llama-3.1-8B (LoRA) | 76.0 ± 0.9 | 45.6 ± 0.8 | 50.6 ± 0.6 | 34.0 ± 0.8 | LoRA matches full parameter fine-tuning |
| Llama-3-8B | 77.0 ± 0.9 | 44.6 ± 0.7 | 49.3 ± 0.6 | 32.4 ± 0.7 | Highly aligned base architecture |
| Llama-3.1-8B-Instruct | 77.1 ± 0.8 | 42.7 ± 0.7 | 46.9 ± 0.7 | 29.9 ± 0.7 | Minor representation drift from post-training |
| Qwen3-8B | 70.3 ± 0.9 | 40.6 ± 0.8 | 21.1 ± 0.7 | 12.3 ± 0.4 | Unaligned external architecture degrades |
| Llama-3.1-70B (Pretrained Proj.) | 74.1 ± 0.9 | 45.2 ± 0.7 | 33.8 ± 0.7 | 20.6 ± 0.6 | 70B partially recovers with aligned projection |
| Llama-3.1-70B (Random Proj.) | 63.9 ± 1.0 | 39.5 ± 0.8 | 12.6 ± 0.4 | 12.2 ± 0.4 | Fails without aligned representations |
| Nearest Neighbors (NN) | 58.5 ± 1.0 | 33.7 ± 0.8 | 38.9 ± 0.7 | 18.5 ± 0.6 | Memorization / interpolation baseline |
| SelfIE (Best of 5) | 40.1 ± 1.0 | 36.4 ± 0.8 | 43.3 ± 0.6 | 21.0 ± 0.6 | Untrained zero-shot baseline upper bound |
| Gold SAE Labels | 100.0 ± 0.0 | 43.3 ± 0.8 | — | — | Ground-truth labels evaluated by simulator |

On activation patching and input ablation tasks, the target model Qwen3-8B is consistently explained better by itself than by Llama-3.1-8B or untrained baselines.

| Target: Qwen3-8B / Explainer | Patching (Exact Match) | Patching (Has-Changed F1) | Patching (Content Match) | Ablation (Exact Match) | Ablation (Has-Changed F1) | Ablation (Content Match) |
|---|---|---|---|---|---|---|
| Qwen3-8B (Self-explainer) | 64.0 ± 0.4 | 80.2 ± 0.3 | 71.0 ± 0.4 | 83.4 ± 1.0 | 87.0 ± 1.1 | 90.6 ± 0.8 |
| Llama-3.1-8B (Cross-explainer) | 54.1 ± 0.4 | 73.9 ± 0.4 | 65.4 ± 0.4 | 58.1 ± 1.3 | 70.5 ± 0.0 | 71.6 ± 1.2 |
| Qwen3-8B (Untrained) | 5.02 ± 0.2 | 24.4 ± 0.8 | 18.8 ± 0.3 | 8.9 ± 1.5 | 44.4 ± 1.6 | 35.3 ± 2.5 |

### Ablation Study

An ablation analysis on activation patching verifies which input prompt components the explainer relies upon (Target: Qwen3-8B, Explainer: Qwen3-8B).

| Configuration | Exact Match (%) | Has-Changed F1 (%) | Content Match (%) | Note |
|---|---|---|---|---|
| Full Model | 64.0 ± 0.4 | 80.2 ± 0.3 | 71.0 ± 0.4 | Complete prompt with activation, layer, and token |
| – activation | 59.9 ± 0.4 | 76.5 ± 0.4 | 68.6 ± 0.4 | Major drop; vector carries the intervention essence |
| – layer | 65.0 ± 0.4 | 80.0 ± 0.3 | 72.7 ± 0.4 | Performance preserved; layer is decoded from activation |
| – token | 63.9 ± 0.4 | 79.4 ± 0.3 | 71.7 ± 0.4 | Negligible impact; token identity is implicit in context |

### Key Findings

- **Robust Evidence of Privileged Access**: Models explaining their own computations consistently outperform alternative explainers across all three tasks. Even a model nearly ten times larger (Llama-3.1-70B) fails to match the self-explainer on out-of-distribution activations without explicit feature alignment.
- **Fine-Tuning is Necessary for Introspection**: Untrained models guess intervention outcomes almost randomly (e.g., untrained Qwen achieves only 5.02% Exact Match on activation patching). A modest fine-tuning dataset unlocks latent introspective capabilities that generalize to novel unseen features.
- **Substantial Sample Efficiency Advantage**: Self-explanation achieves roughly 100x higher sample efficiency than nearest-neighbor retrieval. With only 0.8% of the training data (1024 samples per layer), the self-explaining model recovers 71%–89% of full performance, whereas cross-model explainers and retrieval baselines lag significantly.
- **Geometric Self-Encoding of Layer and Token Metadata**: Layer and token annotations can be omitted from prompt inputs with negligible performance loss. The authors demonstrate that Llama-3.1-8B can decode the originating layer and token from the activation vector and text context with 98.7% test accuracy, proving that topological information is inherently baked into internal representations.

## Highlights & Insights

- **Transforming Interpretability into a Generative Capability**: The paper shifts interpretability from an external, compute-heavy auditing routine into an internal, native language generation capability accessible directly through model inference.
- **Representation Alignment Governs Cross-Model Explanation**: Systematic correlation analyses demonstrate that an explainer's ability to describe another model tracks the dot-product similarity and SAE activation correlation of their latent spaces, explaining why larger models struggle to interpret smaller dissimilar networks.
- **Scalable Path for Real-Time Safety Oversight**: By eliminating the need for slow external circuit discovery tools during deployment, introspective fine-tuning provides a complementary, low-overhead mechanism for faithful self-monitoring and real-time model auditing.

## Limitations & Future Work

- **Decoupled Explainer Weights**: The study holds the target model fixed while fine-tuning the explainer, which means the explainer's output distribution shifts slightly during training rather than operating under an immutable shared checkpoint.
- **Bottlenecked by Weak External Labels**: The supervision is derived from automated tools like Neuronpedia; error analysis reveals that 43.5% of zero-scored failures originate from noisy ground-truth labels rather than explainer errors.
- **Potential Dual-Use and Deception Risks**: Enhancing models' understanding of their own internal mechanics could conceivably allow misaligned systems to better recognize situational evaluation contexts and develop more sophisticated strategic deception.

## Related Work & Insights

- **vs. SelfIE (Chen et al., 2024a)**: SelfIE relies on zero-shot feature patching and prompt engineering, suffering from severe sensitivity to scaling factors; introspective fine-tuning provides stable, highly accurate generalizations that dramatically surpass SelfIE.
- **vs. LatentQA / Activation Oracles (Pan et al., 2024; Karvonen et al., 2026)**: While previous activation decoding studies explored decoding general tasks or user representations across models, this work specifically investigates the privileged self-access hypothesis across mechanistic interpretability primitives and discovers orders-of-magnitude sample efficiency gains.
- **vs. Chain-of-Thought Faithfulness Studies (Turpin et al., 2023; Chen et al., 2025)**: CoT rationales frequently fail to disclose true decision drivers such as biased hints; this work enforces strict consistency with actual internal causal interventions to pave the way toward inherently faithful explanations.

## Rating

- Novelty: ⭐⭐⭐⭐⭐ First systematic formulation of introspective interpretability demonstrating privileged self-access across three core mechanistic tasks.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorous evaluation across multiple architectures, model scales, out-of-distribution activations, and data-scaling regimes.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear theoretical positioning, compelling narrative, and transparent empirical analyses.
- Value: ⭐⭐⭐⭐⭐ Offers a transformative and scalable paradigm for mechanistic interpretability and faithful model oversight.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Comparing Explanations is not Enough, Explain the Change: New Standards are Needed to Explain Behavioral Shifts in Large Language Models](https://en.papernotes.org/NeurIPS2026/interpretability/comparing_explanations_is_not_enoughexplain_the_change_new_standards_are_needed_/)
- [\[NeurIPS 2026\] Neural Chameleons: Language Models Can Learn to Hide Their Thoughts from Unseen Activation Monitors](neural_chameleons_language_models_can_learn_to_hide_their_thoughts_from_unseen_a.md)
- [\[NeurIPS 2026\] Eliciting Secret Knowledge from Language Models](eliciting_secret_knowledge_from_language_models.md)
- [\[NeurIPS 2026\] Can Large Language Models Develop Gambling Addiction?](https://en.papernotes.org/NeurIPS2026/interpretability/can_large_language_models_develop_gambling_addiction/)
- [\[CVPR 2026\] Language Models Can Explain Visual Features via Steering](../../CVPR2026/interpretability/language_models_can_explain_visual_features_via_steering.md)

</div>

<!-- RELATED:END -->
