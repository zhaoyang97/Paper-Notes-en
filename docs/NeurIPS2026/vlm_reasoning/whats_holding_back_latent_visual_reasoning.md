---
title: >-
  [Paper Note] What’s Holding Back Latent Visual Reasoning?
description: >-
  [NeurIPS 2026][VLM Reasoning][Latent Visual Reasoning] A causal and geometric analysis revealing that current VLMs bypass continuous latent tokens due to trivial subregion training data and suffer from severe representation collapse during inference.
tags:
  - NeurIPS 2026
  - VLM Reasoning
  - Latent Visual Reasoning
  - Visual Chain-of-Thought
  - Representation Collapse
date: 2026-10-30
content_hash: 260518445neurips
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/vlm_reasoning/whats_holding_back_latent_visual_reasoning/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/vlm_reasoning/whats_holding_back_latent_visual_reasoning/) for clean math rendering, diagrams, and cross-venue search.

# What’s Holding Back Latent Visual Reasoning?

**Conference**: NeurIPS 2026  
**arXiv**: [2605.18445](https://arxiv.org/abs/2605.18445)  
**OpenReview**: [https://openreview.net/forum?id=xLMXsTUIOX](https://openreview.net/forum?id=xLMXsTUIOX)  
**Code**: [https://github.com/AGViveiros/LanteRn](https://github.com/AGViveiros/LanteRn)  
**Area**: VLM Reasoning  
**Keywords**: latent visual reasoning, visual chain-of-thought, latent bypass problem, representation collapse, multimodal large language models  
**Web**: [https://en.papernotes.org/NeurIPS2026/vlm_reasoning/whats_holding_back_latent_visual_reasoning/](https://en.papernotes.org/NeurIPS2026/vlm_reasoning/whats_holding_back_latent_visual_reasoning/)  

## TL;DR
This paper systematically assesses continuous latent visual reasoning in vision-language models, uncovering through causal interventions and geometric probes that models routinely bypass latent tokens due to trivial training data and suffer from severe representation collapse during inference.

## Background & Motivation
When tackling complex visual and spatial challenges, humans naturally rely on mental simulation and visual imagery transformations—such as mental rotation and localized visual focus—rather than reasoning purely through linguistic symbols. Inspired by this cognitive phenomenon, several recent works on Vision-Language Models (VLMs) have pioneered continuous latent visual reasoning. By inserting continuous latent tokens between special delimiters as intermediate "visual imagination" steps, representative frameworks like LVR, Monet, ILVR, and LanteRn aim to construct a visual Chain-of-Thought (Visual CoT) capable of manipulating rich spatial structures beyond discrete textual representations.

However, existing literature has predominantly evaluated these methods based on coarse downstream QA accuracy, leaving the exact functional role of these continuous latent tokens as an unexamined black box. Do these latent states truly encode task-relevant geometric or semantic abstractions? Do they exert a genuine causal impact on the final prediction? Crucially, would the model maintain its accuracy if these latent tokens were entirely stripped away, skipped, or replaced with random noise? Without rigorous causal testing, observed performance gains cannot be definitively attributed to internal visual reasoning.

By conducting systematic causal interventions across four representative off-the-shelf latent reasoning models, this work uncovers a striking phenomenon: substituting generated latent tokens with uninformative placeholders—such as constant zeros, Gaussian white noise, unrelated image patches, or skipping the latent pathway altogether—leaves model accuracy largely intact and occasionally even slightly improved. Furthermore, conditioning models on ground-truth intermediate representations (oracle latents) yields negligible performance gains on standard benchmarks. **Core idea: this paper reveals two fundamental bottlenecks holding back latent visual reasoning—the "latent bypass problem," where trivial subregion-based supervision allows models to ignore latent pathways during training, and "latent representation collapse," where inference-time generated latents collapse into an isotropic, narrow subspace incapable of matching diverse oracle representations.**

## Method

### Overall Architecture
Latent visual reasoning models typically augment autoregressive decoding by delimiting a continuous latent reasoning block with special tokens $L_s$ (latent_start) and $L_e$ (latent_end). Upon generating $L_s$, the model bypasses the language modeling projection head and autoregressively generates $K$ continuous latent vectors $\hat{\bm{z}} = \{\hat{\bm{z}}_1, \dots, \hat{\bm{z}}_K\}$. Once the budget is exhausted, an $L_e$ token is inserted, and the model resumes standard discrete text generation conditioned jointly on input tokens and intermediate latents.

To dissect this paradigm, the paper establishes a comprehensive diagnostic framework spanning causal do-calculus interventions, counterfactual dataset design, and latent geometric manifold probing. It first measures the causal necessity of latent states via replacement tests and oracle injection, isolates input redundancy through masked training and synthetic Tetris mental rotation tasks, and quantitatively characterizes manifold degeneracy via retrieval accuracy, unrelated self-generated preference, and inter-step cosine similarity.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input Image & Question<br/>[x, text]"] --> B["Causal Intervention Analysis<br/>probe latent bypass problem"]
    B --> C["Diagnostic Task Verification<br/>enforce non-trivial visual transformations"]
    C --> D["Latent Geometric Collapse Diagnosis<br/>quantify retrieval & USP metrics"]
    D --> E["Bottleneck Attribution & Guidelines<br/>informative supervision + precise generation"]
```

### Key Designs

**1. Causal Intervention Analysis: probing latent causal necessity via severe replacements**
To challenge the assumption that correlation implies functional reasoning, this framework designs a rigorous do-calculus intervention protocol on the continuous latent pathway. Once the model predicts latent states $\hat{\bm{z}}$, generation is intercepted and substituted with non-informative continuous vectors $\bm{z}'$, evaluating $P_\theta(y \mid \text{do}(\bm{z}=\bm{z}'), \bm{x})$. Four rigorous intervention baselines are evaluated: in-distribution unrelated image crops (Random Subregion, preserving feature statistics while purging task relevance), constant vectors (Zeros: $\bm{z}'=[L_s, \mathbf{0}_{1:K}, L_e]$), Gaussian white noise (Noise: $\epsilon_k \sim \mathcal{N}(0, 1)$), and immediate termination of the latent pathway (Skip Latents: $\bm{z}'=[L_s, L_e]$). If a model maintains its original accuracy under an intervention $\bm{z}'$ devoid of answer information, it formally proves that latent tokens play no causal role in the final prediction.

**2. Diagnostic Task Verification: forcing latent dependence via non-trivial visual transformations**
To understand why models bypass latents on standard benchmarks, the paper proposes two controlled experimental settings: Masked Training and a synthetic Tetris-like geometric rotation analogy task. On standard datasets like VisCoT, intermediate helper images consist merely of bounding box crops from the original input; because global image features already contain this information, the lossy latent channel offers no auxiliary predictive utility. Indeed, a Pause Tokens baseline that consumes equivalent computation steps without visual features achieves identical accuracy (79%) to oracle latents. In contrast, Masked Training physically blacks out the helper subregions in the original image, eliminating shortcut pathways. Furthermore, the Tetris dataset requires deducing the geometric rotation between polyominoes A and B and applying it to shape C, with intermediate images depicting grayscale rotational transitions. Because the transformed state cannot be extracted from input patches via trivial hard attention, the model is compelled to causally rely on the latent pathway.

**3. Latent Geometric Collapse Diagnosis: quantifying manifold degradation in generated latents**
Even if a model learns to rely on oracle representations, generating high-fidelity continuous latents autoregressively at inference time presents severe challenges. The paper develops three quantitative geometric probes:
- **Retrieval Accuracy (Retrieval @k)**: computes the cosine similarity between predicted latents $\hat{\bm{z}}^{(i)}$ and all test oracle latents $\bm{z}^{*(1:N)}$ to measure cross-modal target alignment;
- **Unrelated Self-generated Preference (USP)**: measures the probability that a predicted latent is closer to an unrelated predicted latent than to its corresponding ground-truth oracle:
$$\text{USP} = \mathbb{E}_{i, j \neq i} \left[ \mathbb{1}\left( \text{sim}(\hat{\bm{z}}^{(i)}, \hat{\bm{z}}^{(j)}) > \text{sim}(\hat{\bm{z}}^{(i)}, \bm{z}^{*(i)}) \right) \right]$$
- **Inter-step and Inter-sample Cosine Similarity**: tracks similarity across consecutive latent decoding steps $t \to t+1$ and across different test samples, evaluating whether representations degenerate into a narrow isotropic cone over time.

### A Worked Example
The Tetris geometric rotation analogy task illustrates how latent representations behave under different settings:
- **Input Instance**: Image A contains hexomino `H_Tbig`, Image B shows its $270^\circ$ clockwise rotation; Image C presents pentomino `Y5`. Four multiple-choice options include alternative rotations and reflections.
- **Oracle Injection**: When the grayscale $270^\circ$ intermediate rotation image is encoded into $K=8$ continuous latent tokens and fed as context, the model effectively uses the spatial abstraction to select option (a), achieving an accuracy of 86.0%.
- **Causal Intervention Response**: Replacing oracle latents with random intermediate images drops accuracy to 30.0%; Gaussian noise degrades it to 26.0%; and zero vectors reduce it to 25.0% (random chance across four options).
- **Inference-Time Collapse**: When the model autoregressively generates its own latents (Standard Inference), representations collapse to an uninformative mean cluster (Top-1 retrieval against the true oracle is below 1%), yielding an accuracy of only 33.0%.

### Loss & Training
Continuous latent visual reasoning models typically undergo a two-stage training recipe. Stage 1 jointly optimizes next-token prediction cross-entropy and continuous latent alignment:
$$\mathcal{L} = -\frac{1}{T}\sum_{t=1}^{T}\log P_\theta(y_t \mid y_{<t}, \bm{z}, \bm{x}) + \gamma \frac{1}{K}\sum_{k=1}^{K}\ell(\hat{\bm{z}}_k, \bm{z}_k^*)$$
where $\gamma$ weights the alignment objective (typically 0.05 to 0.1), $K$ is the latent token count, and $\ell$ denotes mean squared error (MSE) or cosine distance. Under teacher forcing, $\bm{z}$ is instantiated as $\bm{z}^*$, whereas free-running setups use $\hat{\bm{z}}$. In Stage 2, the alignment loss is removed, and task performance is optimized via reinforcement learning (e.g., GRPO) applied exclusively to discrete output text tokens.

## Key Experimental Results

### Main Results
Performance on VisCoT across four representative architectures under standard inference, oracle latent conditioning, and four non-informative causal interventions (% accuracy):

| Model | Stage | Standard Inference | Oracle Latents | Random Subregion | Noise | Zeros | Skip Latents |
|---|---|---|---|---|---|---|---|
| ILVR (7B) | SFT | 62.0 | 63.0 | 64.0 | 61.0 | 59.0 | 60.0 |
| ILVR (7B) | RL | 73.0 | 77.0 | 73.0 | 74.0 | 76.0 | 78.0 |
| LVR (7B) | RL | 83.0 | 83.0 | 82.0 | 82.0 | 82.0 | 82.0 |
| LanteRn (3B) | SFT | 78.0 | 79.0 | 78.0 | 80.0 | 79.0 | 79.0 |
| LanteRn (3B) | RL | 83.0 | 86.0 | 81.0 | 82.0 | 85.0 | 83.0 |
| Monet (7B) | SFT | 76.0 | 77.0 | 75.0 | 71.0 | 41.0 | 78.0 |

Across BLINK (spatial perception) and V*Bench (fine-grained visual grounding), intervention results show an identical pattern: for every model-dataset pair, there is always at least one non-informative dummy token intervention that maintains accuracy within 2 percentage points of standard inference (e.g., LanteRn-3B-RL achieves 82.0% on V*Bench under standard inference, 80.0% with zeros, and 78.0% with skipped latents).

### Ablation Study
To verify how intermediate information content modulates latent dependence, Table 2 and Table 3 compare standard training, masked training, and a computation-matched Pause Tokens baseline on VisCoT and Tetris analogy reasoning:

| Evaluation Setting / Task | VisCoT (Std.) | VisCoT (Masked) | Tetris Rotation Analogy | Note |
|---|---|---|---|---|
| Oracle Latents | 79.0% | 75.0% | 86.0% | conditioning on ground-truth intermediate latents |
| Standard Inference | 78.0% | - | 33.0% | autoregressively generated latent tokens |
| Pause Tokens Baseline | 79.0% | 59.0% | 34.0% | dummy tokens consuming equivalent compute |
| Random Subregion / Inter. | 78.0% | 61.0% | 30.0% | task-irrelevant in-distribution intermediate features |
| Noise (Gaussian) | 79.0% | 59.0% | 26.0% | Gaussian white noise injection |
| Zeros (Constant) | 80.0% | 59.0% | 25.0% | constant zero vectors (chance level = 25%) |

Geometric manifold analysis comparing predicted latents against oracle representations on held-out samples:

| Model | Retrieval@1 ↑ | Retrieval@5 ↑ | Retrieval@10 ↑ | USP (%) ↓ | Sim. Within Pred | Sim. Within Oracle |
|---|---|---|---|---|---|---|
| ILVR (7B) | 0.3% | 3.8% | 6.9% | 99.0% | 0.82 | 0.33 |
| LVR (7B) | 3.3% | 6.3% | 10.0% | 99.6% | 0.85 | 0.22 |
| LanteRn SFT (3B) | 0.3% | 4.3% | 6.3% | 100.0% | 0.98 | 0.60 |
| LanteRn RL (3B) | 0.3% | 3.0% | 5.7% | 100.0% | 0.97 | 0.60 |
| Monet SFT (7B) | 1.0% | 2.7% | 7.0% | 100.0% | 0.91 | 0.96 |
| Monet RL (7B) | 2.0% | 2.7% | 7.0% | 100.0% | 0.91 | 0.96 |
| Random Baseline | 0.3% | 1.6% | 3.3% | 50.0% | - | - |

### Key Findings
- **The latent bypass problem is pervasive**: across existing benchmarks, all four models (under both SFT and RL) fail to meaningfully condition on latent tokens. Replacing latents with arbitrary noise or zero vectors yields performance matching standard inference.
- **Trivial subregion supervision induces bypass**: intermediate crops in current datasets contain visual information easily recoverable from the original image; the Pause Tokens baseline matching oracle accuracy (79%) confirms that subregions provide no essential inductive support.
- **Non-trivial visual transformations activate latent reliance**: when key regions are masked or non-trivial rotations are required, oracle latents boost performance by over 50 percentage points, while dummy interventions drop to chance level.
- **Generated latents suffer from severe representation collapse**: predicted latents exhibit extreme inter-sample similarity (0.82 to 0.98) and near 100% USP, with Top-1 retrieval against matching oracle latents remaining near 0.3% to 3.3%.

## Highlights & Insights
- **Rigorous Causal Intervention Protocol**: introduces a vital diagnostic standard for continuous reasoning, establishing that reported QA accuracy gains cannot be trusted without dummy token substitution and skip-pathway ablations.
- **From Information Retrieval to Cognitive State Transformation**: clarifies that cropped subregions function merely as weak hard attention; true latent visual reasoning requires non-trivial cognitive operations like mental rotation, affine transforms, or occlusion resolution.
- **Reusable Pause Tokens Benchmark**: demonstrates that training a compute-matched pause token baseline provides an immediate test for whether a dataset truly requires latent visual reasoning.

## Limitations & Future Work
- **Lack of Rich Real-World Diagnostic Benchmarks**: non-trivial visual reasoning is currently validated primarily on synthetic Tetris-like shape rotations; creating scalable real-world datasets involving physical dynamics and 3D geometry remains an open challenge.
- **Expressiveness Bottlenecks in Autoregressive Latent Heads**: standard language heads optimized via MSE or cosine loss suffer from regression-to-the-mean collapse. Exploring continuous diffusion decoders or discrete vector-quantized codebooks offers a promising direction.

## Related Work & Insights
- **vs LVR / Monet / LanteRn / ILVR**: Prior works focus on developing distinct supervision architectures (feature pooling, teacher distillation, momentum models); this paper conducts the first unified causal and geometric audit across all four, diagnosing their shared root failure modes.
- **vs Text-Only Latent CoT (Coconut / Dilgren & Wiegreffe)**: While text-only analyses showed latent tokens learn shortcuts in logic but aid math, this work extends causal analysis to multimodal models and identifies image subregion cropping as the primary cause of latent bypass.
- **vs Concurrent Work by Li et al. (Imagination helps visual reasoning, but not yet in latent space)**: Li et al. observed high latent similarity and attributed failures solely to inference-time generation difficulty; this paper proves a deeper issue: models bypass even perfect oracle latents due to deficiencies in the training data itself.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Rigorous causal interventions and geometric probes definitively overturn common assumptions about latent visual reasoning.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across 4 architectures, 3B/7B scales, SFT/RL stages, and custom diagnostic datasets.
- Writing Quality: ⭐⭐⭐⭐⭐ Lucid narrative progression from initial empirical surprises to counterfactual hypotheses and geometric validation.
- Value: ⭐⭐⭐⭐⭐ Essential reading for the multimodal community, offering clear guidance for future dataset curation and architectural design.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] CoLVR: Enhancing Exploratory Latent Visual Reasoning via Contrastive Optimization](https://en.papernotes.org/NeurIPS2026/vlm_reasoning/colvr_enhancing_exploratory_latent_visual_reasoning_via_contrastive_optimization/)
- [\[NeurIPS 2026\] Visual Latents Know More Than They Say: Unsilencing Latent Reasoning in MLLMs](visual_latents_know_more_than_they_say_unsilencing_latent_reasoning_in_mllms.md)
- [\[ICLR 2026\] Latent Visual Reasoning](../../ICLR2026/vlm_reasoning/latent_visual_reasoning.md)
- [\[NeurIPS 2026\] Visual Enhanced Depth Scaling for Multimodal Latent Reasoning](https://en.papernotes.org/NeurIPS2026/vlm_reasoning/visual_enhanced_depth_scaling_for_multimodal_latent_reasoning/)
- [\[CVPR 2026\] Latent Implicit Visual Reasoning](../../CVPR2026/vlm_reasoning/latent_implicit_visual_reasoning.md)

</div>

<!-- RELATED:END -->
