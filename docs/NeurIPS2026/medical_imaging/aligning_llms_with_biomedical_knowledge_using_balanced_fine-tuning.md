---
title: >-
  [Paper Note] Aligning LLMs with Biomedical Knowledge using Balanced Fine-Tuning
description: >-
  [NeurIPS 2026][medical_imaging][Biomedical LLM Alignment] Balanced Fine-Tuning (BFT) addresses dense epistemic uncertainty in biomedical text via dual-scale group-normalized token reweighting and sequence-level budget reallocation, outperforming SFT/DFT and enabling robust sparse-reward RL and representation learning.
tags:
  - NeurIPS 2026
  - medical_imaging
  - Biomedical LLMs
  - Post-Training Alignment
  - Balanced Fine-Tuning
date: 2026-10-26
content_hash: dc60653cd303ba47
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/medical_imaging/aligning_llms_with_biomedical_knowledge_using_balanced_fine-tuning/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/medical_imaging/aligning_llms_with_biomedical_knowledge_using_balanced_fine-tuning/) for clean math rendering, diagrams, and cross-venue search.

# Aligning LLMs with Biomedical Knowledge using Balanced Fine-Tuning

**Conference**: NeurIPS 2026  
**arXiv**: [2511.21075](https://arxiv.org/abs/2511.21075)  
**Code**: [https://github.com/TencentAILabHealthcare/BFT](https://github.com/TencentAILabHealthcare/BFT)  
**Area**: Medical Imaging  
**Keywords**: Biomedical LLMs, Balanced Fine-Tuning, Epistemic Uncertainty, Group Normalization, Policy Initialization  
**Web**: [https://en.papernotes.org/NeurIPS2026/medical_imaging/aligning_llms_with_biomedical_knowledge_using_balanced_fine-tuning/](https://en.papernotes.org/NeurIPS2026/medical_imaging/aligning_llms_with_biomedical_knowledge_using_balanced_fine-tuning/)  

## TL;DR
Addressing the unique uncertainty structure in biomedical text where dense runs of low-confidence tokens encode crucial entities and mechanistic chains rather than stylistic noise, Balanced Fine-Tuning (BFT) employs local group-normalized token reweighting and sequence-level hard-sample reallocation, delivering superior reasoning and a resilient initialization for sparse-reward RL.

## Background & Motivation
Post-training techniques, primarily supervised fine-tuning (SFT) and reinforcement learning (RL), are the de facto paradigm for specializing general Large Language Models (LLMs) to biomedical science. However, standard confidence-based loss modulation mechanisms developed for general-domain text struggle when applied to biomedical literature. In general natural language corpora, tokens assigned low predictive probabilities by language models typically correspond to aleatoric uncertainty, such as interchangeable synonyms, stylistic variations, or alternative phrasing. Downweighting these low-confidence tokens (as demonstrated in Dynamic Fine-Tuning, DFT) stabilizes optimization by dampening noisy gradient variance without sacrificing semantic core content.

In stark contrast, biomedical text exhibits a fundamentally divergent uncertainty topology. Empirical diagnostics across PubMed Central full-text articles and CRAFT expert-annotated benchmarks reveal that low-confidence tokens rarely occur as isolated outliers. Instead, they cluster into contiguous, dense sequences encompassing rare chemical entities, genetic variants, multi-step signaling cascades, and explicit causal verbs. Standard SFT applies equal unit loss weights across all tokens, exposing model parameters to high gradient volatility from low-probability predictions. Conversely, absolute-confidence scaling schemes like DFT aggressively penalize all low-probability tokens, effectively stripping gradient updates from the exact terminology and causal mechanisms that make biomedical text valuable. Furthermore, downstream life-science tasks—such as virtual cell simulations and chemical perturbation modeling—feature extremely sparse binary outcome rewards, meaning policies initialized via SFT or DFT degrade rapidly during RL due to poorly calibrated causal foundations.

Crucially, expert concept annotations confirm that over 60% of low-confidence tokens inside dense runs correspond to gold-standard biological concepts (epistemic uncertainty), compared to only ~11% in sparse regions. **The core idea is to disentangle local stylistic noise from dense epistemic uncertainty, proposing Balanced Fine-Tuning (BFT)—a dual-scale post-training framework that applies local group-normalized reweighting at the token scale and minimum local confidence reallocation at the sequence scale to preserve critical biomedical knowledge without external reward models.**

## Method

### Overall Architecture
BFT achieves adaptive biomedical alignment purely by leveraging the spatiotemporal distribution of the model's own output logit confidences, introducing only a single hyperparameter: the sliding window size $g$ (default $g=256$). The architecture operates simultaneously across two complementary spatial granularities: within-sequence token allocation and across-sequence sample budgeting. Given a standard instruction-response pair, the model first computes the forward predictive probability for every target token under teacher forcing. A symmetric sliding window then computes the running mean confidence across local neighborhoods.

At the token scale, BFT replaces global absolute thresholds by dividing the token's predictive confidence by its local window mean confidence. An isolated low-confidence token situated in an otherwise high-confidence passage is treated as a stylistic outlier and suppressed. In contrast, a token embedded in an equally uncertain passage retains a high relative ratio, preserving vital gradient signals. At the sequence scale, BFT identifies the lowest local window confidence across the entire passage and derives a bounded hard-sample multiplier $s_b$ to prioritize sequences containing severe epistemic bottlenecks.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    In["Input: Biomedical Instruction-Response Sequences"] --> Win["Sliding Window Local Context Computation<br/>Symmetric window g=256 extracts local means"]
    Win --> D1["Token-Level Group-Normalized Reweighting<br/>Local relative confidence ratio clipping"]
    Win --> D2["Sequence-Level Adaptive Hard-Sample Weighting<br/>Global minimum local confidence scaling"]
    D1 --> Loss["Dual-Scale BFT Objective Optimization"]
    D2 --> Loss
    Loss --> D3["Robust Policy Initialization for Sparse-Reward RL<br/>Preserves causal reasoning chains for GRPO"]
    D3 --> Out["Output: Mechanistic Model & Grounded Representations"]
```

### Key Designs

**1. Token-Level Group-Normalized Reweighting: Disentangling Aleatoric Noise from Dense Epistemic Uncertainty**

To prevent the indiscriminate suppression of rare scientific terminology and pathway nodes caused by absolute-confidence weighting, BFT computes token weights relative to their surrounding contextual difficulty. For target token $y_{b,t}^*$ in sample $b$ with model probability $c_{b,t} = \pi_\theta(y_{b,t}^* \mid y_{b,<t}^*, x_b)$, a centered window $W_{b,t}$ of size $g$ defines the local context mean confidence:
$$C_{b,t}^{\mathrm{loc}} = \frac{1}{|W_{b,t}|} \sum_{j \in W_{b,t}} c_{b,j}$$
The group-normalized relative token weight is then computed as:
$$\rho_{b,t} = \mathrm{clip}\left(\frac{c_{b,t}}{C_{b,t}^{\mathrm{loc}} + \varepsilon}, 0, 1\right), \quad w_{b,t}^{\mathrm{BFT}} = \mathrm{sg}(\rho_{b,t})$$
where $\mathrm{sg}(\cdot)$ denotes the stop-gradient operator. In sparse low-confidence contexts (Group A, e.g., general discourse connectives), $c_{b,t}$ is low while $C_{b,t}^{\mathrm{loc}}$ remains high, causing $\rho_{b,t}$ to shrink toward $c_{b,t}$, suppressing noise similar to DFT. In dense low-confidence contexts (Group B, e.g., intricate biomedical reasoning), $C_{b,t}^{\mathrm{loc}}$ is correspondingly low, scaling the ratio $\rho_{b,t}$ upward toward 1.0. For example, for a token with $c_{b,t}=0.10$, if the local context mean is 0.87, the weight drops to 0.115; if the local context mean is 0.20, the weight rises to 0.50, restoring parameter updates to knowledge-dense zones.

**2. Sequence-Level Adaptive Hard-Sample Weighting: Min-Confidence Sample Budget Reallocation**

Token-level reweighting redistributes gradients internally within a sequence but cannot adjust optimization resources across different samples in a mini-batch. To prevent routine, highly predictable sequences from dominating the batch gradients, BFT reuses the local window confidence profile $\{C_{b,t}^{\mathrm{loc}}\}_t$ to detect the most challenging region in the response:
$$p_b^{\mathrm{conf}} = \min_{1 \le t \le |y_b^*|} C_{b,t}^{\mathrm{loc}}$$
This value determines the bounded sequence-level scaling coefficient:
$$s_b = \mathrm{sg}(1 - p_b^{\mathrm{conf}})$$
Because $p_b^{\mathrm{conf}} \in [0, 1]$, $s_b$ is strictly bounded in $[0, 1]$. Trivial samples with universally high confidence yield $p_b^{\mathrm{conf}} \approx 1$ and $s_b \approx 0$, effectively saving capacity, while samples containing even a single knowledge-dense, low-confidence segment achieve $s_b \approx 1$. This design complements token reweighting: $w_{b,t}^{\mathrm{BFT}}$ optimizes intra-sequence relative difficulty, while $s_b$ directs inter-sequence absolute hardness.

**3. Robust Policy Initialization for Sparse-Reward RL: Sustaining Mechanistic Reasoning Traces**

In computational biology workflows involving cellular perturbation and pathway prediction, feedback is inherently sparse (e.g., binary direction matching). When policies trained with SFT or DFT undergo RL (such as GRPO), sparse rewards trigger policy drift or catastrophic forgetting because their sampling distributions lack grounded mechanistic chains. By preserving dense epistemic runs, BFT endows the initial model with richer mechanistic depth (71% more entities, 84% more causal indicators, and a 95% drug/mutation mention rate over SFT). This solid initialization guarantees that exploratory rollouts during GRPO sample within scientifically plausible hypothesis spaces, allowing sparse binary task rewards to reinforce genuine causal pathways rather than degenerate shortcuts.

### A Worked Example
Consider a response describing lung cancer resistance mechanics under targeted EGFR therapy:
- **Case 1 (Surface transition token)**: A transitional phrase such as "Consequently, the observed..." has low token probability $c_{b,A} = 0.12$. Because the surrounding sentence is standard medical prose, the local mean confidence is high ($C_{b,A}^{\mathrm{loc}} = 0.85$). The resulting ratio $\rho_{b,A} = 0.12 / 0.85 = 0.141$ heavily suppresses its gradient, preventing overfitting to superficial phrasing.
- **Case 2 (Causal mutation locus)**: A sentence stating "KRAS G12C bypass activates MEK phosphorylation conferring resistance" involves rare biochemical entities and dense causal links, resulting in $c_{b,B} = 0.10$. However, because the entire technical passage is unfamiliar to the base model, the local window mean drops to $C_{b,B}^{\mathrm{loc}} = 0.18$. The normalized ratio becomes $\rho_{b,B} = \min(0.10 / 0.18, 1.0) = 0.556$—over 5.5 times higher than the weight assigned by DFT (0.10), retaining full learning signal.
- **Sequence Scaling**: Scanning the sequence identifies the minimum local window mean as $p_b^{\mathrm{conf}} = 0.18$. The sample coefficient is calculated as $s_b = 1 - 0.18 = 0.82$, prioritizing the entire knowledge-dense trajectory during gradient aggregation.

### Loss & Training
Combining the dual-scale weights yields the complete BFT objective over mini-batch size $B$ with target mask $m_{b,t} \in \{0, 1\}$:
$$\mathcal{L}_{\mathrm{BFT}}(\theta) = \frac{1}{B} \sum_{b=1}^B s_b \frac{\sum_t m_{b,t} w_{b,t}^{\mathrm{BFT}} \ell_{b,t}}{\sum_t m_{b,t} + \varepsilon}$$
where $\ell_{b,t} = -\log c_{b,t}$ is the cross-entropy loss and $\varepsilon = 10^{-8}$. Base models are selected from the DeepSeek-R1-Distill suite (14B, 32B, and 70B). Training data comprises 48,503 instruction-response pairs synthesized from decontaminated HealthBench Consensus clinical trajectories (via GPT-5.1) and GenePT NCBI biological summaries (via GPT-OSS-120B). Models are fine-tuned for 2 epochs using LlamaFactory with AdamW, learning rate $1 \times 10^{-5}$, linear warmup (first 3% steps), cosine decay, sequence length 4096, and DeepSpeed ZeRO-3 on 32 NVIDIA H20 GPUs (~1,150 GPU hours for 70B).

Subsequent GRPO reinforcement learning is executed using TRL on 45 Tahoe-100M single-cell perturbation lines for 1 epoch, with learning rate $5 \times 10^{-7}$, KL coefficient $\beta = 0.05$, group size $G = 8$, and a temperature of 0.7. Rewards comprise a binary outcome indicator (+1.0 if the predicted Up/Down/No regulation matches the ground truth) plus a format compliance reward (+0.1), without intermediate step or length bonuses.

## Key Experimental Results

### Main Results
On the VCWorld benchmark for virtual cell chemical perturbation reasoning, models predict differential gene expression (Up, Down, No) across five cancer cell lines (C32, HepG2C3A, HOP62, Hs 766T, PANC-1). The table reports performance for closed-source backbones, base open-weight models, fine-tuning baselines, and subsequent GRPO policy updates:

| Method | C32 | HepG2C3A | HOP62 | Hs 766T | PANC-1 | Average |
|---|---|---|---|---|---|---|
| VCWorld (Gemini-2.5-Flash) | 0.69 ± .01 | 0.67 ± .02 | 0.72 ± .01 | 0.69 ± .02 | 0.62 ± .02 | 0.68 |
| VCWorld (Base 70B) | 0.42 ± .02 | 0.37 ± .02 | 0.41 ± .02 | 0.39 ± .02 | 0.40 ± .02 | 0.40 |
| DFT 70B | 0.54 ± .03 | 0.46 ± .02 | 0.49 ± .02 | 0.45 ± .03 | 0.51 ± .02 | 0.49 |
| SFT 70B | 0.58 ± .02 | 0.53 ± .02 | 0.58 ± .02 | 0.55 ± .01 | 0.57 ± .02 | 0.56 |
| BFT-sample 70B (Sample-only) | 0.61 ± .02 | 0.58 ± .02 | 0.62 ± .02 | 0.58 ± .02 | 0.59 ± .02 | 0.60 |
| BFT-token 70B (Token-only) | 0.68 ± .02 | 0.65 ± .02 | 0.67 ± .01 | 0.66 ± .02 | 0.64 ± .02 | 0.66 |
| **BFT 70B (Full Model)** | **0.72 ± .01** | **0.70 ± .01** | **0.71 ± .02** | **0.70 ± .01** | **0.65 ± .01** | **0.70 (0.696)** |
| DFT 70B + GRPO | 0.46 ± .02 | 0.39 ± .02 | 0.43 ± .03 | 0.38 ± .02 | 0.44 ± .02 | 0.42 (↓ 0.07) |
| SFT 70B + GRPO | 0.51 ± .02 | 0.45 ± .02 | 0.51 ± .02 | 0.46 ± .02 | 0.50 ± .02 | 0.49 (↓ 0.08) |
| BFT-sample 70B + GRPO | 0.65 ± .02 | 0.59 ± .02 | 0.65 ± .02 | 0.62 ± .02 | 0.61 ± .02 | 0.62 (↑ 0.03) |
| BFT-token 70B + GRPO | 0.72 ± .02 | 0.70 ± .02 | 0.71 ± .02 | 0.69 ± .02 | 0.65 ± .02 | 0.69 (↑ 0.03) |
| **BFT 70B + GRPO** | **0.76 ± .01** | **0.74 ± .01** | **0.75 ± .01** | **0.72 ± .01** | **0.71 ± .01** | **0.74 (↑ 0.04)** |

Beyond generative reasoning, entity profiles generated by BFT 70B were embedded using text-embedding-ada-002 and domain-specific BioBERT, then evaluated on gene property and interaction prediction tasks (reported as AUC):

| Encoder | Method / Baseline | TF Range | Dosage | No-methy | Lys4 | GGI | PPI |
|---|---|---|---|---|---|---|---|
| - | scGPT (Transcriptomic Foundation) | 0.557 | 0.853 | 0.804 | 0.847 | 0.635 | 0.661 |
| - | GenePT (Raw NCBI Summaries) | 0.585 | 0.891 | 0.910 | **0.939** | 0.806 | 0.681 |
| ada-002 | DFT 70B | 0.519 | 0.808 | 0.761 | 0.793 | 0.598 | 0.604 |
| ada-002 | SFT 70B | 0.534 | 0.838 | 0.769 | 0.812 | 0.616 | 0.622 |
| ada-002 | **BFT 70B (Ours)** | **0.629** | **0.913** | **0.927** | 0.910 | **0.823** | **0.769** |
| BioBERT | DFT 70B | 0.495 | 0.806 | 0.755 | 0.777 | 0.566 | 0.583 |
| BioBERT | SFT 70B | 0.505 | 0.836 | 0.763 | 0.798 | 0.584 | 0.596 |
| BioBERT | **BFT 70B (Ours)** | **0.591** | **0.872** | **0.879** | 0.864 | **0.741** | **0.707** |

### Ablation Study
To verify that the minimum-based sample coefficient $s_b$ is not driven by gradient scale artifacts or sequence length biases, ablations were conducted on VCWorld under identical optimization settings:

| Configuration | VCWorld Accuracy | Note |
|---|---|---|
| Full BFT 70B (Original Minimum) | 0.696 | Primary dual-scale formulation |
| Token-level Only (BFT-token, $s_b \equiv 1$) | 0.660 | Disables sample allocation (-3.6%) |
| Sample-level Only (BFT-sample, $w_{b,t} \equiv 1$) | 0.600 | Disables local normalization (-9.6%) |
| Batch-Normalized Coefficient $\widehat{s}_b$ | 0.700 | Eliminates batch-mean scale fluctuations |
| Fixed-Count Window Sampling $s_b^{(K)} (K=8)$ | 0.690 | Removes sequence length extreme-value bias |
| DFT + BFT Sample Coefficient $s_b$ | 0.528 | Shows absolute confidence cannot be rescued |
| Standard SFT 70B | 0.562 | Conventional empirical baseline |
| Alternative Reweighting: ProFit | 0.618 | Token selection via probability thresholds |
| Alternative Reweighting: Anchored SFT | 0.607 | Policy anchoring constraint |

### Key Findings
- **Synergistic Dual-Scale Coupling**: Token-level group normalization drives the largest individual gain (+0.098 over SFT), while sequence-level reallocation contributes an additional +0.036. Applying sample reweighting to DFT without local normalization yields only 0.528, confirming that preserving local epistemic signals is essential.
- **Divergence under Sparse-Reward RL**: While SFT and DFT drop sharply by 0.08 and 0.07 under GRPO, BFT variants gain +0.03 to +0.04. Causal path analysis reveals that BFT preserves deeper dependency structures (mean causal depth 3.6 vs 2.3 for SFT) and rare entities (recall 0.63 vs 0.41), providing the prerequisite reasoning structure for RL exploration.
- **Mitigation of Catastrophic Forgetting**: On MMLU and CMMLU general benchmarks, DFT retains the highest score followed closely by BFT, while SFT degrades heavily, proving that local group normalization suppresses generic stylistic variance without corrupting world knowledge.

## Highlights & Insights
- Demonstrates that biomedical text has a distinct uncertainty-knowledge topology compared to general text, where dense runs of low-confidence tokens correspond to domain-specific knowledge gaps rather than noise.
- Provides an elegant, zero-overhead formulation that uses only the local sliding window mean to restore vital gradients to rare entities and multi-step causal reasoning chains.
- Bridges the gap between generative language model alignment and discriminative biological representation learning by proving that higher-fidelity profile generation yields superior cell/gene representations for downstream omics analysis.

## Limitations & Future Work
- **Base Model Self-Referentiality**: Uncertainty regions are identified using the base model's own logits. If a model exhibits systemic overconfidence in a niche subfield, BFT cannot detect the latent epistemic gaps.
- **Knowledge Base Coverage**: In the automated factuality evaluation of causal triples, structured ontologies (SemMedDB, DrugBank) could only align ~34% of open-domain extraction claims, leaving complex quantitative statements unverified.
- **Future Directions**: Integrating external, calibrated uncertainty estimators and testing BFT on prospective clinical decision-making datasets.

## Related Work & Insights
- **vs Dynamic Fine-Tuning (DFT)**: DFT applies global confidence weighting to dampen gradient noise, but inadvertently suppresses rare scientific entities; BFT uses group-relative confidence to protect knowledge-dense runs while filtering out isolated stylistic noise.
- **vs scGPT / GenePT**: Prior biological representation models rely on raw transcriptomics pre-training (scGPT) or static NCBI summaries (GenePT); BFT demonstrates that an aligned general LLM can serve as a dynamic knowledge generator whose generated profiles outperform dedicated models across diverse genomic benchmarks.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Identifies the unique epistemic uncertainty distribution in biomedical text and designs a clean, dual-scale alignment solution.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Spans clinical QA, biological process reasoning, virtual cell simulation, RL fine-tuning, and multi-scale biological representations.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous controls, sound mathematical formulations, and thorough ablation studies.
- Value: ⭐⭐⭐⭐⭐ Establishes a practical, generalizable blueprint for post-training open-weight models in the life sciences.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Fine-Tuning Language Encoding Models on Slow fMRI Improves Prediction for Fast ECoG](https://en.papernotes.org/NeurIPS2026/medical_imaging/fine_tuning_language_encoding_models_on_slow_fmri_improves_prediction_for_fast_e/)
- [\[NeurIPS 2026\] Beyond Sparse Captions: Aligning Slide-Level Text and Patch-Level Vision in Pathology](https://en.papernotes.org/NeurIPS2026/medical_imaging/beyond_sparse_captions_aligning_slide_level_text_and_patch_level_vision_in_/)
- [\[ICLR 2026\] CerebraGloss: Instruction-Tuning a Large Vision-Language Model for Fine-Grained Clinical EEG Interpretation](../../ICLR2026/medical_imaging/cerebragloss_instruction-tuning_a_large_vision-language_model_for_fine-grained_c.md)
- [\[AAAI 2026\] Fine-Tuned LLMs Know They Don't Know: A Parameter-Efficient Approach to Recovering Honesty](../../AAAI2026/medical_imaging/fine-tuned_llms_know_they_dont_know_a_parameter-efficient_approach_to_recovering.md)
- [\[AAAI 2026\] G2L: From Giga-Scale to Cancer-Specific Large-Scale Pathology Foundation Models via Efficient Fine-Tuning](../../AAAI2026/medical_imaging/g2lfrom_giga-scale_to_cancer-specific_large-scale_pathology_foundation_models_vi.md)

</div>

<!-- RELATED:END -->
