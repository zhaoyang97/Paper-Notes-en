---
title: >-
  [Paper Note] Dual-Pathway Circuits of Object Hallucination in Vision-Language Models
description: >-
  [NeurIPS 2026][hallucination][circuit analysis] Investigates visual grounding and hallucination pathways across five VLMs, discovering a grounding-pathway polarity flip on erroneous outputs and reducing hallucination by up to 76% via targeted component scaling.
tags:
  - NeurIPS 2026
  - hallucination
  - mechanistic interpretability
  - activation patching
  - causal intervention
date: 2026-12-01
content_hash: 2605131560000000
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/hallucination/dual-pathway_circuits_of_object_hallucination_in_vision-language_models/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/hallucination/dual-pathway_circuits_of_object_hallucination_in_vision-language_models/) for clean math rendering, diagrams, and cross-venue search.

# Dual-Pathway Circuits of Object Hallucination in Vision-Language Models

**Conference**: NeurIPS 2026  
**arXiv**: [2605.13156](https://arxiv.org/abs/2605.13156)  
**Code**: [https://github.com/jiaxin26/DualPath-VLM](https://github.com/jiaxin26/DualPath-VLM)  
**Area**: Hallucination  
**Keywords**: Vision-Language Models, Object Hallucination, Mechanistic Interpretability, Activation Patching, Circuit Intervention  
**Web**: [https://en.papernotes.org/NeurIPS2026/hallucination/dual-pathway_circuits_of_object_hallucination_in_vision-language_models/](https://en.papernotes.org/NeurIPS2026/hallucination/dual-pathway_circuits_of_object_hallucination_in_vision-language_models/)  

## TL;DR
Across five architecturally diverse VLMs, this work discovers a universal dual-pathway circuit (grounding vs. hallucination) for visual object hallucination, uncovers that grounding pathways undergo an indirect-effect polarity flip during hallucination, and achieves up to 76% relative hallucination reduction via targeted component-wise output scaling.

## Background & Motivation
Vision-Language Models (VLMs) have achieved remarkable breakthroughs in cross-modal alignment and visual reasoning, serving as core engines for captioning, visual question answering, and embodied tasks. However, these models frequently suffer from object hallucination—generating descriptions of entities, relations, or attributes completely absent from the input scene. This unreliability significantly undermines their deployment in high-stakes domains such as clinical imaging, autonomous navigation, and safety auditing. Existing mitigation paradigms predominantly rely on black-box heuristics, such as reinforcement learning from human feedback (RLHF), visual contrastive decoding (e.g., VCD, OPERA), or post-hoc text editing, treating the internal neural computations as unobservable boxes and suffering from model-specific tuning.

Applying mechanistic interpretability to multimodal models presents distinct challenges compared to text-only language models. Visual information enters modern VLMs through diverse architectural paradigms, ranging from direct embedding concatenation to learned MLP projectors and interleaved cross-attention layers. These architectural discrepancies raise a fundamental question: are the neural circuits driving object hallucination idiosyncratic artifacts of specific backbones and projectors, or do they emerge universally during multimodal pre-training? Furthermore, conventional single-component activation patching isolates individual attention heads or MLP layers, failing to quantify whether co-active components carry redundant evidence or cooperate synergistically, and leaving the behavioral transition between correct grounding and hallucination unexplained.

To bridge these gaps, this work presents a systematic cross-architecture investigation across five diverse VLMs, introducing Conditional Pathway Analysis (CPA) to dissect pathway-level interactions and employing targeted component scaling for causal verification without retraining. **Core idea: VLMs universally develop functionally segregated dual-pathway circuits—a visual grounding pathway and an error-driving hallucination pathway; hallucination is not caused by the loss of visual representations, but by a systematic causal polarity flip of the redundant grounding pathway entrained to strong language priors, and targeted scaling of hallucination-pathway outputs drastically suppresses hallucinations with minimal accuracy loss.**

## Method

### Overall Architecture
The dual-pathway circuit framework operates across three tightly integrated stages:
1. **Cross-Architecture Activation Patching & Circuit Extraction**: Restores individual attention and MLP components from clean forward passes into visual-noise-corrupted runs ($3\sigma_{\text{visual}}$ Gaussian noise at layer 0) on POPE-adversarial samples. By measuring the Indirect Effect ($\mathrm{IE}$) on logit margins and applying Benjamini-Hochberg FDR correction alongside Cohen's $d$ thresholds, components are partitioned into a positive visual grounding pathway ($d > 0$) and a hallucination pathway ($d < 0$).
2. **Conditional Pathway Analysis (CPA) & Diagnostic Probing**: Jointly restores all components within a given pathway to measure the joint indirect effect against the sum of individual effects, defining a polarity-free magnitude metric ($\mathrm{MagDiff}$) to quantify redundancy/synergy while tracking the indirect effect polarity across correct and hallucinating prediction subsets.
3. **Targeted Output Scaling & Cross-Benchmark Transfer**: Performs inference-time linear scaling ($h_{\text{out}}' = s \cdot h_{\text{out}}$) on identified hallucination components, incorporating a Top-$k$ effect-size ranking filter for dispersed circuits, and evaluates zero-shot causal transfer across POPE splits and multi-type AMBER benchmarks.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Image-Question Input (Clean / Corrupt 3σ Visual Noise)"] --> B["Cross-Architecture Activation Patching<br/>Measure Layer/Sublayer Indirect Effect IE"]
    B --> C["Dual-Pathway Circuit Extraction<br/>FDR Correction & Cohen's d Sign Partition"]
    C --> D["Conditional Pathway Analysis (CPA)<br/>Joint Restoration, MagDiff & Polarity Flip Test"]
    D --> E["Logit Lens Layer-wise Projection<br/>Verify Marginal Logit Trajectories"]
    E --> F["Targeted Component Output Scaling<br/>h' = s · h (with Top-k Selection for Dispersed Models)"]
    F --> G["Cross-Benchmark Causal Transfer<br/>POPE Splits / AMBER Existence & Relations"]
```

### Key Designs

**1. Cross-Architecture Activation Patching & Causal Circuit Extraction: Isolating Grounding from Hallucination**
While activation patching is well-established for text models, extending it across heterogeneous VLM architectures (embedding concatenation in Qwen3-VL, MLP projections in LLaVA and InternVL3, and dedicated cross-attention in Llama-3.2-Vision) requires unified adapter abstraction. The visual token representations at layer 0 are corrupted using Gaussian noise scaled to $3\sigma_{\text{visual}}$ of the sample's empirical variance, driving model accuracy to chance (50%). A patch pass restores a specific component $(L, C)$ to its clean activation state, computing its indirect effect ($\mathrm{IE}$) on the final answer token (Yes/No):
$$\mathrm{IE}(L, C) = \Delta_{\text{patched}}(L, C) - \Delta_{\text{corrupt}}$$
where $\Delta = \mathrm{logit}(\text{correct}) - \mathrm{logit}(\text{incorrect})$. Comparing normalized $\mathrm{IE}$ distributions between correct and hallucinating samples on POPE-adversarial via Welch's $t$-test under Benjamini-Hochberg FDR control ($\alpha=0.05$) and Cohen's $|d| > 0.3$ extracts the circuit. Components with $d > 0$ exhibit larger causal recovery on correct samples and form the visual grounding pathway, whereas components with $d < 0$ are preferentially active during hallucination and define the hallucination pathway.

**2. Conditional Pathway Analysis (CPA): Exposing Within-Subset Redundancy and Grounding Polarity Flip**
Individual patching cannot establish whether multiple components convey duplicate signals (redundancy) or complementary fragments (synergy). CPA isolates pathway-level interactions within a designated pathway $\mathcal{P}=\{C_1, \dots, C_k\}$ by restoring all components concurrently to obtain $\mathrm{IE}(\mathcal{P})$. Because positive and negative component signs cancel out in conventional interaction metrics, CPA introduces the polarity-free magnitude diagnostic:
$$\mathrm{MagDiff}(\mathcal{P}) = |\mathrm{IE}(\mathcal{P})| - \sum_{i=1}^k |\mathrm{IE}(C_i)|$$
Negative values strictly indicate magnitude redundancy. CPA reveals that across all 20 evaluated model-pathway-subset conditions, the magnitude ratio $|\mathrm{IE}(\mathcal{P})| / \sum |\mathrm{IE}(C_i)|$ spans $[0.07, 0.69]$ (mean 0.32), demonstrating persistent redundancy. Strikingly, CPA uncovers an indirect effect polarity flip exclusive to the grounding pathway: while $61\% \sim 83\%$ of grounding component $\mathrm{IE}$s are positive on correct samples (mean $\mathrm{IE}$ $+0.13$ to $+1.59$), on hallucinating samples the exact same components flip to negative (mean $\mathrm{IE}$ $-1.08$ to $-0.07$, cross-subset Cohen's $d \in [-2.45, -1.60]$, $p < 0.001$). This proves that during hallucination, grounding representations are not lost; rather, their redundant copies are co-opted by language priors to reinforce the hallucinated token.

**3. Targeted Component Scaling & Top-$k$ Sparse Filtering: Multi-Directional Causal Suppression**
To causally validate the hallucination pathway without fine-tuning, the framework suppresses hallucination-pathway components ($d < 0$) during inference by scaling their residual outputs:
$$h_{\text{out}}' = s \cdot h_{\text{out}}, \quad s \in \{0.0, 0.25, 0.5, 0.75\}$$
For models with dispersed circuits such as LLaVA (where 30 components span the network), suppressing all components causes a severe 9.0 pp accuracy degradation. To resolve this, Top-$k$ component selection ranks components by $|d|$ and suppresses only the top-$k$ most influential units ($k \in \{3, 5, 8, 10, 15, 20, 30\}$). Geometric singular-value decomposition of the hallucination activation deviations reveals that the leading singular direction captures merely $45\% \sim 69\%$ of the variance (effective participation ratio $\mathrm{PR} \in [2.4, 6.8]$). This multi-directional geometry explains why static linear steering methods (such as ITI or mean-difference projection) inevitably saturate, whereas component-wise scaling successfully curbs multi-dimensional error dynamics.

## Key Experimental Results

### Main Results
Held-out test set evaluations on POPE-adversarial ($n=400$, hyperparameters selected on an independent $n=100$ split under a $\le 2\,\text{pp}$ accuracy budget):

| Model Architecture | Backbone / Layers | Intervention Config | Baseline Halluc. | Intervened Halluc. | Rel. Reduction | Baseline Acc. | Intervened Acc. | Acc. Change |
|---|---|---|---|---|---|---|---|---|
| Qwen3-VL-8B | Qwen3 (36L) | $s=0.25$, all 12 comp. | 8.4% | 4.0% | **52%** | 88.2% | 87.2% | -1.0 pp |
| LLaVA-v1.6-7B | Mistral (32L) | $s=0.5$, Top-10 comp. | 5.0% | 3.0% | **40%** | 88.5% | 88.5% | 0.0 pp |
| Llama-3.2-V-11B | Llama-3 (40L) | $s=0.5$, all 20 comp. | 18.4% | 4.4% | **76%** | 84.6% | 84.4% | -0.2 pp |
| InternVL3-8B | Qwen2.5 (28L) | $s=0.5$, all 6 comp. | 15.6% | 5.6% | **64%** | 88.4% | 86.4% | -2.0 pp |
| InternVL3-14B | Qwen2.5 (48L) | $s=0.5$, all 16 comp. | 15.5% | 9.0% | **42%** | 88.0% | 87.8% | -0.3 pp |

### Ablation Study & Controls
Comparison against representation steering baselines, LLaVA Top-$k$ sparsification, and grounding ablation:

| Configuration & Control | Evaluated Model | Halluc. Change ($\Delta \mathrm{H}$) | Acc. Change ($\Delta \mathrm{Acc}$) | Mechanistic Implication |
|---|---|---|---|---|
| Random Component Control (5 seeds) | Llama-3.2-V-11B | +7.2 pp | -1.5 pp | Non-specific suppression amplifies hallucination |
| Mean-Difference Projection ($\alpha=-0.5$) | Llama-3.2-V-11B | +1.0 pp | -0.5 pp | Static vector saturates; fails on multi-dimensional signal |
| Probe-based ITI ($K=48, \alpha=-20$) | Llama-3.2-V-11B | -7.0 pp | -1.8 pp | Captures only primary direction; half the impact of scaling |
| Uniform Output Scaling (Ours, $s=0.5$) | Llama-3.2-V-11B | **-14.0 pp** | -0.2 pp | Multi-dimensional suppression across identified circuit |
| LLaVA Top-$k$: $k=3$ ($s=0.5$) | LLaVA-v1.6-7B | +1.5 pp | +0.8 pp | Under-parameterized; misses crucial error conduits |
| LLaVA Top-$k$: $k=10$ ($s=0.5$, Selected) | LLaVA-v1.6-7B | **-2.0 pp** | 0.0 pp | Optimal Pareto frontier: 40% reduction at zero accuracy loss |
| LLaVA Top-$k$: $k=30$ (All comp., $s=0.5$) | LLaVA-v1.6-7B | -3.5 pp | **-9.0 pp** | Over-suppression destroys foundational reasoning capacity |
| Grounding Ablation ($s=0.0$, zeroing $d>0$) | All 5 models | Halluc. near 0/blind | Collapses to ~50% (chance) | Double dissociation: grounding is vital to task completion |

### Key Findings
- **Shared Macro-Organization vs. Distinct Micro-Wiring**: Macroscopically, hallucination components universally cluster in early layers and input/output boundaries, while grounding components concentrate in mid-to-late layers (Fisher's exact test $p > 0.05$ across all model pairs). Microscopically, layer-wise effect size profiles show negligible correlation ($|r| \le 0.33$, confirmed by TOST equivalence testing), even between InternVL3-8B and 14B. This indicates that dual-pathway organization is an emergent byproduct of multimodal objective training rather than inherited from backbone architectures.
- **Selective Cross-Task Transfer on AMBER**: When transferring POPE-derived circuits to AMBER without retraining, models show significant hallucination reductions on object existence (10%~42%) and relational hallucination (36%~47%), but negligible improvement on attribute hallucination. This suggests relational and existential hallucination share language-prior bias circuits, whereas attribute hallucination stems from distinct visual representation encoding errors.

## Highlights & Insights
- **Discovery of Grounding Polarity Reversal**: Overturns the common assumption that hallucinations stem from "missing visual features"; CPA proves that grounding representations persist during error states but undergo an empirical sign flip, causally pulling outputs toward the prior.
- **Geometric Boundedness of Linear Steering**: SVD analysis reveals that hallucination activation spaces exhibit high participation ratios ($\mathrm{PR} \in [2.4, 6.8]$) with leading singular values accounting for $<70\%$ variance, theoretically proving the inherent limitations of 1D vector steering (e.g., ITI).
- **Architecture-Agnostic Causal Framework**: Establishes a standardized normalization and activation-patching adapter protocol across heterogeneous multimodal mechanisms (concatenation, projectors, cross-attention).

## Limitations & Future Work
- **Hyperparameter Tuning on Held-Out Splits**: Scaling factors $s$ and Top-$k$ component thresholds currently require grid search on annotated validation splits rather than dynamic runtime adaptation.
- **Scope Constrained to Discriminative Binary Queries**: Circuits were extracted using binary Yes/No queries on POPE; tracing continuous hallucination propagation in open-ended autoregressive captioning remains an open challenge.
- **Limited Coverage of Attribute Hallucinations**: Circuit suppression fails to generalize to fine-grained attribute errors, highlighting the need for dedicated attribute-level circuit tracing.

## Related Work & Insights
- **vs ITI (Li et al., NeurIPS 2024)**: ITI assumes a single linear steering direction across attention heads; this paper demonstrates that hallucination signals are multi-dimensional, achieving double the hallucination reduction via component-wise scaling.
- **vs OPERA / VCD (Huang et al., CVPR 2024; Leng et al., CVPR 2024)**: Decoding-time contrastive methods incur substantial inference latency via multiple forward passes; this paper directly intervenes on internal components in a single pass with negligible compute overhead.
- **vs Single-Component Tracing (Rudman et al., 2026; Li et al., 2025)**: Earlier work isolated individual heads or MLP layers; this study introduces CPA to quantify pathway redundancy and reveals the cross-subset polarity flip invisible to isolated component patching.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ First systematic identification of dual-pathway circuits and grounding polarity flips in VLMs.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Evaluates 5 architectures, 4 integration types, extensive control baselines, and geometric SVD analysis.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous causal framing, lucid mathematical notation, and consistent mechanistic narratives.
- Value: ⭐⭐⭐⭐⭐ Delivers fundamental mechanistic insights and highly practical, zero-training inference intervention tools.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Mitigating Object Hallucination in Large Vision-Language Models via Contrastive Decoding](https://en.papernotes.org/NeurIPS2026/hallucination/mitigating_object_hallucination_in_large_vision-language_models_via_contrastive_/)
- [\[NeurIPS 2026\] Robustness of Internal Signals for Hallucination Detection in Vision-Language Models](https://en.papernotes.org/NeurIPS2026/hallucination/robustness_of_internal_signals_for_hallucination_detection/)
- [\[NeurIPS 2026\] Mitigating Object Hallucination in Large Vision-Language Models via False Discovery Controlled Visual Data Splitting](https://en.papernotes.org/NeurIPS2026/hallucination/mitigating_object_hallucination_in_large_vision-language_models_via_false_discov/)
- [\[ICML 2026\] Revis: Sparse Latent Steering to Mitigate Object Hallucination in Large Vision-Language Models](../../ICML2026/hallucination/revis_sparse_latent_steering_to_mitigate_object_hallucination_in_large_vision-la.md)
- [\[NeurIPS 2026\] Entropy Distribution as a Fingerprint for Hallucination Detection in Large Language Models](https://en.papernotes.org/NeurIPS2026/hallucination/entropy_distribution_as_a_fingerprint_for_hallucination_detection_in_large_lang/)

</div>

<!-- RELATED:END -->
