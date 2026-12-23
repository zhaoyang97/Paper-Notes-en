---
title: >-
  [Paper Note] Pathways of Visual Information Flow in Vision-Language Models
description: >-
  [NeurIPS 2026][multimodal_vlm][Mechanistic Interpretability] Reveals coexisting direct and text-mediated visual pathways in VLMs via causal patching and attention knockouts, proving task-dependent routing and fallback flexibility.
tags:
  - Multimodal VLM
  - multimodal_vlm
  - Mechanistic Interpretability
  - Causal Patching
  - Information Flow
date: 2026-10-27
content_hash: d188775685f3d6c9
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/pathways_of_visual_information_flow_in_vision-language_models/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/pathways_of_visual_information_flow_in_vision-language_models/) for clean math rendering, diagrams, and cross-venue search.

# Pathways of Visual Information Flow in Vision-Language Models

**Conference**: NeurIPS 2026  
**arXiv**: [2607.03358](https://arxiv.org/abs/2607.03358)  
**Code**: [https://github.com/israfelsr/vlm-pathways](https://github.com/israfelsr/vlm-pathways)  
**Area**: Multimodal VLM
**Keywords**: Vision-Language Models, Mechanistic Interpretability, Causal Patching, Information Flow Pathways, Fallback Circuit  
**Web**: [https://en.papernotes.org/NeurIPS2026/multimodal_vlm/pathways_of_visual_information_flow_in_vision-language_models/](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/pathways_of_visual_information_flow_in_vision-language_models/)  

## TL;DR
By integrating layer-wise counterfactual causal patching and attention knockout interventions, this work reveals that vision-language models route visual information through two distinct pathways—direct readout and text-mediated transfer—demonstrating that pathway selection is dynamically modulated by task complexity and data distribution, with text mediation acting as an adaptive fallback circuit when the direct route is disrupted.

## Background & Motivation
Vision-language models (VLMs) demonstrate remarkable empirical success across visual understanding and multimodal reasoning tasks, yet how visual signals propagate through Transformer layers to reach the final token during autoregressive generation remains poorly understood. Prior mechanistic studies have yielded conflicting accounts: several works applying attention ablations observe that blocking the final token from attending to visual patch tokens degrades image recognition, concluding that models rely on direct readout; conversely, other studies report that text query tokens consistently mediate information flow between visual representations and the final token across diverse tasks.

This conflict stems from a fundamental methodological limitation: attention knockout and ablation interventions evaluate necessity (whether a model can generate the correct output without a specific component), but cannot determine whether the model actually reads from that component during standard, unperturbed forward passes. When an active pathway is severed, the network may rapidly compensate via redundant internal circuits, leading ablation studies to conflate what the model *can* do under intervention with what it *normally* does. Moreover, prior investigations have largely focused on narrow task domains or toy synthetic settings, leaving the broader taxonomy of multimodal information routing unresolved.

To reconcile these divergent findings, this paper introduces a unified causal patching framework evaluated across both synthetic geometric shapes and diverse natural image benchmarks. The analysis spans three core visual capabilities—object recognition, spatial relation reasoning, and object localization—tested on multiple model families (Qwen3-VL, InternVL3.5, and LLaVA-1.5). **The core idea is that VLMs maintain two distinct, coexisting routes for visual information—a direct pathway and a text-mediated pathway—where pathway selection is governed by task demands, data complexity, and prompt formulation, with the text-mediated route serving as a robust, non-degrading fallback mechanism when the direct pathway is ablated.**

## Method

### Overall Architecture
The analysis formalizes the internal routing of multimodal sequences comprising image patch tokens $\mathcal{I}$, text query tokens $\mathcal{T}$, and the single answer prediction token $x_n$ (excluding vision delimiters and special tokens). The model's information routing is represented via three directed token-to-token pathways: $r_{\mathcal{I}\to\text{last}}$ (the final token directly attends to visual tokens), $r_{\mathcal{I}\to\mathcal{T}}$ (visual representations transfer into query tokens), and $r_{\mathcal{T}\to\text{last}}$ (the final token reads visual information out of the query tokens).

The diagnostic framework couples three complementary intervention paradigms: layer-wise counterfactual causal patching to trace actively utilized pathways under normal inference; full-layer attention knockouts to probe pathway necessity; and corrupted-input patching to evaluate whether text tokens alone encode sufficient visual signal to recover task predictions.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Multimodal Inputs<br/>Image set I and Query set T"] --> B["Counterfactual Causal Patching<br/>Align hidden states and measure restoration score"]
    B --> C["Dual-Pathway Characterization<br/>Dissect direct and text-mediated routes"]
    C --> D["Attention Knockout Analysis<br/>Suppress pathway attention to evaluate necessity"]
    D --> E["Corrupted Input Recovery Test<br/>Probe text mediation as fallback under noise"]
    E --> F["Routing Modulation Mapping<br/>Task, data, and prompt-driven pathway selection"]
```

### Key Designs

**1. Counterfactual Causal Patching and Restoration Score: Disentangling Realized Information Flow**

To establish true causal usage under standard computation, the authors construct strictly controlled counterfactual input pairs $(x, \tilde{x})$ sharing identical text queries but diverging minimally along a single target visual attribute (such as swapping geometric shapes, altering relative spatial coordinates, or applying horizontal flips to invert left/right ground truths). At Transformer layer $\ell$, the hidden state of token subset $\mathcal{G}$ (where $\mathcal{G} \in \{\mathcal{I}, \mathcal{T}\}$) during the forward pass of $x$ is replaced with the corresponding state from the forward pass of $\tilde{x}$:

$$\mathbf{h}^{\prime}_{\ell}(x_{k})=\begin{cases}\mathbf{h}_{\ell}(\tilde{x}_{k}),&x_{k}\in \mathcal{G},\\ \mathbf{h}_{\ell}(x_{k}),&x_{k}\notin \mathcal{G}\end{cases}$$

Information transfer is quantified through the Restoration Score, which normalizes the shift in prediction probability toward the counterfactual target $\tilde{y}$:

$$\text{Restoration Score}=\frac{P(\tilde{y}\,|\,x\,;\mathbf{h}^{\prime}_{\ell}(x))-P(\tilde{y}|x)}{P(\tilde{y}|\tilde{x})-P(\tilde{y}|x)}$$

A high restoration score resulting from patching $\mathcal{T}$ in intermediate layers indicates an active text-mediated pathway, whereas significant restoration solely from $\mathcal{I}$ across layers indicates direct readout.

**2. Attention Knockout Interventions: Assessing Pathway Necessity**

To assess whether a given routing trajectory is strictly indispensable for generating the correct prediction, the authors inject an infinite negative bias into the pre-softmax attention mask across all Transformer layers:

$$\hat{M}_{ij}^{(l)}=M_{ij}^{(l)}-\infty\cdot\mathbf{1}_{(i,j)\in r}$$

This knockout completely eliminates attention from token $x_j$ to token $x_i$ along path $r$ (e.g., blocking $r_{\mathcal{I}\to\text{last}}$ or $r_{\mathcal{I}\to\mathcal{T}}$). Strikingly, blocking the direct pathway $r_{\mathcal{I}\to\text{last}}$ induces negligible performance degradation even on tasks like object recognition where causal patching proves the model relies entirely on direct readout during clean inference, demonstrating that necessity cannot be equated with active usage.

**3. Corrupted-Input Patching: Uncovering Latent Fallback Circuits**

To confirm whether text representations inherently preserve sufficient visual information independently of image inputs, an image corruption protocol replaces the visual input with uniform Gaussian pixel noise (or solid black/white frames), stripping away all original visual evidence. Across all layers, hidden representations of query tokens $\mathcal{T}$ obtained from an unperturbed clean forward pass are patched into the noise run. The model recovers accurate predictions across all task domains, confirming that query tokens actively capture and store visual semantics, standing ready as a high-fidelity backup mechanism whenever direct visual access is impaired.

### Theoretical Analysis & Design Trade-offs
From a mechanistic standpoint, the two pathways reflect distinct computational primitives. The direct pathway functions primarily as an attribute lookup operation, ideally suited for low-compositionality tasks such as entity classification or clean-grid localization where visual patch features can be extracted in parallel by the late-stage read-out token. Conversely, the text-mediated pathway implements compositional grounding and coordinate frame transformations: in multi-object scenes or cluttered natural environments, visual entities must first be bound to lexical referring expressions within the text stream before their spatial topology can be resolved.

This dichotomy exposes clear operational trade-offs: direct readout incurs minimal computational overhead and avoids semantic distortion in the language channel, but falters when relations require structured grounding across multiple candidate entities; text-mediated routing provides flexible relational binding at the cost of occupying representation bandwidth within the text stream. Notably, altering prompt formatting from open-ended single-word prediction to multiple-choice formats shifts object recognition from direct readout to text mediation, proving that candidate token enumeration forces the model to perform early cross-modal hypothesis matching within the textual stream.

## Key Experimental Results

### Main Results
On Qwen3-VL-4B, causal patching across all layers (patching all text tokens) and attention knockouts across candidate pathways evaluate routing reliance and pathway necessity across synthetic (Shapes) and natural benchmarks (COCO, Visual Genome, What's Up, VSR).

| Source | Task | Sample Count $N$ | All-Layer Text Patching: Text (%) | All-Layer Text Patching: Image (%) | Knockout Direct $r_{\mathcal{I}\to\text{last}}$ $\Delta\text{Acc}$ (%) | Knockout Mediated $r_{\mathcal{I}\to\mathcal{T}}$ $\Delta\text{Acc}$ (%) |
|---|---|---|---|---|---|---|
| Synthetic | Recognition | 200 | 0.0 | 100.0 | 0.0 | 0.0 |
| Synthetic | Relations | 200 | 98.0 | 2.0 | 0.0 | -10.5 |
| Synthetic | Localization | 200 | 0.0 | 100.0 | 0.0 | 0.0 |
| Natural | Recognition | 61 | 3.3 | 96.7 | +1.4 | -2.7 |
| Natural | Relations | 959 | 91.4 | 8.6 | -1.5 | -34.9 |
| Natural | Localization | 1770 | 89.9 | 10.1 | +3.6 | -18.3 |

### Ablation Study: Text Feature Recovery Under Corrupted Inputs
To verify that text tokens retain sufficient visual grounding signals even when the direct image stream is entirely uninformative, input images are replaced with uniform noise, solid black, or solid white images, and text tokens are patched across all layers from clean forward passes.

| Source | Task | Sample Count $N$ | Noise Restoration Score (RS) | Noise Accuracy (%) | Black Image Accuracy (%) | White Image Accuracy (%) |
|---|---|---|---|---|---|---|
| Synthetic | Recognition | 400 | 1.00 | 100.0 | 100.0 | 100.0 |
| Synthetic | Relations | 400 | 1.00 | 100.0 | 100.0 | 100.0 |
| Synthetic | Localization | 400 | 0.08 | 100.0 | 100.0 | 100.0 |
| Natural | Recognition | 144 | 0.82 | 81.9 | 91.7 | 91.7 |
| Natural | Relations | 1361 | 1.00 | 94.9 | 95.1 | 94.7 |
| Natural | Localization | 1897 | 1.00 | 95.8 | 96.7 | 96.1 |

### Key Findings
- **Task-Dependent Pathway Dominance**: Object recognition consistently leverages the direct pathway in both synthetic and natural settings ($\le 3.3\%$ text alignment under full patching); spatial relation reasoning predominantly relies on text mediation ($\ge 91.4\%$ text alignment), transferring visual features into query representations at intermediate layers.
- **Data Distribution Modulates Routing**: Object localization flips its dominant pathway depending on visual complexity: synthetic layouts with isolated shapes strictly utilize direct readout (100% image alignment), while natural images containing background distractors shift to text mediation (89.9% text alignment).
- **Direct Pathway Is Not Indispensable**: Suppressing the direct attention route $r_{\mathcal{I}\to\text{last}}$ induces negligible degradation across all tasks (and even yields a $+3.6\%$ gain on natural localization), showing that models effortlessly reroute through text mediation without loss of performance. Conversely, disrupting image-to-text attention $r_{\mathcal{I}\to\mathcal{T}}$ severely harms relational reasoning ($-34.9\%$ drop on natural relations).
- **Consistency Across Scales and Architectures**: The coexisting dual-pathway architecture and adaptive rerouting dynamics hold consistently across InternVL3.5-4B, LLaVA-1.5-7B, and Qwen3-VL across 4B, 8B, and 32B scales.

## Highlights & Insights
- Exposes a critical pitfall in ablation-based mechanistic interpretability: attention knockouts assess whether a circuit component can be compensated for, rather than whether it is routinely executed in normal inference. Ignoring fallback rerouting leads to misleading mechanistic conclusions.
- Uncovers the dual functionality of language representations in VLMs: text tokens do not merely encode user instructions; in shallow-to-intermediate layers, they serve as a shared semantic blackboard where grounded visual features are transcribed and maintained as a robust secondary pathway.

## Limitations & Future Work
- The empirical evaluations are conducted under single-token generation constraints (e.g., categorical prepositions and entity labels); investigating multi-step visual chain-of-thought and long-form visual generation remains an important open direction.
- The mechanistic analysis operates at the level of token subsets and composite hidden representations rather than resolving specific individual attention heads or distinct MLP sub-circuits responsible for cross-modal routing.
- The study investigates frozen pretrained models at inference time, leaving the developmental trajectory of how these dual pathways form during multimodal pretraining and alignment to future exploration.

## Related Work & Insights
- **vs Zhang et al. (2025) & Neo et al. (2025)**: Reconciles the conflicting claims of text-mediated exclusivity versus direct readout by proving both pathways coexist within identical architectures; previous contradictions were artifacts of task selection and compensation effects triggered by ablation interventions.
- **vs Kang et al. (2026) & Cui et al. (2026)**: Explains why prior work identified text-mediated spatial vectors in natural benchmark queries while finding direct readout in synthetic attribute matching: routing is dynamically modulated by scene clutter, relational complexity, and prompt constraints.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Formulates a unified mechanistic framework resolving the direct vs. text-mediated debate in VLMs while identifying robust fallback routing.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Combines counterfactual causal patching, attention knockouts, and noise corruption across 3 model families and scales up to 32B.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous conceptual framing, seamless progression from causal interventions to methodological implications.
- Value: ⭐⭐⭐⭐⭐ Delivers vital foundational insights for mechanistic interpretability and guides test-time attention steering interventions.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] From Senses to Decisions: The Information Flow of Auditory and Visual Perception in Multimodal LLMs](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/from_senses_to_decisions_the_information_flow_of_auditory_and_visual_perception/)
- [\[CVPR 2026\] Aligning What Vision-Language Models See and Perceive with Adaptive Information Flow](../../CVPR2026/multimodal_vlm/aif_adaptive_information_flow_vlm.md)
- [\[ICML 2026\] VEENA: Interpreting and Enhancing Emotional Circuits in Large Vision-Language Models via Cross-Modal Information Flow](../../ICML2026/multimodal_vlm/interpreting_and_enhancing_emotional_circuits_in_large_vision-language_models_vi.md)
- [\[CVPR 2025\] Cross-modal Information Flow in Multimodal Large Language Models](../../CVPR2025/multimodal_vlm/cross-modal_information_flow_in_multimodal_large_language_models.md)
- [\[ICLR 2026\] Context Tokens are Anchors: Understanding the Repeat Curse in dMLLMs from an Information Flow Perspective](../../ICLR2026/multimodal_vlm/context_tokens_are_anchors_understanding_the_repeat_curse_in_dmllms_from_an_info.md)

</div>

<!-- RELATED:END -->
