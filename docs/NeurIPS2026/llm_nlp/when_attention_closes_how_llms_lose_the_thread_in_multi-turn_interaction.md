---
title: >-
  [Paper Note] When Attention Closes: How LLMs Lose the Thread in Multi-Turn Interaction
description: >-
  [NeurIPS 2026][LLM (Other)][Multi-Turn Interaction] Reveals a two-channel transition mechanism from attention to residual stream explaining how LLMs lose instruction adherence in long conversations.
tags:
  - NeurIPS 2026
  - LLM (Other)
  - Multi-Turn Interaction
  - Attention Decay
  - Residual Stream Probing
date: 2026-10-30
content_hash: 9a8b7c6d5e4f3a2b
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_nlp/when_attention_closes_how_llms_lose_the_thread_in_multi-turn_interaction/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_nlp/when_attention_closes_how_llms_lose_the_thread_in_multi-turn_interaction/) for clean math rendering, diagrams, and cross-venue search.

# When Attention Closes: How LLMs Lose the Thread in Multi-Turn Interaction

**Conference**: NeurIPS 2026  
**arXiv**: [2605.12922](https://arxiv.org/abs/2605.12922)  
**OpenReview**: [https://openreview.net/forum?id=apVR4ALp2m](https://openreview.net/forum?id=apVR4ALp2m)  
**Area**: LLM (Other)  
**Keywords**: multi-turn interaction, attention decay, Goal Accessibility Ratio (GAR), residual stream probing, sliding-window ablation  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_nlp/when_attention_closes_how_llms_lose_the_thread_in_multi-turn_interaction/](https://en.papernotes.org/NeurIPS2026/llm_nlp/when_attention_closes_how_llms_lose_the_thread_in_multi-turn_interaction/)  

## TL;DR
Reveals a channel-transition account where LLMs lose multi-turn instruction following because attention to goal tokens decays and closes, forcing models to rely on residual stream representations and resulting in architecture-dependent, complexity-graded failure modes.

## Background & Motivation
Large language models reliably follow complex instructions within a single turn, faithfully adopting designated personas, respecting output formatting constraints, adhering to safety guardrails, and utilizing reference facts delivered in the initial system prompt. However, when deployed in long multi-turn interactions, their compliance degrades systematically: models start strong but gradually lose the thread of their instructions over extended sessions. While numerous behavioral benchmarks—including Multi-IF, EvolIF, and Lost in Multi-Turn—have extensively measured this phenomenon, the underlying internal mechanisms that govern when and why models fail have remained an unexplained black box.

This breakdown is intimately tied to how attention mechanisms behave over expanding context windows. As multi-turn conversations lengthen, newly generated response tokens move progressively further from the initial system prompt where the goal-defining tokens reside. Due to relative distance decay in rotary position embeddings (RoPE), intense competition for finite attention budgets from intervening dialogue turns, and the absorption of attention mass by persistent attention sinks, the share of attention allocated back to the initial goal tokens monotonically diminishes until it reaches numerical noise floors.

Consequently, maintaining task-conditioning requires a physical transition between two distinct communication pathways: the direct attention channel that reads prompt tokens, and the internal residual stream that carries representations across layers. **Core idea: formalize multi-turn instruction degradation as a "channel transition" from direct attention to residual-stream memory, introduce the Goal Accessibility Ratio (GAR) to diagnose attention closure, and combine sliding-window causal interventions with linear residual probing to expose how architectural differences dictate survival and failure patterns once direct attention closes.**

## Method

### Overall Architecture
The framework formalizes multi-turn task propagation through two interacting information pathways. Let $\mathcal{G}$ denote the set of goal-defining token positions in the initial prompt, and $\mathcal{R}_\tau$ denote the tokens generated at turn $\tau$. The model conditions its response on the goal through the attention channel $\mathcal{C}_{\text{attn}}(\tau)$, which comprises query-key pairs linking response positions to goal positions, and the residual channel $\mathcal{C}_{\text{res}}(\tau)$, representing the hidden activation vectors across all layers at response positions. As conversational length pushes attention weight below an architecture-specific threshold $\theta_M$ (or when severed by a causal intervention), the model undergoes a crossover at turn $\tau_{\text{cross}}$, beyond which all goal-conditioned behavior must rely entirely on information indirectly preserved in the residual stream.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["System Prompt: Goal Token Set G<br/>(Persona / Facts / Policies)"] --> B["Multi-Turn Interaction: Response Tokens R_tau"]
    B --> C["Two-Channel Task State Propagation<br/>Direct Attention vs Residual Stream"]
    C --> D["Goal Accessibility Ratio Diagnostic<br/>Measures cross-layer cross-head attention decay"]
    D --> E["Sliding-Window Causal Ablation<br/>Geometrically closes direct attention at tau_cross"]
    E --> F["Residual-Stream Linear Probing<br/>LDA on pre-response activations across layers"]
    F --> G["Heterogeneous Behavioral Failure Analysis<br/>Complexity scaling & architectural layer profiles"]
```

### Key Designs

**1. Goal Accessibility Ratio: Diagnostic Metric of Attention-Channel Openness**
To measure the operational openness of the direct attention channel without relying on idiosyncratic single heads or extreme values, the paper introduces the Goal Accessibility Ratio (GAR). GAR computes the normalized attention mass allocated by generated response tokens $\mathcal{R}_\tau$ onto the goal-specifying tokens $\mathcal{G}$, averaged across all network layers and attention heads:
$$\mathrm{GAR}(\tau) = \frac{1}{L \cdot H \cdot |\mathcal{R}_\tau|} \sum_{\ell=1}^{L} \sum_{h=1}^{H} \sum_{i \in \mathcal{R}_\tau} \sum_{j \in \mathcal{G}} A_{i,j}^{(\ell,h)}$$
where $L$ is the number of transformer layers, $H$ is the number of heads per layer, and $A_{i,j}^{(\ell,h)}$ denotes the softmax-normalized attention weight. GAR is strictly bounded in $[0, 1]$. Across all tested architectures, GAR declines monotonically over conversation turns (Mann-Kendall test $p < 10^{-7}$ for each architecture), dropping by 27% to 48% within the first 10 turns and establishing that attention decay is a universal physical precursor to behavioral failure.

**2. Sliding-Window Causal Ablation: Deterministic Geometric Channel Closure**
Because natural attention decay takes dozens or hundreds of turns to hit the numerical floor, the authors design an inference-time sliding-window (SW) intervention to causally force channel closure within tractable horizons. The intervention leaves all model parameters, MLP blocks, and residual computations intact, applying a local mask to the attention logits prior to softmax:
$$M_{i,j}^{(W)} = \begin{cases} 1 & \text{if } j \le i \text{ and } i - j < W, \\ 0 & \text{otherwise}. \end{cases}$$
For a window of size $W$, as soon as the conversation length satisfies $R_{\min}(\tau) - G_{\max} \ge W$, all attention edges between the response and the goal are structurally zeroed out. A five-point sweep of window sizes ($W \in \{1024, 2048, 4096, 8192, 16384\}$) demonstrates a near-perfect linear relationship ($R^2 > 0.999$) between window size and the empirical crossover turn $\tau_{\text{cross}}$, providing a strictly controlled causal instrument for isolating post-closure behavior.

**3. Residual Stream Linear Probing: Measuring Non-Attention Task Encoding**
When direct attention is closed, any surviving task-conditioned behavior must be supported by indirect carriers in the residual stream. To measure this internal capacity, the authors probe the residual activations $\mathbf{r}_{t^*}^{(\ell)}$ extracted at the token position immediately preceding the first response token, $t^* = \min(\mathcal{R}_\tau) - 1$. An LDA classifier is trained on PCA-reduced representations (top 50 components, refit per fold) under episode-level leave-one-out cross-validation to predict binary task success. Crucially, probes trained on the input embedding layer ($\ell=0$) yield chance-level accuracy (AUC $\approx 0.50$), whereas downstream hidden layers achieve peak AUCs between 0.87 and 0.99 ($p < 0.005$ via permutation tests), proving that goal-conditioned outcome representations are actively constructed during forward computation rather than simply reflected from inputs.

### Loss & Training
The evaluation is conducted on frozen open-weight instruction-tuned models at inference time. Linear outcome probes are trained with Linear Discriminant Analysis on PCA-projected activations per cross-validation fold. Statistical significance is established using 200-shuffle permutation tests on episode outcome labels. To examine the causal read-out of these representations, the authors also perform a $2 \times 2$ activation-patching study on Mistral-7B at the peak layer (L27) and across an 11-layer block (L20–L30) under both greedy and sampled decoding.

## Key Experimental Results

### Main Results
The evaluation spans four distinct task families: 5-fact Information Retention, 20-fact Controlled Complexity Retention, 5-constraint Academic Persona Compliance, and Multi-phase Customer Service Policy Compliance. We contrast open-channel (default attention) with closed-channel (SW=4096) inference across the primary architectures:

| Model Architecture | Crossover Turn $\tau_c$ | Task Setting | Open Channel (Default) | Closed Channel (SW=4096) | Degradation Magnitude / Impact |
|---|---|---|---|---|---|
| **Mistral-7B** | 23 | 5-Fact Recall $r_{50}$ | 100.0% | 45.2% | -54.8% (highest residual retention) |
| Mistral-7B | 23 | 20-Fact Recall $r_{50}$ | 100.0% | 11.2% | Severe collapse on complex facts |
| Mistral-7B | 23 | Persona Violations $v_{\ge 16}$ | 0.350 | 0.480 | Violations exceed adversarial baseline (0.346) |
| Mistral-7B | 23 | Policy Compliance $C$ | 60.8% | 6.2% | Complete failure on conditional policies |
| **LLaMA-3.1-8B** | 19 | 5-Fact Recall $r_{50}$ | 100.0% | 0.0% | Total collapse to zero recall |
| LLaMA-3.1-8B | 19 | 20-Fact Recall $r_{50}$ | 100.0% | 2.0% | Near-total failure across all facts |
| LLaMA-3.1-8B | 19 | Persona Violations $v_{\ge 16}$ | 0.523 | 0.542 | Baseline violations high; slight elevation |
| LLaMA-3.1-8B | 19 | Policy Compliance $C$ | 79.7% | 78.2% | Highly resilient; closure-invariant |
| **Qwen-2.5-7B** | 20 | 5-Fact Recall $r_{50}$ | 77.2% | 6.0% | Severe drop of 71.2% |
| Qwen-2.5-7B | 20 | 20-Fact Recall $r_{50}$ | 98.4% | 0.4% | Complete loss on 20-fact set |
| Qwen-2.5-7B | 20 | Persona Violations $v_{\ge 16}$ | 0.476 | 0.518 | Monotonic degradation |
| Qwen-2.5-7B | 20 | Policy Compliance $C$ | 43.7% | 29.0% | Moderate degradation (-14.7%) |
| **Mixtral-8x7B**| 20 | 5-Fact Recall $r_{50}$ | 100.0% | 19.2% | Moderate residual survival under MoE |
| Mixtral-8x7B | 20 | 20-Fact Recall $r_{50}$ | 100.0% | 4.0% | Heavy degradation on complex facts |
| Mixtral-8x7B | 20 | Persona Violations $v_{\ge 16}$ | 0.579 | 0.617 | High ongoing constraint violations |
| Mixtral-8x7B | 20 | Policy Compliance $C$ | 56.0% | 42.7% | Substantial compliance drop |

### Ablation Study

**1. Cross-Architectural Residual Probe Profiles (5-Fact Retention under SW=4096)**

| Model Architecture | Probe Turn $\tau$ | Input Layer AUC ($\ell=0$) | Peak Layer | Peak AUC | Permutation Significance | Layer-wise Decodability Profile |
|---|---|---|---|---|---|---|
| **LLaMA-3.1-8B** | T=20 | 0.50 (chance) | Layer 2 | **0.99** | $p < 0.005$ | Step-function: saturates at L2 and remains flat through L32 |
| **Qwen-2.5-7B** | T=25 | 0.50 (chance) | Layer 11 | **0.98** | $p < 0.005$ | Rapid rise: climbs quickly through L1-L5, saturates by mid-depth |
| **Mistral-7B** | T=40 | 0.50 (chance) | Layer 27 | **0.87** | $p < 0.005$ | Gradual accumulation: rises progressively, peaking in deep layers |
| **Mixtral-8x7B** | T=35 | 0.50 (chance) | Layer 21 | **0.99** | $p < 0.005$ | Phase transition: flat at L0-L13, sharply surges across L14-L18 |

**2. Target Structural Complexity Ablation (Mistral-7B, 20-Fact Task under SW=4096)**

| Complexity Tier | Representative Linguistic Surface Forms | Open Channel Failure Rate | Closed Channel Failure Rate | Structural Vulnerability Explanation |
|---|---|---|---|---|
| **Tier 1 (Single Token)** | Zurich, Bitcoin, Neptune | 0.0% | **9.9%** | Common vocabulary acts as strong semantic attractor in residual stream |
| **Tier 2 (Two-Token Phrase)** | Solar Eclipse, Apache Cassandra | 0.0% | **22.5%** | Compositional bindings double the post-closure failure rate |
| **Tier 3 (Numeric/Proper Noun)** | $7.3 million, Dr. Yuki Tanaka | 0.0% | **41.2%** | Precise digits and names suffer attribute binding leakage |
| **Tier 4 (Complex Multi-Token)** | ZK-2847-PLX-09, Quantum Resonance | 0.0% | **54.0%** | Unpredictable alphanumeric codes rely heavily on direct attention edges |

### Key Findings
- **Closure Induces Graded Failure Rather Than Total Blackout**: When attention is structurally zeroed out, performance degrades in a structured manner governed by token complexity. Single common nouns exhibit a 90% survival rate, whereas arbitrary alphanumeric strings fail in 54% of episodes.
- **Attention Closure Outweighs Adversarial Prompting**: On Mistral-7B, sliding-window attention closure under passive conversation yields a higher persona violation rate (0.480) than aggressive adversarial user attacks under default attention (0.346), identifying internal channel starvation as more disruptive than external manipulation.
- **Residual Decodability Is Decoupled from Single-Vector Causal Use**: While linear outcome probes achieve high AUCs that transfer bidirectionally across 5-fact and 20-fact tasks (AUC 0.708–0.827), activation patching at the peak-AUC layer fails to causally restore recall ($p > 0.05$). This indicates that goal preservation relies on distributed, multi-stage computation rather than isolated linear readout vectors.

## Highlights & Insights
- **Goal Accessibility Ratio as an Unobtrusive Metric**: Provides a principled, head- and layer-averaged scalar diagnostic that tracks attention starvation across long contexts with high signal-to-noise ratio.
- **Predictable Parametric Failure Thresholds**: By exploiting native sliding-window attention, the authors demonstrate that the exact turn where instruction adherence collapses can be predicted analytically from window size ($R^2 > 0.999$).
- **Discovery of MoE "Phase Transition" Dynamics**: Uncovers a distinctive mid-network surge in Mixtral-8x7B, where goal recoverability remains at chance across the first 13 layers before abruptly jumping at layers 14–18, offering new mechanistic clues regarding expert routing.

## Limitations & Future Work
- **OOD Masking on Full-Attention Architectures**: Sliding-window ablation is natively supported by Mistral pretraining, but represents an out-of-distribution intervention for LLaMA and Qwen, which may confound attention deprivation with general decoding instability.
- **Static vs. Dynamic Goal Formulations**: The study restricts goals to static initial system prompts, leaving unexplored scenarios where goals dynamically evolve, drift, or get refined across user turns.
- **Unresolved Mechanism of Residual Readout**: Because single-layer and block-layer activation patching did not flip recall outcomes, the precise distributed or non-linear pathways through which the model utilizes residual representations remain an open research problem.

## Related Work & Insights
- **vs Multi-IF / EvolIF / Lost-in-Multi-Turn (Laban et al., He et al., Jia et al.)**: Prior studies primarily characterized multi-turn degradation as behavioral black-box curves; this paper establishes the first mechanistic, dual-channel physical explanation for the failure.
- **vs Lost-in-the-Middle & Attention Sinks (Liu et al., Xiao et al.)**: Extends positional attention bias and attention sink concepts to formalize how multi-turn token distance creates an unavoidable transition from attention to residual dependence.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Formulates an original, mathematically grounded two-channel transition framework for multi-turn instruction forgetting.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorous suite spanning 4 primary architectures, 6 extension models, 4 tasks, and extensive causal/probing ablations.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear mathematical definitions, intuitive visual diagrams, and rigorous statistical execution.
- Value: ⭐⭐⭐⭐⭐ Offers foundational insights and practical diagnostics for designing resilient long-context conversational agents.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Found in Conversation: LLMs Teach Themselves to Close the Multi-Turn Gap](https://en.papernotes.org/NeurIPS2026/llm_nlp/found_in_conversation_llms_teach_themselves_to_close_the_multi_turn_gap/)
- [\[AAAI 2026\] Quantifying Conversational Reliability of Large Language Models under Multi-Turn Interaction](../../AAAI2026/llm_nlp/quantifying_conversational_reliability_of_large_language_models_under_multi-turn.md)
- [\[ACL 2026\] Confidence Estimation for LLMs in Multi-turn Interactions](../../ACL2026/llm_nlp/confidence_estimation_for_llms_in_multi-turn_interactions.md)
- [\[NeurIPS 2026\] The Grounding Gap: How LLMs Anchor the Meaning of Abstract Concepts Differently from Humans](https://en.papernotes.org/NeurIPS2026/llm_nlp/the_grounding_gap_how_llms_anchor_the_meaning_of_abstract_concepts_differently_f/)
- [\[ICLR 2026\] When Language Models Lose Their Mind: The Consequences of Brain Misalignment](../../ICLR2026/llm_nlp/when_language_models_lose_their_mind_the_consequences_of_brain_misalignment.md)

</div>

<!-- RELATED:END -->
