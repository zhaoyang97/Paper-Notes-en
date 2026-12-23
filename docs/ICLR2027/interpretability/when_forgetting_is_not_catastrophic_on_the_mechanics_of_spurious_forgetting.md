---
title: >-
  [Paper Note] When Forgetting is not Catastrophic: On the Mechanics of Spurious Forgetting
description: >-
  [ICLR 2027][Interpretability][Spurious Forgetting] Explains replay-free collapse-and-recovery in continual finetuning via a minimal associative memory and causal rank-one weight interventions.
tags:
  - ICLR 2027
  - Interpretability
  - Spurious Forgetting
  - Catastrophic Forgetting
  - Associative Memory
date: 2026-12-19
content_hash: 396a78ce44c37234
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/interpretability/when_forgetting_is_not_catastrophic_on_the_mechanics_of_spurious_forgetting/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/interpretability/when_forgetting_is_not_catastrophic_on_the_mechanics_of_spurious_forgetting/) for clean math rendering, diagrams, and cross-venue search.

# When Forgetting is not Catastrophic: On the Mechanics of Spurious Forgetting

**Conference**: ICLR 2027  
**arXiv**: [2610.08718](https://arxiv.org/abs/2610.08718)  
**OpenReview**: [https://openreview.net/forum?id=wuZff77mFn](https://openreview.net/forum?id=wuZff77mFn)  
**Code**: [https://github.com/vedantpalit/spurious-forgetting-mechanics](https://github.com/vedantpalit/spurious-forgetting-mechanics)  
**Area**: Interpretability  
**Keywords**: Spurious Forgetting, Catastrophic Forgetting, Associative Memory, Normalization Dynamics, Mechanistic Interpretability  
**Web**: [https://en.papernotes.org/ICLR2027/interpretability/when_forgetting_is_not_catastrophic_on_the_mechanics_of_spurious_forgetting/](https://en.papernotes.org/ICLR2027/interpretability/when_forgetting_is_not_catastrophic_on_the_mechanics_of_spurious_forgetting/)  

## TL;DR
Through a minimal associative memory model and causal interventions on Transformers, this paper shows that finetuning-induced forgetting splits into a shared representation shift that temporarily hides old facts while preserving their relative geometry—and is automatically withdrawn by normalization once new facts are learned—versus a slow fact-specific drift that causes true catastrophic erosion.

## Background & Motivation
Continually finetuning neural networks and large language models on new data often triggers steep drops in performance on previously acquired knowledge, a phenomenon broadly labeled catastrophic forgetting. Yet recent findings show that a drop in output accuracy does not necessarily imply erasure: changing the prompt (Kotha et al., 2024) or briefly training on a handful of old examples (Zheng et al., 2025) can restore seemingly lost capabilities, a regime termed spurious forgetting. Single-point accuracy measurements therefore cannot distinguish whether knowledge has been destroyed or merely rendered inaccessible.

What has remained unclear is the precise mechanism that hides old knowledge and determines whether continuing to train on new data alone can bring it back. In controlled factual finetuning without any replay, old-fact recall can exhibit a striking three-phase trajectory: a sharp collapse well before new facts are learned, a spontaneous partial recovery as training continues on the same new facts, and only later a slow persistent erosion. Prior work lacks a mechanistic account of why this reversible collapse occurs, what triggers its reversal, and when forgetting becomes irreversible.

The authors approach this problem through factual recall (synthetic biographies and real-world entity facts), where key-value storage and output-space overlap can be cleanly controlled and measured. **Core idea: decompose forgetting during finetuning into two processes operating on distinct timescales—a shared, reversible loss of access driven by a common representation shift that normalization retracts once new facts are acquired, and a slow, irreversible erosion driven by fact-specific representation drift.**

## Method

### Overall Architecture
The study builds a four-stage bridge from phenomenology to causal validation: controlled synthetic-biography experiments, a minimal analytical associative memory, controlled Transformers trained from scratch (attention-only and with MLP blocks), and a pretrained language model (OLMo 2 1B). By splitting the answer space of each attribute into two halves and concentrating new finetuning answers in one half, the authors isolate replay-free collapse, recovery, and erosion. They derive closed-form gradient-flow dynamics in a two-layer RMSNorm associative memory, verify the predicted geometric split and logit-shift removal in controlled Transformers, and finally demonstrate on OLMo 2 1B how subject-answer predictability governs spontaneous recovery and how subtracting the top singular direction of each block weight update causally restores hidden facts.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Pretrained Old Facts A & B<br/>+ New Facts B' (No Replay)"] --> B["Three-Ingredient Associative Memory<br/>Shared Keys + Concentrated Values + RMSNorm"]
    B --> C["Common Shift Drives Collapse<br/>All Old States Move Together, Hiding A"]
    C -->|New Individual Margin > 0| D["Normalization Drives Recovery<br/>Retracts Shared Shift, Restoring A"]
    C -->|Fact-Specific Drift Accumulates| E["Slow Irreversible Erosion<br/>Old States Drift to Nearest New Keys"]
    D --> F["Causal Validation & Rank-One Edit<br/>Logit Mean Removal / Top SVD Removal"]
    E --> F
```

### Key Designs

**1. Three-Ingredient Associative Memory: Distilling Spurious Forgetting into Minimal Key-Value Dynamics**

To strip away sequence-modeling confounders and isolate the exact conditions required for spurious forgetting, the authors construct a two-layer feedforward associative memory. Each fact $i$ has a key combining a shared unit direction $\mu$ and a fact-specific random unit vector $e_i$, given by $k_i = \sqrt{\alpha}\,\mu + \sqrt{1-\alpha}\,e_i$, where $\alpha$ controls key sharing. The vocabulary is split into two halves: old sets $A$ and $B$ draw answers from opposite halves, while new finetuning facts $B'$ draw answers exclusively from $B$'s half (whereas control set $C$ draws from the full vocabulary). Hidden states $h_i = W_1 k_i$ pass through an RMS normalization layer and a linear readout $W_2$ with softmax. Ablations confirm all three ingredients are necessary: lowering $\alpha$ toward zero or spreading new answers across the whole vocabulary eliminates collapse and leaves only gradual forgetting, while removing normalization or replacing it with ReLU makes the collapse permanent.

**2. Common Shift Drives Collapse: Shared Key Structure Writes Aligned Errors into All Old States**

Early in finetuning, predictions for unseen new keys are spread across both vocabulary halves, while all new ground-truth answers lie in $B$'s half, causing the new-fact hidden-state errors $\delta_b = \nabla_{h_b}\ell_b$ to align strongly. In high dimensions, fact-specific key components are nearly orthogonal, so every key overlap $k_b^\top k_a$ is close to $\alpha$. Under gradient flow, all old hidden states therefore move together along a single direction:

$$\dot{h}_a \simeq -\alpha\,\bar{\delta}_B, \quad \bar{\delta}_B = \frac{1}{n_B}\sum_{b}\delta_b$$

This common write scales with $\alpha$ and outpaces fact-specific learning, which enters each new state with weight $1/n_B$. The growing shift adds a uniform bias favoring the new-answer half of the vocabulary, and RMS normalization amplifies this by rotating all old hidden states toward the shift direction and shrinking their individual components. Crucially, the relative geometry among facts in $A$ remains largely intact, and the readout weights for $A$'s answers stop receiving gradient early once the model stops assigning probability to $A$'s half for new facts—so $A$ is hidden rather than erased.

**3. Normalization Drives Recovery: Positive Individual Margins Pull the Shared Shift Back**

Once the model learns the individual associations of the new facts, the same common shift starts hurting them: because normalization fixes the norm of every hidden state, a large shared component drowns out the newly learned individual components. Tracking the norm $s = \|\bar{h}_A(t) - \bar{h}_A(0)\|$ of the old facts' mean displacement under a common-coordinate approximation yields a one-dimensional ODE:

$$\dot{s} = \alpha\sqrt{d}\,\frac{\sigma\left(\sigma\bar{\gamma}_{\mathrm{sh}} - s\bar{\gamma}_{\mathrm{ind}}\right)}{(s^2 + \sigma^2)^{3/2}}$$

Here $\bar{\gamma}_{\mathrm{sh}}$ is the average logit margin provided by the shared direction, $\bar{\gamma}_{\mathrm{ind}}$ is the average margin along each new fact's individual component, and $\sigma$ is the individual norm. Early in training, new facts are confidently wrong ($\bar{\gamma}_{\mathrm{ind}} < 0$), so shrinking their individual parts helps and $s$ grows in a self-reinforcing manner. Once individual components point to the right answers ($\bar{\gamma}_{\mathrm{ind}} > 0$) while the shared direction can no longer distinguish answers within the half ($\bar{\gamma}_{\mathrm{sh}} \to 0$), the second term flips sign and pulls $s$ back toward a small stable fixed point, restoring the old facts' individual components without any replay. Without normalization, the radial projection vanishes, $\bar{\gamma}_{\mathrm{ind}}$ disappears, and $\dot{s} = \alpha\bar{\gamma}_{\mathrm{sh}}$ never reverses.

**4. Slow Irreversible Erosion & Rank-One Causal Editing: Restoring Old Facts in Pretrained LLMs**

Alongside the reversible common shift, each old hidden state accumulates a fact-specific displacement $\varepsilon_a$ by reading the orthogonal part of the weight update $\Delta W_\perp$ through its own random key component. Its root-mean-square magnitude grows with $\|\Delta W_\perp\|_F$ and lacks any self-restoring term; each old fact drifts toward the answers of new facts with the most overlapping keys, producing permanent catastrophic erosion. Furthermore, because the readout $W_2$ sits after normalization, the half-vocabulary bias it acquires never retracts, explaining why recovery is incomplete.

The authors validate this geometric split with two causal interventions. In controlled Transformers, where all facts of an attribute share a template, decomposing each old fact's logit change into its attribute mean $c(t)$ and fact-specific remainder $v_a(t)$ and subtracting $c(t)$ eliminates the collapse. In the pretrained OLMo 2 1B model, old facts are queried with varied prompts so hidden states cannot be averaged directly; instead, guided by the minimal model's prediction that the coherent shared write initially dominates each weight update as a rank-one component, the authors subtract the top singular component $\sigma_1 u_1 v_1^\top$ from the update $\Delta W = W(t) - W(0)$ of all 112 attention and MLP weight matrices across the 16 Transformer blocks (accounting for ~15% of typical squared update norm), compared against a random rank-one matrix of equal norm.

### Loss & Training
All models are finetuned with standard cross-entropy loss on new facts only, with zero replay. The controlled 8-layer Transformer ($d=512$, 8 heads, RoPE, Pre-LN) is pretrained for 16,000 steps on 4,000 synthetic biographies using AdamW ($\beta_1=0.9, \beta_2=0.95$, weight decay 0.1) to near-perfect recall, then finetuned for 1,200 steps on 500 new individuals at peak learning rate $3.75\times 10^{-5}$. OLMo 2 1B is finetuned with AdamW (no weight decay, learning rate $10^{-5}$, 100-step linear warmup, 32,768 tokens/step) on either synthetic individuals (250 or 1,000 people) or 1,415 unknown real product-manufacturer facts from EntityQuestions, averaged over 3–5 seeds.

## Key Experimental Results

### Main Results
On pretrained OLMo 2 1B (tracking 422 CounterFact old facts answered correctly before finetuning, initial recall 0.87), removing the top singular direction of each block weight update restores old-fact recall across both arbitrary and structured new facts, whereas removing a norm-matched random rank-one direction has zero effect:

| New-Fact Dataset | Step | Old Facts (Trained) | Old Facts (Top Removed) | Old Facts (Random Removed) | New Facts (Trained) | New Facts (Top Removed) |
|---|---|---|---|---|---|---|
| Synthetic individuals (250) | 80 (trough) | 0.28 | 0.77 | 0.28 | 0.03 | 0.01 |
| Synthetic individuals (250) | 400 | 0.38 | 0.70 | 0.38 | 0.90 | 0.40 |
| Real entities (EntityQuestions) | 80 (trough) | 0.73 | 0.88 | 0.73 | 0.46 | 0.25 |
| Real entities (EntityQuestions) | 400 | 0.55 | 0.79 | 0.55 | 1.00 | 0.66 |

Matched at equal new-fact accuracy on real entities (21%, 34%, and 66%), the edited model recalls 88%, 88%, and 79% of old facts compared to 81%, 73%, and 72% for the trained model, showing the edit does not merely rewind training.

### Ablation Study
Interventions at the collapse trough across the minimal associative memory and both controlled 8-layer Transformers (attention-only and with MLP blocks):

| Model & Intervention Config | Trough Old-Fact Recall | Note |
|---|---|---|
| Minimal model (trained) | 0.17 | 93% of old facts still rank their true answer first within their own half |
| Minimal model (remove $\Delta W_1 \mu\mu^\top$) | 1.00 | Eliminates collapse; still 0.91 vs 0.55 after 1,000 steps |
| Minimal model (freeze readout $W_2$) | recovers to 0.61 | Up from 0.56 with trained readout by removing readout bias |
| Attention-only Transformer (trained) | 0.12 | 86% still rank first within their own answer half |
| Attention-only Transformer (top SVD removed) | 0.57 | Removes 8% of squared update norm; random control stays 0.12 |
| Transformer w/ MLP (trained) | 0.53–0.54 | 97% still rank first within their own answer half |
| Transformer w/ MLP (subtract logit mean) | 0.99 | Completely removes collapse, leaving only slow erosion |
| Transformer w/ MLP (top SVD removed) | 1.00 | Removes 14% of squared update norm; 0.97 cosine with common shift |

Weight localization at the trough (step 50) shows that in the attention-only Transformer, attention Value and Output weights carry 84% of the common shift while Query and Key carry only 11% (embeddings and LayerNorms <3%). With MLP blocks, MLP weights and attention V/O weights split the shift almost evenly (46% and 47%, vs 3% for Q/K), confirming that the shift is written into residual-stream content memories rather than attention routing.

### Key Findings
- **Collapse timing tracks new-fact learning, not step count**: Varying learning rate and batch size across five configurations moves the attention-only Transformer's trough from step 34 to step 100 (a 3x span), yet new-fact accuracy at every trough stays within 36%–44% (23%–33% with MLPs). Changing the number of new facts (500 to 125) shifts trough new-fact accuracy from 38% to 89%, and the minimal model confirms the true invariant is the moment the average individual margin $\bar{\gamma}_{\mathrm{ind}}$ crosses zero.
- **Fundamental trade-off between generalization and recovery**: In OLMo 2 1B, invented names reveal nothing about their assigned attributes, so the shared direction stops helping once within the answer region and is withdrawn; real product names hint at manufacturer categories (e.g., car models hint at automakers), so the shared direction keeps helping and is never withdrawn, preventing spontaneous recovery. Yet top-SVD removal still lifts real-entity old-fact recall at step 400 from 0.55 to 0.79, proving most of that steady drop was unwithdrawn spurious forgetting.
- **Small replay stops collapse but not erosion**: Replaying 16 of 128 old facts in the minimal model raises un-replayed old facts' trough from 0.17 to 0.50 by pushing back against the shared shift, but only improves final accuracy at step 3,000 from 0.54 to 0.62 because fact-specific erosion acts independently on each item.
- **Larger learning rates deepen spurious collapse**: Increasing the learning rate markedly deepens the trough—an effect outside continuous-time gradient flow—indicating that part of the extra forgetting caused by large learning rates is reversible spurious forgetting.

## Highlights & Insights
- **Tight theory-to-LLM causal loop**: A two-layer RMSNorm associative memory yields a 1D ODE whose numerical integration matches simulated shift dynamics within 1%–2%, and every qualitative prediction—the three necessary ingredients, preserved within-region ranking, zero-crossing of $\bar{\gamma}_{\mathrm{ind}}$, and alignment of top singular update directions—holds causally in 8-layer Transformers and OLMo 2 1B.
- **Dual role of normalization in continual learning**: Rather than merely stabilizing optimization, normalization plays an active geometric role—amplifying early spurious collapse by rotating old representations toward the shared shift, and then driving replay-free recovery once new-fact individual margins turn positive.
- **Actionable implications for finetuning diagnostics**: Evaluating forgetting at a single checkpoint can mistake a reversible shared shift for permanent erasure; continuing finetuning or projecting out a single dominant update direction can recover substantial hidden knowledge, though semantic predictability in new data dictates whether recovery happens automatically.

## Limitations & Future Work
- **Idealized minimal setting vs real-world data**: The minimal model assumes strictly disjoint answer halves and uniform key sharing; on real corpora with overlapping, continuous output distributions, normalization-driven recovery is likely weaker than in synthetic benchmarks.
- **Single pretrained model and dataset confounders**: Pretrained LLM experiments cover only OLMo 2 1B on factual recall, and the synthetic-individual vs real-entity runs differ in relation diversity and entity frequency in addition to subject-answer predictability; controlled evaluations across model scales and non-factual skills (reasoning, instruction following) remain needed.
- **Post-hoc editing trade-offs**: Removing the top singular direction lowers new-fact accuracy because the shared direction also aids new-fact learning, and projecting out the shared direction at every step in the minimal model prevents collapse without improving final long-term recall (0.45 vs 0.51). Designing training-time updates that decouple shared bias from useful generalization remains open.

## Related Work & Insights
- **vs Spurious Forgetting (Zheng et al., 2025)**: Prior work identified spurious forgetting in LLM continual learning via fast recovery from a few old examples and attributed it to lost task alignment; this paper removes the need for replay altogether and concretizes task-alignment loss as a mathematically tractable shared representation shift governed by normalization.
- **vs Stability Gap (De Lange et al., 2023) & Shallow Forgetting (Davari et al., 2022; Lanzillotta et al., 2026)**: Those works documented sharp transient drops under replay and linear-probe recoverability of old features; this work supplies the microscopic replay-free mechanism explaining why relative representation geometry survives collapse and how fact-specific drift eventually erodes it.
- **vs Factual Recall Associative Memories (Geva et al., 2021; Allen-Zhu & Li, 2024; Zucchet et al., 2025)**: Extends the key-value associative memory view of Transformers from static storage and single-stage acquisition to continual finetuning dynamics, pinpointing attention V/O and MLP weights as the primary carriers of the shared shift.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Cleanly disentangles reversible shared-shift access loss from irreversible fact-specific erosion, uncovering normalization-driven replay-free recovery.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Spans analytical ODEs, attention-only and MLP Transformers, and OLMo 2 1B with rigorous weight localization and norm-matched causal controls.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear, disciplined exposition with exact alignment between main-text claims and thorough appendix derivations.
- Value: ⭐⭐⭐⭐⭐ Establishes a foundational mechanistic lens for diagnosing forgetting, interpreting learning-rate effects, and designing low-rank continual-learning interventions.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] Learning is Forgetting: LLM Training As Lossy Compression](../../ICLR2026/interpretability/learning_is_forgetting_llm_training_as_lossy_compression.md)
- [\[AAAI 2027\] HaarSAE: A Concept Is a Neighbourhood, Not an Atom](../../AAAI2027/interpretability/haarsae_a_concept_is_a_neighbourhood_not_an_atom.md)
- [\[ICLR 2027\] Steering Language Model Goals with Value Transplant](steering_language_model_goals_with_value_transplant.md)
- [\[ICLR 2027\] D-Scope: Decomposing and Steering Diffusion Transformers with Sparse Autoencoders](d-scope_decomposing_and_steering_diffusion_transformers_with_sparse_autoencoders.md)
- [\[ICLR 2027\] dattri-LLM: A Unified and Efficient Library for Training Data Attribution at LLM Scale](dattri-llm_a_unified_and_efficient_library_for_training_data_attribution_at_llm_.md)

</div>

<!-- RELATED:END -->
