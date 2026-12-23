---
title: >-
  [Paper Note] Navigating by Old Maps: The Pitfalls of Static Mechanistic Localization in LLM Post-Training
description: >-
  [NeurIPS 2026][interpretability][Mechanistic Interpretability] Reveals the free evolution of Transformer circuits during post-training, demonstrating that static mechanistic localization suffers from severe temporal latency and debunks its illusion of effectiveness.
tags:
  - Interpretability
  - interpretability
  - Mechanistic Interpretability
  - Circuit Discovery
  - LLM Post-Training
date: 2026-10-28
content_hash: 6cefe0533090fb29
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/interpretability/navigating_by_old_maps_the_pitfalls_of_static_mechanistic_localization_in_llm_po/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/interpretability/navigating_by_old_maps_the_pitfalls_of_static_mechanistic_localization_in_llm_po/) for clean math rendering, diagrams, and cross-venue search.

# Navigating by Old Maps: The Pitfalls of Static Mechanistic Localization in LLM Post-Training

**Conference**: NeurIPS 2026  
**arXiv**: [2605.06076](https://arxiv.org/abs/2605.06076)  
**OpenReview**: [https://openreview.net/forum?id=mpKLCN943S](https://openreview.net/forum?id=mpKLCN943S)  
**Code**: [https://github.com/Zodiark-ch/MechLocalization](https://github.com/Zodiark-ch/MechLocalization)  
**Area**: Interpretability  
**Keywords**: Mechanistic Interpretability, Post-Training Optimization, Circuit Discovery, Static Localization Lag, Free Evolution  
**Web**: [https://en.papernotes.org/NeurIPS2026/interpretability/navigating_by_old_maps_the_pitfalls_of_static_mechanistic_localization_in_llm_po/](https://en.papernotes.org/NeurIPS2026/interpretability/navigating_by_old_maps_the_pitfalls_of_static_mechanistic_localization_in_llm_po/)  

## TL;DR
By systematically tracking the structural evolution of Transformer circuits throughout supervised fine-tuning, this paper demonstrates that neural mechanisms inherently undergo free evolution, causing static mechanistic localization to suffer from severe temporal latency and exposing its perceived effectiveness on knowledge tasks as an illusion.

## Background & Motivation
Post-training optimization of large language models (LLMs)—spanning supervised fine-tuning (SFT), alignment via reinforcement learning, machine unlearning, and model editing—aims to impart new target capabilities while preserving pre-existing general competence across pervasiveness tasks. To protect models from catastrophic forgetting, recent research has gravitated toward the "locate-then-update" paradigm. Under this workflow, practitioners use mechanistic interpretability tools, such as causal mediation or automated circuit discovery, to isolate a compact subset of parameters deemed responsible for the target skill, subsequently freezing all remaining weights during adaptation. This entire operational setup rests on a critical, unverified core assumption: that an interpretability snapshot extracted from static pre-update weights can reliably serve as a navigational map for the dynamic trajectory of future parameter updates.

However, recent empirical analyses have revealed that mechanistic localization frequently lacks both completeness and exclusiveness. In an unconstrained optimization landscape, when parameters are subjected to gradient descent, the causal pathways governing a task can migrate and reconfigure across the computational graph. If critical components naturally drift from their initial neural locations toward alternative structures during fine-tuning, freezing all parameters outside an initial static footprint will prematurely lock down essential evolutionary pathways. Consequently, it remains unresolved whether static localization genuinely prevents multi-task interference or merely handicaps the natural consolidation of the underlying mechanism.

This paper tackles this fundamental tension by dissecting the intermediate neural dynamics throughout fine-tuning with and without parameter localization. **Core idea: introduce three dynamic metrics—Circuit Distance, Circuit Stability, and Circuit Conflict—to track structural drift, knowledge consolidation, and cross-task interference across fine-tuning steps, revealing that circuits exhibit intrinsic "free evolution," which renders static localization temporally obsolete and exposes its past success as an illusion tied to MLP-dominated tasks.**

## Method

### Overall Architecture
The investigation formalizes post-training as a multi-objective supervised fine-tuning process where target behavior on $\mathcal{D}_t$ is learned while preserving output predictions on a pervasiveness dataset $\mathcal{D}_p$. The minimal parameter update unit is defined at the component level: attention projection matrices ($W_q, W_k, W_v, W_o$) and MLP feed-forward matrices ($W_{\text{up}}, W_{\text{down}}$). The framework executes a four-stage pipeline: first, it identifies baseline circuits via a Boolean-complete logical circuit discovery approach combining noising and denoising activations; second, it continuously tracks three-dimensional structural metrics along the fine-tuning optimization trajectory; third, it benchmarks free evolution against static mechanistic and random parameter localization; finally, it explores predictive localization informed by future gradient trajectories.

The end-to-end framework and tracking methodology are illustrated in the flowchart below:

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Inputs: Model θ + Target Dataset Dt + Pervasiveness Dataset Dp"] --> B["Stage 1: Logical Circuit Discovery<br/>Ns+Dn dual causal patching to isolate AND/OR/ADDER gates"]
    B --> C["Stage 2: 3D Evolutionary Metric Tracking<br/>Compute CD migration + CS consolidation + CC conflict core"]
    C --> D["Stage 3: Comparative Localization Evaluation<br/>Benchmark Free Evolution vs Static Mechanistic vs Random"]
    D --> E["Stage 4: Predictive Foresight Localization<br/>Gradient-informed trajectory extrapolation beyond static lag"]
```

### Key Designs

**1. Logical Circuit Discovery: Boolean-Complete Gate Disentanglement via Dual Patching**

Standard circuit discovery algorithms relying strictly on corrupting clean runs (noising, Ns) effectively identify necessary AND and ADDER gates where any corrupted parent disrupts the output, but systematically fail to recover OR gates featuring parallel redundant channels. Conversely, restoring clean activations inside corrupted runs (denoising, Dn) captures OR and ADDER mechanisms but misses AND gates. To prevent structural biases when defining the initial component pool, this design formalizes the causal effect on edge $W_i \rightarrow W_j$ via interchange ablation over model logits:
$$I(W_i \rightarrow W_j) = |\mathbb{L}(x | \text{do}(W_i \rightarrow W_j)) - \mathbb{L}(x)|$$
The dual objective jointly balances output divergence under both intervention regimes:
$$\arg\min_{\mathcal{C}} \mathbb{E}_{(x,\tilde{x})\in\mathcal{T}} \left[ D(p_{\mathcal{G}}(y|x) \parallel p_{\mathcal{C}}(y|x,\tilde{x})) + D(p_{\mathcal{G}}(\tilde{y}|\tilde{x}) \parallel p_{\mathcal{C}}(\tilde{y}|\tilde{x},x)) \right] \quad \text{s.t.} \quad 1 - |\mathcal{C}| / |\mathcal{G}| \ge s$$
By comparing edge sets from $\mathcal{C}_{\text{Ns}}$ and $\mathcal{C}_{\text{Dn}}$, the framework cleanly extracts AND gates ($\mathcal{C}_{\text{Ns}} \setminus \mathcal{C}_{\text{Dn}}$), OR gates ($\mathcal{C}_{\text{Dn}} \setminus \mathcal{C}_{\text{Ns}}$), and ADDER gates ($\mathcal{C}_{\text{Ns}} \cap \mathcal{C}_{\text{Dn}}$), providing a faithful structural baseline before training begins.

**2. Three-Dimensional Circuit Dynamics: Metrics for Migration, Consolidation, and Interference**

To quantify how neural mechanisms transform during parameter updates, the paper eschews coarse discrete overlap percentages in favor of three fine-grained continuous metrics:
- **Circuit Distance ($CD$)**: Measures component migration across parameter states $\theta$ and $\theta'$ via the Manhattan distance of normalized edge-level causal effects:
$$CD = D_{\mathcal{G}}(\mathcal{G}^{\theta}, \mathcal{G}^{\theta'}) = \sum_{(W_i, W_j \in \mathcal{E})} |I(W_i \rightarrow W_j)^{\theta} - I(W_i \rightarrow W_j)^{\theta'}|$$
- **Circuit Stability ($CS$)**: Gauges internal knowledge consolidation by calculating the expected Spearman rank correlation ($\rho$) between edge importance rankings derived from two independent, identically distributed 20% subsets $s, s' \sim \mathcal{D}_t$:
$$CS(\theta') = \mathbb{E}_{s, s' \in \mathcal{D}_t} [\rho(\mathcal{C}_{s}^{\theta'}, \mathcal{C}_{s'}^{\theta'})]$$
A high $|CS|$ signifies that the neural representation has stabilized into a coherent, generalizable mechanism, whereas a low value reveals fragmented, evolving sub-features.
- **Circuit Conflict ($CC$)**: Maps task circuits into Conjunctive Normal Form (CNF) clauses $\Phi_t$ and $\Phi_p$, employing a Boolean Satisfiability (SAT) solver to extract the minimal UNSAT Core representing conflicting shared components:
$$CC(\theta) = \min_{n} \text{UNSAT}(\Phi_t^{\theta} \land \Phi_p^{\theta})$$

**3. Divergent Free Evolution & Deconstructing the Illusion of Effectiveness**

Tracking SFT trajectories without parameter freezing demonstrates that neural circuits are not static fixtures; they exhibit continuous, spontaneous "Free Evolution." Crucially, this evolution bifurcates into two distinct architectural behaviors:
- **Attention Modules (Skill-Centric)**: Responsible for token routing, induction patterns, and syntactic agreement, attention circuits experience drastic spatial migration ($CD_{\text{Attn}}$ is substantially higher, while $CS_{\text{Attn}}$ is volatile), shifting rapidly to new heads as gradient steps accumulate.
- **MLP Modules (Knowledge-Centric)**: Functioning as key-value associative memories with massive parameter density, MLPs exhibit strong inertia against physical migration (low $CD_{\text{MLP}}$), undergoing internal parameter refinement rather than positional drift (high $CS_{\text{MLP}}$).

This bifurcation explains why prior literature reported significant gains from static localization: benchmarks in knowledge editing and factual unlearning almost exclusively focus on MLP-heavy factual retrieval. The slow, gradual evolution of MLP weights masked the severe temporal latency of static interpretability maps, creating an "illusion of effectiveness." When tested on attention-driven reasoning or skill acquisition, static mechanistic localization performs no better than random component selection.

**4. Predictive Foresight Localization: Extrapolating Dynamic Parameter Trajectories**

To transcend the temporal lag inherent in static snapshots, the paper formulates the concept of "Future Mechanistic Localization"—hypothetically guiding parameter freezing using components identified from the converged post-training circuit. Empirical evaluation confirms that future-aware localization produces substantial Pareto improvements in both target accuracy and pervasiveness retention. Furthermore, across different circuit extraction methods, gradient-based attribution frameworks (such as EAP, WAGLE, and DEPN) consistently achieve lower $CD$ and higher $CS$ than discrete perturbation methods (ACDC, MEMIT). This demonstrates that first-order gradient flow inherently encodes prospective information about future parameter manifolds, providing the mathematical foundation for dynamic, predictive localization.

## Key Experimental Results

### Main Results
The framework was evaluated on Mistral-7B and LLaMA3-8B across 15 tasks. The table below presents the comparative results on LLM unlearning between a knowledge-centric task (WMDP-Bio) and an attention-dominated skill task (Induction), paired with OpenBookQA as the pervasiveness baseline:

| Task Type | Dataset | Localization Strategy | Forget Efficacy (FE ↑) | Retain Utility (RU ↑) | Circuit Distance ($CD_{\text{Attn}}$) | Circuit Distance ($CD_{\text{MLP}}$) | Circuit Conflict ($CC$ ↓) |
|---|---|---|---|---|---|---|---|
| Knowledge-centric (MLP) | WMDP-Bio | Free | 0.685 | 0.467 | 0.8412 | 0.5749 | 1055 |
| Knowledge-centric (MLP) | WMDP-Bio | Random | 0.716 | 0.441 | 1.1243 | 0.9557 | 1242 |
| Knowledge-centric (MLP) | WMDP-Bio | Mech | **0.736** | **0.457** | 1.0519 | **0.7391** | **1091** |
| Skill-centric (Attention) | Induction | Free | 0.873 | 0.324 | 1.2479 | 0.8949 | 1233 |
| Skill-centric (Attention) | Induction | Random | 0.952 | 0.359 | 1.5866 | 1.0547 | 1153 |
| Skill-centric (Attention) | Induction | Mech | **0.955** | **0.367** | 1.5593 | 1.1134 | **1129** |

### Ablation Study
The table below details the impact of localization methodologies and component capacity scaling on the Arithmetic reasoning task (paired with OpenBookQA):

| Evaluation Dimension | Strategy / Capacity | Target Accuracy (T-Acc ↑) | Pervasiveness Accuracy (P-Acc ↑) | Circuit Distance ($CD \times 10^{-5}$ ↓) | Circuit Stability ($CS$ ↑) | Circuit Conflict ($CC$ ↓) |
|---|---|---|---|---|---|---|
| Methodology Comparison | Gradient (WAGLE) | **0.74** | 0.25 | **1.31** | **0.89** | 1157 |
| Methodology Comparison | Gradient (DEPN) | 0.72 | **0.26** | **1.29** | 0.85 | **1137** |
| Methodology Comparison | Intervention (MEMIT) | 0.71 | 0.22 | 1.64 | 0.74 | 1344 |
| Methodology Comparison | Intervention (KN) | 0.72 | 0.23 | 1.68 | 0.72 | 1315 |
| Methodology Comparison | Circuit (CLUE-EAP) | 0.73 | **0.26** | **1.27** | 0.88 | 1212 |
| Capacity Ablation | 500 components (Mech) | 0.75 | 0.26 | 1.38 | 0.84 | 1105 |
| Capacity Ablation | 800 components (Mech) | **0.76** | 0.25 | 1.24 | 0.86 | 1247 |
| Capacity Ablation | 2,000 components (Mech) | 0.73 | 0.26 | 1.27 | **0.88** | 1212 |
| Capacity Ablation | 3,500 components (Mech) | 0.75 | **0.27** | 1.32 | 0.65 | 1142 |
| Capacity Control | 800 components (Random) | 0.75 | 0.25 | 1.21 | 0.82 | 1212 |

### Key Findings
- **Static Mechanistic Localization Parallels Random Selection on Skills**: On non-factual algorithmic tasks (Arithmetic, Bool, Gender), static mechanistic localization updating 800 isolated components performs virtually on par with updating 800 randomly selected components (T-Acc ~0.75 vs ~0.75). The primary driver of performance gain over full-parameter SFT is simply parameter count reduction rather than genuine mechanistic interpretability guidance.
- **The Capacity Scaling Dilemma**: Expanding the localized circuit size from 800 to 3,500 components allows the mask to capture latent components needed for future evolution, but at that scale, over 80% of total candidate parameters are unfrozen, rendering the core premise of "sparse mechanistic localization" vacuous.
- **Pervasiveness and Initial Mastery Dynamics**: Increasing the number of simultaneous pervasiveness tasks from 0 to 10 accelerates attention circuit migration ($CD_{\text{Attn}}$ rises from 1.4271 to 1.8549), as conflicting gradients force the model to disentangle shared polysemantic neurons into separate functional pathways.

## Highlights & Insights
- **"Navigating by Old Maps" Conceptual Breakthrough**: Provides a compelling conceptual shift by demonstrating that neural networks under optimization are fluid dynamical systems; treating static causal snapshots as eternal navigational charts produces severe structural lag.
- **Unmasking Evaluation Bias in Post-Training**: Pinpoints why past localization papers reported false confidence—experiments were disproportionately conducted on factual knowledge bases where massive MLP redundancy artificially suppressed visible circuit drift.
- **Gradient-Driven Foresight**: Demonstrates that accumulated gradient signals inherently hold higher predictive fidelity for post-update circuit states than static causal intervention masks, paving the way toward predictive, trajectory-aware localization algorithms.

## Limitations & Future Work
- **Computational Scalability of Automated Circuit Discovery**: Discovering complete logical circuits over dense multi-layer networks requires extensive causal patching runs, making continuous step-by-step circuit tracking across 70B+ model architectures computationally prohibitive.
- **Scope of Post-Training Paradigms**: The empirical baseline relies primarily on supervised fine-tuning; extending continuous circuit tracking to reinforcement learning loops (such as PPO and GRPO) and direct preference optimization (DPO) remains an important frontier.

## Related Work & Insights
- **vs ROME / MEMIT**: Factual editing methods treat feed-forward layers as static key-value lookups; this paper demonstrates that while MLP factual circuits drift slowly, attempting to transfer closed-form editing assumptions to multi-step reasoning or skill circuits collapses due to intense neural migration.
- **vs ACDC / EdgePruning**: Standard circuit discovery tools analyze static pre-trained checkpoints in isolation; this work extends circuit discovery across the continuous time axis of optimization, creating a bridge between mechanistic interpretability and learning dynamics.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Pioneering empirical framework that systematically disproves the universal validity of static mechanistic localization across fine-tuning dynamics.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across 15 benchmarks, Mistral/LLaMA architectures, 5 random seeds, and multi-faceted ablation metrics.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally articulate narrative with the intuitive "old maps" metaphor and rigorous mathematical formulation.
- Value: ⭐⭐⭐⭐⭐ Critical corrective value for the fields of model editing, unlearning, parameter-efficient fine-tuning, and AI safety.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Intrinsically Interpretable Attention via Sparse Post-Training](intrinsically_interpretable_attention_via_sparse_post-training.md)
- [\[ECCV 2026\] Towards Robustness against Typographic Attack with Training-free Concept Localization](https://en.papernotes.org/ECCV2026/interpretability/towards_robustness_against_typographic_attack_with_training-free_concept_localiz/)
- [\[AAAI 2026\] LLM Circuit Analyses Are Consistent Across Training and Scale](../../AAAI2026/interpretability/llm_circuit_analyses_consistent_across_training_and_scale.md)
- [\[ICML 2026\] Certified Circuits: Stability Guarantees for Mechanistic Circuits](../../ICML2026/interpretability/certified_circuits_stability_guarantees_for_mechanistic_circuits.md)
- [\[ICLR 2026\] Formal Mechanistic Interpretability: Automated Circuit Discovery with Provable Guarantees](../../ICLR2026/interpretability/formal_mechanistic_interpretability_automated_circuit_discovery_with_provable_gu.md)

</div>

<!-- RELATED:END -->
