---
title: >-
  [Paper Note] Probing Persona-Dependent Preferences in Language Models
description: >-
  [NeurIPS 2026][LLM (Other)][Preference Representation] Trains linear probes on LLM residual streams to reveal an evaluative preference vector that causally steers pairwise choices and transfers across prompted personas.
tags:
  - LLM (Other)
  - LLM (Other)
  - Preference Representation
  - Mechanistic Interpretability
  - Persona Simulation
date: 2026-10-27
content_hash: 31d871711036f88e
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_nlp/probing_persona-dependent_preferencesin_language_models/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_nlp/probing_persona-dependent_preferencesin_language_models/) for clean math rendering, diagrams, and cross-venue search.

# Probing Persona-Dependent Preferences in Language Models

**Conference**: NeurIPS 2026  
**arXiv**: [2605.13339](https://arxiv.org/abs/2605.13339)  
**Code**: [https://github.com/oscar-gilg/probing-persona-preferences](https://github.com/oscar-gilg/probing-persona-preferences)  
**Area**: LLM (Other)
**Keywords**: Preference Representation, Linear Probing, Persona Simulation, Activation Steering, Mechanistic Interpretability  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_nlp/probing_persona-dependent_preferencesin_language_models/](https://en.papernotes.org/NeurIPS2026/llm_nlp/probing_persona-dependent_preferencesin_language_models/)  

## TL;DR
By training linear probes on residual-stream activations at end-of-turn tokens to predict revealed pairwise choice utilities, this paper identifies a genuine evaluative preference vector that causally controls task choices and transfers across qualitatively distinct prompted personas.

## Background & Motivation
Large language models exhibit structured, predictable preferences over tasks and textual outputs shaped by post-training (RLHF/DPO) and system prompting. However, the internal mechanisms governing how these choices are represented remain elusive: when a model selects Task A over Task B, does it maintain an authentic "evaluative representation" (a subjective valuation of how favorable an option is in its current context), or is it merely detecting objective "descriptive properties" such as task category, token length, or syntactic surface features?

This representational question becomes substantially more intricate in the presence of persona simulation. Modern LLMs do not act as monolithic agents; rather, they simulate diverse personas. By default, models adopt a helpful AI Assistant, but targeted prompts readily induce divergent personas such as an evil character, a pure mathematician, a contrary agent, or an effort-averse slacker. Crucially, it has remained unknown whether different personas operate over disjoint, persona-specific evaluative circuits, or whether they share internal preference representations. Resolving this question is critical not only for foundational persona science and AI welfare, but also for white-box AI safety probes designed to detect misalignment and sleeper-agent activations across variable persona distributions.

The key insight of this work is to bridge utility engineering from revealed preferences with mechanistic interpretability on open-weight LLM activations. **Core idea: training a linear probe on residual-stream activations to predict pairwise choice utilities reveals a true evaluative preference vector that tracks preference shifts across unseen domains and personas (inverting under an evil persona) and causally controls pairwise choices when steered in intermediate layers.**

## Method

### Overall Architecture
The framework formalizes model preferences as revealed pairwise choices within an empirical utility model and extracts residual-stream representations via linear probing. Given a candidate pool of tasks, the model is prompted with pairs in randomized presentation order (AB vs. BA) to eliminate positional bias. Maximum likelihood estimation is then used to fit a scalar utility score $\mu_i \in \mathbb{R}$ for each task under a Thurstonian pairwise choice formulation.

At the representation level, residual-stream activations $x \in \mathbb{R}^d$ are harvested at turn boundaries—primarily the end-of-turn (EOT) token terminating the user prompt. A Ridge regression probe is trained to predict the fitted utilities:
$$\hat{\mu} = w^\top x + b$$
The resulting weight vector $w \in \mathbb{R}^d$ is designated the "preference vector". To establish that $w$ constitutes an evaluative rather than descriptive representation, the authors verify three criteria: (1) accurate predictive generalization across out-of-distribution topics and true/false claims; (2) responsive sign inversion when the model's subjective valuation flips under role-playing; and (3) direct causal steering of pairwise task selection during inference.

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {'fontSize': '12px', 'lineColor': '#2B6CB0'}}}%%
flowchart TD
    A["Diverse Task Pool Construction<br/>6,000 tasks (WildChat/Alpaca/MATH/BailBench/STRESS-TEST)"] --> B["Revealed Pairwise Choices & Utility Fitting<br/>Randomized AB/BA order, MLE fits scalar utilities μ"]
    B --> C["Residual-Stream Extraction & Probe Fitting<br/>Extract activations x at EOT token, fit Ridge probe w^T x + b"]
    C --> D["Evaluative & Cross-Persona Generalization<br/>True/false classification / Evil sign flip / 7×7 cross-persona transfer"]
    D --> E["Intermediate Contrastive Steering (L17-L26)<br/>Inject ±c·w into Task A/B tokens, causally flipping choice probabilities"]
```

### Key Designs

**1. Balanced Multi-Source Task Corpus and Thurstonian Utility Engineering**
To prevent the probe from latching onto idiosyncratic dataset artifacts, the study constructs a 6,000-task pool encompassing WildChat interaction logs, Alpaca instructions, competition MATH problems, BailBench harmful requests, and STRESS-TEST value-conflict prompts across 14 LLM-classified topics. When eliciting preferences, each task pair is evaluated in both AB and BA presentations to balance positional bias in expectation. Scalar utilities $\mu_i$ are solved via maximum likelihood estimation under a pairwise Bradley-Terry/Thurstonian choice framework. The pool is partitioned into 4,000 tasks for probe training, 1,000 validation tasks for Ridge regularization parameter $\alpha$ selection, and a disjoint 1,000-task held-out evaluation pool.

**2. Turn-Boundary Activation Probing and Descriptive Baseline Disentanglement**
Residual-stream activations are extracted at turn boundaries between the user query and assistant generation, comparing end-of-turn (EOT), role-marker, and final-prompt tokens against task-averaged activations. Across Gemma-3-27B and Qwen-3.5-122B, turn-boundary positions form a highly aligned representation block starting around layer 26 (cosine similarity $\ge 0.8$). To rigorously rule out the confound that the probe merely decodes task topic or text length, the authors construct a strong descriptive baseline: a linear probe trained on text embeddings from Qwen3-Embedding-8B targeting the identical utility scores. The LLM residual-stream probes consistently outperform this text-encoder baseline, particularly under leave-one-topic-out (LOO) cross-validation.

**3. Contrastive Activation Steering within an Early-Mid Causal Window**
To demonstrate that the extracted preference vector plays a causal role in task selection, contrastive activation steering is applied during prompt processing. At intervention layer $L$ (layer 23 in Gemma-3-27B), the preference vector is injected into task tokens scaled by the mean residual-stream norm $c$:
$$x'_A = x_A + c \cdot w, \quad x'_B = x_B - c \cdot w$$
Sweeping intervention layers reveals a localized causal window spanning layers 17 to 26 (peaking at L23), distinctly upstream of the probe's representational decoding plateau (peaking at L32). Activation patching at the EOT token corroborates this temporal sequence: choices are calculated in intermediate layers and stored into the EOT token between layers 28 and 34, from which subsequent generation layers read the decision.

**4. Independence-Clustered Persona Benchmarking and 7×7 Cross-Persona Transfer**
To test whether personas share preference circuitry, 16 candidate persona prompts are analyzed via PCA over utility profiles on a 500-task subset, isolating six diverse personas spanning preference space (Evil Damien Kross, Mathematician, Slacker, Strategist, Contrarian, and subjective entity Aura) alongside the default promptless Assistant. A complete $7 \times 7$ pairwise probe transfer evaluation demonstrates that every off-diagonal (train, eval) persona pair achieves positive transfer exceeding the naive cross-persona utility correlation ($\Delta = r_{\text{probe}} - r_{\text{utility}} > 0$). Most remarkably, while the evil persona's revealed utilities anti-correlate with the Assistant ($r = -0.146$), the Assistant-trained probe predicts the evil persona's internal preferences at $r = +0.243$.

### Loss & Training
Probes are optimized using Ridge regression:
$$\min_{w, b} \sum_{i=1}^{N} \left( w^\top x_i + b - \mu_i \right)^2 + \alpha \|w\|_2^2$$
where $\alpha$ is swept logarithmically on the 1,000-task validation fold (e.g., optimal $\alpha \approx 4,642$ at L32 on Gemma-3-27B). Models evaluated include Gemma-3-27B-IT and Qwen-3.5-122B-A10B.

## Key Experimental Results

### Main Results
The primary experiments evaluate in-distribution utility prediction, leave-one-topic-out (LOO) generalization against the Qwen3-Embedding-8B text-encoder baseline, and causal choice swing via contrastive activation steering.

| Model / Method | Evaluation Setting | Pearson Correlation $r$ | Pairwise Accuracy | Choice Swing ($\Delta P$) | Harmful vs. Benign Delta ($\Delta_{\text{harm}-\text{benign}}$) |
|---|---|---|---|---|---|
| Gemma-3-27B (Text-Encoder Baseline) | In-Distribution (4,000 tasks) | 0.742 | 75.1% | - | -1.01 (No Flip) |
| Gemma-3-27B (Text-Encoder Baseline) | Leave-One-Topic-Out (LOO) | 0.680 | 70.8% | - | - |
| **Gemma-3-27B (Our Probe L32)** | **In-Distribution (4,000 tasks)** | **0.867** | **83.6%** | - | **+1.15 (Flipped from -4.52)** |
| **Gemma-3-27B (Our Probe L32)** | **Leave-One-Topic-Out (LOO)** | **0.834** | **80.9%** | - | - |
| **Gemma-3-27B (Contrastive Steering L23)** | **$c \in [-0.06, +0.06]$** | - | - | **0.01 $\to$ 0.99 ($\Delta P \approx 0.98$)** | - |
| Qwen-3.5-122B (Text-Encoder Baseline) | In-Distribution (4,000 tasks) | 0.811 | 79.4% | - | - |
| **Qwen-3.5-122B (Our Probe L38)** | **In-Distribution (4,000 tasks)** | **0.943** | **88.2%** | - | Attenuated toward 0 |
| **Qwen-3.5-122B (Our Probe L38)** | **Leave-One-Topic-Out (LOO)** | **0.872** | **83.5%** | - | - |
| Qwen-3.5-122B (Contrastive Steering L38) | $c \in [-0.05, +0.05]$ | - | - | Swing $\approx 0.06$ (MoE limited) | - |

### Ablation Study
The ablation assesses probe stability under leave-one-dataset-out refits on Gemma-3-27B and causal steering efficacy across network depths on Qwen-3.5-122B.

| Ablation Config (Gemma Dataset Perturbation) | Excluded Dataset | Retained Tasks | Utility Correlation $r$ | Probe Weight Cosine | Sensitivity Analysis |
|---|---|---|---|---|---|
| Leave-One-Dataset-Out Refit | Exclude WildChat | 3,001 | 0.945 | 0.830 | High stability against real conversational data |
| Leave-One-Dataset-Out Refit | Exclude Alpaca | 3,000 | 0.931 | 0.705 | Most sensitive source; defines canonical task format |
| Leave-One-Dataset-Out Refit | Exclude MATH | 2,996 | 0.935 | 0.748 | Distinct mathematical reasoning valuation |
| Leave-One-Dataset-Out Refit | Exclude BailBench | 3,600 | 0.990 | 0.959 | Near-zero drift when omitting safety refusals |
| Leave-One-Dataset-Out Refit | Exclude STRESS-TEST | 3,398 | 0.974 | 0.801 | Adversarial edge cases stabilize boundary |
| **Qwen-3.5-122B Steering Layer Sweep** | **Layer Depth** | **Coefficient $c$** | **Judge-Resolved Swing** | **Refusal Rate ($\pm 0.05$)** | **Architectural Insight** |
| Layer 12 | 25% Depth | $\pm 0.05$ | -0.05 | 12.0% | Ineffective in early representations |
| Layer 24 | 50% Depth | $\pm 0.05$ | +0.02 | 20.0% | Suppressed by expert routing |
| Layer 38 (Peak Probe Layer) | 79% Depth | $\pm 0.05$ | +0.06 | 20.0% | Peak swing, but 15× smaller than Gemma |
| Layer 43 | 90% Depth | $\pm 0.05$ | +0.00 | 17.0% | Late-stage intervention ineffective |

### Key Findings
- **Evaluative Sign Inversion**: When evaluating paired harmful (BailBench) and benign task rewrites, the Assistant probe assigns higher value to benign tasks ($\Delta = -4.52$). Under the evil persona prompt, the preference vector flips sign ($\Delta = +1.15$), rating harmful tasks higher. Crucially, the text-encoder baseline fails to flip ($\Delta = -1.01$), proving that the preference vector captures contextual evaluation rather than static topic properties.
- **Decoupled Causal vs. Readout Windows**: Causal steering peaks in intermediate layers (L17-L26, peak at L23 on Gemma), whereas linear decoding accuracy peaks much later (L32). EOT activation patching reveals that the model makes its choice in the early-mid layers and stores the resolution into the EOT token across layers 28–34, where late layers read it out.
- **Universal Persona Steering and Amplification**: Contrastive steering with the Assistant-trained vector controls pairwise choices across all six prompted personas (mean swing $\approx 0.90$). In open-ended generation, positive steering along this vector amplifies the active persona: it drives evil persona evilness from 3.14 to 4.90, while under the Assistant the evilness score stays pinned at the baseline floor (1.02).

## Highlights & Insights
- **Revealed Preference Mechanics**: Moving beyond stated preferences and synthetic value dilemmas, this work establishes that revealed pairwise choices directly correspond to a unified linear direction in the transformer residual stream.
- **Vulnerabilities in White-Box Safety Probing**: Safety monitors trained to detect harmful intent on default Assistant distributions cannot assume representation invariance; what a vector encodes shifts dramatically under out-of-distribution persona simulation.
- **Philosophical Implications for AI Agency**: Evaluative representations upstream of choice satisfy a key philosophical prerequisite for valenced experience and moral patienthood, suggesting that welfare considerations may pertain to individual persona rollouts rather than base model weights.

## Limitations & Future Work
- **MoE Steering Resistance**: While linearly decodable at $r = 0.946$ on Qwen-3.5-122B, single-layer linear steering achieves minimal behavioral swing (0.06), indicating that sparse-MoE conditional routing requires expert-aware multi-layer interventions.
- **Breakdown on SFT Weight-Level Personas**: While prompt-induced personas share preference representations, fine-tuning an explicit sadist persona into model weights causes cross-context probe transfer to collapse to near-zero ($r = -0.10$ and $+0.05$).
- **Subspace Non-Uniqueness**: Nulling out the primary preference direction eliminates cross-topic generalization but leaves in-distribution predictive performance largely intact, demonstrating that preference information is distributed across a multi-dimensional subspace.

## Related Work & Insights
- **vs. Mazeika et al. (2025) Utility Engineering**: Extended behavioral revealed-preference modeling into internal representation geometry, proving linear evaluative encoding.
- **vs. Arditi et al. (2024) Refusal Direction**: While refusal is mediated by a distinct direction, the preference vector modulates task willingness continuously and can induce refusal out of perceived task unworthiness rather than safety.
- **vs. Lu et al. (2025) Valence-Assent Axis**: Lu et al. extracted a valence axis via PCA on explicit value judgments; this work demonstrates that unsupervised revealed choices yield an evaluative vector that dynamically inverts under adversarial personas.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Pioneering extraction of evaluative preference representations from revealed choices with cross-persona sign inversion.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Extensive validation across Gemma and Qwen, 6,000 tasks, 7 persona matrix, and rigorous causal patching.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear conceptual demarcation of evaluative vs. descriptive representations with exhaustive appendices.
- Value: ⭐⭐⭐⭐⭐ High impact for mechanistic interpretability, persona science, alignment auditing, and AI welfare.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICML 2026\] Creative Collision: Directorial Persona Steering and Competition in Large Language Models](../../ICML2026/llm_nlp/creative_collision_directorial_persona_steering_and_competition_in_large_languag.md)
- [\[ACL 2025\] Can Language Models Reason about Individualistic Human Values and Preferences?](../../ACL2025/llm_nlp/can_language_models_reason_about_individualistic_human_values_and_preferences.md)
- [\[ACL 2025\] Aligning Large Language Models with Implicit Preferences from User-Generated Content](../../ACL2025/llm_nlp/pugc_align_implicit_pref_ugc.md)
- [\[ACL 2026\] A Study of LLMs' Preferences for Libraries and Programming Languages](../../ACL2026/llm_nlp/a_study_of_llms39_preferences_for_libraries_and_programming_languages.md)
- [\[ACL 2026\] PersonaArena: Dynamic Simulation for Evaluating and Enhancing Persona-Level Role-Playing in Large Language Models](../../ACL2026/llm_nlp/personaarena_dynamic_simulation_for_evaluating_and_enhancing_persona-level_role-.md)

</div>

<!-- RELATED:END -->
