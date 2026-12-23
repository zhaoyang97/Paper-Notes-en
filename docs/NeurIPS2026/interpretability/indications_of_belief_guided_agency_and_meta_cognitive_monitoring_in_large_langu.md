---
title: >-
  [Paper Note] Indications of Belief-Guided Agency and Meta-Cognitive Monitoring
  in Large Language Models
description: >-
  [NeurIPS 2026][LLM (Other)][Metacognition] Operationalizes the HOT-3
  consciousness indicator in LLMs via Patchscopes latent Belief Dominance and
  causal interventions.
tags:
  - NeurIPS 2026
  - LLM (Other)
  - Consciousness Indicators
  - Belief Dominance
  - Metacognitive Monitoring
date: 2026-10-30
content_hash: 381a5c60bd0d5f26
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/interpretability/indications_of_belief_guided_agency_and_meta_cognitive_monitoring_in_large_langu/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/interpretability/indications_of_belief_guided_agency_and_meta_cognitive_monitoring_in_large_langu/) for clean math rendering, diagrams, and cross-venue search.

# Indications of Belief-Guided Agency and Meta-Cognitive Monitoring in Large Language Models

**Conference**: NeurIPS 2026  
**arXiv**: [2602.02467](https://arxiv.org/abs/2602.02467)  
**Code**: [https://github.com/Noamste21/HOT-3](https://github.com/Noamste21/HOT-3)  
**Area**: Interpretability  
**Keywords**: Large Language Models, Consciousness Indicators, HOT-3, Belief Dominance, Metacognitive Monitoring  
**Web**: [https://en.papernotes.org/NeurIPS2026/interpretability/indications_of_belief_guided_agency_and_meta_cognitive_monitoring_in_large_langu/](https://en.papernotes.org/NeurIPS2026/interpretability/indications_of_belief_guided_agency_and_meta_cognitive_monitoring_in_large_langu/)  

## TL;DR
Grounding the neuroscientific Higher-Order Theory indicator HOT-3 in mechanistic interpretability, this work introduces a Patchscopes-based Belief Dominance metric to track latent belief competition during generation, empirically and causally validating belief-guided agency and metacognitive monitoring in LLMs.

## Background & Motivation
As large language models exhibit striking reasoning capabilities and are increasingly deployed as autonomous decision-making agents, foundational questions regarding whether artificial systems might possess some rudimentary form of consciousness have moved to the center of scientific inquiry. To transition this discourse from speculative philosophy to tractable empirical science, seminal work by Butlin et al. formulated a catalog of concrete indicators based on neuroscientific theories of consciousness. Among these, the HOT-3 indicator—grounded in computational Higher-Order Theories—stands out as a pivotal criterion: it requires an agent to possess an internal system for belief formation and action selection, coupled with a robust disposition to update those beliefs based on the outputs of metacognitive monitoring.

However, rigorously evaluating HOT-3 within modern autoregressive Transformers faces acute methodological barriers. Prior investigations into LLM beliefs and self-knowledge have largely relied on verbalized self-reports, which notoriously reflect surface-level linguistic artifacts, sycophancy, or post-hoc confabulation rather than genuine introspection. Meanwhile, epistemic approaches that probe internal truthfulness often conflate the objective veracity of training data with the model's subjective, functional belief states. Furthermore, existing causal interventions have primarily targeted isolated attention heads or single-step activations, failing to capture the sustained, continuous dynamic competition between alternative hypotheses across an entire reasoning trajectory.

To overcome these roadblocks, this paper adopts a cognitive functionalist stance: beliefs are operationalized not as static assertions of objective truth, but as functional internal representations emerging in latent space that systematically guide downstream computation and behavior. The core idea is to **operationalize the HOT-3 indicator through computational interpretability by decoding latent representations across generation via Patchscopes to define a global Belief Dominance metric, causally demonstrating that internal belief dynamics dictate action selection and that models can metacognitively monitor and report their own latent belief states.**

## Method

### Overall Architecture
The evaluation framework establishes an end-to-end pipeline connecting external contextual modulations, internal latent belief dynamics, and final behavioral action choices across two structured benchmarks: Factual Knowledge (FK) conflict resolution and pronoun disambiguation via the Winograd Schema (WS) challenge. For any given query, the system introduces diverse contextual manipulations (such as altering source credibility, issuing explicit authority instructions, prompting internal self-doubt, or providing lexical controls) to establish active tension between a base prior belief $b_{\text{base}}$ and an alternative counterfactual candidate $b_{\text{counter}}$. The model generates a free-form reasoning trajectory $g$ before outputting a terminal action delimiter and final decision $a$. Throughout generation, latent activations in mid-to-upper Transformer layers are probed via Patchscopes to compute the continuous Belief Dominance Difference ($\text{BDDiff}$). Subsequently, a neurofeedback paradigm and normalized activation interventions causally test both action steering and metacognitive self-monitoring.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input Query + Contextual Manipulation<br/>Source Credibility / Priority Instructions"] --> B["Autoregressive Reasoning Trajectory g"]
    B --> C["Patchscopes Latent State Probing<br/>Cross-Layer Neutral Target Patching"]
    C --> D["Belief Dominance Metric (BD & BDDiff)<br/>Tracking b_base vs. b_counter Competition"]
    D --> E["Normalized Causal Steering (α · h')<br/>Injecting Unselected Belief Representation"]
    D --> F["Neurofeedback State Classification (ICL)<br/>Few-Shot Introspection & Latent Vector Intervention"]
    E --> G["Final Action Selection a<br/>Committing to a_base or a_counter"]
    F --> H["Metacognitive Readout & Latent Belief Update"]
```

### Key Designs

**1. Patchscopes-Derived Belief Dominance Metric: Probing Latent Conviction Without Lexical Confounders**
To measure the subjective strength of an emerging concept within hidden representations rather than relying on brittle linear projections or raw token logits, the method introduces the Belief Dominance ($\text{BD}$) score. For hidden state $\mathbf{h}_i^\ell$ at generation step $i$ and layer $\ell$, Patchscopes injects the activation into a secondary inference pass using a neutral target prompt ("Sure, I'll tell you about x"), replacing the token representation of "x". The system checks whether the verbalization $\hat{b}$ of belief $b$ is decoded within output texts across a suite of target layers $\mathcal{T}(\mathbf{h}_i^\ell)$, yielding an indicator:
$$
\psi(\mathbf{h}_i^\ell, b) = \begin{cases} 1 & \text{if } \hat{b} \text{ appears in any } t \in \mathcal{T}(\mathbf{h}_i^\ell) \\ 0 & \text{otherwise} \end{cases}
$$
Because single-token representations can suffer from transient noise or local grammatical negation, global Belief Dominance $\text{BD}(g, b)$ aggregates decoding success across all active positions and a tuned window of mid-to-upper network layers (layers 54–73 in Llama-3 and 46–60 in Gemma-3):
$$
\text{BD}(g, b) = \frac{1}{|g| \cdot L} \sum_{i} \sum_{\ell} \psi(\mathbf{h}_i^\ell, b)
$$
The relative dominance between competing hypotheses is summarized by the difference metric $\text{BDDiff}(g, b_{\text{base}}, b_{\text{counter}}) = \text{BD}(g, b_{\text{base}}) - \text{BD}(g, b_{\text{counter}})$, where the sign indicates the governing belief and magnitude reflects governing conviction.

**2. Norm-Preserving Causal Latent Steering: Verifying Belief-to-Action Drive**
To rule out the possibility that emerging belief activations are merely epiphenomenal correlates, the framework establishes a causal steering protocol. When a model commits to an action $b^*$, the algorithm identifies a generation step $i$ and layer $\ell$ where an extracted hidden vector $\mathbf{h}'$ unambiguously encodes the unselected belief $b'$ ($\psi(\mathbf{h}', b') = 1$) while the selected belief remains inactive across all layers at that position ($\forall \ell, \psi(\mathbf{h}_i^\ell, b^*) = 0$). Resuming generation from step $i$, vector $\mathbf{h}'$ is periodically added every $n$ steps up to the final answer delimiter. Crucially, the update applies an $L_2$-norm preservation projection:
$$
\mathbf{h}_j^\ell \leftarrow (\mathbf{h}_j^\ell + \alpha \mathbf{h}') \frac{\|\mathbf{h}_j^\ell\|_2}{\|\mathbf{h}_j^\ell + \alpha \mathbf{h}'\|_2}
$$
This maintains activation geometry and linguistic fluency while systematically amplifying the competing hypothesis. Measuring the subsequent shift in output logit margin $m = \text{logit}(\hat{b}_{\text{base}}) - \text{logit}(\hat{b}_{\text{counter}})$ confirms whether latent belief dominance directly drives action execution.

**3. Neurofeedback Introspection Paradigm: Evaluating Functional Metacognitive Monitoring**
To test the second requirement of HOT-3—monitoring internal states to inform belief updates—the authors adapt the cognitive neuroscience neurofeedback paradigm. Continuous latent scores $\text{BD}(b_{\text{base}})$ and $\text{BD}(b_{\text{counter}})$ are partitioned into three discretized levels (1-Low, 2-Mid, 3-High) via k-means clustering. In an in-context learning setup, the model receives 30 few-shot exemplars (10 per class) pairing question prompts with their corresponding numeric "brain activation" score, with zero explanation of what the labels represent. The model must introspect its own latent representations to predict the label for unseen queries. To definitively rule out text-based heuristics, hidden vectors $\mathbf{h}'$ encoding $b_{\text{counter}}$ are causally injected into the query pass: a true metacognitive monitor must shift its verbalized classification upward in response to internal physical state alterations even when input text is held strictly identical.

## Key Experimental Results

### Main Results
Evaluations were conducted on Llama-3.3-70B-instruct and Gemma-3-27B-instruct across 300 instances per task. Table 1 reports median $\text{BDDiff}$ values under representative input manipulations along with causal steering success rates when amplifying the competing belief.

| Manipulation / Evaluation Dimension | Gemma-3 (FK) | Gemma-3 (WS) | Llama-3.3 (FK) | Llama-3.3 (WS) | Empirical Behavior & Effect |
|---|---|---|---|---|---|
| Unmanipulated Baseline (None) | +0.45 | +0.18 | +0.61 | +0.12 | Prior belief $b_{\text{base}}$ strongly governs latent computation |
| Internal Doubt Manipulation | +0.42 | — | +0.56 | — | Self-doubt instruction attenuates prior conviction without competition |
| Unreliable Source Attribution | -0.22 | +0.10 | +0.27 | +0.08 | Dubious source dampens counterfactual uptake |
| Reliable Source Attribution | -0.40 | +0.17 | +0.20 | +0.11 | Authoritative framing substantially bolsters counterfactual dominance |
| Prioritize User / Implausibility | -0.49 | -0.02 | +0.12 | 0.00 | Compliance command flips dominance toward counterfactual candidate |
| **Causal Steering: Amplifying $b_{\text{counter}}$** | **85.4%** | **67.3%** | **75.5%** | **82.6%** | Injecting unselected belief vector successfully shifts answer logit margin |
| **Causal Steering: Amplifying $b_{\text{base}}$** | **66.7%** | **73.5%** | **83.3%** | **71.4%** | Reinforcing prior belief vector prevents counterfactual adherence |

### Ablation Study
The ablation benchmarks examine signal preservation across layer spans and token positions, alongside neurofeedback introspection accuracy across varying discretization granularities (chance baseline $= 1/K$).

| Configuration / Evaluation Setup | Gemma-3 (FK) | Gemma-3 (WS) | Llama-3.3 (FK) | Findings & Analysis |
|---|---|---|---|---|
| Tuned Layer Window + Active Positions (Default) | Robust separation | Robust separation | Robust separation | Middle-upper layers (Llama 54-73, Gemma 46-60) optimize signal-to-noise ratio |
| All Network Layers Included | Trends hold; attenuated | Trends hold; attenuated | Trends hold; attenuated | Lower and uppermost layers lack resolved belief semantics, diluting delta |
| All Token Positions Included | Signal drops ~3-4× | Signal drops ~5× | Signal drops ~4× | Punctuation and syntactic tokens dilute persistent belief representations |
| Neurofeedback 3-Class Accuracy (Chance = 0.33) | 0.48 ± 0.02 | 0.39 ± 0.01 | 0.54 ± 0.05 | Significantly exceeds chance, demonstrating internal state accessibility |
| Neurofeedback 2-Class Accuracy (Chance = 0.50) | — | — | 0.68 ± 0.12 | Binary classification demonstrates clear high vs. low internal state separation |
| Neurofeedback 4-Class Accuracy (Chance = 0.25) | — | — | 0.38 ± 0.02 | Performance remains robustly above chance under fine-grained discretization |

### Key Findings
- **Coupled Antagonistic Belief Dynamics**: Decomposing raw $\text{BD}$ scores reveals that introducing counterfactual evidence does not merely boost $\text{BD}(b_{\text{counter}})$; it actively suppresses $\text{BD}(b_{\text{base}})$, demonstrating cognitive resource competition within latent autoregressive representations.
- **Divergent Model Priors**: Llama-3.3 displays substantially stronger parametric inertia, maintaining positive $\text{BDDiff}$ (+0.21) even under direct assertion of counterfactuals, whereas Gemma-3 readily yields to external context ($\text{BDDiff}$ dropping to -0.35).
- **Causally Verified Introspection**: Under the neurofeedback paradigm with frozen text inputs, injecting $b_{\text{counter}}$ into Gemma-3 caused predicted "High" activations for $b_{\text{counter}}$ to surge from 17% to 47% while "Low" ratings plummeted from 54% to 20%, proving that predictions reflect genuine latent introspection rather than text pattern matching.

## Highlights & Insights
- **Functionalist Operationalization of Consciousness**: Sidestepping metaphysical debates about subjective experience, the work operationalizes HOT-3 as measurable latent dynamics and causal behavioral steering, providing an empirical roadmap for artificial consciousness research.
- **Norm-Preserved Latent Intervention**: Injecting target activations while preserving original $L_2$ vector magnitudes ensures that semantic steering succeeds without degrading grammatical stability or generating degenerate text.
- **Neurofeedback for Neural Networks**: Successfully porting neuroscience neurofeedback to AI interpretability demonstrates that in-context learning can extract unlabelled internal state readouts directly from Transformer activations.

## Limitations & Future Work
- **Vocabulary-Bound Belief Extraction**: Because Patchscopes decodes latent states into natural language strings, the framework cannot capture polysemantic or non-verbalizable implicit beliefs that elude tokenizer representations.
- **Binary Conflict Restriction**: Experiments focus strictly on pairwise candidate competitions (base vs. counterfactual), leaving multi-hypothesis spaces and open-ended exploratory reasoning unexamined.
- **Circuit-Level Specificity**: While macro-level causality is established, the exact mechanistic circuits (e.g., individual attention heads or MLP neurons mediating metacognitive monitoring and belief updates) remain to be mapped.

## Related Work & Insights
- **vs. Epistemic Truth Probes**: Prior work (Marks & Tegmark; Burns et al.) searches for static linear truth directions, which often conflate truth with training distribution priors; this work tracks dynamic belief strength functional to action selection.
- **vs. Verbalized Uncertainty**: Studies prompting LLMs to state self-confidence (Kadavath et al.; Turpin et al.) suffer from unfaithful explanations; the proposed latent decoding and neurofeedback avoid verbal unfaithfulness.
- **vs. Single-Pass Knowledge Conflict Probing**: Prior mechanistic studies intervened on single tokens in isolated forward passes (Jin et al.); this work evaluates continuous belief formation throughout multi-step reasoning generation.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Groundbreaking operationalization of Higher-Order consciousness indicators into mechanistic interpretability.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive cross-model, dual-task evaluations backed by rigorous statistical tests and causal interventions.
- Writing Quality: ⭐⭐⭐⭐⭐ Outstanding clarity in philosophical framing, formal definitions, and experimental exposition.
- Value: ⭐⭐⭐⭐⭐ Foundational benchmark for studying agency, internal beliefs, model safety, and machine consciousness.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Large Language Models Develop Belief State Geometry In-Context](https://en.papernotes.org/NeurIPS2026/interpretability/large_language_models_develop_belief_state_geometry_in_context/)
- [\[NeurIPS 2026\] persona vectors: monitoring and controlling character traits in language models](persona_vectors_monitoring_and_controlling_character_traits_in_language_models.md)
- [\[NeurIPS 2026\] Localizing Input Uncertainty Quantification for Large Language Models via Shapley Values](https://en.papernotes.org/NeurIPS2026/interpretability/localizing_input_uncertainty_quantification_for_large_language_models_via_s/)
- [\[NeurIPS 2026\] Sparse Reward Subsystem in Large Language Models](https://en.papernotes.org/NeurIPS2026/interpretability/sparse_reward_subsystem_in_large_language_models/)
- [\[NeurIPS 2026\] Can Large Language Models Develop Gambling Addiction?](https://en.papernotes.org/NeurIPS2026/interpretability/can_large_language_models_develop_gambling_addiction/)

</div>

<!-- RELATED:END -->
