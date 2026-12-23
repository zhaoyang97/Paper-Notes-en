---
title: >-
  [Paper Note] How Do Language Models Compose Functions?
description: >-
  [NeurIPS 2026][LLM (Other)][compositional reasoning] This paper investigates the latent mechanisms employed by feedforward large language models when solving two-hop factual and functional compositions $g(f(x))$, revealing a duality between multi-step compositional computation and direct idiomatic retrieval that is strongly governed by linear translation geometry across embedding spaces.
tags:
  - "NeurIPS 2026"
  - "LLM (Other)"
  - "compositional reasoning"
  - "compositionality gap"
  - "mechanistic interpretability"
  - "logit lens"
  - "embedding space geometry"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_nlp/how_do_language_models_compose_functions/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_nlp/how_do_language_models_compose_functions/) for clean math rendering, diagrams, and cross-venue search.

# How Do Language Models Compose Functions?

**Conference**: NeurIPS 2026  
**arXiv**: [2510.01685](https://arxiv.org/abs/2510.01685)  
**Code**: [https://github.com/apoorvkh/composing-functions](https://github.com/apoorvkh/composing-functions)  
**Area**: LLM & NLP  
**Keywords**: compositional reasoning, compositionality gap, mechanistic interpretability, logit lens, embedding space geometry  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_nlp/how_do_language_models_compose_functions/](https://en.papernotes.org/NeurIPS2026/llm_nlp/how_do_language_models_compose_functions/)  

## TL;DR
This paper investigates the latent mechanisms employed by feedforward large language models when solving two-hop factual and functional compositions $g(f(x))$, revealing a duality between multi-step compositional computation and direct idiomatic retrieval that is strongly governed by linear translation geometry across embedding spaces.

## Background & Motivation
Compositional behavior—the ability to systematically construct complex behaviors and representations from simpler primitives—has long stood at the core of human cognitive flexibility and formal symbolic reasoning. While classical cognitive science argues that compositional behavior entails explicit, modular compositional processes, neural systems lack symbolic primitives and frequently exhibit heuristic shortcuts. Modern large language models (LLMs) display remarkable empirical performance on multi-hop questions, yet an essential debate remains unresolved: do LLMs solve composite queries by internally executing compositional processes (calculating intermediate sub-answers), or do they rely on direct, idiomatic shortcuts?

Prior studies (e.g., Press et al., 2022) identified a persistent "compositionality gap" in language models, demonstrating that a model's ability to reliably answer isolated sub-hops $x \to f(x)$ and $z \to g(z)$ does not guarantee its ability to resolve the composed function $x \to g(f(x))$. However, modern LLMs and reasoning models nonetheless succeed on a non-trivial portion of composite queries. In these successful cases, the precise latent dynamics occurring inside the residual streams remain poorly understood, especially regarding why models succeed compositionally on some tasks while failing on formally identical structures.

To address this challenge, the authors construct a benchmark of 18 diverse two-hop composition tasks spanning antonym translation, encyclopedic relations, arithmetic, and string manipulation. Leveraging mechanistic interpretability techniques including the logit lens, patchscopes, and causal activation patching, they track the layerwise emergence of semantic variables. **The core idea is that LLMs deploy a mixture of compositional step-by-step computation and direct idiomatic processing to solve composite functions, and this mechanistic choice is strongly governed by the static embedding space geometry (specifically, whether the task can be approximated by a linear translation from input token embeddings to output unembeddings).**

## Method

### Overall Architecture
The evaluation framework investigates functions formally expressed as $y = g(f(x))$, where inputs and outputs are lexical units. LLMs are prompted using 10-shot in-context learning (ICL) with exact-match greedy evaluation. For latent representational analysis, residual stream representations across relevant token positions are decoded into the vocabulary space via the logit lens, tracking the reciprocal rank (RR) of the input variable $x$, intermediate variable $f(x)$ (or $g(x)$ for commutative tasks), and final composite target $g(f(x))$.

The methodology proceeds across three integrated phases: first, establishing the prevalence and scaling behavior of the compositionality gap across diverse model families; second, diagnosing the residual stream trajectories into compositional vs. direct/idiomatic mechanisms; and third, fitting linear translations between input embedding and output unembedding spaces to verify whether task representation geometry predicts the underlying internal processing mechanism.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input Query Q: x"] --> B["Compositionality Gap Benchmarking<br/>Evaluate x→f(x), z→g(z) vs. x→g(f(x))"]
    B --> C["Residual Stream Representation Decoding<br/>Logit Lens & Patchscope Projection"]
    C --> D{"Mechanism Identification: Intermediate Variable f(x) Present?"}
    D -->|High intermediate RR peak| E["Compositional Mechanism<br/>Sequential emergence of x → f(x) → g(f(x))"]
    D -->|No detectable intermediate RR| F["Direct / Idiomatic Mechanism<br/>Direct transition to output without intermediate signature"]
    E --> G["Embedding Space Translation Regression<br/>Least squares fit from input embedding to output unembedding"]
    F --> G
    G --> H["Geometric Mechanism Hypothesis: High translation fit promotes direct processing"]
```

### Key Designs

**1. Compositionality Gap Metric on Controlled Lexical Tasks**

To isolate computational compositionality from complex syntactic confounders, the authors measure the compositionality gap using strict lexical prompts formatted as `Q: {input} \n A: {output}`. The compositionality gap is formally quantified as the fraction of instances where a model successfully resolves all constituent causal hops ($x \to f(x)$ and $f(x) \to g(f(x))$, plus commutative hops $x \to g(x)$ and $g(x) \to g(f(x))$ where applicable), yet fails to compute the composed output $x \to g(f(x))$. This isolates whether models struggle specifically with the compositional integration of known facts.

**2. Residual Stream Decoding and Processing Mechanism Duality**

To uncover whether intermediate reasoning variables are formed along the forward pass, the authors apply the logit lens to decode residual streams at each Transformer layer $l$ into vocabulary distributions using the unembedding matrix $W_U$:
$$RR(v, l) = \frac{1}{\text{Rank}(v \mid \text{Softmax}(W_U h_l))}$$
Tracking the maximum reciprocal rank of variables reveals two distinct operational regimes: in tasks such as `Word -> Antonym -> Spanish`, the intermediate variable $f(x)$ exhibits a sharp peak in middle layers before $g(f(x))$ takes over, confirming a compositional mechanism. Conversely, in tasks such as `Movie -> Director -> Birth Year`, the model outputs the correct answer while the intermediate variable $f(x)$ exhibits negligible reciprocal rank ($RR < 0.1$) across all layers, demonstrating an idiomatic or direct shortcut mechanism.

**3. Embedding Space Translation Geometry and Mechanism Selection**

To explain why identical compositional task formalisms trigger disparate mechanisms, the authors hypothesize that models rely on static vector translations learned during pretraining. For each task, a translation vector $v$ from input token embeddings $e(x)$ to output unembeddings $u(g(f(x)))$ is estimated via least-squares regression over 100 examples:
$$\min_v \sum_i \| (e(x_i) + v) - u(g(f(x_i))) \|_2^2$$
The translation fit is evaluated via cosine similarity reconstruction on held-out examples. Across tasks and models, translation reconstruction accuracy demonstrates a strong inverse correlation ($r^2 = 0.65$) with compositional processing indicators: tasks that are well-modeled by a single translation vector in embedding space bypass compositional reasoning in favor of direct geometric mapping.

**4. Causal Mediation Analysis via Cross-Task Activation Patching**

To confirm that decoded intermediate representations causally drive output generation rather than serving as passive epiphenomena, the authors perform activation patching across tasks sharing $f$ but differing in $g$ (e.g., antonym-Spanish $g \circ f$ vs. antonym-German $g' \circ f$). Patching residual representations from $g'(f(x'))$ at layer 18 into the execution of $g(f(x))$ substantially suppresses the original prediction $g(f(x))$ by an average of $-0.95$ and increases the probability of $g(f(x'))$ by $+0.20$ in compositional instances. In direct instances, the causal effect of intermediate patching is negligible, corroborating the functional reality of the identified duality.

## Key Experimental Results

### Main Results: Compositionality Gap Across Architectures and Scales
The compositionality gap and hop-level accuracies were measured over four representative tasks (antonym-spanish, plus-100-times-2, park-country-capital, book-author-birthyear, 100 examples each).

| Model | Parameter Scale / Variant | Solves All Hops (%) | Solves Composition (%) | Compositionality Gap (%) |
|---|---|---|---|---|
| Llama 3 | 1B Base | 38.0 | 10.5 | 72.4 |
| Llama 3 | 3B Base | 46.5 | 23.0 | 50.5 |
| Llama 3 | 8B Base | 54.0 | 32.5 | 39.8 |
| Llama 3 | 70B Base | 68.0 | 41.5 | 39.0 |
| Llama 3-I | 405B Instruct | 72.0 | 44.0 | 38.9 |
| OLMo 2 | 1B Base | 31.0 | 8.0 | 74.2 |
| OLMo 2 | 7B Base | 48.0 | 22.0 | 54.2 |
| OLMo 2 | 13B Base | 53.0 | 27.0 | 49.1 |
| OLMo 2 | 32B Base | 59.0 | 30.0 | 49.2 |
| GPT-4o | Proprietary Frontier | 76.0 | 38.8 | 49.0 |
| o4-mini | Proprietary Reasoning (2k tokens) | 82.0 | 67.2 | 18.0 |
| DeepSeek-V3 | 671B MoE Standard | 71.0 | 42.0 | 41.0 |
| DeepSeek-R1 | 671B Reasoning (2k tokens) | 77.0 | 53.0 | 31.2 |

### Correlation & Mechanism Analysis Across Models
The table below details the coefficient of determination ($r^2$) between compositional mechanism indicators, embedding translation goodness-of-fit, and predictive accuracy, alongside the proportion of bimodal extreme instances ($RR < 0.1$ or $\ge 0.5$).

| Evaluated Model | Mechanism vs. Translation Fit $r^2$ | Accuracy vs. Mechanism $r^2$ | Accuracy vs. Translation Fit $r^2$ | Bimodal Extremes Proportion (<0.1 or $\ge 0.5$) |
|---|---|---|---|---|
| Llama 3 (3B) Base | 0.65 | 0.22 | 0.10 | 82% |
| Llama 3 (3B) Instruct | 0.68 | 0.14 | 0.05 | 81% |
| Llama 3 (8B) Base | 0.61 | 0.08 | 0.15 | 79% |
| OLMo 2 (7B) Base | 0.75 | 0.14 | 0.13 | 85% |
| OLMo 2 (13B) Base | 0.63 | 0.45 | 0.20 | 77% |
| Across-Model Mean | **0.66** | 0.21 | 0.13 | **81%** |

### Key Findings
- Model scaling diminishes the compositionality gap initially (dropping from 72.4% at 1B to 39.8% at 8B in Llama 3), but displays stark diminishing returns beyond 8B: scaling from 70B to 405B Instruct yields virtually zero further reduction in the gap (~39%).
- Test-time reasoning models compress the gap noticeably (o4-mini down to 18.0%, DeepSeek-R1 down to 31.2%), yet the compositionality gap fails to vanish entirely even when allocated 2,000 reasoning tokens.
- Predictive accuracy is only weakly correlated with compositional mechanism activation ($r^2 = 0.22$), proving that direct idiomatic shortcuts and multi-step composition are both effective at producing correct predictions.
- The choice of mechanism is distinctly bimodal (over 81% of examples exhibit either $RR < 0.1$ or $RR \ge 0.5$), indicating that models make discrete, qualitative mechanistic choices rather than operating in a graded hybrid regime.

## Highlights & Insights
- Reveals the coexistence of two competing internal mechanisms for two-hop reasoning: large language models do not uniformly reason step-by-step, but frequently leap straight to answers when geometric representations allow.
- Demonstrates that embedding space translation geometry serves as an effective predictor of internal computational circuits ($r^2 = 0.66$), linking static representation geometry with dynamic circuit activation.
- Grounds cognitive science debates regarding "primitives": functions well-approximated by linear translations in pretraining space are treated as primitives by neural models, whereas poorly fit compositions require compositional mediation.

## Limitations & Future Work
- The investigation primarily targets single forward passes in autoregressive transformers, leaving the dynamics of extended multi-step scratchpads and test-time reasoning circuits largely unexplored.
- Representational probing via the logit lens and token patchscopes is constrained to single-token vocabulary projections, potentially failing to resolve distributed multi-token concepts.
- The causal relationship between the activation of compositional mechanisms and out-of-distribution (OOD) compositional generalization remains to be directly established.

## Related Work & Insights
- **vs. Press et al. (2022)**: While Press et al. demonstrated the behavioral compositionality gap on open-ended natural language QA, this work standardizes the problem into lexical functions and inspects internal residual representations to understand the computational mechanisms.
- **vs. Merullo et al. (2024)**: Merullo et al. discovered vector arithmetic crossovers in single-hop factual recall; this work expands the scope to two-hop compositions ($g \circ f$) and uncovers the competition between compositional chaining and direct retrieval.
- **vs. Biran et al. (2024) & Yang et al. (2025)**: Previous interpretability studies primarily emphasized the presence of multi-hop chaining (e.g., internal chain-of-thought); this paper proves that direct shortcuts are equally prevalent and explains their emergence via embedding space geometry.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Decouples compositional behavior from internal mechanism and quantitatively links circuit selection to representation geometry.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive cross-model evaluation covering 18 tasks, multiple model families, parameter scales, and causal intervention suites.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous conceptual formulation, clear taxonomy of hypotheses, and transparent visualization of mechanistic phenomena.
- Value: ⭐⭐⭐⭐⭐ Delivers critical insights into the internal mechanics of LLM reasoning with profound implications for both mechanistic interpretability and cognitive science.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ACL 2026\] Leveraging Pretrained Language Models as Energy Functions for Glauber Dynamics Text Diffusion](../../ACL2026/llm_nlp/leveraging_pretrained_language_models_as_energy_functions_for_glauber_dynamics_t.md)
- [\[ACL 2026\] How Do Answer Tokens Read Reasoning Traces? Self-Reading Patterns in Thinking LLMs](../../ACL2026/llm_nlp/how_do_answer_tokens_read_reasoning_traces_self-reading_patterns_in_thinking_llm.md)
- [\[NeurIPS 2026\] Token Inflation: How Dishonest Providers Can Overcharge for Large Language Model Usage](https://en.papernotes.org/NeurIPS2026/llm_nlp/token_inflation_how_dishonest_providers_can_overcharge_for_large_language_model_/)
- [\[NeurIPS 2025\] Do Language Models Use Their Depth Efficiently?](../../NeurIPS2025/llm_nlp/do_language_models_use_their_depth_efficiently.md)
- [\[ACL 2025\] Do Language Models Understand Honorific Systems in Javanese?](../../ACL2025/llm_nlp/do_language_models_understand_honorific_systems_in_javanese.md)

</div>

<!-- RELATED:END -->
