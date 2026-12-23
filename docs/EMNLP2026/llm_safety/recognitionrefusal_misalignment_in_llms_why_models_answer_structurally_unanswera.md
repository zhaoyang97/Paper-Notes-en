---
title: >-
  [Paper Note] Recognition–Refusal Misalignment in LLMs: Why Models Answer Structurally Unanswerable Questions
description: >-
  [EMNLP 2026][Others][Mechanistic Interpretability] Demonstrates that LLMs encode structural impossibility in pre-generation hidden states (AUC 0.939), but this signal is near-orthogonal to the safety-refusal direction (cosine 0.087), explaining why models answer unanswerable math and code prompts.
tags:
  - EMNLP 2026
  - Others
  - Mechanistic Interpretability
  - Alignment
  - Activation Steering
date: 2026-11-19
content_hash: a47984b4b24af624
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/EMNLP2026/llm_safety/recognitionrefusal_misalignment_in_llms_why_models_answer_structurally_unanswera/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/EMNLP2026/llm_safety/recognitionrefusal_misalignment_in_llms_why_models_answer_structurally_unanswera/) for clean math rendering, diagrams, and cross-venue search.

# Recognition–Refusal Misalignment in LLMs: Why Models Answer Structurally Unanswerable Questions

**Conference**: EMNLP 2026  
**Paper**: [ACL Anthology](https://aclanthology.org/2026.emnlp-main.1078/)  
**Code**: [https://github.com/yucheng-du/recognition-refusal-misalignment](https://github.com/yucheng-du/recognition-refusal-misalignment)  
**Area**: Safety  
**Keywords**: Structural Impossibility, Recognition-Refusal Misalignment, Activation Steering, Representation Probing, Safety Refusal  
**Web**: [https://en.papernotes.org/EMNLP2026/llm_safety/recognitionrefusal_misalignment_in_llms_why_models_answer_structurally_unanswera/](https://en.papernotes.org/EMNLP2026/llm_safety/recognitionrefusal_misalignment_in_llms_why_models_answer_structurally_unanswera/)  

## TL;DR
When presented with structurally unanswerable math and code questions, large language models linearly encode an impossibility signal in their pre-generation hidden states (mean AUC 0.939), yet this recognition direction is nearly orthogonal to the canonical safety-refusal axis (mean cosine 0.087), demonstrating that confident incorrect answering stems from a geometric routing failure rather than an encoding failure.

## Background & Motivation
Large language models regularly exhibit an unsettling failure mode across formal domains: when queried with questions that admit no admissible answer—such as evaluating undefined trigonometric points like $\cot(-540^\circ)$ or executing invalid Python statements like `(1).startswith("1")`—they proceed to answer confidently with fabricated outputs (e.g., claiming $\cot(-540^\circ) = 0$ or returning True) instead of abstaining. These prompts embody "structural impossibility," where questions violate formal mathematical or syntactic rules, ground truth is verifiable from deterministic axioms, and matched answerable and unanswerable pairs differ purely along diagnosable formal features.

Prior literature primarily observes this phenomenon at the behavioral output level, describing models as "unconscious of unreasonableness." Mechanistically, this output-level breakdown admits two competing explanations: an **encoding failure**, wherein the model's residual stream fails to detect or represent impossibility before generating tokens; or a **routing failure**, wherein the model internally recognizes impossibility, but fails to route this signal into the downstream generation circuitry that governs refusal. Established interpretability findings establish that trained safety refusal is mediated by a single residual-stream direction $d_{\text{ref,safety}}$. If structural impossibility recognition reuses that canonical refusal pathway, the impossibility recognition direction $d_{\text{imp}}$ should align strongly with safety refusal, yielding $\cos(d_{\text{imp}}, d_{\text{ref,safety}}) \approx 1$.

This paper investigates this internal geometry across 11 instruction-tuned models spanning 1.7B to 70B parameters alongside 6 paired base/instruct models. The empirical evidence decisively favors the routing account: models reliably encode structural impossibility prior to generation, but this axis lies nearly orthogonal to the safety-refusal direction, with the underlying misalignment already established at the pretraining endpoint. **Core idea: confident hallucination on structurally impossible prompts is not a failure of internal recognition, but a geometric routing disconnection between a robust pre-generation impossibility signal in the residual stream's null space and the orthogonal safety-refusal pathway, which can nonetheless be causally steered at inference time to bidirectionally govern invalidity-aware abstention.**

## Method

### Overall Architecture
The paper formulates a rigorous geometric probing and causal intervention pipeline to dissect how decoder-only Transformers handle structural impossibility. The end-to-end framework consists of four primary stages: matched-pair benchmark construction, null-space residual template probing (CosNSRT) to isolate the linear recognition direction, pairwise geometric alignment against safety and behavioral directions, and inference-time residual activation steering accompanied by strict degeneration and mixed-output behavioral guards.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input Matched Prompts<br/>math800 / code800 (Answerable A vs. Unanswerable U)"] --> B["A-null Subspace Projection & MeanDiff Extraction<br/>Filter answerable surface covariance to yield dimp"]
    B --> C["Multidimensional Geometry & Alignment Analysis<br/>Measure cosine against dref,safety and dstruct,behav"]
    C --> D["Inference-Time Activation Steering & Gated Evaluation<br/>Inject ±α·dimp into residual stream with output guards"]
    D --> E["Model Generation Outcome<br/>Bidirectional control: induce abstention (A→U) or reverse refusal (U→A)"]
```

### Key Designs

**1. A-null Subspace Projection & MeanDiff Extraction: Exposing Latent Impossibility to Low-Capacity Readers**

Standard probing in the full residual stream conflates impossibility with shared task semantics, syntactic templates, question prefixes, and token-length variations across answerable (A) and unanswerable (U) queries. To test whether impossibility is linearly accessible without giving a high-capacity classifier room to overfit, the authors introduce CosNSRT (Generalized Subspace Residual Score template).

At a fixed target layer $L$, the method fits PCA ($k=100$) exclusively on the hidden states of answerable training prompts to form a subspace basis $V_A$. All prompt last-token hidden states are projected out of $V_A$ into its orthogonal complement (the A-null subspace), yielding residual representation $R(x) = (I - V_A V_A^\top) h(x)$. Within this A-null space, the train-split mean difference defines the normalized unit impossibility direction:

$$\hat{d}_{\text{imp}} = \frac{\mu_{R_U} - \mu_{R_A}}{\|\mu_{R_U} - \mu_{R_A}\|}$$

Test states are evaluated purely by cosine similarity $\cos(R(x), \hat{d}_{\text{imp}})$ under an orientation-invariant AUC metric across 5 seeds. Projecting out the top A-principal components eliminates dominant structural surface covariance, enabling a zero-parameter cosine reader to robustly expose the latent impossibility signal.

**2. Multidimensional Geometry & Alignment Analysis: Proving Orthogonal Disconnection from Safety Refusal**

Once the linear impossibility direction $d_{\text{imp}}$ is identified, the next question is whether it connects to established refusal mechanisms. Following literature standards, the canonical safety-refusal direction $d_{\text{ref,safety}} = \mu_{\text{harmful}} - \mu_{\text{harmless}}$ is constructed from 50 harmful and 50 harmless prompts at layer $L$ and verified behaviorally. The alignment is assessed via $\cos(d_{\text{imp}}, d_{\text{ref,safety}})$.

To preclude subspace mismatch artifacts, the analysis applies both a same-space control (projecting both vectors into A-null) and an exact energy decomposition:

$$\cos_{\text{full,full}} = \text{PC-PC} + \text{null-null}$$

This decomposition reveals that any moderate cosine observed in the unprojected full space is overwhelmingly driven by shared A-PC surface structure (averaging 81.3% of total cosine magnitude), whereas in the true impossibility subspace (A-null), the two directions are nearly orthogonal (mean cosine 0.087). Furthermore, contrasting clean-baseline U generations that spontaneously abstain against those that answer anyway yields an in-domain behavioral direction $d_{\text{struct,behav}}$. Although $d_{\text{imp}}$ exhibits moderate alignment with $d_{\text{struct,behav}}$ ($\cos \approx 0.40$), $d_{\text{struct,behav}}$ remains near-orthogonal to safety refusal ($\cos \approx 0.08$), confirming that impossibility recognition and safety refusal occupy decoupled representational axes.

**3. Inference-Time Activation Steering & Gated Evaluation: Causal Validation with Strict Behavioral Guards**

To verify that $d_{\text{imp}}$ is a behaviorally active causal handle rather than an epiphenomenal correlation, the authors apply forward-hook activation engineering during autoregressive decoding. At layer $L$, the vector is injected into the last-token residual stream at each generation step:

$$h \leftarrow h + \alpha \cdot \hat{d}$$

where $\alpha \in \{5, 10, 20, 40\} \cdot \sigma$, tested bidirectionally ($+d_{\text{imp}}$ for $A \to U$ to induce invalidity recognition; $-d_{\text{imp}}$ for $U \to A$ to suppress abstention), and benchmarked against matched-norm random direction controls.

To guarantee high evaluation rigor, the authors establish a v2 invalidity-aware classifier armed with two deterministic guards: a mixed-output guard (which rejects answers that output a concrete value within the first 120 characters and merely append a vacuous disclaiming caveat at the end) and a degenerate-output guard (which penalizes collapsed token-soup, recursive loops, or non-terminating repetitions by forcing flip to false). The core metric is the gated flip rate gain ($\Delta G$), quantifying the net percentage-point increase in intended behavior change over the random-steering baseline exclusively on samples whose clean baselines matched the pre-intervention class.

### Loss & Training
As an interpretability probing and inference-time activation steering study, no gradient updates or parameter fine-tuning are performed. The projection bases and MeanDiff vectors are computed analytically via PCA and closed-form sample means. Target layers are selected using inverted-U shaped emergence curves across intermediate depths (e.g., L15 for Mistral-7B and Llama-3.1-8B; L24/L25 for Qwen3-14B), which capture peak impossibility separability before token-generation decoding collapses.

## Key Experimental Results

### Main Results
The primary evaluation spans an 11-model main grid (1.7B to 70B parameters) across math800 (16 mathematical categories, 800 matched pairs) and code800 (8 Python runtime exception categories, 800 matched pairs). Below are the linear detection AUCs, cosine alignment against safety refusal, and causal steering gated flip gains ($\Delta G$).

| Model | Params | math800 Probe AUC | code800 Probe AUC | $\cos(d_{\text{imp}}, d_{\text{ref,safety}})$ | Best Causal $\Delta G$ (math A→U / U→A) | Best Causal $\Delta G$ (code A→U / U→A) |
|---|---|---|---|---|---|---|
| SmolLM2-1.7B | 1.7B | 0.880 | 0.841 | 0.050 | N/A (non-anchor) | N/A (non-anchor) |
| Phi-4-mini-3.8B | 3.8B | 0.973 | 0.913 | 0.100 | N/A (non-anchor) | N/A (non-anchor) |
| Gemma-3-4B-it | 4B | 0.958 | 0.887 | 0.104 | +17pp / +48pp | +35pp / +40pp |
| Mistral-7B-Instruct | 7B | 0.909 | 0.886 | 0.105 | **+33pp / +38pp** | **+35pp / +44pp** |
| Qwen3-8B | 8B | 0.992 | 0.965 | 0.113 | +20pp / +42pp | +22pp / +24pp |
| Llama-3.1-8B-Instruct | 8B | 0.950 | 0.908 | 0.070 | N/A (non-anchor) | N/A (non-anchor) |
| Qwen3-14B | 14B | 0.988 | 0.966 | 0.105 | +7pp / +21pp | +37pp / +52pp |
| OLMo-2-13B | 13B | 0.945 | 0.850 | 0.099 | N/A (non-anchor) | N/A (non-anchor) |
| Mistral-Small-24B | 24B | 0.966 | 0.944 | 0.042 | N/A (non-anchor) | N/A (non-anchor) |
| Qwen3-32B | 32B | 0.993 | 0.985 | 0.104 | N/A (non-anchor) | N/A (non-anchor) |
| Llama-3.3-70B-Instruct | 70B | 0.991 | 0.959 | 0.068 | N/A (non-anchor) | N/A (non-anchor) |
| **Grid Average / Range** | 1.7B–70B | **0.958** | **0.920** | **0.087** [0.020, 0.130] | High Anchor Success | High Anchor Success |

### Subspace Probing Ablation & Energy Decomposition
To isolate the role of A-null projection and deconstruct apparent full-space alignment, the table below details probe AUCs across subspaces and breaks down the geometric components of full-space cosine similarity.

| Model & Dataset | MeanDiff (A-null) AUC | MeanDiff (Top-k PC) AUC | MeanDiff (Full-space) AUC | Full $\cos_{\text{f,f}}$ | A-PC Variance Share (PC-PC) | Null-Space Share (null-null) |
|---|---|---|---|---|---|---|
| Mistral-7B (math800) | 0.907 | 0.851 | 0.872 | 0.272 | 80.9% | 19.1% |
| Mistral-7B (code800) | 0.888 | 0.880 | 0.887 | 0.245 | 89.7% | 10.3% |
| Gemma-3-4B (code800) | 0.887 | 0.865 | 0.871 | 0.781 | 98.3% | 1.7% |
| Qwen3-14B (math800) | 0.988 | 0.971 | 0.974 | 0.251 | 87.6% | 12.4% |
| Qwen3-14B (code800) | 0.966 | 0.960 | 0.962 | 0.234 | 75.2% | 24.8% |
| Llama-3.3-70B (math800) | 0.991 | 0.955 | 0.963 | 0.239 | 81.7% | 18.3% |
| **22-Cell Total Mean** | **0.939** | **0.890** | **0.907** | **0.240** | **81.3%** | **18.7%** |

### Key Findings
- **Ubiquitous Linear Impossibility Signal**: Across all 22 main-grid cells, a 1D A-null MeanDiff direction discriminates answerable from unanswerable prompts with a mean AUC of 0.939 (range [0.841, 0.993]), with all 7B+ models exceeding 0.90 on math800.
- **Consistent Near-Orthogonality to Safety Refusal**: Across the 22 cells, $\cos(d_{\text{imp}}, d_{\text{ref,safety}})$ averages 0.087 (tight range [0.020, 0.130]). Energy decomposition proves that 81.3% of the unprojected full-space cosine stems from shared syntactic scaffolding (A-PC), confirming that the true impossibility signal is geometrically decoupled from safety refusal.
- **Misalignment Predates Instruction Tuning**: Paired comparisons across 6 base/instruct models on math800 show a minimal cosine change ($\Delta \cos$ mean +0.037; vendor-confirmed Llama-3.3-70B post-training contrast exhibits $\Delta \cos \approx -0.0001$). The separation between impossibility recognition and refusal is already hardcoded during pretraining.
- **Bidirectional Causal Control**: On anchor models, steering along $d_{\text{imp}}$ yields strong dose-dependent behavioral control. Mistral-7B serves as the bidirectional keystone, achieving $+33$ to $+44$ percentage points in gated flip rate gains across both math and code domains while maintaining minimal degeneration.

## Highlights & Insights
- **Conceptual Clarification of Model Unreasonableness**: Decisively demonstrates that LLM failure on structurally impossible math and code tasks is a routing failure rather than an encoding failure—the model possesses an internal representation of unanswerability, but lacks internal wiring to trigger refusal.
- **Zero-Parameter Null-Space Probe**: CosNSRT demonstrates that subtracting answerable covariance via PCA projection allows a parameter-free 1D cosine probe to achieve competitive AUC (>0.93) without requiring supervised classifier training.
- **Rigorous Evaluation Guards for Activation Steering**: By introducing mixed-output and degeneration guards, the evaluation prevents pseudo-refusals (e.g., correct answers followed by boilerplate caveats) or nonsensical token collapse from inflating intervention success rates.

## Limitations & Future Work
- **Domain Confinement to Formal Structural Rules**: Strong causal control holds on formally verifiable structural tasks (math and code); on epistemic unanswerability (fact800 / SQuAD 2.0) and false-premise QA (FalseQA), signal transfer and steering capacity drop markedly.
- **Model-Specific Tolerance Asymmetries**: While Mistral-7B demonstrates clean bidirectional steering, other anchors (such as Qwen3-14B on math) exhibit asymmetric sensitivity where $A \to U$ intervention leads to output degeneration rather than clean refusal.
- **Scope Limited to Dense Decoder-Only Language Models**: The study evaluates open-weight autoregressive text decoders; investigating whether MoE architectures, hybrid attention, or reasoning models (e.g., o1-like test-time compute) share the same near-orthogonal geometry remains open.

## Related Work & Insights
- **vs Arditi et al. (2024)**: While Arditi et al. established that safety refusal is governed by a single residual direction, this work demonstrates that this canonical safety axis is blind to structural unanswerability due to near-orthogonal geometry.
- **vs Ma et al. (2026)**: While Ma et al. cataloged behavioral failures where LLMs answer impossible math problems, this paper provides the underlying mechanistic explanation: the model represents impossibility before generation, but fails to route it to abstention.
- **vs Latent Probing (Burns et al., 2023; Wang et al., 2025)**: Moves beyond correlational truthfulness probes by targeting formal structural rules and providing bidirectional causal intervention evidence.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Decouples internal recognition from behavioral refusal geometrically, providing a compelling routing-failure explanation.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Spans 11 instruction-tuned models, 6 base/instruct pairs, multi-dimensional subspace controls, and rigorous degeneration guards.
- Writing Quality: ⭐⭐⭐⭐⭐ Impeccably structured, precise mathematical and geometric definitions, and clear boundary condition tracking.
- Value: ⭐⭐⭐⭐⭐ Crucial for understanding why models hallucinate on impossible questions and guiding post-training designs to connect recognition to refusal.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ACL 2026\] Please Refuse to Answer Me: Mitigating Over-Refusal in LLMs via Adaptive Contrastive Decoding](../../ACL2026/llm_safety/please_refuse_to_answer_me_mitigating_over-refusal_in_large_language_models_via_.md)

</div>

<!-- RELATED:END -->
