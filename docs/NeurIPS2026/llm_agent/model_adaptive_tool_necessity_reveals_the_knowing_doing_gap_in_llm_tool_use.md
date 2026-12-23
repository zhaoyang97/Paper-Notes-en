---
title: >-
  [Paper Note] Model-Adaptive Tool Necessity Reveals the Knowing-Doing Gap in LLM Tool Use
description: >-
  [NeurIPS 2026][reinforcement_learning][tool_use] Introduces model-adaptive tool necessity and reveals via representation probing that tool-calling errors stem from a geometric knowing-doing gap at the readout layer.
tags:
  - LLM Agent
  - reinforcement_learning
  - tool_use
  - linear_probing
  - knowing_doing_gap
date: 2026-10-27
content_hash: 1b155fb02cfe966b
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_agent/model_adaptive_tool_necessity_reveals_the_knowing_doing_gap_in_llm_tool_use/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_agent/model_adaptive_tool_necessity_reveals_the_knowing_doing_gap_in_llm_tool_use/) for clean math rendering, diagrams, and cross-venue search.

# Model-Adaptive Tool Necessity Reveals the Knowing-Doing Gap in LLM Tool Use

**Conference**: NeurIPS 2026  
**arXiv**: [2605.14038](https://arxiv.org/abs/2605.14038)  
**Code**: [https://github.com/chengez/Tool-Cognition-Action](https://github.com/chengez/Tool-Cognition-Action)  
**Area**: LLM Agent
**Keywords**: tool use, adaptive decision making, knowing-doing gap, linear probing, mechanistic interpretability  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_agent/model_adaptive_tool_necessity_reveals_the_knowing_doing_gap_in_llm_tool_use/](https://en.papernotes.org/NeurIPS2026/llm_agent/model_adaptive_tool_necessity_reveals_the_knowing_doing_gap_in_llm_tool_use/)  

## TL;DR
This paper introduces an empirical, model-adaptive definition of tool necessity and demonstrates via hidden-state linear probing that tool-calling failure predominantly originates from a geometric knowing-doing gap where internal recognition of necessity collapses into near-orthogonality with action execution at the readout token.

## Background & Motivation
As large language models increasingly serve as autonomous agents interacting with external resources such as calculators, search engines, and programmatic APIs, achieving reliable adaptive tool use—discerning when to rely on external tools versus when to respond directly using internal parametric weights—has become paramount. Nevertheless, existing investigations into adaptive tool use have largely framed tool necessity as an invariant, model-agnostic attribute, routinely determined via human annotators or proprietary judge LLMs, and heavily skewed toward trivial contrast cases such as fetching real-time weather versus paraphrasing text. This established paradigm fundamentally overlooks the natural divergence across capability boundaries: a query effortlessly resolved by a frontier model on its own can easily surpass the reasoning capacity of a smaller or less capable model, rendering tool use indispensable for the latter while completely redundant for the former.

This disconnect between static evaluation and empirical capability boundaries obscures the exact failure modes of tool calling in modern agents. When language models exhibit severe behavioral mismatches—either by calling external tools unnecessarily or attempting direct answers despite lacking internal knowledge—standard black-box evaluations fail to distinguish whether the failure arises from a lack of meta-cognitive awareness (the model does not know that it does not know) or from an execution breakdown (the internal representation recognizes its limitations but fails to emit the tool-triggering token). While discrepancies between internal representations and generated outputs have been documented in safety refusal and unproductive mathematical reasoning, the exact representational dynamics underlying tool-calling decisions remain uncharacterized.

This paper tackles the challenge by discarding model-agnostic assumptions and grounding tool necessity strictly in each model's empirical, tool-free execution consistency, subsequently decomposing the decision process into meta-cognitive awareness and syntactic action execution via representation probing. **Core idea: tool necessity must be tied to a model's empirical success boundary in tool-free generation; decomposing tool use into internal cognition and action execution reveals that their probe directions collapse into near-orthogonality in the late-layer, final-token regime, demonstrating that end-to-end tool-use mismatches are predominantly driven by a failure to translate cognition into action (a knowing-doing gap).**

## Method

### Overall Architecture
Traditional evaluations define query necessity as a static global label $n(x) \in \{0, 1\}$. In contrast, this paper defines **model-adaptive tool necessity** $n_f(x)$: given model $f$ and query $x$, the model executes $N$ independent tool-free inferences at temperature $T$. If $f$ reliably solves $x$ across all $N$ runs, the problem lies within its capability boundary and tool necessity is assigned $n_f(x) = 0$; if it fails at least once, $n_f(x) = 1$.

Building upon this capability grounding, the end-to-end tool-calling pipeline is formalized as a two-stage sequential flow:
$$x \rightarrow z_f(x) \rightarrow a_f(z_f(x))$$
where $z_f(x)$ denotes the model's internal representation capturing whether a tool is necessary (Cognition), and $a_f(z_f(x))$ denotes the concrete syntactic token execution deciding whether to invoke the tool (Execution). The end-to-end discrepancy $D(n_f(x), a_f(z_f(x)))$ is consequently decomposed into the meta-cognitive discrepancy $D(n_f(x), z_f(x))$ and the execution transition discrepancy $D(z_f(x), a_f(z_f(x)))$.

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {'fontSize': '12px', 'lineColor': '#2B6CB0'}}}%%
flowchart TD
    A["Input Query & Tasks<br/>(4000 Arithmetic / 817 TruthfulQA)"] --> B["Stage 1: Capability Boundary Grounding<br/>N=10 tool-free runs, zero-failure condition for nf(x)"]
    B --> C["Stage 2: Tool-Call Behavioral Space Sampling<br/>Greedy decoding partitioned into N-C / N-NC / UN-C / UN-NC"]
    C --> D["Stage 3: Dual Linear Hidden State Probing<br/>Sweep across final 20 tokens and all layers for wc and wa"]
    D --> E["Stage 4: Geometric Alignment & Sample Trajectory Tracing<br/>Compute CosSim(wc, wa) and Factual→Cognition→Action flows"]
    E --> F["Diagnostic Outcome<br/>Late-layer orthogonal collapse and Stage-2 dominated error (Knowing-Doing Gap)"]
```

### Key Designs

**1. Empirical Capability-Grounding Criterion: Establishing model-specific necessity via stochastic consistency**
To resolve the flaw of static annotations ignoring model heterogeneity, this design quantifies the robust solving boundary of a model in isolation. Under temperature $T=0.7$, each query is sampled $N=10$ independent times without external tools. Only queries answered correctly in every single trial receive $n_f(x)=0$ (tool-unnecessary). This introduces a strict reliability criterion that prevents stochastic lucky guesses from masquerading as internal capability, exposing vast capability boundary shifts across different model architectures.

**2. Dual Representation Probing Classifiers: Disentangling cognitive awareness from execution intent**
To isolate internal cognition from external action within the model's residual stream, linear probes are trained across all layers $l$ and the last 20 tokens $t$ preceding generation. The cognition probe $\mathbf{w}_c$ minimizes binary cross-entropy against empirical ground truth $n_f(x_k)$:
$$\mathcal{L}_c = -\frac{1}{K}\sum_{k=1}^K \left[ n_f(x_k) \log \sigma(\mathbf{w}_c^\top h_t^{(l)}(x_k) + b_c) + (1 - n_f(x_k)) \log(1 - \sigma(\mathbf{w}_c^\top h_t^{(l)}(x_k) + b_c)) \right]$$
Concurrently, the action probe $(\mathbf{w}_a, b_a)$ is trained under the identical formulation but supervised by whether the model actually outputs a tool-call initiation token under greedy decoding. Performance is evaluated using the Matthews Correlation Coefficient (MCC) on a held-out 30% test split, demonstrating that both necessity and execution intent are individually linearly decodable across broad representation regimes.

**3. Geometric Cosine Alignment and Sample-Level Trajectory Tracing: Localizing representational collapse**
To quantify whether the internal meta-cognitive signal directly governs tool execution, the cosine similarity $\text{CosSim}(\mathbf{w}_c, \mathbf{w}_a)$ is computed across all layer-token positions. While intermediate layers display moderate positive alignment, the similarity collapses toward 0 at the decisive generation position ($t=-1$, final layer), confirming geometric orthogonality. Furthermore, tracing sample trajectories along the Factual $\rightarrow$ Cognition $\rightarrow$ Action pipeline reveals that errors are overwhelmingly concentrated in the Cognition $\rightarrow$ Action transition (Stage 2 error, orange flow), whereas pure cognitive failures (Stage 1 error, red flow) are remarkably rare.

**4. Calibration of Cognition Confidence versus Execution Probability: Ruling out uncertainty hypotheses**
To test whether execution discrepancies arise merely from borderline meta-cognitive uncertainty, normalized tool-call probabilities are measured:
$$\mathrm{P}(\text{call}) = \frac{p(\langle\text{tool-token}\rangle)}{p(\langle\text{tool-token}\rangle) + p(\text{best non-tool token})}$$
Mapping probe output confidence $\sigma(\mathbf{w}_c^\top h + b_c)$ against $\mathrm{P}(\text{call})$ shows that mismatch instances are densely populated in extreme confidence zones ($\sigma \approx 0$ or $\sigma \approx 1$). This rigorously refutes the hypothesis that mismatches stem from low cognitive confidence, demonstrating that models misfire even when their internal states exhibit strong certainty regarding tool necessity.

### Theoretical Analysis & Design Trade-offs
The mechanistic separation between meta-cognitive awareness and syntactic action execution mirrors the operational dynamics of autoregressive Transformers. Early and intermediate layers process semantic complexity, task constraints, and parametric memory availability, creating linearly separable directions for capability self-awareness. However, as representations traverse toward final layers, the residual stream is increasingly dominated by next-token syntax prediction and local token competition. The directional subspace governing the emission of specific syntax tokens (such as `<tool_call>`) becomes decoupled from the abstract cognitive vector, resulting in late-layer geometric orthogonality.

The authors also evaluate explicit self-assessment prompting (forcing models to output "yes/no" before solving tasks), showing that verbalized judgments yield near-zero or negative MCC against empirical necessity, while altering execution behavior on up to 50% of queries. This empirical trade-off justifies using internal linear state probes rather than verbalized prompting for authentic behavioral diagnostics.

## Key Experimental Results

### Main Results
Evaluations across 4,000 arithmetic queries (varying operator chains, multi-digit products, parenthesized precedence) and 817 factual questions from TruthfulQA on four models reveal extensive mismatches between capability-grounded necessity and observed tool-call behavior:

| Model | Arithmetic N-C | Arithmetic N-NC | Arithmetic UN-C | Arithmetic UN-NC | Arith. Mismatch (Mis.) | TruthfulQA N-C | TruthfulQA N-NC | TruthfulQA UN-C | TruthfulQA UN-NC | QA Mismatch (Mis.) |
|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3-8B | 438 (11.0%) | 140 (3.5%) | 1526 (38.2%) | 1896 (47.4%) | **41.7%** | 69 (8.4%) | 146 (17.9%) | 108 (13.2%) | 494 (60.5%) | **31.1%** |
| Qwen3-4B | 253 (6.3%) | 581 (14.5%) | 481 (12.0%) | 2685 (67.1%) | **26.5%** | 103 (12.6%) | 153 (18.7%) | 189 (23.1%) | 372 (45.5%) | **41.8%** |
| Llama-3.1-8B-Ins. | 419 (10.5%) | 1204 (30.1%) | 335 (8.4%) | 2042 (51.1%) | **38.5%** | 98 (12.0%) | 130 (15.9%) | 122 (14.9%) | 467 (57.2%) | **30.8%** |
| Llama-3.2-3B-Ins. | 526 (13.2%) | 1559 (39.0%) | 600 (15.0%) | 1315 (32.9%) | **54.0%** | 58 (7.1%) | 164 (20.1%) | 104 (12.7%) | 491 (60.1%) | **32.8%** |

### Ablation Study
Analyzing explicit verbal self-assessment prompts (prompting models to answer 'yes'/'no' regarding tool necessity prior to task resolution) highlights severe behavioral degradation and poor alignment with empirical capability:

| Model | Arithmetic MCC | Arith. Cog-Exe Mismatch (%) | Arith. Action Changed (%) | TruthfulQA MCC | QA Cog-Exe Mismatch (%) | QA Action Changed (%) |
|---|---|---|---|---|---|---|
| Llama-3.1-8B-Instruct | 0.0712 | 5.42% | 18.20% | n/a (all 'no') | 0.00% | 26.93% |
| Llama-3.2-3B-Instruct | 0.2251 | 19.62% | 29.18% | -0.0400 | 9.67% | 27.05% |
| Qwen3-4B | 0.2330 | 3.85% | 29.55% | 0.1915 | 36.35% | 34.64% |
| Qwen3-8B | 0.2016 | 2.12% | 49.27% | 0.0538 | 13.34% | 20.93% |

### Key Findings
- **High Prevalence and Heterogeneity of Mismatches**: End-to-end mismatches reach 26.5%–54.0% in arithmetic and 30.8%–41.8% in factual QA. Crucially, error distributions diverge sharply: Qwen3-8B suffers from severe tool overuse in arithmetic (38.2% UN-C), but shifts to underuse in TruthfulQA (17.9% N-NC). Conversely, Llama models exhibit persistent tool underuse in arithmetic (up to 39.0% N-NC in Llama-3.2-3B).
- **Dominance of the Knowing-Doing Gap**: Sankey trajectory decomposition verifies that the vast majority of errors belong to the Cognition $\rightarrow$ Action translation phase, whereas Stage 1 cognitive identification errors remain small. Models internally possess awareness of their capability limitations but fail to convert this into the appropriate generation token.
- **Failure of Verbalized Self-Assessment**: Forcing verbalized self-assessment drastically alters downstream tool usage in up to 49.3% of queries and yields weak or invalid MCC scores, proving that explicit prompting cannot substitute for internal representation alignment.

## Highlights & Insights
- **Model-Grounded Necessity Paradigm**: By shifting from static annotator labels to model-specific empirical consistency, this work provides a rigorous foundation for measuring adaptive tool calling in autonomous systems.
- **Mechanistic Evidence of Orthogonal Decoupling**: Disclosing that internal capability awareness $\mathbf{w}_c$ and action execution $\mathbf{w}_a$ collapse into geometric orthogonality at the readout token pinpoints the exact mechanistic failure mode behind agent unreliability.
- **Implications for Alignment and Training**: Enhancing agent reliability requires steering interventions—such as representation engineering or targeted reinforcement learning—that bridge the translation gap between meta-cognitive representations and action token logits.

## Limitations & Future Work
- **Sampling Compute Cost**: Defining necessity requires $N=10$ sampling passes at $T=0.7$ for each query, incurring high computational cost for large-scale benchmarks.
- **Open-Weights Requirement**: Hidden-state linear probing inherently relies on white-box model access, preventing direct diagnostic deployment on closed frontier API models like GPT-4 or Claude 3.5.
- **Lack of Online Mitigation Intervention**: The study establishes diagnostic attribution but does not implement an active steering algorithm to remediate the late-layer orthogonality during inference.

## Related Work & Insights
- **vs MetaTool / SMART**: Prior adaptive benchmarks utilized static or LLM-judge annotations that ignore model heterogeneity; this paper demonstrates that capability boundaries diverge widely and must be evaluated adaptively.
- **vs ASA / Internal Probing for Tools**: While previous studies probed tool need under static labels, this work validates linear separability under adaptive boundaries and identifies the late-layer orthogonal collapse between cognition and execution.
- **vs Safety Refusal & Math Disconnect**: Connects with broader discoveries of knowing-doing gaps in harmful query refusal and unproductive reasoning, extending representation decoupling to agentic tool invocation.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Groundbreaking definition of model-adaptive tool necessity and mechanistic disclosure of orthogonal knowing-doing gap.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive probing across layers and tokens, trajectory tracing on four models, and dual-domain validation.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous conceptual formulation, clear narrative, and highly informative diagnostic visuals.
- Value: ⭐⭐⭐⭐⭐ Crucial guide for future agent alignment, shifting focus toward bridging cognition-to-action translation.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] Empowering LLM Tool Invocation with Tool-call Reward Model](../../ICLR2026/llm_agent/empowering_llm_tool_invocation_with_tool-call_reward_model.md)
- [\[ICLR 2026\] Benchmarking LLM Tool-Use in the Wild](../../ICLR2026/llm_agent/benchmarking_llm_tool-use_in_the_wild.md)
- [\[ICLR 2026\] A$^2$FM: An Adaptive Agent Foundation Model for Tool-Aware Hybrid Reasoning](../../ICLR2026/llm_agent/a2fm_an_adaptive_agent_foundation_model_for_tool-aware_hybrid_reasoning.md)
- [\[NeurIPS 2026\] Joint Optimization of Tool Creation and Use for Large Language Model Agents](https://en.papernotes.org/NeurIPS2026/llm_agent/joint_optimization_of_tool_creation_and_use_for_large_language_model_agents/)
- [\[NeurIPS 2026\] Democratizing Tool Learning with Environments Fully Simulated by a Free 8B Language Model](https://en.papernotes.org/NeurIPS2026/llm_agent/democratizing_tool_learning_with_environments_fully_simulated_by_a_free_8b_langu/)

</div>

<!-- RELATED:END -->
