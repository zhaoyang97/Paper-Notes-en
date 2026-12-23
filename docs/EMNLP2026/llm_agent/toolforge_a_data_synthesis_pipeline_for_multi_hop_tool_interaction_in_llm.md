---
title: >-
  [Paper Note] ToolForge: A Data Synthesis Pipeline for Multi-Hop Tool Interaction in LLM Agents
description: >-
  [EMNLP 2026][LLM Agent][Tool Learning] ToolForge proposes an efficient data synthesis pipeline that converts QA seed data into verified multi-hop, multi-turn, and self-reflective tool-use trajectories without large-scale live API execution. By constructing an extensible virtual tool space with 19 base tools and dual-gated variants, simulating paired golden and noisy retrieval observations across four paradigms, and filtering via a Multi-Layer Validation mechanism, fine-tuning Qwen3-8B on only 4.25k samples yields a 21.6% relative gain over TIR on five out-of-domain QA benchmarks and outperforms 25k-sample baselines on BFCL.
tags:
  - "EMNLP 2026"
  - "LLM Agent"
  - "tool use"
  - "data synthesis"
  - "multi-hop reasoning"
  - "self-reflection"
  - "virtual tools"
date: 2026-11-10
content_hash: c0c954cd89cf1bce
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/EMNLP2026/llm_agent/toolforge_a_data_synthesis_pipeline_for_multi_hop_tool_interaction_in_llm/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/EMNLP2026/llm_agent/toolforge_a_data_synthesis_pipeline_for_multi_hop_tool_interaction_in_llm/) for clean math rendering, diagrams, and cross-venue search.

# ToolForge: A Data Synthesis Pipeline for Multi-Hop Tool Interaction in LLM Agents

**Conference**: EMNLP 2026  
**Paper**: [ACL Anthology](https://aclanthology.org/2026.emnlp-main.1250/)  
**Code**: [https://github.com/Buycar-arb/ToolForge](https://github.com/Buycar-arb/ToolForge)  
**Area**: LLM Agent  
**Keywords**: tool learning, data synthesis, multi-hop reasoning, self-reflection, virtual tools  
**Web**: [https://en.papernotes.org/EMNLP2026/llm_agent/toolforge_a_data_synthesis_pipeline_for_multi_hop_tool_interaction_in_llm/](https://en.papernotes.org/EMNLP2026/llm_agent/toolforge_a_data_synthesis_pipeline_for_multi_hop_tool_interaction_in_llm/)  

## TL;DR
ToolForge introduces an efficient data synthesis pipeline that converts QA seed data into verified multi-hop, multi-turn, and self-reflective tool-use trajectories without executing large-scale real-world tool APIs. By combining 19 base virtual tools with dual-gated variants, four interaction paradigms, paired golden and noisy retrieval simulations, and a two-layer validation module (MLV), fine-tuning Qwen3-8B on just 4,250 synthetic samples achieves a 21.6% relative gain over the Tool-Integrated Reasoning (TIR) baseline across five out-of-domain QA benchmarks and outperforms models trained on 25k samples on BFCL.

## Background & Motivation
Tool-augmented large language models (LLMs) extend static parametric knowledge by issuing queries to external tools, retrieving non-parametric evidence, and interacting with dynamic environments. When addressing complex, multi-step search problems, agents require more than just final-answer supervision: they require complete trajectories that illustrate how to decompose an intricate query into modular steps, schedule tool invocations across conversational turns, synthesize heterogeneous evidence spans, and actively recover when intermediate tool actions falter. Conventional data construction methodologies rely heavily on executing massive numbers of live API requests or search engine queries, incurring steep financial and infrastructure overheads while being constrained by domain-specific API schemas and latency. In contrast, prompt- or template-based synthetic pipelines substantially reduce execution costs, but they predominantly yield simplistic single-turn, single-tool interactions that fail to reflect the non-trivial dependencies of complex real-world workflows.

This supervision gap becomes particularly severe in multi-hop reasoning tasks where evidence is scattered across multiple entities, documents, or sub-questions. In realistic retrieval settings, tools often return topically relevant yet incomplete or misleading observations rather than pristine ground-truth facts. Most existing synthetic corpora implicitly presuppose pristine retrieval conditions, depriving fine-tuned agents of the capability to inspect intermediate outputs critically. When confronted with unhelpful evidence or minor schema deviations during deployment, such agents inevitably suffer from error cascade and reasoning breakdown because they have never learned when and how to revise their initial tool choices, reformulate search parameters, or switch to complementary tools.

Addressing this fundamental trade-off requires a synthesis paradigm that captures multi-hop evidence integration, multi-turn tool interaction, and reflective error recovery without incurring the prohibitive cost of live API execution. **Core idea: Build an extensible virtual tool space via dual-gated variant generation, simulate paired golden and noisy retrieval observations to elicit reflective self-correction across four interaction paradigms, and sanitize trajectories via a two-layer structural and semantic validation mechanism (MLV), thereby synthesizing high-quality, reflective multi-hop tool-use data at minimal computational expense.**

## Method

### Overall Architecture
ToolForge translates raw multi-hop question answering instances (derived from HotpotQA and 2WikiMultiHopQA) into executable, verified multi-turn tool interaction dialogues completely independent of live API calls. The pipeline comprises three successive stages: **Knowledge Space Preparation (KSP)**, **Generative Interaction Modeling (GIM)**, and the **Multi-Layer Validation Mechanism (MLV)**. Given an initial QA pair $(Q, A)$, golden and distractor contexts are assembled to build controlled evidence pools. KSP formulates the tool action space, interaction paradigms, and task plans; GIM synthesizes conversational trajectories under successful, noisy, and perturbed execution branches; and MLV enforces deterministic syntactic rules alongside LLM-based semantic consistency audits to retain only logically sound, high-fidelity trajectories for supervised fine-tuning.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Raw QA Seed Data<br/>Q, A + Golden/Noisy Context Pools"] --> B["Stage 1: Knowledge Space Preparation (KSP)<br/>19 Base Tools + Dual-Gated Diversity Screening"]
    B --> C["Stage 2: Generative Interaction Modeling (GIM)<br/>4 Paradigms + 3 Perturbations + Paired Evidence"]
    C --> D["Stage 3: Multi-Layer Validation (MLV)<br/>Rule Verification Layer + Model Verification Layer"]
    D --> E["High-Quality SFT Dataset<br/>ToolForge-8B Fine-Tuning"]
```

### Key Designs

**1. Knowledge Space Preparation (KSP): Cold-Start Adaptive Dual-Gated Virtual Tool Space Construction**

To circumvent the cost, latency, and fragility of real-world API infrastructure while maintaining broad domain coverage, ToolForge manually initializes 19 retrieval-oriented base virtual tools spanning people, creative works, historical events, geography, science, academic literature, law, economics, medicine, and politics, supplemented by a general-purpose fallback tool. To expand functional schemas and argument expressions without semantic drift, candidate tool variants $\tilde{T}$ are generated via an LLM and accepted into the accepted variant pool $V$ through a dual-gated filter:

$$J = \mathbb{I}\left(\delta_V \lor \text{Agg}_{\cos}(\tilde{T}, V) > \theta_c\right) \cdot \mathbb{I}\left(\text{Agg}_{\text{text}}(\tilde{T}, V) < \theta_b\right)$$

where $\theta_c = 0.8$ denotes the cosine semantic similarity lower bound to safeguard functional alignment with the base tool domain, and $\theta_b = 0.5$ represents the BM25 lexical similarity upper bound to eliminate trivial paraphrases and near-duplicate argument names. To resolve the cold-start challenge when $|V| < 2$, a relaxation flag $\delta_V = 1$ temporarily bypasses the semantic threshold. For any given query $Q$, an automated planner produces a structured specification $\text{KSP}(Q) = \langle S^*, C^*, R^* \rangle$, specifying the optimal tool sequence $S^*$, interaction paradigm $C^*$, and step-by-step task decomposition $R^*$.

**2. Generative Interaction Modeling (GIM): Paired Evidence Pools and Perturbation Trees for Reflective Trajectory Generation**

To teach models to handle noisy, ambiguous search outputs, GIM constructs dual evidence pools: a golden sub-context $g_i$ that satisfies the reasoning requirement, and a topically aligned but insufficient noisy context pool $K_i$ retrieved via BM25. Conditioned on sub-query $q_i$, two paired observations are simulated:

$$I_i^{\text{good}} = K_i \cup \{g_i\}, \quad I_i^{\text{bad}} = K_i$$

ToolForge formalizes tool usage across four foundational paradigms: Single-Round Single-Tool (SRST), Single-Round Multi-Tool parallel calls (SRMT), Multi-Round Single-Tool dependent calls (MRST), and Multi-Round Multi-Tool compositional interactions (MRMT). To expose models to execution failures, GIM injects three perturbation primitives: Tool Misselection, Argument Misselection, and Tool Switching, spanning 29 representative interaction paths across the scenario tree. When presented with $I_i^{\text{bad}}$ or misdirected calls, the generation model synthesizes explicit `<think>` blocks that detect discrepancies between retrieved evidence and query constraints, initiate self-reflection, refine parameters or tools, and resume reasoning toward the verified answer.

**3. Multi-Layer Validation (MLV): Complementary Syntactic and Semantic Verification with MCTS Auditing**

Synthetic trajectories frequently exhibit subtle logical discontinuities or formatting slips that degrade downstream policy learning. MLV deploys a cascaded two-layer validator:
- **Rule Verification Layer (RVL)**: Applies nine deterministic checks without tool execution, enforcing XML tag balancing, `<tool_call>` syntax, schema and argument type correctness, non-empty tool responses, and valid final `<answer>` formatting.
- **Model Verification Layer (MVL)**: Evaluates semantically subtle failure modes via LLM expert judges across three dimensions: Functional Correctness (whether the selected tool appropriately fulfills the decomposed intent), Logical Soundness (whether reasoning steps strictly deduce facts grounded in retrieved observations rather than hallucinated assumptions), and Rationale-Action Alignment (whether the intermediate thought coherently justifies the subsequent tool call).

To rigorously stress-test the validator itself, the authors curated MLV-Bench, applying Monte Carlo Tree Search (MCTS) to generate hard combinatorial negatives across schemas, protocols, and arguments (yielding 1,305 rule-level negatives and 87 semantic negatives alongside 580 positive traces). MLV achieves 98.47% accuracy and 97.39% F1 on MLV-Bench, ensuring that accepted synthetic data is structurally intact and logically rigorous.

### Loss & Training
ToolForge-8B fine-tunes the Qwen3-8B base model using standard autoregressive next-token prediction cross-entropy loss over full parameters. The target training sequence encompasses system prompts, user queries, internal reasoning chains (`<think>...</think>`), structured tool calls (`<tool_call>...</tool_call>`), environment responses (`<tool_response>...</tool_response>`), and final answers (`<answer>...</answer>`). Training is conducted across four NVIDIA A100 80GB GPUs using DeepSpeed ZeRO-2 and FlashAttention-2 with bfloat16 precision. Key hyperparameters include a learning rate of $1 \times 10^{-5}$, an effective batch size of 8, and a maximum sequence context length of 12k tokens, taking approximately two hours for two epochs. During inference, virtual tool invocations are converted into retrieval queries over the 2018 Wikipedia dump using BM25s with top-5 document retrieval.

## Key Experimental Results

### Main Results
Performance comparison of ToolForge-8B against representative inference, retrieval, RL, and synthetic-data baselines on five out-of-domain QA datasets using the shared 2018 Wikipedia retriever (metrics report Exact Match):

| Model / Method | Category | Avg. (vs. TIR) | NQ* | TriviaQA* | PopQA* | MusiQue* | Bamboogle* |
|---|---|---|---|---|---|---|---|
| Qwen3-8B + TIR (Baseline) | Inference Baseline | 0.342 (–) | 0.301 | 0.593 | 0.358 | 0.094 | 0.365 |
| Qwen3-8B + Direct Inference | Direct Inference | 0.260 (↓24.0%) | 0.200 | 0.519 | 0.191 | 0.058 | 0.334 |
| Qwen3-8B + CoT | Chain-of-Thought | 0.258 (↓24.6%) | 0.209 | 0.512 | 0.182 | 0.055 | 0.332 |
| Qwen3-8B + IRCoT | Interleaved Retrieval | 0.318 (↓7.0%) | 0.264 | 0.542 | 0.331 | 0.113 | 0.342 |
| Qwen3-8B + RAG | Standard RAG | 0.317 (↓7.3%) | 0.299 | 0.572 | 0.346 | 0.096 | 0.274 |
| Qwen3-8B + Search-o1 | Agentic Search | 0.284 (↓17.0%) | 0.223 | 0.531 | 0.235 | 0.073 | 0.356 |
| Qwen3-8B + Search-R1 | RL-Trained Search | 0.364 (↑6.4%) | 0.305 | 0.600 | 0.394 | 0.143 | 0.380 |
| Qwen3-8B + ZEROSEARCH-base | RL Zero-Search | 0.374 (↑9.3%) | 0.334 | 0.597 | 0.402 | 0.138 | 0.398 |
| **ToolForge-8B (Ours)** | **Synthetic Data SFT** | **0.416 (↑21.6%)** | **0.309** | **0.602** | **0.410** | **0.278** | **0.480** |

Comparison with alternative synthetic tool-data sources on the Berkeley Function Calling Leaderboard (BFCL) using Qwen3-8B as the backbone:

| Training Data Source | Sample Size | Single-Turn Non-live | Single-Turn Live | Multi-Turn Multi-turn | Hallucination Relevance | Hallucination Irrelevance | Avg. Score |
|---|---|---|---|---|---|---|---|
| ToolACE | 25k | 0.941 | 0.765 | 0.386 | 0.931 | 0.707 | 0.746 |
| ToolLLM | 25k | 0.421 | 0.561 | 0.000 | 1.000 | 0.135 | 0.423 |
| xLAM | 25k | 0.911 | 0.576 | 0.156 | 0.805 | 0.338 | 0.557 |
| **ToolForge (Ours)** | **4.25k** | **0.899** | **0.827** | **0.437** | **0.954** | **0.775** | **0.778** |

### Ablation Study

**1. Ablation of the Multi-Layer Validation (MLV) Module across QA Benchmarks**:

| Validation Setting | NQ* | TriviaQA* | PopQA* | MusiQue* | Bamboogle* | Avg. (vs. Full) | Note |
|---|---|---|---|---|---|---|---|
| Full MLV (RVL & MVL) | 0.309 | 0.602 | 0.410 | 0.278 | 0.480 | 0.416 (–) | Complete dual-layer filtering |
| RVL only | 0.244 | 0.582 | 0.323 | 0.261 | 0.327 | 0.347 (↓16.6%) | Semantic flaws induce multi-hop degradation |
| MVL only | 0.254 | 0.561 | 0.334 | 0.253 | 0.382 | 0.357 (↓14.2%) | Protocol/schema syntax violations pass through |
| Without RVL/MVL | 0.181 | 0.432 | 0.287 | 0.201 | 0.293 | 0.279 (↓32.9%) | Raw synthetic noise severely impairs model policy |

**2. Impact of Data Composition (SRST vs. Complex Trajectories SRMT/MRST/MRMT)**:

| Ratio (SRST : Complex) | NQ* | TriviaQA* | PopQA* | MusiQue* | Bamboogle* | Avg. (vs. Base) |
|---|---|---|---|---|---|---|
| Qwen3-8B Baseline | 0.208 | 0.523 | 0.301 | 0.196 | 0.380 | 0.322 (–) |
| 10:0 (Pure SRST) | 0.334 | 0.623 | 0.486 | 0.183 | 0.359 | 0.397 (↑23.3%) |
| 9:1 (Default Setting) | 0.309 | 0.602 | 0.410 | 0.278 | 0.480 | 0.416 (↑29.2%) |
| 4:6 (Optimal Mixture) | 0.318 | 0.637 | 0.442 | 0.301 | 0.557 | 0.451 (↑40.1%) |
| 0:10 (Pure Complex) | 0.263 | 0.519 | 0.334 | 0.328 | 0.561 | 0.401 (↑24.8%) |

### Key Findings
- **Breakthrough in Multi-Hop Reasoning**: On MusiQue, ToolForge-8B elevates EM from 0.094 (TIR baseline) to 0.278 (nearly a 3x gain), and on Bamboogle from 0.365 to 0.480, verifying that exposure to multi-round dependencies and recovery traces is critical for resolving compositionality gaps.
- **Strict Complementarity of Validation Layers**: Eliminating the model-based semantic verification layer causes a 16.6% drop, while dropping the rule layer causes a 14.2% drop. Untamed synthetic data without any validation drops performance by 32.9% (trailing behind the un-fine-tuned TIR baseline), proving that low-quality synthetic tool noise actively pollutes agent behavior.
- **Balancing Paradigm Complexity**: While pure single-step (10:0) data optimizes single-hop entity lookups (e.g., NQ and PopQA), it fails to generalize to multi-hop tasks. A balanced 4:6 ratio maximizes aggregate performance (0.451), whereas an excessively complex mixture (0:10) undermines single-turn foundational precision.
- **Exceptional Resource and Cost Efficiency**: Generating ToolForge data incurs only $80.6 in LLM synthesis/validation and $12.1 in GPU compute ($92.7 total, with 0 live tool API calls). In contrast, Search-R1 requires ~64k live API queries and over $657 in operational cost, establishing ToolForge as an accessible and scalable solution.

## Highlights & Insights
- **Virtualization Eliminates Real API Dependencies**: Decoupling tool schemas from live web APIs via controlled evidence simulation circumvents rate-limiting, downtime, and excessive monetary expenditure, while enabling plug-and-play extension to new error spectra (scoring 0.92 when expanded to eight ToolScan failure categories).
- **Paired Retrieval Observations Foster Self-Reflection**: Supplying paired observations—one with the necessary fact ($I^{\text{good}}$) and one with topically relevant distractor noise ($I^{\text{bad}}$)—forces the LLM to verify whether retrieved passages substantiate target relations before accepting them, internalizing self-correction without relying on external ground-truth labels during inference.
- **MCTS-Audited Dual-Layer Validation**: Combining deterministic regex/AST syntax verification with multi-agent semantic evaluation, audited against adversarially mined hard negatives via MCTS, provides a principled blueprint for quality assurance in synthetic agent trajectory pipelines.

## Limitations & Future Work
- **Manual Initialization of Base Tools**: The 19 initial base virtual tools rely on human domain categorization, which may exhibit coverage blind spots when applied to unstructured programming, complex shell environments, or cyber-physical toolkits.
- **Corpus Bias from Wikipedia Seeds**: Seed instances originate primarily from HotpotQA and 2WikiMultiHopQA, biasing the resulting queries toward encyclopedic entity-relation hops rather than multimodal, transactional, or tabular search paradigms.
- **Synthetic-to-Real Deployment Gap**: Offline evaluations on static benchmarks like BFCL and API-Bank, while competitive, do not fully replicate the asynchronous, non-deterministic state dynamics encountered in production agent deployments.

## Related Work & Insights
- **vs. ToolACE / ToolLLM / xLAM**: ToolACE and ToolLLM rely on 25k traces mined from real APIs but suffer from poor multi-turn reasoning and high false-positive invocation rates on irrelevant queries; ToolForge achieves superior overall performance and robust irrelevance detection with merely 4.25k virtual samples.
- **vs. Search-R1 / ZEROSEARCH**: Search-R1 depends on expensive interactive RL with live search engines, whereas ZEROSEARCH trains a search policy via parametric simulation without multi-step trace validation. ToolForge demonstrates that supervised fine-tuning over compact, meticulously validated multi-hop trajectories offers a more cost-effective and accurate foundation for agentic tool use.

## Rating
- Novelty: ⭐⭐⭐⭐ [Clever decoupling of tool interaction synthesis from live API calls via paired retrieval simulations and self-reflective branching]
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ [Exhaustive multi-benchmark evaluation covering five QA datasets, two function calling suites, detailed cost breakdowns, and extensive ablations]
- Writing Quality: ⭐⭐⭐⭐⭐ [Clear structural organization, rigorous mathematical definitions, and illuminating case studies highlighting recovery from plausible retrieval noise]
- Value: ⭐⭐⭐⭐⭐ [Significantly lowers the barrier to training resilient, multi-hop tool-use agents for research and industry deployment at negligible cost]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[EMNLP 2026\] HardGen: Generating Hard Samples for Tool-use Agents](hardgen_generating_hard_samples_for_tool_use_agents.md)

</div>

<!-- RELATED:END -->
