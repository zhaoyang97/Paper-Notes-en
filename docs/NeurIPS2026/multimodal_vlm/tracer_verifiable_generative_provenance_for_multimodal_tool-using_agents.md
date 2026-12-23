---
title: >-
  [Paper Note] TRACER: Verifiable Generative Provenance for Multimodal Tool-Using Agents
description: >-
  [NeurIPS 2026][Multimodal VLM][Tool Use] A verifiable generative provenance framework for multimodal tool-using agents that couples sentence-level structured evidence tracing with local credit RL, bridging the provenance gap and achieving 78.23% accuracy while cutting tool calls by 29.56%.
tags:
  - NeurIPS 2026
  - Multimodal VLM
  - Tool Use
  - Generative Provenance
  - Reinforcement Learning
date: 2026-10-30
content_hash: 7b31e94a8c2f10d5
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/tracer_verifiable_generative_provenance_for_multimodal_tool-using_agents/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/tracer_verifiable_generative_provenance_for_multimodal_tool-using_agents/) for clean math rendering, diagrams, and cross-venue search.

# TRACER: Verifiable Generative Provenance for Multimodal Tool-Using Agents

**Conference**: NeurIPS 2026  
**arXiv**: [2605.09934](https://arxiv.org/abs/2605.09934)  
**OpenReview**: [https://openreview.net/forum?id=I2bqIi1pI6](https://openreview.net/forum?id=I2bqIi1pI6)  
**Area**: Multimodal VLM  
**Keywords**: Multimodal Agent, Tool Use, Generative Provenance, Process Supervision, Reinforcement Learning  
**Web**: [https://en.papernotes.org/NeurIPS2026/multimodal_vlm/tracer_verifiable_generative_provenance_for_multimodal_tool-using_agents/](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/tracer_verifiable_generative_provenance_for_multimodal_tool-using_agents/)  

## TL;DR
Addressing the "provenance gap" where multimodal tool-using agents lack explicit support links between generated claims and intermediate tool observations, TRACER co-generates structured provenance records alongside sentence-level claims and uses verifiable checks plus local credit reinforcement learning to achieve 78.23% task accuracy while reducing test-set tool calls by 29.56%.

## Background & Motivation
Multimodal large language models (MLLMs) are increasingly deployed as tool-grounded agents to handle vision-centric tasks requiring visual inspection, OCR, retrieval, calculation, and multi-step reasoning. From frameworks like Search-R1 and WebWatcher to recent deep-research agentic systems, modern architectures have rapidly scaled their ability to iteratively gather observations across modalities. However, standard tool-using agents only expose trajectory-level traces—recording which tools were called and what final answer was produced—while leaving the claim-level dependency between individual generated statements and specific tool observations entirely implicit.

We call this missing evidential structure the "provenance gap." In realistic interaction trajectories, useful observations, redundant exploratory calls, and ungrounded hallucinations are routinely intermingled. When an agent produces a correct response, it remains impossible to verify whether the answer stems from faithful utilization of tool observations, memorized parametric knowledge, accidental guessing, or fabricated inference. Worse still, this opacity creates a severe credit-assignment problem: trajectory-level or outcome-level supervision cannot discern which tool turns genuinely contributed evidence, often causing reinforcement learning to reward noisy, convoluted tool usage or even leading to negative transfer where equipping agents with tools degrades accuracy.

The angle of attack in this paper is that provenance must not be treated as a detached post-hoc citation patch, but rather as an intrinsic, generative component co-produced during answer decoding. **Core idea: bind sentence-level claim generation with structured provenance records spanning a tripartite relation space (Quotation, Compression, Inference), and enforce verifiable multi-stage checks alongside provenance-derived local credit within group-relative reinforcement learning to achieve faithful, accurate, and compact tool reasoning.**

## Method

### Overall Architecture
Given a multimodal query and a set of candidate tools, TRACER drives a policy model to execute multi-turn interactions, generating an intermediate observation trajectory. When formulating the final response, the agent decomposes its answer into sentence-level claims while simultaneously emitting structured provenance records that specify the supporting tool turn, the localized evidence unit, and the semantic support relation. The generated records then undergo format and semantic verifiability checks, which are converted into hard traceability gating rewards and local credit assignments to update the policy via group-relative reinforcement learning without needing a learned value model.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input: Multimodal Query and Tool Set<br/>x = (q, M, H_0, U)"] --> B["Multi-turn Tool Interaction<br/>Execute tool actions and collect trajectory τ"]
    B --> C["Sentence-level Generative Provenance<br/>Co-generate claims and provenance tuples (ℓ, z, r)"]
    C --> D["Multi-stage Provenance Verification & Gating<br/>Check schema, turn alignment, source authenticity, and relation validity"]
    D --> E["Provenance-derived Local Credit Assignment<br/>Credit tool-query token spans based on verified support"]
    E --> F["Group-relative Reinforcement Learning<br/>Optimize policy with normalized advantages and suppress redundant exploration"]
```

### Key Designs

**1. Sentence-level generative provenance: unifying answer generation with explicit attribution**
Addressing the drawback that post-hoc citation models easily detach from generation context and fail to reflect actual derivation steps, TRACER decomposes the final response $y$ into sentence-level claims $(s_1, \ldots, s_N)$ and emits for each sentence $s_i$ a structured provenance set $\mathcal{P}_i = \{(\ell_{ij}, z_{ij}, r_{ij})\}_{j=1}^{m_i}$. Here, $\ell_{ij}$ uniquely identifies a historical tool turn (such as `OCR_1` or `GoogleSearch_2`), $z_{ij}$ pinpoints the localized text span or visual evidence within that observation, and $r_{ij} \in \{\text{Quotation}, \text{Compression}, \text{Inference}\}$ categorizes the semantic support operation. This tripartite relation taxonomy mirrors core cognitive operations: direct extraction (Quotation), faithful condensation of noisy observations (Compression), and grounded logical or mathematical deduction (Inference). The joint autoregressive formulation is defined as:
$$p_\theta(y, \mathcal{G} \mid x, \tau) = \prod_{i=1}^N p_\theta(s_i, \mathcal{P}_i \mid x, \tau, s_{<i}, \mathcal{P}_{<i})$$
By forcing the model to explicitly state its evidence dependency in lockstep with token generation, TRACER turns implicit reasoning into an inspectable bipartite graph connecting claims to intermediate observations.

**2. Multi-stage verifiability checking and traceability gating: filtering hallucinated and wasteful tool use**
To prevent models from emitting fabricated provenance or calling unnecessary tools to game the objective, TRACER establishes an automated end-to-end verifier. A rule-based parser first evaluates the structural integrity and sentence indexing, yielding a schema flag $C_{\text{schema}} \in \{0, 1\}$. Each provenance item then undergoes three fine-grained checks: tool turn existence $v_{ij}^{\mathrm{turn}}$, source evidence authenticity $v_{ij}^{\mathrm{src}}$ (confirming that the cited span genuinely exists within the observation), and relation rationality $v_{ij}^{\mathrm{rel}}$ (ensuring the claimed relation logically substantiates the statement). The item validity is given by their product:
$$v_{ij} = v_{ij}^{\mathrm{turn}} v_{ij}^{\mathrm{src}} v_{ij}^{\mathrm{rel}}$$
TRACER enforces a strict traceability reward as a hard gating signal: $R_{\text{trace}} = C_{\text{schema}} \prod_{i=1}^N \prod_{j=1}^{m_i} v_{ij}$. If even a single provenance item fails, $R_{\text{trace}}$ immediately collapses to zero, voiding any training reward regardless of task correctness. Concurrently, a citation-efficiency reward $R_{\text{cite}} = |\mathcal{T}_{\text{cited}}| / \max(|\mathcal{T}_{\text{called}}|, 1)$ penalizes exploratory tool turns that end up never supporting any final claim.

**3. Provenance-guided group-relative reinforcement learning: solving multi-turn credit assignment**
Standard reinforcement learning assigns a uniform outcome reward across all tokens in a trajectory, frequently reinforcing noisy or redundant steps in lucky rollouts. TRACER bypasses this by leveraging verified provenance links to compute local credit for each tool turn $t$:
$$c_t = R_{\mathrm{vqa}} R_{\mathrm{trace}} \min\left(1, \sum_{i,j} \mathbb{I}[\ell_{ij} = \ell_t] v_{ij}\right)$$
A tool call earns positive local credit only when it contributes verified evidence to an accurate and fully traceable response. During group-relative optimization, $G$ candidate trajectories are sampled for a given input, computing the global reward $R_{\mathrm{total}} = R_{\mathrm{vqa}} R_{\mathrm{trace}} (w_0 + w_{\mathrm{cite}} R_{\mathrm{cite}})$. For tokens belonging to the $t$-th tool query span $\mathcal{S}_t^{(g)}$, the advantage is augmented with local provenance credit:
$$\widehat{A}_n^{(g)} = \operatorname{Norm}_{g \in [G]} \left( R_{\mathrm{total}}^{(g)} + \lambda \sum_t \mathbb{I}[n \in \mathcal{S}_t^{(g)}] c_t^{(g)} \right)$$
Non-tool tokens receive only the group-normalized trajectory-level term. Optimized via a clipped surrogate objective with a KL divergence constraint against the reference model, this mechanism steers gradient updates directly toward evidence-bearing tool actions without requiring an expensive learned critic network.

### A Worked Example
Consider a multimodal question asking when the manufacturer of a motorcycle depicted on a racetrack first entered motorcycle Grand Prix racing:
1. **Unaligned Baseline**: Repeatedly calls `TextToBbox`, `RegionAttributeDescription`, `OCR`, and `GoogleSearch`; early visual bounding and localized descriptions fail to extract the emblem, leading to a long trajectory and a hallucinated year.
2. **TRACER-SFT Behavior**: Invokes `ImageDescription_1` (detecting Yamaha visual cues), `OCR_2` (inspecting helmet decals without useful results), and `GoogleSearch_3` (retrieving the historic racing debut year 1961). In the generated response, sentence 1 ("The motorcycle manufacturer shown is Yamaha") is linked via `Quotation` to `ImageDescription_1`, and sentence 2 ("Yamaha first competed in Grand Prix motorcycle racing in 1961") is linked via `Inference` to `GoogleSearch_3`. Here, `OCR_2` is visibly unreferenced.
3. **TRACER-RL Optimization**: Driven by the citation-efficiency penalty $R_{\text{cite}}$ and turn-level credit attribution, the RL policy prunes the futile `OCR_2` call altogether, directly executing the optimal two-step trajectory (`ImageDescription` $\to$ `GoogleSearch`) and producing an authenticated, compact answer.

### Loss & Training
The framework follows a two-stage training paradigm. First, supervised fine-tuning (SFT) is conducted on Qwen3-VL-8B-Instruct with full-parameter updates across the vision encoder, multimodal projector, and language backbone using DeepSpeed ZeRO-2 over 8 NVIDIA A100 GPUs (batch size 2 with 4 gradient accumulation steps, learning rate $5 \times 10^{-6}$, 2 epochs, max sequence length 8,192). Second, reinforcement learning (RL) initializes from the SFT model, executing 200 optimization steps. For each prompt, $G=8$ rollouts are sampled, curating high-entropy prompts where candidate rollouts exhibit high outcome variance. The clipped objective uses PPO clipping $\epsilon=0.2$, KL weight $\beta=0.02$, reward parameters $w_0=1.0, w_{\text{cite}}=0.5$, and local credit coefficient $\lambda=0.3$.

## Key Experimental Results

### Main Results
Evaluated on the held-out test split of TRACE-Bench (2,550 examples), measuring task accuracy, test-set tool calls, tool errors, summary accuracy (SummAcc.), traceability accuracy, and provenance F1:

| Model Setting | Acc. (%) | Tool Call ↓ | Tool Error ↓ | SummAcc. (%) | Traceability Acc. (%) | Prov. F1 (%) |
|---|---|---|---|---|---|---|
| ChatGPT-4o-latest (direct) | 38.29 | – | – | – | – | – |
| ChatGPT-4o-latest + tool | 34.96 | 2,003 | 1,804 | 56.10 | – | – |
| Claude-3.5-Sonnet (direct) | 30.33 | – | – | – | – | – |
| Claude-3.5-Sonnet + tool | 30.52 | 585 | 524 | 75.52 | – | – |
| Gemini-2.5-Pro (direct) | 27.35 | – | – | – | – | – |
| Gemini-2.5-Pro + tool | 54.43 | 1,569 | 438 | 70.27 | – | – |
| Qwen3-VL-8B-Instruct (direct) | 23.52 | – | – | – | – | – |
| Qwen3-VL-8B-Instruct + tool | 26.62 | 5,580 | 3,730 | 72.07 | – | – |
| Qwen3-VL-8B-Instruct + tool-SFT | 70.94 | 4,949 | 590 | 84.39 | – | – |
| TRACER-SFT (ours, SFT) | 73.56 | 4,034 | 654 | 93.29 | 77.53 | 70.70 |
| **TRACER-RL (ours, full model)** | **78.23** | **3,486** | **573** | **95.72** | **93.61** | **90.52** |

### Ablation Study
Ablation analysis on TRACER-RL isolating the impact of individual reward components:

| Config | Acc. (%) | Tool Call | Tool Error | SummAcc. (%) | Traceability Acc. (%) | Prov. Precision (%) | Prov. Recall (%) | Prov. F1 (%) | Note |
|---|---|---|---|---|---|---|---|---|---|
| **TRACER-RL (full model)** | **78.23** | **3,486** | **573** | **95.72** | **93.61** | **89.24** | **91.85** | **90.52** | Joint citation efficiency and traceability rewards |
| w/o $R_{\text{cite}}$ | 75.13 | 4,251 | 615 | 93.86 | 87.28 | 74.20 | 85.12 | 79.28 | Tool calls spike; precision degrades by 15.04% |
| w/o $R_{\text{trace}}$ | 74.58 | 3,839 | 593 | 92.14 | 91.67 | 82.15 | 83.40 | 82.77 | Traceability drops; accuracy slips to 74.58% |
| TRACER-SFT | 73.56 | 4,034 | 654 | 93.29 | 77.53 | 68.42 | 73.15 | 70.70 | Baseline lacking RL exploration pruning |

### Key Findings
- **Tool access without provenance alignment introduces noise**: Merely granting strong models tool access often harms accuracy. ChatGPT-4o-latest drops from 38.29% to 34.96% when equipped with tools, suffering 1,804 errors across 2,003 calls. Open-source LLaVA-v1.5 completely fails with 9,684 errors. Without structured grounding, agents are vulnerable to observation noise.
- **Complementary roles of dual provenance rewards**: Removing the citation efficiency reward $R_{\text{cite}}$ causes tool calls to surge from 3,486 to 4,251 while provenance precision drops from 89.24% to 74.20%, indicating rampant over-exploration. Conversely, removing the traceability gate $R_{\text{trace}}$ lowers task accuracy to 74.58% and provenance F1 to 82.77% due to hallucinated or misaligned citations. Both components are indispensable.
- **Higher efficiency drives superior accuracy**: Compared to the standard tool-SFT baseline, TRACER-RL not only achieves a 7.29 percentage-point boost in final accuracy (78.23% vs. 70.94%), but also slashes total test-set tool invocations by 29.56% (from 4,949 to 3,486), proving that effective tool reasoning depends on evidence density rather than sheer call volume.

## Highlights & Insights
- **Generation-time grounding over post-hoc annotation**: Emitting provenance records synchronously with claims ensures that attribution is intrinsic to autoregressive decoding rather than an external rationalization.
- **Value-free local credit allocation**: Leveraging verified provenance topology to route advantages directly back to the responsible tool-query token spans sidesteps the training overhead and instability of auxiliary value networks.
- **Broad transfer potential**: The tripartite relation formulation (Quotation, Compression, Inference) coupled with verifiable citation gating offers an architectural blueprint for code generation (grounding code edits in test outputs) and embodied robotics (grounding manipulation decisions in sensory history).

## Limitations & Future Work
- **Reliance on LLM-as-a-judge verification**: Both TRACE-Bench filtering and test-time traceability checks partially depend on Gemini-2.5-Pro, meaning potential evaluator biases or prompt sensitivities could introduce slight evaluation noise.
- **Scope of tool modalities**: The benchmark currently spans seven perception and retrieval tools inherited from ToolVQA. Generalizing the provenance schema to interactive code interpreters, dynamic web navigation, and physical simulation remains an open frontier.
- **Distinction between external traceability and internal causality**: While a verified provenance record guarantees that a statement is logically and semantically substantiated by external evidence, it does not strictly prove that the internal transformer attention heads relied exclusively on those tokens during computation.

## Related Work & Insights
- **vs. ToolVQA / MMSearch-R1 (Multimodal Tool Agents)**: Existing frameworks focus on expanding tool action spaces and collecting long interaction chains, leaving claim-to-observation dependencies implicit. TRACER formalizes the provenance gap and makes grounding verifiable.
- **vs. TROVE / GenProve (Text Provenance)**: Prior text provenance approaches target static corpora or retrieved Wikipedia passages. TRACER scales typed provenance into dynamic, multi-turn, multimodal interaction trajectories and converts it into an RL optimization signal.
- **vs. AgentPRM / VinePPO (Process Supervision)**: Typical process reward models require learning step-level value estimators. TRACER derives local credit directly from verified provenance bipartite graphs, delivering more targeted attribution at negligible computational cost.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ [Pioneers generative, verifiable provenance for multimodal tool agents with a principled relation taxonomy and local credit assignment.]
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ [Thorough benchmarking across 10+ open and closed models, including complete task, efficiency, and provenance metrics alongside fine-grained ablations.]
- Writing Quality: ⭐⭐⭐⭐⭐ [Clear problem formulation, elegant mathematical notation, and compelling narrative flow.]
- Value: ⭐⭐⭐⭐⭐ [Establishes a critical foundation for accountability, interpretability, and noise suppression in agentic systems.]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] EgoBench: An Interactive Egocentric Multimodal Benchmark for Tool-Using Agents](egobench_an_interactive_egocentric_multimodal_benchmark_for_tool_using_agents.md)
- [\[NeurIPS 2026\] OpenSearch-VL: An Open Recipe for Frontier Multimodal Search Agents](opensearch-vl_an_open_recipe_for_frontier_multimodal_search_agents.md)
- [\[ECCV 2026\] ReGRPO: Reflection-Augmented Policy Optimization for Tool-Using Agents](https://en.papernotes.org/ECCV2026/multimodal_vlm/regrpo_reflection-augmented_policy_optimization_for_tool-using_agents/)
- [\[NeurIPS 2026\] Towards On-Policy Data Evolution for Visual-Native Multimodal Deep Search Agents](towards_on-policy_data_evolution_for_visual-native_multimodal_deep_search_agents.md)
- [\[NeurIPS 2026\] MMSkills: Towards Multimodal Skills for General Visual Agents](mmskills_towards_multimodal_skills_for_general_visual_agents.md)

</div>

<!-- RELATED:END -->
