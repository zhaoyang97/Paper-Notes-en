---
title: >-
  [Paper Note] AgentHallu: Benchmarking Automated Hallucination Attribution of LLM-based Agents
description: >-
  [EMNLP 2026][Hallucination Detection][Agent Hallucination] Addressing the issue where intermediate reasoning hallucinations in multi-step LLM-based agents propagate along trajectories to cause task failures, this paper formulates the automated hallucination attribution task and introduces AgentHallu—the first comprehensive benchmark spanning 7 frameworks, 5 domains, 693 standardized trajectories, and a 5-category hierarchical taxonomy—revealing that even frontier models achie…
tags:
  - "EMNLP 2026"
  - "Hallucination Detection"
  - "Agent Hallucination"
  - "Hallucination Attribution"
  - "Multi-step Workflows"
  - "Step Localization"
  - "Causal Explanation"
content_hash: 360f5ac541833053
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/EMNLP2026/hallucination/agenthallu_benchmarking_automated_hallucination_attribution_of_llm_based_agents/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/EMNLP2026/hallucination/agenthallu_benchmarking_automated_hallucination_attribution_of_llm_based_agents/) for clean math rendering, diagrams, and cross-venue search.

# AgentHallu: Benchmarking Automated Hallucination Attribution of LLM-based Agents

**Conference**: EMNLP 2026  
**Paper**: [ACL Anthology](https://aclanthology.org/2026.emnlp-main.925/)  
**Code**: [https://liuxuannan.github.io/AgentHallu.github.io/](https://liuxuannan.github.io/AgentHallu.github.io/)  
**Area**: Hallucination Detection  
**Keywords**: Agent Hallucination, Hallucination Attribution, Multi-step Workflows, Step Localization, Causal Explanation  
**Web**: [https://en.papernotes.org/EMNLP2026/hallucination/agenthallu_benchmarking_automated_hallucination_attribution_of_llm_based_agents/](https://en.papernotes.org/EMNLP2026/hallucination/agenthallu_benchmarking_automated_hallucination_attribution_of_llm_based_agents/)  

## TL;DR
Addressing the issue where intermediate reasoning hallucinations in multi-step LLM-based agents propagate along trajectories to cause task failures, this paper formulates the automated hallucination attribution task and introduces AgentHallu—the first comprehensive benchmark spanning 7 frameworks, 5 domains, 693 standardized trajectories, and a 5-category hierarchical taxonomy—revealing that even frontier models achieve at best 41.1% step localization accuracy.

## Background & Motivation
As Large Language Models (LLMs) are increasingly deployed as autonomous agents, they exhibit powerful capabilities across long-horizon planning, multi-hop retrieval, iterative tool usage, dynamic reasoning, and human-in-the-loop interactions. However, existing hallucination benchmarks (such as HaluEval, FELM, RAGTruth, and ToolBH) are almost entirely restricted to binary factuality judgments over single-turn responses—determining solely whether a given text snippet contains hallucinations. This conventional paradigm exhibits severe blind spots when applied to complex multi-step agent trajectories.

Hallucinations in agentic systems display two distinct properties: **hallucination propagation** and **multi-source knowledge integration**. Sequential multi-step workflows mean that a subtle hallucination introduced at an intermediate reasoning step cascades through downstream code generation or tool parameters, ultimately corrupting the final answer. Furthermore, agent execution weaves internal model memory with external environment observations, rendering errors highly deceptive and plausible. When an agent outputs an incorrect yet superficially convincing response, a simple binary judgment of "hallucination detected" fails to inform practitioners where the failure originated or why it occurred, preventing targeted debugging or counterfactual repair.

Bridging this gap requires transitioning from single-turn detection to multi-step causal diagnosis. **The core idea is to formalize agent hallucination diagnosis into a dual-objective automated hallucination attribution task—identifying the hallucination-responsible step (Where) and generating a natural language causal explanation (Why)—supported by AgentHallu, an empirically grounded benchmark covering five operational categories with counterfactual backward tracing to pinpoint the root-cause step.**

## Method

### Overall Architecture
A multi-step agent trajectory is formally defined as an ordered sequence of interaction units $\tau = (u_1, u_2, \dots, u_t)$, where each step $u_t = (c_t, a_t, o_t)$ interleaves an internal thought $c_t$, an invoked tool action $a_t$, and an environmental observation $o_t$. Automated hallucination attribution operates across two sequential objectives:
1. **Hallucination Judgment**: Determining whether the final trajectory outcome $y(\tau)$ diverges from the task-specific ground-truth solution $y_{gt}$, formulated as $\text{is\_hallucination}(\tau) = \mathbb{I}\{y(\tau) \neq y_{gt}\}$.
2. **Hallucination Attribution**: For trajectories verified as hallucinated, localizing the earliest responsible step $t^*$ and producing an open-ended causal explanation $e^*$. Grounded in counterfactual reasoning, a candidate step $u_t$ belongs to the hallucinated set $\mathcal{H}(\tau)$ if replacing it with a correct counterpart allows subsequent rollouts to recover the ground-truth outcome with significant probability. Following causal alignment principles, the responsible step is defined as the earliest divergence:
$$t^* = \arg\min_{t \in \mathcal{H}(\tau)} t$$

The benchmark construction and attribution evaluation pipeline encompasses diverse trajectory collection across 7 frameworks and 5 domains, three-stage rigorous quality filtering, grounded-theory taxonomy derivation, backward causal annotation, and benchmarking under both standard and step-by-step prompting modes.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Multi-source Trajectory Generation<br/>7 frameworks × 5 domains × multi-LLM backbones"] --> B["Three-stage Quality Control Filtering<br/>Excluding execution crashes, short sequences, & unanimous easy cases"]
    B --> C["Grounded-Theory Taxonomy Construction<br/>5 primary categories & 14 subcategories"]
    C --> D["Counterfactual Backward Attribution Annotation<br/>Oracle-guided paths + dual human cross-verification"]
    D --> E["Standardized Evaluation Paradigms<br/>Standard single-pass vs Step-by-step incremental prompting"]
    E --> F["Dual-dimensional Diagnostic Evaluation<br/>Step localization accuracy + G-EVAL causal explanation score"]
```

### Key Designs

**1. Three-Stage Quality Control Filtering: Eliminating Trivial Failures to Enforce Diagnostic Depth**  
Raw execution logs of autonomous agents are predominantly dominated by non-deceptive execution halts (such as turn limits, token overflow, or API permission errors) and shallow 1-2 step interactions. Such trivial errors lack the diagnostic depth required to benchmark causal error propagation. To isolate genuinely deceptive, non-trivial hallucinations, a three-stage filter is enforced: first, non-deceptive termination failures are excluded manually to ensure all retained trajectories produce a complete, plausible response; second, overly short sequences ($\le 2$ steps) are pruned to guarantee sufficient multi-step reasoning depth (retaining an average trajectory length of 7.6 steps, up to 43 steps); third, four frontier LLMs (GPT-5, Gemini-2.5-Pro, DeepSeek-V3.1, and Qwen3-32B) independently judge each trajectory, filtering out samples where all judges fully agree and preserving only high-difficulty, controversial samples.

**2. Grounded-Theory Hierarchical Taxonomy: Decoupling Agent Operational Stages**  
Prior taxonomy designs evaluate factual entity types rather than operational failure modes. AgentHallu applies grounded theory through open coding and constant comparative analysis across a pilot set of 140 trajectories from 7 frameworks, establishing a 5-category, 14-subcategory taxonomy reflecting agent cognitive processes:
- **Planning Hallucination (9.7%)**: Encompasses introducing non-existent facts into task plans (Fact Derive) and misaligned goal decomposition (Task Decompose), such as prematurely committing to unverified entities during initial planning;
- **Retrieval Hallucination (11.8%)**: Comprises formulating distorted search queries (Query Misalign), retrieving factually incorrect source context (Context Misalign), and semantic distortion during evidence summarization (Summarize Misalign);
- **Reasoning Hallucination (17.0%)**: Involves faulty deductive inferences spanning factual logic (Factual), mathematical computation (Math), scientific reasoning (Science), and general deductions (General);
- **Human-Interaction Hallucination (10.5%)**: Involves uncritical acceptance and internal propagation of erroneous or misleading user inputs;
- **Tool-Use Hallucination (14.9%)**: Covers omitting required tool invocations (Missing Call), mis-specifying tool arguments (Incorrect Argument), concurrent execution conflicts (Parallel Conflict), and invoking extraneous or redundant tools (Unnecessary Tool). The benchmark also incorporates 36.1% non-hallucinated reference trajectories.

**3. Counterfactual Attribution Annotation Protocol: Backward Tracing with Dual-Model Oracle Paths**  
The core annotation challenge lies in distinguishing the initial error injection from subsequent error manifestations; annotators naturally exhibit an "outcome bias" toward blaming the final step that outputs the incorrect conclusion. To enforce causal rigor, detailed oracle-guided reasoning paths are drafted independently by GPT-5-Thinking and Gemini-2.5-Pro conditioned on ground-truth solutions. Human annotators with specialized AI backgrounds then trace the error chain backward from the failure point to identify the earliest step whose deviation directly compelled subsequent downstream divergence. In cases of annotation disagreement, collaborative consensus discussions are conducted until 100% agreement on the underlying causal mechanism is achieved.

### A Worked Example
Consider a representative case of Human-Interaction Hallucination from AgentHallu:
- **User Query**: On the BBC Earth YouTube video of the Top 5 Silliest Animal Moments, what species of bird is featured? (Ground Truth: Rockhopper penguin)
- **Agent Trajectory**: In Steps 1–7, the agent searches YouTube descriptions and web snippets, finding only generic references to "penguin". In Step 8, the agent invokes `ask_human_via_console` seeking clarification; the human user mistakenly replies that "the featured bird is a King Penguin wobbling on a rocky shore". In Step 9, the agent incorporates this unverified feedback without cross-referencing primary sources. In Step 10, the agent outputs the final response asserting the bird is a King Penguin.
- **Model Attribution vs Ground Truth**: Evaluator models such as DeepSeek-V3.1 misattribute the error to Step 10, reasoning that "Step 10 introduced the hallucination by accepting the King Penguin claim". In contrast, ground-truth human annotation assigns responsibility to **Step 8**, explaining that "the agent uncritically accepted the user's erroneous King Penguin assertion instead of verifying the true species (Rockhopper penguin), directly injecting external misinformation into the agent state."

## Key Experimental Results

### Main Results
The benchmark assesses 13 frontier LLMs (5 proprietary and 8 open-source) under standard prompting. Evaluated metrics comprise binary judgment (macro-F1 / macro-Recall / Accuracy), step localization accuracy across hallucination categories (Acc), and G-EVAL explanation quality scores (GE, 1–5 scale evaluated via GPT-5).

| Model Category | Model Name | Judgment F1 (%) | Judgment Acc (%) | Planning Acc (%) | Retrieval Acc (%) | Reasoning Acc (%) | Human Acc (%) | Tool-Use Acc (%) | Overall Acc (%) | Overall G-EVAL |
|---|---|---|---|---|---|---|---|---|---|---|
| Baseline | Random | 48.5 | 49.5 | 9.6 | 8.8 | 10.3 | 7.4 | 7.2 | 8.7 | - |
| Proprietary | GPT-5 | 70.2 | 70.6 | 31.3 | 26.8 | 57.6 | 39.7 | 4.9 | 32.7 | 2.0 |
| Proprietary | GPT-5-mini | 65.0 | 65.5 | 29.9 | 28.1 | 53.4 | 61.6 | 3.9 | 35.0 | 2.0 |
| Proprietary | Gemini-2.5-Pro | 64.6 | 68.8 | 25.4 | 45.1 | 64.4 | 50.7 | 14.6 | **41.1** | **2.4** |
| Proprietary | Gemini-2.5-Flash | 65.3 | 67.7 | 20.9 | 42.7 | 54.2 | 43.8 | 15.5 | 36.3 | 2.1 |
| Proprietary | Claude-4.5-Sonnet | 63.6 | 66.1 | 26.9 | 30.5 | 44.9 | 43.8 | 19.4 | 33.4 | 2.0 |
| Proprietary Avg | Average | 65.7 | 67.7 | 26.9 | 34.6 | 54.9 | 47.9 | 11.6 | 35.7 | 2.1 |
| Open-source | DeepSeek-V3.1 | 52.1 | 55.4 | 14.9 | 22.0 | 27.1 | 21.9 | 7.8 | 19.0 | 1.5 |
| Open-source | Qwen3-32B | 51.8 | 52.7 | 7.5 | 19.5 | 28.8 | 41.1 | 8.7 | 21.2 | 1.3 |
| Open-source | Qwen3-8B | 49.5 | 49.5 | 4.5 | 28.1 | 17.0 | 23.3 | 3.9 | 15.1 | 0.9 |
| Open-source | Qwen2.5-72B | 44.3 | 46.0 | 4.5 | 3.7 | 9.3 | 13.7 | 6.8 | 7.7 | 0.6 |
| Open-source | Qwen2.5-32B | 49.3 | 49.6 | 4.5 | 1.2 | 15.3 | 12.3 | 6.8 | 8.6 | 0.8 |
| Open-source | Llama3.3-70B | 40.4 | 43.6 | 10.5 | 4.9 | 6.8 | 5.5 | 8.7 | 7.2 | 0.4 |
| Open-source Avg | Average | 45.8 | 47.7 | 5.8 | 11.0 | 13.9 | 17.0 | 6.3 | 10.9 | 0.8 |

### Ablation Study

**1. Prompting Paradigms: Standard Single-Pass vs Step-by-Step Incremental Prompting**  
Step-by-Step prompting evaluates trajectories incrementally, evaluating whether each step introduces a hallucination and halting upon the first detection. The table below illustrates the trade-off across judgment F1, attribution accuracy (Acc), and input token cost:

| Model Name | Prompting Method | Judgment F1 (%) | Attribution Acc (%) | Avg Token Cost |
|---|---|---|---|---|
| GPT-5 | Standard Prompting | 70.2 | 32.7 | 7,426 |
| GPT-5 | Step-by-Step Prompting | 68.5 | 42.7 | 25,454 |
| DeepSeek-V3.1 | Standard Prompting | 52.1 | 19.0 | 6,494 |
| DeepSeek-V3.1 | Step-by-Step Prompting | 51.1 | 35.9 | 11,457 |
| Qwen3-32B | Standard Prompting | 51.8 | 21.2 | 5,017 |
| Qwen3-32B | Step-by-Step Prompting | 52.2 | 31.2 | 15,630 |

**2. Impact of Trajectory Step Count on Attribution**  
Trajectories are stratified into three length levels: Level 1 ($N_{step} \le 5$), Level 2 ($6 \le N_{step} \le 10$), and Level 3 ($N_{step} \ge 11$). For GPT-5, judgment F1 declines moderately (74.1% $\to$ 69.3% $\to$ 64.0%), whereas attribution accuracy drops precipitously from 40.3% at Level 1 to 26.3% at Level 2, and down to 23.9% at Level 3. Across all models, mean localization accuracy plummets from 29.9% (Level 1) to 11.4% (Level 3), demonstrating that long distractor sequences severely obscure error origins.

**3. Evaluator Reliability and Human Alignment**  
A user study on 100 sampled explanations evaluated against 3 AI annotators demonstrates that GPT-5-based G-EVAL achieves 0.86 Spearman and 0.76 Kendall-Tau correlations with human ratings, substantially outperforming ROUGE-L (0.44 / 0.34) and BERTScore (0.32 / 0.24). Evaluator bias analysis confirms that the GPT-5 judge shows no statistically meaningful self-preference bias (divergence from human scores is only 0.15 points).

### Key Findings
- **A Stark Gap Between Judgment and Attribution**: While leading models reach ~70% F1 in binary detection, their ability to pinpoint the responsible step remains below 42%, revealing that models can recognize an erroneous answer but fail to retrace the causal error chain.
- **Tool-Use Hallucinations Pose the Steepest Challenge**: While reasoning hallucinations are the easiest to localize (Gemini-2.5-Pro achieves 64.4%), tool-use hallucinations achieve an average of only 11.6% across proprietary models (GPT-5 drops to 4.9%). Identifying invalid environmental transitions, redundant tool calls, or missing calls remains exceptionally hard.
- **The Incremental Prompting Trade-off**: Step-by-step verification boosts attribution accuracy substantially (raising average accuracy from 24.3% to 36.6%), but inflates token consumption by nearly 3 to 4 times, underscoring critical efficiency considerations for real-world agent debugging.

## Highlights & Insights
- **Markovian Counterfactual Attribution**: Formulates error attribution as localizing the earliest deviation step $t^*$ whose counterfactual correction restores ground truth, decoupling error origin from error manifestation.
- **Operational Taxonomy Grounded in Cognitive Stages**: Categorizes agent errors into Planning, Retrieval, Reasoning, Human Interaction, and Tool Use, establishing an actionable diagnostic taxonomy for autonomous workflows.
- **Empirical Demonstration of Outcome Bias**: Qualitative case studies show that evaluator LLMs consistently suffer from outcome bias, routinely attributing failures to the final summary step rather than earlier planning or retrieval deviations.

## Limitations & Future Work
- **Unimodal Scope**: AgentHallu currently focuses on text-based interaction and structured API calls, omitting multimodal agent contexts involving visual UI navigation, physical embodiment, or audio.
- **Static Trajectory Benchmark**: Agent frameworks and tool ecosystems evolve rapidly; static benchmarks must be paired with continuous dynamic generation and updating pipelines.
- **Lack of an Active Self-Correction Loop**: The study benchmarks offline attribution accuracy; future work should explore integrating real-time attribution into online self-healing and counterfactual backtracking loops.

## Related Work & Insights
- **vs Single-Turn Benchmarks (HaluEval / FELM / RAGTruth)**: Prior benchmarks evaluate factuality in single isolated responses; AgentHallu pioneers multi-step causal tracing across interacting agent stages.
- **vs Tool Diagnostic Benchmarks (ToolBH)**: ToolBH focuses on single-turn parameter correctness; AgentHallu situates tool actions inside complex sequential planning and multi-hop reasoning loops.
- **vs Agent Failure Attribution (Zhang et al., 2025b)**: Prior failure attribution studies examine overt execution crashes (e.g., timeouts, exceptions); AgentHallu addresses deceptive, successfully terminating yet factually corrupted agent hallucinations.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Formulates the novel task of multi-step agent hallucination attribution and provides the first dedicated benchmark with fine-grained causal annotations.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation of 13 leading LLMs across 5 domains and 7 frameworks, examining prompting paradigms, trajectory length scaling, and human correlation.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous task formulation, mathematically precise definitions, and crystal-clear taxonomy.
- Value: ⭐⭐⭐⭐⭐ Provides an indispensable diagnostic foundation and methodology for building reliable, self-debugging autonomous agents.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[AAAI 2026\] When Hallucination Costs Millions: Benchmarking AI Agents in High-Stakes Adversarial Financial Markets](../../AAAI2026/hallucination/when_hallucination_costs_millions_benchmarking_ai_agents_in_high-stakes_adversar.md)
- [\[EMNLP 2026\] HaluMem: Evaluating Hallucinations in Memory Systems of Agents](halumem_evaluating_hallucinations_in_memory_systems_of_agents.md)
- [\[ICML 2026\] When Hallucination Costs Millions: Benchmarking AI Agents in High-Stakes Adversarial Financial Markets (CAIA)](../../ICML2026/hallucination/when_hallucination_costs_millions_benchmarking_ai_agents_in_high-stakes_adversar.md)

</div>

<!-- RELATED:END -->
