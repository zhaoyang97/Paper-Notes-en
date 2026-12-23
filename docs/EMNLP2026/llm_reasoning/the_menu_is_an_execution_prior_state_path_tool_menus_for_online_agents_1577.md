---
title: >-
  [Paper Note] The Menu Is an Execution Prior: State-Path Tool Menus for Online Agents
description: >-
  [EMNLP 2026][LLM Reasoning][Tool Use] State-Path Tool Menu formulates the bounded tool menu as an execution prior over state paths, modeling state compatibility, role completeness, and producer-before-consumer topology to raise ToolBench online success from 0.737 to 0.898 without modifying the agent or call budget.
tags:
  - "EMNLP 2026"
  - "LLM Reasoning"
  - "Tool Learning"
  - "State Path"
  - "Tool Menu Construction"
  - "Execution Prior"
  - "Online Agents"
date: 2026-11-10
content_hash: 3fd4ca69de05ec1b
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/EMNLP2026/llm_reasoning/the_menu_is_an_execution_prior_state_path_tool_menus_for_online_agents_1577/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/EMNLP2026/llm_reasoning/the_menu_is_an_execution_prior_state_path_tool_menus_for_online_agents_1577/) for clean math rendering, diagrams, and cross-venue search.

# The Menu Is an Execution Prior: State-Path Tool Menus for Online Agents

**Conference**: EMNLP 2026  
**Paper**: [ACL Anthology](https://aclanthology.org/2026.emnlp-main.1577/)  
**Code**: [https://github.com/Met2348/State-Path](https://github.com/Met2348/State-Path)  
**Area**: LLM Reasoning  
**Keywords**: Tool Learning, State Path, Tool Menu Construction, Execution Prior, Online Agents  
**Web**: [https://en.papernotes.org/EMNLP2026/llm_reasoning/the_menu_is_an_execution_prior_state_path_tool_menus_for_online_agents_1577/](https://en.papernotes.org/EMNLP2026/llm_reasoning/the_menu_is_an_execution_prior_state_path_tool_menus_for_online_agents_1577/)  

## TL;DR
Addressing the failure of relevance-based tool retrieval to supply prerequisite tools or place them before their consumers, State-Path Tool Menu treats the bounded pre-execution menu as an execution prior over state paths, jointly selecting complementary path roles and enforcing producer-first topological ordering to boost online task success on ToolBench from 0.737 to 0.898 with the agent and budget held constant.

## Background & Motivation
Large language model agents solve complex multi-step tasks by translating user instructions into sequences of external tool calls. When facing real-world software tool libraries containing tens of thousands of API interfaces—such as ToolBench with over 16,000 tools—context window limits and token processing costs prohibit exposing the full registry to the agent at every interaction step. Practical agent architectures therefore construct a tool menu: a compact, ordered candidate subset (typically 32 tools) retrieved and displayed to the agent prior to execution. Existing menu constructors almost universally score and rank individual candidate tools based on direct lexical or semantic query-to-tool document relevance.

However, multi-step agent tasks inherently require not only the destination action that computes or returns the final answer, but also an executable chain of upstream "bridge tools" that produce the intermediate inputs required by subsequent calls. Because these quiet intermediate producers often share little or no lexical overlap with the initial user prompt, relevance-based retrieval suffers from two critical, structural modes of failure. First, coverage failure occurs when the retriever surfaces the final consumer tool matching the request keywords but omits the prerequisite bridge tools entirely. Second, order failure occurs when all required tools happen to be present in the candidate set, but the consumer tool is displayed ahead of its producers; due to positional attention biases, the agent attempts to invoke the unprepared consumer on step one, triggering an immediate execution crash.

While dynamic planning approaches attempt to interleave adaptive retrieval with online execution, they introduce prohibitive multi-round latency and token overhead, while remaining brittle to early-step missteps that derail the agent trajectory. **Core idea: treat the pre-execution tool menu as an execution prior over state paths, jointly modeling observable state reachability, input-output schema flow, and recurring trajectory transitions to guarantee both role completeness and an executable producer-before-consumer topological prefix.**

## Method

### Overall Architecture
The State-Path Tool Menu framework operates in a one-pass construction setup before online execution commences. Given a tool library $\mathcal{T} = \{u_1, \dots, u_N\}$, user query $q$, and initial observable state $s_0(q)$ representing visible fields $F_0(q)$, the constructor outputs an ordered menu $\pi(q) = (u_{\pi_1}, \dots, u_{\pi_K})$ of size $K=32$. The online execution agent (a frozen Qwen2.5-72B-AWQ model under an 8-call budget) receives this single menu once and runs its standard loop with unchanged execution wrappers.

The architecture consists of three decoupled, synergistic components:
1. **State-Path Encoder**: Constructs relation-aware tool representations by integrating pre-execution state compatibility, schema-driven input/output parameter flow, and historical transition priors into a graph-enhanced Transformer;
2. **State-Path Retriever**: Expands high-confidence semantic anchors into a 128-tool candidate frontier and executes marginal coverage greedy decoding across four path roles (Entry, Bridge, Target, Terminal) to select a complementary 32-tool set $C_K$;
3. **State-Path Reranker**: Performs prefix state simulation and topological reordering over the selected 32 tools to construct an executable prefix of length $L=8$, ensuring producers strictly precede consumers.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["User Request q<br/>Observable State s0(q)"] --> B["State-Path Encoder<br/>Relation-aware Transformer + Path Priors"]
    B --> C["State-Path Retriever<br/>Multi-role Marginal Coverage on 32 Tools"]
    C --> D["State-Path Reranker<br/>Prefix State Simulation + Producer-First Ordering"]
    D --> E["Ordered Tool Menu (K=32)<br/>Executable Prefix (L=8)"]
    E --> F["Frozen Online Agent<br/>Qwen2.5-72B-AWQ (8-call budget)"]
    F --> G["Execution Trajectory & Evaluation (ToolEval)"]
```

### Key Designs

**1. State-Path Encoder: Directional Schema and Prior Bias Modeling**

To distinguish between a tool that is merely semantically relevant and one that is immediately executable, the encoder incorporates three fundamental directional signals into candidate representations. First, state compatibility $\chi_i$ quantifies what fraction of tool $u_i$'s required inputs $I_i$ is already covered by the visible fields $F_0(q)$ of the request:
$$\chi_i = \frac{|I_i \cap F_0(q)| + \mathbb{I}[I_i = \emptyset]}{\max\{1, |I_i|\}}$$
Tools with $\chi_i = 1$ can be executed immediately without prior dependencies. Second, schema flow $\kappa_{ij}$ computes the degree to which the outputs $O_i$ of tool $u_i$ satisfy the required inputs $I_j$ of tool $u_j$: $\kappa_{ij} = \frac{|O_i \cap I_j|}{\max\{1, |I_j|\}}$. Third, the transition prior $\rho(i, j) = \log \frac{c(i \prec j) + 1}{c(j \prec i) + 1}$ records pairwise precedence statistics mined from offline successful trajectories $\mathcal{M}$. These signals form node features in a relation-aware Transformer, where discrete pairwise relation types (forward dependency, reverse dependency, shared family, shared service, or neutral) are injected into multi-head attention via learned scalar biases $\beta(r_{ij})$. This equips each candidate representation with both local operational feasibility and global sequence context.

**2. State-Path Retriever: Role Completeness via Marginal Coverage Decoding**

Conventional top-$K$ retrievers often saturate bounded menus with redundant, interchangeable terminal tools while dropping the non-obvious intermediate producers. The retriever addresses this by first expanding top semantic anchors (encoded via frozen BGE-large-en-v1.5) with their trajectory graph neighbors into a 128-tool candidate frontier $U_q$. It then decodes 32 tools via greedy submodular marginal selection. At each step, a candidate tool $u_i$ is evaluated by:
$$s^R_i = M_i + \lambda C_i - \eta D_i$$
where $M_i$ is the path membership probability, and the coverage term $C_i$ combines slot gain $G^{\text{slot}}_i$ (rewards tools covering unfilled roles among Entry, Bridge, Target, and Terminal) and missing-field production gain $G^{\text{field}}_i$ (rewards tools generating parameters required by the frontier but absent in $s_0$). The diversity term $D_i$ penalizes maximum representation similarity against already chosen candidates. Once an entry tool is selected, this marginal dynamic immediately upweights bridge tools that produce the remaining required fields over redundant terminal variations.

**3. State-Path Reranker: Prefix State Tracking and Topological Ordering**

Having all necessary tools within the 32 slots is insufficient if an agent encounters a consumer first. The reranker receives the 32 chosen tools and specifically optimizes the leading prefix of length $L=8$, which corresponds to the agent's 8-step execution budget. For position $r$, each candidate tool is scored by combining its entry score $e_i$ (active only at $r=1$), slot assignment probability $\phi_{i,r}$, net precedence support against prior tools, and an explicit prefix state fit term $P_i(s_{r-1})$. The prefix state $s_{r-1}$ dynamically accumulates all output fields yielded by tools placed at preceding positions $1 \dots r-1$. Any candidate lacking necessary inputs at state $s_{r-1}$ receives a severe penalty. This ensures that the leading 8 positions form a strictly executable "entry $\to$ bridges $\to$ target $\to$ terminal" sequence, while the remaining 24 tools follow in retriever order as backups.

### A Worked Example
Consider the illustrative task: "Send receipt for order 17":
1. **Initial State**: $F_0(q) = \{\text{order\_id}\}$. Missing fields needed to fulfill the request include $\text{receipt\_id}$ and $\text{customer\_email}$;
2. **Relevance Baseline Failure**: Traditional dense retrieval places `SendReceipt` at rank 1 due to high query keyword overlap. Because neither receipt content nor email address exists, the agent invokes `SendReceipt`, fails with missing argument errors, and exhausts its budget;
3. **State-Path Solution**:
    - The encoder computes $\chi_{\text{LookupOrder}} = 1.0$ because its input is solely $\text{order\_id}$, identifying it as the unique valid entry tool;
    - Schema flow identifies `CreateReceipt` and `GetCustomerEmail` as the dual producers that bridge `order_id` to the input fields required by `SendReceipt`;
    - The retriever preserves these bridges via missing-field coverage gain; the reranker dynamically tracks field accumulation to output the prefix:
     `1. LookupOrder` $\to$ `2. CreateReceipt` $\to$ `3. GetCustomerEmail` $\to$ `4. SendReceipt`;
4. **Execution Outcome**: The agent executes the prefix without encountering uninstantiated parameter exceptions, successfully completing the multi-step transaction in 4 steps.

### Loss & Training
The neural components are trained purely on offline successful execution trajectories without access to test task targets:
- **Retriever Objective**: Combines binary cross-entropy for route membership $\mathcal{L}_{\text{member}}$, categorical cross-entropy for role slots $\mathcal{L}_{\text{slot}}$, and pairwise ranking loss using AdamW (learning rate $8 \times 10^{-4}$ for 2 epochs);
- **Reranker Objective**: Jointly optimizes entry, slot, precedence, membership, and path executability:
  $$\mathcal{L}_O = \lambda_{\text{entry}}\mathcal{L}_{\text{entry}} + \lambda_{\text{slot}}\mathcal{L}_{\text{slot}} + \lambda_{\text{prec}}\mathcal{L}_{\text{prec}} + \lambda_{\text{member}}\mathcal{L}_{\text{member}} + \lambda_{\text{path}}\mathcal{L}_{\text{path}}$$
  Both models are exceptionally compact (0.416M parameters for the retriever and 0.449M for the reranker). On a single NVIDIA B200 GPU, the combined two-pass neural inference takes approximately 6 ms, while end-to-end per-request menu construction (including symbolic feature extraction and constrained decoding) finishes with a P95 latency under 0.56 seconds.

## Key Experimental Results

### Main Results
Evaluations were conducted on 304 executable tasks from the official ToolBench test split. All methods supplied a 32-tool menu to an identical, frozen Qwen2.5-72B-AWQ execution agent evaluated by official ToolEval binary success criteria. In addition, four diverse benchmarks testing different dimensions of route execution (AppWorld, TRAJECT-Bench, UniToolCall, ToolHop) were evaluated.

| Menu Constructor | ToolBench Success (32 tools) | AppWorld Next Tool Hit | TRAJECT-Bench Full Chain | UniToolCall Ordered Prefix | ToolHop First Action Acc |
|---|---|---|---|---|---|
| ToolBench Official | 0.737 | – | – | – | – |
| COLT | 0.582 | 0.190 | 0.230 | 0.215 | 0.238 |
| ToolRet | 0.632 | 0.114 | 0.188 | 0.134 | 0.196 |
| Tool-REX Family | 0.661 | 0.180 | 0.350 | 0.262 | 0.597 |
| SkillRouter | 0.707 | 0.123 | 0.167 | 0.169 | 0.467 |
| ToolGen | 0.730 | 0.049 | 0.708 | 0.215 | 0.265 |
| **State-Path (Ours)** | **0.898** | **0.465** | **0.732** | **0.635** | **0.683** |

On ToolBench, State-Path solves 273 of the 304 tasks (compared to 224 for the official menu), representing an absolute gain of +16.1 percentage points. Across the 51 tasks where the two menus disagreed, State-Path won 50 and lost only 1. In a breakdown of the 50 newly recovered successes, 27 (54%) failed under the official baseline due to incomplete tool chains, and 11 (22%) failed due to a missing or late entry tool.

### Ablation Study
The ablation isolates the impact of candidate selection versus topological ordering within the 32-tool menu budget.

| Menu Variant | Candidate Coverage | Displayed Order | ToolBench Success | Chain@32 Coverage | Entry in Top 5 |
|---|---|---|---|---|---|
| Official Menu | Official retrieval | Released order | 0.737 | 0.510 | 0.539 |
| Official Tools + Path Order | Official retrieval | Learned path order | 0.773 | 0.510 | 0.648 |
| Single-Template Path Menu | Fixed path template | Template order | 0.773 | 0.562 | 0.589 |
| **State-Path Tool Menu** | **Learned path coverage** | **Learned path order** | **0.898** | **0.704** | **0.658** |

Analyzing chain length shows that on short tasks (3–4 tools), State-Path improves full-chain coverage by 7.2 points over the official baseline. On complex tasks requiring 7 or more tools, the official baseline's coverage collapses to 18.8%, whereas State-Path retains 45.0% coverage (+26.2 point margin). Notably, State-Path's 32-tool menu achieves higher complete-chain coverage (0.704) than the official list provides with 128 tools (0.691).

### Key Findings
- **Ordering is impactful, but coverage unlocks the ceiling**: Reordering the official 32 candidates using the learned path order improves success from 0.737 to 0.773 (+3.6 points). However, achieving the jump to 0.898 requires joint path-role coverage to pull in missing bridge tools.
- **Robustness across evaluators and executor families**: Tested against three independent evaluators (GPT-3.5-turbo-16k, GPT-4o-mini, and strict GPT-5.5), State-Path consistently maintains the top rank. Across diverse execution model families, State-Path yields consistent paired gains: +16.1 on Qwen2.5-72B-AWQ, +12.8 on Mistral-7B, and +6.9 on Gemma-4-31B.
- **Zero-shot cross-library transfer**: Relation prior weights learned on ToolBench transfer directly to 2,000 hard TRAJECT-Bench tasks without target-library fine-tuning, outperforming native semantic retrieval by +2.2 points in first-tool coverage.

## Highlights & Insights
- **Conceptual Paradigm Shift**: Rather than framing execution failure as an agent reasoning deficiency to be cured with larger LLMs or expensive tree search, the paper demonstrates that the tool menu itself is an execution prior whose composition and order directly dictate downstream agent behavior.
- **Extreme Efficiency**: The neural routing models add negligible runtime (<6 ms inference, <1M parameters) and keep the agent loop and budget completely untouched, offering an immediate drop-in replacement for production agent gateways.
- **Value of Structured Schemas**: Experimental analysis shows that structured input/output field definitions provide far more informative signals for dependency link prediction (edge accuracy 0.676) than verbose unstructured documentation alone (0.628).

## Limitations & Future Work
- **Single Static Pre-Execution Decision**: The 32-tool menu is fixed before step one; unexpected runtime environment errors, branch variations, or unanticipated failure modes cannot trigger on-the-fly candidate additions during the run.
- **Dependency on Schema Quality**: The framework assumes API tools expose structured, relatively clean parameter declarations. In poorly documented or schema-free legacy API ecosystems, schema flow signals may degrade.

## Related Work & Insights
- **vs ToolBench Official / ToolRet / Tool-REX**: While existing retrieval methods focus on query-document lexical matching or semantic expansion, they disregard dependency topology. State-Path shifts the retrieval unit from isolated tools to a connected state path.
- **vs ToolGen / SkillRouter**: Generation and routing methods select sets of tools without enforcing strict causal order. State-Path introduces dynamic prefix state simulation to ensure an executable producer-before-consumer sequence.
- **vs AutoTool / Dynamic Dependency Retrieval / ToolTree**: Online dependency planners re-query models or expand search trees at every execution step, incurring massive token costs and latency. State-Path demonstrates that a strong pre-execution prior can match or outperform dynamic planning while preserving zero online overhead.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Formulates tool menus as execution priors; proposes state-path modeling combining multi-role coverage and topological prefix reordering.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive testing across 5 major benchmarks, 3 independent evaluators, 3 executor families, and zero-shot cross-library transfer.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous formal definitions, crystal-clear motivation, and highly informative diagrams and tables.
- Value: ⭐⭐⭐⭐⭐ Outstanding practical utility for real-world agent deployments; highly efficient, drop-in compatible, and deeply insightful.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[EMNLP 2026\] Polished but Unresolved: Identifying Late-Stage Pressure States in Long-Horizon Tool-Use Agents](polished_but_unresolved_identifying_late_stage_pressure_states_in.md)

</div>

<!-- RELATED:END -->
