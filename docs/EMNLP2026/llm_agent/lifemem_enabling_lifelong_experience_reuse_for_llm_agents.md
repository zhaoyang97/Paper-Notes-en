---
title: >-
  [Paper Note] LifeMem: Enabling Lifelong Experience Reuse for LLM Agents
description: >-
  [EMNLP 2026][LLM Agent][lifelong learning] LifeMem introduces a lifelong learning framework for LLM agents across heterogeneous environments, which partitions interaction trajectories into structured workflow clusters via directional statistics, distills environment-invariant skills, and employs a dual-tier retrieval mechanism to mitigate catastrophic forgetting and achieve superior zero-shot cross-task transfer.
tags:
  - "EMNLP 2026"
  - "LLM Agent"
  - "lifelong learning"
  - "experience reuse"
  - "workflow clustering"
  - "skill distillation"
content_hash: a4635268bc011df6
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/EMNLP2026/llm_agent/lifemem_enabling_lifelong_experience_reuse_for_llm_agents/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/EMNLP2026/llm_agent/lifemem_enabling_lifelong_experience_reuse_for_llm_agents/) for clean math rendering, diagrams, and cross-venue search.

# LifeMem: Enabling Lifelong Experience Reuse for LLM Agents

**Conference**: EMNLP 2026  
**Paper**: [ACL Anthology](https://aclanthology.org/2026.emnlp-main.1024/)  
**Code**: [https://github.com/BITHLP/LifeMem](https://github.com/BITHLP/LifeMem)  
**Area**: LLM Agent  
**Keywords**: LLM agent, lifelong learning, experience reuse, workflow clustering, skill distillation  
**Web**: [https://en.papernotes.org/EMNLP2026/llm_agent/lifemem_enabling_lifelong_experience_reuse_for_llm_agents/](https://en.papernotes.org/EMNLP2026/llm_agent/lifemem_enabling_lifelong_experience_reuse_for_llm_agents/)  

## TL;DR
LifeMem introduces a lifelong learning framework for LLM agents across heterogeneous environments, which partitions interaction trajectories into structured workflow clusters via directional statistics, distills environment-invariant skills, and employs a dual-tier retrieval mechanism to mitigate catastrophic forgetting and achieve superior zero-shot cross-task transfer.

## Background & Motivation
Building autonomous agents powered by large language models (LLMs) requires continuous adaptation and effective reuse of past experiences across diverse and evolving environments—spanning embodied action, tool utilization, web browsing, web search, and data analysis. However, in lifelong learning across heterogeneous environments, incoming task streams originate from domains with fundamentally distinct observation semantics and action spaces. Under this non-stationary setting, current memory-based agent architectures face severe bottlenecks: updating internal model parameters through parameter-efficient fine-tuning is computationally prohibitive and prone to catastrophic forgetting, while relying on external vector memory pools creates critical cross-environment interference.

The core tension stems from the **mismatch between raw experience granularity and heterogeneous action spaces**. On one hand, trajectory-only retrieval mechanisms (e.g., Synapse) depend exclusively on raw trajectory exemplars; when faced with unseen environments with incompatible action primitives, raw trajectories cannot bridge the domain gap. Furthermore, as the experience database swells over time, semantic confusion leads to the misretrieval of irrelevant trajectories from disparate environments, causing severe negative transfer and catastrophic forgetting of earlier environments. On the other hand, generic trajectory abstraction approaches (e.g., ExpeL, AutoSkill) attempt to distill high-level rules directly over an unorganized global memory pool. In doing so, heterogeneous and noisy trajectories from different tasks pollute the abstraction process, yielding coarse, noisy, and ungrounded rules that degrade agent planning.

This paper's key angle of attack is that while heterogeneous environments feature distinct low-level action spaces and surface goal descriptions, they share fundamental, recurring problem-solving workflows (e.g., environment exploration before state manipulation, identity and prerequisite verification prior to commitment, iterative refinement upon execution failure). Therefore, an agent's memory should not be treated as an unstructured pool; instead, trajectories must be structured into modular workflow clusters before abstracting high-level guidance. **Core idea: organize lifelong agent memory through functional workflow clustering and directional-statistics-based adaptive splitting, distill environment-invariant skills locally within pure clusters, and activate both environment-aligned raw exemplars and high-level abstract skills during inference to simultaneously preserve execution grounding and enable cross-domain transfer.**

## Method

### Overall Architecture
LifeMem models agent memory as an evolving, hierarchical repository that is initialized, incrementally updated as new experiences arrive, and queried at test time. The system takes task interaction trajectories from streaming environments as input and produces robust multi-step actions for target tasks. The framework operates through three core stages:
1. **Memory Initialization**: Given an initial pool of interaction trajectories, an LLM groups them into distinct workflow clusters based on underlying behavioral patterns and synthesizes a concise description for each cluster.
2. **Memory Evolution**: For each incoming trajectory, the system evaluates its functional alignment against candidate clusters retrieved from memory—either absorbing it into an existing cluster and updating the cluster summary, or initializing a new workflow cluster. To prevent clusters from becoming bloated and heterogeneous as experience accumulates, a directional statistics metric (Mean Resultant Length) monitors behavioral dispersion, adaptively splitting overly diverse clusters into granular sub-clusters, from which concise environment-invariant skills are distilled.
3. **Inference with Memory**: When tackling a target task, LifeMem executes a dual-tier activation mechanism: it retrieves top-$k$ raw trajectory exemplars constrained to the same environment to ground the action syntax, while simultaneously activating the generalized environment-invariant skills associated with their workflow clusters to guide macro-level reasoning.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input: Multi-Environment Trajectory Stream<br/>(AlfWorld, APIBank, ToolQA, etc.)"] --> B["Stage 1: Incremental Workflow Clustering<br/>Functional alignment + MRL-based adaptive splitting"]
    B --> C["Stage 2: Local Skill Distillation<br/>Extract 3-5 environment-invariant rules per cluster"]
    C --> D["Hierarchical Memory Store: H = {(c_i, s_i)}<br/>(Structured clusters paired with distilled skills)"]
    D --> E["Stage 3: Dual-Tier Memory Inference<br/>Env-aligned raw exemplars + abstract workflow skills"]
    E --> F["Output: Grounded Agent Actions & Lifelong Adaptation"]
```

### Key Designs

**1. Functional Workflow Clustering: Avoiding Surface Semantic Distraction**

Conventional retrieval systems index trajectories purely based on embedding similarities of task instructions, which often groups superficial linguistic matches while separating tasks that share identical underlying decision logic. LifeMem organizes memory explicitly around functional workflows. When a new trajectory $\xi$ is collected, the retriever identifies top-$k$ relevant trajectories and their corresponding clusters $C_\xi$. A lightweight language model (GPT-5-mini) analyzes the operational steps and reasoning dependencies within $\xi$ against the candidate clusters:
- **Incremental Addition (ADD)**: If $\xi$ aligns with the core functional patterns of an existing cluster $c \in C_\xi$, it is integrated into $c$, and the cluster summary $d_c$ is updated;
- **Cluster Initialization (NEW)**: If $\xi$ exhibits distinct operational logic representing an unencountered workflow, a new cluster is instantiated. This functional alignment isolates divergent behaviors at the structural level.

**2. Adaptive Cluster Splitting via Directional Statistics: Preserving Workflow Purity**

As lifelong learning progresses, an active cluster continuously absorbs new trajectories, risking behavioral dilution and excessive heterogeneity. To establish a mathematically grounded threshold for when a cluster should split, LifeMem incorporates the Mean Resultant Length (MRL) from directional statistics.

For a cluster $c$ containing $n$ trajectories, each trajectory's embedding representation is normalized to a unit sphere vector $x_i$ where $\|x_i\| = 1$. The directional concentration $R$ is defined as:
$$R = \frac{1}{n} \left\| \sum_{i=1}^n x_i \right\|$$
The metric $R \in [0, 1]$ directly quantifies structural homogeneity on the unit hypersphere: $R \to 1$ reflects high behavioral alignment and redundancy (e.g., repetitive execution traces), whereas lower $R$ signifies behavioral divergence. LifeMem triggers cluster partitioning if and only if both the volume limit and diversity constraint are met: $n > L$ and $R < \tau_{\mathrm{mrl}}$ (with defaults $L = 50, \tau_{\mathrm{mrl}} = 0.95$). When triggered, a powerful model (GPT-4.1) dissolves the bloated cluster and reallocates its trajectories into 3–6 finer-grained, highly pure sub-clusters, preventing both over-fragmentation and semantic blur.

**3. Local Environment-Invariant Skill Distillation: Decoupling Strategy from Action Space**

Storing experiences purely as concrete trajectories prevents cross-domain reuse because low-level commands (e.g., specific API formats, environment-bound commands like `move OBJ to RECEP` vs. SQL statements) cannot execute in mismatched environments. Rather than performing noisy global abstraction across the entire memory bank, LifeMem performs local skill distillation independently within each purified workflow cluster $c_i \in C$:
$$s_i = f(c_i)$$
Prompted by an LLM $f(\cdot)$, this process synthesizes 3 to 5 concise, actionable rules capturing macro-level dependencies, parameter verification routines, prerequisite checks, and error recovery strategies (e.g., "always verify user credentials before modifying state", "conduct a broad environment sweep before targeted manipulation"). Decoupled from environment-specific syntax, these abstract skills form the basis for robust cross-environment transfer.

**4. Dual-Tier Inference Mechanism: Balancing Precise Grounding and High-Level Transfer**

When the agent receives a target task $T = \langle E, o_0, g \rangle$, relying solely on abstract skills leaves the model vulnerable to syntactical hallucination due to lack of environment-specific formatting, while relying solely on raw trajectories causes domain confusion. LifeMem resolves this with a dual-tier activation scheme:
- **Environment-Aligned Exemplars**: The retriever queries the historical trajectory store restricted to the current environment $E$, retrieving the top-$k$ most similar trajectories $\{\xi_0, \dots, \xi_{k-1}\}$ to provide explicit syntax and action primitives;
- **Abstracted Skill Activation**: The system identifies the workflow clusters $C_\xi$ linked to the retrieved exemplars and activates their associated environment-invariant rules $S_\xi = \{s_i \mid c_i \in C_\xi\}$.
The agent policy $P_\theta(g, M_{\mathrm{act}}, o)$ conditions its step-by-step actions on the joint context $M_{\mathrm{act}} = (\{\xi_j\}_{j=0}^{k-1}, S_\xi)$, effectively combining macro-level strategic guidance with micro-level execution constraints.

### A Worked Example
Consider an agent deployed across varied domains encountering an unfamiliar after-sales return handling request:
1. **Memory Retrieval**: Given the task prompt, the retriever queries the environment repository and identifies nearest historical customer service query rollouts to provide valid tool calling syntax.
2. **Skill Activation**: The workflow clusters corresponding to these rollouts ("order verification and state modification") are identified. The system activates the distilled rules: *"Rule 1: Always verify user identity and check current order lifecycle status before invoking mutation operations; Rule 2: If inventory or state validation fails, prompt for missing parameters rather than aborting."*
3. **Execution**: Conditioned on both the exact API syntax from the raw exemplars and the defensive ordering logic from the abstract skills, the agent sequentially issues verification calls `VerifyUser(...)` and `GetOrderStatus(...)` before invoking the refund endpoint, preventing invalid state modification and executing the multi-step workflow without failure.

## Key Experimental Results

### Main Results
LifeMem was evaluated across 5 agent scenarios spanning 10 representative environments (AlfWorld, ScienceWorld, APIBank, $\tau$-bench, HotpotQA, Webshop, LifelongAgentBench, ToolQA, Miniwob++, Mind2web) comprising 12,489 training instances and 1,230 test instances. Experiments evaluated GPT-4o-mini, Deepseek-v3.2-exp, and Qwen3-32b using Overall Performance (OP, the average score across all tasks after lifelong learning) and Backward Transfer (BwT, measuring performance change on earlier tasks caused by subsequent learning).

| Backbone Model | Task Domain | ReAct | Synapse | ExpeL | AutoSkill | LifeMem (Ours) | LifeMem Backward Transfer (BwT) |
|---|---|---|---|---|---|---|---|
| **GPT-4o-mini** | Embodied Action | 10.62 | 40.02 | 44.09 | 12.36 | **45.65** | +14.84% (Synapse: -3.85%) |
| | Tool Utilization | 35.18 | 30.93 | 36.87 | 34.40 | **37.93** | +0.42% (Synapse: -11.33%) |
| | Web Search | 32.50 | 31.50 | 33.50 | 29.50 | **39.50** | +6.91% (Synapse: -9.89%) |
| | Data Analysis | **73.53** | 68.75 | 65.00 | 45.00 | 68.75 | -1.79% (Synapse: -3.51%) |
| | Web Browsing | 14.73 | 39.49 | 41.37 | **50.72** | 41.15 | +2.77% (Synapse: -2.70%) |
| | **Average (All Tasks)** | 28.84 | 39.18 | 41.85 | 33.22 | **44.13** *(+5.45% rel.)* | **+5.66%** *(Baselines negative or severe forgetting)* |
| **Deepseek-v3.2-exp** | **Average (All Tasks)** | 41.14 | 46.38 | 43.85 | 40.62 | **48.02** *(+3.54% rel.)* | **+3.11%** (Synapse: -0.60%) |
| **Qwen3-32b** | **Average (All Tasks)** | 33.98 | 41.96 | 43.29 | 35.79 | **46.52** *(+7.46% rel.)* | **+6.68%** (Synapse: -2.24%) |

### Ablation Study

**1. Component-Wise Ablation (GPT-4o-mini Backbone)**

| Configuration | Overall Performance (OP) | Drop vs Full | Note |
|---|---|---|---|
| ReAct (No memory baseline) | 28.84 | -15.29 | Zero lifelong memory, purely in-context step reasoning |
| +trajs only (Environment-aligned raw exemplars) | 42.84 | -1.29 | Grounding without abstract macro-guidance |
| +skills only (Distilled by GPT-4o-mini) | 36.16 | -7.97 | High-level rules without concrete syntax exemplars |
| +skills only (Distilled by GPT-4.1) | 37.61 | -6.52 | Stronger distillation model helps, but action syntax lacks grounding |
| +trajs + skills (Distilled by GPT-4o-mini) | 43.18 | -0.95 | Fully lightweight self-distillation still yields large gains |
| **+trajs + skills (Distilled by GPT-4.1, Full LifeMem)** | **44.13** | **Optimal** | Synergistic combination of grounded exemplars and clean skills |

**2. Zero-Shot Cross-Task Experience Transfer**
Evaluated on unseen task formulations (FEVER fact verification, sharing HotpotQA's Wikipedia environment) and unseen domains ($\tau$-bench airline service, where only retail experience was seen during training):

| Evaluation Benchmark | Method | GPT-4o-mini Success Rate | Deepseek-v3.2-exp Success Rate |
|---|---|---|---|
| **FEVER** (Unseen formulation) | ReAct (No memory) | 0.40 | 0.39 |
| | Synapse (Trajectory retrieval) | 0.38 *(Negative transfer)* | 0.43 |
| | ExpeL (Trial-and-error reflection) | 0.41 | 0.32 *(Negative transfer)* |
| | AutoSkill (Global skills) | 0.49 | 0.36 |
| | **LifeMem (Full)** | **0.49** (+22.5%) | **0.46** (+17.9%) |
| | LifeMem (w/o trajs, skills only) | 0.47 (+17.5%) | 0.43 (+10.3%) |
| **$\tau$-bench airline** (Unseen domain) | ReAct (No memory) | 0.32 | 0.38 |
| | Synapse (Trajectory retrieval) | 0.26 *(Severe negative transfer)* | 0.40 |
| | ExpeL (Trial-and-error reflection) | 0.26 *(Severe negative transfer)* | 0.42 |
| | AutoSkill (Global skills) | 0.34 | 0.36 |
| | **LifeMem (Full)** | **0.38** (+18.8%) | **0.44** (+15.8%) |
| | LifeMem (w/o trajs, skills only) | **0.38** (+18.8%) | 0.42 (+10.5%) |

### Key Findings
- **Positive Backward Transfer Overcoming Catastrophic Forgetting**: In baseline methods (Synapse and AutoSkill), BwT values were predominantly negative (Synapse avg BwT: -7.04%; AutoSkill avg BwT: -8.54%, dropping by -66.65% on AlfWorld due to memory interference). By contrast, LifeMem structures memory into isolated workflow clusters, achieving positive BwT across all 3 backbone models (+5.66%, +3.11%, +6.68%), showing that downstream learning reinforces rather than corrupts earlier abilities.
- **Disproportionate Benefit for Weaker Model Backbones**: LifeMem improves GPT-4o-mini from 28.84 to 44.13 (+53.0% relative improvement), outperforming the zero-memory performance of the much larger GPT-4.1 (40.42). This demonstrates that structured skill abstraction effectively offsets planning deficiencies in smaller LLMs.
- **Retriever Enhancements Cannot Replace Workflow Abstraction**: Upgrading Synapse with `text-embedding-ada-002` improved performance only marginally (39.18 $\to$ 40.55), while adding a `BGE-reranker` degraded performance to 37.29. Pretrained re-rankers optimize for query-document factual relevance rather than multi-step behavioral alignment, proving that hierarchical workflow organization is structurally necessary.
- **High Workflow Purity (91%)**: Human evaluation of learned clusters confirmed that 91% of trajectories strictly conformed to their cluster's dominant workflow logic. The adaptive clustering dynamically adjusted granularity: highly repetitive environments (WebShop) averaged 29 trajectories per cluster, while complex, branching domains ($\tau$-bench) averaged 12 trajectories per cluster.

## Highlights & Insights
- **Directional Statistics (MRL) for Heterogeneity Detection**: Leveraging the Mean Resultant Length $R$ on unit-normalized trajectory embeddings provides an elegant, non-parametric indicator of behavioral divergence, triggering cluster splitting only when operational patterns genuinely diverge.
- **Decoupled Dual-Tier Memory Activation**: Separating environment-specific action exemplars from environment-invariant strategic skills solves the long-standing dilemma where raw trajectories cause action space clash and global skills lack execution grounding.
- **Low Overhead in Maintenance and Inference**: Memory construction scales linearly with trajectory volume (~$1 per 1,000 trajectories). At inference, LifeMem introduces only ~300 tokens of prompt overhead compared to Synapse, while cutting AutoSkill's prompt footprint by more than half and costing under $1 across the entire benchmark evaluation.

## Limitations & Future Work
- **Scalability in Long-Horizon Deployment**: As experience expands into hundreds of thousands of trajectories, reliance on LLM calls for incremental clustering and splitting will incur scaling latency and financial costs; future research could explore on-device lightweight models or hierarchical approximate clustering.
- **Cold-Start Vulnerability in Novel Action Spaces**: When introduced to a completely new environment lacking even a single demonstration trajectory, the agent relies entirely on abstract skills, which requires the base LLM to infer the exact environment syntax zero-shot.
- **Limited Utilization of Failure Traces**: LifeMem primarily distills skills from successful task trajectories. Systematically analyzing negative execution traces and trajectory failures could produce valuable "anti-pattern" rules to prevent repeated deadlocks in complex environments.

## Related Work & Insights
- **vs Synapse**: Synapse retrieves raw trajectories for in-context exemplars, causing severe negative transfer when action spaces differ and suffering catastrophic forgetting as the database grows; LifeMem introduces workflow clustering and high-level skill extraction to ensure cross-environment transferability.
- **vs ExpeL / AutoSkill**: Both methods extract high-level rules, but do so globally across an unstructured, mixed memory pool, introducing cross-environment noise; LifeMem partitions trajectories into pure workflow clusters (91% purity) prior to distillation, producing noise-free, highly representative skills.
- **vs MemGPT / Mem0 / Zep**: Long-term conversational memory systems optimize for entity tracking, dialog history compression, and temporal knowledge graphs; LifeMem specifically addresses procedural, multi-step agent trajectory reuse across heterogeneous interactive environments.

## Rating
- Novelty: ⭐⭐⭐⭐☆ [Application of directional statistics to adaptive workflow clustering and dual-tier memory decoupling is well-motivated and novel]
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ [Spans 10 distinct environments, 13k+ tasks, 3 LLM families, and provides 2k+ newly annotated trajectories]
- Writing Quality: ⭐⭐⭐⭐⭐ [Clear motivation, structured methodology, excellent ablation studies, and insightful error analysis]
- Value: ⭐⭐⭐⭐⭐ [Directly tackles the critical bottleneck of catastrophic forgetting and cross-domain experience reuse for autonomous agents]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[EMNLP 2026\] LifeMem: Enabling Lifelong Experience Reuse for LLM Agents via Memory Distillation](lifemem_enabling_lifelong_experience_reuse_for_llm_agents_via_memo.md)
- [\[EMNLP 2026\] APEx: Distillation of Agent Procedural Experience for Adaptive Deep Research Question Answering](apex_distillation_of_agent_procedural_experience_for_adaptive_deep_research_q.md)

</div>

<!-- RELATED:END -->
