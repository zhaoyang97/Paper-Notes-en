---
title: >-
  [Paper Note] Efficient Serving for Dynamic Agent Workflows with Prediction-based KV-Cache Management
description: >-
  [NeurIPS 2026][LLM Efficiency][KV-Cache Management] To tackle runtime execution uncertainty and loop dynamics in agentic workflows where traditional LRU and static DAG heuristics fail, this paper presents PBKV, a prediction-based KV-Cache serving system that fuses global call graphs, execution prefixes, and prefill semantics for multi-step agent prediction alongside hierarchical eviction and conservative prefetching, achieving up to 1.85× end-to-end speedup and 2.55× cache hi…
tags:
  - "NeurIPS 2026"
  - "LLM Efficiency"
  - "KV-Cache Management"
  - "Multi-Agent Workflows"
  - "Prediction-Based Eviction"
  - "Dynamic Serving"
  - "Prefetching"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_efficiency/efficient_serving_for_dynamic_agent_workflows_with_prediction_based_kv_cache_man/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_efficiency/efficient_serving_for_dynamic_agent_workflows_with_prediction_based_kv_cache_man/) for clean math rendering, diagrams, and cross-venue search.

# Efficient Serving for Dynamic Agent Workflows with Prediction-based KV-Cache Management

**Conference**: NeurIPS 2026  
**arXiv**: [2605.06472](https://arxiv.org/abs/2605.06472)  
**Area**: LLM Efficiency  
**Keywords**: KV-Cache Management, Multi-Agent Workflows, Prediction-Based Eviction, Dynamic Serving, Prefetching  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_efficiency/efficient_serving_for_dynamic_agent_workflows_with_prediction_based_kv_cache_man/](https://en.papernotes.org/NeurIPS2026/llm_efficiency/efficient_serving_for_dynamic_agent_workflows_with_prediction_based_kv_cache_man/)  

## TL;DR
To tackle runtime execution uncertainty and loop dynamics in agentic workflows where traditional LRU and static DAG heuristics fail, this paper presents PBKV, a prediction-based KV-Cache serving system that fuses global call graphs, execution prefixes, and prefill semantics for multi-step agent prediction alongside hierarchical eviction and conservative prefetching, achieving up to 1.85× end-to-end speedup and 2.55× cache hit rate improvement.

## Background & Motivation
Large language model (LLM)-based multi-agent systems have emerged as a dominant paradigm for complex reasoning, code generation, and autonomous problem-solving. In frameworks such as LangChain, AutoGen, and MetaGPT, complex user tasks are systematically decomposed across specialized collaborating agents. In an agentic workflow, these agents naturally share extensive context, including system prompts, tool and agent descriptions, and accumulated multi-turn execution histories. From the perspective of underlying inference engines like vLLM and SGLang, retaining Key/Value tensors (KV-Cache) across sequential agent invocations transforms redundant, compute-intensive prefill stages into cheap cache lookups, theoretically yielding workflow-level cache hit rates exceeding 90%.

However, limited GPU memory forces practical serving systems to constantly evict and reload cache entries. The conventional Least Recently Used (LRU) policy relies strictly on temporal locality, operating under the assumption that long-idle cache entries are unlikely to be reused. In multi-agent settings, this assumption fundamentally breaks down: cache reuse is governed by workflow execution logic rather than access recency, meaning a cache entry may sit idle across multiple intermediate tool executions or sub-agent transitions before being accessed again. Conversely, recent state-of-the-art systems such as KVFlow attempt to approximate optimal Belady replacement by computing steps-to-execution over a predefined agent call graph; yet they inherently assume a static, deterministic workflow DAG. In realistic production workloads, stochastic LLM generation frequently triggers conditional loops, retry logic (e.g., a tester sending code back to a coder), and dynamic sub-queries, making execution order fundamentally unpredictable offline.

Given that a single cache miss in a deep multi-agent workflow forces the expensive re-prefill of tens of thousands of accumulated tokens, serving systems must transition from assuming static workflows to accurately predicting dynamic futures while remaining resilient to inevitable prediction noise. **Core idea: fuse global call graph priors, attention-weighted prefix histories, and runtime prefill semantic embeddings into a lightweight non-autoregressive multi-step agent predictor, driving a hierarchical eviction policy that prioritizes reclaiming deterministic retired cache alongside a conservative prefetching strategy operating purely within GPU bubbles, supported by a theoretical Lipschitz continuity guarantee against prediction errors.**

## Method

### Overall Architecture
PBKV builds on top of SGLang and the two-tier HiCache storage architecture, maintaining GPU prefix caching via a Radix Tree while leveraging host memory as a secondary cache for swapping. The end-to-end system coordinates three core components: a multi-signal multi-step workflow predictor, a hierarchical lookahead eviction policy, and a conservative prefetching policy. Upon receiving a workflow request or state transition, the lightweight predictor computes an upcoming $K$-step probability distribution over agent invocations. These probabilities are aggregated into a unified cross-workflow lookahead reuse score for every active cache node, orchestrating memory-pressure eviction and scheduling speculative host-to-GPU prefetching during pure-decode iterations.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Active Workflow State & Context<br/>Global Graph G + History Prefix + Prefill Hidden State"] --> B["Multi-Step Workflow Predictor<br/>GraphSAGE Topology + Prefix Attention + Prefill Semantics"]
    B --> C["Cross-Workflow Multi-Step Reuse Scoring<br/>Discounted Survival Probability + Node Access Projections"]
    C --> D{"GPU Memory Pressure Monitor"}
    D -->|Eviction Needed| E["Hierarchical Eviction Policy<br/>Deterministically Drain Retired Cache First, Then Active Score Order"]
    D -->|Available Space & PCIe Bubble| F["Conservative Prefetching Policy<br/>Pure-Decode Batches Only, Greedy 1-Step Host Swapping"]
    E --> G["GPU Radix Tree Space Reclamation"]
    F --> H["GPU-Host Two-Tier Cache Migration (HiCache)"]
    G --> I["Batched LLM Execution Engine"]
    H --> I
```

### Key Designs

**1. Multi-Signal Multi-Step Workflow Predictor: Unifying Structural Inductive Priors and Runtime Semantics**

Dynamic workflows render static lookup tables invalid, while autoregressive sequence modeling compounds prediction errors and adds unacceptable latency. PBKV addresses this tension with a non-autoregressive predictor (approx. 350K parameters) that emits probability distributions across the next $K$ execution steps in a single forward pass. The model fuses three complementary signals:
- **Topology-aware agent embedding $\mathbf{h}_{\mathrm{cur}}$**: Using the row-normalized transition matrix $A \in \mathbb{R}^{|V| \times |V|}$ estimated from offline logs, two GraphSAGE layers propagate structural neighborhood information over learnable agent embeddings:
  $$\mathbf{H}^{(\ell)} = \mathrm{ReLU}\left(\left[\mathbf{H}^{(\ell-1)} \,\|\, A\mathbf{H}^{(\ell-1)}\right](\mathbf{W}^{(\ell)})^{\top}\right), \quad \ell = 1, 2$$
  The current agent representation is extracted as $\mathbf{h}_{\mathrm{cur}} = \mathbf{H}^{(2)}_{v_t}$, preserving graph priors while maintaining inductive generalization to unseen runtime subgraphs.
- **Attention-based prefix history aggregation $\mathbf{h}_{\mathrm{path}}$**: Because identical current agents can be reached via divergent execution histories, PBKV applies scaled dot-product attention over all prefix agent representations using $\mathbf{h}_{\mathrm{cur}}$ as query:
  $$\alpha_i = \frac{\exp((\mathbf{W}_q \mathbf{h}_{\mathrm{cur}})^{\top}\mathbf{H}^{(2)}_{v_i} / \sqrt{d})}{\sum_{j<t} \exp((\mathbf{W}_q \mathbf{h}_{\mathrm{cur}})^{\top}\mathbf{H}^{(2)}_{v_j} / \sqrt{d})}, \qquad \mathbf{h}_{\mathrm{path}} = \sum_{i<t} \alpha_i \mathbf{H}^{(2)}_{v_i}$$
- **Prefill semantic signal $\mathbf{h}_{\mathrm{txt}}$**: To differentiate requests sharing identical invocation prefixes but differing in user intent, the system projects the post-norm hidden state $\mathbf{x}$ of the final prompt prefill token via $\mathbf{h}_{\mathrm{txt}} = \mathrm{ReLU}(\mathbf{W}_t \mathbf{x})$. Because this state is a natural by-product of LLM prefill execution, it incurs zero extra forward compute overhead.

The concatenated representation passes through a two-layer MLP to output logits over agents for horizons $k = 1, \dots, K$ simultaneously, with explicit modeling of workflow termination through the $\langle\mathrm{END}\rangle$ token.

**2. Cross-Workflow Multi-Step Lookahead Scoring: Quantifying Global Radix Node Utility**

Single-step predictions lead to myopic evictions in agentic retry loops (e.g., evicting a Tester while at an Analyzer, failing to anticipate that Coder transitions back to Tester two steps later). PBKV quantifies the global reuse potential of each cache node $c$ across all concurrent workflows $\mathcal{W}^{\mathrm{act}}(c)$.
Each node tracks an access indicator vector $A_w(c) \in \{0, 1\}^{|V|}$ per workflow $w$. To account for decaying forecast reliability over longer horizons and eliminate meaningless steps after workflow termination, PBKV introduces a discount factor $\gamma < 1$ and a cumulative survival probability $s_w^{(k)} = \prod_{j=1}^{k-1}(1 - p_{w,\langle\mathrm{END}\rangle}^{(j)})$. The aggregate multi-step lookahead score is formulated as:
$$\mathrm{Score}(c) = \sum_{k=1}^{K}\gamma^{k-1}\sum_{w \in \mathcal{W}^{\mathrm{act}}(c)} s_w^{(k)} \cdot A_w(c)^{\top} P_w^{(k)}$$
The inner product $A_w(c)^{\top} P_w^{(k)}$ computes the probability of workflow $w$ hitting node $c$ at step $k$, while the outer summation across workflows naturally elevates and protects widely shared system prompts and high-frequency tool descriptions.

**3. Hierarchical Eviction and Smooth Degradation: Deterministic Guardrails with Theoretical Regret Bounds**

To prevent probabilistic prediction errors from prematurely discarding critical active context, PBKV implements hierarchical eviction separating retired from active cache:
- **Deterministic Priority for Retired Cache**: When a workflow client signals completion, its private cache nodes are classified as "retired cache" ($\mathcal{W}^{\mathrm{act}}(c) = \emptyset$). By definition, retired private cache has exactly zero reuse probability ($\mathrm{Score}(c) = 0$). PBKV establishes a strict guardrail: **under memory pressure, all retired cache must be fully reclaimed before any active cache can be considered for eviction**.
- **Score-Driven Eviction on Active Cache**: Only when retired cache is exhausted does the system evict active nodes in ascending order of $\mathrm{Score}(c)$.
- **Lipschitz Continuity and Regret Guarantee**: PBKV theoretically proves that under the unit-size eviction abstraction, the eviction cost regret $\mathcal{R}(B) = \mathcal{L}(\widehat{E}_B) - \mathcal{L}(E_B^{\star})$ against the ground-truth optimal set $E_B^{\star}$ satisfies:
  $$\mathcal{R}(B) \leq \frac{1 - \gamma^K}{2(1 - \gamma)} \sum_{c \in \widehat{E}_B \triangle E_B^{\star}} \epsilon_c^{\gamma}$$
  where $\epsilon_c^{\gamma}$ is the discounted $\ell_1$ prediction error across associated workflows. This ensures that system performance degrades gracefully and linearly with prediction noise, without cliff-edge failure modes.

**4. Conservative Asynchronous Prefetching: Zero Interference with Active Cache and Critical-Path Bandwidth**

Prefetching from host memory entails deterministic costs in PCIe bandwidth and scheduling latency, whereas its performance benefits remain strictly probabilistic under dynamic execution. An aggressive policy that evicts active GPU cache to accommodate speculative prefetches creates destructive cache thrashing when predictions deviate.
PBKV adopts a strictly conservative prefetching design:
- **Zero Active Eviction**: Prefetch space is bounded strictly by free GPU memory plus retired cache, $S_a$. PBKV never evicts any active GPU cache node for speculative prefetching.
- **Decoupled Bubble Scheduling**: Prefetching is triggered exclusively during pure-decode iterations (>90% of total batches), eliminating PCIe bus contention with high-priority prefill requests.
- **Bandwidth-Bounded Volume**: Transfer volume is clamped to $S_{bw} = \mathrm{Bandwidth} \times \mathrm{StepDuration}$, ensuring transfer latency is fully hidden behind the ongoing GPU decode kernel. Candidates are selected greedily from host memory using their single-step score $A_w(c)^{\top} P_w^{(1)}$ under budget $S = \min\{S_a, S_{bw}\}$.

### Loss & Training
The GraphSAGE predictor is trained offline on execution traces using standard cross-entropy loss. Each training sample pairs an invocation prefix $(v_1, \dots, v_t)$ and its corresponding prefill embedding with future invoked agent labels $(v_{t+1}, \dots, v_{t+K})$. Positions following the first $\langle\mathrm{END}\rangle$ token in the label window are masked. Training on 1,000 traces completes within several minutes, yielding an ultra-lightweight 350K-parameter model that executes 1,024-batch inferences in 1.56 ms.

## Key Experimental Results

### Main Results
PBKV was evaluated on an 8× NVIDIA A6000 (48GB) server with 128 vCPU cores, 512GB host RAM, and 20GB/s PCIe bandwidth, using SGLang with HiCache under Qwen3-32B (TP=2) and Qwen3-14B. Benchmarks include HoVer + LangChain (iterative refinement loops, concurrency 72), SWE-bench + AutoGen (retry loops, concurrency 24), and FinanceBench + CrewAI (static workflow baseline comparison, concurrency 48).

| Workload & Model | Policy | End-to-End Latency (s) ↓ | Per-Agent TTFT (s) ↓ | GPU Hit Rate (%) ↑ | Speedup vs LRU |
|---|---|---|---|---|---|
| **HoVer + LangChain**<br/>(Qwen3-32B, Concurrency 72) | LRU<br/>PBKV-LAE<br/>PBKV-HE<br/>**Full PBKV** | 189.66 ± 4.70<br/>146.67 ± 6.73<br/>108.86 ± 6.93<br/>**102.60 ± 7.28** | 16.65 ± 0.78<br/>11.83 ± 0.74<br/>8.95 ± 0.74<br/>**8.22 ± 0.71** | 27.09 ± 1.16<br/>44.91 ± 2.20<br/>66.01 ± 2.79<br/>**69.10 ± 2.23** | 1.00× (Baseline)<br/>1.29×<br/>1.74×<br/>**1.85×** |
| **SWE-bench + AutoGen**<br/>(Qwen3-32B, Concurrency 24) | LRU<br/>PBKV-LAE<br/>PBKV-HE<br/>**Full PBKV** | 271.90 ± 9.14<br/>233.86 ± 12.70<br/>177.22 ± 10.36<br/>**160.18 ± 10.89** | 5.04 ± 0.26<br/>3.73 ± 0.44<br/>2.46 ± 0.37<br/>**2.27 ± 0.35** | 46.34 ± 2.01<br/>59.51 ± 2.92<br/>75.31 ± 2.57<br/>**79.94 ± 3.26** | 1.00× (Baseline)<br/>1.16×<br/>1.53×<br/>**1.70×** |
| **FinanceBench + CrewAI**<br/>(Static, Qwen3-32B, Concurrency 48) | LRU<br/>KVFlow<br/>**Full PBKV** | 130.34 ± 5.37<br/>101.57 ± 5.27<br/>**80.53 ± 5.06** | 12.93 ± 0.51<br/>9.91 ± 0.57<br/>**8.00 ± 0.48** | 27.95 ± 0.82<br/>39.87 ± 1.43<br/>**53.44 ± 2.07** | 1.00× (Baseline)<br/>1.28×<br/>**1.62× (vs KVFlow 1.26×)** |
| **HoVer + LangChain**<br/>(Qwen3-14B, Concurrency 72) | LRU<br/>PBKV-LAE<br/>PBKV-HE<br/>**Full PBKV** | 139.59 ± 3.13<br/>119.13 ± 6.04<br/>80.62 ± 5.13<br/>**76.15 ± 5.95** | 10.90 ± 0.35<br/>9.57 ± 0.58<br/>6.53 ± 0.34<br/>**5.50 ± 0.42** | 28.79 ± 1.04<br/>41.18 ± 3.17<br/>64.15 ± 1.99<br/>**68.29 ± 2.32** | 1.00× (Baseline)<br/>1.17×<br/>1.73×<br/>**1.83×** |
| **SWE-bench + AutoGen**<br/>(Qwen3-14B, Concurrency 24) | LRU<br/>PBKV-LAE<br/>PBKV-HE<br/>**Full PBKV** | 214.74 ± 6.98<br/>177.50 ± 9.05<br/>141.53 ± 7.57<br/>**118.61 ± 8.06** | 4.18 ± 0.28<br/>3.26 ± 0.51<br/>2.19 ± 0.43<br/>**2.05 ± 0.47** | 48.53 ± 3.02<br/>60.41 ± 4.62<br/>73.36 ± 3.95<br/>**77.07 ± 3.71** | 1.00× (Baseline)<br/>1.21×<br/>1.52×<br/>**1.81×** |
| **FinanceBench + CrewAI**<br/>(Static, Qwen3-14B, Concurrency 48) | LRU<br/>KVFlow<br/>**Full PBKV** | 96.11 ± 4.88<br/>80.13 ± 4.16<br/>**65.01 ± 4.12** | 9.02 ± 0.44<br/>7.42 ± 0.41<br/>**6.06 ± 0.40** | 26.58 ± 0.86<br/>39.65 ± 1.84<br/>**55.07 ± 2.39** | 1.00× (Baseline)<br/>1.20×<br/>**1.48× (vs KVFlow 1.23×)** |

### Ablation Study
The table below decomposes the contributions of individual system modules and compares predictor architectures on HoVer + LangChain:

| Variant / Component | Accuracy / Hit Rate | Mechanism & Impact |
|---|---|---|
| **PBKV-LAE (Lifecycle-Aware Only)** | Hit Rate 44.91% (+17.82% vs LRU) | Drains retired cache first; simple lifecycle awareness provides substantial baseline gains. |
| **PBKV-HE (Hierarchical Eviction)** | Hit Rate 66.01% (+21.10% vs LAE) | Incorporates multi-step scoring when retired cache is exhausted, driving the largest single gain. |
| **Full PBKV (+ Conservative Prefetch)** | Hit Rate 69.10% (+3.09% vs HE) | Leverages idle decode cycles to swap single-step candidates into free space without displacing active cache. |
| **GraphSAGE Predictor (Ours)** | $s_1: 0.935, s_2: 0.848, s_3: 0.771$ | Fuses graph neighborhood, prefix attention, and prefill embeddings; highest accuracy across all horizons. |
| **R-GCN Predictor** | $s_1: 0.896, s_2: 0.823, s_3: 0.710$ | Relational GCN experiences noticeable drop on distant steps due to limited generalization. |
| **Transformer Sequence Model (2L)** | $s_1: 0.896, s_2: 0.810, s_3: 0.688$ | Struggles to encode topology priors without inductive graph structure, degrading at step 3. |
| **Markov Model ($n=3$)** | $s_1: 0.786, s_2: 0.656, s_3: 0.490$ | Tabular transition frequencies fail to capture semantic divergence, rapidly saturating within 100 traces. |

### Key Findings
- **Steady-State Cache Behavior**: Time-series profiling shows that under memory saturation (115–245s), LRU cache hit rate drops to ~10%, whereas Full PBKV sustains ~50% hit rates throughout steady-state execution, finishing early and maximizing serving throughput.
- **Lookahead Horizon & Confidence Decay**: The optimal lookahead horizon is $K=3$. Smaller horizons ($K < 3$) induce myopic evictions of downstream verification loops, while larger horizons ($K > 3$) introduce long-range prediction noise. The confidence decay factor $\gamma = 0.7$ optimally balances future visibility with error discounting.
- **Aggressive vs. Conservative Prefetching**: When prediction noise is injected ($\lambda > 20\%$), aggressive prefetching that displaces active GPU cache quickly falls behind the no-prefetching PBKV-HE baseline. In contrast, PBKV's conservative prefetching consistently yields positive net gains across all noise levels.
- **Negligible Scheduling Overhead**: Profiling confirms per-call overheads of 0.44 ms for eviction, 0.64 ms for prefetching, 1.18 ms for predictor inference, and 1.53 $\mu$s for heap-based score updates—collectively negligible relative to the 12.34 ms batched decode step.

## Highlights & Insights
- **Breaking Loop Myopia via Multi-Step Lookahead**: Standard predictors or LRU fail in multi-agent retry loops because a critical agent (like a Tester) appears temporarily absent during intermediate stages. Multi-step joint prediction fundamentally eliminates this structural blindness.
- **Deterministic Guardrails Grounding Probabilistic Systems**: By enforcing that deterministic retired cache must be exhausted before probabilistic scores govern active cache eviction, PBKV establishes an effective defense against predictor miscalibration.
- **Zero-Cost Prefill Semantics**: Extracting post-norm hidden states from the final prefill token seamlessly equips the predictor with task-specific intent discrimination without spawning auxiliary NLP models or adding extra forward passes.

## Limitations & Future Work
- **Workload-Specific Training Requirement**: The GraphSAGE predictor requires offline execution traces for training; deploying to an entirely new agent framework requires a cold-start data collection phase.
- **Linear Prefix-Sharing Assumption**: The access indicator $A_w(c)$ assumes direct prompt prefix reuse. Frameworks utilizing non-contiguous context assembly, text summarization handoffs, or selective message pruning would require extended dependency mappings.
- **Future Directions**: Developing self-supervised online intent adaptation mechanisms and extending prediction-guided caching to non-prefix token tensors and LoRA adapter serving.

## Related Work & Insights
- **vs LRU (vLLM / SGLang Defaults)**: LRU discards structural dependency in favor of recency, suffering catastrophic drops in hit rate (<30%) in agentic pipelines. PBKV elevates hit rates to ~70% and achieves 1.85× speedups.
- **vs KVFlow**: KVFlow depends on predefined, static DAG execution distances. It cannot handle dynamic conditional branches or runtime loops. On static workflows, PBKV still outperforms KVFlow by 1.26× in speed and 1.39× in hit rate thanks to its cross-workflow multi-agent score accumulation.
- **vs Continuum**: Continuum applies execution-duration TTL heuristics to single-agent tool calls, but lacks multi-agent collaborative topology awareness.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Formulates multi-agent serving as dynamic access pattern prediction, introducing multi-signal graph prediction and conservative cache management.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Tested across multiple dynamic and static benchmarks, dual models, full ablation variations, noise sweeps, and microsecond-level profiling.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous theoretical foundation with Lipschitz continuity bounds, intuitive architectural design, and clear empirical validation.
- Value: ⭐⭐⭐⭐⭐ Provides an immediately practical, high-throughput serving framework for production multi-agent systems where memory footprint is the primary bottleneck.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICML 2026\] GraphFlow: A Graph-Based Workflow Management for Efficient LLM-Agent Serving](../../ICML2026/llm_efficiency/graphflow_a_graph-based_workflow_management_for_efficient_llm-agent_serving.md)
- [\[ICLR 2026\] IceCache: Memory-Efficient KV-cache Management for Long-Sequence LLMs](../../ICLR2026/llm_efficiency/icecache_memory-efficient_kv-cache_management_for_long-sequence_llms.md)
- [\[NeurIPS 2026\] Reformulating KV Cache Eviction Problem for Long-Context LLM Inference](https://en.papernotes.org/NeurIPS2026/llm_efficiency/reformulating_kv_cache_eviction_problem_for_long-context_llm_inference/)
- [\[NeurIPS 2026\] TokenRouter: Efficient Serving System for Token-Level LLM Routing](https://en.papernotes.org/NeurIPS2026/llm_efficiency/tokenrouter_efficient_serving_system_for_token-level_llm_routing/)
- [\[NeurIPS 2026\] Multi-Token Residual Prediction](https://en.papernotes.org/NeurIPS2026/llm_efficiency/multi_token_residual_prediction/)

</div>

<!-- RELATED:END -->
