---
title: >-
  [Paper Note] M*: A Modular, Extensible, Serving System for Multimodal Models
description: >-
  [NeurIPS 2026][Multimodal VLM][Multimodal Serving System] M* formulates multimodal inference as a graph traversal over a Walk Graph, decoupling model computation graph topology from physical cluster placement with composable nested primitives, dynamic streaming chunk policies, and asynchronous runtime scheduling to achieve high throughput across diverse composite multimodal models.
tags:
  - NeurIPS 2026
  - Multimodal VLM
  - Multimodal Serving System
  - Computational Graph Abstraction
  - Walk Graph
  - Distributed Inference
  - Composite Models
date: 2026-10-30
content_hash: 994a59f5b6140081
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/m_a_modular_extensible_serving_system_for_multimodal_models/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/m_a_modular_extensible_serving_system_for_multimodal_models/) for clean math rendering, diagrams, and cross-venue search.

# M*: A Modular, Extensible, Serving System for Multimodal Models

**Conference**: NeurIPS 2026  
**arXiv**: [2606.12688](https://arxiv.org/abs/2606.12688)  
**OpenReview**: [https://openreview.net/forum?id=xwpS322agK](https://openreview.net/forum?id=xwpS322agK)  
**Code**: [https://github.com/vllm-project/vllm-omni](https://github.com/vllm-project/vllm-omni)  
**Area**: Multimodal VLM  
**Keywords**: Multimodal Serving System, Computational Graph Abstraction, Walk Graph, Cascaded Model Deployment, Heterogeneous Hardware Placement  
**Web**: [https://en.papernotes.org/NeurIPS2026/multimodal_vlm/m_a_modular_extensible_serving_system_for_multimodal_models/](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/m_a_modular_extensible_serving_system_for_multimodal_models/)  

## TL;DR
Addressing the architectural mismatch where traditional autoregressive serving engines struggle with the diverse computational topologies of composite multimodal models, M* formulates multimodal inference as traversal over a Walk Graph, decoupling model graph topology from physical cluster placement via composable primitives and an asynchronous runtime to achieve flexible loops, parallel branching, and dynamic streaming.

## Background & Motivation
Modern artificial intelligence is rapidly transitioning from text-centric, monolithic autoregressive models toward composite multimodal architectures. These systems deeply chain or interleave heterogeneous components—including vision encoders, language model backbones, diffusion and flow matching generative heads, neural audio codecs, and embodied action generators. Representative architectures span unified multimodal models (such as BAGEL), omni-interactive models (such as Qwen3-Omni), speech language models (such as Orpheus), embodied robotics foundation policies (such as $\pi_{0.5}$), and visual world models (such as V-JEPA 2). During runtime inference, these composite architectures no longer follow a standard single-token autoregressive decoding loop; instead, they dynamically execute distinct subgraph execution paths, non-autoregressive flow matching loops, conditional parallel branches, and cross-component real-time tensor streaming depending on the input modalities and target tasks.

However, existing production-grade LLM serving engines, such as vLLM and SGLang, suffer from a fundamental abstraction mismatch when handling composite multimodal inference. Built strictly around the text-generation prefill and decode dichotomy, these engines treat non-text components merely as static prefill-stage peripheral encoders. Recent stage-based pipeline extensions, such as vLLM-Omni and SGLang-Omni, introduce coarse-grained stage DAG abstractions, but remain constrained by an engine-instance-level design. Consequently, they fail to natively express cross-stage non-autoregressive iterative loops (such as diffusion denoising), intra-stage fine-grained branch parallelism (such as classifier-free guidance CFG), and the cross-task reuse of identical physical weights (such as multiplexing a single backbone across understanding, generation, and editing). System practitioners are forced to stand up separate, disconnected serving instances for each modality task and maintain brittle glue code for inter-process tensor transfers, incurring massive GPU memory duplication and execution idle bubbles.

At their core, composite multimodal models exhibit a unified dataflow structure: any composite model can be formally expressed as a directed computational graph of heterogeneous modules, while specific tasks and requests represent parameterized traversal trajectories over this graph. **Core idea: abstract multimodal serving as dataflow execution over a Walk Graph, fully decoupling model computational graph topology from physical cluster placement through composable nested graph primitives, dynamic streaming chunk policies, and an asynchronous runtime supporting out-of-the-box paged KV cache multiplexing and speculative batch scheduling.**

## Method

### Overall Architecture
The M* architecture comprises two primary layers: a declarative frontend modeling interface and a high-performance distributed runtime. During model definition, model developers define the topology as a directed computational graph $G=(N, E)$, formalize named traversal paths (Walks) $W=\{w_1, \dots, w_n\}$, and specify the state transition machine governing execution. During deployment configuration, infrastructure engineers declare the mapping from graph nodes (or node-walk combinations) to physical GPU ranks via YAML declarations. At execution time, a distributed Conductor coordinates with per-GPU Worker runtimes to handle request routing, streaming tensor transfers, continuous batching, and underlying execution engine dispatching.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Multimodal Request Input<br/>Text / Image / Audio / Action"] --> B["Walk Graph Computational Abstraction & Nested Graph Primitives<br/>Walk Graph State Machine Routes Paths"]
    B --> C["Dynamic Streaming Edges & Adaptive Chunk Policies<br/>StreamingGraphEdge & ChunkPolicy Buffering"]
    C --> D["Topology-Placement Decoupling & Fine-Grained Parallelism<br/>Node-to-GPU Placement & Tensor Parallelism"]
    D --> E["Asynchronous Pipeline Runtime & Speculative Batch Scheduling<br/>FlashInfer Double-Buffering & Speculative Loop Exit"]
    E --> F["Multimodal Output Delivery<br/>Streaming Audio / Images / Actions / Text"]
```

### Key Designs

**1. Walk Graph Computational Abstraction & Nested Graph Primitives: unifying heterogeneous modules and multimodal execution paths**
To overcome the inability of traditional serving engines to handle diverse multi-task paths and iterative execution loops within a single model instance, M* establishes the Walk Graph serving abstraction. Developers structure models into computational nodes `GraphNode` and tensor communication edges `GraphEdge`, assembled using four fully nestable algebraic primitives: `Sequential` chains subgraphs in series; `Parallel` coordinates concurrent fan-out execution across multiple branches; `Loop` manages bounded iterations with fixed step counts, distinguishing between per-iteration transient outputs and multi-step accumulated state tensors; and `DynamicLoop` manages per-request dynamic early-exit evaluations (such as sequence EOS termination or variable rollout horizons in world models). In the unified BAGEL model, identical physical weights are defined once, allowing 6 distinct Walks to seamlessly serve text conversation, visual understanding, flow matching image generation, and image editing without deploying separate engine instances.

**2. Dynamic Streaming Edges & Adaptive Chunk Policies: standardizing cross-component streaming pipelines**
Omni-interactive models and real-time speech systems require upstream language backbones to stream intermediate hidden representations to downstream audio decoders or vocoders with minimal latency. Traditional setups rely on custom Python queues or hard-coded inter-stage transfers lacking formal flow-control primitives. M* introduces the `StreamingGraphEdge` primitive, operating alongside a consumer-side `StreamBuffer` to provide adaptive triggering through three standardized `ChunkPolicy` specifications: `FixedChunkPolicy(K)` fires downstream execution every $K$ generated tensors (e.g., $K=1$ between Thinker and Talker in Qwen3-Omni); `SlidingWindowChunkPolicy(W, S)` maintains a temporal window of size $W$ advancing with stride $S$; and `LeftContextChunkPolicy(C, L)` prepends $L$ frames of historical causal left-context to each chunk of $C$ emitted frames to guarantee acoustic waveform boundary smoothness. These policies are executed natively within the runtime framework without modifying internal model execution logic.

**3. Topology-Placement Decoupling & Fine-Grained Parallelism: maximizing heterogeneous multi-hardware utilization**
To resolve the GPU memory and compute inefficiencies caused by coarse stage-to-node physical binding in existing systems, M* decouples computational graph nodes (and even specific nodes within specific Walks) from physical GPU ranks through external configuration files. Deployers can map lightweight front-end visual encoders onto smaller accelerator cards while assigning heavy language backbones to high-end GPUs. For computationally intensive classifier-free guidance (CFG) branches, operators wrap the branch in a `Parallel` primitive and assign each path to an independent GPU rank, allowing the system runtime to handle tensor fan-out and reduction across ranks automatically. Furthermore, tensor parallelism (TP) is treated as a node-level configuration: developers substitute internal linear and attention layers with sharded equivalents and specify the local tensor-parallel degree, while the distributed runtime arbitrates inter-node cross-TP rank communication and KV cache alignment. For shared weight modules (such as the language backbone in BAGEL multiplexed across prefill, generation, and understanding), the runtime maintains a single physical weight instance and uses virtual key-axis tags to partition paged KV cache allocations, completely eliminating redundant inter-stage weight replication and tensor serialization.

**4. Asynchronous Pipeline Runtime & Speculative Batch Scheduling: eliminating multimodal execution bubbles and scheduling bubbles**
At the micro-architectural level, M* designs a lightweight execution runtime to eliminate the scheduling and dispatch overhead incurred by frequent module transitions. Each single-process GPU Worker hosts two dedicated engines: a `KVCacheEngine` built upon FlashInfer that provides PagedAttention memory pools and CUDA Graph capture, and a `StatelessEngine` that hosts stateless forward modules (such as VAE decoders and neural vocoders). To eliminate CPU scheduling overhead, Workers implement double-buffered asynchronous execution: while the GPU executes iteration batch $N$, the CPU thread concurrently prepares the FlashInfer Attention Plan for batch $N+1$ in an independent CUDA stream. To handle dynamic termination in `DynamicLoop` iterations, the runtime introduces speculative batch scheduling, deferring early-stop verification to the subsequent iteration boundary. This keeps multi-step CUDA kernel dispatches continuous across iterations, incurring at most a single redundant speculative forward step for terminated requests while dramatically shrinking end-to-end idle bubbles across the graph.

### Loss & Training
M* is an inference serving engine and distributed runtime framework; it does not introduce new loss functions or perform backward gradient backpropagation. All empirical evaluations utilize official open-source model weights (including BAGEL-7B-MoT, Qwen3-Omni-30B-A3B-Instruct, Orpheus-3B, and V-JEPA 2 ViT-g) evaluated deterministically using greedy decoding (Temperature = 0) or standard Euler discrete flow matching schedules.

## Key Experimental Results

### Main Results
M* was evaluated across the unified multimodal model BAGEL, the omni-interactive model Qwen3-Omni, the real-time speech model Orpheus, and the embodied visual world model V-JEPA 2 on clusters equipped with 4×H100 and 8×H200 GPUs. Baselines include leading domain-specific and stage-based serving systems (vLLM-Omni, SGLang-Omni, VoxServe, and Meta's official native implementation).

| Evaluated Model & Task | Metric | M* (Ours) | Prev. SOTA Baseline | Gain |
|---|---|---|---|---|
| BAGEL-7B (T2I Text-to-Image, B=1, 3 GPUs) | p50 End-to-End Latency (E2E) | **1.25× Speedup** | vLLM-Omni (Single-stage config) | ~20% Latency reduction |
| BAGEL-7B (I2I Image Editing, B=1, 3 GPUs) | p50 End-to-End Latency (E2E) | **2.64× Speedup** | vLLM-Omni (Default 2-stage config) | 62.1% Latency reduction |
| BAGEL-7B (I2T Image Understanding, B=16, 1 GPU) | Serving Throughput (req/s) | **+32.7% higher** | vLLM-Omni (Default config) | +32.7% Throughput gain |
| Qwen3-Omni (TTS Speech Generation, B=16, 2 GPUs) | Audio Generation Throughput | **2.7× / 4.0×** | vLLM-Omni / SGLang-Omni | +170% / +300% Throughput gain |
| Orpheus-3B (TTS Speech Generation, B=16, 1 GPU) | p50 Real-Time Factor (RTF) | **13.6% lower** | VoxServe (Speech-specialized system) | 13.6% RTF reduction |
| V-JEPA 2 (Robot Planning Rollout, H=30, 1 GPU) | p50 Planning Latency | **12.5× Speedup** | Meta vjepa2 native baseline | 12.5× Speedup |

### Ablation Study & Architectural Comparison
The authors conducted a structural comparison evaluating system abstraction granularity and architectural flexibility when serving complex composite multimodal interactions.

| Serving System Architecture | Graph Abstraction Level | Supported Composable Primitives | Loop & Iteration Representation | Hardware Placement Granularity | Single Configuration Multi-Task Support |
|---|---|---|---|---|---|
| vLLM-Omni | Engine-instance stages | Static flat DAG | Confined within individual stages | Coarse Stage-level | ❌ Requires disjoint configurations |
| SGLang-Omni | Worker-pool stages | Static flat DAG | Confined within individual stages | Coarse Stage-level | ❌ Partial pipeline support only |
| VoxServe | Monolithic Model class | None | Hard-coded inside scheduler loops | Fixed two-card split | ❌ Speech domain only |
| **M* (Ours)** | **Forward component level** | **Sequential / Parallel / Loop / Streaming** | **Graph-level Loop / DynamicLoop** | **Fine-grained (Node, Walk)** | **✅ Unified efficient single config** |

### Key Findings
- **Eliminating configuration fragmentation and memory transfer walls**: In BAGEL benchmarks, vLLM-Omni cannot serve all tasks effectively under a single deployment setup. Its default two-stage setup supports visual understanding well, but collapses during image editing due to cross-stage KV cache transfers between Thinker and DiT; its single-stage configuration eliminates transfers, but loses autoregressive continuous batching efficiency. M* shares weights and paged KV cache memory under a single Walk Graph configuration, outperforming vLLM-Omni's default setup by 2.64× in editing latency while delivering 32.7% higher throughput in visual understanding under high concurrency.
- **End-to-end CUDA Graph integration delivers omni leaps**: During Qwen3-Omni speech generation, vLLM-Omni suffers from severe CPU scheduling bottlenecks because its code prediction loop cannot be captured into a CUDA graph. M* abstracts fine-grained submodules to encapsulate the entire Talker module (including multi-token prediction loops) into a single CUDA graph, pipelined locally to Code2Wav within a single process. At batch size 16, M* surpasses vLLM-Omni throughput by 2.7× and SGLang-Omni by 4.0×.
- **Embodied world models gain seamless KV cache acceleration**: The native V-JEPA 2 implementation performs action-conditioned video rollout planning using naive Python loops that redundantly recompute expanding historical contexts. M* maps the rollout loop to `DynamicLoop` coupled with `KVCacheEngine`, reusing PagedAttention memory pools to achieve a 12.5× speedup at rollout horizon $H=30$.

## Highlights & Insights
- **Downscaling graph computation principles into inference micro-architectures**: M* recognizes the architectural shift from monolithic autoregressive LLMs toward composite heterogeneous networks. By establishing a clean set of algebraic graph primitives (Sequential, Parallel, Loop, DynamicLoop, and StreamingGraphEdge), M* eliminates the technical debt of building bespoke serving patches for every new multimodal variant.
- **Virtual tag-indexed single-pool KV cache management**: For 3-way parallel branches in classifier-free guidance (CFG), M* avoids maintaining separate dense tensors for each conditional context. Instead, it treats parallel branches as virtual key-axis tags within a unified paged memory pool, allowing branches to read and write paged tables in-place without memory duplication.
- **Reusable cross-modal producer-consumer chunk policies**: The standardized Fixed, Sliding Window, and Left-Context chunk policies abstract the fundamental requirements of causal audio smoothing and real-time streaming interfaces. This standardized mechanism generalizes directly to real-time video generation and embodied multi-sensor streaming pipelines.

## Limitations & Future Work
- **Incomplete coverage of distributed multi-node parallelisms**: M* focuses primarily on fine-grained rank placement, CFG parallelism, and tensor parallelism within single-node NVLink environments. Extending the Walk Graph abstraction to multi-node sequence parallelism (SP), pipeline parallelism (PP), and distributed context parallelism remains open for exploration.
- **Unverified performance across heterogeneous accelerators and edge hardware**: Empirical profiling is concentrated on high-bandwidth NVIDIA H100 and H200 accelerators; performance across PCIe-interconnected nodes, mobile/edge accelerators, and domestic AI computing chips under memory bandwidth constraints requires further validation.
- **Future directions**: The authors plan to integrate structured sparse attention algorithms (such as Spatio-Temporal Attention in video models) as first-class graph plugins and extend streaming graph edges to accommodate dynamic, network-adaptive bitrate streaming.

## Related Work & Insights
- **vs vLLM-Omni & SGLang-Omni**: Both baselines abstract multi-component architectures as coarse-grained DAGs connecting black-box engine instances, failing to represent cross-stage iterative loops and intra-stage branch parallelism at the graph level; M* operates at the granular forward component level with composable nested primitives and fine-grained hardware placement, achieving multi-task serving under a single configuration.
- **vs VoxServe**: VoxServe is a bespoke monolithic system tailored exclusively for speech language models; M* demonstrates that a generalized Walk Graph abstraction with adaptive chunk policies not only matches domain-specific architectures, but achieves superior throughput and lower RTF through FlashInfer double-buffering and speculative loop scheduling.
- **vs Traditional Autoregressive Systems (vLLM, SGLang, DistServe)**: M* preserves the core strengths of modern LLM serving—continuous batching, PagedAttention, and prefill-decode disaggregation—while extending their operational scope to flow matching diffusion, omni-interactive speech, and embodied world model rollouts via formal Walk contracts.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Formulates the Walk Graph abstraction for multimodal inference, bridging the gap between composite computational topologies and static serving systems.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive benchmarking across four diverse domains (unified vision-language, omni speech, interactive audio, and embodied world models) against leading production baselines.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear system abstraction definitions, mathematically precise primitive semantics, and transparent deployment specifications.
- Value: ⭐⭐⭐⭐⭐ As foundation models consolidate into heterogeneous composite systems, M* provides an architectural blueprint for next-generation multimodal serving infrastructure.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Triggering Generalist Reasoning via Predictive Uncertainty for Dual-System VLA](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/triggering_generalist_reasoning_via_predictive_uncertai/)
- [\[ACL 2026\] Tree-of-Evidence: Efficient "System 2" Search for Faithful Multimodal Grounding](../../ACL2026/multimodal_vlm/tree-of-evidence_efficient_34system_234_search_for_faithful_multimodal_grounding.md)
- [\[ECCV 2026\] EmbedCopilot: Evaluating Vision-Language Models for Hardware-Aware Embedded System Development](https://en.papernotes.org/ECCV2026/multimodal_vlm/embedcopilot_evaluating_vision-language_models_for_hardware-aware_embedded_syste/)
- [\[ECCV 2026\] MoVA: Modular Long Video-Text Alignment via Asymmetric Dual Projection](https://en.papernotes.org/ECCV2026/multimodal_vlm/mova_asymmetric_dual_projections_modular_video_text_alignment/)
- [\[ICML 2025\] MODA: MOdular Duplex Attention for Multimodal Perception, Cognition, and Emotion Understanding](../../ICML2025/multimodal_vlm/moda_modular_duplex_attention_for_multimodal_perception_cognition_and_emotion_un.md)

</div>

<!-- RELATED:END -->
