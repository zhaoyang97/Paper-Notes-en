---
title: >-
  [Paper Note] Recursive Multi-Agent Systems
description: >-
  [NeurIPS 2026][LLM Agent][Recursive Computation] Casting heterogeneous multi-agent collaboration as unified latent-space recursive computation via lightweight RecursiveLink modules to accelerate inference and stabilize cross-round gradient propagation.
tags:
  - NeurIPS 2026
  - LLM Agent
  - Recursive Computation
  - Multi-Agent Systems
  - Latent Thoughts
date: 2026-10-30
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_agent/recursive_multi_agent_systems/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_agent/recursive_multi_agent_systems/) for clean math rendering, diagrams, and cross-venue search.

# Recursive Multi-Agent Systems

**Conference**: NeurIPS 2026  
**arXiv**: [2604.25917](https://arxiv.org/abs/2604.25917)  
**OpenReview**: [https://openreview.net/forum?id=ML0KFwGcPG](https://openreview.net/forum?id=ML0KFwGcPG)  
**Code**: [https://recursivemas.github.io](https://recursivemas.github.io)  
**Area**: LLM Agent  
**Keywords**: multi-agent systems, recursive computation, latent-space collaboration, latent thoughts generation, cross-agent transfer  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_agent/recursive_multi_agent_systems/](https://en.papernotes.org/NeurIPS2026/llm_agent/recursive_multi_agent_systems/)  

## TL;DR
RecursiveMAS reformulates heterogeneous multi-agent collaboration into unified latent-space recursive computation via lightweight residual RecursiveLink modules, co-optimizing the entire loop through inner-outer training while slashing token usage and runtime latency.

## Background & Motivation
When tackling complex and long-horizon reasoning tasks, a single large language model frequently falls short due to finite capacity, myopic token generation, and suboptimal solution-space exploration. Organizing heterogeneous models with complementary strengths into a multi-agent system (MAS)—such as sequential decomposition chains or mixture-of-experts committees—has emerged as a predominant paradigm to broaden overall intelligence. Nevertheless, establishing an effective mechanism for the collective system to evolve dynamically and optimize collaboratively across interaction turns remains fundamentally hindered by severe efficiency and learning bottlenecks.

Existing multi-agent adaptation strategies rely largely on text-mediated prompts or natural language reflection, which improves contextual alignment but leaves the intrinsic capabilities of underlying agents untouched. Conversely, attempting end-to-end parameter fine-tuning across the whole system introduces prohibitive computational overhead, while sequential text-based generation forces each agent to wait for preceding agents to complete full auto-regressive token decoding. More critically, from a learning dynamics perspective, discrete token generation in text-based recursive backpropagation encounters near-zero gradient norms under high-confidence decoding due to softmax entropy decay, leading to catastrophic gradient vanishing across rounds and breaking global credit assignment.

Inspired by recursive language models (RLMs) that iteratively reuse network layers within a continuous latent space to deepen internal reasoning, this paper reconceptualizes the entire multi-agent system as a unified, system-level recursive computation. **Core idea: cast multi-agent collaboration as a unified latent-space recursive computation flow, leveraging lightweight residual projection modules (RecursiveLink) for intra-agent latent thought generation and cross-agent latent state transfer, and co-optimizing the looped system end-to-end via an inner-outer loop training algorithm.**

## Method

### Overall Architecture
RecursiveMAS abstracts each heterogeneous agent in a multi-agent system as a computational layer within a macro-scale recursive language model. Throughout intermediate recursion rounds, the system operates entirely in continuous latent representation space, circumventing all intermediate text decoding and re-encoding latency. Only after completing the final predetermined recursion round does the final agent project its hidden state onto the vocabulary space to decode natural language text.

The system pipeline orchestrates two core linkage mechanisms: intra-agent latent thought generation and cross-agent latent state transfer. Starting from the input problem and task instructions, the initial agent auto-regressively generates $m$ steps of latent thoughts in continuous representation space. These states are transformed via cross-dimensional projection and injected into the subsequent agent. After sequential processing across all agents, the terminal agent's latent output is fed back into the initial agent to close the recursive loop, iteratively refining system representations before final decoding.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    In["Input Contexts & Instructions"] --> S1["Intra-Agent Latent Thought Generation<br/>Inner residual projection auto-regression"]
    S1 --> S2["Cross-Agent Latent State Transfer<br/>Dimensional alignment & cross-model bridging"]
    S2 --> S3["System-Level Closed-Loop Recursion<br/>Terminal state fed back to initial agent"]
    S3 -->|Round r < n| S1
    S3 -->|Final round r = n| Out["Final Text Generation<br/>Terminal agent vocabulary decoding"]
```

### Key Designs

**1. Intra-Agent Latent Thought Generation: Unrolling Continuous Reasoning Without Vocabulary Decoding**
Standard reasoning agents generate chains of thought by repeatedly computing logits over the entire vocabulary $|V|$, yielding an expensive per-step runtime complexity of $\Theta(m |V| d_h)$. To sustain continuous internal deliberation, each agent is equipped with a lightweight inner RecursiveLink $\mathcal{R}_{\text{in}}$. Given the last-layer hidden state $h_t$ at step $t$, the module projects the vector directly into the input embedding space for step $t+1$ using a two-layer residual feed-forward network:
$$\mathcal{R}_{\text{in}}(h) = h + W_2\,\sigma(W_1 h)$$
where $W_1, W_2 \in \mathbb{R}^{d_h \times d_h}$ and $\sigma(\cdot)$ denotes the GELU activation. The identity shortcut preserves primary semantics while the non-linear path models the distribution shift between deep hidden representations and shallow input embeddings. The agent unfolds this recurrent step for $m$ iterations, reducing the mapping cost to $\Theta(m d_h^2)$ without decoding discrete tokens.

**2. Cross-Agent Latent State Transfer: Lightweight Residual Alignment Across Heterogeneous Geometries**
When assembling heterogeneous agent teams from disparate model families (such as Qwen, Llama, Gemma, or BioMistral), hidden state dimensions $d_i$ and $d_j$ typically diverge. The outer RecursiveLink $\mathcal{R}_{\text{out}}$ resolves this geometric mismatch by introducing an explicit linear projection $W_3 \in \mathbb{R}^{d_j \times d_i}$ into the residual branch:
$$\mathcal{R}_{\text{out}}(h) = W_3 h + W_2\,\sigma(W_1 h)$$
The receiving agent conditions its generation directly on the concatenated sequence of its own context embeddings and transformed latent representations $\mathcal{R}_{\text{out}}(H_{\text{prev}})$. This enables seamless cross-model communication and knowledge exchange without natural language parsing, adapting heterogeneous architectures with fewer than 0.31% trainable parameters.

**3. System-Level Closed-Loop Recursion: End-to-End Stable Gradient Flow Across Interaction Cycles**
To endow multi-agent systems with self-correcting iterative refinement, the latent thoughts produced by the final agent $A_N$ are routed back to the initial agent $A_1$, establishing a cyclic computational graph. In contrast to discrete text-mediated systems where token confidence $\epsilon \ll 1$ causes the Jacobian norm to collapse as $\|\partial \mathcal{R}_{\text{text}}(h)/\partial h\|_2 \le O(\epsilon) \approx 0$, the continuous residual design of RecursiveLink guarantees a well-conditioned lower bound on the Jacobian: $\|J\|_2 \ge \Omega(1 - \sqrt{\frac{1}{d_h}\log\frac{1}{\delta}}) \approx 1$. Consequently, gradients propagate smoothly across multi-agent recursion rounds, enabling global credit assignment and unified co-optimization.

### Loss & Training
The framework employs a two-stage inner-outer training pipeline, keeping all underlying LLM backbone parameters frozen and optimizing only the lightweight RecursiveLink parameters:

1. **Model-Level Inner-Loop Warm-Up**: Preconditions each agent to master latent thoughts generation. The ground-truth text $y$ is passed through the agent's input embedding layer $\text{Emb}_{\theta_i}(y)$ to serve as reference semantic targets. The inner link is optimized using a cosine distance objective:
$$\mathcal{L}_{\text{in}} = 1 - \cos\left(\mathcal{R}_{\text{in}}(H), \text{Emb}_{\theta_i}(y)\right)$$
which forces the generated latent thoughts to conform to the native input embedding space.

2. **System-Level Outer-Loop Co-Optimization**: The complete multi-agent system is unrolled across $n$ recursion cycles while retaining the entire backward computation graph. The final agent generates textual predictions on the final round, supervised by cross-entropy loss against ground truth $y$:
$$\mathcal{L}_{\text{out}} = \text{CE}\left(\mathcal{S}^{(n)}(\mathcal{S}^{(n-1)}(\cdots \mathcal{S}^{(1)}(x))), y\right)$$
Backpropagating through the full recurrence distributes shared gradient signals across all outer links, enabling holistic coordination.

## Key Experimental Results

### Main Results
RecursiveMAS was evaluated across 9 challenging benchmarks covering mathematical problem solving (MATH500, AIME2025, AIME2026), scientific/medical reasoning (GPQA-Diamond, MedQA), and code generation (LiveCodeBench, MBPP+). Experiments examined both a Light setting (sub-1.5B agents: Qwen3-1.7B + Llama3.2-1B + Qwen2.5-Math-1.5B) and a Scaled setting (3B-4B agents: Gemma3-4B + Llama3.2-3B + Qwen3.5-4B) across recursion rounds $r=1, 2, 3$.

The performance across recursion rounds alongside runtime and token efficiency relative to Recursive-TextMAS is summarized below:

| Recursion Round | Method | MATH500 (Lt/Sc) | AIME2025 (Lt/Sc) | AIME2026 (Lt/Sc) | GPQA-D (Lt/Sc) | MedQA (Lt/Sc) | Avg Acc Gain | Speedup | Token Reduction |
|---|---|---|---|---|---|---|---|---|---|
| $r=1$ | Recursive-TextMAS | 71.9 / 84.2 | 24.0 / 71.3 | 16.7 / 76.7 | 28.1 / 61.5 | 29.0 / 76.1 | Base | Base | Base |
| $r=1$ | RecursiveMAS (Ours) | 75.8 / 86.3 | 30.7 / 80.0 | 17.3 / 82.7 | 30.3 / 63.1 | 30.3 / 78.2 | +3.4% | 1.2× | -34.6% |
| $r=2$ | Recursive-TextMAS | 72.5 / 84.4 | 23.3 / 70.7 | 10.0 / 77.3 | 28.7 / 59.1 | 28.3 / 76.1 | Base | Base | Base |
| $r=2$ | RecursiveMAS (Ours) | 76.6 / 87.1 | 33.3 / 86.0 | 18.7 / 84.0 | 32.3 / 64.6 | 31.2 / 78.3 | +6.0% | 1.9× | -65.5% |
| $r=3$ | Recursive-TextMAS | 69.1 / 85.8 | 18.0 / 73.3 | 16.7 / 74.7 | 28.7 / 58.6 | 28.5 / 77.1 | Base | Base | Base |
| $r=3$ | RecursiveMAS (Ours) | 77.8 / 88.2 | 34.0 / 86.7 | 20.0 / 86.0 | 32.6 / 66.2 | 31.7 / 79.3 | +7.2% | 2.4× | -75.6% |

Comparative evaluation against competitive single-agent fine-tuning baselines, looped architectures, and multi-agent systems at round $r=3$:

| Method | MATH500 | AIME2025 | AIME2026 | GPQA-Diamond | LiveCodeBench | MedQA |
|---|---|---|---|---|---|---|
| Single Agent (w/ LoRA) | 83.1 | 70.0 | 73.3 | 62.0 | 37.4 | 76.1 |
| Single Agent (w/ Full-SFT) | 83.2 | 73.3 | 76.7 | 62.8 | 38.6 | 77.0 |
| Mixture-of-Agents (MoA) | 79.8 | 60.0 | 63.3 | 47.6 | 27.0 | 57.5 |
| TextGrad | 84.9 | 73.3 | 76.7 | 62.5 | 39.8 | 77.2 |
| LoopLM | 84.6 | 66.7 | 63.3 | 48.1 | 24.9 | 56.4 |
| Recursive-TextMAS | 85.8 | 73.3 | 73.3 | 61.6 | 38.7 | 77.0 |
| RecursiveMAS (Ours) | **88.0** | **86.7** | **86.7** | **66.2** | **42.9** | **79.3** |

### Ablation Study
Ablations investigated the internal structure of RecursiveLink, latent thought step length $m$, and training computational expenditure.

| Architectural Variant | MATH500 | GPQA-Diamond | LiveCodeBench | Note |
|---|---|---|---|---|
| 1-Layer Linear | 84.4 | 63.2 | 40.1 | Insufficient representation capacity across diverse domains |
| Res + 1-Layer | 86.7 | 65.3 | 41.4 | Identity shortcut substantially stabilizes cross-agent gradient flow |
| 2-Layer MLP (No Res) | 85.6 | 64.5 | 40.5 | Deeper capacity without residual connection struggles with semantic preservation |
| **Res + 2-Layer (Ours)** | **88.0** | **66.2** | **42.9** | Optimal synergy between non-linear expressiveness and identity preservation |

Resource and training efficiency comparisons on the scaled sequential setup demonstrate that RecursiveMAS requires only 13.12M trainable parameters (0.31%), 15.29 GB peak GPU memory, and $4.27 estimated training cost, outperforming LoRA (15.92M parameters, 21.67 GB, $6.64, 66.9% avg acc) and Full-SFT (4.21B parameters, 41.40 GB, $9.67, 68.6% avg acc) while reaching 74.9% average accuracy.

### Key Findings
- **Compounding Returns with Recursion Depth**: As recursion rounds advance from $r=1$ to $r=3$, Recursive-TextMAS suffers from error cascade and text degradation on difficult tasks, whereas RecursiveMAS exhibits monotonic gains (e.g., AIME2025 reaching 86.7%), expanding inference acceleration to 2.4× and slashing token volume by 75.6%.
- **Latent Step Saturation Point**: Scaling the intra-agent latent thought budget $m$ drives prompt improvements up to $m \approx 80$ (MATH500 moving from 83.3% at $m=0$ to 86.8% at $m=80$), beyond which gains saturate, demonstrating that concise latent reasoning suffices for effective multi-agent handoffs.
- **Topological Versatility**: RecursiveMAS exhibits structure-agnostic generalization across Mixture-of-Experts (+6.2% over best specialist), Distillation (8.0% improvement over the learner at 1.5× speedup over the expert), and Deliberation with tools (+4.8% on tool-augmented QA).

## Highlights & Insights
- **Latent-Space Compilation for Multi-Agent Workflows**: Shifts multi-agent communication from fragile, redundant textual ping-pong into continuous tensor streams, eliminating intermediate token decoding while preserving specialized model roles.
- **Residual Shortcuts Ensure Gradient Fidelity**: Solves the long-standing challenge of multi-agent co-training by mathematically bounding the Jacobian norm away from zero, preventing gradient vanishing across multi-agent interaction loops.
- **Ultra-Efficient System-Level Co-Adaptation**: Adapts an entire heterogeneous collective by fine-tuning merely 0.31% auxiliary parameters, establishing an accessible paradigm for self-improving agent swarms.

## Limitations & Future Work
- **Requirement for White-Box Model Weights**: Operates directly on transformer internal hidden states and embedding matrices, precluding direct black-box integration with commercial API endpoints (e.g., GPT-4o or Claude 3.5 Sonnet).
- **Static Recurrence and Fixed Step Lengths**: The current design uses predefined step lengths $m$ and round counts $r$; implementing adaptive early-exit mechanisms conditioned on problem difficulty presents a natural next step.
- **Extension Beyond Linguistic and Code Reasoning**: While proven across symbolic, search, and algorithmic domains, scaling latent recursive loops to continuous perception-action cycles in robotics and embodied multimodal agents warrants exploration.

## Related Work & Insights
- **vs TextGrad / Sirius**: Natural-language feedback frameworks optimize prompts through coarse textual critiques with high token latency; RecursiveMAS utilizes continuous backpropagation through hidden layers, enabling higher-fidelity credit assignment.
- **vs Mixture-of-Agents (MoA)**: MoA stacks feed-forward layers with full text regeneration at each stage; RecursiveMAS forms a closed-loop recurrent circuit that recycles parameters in latent space, achieving superior parameter efficiency and throughput.
- **vs LoopLM / Single-Model RLMs**: Looped language models execute recurrence within a single homogenous model; RecursiveMAS generalizes recursive computation to heterogeneous multi-agent topologies spanning diverse model architectures.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Extends single-model latent recursion to heterogeneous multi-agent systems with closed-loop gradient co-optimization.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across 9 benchmarks, 4 collaboration patterns, extensive scaling studies, and theoretical dynamics.
- Writing Quality: ⭐⭐⭐⭐⭐ Well-structured narrative with rigorous mathematical derivations and intuitive visualizations.
- Value: ⭐⭐⭐⭐⭐ Delivers a practical, low-overhead blueprint for scaling agent collaboration without token bloat or gradient decay.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Mental-Models for Multi-Agent Systems](https://en.papernotes.org/NeurIPS2026/llm_agent/mental_models_for_multi_agent_systems/)
- [\[NeurIPS 2026\] Colosseum: Auditing Collusion in Cooperative Multi-Agent Systems](colosseum_auditing_collusion_in_cooperative_multi_agent_systems.md)
- [\[NeurIPS 2026\] Recursive Semantic Divergence for LLM Agent Consistency](https://en.papernotes.org/NeurIPS2026/llm_agent/recursive_semantic_divergence_for_llm_agent_consistency/)
- [\[NeurIPS 2026\] The Best-Laid SCHEMEs: Coordinated Sabotage and Monitoring in Multi-Agent Systems](the_best_laid_schemes_coordinated_sabotage_and_monitoring_in_multi_agent_systems.md)
- [\[NeurIPS 2026\] VerifyMAS: Hypothesis Verification for Failure Attribution in LLM Multi-Agent Systems](verifymas_hypothesis_verification_for_failure_attribution_in_llm_multi_agent_sys.md)

</div>

<!-- RELATED:END -->
