---
title: >-
  [Paper Note] Recursive Multi-Agent Systems
description: >-
  [NeurIPS 2026][llm_agent][Recursive Multi-Agent Systems] Formulates multi-agent collaboration as a unified latent-space recursive computation loop via lightweight RecursiveLink modules and inner-outer loop training, achieving +8.3% average accuracy gain with 1.2x-2.4x speedup and 34.6%-75.6% token reduction.
tags:
  - NeurIPS 2026
  - llm_agent
  - Multi-Agent Systems
  - Latent Collaboration
  - Recursive Language Models
date: 2026-12-01
content_hash: 2604259170000000
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_agent/recursive_multi-agent_systems/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_agent/recursive_multi-agent_systems/) for clean math rendering, diagrams, and cross-venue search.

# Recursive Multi-Agent Systems

**Conference**: NeurIPS 2026  
**arXiv**: [2604.25917](https://arxiv.org/abs/2604.25917)  
**Paper**: [https://arxiv.org/abs/2604.25917](https://arxiv.org/abs/2604.25917)  
**Code**: [https://recursivemas.github.io](https://recursivemas.github.io)  
**Area**: LLM Agent  
**Keywords**: Multi-Agent Systems, Recursive Language Models, Latent Space Collaboration, System Co-Optimization, Cross-Model Representation Transfer  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_agent/recursive_multi-agent_systems/](https://en.papernotes.org/NeurIPS2026/llm_agent/recursive_multi-agent_systems/)  

## TL;DR
RecursiveMAS casts multi-agent collaboration as a unified latent-space recursive computation loop, connecting heterogeneous agents via lightweight two-layer residual projection modules (RecursiveLink) and an inner-outer loop optimization algorithm to achieve stable end-to-end co-evolution while slashing token and runtime overhead.

## Background & Motivation
Single language models often fall short when addressing intricate multi-step reasoning due to bounded parameter capacity, myopic generation, and inefficient exploration of large solution spaces. Orchestrating specialized models into a Multi-Agent System (MAS) has emerged as a dominant paradigm to transcend individual model limitations through complementary division of labor. Existing multi-agent frameworks typically deploy agents into sequential chains, mixture-of-experts ensembles, or multi-turn deliberation loops. However, these systems face two fundamental bottlenecks. Operationally, agents interact strictly through natural language text, forcing downstream agents to wait for upstream models to finish complete auto-regressive decoding, which incurs heavy latency and massive token consumption across rounds. From an optimization standpoint, adaptation is typically restricted to prompt engineering or independently fine-tuning individual agents, failing to co-evolve the system as a coordinated whole while full parameter updates across all agents remain computationally prohibitive.

The core tension underlying these shortcomings is that text mediation introduces discrete sampling and non-differentiable bottlenecks into multi-agent interaction, imposing high vocabulary-space projection overhead and causing severe gradient vanishing during multi-turn recursive credit assignment. Recently, looped or recursive language models (RLMs) have opened an orthogonal scaling dimension by iteratively reusing the same parameter block over continuous latent states to deepen reasoning. However, this recursive computation principle has remained strictly confined to intra-model layer sharing.

This paper tackles this gap by extending recursive computation from a single model to system-level multi-agent interaction, treating each heterogeneous agent as a functional layer in a unified recursive network. **Core idea: formulate multi-agent collaboration as a closed-loop latent-space recursive computation (RecursiveMAS) linked by lightweight residual projection modules (RecursiveLink) and trained via an inner-outer loop optimization scheme, eliminating intermediate text decoding while preserving stable gradient flow across recursion rounds.**

## Method

### Overall Architecture
RecursiveMAS conceptualizes the entire multi-agent system as a continuous latent-space recurrent computation stream. Given a multi-agent collective $\mathcal{A}=\{A_1, \dots, A_N\}$ composed of heterogeneous models, agents collaborate directly via last-layer hidden states rather than discrete text strings. The pipeline consists of three sequential stages: intra-agent auto-regressive latent thought generation, inter-agent latent state projection and transfer, and closed-loop recursion with final-round textual decoding. Throughout intermediate collaboration rounds, all representations stay entirely within the continuous latent manifold, and only the final agent in the terminal recursion round decodes textual output for user consumption.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input Question x and Agent Instructions"] --> B["Stage 1: Intra-Agent Latent Thought Generation<br/>Inner residual projection loops continuous hidden states"]
    B --> C["Stage 2: Cross-Agent Latent State Transfer<br/>Outer projection aligns dimensions and semantic spaces"]
    C --> D["Stage 3: Closed-Loop Recurrent Iteration & Decoding<br/>Terminal state fed back to first agent; final round decodes"]
    D -->|recursion round r < n| B
    D -->|final recursion round r = n| E["Final Text Answer y"]
```

### Key Designs

**1. Intra-Agent Latent Thought Generation: Bypassing High-Dimensional Vocabulary Decoding**

To eliminate the latency and token overhead of mapping intermediate states to vocabulary logits during multi-step reflection, RecursiveMAS equips each agent $A_i$ with an inner RecursiveLink ($\mathcal{R}_{\text{in}}$). During auto-regressive latent thought generation, the last-layer hidden state $h_t \in \mathbb{R}^{d_h}$ bypasses the language model head and is directly mapped back into the input embedding space through a two-layer residual projection:

$$\mathcal{R}_{\text{in}}(h_t) = h_t + W_2\,\sigma(W_1 h_t)$$

where $W_1 \in \mathbb{R}^{d_m \times d_h}$ and $W_2 \in \mathbb{R}^{d_h \times d_m}$ are linear layers, and $\sigma(\cdot)$ is the GELU activation function. The identity residual connection preserves native semantic foundations, while the non-linear branch captures the distributional shift from deep contextual representations back to shallow input embeddings. The agent unrolls this recurrence for $m$ continuous steps to produce a latent thought sequence $H_{A_i} = [h_t, h_{t+1}, \dots, h_{t+m}]$.

**2. Cross-Agent Latent State Transfer: Bridging Disparate Model Architectures and Dimensions**

To enable seamless interaction across heterogeneous agent models with distinct hidden dimensions and representation spaces, RecursiveMAS introduces the outer RecursiveLink ($\mathcal{R}_{\text{out}}$). When transmitting latent thoughts from agent $A_i$ to agent $A_j$, $\mathcal{R}_{\text{out}}$ incorporates an additional projection matrix $W_3 \in \mathbb{R}^{d_{h_j} \times d_{h_i}}$ along the residual path:

$$\mathcal{R}_{\text{out}}(h) = W_3 h + W_2\,\sigma(W_1 h)$$

The linear matrix $W_3$ directly projects source vectors into the target dimension space $d_{h_j}$, while the parallel non-linear branch refines cross-architecture semantic alignment. The receiving agent $A_j$ concatenates its instruction embeddings $E_{A_j}$ with the transformed latent sequence $E_{A_j} \oplus \mathcal{R}_{\text{out}}(H_{A_i})$, establishing direct, low-latency cross-agent conditioning.

**3. Closed-Loop Recurrent Iteration & Decoding: System-Wide Co-Evolution with Stable Gradient Flow**

To allow multi-agent systems to evolve beyond one-pass directed acyclic pipelines, the latent outputs of the terminal agent $A_N$ are routed back to the initial agent $A_1$ through the combined RecursiveLink, closing the multi-agent recursive loop $\mathcal{S}^{(0)} \xrightarrow{H^{(1)}} \dots \xrightarrow{H^{(n)}} \mathcal{S}^{(n)}$. Across intermediate rounds $r < n$, the system deliberates and refines reasoning states purely in latent space. Only upon reaching the final round $r = n$ does agent $A_N$ apply its un-embedding head to produce the final textual response.

Theoretical runtime analysis demonstrates that while text-based recursive MAS incurs a per-round complexity of $\Theta(N(m|V|d_h + (t+m)d_h^2 + (t+m)^2 d_h))$, RecursiveMAS lowers this to $\Theta(N(md_h^2 + (t+m)d_h^2 + (t+m)^2 d_h))$ by substituting vocabulary projection with residual transformation. Given $d_h \ll |V|$ in modern LLMs ($d_h \approx 2048 \sim 4096$ vs $|V| \ge 150{,}000$), latent recurrence achieves significant computational speedups. Furthermore, regarding learning dynamics, text-based multi-turn interactions suffer from gradient vanishing as the Jacobian norm shrinks with token entropy $\|\partial \mathcal{R}_{\text{text}}(h) / \partial h\|_2 \le O(\epsilon) \ll 1$. In contrast, the residual Jacobian $J = I + W_2 \Sigma' W_1$ of RecursiveLink maintains a stable norm under Kaiming initialization:

$$\left\|\frac{\partial \mathcal{R}(h)}{\partial h}\right\|_2 \ge \Omega\left(1 - \sqrt{\frac{1}{d_h} \log \frac{1}{\delta}}\right)$$

This guarantees non-vanishing credit assignment across recursion rounds and heterogeneous models during whole-system backpropagation.

### Loss & Training
The framework is optimized via an Inner-Outer Loop training algorithm that decouples model-level warm-starting from system-level end-to-end alignment:

1. **Model-Level Inner-Loop Warm-Up**: Freezing all agent parameters, each agent's $\mathcal{R}_{\text{in}}$ is trained in parallel. Using training ground truth $y$ passed through the agent's input embedding layer $\text{Emb}_{\theta_i}(y)$ as target representations, the inner link optimizes a cosine similarity objective:
$$\mathcal{L}_{\text{in}} = 1 - \cos(\mathcal{R}_{\text{in}}(H), \text{Emb}_{\theta_i}(y))$$
aligning generated latent thoughts with valid input semantics without explicit decoding.

2. **System-Level Outer-Loop Co-Optimization**: With all base LLMs remaining frozen, the entire multi-agent computation graph is unrolled over $n$ recursion rounds. The outer links $\mathcal{R}_{\text{out}}$ are jointly updated using cross-entropy loss applied to the final output:
$$\mathcal{L}_{\text{out}} = \text{CE}\left(\mathcal{S}^{(n)}(\mathcal{S}^{(n-1)}(\dots \mathcal{S}^{(1)}(x))), y\right)$$
Gradients backpropagate through the entire recursive computational trace, optimizing cross-agent communication channels with minimal trainable parameters (only 0.31% of the system total).

## Key Experimental Results

### Main Results
RecursiveMAS was evaluated against text-based recursive collaboration (Recursive-TextMAS) across 9 benchmarks covering mathematical reasoning (MATH500, AIME2025, AIME2026), science/medicine (GPQA-Diamond, MedQA), and code generation (LiveCodeBench) across recursion rounds $r \in \{1, 2, 3\}$ under the Scaled configuration (Gemma3-4B-it / Llama3.2-3B-it / Qwen3.5-4B).

| Benchmark | Metric | Recursive-TextMAS ($r=1$) | RecursiveMAS ($r=1$) | Recursive-TextMAS ($r=3$) | RecursiveMAS ($r=3$) | Gain / Efficiency ($r=3$) |
|---|---|---|---|---|---|---|
| MATH500 (Scaled) | Acc. (%) / Time (s) | 84.2 / 2401 | 86.3 / 1701 | 85.8 / 6010 | **88.2** / **2320** | +2.4% / 2.6× speedup |
| AIME2025 (Scaled) | Pass@10 (%) / Tokens | 71.3 / 9397 | 80.0 / 6338 | 73.3 / 23651 | **86.7** / **5342** | +13.4% / -77.4% tokens |
| AIME2026 (Scaled) | Pass@10 (%) / Time (s) | 76.7 / 9376 | 82.7 / 8134 | 74.7 / 19678 | **86.0** / **9623** | +11.3% / 2.0× speedup |
| GPQA-Diamond (Scaled) | Acc. (%) / Tokens | 61.5 / 3693 | 63.1 / 2675 | 58.6 / 8091 | **66.2** / **2524** | +7.6% / -68.8% tokens |
| MedQA (Scaled) | Acc. (%) / Time (s) | 76.1 / 1522 | 78.2 / 1348 | 77.1 / 3922 | **79.3** / **1912** | +2.2% / 2.1× speedup |
| LiveCodeBench (Scaled) | Acc. (%) / Tokens | 38.5 / 3154 | 40.1 / 2198 | 36.5 / 7078 | **42.8** / **2247** | +6.3% / -68.3% tokens |

When benchmarked against alternative multi-agent and recursive paradigms at $r=3$, RecursiveMAS achieves 88.0% on MATH500 (vs TextGrad 84.9%, LoopLM 84.6%), 86.7% on AIME2025 (vs TextGrad 73.3%, LoopLM 66.7%), 86.7% on AIME2026 (vs Single-Agent Full-SFT 76.7%), and 66.2% on GPQA-Diamond (vs MoA 47.6%, TextGrad 62.5%).

### Ablation Study
Architectural variations of RecursiveLink and the length of latent thought steps $m$ were ablated under the Scaled sequential configuration.

| Configuration / Latent Steps | MATH500 Acc. (%) | GPQA-Diamond Acc. (%) | LiveCodeBench Acc. (%) | Description |
|---|---|---|---|---|
| **Res + 2-Layer (Ours, Full)** | **88.0** | **66.2** | **42.9** | Two-layer projection with residual link |
| 1-Layer (No residual) | 84.4 | 63.2 | 40.1 | Direct single linear layer, semantic degradation |
| Res + 1-Layer | 86.7 | 65.3 | 41.4 | Single layer with residual; retains baseline semantics |
| 2-Layer (No residual) | 85.6 | 64.5 | 40.5 | Two layers without skip connection; lags behind Res+1L |
| Latent steps $m=0$ | 83.3 | 61.4 | 38.1 | Zero latent thinking steps inside agents |
| Latent steps $m=32$ | 85.2 | 62.8 | 40.7 | Moderate internal latent reflection |
| Latent steps $m=80$ (Saturation) | 86.8 | 64.2 | 42.5 | Performance stabilizes beyond 80 steps |

Resource efficiency analysis further highlights that RecursiveMAS requires only 15.29 GB peak GPU memory, 13.12M trainable parameters (0.31%), and $4.27 estimated training cost, attaining 74.9% average accuracy across tasks—substantially outperforming LoRA (21.67 GB, 15.92M parameters, $6.64, 66.9% accuracy) and Full-SFT (41.40 GB, 4.21B parameters, $9.67, 68.6% accuracy).

### Key Findings
- **Divergent Recursion Scaling Behavior**: Text-based recursive MAS suffers from performance plateauing or regression as recursion deepens due to context pollution (e.g., AIME2026 drops from 76.7% at $r=1$ to 74.7% at $r=3$). In contrast, RecursiveMAS exhibits clean, monotonic performance scaling (+3% to +8% from $r=1$ to $r=3$) alongside growing runtime speedup (from 1.2× to 2.4×).
- **Residual Connections Are Non-Negotiable**: Adding a residual connection to a 1-layer projection elevates GPQA-Diamond accuracy from 63.2% to 65.3%, outperforming a plain 2-layer network without skip connections (64.5%), proving that preserving the original semantic manifold is crucial.
- **Topological Generalizability**: RecursiveMAS seamlessly extends beyond sequential pipelines: achieving a +6.2% gain over domain specialists in Mixture-Style, +4.8% over standalone tool agents in Deliberation-Style, and boosting the Learner by +8.0% in Distillation-Style while retaining a 1.5× speed advantage over the Expert.

## Highlights & Insights
- **Unifying Multi-Agent Systems and Recursive Computing**: Expands the recursive language model principle from single-model intra-layer recurrence to system-level inter-agent collaboration, treating heterogeneous agents as functional layers in a unified recurrent architecture.
- **Continuous Latent Communication Pipeline**: Employs an ultra-lightweight residual projection module (RecursiveLink) to eliminate vocabulary projection bottlenecks, dramatically reducing end-to-end inference latency and slashing token usage by up to 75.6%.
- **Differentiable Global Credit Assignment**: Establishes theoretical and empirical proof that residual latent recursion prevents gradient vanishing across multi-agent cycles, enabling end-to-end system co-optimization with only 0.31% trainable parameters.

## Limitations & Future Work
- **Opaque Interpretability**: Intermediate agent deliberation occurs strictly within continuous latent embeddings, eliminating the human-readable trace logs typical of conventional multi-agent conversation.
- **Static Computation Budgets**: The current framework relies on fixed latent thought lengths ($m$) and static recursion rounds ($n$), lacking dynamic early-stopping or problem-difficulty-adaptive routing.
- **Future Directions**: Developing adaptive halting mechanisms for dynamic recursion depths and exploring linear probing techniques to decode interpretability markers from latent communication channels.

## Related Work & Insights
- **vs TextGrad / MoA**: TextGrad relies on natural language feedback for discrete prompt tuning, while MoA relies on discrete multi-layer text aggregation. RecursiveMAS operates completely in continuous latent space, providing end-to-end differentiable credit assignment, 1.2×-2.4× inference acceleration, and up to 75.6% token savings.
- **vs LoopLM / RLM**: Looped language models explore weight-tied layer reuse within a single model. RecursiveMAS generalizes this paradigm to heterogeneous multi-agent systems, integrating disparate model families (Qwen, Llama, Gemma, Mistral) into a cohesive recursive loop.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ [Extends recursive scaling laws from intra-model loops to heterogeneous multi-agent systems]
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ [Evaluated across 9 benchmarks, 4 distinct collaboration topologies, with extensive complexity and stability proofs]
- Writing Quality: ⭐⭐⭐⭐⭐ [Rigorous theoretical formulation, clear architectural narratives, and well-structured empirical ablations]
- Value: ⭐⭐⭐⭐⭐ [Provides a practical, highly efficient blueprint for scaling agentic systems without the prohibitive latency of text decoding]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Mental-Models for Multi-Agent Systems](https://en.papernotes.org/NeurIPS2026/llm_agent/mental-models_for_multi-agent_systems/)
- [\[NeurIPS 2026\] UMAS: System-Level Uncertainty Quantification for Multi-Agent LLM Systems](https://en.papernotes.org/NeurIPS2026/llm_agent/umas_system-level_uncertainty_quantification_for_multi-agent_llm_systems/)
- [\[NeurIPS 2026\] Iterative Critique-and-Routing Controller for Multi-Agent Systems with Heterogeneous LLMs](https://en.papernotes.org/NeurIPS2026/llm_agent/iterative_critique-and-routing_controller_for_multi-agent_systems_with_heterogen/)
- [\[NeurIPS 2026\] VerifyMAS: Hypothesis Verification for Failure Attribution in LLM Multi-Agent Systems](verifymas_hypothesis_verification_for_failure_attribution_in_llm_multi-agent_sys.md)
- [\[NeurIPS 2026\] MAGE: Multi-Agent Self-Evolution with Co-Evolutionary Knowledge Graphs](https://en.papernotes.org/NeurIPS2026/llm_agent/mage_multi-agent_self-evolution_with_co-evolutionary_knowledge/)

</div>

<!-- RELATED:END -->
