---
title: >-
  [Paper Note] LatentEvolve: Self-Evolving Test-Time Scaling in Latent Space
description: >-
  [EMNLP2026][LLM Agent][Test-time Scaling] LatentEvolve introduces a biologically-inspired complementary learning framework alternating fast daytime episodic momentum transfer with slow nighttime parametric consolidation in latent space for unsupervised self-evolving test-time scaling.
tags:
  - EMNLP2026
  - LLM Agent
  - Test-time Scaling
  - Latent Space Reasoning
  - Complementary Learning Systems
date: 2026-11-10
content_hash: 29ae98ab8f0155aa
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/EMNLP2026/llm_agent/latentevolve_self_evolving_test_time_scaling_in_llms_via_latent_trajector/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/EMNLP2026/llm_agent/latentevolve_self_evolving_test_time_scaling_in_llms_via_latent_trajector/) for clean math rendering, diagrams, and cross-venue search.

# LatentEvolve: Self-Evolving Test-Time Scaling in Latent Space

**Conference**: EMNLP 2026  
**Paper**: [ACL Anthology](https://aclanthology.org/2026.emnlp-main.1263/)  
**Code**: [https://github.com/jins7/LatentEvolve](https://github.com/jins7/LatentEvolve)  
**Area**: LLM Agent  
**Keywords**: test-time scaling, latent space reasoning, complementary learning systems, self-evolving agents, momentum transfer  
**Web**: [https://en.papernotes.org/EMNLP2026/llm_agent/latentevolve_self_evolving_test_time_scaling_in_llms_via_latent_trajector/](https://en.papernotes.org/EMNLP2026/llm_agent/latentevolve_self_evolving_test_time_scaling_in_llms_via_latent_trajector/)  

## TL;DR
Inspired by cognitive science's Complementary Learning Systems (CLS), LatentEvolve establishes an unsupervised self-evolving test-time scaling framework that alternates fast daytime episodic momentum transfer with slow nighttime parametric consolidation via a compact latent weaver, enabling frozen LLMs to learn how to scale computation across diverse tasks.

## Background & Motivation
As Large Language Models (LLMs) confront increasingly demanding challenges across multi-step mathematical derivations, complex code synthesis, and competitive scientific reasoning, the conventional paradigm of training-time scaling—persistently scaling pre-training corpora and parameter size—is encountering severe physical bottlenecks, including surging financial costs and the imminent exhaustion of high-quality human tokens. In response, recent research attention has pivoted toward test-time scaling (TTS), which seeks to amplify reasoning prowess during inference without modifying frozen backbone weights. Dominant approaches either explore parallel sampling with consensus aggregation, iterative verbal self-correction in natural language, or searching for continuous steering vectors within the hidden representation space. However, existing TTS methodologies overwhelmingly treat each incoming query as an isolated event: the valuable exploration trajectories and optimization journeys uncovered while resolving one task are discarded immediately upon emitting the answer, preventing models from progressively learning how to scale more effectively through accumulated experience.

This static independence highlights a fundamental dilemma in current test-time computing: how to achieve agile, instance-level adaptation while simultaneously building durable, generalizable reasoning schemas across tasks. Directly performing online fine-tuning on massive backbones at inference time is computationally prohibitive, introduces catastrophic forgetting, and destabilizes existing capabilities. Conversely, relying on discrete natural language external memory stores (such as reflection scratchpads or interaction logs) suffers from substantial retrieval latency, rigid token window constraints, and high vulnerability to discrete phrasing drift, making continuous optimization trajectories hard to reuse. Developing an architecture that keeps the primary language model strictly frozen, while continuously distilling high-performing latent exploration trajectories into compact, reusable procedural skills, represents the core unresolved challenge for self-evolving agents.

To resolve this bottleneck, this paper draws conceptual inspiration from the Complementary Learning Systems (CLS) theory in cognitive neurobiology: the human brain balances a fast-learning hippocampus that rapidly encodes specific episodic experiences during active waking periods with a slow-learning neocortex that consolidates accumulated episodic traces into structured, procedural schemas during sleep. **Core idea: establish LatentEvolve, a dual-phase test-time scaling architecture that mirrors CLS dynamics in latent space, where daytime scaling conducts instance-specific policy-gradient refinement initialized by weighted episodic momentum transfer, and periodic nighttime scaling distills high-confidence trajectories into a compact latent weaver through experience replay without requiring external supervision or ground-truth labels.**

## Method

### Overall Architecture
The operational pipeline of LatentEvolve decomposes the incoming query stream into a perpetual, interleaved cycle of "Daytime Episodic Scaling" and "Nighttime Deliberative Consolidation." The primary backbone LLM $\pi_\theta$ remains completely frozen throughout both phases. During the daytime phase, for each incoming query $c_i$, a base latent representation $z_{\text{base},i}$ is constructed from the truncated prefix of greedy decoding hidden states. A compact auxiliary model, the Latent Weaver ($W_\psi$), injects procedural priors accumulated from previous nighttime consolidation phases to produce an improved base representation $z'_{\text{base},i}$. The system then queries an episodic buffer $\mathcal{M}$ to retrieve topologically similar problem traces, computing a weighted momentum transfer that offsets the initial state into a high-potential latent initialization $z_{0,i}$. Next, an instance-level self-rewarding policy gradient search optimizes $z_{0,i}$ along five internal evaluation dimensions until convergence, producing the final steering vector $z^*_i$ that conditions the ultimate response generation. When the self-evaluated response exceeds an admission confidence threshold $\tau$, the resulting experience triplet is preserved in $\mathcal{M}$. Every $T$ queries (e.g., $T=200$), the system enters the nighttime phase: $W_\psi$ undergoes unsupervised experience replay training on the buffered triplets via mean squared reconstruction error, after which the buffer is refreshed, preparing the framework for subsequent daytime reasoning with enhanced procedural instincts.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input Query ci and Backbone Prefix Latent"] --> B["Stage 1: Latent Weaver Initial Prior Projection<br/>Compact model W_ψ outputs procedural prior z'_base"]
    B --> C["Stage 2: Associative Retrieval & Weighted Momentum Transfer<br/>Inject historical trajectory shifts Δz_j from episodic buffer"]
    C --> D["Stage 3: Self-Supervised Policy Gradient Refinement<br/>Five-criterion self-reward guides ascent to optimal z*_i"]
    D --> E["Stage 4: Confidence-Gated Episodic Archiving<br/>Admit triplet to buffer M if expected quality >= τ"]
    E -->|Triggered every T=200 instances| F["Stage 5: Nighttime Experience Replay Consolidation<br/>Distill episodic trajectories into W_ψ parameters via MSE"]
    F -->|Inject updated procedural prior into next cycle| B
```

### Key Designs

**1. Latent Weaver Initial Prior Projection: Parameterizing Procedural Reasoning Instincts**
Standard latent-space search methods suffer from blind cold starts when encountering new queries, as they must initialize optimization from uncalibrated embeddings or generic greedy prefix states, demanding extensive gradient iterations. To provide instantaneous high-level guidance, LatentEvolve incorporates a lightweight language model (instantiated as Qwen-2.5-1.5B) designated as the Latent Weaver $W_\psi$. When receiving query $c_i$, the frozen backbone produces a raw base latent state by truncating the first $L'=15$ hidden vectors from greedy decoding: $z_{\text{base},i} = H_\theta(c_i)_{1:L'}$. Once trained through nighttime consolidation, the weaver directly processes the query context embedding $e_{c_i}$ alongside $z_{\text{base},i}$ to project a calibrated procedural base state:
$$z'_{\text{base},i} = W_\psi(e_{c_i}, z_{\text{base},i})$$
This parameterizes across-task reasoning regularities into an instant continuous transformation, allowing new queries to bypass random exploration and begin from a structured reasoning schema.

**2. Associative Retrieval & Weighted Momentum Transfer: Conflict-Free Trajectory Reuse**
While the weaver imparts global procedural intuition, individual problems exhibit unique local semantic nuances that benefit from recalling concrete past experiences. However, naively averaging the retrieved final optimal latent states $z^*_j$ risks severe interference: disparate problem contexts often possess conflicting optimal geometries in hidden space, causing direct interpolation to degenerate into uninformative regions. To circumvent this, LatentEvolve prioritizes the optimization journey rather than static end states, formulating the past learning trajectory as an optimization momentum $\Delta z_j = z^*_j - z_{\text{base},j}$. Given query embedding $e_{c_i}$, the system queries episodic buffer $\mathcal{M}$ to extract the Top-$k$ nearest triplets $N_k(c_i)$ via cosine similarity, performing Softmax-normalized weighted aggregation:
$$z_{0,i} = z'_{\text{base},i} + \sum_{j \in N_k(c_i)} \alpha_j \Delta z_j, \quad \alpha_j \propto \exp(S(e_{c_i}, e_{c_j}))$$
By transferring dynamic optimization vectors rather than static coordinates, this mechanism safely transfers proven reasoning directions without corrupting context-specific semantic grounding.

**3. Self-Supervised Policy Gradient Refinement: Label-Free Latent Space Guidance**
Although $z_{0,i}$ resides within a promising manifold, it is not perfectly specialized to the fine-grained logical constraints of $c_i$. In real-world test-time deployments, external supervision or ground-truth rewards are strictly unavailable. LatentEvolve resolves this by employing the frozen backbone $\pi_\theta$ as its own multi-dimensional judge, calculating a self-reward score $Q(y) \in [0, 1]$ over candidate answers $y$ across five weighted dimensions: answer correctness $s_{\text{ans}}$, task comprehension $s_{\text{comp}}$, calculation validity $s_{\text{calc}}$, format conformity $s_{\text{form}}$, and explanation clarity $s_{\text{clar}}$ (with weights $1:1:1:2:2$). Under candidate latent state $z_k$, the backbone samples $M=8$ rollouts to estimate the objective gradient via the REINFORCE policy gradient estimator:
$$\nabla_{z_k} J(z_k) \approx \frac{1}{M} \sum_{m=1}^M Q(y^{(m)}) \nabla_{z_k} \log p(y^{(m)} \mid c_i, z_k; \theta)$$
The latent state iteratively updates via gradient ascent $z_{k+1} \leftarrow z_k + \eta \nabla_{z_k} J(z_k)$ with step size $\eta=0.3$, terminating upon reaching $K=10$ steps or when the expected reward fails to increase for 3 successive rounds, outputting final steering vector $z^*_i$.

**4. Confidence-Gated Episodic Archiving & Nighttime Replay: Noise-Resilient Memory Consolidation**
Self-rewarding mechanisms inherently carry risk: model misjudgments could admit hallucinatory or corrupt trajectories into memory, leading to cumulative self-poisoning over time. LatentEvolve introduces an explicit confidence gate: an experience triplet $(e_{c_i}, z_{\text{base},i}, z^*_i)$ is admitted to buffer $\mathcal{M}$ if and only if the empirical expectation of rollout rewards under the final latent vector meets or exceeds threshold $\tau=0.5$:
$$\mathbb{E}[Q(y^{(M)}_k)] = \frac{1}{M} \sum_{k=1}^M Q(y^{(M)}_k) \ge \tau$$
Every $T=200$ test queries, the framework enters nighttime consolidation, freezing daytime inference to update the latent weaver parameters $\psi$ by minimizing the mean squared reconstruction loss on accumulated buffer triplets:
$$\mathcal{L}(\psi) = \mathbb{E}_{(e_{c_j}, z_{\text{base},j}, z^*_j) \sim \mathcal{M}} \left\| W_\psi(e_{c_j}, z_{\text{base},j}) - z^*_j \right\|_2^2$$
Following consolidation, buffer $\mathcal{M}$ is cleared to prevent unbounded memory footprint growth. This periodic distillation transforms fragile, scattered episodic traces into robust, transferable procedural intelligence.

### Loss & Training
During the inference phase, all backbone model parameters $\theta$ remain strictly frozen; only the auxiliary continuous latent sequence $z \in \mathbb{R}^{L' \times d}$ ($L'=15$, learning rate $\eta=0.3$, max iterations $K=10$, rollouts $M=8$) is updated on the fly via policy gradient ascent. Nighttime consolidation exclusively updates the compact latent weaver $W_\psi$ (Qwen-2.5-1.5B) via standard AdamW optimization using the mean squared error objective $\mathcal{L}(\psi)$, triggered every $T=200$ test queries with an experience gate of $\tau=0.5$.

## Key Experimental Results

### Main Results
Evaluated across eight benchmarks spanning General QA, Mathematical Reasoning, Scientific Reasoning, and Medical Clinical QA, LatentEvolve is benchmarked against 13 baselines, including prompting, verifiable/self-rewarding RL, latent steering, and test-time scaling methods. The table below presents accuracy (%) on Qwen2.5-7B-Instruct:

| Benchmark | Domain | Vanilla | GRPO | LatentSeek | TTRL | LatentEvolve (Ours) | Relative Gain vs SOTA TTS |
|---|---|---|---|---|---|---|---|
| MMLU | General QA | 72.10 | 68.90 | 68.50 | 70.90 | **77.30** | +6.40% vs TTRL |
| GSM8K | Math Reasoning | 89.32 | 92.30 | 91.58 | 92.80 | **94.53** | +1.73% vs TTRL |
| MATH-500 | Math Reasoning | 75.73 | 78.20 | 75.60 | 77.39 | **80.55** | +3.16% vs TTRL |
| AIME 2024 | Hard Math | 11.84 | 18.49 | 14.06 | 23.33 | 20.56 | +8.72% vs Vanilla |
| AIME 2025 | Hard Math | 8.31 | 15.10 | 15.41 | 16.71 | **18.37** | +1.66% vs TTRL |
| SciBench | Sci Reasoning | 11.27 | - | 14.45 | 13.92 | **19.79** | +5.34% vs LatentSeek |
| GPQA | Sci Reasoning | 35.07 | 36.61 | 34.21 | 36.36 | **43.67** | +7.31% vs TTRL |
| JAMA Clinical | Med Reasoning | 47.72 | 51.62 | 50.40 | 49.16 | **52.94** | +1.32% vs GRPO |

### Cross-Backbone Generalization
To verify cross-architecture scalability, LatentEvolve is applied across five diverse LLM backbones spanning 3B to 12B parameters (reporting accuracy and absolute improvement $\Delta$ over vanilla baseline):

| Backbone | MMLU ($\Delta$) | GSM8K ($\Delta$) | MATH ($\Delta$) | SciBench ($\Delta$) | GPQA ($\Delta$) | JAMA ($\Delta$) | AIME24 ($\Delta$) | AIME25 ($\Delta$) |
|---|---|---|---|---|---|---|---|---|
| Llama-3.2-3B | 64.30 (+6.70) | 75.51 (+4.20) | 52.40 (+10.10) | 9.39 (+2.60) | 29.29 (+5.98) | 48.44 (+3.30) | 7.59 (+7.59) | 5.92 (+5.92) |
| Qwen2.5-7B | 77.30 (+5.20) | 94.53 (+5.21) | 80.55 (+4.82) | 19.79 (+8.52) | 43.67 (+8.60) | 52.94 (+5.22) | 20.56 (+8.72) | 18.37 (+10.06) |
| Qwen3-4B | 78.30 (+4.20) | 97.83 (+8.60) | 95.32 (+10.61) | 31.93 (+19.65) | 58.59 (+17.31) | 53.67 (+2.18) | 33.41 (+9.24) | 25.56 (+6.81) |
| Qwen3-8B | 79.80 (+4.60) | 98.21 (+7.69) | 97.11 (+10.18) | 10.83 (+4.47) | 46.18 (+6.71) | 54.60 (+1.52) | 40.13 (+11.09) | 27.78 (+7.92) |
| Gemma-3-12B | 77.60 (+2.10) | 92.79 (+3.56) | 89.32 (+4.52) | 18.93 (+8.09) | 47.20 (+6.72) | 55.06 (+5.56) | 32.75 (+9.23) | 26.23 (+7.96) |

### Ablation Study and Overhead Tracking
Systematic component removals and computational profiling highlight the necessity of dual-phase dynamics:

| Configuration / Setting | Benchmark & Backbone | Metric Value (%) | Drop vs Full | Computational Overhead / Training Diagnostics |
|---|---|---|---|---|
| Full LatentEvolve | SciBench ($L'=30$) | 33.4% | Base (0.0%) | Dual-phase fast-slow evolution |
| w/o Daytime (no momentum) | SciBench ($L'=30$) | 28.5% | -4.9% | Loses fast episodic neighborhood adaptation |
| w/o Nighttime (no weaver) | SciBench ($L'=30$) | 26.6% | -6.8% | Loses cross-cycle procedural consolidation |
| Periodic Iter 1 ($T=200$) | JAMA (Llama-3.2-3B) | 46.8% | -1.1% | Nighttime: 1.23h GPU, 127 samples consolidated |
| Periodic Iter 2 ($T=200$) | JAMA (Llama-3.2-3B) | 47.2% | -0.7% | Nighttime: 1.11h GPU, 133 samples consolidated |
| Periodic Iter 3 ($T=200$) | JAMA (Llama-3.2-3B) | 47.9% | +1.1% gain | Nighttime: 1.33h GPU, 139 samples consolidated |

### Key Findings
- **Nighttime consolidation is the primary driver of out-of-domain transfer**: Tracking the evolution of Gemma-3-12B sequentially processing MATH then MMLU reveals that two rounds of MATH problems boost in-domain math score from 57.6% to 78.6% while transferring a +6.6% zero-shot gain to the out-of-domain JAMA clinical benchmark. Isolating phases indicates that the initial nighttime consolidation alone contributes +4.5% to JAMA, compared to a mere +0.4% from daytime momentum, demonstrating that neural parameter consolidation synthesizes generalized reasoning schemas rather than surface-level heuristics.
- **Robust continual learning without catastrophic forgetting**: Sequential adaptation on diverse datasets does not degrade earlier capabilities. After processing two cycles of MMLU following initial MATH training, Gemma-3-12B's accuracy on MATH-500 does not drop, but instead improves slightly from 78.6% to 80.2%, showing positive cross-domain synergy in latent space.
- **Latent trajectory reasoning produces more concise outputs**: Token generation length statistics reveal that models guided by LatentEvolve generate reasoning chains that are 89% to 98% (averaging 92%~95%) the length of standard Chain-of-Thought solutions across GSM8K, MATH, and SciBench, demonstrating that continuous latent steering prunes verbose verbal exploration.

## Highlights & Insights
- **Bridging biological dual-memory architecture with test-time LLM scaling**: The framework provides an elegant computational embodiment of Complementary Learning Systems, isolating fast episodic adjustments in an agile memory buffer while distilling enduring structural knowledge into a compact parametric weaver.
- **Momentum transfer solves semantic interference in representation reuse**: Recognizing that identical latent coordinates cannot be blindly transferred across distinct queries, transferring the delta $\Delta z_j = z^*_j - z_{\text{base},j}$ successfully isolates the directional "search vector," preserving context grounding while borrowing optimization velocity.
- **Entirely label-free self-improving loop**: From five-dimensional self-evaluation during daytime gradient ascent to confidence-gated sample filtering for nighttime distillation, the entire system operates end-to-end without ground truth or external teacher supervision.

## Limitations & Future Work
- **Increased inference compute and latency**: Daytime policy gradient sampling ($M=8, K=10$) and periodic nighttime fine-tuning add measurable GPU time and energy overhead, posing latency challenges for hard real-time interactive systems.
- **Dependence on self-reward fidelity**: Because the system relies entirely on internal self-evaluation, any systematic blind spots, confidence calibration errors, or reward hacking tendencies in the frozen backbone can pollute the experience buffer if threshold $\tau$ fails to filter them.
- **Scope bounded to formal reasoning**: Current experiments focus strictly on structured QA, mathematical derivations, and clinical benchmarks with verifiable ground truths; evaluating performance on open-ended creative dialogues, long-horizon tool orchestration, or multimodal agent actions remains an open challenge.

## Related Work & Insights
- **vs LatentSeek & SoftCoT**: While LatentSeek and SoftCoT pioneer latent space search and continuous reasoning tokens, they execute optimization in total isolation for each query, starting from scratch every time. LatentEvolve introduces an evolving memory and consolidation cycle, allowing TTS capability itself to accumulate across time.
- **vs TTRL & Test-Time Training (TTT)**: Test-time reinforcement learning and conventional TTT approaches directly update parameters or adapters of the massive backbone model, risking catastrophic drift and incurring high memory state overhead. LatentEvolve keeps the backbone strictly frozen and offloads consolidation to a compact 1.5B auxiliary model.
- **vs Natural Language Memory Agents (Reflexion, ExpeL)**: Discrete text-based memory stores append retrospective reflections into the prompt context, which saturates attention context windows and introduces high prompt engineering fragility. LatentEvolve performs memory operations directly in dense latent space, maintaining high informational compactness.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Pioneering implementation of Complementary Learning Systems for self-evolving test-time computation in continuous latent space.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluations across eight authoritative benchmarks, five heterogeneous model backbones, continual learning trajectories, and latent geometric cluster distances.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous conceptual formulation, clear mathematical exposition, and disciplined adherence to cognitive analogies.
- Value: ⭐⭐⭐⭐⭐ Establishes a viable, unsupervised blueprint for lifelong self-improving foundation agents operating under frozen inference constraints.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] GTA1: GUI Test-time Scaling Agent](../../ICLR2026/llm_agent/gta1_gui_test-time_scaling_agent.md)
- [\[ICLR 2026\] Pushing Test-Time Scaling Limits of Deep Search with Asymmetric Verification](../../ICLR2026/llm_agent/pushing_test-time_scaling_limits_of_deep_search_with_asymmetric_verification.md)
- [\[ACL 2025\] METAL: A Multi-Agent Framework for Chart Generation with Test-Time Scaling](../../ACL2025/llm_agent/metal_a_multi-agent_framework_for_chart_generation_with_test-time_scaling.md)

</div>

<!-- RELATED:END -->
