---
title: >-
  [Paper Note] Procedural Memory Distillation: Online Reflection for Self-Improving Language Models
description: >-
  [NeurIPS 2026][Model Compression][procedural memory] Addressing the limitation of reinforcement learning with verifiable rewards (RLVR) and self-distillation methods that discard episode-level experiences, this paper proposes Procedural Memory Distillation (PMD), which constructs a three-level procedural memory hierarchy (experience, insight, behavior) that co-evolves with the policy online, distilling cross-episode reflection into model weights via reverse-KL to achieve nati…
tags:
  - "NeurIPS 2026"
  - "Model Compression"
  - "procedural memory"
  - "online reflection"
  - "self-distillation"
  - "reinforcement learning"
  - "co-evolution"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/model_compression/procedural_memory_distillation_online_reflection_for_self-improving_language_mod/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/model_compression/procedural_memory_distillation_online_reflection_for_self-improving_language_mod/) for clean math rendering, diagrams, and cross-venue search.

# Procedural Memory Distillation: Online Reflection for Self-Improving Language Models

**Conference**: NeurIPS 2026  
**arXiv**: [2607.01480](https://arxiv.org/abs/2607.01480)  
**OpenReview**: [https://openreview.net/forum?id=yghv7C3L8K](https://openreview.net/forum?id=yghv7C3L8K)  
**Paper**: [https://arxiv.org/abs/2607.01480](https://arxiv.org/abs/2607.01480)  
**Area**: Model Compression  
**Keywords**: procedural memory, online reflection, self-distillation, reinforcement learning, co-evolution  
**Web**: [https://en.papernotes.org/NeurIPS2026/model_compression/procedural_memory_distillation_online_reflection_for_self-improving_language_mod/](https://en.papernotes.org/NeurIPS2026/model_compression/procedural_memory_distillation_online_reflection_for_self-improving_language_mod/)  

## TL;DR
Addressing the limitation of reinforcement learning with verifiable rewards (RLVR) and self-distillation methods that discard episode-level experiences, this paper proposes Procedural Memory Distillation (PMD), which constructs a three-level procedural memory hierarchy (experience, insight, behavior) that co-evolves with the policy online, distilling cross-episode reflection into model weights via reverse-KL to achieve native, memory-free self-improvement at inference time.

## Background & Motivation
Reinforcement learning with verifiable rewards (RLVR, such as PPO, DPO, and GRPO) and recent on-policy self-distillation frameworks (such as SDPO) have emerged as the dominant paradigms for advancing complex reasoning in large language models. The foundational assumption underlying these techniques is episode independence: in each optimization iteration, the policy samples multiple candidate rollouts for a given problem, receives verifier-derived accuracy rewards, textual execution error traces, or successful sibling solutions as supervision to update parameters, and immediately discards the entire interaction history. However, in iterative multi-epoch training, an evolving model repeatedly revisits the same or semantically related problems. These repeated interactions generate signals that are vastly richer than scalar rewards alone, capturing critical cross-episode dynamics: which reasoning strategies consistently satisfy verification, which failure modes persist across attempts, and what generalizable problem-solving behaviors recur across tasks. Existing episode-local updates are fundamentally blind to this cross-episode feedback, causing models to stumble repeatedly over identical conceptual traps.

To harness past experiences, agent memory systems (such as MemGPT, MemoryBank, Memento, and A-MEM) maintain explicit external stores of reflections, trajectories, or skills. Nevertheless, these approaches treat memory as an inference-time dependency, requiring the deployed model to perform costly external retrieval and context concatenation on every test query. This setup incurs severe latency and KV-cache memory overheads, while making performance fragile to retrieval inaccuracies and limited context windows. Conversely, offline knowledge distillation or static memory banks extracted once by an initial model quickly become misaligned with the evolving policy as training progresses, inducing severe distribution drift and stale supervisory signals.

This paper's angle of attack is to treat external memory strictly as a temporary "training scaffold": through the online co-evolution of policy and memory, cross-episode reflective experience is progressively internalized directly into the model's neural network weights. **Core idea: construct an online three-level procedural memory hierarchy (experience, insight, behavior) that co-evolves with the policy, using a memory-conditioned self-teacher to distill procedural knowledge into student parameters via reverse-KL divergence, thereby achieving native self-improvement with zero external memory dependencies at inference time.**

## Method

### Overall Architecture
Procedural Memory Distillation (PMD) establishes a tightly coupled online loop comprising student rollout sampling and verification, online hierarchical memory updating, memory-conditioned self-teacher construction, and reverse-KL parameter distillation. Throughout training, the student policy explores the state space it natively visits; feedback and reflections are structured into procedural memory at varying levels of abstraction; a memory-augmented self-teacher guides student updates; and the updated policy generates higher-quality rollouts in subsequent epochs to drive memory refinement.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Problem Input & Student Policy Rollouts<br/>Generate Candidate Rollouts & Verifier Feedback"] --> B["Three-level Procedural Memory Construction<br/>Experience Store / Contrastive Insight / Behavior Clustering"]
    B --> C["Memory-conditioned Self-Teacher Construction<br/>Compose Problem-specific & Global Retrieved Memory"]
    C --> D["Reverse-KL Self-Distillation & Policy Update<br/>Internalize Teacher Supervision into Student Weights"]
    D --> E["Online Policy-Memory Co-evolution<br/>Updated Policy Drives Next-round Memory Refinement"]
    E -->|Next Training Iteration| A
    D -.->|Inference Deployment| F["Native Memory-free Inference<br/>Zero External Retrieval & Zero Latency Overhead"]
```

At deployment time, all external memory stores and retrieval components are discarded. Because high-level procedural strategies and verification habits have been absorbed into the network weights, the student model reasons and self-corrects natively on raw problem inputs.

### Key Designs

**1. Three-level Procedural Memory Hierarchy: Balancing Concrete Evidence Fidelity with Cross-Task Transferability**

To reconcile the tension between the high fidelity of concrete execution traces and the broad transferability of abstract rules, PMD organizes procedural memory into three levels:
- **Experience Memory (Level-0, $M^{\mathrm{exp}}$)**: Stores concrete historical rollouts, verification scores, and environmental feedback on a per-problem basis. Each problem tracks up to 5 successful attempts and 3 failed attempts with feedback. To prevent storage from collapsing into near-duplicate rollouts, a diversity-aware novelty gate based on cosine similarity filters out trivial paraphrases and evicts redundant items when capacity is reached.
- **Insight Memory (Level-1, $M^{\mathrm{ins}}$)**: Employs the model itself to asynchronously extract structured problem-level lessons. When both successful and failed attempts exist for a problem, extraction is explicitly **contrastive**, isolating what distinguishes correct paths from failed attempts into concrete "strategies" and "lessons". To prevent superficial shortcuts, strict anti-shortcut filtering is enforced—forbidding meta-language, option-letter mentions, or superficial heuristics—reducing contamination from 39% to 3%.
- **Behavior Memory (Level-2, $M^{\mathrm{beh}}$)**: Maintains a global bank of up to 500 transferable reasoning skills. Training queries are embedded via a lightweight encoder (Qwen3-Embedding-0.6B) and clustered by semantic similarity; an LLM then synthesizes the cluster's collective insights into general problem-solving heuristics. Updates follow a "retrieve-then-decide" strategy, determining whether to create, refine, or retire behaviors.

**2. Memory-Conditioned Self-Teacher Construction: Fusing Local Insights with Global Behavior Retrieval**

Standard self-distillation frameworks (e.g., SDPO) only expose sibling successes or immediate feedback from the current batch to the teacher prompt, lacking long-term context. PMD dynamically constructs an enriched prompt for the self-teacher at each step. For training instance $x_i$, the system reads its problem-specific experience $m_{i,t}^{\mathrm{exp}} = M_{t+1}^{\mathrm{exp}}[i]$ and insight $m_{i,t}^{\mathrm{ins}} = M_{t+1}^{\mathrm{ins}}[i]$, while retrieving the Top-$K$ ($K=3$) most semantically relevant general behaviors $m_{i,t}^{\mathrm{beh}} = \mathcal{R}(M_t^{\mathrm{beh}}, x_i)$ from the global bank. These elements are composed into a unified memory context:

$$m_{i,t} = \mathrm{Compose}(m_{i,t}^{\mathrm{exp}}, m_{i,t}^{\mathrm{ins}}, m_{i,t}^{\mathrm{beh}})$$

The self-teacher $q_{\theta_t}$ shares the student's current weights but evaluates candidate tokens under the reprompted memory context:

$$q_{\theta_t}(\cdot \mid x_i, m_{i,t}, g_{i,t}) := \pi_{\theta_t}(\cdot \mid \mathrm{reprompt}(x_i, m_{i,t}, g_{i,t}))$$

where $g_{i,t}$ denotes immediate verifier feedback. By provisioning reflective memory as privileged context exclusively during training, the teacher generates a distribution far superior to unconditioned generation without requiring an external superior model.

**3. Policy-Memory Online Co-Evolution: Preventing Stale Supervision and Distributional Drift**

A recurring failure mode in knowledge distillation and reinforcement learning is distribution mismatch between teacher and student. Static offline memory banks become stale as the policy improves, penalizing the student with outdated failure modes; conversely, updating memory without parameter updates fails to internalize skills. PMD couples the two systems: the student policy generates rollouts to refresh memory stores online, and the refreshed memory immediately informs the self-teacher that supervises the policy's next update. Experience updates synchronously per batch, insights extract asynchronously, and behaviors consolidate periodically every epoch ($K$ steps), ensuring that teacher supervision stays aligned with the policy's evolving capability frontier.

### A Worked Example
Consider a molecular weight calculation question from SciKnowEval for the SMILES formula `C1CC1C(=O)NCCC=O` (correct answer: B, 141.17 g/mol):
1. **Experience Storage**: The initial student policy generates rollouts where one candidate misinterprets the `C1CC1` cyclopropane ring token, overcounting carbon and hydrogen atoms to pick choice A; another rollout correctly identifies the ring, carbonyl, amide, and aldehyde groups to select choice B. Both paths and verifier feedback are logged in experience memory.
2. **Contrastive Reflection into Insight**: The insight extractor compares the successful and failed rollouts side by side, producing the strategy "decompose complex molecules into distinct functional groups and count all atoms including implicit hydrogens", paired with the lesson "do not treat ring tokens like C1CC1 as linear chains; verify cyclic hydrogen counts explicitly".
3. **Cross-Problem Behavior Synthesis**: The global behavior evolver clusters this instance with related molar-mass problems, creating the reusable instruction `behavior_account_for_implicit_hydrogens` (verify implicit hydrogens in cyclic SMILES structures).
4. **Self-Teacher Distillation**: In subsequent epochs, the self-teacher receives this compound memory, generating an explicit step-by-step derivation that systematically eliminates incorrect options. Through reverse-KL distillation, the student internalizes this methodical chain. At test time, without any memory prompt, the student independently applies functional group decomposition and implicit hydrogen verification.

### Loss & Training
Following the on-policy distillation principle, the student is trained on trajectories sampled from its own distribution, minimizing the reverse Kullback-Leibler (KL) divergence against the memory-conditioned self-teacher:

$$\mathcal{L}_{\mathrm{PMD}}(\theta; \theta_t, M_t) = \mathbb{E}_{x_i, y_i}\left[\sum_{s=1}^{|y_i|} \mathrm{KL}\left(\pi_\theta(\cdot \mid x_i, y_{i,<s}) \;\middle\|\; \mathrm{stopgrad}\left(q_{\theta_t}(\cdot \mid x_i, m_{i,t}, g_{i,t}, y_{i,<s})\right)\right)\right]$$

where $y_i$ is a rollout sampled from the current policy and the teacher gradient is severed via $\mathrm{stopgrad}$. The parameter update is:

$$\theta_{t+1} \leftarrow \theta_t - \eta \nabla_\theta \mathcal{L}_{\mathrm{PMD}}(\theta; \theta_t, M_t)$$

In terms of computational overhead, memory storage and embedding retrieval run asynchronously off-GPU. Benchmarked on 8×H200 GPUs with Qwen3-8B, PMD incurs only a 1.45× wall-clock step time increase over SDPO (53.6s vs 37.0s) and negligible peak GPU memory growth (+0.3 GB, 54.9 GB vs 54.6 GB), requiring no additional teacher rollout generation passes.

## Key Experimental Results

### Main Results
PMD is evaluated on two verifiable reasoning domains: SciKnowEval (science multiple-choice benchmark evaluated by avg@16 across Biology, Chemistry, Physics, and Materials Science) and LiveCodeBench (contamination-aware code generation benchmark evaluated by unit-test pass rate score@4), across both Qwen3-8B and OLMo3-Instruct-7B.

| Model | Method | SciKnowEval Biology | Chemistry | Physics | Materials | SciKnowEval AVG | LiveCodeBench v6 |
|---|---|---|---|---|---|---|---|
| **Qwen3-8B** | Base Policy | 32.4 | 41.6 | 58.5 | 59.2 | 47.9 | 27.1 |
| Qwen3-8B | GRPO | 63.2 | 73.2 | 70.6 | 70.7 | 69.4 | 41.2 |
| Qwen3-8B | SDPO | 63.6 | 80.6 | 72.8 | 80.4 | 74.4 | 47.9 |
| Qwen3-8B | **PMD (Ours)** | **68.5** | **82.8** | **74.7** | **82.9** | **77.2** | **51.7** |
| **OLMo3-Instruct-7B** | Base Policy | 15.4 | 22.6 | 35.9 | 36.7 | 27.7 | 27.7 |
| OLMo3-Instruct-7B | GRPO | 45.8 | 70.1 | 63.3 | 76.5 | 63.9 | 36.1 |
| OLMo3-Instruct-7B | SDPO | 54.1 | 79.0 | 66.1 | 76.8 | 69.5 | 45.0 |
| OLMo3-Instruct-7B | **PMD (Ours)** | **66.1** | **81.3** | **68.2** | **77.4** | **73.3** | **51.1** |

Compared to SDPO, PMD delivers consistent improvements across architectures, boosting SciKnowEval average accuracy from 74.4 to 77.2 (+3.8% relative) and LiveCodeBench from 47.9 to 51.7 (+7.9% relative) on Qwen3-8B, while achieving 5.5% and 13.6% relative gains on OLMo3-Instruct-7B.

### Ablation Study

To disentangle the effects of reflection, persistence, and co-evolution, controlled variants were evaluated on Qwen3-8B:

| Config | SciKnowEval AVG | LiveCodeBench v6 | Note |
|---|---|---|---|
| Base Policy | 47.9 | 27.1 | Unfine-tuned foundation model |
| SDPO (Baseline) | 74.4 | 47.9 | Single-batch local feedback and sibling solutions |
| Evolving Memory + Frozen Policy | 54.0 | 35.9 | Memory evolves, policy frozen (external prompting only) |
| Frozen Memory + Evolving Policy | 65.0 | 47.5 | Memory built once at init and frozen; policy trained via SDPO |
| PMD-Transient (Ephemeral) | 75.7 | 48.1 | Full reflection hierarchy built per-batch but discarded immediately |
| **PMD (Full Co-evolution)** | **77.2** | **51.7** | Full hierarchical memory with online policy co-evolution |

Memory granularity ablations indicate a clear progression across abstraction levels:
- Experience Only: 74.3% SciKnowEval AVG;
- Experience + Insight: 75.7% SciKnowEval AVG;
- Experience + Insight + Behavior (Full): 77.2% SciKnowEval AVG.

Discourse-level analysis of decoded responses reveals that while GRPO produces excessively verbose responses (median 1306 tokens) with lower accuracy (63.2%), and SDPO outputs terse explanations (median 185 tokens, 63.6%), PMD generates moderately sized reasoning chains (median 474 tokens, 68.5% on Biology). The extra ~260 tokens directly map to procedural structures taught by the memory teacher: per-option comparison (~120 tokens), meta-level justification (~60 tokens), and strategy phrasing (~80 tokens).

### Key Findings
- **Co-evolution is the decisive driver of improvement**: Freezing either the policy (54.0%) or the memory bank (65.0%) leads to massive performance degradation (dropping 12.2 to 23.2 percentage points behind PMD), confirming that static memory banks quickly drift out of alignment with policy capabilities.
- **Task difficulty dictates the necessity of memory persistence**: For scientific multiple-choice reasoning, single-batch reflection (PMD-Transient, 75.7%) captures much of the gain; for code generation where successful rollouts are rare, multi-epoch persistence is essential, driving accuracy from 48.1% to 51.7%.
- **PMD preserves answer coverage for test-time scaling**: SDPO suffers from mode collapse, narrowing answer diversity and causing its verifier headroom (the gap between oracle best@16 and majority vote maj@16) to collapse to zero in Materials Science. In contrast, PMD maintains 2–4× wider verifier headroom and solves 9–14% more unique problems, showing superior compatibility with test-time compute scaling.

## Highlights & Insights
- **Memory as a training scaffold rather than an inference dependency**: By treating procedural memory strictly as supervisory context for on-policy self-distillation, PMD sidesteps the operational friction of inference-time retrieval while capturing the benefits of long-term experiential learning.
- **Contrastive extraction and anti-shortcut filtering**: Leveraging both successful and failed attempts to extract differential insights, combined with strict lexical filters, prevents the memory bank from devolving into shallow heuristic cheating.
- **Cross-model-scale memory transferability**: Co-evolved behavior memories demonstrated zero-shot utility across model scales from 1.7B to 32B, with a 4B model using Top-5 memory retrieval outperforming a standalone 8B model.

## Limitations & Future Work
- **Reliance on repeated problem coverage**: The empirical setup assumes repeated encounters of identical or related problems across epochs, which may not directly generalize to non-stationary, open-domain life-long agent streams without problem recurrence.
- **Coarse behavior consolidation dynamics**: While semantic clustering provides an initial grouping, cross-subject memory banks display divergent saturation patterns (Biology saturates quickly, whereas Chemistry continues to expand), indicating the need for principled memory forgetting and pruning algorithms.
- **Future directions**: Extending PMD to long-horizon interactive agent benchmarks with tool invocation, and exploring generalized procedural distillation across heterogeneous task environments.

## Related Work & Insights
- **vs SDPO / OPSD (On-Policy Self-Distillation)**: SDPO only uses local batch contexts (sibling rollouts or immediate error traces) and discards them after each step. PMD organizes multi-epoch interactions into a persistent, multi-level procedural memory hierarchy.
- **vs MemGPT / Memento / A-MEM (Inference-Time Memory Agents)**: External memory agents require persistent retrieval architectures during inference, increasing latency and context window load. PMD internalizes memory into weights during training, operating with zero external memory at deployment.
- **vs GRPO / RLVR (Scalar-Reward Reinforcement Learning)**: GRPO relies exclusively on scalar outcome rewards, often encouraging verbose, uncalibrated reasoning chains. PMD provides structured, contrastive reflection signals that encourage concise, disciplined step-by-step verification.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Pioneering framework combining hierarchical procedural memory with on-policy self-distillation, establishing the policy-memory co-evolution paradigm for memory-free inference.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across science reasoning and code generation benchmarks, with thorough ablations on abstraction levels, persistence, and discourse patterns.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear exposition, elegant formulation of the fidelity-transfer trade-off, and transparent analysis of training overheads.
- Value: ⭐⭐⭐⭐⭐ Provides an effective, deployable blueprint for internalizing experiential memory into model parameters without inference penalty.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Few-Step Diffusion Language Models via Trajectory Self-Distillation](few_step_diffusion_language_models_via_trajectory_self_distillation.md)
- [\[NeurIPS 2026\] Rethinking On-Policy Self-Distillation for Thinking Models](rethinking_on-policy_self-distillation_for_thinking_models.md)
- [\[NeurIPS 2026\] Learning from the Self-future: On-policy Self-distillation for dLLMs](learning_from_the_self_future_on_policy_self_distillation_for_dllms.md)
- [\[NeurIPS 2026\] SHRED: Retain-Set-Free Unlearning via Self-Distillation with Logit Demotion](https://en.papernotes.org/NeurIPS2026/model_compression/shred_retain-set-free_unlearning_via_self-distillation_with_logit_demotion/)
- [\[ECCV 2026\] Self-Improving Diffusion Classifiers with Minority Preference Optimization](https://en.papernotes.org/ECCV2026/model_compression/self-improving_diffusion_classifiers_with_minority_preference_optimization/)

</div>

<!-- RELATED:END -->
