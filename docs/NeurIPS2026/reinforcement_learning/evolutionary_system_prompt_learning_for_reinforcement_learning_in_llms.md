---
title: >-
  [Paper Note] Evolutionary System Prompt Learning for Reinforcement Learning in LLMs
description: >-
  [NeurIPS 2026][Reinforcement Learning][System Prompt Evolution] Evolutionary System Prompt Learning (E-SPL) unites large language model weight updates via reinforcement learning with self-reflection-driven prompt population evolution in a single training loop, decoupling declarative rules into prompts and procedural skills into weights.
tags:
  - "NeurIPS 2026"
  - "Reinforcement Learning"
  - "System Prompt Evolution"
  - "Evolutionary Algorithms"
  - "Self-Reflection"
  - "Declarative Knowledge"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/evolutionary_system_prompt_learning_for_reinforcement_learning_in_llms/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/evolutionary_system_prompt_learning_for_reinforcement_learning_in_llms/) for clean math rendering, diagrams, and cross-venue search.

# Evolutionary System Prompt Learning for Reinforcement Learning in LLMs

**Conference**: NeurIPS 2026  
**arXiv**: [2602.14697](https://arxiv.org/abs/2602.14697)  
**OpenReview**: [https://openreview.net/forum?id=r7HI4UDi9z](https://openreview.net/forum?id=r7HI4UDi9z)  
**Code**: [https://github.com/LunjunZhang/E-SPL](https://github.com/LunjunZhang/E-SPL)  
**Area**: Reinforcement Learning  
**Keywords**: Reinforcement Learning, System Prompt Evolution, Evolutionary Algorithms, Self-Reflection, Declarative Knowledge  
**Web**: [https://en.papernotes.org/NeurIPS2026/reinforcement_learning/evolutionary_system_prompt_learning_for_reinforcement_learning_in_llms/](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/evolutionary_system_prompt_learning_for_reinforcement_learning_in_llms/)  

## TL;DR
Evolutionary System Prompt Learning (E-SPL) unites large language model weight updates via reinforcement learning with self-reflection-driven prompt population evolution in a single training loop, decoupling declarative rules into prompts and procedural skills into weights.

## Background & Motivation
Building autonomous agents that self-improve from experiential interaction remains a central ambition in artificial intelligence. Present-day large language models (LLMs) self-improve largely through two disconnected mechanisms: context optimization via self-reflection or population-based search (such as Reflexion, PromptBreeder, and GEPA), which refines explicit declarative knowledge and behavioral guidelines without altering underlying model weights; and post-training reinforcement learning (such as PPO, GRPO, and CISPO), which optimizes parametric weights via policy gradients to hone implicit reasoning and decision-making capabilities. In conventional RL pipelines, the system prompt is treated as an exogenous, static artifact, forcing gradient updates to shoulder the burden of memorizing high-level behavioral strategies alongside low-level execution logic.

This bifurcation exposes severe operational limitations: prompt evolution operates over frozen weights and cannot instill the tacit intuition or procedural competence gained through extensive trial and error; conversely, pure-weight RL is heavily sample-inefficient and tends to overfit global behavioral priors into model weights, often degrading in out-of-distribution or easy-to-hard generalization regimes. These two pathways map directly to the cognitive distinction between declarative knowledge (articulable heuristics, constraints, and sanity checks) and procedural knowledge (implicit, intuitive execution skills). Optimizing either in isolation leaves their natural synergies untapped.

This paper bridges this representational divide by embedding system prompts as first-class, evolvable algorithmic programs directly within the online reinforcement learning training loop. **Core idea: Evolutionary System Prompt Learning (E-SPL) samples trajectories under multiple candidate system prompts in parallel during each RL iteration, reusing the rollout data to jointly execute policy gradient weight updates and self-reflection-guided prompt mutation and crossover, thereby accumulating declarative rules in prompts while parameterizing procedural skills in model weights.**

## Method

### Overall Architecture
E-SPL integrates evolutionary search (EA) and reinforcement learning (RL) into a unified, lightweight post-training pipeline. The system tracks an expanding population of system prompts. In each iteration, $M$ candidate prompts are sampled from the population via an optimistic selection criterion. The model executes parallel rollouts across a problem batch under these prompts. Once trajectories and rewards are evaluated, one computation stream performs policy gradient updates over model parameters across all sampled prompts to prevent overfitting to any single prompt template. Concurrently, a second stream treats the iteration as a tournament round under matched conditions, updating prompt fitness via Bayesian TrueSkill rating message passing and triggering reflection-driven mutation and crossover operators to synthesize new child prompts.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input: Batch of training problems"] --> B["Adaptive Prompt Tournament Selection<br/>Sample M prompts via TrueSkill optimistic scoring"]
    B --> C["Prompt-Conditioned Parallel Policy Gradient<br/>Parallel sampling decoupling declarative & procedural knowledge"]
    C --> D["Zero-Overhead Batch Fitness Evaluation<br/>Relative rank projection & TrueSkill message passing"]
    D --> E["Multi-Stage Self-Reflection Mutation<br/>Trajectory summary→self-critique→local patch→global aggregation"]
    D --> F["Single-Stage Matrix Crossover Operator<br/>Per-problem win matrix analysis→recombining complementary segments"]
    E --> G["Output: Co-evolved RL policy weights & system prompt population"]
    F --> G
```

### Key Designs

**1. Prompt-Conditioned Parallel Policy Gradient: Decoupling Declarative and Procedural Knowledge**
Standard reinforcement learning trains with a single invariant system prompt, forcing policy gradients to encode formatting rules, domain facts, and step-by-step reasoning logic indiscriminately into model weights. E-SPL evaluates each problem $x \sim \mathcal{D}$ across $M$ distinct system prompts $\{\mathbf{s}_i\}_{i=1}^M$ sampled in parallel. For each prompt, the policy samples $N$ trajectories $y_{i,j} \sim \pi_\theta(\cdot \mid \mathbf{s}_i, x)$, evaluates task rewards $r_{i,j}$, and computes baseline value estimates $V_i = \frac{1}{N} \sum_{j=1}^N r_{i,j}$. The problem-level policy gradient objective is formulated as:
$$
\mathcal{J}(\theta, x) = \frac{1}{NM} \sum_{i=1}^M \sum_{j=1}^N (r_{i,j} - V_i) \log \pi_\theta(y_{i,j} \mid \mathbf{s}_i, x)
$$
Averaging gradients across diverse prompt specifications prevents the model parameters from memorizing or degenerating on any particular prompt phrasing. Crucially, explicitly offloading verifiable heuristics, task protocols, and sanity-check workflows to system prompts relieves the parameter optimization pressure, allowing weight updates to concentrate on acquiring tacit, procedural reasoning instincts that cannot be easily articulated in natural language.

**2. Zero-Overhead In-Batch Fitness Evaluation: TrueSkill Relative Rank Updates**
Classical prompt evolution algorithms evaluate candidate prompts on a separate, held-out validation set at each generation, incurring prohibitive inference costs; meanwhile, comparing raw training rewards across iterations is confounded by non-stationary weight updates and fluctuating problem difficulty. E-SPL resolves this by framing each RL iteration as an internal tournament: because all $M$ prompts are evaluated concurrently on the exact same problem batch and identical current weights $\theta$, their relative ordering $\mathbf{v} \leftarrow \text{argsort}([V_1, \dots, V_M])$ provides an unbiased signal of comparative quality. E-SPL maps these ordinal outcomes into a Bayesian TrueSkill rating framework, modeling prompt skill as a Gaussian distribution $\mathcal{N}(\mu_i, \sigma_i^2)$ and updating parameters via Expectation Propagation message passing across adjacent rank constraints. During subsequent iterations, prompts are sampled according to an Upper Confidence Bound (UCB) score over a sliding window of size $K$:
$$
\text{score}_i = \mu_i + \lambda \sigma_i, \quad p_i \propto \exp(\text{score}_i / T)
$$
This design maintains persistent, noise-tolerant competence ratings across changing policy weights while balancing the exploitation of top performers with the exploration of newly generated prompts.

**3. Multi-Stage Self-Reflection Mutation: Structured Synthesis via git diff Patches**
To distill experiential lessons into concrete declarative instructions, E-SPL executes mutation exclusively on the top-performing prompt $\mathbf{s}_k$ ($k = \arg\max_i V_i$) within each batch. Driven by a frozen reference policy $\pi_{\text{ref}}$, mutation operates across four modular steps: Trajectory Summarization filters problems exhibiting mixed outcomes ($0 < V_i < 1$) and extracts key reasoning turns, implicit rule usage, and failure points; Self-Critique contrasts successful versus failed rollouts under $\mathbf{s}_k$ to diagnose systematic flaws and draft abstract remedies; Local Edit Proposals generate at most $K_{\text{ops}}=2$ localized git diff updates per problem; and Local-to-Global Aggregation synthesizes individual proposals into a consolidated set of `modify` and `merge` operations. The revised prompt $\mathbf{s}_{\text{mutate}} \leftarrow \text{git.apply}(\mathbf{s}_k, \text{diff})$ is added to the population with inherited mean and inflated uncertainty $\mathcal{N}(\mu_k, \sigma_k + \Delta \sigma)$, fostering targeted refinement while curbing prompt bloat.

**4. Per-Problem Advantage Matrix Crossover: Recombining Complementary Strategies**
While mutation drives localized lineage refinement, isolated evolutionary branches can lead to duplicate discoveries or dead ends. E-SPL introduces a matrix-guided crossover operator: for a batch of $B$ problems, it constructs the empirical return matrix $\Phi \in \mathbb{R}^{M \times B}$ from RL rollouts and identifies the problem subset $\rho_i$ on which prompt $\mathbf{s}_i$ achieved the highest score. The crossover prompt presents these differential win patterns to the reference model $\pi_{\text{ref}}$, prompting it to analyze why specific parents excelled on specific question archetypes. The reference model then extracts complementary instruction blocks and splices them into the overall best parent prompt $\mathbf{s}_k$ via a crossover diff $\text{diff}_{\text{cr}}$. The resulting offspring inherits a precision-weighted rating fusion:
$$
\mu' = \frac{\sum_i \mu_i / \sigma_i^2}{\sum_i 1/\sigma_i^2}, \quad \sigma' = \sqrt{\frac{1}{\sum_i 1/\sigma_i^2} + \Delta \sigma^2}
$$
This enables rapid horizontal propagation of verified specialized heuristics (such as Chinese Remainder Theorem modular decompositions or rigorous citation verification checks) across diverse lineages.

### Loss & Training
Model parameters are adapted using LoRA (rank 32) optimized with Adam ($\beta = (0.9, 0.95)$, learning rate $\alpha = 4 \times 10^{-5}$). Each training step processes a batch of 10 problems, generating $N=5$ rollouts per prompt. Each iteration samples $M=3$ prompts from a population sliding window of $K=10$. Genetic hyperparameters include uncertainty increment $\Delta \sigma = 1.0$, UCB bonus $\lambda = 2.0$, and crossover probability $p_{\text{crossover}} = 0.2$. TrueSkill parameters use default values ($\mu_0 = 25.0, \sigma_0 = 25/3, \beta_{\text{ts}} = 25/6, \tau = 25/300$). All self-reflection, mutation, and crossover proposals are generated by the stationary reference policy $\pi_{\text{ref}}$ rather than the drifting online policy to prevent edit instability.

## Key Experimental Results

### Main Results
Evaluations span demanding mathematical reasoning competitions and multi-hop agentic web search. Mathematical experiments use DeepSeek-v3.1 (671B MoE with 37B active parameters), while agentic search evaluates OpenAI gpt-oss-120b (120B MoE with 5B active parameters). Baselines comprise RL-only (GRPO/CISPO with fixed prompt), Self-reflection (prompt-only iterative refinement with population size 1), and Evolution-only (EA prompt search over frozen weights).

| Dataset / Benchmark | Metric | Ours (E-SPL) | RL only | Evolution | Self-reflection | Gain (vs RL) |
|---|---|---|---|---|---|---|
| AIME 2025 (trained on DAPO100) | Accuracy (%) | **60.6%** | 56.3% | 57.3% | 55.0% | +4.3% |
| HMMT 2025 (trained on 23/24) | Accuracy (%) | **52.7%** | 50.0% | 49.3% | 46.7% | +2.7% |
| BeyondAIME (trained on AIME 22-24) | Accuracy (%) | **45.1%** | 38.8% | 40.0% | 36.3% | **+6.3%** |
| Agentic Search (NQ + HotpotQA) | Success Rate (%) | **48.6%** | 44.2% | 34.0% | 30.5% | +4.4% |

### Ablation Study
Ablations investigate the interplay between genetic operators (mutation vs crossover), sampling choices, and the stationary reference policy.

| Config | Evaluation Benchmark | Metric (Accuracy / Success) | Note |
|---|---|---|---|
| E-SPL (Full: Mutation + Crossover + RL) | HMMT 2025 | **52.7%** | Full model; crossover accelerates cross-lineage knowledge transfer |
| E-SPL w/o Crossover (Mutation + RL) | HMMT 2025 | 51.6% | Mutation-only baseline; slightly lower on HMMT |
| RL only (Baseline) | HMMT 2025 | 50.0% | Parameter tuning without declarative prompt accumulation |
| E-SPL w/o Crossover (Mutation + RL) | BeyondAIME | **45.1%** | Preserves long-term speciation and prevents premature convergence |
| E-SPL (Full: Mutation + Crossover + RL) | BeyondAIME | 42.5% | Rapid recombination induces homogenization on ultra-hard tasks |
| E-SPL (Online RL Policy as Editor) | AIME 2025 | 57.1% | Drifting online editor degrades diff quality (-3.5%) |
| E-SPL (Fixed Reference Policy as Editor)| AIME 2025 | **60.6%** | Stationary $\pi_{\text{ref}}$ ensures stable self-reflection and editing |

### Key Findings
- **Pronounced Easy-to-Hard Generalization**: The advantage of E-SPL is most evident in the AIME $\rightarrow$ BeyondAIME transfer regime, where test problems match or exceed the hardest competition level. E-SPL outperforms RL-only by +6.3% (38.8% $\rightarrow$ 45.1%) and beats prompt evolution (40.0%), confirming that explicit procedural principles insulate the model from overfitting to easy training distributions.
- **The Crossover Tradeoff and Speciation Dynamics**: Adding crossover accelerates early-stage sample efficiency by recombining sub-strategies across branches; however, on the most difficult tasks (BeyondAIME), mutation-only achieves higher final performance (45.1% vs 42.5%). Crossover risks homogenizing the prompt population prematurely, highlighting the need for speciation and niching mechanisms.
- **Interpretability and Human Oversight**: Unlike opaque parameter weights modified by policy gradients, the declarative rules evolved by E-SPL are human-readable (e.g., verifying snippets before writing final answers, using small-case sanity checks, or modular remainder decompositions). While prompts occasionally miss edge-case caveats, their transparent nature makes them readily auditable and correctable by humans.

## Highlights & Insights
- **Zero-Inference-Overhead Evolutionary Tournaments**: E-SPL repurposes RL training rollouts under matched batch and weight conditions for TrueSkill Bayesian rating, eliminating the need for dedicated validation passes while tracking persistent prompt fitness.
- **Declarative-Procedural Division of Labor**: System prompts evolve to house explicit rules, verification workflows, and domain heuristics, allowing policy gradient updates to focus purely on refining tacit procedural execution without cluttering parameters.
- **Git-Diff Patch Synthesis with Local-Global Aggregation**: Constraining per-problem updates to bounded diff operations and consolidating them via global merge/modify passes prevents prompt explosion while sustaining incremental strategy evolution.

## Limitations & Future Work
- **Author-Admitted Limitations**: Evolved heuristics occasionally overgeneralize and miss mathematical caveats (e.g., confusing lower bounds on $p$-adic valuations with exact equality, or approximating minimum $T$-joins via greedy pairings instead of minimum-weight perfect matchings); crossover also risks diminishing population diversity.
- **Architectural Constraints**: Reflection and diff synthesis rely on a frozen reference policy whose editing capability cannot self-improve, potentially capping long-term gains; prompt length is also constrained by context window capacity.
- **Promising Research Directions**: Incorporating niching and island models to preserve lineage diversity; storing complex prompts in filesystem hierarchies accessed via agentic retrieval (e.g., terminal grep commands); and extending reinforcement learning to the prompt-editing process itself to pursue recursive self-improvement.

## Related Work & Insights
- **vs Reflexion / GEPA**: Prompt-only optimization methods freeze model parameters, neglecting procedural skill acquisition, and often depend on external evaluation sets. E-SPL jointly updates prompts and weights within a single online RL loop reusing native rollouts.
- **vs DeepSeek-R1 / GRPO**: Standard reasoning RL holds system prompts static, concentrating all optimization stress into model parameters. E-SPL treats prompts as dynamically evolving programs, mitigating global parameter strain and boosting out-of-distribution generalization.
- **vs Darwin Gödel Machine (DGM)**: DGM evolves agent prompts and code architectures through open-ended self-modification but keeps underlying weights static; E-SPL harmonizes self-reflective prompt editing with gradient-based policy optimization.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Pioneering unification of population-based prompt evolution and online policy gradient RL in a single loop.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorous validation across 671B and 120B MoE models on high-difficulty math benchmarks and agentic search.
- Writing Quality: ⭐⭐⭐⭐⭐ Elegant mathematical grounding, clean conceptual formulation, and rich analysis of emergent prompt behaviors and failure modes.
- Value: ⭐⭐⭐⭐⭐ Establishes a practical, highly scalable paradigm for dual-track post-training combining context evolution with parameter learning.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Instructing LLMs to Negotiate using Reinforcement Learning with Verifiable Rewards](instructing_llms_to_negotiate_using_reinforcement_learning_with_verifiable_rewar.md)
- [\[ICLR 2026\] Helix: Evolutionary Reinforcement Learning for Open-Ended Scientific Problem Solving](../../ICLR2026/reinforcement_learning/helix_evolutionary_reinforcement_learning_for_open-ended_scientific_problem_solv.md)
- [\[NeurIPS 2026\] STAPO: Stabilizing Reinforcement Learning for LLMs by Silencing Rare Spurious Tokens](stapo_stabilizing_reinforcement_learning_for_llms_by_silencing_rare_spurious_tok.md)
- [\[NeurIPS 2026\] LLM-as-a-Tutor: Policy-Aware Prompt Adaptation for Non-Verifiable RL](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/llm_as_a_tutor_policy_aware_prompt_adaptation_for_non_verifiable_rl/)
- [\[ICLR 2026\] Prompt Curriculum Learning for Efficient LLM Post-Training](../../ICLR2026/reinforcement_learning/prompt_curriculum_learning_for_efficient_llm_post-training.md)

</div>

<!-- RELATED:END -->
