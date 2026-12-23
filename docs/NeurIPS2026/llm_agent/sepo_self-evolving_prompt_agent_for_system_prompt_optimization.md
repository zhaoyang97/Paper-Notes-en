---
date: 2026-12-01
content_hash: 7e93a28cf149b015
description: >-
  [NeurIPS 2026][LLM Agent][Prompt Optimization] SePO introduces a self-referential
  framework where a prompt agent optimizes both task agents' system prompts and its
  own via open-ended evolution, amortizing multi-task pre-training into target fine-tuning.
tags:
  - NeurIPS 2026
  - LLM Agent
  - Prompt Optimization
  - Self-Evolving Agents
  - Open-Ended Evolution
  - System Prompt
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_agent/sepo_self-evolving_prompt_agent_for_system_prompt_optimization/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_agent/sepo_self-evolving_prompt_agent_for_system_prompt_optimization/) for clean math rendering, diagrams, and cross-venue search.

# SePO: Self-Evolving Prompt Agent for System Prompt Optimization

**Conference**: NeurIPS 2026  
**arXiv**: [2606.04465](https://arxiv.org/abs/2606.04465)  
**Code**: [https://github.com/taowangcheng/SePO](https://github.com/taowangcheng/SePO)  
**Area**: LLM Agent  
**Keywords**: System Prompt Optimization, Self-Evolving Agents, Open-Ended Evolution, Two-Stage Training, Self-Referential Closure  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_agent/sepo_self-evolving_prompt_agent_for_system_prompt_optimization/](https://en.papernotes.org/NeurIPS2026/llm_agent/sepo_self-evolving_prompt_agent_for_system_prompt_optimization/)  

## TL;DR
SePO proposes a self-referential system prompt optimization framework where a single prompt agent evolves both task agents' system prompts and its own through open-ended evolutionary search, mastering cross-task prompt optimization skills across a two-stage pre-training and fine-tuning pipeline.

## Background & Motivation
In the era of large language model (LLM) agents, system prompt optimization has emerged as a crucial technique for guiding agent behavior across complex reasoning, code generation, and decision-making without retraining underlying model parameters. Compared to weight fine-tuning or rigid procedural workflows, system prompt optimization produces human-readable, model-agnostic natural language instructions that can be flexibly deployed across diverse model backbones.

However, existing automated system prompt optimization paradigms suffer from an inherent asymmetric limitation. Whether using black-box heuristic search, natural language textual-gradient backpropagation (e.g., TextGrad), or cross-task meta-learning (e.g., MetaSPO), all rely on an external prompt agent that analyzes evaluation feedback and proposes candidate prompts for the task agent. Yet, this prompt agent driving the entire optimization loop remains entirely hand-engineered and static. Because the prompt agent itself is never evolved, the quality of optimization is permanently bounded by human intuition, and the agent fails to accumulate prompt-engineering expertise as it encounters more tasks. Even approaches like PromptBreeder that co-evolve task prompts and mutation prompts maintain a fixed, hand-written hyper-mutation prompt at the apex of their meta-stack, leaving the loop fundamentally unclosed.

To resolve this limitation, this paper treats the prompt agent's own system prompt as an optimization target on equal footing with task agents' prompts. **The core idea is to establish a self-referential closure where the prompt agent treats itself as a special task agent tasked with improving prompts, leveraging open-ended evolutionary search and a two-stage "multi-task pre-training + target fine-tuning" pipeline to turn prompt optimization into a generalizable, self-improving agent skill.**

## Method

### Overall Architecture
SePO formally unifies task agent optimization and prompt agent self-optimization under identical objective formulations. For a target task $T = (\mathcal{D}, S)$, the standard system prompt optimization problem seeks a prompt $p^\star$ that maximizes the expected score of task agent $A_{(p, M, W)}$:
$$p^\star = \arg\max_{p} \mathbb{E}_{(x,y)\sim\mathcal{D}} [S(x, y, A_{(p,M,W)}(x))]$$
The prompt agent $\tilde{A}_{(\tilde{p}, \tilde{M}, \tilde{W})}$ takes an input tuple $\tilde{x} = (T, A, E)$ consisting of the task $T$, task agent $A$, and evaluation trace $E$. By defining a meta prompt task $\tilde{T} = (\tilde{\mathcal{D}}, \tilde{S})$, the optimization of the prompt agent's own system prompt $\tilde{p}$ is cast into the exact same form:
$$\tilde{p}^\star = \arg\max_{\tilde{p}} \mathbb{E}_{(T,A,E)\sim\tilde{\mathcal{D}}} [\tilde{S}(T, A, E, \tilde{A}_{(\tilde{p},\tilde{M},\tilde{W})}(T,A,E))]$$

Because both levels share identical mathematical structures, SePO deploys a unified open-ended evolutionary search algorithm (Algorithm 1) executed across two distinct stages: pre-training activates the self-referential closure over a multi-task pool to evolve a generalized prompt agent $\tilde{p}^\star$, while fine-tuning fixes $\tilde{p}^\star$ to optimize the system prompt $p^\star$ for a specific target task agent.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Multi-Task Pool / Target Task Input<br/>Task description + Balanced success/failure trace"] --> B["Self-Referential Prompt Agent Mutation<br/>Evolves own prompt in pre-training / Task prompt in fine-tuning"]
    B --> C["Balanced Batch Evaluation & Fitness Scoring<br/>Measures per-sample delta relative to parent prompt"]
    C --> D["Adaptive Temperature & Child-Penalty Sampling<br/>Tempered Softmax prevents premature convergence"]
    D --> E["Stepping-Stone Archive & Admission Filter<br/>keep_better policy admits non-regressing candidates"]
    E -->|Iterate over G generations| F["Optimal System Prompt Output<br/>Pre-training outputs p_tilde* / Fine-tuning outputs p*"]
```

### Key Designs

**1. Self-Referential Prompt Evolution Closure: Eliminating Fixed Meta-Stacks**
Prior systems could not self-improve because the optimizer was structurally separated from the optimization target. SePO eliminates this boundary by establishing a self-referential closure: during pre-training, the prompt agent receives its own historical execution traces and failure analyses, using its current system prompt $\tilde{p}$ to synthesize candidate descendants $\tilde{p}'$. This removes the need for human-engineered hyper-optimizers and closes the loop entirely. The evolved prompt agent naturally internalizes five defensive principles: protecting chain-of-thought (CoT) verbosity against premature truncation, enforcing domain-appropriate theoretical rigor, preventing overfitting and pattern guessing on isolated test cases, preserving working logic instead of issuing sweeping rewrites, and generating directly actionable domain instructions rather than vacuous meta-guidelines.

**2. Open-Ended Evolutionary Search with Stepping-Stone Archive: Escaping Local Optima**
The discrete and non-convex landscape of natural language prompts causes greedy or linear hill-climbing to stall quickly. SePO employs an archive-based evolutionary search inspired by Darwin Gödel Machines, maintaining a population of viable prompt candidates. Each child candidate is scored by its accuracy delta relative to its parent:
$$s_a = \mathrm{acc}_{\mathrm{new}} - \mathrm{acc}_{\mathrm{old}}, \qquad \mathrm{RER}(a) = \frac{\mathrm{acc}_{\mathrm{new}} - \mathrm{acc}_{\mathrm{old}}}{\max(1 - \mathrm{acc}_{\mathrm{old}}, 1/T, 10^{-9})}$$
The archive admits candidates under the `keep_better` policy if they match or exceed the parent's score within an evaluation noise threshold $\epsilon$. To balance exploitation of high-scoring prompts with exploration of diverse evolutionary branches, parent candidates are sampled via a tempered, child-count-penalized softmax:
$$\Pr(a) \propto \exp\left(\frac{s_a - \max_b s_b}{\tau}\right) \cdot \frac{1}{(1 + c_a)^{0.4}}, \qquad \tau = \max\left(\frac{2}{3}(\max_b s_b - \min_b s_b), 0.05\right)$$
where $c_a$ is the number of offspring produced by parent $a$. An adaptive temperature $\tau$ focuses search when candidate scores diverge, while the exponentiated child penalty redirects budget toward under-explored stepping stones, preventing search stagnation.

**3. Two-Stage Training & Greedy Mixture Selection: Amortizing Cost and Fostering Generalization**
Running self-referential search from scratch for every downstream task is prohibitively expensive. SePO decouples the process into a two-stage pipeline:
- **Pre-Training**: Executes self-referential evolution on a diverse task mixture (e.g., ARC-AGI-1, LIMO, STEM, and MBPP) for $G=5$ generations with $K=2$ children, producing a single, broadly capable prompt agent $\tilde{p}^\star$;
- **Fine-Tuning**: Freezes $\tilde{p}^\star$ as the prompt agent's system prompt to optimize the task agent's prompt $p$ on a specific downstream task.
To construct the pre-training mixture efficiently, SePO employs a greedy task selection heuristic. Given an LLM judge evaluating task-skill similarity $\mathrm{TaskSim}$ and format similarity $\mathrm{FormatSim}$, candidate tasks $d$ are iteratively chosen to balance relevance to target tasks $U(d; \mathcal{T})$ against diversity relative to already selected tasks $\mathrm{Div}(d, M)$:
$$\mathrm{Score}(d \mid M) = \lambda U(d; \mathcal{T}) + (1-\lambda) \mathrm{Div}(d, M)$$
Evaluating candidate mixture sizes on proxy tasks (AIME'25 and ARC-AGI-1) reveals that a size-4 mixture provides the ideal trade-off, outperforming single-task setups while avoiding the gradient dilution and conflicting optimization signals observed in larger 8-task pools.

### A Worked Example
The fine-tuning trajectory on the MBPP Python code synthesis benchmark illustrates how SePO operates in practice:
1. **Input Assembly**: The prompt agent (powered by Gemini 3.1 Pro Preview and governed by pre-trained $\tilde{p}^\star$) is initialized with the MBPP task definition, task agent parameters (DeepSeek-V3.2 at temperature 0), initial seed prompt $p^{(0)}$ (Manual-CoT with simple `<ANSWER>` wrapping), and 16 training examples balanced at $\sim$1:1 between failures and successes.
2. **Error Diagnosis**: Guided by $\tilde{p}^\star$'s defensive principles, the prompt agent detects critical systematic failure modes: fatal `TypeError` exceptions caused by evaluation environment namespace collisions overriding built-in `max()` and `min()`, and string-versus-tuple assertion mismatches on single-element outputs.
3. **Targeted Mutation**: The prompt agent synthesizes an enhanced candidate prompt $p'$. Rather than altering the core function logic, it injects robust execution scaffolding: explicitly prohibiting the use of built-in `max()`/`min()` in favor of inline `if/else` comparisons, requiring helper functions and imports to be scoped internally within the main function, and handling tuple comma syntax.
4. **Validation and Archive Admission**: Evaluating the child prompt demonstrates immediate accuracy gains on held-in validation batches ($s_a > 0$). Candidate $p'$ passes the `keep_better` filter into archive $\mathcal{A}$, ultimately converging to a prompt achieving 96.20% accuracy on the MBPP test set.

## Key Experimental Results

### Main Results
Evaluated across five demanding benchmarks spanning olympiad mathematics (AIME'25), abstract visual reasoning (ARC-AGI-1), graduate-level science (GPQA), code generation (MBPP), and logic puzzles (Sudoku), SePO is compared against leading prompt optimization baselines. The task agent is DeepSeek-V3.2 and the prompt agent is Gemini 3.1 Pro Preview (mean over 5 random seeds):

| Method | AIME’25 (pass@1) | ARC-AGI-1 (pass@3) | GPQA (pass@1) | MBPP (pass@1) | Sudoku (pass@1) | Average Accuracy (Avg.) |
|---|---|---|---|---|---|---|
| **Manual-CoT** | 57.55 | 37.30 | 76.46 | 91.20 | 96.95 | 71.89 |
| **TextGrad** | 55.99 | 34.75 | 74.44 | 90.15 | 96.60 | 70.39 |
| **MetaSPO** | 57.71 | 37.27 | 75.51 | 89.30 | 96.80 | 71.32 |
| **SePO-Specialist** | 60.94 | 37.46 | 76.72 | 95.55 | 99.80 | 74.09 |
| **SePO-Generalist** | **64.22** | **43.39** | **78.18** | **96.20** | **99.90** | **76.38** |

### Ablation Study
To verify that both self-referential improvement and archive-based open-ended evolution are necessary, ablations were conducted on SePO-Generalist across all five tasks (mean over 5 runs):

| Configuration | AIME’25 | ARC-AGI-1 | GPQA | MBPP | Sudoku | Avg. Accuracy | Note |
|---|---|---|---|---|---|---|---|
| **SePO-Generalist (Full)** | **64.22** | **43.39** | **78.18** | **96.20** | **99.90** | **76.38** | Full model |
| **w/o Self-Improvement** | 62.81 | 39.76 | 76.21 | 95.95 | 99.95 | 74.94 | Removes pre-training; prompt agent remains fixed hand-written seed (-1.44 avg, -3.63 on ARC-AGI-1) |
| **w/o Open-Ended Evolution** | 57.24 | 41.58 | 73.74 | 91.10 | 99.55 | 72.64 | Replaces archive with linear search (-3.74 avg, -6.98 on AIME'25) |

### Key Findings
- **Overcoming the Static Optimizer Ceiling**: TextGrad and MetaSPO underperform even the unoptimized Manual-CoT baseline on several tasks (scoring 70.39 and 71.32 vs. 71.89 for Manual-CoT), revealing that static prompt optimizers struggle when facing diverse reasoning domains. SePO-Generalist outperforms Manual-CoT by +4.49 points on average and sets the highest accuracy on every single task.
- **Genuine Skill Acquisition over Memorization**: Sudoku is completely held out of every pre-training mixture, yet SePO-Generalist improves its test accuracy from 96.95% to 99.90%. Furthermore, pre-training mixtures lacking related domain tasks still consistently beat Manual-CoT across all tasks, proving that the prompt agent internalizes generalizable optimization heuristics rather than memorizing domain-specific answers.
- **Cross-Model Pair Robustness**: When switching the task agent to Gemini 3.1 Flash-Lite Preview and the prompt agent to Claude Opus 4.6, SePO-Generalist consistently outperforms Manual-CoT across all benchmarks, elevating average accuracy from 67.95% to 70.08% (+2.13 points).
- **Amortized Training Economy**: SePO-Generalist incurs a single pre-training cost of $37.14 shared across all tasks ($7.43 amortized per task). Adding target fine-tuning ($2.41–$15.51), SePO-Generalist is cheaper than per-task SePO-Specialist ($5.72–$37.63) and comparable to single-stage TextGrad ($14.75–$26.52) while achieving superior performance.

## Highlights & Insights
- **Symmetric Self-Referential Elegance**: By formalizing prompt optimization as an agent task in its own right, SePO avoids the infinite regress of creating higher-order meta-optimizers. Applying the exact same algorithm to both the agent and its supervisor mirrors the theoretical beauty of the Gödel Machine.
- **Balanced 1:1 Error Reflection**: Feeding a balanced 1:1 mixture of failure and success examples prevents the prompt agent from over-indexing on rare edge cases, enabling it to synthesize prompts that preserve core reasoning competencies while repairing specific vulnerabilities.
- **Stepping Stones in Discrete Optimization**: Adapting child-penalized evolutionary exploration to prompt spaces addresses the notorious brittleness of language optimization, demonstrating how non-linear candidate archives prevent premature convergence.

## Limitations & Future Work
- **Constrained Search Depth**: Constrained by context limits and token expenses, pre-training was restricted to 5 generations of 2 children, leaving deeper open-ended evolutionary dynamics unexplored.
- **Purely Prompt-Centric Scope**: The current self-referential loop modifies natural language system prompts exclusively, leaving agent Python tools, execution memory, and multi-agent network topologies untouched.
- **Future Directions**: Extending self-referential evolution to agent scaffolding, workflow graphs, and reinforcement-learning-guided test-time scaling presents an exciting frontier for autonomous agent design.

## Related Work & Insights
- **vs TextGrad**: While TextGrad backpropagates textual gradients through computation graphs, its backward critic is hand-engineered and static. SePO allows the critic to self-improve, avoiding local gradient traps in non-convex prompt landscapes.
- **vs PromptBreeder**: PromptBreeder co-evolves task and mutation prompts but caps its meta-stack with an unevolved hyper-mutation prompt. SePO achieves true closure and separates general skill acquisition (pre-training) from task adaptation (fine-tuning).
- **vs MetaSPO**: MetaSPO meta-learns a static global prompt across tasks, which fails to accommodate distinct domain requirements. SePO meta-learns the *process of optimization*, allowing downstream agents to retain customized domain workflows.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ First fully closed self-referential prompt optimization architecture eliminating static top-level meta-prompts.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorous evaluation across five diverse domains, detailed ablations, cross-model verification, and comprehensive token/monetary cost accounting.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear mathematical formalization, compelling philosophical motivation, and transparent appendices detailing evolved prompt texts.
- Value: ⭐⭐⭐⭐⭐ Provides an impactful blueprint for autonomous self-evolving agents, algorithmic prompt engineering, and meta-learning agent scaffolds.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] AgentGrad: Intervention-guided Prompt Optimization for Multi Agent Systems](https://en.papernotes.org/NeurIPS2026/llm_agent/agentgrad_intervention-guided_prompt_optimization_for_multi_agent_systems/)
- [\[NeurIPS 2026\] SkillOS: Learning Skill Curation for Self-Evolving Agents](skillos_learning_skill_curation_for_self-evolving_agents.md)
- [\[NeurIPS 2026\] MemSkill: Learning and Evolving Memory Skills for Self-Evolving Agents](memskill_learning_and_evolving_memory_skills_for_self_evolving_agents.md)
- [\[NeurIPS 2026\] FlashEvolve: Accelerating Agent Evolution with Asynchronous Stage Orchestration](https://en.papernotes.org/NeurIPS2026/llm_agent/flashevolve_accelerating_agent_self_evolution_with_asynchronous_stage_orchestrat/)
- [\[NeurIPS 2026\] SkillOpt: Executive Strategy for Self-Evolving Agent Skills](skillopt_executive_strategy_for_self-evolving_agent_skills.md)

</div>

<!-- RELATED:END -->
