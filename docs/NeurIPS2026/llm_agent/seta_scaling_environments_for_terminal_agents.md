---
title: >-
  [Paper Note] SETA: Scaling Environments for Terminal Agents
description: >-
  [NeurIPS 2026][LLM Agent][Terminal Agent] Scaling verifiable terminal RL environments with SETA-Synth and SETA-Evol, achieving SOTA 8B performance on Terminal-Bench 2.0.
tags:
  - NeurIPS 2026
  - LLM Agent
  - Terminal Agent
  - Reinforcement Learning
  - Environment Synthesis
date: 2026-10-30
content_hash: a1b2c3d4e5f67890
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_agent/seta_scaling_environments_for_terminal_agents/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_agent/seta_scaling_environments_for_terminal_agents/) for clean math rendering, diagrams, and cross-venue search.

# SETA: Scaling Environments for Terminal Agents

**Conference**: NeurIPS 2026  
**arXiv**: [2607.10891](https://arxiv.org/abs/2607.10891)  
**OpenReview**: [https://openreview.net/forum?id=9UIuxqt9cc](https://openreview.net/forum?id=9UIuxqt9cc)  
**Code**: [https://github.com/camel-ai/seta](https://github.com/camel-ai/seta)  
**Area**: LLM Agent  
**Keywords**: terminal agent, reinforcement learning, environment synthesis, adaptive evolution, automated verification  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_agent/seta_scaling_environments_for_terminal_agents/](https://en.papernotes.org/NeurIPS2026/llm_agent/seta_scaling_environments_for_terminal_agents/)  

## TL;DR
Addressing the critical lack of scalable training environments and reliable verification signals for terminal agents, SETA introduces a scalable framework combining grounded multi-source synthesis (SETA-Synth) with adaptive difficulty and context evolution (SETA-Evol), creating SETA-Env with over 4,500 executable containerized RL environments and achieving state-of-the-art results on Terminal-Bench 2.0 for both 8B and large-scale backbones.

## Background & Motivation
As large language models transition from text generation engines toward autonomous agents executing tools across diverse interfaces, the command-line terminal remains one of the most expressive, general-purpose computer-use substrates. Unlike software engineering agents that focus on well-bounded repository edits, terminal agents operate in open, stateful, and partially observable environments: every bash invocation may silently alter the underlying system state, requiring precise coordination across heterogeneous utilities. However, scaling terminal-agent reinforcement learning (RL) is fundamentally impeded by the severe scarcity of scalable, grounded, and execution-verified environments. While software engineering benchmarks like SWE-bench naturally draw ground-truth supervision from GitHub pull requests, general terminal workflows lack natural supervision data, demanding the simultaneous generation of containerized environments, coherent instructions, and robust test suites.

Furthermore, existing synthetic environment pipelines fail to provide fine-grained difficulty calibration. Direct extraction from real-world forums yields heavily skewed difficulty distributions where tasks are either trivial (100% pass rate) or insurmountable (0% pass rate) for a given agent. In reinforcement learning frameworks like GRPO, policy gradient updates rely directly on within-group reward variance; tasks lacking reward variability yield zero learning signals. Conversely, purely ungrounded LLM synthesis produces unrealistic scenarios detached from genuine developer workflows and frequently suffers from flawed verification logic.

To reconcile the triad of real-world grounding, rigorous verifiability, and optimal difficulty distribution, this work proposes SETA, a dual-pipeline framework for continuously scaling verifiable terminal environments. **Core idea: decouple terminal environment construction into source-adaptive synthesis grounded in human Q&A (SETA-Synth) and model-calibrated difficulty and context evolution (SETA-Evol), coupled with post-rollout trajectory auditing to purge latent specification flaws.**

## Method

### Overall Architecture
The SETA framework comprises two tightly coordinated pipelines: SETA-Synth transforms diverse human-validated sources (Stack Overflow, Unix/Linux StackExchange, Kaggle Notebooks, NL2Bash) into standardized containerized tasks in the Harbor format; SETA-Evol subsequently monitors the training model's pass-rate distribution to adaptively apply difficulty increase, difficulty decrease, or context shift mutations, maintaining environments within the model's productive RL learning frontier. All environments undergo rigorous dual verification (no-op baseline and oracle ground-truth runs) alongside an independent trajectory judge to eliminate hidden test flaws.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Diverse Real-World Sources<br/>StackOverflow / Kaggle / NL2Bash"] --> B["SETA-Synth: Source-Adaptive Synthesis<br/>Idea Agent draft spec + Datapoint Agent instantiation"]
    B --> C["Dual Execution Verification<br/>No-op check + Oracle ground-truth validation"]
    C --> D["Trajectory Audit: Post-Rollout Judge<br/>Filter design flaws caused by unstated test literals"]
    D --> E["SETA-Evol: Adaptive Difficulty & Context Evolution<br/>Rebalance tasks into the productive RL training zone"]
    E --> F["GRPO Training with Partial-Progress Reward<br/>Dense test-ratio signal + full-completion bonus"]
    F -->|Updated Policy Capability Frontier| E
```

### Key Designs

**1. SETA-Synth: Source-Adaptive Synthesis and Post-Rollout Trajectory Auditing**
Synthesizing realistic environments from scratch often leads to ungrounded or synthetic artifacts, while online developer forums feature heterogeneous structures and lack verification suites. SETA-Synth addresses this via a decoupled two-agent paradigm: source-specific adapter prompts guide the Idea Agent to extract problem-solution pairs and expand them into a unified intermediate draft specification, after which the Datapoint Agent instantiates the environment into a Dockerfile, oracle solution script (`solve.sh`), unit test suite (`test_state.py`), and task instruction. To overcome the pervasive issue of "test-instruction mismatch"—where test suites enforce arbitrary hidden conventions (such as unstated JSON schema keys or exact output formatting) that oracle solutions pass because both were authored by the same LLM—SETA deploys a Trajectory Judge Agent. The judge audits tasks where all independent agent rollouts fail (100% rollout failure rate) by analyzing terminal logs, failure distributions, and test source code, successfully discarding 94 flawed tasks (~2%) that would otherwise inject false-negative noise into RL training.

**2. SETA-Evol: Model-Calibrated Difficulty and Context Evolution**
For reinforcement learning with group relative advantage estimation (GRPO) to remain sample-efficient, environments must produce within-group reward variance. Environments that are consistently passed or failed yield identical rewards across rollouts, collapsing advantage estimates to zero. SETA-Evol dynamically selects mutation operators calibrated against the model's empirical pass rate $r$:
- **Difficulty Increase ($d_1$)**: For easy tasks ($r > 0.5$), it introduces stricter operational constraints, edge cases, or multi-step dependencies to push the task toward the learning frontier;
- **Difficulty Decrease ($d_1$)**: For unsolved tasks ($r = 0$ with partial progress potential), it eliminates secondary constraints or simplifies prerequisites to pull them into the learnable zone;
- **Context Shift ($b_1$)**: For medium tasks ($r \in (0, 0.5]$), it preserves task difficulty while rotating technology stacks (e.g., swapping Nginx for Apache, or scikit-learn for caret).
Empirical evaluations demonstrate that under difficulty decrease, the median pass rate shifts from 6% to 38%, while difficulty increase curtails easy tasks from 83% to 69%, systematically populating the productive learning regime.

**3. Partial-Progress Reward Formulation and Sandboxed Interaction Toolkit**
Terminal interaction under sparse binary rewards ($r=1$ if all tests pass, $0$ otherwise) suffers from extreme gradient sparsity, especially across long multi-turn trajectories. To establish dense and monotonic optimization signals, SETA formulates a partial-progress reward based on the ratio of passed unit tests supplemented by a completion bonus:
$$r = \frac{N_{\text{passed}}}{N_{\text{total}}} + 0.2 \cdot \mathbb{I}\left(\frac{N_{\text{passed}}}{N_{\text{total}}} = 1\right)$$
where $N_{\text{passed}}$ denotes the count of passed unit tests, $N_{\text{total}}$ is the total number of tests, and $\mathbb{I}(\cdot)$ grants an additional 0.2 bonus when the environment is fully solved. This design elevates the fraction of training environments providing informative reward variance from 49% to 86%. To ensure execution stability, the accompanying TerminalToolkit executes commands within isolated Docker containers, automatically converts timed-out blocking processes into non-blocking background sessions, strips ANSI codes, and applies balanced output truncation (head 500 + tail 500 characters) to prevent context buffer overflow.

### Loss & Training
The policy is trained using Group Relative Policy Optimization (GRPO) with dynamic sampling filtering uninformative uniform-reward batches:
$$\mathcal{J}(\theta) = \mathbb{E}_{(h, s, a, R) \sim \mathcal{D}} \left[ \min\left( \frac{\pi_\theta(a \mid h, s)}{\pi_{\text{old}}(a \mid h, s)} A, \, \operatorname{clip}\left(\frac{\pi_\theta(a \mid h, s)}{\pi_{\text{old}}(a \mid h, s)}, 1 - \epsilon_{\text{low}}, 1 + \epsilon_{\text{high}}\right) A \right) \right] - \beta D_{\text{KL}}(\pi_\theta(a \mid h, s) \parallel \pi_{\text{ref}}(a \mid h, s))$$
where the group advantage $A$ is computed across parallel rollouts within each environment. For Qwen3-8B, optimization uses the Adam optimizer with a constant learning rate of $1.70 \times 10^{-5}$, PPO clipping parameter $\epsilon_{\text{clip}} = 0.4$, 16 trajectories sampled per task, and 40 training epochs.

## Key Experimental Results

### Main Results
On the challenging Terminal-Bench 1.0 and 2.0 evaluation suites, models trained on SETA-Env demonstrate superior performance compared to existing baselines:

| Model | Size | Method | Terminal-Bench 1.0 (pass@1) | Terminal-Bench 2.0 (pass@1) |
|---|---|---|---|---|
| Qwen3-8B (base) | 8B | — | $7.8 \pm 1.2\%$ | $3.1 \pm 0.6\%$ |
| Qwen3-32B (base) | 30B | — | $11.25\%$ | $3.4 \pm 1.6\%$ |
| OpenThoughts-Agent-v1-RL | 8B | RL | — | $4.9\%$ |
| Endless Terminals-8B | 8B | SFT + RL | — | $6.7\%$ |
| Nemotron-Terminal-8B | 8B | SFT (254k+ teacher trajectories) | — | $13.0 \pm 2.2\%$ |
| **SETA (RL, Ours)** | **8B** | **RL (SETA-Env)** | **$17.8 \pm 1.2\%$** | **$10.7 \pm 1.3\%$** (best run: $12\%$) |
| DeepSeek-V4-Flash | — | — | — | $40.0\%$ |
| **DeepSeek-V4-Flash + SETA (RL)** | **—** | **RL (SETA-Env)** | **—** | **$43.0 \pm 2.5\%$** |
| GPT-OSS-120B | 120B | — | — | $14.2 \pm 2.3\%$ |

Downstream evaluation across code translation, iterative compilation, and program repair benchmarks illustrates the transferability of terminal skills:

| Model | Size | CRUST-Bench (pass@4) | CompileBench (pass@4) | QuixBugs (pass@4) |
|---|---|---|---|---|
| Qwen3-8B (base) | 8B | $15\%$ | $6.7\%$ | $7.5\%$ |
| Qwen3-30B-A3B (base) | 30B | $28\%$ | $13.3\%$ | $13.8\%$ |
| **SETA (RL, Ours)** | **8B** | **$24\%$** | **$40\%$** | **$15.0\%$** |

### Ablation Study
Evaluation of SETA-Evol mutation operators, reward variance, and trajectory validation efficacy:

| Configuration / Dimension | Sample Count $n$ | Metric Shift (Qwen3-8B pass rate) | Intended Direction Alignment |
|---|---|---|---|
| SETA-Evol Difficulty Decrease (`slight_decrease`) | 505 | Median pass rate $6\% \to 38\%$ | $77\%$ aligned with target |
| SETA-Evol Difficulty Increase (`increase_difficulty`) | 143 | Median pass rate $83\% \to 69\%$ | $60\%$ aligned with target |
| Reward Formulation: Binary vs. Partial-Progress | 4,567 | Informative reward variance tasks: $49\% \to 86\%$ | Substantially prevents gradient starvation |
| Trajectory Judge Auditing | Audit pool | Identified & pruned 94 design flaw tasks (~2%) | Purged unstated literal assumptions |

### Key Findings
- **Breakthrough RL Scaling at 8B Scale**: Training on just 560 subsampled SETA-Env tasks improves Qwen3-8B from 3.1% to 10.7% (with peak runs reaching 12%) on Terminal-Bench 2.0—a 3.3× gain that outperforms all comparable RL models and rivals Nemotron-Terminal-8B, which required over 254k teacher trajectories.
- **Cross-Backbone Generalization**: When applied to the MoE foundation model DeepSeek-V4-Flash, SETA boosts pass@1 from 40% to 43% and pass@5 from 54% to 58%, proving that environment diversity and dense reward structures transfer across disparate model families.
- **Incentivizing Grounded Troubleshooting**: Qualitative trajectory analysis demonstrates that while un-tuned Chain-of-Thought models output 11× more tokens without making progress against missing systemd or sudo errors, SETA-RL agents learn to diagnose container constraints and adaptively restructure commands.

## Highlights & Insights
- **Post-Rollout Trajectory Auditing Resolves Author Bias**: The Trajectory Judge Agent decouples test verification from generator bias, diagnosing shared false-negative assumptions across rollouts in a fresh context.
- **Closed-Loop Frontier Calibration**: By dynamically shifting task distributions based on empirical pass-rate thresholds, SETA-Evol prevents RL collapse in uninformative zero-variance regimes.
- **Cross-Domain Transfer to Compilation and Debugging**: Mastering interactive shell workflows translates directly into superior build-system repair, propelling CompileBench performance from 6.7% to 40%.

## Limitations & Future Work
- **Subsampled RL Training Budget**: Due to container virtualization overheads, the primary RL experiments utilized 560 environments rather than the full 4,567-task dataset, leaving room for further scaling.
- **Scope Constrained to Textual CLI**: The environment currently focuses on command-line shell interfaces, omitting multimodal modalities such as browser or GUI desktop interactions.

## Related Work & Insights
- **vs. SWE-Gym / SWE-bench**: While SWE benchmarks rely on existing repository PRs, SETA creates verifiable tasks spanning system administration, ML training, and data workflows without requiring preexisting GitHub issues.
- **vs. TermiGen / Endless Terminals**: Prior approaches focus primarily on trajectory gathering for SFT, whereas SETA incorporates adaptive difficulty evolution specifically designed to maintain optimal reward variance for RL.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ [Innovative adaptive evolution operators and post-rollout trajectory judge for environment verification]
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ [Extensive evaluations across multiple benchmarks, model families, and transfer tasks]
- Writing Quality: ⭐⭐⭐⭐⭐ [Rigorous presentation with clear mathematical definitions and insightful case studies]
- Value: ⭐⭐⭐⭐⭐ [Open-sourcing 4,500+ verified containerized environments is a milestone for autonomous agent RL]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] ECHO: Terminal Agents Learn World Models for Free](echo_terminal_agents_learn_world_models_for_free.md)
- [\[NeurIPS 2026\] CLIFT: Conformal Self-Verification for Web Agent Training and Test-Time Scaling](https://en.papernotes.org/NeurIPS2026/llm_agent/clift_conformal_self_verification_for_web_agent_training_and_test_time_scaling/)
- [\[NeurIPS 2026\] Democratizing Tool Learning with Environments Fully Simulated by a Free 8B Language Model](https://en.papernotes.org/NeurIPS2026/llm_agent/democratizing_tool_learning_with_environments_fully_simulated_by_a_free_8b_langu/)
- [\[CVPR 2026\] WebGym: Scaling Training Environments for Long-Horizon Visual Web Agents with Realistic Tasks](../../CVPR2026/llm_agent/webgym_scaling_training_environments_for_long-horizon_visual_web_agents_with_rea.md)
- [\[NeurIPS 2026\] LITMUS: Benchmarking Behavioral Jailbreaks of LLM Agents in Real OS Environments](litmus_benchmarking_behavioral_jailbreaks_of_llm_agents_in_real_os_environm.md)

</div>

<!-- RELATED:END -->
