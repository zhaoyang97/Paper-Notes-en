---
title: >-
  [Paper Note] GenEnv: Difficulty-Aligned Co-Evolution Between LLM Agents and Environment Simulators
description: >-
  [NeurIPS 2026][LLM Agent][Difficulty-Aligned Curriculum] GenEnv establishes a two-player co-evolutionary curriculum game where a generative environment simulator produces tasks targeting the agent's zone of proximal development via a Gaussian alpha-curriculum reward, outperforming 7B baselines by up to +40.3% and beating Gemini-based offline augmentation with 3.3x less synthetic data.
tags:
  - NeurIPS 2026
  - LLM Agent
  - Environment Simulator
  - Co-Evolution
  - Curriculum Learning
  - Reinforcement Learning
date: 2026-10-26
content_hash: bce3527c30052e49
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_agent/genenv_difficulty_aligned_co_evolution_between_llm_agents_and_environment_simula/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_agent/genenv_difficulty_aligned_co_evolution_between_llm_agents_and_environment_simula/) for clean math rendering, diagrams, and cross-venue search.

# GenEnv: Difficulty-Aligned Co-Evolution Between LLM Agents and Environment Simulators

**Conference**: NeurIPS 2026  
**arXiv**: [2512.19682](https://arxiv.org/abs/2512.19682)  
**Code**: [https://github.com/Gen-Verse/GenEnv](https://github.com/Gen-Verse/GenEnv)  
**Area**: LLM Agent  
**Keywords**: Environment Simulation, Co-Evolution, Difficulty-Aligned Curriculum, Reinforcement Learning, Data-Evolving Paradigm  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_agent/genenv_difficulty_aligned_co_evolution_between_llm_agents_and_environment_simula/](https://en.papernotes.org/NeurIPS2026/llm_agent/genenv_difficulty_aligned_co_evolution_between_llm_agents_and_environment_simula/)  

## TL;DR
GenEnv establishes a two-player co-evolutionary game between an agent and a generative environment simulator, using a Gaussian-shaped $\alpha$-curriculum reward to anchor task difficulty in the agent's "zone of proximal development" and outperforming Gemini 2.5 Pro offline augmentation using 3.3$\times$ less synthetic data.

## Background & Motivation
Developing proficient Large Language Model (LLM) agents capable of complex multi-turn web navigation, tool orchestration, and embodied decision-making is fundamentally constrained by severe data acquisition bottlenecks. Standard agent training paradigms heavily rely on static, pre-collected expert demonstration datasets. However, continuous trial-and-error in real-world environments is exceptionally costly, plagued by execution latency, and difficult to parallelize safely. Furthermore, static datasets represent frozen, historical slices of reality that fail to expose agents to edge-case anomalies in open-ended deployments—such as cascading failures triggered by subtle UI button renamings—and cannot adapt training difficulty as the agent's capabilities advance.

To bypass the high expense of real-world interactions, synthesizing offline trajectories using powerful commercial teacher LLMs has become the standard workaround. Yet, scaling static synthetic corpora rapidly encounters diminishing returns: once static datasets fail to target an agent's current weak spots, accumulating more untargeted teacher trajectories provides minimal gradient signal. This conventional "model-evolving" paradigm—optimizing a policy over a fixed data distribution—neglects the bidirectional pedagogical dynamics between teacher environments and learners. As an agent masters baseline abilities, it requires an adaptive environment capable of systematically stress-testing its failure boundaries.

This paper proposes the Data-Evolving Paradigm through GenEnv, reframing agent training as a difficulty-aligned co-evolutionary game between an Agent Policy and an Environment Simulator Policy. Rather than serving as static rule-based execution environments, the generative simulator functions as a learnable curriculum policy optimized to identify the agent's breaking points. **Core Idea: by introducing a Gaussian-shaped $\alpha$-curriculum reward, GenEnv creates a co-evolutionary game where the environment simulator dynamically targets the agent's "zone of proximal development," replacing massive static offline data augmentation with an adaptive, self-calibrating simulation loop.**

## Method

### Overall Architecture
GenEnv models agent optimization as a two-player curriculum game between an Agent Policy $\pi_{\text{agent}}$ and an Environment Policy $\pi_{\text{env}}$. During each training epoch, $\pi_{\text{env}}$ generates a batch of task instances conditioned on seed tasks and historical performance summaries, complete with context goals, constraint specifications, and executable checkers. The agent interacts with these generated environments, executing multi-turn reasoning and tool calls to yield rollout traces. The system then evaluates the agent's outcomes and computes dual rewards: a task completion reward $R_{\text{agent}}$ for the agent, and a difficulty-alignment reward $R_{\text{env}}$ for the simulator. Both policies are updated asynchronously, while valid interaction traces and high-reward environment generations are accumulated into two growing training pools, driving an upward spiral of task difficulty and agent capability.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Seed Tasks and Environment Context"] --> B["Online Task Generation<br/>π_env generates task batch T_t"]
    B --> C["Agent Interaction and Rollouts<br/>π_agent executes reasoning traces E_t"]
    C --> D["Dual Reward Assessment & Filtering<br/>Compute R_agent and Gaussian α-curriculum reward R_env"]
    D --> E["Dual Asymmetric Policy Updates<br/>Agent updated via GRPO, simulator fine-tuned via RWR"]
    E --> F["Dual Growing Experience Pools<br/>Valid traces to D_train, weighted tasks to D_env"]
    F -->|Dynamic distribution evolution| B
```

### Key Designs

**1. Difficulty-aligned $\alpha$-curriculum reward and filtering: anchoring the zone of proximal development**
Standard adversarial environment generation often degenerates into unhelpful extremes—either proposing impossible puzzles that starve the agent of positive feedback, or collapsing into trivial tasks that offer no learning gradient. Inspired by Vygotsky's developmental psychology concept of the "zone of proximal development", GenEnv shapes the environment reward via a bell-shaped Gaussian function:
$$R_{\text{env}}(\hat{p}) = \exp\left(-\beta (\hat{p} - \alpha)^2\right)$$
where $\hat{p} = k/n$ denotes the empirical success rate across $n$ generated task variations within the batch, $\alpha \in (0, 1)$ defines the target success rate (set to $\alpha = 0.5$ by default), and $\beta > 0$ governs the sharpness of the reward curve. When the agent's success rate aligns with 0.5, $R_{\text{env}}$ reaches its peak of 1.0; tasks that are either already mastered ($\hat{p} \to 1$) or hopeless ($\hat{p} \to 0$) receive exponentially decaying rewards. In addition, GenEnv enforces an explicit difficulty filter: task batches deviating beyond $|\hat{p} - \alpha| > k_{\min}$ (with $k_{\min} = 0.1$) are discarded from environment policy updates, preventing the simulator from overfitting to transient variance spikes.

**2. Theoretical grounding of intermediate difficulty and ranking consistency: maximizing agent gradient signal**
Why does an intermediate target of $\alpha = 0.5$ provide optimal curriculum dynamics? The paper formalizes this under a stylized policy gradient setting with baseline $b(\tau) = p(\tau)$. Assuming bounded score function variance across binary outcomes, the expected squared gradient norm of the REINFORCE-style estimator is strictly proportional to the Bernoulli reward variance:
$$\mathbb{E}\left[\|g(\tau, r)\|^2\right] \propto p(\tau)(1 - p(\tau)) = \frac{1}{4} - \left(p(\tau) - \frac{1}{2}\right)^2$$
This concave quadratic achieves its unique global maximum at $p(\tau) = 0.5$, proving that tasks of intermediate difficulty maximize the stochastic gradient learning signal for the agent. Furthermore, Theorem 1 demonstrates that ranking tasks via $R_{\text{env}}$ is statistically consistent. For two task families with true success probabilities $p_1, p_2$ and distances to target $\Delta_1 < \Delta_2$, the probability of an erroneous ranking under $n = \min\{n_1, n_2\}$ rollouts decays exponentially via Hoeffding's inequality:
$$\Pr\left(R_{\text{env}}(\hat{p}_1) \le R_{\text{env}}(\hat{p}_2)\right) \le 4 \exp\left(-\frac{2}{9}(\Delta_2 - \Delta_1)^2 n\right)$$
This theoretical guarantee ensures that even with finite noisy batch rollouts, the simulator consistently prioritizes task distributions offering the strongest learning signal.

**3. Asymmetric dual optimization and online experience aggregation: closing the self-evolving loop**
To ensure stable optimization across both players, GenEnv employs heterogeneous learning algorithms tailored to their respective roles. The agent policy $\pi_{\text{agent}}$ optimizes task success $R_{\text{agent}}$—encompassing exact execution matching for structured tool calls and soft similarity for open-ended text—using Group Relative Policy Optimization (GRPO), leveraging group-level advantage baselines for multi-step reasoning stability. Conversely, the environment policy $\pi_{\text{env}}$ is updated via Reward-Weighted Regression (RWR), weighting task-generation prompt-completion pairs proportionally to $\exp(\lambda R_{\text{env}}(\hat{p}))$ (with $\lambda = 1.0$) combined with a KL-divergence constraint to maintain linguistic validity and diversity. Crucially, the training data flow is closed by two dynamically expanding pools: $\mathcal{D}_{\text{train}}$ stores syntactically valid and checker-passing agent traces to support on-policy replay, while $\mathcal{D}_{\text{env}}$ aggregates reward-weighted task generations to steer subsequent task synthesis towards the agent's shifting frontiers.

### A Worked Example
Consider a multi-turn flight booking and billing workflow from the API-Bank benchmark:
1. **Task Synthesis**: The environment simulator $\pi_{\text{env}}$ receives tool specifications for flight lookups and credit card transactions, generating a 64-variation task batch with composite user constraints (e.g., "book an early morning flight and apply frequent flyer point deductions before processing card payment").
2. **Agent Rollout**: The agent $\pi_{\text{agent}}$ attempts the batch. Early in training, the agent handles individual queries accurately but frequently stumbles on parameter alignment between loyalty discounts and payment gateway handshakes, succeeding on 32 out of 64 tasks ($\hat{p} = 32/64 = 0.50$).
3. **Reward Evaluation & Filtering**: Because $|\hat{p} - 0.5| = 0 \le 0.1$, the batch lands squarely in the zone of proximal development, yielding the maximum environment reward $R_{\text{env}} = \exp(0) = 1.0$.
4. **Dual Update & Data Flow**: The 64 generated tasks are weighted and appended to the environment SFT pool $\mathcal{D}_{\text{env}}$, while valid execution rollouts enter $\mathcal{D}_{\text{train}}$. The agent updates its tool-calling policy via GRPO, and the simulator updates its generation weights via RWR. By epoch 6, as the agent masters this difficulty level, its average reasoning length automatically increases from 137 to 204 tokens, and the simulator organically advances toward more intricate multi-hop tool dependencies without manual curriculum scheduling.

### Loss & Training
Both the Agent Policy and the Environment Policy are initialized from Qwen2.5-7B-Instruct and trained for 10 epochs.
- **Agent Policy Optimization**: Trained via GRPO with batch size 64, maximum sequence length 9,000 tokens (prompt + response), using AdamW with learning rate $1 \times 10^{-6}$.
- **Environment Policy Optimization**: Fine-tuned via RWR with batch size 64, AdamW learning rate $5 \times 10^{-7}$, and weighting temperature $\lambda = 1.0$. Updates enforce a KL-divergence threshold penalty relative to the initial simulator to prevent mode collapse.

## Key Experimental Results

### Main Results
GenEnv was evaluated across five diverse agent benchmarks: embodied reasoning (ALFWorld), long-context function calling (BFCL), interactive tool use (API-Bank), compositional multi-hop QA (Bamboogle), and end-to-end multi-constraint planning (TravelPlanner). Baselines include open 7B RL-tuned agents and large open-weight models ranging up to 405B parameters.

| Model Category | Model | ALFWorld | BFCL | API-Bank | Bamboogle | TravelPlanner | Average |
|---|---|---|---|---|---|---|---|
| Large Scale (>10B) | Llama 3.1 405B | 65.3 | 5.5 | 74.4 | **77.6** | 16.5 | 47.9 |
| Large Scale (>10B) | GPT-OSS 120B | 60.4 | 21.9 | 53.6 | 29.6 | 14.7 | 36.0 |
| Large Scale (>10B) | Qwen 2.5 72B | **63.5** | **35.3** | 54.9 | 69.6 | 20.5 | **48.8** |
| Large Scale (>10B) | Llama 3.1 70B | 60.1 | 13.4 | 64.3 | 76.8 | 17.6 | 46.4 |
| Large Scale (>10B) | Qwen 3 32B | 52.3 | 33.8 | 63.8 | 71.2 | **22.5** | 48.7 |
| Large Scale (>10B) | GPT-OSS 20B | 53.6 | 24.4 | 41.2 | 33.6 | 14.9 | 33.5 |
| Large Scale (>10B) | Qwen 3 14B | 37.8 | 29.4 | 66.7 | 76.0 | 14.7 | 44.9 |
| 7B Baselines | ReSearch | 18.7 | 5.0 | 65.3 | 68.0 | 16.4 | 34.7 |
| 7B Baselines | SearchR1 | 16.1 | 5.0 | 63.3 | 67.2 | 16.1 | 33.5 |
| 7B Baselines | Qwen 2.5 7B | 14.2 | 7.0 | 61.6 | 68.0 | 14.3 | 33.0 |
| 7B Baselines | ToRL | 8.0 | 0.0 | 54.1 | 34.4 | 14.8 | 22.3 |
| **Ours** | **GenEnv (7B)** | **54.5** | **41.8** | **79.1** | **76.0** | **16.6** | **53.6** |

### Ablation Study
To isolate the benefit of difficulty-aligned co-evolution from generic synthetic data scaling, the authors compared GenEnv against static and unaligned simulator baselines as well as external teacher augmentation using Gemini 2.5 Pro on the BFCL benchmark.

| Training Configuration | Synthetic Data Paradigm | Synthetic Data Multiplier | BFCL Validation Score | Performance Note |
|---|---|---|---|---|
| **GenEnv (Full Model)** | Online adaptive simulation + $R_{\text{env}}$ alignment | 1.0x (dynamic loop) | **0.458** | **Best performance & data efficiency** |
| GenEnv-Random | Dynamic simulation, $R_{\text{env}}$ optimization disabled | 1.0x (unaligned dynamic) | 0.408 | 12.3% drop relative to full GenEnv |
| GenEnv-Static | Pre-generated 3,264 fixed synthetic variations | 6.0x static data | 0.385 | Static synthesis fails to track agent weaknesses |
| Gemini-Offline (2x) | Gemini 2.5 Pro offline synthesis (957 samples) | 1.76x teacher data | 0.412 | Diminishing returns from untargeted data |
| Gemini-Offline (3.3x)| Gemini 2.5 Pro offline synthesis (1,777 samples) | 3.27x teacher data | 0.438 | Trailing GenEnv despite 3.3x more synthetic data |

### Key Findings
- **Data Efficiency over Teacher Scaling**: GenEnv (0.458 on BFCL) outperforms Gemini-Offline 3.3x (0.438) while utilizing 3.3$\times$ less synthetic data. Generating difficulty-aligned, on-policy training experiences provides substantially stronger per-sample gradient signals than distilling large quantities of untargeted trajectories from stronger proprietary models.
- **Surpassing Massive Models**: With an overall average score of 53.6, GenEnv 7B comfortably surpasses all 7B baselines (Qwen 2.5 7B at 33.0, ReSearch at 34.7) and outscores prominent large models including Llama 3.1 70B (46.4), Qwen 2.5 72B (48.8), and Llama 3.1 405B (47.9), demonstrating remarkable gains on embodied execution (ALFWorld 54.5 vs 14.2) and complex tool use (BFCL 41.8 vs 7.0).
- **Emergent Self-Calibrating Curriculum**: During training, the agent's success rate on simulator-generated tasks begins at 0.138 and smoothly converges to a tightly controlled difficulty band centered around $\alpha = 0.5$ ($[0.4, 0.6]$). As task difficulty organically escalates, the required reasoning length expands by +49% (137 to 204 tokens) without training divergence or reward hacking.

## Highlights & Insights
- **Data-Evolving Paradigm Shift**: Rather than fixing training datasets and optimizing model weights in isolation, GenEnv treats the data distribution itself as a dynamic, learnable policy driven by the student agent's real-time failure boundary.
- **Rigorous Mathematical Grounding for ZPD**: GenEnv formalizes Vygotsky's pedagogical concept by proving that intermediate success probability ($p = 0.5$) maximizes REINFORCE gradient variance, uniting intuitive educational psychology with policy gradient theory.
- **Symmetric Small-Model Self-Play**: Eliminates reliance on expensive external API calls for synthetic data bootstrapping by having two open-weight 7B models co-evolve autonomously, offering an accessible blueprint for scalable agent post-training.

## Limitations & Future Work
- **Checker and Verifiability Reliance**: GenEnv's environment reward computation requires verifiable execution checkers or structured targets; scaling to highly open-ended, non-programmatic creative domains remains non-trivial.
- **Simulator Prior Bound**: The simulator's task variety is constrained by the base model's domain knowledge; if the simulator hallucinates non-existent API behaviors, the agent may learn brittle strategies.
- **Future Directions**: Extending GenEnv to multi-modal embodied simulation involving physics engines, and incorporating multi-agent adversarial games for interactive cybersecurity and web browsing.

## Related Work & Insights
- **vs. Static Trajectory Synthesis (e.g., ToolBench, AgentBank)**: Prior methods synthesize large fixed corpora offline using strong teacher models; GenEnv synthesizes tasks on-the-fly aligned with the student's evolving frontier, achieving superior performance with 3.3$\times$ less data.
- **vs. Unconstrained Adversarial Generation (e.g., PAIRED, POET)**: Standard adversarial environments frequently overpower the agent with unsolvable tasks; GenEnv's Gaussian $\alpha$-curriculum reward enforces a sweet spot around 50% success, ensuring stable and non-collapsing curriculum progression.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Formulating difficulty-aligned co-evolution between LLM agents and simulators with proven gradient-maximizing $\alpha$-rewards is deeply original.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorous evaluation across 5 diverse benchmarks, comparison against 7B to 405B models, and explicit data-efficiency ablations.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear narrative, elegant formal proofs, and highly informative training dynamic visualizations.
- Value: ⭐⭐⭐⭐⭐ Provides a practical, cost-effective paradigm for post-training capable agents without expensive real-world interactions or massive teacher distillation.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] OASES: Outcome-Aligned Search-Evaluation Co-Training for Agentic Search](oases_outcome_aligned_search_evaluation_co_training_for_agentic_search.md)
- [\[NeurIPS 2026\] SkillForge: Co-Evolving Skills and Agents via Dynamic Skill Lifecycles](https://en.papernotes.org/NeurIPS2026/llm_agent/skillforge_co-evolving_skills_and_agents_via_dynamic_skill_lifecycles/)
- [\[NeurIPS 2026\] MAGE: Multi-Agent Self-Evolution with Co-Evolutionary Knowledge Graphs](https://en.papernotes.org/NeurIPS2026/llm_agent/mage_multi_agent_self_evolution_with_co_evolutionary_knowledge_graphs/)
- [\[NeurIPS 2026\] EVOCHAMBER: Test-Time Co-evolution of Multi-Agent System at Individual, Team, and Population Scales](evochamber_test-time_co-evolution_of_multi-agent_system_at_individual_team_and_p.md)
- [\[AAAI 2026\] Co-EPG: A Framework for Co-Evolution of Planning and Grounding in Autonomous GUI Agents](../../AAAI2026/llm_agent/co-epg_a_framework_for_co-evolution_of_planning_and_groundin.md)

</div>

<!-- RELATED:END -->
