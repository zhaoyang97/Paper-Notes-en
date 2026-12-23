---
title: >-
  [Paper Note] Agent-Reflex: Teaching Language Agents to Act Reflectively
description: >-
  [ICLR 2027][LLM Agent][Agent Reflection] Three-stage training framework mining environment-level reflection meta-skills from real tool failures and internalizing them via ReSFT and ORPO, reaching 58.6 overall across five tool-use benchmarks and 29.1 on AgentNoiseBench.
tags:
  - ICLR 2027
  - LLM Agent
  - Agent Reflection
  - Noisy Tool Use
  - On-Policy Distillation
date: 2026-12-19
content_hash: d841a9f6e0d590a2
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_agent/agent-reflex_teaching_language_agents_to_act_reflectively/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_agent/agent-reflex_teaching_language_agents_to_act_reflectively/) for clean math rendering, diagrams, and cross-venue search.

# Agent-Reflex: Teaching Language Agents to Act Reflectively

**Conference**: ICLR 2027  
**arXiv**: [2610.17953](https://arxiv.org/abs/2610.17953)  
**OpenReview**: [https://openreview.net/forum?id=pIJ0FMoWhq](https://openreview.net/forum?id=pIJ0FMoWhq)  
**Code**: [https://github.com/RUC-NLPIR/Agent-Reflex](https://github.com/RUC-NLPIR/Agent-Reflex)  
**Area**: LLM Agent  
**Keywords**: Agent Reflection Learning, Noisy Tool Interaction, Environment Synthesis, On-Policy Distillation, Reinforcement Learning  
**Web**: [https://en.papernotes.org/ICLR2027/llm_agent/agent-reflex_teaching_language_agents_to_act_reflectively/](https://en.papernotes.org/ICLR2027/llm_agent/agent-reflex_teaching_language_agents_to_act_reflectively/)  

## TL;DR
Agent-Reflex is a three-stage training framework that mines reusable environment-level reflection meta-skills from grounded tool failures (RSD), internalizes local repair, global recovery, and user-guided correction via verifiable supervised fine-tuning (ReSFT), and couples noisy agentic RL with confidence-weighted on-policy distillation (ORPO), achieving 58.6 overall on five long-horizon tool-use benchmarks and 29.1 on AgentNoiseBench with a Qwen3-8B backbone.

## Background & Motivation
Large language models have progressed from single-turn chatbots into interactive agents handling multi-step tool workflows, and recent work on scaling executable, database-backed environments (such as EnvScaler, ScaleEnv, and Agent-World) has substantially broadened tool coverage and out-of-distribution generalization. Yet these training pipelines still rest on an idealized assumption: tool calls always return clean, deterministic observations and users rarely intervene mid-execution. In real deployments, MCP tool services frequently emit timeouts, authorization errors, schema failures, or well-formed but misleading payloads, while users interrupt whenever an agent drifts from their intent with corrective, ambiguous, or even conflicting instructions. Even frontier models like GPT-5.2 and Claude-4.5-Sonnet suffer steep drops in success rate under tool and user noise.

Existing reflection methods struggle to close this gap because of where their corrective signal lives and whether it can be reused. Inference-time approaches such as Reflexion and ExpeL freeze parameters and rely on the same failing policy to critique itself; when a tool return is syntactically valid yet semantically wrong, nothing in the context contradicts the broken plan, so verbal critiques tend to restate the error. Training-time approaches such as Agent-R, ReflectRL, and LoongReflect supervise recovery trajectories, but each repair is synthesized per episode and never accumulates into reusable environment knowledge. Meanwhile, noise-augmented RL methods like NoisyAgent expose policies to perturbed rollouts under only a scalar episode return, which indicates that a trajectory failed without pinpointing which tool call caused the failure or what recovery rule applies.

This paper reframes reflection as a learnable, environment-indexed **meta-skill** that can be mined offline from empirical execution failures and progressively internalized into model weights so deployment requires neither an auxiliary reflector nor a skill prompt. **Core idea: inject grounded tool-failure families into scalable executable environments and contrast cross-model success/failure rollouts to mine an environment-level reflection meta-skill library (RSD); convert those skills via state-restored rollouts into verifiable self-reflection, global recovery, and user-correction data for supervised fine-tuning (ReSFT); and jointly optimize noisy outcome-based agentic RL with skill-guided, confidence-weighted on-policy distillation (ORPO) for dense token-level reflection supervision.**

## Method
Agent-Reflex progressively turns environment execution failures into proactive reflective behavior across three sequential stages: Environment Reflection Skill Discovery (RSD), Reflective Supervised Fine-Tuning (ReSFT), and On-Policy Reflective Policy Optimization (ORPO). All training trajectories are generated by the same Qwen3-8B target backbone, stronger models are used strictly offline for environment construction, error analysis, and user simulation, and privileged skill cards are stripped from every stored SFT input and never used at inference time.

### Overall Architecture
Stage 1 (RSD) builds 557 database-backed executable environments anchored in high-usage MCP server specifications, perturbs tool returns using eight failure families mined from real error logs, samples trajectories across a nine-model LLM pool, and summarizes matched success/failure pairs into 1,170 environment-indexed reflection meta-skills. Stage 2 (ReSFT) restores environment snapshots to sample verifiable local-repair (SR), global-recovery (KR), and user-correction (UR) continuations from the base policy, strips the privileged skill prompts, and fine-tunes on the merged corpus. Stage 3 (ORPO) rolls out mixed clean and noisy trajectory groups on EnvScaler's 2.5K RL tasks for group-normalized outcome RL, while re-scoring the exact same action tokens under a skill-augmented teacher context to provide confidence-weighted, token-level on-policy distillation.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["557 MCP Server Topics +<br/>Real Error Logs from 9 Benchmarks"] --> B["Environment Reflection Skill Discovery (RSD)<br/>Executable Envs + 8 Failure Families<br/>Cross-Model Contrast → 1,170 Meta-Skills"]
    B --> C["Reflective Supervised Fine-Tuning (ReSFT)<br/>SR Local Repair / KR Global Recovery / UR User Correction<br/>Verifier-Filtered with Skill Prompts Stripped"]
    C --> D["On-Policy Reflective Policy Optimization (ORPO)<br/>Mixed Clean/Noisy Group RL<br/>+ Same-Token Confidence-Weighted Skill OPD"]
    D --> E["Deployed Policy: Agent-Reflex-8B<br/>No Skill Prompt, Proactive Reflection & Recovery"]
```

### Key Designs

**1. Environment Reflection Skill Discovery (RSD): mining reusable environment-level meta-skills from grounded failures and cross-model contrasts**

Synthetic environments typically assume clean tool returns, leaving agents unprepared for real service faults, while sampling from a single model biases rollouts toward its own failure modes. To ground perturbations in deployment reality, the authors replay agents across nine public agentic benchmarks (including MCP-Atlas, $\tau^3$-Bench, and Workspace-Bench), collecting 177,700 tool returns containing 24,510 errors and grouping them into eight actionable failure families (server/gateway unavailable 33.6%, authentication/permission 17.9%, timeout 14.7%, resource missing 10.5%, argument/validation 10.2%, generic execution exception 8.3%, rate limit 4.5%, and network connection 0.3%). Across 557 high-usage Smithery MCP server topics built into database-backed executable environments (60 verifiable tasks per environment), each tool return is independently perturbed with probability $p_{\mathrm{inj}}=0.2$, sampling uniformly across the eight families and compatible realizations so rare failure modes receive sufficient coverage.

Next, trajectories are sampled under an identical budget from a capability-diverse nine-model pool spanning five families from 4B to 284B parameters (Qwen3 series, Llama-3.1-8B-Instruct, Gemma-4-31B-it, GPT-OSS-120B, and DeepSeek-V4-Flash). An analyzer model (DeepSeek-V4-Flash) jointly labels episodes with the environment verifier and pinpoints the first erroneous turn and its preceding environment-state snapshot. Matching success and failure trajectories on the same task (requiring at least five distinct tasks per environment), the analyzer abstracts recurring bad patterns into 1,170 structured skill records—each specifying visible-history triggers, supporting/contradicting evidence, failure diagnosis, recovery templates, and reversibility/partial-effect flags. Indexed by environment rather than by episode, these meta-skills transfer cleanly across tasks within the same environment.

**2. Reflective Supervised Fine-Tuning (ReSFT): constructing verifiable local-repair, global-recovery, and user-correction supervision via state rollback**

Keeping explicit skill cards in the prompt at deployment adds inference dependency without modifying the policy's internal behavior. ReSFT uses the target backbone (Qwen3-8B) itself as the sole rollout actor and leverages simulator state snapshots to synthesize three complementary reflective datasets, retaining only verifier-validated episodes (54K trajectories total when merged with verified Qwen3-8B successes): (i) **Self-Reflection (SR)** restores the environment to the snapshot immediately before the first erroneous turn, appends the matched skill to the deployment-visible history to elicit diagnosis and local repair, and strips the skill text before saving; (ii) **Skill Recovery (KR)** addresses flawed initial plans by resetting the environment to its initial state and restarting from the task plus skill, again stripping the skill from the stored input; (iii) **User-Centric Reflection (UR)** uses a user simulator (GPT-4.1) to rewrite the skill into a natural-language user correction—covering direct fixes, partial hints, ambiguity, and deliberately wrong advice—inserts it after the erroneous turn, and keeps the deployment-visible user message while excluding the underlying skill.

This "privileged during sampling, stripped at storage" design internalizes explicit recovery rules into parameter-level habits spanning mid-episode repair, full replanning, and evidence-sensitive response to user interventions. Because every continuation is rolled out by Qwen3-8B itself rather than a larger teacher, the resulting SFT policy stays well-aligned with the subsequent on-policy RL stage.

**3. On-Policy Reflective Policy Optimization (ORPO): combining mixed-noise outcome RL with skill-guided, confidence-weighted on-policy distillation**

Offline SFT alone cannot cover distribution shifts during long-horizon on-policy rollouts, whereas sparse outcome-based RL (such as GRPO) attaches one scalar return to dozens of tool calls and struggles with token-level credit assignment. ORPO directly reuses 2.5K EnvScaler RL tasks—whose 100+ underlying environments are covered by RSD's 557 environments, allowing direct canonical ID lookup of the environment's skill card without retrieval or task overlap. At each update, the behavior policy rolls out $G=8$ unprompted trajectories per task, with a fraction $\nu=0.25$ executed in perturbed environments and the rest in clean ones, normalizing rewards across the entire mixed group to compute $\widehat{A}_{q,i}$ so genuine failures remain on-policy without creating an artificial clean-versus-noisy stratum contrast.

To densify supervision on reflective decisions, the current policy re-scores the exact same sampled action tokens under a skill-augmented context in a single detached forward pass. Denoting ordinary-context and skill-context token log-probabilities by $\ell^{\theta}_{q,i,t,k}$ and $\ell^{\mathrm{skill}}_{q,i,t,k}$, ORPO adopts SEED's confidence-weighted estimator:

$$\Delta_{q,i,t,k}=\operatorname{sg}\bigl[\ell^{\mathrm{skill}}_{q,i,t,k}-\ell^{\theta}_{q,i,t,k}\bigr],\qquad \gamma_{q,i,t,k}=\operatorname{sigmoid}\bigl(\beta_{\mathrm{opd}}\Delta_{q,i,t,k}\bigr)$$

$$\mathcal{L}_{\mathrm{OPD}}(\theta)=\mathbb{E}_{q,i,t,k}\Bigl[\chi_{q,i,t,k}\,\gamma_{q,i,t,k}\bigl(\operatorname{sg}[\ell^{\mathrm{skill}}_{q,i,t,k}]-\ell^{\theta}_{q,i,t,k}\bigr)\Bigr]$$

Here $\chi_{q,i,t,k}\in\{0,1\}$ masks out tool returns and simulated user turns so gradients flow only through agent-generated tokens, and $\operatorname{sg}[\cdot]$ stops gradients through the teacher branch. The soft weight $\gamma\in(0,1)$ emphasizes tokens with positive skill-induced shifts and down-weights neutral or negative ones, adding only one forward pass over plain RL while stabilizing policy updates.

### Loss & Training
ReSFT trains Qwen3-8B in LLaMA-Factory using standard autoregressive negative log-likelihood masked strictly to agent-generated tokens. ORPO continues from the ReSFT checkpoint in VERL with both the skill library and reference policy frozen, jointly optimizing clipped group-normalized Agent RL with KL regularization and token-level reflection OPD:

$$\mathcal{L}_{\mathrm{ORPO}}=\mathcal{L}_{\mathrm{RL}}+\lambda_{\mathrm{opd}}\mathcal{L}_{\mathrm{OPD}}$$

Key hyperparameters include tool-failure injection probability $p_{\mathrm{inj}}=0.2$, group size $G=8$, noisy rollout fraction $\nu=0.25$ (empirically verified to be stable across tested values), and standard SEED settings for OPD weights to keep comparisons against RL baselines controlled.

## Key Experimental Results

### Main Results
All 7B–8B trained baselines share the Qwen3-8B backbone and are evaluated under standard MCP formatting using each benchmark's official metric (mean of three independent runs). The table below summarizes results across five long-horizon tool-use benchmarks and the out-of-distribution AgentNoiseBench suite:

| Method | VitaBench | $\tau^2$-Bench | BFCL V4 | ACEBench | ToolSandbox | 5-Bench Overall | ANB-$\tau^2$ | ANB-Vita | ANB Overall |
|--------|-----------|----------------|---------|----------|-------------|-----------------|--------------|----------|-------------|
| GPT-5.2 (ref.) | 37.7 | 80.0 | 62.9 | 68.0 | 73.3 | 64.4 | 66.5 | 45.0 | 55.8 |
| Qwen3-235B-A22B (ref.) | 26.8 | 58.5 | 48.0 | 78.0 | 77.1 | 57.7 | – | – | – |
| Qwen3-8B (backbone) | 11.4 | 26.2 | 40.4 | 54.0 | 69.1 | 40.2 | 20.2 | 4.4 | 12.3 |
| Reflexion-8B | 6.8 | 34.5 | 42.7 | 64.0 | 75.4 | 44.7 | 23.3 | 4.0 | 13.7 |
| ExpeL-8B | 7.3 | 33.6 | 41.7 | 44.0 | 63.0 | 37.9 | – | – | – |
| Agent-R-8B* | 7.3 | 30.6 | 38.7 | 50.0 | 73.7 | 40.1 | 20.0 | 2.4 | 11.2 |
| NoisyAgent-8B | 15.3* | 42.8* | 35.6* | 52.0* | 71.5* | 43.4* | 37.6 | 14.2 | 25.9 |
| EnvACE-8B* | 16.0 | 36.7 | 46.0 | 48.0 | 71.6 | 43.7 | – | – | – |
| EnvScaler-8B | 15.8 | 37.9 | 47.6 | 72.5 | 80.5 | 50.9 | 27.1 | 9.3 | 18.2 |
| Agent-World-8B* | 14.5 | 54.6 | 51.4 | 72.0 | 75.6 | 53.6 | – | – | – |
| **Agent-Reflex-8B (Ours)** | **17.5** | **62.1** | **52.9** | **78.0** | **82.5** | **58.6** | **45.9** | **12.3** | **29.1** |

Note: `*` indicates local reproduction where checkpoints or benchmark scores were unavailable; ANB reports the official Stability-Gated Success average over Tool Noise and User Noise.

### Ablation Study
Removing each component individually on the two AgentNoiseBench settings yields:

| Config | ANB-$\tau^2$ | ANB-Vita | Note |
|--------|--------------|----------|------|
| Agent-Reflex (full model) | 45.9 | 12.3 | complete three-stage framework |
| w/o SR | 41.3 | 8.9 | largest drop (-4.6 / -3.4); failure awareness and local repair are foundational |
| w/o KR | 42.4 | 10.2 | second largest drop (-3.5 / -2.1); global replanning handles flawed initial plans |
| w/o UR | 43.0 | 10.9 | drop of -2.9 / -1.4; hurts user-side correction handling |
| w/o OPD | 43.7 | 9.5 | clear degradation despite keeping the skill library in ReSFT |
| w/o weight | 44.5 | 10.4 | removing only the soft confidence weight $\gamma$ still degrades both settings |

### Key Findings
- **8B model surpasses a 235B MoE reference on long-horizon tool use**: Agent-Reflex-8B reaches 58.6 overall across the five tool-use benchmarks, outperforming strong environment-scaling baselines EnvScaler-8B (50.9) and Agent-World-8B (53.6) as well as Qwen3-235B-A22B (57.7). On ACEBench, step-level accuracy matches baselines at 85.0% while turn-level accuracy jumps to 73.3% (vs. 63.3%), showing reduced multi-turn error propagation.
- **Inference-time reflection can hurt on long horizons**: Both Reflexion-8B (6.8) and ExpeL-8B (7.3) underperform the base Qwen3-8B (11.4) on VitaBench, confirming that self-critique from a failing policy struggles when tool returns are well-formed yet semantically wrong.
- **Fine-grained noise attribution confirms genuine repair rather than luck**: Across all 13 native AgentNoiseBench axes (7 tool-side, 6 user-side) under Stability-Gated Success, Agent-Reflex leads everywhere, with statistically significant margins over EnvScaler-8B on *misleading lure*, *incomplete information*, and *cognitive overload*. Overall derailment drops from 56.1% (backbone) and 44.8% (EnvScaler-8B) to 28.5%.
- **ORPO improves both final accuracy and RL stability**: Under a matched 100-step budget on the same 2.5K task pool, ORPO consistently outperforms GRPO, DAPO, REINFORCE++, NoisyAgent RL, and SEED, and its training reward continues climbing after GRPO and SEED plateau.

## Highlights & Insights
- **Elevating reflection from per-episode rewrites to environment-indexed meta-skills**: Instead of repairing individual trajectories in isolation, RSD contrasts cross-model successes and failures under realistic faults to distill reusable environment recovery rules that transfer to disjoint RL tasks in the same environment.
- **Zero-overhead internalization via privileged training and stripped inference**: Both ReSFT (stripping skills before storage) and ORPO (detached same-token teacher re-scoring) convert explicit skill cards into dense supervision using only an extra forward pass during RL, leaving deployment free of prompt bloat or auxiliary reflectors.
- **Empirically grounded failure taxonomy and non-sycophantic user correction**: Grounding the eight perturbation families in 24,510 real benchmark errors—and mixing deliberately incorrect advice into UR simulations—teaches evidence-based recovery rather than blind retries or blind compliance.

## Limitations & Future Work
- **Offline skill snapshots do not self-update**: Because the skill library is mined offline from a fixed environment snapshot, changes in live MCP schemas, service behavior, or failure patterns require periodic re-mining or lightweight incremental maintenance; naive online updating without sufficient environment diversity risks overfitting to local faults.
- **Text-only failure taxonomy**: The eight mined failure families capture surface textual and status-code signals, omitting temporal or systems-level faults such as latency spikes, concurrency races, and partial writes.
- **Reliance on stronger offline models and untested cross-scale transfer**: While all policy trajectories come from Qwen3-8B, environment synthesis (GPT-OSS-120B), skill extraction (DeepSeek-V4-Flash), and user simulation (GPT-4.1) still rely on larger models; whether the mined skill library transfers across model scales or composes across environments remains open.

## Related Work & Insights
- **vs Reflexion / ExpeL**: They keep weights frozen and rely on inference-time self-critique or retrieved insights, which falter under deceptive tool outputs; Agent-Reflex internalizes verifier-checked recovery into parameters with zero inference-time prompting overhead.
- **vs Agent-R / LoongReflect**: Both train on trajectory-level repairs or episode-specific hindsight rewrites; Agent-Reflex consolidates cross-model contrasts into environment-level meta-skills that generalize across episodes without per-trajectory rewriting.
- **vs EnvScaler / Agent-World**: They scale clean executable environments and task coverage; Agent-Reflex builds directly on that executable paradigm and turns internal execution failures into dense reflective supervision, proving strong complementarity.
- **vs SEED / NoisyAgent**: SEED introduces confidence-weighted same-action OPD and NoisyAgent mixes noisy rollouts under scalar returns; ORPO combines mixed-noise RL with SEED's estimator populated by empirically mined environment skill cards for stronger convergence and out-of-distribution robustness.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Formulating reflection as cross-model, environment-indexed meta-skills internalized through ReSFT and confidence-weighted ORPO is clean and well differentiated.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across five tool-use suites, out-of-distribution AgentNoiseBench, five RL optimizers, 13-axis noise attribution, and full component ablations.
- Writing Quality: ⭐⭐⭐⭐☆ Clear problem framing, disciplined math, and transparent implementation, fairness, and contamination controls in the appendices.
- Value: ⭐⭐⭐⭐☆ Directly addresses real-world MCP tool faults and mid-trajectory user corrections, with open-sourced data, skill library, and checkpoints.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Co-Evolving Acting and Forecasting for Language Agents](co-evolving_acting_and_forecasting_for_language_agents.md)
- [\[ICLR 2027\] Context Language Models](context_language_models.md)
- [\[ICLR 2027\] From Fixed Keys to Readable Schemas: Small Language Models for Vehicle Agent Function Calls](from_fixed_keys_to_readable_schemas_small_language_models_for_vehicle_agent_func.md)
- [\[ACL 2026\] Don't Click That: Teaching Web Agents to Resist Deceptive Interfaces](../../ACL2026/llm_agent/dont_click_that_teaching_web_agents_to_resist_deceptive_interfaces.md)
- [\[ICLR 2027\] Beyond On-Policy vs. Off-Policy: At What Level Should LLM Agent Distillation Follow the Student?](beyond_on-policy_vs_off-policy_at_what_level_should_llm_agent_distillation_follo.md)

</div>

<!-- RELATED:END -->
