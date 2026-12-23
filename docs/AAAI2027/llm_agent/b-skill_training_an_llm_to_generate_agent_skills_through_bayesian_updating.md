---
title: >-
  [Paper Note] B-Skill: Training an LLM to Generate Agent Skills Through Bayesian Updating
description: >-
  [AAAI 2027][Reinforcement Learning][Agent Skills] B-Skill learns to write reusable skills from agent trajectories using supervised fine-tuning and paired execution feedback, improving fixed executors on simulated tasks.
tags:
  - AAAI 2027
  - Reinforcement Learning
  - Agent Skills
  - Generalized Bayesian Updating
  - Paired Behavioral Evidence
date: 2026-12-09
content_hash: 71538b0e0da10fad
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/llm_agent/b-skill_training_an_llm_to_generate_agent_skills_through_bayesian_updating/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/llm_agent/b-skill_training_an_llm_to_generate_agent_skills_through_bayesian_updating/) for clean math rendering, diagrams, and cross-venue search.

# B-Skill: Training an LLM to Generate Agent Skills Through Bayesian Updating

**Conference**: AAAI 2027 (acceptance self-reported by the authors, not independently verified)  
**arXiv**: [2612.09352](https://arxiv.org/abs/2612.09352)  
**Code**: [https://github.com/ViviqwerAsd/B-Skill](https://github.com/ViviqwerAsd/B-Skill)  
**Area**: LLM Agent  
**Keywords**: agent skills, trajectory distillation, generalized Bayesian updating, paired behavioral evidence  
**Web**: [https://en.papernotes.org/AAAI2027/llm_agent/b-skill_training_an_llm_to_generate_agent_skills_through_bayesian_updating/](https://en.papernotes.org/AAAI2027/llm_agent/b-skill_training_an_llm_to_generate_agent_skills_through_bayesian_updating/)  

## TL;DR

B-Skill trains a separate skill generator using a reinforcement learning reward that combines a supervised prior with paired behavioral evidence from fixed executors, improving aggregate performance on benign benchmarks for executors that did not provide training feedback.

## Background & Motivation

For some agent tasks, the hard part is executing the procedure consistently, not knowing roughly what to do. In simulated shopping, forgetting to check the budget can send the agent back to the same unsuitable product repeatedly. A reusable skill can distill a useful procedure or a correction into guidance for related tasks, sparing the agent from rediscovering the rules in a full interaction history. SkillRL and D2Skill update a skill bank together with the policy that consumes it, but the resulting guidance need not suit another executor.

B-Skill starts from the observation that the benefit can flip signs even when the skill text and task are unchanged. On WebShop, the same fixed prompted skill raises Qwen3-4B's score by 17.4 points but lowers Gemma-4-12B-it's by 5.6 points. An executor's trajectory shows what went wrong and which checks already work, but not how that executor would act under different guidance. Trying multiple candidates online would add cost at inference time.

**Core idea: learn which revisions help from paired executions by the same executor during training, then generate or revise one skill directly from that executor's trajectory at inference time.**

## Method

### Overall Architecture

The inputs are a source task, the target executor's trajectory on that task, and an optional existing skill. The output is one skill document with activation conditions, procedures, checks, and stopping rules. Training proceeds through proposal prior learning, paired behavioral evaluation of candidates sampled by the current generator, and posterior reward training. At inference, the trained generator requires neither a model-specific weight update nor any candidate execution for selection.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Source task, trajectory, optional old skill"] -->|Training| B["Proposal Prior Learning"]
    B --> C["Paired Behavioral Evaluation"]
    B -.->|Frozen prior score| D["Posterior Reward Training"]
    C -->|Behavioral evidence| D
    D -.->|Updates generator only| E["Trained Generator"]
    A -->|Inference: direct input| E
    E --> F["One new or revised skill"]
```

### Key Designs

**1. Proposal Prior Learning: learn to write reusable skills first**

Supervised fine-tuning (SFT) does not use the answer to the source task as its target. A teacher writes a document that can help with related tasks: creation summarizes procedures and checks, whereas revision preserves rules that still work and changes what the new trajectory shows to be unhelpful. Appendix A separates writing from execution: Qwen writes targets for Gemma trajectories, and Gemma writes targets for Qwen trajectories. A deterministic parser requires exactly one complete `Skill` block with all required fields and no surrounding text; passing the format check does not imply useful guidance.

Once SFT is complete, the checkpoint is frozen. It scores each candidate by mean log probability per output token rather than by whole-sequence probability, which would depend more directly on length. The score is standardized using the mean and standard deviation computed once on supervised targets, then passed through a sigmoid to produce the prior score $\eta_i$. This measures compatibility with the demonstrations, not the executor's probability of succeeding on a new task. Separating the two judgments lets actual behavior overrule a plausible-looking candidate that causes a regression.

**2. Paired Behavioral Evaluation: distinguish repair, preservation, regression, and persistent failure**

At training time, the same fixed executor tries a candidate skill on the same source task and compares its outcome with the recorded trajectory under the old skill. Creation uses the no-skill trajectory as the reference; revision uses the previous skill. A verifier supplies the success bit, and execution cost counts action-generation completion tokens, not the skill document. The ultimate objective is a change in expected success on unseen tasks of the same type. The observed change here is on the source task, and its utility as evidence depends on transfer within that task type.

Paired evidence $w_i$ assigns $1$ to failure-to-success, $0$ to success-to-failure, and $1/4$ to persistent failure. Only when both executions succeed does efficiency matter: the evidence is $1/2+c_i/4$, where $c_i$ is relative token savings against the old execution with a denominator of at least $1$, clipped to $[-1,1]$. A shorter execution that still fails therefore earns no efficiency credit. A reward based only on candidate success confounds repair with preserved success, and regression with persistent failure.

**3. Posterior Reward Training: let observed behavior outweigh the demonstration preference**

The latent candidate preference has a weak Beta prior oriented by $\eta_i$, with shape parameters $1+\nu\eta_i$ and $1+\nu(1-\eta_i)$. Generalized Bayesian updating treats paired evidence as one soft observation, adding $w_i$ to the first parameter and $1-w_i$ to the second. The log odds of the posterior mean become the reward for the entire skill (Eq. 7):

$$
R_i=\log\frac{1+\nu\eta_i+w_i}{2+\nu-\nu\eta_i-w_i}.
$$

For $0\le\nu<1$, repairs always receive positive rewards and regressions always receive negative ones, irrespective of the prior score. This guarantees the sign of the reward, not that a source repair will transfer. Invalid candidate formats receive a fixed penalty $-\rho$. The same evidence can be mapped to a linear reward: the log odds do not change the order of the candidates, but they change the gaps and therefore the relative advantages in Group Relative Policy Optimization (GRPO).

### A Worked Example

Appendix F gives two trajectories for the same simulated shopping instruction. Qwen repeatedly inspects a product priced at USD 224.89 when the limit is USD 220, so the resulting skill emphasizes recognizing and skipping rejected products. Gemma already reaches a qualifying USD 137.99 product by moving to another page, so its skill preserves the effective checks for size, color, use, and price.

For the first trajectory, if a candidate turns failure into success during training, the outcome counts as a repair. In the second case, if both versions succeed, changes in execution tokens adjust the evidence. The comparison distinguishes when to change the procedure from when to preserve it; it does not mean the generator replays the trajectories for selection at inference. The next revision takes the generated skill and a trajectory from a new source task of the same type.

### Loss & Training

SFT maximizes likelihood over the teacher's output tokens. Appendix A reports 9,570 supervised pairs: 5,053 for creation and 4,517 for revision. Reinforcement learning uses 10,472 contexts, samples 8 candidates per context, and runs GRPO for 200 steps. The sequence rewards are standardized within each group, and every token in a candidate gets the same advantage. The SFT checkpoint provides the prior score and separately serves as the GRPO reference policy; these are not one regularization term. The main settings are $\nu=0.2$ and $\rho=1.0$.

The generator is initialized from Qwen2.5-7B and all its parameters are updated in both stages. Qwen3.6-27B and Gemma-4-31B-it are fixed feedback models; Gemma-4-12B-it and Qwen3-4B provide no training feedback. At inference, the generator needs neither a model name nor a hand-written capability profile, and there is no further GRPO step.

## Key Experimental Results

### Main Results

Selected comparisons from Tables 1–3 are shown below. ALFWorld and WebShop report success rate, and SearchQA averages accuracy on NQ and HotpotQA. The first five rows show the mean ± sample standard deviation over 3 runs, and gains are in percentage points. ALFWorld and WebShop D2Skill comparisons use the same executors, tasks, and seeds in the re-evaluation, rather than results from the baseline's original paper. AppWorld is a single evaluation and should not be pooled with the three-run means.

| Benchmark and executor | Metric | B-Skill | Baseline | Gain |
|---|---|---:|---|---:|
| ALFWorld / Gemma-4-12B-it | Success (%) | 66.4 ± 0.7 | D2Skill: 62.9 ± 0.9 | +3.5 |
| ALFWorld / Qwen3-4B | Success (%) | 69.4 ± 0.7 | D2Skill: 65.9 ± 0.9 | +3.5 |
| WebShop / Gemma-4-12B-it | Success (%) | 53.6 ± 0.5 | D2Skill: 50.1 ± 0.7 | +3.5 |
| WebShop / Qwen3-4B | Success (%) | 54.6 ± 0.4 | D2Skill: 50.0 ± 0.6 | +4.6 |
| SearchQA / Qwen3-4B | Average accuracy (%) | 44.8 ± 0.3 | D2Skill: 43.2 ± 0.3 | +1.6 |
| AppWorld Test-Normal / Qwen3-4B | Task completion (%) | 30.95 (52/168) | Same-trajectory prompt: 21.43 (36/168) | +9.52 |

In the paired WebShop re-evaluation, B-Skill exceeds D2Skill in success rate by 4.6 and 3.5 percentage points on Qwen3-4B and Gemma-4-12B-it, respectively. Appendix I reports measured paired 95% intervals of $[1.8,7.4]$ and $[0.7,6.3]$; the ALFWorld comparison with D2Skill has only sensitivity intervals conditional on the disagreement fraction and does not support the same significance claim. The aggregate SearchQA gain does not imply a win on every subset: Prompted LLM Skill is ahead on NQ for both executors.

### Ablation Study

Appendix G, Table 2 compares reward variants on WebShop. The reinforcement learning variants start from the same SFT checkpoint and share training data, steps, and output limits; SFT Only uses no reinforcement learning. The columns show success rate (%, mean ± sample standard deviation over 3 evaluations). Original task scores and re-evaluated success rates should not be treated as paired measures.

| Config | Qwen3-4B | Gemma-4-12B-it | Signal compared |
|---|---:|---:|---|
| SFT Only | 39.6 ± 0.7 | 41.9 ± 0.8 | No training with candidate execution feedback |
| Outcome only | 43.3 ± 0.6 | 45.2 ± 0.7 | Whether the candidate succeeds |
| Paired only | 46.8 ± 0.7 | 47.5 ± 0.7 | Compares old and new behavior, no prior score |
| Linear with prior | 52.0 ± 0.5 | 51.2 ± 0.6 | Same evidence and prior with a linear mapping |
| Full B-Skill | 54.6 ± 0.4 | 53.6 ± 0.5 | Same evidence and prior with log odds |

### Key Findings

- Swapping trajectories or swapping the feedback model that ranks candidates favors the matched executor in both cases (Figure 3). The trajectory points to what should change; paired execution shows whether a proposed change worked.
- Source reward helps rank candidates but is not a calibrated estimate of new-task gain. Figure 4 places 8 candidates per trajectory into 4 adjacent rank groups and evaluates them on 5 disjoint tasks; all 6 model-by-task-family combinations in Appendix I have positive rank correlations.
- Over four updates, only the variant that retains the previous skill and gets a new trajectory continues to improve (Figure 5). Removing the token term in Table 4 raises tokens per success from 6.3k to 7.5k while moving the task score from 77.4 to 77.2; its main effect is on execution cost.

## Highlights & Insights

- Success is not the same as revision quality. Comparing the candidate with the old skill on one task makes preserving working procedures a distinct outcome. Even a binary verifier can then supply a more discriminating learning signal than a standalone result.
- Separating generator and executor keeps expensive trial runs on the training side. The same separation is useful in benign tasks with a clear verifier, such as simulated household activities: measure changes before and after revision during training, then put reusable constraints and lessons in a short document for inference.

## Limitations & Future Work

- Of the 120 source repairs in Appendix J, 24 had zero mean gain on held-out tasks and 12 had negative gain. Reusing instance objects or IDs and omitting state or stopping checks are associated with poorer transfer, but the comparison is not causal. A small independent validation set could help identify revisions that merely memorize an instance.
- Pairing on task and model does not remove sampling noise. In Appendix I, the original single judgment agreed with the repeated majority on 142/160 candidates. Repeating executions may yield a steadier signal but increases training cost.
- WebShop shares its product catalog across splits, AppWorld evaluates held-out tasks in the same environment, and Llama transfer is reported only on WebShop. Benchmark success does not establish authorization, privacy, or safeguards for irreversible actions in live services.

## Related Work & Insights

- **vs SkillRL / D2Skill**: Both improve the skill bank with the acting policy, and D2Skill also uses paired rollouts. B-Skill fixes the executor and optimizes a separate skill writer; the comparison is between existing guidance and a proposed revision, not just between using and omitting a skill.
- **vs MASA / SkVM**: MASA represents model capabilities explicitly, while SkVM compiles skills for a particular model and execution setting. B-Skill relies on the trajectory to capture executor differences, avoiding an explicit capability profile but depending on which failures and useful actions the trajectory exposes.

## Rating

- Novelty: 4/5 — Combines paired execution and a weak demonstration prior for executor-adapted skill revision.
- Experimental Thoroughness: 4/5 — Controls for feedback model, trajectory, and reward, but does not establish cross-environment transfer.
- Writing Quality: 4/5 — Equations, behavioral definitions, and counterexamples reinforce one another; distinguishing original and re-evaluated results takes care.
- Value: 4/5 — Relevant to benign tasks with clear verifiers where repeated inference-time trials are undesirable.
