---
title: >-
  [Paper Note] ECHO: Terminal Agents Learn World Models for Free
distinctions: [Spotlight]
description: >-
  [NeurIPS 2026][LLM Agent][terminal agent] ECHO reuses GRPO rollouts and the actor forward pass to predict terminal output. It roughly doubles TerminalBench-2.0 pass@1 for two base Qwen3 models and recovers about half the expert-SFT initialization gain at 8B.
tags:
  - "NeurIPS 2026"
  - "LLM Agent"
  - "terminal agent"
  - "reinforcement learning"
  - "world models"
  - "auxiliary prediction"
  - "GRPO"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_agent/echo_terminal_agents_learn_world_models_for_free/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_agent/echo_terminal_agents_learn_world_models_for_free/) for clean math rendering, diagrams, and cross-venue search.

# ECHO: Terminal Agents Learn World Models for Free

**Conference**: NeurIPS 2026  
**arXiv**: [2605.24517](https://arxiv.org/abs/2605.24517)  
**OpenReview**: [https://openreview.net/forum?id=9rkAbf5ICO](https://openreview.net/forum?id=9rkAbf5ICO)  
**Area**: LLM Agent  
**Keywords**: terminal agent, reinforcement learning, world models, auxiliary prediction, GRPO  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_agent/echo_terminal_agents_learn_world_models_for_free/](https://en.papernotes.org/NeurIPS2026/llm_agent/echo_terminal_agents_learn_world_models_for_free/)  

## TL;DR
ECHO supplements GRPO's action loss by predicting terminal output already in each trajectory, without extra rollouts or a second actor forward pass; against matched GRPO runs, it roughly doubles TerminalBench-2.0 pass@1 for two base Qwen3 models.

## Background & Motivation
A terminal agent can see why a test failed, but an RL verifier typically only says whether the whole task passed. In the paper's Qwen3-8B setting, fewer than 15% of on-policy rollouts often passed verification. If every rollout for a task fails, group-normalized advantages have no reward contrast. In a mixed group, failures receive the same negative trajectory-level advantage, which cannot distinguish intermediate actions that surfaced useful feedback.

Terminal feedback does not disappear from the model's input: text such as test logs still conditions later actions. GRPO does not use that text directly as a prediction target. **Core idea: train the same policy to learn both which actions tend to complete the task and what the terminal returns next given the interaction so far.** Even a failed trajectory has an observed answer to the second question.

## Method

### Overall Architecture
ECHO (Environment Cross-entropy Hybrid Objective) takes an on-policy trajectory containing a task prompt, assistant actions, and actual observations. In training, **dual-mask supervision** splits the output of one actor forward pass into action and observation branches. **Observation target filtering** restricts prediction supervision to actual terminal output; a **fixed-weight joint update** combines the losses. At inference, the policy still chooses actions from actual observations, without separate model-based simulation or search.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["On-policy trajectory<br/>Prompt, actions, observations"] --> B["Single actor forward pass"]
    B --> C["Dual-mask supervision"]
    C -->|Actions| D["GRPO action loss"]
    C -->|Observations| E["Observation target filtering"]
    E --> G["Terminal-output prediction loss"]
    D --> F["Fixed-weight joint update"]
    G --> F
```

### Key Designs

**1. Dual-mask supervision: Task outcomes and terminal responses supply different signals**

Action positions $\mathcal{A}$ still use clipped GRPO with group-normalized advantages derived from task rewards. Terminal-output positions $\mathcal{O}'$ use the observed token as the label, conditioned on the actual transcript before it, including the corresponding action and the observed prefix so far. Both branches use the same policy parameters and logits. A trajectory that fails its final tests can still contain test feedback worth predicting; the verifier need not score those tokens. As the policy changes what it explores, the observations it encounters change too, rather than coming from a fixed offline dataset.

**2. Observation target filtering: Do not make easy-to-memorize harness warnings the main supervision**

The candidate observations $\mathcal{O}$ contain rule-based warnings and actual terminal output; only the latter is included in $\mathcal{O}'$. Appendix A shows warning cross-entropy falling below 0.05 nats per token by about step 60, whereas actual output stays around 0.05–0.10 nats over the reported run. This is an observed plateau, not proof of the output's true entropy or of the gradient magnitude. Filtering removes warning labels from the loss, not the warnings from the input context.

**3. Fixed-weight joint update: Predicting feedback is not a substitute for solving the task**

$$
\mathcal{L}_{\mathrm{ECHO}}=\mathcal{L}_{\mathrm{GRPO}}(\theta;\mathcal{A})+\lambda\mathcal{L}_{\mathrm{Env}}(\theta;\mathcal{O}'),\qquad
\mathcal{L}_{\mathrm{Env}}=-\frac{1}{|\mathcal{O}|}\sum_{t\in\mathcal{O}'}\log p_\theta(x_t\mid x_{<t}).
$$

Dividing by the full observation length rather than the selected token count puts different masks on the same observation scale. The weight sweep in §3.3 reports a productive range of $0.01$–$0.05$; at $0.1$, policy quality stalls or declines, and at $0.2$ some runs degenerate into predictable but unproductive interactions. The authors call the falling observation loss under a fixed weight “self-annealing”: it is an empirical description, not an explicit schedule or a guarantee of a monotonically shrinking gradient norm. The paper does not prove that partial textual observations recover the full state, or that better prediction necessarily improves the policy.

### Loss & Training
The main setup in §4 trains on 8,770 tasks and reserves another 100 for in-distribution validation. It uses 16 rollouts per prompt, a batch size of 16, a learning rate of $10^{-6}$, training sampling temperature 0.8, and a binary reward for passing the final tests. The main text states 500 steps on 8 B200s and fixed $\lambda=0.05$; Appendix B lists 500–1000 steps on a mix of A100/B200 GPUs and $\lambda\in\{0.02,0.05\}$ (distinguishing SFT and base settings). The paper does not reconcile these descriptions, so the appendix settings are not assigned to individual main-table rows here.

## Key Experimental Results

### Main Results
val100 (in-distribution, 100 tasks), ITD (out-of-distribution, 71 tasks), and TBLite (out-of-distribution, calibrated for small models, 100 tasks) use the paper's minimal harness with 8 samples per task and report pass@1. TerminalBench-2.0 (TB2, 89 tasks) uses Terminus 2 with 5 samples per task and a 32k context, reporting pass@$k$ (the probability of at least one success in $k$ attempts). Both protocols use temperature 0.6. Values below follow Table 1; Appendix C Table 4 gives more precision for the three 8B configurations used in the gap analysis.

| Model & setup | val100 pass@1 | ITD pass@1 | TBLite pass@1 | TB2 pass@1 | TB2 pass@3 | TB2 pass@5 |
|---|---|---|---|---|---|---|
| Qwen3-8B Base | 34.2% | 7.0% | 4.9% | 1.57% | 3.71% | 4.49% |
| Qwen3-8B + GRPO | 54.9% | 16.2% | 9.5% | 2.70% | 6.74% | 8.99% |
| Qwen3-8B + ECHO | 63.7% | 18.9% | 11.4% | 5.17% | 10.45% | 13.48% |
| OT-SFT (expert SFT initialization) | 38.5% | 10.7% | 6.0% | 5.62% | 10.45% | 12.36% |
| OT-SFT + GRPO | 63.5% | 18.8% | 11.6% | 7.64% | 14.38% | 17.98% |
| OT-SFT + ECHO | 73.1% | 22.7% | 12.9% | 7.87% | 13.82% | 17.98% |
| Qwen3-14B Base | 35.3% | 12.1% | 5.7% | 4.27% | 8.99% | 12.36% |
| Qwen3-14B + GRPO | 60.3% | 17.9% | 9.8% | 5.17% | 10.67% | 13.48% |
| Qwen3-14B + ECHO | 65.0% | 19.8% | 15.1% | 10.79% | 16.52% | 19.10% |

### Ablation & Analysis

**1. Closing the expert SFT initialization gap (§5.3 and Appendix C Table 4)**

Both differences use Qwen3-8B + GRPO as their baseline: the SFT gap measures the lift from OT-SFT + GRPO, while ECHO lift measures the lift from Qwen3-8B + ECHO. Both differences are in percentage points (pp); fraction closed divides the latter by the former. OT-SFT uses about 15,000 GLM-4.6 expert demonstrations; it is the base-model ECHO route, not every ECHO configuration, that avoids those demonstrations.

| Benchmark | SFT gap (pp) | ECHO lift (pp) | Fraction closed (as reported) |
|---|---|---|---|
| val100 | 8.58 | 8.72 | 101.6% |
| ITD | 2.57 | 2.67 | 103.9% |
| TBLite | 2.16 | 1.92 | 88.9% |
| TB2 pass@1 | 4.94 | 2.47 | 50.0% |
| TB2 pass@3 | 7.64 | 3.71 | 48.6% |
| TB2 pass@5 | 8.99 | 4.49 | 50.0% |

**2. TB2 inference cost per trial (§5.4 Table 3)**

Each arrow runs from GRPO to ECHO with the same initialization. The timeout rate uses a 1,200-second task limit; turns and completion tokens are averaged per trial, not just over successful ones.

| Initialization | Timeout rate | Mean turns | Mean completion tokens |
|---|---|---|---|
| Qwen3-8B | 19.8% → 9.0% | 24.3 → 19.8 | 43.2k → 30.3k |
| OT-SFT | 45.2% → 24.7% | 66.3 → 37.7 | 35.4k → 34.8k |
| Qwen3-14B | 40.7% → 43.1% | 22.0 → 23.5 | 49.8k → 43.1k |

### Key Findings
- **Doubling in relative terms is not a large absolute success rate**: TB2 pass@1 rises by 2.47 and 5.62 pp for the two base models (about 1.9× and 2.1×). OT-SFT initialization sees only a 0.23 pp increase, with lower pass@3 and unchanged pass@5. Appendix B reports a TB2 pass@1 standard error of about 1.5 pp; small differences should not be treated as robust gains.
- **Off-policy prediction supports the mechanism but does not establish causality**: §5.2 measures cross-entropy per observed terminal-output token (lower is better) on 2,168 held-out trajectories generated by Qwen3-32B. GRPO changes little from initialization. The Qwen3-14B values with ECHO fall from 0.24 to 0.07 on val100, 0.39 to 0.31 on ITD, and 0.30 to 0.23 on TBLite. This supports prediction transfer to another policy's trajectories, not complete hidden-state simulation, and does not isolate the causal contribution of better prediction to task success.
- **Verifier-free results depend on the starting point and task**: §5.5 starts from the strongest 8B ECHO checkpoint after 500 steps and continues for up to 100 steps using observation loss alone, with no verifier reward or action loss. Figure 5 reports the best post-adaptation results for each target distribution: unfiltered val100 gains 3.8 pp at step 70; filtering OOD trajectories to valid tool calls yields, at step 100, +10.0 pp on PyTerm, +5.2 pp on ITD, and −3.9 pp on TBLite. PyTerm's 928 tasks split into 828 for adaptation and 100 for evaluation. This does not show that training from scratch can dispense with a verifier.

## Highlights & Insights
- **Reuse the expensive part, rather than pay nothing**: ECHO adds no rollout, teacher, separate world model, or actor forward pass, but still gathers the selected log-probabilities and computes an auxiliary loss.
- **Expert data may provide two kinds of prior**: the authors distinguish familiarity with terminal interactions from high-level task strategy to explain why the internal evaluation gap almost disappears while only about half of the TB2 gap closes. The experiment does not estimate the individual contributions of those priors.

## Limitations & Future Work
- **Observations are not the state**: terminal text exposes only part of the file, process, and task state. Even an accurate predictor may favor outputs that are easy to predict rather than actions that finish the task.
- **Cost and performance do not always move together**: on TB2, the 14B model uses fewer completion tokens but has more timeouts and turns. Section 5.4's Table 2 caption describes each run's own peak step, while the body describes the first step surpassing the GRPO peak. Those measures differ; the step ratios should not be read as definitive speedups to the same score.
- **Verifier-free adaptation is not a general substitute for reward supervision**: the negative TBLite result shows that filtering for valid interactions is insufficient. The authors' explanation, that tasks differ in how tightly feedback is linked to actions, remains an interpretation rather than an established finding.

## Related Work & Insights
- **vs CWM (FAIR CodeGen team et al., 2025)**: CWM pre-trains a separate code world model on offline container interaction data; ECHO learns within on-policy multi-turn RL without a separate world-modeling corpus.
- **vs RLTF / OpenClaw-RL (Song et al., 2026; Wang et al., 2026)**: These methods use judge-generated feedback, whereas ECHO directly supervises on terminal output tokens.
- **vs SkyRL / SimpleTIR / DAPO**: These frameworks focus on stabilizing the policy-gradient update; ECHO adds an observation-prediction signal alongside it.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Reconceptualizes discarded terminal output as on-policy world-model supervision.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive cross-model, multi-benchmark, off-policy world-modeling, and verifier-free evaluations.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear narrative, elegant mathematical formulations, and compelling empirical evidence.
- Value: ⭐⭐⭐⭐⭐ Near-zero engineering overhead with massive practical gains for RL-trained terminal agents.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] SETA: Scaling Environments for Terminal Agents](seta_scaling_environments_for_terminal_agents.md)
- [\[NeurIPS 2026\] Reinforcement World Model Learning for LLM-based Agents](reinforcement_world_model_learning_for_llm-based_agents.md)
- [\[NeurIPS 2026\] Autoregressive Diffusion World Models for Off-Policy Evaluation of LLM Agents](https://en.papernotes.org/NeurIPS2026/llm_agent/autoregressive_diffusion_world_models_for_off_policy_evaluation_of_llm_agents/)
- [\[NeurIPS 2026\] TerminalWorld: Benchmarking Agents on Real-World Terminal Tasks](terminalworld_benchmarking_agents_on_real-world_terminal_tasks.md)
- [\[NeurIPS 2026\] Democratizing Tool Learning with Environments Fully Simulated by a Free 8B Language Model](https://en.papernotes.org/NeurIPS2026/llm_agent/democratizing_tool_learning_with_environments_fully_simulated_by_a_free_8b_langu/)

</div>

<!-- RELATED:END -->
