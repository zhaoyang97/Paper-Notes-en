---
title: >-
  [Paper Note] Nice Fold or Hero Call: Learning Budget-Efficient Thinking under Policy-Dependent Solvability
description: >-
  [ICLR 2027][LLM Reasoning][Adaptive Reasoning] Formulates test-time compute allocation as investment under uncertainty via Bet, cutting reasoning tokens by 54% while improving accuracy by up to 3.2% across seven benchmarks.
tags:
  - ICLR 2027
  - LLM Reasoning
  - Adaptive Reasoning
  - Budget-Efficient Thinking
  - Reinforcement Learning
date: 2026-12-19
content_hash: f24f19a6d64b68ba
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_reasoning/nice_fold_or_hero_call_learning_budget-efficient_thinking_under_policy-dependent/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_reasoning/nice_fold_or_hero_call_learning_budget-efficient_thinking_under_policy-dependent/) for clean math rendering, diagrams, and cross-venue search.

# Nice Fold or Hero Call: Learning Budget-Efficient Thinking under Policy-Dependent Solvability

**Conference**: ICLR 2027  
**arXiv**: [2605.11625](https://arxiv.org/abs/2605.11625)  
**Code**: [https://github.com/houqiii/BET](https://github.com/houqiii/BET)  
**Area**: Reasoning  
**Keywords**: Adaptive Reasoning, Budget-Efficient Thinking, Policy-Dependent Solvability, Reinforcement Learning, Early Abstention  
**Web**: [https://en.papernotes.org/ICLR2027/llm_reasoning/nice_fold_or_hero_call_learning_budget-efficient_thinking_under_policy-dependent/](https://en.papernotes.org/ICLR2027/llm_reasoning/nice_fold_or_hero_call_learning_budget-efficient_thinking_under_policy-dependent/)  

## TL;DR
This paper introduces Budget-Efficient Thinking (Bet), a two-stage framework that formulates test-time compute allocation as investment under uncertainty by combining behavioral cold-start SFT with investment-cost-aware GRPO grounded in online rollout-derived solvability, inducing short solve, hero call, and nice fold behaviors to cut reasoning tokens by 54% on average while improving accuracy by up to 3.2% across seven benchmarks and three backbones.

## Background & Motivation
Large reasoning models (LRMs) such as OpenAI-o1 and DeepSeek-R1 have pushed complex problem solving forward through extended chain-of-thought (CoT) reasoning and multi-step self-verification, yet their inference-time token cost is rapidly becoming unsustainable. Part of this cost reflects genuine exploration required on hard problems, while the remainder comes from overthinking on easy queries and futile attempts beyond the model's capability boundary. Prior efficiency methods fall into two camps: uniform reasoning compression (such as Length-Penalty, Overthink, and VeriThinker), which applies a single global shortening pressure, and difficulty-conditioned budget control (such as DiffAdapt, DEER, KWTQ, AdaCtrl, CODA, and DR.SAF), which routes queries, triggers early exit, or scales RL rewards according to perceived difficulty.

Nominal difficulty, however, is not equivalent to solvability under the current policy. Two problems of similar difficulty can exhibit opposite return profiles for a given model: one is hard-but-solvable, where deeper reasoning changes the final answer, whereas the other is effectively unsolvable, where success remains near zero even at full context budget. Existing adaptive methods interpret grouped rollout pass rates purely as a difficulty proxy and leave the zero-return regime unmodeled. This conflation causes two coupled failures: models spend near-maximal budgets on unsolvable queries with negligible empirical return, while global or difficulty-conditioned compression prematurely curtails hard-but-solvable queries that still need deeper reasoning.

This paper reframes adaptive reasoning as computational investment under uncertainty, where test-time budget follows expected net return under the current policy rather than static difficulty. Because solvability and efficient solution cost are posterior statistics whereas compute must be committed before generation starts, the authors propose **Bet (Budget-Efficient Thinking)**. **Core idea: estimate policy-dependent solvability and a lower-envelope efficient cost online from current-policy rollouts, and combine behavioral cold-start SFT with investment-cost-aware GRPO—featuring an asymmetric abstention gate, query-adaptive efficiency shaping, and pre-reasoning calibration—to induce short solve, nice fold, and hero call behaviors.**

## Method

### Overall Architecture
Bet casts test-time compute allocation as maximizing expected net return over the query distribution. Given a query, the policy first declares its predicted solvability and budget fraction inside a structured `<predict>` block, executes reasoning inside `<think>`, and outputs either a boxed final answer `\boxed{}` or an explicit abstention token `<Unsolvable>`. Training proceeds in two stages: Stage 1 performs offline base-policy profiling to build cold-start demonstrations covering the output template and all three target behaviors; Stage 2 runs online GRPO with $K=16$ rollouts per query, recomputing policy-dependent solvability and efficient cost on the fly to drive a three-part composite reward that tracks the model's evolving capability boundary.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400, 'subGraphTitleMargin': {'top': 8, 'bottom': 16}}}}%%
flowchart TD
    A["Input Query x"] --> B["Two-Stage Training Pipeline<br/>Stage 1 Behavioral Cold-Start SFT<br/>Learns &lt;predict&gt; and &lt;Unsolvable&gt; syntax"]
    B --> C["Policy-Dependent Solvability &amp; Efficient Cost Estimation<br/>Sample K=16 online rollouts (force 1 attempt if all abstain)<br/>Compute group success s_hat and efficient cost c_hat*"]
    subgraph D["Stage 2 Investment-Cost-Aware GRPO Composite Reward"]
        direction TB
        D1["Value Reward with Asymmetric Abstention Gate<br/>Correct +1 / Incorrect length penalty / Asymmetric fold gate"]
        D2["Query-Adaptive Efficiency Shaping<br/>Bonus only for correct solvable traces shorter than c_hat*"]
        D3["Pre-Reasoning Solvability &amp; Budget Calibration<br/>Align &lt;predict&gt; to group profile, penalize under-budgeting 2x"]
    end
    C --> D
    D --> E["GRPO Group-Relative Advantage Update"]
    E -->|Induces three behaviors| F["Short Solve / Hero Call / Nice Fold"]
```

### Key Designs

**1. Two-Stage Training Pipeline: behavioral cold-start for action coverage, online GRPO for boundary learning**

Optimizing the composite reward directly from a vanilla reasoning model fails to converge cleanly because the base policy lacks both the structured `<predict>` syntax and the `<Unsolvable>` abstention action. Stage 1 runs a single-sample offline pass of the base policy over a stratified 20K subset of DeepMath-103K: failed queries become nice fold demonstrations (zero budget, minimal thinking, `<Unsolvable>`, 6,931 examples), while correctly solved queries are split by token cost into short solve (7,641 examples, averaging 1,093 think tokens) and hero call (5,428 examples, averaging 5,524 think tokens). LoRA SFT exposes the model to the full output protocol and behavioral repertoire, whereas Stage 2 runs 300 steps of GRPO where all solvability and cost statistics are recomputed online from the evolving policy, letting RL establish the true decision boundary.

**2. Policy-Dependent Solvability & Efficient Cost Estimation: reframing grouped pass rates as return signals**

External difficulty ratings and static pass rates cannot track a shifting model-specific capability boundary during post-training. Bet defines policy-dependent solvability $s_\pi(x)$ as the probability that the current policy solves query $x$ correctly, estimated online at each Stage 2 step via $K=16$ independent rollouts as $\hat{s}(x)=\frac{1}{K}\sum_{k=1}^{K}\mathbf{1}[\textsc{Correct}(y_k)]$. This estimator is conservatively one-sided: a query enters the zero-return regime only when all $K$ rollouts fail, an event whose probability $(1-s)^K$ decays geometrically in $K$ (falling below $5\%$ at $K=16$ once $s \ge 0.17$), and queries automatically exit the zero-return set as the policy improves without relabeling.

Whenever at least one rollout succeeds ($\hat{s}(x)>0$), Bet estimates the efficient solution cost $\hat{c}^*(x)$ as the mean thinking length of the shortest $m(x)=\max\{1,\lceil p|\mathcal{C}(x)|\rceil\}$ correct trajectories in $\mathcal{C}(x)$ (with default $p=30\%$). This lower-envelope estimate filters out verbose correct traces and marks the threshold beyond which additional reasoning enters diminishing returns.

**3. Value Reward with Asymmetric Abstention Gate: cutting zero-return waste without creating a surrender shortcut**

Stopping futile exploration requires an explicit abstain action, yet naive abstention rewards risk policy collapse where the model surrenders on hard-but-solvable problems to avoid failed-attempt costs. Bet designs $R_{\textsc{val}}$ asymmetrically: correct answers earn $+1$, incorrect attempts incur a length-proportional penalty $-\phi(c(y)) = -\alpha_{\mathrm{fail}} c(y)/L_{\max}$, and abstention is gated strictly by whether any rollout in the group succeeded:

$$R_{\textsc{val}}(y\mid x)=\begin{cases}+1, & y\text{ is correct},\\ -\alpha_{\mathrm{fail}}\cdot c(y)/L_{\max}, & y\text{ is incorrect},\\ +\delta, & y\text{ abstains and }\hat{s}(x)<\epsilon_{\mathrm{abs}},\\ -\lambda, & y\text{ abstains and }\hat{s}(x)\ge\epsilon_{\mathrm{abs}}.\end{cases}$$

Here $\epsilon_{\mathrm{abs}}=1/K$ and $\lambda \gg \delta$ (defaults $\delta=0.10, \lambda=0.80$). A single successful rollout immediately flips abstention from a small reward ($+\delta$) to a steep penalty ($-\lambda$), protecting hero call incentives. To prevent all $K$ rollouts from abstaining and locking $\hat{s}(x)=0$ permanently, the algorithm overrides one uniformly chosen rollout at the `<predict>` step whenever all $K$ declare abstention, forcing a full reasoning attempt (while excluding the overridden decision from the policy gradient) so newly solvable queries remain observable.

**4. Query-Adaptive Efficiency Shaping: compressing easy redundancy while protecting deep exploration**

Uniform length penalties hurt performance on hard benchmarks because they discount necessary exploration at the same rate as redundant verification. Bet activates its efficiency bonus $R_{\textsc{eff}}$ only for correct solutions on reliably solvable queries ($\hat{s}(x)>\tau$, default $\tau=0.20$), rewarding traces shorter than $\hat{c}^*(x)$ while leaving longer correct traces unpenalized:

$$R_{\textsc{eff}}(y\mid x)=\begin{cases}\beta\cdot\max\!\left(0,\;1-\dfrac{c(y)}{\hat{c}^*(x)}\right), & y\text{ is correct and }\hat{s}(x)>\tau,\\ 0, & \text{otherwise}.\end{cases}$$

On easy queries where $\hat{c}^*(x)$ is small, concise correct answers receive a clear bonus, inducing short solve. On hard-but-solvable queries where $\hat{c}^*(x)$ approaches the budget ceiling, the bonus vanishes without penalizing depth. Failed attempts are already length-shaped by $R_{\textsc{val}}$ to avoid double penalties, and $\tau > \epsilon_{\mathrm{abs}}$ prevents noisy low-solvability estimates from mis-setting the compression target.

**5. Pre-Reasoning Solvability & Budget Calibration: turning posterior statistics into upfront planning signals**

Because test-time compute must be allocated before generation starts, the model commits to scalar predictions $\hat{s}\in[0,1]$ and $\hat{b}\in[0,1]$ inside `<predict>`. The calibration reward $R_{\textsc{cal}}$ aligns these pre-reasoning estimates with the online group profile $(\hat{s}(x), b^*(x))$, where $b^*(x)=\hat{c}^*(x)/L_{\max}$:

$$R_{\textsc{cal}}(y\mid x)=\begin{cases}-\gamma_s|\hat{s}-\hat{s}(x)|-\gamma_b\,\ell(\hat{b},b^*(x)), & \hat{s}(x)\ge\epsilon_{\mathrm{abs}},\\ -\gamma_s'\hat{s}-\gamma_b'\hat{b}, & \hat{s}(x)<\epsilon_{\mathrm{abs}}.\end{cases}$$

The budget loss $\ell(\hat{b},b^*)$ is asymmetric, penalizing underestimation ($\hat{b}<b^*$) by a multiplier $\mu=2.0$ compared to $1.0$ for overestimation, because under-budgeting truncates productive reasoning whereas over-budgeting only leaves unused headroom. In the zero-return regime, a stronger weight $\gamma_s' > \gamma_s$ drives both predicted solvability and declared budget toward zero, grounding `<predict>` as an actionable planning signal.

### Loss & Training
Stage 1 trains LoRA adapters (rank $r=64, \alpha_{\mathrm{LoRA}}=128$ on Q, K, V, O projections) for 2 epochs with AdamW, learning rate $2\times 10^{-5}$, effective batch size 128, and max sequence length 16,384. Stage 2 runs token-level clipped GRPO via TRL with an asynchronous vLLM rollout server for 300 steps, using 64 prompts per step, $K=16$ rollouts per prompt (1,024 trajectories/step), temperature $0.8$, top-$p=1.0$, max completion length $L_{\max}=16,384$, learning rate $1\times 10^{-6}$, clip coefficient $\epsilon_{\mathrm{clip}}=0.0625$, and zero KL penalty. Default reward weights are $\delta=0.10$ (with a higher-accuracy operating point at $\delta=0.05$), $\lambda=0.80$, $\beta=0.30$, $\alpha_{\mathrm{fail}}=0.20$, $\tau=0.20$, $p=30\%$, $\gamma_s=0.10, \gamma_b=0.20, \gamma_s'=0.20, \gamma_b'=0.10, \mu=2.0$. During evaluation, abstentions receive zero accuracy credit while remaining in the denominator.

## Key Experimental Results

### Main Results
Evaluated across three base models (Qwen3-4B-Thinking-2507, DeepSeek-R1-Distill-Qwen-7B, DeepSeek-R1-Distill-Qwen-14B) and seven benchmarks—four in-domain mathematical benchmarks (Omni-Math, MATH500, AMC-23, AIME-25) and three zero-shot out-of-domain benchmarks (GPQA-Diamond, MUSR, LSAT-AR)—averaging five stochastic runs against eight baselines spanning four control families.

| Backbone & Method | Math Avg. Acc (%) | Math Avg. Tok (K) | General Avg. Acc (%) | General Avg. Tok (K) | Delta vs. Base (Math / General) |
|---|---|---|---|---|---|
| **Qwen3-4B (Vanilla)** | 73.6 | 10.5 | 62.4 | 6.6 | Baseline |
| +DiffAdapt (Preflight) | 70.1 | 8.5 | 50.2 | 5.5 | -3.5 / -12.2 Acc |
| +DEER (In-Gen Exit) | 75.1 | 8.3 | 62.4 | 5.4 | +1.5 / +0.0 Acc, -21% / -18% Tok |
| +KWTQ (Value Abstain) | 67.3 | 8.8 | 52.2 | 5.3 | -6.3 / -10.2 Acc |
| +VeriThinker (Offline) | 71.2 | 8.0 | 52.5 | 4.8 | -2.4 / -9.9 Acc |
| +Length-Penalty (Online RL) | 71.4 | 7.5 | 61.0 | 3.9 | -2.2 / -1.4 Acc |
| +CODA (Online RL) | 74.3 | 8.4 | 62.9 | 4.8 | +0.7 / +0.5 Acc |
| +DR.SAF (Online RL) | 74.5 | 6.3 | 62.0 | 3.4 | +0.9 / -0.4 Acc, -40% / -48% Tok |
| **+Bet ($\delta=0.10$)** | **74.9** | **4.6** | **63.5** | **2.9** | **+1.3 / +1.2 Acc, -57% / -56% Tok** |
| **+Bet ($\delta=0.05$)** | **75.9** | **5.8** | **64.8** | **3.7** | **+2.3 / +2.4 Acc, -45% / -44% Tok** |
| **DeepSeek-7B (Vanilla)** | 61.2 | 8.5 | 38.8 | 5.5 | Baseline |
| +CODA | 63.8 | 6.0 | 40.3 | 4.7 | +2.6 / +1.5 Acc |
| +DR.SAF | 64.0 | 5.0 | 39.1 | 3.8 | +2.8 / +0.3 Acc |
| **+Bet ($\delta=0.10$)** | **64.4** | **4.1** | **39.8** | **2.3** | **+3.2 / +1.0 Acc, -52% / -58% Tok** |
| **+Bet ($\delta=0.05$)** | **65.2** | **5.2** | **40.6** | **3.8** | **+4.0 / +1.9 Acc, -39% / -32% Tok** |
| **DeepSeek-14B (Vanilla)** | 68.0 | 7.4 | 45.5 | 4.9 | Baseline |
| +CODA | 68.4 | 5.5 | 47.5 | 3.7 | +0.4 / +2.0 Acc |
| +DR.SAF | 69.0 | 4.5 | 46.3 | 3.2 | +1.0 / +0.8 Acc |
| **+Bet ($\delta=0.10$)** | **69.7** | **3.9** | **47.6** | **2.3** | **+1.7 / +2.1 Acc, -48% / -53% Tok** |
| **+Bet ($\delta=0.05$)** | **70.7** | **5.2** | **48.1** | **3.7** | **+2.7 / +2.6 Acc, -29% / -25% Tok** |

### Ablation Study
Ablating the four reward components on Qwen3-4B across Omni-Math and MATH500 (five-run averages): solvability calibration ($R_{\textsc{cal}}^{\textsc{solv}}$), budget calibration ($R_{\textsc{cal}}^{\textsc{bud}}$), the abstention gate ($R_{\textsc{val}}^{\textsc{fold}}$), and efficiency shaping ($R_{\textsc{eff}}$).

| Config | Omni-Math Acc (%) | Omni-Math Tok (K) | MATH500 Acc (%) | MATH500 Tok (K) | Note |
|---|---|---|---|---|---|
| Vanilla | 54.5 | 8.6 | 88.8 | 6.8 | Base model without compression |
| Full Bet | 55.6 | 3.8 | 90.0 | 3.3 | Full model; unsolvable budget cut to 0.08x vanilla |
| w/o $R_{\textsc{cal}}^{\textsc{solv}}$ | 53.8 | 7.0 | 89.4 | 5.6 | Loses regime partitioning; Omni-Math drops 1.8 points |
| w/o $R_{\textsc{cal}}^{\textsc{bud}}$ | 56.3 | 12.1 | 91.3 | 8.0 | Unconstrained budgeting; Omni-Math tokens surge to 1.41x vanilla |
| w/o $R_{\textsc{cal}}$ | 52.8 | 7.1 | 88.3 | 5.9 | Collapses to undifferentiated compression; unsolvable stays at 0.93x |
| w/o $R_{\textsc{val}}^{\textsc{fold}}$ | 53.4 | 7.5 | 88.8 | 6.2 | Stops emitting `<Unsolvable>`; unsolvable budget rebounds to 0.99x |
| w/o $R_{\textsc{eff}}$ | 55.8 | 6.2 | 90.2 | 5.3 | Keeps unsolvable cut (0.10x), but easy/worthy overthinking returns |

### Key Findings
- **All four reward components play strictly complementary roles**: Removing the fold gate ($R_{\textsc{val}}^{\textsc{fold}}$) sends unsolvable-query token usage back from 0.08x to 0.99x vanilla; removing $R_{\textsc{eff}}$ preserves the unsolvable cut (0.10x) but lets easy and worthy queries drift back toward overthinking; removing either calibration branch destroys regime separation and pushes unsolvable consumption back to 0.84x–1.70x vanilla.
- **Sharp solvability-aware compute reallocation**: Under the fixed 16-rollout vanilla partition of Omni-Math into easy (16/16), worthy (1–15/16), and unsolvable (0/16), Bet scales token usage to 0.44x on easy, preserves 0.70x on worthy, and collapses unsolvable queries to 0.08x (a 91.6% reduction). On worthy queries, Bet achieves a net gain of +48 solved instances (compared to -47 for Length-Penalty and -3 for DR.SAF) while recovering 5 additional answers on vanilla-zero queries.
- **Smooth Pareto control via $\delta$ and faster RL convergence**: Setting $\delta=0.05$ yields the highest in-domain and general average accuracy on every backbone (reaching 66.0% on AIME-25 with Qwen3-4B), whereas $\delta=0.10$ trades roughly 1 accuracy point for another 20%–25% token reduction. On AIME-25, Bet converges by step 160 while halving token usage, ahead of DR.SAF (240 steps) and CODA/Length-Penalty (300 steps).
- **$K=16$ rollouts suffice to stabilize the zero-return boundary**: Nested sampling diagnostics across four benchmarks and two backbones show the zero-to-nonzero label flip rate drops from 19.31% (between $K=8$ and $16$) to 0.43% (between $K=16$ and $24$), with zero further flips observed up to $K=32$.

## Highlights & Insights
- **Decoupling difficulty from policy-dependent solvability**: Prior adaptive methods treat low grouped pass rates as high difficulty and keep investing budget where expected return is near zero. Bet explicitly separates the zero-return regime from hard-but-solvable problems, aligning test-time compute with attainable return.
- **Preventing abstention collapse via asymmetric gating plus forced exploration**: Introducing an abstain action into online RL usually risks premature surrender. Pairing a steep penalty when any peer succeeds ($\lambda \gg \delta$) with a guaranteed single attempt whenever all $K$ rollouts abstain keeps exploration alive and lets queries graduate back into the solvable regime as the policy improves.
- **Transferable pre-reasoning planning and asymmetric budget loss**: Committing to scalar solvability and budget estimates in `<predict>` under a 2x underestimation penalty is cleanly portable to cascaded model routing (escalating nice fold queries to stronger models), tool-use budgeting, and multi-turn agent step planning.

## Limitations & Future Work
- **Rollout overhead during online training**: Estimating $\hat{s}(x)$ and $\hat{c}^*(x)$ requires $K=16$ grouped rollouts of up to 16K tokens per query at every GRPO step, which becomes expensive when scaling to much larger backbones or longer contexts.
- **Per-query independence and single-turn scope**: Solvability is estimated independently per query without leveraging cross-query structure or curriculum scheduling, and the current framework is validated only on single-turn reasoning rather than multi-turn agents, tool use, or delayed external feedback.
- **Calibration risks in high-stakes domains**: In domains such as medicine, law, or finance, miscalibrated folding can withhold valid answers while under-budgeted overconfidence can mislead users, requiring domain-specific validation and escalation policies.
- **Future directions**: Amortizing solvability estimation via lightweight value predictors or cross-query smoothing to reduce $K$, and integrating nice fold directly into multi-model cascading pipelines for end-to-end system efficiency.

## Related Work & Insights
- **vs Length-Penalty / Overthink / VeriThinker (uniform and offline compression)**: These methods apply uniform or static length pressure that cannot distinguish redundant verification from necessary exploration, leading to accuracy drops on difficult benchmarks like AIME-25 and Omni-Math. Bet conditions efficiency shaping on each query's online lower-envelope cost $\hat{c}^*(x)$ and never penalizes long correct solutions.
- **vs CODA / DR.SAF (online difficulty-aware RL)**: Both also leverage grouped rollout pass rates, yet still scale effort along a single difficulty axis without modeling zero-return queries, leaving 76%–92% of vanilla budget on unsolvable cases. Bet adds explicit abstention and asymmetric gating to collapse unsolvable usage to 8%, outperforming DR.SAF in accuracy while using 14%–28% fewer tokens.
- **vs KWTQ / DEER (in-generation dynamic intervention)**: KWTQ relies on a separately trained auxiliary value head for decoding-time abstention, which transfers poorly out of domain (dropping DeepSeek-7B general accuracy from 38.8% to 13.9%), while DEER exits on confidence without an abstain action. Bet internalizes solvability estimation and budget control directly inside the reasoning policy via online rollouts, enabling strong zero-shot transfer to scientific and logical reasoning.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Cleanly reframes adaptive reasoning as compute investment under uncertainty, decoupling policy-dependent solvability from nominal difficulty with an elegant asymmetric gate and guaranteed-attempt mechanism.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across three backbones, seven in-domain and out-of-domain benchmarks, eight baselines across four families, five-run variance reporting, full reward ablations, and boundary-reliability diagnostics.
- Writing Quality: ⭐⭐⭐⭐⭐ The poker framing (short solve, nice fold, hero call) makes the behavioral regimes immediately intuitive, backed by clear math, crisp diagnostic plots, and thorough appendices.
- Value: ⭐⭐⭐⭐⭐ High practical impact for cutting LRM inference costs while opening a direct path to capability-aware model cascading.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] LaDi-RL: Latent Diffusion Reasoning Prevents Diversity Collapse in Reinforcement Learning](ladi-rl_latent_diffusion_reasoning_prevents_diversity_collapse_in_reinforcement_.md)
- [\[ICLR 2027\] Waypoint-OPD: Transferring RL-Induced Policy Shifts via Gated On-Policy Distillation](waypoint-opd_transferring_rl-induced_policy_shifts_via_gated_on-policy_distillat.md)
- [\[ICML 2026\] Conformal Thinking: Risk Control for Reasoning on a Compute Budget](../../ICML2026/llm_reasoning/conformal_thinking_risk_control_for_reasoning_on_a_compute_budget.md)
- [\[ICLR 2027\] Teach Yourself Where to Look: On-Policy Attention Self-Distillation for Reasoning](teach_yourself_where_to_look_on-policy_attention_self-distillation_for_reasoning.md)
- [\[ICLR 2027\] Learning to Reason from Reference Samples Alone: Reinforced Adversarial Learning for Modern LLM Post-Training](learning_to_reason_from_reference_samples_alone_reinforced_adversarial_learning_.md)

</div>

<!-- RELATED:END -->
