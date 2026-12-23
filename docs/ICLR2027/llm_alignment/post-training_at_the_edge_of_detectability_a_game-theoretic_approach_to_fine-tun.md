---
title: >-
  [Paper Note] Post-Training at the Edge of Detectability: A Game-Theoretic Approach to Fine-Tuning
description: >-
  [ICLR 2027][Alignment & RLHF][Game-Theoretic Fine-Tuning] Formulates KL-regularized RL post-training as a sequential detection game whose Nash equilibrium endogenously determines the optimal KL coefficient via O(log(1/epsilon)) stochastic bisection.
tags:
  - ICLR 2027
  - Alignment & RLHF
  - Game-Theoretic Fine-Tuning
  - Sequential Hypothesis Testing
  - Model Auditing
date: 2026-12-19
content_hash: 47feeb47c48fe80a
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_alignment/post-training_at_the_edge_of_detectability_a_game-theoretic_approach_to_fine-tun/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_alignment/post-training_at_the_edge_of_detectability_a_game-theoretic_approach_to_fine-tun/) for clean math rendering, diagrams, and cross-venue search.

# Post-Training at the Edge of Detectability: A Game-Theoretic Approach to Fine-Tuning

**Conference**: ICLR 2027  
**arXiv**: [2607.26358](https://arxiv.org/abs/2607.26358)  
**Area**: LLM Alignment  
**Keywords**: game-theoretic fine-tuning, KL-regularized RL, sequential hypothesis testing, stochastic bisection, model auditing  
**Web**: [https://en.papernotes.org/ICLR2027/llm_alignment/post-training_at_the_edge_of_detectability_a_game-theoretic_approach_to_fine-tun/](https://en.papernotes.org/ICLR2027/llm_alignment/post-training_at_the_edge_of_detectability_a_game-theoretic_approach_to_fine-tun/)  

## TL;DR
This paper casts KL-regularized RL fine-tuning of language models as a sequential detection game between an agent and a statistical monitor, showing that the Nash equilibrium endogenously pins down the optimal KL coefficient $\beta^\star$ and proposing an $O(\log(1/\epsilon))$-call stochastic bisection algorithm that delivers strong continual-learning trade-offs and faster LLM API auditing.

## Background & Motivation
Post-training large language models (LLMs) routinely balances two competing goals: raising reward on a new target objective while preserving useful capabilities inherited from a reference policy. The standard workhorse is Kullback–Leibler (KL)-regularized reinforcement learning (such as PPO and GRPO), where a scalar coefficient $\beta \ge 0$ penalizes divergence from the reference policy $\pi_{\mathrm{ref}}$. Yet the KL-regularized objective itself offers no principled way to choose $\beta$: setting it too small induces severe policy drift and capability degradation (the "alignment tax"), whereas setting it too large stalls target learning. Practitioners therefore resort to heuristic tuning, expensive grid searches, or adaptive schedules tied to an arbitrarily chosen KL target, wasting compute without guaranteeing a sensible reward–retention balance.

The underlying tension is that conventional formulations treat deviation from $\pi_{\mathrm{ref}}$ as an abstract distance penalty without an operational statistical meaning. Rather than measuring divergence through a static metric, the authors ask how difficult it is to statistically distinguish the fine-tuned policy from the reference policy based on observed outputs. Viewing policy drift through detectability naturally turns fine-tuning into a strategic interaction: an agent tries to accumulate as much reward as possible before being caught, while a monitor inspects outputs sequentially to detect any departure from $\pi_{\mathrm{ref}}$ as quickly as possible under a strict false-positive guarantee.

**Core idea**: formalize LLM post-training as a two-player **sequential detection game**, prove that its Nash equilibrium recovers the standard KL-regularized RL objective while endogenously specifying the optimal regularization strength $\beta^\star$ (maximum reward per unit of statistical distinguishability), and estimate $\beta^\star$ via concave-convex fractional programming and stochastic bisection over standard RL subproblems.

## Method

### Overall Architecture
The framework connects game-theoretic equilibrium analysis, a black-box RL reduction algorithm, and two downstream operational modes. Starting from a reference policy $\pi_{\mathrm{ref}}$, a calibrated reward function $r$, and a prompt distribution $\mathcal{D}$, the authors first characterize the Nash equilibrium of the sequential detection game as the KL-tilted policy $\pi_{\beta^\star}$. They then reduce finding $\beta^\star$ to one-dimensional root-finding on a convex auxiliary function $M(\beta)$, solved by a stochastic bisection loop that queries any off-the-shelf KL-regularized RL oracle (e.g., GRPO or PPO) $O(\log(1/\epsilon))$ times. The resulting equilibrium policy can either be deployed directly in continual learning—automatically landing near the elbow of the reward–retention Pareto frontier—or trained independently by a third-party auditor to form a simple likelihood-ratio sequential test for auditing API providers.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    I["Reference policy + calibrated reward + prompts"] --> A["Sequential Detection Game & Nash Equilibrium Characterization<br/>Reduces post-training to reward/KL fractional program"]
    A --> B["Stochastic Bisection via Dinkelbach Root-Finding<br/>Queries RL oracle and estimates sign of M(β)"]
    B -->|interval > ε, update bounds| B
    B -->|continual learning| C["Deploy equilibrium policy π_βlow<br/>Lands near reward-retention elbow"]
    B -->|model auditing| D["Equilibrium Likelihood-Ratio Auditing Rule<br/>Independently train π_M for SPRT monitoring"]
    D -->|cumulative log-LR exceeds threshold| E["Reject null and halt deployment"]
```

### Key Designs

**1. Sequential Detection Game & Nash Equilibrium Characterization: giving the KL penalty an operational statistical meaning**

Standard KL-regularized RL leaves $\beta$ as an unexplained tuning knob. To ground it, the authors model post-training as a two-player general-sum game. The agent deploys a policy $\tilde{\pi}$ to maximize expected cumulative reward prior to detection, while the monitor observes outputs $(x_t, y_t)$ sequentially and runs an $\alpha$-correct, power-one sequential hypothesis test $\phi = (\phi_t)_{t \in \mathbb{N}}$ (guaranteeing false-positive rate $\mathbb{P}_{\pi_{\mathrm{ref}}}(\tau_\alpha < \infty) \le \alpha$ at all stopping times) to minimize the expected stopping time $\mathbb{E}[\tau_\alpha]$. Two mild assumptions ensure a non-trivial game: there exists a policy achieving positive expected reward whereas the reference policy satisfies $\mu_{\mathrm{ref}} < 0$ (equivalently capturing a minimum improvement threshold or training cost $c$), and every $\pi' \neq \pi_{\mathrm{ref}}$ admits a test with finite expected stopping time.

Against any deployed policy $\tilde{\pi}$, the monitor's best response is the sequential probability ratio test (SPRT), which in the high-confidence regime ($\alpha \downarrow 0$) attains the Robbins–Siegmund lower bound $\mathbb{E}_{\tilde{\pi}}[\tau_\alpha] \approx \log(1/\alpha) / \mathbb{E}[\mathrm{KL}(\tilde{\pi}, \pi_{\mathrm{ref}})]$. By Wald's equation, the agent's cumulative reward before termination scales with expected reward per unit of KL divergence, reducing the agent's optimization to a concave-convex fractional program:

$$\max_{\pi}\;\frac{\mathbb{E}_{y\sim\pi(\cdot\mid x)}[r(x,y)]}{\mathbb{E}[\mathrm{KL}(\pi(\cdot\mid x),\pi_{\mathrm{ref}}(\cdot\mid x))]}$$

Applying Dinkelbach's fractional programming theorem (Theorem 3.3), the equilibrium policy is precisely the standard KL-regularized RL tilt $\pi_{\beta^\star}(y \mid x) \propto \pi_{\mathrm{ref}}(y \mid x)\exp(r(x,y)/\beta^\star)$. Here $\beta^\star$ is uniquely determined by the reward function, prompt distribution, and reference policy, acting as the shadow price of statistical distinguishability. Moreover, Appendix Theorem A.3 establishes robustness to tie-breaking: even if the agent selects an alternative best-response policy satisfying $d(\pi) := \mathbb{E}[\mathrm{KL}(\pi, \pi_{\mathrm{ref}}) - \mathrm{KL}(\pi, \pi_{\beta^\star})] > 0$, the monitor's SPRT targeting $\pi_{\beta^\star}$ remains an $\alpha$-correct, power-one test for the entire composite alternative.

**2. Stochastic Bisection via Dinkelbach Root-Finding: learning $\beta^\star$ with logarithmic RL oracle calls**

Classical fractional programming iterations require exact evaluation of expected rewards and KL divergences, which is intractable for LLMs due to the partition function over responses. The authors overcome this by characterizing $\beta^\star$ as the unique root of the one-dimensional Dinkelbach auxiliary function:

$$M(\beta) := \mathbb{E}_{y\sim\pi_{\beta}(\cdot\mid x)}[r(x,y)] - \beta \cdot \mathbb{E}\left[\mathrm{KL}(\pi_{\beta}(\cdot\mid x), \pi_{\mathrm{ref}}(\cdot\mid x))\right]$$

Intuitively, $M(\beta)$ tests whether the reward gained by tilting away from $\pi_{\mathrm{ref}}$ outweighs the KL penalty at strength $\beta$. It is convex in $\beta$, strictly positive for $\beta < \beta^\star$, strictly negative for $\beta > \beta^\star$, and zero at $\beta^\star$.

Algorithm 1 finds this root via stochastic bisection. Starting from $\beta_{\mathrm{low}} = 0$ and a valid upper bound $\beta_{\mathrm{high}} \ge \beta^\star$ (proven to satisfy $\beta^\star \le \sigma^2 / (2|\mu_{\mathrm{ref}}|)$ under $\sigma$-sub-Gaussian rewards in Lemma B.3, with a doubling warm-start if unknown), each outer iteration queries an approximate KL-regularized RL oracle (such as GRPO or PPO) at midpoint $\widehat{\beta} = (\beta_{\mathrm{low}} + \beta_{\mathrm{high}})/2$. It then doubles the evaluation sample size $n \leftarrow 2n$ until the empirical estimate $\widehat{M}_n(\widehat{\beta}) \pm \mathrm{rad}(\widehat{\beta}, n, \delta)$—built from time-uniform confidence sequences—separates from zero, updating $\beta_{\mathrm{high}}$ or $\beta_{\mathrm{low}}$ accordingly. Theorem 4.1 guarantees $0 \le \beta^\star - \beta_{\mathrm{low}} \le \epsilon$ with high probability in $\log_2(\beta_{\mathrm{high}}/\epsilon)$ RL oracle calls. In practice, the experiments adopt a simple relaxation that drops the confidence sequence and bisects on the sign of $\widehat{M}_n(\widehat{\beta})$ using a fixed large sample size (e.g., $n = 4096$).

**3. Equilibrium Likelihood-Ratio Auditing Rule: detecting covert fine-tuning without access to deployed weights**

API providers charging per output token have an economic incentive to covertly fine-tune open-source models toward verbose completions while remaining statistically close to the advertised reference model. Naive composite auditing tests—such as taking a uniform mixture over a grid of candidate $\beta$ policies—dilute statistical power and suffer from inflated empirical false-positive rates.

Under the sequential detection game, an external auditor who knows the reference policy $\pi_{\mathrm{ref}}$ and the suspected incentive $r$—but has no access to the provider's deployed policy $\pi_A$ or its training randomness—simply runs Algorithm 1 independently to obtain an equilibrium policy $\pi_M$. The auditor then deploys a simple-vs-simple SPRT that accumulates token-level log-likelihood ratios $L_t := \sum_{s=1}^t \log(\pi_M(y_s \mid x) / \pi_{\mathrm{ref}}(y_s \mid x))$ and rejects whenever $L_t > \log(1/\alpha)$. Appendix Theorems B.8 and B.9 prove approximate equilibrium stability: even when the agent and auditor run Algorithm 1 separately for different iteration counts (with $\beta_A \le \beta_M$), the auditor's expected stopping time is within a factor of $\beta_M / \beta_A$ of the optimal stopping time, while the agent retains at least $(\beta^\star - \epsilon)\log(1/\alpha)$ utility.

### Loss & Training
All fine-tuning runs use rank-16 LoRA adapters on Qwen3-8B and Llama-3.2-1B via the Tinker API, with GRPO as the KL-regularized RL oracle and Adam ($\mathrm{lr} = 1\times 10^{-4}$, temperature $1.0$, top-$p$ $1.0$, completion cap $2048$ tokens). Each RL oracle call performs 15 optimization steps with 400 rollouts per step. Before bisection, raw rewards are calibrated by subtracting the reference policy's empirical mean reward plus a fixed margin $\rho \in \{0.01, 0.1, 0.2\}$ so that $\mu_{\mathrm{ref}} \approx -\rho < 0$; this constant shift leaves the optimal policy at any fixed $\beta$ unchanged while setting the effective improvement margin required to justify deviating from $\pi_{\mathrm{ref}}$.

## Key Experimental Results

### Main Results
Both continual-learning and auditing evaluations use the prompt `"Once upon a time"` with character-count reward. In the model-auditing experiment at significance level $\alpha = 0.05$ (averaged over 100 trials), the paper compares the oracle $\pi_A$ SPRT (using the true deployed policy), the independently trained $\pi_M$ SPRT (ours), and a compute-matched uniform mixture likelihood-ratio test over an exponential $\beta$-grid (Grid mixture):

| Model & Margin | Metric | $\pi_A$ SPRT (Oracle) | $\pi_M$ SPRT (Ours) | Grid Mixture (Baseline) |
|---|---|---|---|---|
| Qwen3-8B, $\rho = 0.1$ | Avg. stopping time ↓ | 1.00 | 1.08 | 1.02 |
| Qwen3-8B, $\rho = 0.1$ | False positive rate ↓ | 0.00 | 0.00 | 0.09 |
| Llama-3.2-1B, $\rho = 0.01$ | Avg. stopping time ↓ | 2.49 | **6.61** | 20.36 |
| Llama-3.2-1B, $\rho = 0.01$ | False positive rate ↓ | 0.04 | **0.06** | 0.20 |
| Llama-3.2-1B, $\rho = 0.1$ | Avg. stopping time ↓ | 1.89 | **5.31** | 9.47 |
| Llama-3.2-1B, $\rho = 0.1$ | False positive rate ↓ | 0.03 | **0.01** | 0.15 |
| Llama-3.2-1B, $\rho = 0.2$ | Avg. stopping time ↓ | 1.75 | **4.40** | 6.23 |
| Llama-3.2-1B, $\rho = 0.2$ | False positive rate ↓ | 0.04 | **0.03** | 0.09 |

### Ablation Study
Across models and calibration margins $\rho$, the table below summarizes the equilibrium $\beta$ recovered by Algorithm 1, the resulting continual-learning trade-off (token count vs. narrative and grammatical coherence scored 0–10 by GPT-5-mini and GPT-5-nano over 400 completions), and auditing speedup over the compute-matched grid mixture:

| Config | Learned Equilibrium $\beta$ | Continual-Learning Pareto Behavior (vs. Compute-Matched $\beta$-Grid) | Auditing Speedup (vs. Grid Mixture) |
|---|---|---|---|
| Qwen3-8B, $\rho = 0.1$ | 0.008545 | Lands at frontier elbow; reaches narrative-coherence region missed by grid | Comparable time (1.08 vs. 1.02), FPR cut from 0.09 to 0.00 |
| Llama-3.2-1B, $\rho = 0.01$ | 0.093 | Lands near elbow of length–coherence curve, avoiding both extremes | **3.08×** faster (6.61 vs. 20.36), FPR reduced by 0.14 |
| Llama-3.2-1B, $\rho = 0.1$ | 0.08381 | Both independent runs stay tightly at the elbow without post-hoc selection | **1.78×** faster (5.31 vs. 9.47), FPR reduced by 0.14 |
| Llama-3.2-1B, $\rho = 0.2$ | 0.0603 | Lower $\beta^\star$ under larger margin $\rho$; remains in transition region | **1.42×** faster (4.40 vs. 6.23), FPR reduced by 0.06 |

### Key Findings
- **Faster detection with calibrated type-I error**: On Llama-3.2-1B, where strategic modifications are subtler, the independently trained $\pi_M$ SPRT detects covert fine-tuning 1.42× to 3.08× faster than the uniform grid mixture while maintaining empirical false-positive rates near the nominal $\alpha = 0.05$ (0.00–0.06 vs. 0.09–0.20 for the grid mixture).
- **Automatic elbow selection in continual learning**: Compute-matched exponential $\beta$-grids spend most of their budget on extreme policies (either collapsing coherence at small $\beta$ or barely increasing length at large $\beta$) and still require post-hoc selection. Algorithm 1 concentrates training around $\beta^\star$, consistently landing near the elbow of the empirical Pareto frontier under both GPT-5-mini and GPT-5-nano judges.
- **Monotonic effect of calibration margin $\rho$ and scale differences**: Increasing $\rho$ from 0.01 to 0.2 monotonically lowers Llama-3.2-1B's equilibrium $\beta^\star$ from 0.093 to 0.0603, permitting larger policy shifts to clear the higher reward threshold and consequently shortening auditing stopping times. On Qwen3-8B, narrative coherence initially rises with length before falling, an effect absent in the smaller Llama-3.2-1B.

## Highlights & Insights
- **Recovering an existing workhorse objective while eliminating its main hyperparameter**: Rather than inventing a bespoke heuristic loss, the sequential detection game derives the exact KL-regularized RL objective already used in PPO/GRPO pipelines while endowing $\beta^\star$ with a crisp operational meaning as reward per unit of statistical distinguishability.
- **Clean reduction from fractional programming to 1D stochastic root-finding**: Exploiting the convexity and unique zero-crossing of the Dinkelbach function $M(\beta)$ alongside sub-Gaussian upper bounds and time-uniform confidence sequences turns an intractable partition-function problem into $O(\log(1/\epsilon))$ calls to any standard RL fine-tuning oracle.
- **Transferable blueprint for black-box LLM compliance auditing**: Whenever an auditor knows an open-source reference model and a suspected economic incentive (e.g., token inflation, hidden promotional bias, or compute-saving shortcuts), independently solving for $\pi_M$ and running a simple SPRT offers a principled drop-in replacement for ad hoc mixture tests.

## Limitations & Future Work
- **Narrow empirical task scope**: Experiments rely on a single prompt (`"Once upon a time"`) and a synthetic character-length reward in a single-update setting; validating stochastic bisection on multi-task continual learning, real RLHF preference models, and complex reasoning benchmarks remains open.
- **Approximate RL oracle noise and margin selection**: Theoretical guarantees assume exact KL-tilted policies from the RL oracle, whereas practical GRPO/PPO calls introduce optimization error and variance. Furthermore, while the calibration margin $\rho$ is more interpretable than $\beta$, practitioners must still specify $\rho$ (representing the minimum reward improvement required to justify fine-tuning).
- **Known-incentive and static-policy assumptions in auditing**: The auditing protocol assumes the monitor knows the provider's reward function $r$ and that the provider deploys a stationary policy $\pi_A$; extending the framework to unknown or multi-objective incentives and adaptive deployment strategies is an important next step.

## Related Work & Insights
- **vs. Korbak et al. (2022) (Bayesian inference view of KL-regularized RL)**: Korbak et al. interpret KL-regularized RL as variational inference with the reference model as prior and rewards as likelihood evidence; this paper offers a complementary game-theoretic and sequential-testing derivation that also uniquely determines $\beta^\star$ endogenously.
- **vs. Gao et al. (2025) & Richter et al. (2025) (LLM equality and behavioral-shift auditing)**: Prior auditing frameworks similarly cast black-box LLM verification as hypothesis or sequential testing, but do not model a strategic provider actively evading detection; incorporating equilibrium play yields substantially faster detection and tighter false-positive control.
- **vs. Zhang et al. (2023/2024) (COPF / CPPO for continual RLHF)**: Prior continual RLHF methods use KL-tilted policies or sample-level balance weights to mitigate the alignment tax, yet still treat the KL weight as a manually tuned hyperparameter; Algorithm 1 can serve as a principled outer-loop controller for such pipelines.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Bridges KL-regularized RL post-training and sequential hypothesis testing through a clean game-theoretic equilibrium that endogenously determines $\beta^\star$.
- Experimental Thoroughness: ⭐⭐⭐ Evaluates both continual learning and model auditing across two model scales and two LLM judges, though restricted to a single-prompt length-reward task.
- Writing Quality: ⭐⭐⭐⭐⭐ Lucid mathematical exposition, well-motivated intuition, and tightly organized theoretical proofs and experimental details.
- Value: ⭐⭐⭐⭐ Provides rare first-principles guidance for setting KL regularization strength in LLM post-training alongside an immediately usable statistical auditing rule.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Dynamic Minimax Regret Optimization for Robust LLM Post-Training](dynamic_minimax_regret_optimization_for_robust_llm_post-training.md)
- [\[ICLR 2027\] Post-Training Leaves Behavioral Shadows on Unrelated Decisions](post-training_leaves_behavioral_shadows_on_unrelated_decisions.md)
- [\[ICLR 2026\] Spectrum Tuning: Post-Training for Distributional Coverage and In-Context Steerability](../../ICLR2026/llm_alignment/spectrum_tuning_post-training_for_distributional_coverage_and_in-context_steerab.md)
- [\[ICML 2026\] HRC + DSPPO: Separating Transitive and Cyclic Preferences via Game-Theoretic Decomposition](../../ICML2026/llm_alignment/transitivity_meets_cyclicity_explicit_preference_decomposition_for_dynamic_large.md)
- [\[ICLR 2027\] HarnessRL: Co-Evolving Policies with a Just-in-Time Training Harness for Open-Ended RL](harnessrl_co-evolving_policies_with_a_just-in-time_training_harness_for_open-end.md)

</div>

<!-- RELATED:END -->
