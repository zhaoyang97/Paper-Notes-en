---
title: >-
  [Paper Note] Fine-Tuning on Self-Generated and Reward-Weighted Data: Learning Dynamics, Convergence Rates, and Benefits of Off-Policyness
description: >-
  [ICLR 2027][Reinforcement Learning][Off-Policy Self-Training] Unified convergence theory for RE(S) showing global convergence, Θ(1/T) asymptotic rate for any staleness S≥1, and provable off-policy speedup from Ω(x^-(K-1)) to O(x^-1 log(1/x)) under weak initialization.
tags:
  - ICLR 2027
  - Reinforcement Learning
  - Off-Policy Self-Training
  - REINFORCE
  - Softmax Policy Gradient
date: 2026-12-19
content_hash: 93c49be491f155d4
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/reinforcement_learning/fine-tuning_on_self-generated_and_reward-weighted_data_learning_dynamics_converg/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/reinforcement_learning/fine-tuning_on_self-generated_and_reward-weighted_data_learning_dynamics_converg/) for clean math rendering, diagrams, and cross-venue search.

# Fine-Tuning on Self-Generated and Reward-Weighted Data: Learning Dynamics, Convergence Rates, and Benefits of Off-Policyness

**Conference**: ICLR 2027  
**arXiv**: [2609.36945](https://arxiv.org/abs/2609.36945)  
**OpenReview**: [https://openreview.net/forum?id=9jX7SBDfMl](https://openreview.net/forum?id=9jX7SBDfMl)  
**Area**: Reinforcement Learning  
**Keywords**: reward-weighted self-training, off-policy learning, REINFORCE, softmax policy gradient, convergence rates  
**Web**: [https://en.papernotes.org/ICLR2027/reinforcement_learning/fine-tuning_on_self-generated_and_reward-weighted_data_learning_dynamics_converg/](https://en.papernotes.org/ICLR2027/reinforcement_learning/fine-tuning_on_self-generated_and_reward-weighted_data_learning_dynamics_converg/)  

## TL;DR
This paper develops a unified convergence theory for RE($S$), a generalized REINFORCE algorithm that refreshes its rollout policy once every $S \ge 1$ gradient steps, proving global convergence with a tight $\Theta(1/T)$ asymptotic rate for any fixed $S$ in softmax multi-armed bandits and showing that suitable off-policyness accelerates convergence under weak initialization from $\Omega(x^{-(K-1)})$ to $O(x^{-1}\log(1/x))$ steps.

## Background & Motivation
Across multi-armed bandits, reinforcement learning (RL), and post-training of large language models (LLMs), many algorithms amount to fine-tuning a policy on self-generated, reward-weighted rollouts. Classical policy gradient theory—such as REINFORCE and softmax policy gradient—largely relies on on-policy sampling, and handling off-policy staleness typically requires explicit algorithmic safeguards such as trust-region constraints or clipped importance-sampling ratios (TRPO, PPO, IMPALA). In practice, this on-policy mindset has also driven substantial engineering effort in RLHF infrastructure to synchronize inference and training weights as frequently as possible.

Yet reward-guided self-training methods widely used in LLM reasoning and alignment—including STaR, RAFT, ReST, $\text{ReST}^{\text{EM}}$, Llama 2 rejection-sampling fine-tuning, and AsymRE—operate very differently. An inference engine generates rollouts from a stale, periodically refreshed checkpoint while a standard supervised fine-tuning loop takes many gradient steps on reward-weighted or reward-filtered data without importance-sampling correction. Existing analyses either restrict attention to on-policy updates ($S=1$) or assume each stage solves its surrogate objective exactly to convergence ($S \to \infty$), leaving open how finite rollout staleness governs convergence guarantees, rates, and transient dynamics.

To close this gap, the authors study RE($S$), the simplest double-loop generalization of REINFORCE that synchronizes the rollout distribution every $S \ge 1$ gradient steps, placing on-policy REINFORCE ($S=1$) and off-policy reward-weighted self-training ($S>1$) on a single continuum. **Core idea: interpret each $S$-step stage of RE($S$) as minimizing the forward KL divergence to a frozen reward-weighted rollout distribution, enabling tight global convergence and $\Theta(1/T)$ rate bounds for all $S \ge 1$ without importance-sampling correction while showing that off-policy fitting prevents the policy from getting trapped near suboptimal simplex corners under weak initialization.**

## Method

### Overall Architecture
The analysis considers a $K$-arm bandit with action space $\mathcal{A}=[K]$, non-negative reward means with a unique optimal action $1$ ($\mu_{\max}=\mu(1)>\mu(a)\ge\mu_{\min}>0$ and reward gap $\Delta=\mu_{\max}-\max_{a\ge 2}\mu(a)>0$), and a softmax policy $\pi_\theta(a)=e^{\theta(a)}/\sum_j e^{\theta(j)}$. The framework unfolds in three stages: first, formalizing the stage-wise off-policy algorithm RE($S$) and reinterpreting its update as forward-KL minimization; second, bounding finite-step progress within each inner loop to establish global convergence and two-sided two-time-scale rates for every $S \ge 1$; and third, contrasting the transient trajectories of RE(1) and RE($S$) when the initial optimal-action probability $x \to 0$ to prove a strict off-policy acceleration.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Initial Softmax Policy & Non-Negative Rewards"] --> B["Stage-Wise Off-Policy Reweighting Algorithm RE(S)<br/>Freeze rollout policy; S steps of forward-KL descent"]
    B --> C["Finite-Step Inner-Loop Progress & Two-Time-Scale Rates<br/>Surrogate bounds yield global convergence & Θ(1/T) rate"]
    C -->|Weak init x→0| D["Off-Policy Escape from Suboptimal Simplex Corners<br/>O(1/S) KL error preserves optimal log-odds gain"]
    D --> E["Global Optimum Policy e1"]
```

### Key Designs

**1. Stage-Wise Off-Policy Reweighting Algorithm RE($S$): Unifying On-Policy REINFORCE and Off-Policy Self-Training via Forward KL**

When the rollout distribution is stale ($S>1$), the reward-weighted log-likelihood gradient is no longer an unbiased estimator of the policy gradient $\nabla_\theta J(\pi_\theta)$. RE($S$) formalizes this regime as a double-loop procedure: outer iteration $b$ samples $N \times S$ action-reward pairs from the frozen policy $\pi_{\theta_{b,0}}$, the inner loop performs $S$ reward-weighted gradient ascent steps, and the rollout weights are refreshed via $\theta_{b+1,0}\leftarrow\theta_{b,S}$. In expectation, every inner gradient step moves in the negative gradient direction of the forward KL divergence from the reward-weighted rollout target $\tilde{\pi}_b^\mu(a)=\pi_{\theta_{b,0}}(a)\mu(a)/Z_b$ (with $Z_b=J(\pi_{\theta_{b,0}})$) to the current policy:

$$\mathbb{E}_{a\sim\pi_{\theta_{b,0}},\,r\sim P_R(a)}\big[r\nabla_\theta\log\pi_\theta(a)\big] = -Z_b\,\nabla_\theta \mathrm{D}_{\mathrm{KL}}\!\left(\tilde{\pi}_b^\mu\,\|\,\pi_\theta\right)$$

Under softmax parameterization and the infinite-sample limit, the inner-loop gradient simplifies to $g_{b,s}=\pi_{b,0}\odot\mu - J(\pi_{b,0})\pi_{b,s}$. Rather than following the steepest ascent direction of $J(\pi_\theta)$, RE($S$) steers the policy toward a sequence of higher-reward target distributions $\tilde{\pi}_b^\mu$; setting $S=1$ recovers on-policy REINFORCE, whereas $S>1$ captures uncorrected off-policy reward-weighted self-training.

**2. Finite-Step Inner-Loop Progress & Two-Time-Scale Convergence Rates: Global Convergence and Tight $\Theta(1/T)$ Bounds for All $S$**

Prior analyses of reward-weighted regression and AsymRE assume each inner loop fits $\tilde{\pi}_b^\mu$ exactly, while standard on-policy softmax proofs rely on a non-uniform Łojasiewicz inequality that fails inside an off-policy stage because $g_{b,s}$ can vanish before global optimality. To handle arbitrary finite $S \ge 1$, the authors track the concave surrogate objective $L(\pi_{b,s};\pi_{b,0})=\mathbb{E}_{a\sim\pi_{b,0}}[\mu(a)\log\pi_{b,s}(a)]$. Using $\log x \le x-1$, any surrogate improvement lower-bounds the true return gain $J(\pi_{b,s})-J(\pi_{b,0})$, which under $\eta\mu_{\max}<4$ ensures monotonic outer-loop reward improvement and rules out convergence to any suboptimal action by contradiction (Theorem 3.1). Bounding the logit drift over $s$ inner steps then yields two-sided per-stage progress (Lemma 3.2):

$$\lambda\big(\pi_{b,0}(1)\big)\min\{\eta s d_b^2,\,d_b\} \le L(\pi_{b,s};\pi_{b,0}) - L(\pi_{b,0};\pi_{b,0}) \le J(\pi_{b,s}) - J(\pi_{b,0}) \le A\min\{\eta s d_b^2,\,d_b\}$$

Combined with a Jensen-based lower bound showing that the suboptimality gap $d_b=\mu_{\max}-J(\pi_{b,0})$ cannot shrink faster than a constant factor within a single stage ($D(\pi_{b,s})\ge \rho d_b$), constructing upper and lower comparison sequences yields Theorems 3.3 and 3.4. Whenever $\eta S d_0 > 1$, learning exhibits two distinct time scales: an initial geometric burn-in phase lasting $\bar{b}=\lceil\log(\eta S d_0)/\log(1+c)\rceil$ outer stages where $D(\pi_{b,s}) \le d_0(1+c)^{-b}$, followed by an asymptotic $\Theta(1/t)$ regime in total gradient steps $t=bS+s$ whose rate is independent of $S$.

**3. Off-Policy Escape from Suboptimal Simplex Corners: Accelerating Weakly Initialized Policies**

Even though the asymptotic rate is $\Theta(1/t)$ for all fixed $S$, transient behavior diverges sharply when the initial policy places tiny probability $\pi_{0,0}(1)=x \to 0$ on the optimal action ($K \ge 3$ with $\mu(1)>\mu(2)>\mu(a)$). Using probability-ratio identities and conservation of the logit sum, the authors prove that on-policy RE(1) greedily concentrates mass onto the second-best action $2$, driving the total remaining mass $1-\pi_{b,0}(2)$ down to $O(x^{K-1})$. Once trapped near that suboptimal simplex corner, the tiny optimal-action probability suppresses its own gradient, forcing RE(1) to spend $T_\epsilon(1)=\Omega(x^{-(K-1)})$ steps to reach $\epsilon$-optimality ($0<\epsilon<\Delta/2$).

In contrast, freezing the rollout policy in RE($S$) guarantees that the reward-weighted target $\tilde{\pi}_b^\mu$ raises the optimal action's log-odds by at least $\Delta/\mu_{\max}$, and the target logits differ from the stage's initial logits only by the $x$-independent shift $\log\mu$. Smooth concave optimization (Lemma C.2) bounds the stage-end KL error by $O(1/S)$ with an $x$-independent constant, and a binary-KL reduction (Lemma C.3) shows that choosing $S_x=\Theta(x^{-1})$ preserves at least half of the log-odds gain—$\operatorname{logit}(\pi_{b+1,0}(1)) \ge \operatorname{logit}(\pi_{b,0}(1)) + \Delta/(2\mu_{\max})$—at every stage. Accumulating these gains requires only $O(\log(1/x))$ stages, giving $T_\epsilon(S_x)=O(x^{-1}\log(1/x))$ total gradient steps and $T_\epsilon(S_x)/T_\epsilon(1)\to 0$ as $x \to 0$ (Theorem 3.6).

### Loss & Training
- **Double-Loop Update Rule (Algorithms 1 & 2)**: Outer iteration $b=0,\dots,B-1$ draws $N \times S$ rollouts from $\pi_{\theta_{b,0}}$; inner steps $s=0,\dots,S-1$ apply $\theta_{b,s+1}\leftarrow\theta_{b,s}+\frac{\eta}{N}\sum_{i=1}^N r_{s,i}\nabla_\theta\log\pi_\theta(a_{s,i})|_{\theta=\theta_{b,s}}$, reducing in the softmax infinite-sample limit to $\theta_{b,s+1}\leftarrow\theta_{b,s}+\eta(\pi_{b,0}\odot\mu - J(\pi_{b,0})\pi_{b,s})$.
- **Step-Size Stability Condition**: All convergence guarantees hold for $\eta\mu_{\max}<4$ (derived from the surrogate Hessian bound $0\preceq -\nabla_\theta^2 L(\pi_\theta;\pi_{b,0}) \preceq (J(\pi_{b,0})/2)I$). Under $0<\eta\mu_{\max}\le 2$ and $\pi_{0,0}(1)\ge\pi_{0,0}(a)$ for all $a>1$, the ordering is preserved throughout training, giving $p_{\min}\ge 1/K$ and an explicit rate constant $\lambda(1/K)$.
- **Off-Policy Horizon under Weak Initialization**: Theorem 3.6 sets $S_x=\lceil c_S/x\rceil$ with the $x$-independent constant $c_S = \frac{16\mu_{\max}^2\|\log\mu\|_2^2}{\eta\mu_{\min}(1-\eta\mu_{\max}/4)\Delta^2}$.

## Key Experimental Results

### Main Results
Because this is primarily a theoretical paper with numerical validation, the table below summarizes the main theoretical comparison between on-policy RE(1) and off-policy RE($S$) (under $\eta\mu_{\max}<4$; weak-init complexity holds for $K\ge 3$, $\pi_{0,0}(1)=x\to 0$, and $0<\epsilon<\Delta/2$):

| Property / Metric | On-Policy RE(1) | Off-Policy RE($S$) (fixed $S>1$) | Key Takeaway / Gain |
|---|---|---|---|
| Global convergence (Theorem 3.1) | $\pi_{b,0}\to e_1$ as $T\to\infty$ | $\pi_{b,s}\to e_1$ as $B=\lfloor T/S\rfloor\to\infty$ | Converges globally without importance-sampling correction |
| Burn-in stages (Theorems 3.3–3.4) | $\bar{b}=O(\log(\eta d_0))$ | $\bar{b}=O(\log(\eta S d_0))$ | Larger $S$ only extends the geometric burn-in phase |
| Asymptotic rate (Theorems 3.3–3.4) | $\Theta(1/t)$ | $\Theta(1/t)$ in total steps $t=bS+s$ | Tight two-sided bounds; asymptotic order independent of $S$ |
| Weak-init steps $T_\epsilon(S)$ (Theorem 3.6) | $\Omega(x^{-(K-1)})$ | $O(x^{-1}\log(1/x))$ with $S_x=\Theta(x^{-1})$ | Vanishing ratio $T_\epsilon(S_x)/T_\epsilon(1)\to 0$ as $x\to 0$ |

### Ablation Study
Section 3.4 validates the two-time-scale rates and off-policy corner-escape speedup across four multi-armed bandit configurations (Figures 1 and 2):

| Config | Bandit & Initialization Setup | Observed Behavior | Note |
|---|---|---|---|
| Figure 1 (Left): Strong initialization | $K=100$, $\mu=[1,0.1,\dots,0.1]$, $\pi_{0,0}(1)=0.9$, $\eta=0.095$ | Curves across different $S$ nearly overlap vs. total gradient steps $t$ and decay as $\Theta(1/t)$ | Short burn-in makes off-policy staleness essentially free |
| Figure 1 (Right): Weaker init + larger $\eta$ | $K=100$, $\mu=[1,0.6,\dots,0.6]$, $\pi_{0,0}(1)=0.7$, $\eta=1$ | Larger $S$ has a longer burn-in and lags initially, then catches up to RE(1) at $\Theta(1/t)$ | Directly confirms the two-time-scale transition in Theorems 3.3–3.4 |
| Figure 2 (Left): Weak-init escape | $K\in\{10,100\}$, $\mu=[1,0.7,0.3,0.3,\dots]$, $\pi_{0,0}(1)=0.1/K$, $\pi_{0,0}(a)\propto e^{-2\mu(a)}$, $\eta=0.5$ | RE(1) drops rapidly then plateaus at suboptimality gap $0.3$; RE(512) steadily approaches $0$ | Confirms off-policy acceleration from Theorem 3.6 |
| Figure 2 (Right): 3-action trajectory | $K=3$, $\mu=[1,0.9,0.89]$, $\pi_{0,0}=[0.0005,0.1,0.8995]$, $\eta=0.5$ | RE(1) detours near the action-2 corner before recovering; large-$S$ RE($S$) avoids the trap | Visualizes why stale KL fitting bypasses suboptimal corners |

### Key Findings
- **Asymptotic rate is invariant to staleness $S$**: Measured in total gradient steps $t=bS+s$, RE($S$) matches the $\Theta(1/t)$ rate of on-policy RE(1) once $\eta S d_b \le 1$, with $S$ affecting only the logarithmic burn-in duration.
- **Off-policy fitting curbs myopic probability collapse**: When the optimal action starts with tiny mass $x$ alongside strong suboptimal arms, RE(1)'s steepest local reward ascent drives optimal-action mass down to $O(x^{K-1})$ and stalls at the second-best arm's gap ($0.3$ in Figure 2); RE($S$) consistently boosts the optimal action's log-odds across stages.
- **Staleness $S$ trades off burn-in against escape**: Overly large $S$ prolongs burn-in under strong initialization, whereas weak initialization benefits from $S_x=\Theta(x^{-1})$ to keep per-stage KL fitting error within $O(x)$ and sustain steady progress.

## Highlights & Insights
- **Clean forward-KL unification**: Rewriting $S$ uncorrected reward-weighted steps as gradient descent on $\mathrm{D}_{\mathrm{KL}}(\tilde{\pi}_b^\mu\|\pi_\theta)$ bridges classical REINFORCE ($S=1$) and practical LLM self-training loops (STaR, RAFT, $\text{ReST}^{\text{EM}}$) without introducing extra regularizers or clipping.
- **Counterintuitive proof that off-policyness can accelerate convergence**: Challenging the conventional RL wisdom that staleness strictly slows learning, Theorem 3.6 proves a strict separation between $\Omega(x^{-(K-1)})$ and $O(x^{-1}\log(1/x))$ for the simplest uncorrected update, offering rare theoretical backing for decoupled inference-training post-training pipelines.
- **Reusable comparison-sequence proof technique for finite-step surrogates**: Bounding $1/D(\pi_{b,s}) - 1/d_b$ via the piecewise-monotone comparison function $\mathcal{C}_{x,y}(t,S,d_0)$ cleanly handles incomplete inner-loop fitting where exact-map and Łojasiewicz arguments break down, and can be adapted to analyze multi-step surrogate methods such as multi-epoch PPO/GRPO variants.

## Limitations & Future Work
- **Tabular bandit and infinite-sample scope**: All formal guarantees assume non-contextual multi-armed bandits with tabular softmax policies, non-negative rewards, and exact expected gradients; extending the theory to contextual bandits, MDPs, neural function approximation, and finite-sample complexity remains open.
- **Dependence of $S_x$ on unknown initialization $x$**: Theorem 3.6 chooses $S_x=\Theta(x^{-1})$ using the initial optimal-action probability $x$, whereas in practical LLM post-training $x$ is unknown and varies across prompts, motivating adaptive synchronization schedules.
- **No large-scale empirical validation**: Experiments are restricted to synthetic bandits ($K\in\{3,10,100\}$), leaving open how strongly the burn-in versus corner-escape tradeoff manifests in real LLM reasoning post-training.

## Related Work & Insights
- **vs Reward-Guided Self-Training Theory (RWR / AsymRE / iw-SFT)**: Štrupl et al. (2022) and Arnal et al. (2026) prove global convergence when each stage solves its reward-weighted objective exactly to convergence, whereas this paper covers any finite $S\ge 1$ with tight two-sided rates in total gradient steps.
- **vs Softmax Policy Gradient & Corner Escape (Mei et al., 2020a,b; Mei & Osband, 2026)**: Prior work diagnosed slow corner escape in on-policy softmax policy gradient and mitigated it via alternative parameterizations or gradient gating; this paper shows that increasing off-policy staleness $S$ alone achieves dramatic escape speedup without changing the update rule.
- **vs Dedicated Off-Policy RL Theory (PPO-Clip / FMA-PG / SPMA)**: Existing off-policy convergence analyses typically rely on importance-sampling correction, KL regularization, or bounded inner step-size sums (e.g., Dai et al., 2026), while this work establishes global convergence and acceleration directly for uncorrected, unregularized RE($S$).

## Rating
- Novelty: ⭐⭐⭐⭐⭐ First unified full-spectrum ($S\ge 1$) two-sided convergence analysis for uncorrected off-policy REINFORCE, plus a striking proof of off-policy escape acceleration under weak initialization.
- Experimental Thoroughness: ⭐⭐⭐☆☆ Numerical experiments cleanly verify all core theoretical predictions (two-time-scale rates and 3-arm trajectories), though restricted to synthetic bandits without MDP or LLM experiments.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear and well-structured, moving seamlessly from intuition and theorem statements to proof sketches and complete derivations.
- Value: ⭐⭐⭐⭐☆ Provides timely theoretical grounding for asynchronous, reward-weighted LLM self-training, with clear next steps toward finite-sample and function-approximation settings.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] IDRF: Inverse-Distilled Reward Fine-Tuning of Masked Discrete Diffusion Models](idrf_inverse-distilled_reward_fine-tuning_of_masked_discrete_diffusion_models.md)
- [\[ICLR 2027\] Prior-Data Fitted Networks for In-Context Off-Policy Evaluation](prior-data_fitted_networks_for_in-context_off-policy_evaluation.md)
- [\[ICLR 2027\] Learning While Scheduling Jobs under Context-Dependent Service Rates: An Anytime Rate-Optimal Algorithm](learning_while_scheduling_jobs_under_context-dependent_service_rates_an_anytime_.md)
- [\[ICLR 2026\] Proximal Supervised Fine-Tuning](../../ICLR2026/reinforcement_learning/proximal_supervised_fine-tuning.md)
- [\[ICLR 2027\] Rethinking GFlowNet Training: Negative Reinforce Dynamics](rethinking_gflownet_training_negative_reinforce_dynamics.md)

</div>

<!-- RELATED:END -->
