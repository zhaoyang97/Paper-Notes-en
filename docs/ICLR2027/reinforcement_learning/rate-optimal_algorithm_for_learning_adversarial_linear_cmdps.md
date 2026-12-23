---
title: >-
  [Paper Note] Rate-Optimal Algorithm for Learning Adversarial Linear CMDPs
description: >-
  [ICLR 2027][Reinforcement Learning][Adversarial Linear CMDP] A Slater-free, computationally efficient primal-dual algorithm that removes policy mixing via adaptive FTRL, regularized exponential Lyapunov dual updates, and polynomial clipping to achieve optimal sqrt(K) regret and hard constraint violation.
tags:
  - ICLR 2027
  - Reinforcement Learning
  - Adversarial Linear CMDP
  - Safe RL
  - Primal-Dual Algorithm
date: 2026-12-19
content_hash: 2e848c8bdd1b8746
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/reinforcement_learning/rate-optimal_algorithm_for_learning_adversarial_linear_cmdps/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/reinforcement_learning/rate-optimal_algorithm_for_learning_adversarial_linear_cmdps/) for clean math rendering, diagrams, and cross-venue search.

# Rate-Optimal Algorithm for Learning Adversarial Linear CMDPs

**Conference**: ICLR 2027  
**arXiv**: [2610.00927](https://arxiv.org/abs/2610.00927)  
**OpenReview**: [https://openreview.net/forum?id=EBhtPdtKOL](https://openreview.net/forum?id=EBhtPdtKOL)  
**Area**: Reinforcement Learning  
**Keywords**: Adversarial Linear CMDP, Safe Reinforcement Learning, Primal-Dual Optimization, Adaptive FTRL, Hard Constraint Violation  
**Web**: [https://en.papernotes.org/ICLR2027/reinforcement_learning/rate-optimal_algorithm_for_learning_adversarial_linear_cmdps/](https://en.papernotes.org/ICLR2027/reinforcement_learning/rate-optimal_algorithm_for_learning_adversarial_linear_cmdps/)  

## TL;DR
This paper introduces a model-free, Slater-free primal-dual algorithm for episodic adversarial linear CMDPs with unknown transitions, achieving rate-optimal $\widetilde{\mathcal{O}}(\sqrt{K})$ regret, cumulative constraint violation, and hard constraint violation with $|\mathcal{S}|$-independent complexity by eliminating policy mixing through adaptive FTRL, adaptively regularized exponential Lyapunov dual updates, and polynomial dual clipping.

## Background & Motivation
Safe reinforcement learning (RL) is commonly formulated through constrained Markov decision processes (CMDPs), where an agent minimizes cumulative expected loss while keeping expected safety costs within budget. Recent theoretical progress has split along two largely separate tracks: linear function approximation handles large state spaces but mostly under stationary stochastic losses and constraints (e.g., Ghosh et al., 2022/2024; Peng et al., 2026), whereas adversarial CMDP algorithms handle time-varying losses and constraints but remain restricted to tabular environments whose complexity scales with $|\mathcal{S}|$ (e.g., Stradi et al., 2024; Zhu et al., 2025; Roy and Das, 2026). Efforts to combine both settings hit a sharp trade-off: Yu et al. (2026a) obtain optimal $\widetilde{\mathcal{O}}(\sqrt{K})$ bounds for adversarial linear mixture CMDPs but incur $|\mathcal{S}|$-dependent computation, while Yu et al. (2026b) propose a computationally efficient model-free algorithm for linear CMDPs that stalls at $\widetilde{\mathcal{O}}(K^{3/4})$, requires Slater's condition with a positive safety margin $\xi$, and only supports stochastic constraints.

The bottleneck behind this $\widetilde{\mathcal{O}}(K^{3/4})$ gap is a structural clash between constrained online learning techniques and uniform concentration in linear MDPs. Establishing concentration for linear CMDPs requires keeping the covering number of the value and policy classes small. However, standard quadratic Lyapunov drift analyses (such as Yu et al., 2026b) produce KL divergence terms between policies on the right-hand side; to keep the dual process stable, those algorithms must apply periodic policy mixing toward the uniform distribution. Mixing bounds the KL divergence, yet it complicates the policy parameterization, inflates the covering number, loosens concentration bounds, and forces a suboptimal $K^{3/4}$ rate.

The goal of this work is to close the gap to $\widetilde{\mathcal{O}}(\sqrt{K})$ in full-information adversarial linear CMDPs without $|\mathcal{S}|$-dependent computation, without Slater's condition, and with guarantees extending to cancellation-free hard constraint violation. Drawing inspiration from exponential Lyapunov drift analyses in constrained online convex optimization (Yu et al., 2026d), the authors observe that subtracting an adaptive regularizer in the dual update removes both KL divergence terms and Slater's constant from the drift bound—eliminating the need for policy mixing. Bridging this idea to linear CMDPs still requires overcoming two obstacles: the probability simplex has an unbounded KL diameter, and an exponential Lyapunov derivative can produce an exponentially large naive dual bound that blows up the covering number. **Core idea: combine adaptive FTRL (removing KL-diameter dependence), an adaptively regularized exponential Lyapunov dual update (removing policy mixing and Slater's condition), and a polynomial dual clipping threshold proven never to activate with high probability, achieving $\widetilde{\mathcal{O}}(\sqrt{K})$ regret and—via indicator gating—hard constraint violation while keeping the policy class compact for uniform concentration.**

## Method

### Overall Architecture
The paper presents two model-free primal-dual algorithms with computational complexity $\mathcal{O}(d^3 H K + d^2 |\mathcal{A}| H K^2)$, completely independent of $|\mathcal{S}|$: **Algorithm 1** targets standard cumulative constraint violation, and **Algorithm 3** extends the guarantee to hard constraint violation. Execution proceeds in determinant-doubling epochs: whenever $\det(\bm{\Lambda}_h^k) \ge 2\det(\bm{\Lambda}_h^{k(m)})$ for any step $h$, the algorithm starts a new epoch, resets the policy to uniform, and recomputes contracted features. In each episode, after rolling out $\pi^k$ and receiving full-information linear parameters $\{\bm{\theta}_{f,h}^k, \bm{\theta}_{g,h}^k\}$, the algorithm performs backward ridge-regression value estimation for both loss and constraint, updates the primal policy via closed-form adaptive FTRL, and updates the dual variable through an adaptively regularized exponential Lyapunov step with polynomial clipping.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Episode k: Execute π^k<br/>Observe trajectory & θ_f, θ_g"] --> B{"det(Λ) doubled?"}
    B -->|Yes: new epoch| C["Contracted Value Estimation<br/>Reset uniform policy & update φ̄"]
    B -->|No| D["Contracted Value Estimation<br/>Backward ridge-regression Q̂_f, Q̂_g, V̂_f, V̂_g"]
    C --> D
    D --> E["Adaptive FTRL Policy Update<br/>Closed-form softmax on weighted Q̂"]
    D --> F["Adaptively Regularized Exponential Dual Update<br/>Subtract R_k to update proxy dual Z_{k+1}"]
    F --> G["Polynomial Dual Clipping<br/>Y_{k+1} = min(Φ'(Z_{k+1}), K^8)"]
    E --> H["Hard-Constraint Indicator Gating (Alg. 3)<br/>Replace Y_k with Ȳ_k and [V̂_g - b]_+"]
    G --> H
    H --> I["Proceed to episode k+1"]
```

### Key Designs

**1. Contracted Value Estimation: Smooth Boundedness Without Explicit Clipping**

Uniform concentration over value functions in linear CMDPs requires both bounded estimates and a low-complexity parameterization. Applying hard clipping such as $\max\{\cdot, 0\}$ to $Q$-estimates breaks smooth parameterization and inflates covering numbers. Adapting the warm-up-free feature contraction framework of Cassel and Rosenberg (2024), the algorithm recomputes contracted features $\bar{\bm{\phi}}_h^m(s,a) = \bm{\phi}(s,a)\,\sigma(-\beta_\phi\|\bm{\phi}(s,a)\|_{(\bm{\Lambda}_h^{k(m)})^{-1}} + \log K)$ whenever a new epoch $m$ starts, and evaluates optimistic $Q$-estimates backward from $h=H$ to $1$:

$$\hat{Q}_{\ell,h}^k(s,a) = \bar{\bm{\phi}}_h^m(s,a)^\top \left[\bm{\theta}_{\ell,h}^k + \hat{\bm{\mu}}_h^k \hat{V}_{\ell,h+1}^k\right] - \beta_p \|\bar{\bm{\phi}}_h^m(s,a)\|_{(\bm{\Lambda}_h^{k(m)})^{-1}}, \quad \ell \in \{f, g\}$$

Because the sigmoid factor automatically attenuates high-uncertainty feature directions, $|\hat{Q}_{\ell,h}^k(s,a)| \le 2H$ and optimism $\hat{V}_{g,1}^k(s_1) \le V_{g^k,1}^{\pi^k}(s_1)$ hold without hard value truncation. Since determinant doubling limits the total number of epochs to $\mathcal{O}(dH\log K)$, all estimates within an epoch share a single contracted feature map, keeping the value function class cleanly parameterized.

**2. Adaptive FTRL Policy Update: Bypassing the Unbounded KL Diameter of the Simplex**

Directly extending adaptive gradient descent from Euclidean constrained online convex optimization to policy optimization yields Adaptive Online Mirror Descent (AdaOMD), whose regret scales with the KL diameter $\sup_{\mathbf{x},\mathbf{y}\in\Delta(\mathcal{A})} D_{\mathrm{KL}}(\mathbf{x}\|\mathbf{y}) = \infty$. Prior work had to inject policy mixing specifically to keep policies away from the simplex boundary. Algorithm 1 instead uses negative-entropy adaptive Follow-the-Regularized-Leader (FTRL) within each epoch, minimizing the cumulative dual-weighted $Q$-estimates plus $\psi_k(\pi) = \alpha_k \sum_a \pi(a|s)\log\pi(a|s)$ with adaptive scaling $\alpha_k = \frac{\beta_Q}{4}\sqrt{\sum_{\tau=k(m)}^k (1+Y_\tau)^2}$:

$$\pi_h^{k+1}(\cdot|s) \propto \exp\left(-\frac{1}{\alpha_k}\sum_{\tau=k(m)}^k \left(\hat{Q}_{f,h}^\tau(s,\cdot) + Y_\tau \hat{Q}_{g,h}^\tau(s,\cdot)\right)\right)$$

This update admits a closed-form softmax solution (no inner convex solver needed) and replaces the unbounded KL diameter in the regret bound with $\log|\mathcal{A}|$, delivering a primal-dual regret bound of $\widetilde{\mathcal{O}}(\sqrt{K} + \sqrt{\sum_{k=1}^K Y_k^2})$ (Lemma 6). Equally important, avoiding policy mixing keeps the policy class purely log-linear, and the adaptive normalization $\alpha_k$ keeps policy parameters compatible with tight covering-number bounds.

**3. Adaptively Regularized Exponential Dual Update: Stability Without Mixing or Slater's Condition**

Quadratic Lyapunov analyses ($Y_{k+1}^2 - Y_k^2$) rely on a Slater margin $\xi$ for negative drift $-\xi Y_k$ and suffer from policy KL divergence terms. The algorithm instead tracks a proxy dual variable $Z_k$ ($Z_1 = 0$) under an exponential Lyapunov function $\Phi(x) = e^{\gamma x} - 1$ and subtracts an adaptive regularizer $R_k$ at every episode:

$$R_k = 108\gamma H^2 + \beta_R \frac{Y_k}{\sqrt{\sum_{\tau=1}^k Y_\tau^2}}, \qquad Z_{k+1} = Z_k + \hat{V}_{g,1}^k(s_1) - b - R_k$$

By elementary properties of the exponential function, the drift satisfies $\Phi(Z_{k+1}) - \Phi(Z_k) \le \Phi'(Z_k)(\hat{V}_{g,1}^k(s_1) - b - R_k/2)$, completely free of both KL divergence terms and Slater's constant $\xi$. Summing over episodes produces $-\sum_k Y_k R_k$, which cancels the $+\sqrt{\sum_k Y_k^2}$ term from the adaptive FTRL regret bound to yield the master inequality $\mathrm{Regret}(K) + \Phi(Z_{K+1}) \lesssim \sqrt{K}$. Since $\Phi(x) \ge -1$, $\widetilde{\mathcal{O}}(\sqrt{K})$ regret follows immediately, while inverting $\Phi$ together with $\sum_k R_k = \widetilde{\mathcal{O}}(\sqrt{K})$ (Lemma 5) bounds cumulative constraint violation at $\widetilde{\mathcal{O}}(\sqrt{K})$.

**4. Polynomial Dual Clipping: Controlling Covering Numbers Without Distorting Dynamics**

Using an exponential Lyapunov function introduces a subtle pitfall specific to linear CMDPs: the naive upper bound $C_Y$ on $Y_k = \Phi'(Z_k)$ can grow exponentially in $K$, which inflates the log covering number $\log\mathcal{N}_\epsilon \lesssim d^2\log(C_Y)$ to $d^2 K$ and breaks concentration. Algorithm 1 therefore clips the dual variable at a polynomial cap:

$$Y_{k+1} = \min\left\{\Phi'(Z_{k+1}),\, K^8\right\}$$

This cap immediately forces $C_Y \le K^8$, restoring $\log\mathcal{N}_\epsilon \lesssim d^2 \log K$ so the high-probability good event $\mathcal{E}_g$ holds. To prevent clipping from corrupting the Lyapunov drift identity ($Y_k = \Phi'(Z_k)$), Lemma 8 proves by contradiction that on $\mathcal{E}_g$ (for $K \ge c d H(\log|\mathcal{A}|+20)\log(2H/\delta)$), assuming a first clipping episode $k_{\text{hit}}$ implies $\Phi'(Z_{k_{\text{hit}}}) < K^8$ from the unclipped dynamics up to $k_{\text{hit}}-1$. Consequently, clipping is **never triggered with high probability**, simultaneously preserving tight covering numbers and exact unclipped dual dynamics.

**5. Hard-Constraint Indicator Gating (Algorithm 3): Preventing Cross-Episode Cancellation**

Standard cumulative violation $\sum_k (V_{g^k,1}^{\pi^k}(s_1)-b)$ allows negative violations (strictly safe episodes) to offset positive ones, whereas hard constraint violation $\sum_k [V_{g^k,1}^{\pi^k}(s_1)-b]_+$ forbids cancellation. Directly placing $[\hat{V}_{g,1}^k(s_1)-b]_+$ inside the primal-dual objective breaks linearity required by the value difference lemma. Algorithm 3 resolves this with a binary indicator gate $\bar{Y}_k = Y_k \cdot \mathbb{1}\{\hat{V}_{g,1}^k(s_1) \ge b\}$, leveraging the exact identity $Y_k[\hat{V}_{g,1}^k(s_1)-b]_+ = \bar{Y}_k(\hat{V}_{g,1}^k(s_1)-b)$: the policy update and adaptive coefficient $\alpha_k$ use $\bar{Y}_\tau$ in place of $Y_\tau$, while the proxy dual accumulates only positive estimated violations, $Z_{k+1} = Z_k + [\hat{V}_{g,1}^k(s_1)-b]_+ - R_k$. Because $\bar{Y}_k \le Y_k \le K^8$, the same covering-number bounds and non-clipping proof carry over directly; combining this with optimism $V_{g^k,1}^{\pi^k}(s_1) \ge \hat{V}_{g,1}^k(s_1)$ (Lemma 33) yields the exact same $\widetilde{\mathcal{O}}(\sqrt{d^3 H^4 K} + \sqrt{d H^5 K} + d^3 H^4)$ rate for both regret and hard constraint violation.

### Loss & Training
Both algorithms are online model-free primal-dual RL methods with no neural network training. The theoretical parameter schedule sets $\beta_p = 187 d H \sqrt{\log(2HK/\delta)}$, $\beta_\phi = 4\beta_p \log K$, $\beta_Q = 2H$, $\beta_R = 2H^2(\log|\mathcal{A}|+20)\sqrt{dH\log(2K)}$, and $\gamma = \min\{1/(36H\sqrt{K}),\, 1/(6\beta_R)\}$. For the finite-horizon numerical simulations in Appendix I, the authors scale down the exploration and regularization constants (e.g., $\beta_p = 0.01$, $\beta_R = 0.1$, and replacing $108$ with $0.1$ in $R_k$) while preserving their asymptotic dependence on $K$.

## Key Experimental Results

### Main Results
As a primarily theoretical paper, the main comparison contrasts the proposed algorithms against prior CMDP methods across rate optimality, $|\mathcal{S}|$-free computation, Slater's condition, and hard constraint guarantees (Table 1 in the paper):

| Algorithm | MDP | Loss | Constr. | Rate ($K$) | $|\mathcal{S}|$-free | Slater-free | Hard |
|-----------|-----|------|---------|------------|----------------------|-------------|------|
| Roy and Das (2026) | Tabular | Adv. | Adv. | $\sqrt{K}$ | ✗ | ✓ | ✓ |
| Peng et al. (2026) | Linear | Sto. | Sto. | $\sqrt{K}$ | ✓ | ✗ | ✓ |
| Peng et al. (2026) | Linear | Sto. | Sto. | $K^{3/4}$ | ✓ | ✓ | ✓ |
| Yu et al. (2026a) | Lin. Mixture | Adv. | Sto. | $\sqrt{K}$ | ✗ | ✗ | ✗ |
| Yu et al. (2026b) | Linear | Adv. | Sto. | $K^{3/4}$ | ✓ | ✗ | ✗ |
| **Algorithm 1 (Ours)** | **Linear** | **Adv.** | **Adv.** | **$\sqrt{K}$** | **✓** | **✓** | **✗** |
| **Algorithm 3 (Ours)** | **Linear** | **Adv.** | **Adv.** | **$\sqrt{K}$** | **✓** | **✓** | **✓** |

With probability at least $1-\delta$, both Algorithm 1 (Theorem 4) and Algorithm 3 (Theorem 9) achieve $\widetilde{\mathcal{O}}(\sqrt{d^3 H^4 K} + \sqrt{d H^5 K} + d^3 H^4)$ for regret and their respective constraint violation metrics, with $\mathcal{O}(d^3 H K + d^2 |\mathcal{A}| H K^2)$ total computation.

### Ablation Study
Appendix I provides a numerical evaluation on a synthetic linear Chain CMDP (adapted from Yu et al., 2026a) comparing Algorithm 1 against the prior state-of-the-art linear CMDP baseline of Yu et al. (2026b). Since the paper does not include component-wise ablations, the table below summarizes the empirical setup and findings:

| Config / Method | Setup & Hyperparameters | Empirical Observation ($K=5{,}000$, 5 seeds, 95% CI) |
|-----------------|-------------------------|------------------------------------------------------|
| Environment | $H=10$, $|\mathcal{S}|=12$, $|\mathcal{A}|=16$ ($\{-1,1\}^4$), $d=22$, budget $b=4$ | Periodically alternating adversarial loss (flips every 10 episodes) + fixed known constraint, unknown transitions |
| Yu et al. (2026b) | $\beta_b = 0.01 K^{1/4}$, $\beta_w = 4\beta_b \log K$, with policy mixing | Both cumulative regret and positive cumulative violation grow nearly linearly over $K$ |
| **Algorithm 1 (Ours)** | $\beta_p = 0.01$, $\beta_\phi = 4\beta_p \log K$, $\beta_R = 0.1$, $\gamma = \min\{0.1/\sqrt{K}, 1/(6\beta_R)\}$ | Achieves consistently lower cumulative regret and violation than the baseline in later episodes |

### Key Findings
- **Closing the $K$-dependence gap**: Both Algorithm 1 and Algorithm 3 improve the episode dependence in adversarial linear CMDPs from $\widetilde{\mathcal{O}}(K^{3/4})$ to the optimal $\widetilde{\mathcal{O}}(\sqrt{K})$, matching the best-known non-variance-reduced $(d, H, K)$ order for unconstrained adversarial linear MDPs (Cassel and Rosenberg, 2024).
- **Removing Slater's condition at zero rate cost**: Even in the easier stochastic linear CMDP setting, dropping Slater's condition previously degraded Peng et al. (2026) from $\sqrt{K}$ to $K^{3/4}$; here, $\sqrt{K}$ holds under fully adversarial losses and constraints without any Slater assumption.
- **Empirical alignment with practical scaling**: On the Chain CMDP benchmark, the baseline suffers near-linear growth under its $K^{1/4}$ exploration bonus and mixing structure, whereas Algorithm 1 achieves markedly lower regret and violation, though under smaller practical constants than Theorem 4 prescribes.

## Highlights & Insights
- **Non-activating polynomial clipping to decouple covering numbers from dynamics**: Clipping $Y_{k+1}$ at $K^8$ forces a polynomial naive bound so uniform concentration goes through, and a contradiction proof then shows the cap is never hit on the good event. This "cap-for-concentration, prove-inactive" technique transfers cleanly to any constrained online learning problem combining exponential Lyapunov potentials with function approximation (e.g., kernel or generalized linear CMDPs).
- **Eliminating policy mixing at the root**: Rather than tuning the mixing rate to trade off stability against covering numbers, the paper diagnoses the exact structural conflict and removes mixing altogether by pairing adaptive FTRL (eliminating KL-diameter dependence) with adaptively regularized exponential dual updates (eliminating KL drift and Slater's constant).
- **One-line indicator gating for hard constraints**: Defining $\bar{Y}_k = Y_k \mathbb{1}\{\hat{V}_{g,1}^k(s_1)\ge b\}$ linearizes the non-smooth positive part $[\hat{V}_{g,1}^k(s_1)-b]_+$ for the value difference lemma while adding zero covering-number overhead.

## Limitations & Future Work
- **Full-information feedback assumption**: As acknowledged by the authors, both algorithms require full-information feedback on the linear loss and constraint vectors after each episode; extending computationally efficient $\widetilde{\mathcal{O}}(\sqrt{K})$ guarantees to adversarial bandit feedback remains open (only stochastic constraints under bandit feedback can be handled with minor modifications).
- **Suboptimal dependence on $d$ and $H$**: The current bound $\widetilde{\mathcal{O}}(\sqrt{d^3 H^4 K} + \sqrt{d H^5 K})$ still leaves a gap to the near-minimax-optimal unconstrained linear MDP order $\widetilde{\mathcal{O}}(d\sqrt{H^3 K})$ (He et al., 2023); incorporating variance-aware estimation is a natural next step.
- **Limited empirical validation and no public code**: Experiments only evaluate Algorithm 1 on a single 12-state synthetic chain with a fixed constraint and scaled-down hyperparameters (omitting Algorithm 3 and adversarial constraints), and no code repository is released.

## Related Work & Insights
- **vs Yu et al. (2026b)**: Both design model-free primal-dual algorithms for linear CMDPs, but Yu et al. (2026b) rely on policy mixing and Slater's condition, handle only stochastic constraints, and stop at $\widetilde{\mathcal{O}}(K^{3/4})$. This paper removes mixing and Slater's condition via adaptive FTRL, regularized exponential dual updates, and polynomial clipping, reaching $\widetilde{\mathcal{O}}(\sqrt{K})$ for adversarial constraints and hard violations.
- **vs Yu et al. (2026a)**: Yu et al. (2026a) achieve $\widetilde{\mathcal{O}}(\sqrt{K})$ in linear mixture CMDPs, but their computation depends on $|\mathcal{S}|$ and requires Slater's condition and a known fixed constraint. This work achieves $|\mathcal{S}|$-free computation in linear CMDPs with adversarial constraints and no Slater assumption.
- **vs Peng et al. (2026) & Ghosh et al. (2024)**: Both study Slater-free stochastic linear CMDPs, where Ghosh et al. (2024) are computationally inefficient and Peng et al. (2026) drop from $\sqrt{K}$ to $K^{3/4}$ when removing Slater's condition. This paper simultaneously attains computational efficiency, Slater-free guarantees, and $\widetilde{\mathcal{O}}(\sqrt{K})$ hard violation in the strictly harder adversarial regime.
- **vs Yu et al. (2026d) & Cassel and Rosenberg (2024)**: The method synthesizes the Slater-free exponential Lyapunov framework of Yu et al. (2026d) with the contracted-feature linear MDP machinery of Cassel and Rosenberg (2024), specifically resolving the unbounded KL diameter and exponential covering-number blow-up that arise when combining them.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Pinpoints the exact conflict between policy mixing and covering numbers, resolving it cleanly with adaptive FTRL, Slater-free exponential dual updates, and provably inactive polynomial clipping.
- Experimental Thoroughness: ⭐⭐⭐☆☆ Proofs are thorough and self-contained, but empirical validation is limited to a single small synthetic chain for Algorithm 1 without public code.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear motivation, bottleneck analysis, and lemma organization that make each algorithmic design choice transparent.
- Value: ⭐⭐⭐⭐⭐ Establishes the first computationally efficient, Slater-free $\widetilde{\mathcal{O}}(\sqrt{K})$ benchmark for regret and hard constraint violation in adversarial linear CMDPs.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Learning While Scheduling Jobs under Context-Dependent Service Rates: An Anytime Rate-Optimal Algorithm](learning_while_scheduling_jobs_under_context-dependent_service_rates_an_anytime_.md)
- [\[ICML 2025\] Optimal and Practical Batched Linear Bandit Algorithm](../../ICML2025/reinforcement_learning/optimal_and_practical_batched_linear_bandit_algorithm.md)
- [\[ICLR 2026\] Primal-Dual Policy Optimization for Linear CMDPs with Adversarial Losses](../../ICLR2026/reinforcement_learning/primal-dual_policy_optimization_for_linear_cmdps_with_adversarial_losses.md)
- [\[ICLR 2027\] Near-Optimal Reinforcement Learning with Multi-Step Transition Lookahead](near-optimal_reinforcement_learning_with_multi-step_transition_lookahead.md)
- [\[ICLR 2027\] From Dueling Bandits to Episodic MDPs: Learning with Adversarial Preference Feedback](from_dueling_bandits_to_episodic_mdps_learning_with_adversarial_preference_feedb.md)

</div>

<!-- RELATED:END -->
