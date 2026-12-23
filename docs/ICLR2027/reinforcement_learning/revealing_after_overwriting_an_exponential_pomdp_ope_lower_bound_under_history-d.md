---
title: >-
  [Paper Note] Revealing After Overwriting: An Exponential POMDP OPE Lower Bound under History-Dependent Logging
description: >-
  [ICLR 2027][Reinforcement Learning][POMDP OPE] Proves an Ω(4^(H-1)) lower bound for multi-step revealing POMDP off-policy evaluation under history-dependent logging, alongside a history-conditioned value-representation upper bound and matching readout/calibration budget laws.
tags:
  - ICLR 2027
  - Reinforcement Learning
  - POMDP
  - Off-Policy Evaluation
  - Sample Complexity Lower Bound
date: 2026-12-19
content_hash: 5b4f1269fb9c8372
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/reinforcement_learning/revealing_after_overwriting_an_exponential_pomdp_ope_lower_bound_under_history-d/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/reinforcement_learning/revealing_after_overwriting_an_exponential_pomdp_ope_lower_bound_under_history-d/) for clean math rendering, diagrams, and cross-venue search.

# Revealing After Overwriting: An Exponential POMDP OPE Lower Bound under History-Dependent Logging

**Conference**: ICLR 2027  
**arXiv**: [2610.05063](https://arxiv.org/abs/2610.05063)  
**OpenReview**: [https://openreview.net/forum?id=fHnt37QnF2](https://openreview.net/forum?id=fHnt37QnF2)  
**Area**: Reinforcement Learning  
**Keywords**: POMDP, Off-Policy Evaluation, History-Dependent Logging, Sample Complexity Lower Bound, Sensor Calibration  
**Web**: [https://en.papernotes.org/ICLR2027/reinforcement_learning/revealing_after_overwriting_an_exponential_pomdp_ope_lower_bound_under_history-d/](https://en.papernotes.org/ICLR2027/reinforcement_learning/revealing_after_overwriting_an_exponential_pomdp_ope_lower_bound_under_history-d/)  

## TL;DR
This paper resolves the open "history-dependent logging + multi-step revealing" cell of finite-horizon POMDP off-policy evaluation (OPE) in the negative via a four-action, at-most-four-state-per-layer two-model construction whose overlap, history-coverage, and observation-only revealing coefficients are all $O(1)$ yet every estimator requires $\Omega(4^{H-1})$ trajectories; it also establishes a finite-class polynomial upper bound via history-conditioned value representations and matching minimax rates for budgeted pre-overwrite readouts and post-reset sensor calibration.

## Background & Motivation
Off-policy evaluation (OPE) estimates the value of a target policy using trajectories collected by a distinct behavior policy (logger). While coverage of target-visited state-action pairs often suffices in fully observed MDPs, partial observability introduces a two-sided identifiability requirement: past histories must span every latent direction (history coverage), and future outcomes must decode the current latent state (revealing). Zhang & Jiang (2025) organized finite-horizon POMDP OPE by logger memory and single- versus multi-step revealing, establishing polynomial sample complexity for filtered MLE under memoryless logging and multi-step revealing, while leaving the cell with history-dependent logging and multi-step revealing open and conjecturing it to be intractable.

Taken one by one, the standard assumptions in this open cell appear benign: the known logger has full action support with constant inverse propensity ($C_A = O(1)$), history belief Gram matrices have uniformly bounded inverse minimum eigenvalues ($C_H = O(1)$), and future observations alone decode the current latent state with a horizon-independent inverse ($C_F^{\rm obs} = O(1)$). The core tension, however, lies in the separation between within-model state decodability and cross-model evidence preservation. Under history-dependent logging, the marginal future operator averages over past histories conditioned on $S_h$, allowing the logger's public memory to act as a proxy channel for the latent state. If the logger overwrites the model-distinguishing latent bit via a reset before revealing the pre-reset state, revealing only certifies that states are distinguishable within a single model, while the evidence distinguishing candidate models for the target policy decays exponentially with the horizon.

This paper dissects this "revealing after overwriting" mismatch to delineate when passive OPE fails, when it succeeds, and how extra measurements recover target evidence. **Core idea: correlate the logger's public action memory with the latent bit so that memory-biased resets erase the model-distinguishing seed while still letting the next observation reveal the pre-reset state, forcing an $\Omega(4^{H-1})$ lower bound despite $O(1)$ coverage and revealing coefficients; complementarily, show that common history-conditioned value representations with bounded second moments suffice for polynomial finite-class OPE, and derive matching information-theoretic budget laws for early readouts and post-reset sensor calibration.**

## Method

### Overall Architecture
The paper develops a unified theoretical analysis of POMDP OPE under history-dependent logging across four linked components. First, it constructs a four-action overwrite-reveal counterexample (and an eight-action variant with common, known observation-only marginal operators) to prove an exponential passive lower bound and a matching minimax rate on a continuous sub-family. Second, it identifies a sufficient structural condition for finite-class tractability—common history-conditioned value representations—together with a finite-dimensional second-order cone certificate. Finally, on the fixed four-action continuum, it analyzes active pre-overwrite measurements, deriving tight budget-sample complexity laws for both known-channel early readouts and unknown-bias sensors paired with post-reset calibration.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Setting: History-Dependent Logging<br/>+ Multi-Step Revealing POMDP OPE"] --> B["Overwrite-Reveal Construction<br/>Public Memory Anchor + Reset Erasure"]
    B --> C["Common Known-Operator Variant<br/>8-Action Writer Bit Cancels Marginal Gap"]
    B --> D["History-Conditioned Value Representations<br/>Cross-Model Calibration + Second Moment + SOCP"]
    B --> E["Budgeted Readout & Sensor Calibration<br/>Early-Read Dominance + Post-Reset Debiasing"]
    C --> F["Exponential Passive Lower Bound<br/>Ω(4^(H-1)) and Θ(4^(H-1) ε^-2)"]
    D --> G["Finite-Class MLE Upper Bound<br/>O(H^2 C_hist^2 C_A^2 C_V ε^-2 log|M|)"]
    E --> H["Horizon-Free Calibrated Rate<br/>Θ(ε^-2 [q_H + uv/(u+v)]^-1)"]
```

### Key Designs

**1. Overwrite-Reveal Construction: Exponential Model-Information Decay under Constant Revealing Coefficients**

To refute the sufficiency of Zhang & Jiang's Assumptions A (action overlap), C (history coverage), and D (multi-step revealing) under history-dependent logging, the authors construct an exactly realizable two-model POMDP class ($\mathsf{M}_0, \mathsf{M}_1$) for every horizon $H \ge 3$. Layer 1 has a single state $\star$, and each subsequent layer has at most four states: a hidden block $\mathsf{H}_0, \mathsf{H}_1$ (emitting blanks before the terminal layer) and a reset block $\mathsf{R}_0, \mathsf{R}_1$ (emitting $\mathrm{Ber}(1/10)$ and $\mathrm{Ber}(9/10)$ observations, respectively). The four actions consist of two preserve commands $c_0, c_1$ and two reset commands $r_0, r_1$. The two models differ solely in the step-1 preserve seed probability of producing $\mathsf{H}_1$: $(1/10, 2/5)$ under $\mathsf{M}_0$ versus $(3/5, 9/10)$ under $\mathsf{M}_1$. At every later preterminal step $2 \le h < H$, preserve deterministically carries the physical bit into the hidden block, whereas reset $r_0/r_1$ draws a fresh model-independent bit with probability $1/10$ or $9/10$ into the reset block. The memoryless target chooses $c_0, c_1$ uniformly and never resets, yielding a constant value gap $|J_{\mathsf{M}_1} - J_{\mathsf{M}_0}| = 3/4 - 1/4 = 1/2$.

The key mechanism is how the known logger uses public action memory $M_h \in \{-1, 0, 1\}$ to maintain state decodability while erasing model differences. The logger records the step-1 command index, keeps memory on preserve, and overwrites memory with $j$ upon reset $r_j$. At memory $m \in \{0, 1\}$, it selects $c_0, c_1$ with probability $1/8$ each (total preserve probability $1/4$) and splits the $3/4$ reset probability asymmetrically as $1/2$ on $r_m$ and $1/4$ on $r_{1-m}$. Within either model, this keeps public memory anchored to the hidden bit by at least $\eta_h = \mathbb{P}(M_h=1 \mid \mathsf{H}_1) - \mathbb{P}(M_h=1 \mid \mathsf{H}_0) \ge 2/5$. Combined with the logger's $1/4$ reset bias and the $16/25$ reset-emission TV gap, the next observation alone separates hidden states by TV at least $8/125$, ensuring horizon-independent bounds $C_A = 8$, $C_H < 113$, $C_F^{\rm obs} \le C_F < 245$, and state-prior-weighted $C_F^p < 800$. Across models, however, any reset makes all subsequent observable laws identical; model evidence survives only on the all-preserve event $E_H$ of probability $4^{-(H-1)}$, giving $D_{\rm KL}(P_b^0 \| P_b^1) = \kappa 4^{-(H-1)}$ with $\kappa = \frac{1}{4}\log\frac{27}{2}$ and forcing $\Omega(4^{H-1})$ trajectories by Pinsker and Le Cam. Extending the step-1 seed to the continuous family $p_{\theta,0} = 1/5 + \theta, p_{\theta,1} = 7/10 + \theta$ ($\theta \in [0, 1/10]$) and pairing it with an inverse-probability-weighted Horvitz-Thompson estimator on $E_H$ yields the exact minimax rate $\Theta(4^{H-1}\varepsilon^{-2})$.

**2. Common Known-Operator Variant: Ruling Out Known Marginal Decoders and Public-Memory Lifting**

To show that the barrier is not caused by unknown marginal decoders or solvable by standard state lifting, the authors introduce two eight-action variants where each physical command carries a memory-writer bit $m \in \{0, 1\}$ (actions $\{c_{k,m}, r_{j,m}\}$). In the common-operator construction (Proposition 1), the step-1 preserve bit has mean $p_{\omega,k,m} = \frac{1}{2} + \frac{2m-1}{8} + \omega(2k-1)$ for $\omega \in \{-1/4, 1/4\}$. Because the logger samples all four preserve actions uniformly at step 1, averaging over the command bit $k$ cancels $\omega$ completely from the $(S_2, M_2)$ joint law. Consequently, both candidates share the exact same observation-only marginal operators $(U_{F,h}^{\rm obs})_{h=1}^{H-1}$ and history Gram matrices ($C_H = 128/5$, $C_F^{\rm obs}, C_F, C_F^p < 1330$). Yet the target policy fixes $k=1$, retaining a value gap of $1/2$ and complete-log KL $\kappa_{\rm com}4^{-(H-1)}$, so even supplying the exact marginal operators and their common left inverses leaves the $\Omega(4^{H-1})$ barrier intact. Similarly, in the public-memory lift variant (Proposition 2, Appendix G), lifting the state to $\bar{S}_h = (S_h, M_h)$ makes the logger memoryless and preserves lifted history coverage ($\bar{C}_H \le 400$), but causes the lifted future-revealing inverse norms to blow up as $4^{H-h}$ and $\frac{1547}{480}4^{H-h}$.

**3. History-Conditioned Value Representations: Polynomial Finite-Class Guarantees Without Full-State Recovery**

Because history-dependent logging breaks conditional independence ($\mathbb{P}^{\pi_b}(F_h \mid \tau_{h-1}) \neq U_{F,h} b_S(\tau_{h-1})$), a valid positive condition must retain history conditioning while focusing only on target continuation values rather than full-state reconstruction. For a known finite class $\mathcal{M}$ with shared state coordinates and known rewards, Theorem 2 assumes that for every candidate $N \in \mathcal{M}$ and $2 \le h \le H$, there exists a common observable scalar function $g_h^N(\tau_{h-1}, F_h)$ calibrated at every reachable state-history pair across all generating models $M \in \mathcal{M}$:

$$\mathbb{E}_{M}\!\left[g_h^N(\tau_{h-1}, F_h) \mid S_h = s, \tau_{h-1} = \tau\right] = V_h^N(s), \qquad \forall M, N \in \mathcal{M}$$

with bounded global second moment $C_V = \max_{M,N,h}\mathbb{E}_M[(g_h^N)^2] < \infty$. Under action overlap $C_A$ and history coverage $C_{\rm hist}$ (including the terminal cut), projecting the observable Bellman residual $R_{N,h} = w_h(r_h + g_{h+1}^N) - g_h^N$ onto the state space via the belief instrument $b_h^M(\tau_{h-1})$ bounds the target value gap by the Hellinger distance: $|J_M(\pi_e) - J_N(\pi_e)| \le 2 H C_{\rm hist} C_A (1 + 2\sqrt{C_V})\,\mathsf{h}(P_b^M, P_b^N)$. Finite-class MLE therefore achieves error $\epsilon$ with probability $1-\delta$ using $O(H^2 C_{\rm hist}^2 C_A^2 (1+C_V)\epsilon^{-2}\log(|\mathcal{M}|/\delta))$ trajectories, without needing the functions $g_h^N$ as algorithmic inputs. For finite spaces, feasibility reduces to a block-diagonal linear system and the optimal cost $C_V^\star$ is given by a second-order cone program (Proposition 5). Evaluating this certificate on the common-operator pair (Proposition 4) pinpoints the exact gap: for the very same target continuation value (the physical bit), a common marginal decoder has second moment below $2660$, whereas the optimal history-conditioned cost $C_V^\star$ lies in $[\frac{113}{256}+\frac{15}{256}4^{H-2}, \frac{35}{64}+\frac{15}{256}4^{H-2}]$.

**4. Budgeted Readout & Sensor Calibration: Early-Read Dominance and Post-Reset Debiasing**

To study how extra measurements can rescue overwritten evidence, the authors augment the four-action continuum with at most one optional readout per trajectory. Under a known-channel pre-reset menu (reliability $\xi_\alpha \in [-1, 1]$, cost $c_\alpha$), casting causal randomized readout policies as flows on the eligible history tree expresses the maximum midpoint Fisher information $\mathcal{I}_\star(b)$ as a finite linear program. Theorem 4 proves that even with cross-trajectory adaptive readout scheduling, the minimax trajectory complexity is $\Theta(1/(\mathcal{I}_\star(b)\varepsilon^2))$. With a single known channel and unit cost, Lemma 3 strengthens step-2 optimality into full Blackwell-style dominance: any delayed causal rule $\pi$ can be simulated on complete records from a step-2 rule $\pi^\uparrow$ of identical expected cost via a parameter-independent Markov kernel $\mathsf{K}_\pi$ ($P_\theta^\pi = P_\theta^{\pi^\uparrow}\mathsf{K}_\pi$).

When the sensor instead has a shared unknown additive bias $\beta \in [-1/20, 1/20]$ ($\Pr(Y=1 \mid B) = 1/4 + \beta + B/2$), pre-reset reads alone confound $\theta$ and $\beta$ into $\beta + \theta/2$, so the minimax rate remains $\Theta(4^{H-1}\varepsilon^{-2})$ even if every eligible trajectory is read (Proposition 3). The remedy is to allow step-2 reads both after a first-step preserve (early read, expected budget $u \le 1/4$) and after a first-step reset (calibration read, expected budget $v \le 3/4$). Although a post-reset read cannot see the erased seed bit, the reset bit prior $(1/10, 9/10)$ is known, so calibration reads directly identify $\beta$; differencing the two means recovers $\theta/2$ and yields the matching minimax rate:

$$n_\star^{\rm cal}(\varepsilon; u, v) = \Theta\!\left(\frac{1}{\varepsilon^2 \left[q_H + \frac{uv}{u+v}\right]}\right), \qquad q_H = 4^{-(H-1)}$$

Under a total expected budget $u + v \le b$, splitting budget equally between early reads and post-reset calibration (up to the early-read capacity $1/4$) eliminates all horizon dependence and achieves $\Theta(\varepsilon^{-2})$ sample complexity.

## Key Experimental Results

As a theory-first paper, empirical validation consists of two parts: exact rational-arithmetic finite-horizon verification of all constructions, Gram matrices, and complete-log identities ($H=3$–$99$ via compressed/DP engines and $H=3$–$55$ via independent exhaustive engines, plus full-log checks at $H=3,4,5$), and an equal-budget Monte Carlo simulation under unknown sensor bias (Appendix K.8, Figures 2–3) comparing complete-log joint MLE under early-only readout $(u,v)=(1/4,0)$ versus early readout plus calibration $(u,v)=(1/8,1/8)$.

### Main Results

The table below summarizes the core analytical/rational-verified bounds of the main constructions together with the headline equal-budget unknown-bias simulation point:

| Construction / Setting | Actions / States per Layer | Coverage & Revealing Bounds | Complete-Log KL / Sample Complexity | Note |
|---|---|---|---|---|
| Main 4-action overwrite-reveal pair (Thm. 1) | 4 / $\le 4$ | $C_A=8,\ C_H<113,\ C_F^{\rm obs}, C_F<245,\ C_F^p<800$ | $D_{\rm KL}=\frac{1}{4}\log\frac{27}{2}\cdot 4^{-(H-1)}$; lower bound $\Omega(4^{H-1})$ | Resolves Zhang & Jiang (2025) Table 1 open cell negatively |
| 8-action common known-operator pair (Prop. 1) | 8 / $\le 4$ | $C_A=32,\ C_H=25.6,\ C_F^{\rm obs}, C_F, C_F^p<1330$ | $D_{\rm KL}=\frac{1}{4}\log\frac{35}{3}\cdot 4^{-(H-1)}$; lower bound $\Omega(4^{H-1})$ | Known $(U_{F,h}^{\rm obs})$ & left inverses still hard; $C_V^\star=\Theta(4^{H-2})$ vs. marginal $<2660$ |
| 8-action public-memory lift variant (Prop. 2) | 8 / $\le 4$ (8 lifted) | Original $C_H<113, C_F<1372$; lifted $\bar{C}_H\le 400$ | Lifted future coeff. $\|(\bar{\Sigma}_{F,h}^{\rm act})^{-1}\|_1 = 4^{H-h}$ | Lifting preserves history coverage but blows up future revealing |
| 4-action continuum passive OPE (Thm. 3) | 4 / $\le 4$ | $C_A=8,\ C_H\le 64,\ C_F^{\rm obs}, C_F\le 156.25$ | $\Theta(4^{H-1}\varepsilon^{-2})$ | Horvitz-Thompson estimator matches lower bound |
| Unknown-bias simulation ($H=8, n=20{,}000$) | 4 / $\le 4$ | Equal expected budget $1/4$ per trajectory | Early-only RMSE $= 0.0555$; Early+Cal RMSE $= 0.0196$ | Root equally-weighted MSE on confounded pair $(0.09,-0.02)$ & $(0.01,0.02)$ (200 reps) |

### Ablation Study

Results from the equal-budget unknown-bias comparison ($b=1/4$, 200 independent datasets per setting, 4,000 stratified bootstrap resamples, 20,800 convex MLE fits total) and exact rational checks:

| Config / Check | Metric / Scope | Note |
|---|---|---|
| Data-free baseline $\widehat{J}=1/2$ | Confounded-pair RMSE $= 0.0400$ | Reference estimator using no samples |
| Early-only readout $(u,v)=(1/4,0)$ ($H=8, n=20{,}000$) | Confounded-pair RMSE $= 0.0555$ | Confounded $\beta+\theta/2$ and rare $E_H$ make it worse than constant baseline |
| Early + calibration $(u,v)=(1/8,1/8)$ ($H=8, n=20{,}000$) | Confounded-pair RMSE $= 0.0196$ | Remains near $0.02$ across $H\in\{6,\dots,10\}$ and decreases steadily with $n$ |
| Center parameter $(0.05, 0)$ (Fig. 3) | Early-only locally smaller RMSE | Minimum-norm tie-breaking along flat likelihood directions favors center; illustrates pointwise vs. uniform risk |
| Exact rational finite-instance verification (App. H & K.8) | Compressed $H=3\text{--}99$; exhaustive $H=3\text{--}55$; 38,464 full atoms ($H=3,4,5$) | All 20,800 fits pass first-order KKT checks; 416-fit subset matches independent SciPy solver |

### Key Findings
- **Decisive value of calibration under equal budgets**: Under an identical expected budget of $1/4$ readouts per trajectory with unknown sensor bias, reallocating half the budget to post-reset calibration—which carries zero information about the original seed bit—cuts the confounded-pair RMSE at $H=8, n=20{,}000$ from $0.0555$ to $0.0196$ and keeps error near $0.02$ across $H \in \{6,\dots,10\}$.
- **Sharp exponential separation along the same value direction**: In the common-operator pair, the marginal second moment for decoding the target continuation value is under $2660$, whereas the optimal history-conditioned second moment is pinned between $\frac{113}{256}+\frac{15}{256}4^{H-2}$ and $\frac{35}{64}+\frac{15}{256}4^{H-2}$, an additive gap of just $27/256$ independent of $H$.
- **Pointwise risk versus uniform minimax rates**: Under early-only readout, losing rare surviving trajectories $E_H$ creates flat directions in the joint likelihood; box constraints and minimum-norm tie-breaking can make RMSE non-monotone in $H$ or locally favorable at the center $(0.05, 0)$, even though uniform risk over the parameter box remains exponential in $H$.

## Highlights & Insights
- **Clean separation of state decodability and model distinguishability**: The paper distills why multi-step revealing fails under history-dependent logging into a single transparent mechanism—public controller memory can reveal pre-reset states after the reset has already erased the cross-model difference preserved by the target.
- **Pinpointing the gap in the value direction itself**: Rather than attributing hardness to value-irrelevant latent coordinates, Proposition 4 demonstrates an $O(1)$ versus $\Theta(4^{H-2})$ separation between marginal and history-conditioned decoding for the exact same scalar target continuation value under shared, known observation-only operators.
- **Blackwell-level early-read dominance (Lemma 3)**: With a single known channel and unit cost, reading at step 2 does not merely maximize Fisher information; it can simulate the complete trajectory distribution of any delayed causal readout rule via a parameter-independent Markov kernel, dominating delayed rules for every loss and decision rule.
- **Non-target data unlocking target evidence**: Post-reset calibration reads never observe the original bit, yet calibrating the shared sensor bias against the known reset distribution converts confounded early reads into a horizon-free estimator. This principle transfers directly to offline evaluation and active sensing under unknown measurement drift.

## Limitations & Future Work
- **Exponential size of the finite-dimensional certificate**: Although Proposition 5 characterizes feasibility and optimal cost $C_V^\star$ via a linear system and SOCP, both objects scale exponentially in $H$ due to history and future enumeration, and the condition is sufficient rather than necessary for tractable OPE.
- **Structural assumptions in the positive guarantee**: Theorem 2 assumes a finite candidate model class $\mathcal{M}$ with common state coordinates, known reward functions, a known logger, and a memoryless target policy; extending it to infinite/parametric function approximation, unknown logging policies, and history-dependent targets remains open.
- **Specialized readout and calibration protocol**: The matching budget laws in Section 6 are proved for the fixed four-action continuum with at most one read per trajectory, a single-gain additive-bias sensor, and known reset distributions; repeated reads of the same bit, multi-gain sensors, or unknown reset kernels would alter the information geometry.
- **No general-purpose practical estimator**: Beyond the synthetic sufficient-statistic MLE simulation in Appendix K.8, the paper focuses on statistical limits and does not propose a scalable practical OPE algorithm for general history-dependent POMDP benchmarks.

## Related Work & Insights
- **vs Zhang & Jiang (2025)**: They established polynomial filtered-MLE guarantees for multi-step revealing POMDP OPE under memoryless logging and left history-dependent logging open. This paper answers that open cell negatively under all of their Assumptions A, C, and D (including observation-only and state-prior-weighted variants) and shows that public-memory state lifting fails to restore bounded future-revealing coefficients.
- **vs Jajoo (2026)**: Concurrent work tackles the same open question with a two-state, three-action reset construction and exact two-model minimax risk. This paper additionally proves hardness with common, known observation-only marginal operators, provides a finite-class positive guarantee via history-conditioned value representations, and derives matching readout and sensor-calibration budget laws.
- **vs Future-Dependent Value Functions (Uehara et al., 2023; Zhang & Jiang, 2024)**: Prior work uses future-dependent value functions and history instruments to avoid full-state recovery. Theorem 2 strengthens this into cross-model common scalar representations calibrated at every history, achieving a finite-class MLE bound using only original-state history coverage and global second moments without supplying the representations to the estimator.
- **vs Hindsight Observability & Active Sensing (Lee et al., 2023; Guo et al., 2024; Nam et al., 2021)**: Earlier studies explored hindsight observations during training or costly observation in active learning. This work gives exact finite-sample budget laws balancing pre-overwrite target-evidence collection against post-reset nuisance-parameter (sensor bias) calibration.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Resolves a major open question in POMDP OPE with an exceptionally clean four-action overwrite-reveal mechanism and unites lower bounds, positive value-representation conditions, and readout/calibration laws.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Strong for a theory paper—combines rigorous analytic proofs with exact rational-arithmetic finite-horizon verification and 20,800 equal-budget simulation fits—though without general benchmark evaluations.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp intuition, tight organization, and thoroughly documented proofs and reproducibility checks across the main text and appendices.
- Value: ⭐⭐⭐⭐⭐ Clarifies a foundational boundary in offline RL and POMDP theory while offering an insightful information-theoretic view of pre-overwrite sensing and post-reset calibration.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Learning While Scheduling Jobs under Context-Dependent Service Rates: An Anytime Rate-Optimal Algorithm](learning_while_scheduling_jobs_under_context-dependent_service_rates_an_anytime_.md)
- [\[ICML 2025\] Demystifying the Paradox of Importance Sampling with an Estimated History-Dependent Behavior Policy in Off-Policy Evaluation](../../ICML2025/reinforcement_learning/demystifying_the_paradox_of_importance_sampling_with_an_estimated_history-depend.md)
- [\[AAAI 2026\] Beyond the Lower Bound: Bridging Regret Minimization and Best Arm Identification in Lexicographic Bandits](../../AAAI2026/reinforcement_learning/beyond_the_lower_bound_bridging_regret_minimization_and_best_arm_identification_.md)
- [\[ICLR 2027\] Factorization Regret mediates compositional generalization in latent space](factorization_regret_mediates_compositional_generalization_in_latent_space.md)
- [\[ICLR 2027\] Prior-Data Fitted Networks for In-Context Off-Policy Evaluation](prior-data_fitted_networks_for_in-context_off-policy_evaluation.md)

</div>

<!-- RELATED:END -->
