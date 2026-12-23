---
title: >-
  [Paper Note] Metropolis-Hastings Dominates Importance Resampling for Policy Composition
description: >-
  [ICLR 2027][Alignment & RLHF][Policy Composition] Proves that proposal-initialized independence Metropolis-Hastings dominates ordinary importance resampling at every finite rollout budget under every convex f-divergence for decoding-time policy composition.
tags:
  - ICLR 2027
  - Alignment & RLHF
  - Policy Composition
  - Metropolis-Hastings
  - Importance Resampling
date: 2026-12-19
content_hash: a4819ce11a5e97d4
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_alignment/metropolis-hastings_dominates_importance_resampling_for_policy_composition/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_alignment/metropolis-hastings_dominates_importance_resampling_for_policy_composition/) for clean math rendering, diagrams, and cross-venue search.

# Metropolis-Hastings Dominates Importance Resampling for Policy Composition

**Conference**: ICLR 2027  
**arXiv**: [2610.03480](https://arxiv.org/abs/2610.03480)  
**OpenReview**: [https://openreview.net/forum?id=d7pIOjGLTu](https://openreview.net/forum?id=d7pIOjGLTu)  
**Code**: [https://github.com/akurennoy/mh-policy-composition.git](https://github.com/akurennoy/mh-policy-composition.git)  
**Area**: Alignment & RLHF  
**Keywords**: Multi-objective alignment, Policy composition, Metropolis-Hastings, Importance resampling, Decoding-time sampling  
**Web**: [https://en.papernotes.org/ICLR2027/llm_alignment/metropolis-hastings_dominates_importance_resampling_for_policy_composition/](https://en.papernotes.org/ICLR2027/llm_alignment/metropolis-hastings_dominates_importance_resampling_for_policy_composition/)  

## TL;DR
To eliminate the local sampling bias of token-wise policy composition in multi-objective LLM alignment, this paper proves that proposal-initialized independence Metropolis-Hastings (MH) is at least as close to the sequence-level product target as ordinary sampling-importance-resampling (SIR) at every finite rollout budget $M$ under every convex $f$-divergence, backed by fitting-free consensus certificates and experiments across enumerable settings and Gemma-4-E2B-it on GSM8K, HH-RLHF, and MATH.

## Background & Motivation
Post-training large language models (LLMs) routinely requires balancing competing objectives such as helpfulness, harmlessness, factual accuracy, and brevity. Retraining a dedicated policy for each preference trade-off is prohibitively expensive, so decoding-time policy composition (e.g., MOD and MAHALO) has emerged as a flexible alternative that combines individually trained reward-specialized policies at inference time. Under a shared reference policy and common KL-regularization coefficient, the scalarized multi-objective optimum corresponds exactly to a weighted geometric average of the specialists' complete-response probabilities.

Sampling token by token from this sequence-level geometric average is generally intractable because each exact next-token conditional depends on the summed product mass of all exponentially many future continuations. Practical decoders therefore rely on local product decoding, multiplying and renormalizing next-token probabilities at every step. This local rule systematically overlooks downstream disagreement: even if all active policies agree completely on the current token, local decoding overweights branches where the specialists later diverge, introducing global sampling bias even when the component policies are exact optima.

Because the product of stepwise local normalizers equals the unnormalized importance weight between the global sequence target and the local proposal, post-generation correction can be performed over $M$ batched local rollouts with no separate reward model and no extra forward passes. Two natural selectors use this identical information: ordinary sampling-importance-resampling (SIR) and independence Metropolis-Hastings (MH). Yet their exact finite-budget relationship remained unresolved. By representing random-order independence MH as a priority-sampling rule and coupling it with SIR's exponential race, **the core idea is to prove that proposal-initialized MH dominates ordinary SIR at every finite budget $M$ under every convex $f$-divergence, while providing fitting-free certificates for consensus gains and characterizing sampling error across near-agreement and long-response regimes.**

## Method

### Overall Architecture
Given a prompt $x$, $m$ autoregressive policies sharing a vocabulary and support tree, and simplex weights $w$, the inference pipeline proceeds in two lightweight stages. First, local product decoding generates $M$ independent candidate responses in parallel while accumulating the log local normalizers at every token step to obtain each candidate's exact importance log weight. Second, independence MH processes the $M$ candidates sequentially using $O(M)$ scalar accept/reject operations without any additional model evaluation. Around this sampler, the paper develops a finite-budget dominance proof via priority coupling, fitting-free certificates for objective improvement and MH-vs-SIR KL advantage, and two asymptotic error analyses.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Prompt x + Specialists + Weights w"] --> B["Local Product Decoding & Weight Recording<br/>Batch M rollouts and sum log z"]
    B --> C["Independence-MH Sequence Correction<br/>M-1 accept/reject steps via weight ratios"]
    B --> D["Finite-Budget Dominance via Priority Coupling<br/>Order MH over SIR under all convex f-divergences"]
    B --> E["Fitting-Free Gain & KL Gap Certificates<br/>Confidence bounds from recorded weights alone"]
    C --> F["Debiased Composed Response"]
```

### Key Designs

**1. Local Product Decoding & Weight Recording: exact importance weights at zero extra forward cost**

At each prefix $h_t$, local product decoding computes the weighted geometric mean of active policies' next-token probabilities and divides by the local normalizer $z_{w,t}(h_t)$, yielding the proposal distribution $q_w(y \mid x)$. Local decoding diverges from the sequence-level target $\widehat{p}_w(y \mid x) \propto \prod_i \pi_i(y \mid x)^{w_i}$ precisely because each step drops the continuation product mass over future suffixes.

The local-normalizer identity recovers this exact discrepancy without extra model calls: multiplying the stepwise normalizers along a response gives $\rho_w(y \mid x) = \prod_{t=1}^T z_{w,t}(h_t)$, which satisfies

$$\widehat{p}_w(y \mid x) = \frac{q_w(y \mid x)\,\rho_w(y \mid x)}{Z_w(x)}, \qquad Z_w(x) = \mathbb{E}_{q_w}[\rho_w].$$

Information-theoretically, $-\log z_{w,t}(h)$ equals the weighted sum of KL divergences from the local decoder to each component policy at that step, so $-\log \rho_w$ measures accumulated policy disagreement along the entire response. In logit space, $\log z_w(h)$ is computed directly as the log-sum-exp of weighted logits minus the weighted sum of component log-sum-exps, allowing $\ell_{\rho,w} = \log \rho_w$ to be logged on the fly during standard batched decoding.

**2. Independence-MH Sequence Correction: $O(M)$ scalar selection toward the sequence product**

Given $M$ iid candidates $\widehat{y}_1, \ldots, \widehat{y}_M \sim q_w(\cdot \mid x)$ and their recorded log weights, Algorithm 1 initializes the chain at $\widehat{y}_1$ and sequentially evaluates the remaining $M-1$ proposals, accepting $\widehat{y}_j$ with probability $\min\{1, \rho_w(\widehat{y}_j \mid x)/\rho_w(y \mid x)\}$. The intractable global normalizer $Z_w(x)$ cancels in the ratio, reducing selection to $M-1$ log-uniform comparisons.

Unlike greedy weight maximization (which can land farther from the target than uncorrected local decoding), independence MH always accepts lower-disagreement rollouts while still accepting lower-weight proposals with positive probability, ensuring geometric convergence in total variation (TV) to $\widehat{p}_w$ on finite support. Because all $M$ candidates are generated independently in a single batch, MH avoids the mid-generation synchronization overhead required by sequential Monte Carlo (SMC).

**3. Finite-Budget Dominance via Priority Coupling: MH beats SIR for every $M$ and every convex $f$-divergence**

Prior analyses largely studied asymptotic bias rates or worst-start convergence, leaving open which sampler is closer to the target at practical small budgets such as $M=3, 5, 9$. The paper's central theoretical contribution is a priority-sampling representation (Lemma 2): drawing independent keys $U_j \sim \mathrm{Uniform}(0,1)$ and selecting the candidate maximizing $\rho(Y_j)/U_j$ produces the exact same marginal output law $H_M$ as proposal-initialized independence MH with $M$ rollouts.

Coupling this priority rule (minimizing $U_j/\rho_j$) with ordinary SIR (equivalent to minimizing $E_j/\rho_j$ for exponential variables $E_j = -\log(1-U_j)$) on the same uniform draws exposes a clean pathwise ordering: because $u \mapsto -\log(1-u)/u$ is strictly increasing on $(0,1)$, whenever the two rules select different candidates, MH strictly selects the larger importance weight. Combining this stochastic dominance with the fact that MH's density ratio $H_M(y)/p(y)$ is nonincreasing in the weight and applying convexity via supporting lines yields Theorem 1: for every $M \ge 1$ and every convex $f$-divergence $D_f$ (including forward KL, reverse KL, TV, and $\chi^2$),

$$D_f(H_M \| p) \le D_f(S_M \| p),$$

with strict inequality for $M \ge 2$ and $p \ne q$ whenever $f$ is strictly convex or $D_f$ is TV. The theorem holds for any finite-space positive proposal and weight function, including reward-tilted targets where SIR corresponds to soft best-of-$M$.

**4. Fitting-Free Gain & KL Gap Certificates: certifying improvement without estimating $Z_w$**

On full-vocabulary LLM responses, neither $Z_w$ nor marginal output probabilities can be enumerated. The paper formalizes a consensus objective $\widetilde{J}_x(\mu) = -\sum_i w_i \mathrm{KL}(\mu \| \pi_i) = \log Z_w - \mathrm{KL}(\mu \| \widehat{p}_w)$, showing that reducing forward KL is equivalent to improving consensus agreement for any supplied policies; when the specialists are exact optima of KL-regularized objectives sharing $\pi_{\mathrm{ref}}$ and $\beta$, this improvement translates with factor $\beta$ to the scalarized external reward objective.

From the recorded rollout weights alone, Proposition 1 defines the weight gap $G_M = \log\left(\frac{1}{M}\sum_{j=1}^M \rho(Y_j)\right) - \frac{1}{M}\sum_{j=1}^M \log \rho(Y_j)$ and proves that $J(H_M) - J(q) \ge \lambda \mathbb{E}_{q^M}[G_M] \ge 0$ with nonnegative, nonincreasing marginal gains as $M$ grows. Corollary 1 further establishes two-sided bounds on MH's KL advantage over SIR, $\mathrm{KL}(S_M \| H_M) \le \Delta_M \le a_M - \mathrm{KL}(H_M \| S_M)$ where $a_M = \mathbb{E}_{H_M}\log\rho - \mathbb{E}_{S_M}\log\rho$. Pairing pilot quantile thresholds with Pinsker's inequality turns these into joint 95% confidence intervals on $\Delta_M$ directly from logged weights without density estimation.

**5. Dual Asymptotic Regimes: higher-order decay near agreement and coverage limits on long responses**

To map where MH's advantage is largest and where independent selection hits a wall, the paper analyzes two asymptotic limits. In the nearby-policy regime (Theorem 2), where specialists are $\delta$-perturbed from a shared policy $\pi_0$ as $\delta \to 0$, local decoding incurs $O(\delta^4)$ forward KL error and ordinary SIR only reduces the leading constant to $\frac{C_1}{M^2}\delta^4$, whereas independence MH improves the asymptotic order itself to $C_M \delta^{4M}$, which is uniformly optimal among selectors observing only $M$ iid candidates and their weights.

In the long-response / large-fluctuation regime (Theorem 3), when the normalized log likelihood ratio $(\log[p_N(Y_N)/q_N(Y_N)] - d_N)/s_N$ under $p_N$ converges in distribution to $W$ with CDF $\Psi$ ($s_N \to \infty$) and budgets scale as $(\log M_N - d_N)/s_N \to b$, even an oracle selector with full knowledge of $p_N$ and $q_N$ cannot beat the limiting TV error $1 - \Psi(b)$ when restricted to $M_N$ iid draws from $q_N$. Both MH and SIR attain this asymptotic lower bound, showing that under severe accumulated disagreement, proposal coverage rather than selection rule becomes the shared bottleneck.

### A Worked Example
Example 1 illustrates local bias and MH correction on a 2-token response tree with two equally weighted policies. Both policies assign identical first-token probabilities $3/8$ to $j=0$ and $5/8$ to $j=1$. After $j=0$, both are uniform $(0.5, 0.5)$ over $s \in \{-1, +1\}$; after $j=1$, they disagree strongly with $(0.9, 0.1)$ and $(0.1, 0.9)$. Local product decoding ignores future disagreement and preserves the first-token split $5/8$ for the disagreement branch, yielding $q_w(0,s)=3/16$ and $q_w(1,s)=5/16$. However, the continuation product mass is $F(0)=1$ on the agreement branch versus $F(1) = 2\sqrt{0.09} = 0.6$ on the disagreement branch, so the true sequence product is uniform $1/4$ over all four responses (branch mass $1/2$ each). Recording $\rho_w(0,s)=1$ and $\rho_w(1,s)=0.6$, independence MH accepts every move from disagreement to agreement with probability $1$ and the reverse with probability $0.6$; a single MH update ($M=2$) already shifts the disagreement branch mass from $5/8$ down to $17/32$, moving faster toward $1/2$ than SIR at the same budget.

## Key Experimental Results

### Main Results
Empirical evaluation spans enumerable autoregressive trees (exact KL and TV), restricted continuation trees (top-8 tokens, horizon 4) of Gemma-4-E2B-it DPO specialists on 50 GSM8K questions, and full-vocabulary, untruncated generation (FP32 inference, FP64 probability accumulation) on 1,319 GSM8K test problems (accuracy + brevity) and 1,319 held-out HH-RLHF conversations (helpfulness + harmlessness), totaling 538,152 responses per task.

The table below summarizes full-response GSM8K performance at equal weights ($w_1 = 0.5$) alongside the joint 95% confidence bounds on MH's mean KL advantage over SIR across GSM8K and HH-RLHF (Tables 1 and 6):

| Budget $M$ | Total Tokens | Method | GSM8K Acc (%) | Response Length (tokens) | GSM8K MH-over-SIR KL [95% CI] (nats) | HH-RLHF MH-over-SIR KL [95% CI] (nats) |
|---|---|---|---|---|---|---|
| 1 | 291.6 | Local decoder ($q_w$) | 88.88 | 291.6 | -- | -- |
| 2 | 583.5 | MH / SIR | 89.83 / 89.74 | 277.5 / 277.9 | [0.00013, 0.0630] | [0.00034, 0.0451] |
| 3 | 874.0 | MH / SIR | 90.09 / 90.03 | 272.3 / 272.8 | [0.00062, 0.0922] | [0.00070, 0.0585] |
| 5 | 1456.7 | MH / SIR | 90.16 / 90.13 | 268.2 / 268.7 | [0.00154, 0.1212] | [0.00079, 0.0654] |
| 9 | 2624.2 | MH / SIR | 90.09 / 90.18 | 265.4 / 266.1 | [0.00159, 0.1370] | [0.00049, 0.0650] |
| 17 | 4955.8 | MH / SIR | 90.15 / 90.17 | 263.5 / 263.9 | [0.00079, 0.1412] | [0.00018, 0.0590] |
| 17 | 4955.8 | Majority vote | 91.31 | 286.6 | -- | -- |

On GSM8K, both corrections simultaneously improve accuracy and shorten outputs over local decoding across all weights: at $M=3$, MH gains 0.8--1.2 pp accuracy while cutting 11--26 tokens; at $M=17$, gains reach 1.1--1.3 pp and 16--42 fewer tokens, with simultaneous 95% consensus lower bounds of 0.742, 1.644, and 1.330 nats for $w_1 \in \{0.25, 0.5, 0.75\}$. On a single H200, batching $M=3$ candidates adds only 16--20% mean latency over $M=1$ (29--35% at $M=9$). On HH-RLHF, simultaneous 95% consensus lower bounds at $M=17$ are 0.063, 0.280, and 0.158 nats; relative to local decoding, MH lowers proxy helpfulness by 0.077--0.114 logits and raises proxy harmlessness by 0.042--0.090 logits.

### Ablation Study
To compare exact distributional fidelity against structured samplers at a matched budget of 9 full-sequence conditional-policy evaluations (8 batches of $10^6$ runs per method), the authors benchmark enumerable base, peaky, and long configurations (Table 4):

| Config / Sampler | Base Binned TV ($\times 10^{-3}$) | Peaky Binned TV ($\times 10^{-3}$) | Long Binned TV ($\times 10^{-3}$) | Note |
|---|---|---|---|---|
| Local decoder $q_w$ (1 rollout) | 237.765 +/- 0.509 | 515.610 +/- 0.438 | 302.427 +/- 0.483 | Uncorrected baseline with substantial local bias |
| Independence MH ($M=9$) | **2.506 +/- 0.254** | **37.762 +/- 0.234** | **7.596 +/- 0.217** | Beats SIR on all 23 instances; beats all structured methods on 17/23 |
| Ordinary SIR ($M=9$) | 30.097 +/- 0.662 | 86.999 +/- 0.639 | 42.918 +/- 0.450 | Consistently larger TV error than MH at matched budget |
| SMC, adaptive resampling | 30.064 +/- 0.435 | 73.574 +/- 0.481 | 43.051 +/- 0.349 | Wins clearly on only 1 peaky instance with high coverage gap |
| SMC, resampling every step | 52.170 +/- 0.214 | 106.350 +/- 0.501 | 68.462 +/- 0.512 | Frequent resampling causes particle degeneracy |
| Same-space replica exchange | 14.634 +/- 0.438 | 109.666 +/- 0.441 | 33.324 +/- 0.480 | Splits budget across tempered replicas; weak on peaky |
| Length-space replica exchange | 10.027 +/- 0.607 | 116.224 +/- 0.608 | 53.493 +/- 0.530 | Prefix initialization consumes conditional-evaluation budget |
| $\text{max-}\ell_{\rho,w}\text{-of-}9$ | 472.451 +/- 0.281 | 215.438 +/- 0.708 | 412.216 +/- 0.333 | Greedy max-weight selection is worse than $q_w$ on Base/Long |

On the 50-question GSM8K continuation trees (top-8, horizon 4) at midpoint contexts with $w_1=0.5$, local decoding has mean KL $1.31 \times 10^{-3}$ nats: MH with $M=2$ removes 96.8% of this divergence versus 76.0% for SIR, and MH at $M=3$ already achieves lower mean KL than SIR at $M=9$. In the parameterized repeated-module family, reaching TV $\le 0.01$ requires 2--5x more candidates for SIR than MH (median 4.1x).

### Key Findings
- **First update delivers the lion's share of error reduction**: Across all five enumerable regimes, a single MH update ($M=2$) removes roughly 70%--95% of initial mean KL (95.0% flat, 94.4% short, 85.9% base, 77.6% long, 70.0% peaky), empirically confirming the diminishing-returns property of Proposition 1.
- **Distributional gains versus downstream task metrics**: All 30 joint 95% intervals for MH's KL advantage over SIR on complete GSM8K and HH-RLHF responses are strictly positive (reducing absolute error on the 75th-percentile weight event by 1.2--4.1 pp), yet GSM8K accuracy differs by at most 0.14 pp. Pool diagnostics reveal that 79--94% of sampled pools are all-correct or all-incorrect, leaving no room for reselection to change accuracy; on 100 reserved MATH problems (mean length ~1,200 tokens), where weights correlate strongly with brevity (rank correlation 0.60--0.66), MH achieves a statistically significant gain on the preregistered accuracy-brevity score ($+0.305 \times 10^{-2}$, 95% CI $[0.227, 0.388]$), driven mostly by ~6-token shorter responses.
- **Log-weight spread, not length alone, drives candidate requirements**: Holding log-weight standard deviation fixed at $\sigma \approx 1.02$ while scaling length from 32 to 512 keeps MH's minimum budget for TV $\le 0.01$ steady at 21--25 (SIR at 94--106), whereas once $\sigma \ge 1.5$ neither method reaches 0.01 within 129 candidates and both sit near the coverage lower bound $t_M$. Reordering tokens to delay informative weights worsens adaptive SMC's TV from 0.111 to 0.209 while leaving MH unchanged at 0.158.
- **Direct validation on reward-tilted targets**: Switching the target on the HH-RLHF pools to a reward tilt $q_w e^{R_w/\tau}$ (where SIR is soft best-of-$M$), MH outperforms SIR across all 27 settings ($\tau \in \{0.25, 1, 4\}$), delivering 15%--35% larger reward gains over local decoding than SIR at $\tau=1$.

## Highlights & Insights
- **Priority-sampling coupling is remarkably clean and general**: Mapping proposal-initialized independence MH to priority selection $\arg\max_j \rho(Y_j)/U_j$ and coupling it with SIR's exponential race via the monotonicity of $-\log(1-u)/u$ proves universal convex $f$-divergence dominance in a few elementary steps. Because the result requires only positive weights on a finite space, it transfers directly to soft best-of-$N$ inference scaling and enables exact cross-batch merging by retaining only each batch's winner and priority key $r/U$.
- **Fitting-free certification without partition function estimation**: Combining the Jensen weight gap $G_M$ with pilot-threshold event probabilities and Pinsker's inequality provides statistically rigorous confidence bounds on both consensus gains and cross-sampler KL gaps using only logged scalar weights, offering a reusable evaluation template for intractable generative targets.
- **Clear separation between consensus fidelity and raw unregularized reward**: Both theory and HH-RLHF experiments demonstrate that sampling more faithfully from the policy product guarantees gains in the consensus (or KL-regularized) objective, not necessarily in raw reward scores, preventing a common conceptual pitfall in multi-objective alignment evaluation.

## Limitations & Future Work
- **Sensitivity to decoding truncation**: The local-normalizer identity requires shared support across active policies and breaks if top-$k$ or nucleus truncation is applied solely to the combined proposal. Practical deployment with truncation must mask and renormalize each component policy individually, which alters the underlying composed target.
- **Exponential coverage bottleneck under severe disagreement**: Theorem 3 establishes that when long responses accumulate large log-weight variance, any independent-proposal selector faces an exponential budget requirement, causing MH and SIR to stall together near the coverage floor; overcoming this regime requires structured prefix-resampling methods such as twisted SMC or stronger proposals.
- **Narrow LLM model coverage and modest task-level separation**: Full-response LLM experiments evaluate only a single 2B model family (Gemma-4-E2B-it) and two specialist pairs, where pool homogeneity keeps downstream accuracy differences between MH and SIR minimal. Testing larger models, higher-disagreement specialist combinations, and stronger reward tilts remains an important next step.

## Related Work & Insights
- **vs MOD (Shi et al., 2024) / MAHALO (Shen et al., 2026)**: MOD formulates multi-objective KL-regularized alignment as a sequence product but relies on local greedy or beam decoding, while MAHALO combines specialist heads via weighted logits with process-reward selection. This work exposes the global bias of local product decoding and proves that zero-overhead independence MH dominates same-budget SIR for correcting it.
- **vs SMC Steering (Lew et al., 2023; Chan et al., 2026) / Replica Exchange (He et al., 2026)**: SMC and length-space replica exchange resample partial sequences mid-generation to tackle long-horizon disagreement, but require inter-particle synchronization and suffer when disagreement appears late. At matched conditional-evaluation budgets, embarrassingly parallel MH achieves lower TV on most enumerable instances and is invariant to when disagreement occurs.
- **vs Prior MH-vs-SIR Theory (Deligiannidis et al., 2024; Yang & Liu, 2023)**: Earlier analyses compare asymptotic bias rates or worst-start TV convergence of independence and multiple-try MH, whereas this paper establishes exact finite-budget ordering of marginal output laws across every convex $f$-divergence, complemented by the $O(\delta^{4M})$ near-agreement separation and long-response critical-budget limit.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ The priority-sampling coupling proving finite-budget dominance of independence MH over SIR across all convex $f$-divergences is sharp, elementary, and broadly applicable.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Rigorous progression from exact enumerable instances and LLM continuation trees to full-vocabulary GSM8K/HH-RLHF/MATH runs and H200 profiling, though full LLM tests cover only one 2B model family.
- Writing Quality: ⭐⭐⭐⭐⭐ Tight proofs, clear counterexample, and refreshingly transparent boundaries between distributional fidelity, consensus objectives, and raw rewards.
- Value: ⭐⭐⭐⭐☆ Establishes a decisive default—use independence MH instead of SIR at matched rollout budgets—for decoding-time policy composition and soft best-of-$N$ sampling.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Weak-to-Strong On-Policy Distillation](weak-to-strong_on-policy_distillation.md)
- [\[ICLR 2027\] Efficient Best-of-N Policy Evaluation for Inference-Time Alignment](efficient_best-of-n_policy_evaluation_for_inference-time_alignment.md)
- [\[AAAI 2026\] Importance-Aware Data Selection for Efficient LLM Instruction Tuning](../../AAAI2026/llm_alignment/importance-aware_data_selection_for_efficient_llm_instruction_tuning.md)
- [\[ICLR 2026\] Token-Importance Guided Direct Preference Optimization (TI-DPO)](../../ICLR2026/llm_alignment/token-importance_guided_direct_preference_optimization.md)
- [\[NeurIPS 2026\] When Policy Entropy Constraint Fails: Preserving Diversity in Flow-based RLHF via Perceptual Entropy](../../NeurIPS2026/llm_alignment/when_policy_entropy_constraint_fails_preserving_diversity_in_flow-based_rlhf_via.md)

</div>

<!-- RELATED:END -->
