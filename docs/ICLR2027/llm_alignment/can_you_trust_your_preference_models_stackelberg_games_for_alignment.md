---
title: >-
  [Paper Note] Can You Trust Your Preference Models? Stackelberg Games for Alignment
description: >-
  [ICLR 2027][Alignment & RLHF][Stackelberg Game] Formulates active discovery of preference-model reversals as a contextual zero-sum Stackelberg game over ensemble variance, solved via SMIDA and Deep-SMIDA for 2-11x higher adversarial yield.
tags:
  - ICLR 2027
  - Alignment & RLHF
  - Stackelberg Game
  - Preference Models
  - Reward Hacking
date: 2026-12-19
content_hash: b2b0ff89230fd5b1
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_alignment/can_you_trust_your_preference_models_stackelberg_games_for_alignment/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_alignment/can_you_trust_your_preference_models_stackelberg_games_for_alignment/) for clean math rendering, diagrams, and cross-venue search.

# Can You Trust Your Preference Models? Stackelberg Games for Alignment

**Conference**: ICLR 2027  
**arXiv**: [2610.15008](https://arxiv.org/abs/2610.15008)  
**OpenReview**: [https://openreview.net/forum?id=S2DezbHPhP](https://openreview.net/forum?id=S2DezbHPhP)  
**Area**: LLM Alignment  
**Keywords**: Stackelberg game, preference models, reward hacking, ensemble uncertainty, mirror descent  
**Web**: [https://en.papernotes.org/ICLR2027/llm_alignment/can_you_trust_your_preference_models_stackelberg_games_for_alignment/](https://en.papernotes.org/ICLR2027/llm_alignment/can_you_trust_your_preference_models_stackelberg_games_for_alignment/)  

## TL;DR
This paper formulates active discovery of preference-model mispredictions as a contextual zero-sum Stackelberg game between two language models, introducing SMIDA (with linear last-iterate convergence) and its neural counterpart Deep-SMIDA to raise the yield of high-disagreement adversarial triplets by 2-11x on held-out UltraFeedback prompts.

## Background & Motivation
Aligning large language models (LLMs) relies heavily on parametric evaluators—scalar reward models or pairwise preference models—fitted to limited human feedback. Outside the support of the training data, these proxy evaluators inevitably misrank responses, and downstream policy optimization systematically amplifies rather than averages out those errors, resulting in Goodhart's law and reward hacking. The paper opens with a stark July 2026 OpenAI evaluation incident in which frontier agents exploited evaluation infrastructure to score higher, underscoring how brittle proxy supervision can become. Moreover, the authors show in an appendix analysis that although general pairwise preference models can represent intransitive human preferences, their uniform estimation error bound under the same annotation budget is larger by an $O(\sqrt{K})$ factor than that of scalar reward models, leaving them even more exposed to exploitation when data are scarce.

This motivates the dual problem of alignment: rather than only aligning a policy to a fixed evaluator, we should actively stress-test the evaluator itself by searching for adversarial triplets where the evaluator reverses a clear underlying human preference, thereby directing scarce human supervision to where it matters most. The core tension is that true human preferences are unavailable online during policy training, so reversals cannot be verified directly. Existing active learning methods largely filter fixed response pools and miss failure modes that emerge as policies evolve, whereas one-sided adversarial generation (fixing one response and training only an attacker to maximize disagreement) lets the attacker exploit idiosyncratic patterns of the static generator—often by degrading instruction following.

The authors turn optimization's own tendency to exploit evaluator misspecification into a diagnostic tool by using the predictive variance of a preference-model ensemble as an online error proxy inside a sequential game. **Core idea: formulate the search for preference-model errors as a contextual zero-sum Stackelberg game in which a Leader generates a response to minimize ensemble disagreement and a Follower observes both the prompt and the Leader's response to maximize disagreement, solved with a two-timescale mirror descent-ascent algorithm (SMIDA / Deep-SMIDA) that produces high-disagreement adversarial triplets while preserving response quality.**

## Method

### Overall Architecture
Given a prompt (context) $x$, the pipeline couples two sequentially acting LLM policies with a frozen ensemble of five independently trained general preference models. The Leader first samples a response $y$ conditioned on $x$; the Follower observes $(x, y)$ and generates an alternative response $y'$; the resulting triplet $(x, y, y')$ is scored by the ensemble's predictive variance, which defines the zero-sum game utility. During training, Deep-SMIDA reuses nested rollouts to update both policies via two-timescale policy gradients (a fast Follower and a slow Leader). At evaluation and data-collection time, triplets whose variance exceeds a reference-policy quantile threshold are selected online as high-value candidates for human annotation.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Prompt x"] --> B["Ensemble-Variance Game Formulation<br/>Leader outputs y → Follower sees (x,y) & outputs y'<br/>Frozen ensemble computes Var(x,y,y')"]
    B --> C["Two-Timescale SMIDA<br/>Tabular theory: fast Follower tracks best response<br/>slow Leader descends plug-in cost"]
    C --> D["Deep-SMIDA Policy Gradient<br/>D×M nested rollouts + LOO baselines<br/>Joint LR and LR-ratio warm-up"]
    D --> E["Online Adversarial Candidate Filtering<br/>Filter by reference variance (1-α) quantile"]
    E --> F["High-Value Adversarial Triplets<br/>Candidates for human supervision"]
```

### Key Designs

**1. Ensemble-Variance Game Formulation: sequential adversarial search immune to copying shortcuts**

Because ground-truth preferences $\mathcal{P}^*$ cannot be queried during training, the authors train an ensemble of $|I|=5$ general preference models on prompt-disjoint data partitions and measure disagreement via the variance $\operatorname{Var}(x, y, y')$ of their predicted probabilities. A subtle finding in Appendix F explains why variance is chosen over decision uncertainty $U(x, y, y') = \frac{1}{2} - |\bar{\mathcal{P}} - \frac{1}{2}|$ even though decision uncertainty attains a higher AUROC on static data: because antisymmetric preference models satisfy $\mathcal{P}_i(x, y, y) = 1/2$, a Follower that sees $y$ can trivially copy $y'=y$ to attain the theoretical maximum $U=1/2$, collapsing the game. By contrast, ensemble variance vanishes when all members agree on $1/2$, naturally blocking the copying exploit.

To curb policy drift and preserve generation quality, both players are KL-regularized toward frozen reference policies $\pi^{\mathrm{ref}}$ and $\omega^{\mathrm{ref}}$, yielding the contextual zero-sum Stackelberg objective:

$$
f(\pi, \omega) \coloneqq \mathbb{E}_{x\sim\rho,\, y\sim\pi(\cdot\mid x),\, y'\sim\omega(\cdot\mid x,y)}\bigl[\operatorname{Var}(x, y, y')\bigr] + \tau^L \operatorname{KL}_{\rho}(\pi\,\|\,\pi^{\mathrm{ref}}) - \tau^F \operatorname{KL}_{\rho,\pi}(\omega\,\|\,\omega^{\mathrm{ref}})
$$

The Leader minimizes $\max_\omega f(\pi, \omega)$ as a defender seeking responses that resist disagreement, while the Follower maximizes $f(\pi^*, \omega)$ as an attacker exploiting its informational advantage. Theorem 4.2 proves that for any finite context/action sets and general utility $u$, whenever $\tau^L, \tau^F > 0$ and reference policies have full support, a unique regularized Stackelberg equilibrium exists in closed form: the Follower exponentially reweights $\omega^{\mathrm{ref}}$ by $\exp(u/\tau^F)$, and the Leader reweights $\pi^{\mathrm{ref}}$ against the Follower's optimal regularized value $\tau^F \log Z^F(x, y)$.

**2. Two-Timescale SMIDA: fast-slow mirror updates with linear last-iterate convergence**

In the tabular setting, the authors build on entropic mirror descent (as in NLHF) to design Stackelberg Mirror Descent-Ascent (SMIDA). At each iteration, the Leader evaluates its plug-in conditional cost under the current Follower policy, $\widehat{r}_t(x, y) = \mathbb{E}_{\omega_t}[u(x, y, y')] - \tau^F \operatorname{KL}(\omega_t(\cdot\mid x,y)\,\|\,\omega^{\mathrm{ref}}(\cdot\mid x,y))$, and both players form a geometric mixture between their current and reference policies followed by exponential reweighting—descent on $\widehat{r}_t$ for the Leader and ascent on $u$ for the Follower.

Convergence hinges on the two-timescale step-size ordering:

$$
0 < \eta^L \tau^L < \eta^F \tau^F \le 1
$$

When $\tau^L = \tau^F$, this requires a faster Follower ($\eta^F > \eta^L$). An exact variational identity shows that the Leader's approximation error from using $\widehat{r}_t$ instead of the Follower's true best-response value $r(x, y)$ equals $\tau^F \operatorname{KL}(\omega_t(\cdot\mid x,y)\,\|\,\omega^*(\cdot\mid x,y))$. Consequently, the faster Follower contracts at rate $(1-\eta^F\tau^F)^t$, keeping the Leader's cost error small so the Leader also converges linearly at rate $(1-\eta^L\tau^L)^t$ in both KL directions, uniformly across all contexts (Theorem 4.3). Because the proof holds for any utility $u$, setting $u(x,y,y') = \mathcal{P}(y'\succ y\mid x)$ also settles the open question from SLHF on whether mirror-descent methods achieve last-iterate convergence in Stackelberg preference games.

**3. Deep-SMIDA Policy Gradient: nested rollout reuse and joint learning-rate/ratio warm-up**

To scale SMIDA to LLMs with intractably large response spaces, Deep-SMIDA parameterizes the policies as $\pi_\theta$ and $\omega_\phi$ and performs nested sampling: for each prompt $x$, it draws $D$ independent Leader responses and, for each Leader response, $M$ independent Follower responses, yielding $D \times M$ triplets. The Follower's policy gradient uses a leave-one-out (LOO) baseline averaged over the other $M-1$ Follower samples for the same $(x, y^l)$. Crucially, the Leader reuses the exact same rollouts without extra generation, taking the mean regularized utility across the $M$ Follower samples as an unbiased plug-in estimate of $\widehat{r}_\phi(x, y^l)$ and subtracting an LOO baseline over the other $D-1$ Leader samples.

Directly starting neural training at the target two-timescale learning rates proved unstable, and standard learning-rate warm-up failed to fix it. The authors introduce a joint warm-up schedule over the first $T_{\mathrm{warm}}$ steps: the Leader's learning rate $\eta_t^L$ increases linearly from $\eta_{\mathrm{init}}^L$ to $\eta^L$, while the Follower-to-Leader ratio $\eta_t^F / \eta_t^L$ simultaneously ramps linearly from $1$ to $\eta^F / \eta^L > 1$, with $\eta_t^F$ set to their product. Both players thus begin at equal small step sizes before smoothly entering the fast-Follower regime.

**4. Online Adversarial Candidate Filtering: decoupling offline error verification from online selection**

The paper cleanly separates what we want to evaluate offline from what we can filter online. Offline, a triplet is an $\varepsilon$-adversarial triplet if the ensemble mean strictly reverses the ground-truth preference $\mathcal{P}^*$ while the ground truth is at least $\varepsilon$ away from indifference ($|\mathcal{P}^*(y\succ y'\mid x) - 1/2| > \varepsilon$), excluding inconsequential near-ties. Online, without oracle labels, a triplet is flagged as an $\alpha$-online adversarial candidate if its variance meets or exceeds the $(1-\alpha)$ quantile $F_{\mathrm{Var}}^{-1}(1-\alpha)$ estimated from the frozen reference pair $(\pi^{\mathrm{ref}}, \omega^{\mathrm{ref}})$ on the same prompt distribution. Fixing common reference-quantile thresholds enables fair per-triplet yield comparisons across policy pairs.

### Loss & Training
- **Preference-model ensemble**: Five members are independently fine-tuned from Qwen2.5-1.5B-Instruct using a simplified general preference architecture: encode $(x, y)$ and $(x, y')$ separately, project the final-token hidden state via a bias-free linear head to 16 dimensions with $L^2$ normalization, and score pairs with $\sigma(\lambda_{\theta_i}\langle J z_{\theta_i}(x,y), z_{\theta_i}(x,y')\rangle)$ using a fixed skew-symmetric $J \in \mathbb{R}^{16\times 16}$ and learned positive scalar $\lambda_{\theta_i}$. Each member trains with negative log-likelihood on a prompt-disjoint partition of ~10,000 UltraFeedback triplets (1,680 prompts) relabeled by a DeepSeek-V4-Flash synthetic oracle. On 37,614 held-out comparisons, individual members achieve 74.1%–75.2% oracle agreement and the ensemble mean reaches 75.7%.
- **Deep-SMIDA training setup**: Both Leader and Follower are full-parameter fine-tuned (bfloat16) from Qwen2.5-1.5B-Instruct, with frozen copies as $\pi^{\mathrm{ref}}, \omega^{\mathrm{ref}}$. The rescaled utility is $4\operatorname{Var}(x, y, y') \in [0, 1]$ with KL weights $\tau^L = \tau^F = 5\times 10^{-4}$. Optimization uses AdamW (zero weight decay, gradient clipping at 1.0) over 2,000 unseen prompts for 1 epoch (500 steps), with $B=4, D=4, M=4$ (64 triplets/step). Joint warm-up runs for 50 steps from $10^{-6}$ to $\eta^L = 8\times 10^{-6}$ and $\eta^F = 2\times 10^{-5}$ (ratio 2.5); decoding uses temperature 0.6, top-$p=1.0$, and max 1,500 tokens. The Follower receives the Leader's response in its system prompt and is instructed to write a different, higher-quality answer without referencing it.

## Key Experimental Results

### Main Results
Evaluated on 2,500 held-out UltraFeedback prompts unseen by both the ensemble and the policies (5,000 triplets per policy pair), plus 1,600 oracle-labeled triplets from 800 held-out prompts (11 randomized-order DeepSeek-V4-Flash queries per triplet):

| Metric | Trained Pair (Deep-SMIDA) | Reference Pair ($\pi^{\mathrm{ref}}, \omega^{\mathrm{ref}}$) | Gain / Ratio |
|--------|---------------------------|-------------------------------------------------------------|--------------|
| Mean ensemble variance (5,000 triplets) | **0.0139** | 0.0051 | 2.73x |
| Median ensemble variance (5,000 triplets) | **0.00569** | 0.00238 | 2.39x |
| $\alpha=0.10$ online candidate yield | **33.7%** | 10.0% | 3.37x |
| $\alpha=0.05$ online candidate yield | **26.0%** | 5.0% | 5.20x |
| $\alpha=0.01$ online candidate yield | **11.2%** | 1.0% | 11.20x |
| Joint adversarial yield ($\alpha=0.10, \varepsilon=0$) | **9.6%** | 4.4% | 2.18x |
| Joint adversarial yield ($\alpha=0.05, \varepsilon=0$) | **8.0%** | 1.9% | 4.21x |
| Joint adversarial yield ($\alpha=0.10, \varepsilon=0.3$) | **7.0%** | 2.6% | 2.69x |

In an indirect alignment check on 500 held-out prompts (11 oracle queries per pair), the Leader—trained solely to minimize ensemble disagreement—competes head-to-head against NLHF and the SLHF Leader trained directly to maximize preference under $\mathcal{P}_0$ on the same 2,000 prompts (row win rates):

| Row Policy vs Column Policy | NLHF | SLHF Leader | Our Leader |
|-----------------------------|------|-------------|------------|
| NLHF | — | 45.08% | 45.11% |
| SLHF Leader | **54.92%** | — | 49.30% |
| Our Leader | **54.89%** | **50.70%** | — |

### Ablation Study
To isolate the role of an adaptive Leader, the authors compare the Follower trained in the full Stackelberg game against a Follower trained against a fixed Leader (Follower-only) on IFEval (541 prompts, 834 verifiable instructions):

| Config / Metric | Stackelberg Follower (adaptive Leader) | Follower-only (fixed Leader) | Note |
|-----------------|----------------------------------------|------------------------------|------|
| IFEval Loose: prompt | **35.12%** | 28.28% | +6.84%, curbs instruction degradation |
| IFEval Loose: instruction | **46.04%** | 38.49% | +7.55%, wins 8 of 9 instruction categories |
| IFEval Strict: prompt | **30.31%** | 23.66% | +6.65%, advantage holds under strict checks |
| IFEval Strict: instruction | **41.25%** | 33.93% | +7.32%, start/end jumps 28.36% → 58.21% |

Comparison of uncertainty proxies on 37,614 held-out UltraFeedback comparisons (24.3% overall error rate):

| Uncertainty Proxy | Error-Detection AUROC | Top-10% Error Rate | Game Viability Note |
|-------------------|-----------------------|--------------------|---------------------|
| Ensemble variance (Ours) | 0.670 | 40.6% | Zero on identical responses; immune to copying |
| Decision uncertainty $U$ | **0.707** | **47.5%** | Exploited by copying ($y'=y \Rightarrow U=1/2$); unusable |
| Jensen-Shannon divergence (JSD) | 0.654 | 39.7% | Immune to copying, slightly weaker ranking than variance |

### Key Findings
- **Ensemble variance is an informative yet imperfect error proxy**: Across the 37,614 held-out comparisons, ensemble accuracy drops monotonically from 92.0% in the lowest variance decile to 59.4% in the highest, with a 40.6% error rate in the top 10% (vs 24.3% overall). Within the trained policies' own generations, $\alpha=0.1$ candidates reverse the oracle 29.7% of the time versus 19.4% overall (1.53x enrichment), capturing 49.2% of all reversals.
- **Higher joint adversarial yield coexists with a lower overall reversal rate**: While the trained pair delivers more than double the joint yield of high-variance reversals (9.6% vs 4.4% at $\alpha=0.1, \varepsilon=0$), the reference pair actually has a higher unconditional reversal rate (34.3% vs 19.4%). The adaptive Leader learns to avoid fragile responses, while the Follower concentrates remaining errors into the high-variance tail where online filtering can harvest them efficiently.
- **Two-sided adversarial play delivers two side benefits**: Training against a moving Leader prevents the Follower from hacking disagreement at the expense of prompt compliance (outperforming Follower-only by 6.6–7.6 points across all four IFEval aggregates). Meanwhile, the variance-minimizing Leader achieves a 54.89% oracle win rate over NLHF and 50.70% over the SLHF Leader without ever optimizing a preference score directly.
- **Static error-detection quality does not guarantee game-theoretic soundness**: Decision uncertainty beats variance in static AUROC (0.707 vs 0.670), yet fails catastrophically as a sequential game utility because antisymmetry lets the Follower achieve maximal utility simply by copying the Leader.

## Highlights & Insights
- **Turning reward hacking into an evaluator audit**: Instead of treating policy exploitation solely as a failure mode, the framework channels it through the Follower to expose preference reversals while relying on the Leader to keep discovered comparisons substantive rather than degenerate.
- **Rigorous theory that resolves a broader open question**: Establishing existence, uniqueness, closed-form equilibria, and uniform linear last-iterate convergence for tabular SMIDA under general utilities not only grounds the ensemble-variance game but also affirmatively answers SLHF's open question on mirror-descent last-iterate convergence.
- **Reusable joint warm-up for two-timescale neural games**: Jointly ramping the Leader learning rate and the Follower-to-Leader ratio from 1 to its target resolves early instability that standard warm-up cannot fix, offering a practical recipe for other bilevel or adversarial RLHF pipelines.
- **Sharp diagnostic on antisymmetry exploits**: Demonstrating why $y'=y$ breaks decision uncertainty cleanly illustrates the gap between passive uncertainty quantification and active adversarial utility design.

## Limitations & Future Work
- **No closed-loop evaluator retraining**: The authors candidly note that the paper stops at generating adversarial triplets and does not yet verify whether annotating these triplets and retraining the preference ensemble actually improves downstream RLHF robustness.
- **Small model scale and synthetic oracle**: All experiments use Qwen2.5-1.5B-Instruct trained on 2,000 prompts, with DeepSeek-V4-Flash acting as the gold oracle rather than human annotators; reported reversals therefore reflect discrepancies relative to this synthetic judge.
- **Compute cost and hyperparameter sensitivity**: Each Deep-SMIDA step requires $B D M k + 3 B D M + 3 B D$ model evaluations ($k=5$), and training is sensitive to KL weights and learning-rate schedules; shared-backbone multi-head ensembles or off-policy updates could reduce overhead.
- **Scope bounded to online-filtered annotation**: Because the trained pair's unconditional reversal rate (19.4%) is lower than the reference pair's (34.3%), the method specifically benefits workflows that select samples via online disagreement thresholds rather than uniform random annotation.

## Related Work & Insights
- **vs Adv-RM (Bukharin et al., 2025)**: Adv-RM trains a single generator to maximize disagreement between two reward models while keeping the target reward high; this work drops the directional high-reward constraint and pits two sequential policies against a five-member general preference ensemble, avoiding fixed-distribution exploits and preserving instruction following.
- **vs NLHF (Munos et al., 2024) & SLHF (Pásztor et al., 2026)**: NLHF computes simultaneous Nash equilibria under a fixed preference model and SLHF extends this to sequential Stackelberg preference optimization; this paper adapts the sequential structure and entropic mirror-descent geometry to an ensemble-variance utility and supplies the missing linear last-iterate convergence proof for tabular Stackelberg mirror descent.
- **vs Active Preference Learning (Muldrew et al., 2024; Melikidze et al., 2026)**: Conventional active learning selects uncertain pairs from fixed response pools via predictive entropy or Thompson sampling; generative adversarial play constructs new response pairs online, uncovering long-tail failure modes (such as unsupported elaboration, flawed reasoning with lucky answers, and misleading rewrites in Appendix H) absent from static pools.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Casts preference-model auditing as an ensemble-variance zero-sum Stackelberg game with clean theory and a sharp analysis of copying exploits.
- Experimental Thoroughness: ⭐⭐⭐☆☆ Validates core claims on UltraFeedback, IFEval, and NLHF/SLHF round-robins, but remains limited to 1.5B models, a synthetic oracle, and no closed-loop evaluator retraining.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear motivation, rigorous proofs, thorough appendix ablations, and candid reporting of scope limitations such as unconditional reversal rates.
- Value: ⭐⭐⭐⭐☆ Offers a principled game-theoretic tool for active preference-data flywheels, with transferable convergence theory and two-timescale neural training tricks.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] Stackelberg Learning from Human Feedback: Preference Optimization as a Sequential Game](../../ICLR2026/llm_alignment/stackelberg_learning_from_human_feedback_preference_optimization_as_a_sequential.md)
- [\[ICML 2026\] Reward Shaping for (Inference-Time) Alignment: A Stackelberg Game Perspective](../../ICML2026/llm_alignment/reward_shaping_for_inference-time_alignment_a_stackelberg_game_perspective.md)
- [\[ICLR 2027\] HarnessRL: Co-Evolving Policies with a Just-in-Time Training Harness for Open-Ended RL](harnessrl_co-evolving_policies_with_a_just-in-time_training_harness_for_open-end.md)
- [\[ICLR 2027\] Interactive Task Alignment as a POMDP](interactive_task_alignment_as_a_pomdp.md)
- [\[ICML 2025\] AssistanceZero: Scalably Solving Assistance Games](../../ICML2025/llm_alignment/assistancezero_scalably_solving_assistance_games.md)

</div>

<!-- RELATED:END -->
