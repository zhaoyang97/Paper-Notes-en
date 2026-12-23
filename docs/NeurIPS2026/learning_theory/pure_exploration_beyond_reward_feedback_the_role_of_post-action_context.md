---
title: >-
  [Paper Note] Pure Exploration Beyond Reward Feedback: The Role of Post-Action Context
description: >-
  [NeurIPS 2026][Learning Theory][Best Arm Identification] This paper introduces fixed-confidence Best Arm Identification (BAI) with post-action context, establishes instance-dependent sample complexity lower bounds for both separator and non-separator causal structures, and proposes G-tracking and extended Track-and-Stop algorithms that asymptotically achieve optimal sample complexity.
tags:
  - "NeurIPS 2026"
  - "Learning Theory"
  - "Best Arm Identification"
  - "Pure Exploration"
  - "Multi-Armed Bandits"
  - "Post-Action Context"
  - "Geometric Tracking"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/learning_theory/pure_exploration_beyond_reward_feedback_the_role_of_post-action_context/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/learning_theory/pure_exploration_beyond_reward_feedback_the_role_of_post-action_context/) for clean math rendering, diagrams, and cross-venue search.

# Pure Exploration Beyond Reward Feedback: The Role of Post-Action Context

**Conference**: NeurIPS 2026  
**arXiv**: [2502.03061](https://arxiv.org/abs/2502.03061)  
**Code**: [https://github.com/ban-epfl/BAI-with-Post-Action-Context](https://github.com/ban-epfl/BAI-with-Post-Action-Context)  
**Area**: Learning Theory  
**Keywords**: Best Arm Identification, Pure Exploration, Multi-Armed Bandits, Post-Action Context, Geometric Tracking  
**Web**: [https://en.papernotes.org/NeurIPS2026/learning_theory/pure_exploration_beyond_reward_feedback_the_role_of_post-action_context/](https://en.papernotes.org/NeurIPS2026/learning_theory/pure_exploration_beyond_reward_feedback_the_role_of_post-action_context/)  

## TL;DR
This paper introduces fixed-confidence Best Arm Identification (BAI) with post-action context, establishes instance-dependent sample complexity lower bounds for both separator and non-separator causal structures, and proposes G-tracking and extended Track-and-Stop algorithms that asymptotically achieve optimal sample complexity.

## Background & Motivation
In the classic pure exploration multi-armed bandit (MAB) literature, Best Arm Identification (BAI) in the fixed-confidence setting aims to identify the arm with the highest expected reward subject to an error probability upper bounded by $\delta$, while minimizing the total sample complexity (stopping time). Existing optimal algorithms, such as Track-and-Stop introduced by Garivier & Kaufmann, operate exclusively on scalar reward observations. Under this feedback paradigm, the optimal sampling strategy concentrates almost all exploration rounds on arms with high empirical rewards or near-optimal competitive arms. However, in many real-world sequential decision-making scenarios, an action triggers informative intermediate feedback signals prior to or alongside the final reward. For example, in clinical diabetes treatment, an intervention corresponds to choosing a medication or dosage, an intermediate biomarker (such as short-term blood sugar levels) is observed shortly thereafter, and clinical efficacy (such as long-term glucose stability) is observed later. Similarly, in recommender systems, user exposure actions immediately trigger intermediate engagement signals (such as clicks or likes) before long-term retention or watch-time rewards materialize.

However, standard bandit formulations fail to accommodate such post-action feedback. Classical contextual bandits assume the context is generated exogenously before an action is selected, requiring the learner to learn a policy mapping context to action. Causal bandits have predominantly focused on cumulative regret minimization or simple regret rather than fixed-confidence pure exploration, and typically assume graph nodes can be directly intervened on. In environments with post-action contexts, the learner cannot directly choose the value of the intermediate variable; instead, choosing an upstream action probabilistically induces a marginal distribution over the post-action context. Crucially, algorithms that ignore post-action contexts and reduce the problem to standard BAI or finite-arm linear bandits suffer severe sub-optimality: ignoring the context turns Gaussian rewards into high-variance Gaussian mixtures that break single-parameter exponential family structures, and classic algorithms systematically fail to sample "probe arms"—arms that have low expected rewards but frequently trigger pivotal, highly informative context states needed to distinguish near-tied top arms.

To bridge this gap, this paper formalizes the problem of BAI with post-action context under two structural causal regimes: the **separator context**, where reward depends solely on the realized context (rendering action and reward conditionally independent given context), and the **non-separator context**, where reward depends jointly on both action and context. **Core idea: by leveraging the information flow within the causal structure, the paper derives matching instance-dependent lower bounds and introduces G-tracking, which shifts the tracking objective from action-pull proportions to geometric tracking directly over the context frequency simplex, enabling optimal allocation of exploratory pulls to low-reward yet informative probe arms.**

## Method

### Overall Architecture
In BAI with post-action context, the learner interacts with an environment comprising $n$ actions and $k$ discrete context values. At round $t$, the learner selects an action $X = i_t \in [n]$, and observes a pair $(z_t, y_t)$, where $z_t \in [k]$ is the post-action context and $y_t \sim \mathcal{N}(\mu_{z_t, i_t}, 1)$ is the unit-variance Gaussian reward. The known context transition probability matrix $\mathcal{A} \in \mathbb{R}^{k \times n}$ has columns $\mathcal{A}_i \in \Delta^{k-1}$ representing $P(Z = \cdot \mid X = i)$, satisfying the positivity assumption $a_{\min} = \min_{i,j} \mathcal{A}_{j,i} > 0$.

The operational pipeline consists of three decoupled components: a stopping rule based on Generalized Likelihood Ratio (GLR) statistics $\hat{\Lambda}(t)$ paired with adaptive mixture-martingale thresholds, a recommendation rule outputting the empirical best arm upon termination, and a structural sampling rule. In the separator setting, the policy space is the convex hull $\text{conv}(\mathcal{A}) \subset \Delta^{k-1}$. The learner solves a concave optimization problem over $\text{conv}(\mathcal{A})$ to obtain the target context distribution, and G-tracking computes a ray-boundary intersection to determine the sampling distribution over arms. In the non-separator setting, the optimal action proportions are computed via root-finding and tracked using D-tracking.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Environment Interaction<br/>Play action Xt and observe (Zt, Yt)"] --> B["Empirical Parameter & Statistic Update<br/>Update reward mean matrix and context counts"]
    B --> C{"GLR Stopping Rule Check<br/>Does statistic exceed threshold?"}
    C -->|Yes| D["Terminate & Recommend Best Arm<br/>Output empirical best arm"]
    C -->|No| E["Structural Optimization<br/>Separator convex hull vs Non-separator root finding"]
    E --> F["Sampling Rule G-tracking / D-tracking<br/>Ray-boundary projection / Under-sampled arm balance"]
    F --> A
```

### Key Designs

**1. Instance-Dependent Sample Complexity Lower Bounds: Capturing Structural Complexity Reductions**
The lower bounds are established via a change-of-measure argument on joint distribution shifts over alternative parameter matrices $\text{Alt}(\boldsymbol{\mu}, \mathcal{A}) = \{\boldsymbol{\mu}' \in \mathcal{I} \mid i^*(\boldsymbol{\mu}') \neq i^*(\boldsymbol{\mu})\}$. By incorporating context-reward joint likelihoods $P_i^{\boldsymbol{\mu}} = P(Z, Y \mid X=i)$, the general information-theoretic lower bound is:
$$T^*(\boldsymbol{\mu}, \mathcal{A})^{-1} \triangleq \sup_{\mathbf{w} \in \Delta^{n-1}} \inf_{\boldsymbol{\mu}' \in \text{Alt}(\boldsymbol{\mu}, \mathcal{A})} \sum_{i \in [n]} w_i d(P_i^{\boldsymbol{\mu}}, P_i^{\boldsymbol{\mu}'})$$
In the **separator setting**, where reward means depend solely on the context such that $\boldsymbol{\mu} \in \mathbb{R}^k$ has identical columns across arms, solving the constrained quadratic program yields a closed-form lower bound depending strictly on the context observation frequencies $\mathbf{w}_z = \sum_{l=1}^n w_l \mathcal{A}_l \in \text{conv}(\mathcal{A})$:
$$T_S^*(\boldsymbol{\mu}, \mathcal{A})^{-1} = \sup_{\mathbf{w}_z \in \text{conv}(\mathcal{A})} \min_{i \neq i^*(\boldsymbol{\mu})} \frac{\Delta_i^2}{2 \sum_{j \in [k]} \frac{(\mathcal{A}_{j, i^*(\boldsymbol{\mu})} - \mathcal{A}_{j, i})^2}{w_{z, j}}}$$
This formulation reveals that sample efficiency is governed entirely by the **composite observation frequency of each context**, regardless of which actions generated them. In contrast, for the **non-separator setting**, the bound reduces to action pull proportions $\mathbf{w}$: $T_{NS}^*(\boldsymbol{\mu}, \mathcal{A})^{-1} = \sup_{\mathbf{w} \in \Delta^{n-1}} \min_{i \neq i^*} \frac{\Delta_i^2}{2} (\frac{w_{i^*} w_i}{w_{i^*} + w_i})$. The separator structure enforces parameter sharing across all arms for identical context outcomes, shrinking the alternative parameter space and substantially lowering the lower bound.

**2. Geometric Tracking Sampling Rule (G-tracking): Tracking Directly in Context Simplex Space**
In the separator setting, the optimal context allocation $\mathbf{w}_z^*(\boldsymbol{\mu}, \mathcal{A})$ is generally non-unique and action mappings can be degenerate. Applying classic D-tracking directly to action pulls fails to address the underlying bottleneck—the empirical context distribution. G-tracking operates geometrically on the simplex $\Delta^{k-1}$. Let $\overline{\mathbf{N}}(t) = \mathbf{N}^Z(t)/t \in \Delta^{k-1}$ denote the empirical context frequencies (which may drift outside $\text{conv}(\mathcal{A})$ due to finite-sample randomness), and let $\mathbf{w}^*(t) \in \mathbf{w}_z^*(\hat{\boldsymbol{\mu}}(t), \mathcal{A}) \subset \text{conv}(\mathcal{A})$ be an optimal target context distribution under current estimates. G-tracking casts a ray from $\overline{\mathbf{N}}(t)$ through $\mathbf{w}^*(t)$ and finds its intersection with the boundary of $\text{conv}(\mathcal{A})$ as the next sampling policy $\mathbf{p}(t+1)$:
$$\max_{\alpha \ge 1, \boldsymbol{\pi} \in \Delta^{n-1}} \alpha \quad \text{s.t.} \quad \overline{\mathbf{N}}(t) + \alpha (\mathbf{w}^*(t) - \overline{\mathbf{N}}(t)) = \sum_{i=1}^n \pi_i \mathcal{A}_i$$
The resulting $\boldsymbol{\pi}$ serves as the arm-pull distribution for round $t+1$. The essential theoretical property of G-tracking is its universal balancing mechanism: because $\mathbf{w}^*(t)$ lies strictly on the line segment connecting $\overline{\mathbf{N}}(t)$ and $\mathbf{p}(t+1)$, any under-explored context ($N_i^Z(t)/t \le w_i^*(t)$) is assigned probability strictly greater than $w_i^*(t)$ under $\mathbf{p}(t+1)$, while over-explored contexts are allocated less. Pushing $\mathbf{p}(t+1)$ to the convex hull boundary maximizes this corrective step, driving empirical context frequencies toward $\mathbf{w}_z^*$ with fast concentration error bounded by $\mathcal{O}(T^{1/8})$.

**3. Adaptive GLR Stopping Rule Based on Mixture Martingales**
To guarantee $\delta$-correctness for any environment parameter without heuristic thresholds, the stopping condition evaluates a Generalized Likelihood Ratio (GLR) statistic against adaptive confidence sequences. In the separator regime, exploiting conditional independence simplifies the GLR statistic to:
$$\hat{\Lambda}(t) = \min_{i \neq i^*(\hat{\boldsymbol{\mu}}(t))} \frac{\hat{\Delta}_i^2(t)}{2 \sum_{j \in [k]} \frac{(\mathcal{A}_{j, i^*(\hat{\boldsymbol{\mu}}(t))} - \mathcal{A}_{j, i})^2}{N_j^Z(t)}}$$
Rather than crude union bounds over fixed sample sizes, the stopping threshold is derived via Kaufmann & Koolen's mixture martingale deviation inequalities, providing tight non-asymptotic control with iterated-logarithm boundaries:
$$\hat{c}_t(\delta) = 2 \sum_{j \in [k]} \ln \left(4 + \ln(N_j^Z(t))\right) + k C^g\left(\frac{\ln(1/\delta)}{k}\right)$$
where $C^g(x) \simeq x + \ln(x)$. Stopping occurs at $\tau_{\delta} \triangleq \inf \{t \in \mathbb{N} \mid \hat{\Lambda}(t) > \hat{c}_t(\delta)\}$. This guarantees that the empirical best arm can only be recommended once the confidence gap exceeds martingale fluctuations, ensuring finite expected sample complexity matching the theoretical lower bound as $\delta \to 0$.

### Loss & Training
As a pure exploration bandit algorithm, online optimization revolves around computing optimal weights per round. In the separator case, the objective function $\min_{i \neq i^*} \Delta_i^2 / (2 \sum_j (\mathcal{A}_{j, i^*} - \mathcal{A}_{j, i})^2 / w_{z, j})$ is concave over $\mathbf{w}_z \in \text{conv}(\mathcal{A})$, solved numerically using CVXPY or Frank-Wolfe variants tailored for non-smooth convex objectives. In the non-separator case, computing optimal action weights $\mathbf{w}^*$ reduces to finding the unique root of the strictly decreasing algebraic equation $\sum_{i \neq i^*} \frac{1}{(w \Delta_i^2 - 1)^2} = 1$ within the bracket $[ \frac{2}{\Delta_{\min}^2}, \frac{1+\sqrt{n-1}}{\Delta_{\min}^2} ]$, which is solved to arbitrary numerical precision within constant time via binary search.

## Key Experimental Results

### Main Results
The algorithms were evaluated on semi-synthetic instances derived from the KuaiSAR short video recommendation dataset (7 content category actions, 3 discrete interaction contexts: "no click", "click only", "click+like", and reward defined as clipped watch-time-to-duration ratio) as well as synthetic benchmarks. Baselines include standard Track-and-Stop (TS, ignoring post-action contexts) and Lazy Track-and-Stop (LTS, reducing the problem to linear bandits).

Average stopping times across 20 independent runs on the KuaiSAR-based instances:

| Setting & Environment | Algorithm | Avg. Stopping Time | Relative Performance | Remarks |
|---|---|---|---|---|
| Non-separator (KuaiSAR, 7 actions) | TS (context-ignoring) | 16,355 | Baseline | High reward variance degrades convergence |
| Non-separator (KuaiSAR, 7 actions) | **NSTS (Ours)** | **6,973** | **2.35× faster** | Asymptotically optimal tracking |
| Separator (KuaiSAR-based, 7 actions) | TS (context-ignoring) | > 50,000 | Timed out | Ignores context parameter sharing |
| Separator (KuaiSAR-based, 7 actions) | LTS (linear bandit reduction) | > 50,000 | Timed out | Loose noise covariance lower bound |
| Separator (KuaiSAR-based, 7 actions) | **STS (Ours)** | **411** | **> 120× speedup** | G-tracking directly queries critical contexts |

On synthetic non-separator Gaussian environments ($\delta = 0.1$, $\boldsymbol{\mu} \in [0, 10]^{k \times n}$, averaged over 75 independent runs), stopping times and speedup ratios across varying arm counts $n$ and context counts $k$ are summarized below:

| Number of Arms $n$ | $k=3$ (NSTS / TS / Ratio) | $k=5$ (NSTS / TS / Ratio) | $k=7$ (NSTS / TS / Ratio) |
|---|---|---|---|
| $n = 5$ | 30,635 / 427,872 / **14.0×** | 31,515 / 308,976 / **9.8×** | 60,960 / 534,147 / **8.8×** |
| $n = 10$ | 92,034 / 1,244,462 / **13.5×** | 224,236 / 2,090,792 / **9.3×** | 320,224 / 2,433,472 / **7.6×** |
| $n = 15$ | 272,064 / 3,667,765 / **13.5×** | 425,685 / 3,768,745 / **8.9×** | 428,615 / 3,573,301 / **8.3×** |

### Ablation & Theoretical Boundary Analysis
To evaluate the theoretical gap of reducing separator BAI to linear bandits (Section 4.2), the paper analytically demonstrates via the Cauchy-Schwarz inequality that $D - \sum_j w_j A_j A_j^\top = \sum_j w_j (\text{diag}(A_j) - A_j A_j^\top)$ is positive semi-definite. For a small instance with $k=3, n=4$:

| Evaluated Configuration | Lower Bound Metric | Sample Complexity Constant | Theoretical Implication |
|---|---|---|---|
| $\boldsymbol{\mu} = [0.2, 0.5, 0.3]^\top$, $n=4, k=3$ | $T_2^*(\boldsymbol{\mu}, \mathcal{A})$ (Post-action lower bound) | **165** | Directly exploits diagonal noise matrix $D$ |
| Same instance | $T_1^*(\boldsymbol{\mu}, \mathcal{A})$ (Linear bandit reduction) | **1054** | Outer product covariance induces **6.38×** loose bound |
| Near-tied arms counterexample (Eq. 8, $\delta=0.01$) | STS vs TS vs LTS tracking | STS converges smoothly | TS and LTS pull suboptimal arm 3 rarely, failing to stop |

### Key Findings
- **The Decisive Value of Probe Arms**: When top-performing arms have very close expected rewards but low probability of triggering discriminating contexts, standard BAI algorithms fail by heavily penalizing low-reward arms. STS frequently selects suboptimal arms that trigger rare, highly diagnostic contexts, drastically reducing overall identification samples.
- **Fundamental Flaw of Linear Bandit Reductions**: Reducing post-action contexts to linear bandits treats context transition probabilities as static feature vectors, ignoring the independent diagonal structure of observed noise and resulting in a provably looser sample complexity bound (exceeding 6× on synthetic examples).
- **Variance Inflation in Non-Separator Contexts**: In non-separator settings, discarding post-action contexts turns the scalar reward distribution into a mixture of Gaussians with inflated sub-Gaussian parameter $\sigma^2 = 1 + (b-a)^2/4$ (reaching $\sigma^2=26$ in experiments), causing standard Track-and-Stop to take 7× to 14× more rounds.

## Highlights & Insights
- **From Action Tracking to Simplex Ray-Projection**: G-tracking circumvents the non-uniqueness and degeneracy of action-level tracking by formulating the allocation problem as an optimal ray intersection on the convex hull of context probabilities, providing automatic balance across all context dimensions simultaneously.
- **Information-Theoretic Jump from Intermediate Feedback**: The work shows that even with small mean reward gaps, disregarding intermediate causal mediators incurs arbitrarily large sub-optimality in sample complexity.
- **Extensible Convex Tracking Framework**: The paradigm of tracking target distributions on convex polytopes via ray boundary projections provides a general foundation for constrained pure exploration in reinforcement learning and multi-stage active causal inference.

## Limitations & Future Work
- **Known Context Transition Matrix $\mathcal{A}$**: The theoretical guarantees rely on $\mathcal{A}$ being known. As proved in Appendix H, when $\mathcal{A}$ is unknown, the set of alternative instances becomes non-convex, turning the optimization into an NP-hard problem and substantially increasing the lower bound.
- **Discrete and Finite Context Spaces**: Current formulations rely on finite-dimensional simplices and linear programming solvers. Extending the framework to high-dimensional or continuous post-action contexts requires kernelized representations or neural functional approximations.

## Related Work & Insights
- **vs Classic Track-and-Stop (Garivier & Kaufmann, 2016)**: While classic Track-and-Stop is asymptotically optimal for black-box scalar rewards, it neglects conditional independence structures, resulting in over-exploration of near-optimal arms. STS redirects tracking to sufficient context statistics.
- **vs Contextual Bandit BAI (Russac et al., 2021; Li et al., 2022)**: Contextual BAI considers context generated prior to action selection (exogenous state), optimizing context-conditioned policies. Here, contexts are endogenously generated as downstream mediator variables in a causal graph.
- **vs Linear Bandit Pure Exploration (Jedra & Proutiere, 2020)**: Linear bandit reductions ignore the independent sample variance per realized context, yielding looser theoretical bounds and uncompetitive empirical runtimes.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Formulates pure exploration with post-action contexts and introduces the elegant G-tracking geometric sampling rule.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Validated on real-world recommendation logs and diverse synthetic suites with comprehensive counterexample analyses.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous theoretical exposition, insightful causal intuitions, and clear geometric illustrations.
- Value: ⭐⭐⭐⭐⭐ Lays a rigorous information-theoretic foundation for mediator feedback and pure exploration in clinical trials and recommender systems.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Beyond Augmented-Action Surrogates for Multi-Expert Learning-to-Defer](beyond_augmented_action_surrogates_for_multi_expert_learning_to_defer.md)
- [\[ICML 2026\] Bandit Social Learning with Exploration Episodes](../../ICML2026/learning_theory/bandit_social_learning_with_exploration_episodes.md)
- [\[NeurIPS 2026\] Online Budget Allocation with Censored Semi-Bandit Feedback](https://en.papernotes.org/NeurIPS2026/learning_theory/online_budget_allocation_with_censored_semi-bandit_feedback/)
- [\[ICLR 2026\] Learning to Adapt: In-Context Learning Beyond Stationarity](../../ICLR2026/learning_theory/learning_to_adapt_in-context_learning_beyond_stationarity.md)
- [\[NeurIPS 2026\] Sharp Convergence and Sample Complexity of Policy Mirror Descent for Average-Reward MDPs](https://en.papernotes.org/NeurIPS2026/learning_theory/sharp_convergence_and_sample_complexity_of_policy_mirror_descent_for_average-rew/)

</div>

<!-- RELATED:END -->
