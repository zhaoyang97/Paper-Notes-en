---
title: >-
  [Paper Note] Taylor Representations for Model-Free RL in Networked MDPs
description: >-
  [ICLR 2027][Reinforcement Learning][Networked MDPs] Proves exponential graph-distance decay of local Q-function Taylor derivatives and introduces scalable model-free linear and neural Taylor Centroid actor-critic algorithms that match or outperform spectral baselines up to N=1000 agents.
tags:
  - ICLR 2027
  - Reinforcement Learning
  - Networked MDPs
  - Model-Free RL
  - Taylor Representations
date: 2026-12-19
content_hash: d461ab29ec940a37
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/reinforcement_learning/taylor_representations_for_model-free_rl_in_networked_mdps/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/reinforcement_learning/taylor_representations_for_model-free_rl_in_networked_mdps/) for clean math rendering, diagrams, and cross-venue search.

# Taylor Representations for Model-Free RL in Networked MDPs

**Conference**: ICLR 2027  
**arXiv**: [2610.05456](https://arxiv.org/abs/2610.05456)  
**OpenReview**: [https://openreview.net/forum?id=XZVJs2x43N](https://openreview.net/forum?id=XZVJs2x43N)  
**Area**: Reinforcement Learning  
**Keywords**: Networked MDPs, Model-Free RL, Taylor Representations, Actor-Critic, Multi-Agent Control  
**Web**: [https://en.papernotes.org/ICLR2027/reinforcement_learning/taylor_representations_for_model-free_rl_in_networked_mdps/](https://en.papernotes.org/ICLR2027/reinforcement_learning/taylor_representations_for_model-free_rl_in_networked_mdps/)  

## TL;DR
This paper proves that local $Q$-function Taylor derivatives in networked MDPs decay exponentially with graph distance, enabling scalable model-free Linear and Neural Taylor Centroid critics (LTC/NTC) and a localized actor-critic algorithm that matches or outperforms spectral baselines across LQR, hidden-mode switched LQR, and nonlinear Kuramoto benchmarks while scaling linearly to $N=1000$ agents.

## Background & Motivation
Networked Markov Decision Processes (Networked MDPs) provide a natural model for large-scale cooperative control in communication networks, traffic systems, and cyber-physical infrastructures, yet they face two fundamental hurdles: transition dynamics are typically unknown, and the joint state-action space grows rapidly with the number of agents $N$. In finite state-action spaces, prior work (Qu et al., 2020b; 2022) exploits the exponential decay of local $Q$-functions with graph distance to localize value estimation and policy gradients. In continuous spaces, however, graph localization alone is insufficient because each localized critic remains an unknown continuous function that must be represented and estimated from data.

Existing continuous networked RL approaches follow two main lines, each with a sharp limitation. Constructive spectral methods using random Fourier features (Ren et al., 2025b; Wang et al., 2026) obtain theoretical guarantees only when local transitions follow a known dynamics map with additive Gaussian noise. This excludes unknown-dynamics settings and canonical benchmarks such as switched LQR with an unobserved global mode, where marginalizing the Markov mode produces state- and action-dependent noise correlated across agents and time; Ren et al.'s model-free Spectral-SAC variant drops those guarantees. Conversely, smoothness-based Taylor representations for continuous MDPs (Maran et al., 2024a) are isotropic: an order-$n$ expansion over $N$ agents requires $\Theta(N^n)$ coefficients, destroying scalability, and their Bellman-operator smoothness assumption fails on hybrid/switched systems with discontinuous context jumps.

This paper combines smoothness of expected future local rewards with finite-speed graph propagation and discounting: because a distant agent's perturbation must traverse multiple hops before affecting agent $i$'s reward, higher-order partial derivatives involving distant agents must decay exponentially with graph reach. **Core idea: exploit exponential graph-distance decay of critic derivatives to truncate global Taylor expansions to $\kappa$-hop neighborhoods and marginalize distant variables, then expand around global $K$-medians state centroids to build linear (LTC) and neural (NTC) local Taylor critics inside a fully model-free actor-critic algorithm with $O(N)$ per-iteration complexity.**

## Method

### Overall Architecture
The system consists of $N$ agents on an undirected graph $G=(V,E)$ with an optional global context $z$ (observable, partially observable, or hidden), where both transitions and policies factorize locally (policy radius $\kappa_\pi$, critic radius $\kappa$). At each outer epoch, the algorithm refits $K$-medians centroids in the global physical state space from visited states to track policy-induced distribution shift. It then collects critic rollouts so every agent can fit its local $\kappa$-hop order-$n$ Taylor critic around the nearest centroid via LSTD (LTC) or semi-gradient TD (NTC) in parallel. Finally, using separate actor rollouts, each agent forms a localized one-step TD advantage and updates its policy with a truncated policy gradient summing only $(\kappa+\kappa_\pi)$-hop neighbor advantages.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Policy Rollouts<br/>Global physical states & local rewards"] --> B["Global Centroid Refitting<br/>K-medians tracks state distribution"]
    B --> C["Graph-Local Taylor Truncation & Marginalization<br/>Keep order-n monomials in κ-hop neighborhood"]
    C -->|Linear LSTD fit| D["LTC / NTC Coefficient Parameterization<br/>Shared coefficient map fits local Q"]
    C -->|Neural semi-gradient TD| D
    D --> E["Localized One-Step TD Truncated Policy Gradient<br/>Aggregate κ+κ_π neighbor advantages"]
    E --> F["Update per-agent policy parameters θ"]
    F -->|Next epoch| A
```

### Key Designs

**1. Graph-Local Taylor Truncation & Marginalization: Breaking the $\Theta(N^n)$ Curse via Derivative Decay**

A naive order-$n$ global Taylor expansion requires $\Theta(N^n)$ monomials and ambient-dimensional expansion points and actions. The paper replaces operator-wide smoothness with Expected Reward Regularity (Assumption 1): for every horizon $t\ge 0$, the expected future local reward $\mathbb{E}_\pi[r_i(S_{i,t},A_{i,t})\mid Z_0=z,S_0=s,A_0=a]$ is $C^q$ in the initial physical state $s$ with uniformly bounded derivatives up to order $q$ (weakened in Appendix E to a discounted-summable envelope and shown to hold on switched LQR where Mild Smoothness fails). Combining this with finite graph propagation—each step spreads influence by at most $1+\kappa_\pi$ hops—and discounting $\gamma$, Lemma 1 proves that every partial derivative with graph reach $d_i(\beta)$ decays geometrically at rate $\rho=\gamma^{1/(1+\kappa_\pi)}$:

$$\left|\partial_s^\beta Q_i^\pi(z,s,a)\right| \le \frac{\bar{L}}{1-\gamma}\rho^{d_i(\beta)}$$

Because distant-agent derivatives vanish exponentially, the representation discards all monomials whose support leaves the $\kappa$-hop neighborhood $\mathcal{N}_i^\kappa$ and marginalizes the retained derivatives over distant states and actions $\mathcal{N}_{-i}^\kappa$ using an arbitrary reference measure $\nu_{i,\mathrm{far}}$ to obtain local coefficients $\mathscr{D}_{i,\beta}$. The resulting local critic $\widehat{Q}_i^\pi$ is exact order-$n$ Taylor expansion of the marginalized local critic $\bar{Q}_i^\pi$, cutting the state monomial count from $\Theta(N^n)$ to $\Theta(|\mathcal{N}_i^\kappa|^n)=O(\Delta^{n\kappa})$, independent of $N$. Theorem 1 bounds the $L_\infty$ error by the classical $O(\rho^{\kappa+1})$ localization term plus an anisotropic Taylor remainder $\frac{L_Q}{(n+1)!}\mathcal{R}_{n+1}$ that discounts $d$-hop coordinate radii by $\rho^d$.

**2. Global Centroid Refitting: Shrinking Taylor Radii and Recovering Hidden Global Regimes**

Truncating to $\kappa$-hop neighborhoods still suffers large polynomial remainders if expanded around a single fixed point. Motivated by an average-radius error bound (Corollary F.1), the algorithm clusters visited states in the **global physical state space** via $K$-medians to obtain expansion centroids $\mu_1,\dots,\mu_K$. At evaluation time, each state $s$ selects its nearest centroid $k(s)$ in $L_1$ norm, and agent $i$ evaluates its local Taylor basis $T_i(s)$ around the local slice $\mu_{k(s),\mathcal{N}_i^\kappa}$.

Defining clusters globally rather than locally provides an important structural benefit: although each critic only consumes local state offsets and local actions, the global cluster index $k(s)$ injects a compact summary of the system-wide operating regime into every local critic. In hidden-mode switched LQR where the Markov mode $\sigma_t$ is never observed, $K$-medians centroids fitted purely from physical states naturally settle into recurrent regions corresponding to distinct latent modes. Because policy updates induce substantial state-distribution shifts, the centroids are refitted at every outer iteration.

**3. LTC / NTC Coefficient Parameterization: Trading Off Closed-Form Guarantees for Nonlinear Expressivity**

The marginalized Taylor coefficients $\mathscr{D}_{i,\beta}$ depend on the selected centroid, local actions, and observable context $y_i=h_i(z)$, summarized by the context vector $\psi_i(k,y_i,a_{\mathcal{N}_i^\kappa})=[1;\mu_{k,\mathcal{N}_i^\kappa};a_{\mathcal{N}_i^\kappa};y_i]$. **Linear Taylor Centroid (LTC)** models each coefficient as an affine function of $\psi_i$, making the critic linear in $w_i$ (with Kronecker features $\Phi_i=\psi_i\otimes T_i$) and solvable in closed form via LSTD. Crucially, the weight vector $w_i$ is shared across all $K$ centroids instead of fitting separate weights per cluster, preventing data starvation on rarely visited clusters while still capturing cluster-specific behavior through $\mu_k$ and $k(s)$. Each agent has $p_i=\Theta(|\mathcal{N}_i^\kappa|^{n+1})=O(\Delta^{\kappa(n+1)})$ parameters independent of $N$. Under well-conditioned LSTD matrices, Theorem 2 proves a high-probability finite-sample bound separating Taylor error $\Delta_{\mathrm{TC}}$, linear misspecification $\bar{\varepsilon}_{\mathrm{lin}}$, and an $O((M_c T)^{-1/2})$ statistical term.

When the true coefficient map is strongly nonlinear in actions or regimes, **Neural Taylor Centroid (NTC)** keeps the exact same local Taylor basis $T_i(s)$ and replaces the affine map with a two-hidden-layer $\tanh$ MLP $f_{\xi_i}(\psi_i)$ of width 64 that outputs all monomial coefficients for an inner product with $T_i(s)$:

$$\widetilde{Q}_i^{\mathrm{NTC}}(y_i,s,a_{\mathcal{N}_i^\kappa};\xi_i) = \left\langle f_{\xi_i}\!\left(\psi_i(k(s),y_i,a_{\mathcal{N}_i^\kappa})\right),\, T_i(s)\right\rangle$$

The raw current state $s$ is never fed to the neural network; state dependence enters strictly through $T_i(s)$, so increasing Taylor order $n$ changes only the output dimension of $f_{\xi_i}$. NTC preserves the locality structure of Theorem 1 and sharply reduces linear misspecification, at the expense of LTC's closed-form finite-sample guarantee.

**4. Localized One-Step TD Truncated Policy Gradient: Decentralized Low-Variance Updates with Tighter Bounds**

Given fitted critics $\widetilde{Q}_{\ell,m}$, each agent induces its state-value estimate $\widetilde{V}_{\ell,m}$ by marginalizing over actions under the current policy (for LTC, affinity in actions reduces this to evaluating at the mean action; for NTC, an unbiased 16-sample Monte Carlo average is used). It then forms the one-step TD residual $\widehat{A}_{\ell,t}=r_{\ell,t}+\gamma\widetilde{V}_{\ell,m}(Z_{t+1},S_{t+1})-\widetilde{V}_{\ell,m}(Z_t,S_t)$ as a lower-variance local advantage estimate. Agent $i$'s truncated policy-gradient estimator aggregates advantages only within its $(\kappa+\kappa_\pi)$-hop neighborhood:

$$\widehat{g}_{i,m}=\frac{1}{N M_s}\sum_{j=1}^{M_s}\sum_{t=0}^{T-1}\gamma^t \nabla_{\theta_i}\log\pi_{i,\theta_i}\!\left(A_{i,t}^{(j)}\mid O_{i,t}^{(j)}\right)\sum_{\ell\in\mathcal{N}_i^{\kappa+\kappa_\pi}}\widehat{A}_{\ell,t}^{(j)}$$

Theorem 3 decomposes the gradient error into localization truncation $\mathcal{T}$, critic error $\Delta_Q^{(m)}$, horizon truncation, and actor sampling noise, establishing convergence to an explicit near-stationarity floor under stepsizes $\eta_m=\eta(m+1)^{-1/2}$. Notably, each discarded agent $\ell$ is weighted by its exact graph-distance decay $\rho^{d_G(i,\ell)}$ rather than the uniform worst-case bound $\rho^{\kappa+\kappa_\pi}$ used by Ren et al. (2025b); whenever $\sum_\ell \rho^{d_G(i,\ell)}=O(1)$, the truncation term $\mathcal{T}$ tightens from $O(\sqrt{N})$ to $O(N^{-1/2})$.

### Loss & Training
- **LTC Fitting**: From $M_c$ independent length-$T$ critic rollouts per epoch, each agent forms and solves a ridge-regularized $p_i\times p_i$ LSTD linear system in parallel ($\lambda=10^{-6}$ on LQR and switched LQR; $10^{-3}$ or $10^{-1}$ on Kuramoto). Total per-epoch complexity is $O(N[\Delta^{3\kappa(n+1)}+\Delta^{\kappa(n+2)+\kappa_\pi}])$, linear in $N$ and parallelizable across agents and samples.
- **NTC Fitting**: Trained via on-policy semi-gradient SARSA TD regression against a periodically synchronized target network $\bar{\xi}_i$, minimizing squared error to $\tau_{i,t}=r_{i,t}+\gamma\widetilde{Q}_i^{\mathrm{NTC}}(h_i(Z_{t+1}),S_{t+1},A_{t+1,\mathcal{N}_i^\kappa};\bar{\xi}_i)$ with Adam (learning rate $2\times 10^{-3}$, target sync every 25 steps, and 50/200/200 TD steps for $n=1/2/3$ on LQR/switched LQR; learning rate $10^{-3}$, batch size 1024, target sync every 50 steps on Kuramoto).
- **Policy Optimization**: Uses $M_s$ separate actor rollouts per epoch (1250 critic / 1250 actor episodes on LQR and switched LQR; 300 critic / 2000 actor episodes on Kuramoto) with local linear/affine-mean Gaussian policies, unit-norm gradient normalization on LQR and Kuramoto (norm clipping at 1 on switched LQR), and stepsize schedule $\eta/\sqrt{m+1}$.

## Key Experimental Results

### Main Results
The paper evaluates LTC and NTC across three progressively harder ring-network benchmarks: Networked LQR ($N=50, \gamma=0.75, T=20$, exact quadratic critic satisfying constructive spectral assumptions), Hidden-Mode Switched LQR ($N=50$, 5 Markov-switching modes unobserved by both actor and critic with ~2 switches per episode, where constructive RF and CDCPG cannot be applied directly), and Nonlinear Kuramoto Synchronization ($N=40, \gamma=0.99, T=500$, non-quadratic critic), across $(\kappa,\kappa_\pi)\in\{(1,1),(2,1),(2,2),(3,2),(2,3)\}$. Since the paper reports main performance via curves (Figures 1-3) and parameter counts in Table 2, the table below summarizes the key comparisons and per-agent critic parameter counts at $(\kappa,\kappa_\pi)=(2,2)$:

| Benchmark & Setting | Metric & Reference | LTC / NTC Performance | Baselines (RF / CDCPG / Spectral-SAC / MLP / GNN) | Per-Agent Params ($\kappa=2$) |
|---|---|---|---|---|
| Networked LQR ($N=50$) | Relative optimality gap $\|J-J^\star\|/\|J^\star\|$ (Riccati & $\kappa_\pi$-class local optimum) | LTC ($n=2$) and NTC ($n=2$) match or beat all baselines and converge to the $\kappa_\pi$-class reference on nearly all $(\kappa,\kappa_\pi)$ | Model-free LTC/NTC match or outperform RF and CDCPG even inside their ideal known-dynamics class; MLP matches with 75x more params | LTC($n=2$): **231**; NTC($n=2$): 6,293; RF: 800; MLP: 17,409; Spectral-SAC: 201,216 |
| Hidden Switched LQR ($N=50$) | Relative optimality gap & mode-conditioned value normalized MSE | LTC ($n=2$) systematically beats MLP, GNN, and Spectral-SAC; NTC yields substantially lower critic MSE than LTC and both recover smoothly after mode jumps | Constructive RF and CDCPG do not apply due to missing known single-mode dynamics; MLP and Spectral-SAC underperform or require far more parameters | LTC($n=2$): **231**; NTC($n=2$): 6,293; MLP: 17,409; GNN(total): 33,409; Spectral-SAC: 201,216 |
| Nonlinear Kuramoto ($N=40$) | Undiscounted return (vs. myopic greedy controller) & MC critic MSE | NTC matches or outperforms LTC and all spectral/neural baselines, converging near the greedy controller; critic MSE improves nearly monotonically with $n$ | Under non-quadratic nonlinear dynamics, NTC shows clear expressivity gains over LTC, RF-SAC, and Spectral-SAC | LTC($n=2$): **1,056**; NTC($n=2$): 9,538; RF-SAC: 4,096; MLP: 4,929; Spectral-SAC: 202,496 |
| Large-Scale Scaling ($N\le 1000$) | H200 GPU runtime per epoch & relative optimality gap ($\kappa=\kappa_\pi=2$) | Runtime scales linearly as $O(N)$ and runs faster than RF; maintains near-reference optimality gap up to $N=1000$ on both LQR and switched LQR | RF incurs higher per-epoch runtime than LTC at large $N$ and cannot handle hidden switched LQR | Independent of network size $N$ |

### Ablation Study
Figure 1 and Appendix D systematically validate derivative decay, Taylor order $n$, centroid count $K$, and latent regime discovery:

| Ablation / Analysis | Setup & Metric | Quantitative & Qualitative Findings |
|---|---|---|
| Derivative Graph-Distance Decay (App. D.1) | LQR / switched LQR ($\kappa_\pi\in\{0,1,2,3\}$) and Kuramoto ($N=20, \gamma=0.75, \kappa_\pi=1$); empirical decay fit $\hat{\rho}_p$ | Derivatives at all nonzero orders decay geometrically and far faster than the theoretical bound $\rho$: LQR $\hat{\rho}\in[0.19,0.44]$, switched LQR $\hat{\rho}\in[0.34,0.54]$; Kuramoto $\hat{\rho}_{1,2,3}=0.0332/0.0345/0.0377$ ($R^2\ge 0.987$ vs. theoretical $0.866$) |
| Taylor Order $n\in\{1,2,3\}$ (Fig. 1, App. D.3) | Critic normalized MSE and policy convergence gap across benchmarks | On LQR and switched LQR, $n=1\to 2$ brings a sharp gain and $n=3$ saturates (matching exact quadratic structure, especially for $\kappa_\pi\ge 2$); on non-quadratic Kuramoto, higher $n$ gives near-systematic improvement |
| Centroid Count $K$ Tradeoff (App. D.2) | Kuramoto ($N=6$) held-out $R^2$ vs. $K$; LQR ($N=40$) critic MSE vs. distance to centroid | LTC improves initially with $K$ (smaller radii $\mathcal{R}_p$) then degrades as shared-map misspecification $\bar{\varepsilon}_{\mathrm{lin}}$ dominates (turning over earlier at higher $n$); NTC avoids degradation at large $K$. Error grows with distance to centroid and is attenuated by larger $n$ |
| Latent Regime Alignment (App. D.5) | PCA mode-separation score on hidden switched LQR trajectories ($K=5$) | Even with $\sigma_t$ completely hidden, mode separation increases from **0.35** (uncontrolled) to **0.62** (trained), showing $K$-medians centroids align with latent operating regimes and confirming strong distribution shift that requires periodic refitting |

### Key Findings
- **Polynomial inductive bias yields extreme parameter efficiency**: On LQR and switched LQR, LTC ($n=2$) needs only 231 parameters per agent to match or beat a 17,409-parameter local MLP and a 201,216-parameter Spectral-SAC critic.
- **Empirical locality is far stronger than worst-case theory**: Measured derivative decay rates $\hat{\rho}$ are much smaller than $\gamma^{1/(1+\kappa_\pi)}$ (over 20x tighter on Kuramoto) and stay nearly invariant across derivative orders 1 to 3, explaining why small radii ($\kappa=1,2$) already achieve accurate critic estimation.
- **Complementary regimes for LTC vs. NTC**: LTC excels when local value geometry is close to low-order polynomials, benefiting from fast closed-form LSTD solves; NTC dominates when hidden regimes or strong nonlinearities make a shared affine coefficient map misspecified, especially at larger $K$.

## Highlights & Insights
- **Extending graph locality from values to higher-order derivatives**: Rather than relying solely on the exponential decay of $Q$-values, the paper proves that mixed partial derivatives also decay as $\rho^{d_i(\beta)}$ under expected reward regularity, dismantling the $\Theta(N^n)$ isotropy barrier of classical Taylor representations.
- **Decoupling global regime indexing from local polynomial bases**: Running $K$-medians in the global state space while keeping each critic's monomials strictly $\kappa$-hop local keeps parameter count independent of $N$ while channeling latent global regime information through the cluster index $k(s)$—a pattern directly transferable to partially observable decentralized control with hidden global modes.
- **Distance-sensitive policy-gradient truncation analysis**: Weighting each discarded agent $\ell$ by its exact decay $\rho^{d_G(i,\ell)}$ in Theorem 3 shrinks the truncation floor from $O(\sqrt{N})$ to $O(N^{-1/2})$ whenever $\sum_\ell \rho^{d_G(i,\ell)}=O(1)$, providing a sharper proof technique reusable across localized MARL analyses.

## Limitations & Future Work
- **Well-conditioned LSTD assumption**: Theorem 2 conditions on a uniform lower bound on the minimum singular value of every agent's LSTD matrix, which is enforced empirically via rollout budget and ridge regularization rather than guaranteed end-to-end from exploration.
- **Unknown coefficient misspecification and lack of NTC finite-sample bounds**: The ideal coefficient class is unknown a priori, so controlling $\bar{\varepsilon}_{\mathrm{lin}}$ requires empirical feature design; NTC mitigates this empirically but lacks finite-sample guarantees.
- **Local stationarity and high-dimensional clustering**: Policy optimization only guarantees convergence to a near-stationary point of $J(\theta)$, and global $L_1$ $K$-medians can struggle in very high-dimensional or heterogeneous state spaces, suggesting future work on graph-partitioned or latent-space clustering.
- **Limited graph-topology diversity in experiments**: All three benchmarks use sparse ring graphs (maximum degree $\Delta=2$), leaving the practical cost of the $\Delta^{\kappa(n+1)}$ scaling on dense, irregular, or real-world power/traffic networks untested.

## Related Work & Insights
- **vs Ren et al. (2025b) (RF / Spectral-SAC) & Wang et al. (2026) (CDCPG)**: Those spectral approaches require a known local dynamics map with additive Gaussian noise for their theoretical guarantees (and CDCPG further requires $\kappa\ge \kappa_\pi+1$); this paper is fully model-free with end-to-end finite-sample and near-stationarity guarantees, handles hidden-mode switched LQR, and achieves a tighter truncation bound.
- **vs Maran et al. (2024a, 2024b) (Taylor Representations in Smooth MDPs)**: Prior Taylor-based RL assumes Bellman-operator Mild Smoothness (which fails on switched LQR with discontinuous context transitions) and scales as $\Theta(N^n)$ across $N$ agents; this paper replaces it with empirically stress-testable Expected Reward Regularity and graph-local truncation to $\Theta(|\mathcal{N}_i^\kappa|^n)$ monomials.
- **vs Qu et al. (2020b, 2022) & Olsson et al. (2024)**: Qu et al. established localized value decay and truncated policy gradients for tabular finite MDPs, and Olsson et al. introduced local quadratic critics specialized to LQR; Taylor Centroid generalizes localized model-free RL to continuous nonlinear and hybrid-context networked MDPs.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ First to combine graph locality with higher-order Taylor derivative decay for continuous networked MDPs, unifying model-free learning, scalability, and hidden-regime handling.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Covers LQR, hidden switched LQR, nonlinear Kuramoto, and $N=1000$ scaling alongside strong derivative-decay and centroid ablations, though restricted to ring graphs and lacking summary numerical tables in the main text.
- Writing Quality: ⭐⭐⭐⭐⭐ Clean progression from physical intuition and assumptions to error decompositions, empirical stress tests, and ablations.
- Value: ⭐⭐⭐⭐☆ Establishes a practical, theoretically grounded model-free representation paradigm for large-scale continuous networked control without known dynamics.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Three Steps at a Time: Learning Representations from Action Sequences in Contrastive RL](three_steps_at_a_time_learning_representations_from_action_sequences_in_contrast.md)
- [\[ICLR 2027\] From Dueling Bandits to Episodic MDPs: Learning with Adversarial Preference Feedback](from_dueling_bandits_to_episodic_mdps_learning_with_adversarial_preference_feedb.md)
- [\[NeurIPS 2025\] When Can Model-Free Reinforcement Learning be Enough for Thinking?](../../NeurIPS2025/reinforcement_learning/when_can_model-free_reinforcement_learning_be_enough_for_thinking.md)
- [\[ICLR 2027\] Bilinear World Models: Learning Representations with Structured Dynamics for Efficient Control](bilinear_world_models_learning_representations_with_structured_dynamics_for_effi.md)
- [\[NeurIPS 2025\] Deep RL Needs Deep Behavior Analysis: Exploring Implicit Planning by Model-Free Agents](../../NeurIPS2025/reinforcement_learning/deep_rl_needs_deep_behavior_analysis_exploring_implicit_planning_by_model-free_a.md)

</div>

<!-- RELATED:END -->
