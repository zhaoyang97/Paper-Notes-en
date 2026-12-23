---
title: >-
  [Paper Note] Mapping the Solution-Set Structure of Grokking on Latin Squares
description: >-
  [ICLR 2027][Optimization & Theory][Grokking] Classifies Latin-square tasks by the generalization phase of their entire minimum-norm solution set, proving all finite abelian groups are asymptotically all-good while uniform random Latin squares defeat all observation-based learners.
tags:
  - ICLR 2027
  - Optimization & Theory
  - Grokking
  - Latin Squares
  - Minimum-Norm Endpoints
date: 2026-12-19
content_hash: 7fc22ccba5c2f289
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/optimization/mapping_the_solution-set_structure_of_grokking_on_latin_squares/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/optimization/mapping_the_solution-set_structure_of_grokking_on_latin_squares/) for clean math rendering, diagrams, and cross-venue search.

# Mapping the Solution-Set Structure of Grokking on Latin Squares

**Conference**: ICLR 2027  
**arXiv**: [2610.35036](https://arxiv.org/abs/2610.35036)  
**OpenReview**: [https://openreview.net/forum?id=UqYarTBVar](https://openreview.net/forum?id=UqYarTBVar)  
**Area**: Optimization & Theory  
**Keywords**: Grokking, Latin Squares, Minimum-Norm Solution Set, Implicit Bias, Finite Abelian Groups  
**Web**: [https://en.papernotes.org/ICLR2027/optimization/mapping_the_solution-set_structure_of_grokking_on_latin_squares/](https://en.papernotes.org/ICLR2027/optimization/mapping_the_solution-set_structure_of_grokking_on_latin_squares/)  

## TL;DR
This paper reframes grokking from single-run training dynamics to a task-level classification of the entire minimum-norm solution set on Latin-square relabelling orbits, proving that every finite abelian group family is asymptotically all-good whereas uniformly random Latin squares defeat any observation-based learner, and showing empirically at composite order that networks recover coarse factor quotients before exact labels.

## Background & Motivation
Grokking refers to delayed generalization in which a neural network first memorizes its training split while staying near chance on held-out inputs, and then abruptly generalizes long after zero training error. Most prior investigations—from Fourier circuit analyses and progress measures (Nanda et al., 2023) to circuit-competition and delay-law theories—examine individual training trajectories and the time spent in the memorization plateau. Yet observing a single run that generalizes only proves that *some* generalizing solution exists; it does not tell us whether *every* solution that weight-decay-driven late-stage optimization could converge to will generalize.

Addressing this question at the task level runs into two conceptual obstacles. First, surface representations can be deeply misleading: modular addition $x+y \bmod q$ looks sparse and linear as a polynomial over $\mathbb{F}_q$, yet merely permuting its row, column, and output labels turns it into a dense, near-maximal-degree polynomial indistinguishable in sparsity and degree from a random Latin square. Second, under partial observations, many distinct networks can achieve the global minimum parameter norm while interpolating the observed cells, and finite-horizon SGD runs neither certify membership in this minimum-norm set nor measure its worst-case held-out accuracy.

To isolate task structure from both optimization timing and coordinate artifacts, the authors model pairwise classification tasks as edge colourings of the complete bipartite graph $K_{q,q}$, restrict to Latin squares as a structured family, and quotient out relabellings. **Core idea: map each Latin-square orbit to a three-phase probability profile (all-good, mixed, no-good) over its entire minimum-norm endpoint set, and establish a colouring-independent carrier criterion paired with a one-sided notch lemma that reduces universal endpoint generalization to a competition between a mask-independent atlas count and large-deviation concentration.**

## Method

### Overall Architecture
The framework takes a pairwise task $C:[q]^2 \to [q]$ observed on a uniformly random fixed-size mask $\Omega$ of density $\alpha \in (0,1)$, and studies a bias-free (with an $L_2$-regularized bias extension in Appendix B.2) one-hidden-layer ReLU pair-embedding network $F_\theta(u,v) = A\,\mathrm{ReLU}(W(E_U(u)+E_V(v)))$ with embedding dimension $d_q = 2q+1$ and width $h_q = q^2$. Rather than tracking one SGD trajectory, the analysis targets the entire set $\mathcal{S}_q(\mathcal{D})$ of global minimum-$L_2$-norm interpolators satisfying unit multiclass margins on $\Omega$. By folding the embedding and hidden weights into a single reduced matrix, proving relabelling invariance across orbits, and evaluating worst- and best-case held-out accuracy across $\mathcal{S}_q(\mathcal{D})$, the paper places each task orbit on the two-dimensional phase simplex. It then locates two opposite poles using an explicit character-based carrier plus an atlas-counting notch for abelian groups, and a permanent-based counting obstruction for uniform Latin squares.

### Key Designs

**1. Three Coordinates on Latin Squares and Orbit Invariance: Separating Task Structure from Polynomial Complexity**

Informal explanations often attribute the learnability of modular addition to its low-degree, two-term polynomial form. The paper clarifies that a label table $C \in \mathcal{C}_q$, a $q$-edge-colouring of $K_{q,q}$, and (at prime-power order $q$) the unique reduced polynomial $P_C \in \mathbb{F}_q[X,Y]$ are simply three coordinates of the same object; the table is Latin if and only if the edge colouring is proper, meaning each colour class is a perfect matching. Permuting rows, columns, or output symbols—and optionally swapping the two inputs—defines colouring isomorphism (relabelling).

For the pair-embedding network, any relabelling is realized exactly by permuting the rows of $E_U$, $E_V$, and the output head $A$ (plus swapping $E_U$ and $E_V$ under transposition). Because these operations preserve the Frobenius norm, the margin constraints, and the uniform mask law, they induce a norm-preserving bijection between endpoint sets that preserves cellwise strict accuracy. Consequently, the phase profile is a well-defined map on relabelling orbits $[C] \in \mathcal{Q}_q$, whereas polynomial support density and degree are not orbit invariants—a dense, degree-190 relabelling of $x+y \bmod 97$ has the exact same endpoint-set phase as unmodified addition.

**2. Reduced Product Norm and the Three-Phase Simplex: Quantifying over the Entire Solution Set**

To make the entire solution set analytically tractable, the authors stack the two embedding tables into $\Phi$ and form $Z = W\Phi$, writing $F_\theta(x) = A\,\mathrm{ReLU}(Z\xi_x)$ with cell indicator $\xi_{(u,v)} = e_u + e_{q+v}$. Using the nuclear-norm factorization identity and the positive homogeneity of ReLU, they show that minimizing $\tfrac{1}{2}\|\theta\|^2$ under observed unit margins is equivalent to minimizing the reduced product $J(F) = \inf\{\|A\|_F\|Z\|_*\}$, with optimal value $V_* = \tfrac{3}{2}J_*^{2/3}$ and balanced factors $\|A\|_F^2 = \|W\|_F^2 = \|\Phi\|_F^2 = J_*^{2/3}$ at every global minimizer.

For a fixed held-out accuracy threshold $\tau \in (0,1)$, the paper evaluates the extremal strict accuracies over the entire endpoint set: $A_q^- = \min_{\mathcal{S}_q} \mathrm{Acc}_T$ and $A_q^+ = \max_{\mathcal{S}_q} \mathrm{Acc}_T$ (counting score ties as errors). Every observed instance falls into one of three mutually exclusive phases: *all-good* ($A_q^- \ge \tau$), *mixed* ($A_q^+ \ge \tau > A_q^-$), or *no-good* ($A_q^+ < \tau$). Averaging over the random mask $\Omega$ produces the task's phase profile $\Pi_{q,\tau}([C]) = (p_{q,\tau}^\forall, p_{q,\tau}^{\mathrm{mix}}, p_{q,\tau}^\varnothing)$ in the simplex $\Delta_2$, turning task-level grokking into the classification of the map $\mathcal{Q}_q \to \Delta_2$.

**3. Colouring-Independent Carrier Criterion and One-Sided Notch Lemma: Universal Generalization via Counting vs. Concentration**

Proving $A_q^- \xrightarrow{P} 1$ is challenging because an adversary may inspect the random mask $\Omega$ before selecting the worst minimizer in $\mathcal{S}_q(\mathcal{D})$. The authors decouple the proof into a task-specific *carrier* and a colouring-independent *one-sided notch*. A full-grid carrier is a width-at-most-$q^2$ network $F_q^\star$ whose truth–rival gaps lie in $[1, \Gamma_q]$ everywhere on $X_q$ and whose cost satisfies $\Gamma_q J_{\mathrm{car},q} = o(q^{5/4}/\sqrt{\log q})$, thereby capping the optimal norm $J_*$ on every mask. For any finite abelian group $G_q$, sampling $O(\log q)$ non-trivial characters via Hoeffding's inequality and approximating cosine/sine products with a piecewise-linear ReLU surrogate yields a carrier of width $O(\log q)$, gaps in $[1, 9]$, and product norm $O(q\sqrt{\log q})$.

Given any minimum-norm endpoint $F$, the difference table $D = \Gamma_q F - F_q^\star$ has non-negative margins on every observed cell, yet exhibits a reverse margin of at least $1$ on every held-out error (including ties). Before the mask is drawn, the notch lemma constructs a deterministic atlas $\mathcal{H}_q$ of suspect error-cell sets by splitting $Z$ at rank $\lceil\sqrt{q}\rceil$, applying Maurey Hilbert-space sampling to the core and tail, covering the core via $\ell_\infty$ linear-class integer codes, and enumerating ternary polynomial sign patterns. Under the norm budget, $\log|\mathcal{H}_q| = o(N)$, while any fixed suspect set of size $\ge \beta N/2$ misses a uniform mask with probability at most $e^{-cN}$. A union bound yields

$$\mathbb{P}(\exists\ \text{harmful low-norm table}) \le |\mathcal{H}_q| e^{-cN} = \exp\bigl(\log|\mathcal{H}_q| - cN\bigr) \longrightarrow 0$$

ruling out all bad endpoints simultaneously and placing every finite abelian group family at the all-good vertex $(1,0,0)$. The proof extends to $L_2$-regularized hidden and output biases (with reduced cost $O(q^{7/6}(\log q)^{1/3})$). The authors further formulate Conjecture 5.1 (robust margin necessity): any deterministic Latin family that is asymptotically all-good at every fixed $\alpha \in (0,1)$ should admit mask-independent carriers of product norm $o(q^{3/2})$ that achieve unit margin outside $o(N)$ exceptional cells.

**4. Uniform Latin Counting Obstruction and Composite-Order Factor Probes: Mapping the Opposite Pole and Open Region**

At the opposite pole, the proof requires no network geometry. For a fixed mask of size $n_q = \lfloor \alpha N \rfloor$, observed labels take at most $q^{n_q}$ values, and for each dataset any deterministic learner's prediction table covers at most $\sum_{i=0}^r \binom{N-n_q}{i}(q-1)^i$ tables within Hamming distance $r = \lfloor(1-\tau)(N-n_q)\rfloor$. Meanwhile, building a Latin square row by row and applying the van der Waerden permanent lower bound to the doubly stochastic incidence matrix at each step shows $|\mathcal{L}_q| \ge (q/e^2)^{q^2}$. Taking the ratio bounds every observation-based learner uniformly:

$$P_{q,\tau}^{\mathsf{A}}(\mathsf{M}_{\mathrm{unif}}) \le (2e^2)^N q^{-\tau(1-\alpha)N} \longrightarrow 0$$

which implies that tasks with non-negligible all-good mass have vanishing uniform measure. To probe the uncharted region between these poles—non-abelian groups such as $\mathrm{Dih}_{64}$ and non-group products such as $C_2^k \times R_{64/2^k}$—the paper evaluates composite-order ($q=64$) tasks not only on exact 64-way accuracy but also on *factor quotients* (2-, 4-, and 8-way label projections), paired with nested coverage masks and subspace-ablation interventions.

### Loss & Training
All experiments train the theoretical architecture ("PairMLP": separate row/column embeddings in $\mathbb{R}^{128}$, a single width-$512$ ReLU hidden layer, and a linear $q$-class head, with hidden and output biases) using full-batch momentum SGD in float64 for $80{,}000$ updates (learning rate $0.03$, momentum $0.9$, weight decay $0.001$ on all embeddings, weights, and biases) to minimize cross-entropy loss. The $q=97$ orbit comparison uses a uniform random split of $2823/9409$ cells ($\approx 30\%$); the $q=64$ sweeps use label-stratified masks of $832$, $1216$, and $1664$ cells out of $4096$ (nominal $20\%$, $30\%$, and $40\%$), nested by prefix order for the coverage experiments.

## Key Experimental Results

### Main Results
At $q=97$ ($30\%$ uniform mask), ten random relabellings of cyclic addition ("hidden addition", 30 runs total) reconstruct to reduced polynomials over $\mathbb{F}_{97}$ with $9108$–$9134$ nonzero terms ($96.97\%$ median support) and total degree $190$, matching eight sequential random-matching Latin controls ($9107$–$9127$ terms, degree $190$). Despite this dense appearance, 30/30 hidden-addition runs transition and reach a median held-out accuracy of $1.000$ (range $0.9690$–$1.000$), whereas 0/24 sequential-Latin controls transition and end at median accuracy $4.56 \times 10^{-4}$.

At composite order $q=64$ under nominal $30\%$ label-stratified coverage (6 runs per family), abelian, non-abelian, and non-group product families behave as follows:

| Latin Family | Algebraic Type | Transitions | Median Exact Acc. | Runs $\ge 0.99$ |
|---|---|---|---|---|
| $C_2^6$ | Elementary abelian 2-group | 6/6 | 1.000 | 6/6 |
| $C_{64}$ | Cyclic group | 6/6 | 0.949 | 3/6 |
| $C_8 \times C_8$ | Non-cyclic abelian group | 6/6 | 0.941 | 2/6 |
| $\mathrm{Dih}_{64}$ | Non-abelian dihedral group | 6/6 | 0.870 | 1/6 |
| $C_8 \times R_8$ | Group $\times$ random Latin product | 4/6 | 0.231 | 1/6 |

### Ablation Study
Tracking label resolution across nested masks at $q=64$ reveals that coarse factor quotients saturate a full coverage level before exact label recovery:

| Family | Resolution | 20% Coverage | 30% Coverage | 40% Coverage | Note |
|---|---|---|---|---|---|
| $C_2^3 \times R_8$ | Binary factor quotient | 0.948 | 0.999 | 1.000 | Coarse factor near-saturated at 20% |
| $C_2^3 \times R_8$ | 4-way factor quotient | 0.846 | 0.998 | 1.000 | Saturates at 30% |
| $C_2^3 \times R_8$ | 8-way factor quotient | 0.398 | 0.998 | 1.000 | Transitions by 30% |
| $C_2^3 \times R_8$ | Exact (64-way) | 0.0169 | 0.882 | 0.985 | Lags coarse factors by one level |
| $C_2^2 \times R_{16}$ | Binary factor quotient | 0.495 | 0.982 | 0.992 | Recovers binary factor at 30% |
| $C_2^2 \times R_{16}$ | 4-way factor quotient | 0.344 | 0.960 | 0.984 | Exact accuracy still near chance |
| $C_2^2 \times R_{16}$ | Exact (64-way) | 0.00184 | 0.0189 | 0.376 | Larger random residual delays exact fit |

In the designated-factor sweep at nominal $30\%$ coverage, replacing $C_{32}$ with random $R_{32}$ in $C_2 \times R_{32}$ collapses exact median accuracy to $0.00330$ while binary factor-quotient accuracy stays at $0.9816$ (pure $R_{64}$ achieves $0.00069$ exact accuracy). Separately, sweeping modular addition over $q \in \{47, 79, 113, 211\}$ shows that the empirical fraction $\hat{\alpha}_q$ needed for all five seeds to hit $1.000$ drops steadily from $0.33$ to $0.25$, $0.23$, and $0.20$.

### Key Findings
- **Orbit structure, not polynomial sparsity, governs grokking**: Hidden addition matches random Latin controls in both polynomial support (~97%) and degree (190) yet reliably groks. A variance-components decomposition of transition midpoints attributes roughly $93\%$ of variance to the optimization seed and only $7\%$ to the relabelling task seed ($F(9,20)=1.22, p \approx 0.33$).
- **Generalization extends beyond abelian groups**: Non-abelian $\mathrm{Dih}_{64}$ transitions in 6/6 runs (median $0.870$), and the non-group product $C_8 \times R_8$ reaches $0.9924$ on one run, showing that finite abelian groups are a sufficient—not exhaustive—family for strong generalization.
- **Coarse factor recovery reflects genuine internal structure**: On $C_2^2 \times R_{16}$, individual runs spontaneously align with different isomorphic binary quotient directions (e.g., $0.4559$ on the prespecified direction vs. $0.9858$ on an alternate one). Linear probes and classifier-component ablation confirm that removing the recovered factor subspace degrades behaviour far more than removing matched random subspaces.
- **Critical observation fraction declines with order**: The empirical all-seeds threshold for modular addition drops from $0.33$ at $q=47$ to $0.20$ at $q=211$, qualitatively consistent with the existence of vanishing $\alpha_q \downarrow 0$ schedules and the atlas-suggested scaling $\alpha_q \gg (\log q)^3 / \sqrt{q}$.

## Highlights & Insights
- **Elevating grokking from single runs to solution-set phases**: By quantifying over the entire minimum-norm set via $A_q^-$ and $A_q^+$, the paper cleanly separates whether a task *guarantees* generalization from whether a particular optimizer happens to find a good basin.
- **Decoupled carrier-plus-notch proof architecture**: Isolating all algebraic structure inside a single low-norm full-grid carrier while keeping the atlas-counting notch completely colouring-independent allows the cyclic Fourier proof to generalize seamlessly to every finite abelian group simply by swapping in group characters.
- **Clean refutation of polynomial-sparsity heuristics**: The $q=97$ relabelling comparison provides a sharp empirical and theoretical reminder that coordinate-dependent complexity metrics fail whenever the network architecture is permutation-equivariant in its embedding and output layers.
- **Factor-quotient resolution as a diagnostic coordinate**: Measuring accuracy along a lattice of coarse label quotients uncovers partial generalization invisible to exact-match accuracy, offering a transferable probe for compositional algorithmic tasks and multi-stage capability emergence.

## Limitations & Future Work
- **Gap between theoretical endpoints and finite training**: The theorems govern global minimum-norm minimizers at growing width $h_q=q^2$ and $q \to \infty$, whereas experiments use fixed-size ($d=128, h=512$) finite-step SGD and inspect one predictor per run without certifying global minimality or measuring the full endpoint phase.
- **Mixed phase and non-abelian carriers remain open**: Whether uniform random Latin squares sit purely at no-good or carry non-vanishing mixed mass—and whether any Latin family exhibits non-trivial mixed mass at all—is unresolved. Extending carriers to non-abelian groups faces $d_\pi^3$ product terms and dimension-dependent approximation error from higher-dimensional irreducible representations.
- **Carrier necessity is still conjectural**: The authors note a four-cell Latin-trade counterexample showing that the sufficient $\Gamma J_{\mathrm{car}} = o(q^{5/4}/\sqrt{\log q})$ budget is not necessary, motivating their relaxed $o(q^{3/2})$ robust-carrier conjecture without $\Gamma$, yet proving necessity remains open because high accuracy alone does not yield quantitative margin lower bounds.
- **Narrow architectural scope**: Under the same SGD and weight-decay protocol, 16 Transformer runs failed to reach sustained training memorization within $80{,}000$ updates and could not be compared as endpoints; extending solution-set phase analysis to attention architectures and non-uniform masks is left for future work.

## Related Work & Insights
- **vs Nanda et al. (2023) / Gromov (2023)**: Prior mechanistic interpretability work uncovered Fourier multiplication circuits and progress measures in single trained models on modular addition; this paper formalizes and costs those circuits as explicit carriers to prove that *every* minimum-norm endpoint generalizes across all finite abelian groups, though it does not model training-time delay dynamics.
- **vs Mohamadi et al. (2024) / Lyu et al. (2024)**: Earlier theoretical analyses proved generalization or grokking for modular addition under quadratic activations or early/late implicit-bias dichotomies; this work operates in a standard ReLU pair-embedding network, extracts a colouring-independent carrier criterion, and pairs it with a learner-independent counting obstruction for uniform Latin squares.
- **vs Gu et al. (2025)**: That study investigates accuracy ceilings and embedding dynamics in trained Transformers under structured masks, highlighting how training distributions couple the ceiling and delay; this paper formalizes the ceiling as a worst-case endpoint-set phase under uniform masks, cleanly isolating endpoint structure while leaving ceiling–delay coupling open.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Reframing grokking around the three-phase profile of the entire minimum-norm solution set on Latin-square orbits is original and conceptually sharp.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ The $q=97$ relabelling controls, $q=64$ algebraic sweeps, nested masks, and intervention audits are carefully executed and transparently documented, though finite training cannot directly certify global minimum-norm membership and Transformer baselines did not converge.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear mathematical formulation, disciplined separation between what theory proves and what finite experiments suggest, and well-structured proofs.
- Value: ⭐⭐⭐⭐⭐ Provides a reusable theoretical lens (carrier vs. mask-independent atlas) and a concrete open-problem agenda for understanding when minimum-norm interpolation forces generalization.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Mapping the Emergence of Regularization-Driven Dynamics in Grokking](mapping_the_emergence_of_regularization-driven_dynamics_in_grokking.md)
- [\[ICLR 2027\] Traversing the solution space of neural networks with Hessian Null Space Continuation](traversing_the_solution_space_of_neural_networks_with_hessian_null_space_continu.md)
- [\[CVPR 2026\] Mapping Networks](../../CVPR2026/optimization/mapping_networks.md)
- [\[ICLR 2027\] Moment-Accurate Gaussian Mixtures for Constant-Step Stochastic Approximation](moment-accurate_gaussian_mixtures_for_constant-step_stochastic_approximation.md)
- [\[ICLR 2027\] Steering Diffusion Models to Rare Events with Sequential Monte Carlo](steering_diffusion_models_to_rare_events_with_sequential_monte_carlo.md)

</div>

<!-- RELATED:END -->
