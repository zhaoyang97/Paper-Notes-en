---
title: >-
  [Paper Note] Solving Robust POMDPs with Omega-regular Objectives via Partially Observable Stochastic Games
description: >-
  [ICLR 2027][Reinforcement Learning][Robust POMDPs] Establishes polynomial-time bidirectional semantic equivalence between (s,a)-rectangular polytopic RPOMDPs and POSGs under omega-regular objectives, mapping out the complete complexity landscape for RMDPs, one-sided RPOMDPs, and two-sided RPOMDPs.
tags:
  - ICLR 2027
  - Reinforcement Learning
  - Robust POMDPs
  - Omega-regular Objectives
  - Partially Observable Stochastic Games
date: 2026-12-19
content_hash: ac7df0a7332afb5c
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/reinforcement_learning/solving_robust_pomdps_with_omega-regular_objectives_via_partially_observable_sto/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/reinforcement_learning/solving_robust_pomdps_with_omega-regular_objectives_via_partially_observable_sto/) for clean math rendering, diagrams, and cross-venue search.

# Solving Robust POMDPs with Omega-regular Objectives via Partially Observable Stochastic Games

**Conference**: ICLR 2027  
**arXiv**: [2608.24986](https://arxiv.org/abs/2608.24986)  
**OpenReview**: [https://openreview.net/forum?id=PMq14jTY5H](https://openreview.net/forum?id=PMq14jTY5H)  
**Area**: Reinforcement Learning  
**Keywords**: Robust POMDPs, Omega-regular Objectives, Partially Observable Stochastic Games, Computational Complexity, Parity Games  
**Web**: [https://en.papernotes.org/ICLR2027/reinforcement_learning/solving_robust_pomdps_with_omega-regular_objectives_via_partially_observable_sto/](https://en.papernotes.org/ICLR2027/reinforcement_learning/solving_robust_pomdps_with_omega-regular_objectives_via_partially_observable_sto/)  

## TL;DR
This paper proves for the first time a polynomial-time bidirectional semantic equivalence between $(s,a)$-rectangular polytopic Robust POMDPs (RPOMDPs) and Partially Observable Stochastic Games (POSGs) under general $\omega$-regular objectives, deriving a comprehensive computational complexity landscape for RMDPs, one-sided RPOMDPs, and two-sided RPOMDPs across four standard analysis problems.

## Background & Motivation
Partially observable Markov decision processes (POMDPs) are a foundational model for sequential decision making under imperfect state observability, yet classical algorithms assume exact transition probabilities are known. In real-world systems, transition models are typically estimated from finite data and carry inherent uncertainty; Robust MDPs (RMDPs) and Robust POMDPs (RPOMDPs) address this by letting an adversarial environment choose transition distributions from an uncertainty set. However, existing algorithmic work on RMDPs and RPOMDPs overwhelmingly targets scalar reward objectives—such as expected discounted-sum or long-run average rewards—which cannot express logical correctness properties required in safety-critical domains like autonomous driving (reach-avoid) or control (stability). In formal methods, these specifications are captured by linear temporal logic (LTL) and more generally by $\omega$-regular objectives, represented canonically as parity conditions.

While prior studies on reward objectives (e.g., Chatterjee et al., 2024; Bovy et al., 2024) established one-way reductions from R(PO)MDPs to stochastic games or POSGs, the theoretical landscape for $\omega$-regular objectives has remained sparse: prior RMDP work either restricts uncertainty sets to intervals or examines only probability-1 / limit-sure satisfaction without tight complexity bounds, and RPOMDPs under $\omega$-regular objectives had not been studied at all. A deeper technical barrier blocks naive bidirectional equivalence: in an alternating-control POSG (ac-POSG), after the max-player takes an action, the min-player observes the resulting min-state before choosing its move; in an RPOMDP, by contrast, once the agent picks an action, the environment must immediately select a transition distribution from the current state-action polytope with no intervening observation. This timing asymmetry makes the reverse reduction (POSG to RPOMDP) appear infeasible at first glance and prevents directly transferring lower bounds and undecidability results from POSGs to RPOMDPs.

Targeting $(s,a)$-rectangular polytopic uncertainty sets (which subsume interval and $L^1$ uncertainty models) under general $\omega$-regular objectives, this paper aligns RPOMDPs and ac-POSGs at the semantic level in both directions. **Core idea: combine a forward vertex-unfolding reduction with a two-step reverse construction—a Pre-min dummy-state transformation followed by polytope folding—and a polynomial gadget compiling factored prescriptions into ordinary observation-based strategies, establishing polynomial-time equivalence between RPOMDPs and classical POSGs across sure, almost-sure, limit-sure, and quantitative $\omega$-regular analyses.**

## Method

### Overall Architecture
The paper studies $(s,a)$-rectangular polytopic RPOMDPs under dynamic uncertainty semantics, where each state-action uncertainty set $P(s,a)$ is given explicitly as the convex hull of a finite vertex set $V_{s,a}$, and both the agent and the environment act solely on their respective observation histories. Any $\omega$-regular objective is encoded via a state priority function $p: S \to \{0,1,\dots,d\}$ under the parity acceptance condition (a play wins iff the minimum priority visited infinitely often is even). The technical framework forms a closed bidirectional loop: a forward linear-time reduction maps an RPOMDP to an alternating-control POSG (ac-POSG) to import upper bounds; a two-step reverse reduction first inserts dummy states to synchronize observation timing and then folds min-states into uncertainty polytopes to import lower bounds and undecidability; finally, a prescription compilation gadget and a broadcast embedding bridge the factored-prescription ac-POSGs with the ordinary POSGs studied in classical literature (Chatterjee et al., 2013).

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400, 'subGraphTitleMargin': {'top': 8, 'bottom': 16}}}}%%
flowchart TD
    A["(s,a)-Rectangular Polytopic RPOMDP"] --> B["RPOMDP-to-ac-POSG Reduction<br/>Unfold (s,a) pairs into min-states"]
    B --> C["Prescription-to-Ordinary Compilation<br/>k-stage padded gadget / class-constant embedding"]
    C --> D["Classical Ordinary POSG Complexity<br/>Upper bounds / lower bounds / undecidability"]
    D -->|Transfer lower bounds| E["Pre-min Transformation<br/>Insert dummy max-states before min-states"]
    E --> F["Pre-min POSG-to-RPOMDP Folding<br/>Collapse min-actions into polytope vertices"]
    F --> G["Complete ω-Regular Complexity Landscape<br/>RPOMDP / 1s RPOMDP / RMDP"]
```

### Key Designs

**1. RPOMDP-to-ac-POSG Reduction: Unfolding polytopic uncertainty into a turn-based two-player game**

To express the single-step RPOMDP interaction—where the agent chooses an action and the environment selects an arbitrary convex combination inside $P(s,a)$—within a standard game model, the authors construct a linear-size alternating-control POSG (ac-POSG). The max-states coincide with the original RPOMDP states $S$, while the min-states consist of all effective state-action pairs $(s,a)$. From a max-state $s$, playing action $a$ transitions deterministically to min-state $(s,a)$; at $(s,a)$, the min-player's effective actions are precisely the vertices $V_{s,a}$ of the local polytope $P(s,a)$, and selecting a vertex $v \in V_{s,a}$ transitions to the next max-state according to distribution $v$.

The key mechanism is that randomized min-strategies exactly realize the continuous polytope: randomizing over $V_{s,a}$ with weights $\lambda \in \Delta(V_{s,a})$ induces the barycenter distribution $\sum_{v \in V_{s,a}} \lambda(v)v \in P(s,a)$, spanning the entire convex hull. Both players inherit the observation and priority $p(s)$ of $s$ at $(s,a)$, so every lifted play merely repeats consecutive priorities without altering the $\liminf$ that governs parity acceptance. By induction over finite-prefix cylinder sets (Appendix B), the authors prove exact preservation of induced probability measures and game values:

$$\operatorname{Val}_{\mathcal{M}}(W) = \operatorname{Val}_{\mathcal{G}}(W')$$

Consequently, sure, almost-sure, limit-sure, and quantitative analyses reduce in linear time under the explicit vertex representation (Theorem 3.1).

**2. Pre-min Transformation: Synchronizing observation timing via dummy max-states**

The reverse reduction from ac-POSGs to RPOMDPs faces an information-timing mismatch: in an ac-POSG, after a max-action is taken, the game transitions stochastically to a min-state $t$ and the min-player observes $\mathcal{Z}_{\mathsf{min}}(t)$ before acting; in an RPOMDP, the environment commits to a distribution from $P(s,a)$ immediately after the agent picks $a$, without seeing an intermediate observation. Naively absorbing min-actions into the max-state's uncertainty set would deprive the environment of the min-player's observation of the landed state.

To resolve this discrepancy without changing strategic power, Step 1 constructs an intermediate Pre-min-transformed POSG $\mathcal{G}'$ by inserting a fresh dummy max-state $d_s$ immediately before every min-state $s \in S_{\mathsf{min}}$. All max-transitions $\delta(s_1,a_1)(s_2)$ are redirected to $d_{s_2}$, and $d_s$ has a sole effective action $\top$ leading deterministically to $s$ (all other globally enabled actions lead to a max-losing absorbing state). Crucially, $d_s$ exposes fresh copies of $s$'s observations ($o^{\dagger}_{\mathcal{Z}_{\mathsf{max}}(s)}$ and $o^{\#}_{\mathcal{Z}_{\mathsf{min}}(s)}$) and shares priority $p'(d_s) = p(s)$. Every play now cycles strictly through $S_{\mathsf{max}} \to D \to S_{\mathsf{min}}$: neither player gains extra strategic power, yet the min-player's observation of $s$ is now already available one step earlier at $d_s$. This linear-time transformation preserves supported plays, probabilities, game values, and memory classes exactly (Lemma 3.2).

**3. Pre-min POSG-to-RPOMDP Folding: Collapsing min-states into dummy-state uncertainty polytopes**

In the Pre-min-transformed game $\mathcal{G}'$, every min-state $s \in S_{\mathsf{min}}$ is entered exclusively from its dedicated dummy state $d_s$ via the forced action $\top$, and the min-player's sole role at $s$ is to pick a randomized action over $A_{\mathsf{min}}(s)$, inducing a convex combination $\sum_{a} \alpha_a \delta'(s,a)$. This mirrors the exact role of an RPOMDP environment choosing a distribution from a convex polytope at $(d_s, \top)$.

Step 2 therefore eliminates all min-states and retains only $S_{\mathfrak{R}} = S_{\mathsf{max}} \cup D$ with actions $A_{\mathsf{max}} \cup \{\top\}$. At original max-state-action pairs $(s,a)$, the uncertainty polytope is a singleton $\{\delta'(s,a)\}$, fixing the original stochastic transition with no adversarial freedom. At dummy pairs $(d_s, \top)$, the uncertainty polytope is defined as the convex hull of $V_{d_s, \top} = \{\delta'(s, a') : a' \in A_{\mathsf{min}}(s)\}$. Because the environment already receives the observation copy of $s$ upon reaching $d_s$, environment strategies correspond bijectively to min-strategies in $\mathcal{G}'$, and restricting the priority function to $S_{\mathfrak{R}}$ preserves the parity objective. Composing Steps 1 and 2 yields a polynomial-time (in fact linear-time) reduction from ac-POSGs to RPOMDPs across all four analysis problems (Lemma 3.3, Theorem 3.4).

**4. Prescription-to-Ordinary Compilation: Bridging factored environment assignments with classical POSGs**

A subtle semantic gap separates RPOMDP environment strategies from classical POSG min-strategies: even when an RPOMDP environment only sees observation $o$, its transition assignment specifies a local distribution for every state compatible with $o$, because uncertainty polytopes vary across states. In ac-POSGs, this corresponds to a *factored prescription* that assigns a separate action distribution to each min-state in the observation class $S_{\mathsf{min}}(o)$, whereas ordinary POSG strategies (Chatterjee et al., 2013) output a single distribution shared across the entire observation class. Through a counterexample (Example 2), the authors show that factored prescriptions are strictly more expressive than ordinary strategies whenever $|S_{\mathsf{min}}(o)| > 1$.

To transfer complexity bounds rigorously in both directions (Appendix A), the authors construct two bridges. For **upper bounds**, Lemma A.3 compiles an ac-POSG $\mathcal{G}$ with factored prescriptions into an ordinary ac-POSG $\mathcal{G}^c$ by unfolding each min-state $t$ into $k = \max_o |S_{\mathsf{min}}(o)|$ sequential selection stages alternating with forced max-moves ($\top$). At stage $i$, an ordinary min-strategy declares its action for the $i$-th state in the observation class, but only the declaration matching the true state index $j(t)$ is latched into a register $\beta$ and executed at the exit state $D(t,\beta)$ via a fresh forced action $b_0$. Classes smaller than $k$ are padded with forced $b_0$ stages to uniform length $k$ so the max-player cannot infer class size from gadget duration. This compilation uses $O(n + km(b+1))$ states and preserves exact memory-state counts. For **lower bounds**, Lemma A.4 embeds ordinary POSG strategies zero-cost via broadcasting into the class-constant subclass of prescriptions; when the min-player has full observation ($k=1$, corresponding to 1s RPOMDPs and RMDPs), both strategy classes coincide identically.

### A Worked Example
Examples 1 and 2 in the paper illustrate both the expressiveness gap and how the compiled gadget resolves it. Consider a game where initial max-state $s_0$ has a single action $a$ transitioning with probability $1/2$ each to two min-states $t_1, t_2$ sharing observation $o$, with min-actions $\{L, R\}$. From $t_1$, $L$ leads to winning state $\mathsf{good}$ and $R$ to losing state $\mathsf{bad}$; from $t_2$, the outcomes are flipped ($L \to \mathsf{bad}$, $R \to \mathsf{good}$). Under an ordinary min-strategy $\widehat{\pi}(oh)=(q, 1-q)$, errors at $t_1$ and $t_2$ cancel for every $q \in [0,1]$, locking the max-player's winning probability at $\frac{1}{2}(q \cdot 1 + (1-q)\cdot 0) + \frac{1}{2}(q \cdot 0 + (1-q)\cdot 1) = \frac{1}{2}$. With a factored prescription, however, the min-player assigns $R$ to $t_1$ and $L$ to $t_2$, driving the game value down to $0$.

In the compiled ordinary game $\mathcal{G}^c$ (suppose another observation class sets the global padding length to $k=3$, while $S_{\mathsf{min}}(o)=\{t_1, t_2\}$ has size $k_o=2$), a play entering $t_2$ traverses three fixed stages: Stage 1 queries the action for $t_1$ (discarded on the $t_2$ branch, leaving register $\beta = \bot$); Stage 2 queries the action for $t_2$ (e.g., $\{L \mapsto 0.3, R \mapsto 0.7\}$) and records the drawn action in $\beta$; Stage 3 executes the forced padding action $b_0$; finally, the exit state $D(t_2, \beta)$ executes $\delta(t_2, \beta)$ on $b_0$, replicating the exact distribution of the factored prescription using only ordinary observation-based strategies.

## Key Experimental Results
This is a purely theoretical complexity paper without empirical benchmarks; its primary deliverables are the complete complexity classification derived via the bidirectional equivalence (Table 1 in the paper) and the structural overhead/preservation guarantees of each reduction step.

### Main Results
The table below summarizes the computational complexity results obtained by transferring classical POSG bounds (Chatterjee et al., 2013; Chatterjee et al., 2004) through the RPOMDP $\leftrightarrow$ POSG equivalence (`-c` denotes completeness; other entries denote upper bounds across full-observability RMDPs, agent-only partial-observability 1s RPOMDPs, and two-sided RPOMDPs):

| Analysis Type | Objective | RMDP | 1s RPOMDP | RPOMDP |
|---|---|---|---|---|
| Sure Winning | Safe / Reach | Linear-time | EXPTIME-c | EXPTIME-c |
| Sure Winning | Büchi / co-Büchi | Quad-time | EXPTIME-c | EXPTIME-c |
| Sure Winning | General $\omega$-regular | $\text{NP} \cap \text{coNP}$ | EXPTIME-c | EXPTIME-c |
| Almost Sure Winning | Safe | Linear-time | EXPTIME-c | EXPTIME-c |
| Almost Sure Winning | Reach | Linear-time | EXPTIME-c | Open |
| Almost Sure Winning | Büchi | Quad-time | EXPTIME-c | Open |
| Almost Sure Winning | co-Büchi | Quad-time | Undecidable | Undecidable |
| Almost Sure Winning | General $\omega$-regular | $\text{NP} \cap \text{coNP}$ | Undecidable | Undecidable |
| Limit Sure Winning | Safe | Linear-time | EXPTIME-c | EXPTIME-c |
| Limit Sure Winning | Reach | Linear-time | Undecidable | Undecidable |
| Limit Sure Winning | Büchi / co-Büchi | Quad-time | Undecidable | Undecidable |
| Limit Sure Winning | General $\omega$-regular | $\text{NP} \cap \text{coNP}$ | Undecidable | Undecidable |
| Quantitative Winning | Safe / Reach / Büchi / co-Büchi / $\omega$-regular | $\text{NP} \cap \text{coNP}$ | Undecidable | Undecidable |

### Ablation Study
The table below breaks down the model-size overhead, memory-class preservation, and semantic role of each transformation in the equivalence chain (Theorems 3.1 & 3.4, Lemmas 3.2, 3.3, A.2–A.4, and Example 2):

| Transformation / Semantic Setting | Model Size Overhead | Memory Preservation | Key Theoretical Note |
|---|---|---|---|
| RPOMDP $\to$ ac-POSG (Thm. 3.1) | Linear time & size (in explicit vertices) | Exact | Polytope vertices become min-actions; preserves values and all 4 analyses |
| ac-POSG $\to$ Pre-min POSG (Lem. 3.2) | Linear time, $O(|\mathcal{G}|)$ | Exact | Inserts dummy max-states $d_s$ to eliminate observation timing gap |
| Pre-min POSG $\to$ RPOMDP (Lem. 3.3) | Linear time, $O(|\mathcal{G}'|)$ | Exact | Collapses min-states into convex polytopes $P(d_s, \top)$ |
| Prescription compilation $\mathcal{G} \to \mathcal{G}^c$ (Lem. A.2/A.3) | Polynomial, $O(n + km(b+1))$ states | Exact memory count | $k$-stage padded gadget; zero overhead when $k=1$ (1s RPOMDP / RMDP) |
| Ordinary strategies w/o compilation (Ex. 2) | Zero overhead (class-constant only) | Preserved | Strictly weaker expressiveness: game value shifts from $0$ to $1/2$ in Ex. 2 |

### Key Findings
- **Partial observability triggers a sharp complexity jump**: Moving from fully observable RMDPs to agent-partially-observable 1s RPOMDPs pushes even basic Safe/Reach sure-winning from linear time to EXPTIME-complete, while almost-sure co-Büchi, limit-sure Reach, and all quantitative analyses immediately become undecidable.
- **Only two entries remain open out of 60**: Across 4 analysis types $\times$ 5 objective classes $\times$ 3 observability regimes, 58 entries now have settled complexity or undecidability characterizations; only almost-sure Reachability and almost-sure Büchi for two-sided RPOMDPs remain open, directly mirroring the well-known open problems in POSGs.
- **Complete complexity map for general polytopic RMDPs**: As a full-observability corollary, the paper resolves all four $\omega$-regular analyses for general $(s,a)$-rectangular polytopic RMDPs (quantitative analysis lies in $\text{NP} \cap \text{coNP}$ across all objectives, while qualitative analyses range from linear/quadratic time to $\text{NP} \cap \text{coNP}$), substantially generalizing prior interval-MDP results.
- **Exact memory-class transfer**: Every reduction and compilation step preserves memoryless, finite-memory, and infinite-memory strategy classes without inflating transducer state counts, allowing memory bounds and finite-state controller existence results from POSGs to transfer verbatim to RPOMDPs.

## Highlights & Insights
- **Pre-min dummy-state insertion cleanly resolves the reverse-reduction timing barrier**: At first sight, the min-player in an ac-POSG seems strictly stronger than an RPOMDP environment because it observes the next state before acting. Inserting dummy max-states carrying observation copies exposes that information one step earlier at linear cost without adding strategic power, making the reverse reduction remarkably clean.
- **Rigorous treatment of the factored-prescription vs. ordinary-strategy gap**: Rather than glossing over how an RPOMDP environment distinguishes states within an observation class, the authors isolate the exact gap via Example 2 and close it with a uniform-length $k$-stage padded gadget (preventing timing side-channels), ensuring completely watertight transfers of both upper and lower bounds from classical POSG theory.
- **Transferable modeling techniques**: Representing continuous convex-polytope choices via randomized actions over extreme vertices, and compiling parallel class-indexed prescriptions into sequential ordinary moves via fixed-length padding, are directly reusable in robust multi-agent games, uncertain stochastic automata verification, and safe reinforcement learning synthesis.

## Limitations & Future Work
- **Reliance on $(s,a)$-rectangularity and explicit vertex representation**: All complexity claims assume $(s,a)$-rectangular polytopic uncertainty sets whose vertices $V_{s,a}$ are given explicitly as input. If uncertainty polytopes are given in half-space (H-representation) form, the number of vertices can grow exponentially in $|S|$, breaking polynomial-time guarantees under standard input encodings; moreover, non-rectangular (coupled) and non-polytopic (e.g., KL-divergence or Wasserstein) uncertainty sets remain outside the current scope.
- **Dynamic vs. static uncertainty semantics**: The reductions rely on dynamic uncertainty, where the environment can pick a fresh transition kernel at every time step. Under static uncertainty (a fixed but unknown POMDP drawn once), the adversary is weaker and the exact complexity relationship to POSGs requires separate investigation.
- **No practical synthesis algorithms or empirical evaluation**: While establishing foundational complexity limits (many EXPTIME-complete or undecidable), the paper does not explore how approximate POSG solvers or bounded-memory controller synthesis methods perform when applied to practical RPOMDP benchmarks via the proposed reduction. Future work could relax rectangularity/polytope assumptions on the theory side and study fixed-memory decidable fragments on the algorithmic side.

## Related Work & Insights
- **vs Chatterjee et al. (2024) / Bovy et al. (2024)**: Both works formalized one-way reductions from RMDPs or RPOMDPs to stochastic games/POSGs under reward objectives (discounted-sum, cumulative, or long-run average). This paper extends the connection to general $\omega$-regular logical objectives and establishes the much harder reverse reduction plus prescription compilation, enabling transfer of lower bounds and undecidability.
- **vs Chatterjee et al. (2008) / Asadi et al. (2026b)**: Prior $\omega$-regular analyses of robust models either restricted uncertainty sets to interval MDPs or studied only probability-1 / limit-sure qualitative satisfaction on fully observable RMDPs without exact complexity bounds. This work unifies general polytopic uncertainty, partial observability (one-sided and two-sided), and all four qualitative/quantitative analysis problems.
- **vs Chatterjee et al. (2013)**: That survey established the complexity landscape of ordinary partial-observation stochastic parity games. By proving bidirectional polynomial equivalence through prescription compilation and class-constant embedding, this paper lifts that entire body of formal-methods theory directly into robust sequential decision making.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ First polynomial-time bidirectional equivalence between $(s,a)$-rectangular polytopic RPOMDPs and POSGs under $\omega$-regular objectives, featuring the clever Pre-min transformation and padded prescription compilation.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ As a pure complexity paper there are no empirical benchmarks, but the appendices provide complete, rigorous cylinder-set measure, value, and memory-preservation proofs covering all 60 complexity entries.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp formal definitions, intuitive diagrams (Figures 1–4), and minimal counterexamples (Examples 1–2) make the subtle semantic issues easy to follow.
- Value: ⭐⭐⭐⭐⭐ Establishes the foundational complexity map for safety-critical robust partially observable decision making and formal verification.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[AAAI 2026\] Revealing POMDPs: Qualitative and Quantitative Analysis for Parity Objectives](../../AAAI2026/reinforcement_learning/revealing_pomdps_qualitative_and_quantitative_analysis_for_parity_objectives.md)
- [\[NeurIPS 2025\] Robust Adversarial Reinforcement Learning in Stochastic Games via Sequence Modeling](../../NeurIPS2025/reinforcement_learning/robust_adversarial_reinforcement_learning_in_stochastic_games_via_sequence_model.md)
- [\[ICLR 2027\] Normal-Form Correlation in Markov Games](normal-form_correlation_in_markov_games.md)
- [\[ICLR 2027\] Independent Reinforcement Learning in Discounted Markov Games](independent_reinforcement_learning_in_discounted_markov_games.md)
- [\[ICLR 2026\] PAMDP: Interact to Persona Alignment via a Partially Observable Markov Decision Process](../../ICLR2026/reinforcement_learning/pamdp_interact_to_persona_alignment_via_a_partially_observable_markov_decision_p.md)

</div>

<!-- RELATED:END -->
