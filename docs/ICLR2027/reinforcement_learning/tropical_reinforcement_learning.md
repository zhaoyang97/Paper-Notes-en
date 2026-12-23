---
title: >-
  [Paper Note] Tropical Reinforcement Learning
description: >-
  [ICLR 2027][Reinforcement Learning][Tropical RL] Replaces probability summation over alternative trajectories with the maximum (max-plus semiring), enabling Tropic to compose fragments across rollouts and beat on-policy baselines by up to 16.2 percentage points.
tags:
  - ICLR 2027
  - Reinforcement Learning
  - Tropical RL
  - Compositional Reasoning
  - Policy Optimization
date: 2026-12-19
content_hash: 943e97f869978866
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/reinforcement_learning/tropical_reinforcement_learning/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/reinforcement_learning/tropical_reinforcement_learning/) for clean math rendering, diagrams, and cross-venue search.

# Tropical Reinforcement Learning

**Conference**: ICLR 2027  
**arXiv**: [2610.02478](https://arxiv.org/abs/2610.02478)  
**OpenReview**: [https://openreview.net/forum?id=edIoUy5lh2](https://openreview.net/forum?id=edIoUy5lh2)  
**Area**: Reinforcement Learning  
**Keywords**: Tropical RL, Compositional Reasoning, Max-Plus Semiring, Policy Optimization, Trajectory Composition  
**Web**: [https://en.papernotes.org/ICLR2027/reinforcement_learning/tropical_reinforcement_learning/](https://en.papernotes.org/ICLR2027/reinforcement_learning/tropical_reinforcement_learning/)  

## TL;DR
This paper introduces Tropical Reinforcement Learning and its practical algorithm Tropic, replacing probability summation over alternative trajectories with the maximum (the max-plus semiring) so language models can assemble verified solutions from fragments across separate rollouts, outperforming the strongest on-policy baselines by up to 16.2 percentage points across four agentic benchmarks.

## Background & Motivation
Reinforcement learning with verifiable rewards (RLVR) has become the standard post-training paradigm for large language models, yet it hits a structural bottleneck on compositional reasoning. A model often already knows every intermediate reasoning step needed for a problem and has produced each fragment across separate attempts, but rarely chains them together in a single end-to-end rollout. Under the classical expected-return objective, a trajectory receives credit only after being sampled in one piece: if a solution composes $d$ fragments each occurring with probability roughly $\rho$, sampling the complete solution directly requires on the order of $\rho^{-d}$ attempts even when every component has already appeared in earlier failed rollouts.

Worse still, expected return does not merely fail to reward composition; it can actively suppress the fragments future compositions depend on. Because expected return sums the probabilities of all successful paths, the sum loses track of which specific computation succeeded, leaving no concrete path to replay or recombine. At the same time, probability normalization makes reinforcement zero-sum: pushing up a frequently sampled solution lowers the probability of alternative valid branches that were never refuted. The paper illustrates this with a concrete counterexample where shifting mass onto one known solution $A$ raises expected reward from 0.60 to 0.95 while dropping the chance of seeing the complementary fragment $B$ in a batch of 20 rollouts from 99.9% down to 64.2%. This mechanism directly explains entropy collapse and loss of reasoning diversity in RL post-training.

Both pathologies trace back to a single algebraic choice: aggregating alternative trajectories by addition in the semiring $(\mathbb{R}_{\ge 0}, +, \times)$. Keeping additive log-probabilities along each trajectory while replacing the cross-trajectory sum with the maximum moves RL into the max-plus, or tropical, semiring. **Core idea: replace the expected-return sum with the tropical maximum so a state's value is the log-probability of its most likely verified path, allowing best prefixes and best suffixes from different rollouts to be joined at shared states via distributivity and trained directly through the Tropic algorithm.**

## Method

### Overall Architecture
Tropical RL models a deterministic, resettable reasoning environment with verifiable terminal outcomes as a finite acyclic computation graph, defining the value of a state as the log-probability of its most accessible verified continuation. Built on this value, Tropic maintains a persistent transition graph and a verified solution archive across iterations: at the start of each iteration it freezes the current policy to rescore all retained edges, runs linear-time forward and backward tropical dynamic programming to compute best prefix and suffix scores, expands the graph through frontier restarts and cross-rollout composition at shared states, and finally performs pure maximum-likelihood updates on the best path plus high-coverage rehearsal paths.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Problem & Deterministic Env"] --> B["Tropical Value & Bellman Equations<br/>Replace sum with max for best verified path"]
    B --> C["Persistent Graph & Bidirectional DP<br/>Freeze policy to rescore edges; compute Ft & Vt"]
    C --> D["Frontier Exploration & Composition<br/>Frontier restarts + shared-state joins & replay"]
    D -->|verified paths added to archive| E["Best-Path & Coverage-Rehearsal Training<br/>MLE update on witness + rare-edge paths"]
    E -->|next iteration| C
    E --> F["Updated LLM Policy"]
```

### Key Designs

**1. Tropical Value & Bellman Equations: shifting from average success rate to nearest verified path**

Expected return cannot distinguish a state with one verified path of probability 0.5 from a state with two paths of probability 0.25 each, and a single policy-gradient step can decrease the value of a verified solution that was never refuted. To address both issues, the authors impose two axioms on the aggregation operator $\oplus$ over path scores: **Certification** ($a \oplus b \in \{a, b\}$, so the value always names a concrete replayable path) and **Retention** (adding a newly discovered verified path never lowers the value). Theorem 2 proves that among continuous, commutative, and associative operators, **the maximum $\max$ is the unique operator satisfying both axioms**, yielding the tropical semiring $(\mathbb{R} \cup \{-\infty\}, \max, +)$ when paired with additive log-probabilities along a path.

Introducing a likelihood weight $\lambda \ge 0$ gives the tropical Bellman equations:

$$
Q^{\bar{\pi}}_{\mathrm{trop}}(s,a) = \lambda \log \bar{\pi}(a\mid s) + r(s,a) + V^{\bar{\pi}}_{\mathrm{trop}}(T(s,a)), \qquad V^{\bar{\pi}}_{\mathrm{trop}}(s) = \max_{a \in \mathcal{A}(s)} Q^{\bar{\pi}}_{\mathrm{trop}}(s,a)
$$

Under a binary verifier at $\lambda=1$ (terminal score $0$ for accepted states and $-\infty$ for rejected states), unrolling the recursion yields $V^{\bar{\pi}}_{\mathrm{trop}}(s) = \max_{\tau \in \mathcal{Y}_x^+(s)} \log P_{\bar{\pi}}(\tau\mid s)$. Geometrically, Lemma 5 shows this is the negative KL divergence from the policy to the nearest deterministic verified path, whereas MaxRL's log-sum-exp measures distance to the simplex of distributions over verified paths. Because addition distributes over $\max$, the optimal solution passing through any shared state $s$ decomposes cleanly into the sum of the best prefix to $s$ and the best suffix from $s$; because $\max$ is idempotent ($\max(a,a)=a$), rediscovering the same path introduces no frequency bias.

**2. Persistent Graph & Bidirectional DP: locating optimal prefixes and suffixes in linear time**

For the prefix-suffix decomposition to be exact, the score of a suffix must depend only on the state where it begins rather than the history that reached it. Tropic enforces this by prompting the actor solely with the problem specification and the current environment state, while embedding the step count into the state so that the transition graph is guaranteed to be acyclic. For each training problem, Tropic stores a persistent graph of every valid transition edge encountered so far, **including edges from failed rollouts**, because failed episodes frequently contain valid early steps.

At the beginning of each iteration, the current policy is frozen as $\bar{\pi}_t$ and every stored edge is rescored with $w_t(f) = \log \bar{\pi}_t(u_f \mid x, s)$. Tropic then runs one backward pass and one forward pass of tropical dynamic programming:

$$
V_t(s) = \max_{f=(s, u_f, s')} \{w_t(f) + V_t(s')\}, \qquad F_t(s') = \max_{f=(s, u_f, s')} \{F_t(s) + w_t(f)\}
$$

Here $V_t(s)$ measures how easily the actor can complete the task from $s$, $F_t(s)$ measures how easily it can reach $s$ from the start, and their sum $F_t(s) + V_t(s)$ gives the score of the best verified complete solution through $s$. Both passes run in time linear in the size of the graph.

**3. Frontier Exploration & Composition: synthesizing complete solutions without end-to-end sampling**

In tasks with irreversible dead ends or sparse terminal feedback, standard on-policy exploration wastes most of its budget regenerating known prefixes from the initial state. Tropic grows its graph and verified archive through two complementary mechanisms. First, **frontier sampling** allocates $G$ groups of $n$ attempts per active problem: the first group rolls out from the initial state $s_0$, while subsequent groups restart from frontier states that are reachable in the graph but not yet solvable ($V_t(s) = -\infty$). Tropic selects the depth $r^\star$ with the fewest prior restarts and picks the frontier state balancing reachability and novelty:

$$
s^\star = \arg\max_{s\text{ at depth } r^\star} \{F_t(s) - \kappa \log(1 + n_s)\}
$$

Each continuation is prepended with the best known prefix to $s^\star$, replayed from the start, and checked by the verifier. Second, **cross-rollout composition** inspects every shared state that has both an incoming prefix and a verified outgoing suffix, joins the top $L$ prefixes with the top $L$ suffixes, and replays each candidate directly in the environment with zero token generation cost. Verified joins enter the archive immediately, yielding complete solutions the policy never sampled in one piece.

**4. Best-Path & Coverage-Rehearsal Training: compositional policy improvement without negative suppression**

Instead of estimating advantages or pushing down unsuccessful trajectories as in PPO or GRPO, Tropic selects at most $K$ archived verified paths per solved problem for training. The first path is always the current highest-scoring witness $\tau_1 = \tau_x^\star$. Theorem 4 proves that for a tabular softmax actor with independent per-state logits, a single gradient ascent step on $\log P_\theta(\tau_x^\star \mid x)$ never lowers the tropical value of any state in the graph, and any untrained state $s$ whose best continuation merges into $\tau_x^\star$ at a shared state $u$ inherits the full gain accumulated on that suffix undamped. On a single chain of depth $d$, Theorem 15 further establishes a logarithmic $O(\log(1/\rho))$ escape rate for tropical gradient ascent versus an exponential $\Omega(\rho^{-d})$ requirement for expected return.

Because a real language model shares parameters across states and problems, updating only on the single best path can still cause cross-state interference. Tropic therefore adds extra archived paths that maximize a coverage score $c_t(\tau) = \sum_{f \in \tau} (1 + m_t(f))^{-1/2}$, where $m_t(f)$ counts how many previous iterations trained edge $f$, rehearsing rarely trained fragments so they are not forgotten.

### A Worked Example
Consider the Countdown arithmetic task with target $19$, where a valid derivation is $(97-40)/(14-11)=19$. Under standard on-policy RL, if Attempt A computes $97-40=57$ and $14-11=3$ to reach the intermediate multiset $\{57, 3\}$ but then wrongly adds them to get $60$, the episode receives zero reward and its valid prefix is discarded; meanwhile Attempt B might reach $\{57, 3\}$ through a different branch and finish with $57 \div 3 = 19$. In Tropic, a state is the multiset of remaining numbers together with the step count, so both attempts intersect at the shared state $\{57, 3\}$. Even though Attempt A failed, its prefix edges remain in the persistent graph; forward DP surfaces the high-probability prefix into $\{57, 3\}$, backward DP surfaces the verified suffix from $\{57, 3\}$ to $19$, and composition joins and replays them into a verified complete solution never sampled end to end.

### Loss & Training
Let $\mathcal{X}_t^+$ denote the set of training problems with at least one archived verified path, $\mathcal{B}_{x,t}$ the selected paths for problem $x$ (default $K=2$: best witness plus highest-coverage path), and $T_\tau$ the number of generated tokens in $\tau$. Tropic minimizes the per-token negative log-likelihood:

$$
\mathcal{L}_t(\theta) = -\frac{1}{|\mathcal{X}_t^+|} \sum_{x \in \mathcal{X}_t^+} \frac{1}{|\mathcal{B}_{x,t}|} \sum_{\tau \in \mathcal{B}_{x,t}} \frac{1}{T_\tau} \log P_\theta(\tau \mid x)
$$

There are no reward weights, critic networks, policy-ratio clipping, entropy bonuses, or reference-policy KL penalties. Training runs on the RAGEN-2 and VERL stack across 8 NVIDIA A100 GPUs with FSDP and BF16 full-parameter fine-tuning using AdamW (learning rate $10^{-6}$, weight decay $0.01$). Shared hyperparameters across all tasks and models are $G=2$ attempt groups of $n=8$ attempts (matching the 16 nominal rollouts per problem of the baselines), frontier weight $\kappa=1.0$, $L=4$ prefixes and suffixes per shared state, up to 64 composition replays per refresh, a cap of 1,024 edges and 64 archived solutions per problem, a recurring pool of 128 training problems (8 visited per iteration), and 2 update epochs per iteration. At evaluation time, the archive, restarts, and composition are completely disabled: the policy must solve each unseen instance in a single attempt.

## Key Experimental Results

### Main Results
Evaluated on four deterministic, resettable multi-turn agentic tasks from RAGEN-2 (Sokoban, Countdown, FrozenLake, WebShop) with full fine-tuning of Qwen2.5-3B-Instruct and Gemma 4 E4B-it across three independent seeds on 512 held-out unseen instances (single-attempt Success Rate in %):

| Task | Model | Base | PPO | GRPO | DAPO | SNR-Aware | Ours (TROPIC) | Gain vs. Best Baseline |
|------|-------|------|-----|------|------|-----------|---------------|------------------------|
| Sokoban | Qwen2.5-3B | 12.89 | 21.90 ± 2.14 | 27.60 ± 2.47 | 36.55 ± 2.11 | 42.20 ± 1.96 | **58.40 ± 1.83** | +16.20 |
| Sokoban | Gemma 4 E4B | 45.50 | 71.68 ± 1.71 | 66.53 ± 2.32 | 72.65 ± 1.35 | 76.55 ± 1.94 | **83.10 ± 1.88** | +6.55 |
| Countdown | Qwen2.5-3B | 13.23 | 26.71 ± 1.46 | 21.97 ± 1.72 | 24.75 ± 1.51 | 28.93 ± 1.38 | **34.79 ± 1.62** | +5.86 |
| Countdown | Gemma 4 E4B | 42.18 | 66.53 ± 1.80 | 67.65 ± 1.10 | 63.10 ± 2.25 | 58.20 ± 1.95 | **73.63 ± 1.48** | +5.98 |
| FrozenLake | Qwen2.5-3B | 33.34 | 76.08 ± 1.65 | 59.57 ± 2.28 | 76.88 ± 1.57 | 77.24 ± 1.74 | **86.35 ± 1.29** | +9.11 |
| FrozenLake | Gemma 4 E4B | 71.30 | 84.40 ± 1.33 | 83.90 ± 1.85 | 85.10 ± 2.12 | 79.50 ± 2.45 | **92.30 ± 1.10** | +7.20 |
| WebShop | Qwen2.5-3B | 22.75 | 42.57 ± 2.11 | 56.68 ± 2.34 | 57.39 ± 2.19 | 58.79 ± 2.51 | **65.72 ± 1.96** | +6.93 |
| WebShop | Gemma 4 E4B | 55.27 | 68.42 ± 1.94 | 73.16 ± 1.81 | 74.58 ± 1.69 | 76.84 ± 1.73 | **81.40 ± 1.55** | +4.56 |

Across all tasks, TROPIC generates comparable or fewer tokens per evaluation episode (e.g., dropping from 686 to 366 on WebShop with Qwen, and 186 on Countdown with Gemma) and achieves the shortest end-to-end training wall-clock time in 7 of 8 settings (e.g., 1.60h vs. 2.10h for SNR-Aware and 2.90h for GRPO on Sokoban with Qwen; the lone exception is Gemma on FrozenLake at 3.30h vs. 3.20h).

### Ablation Study
Component ablations and comparisons against alternative objectives and trajectory-grafting baselines on Sokoban with Qwen2.5-3B-Instruct (First-Solve is the fraction of solved training instances whose first verified solution was synthesized by composition before any complete trajectory was sampled):

| Config / Method | Success Rate (%) ↑ | Tokens ↓ | Time (h) ↓ | First-Solve (%) ↑ | Note |
|-----------------|--------------------|----------|------------|-------------------|------|
| Base Model | 12.89 | 254 | -- | -- | untrained base model |
| MaxRL | 51.30 ± 2.31 | 202 | 2.53 | -- | log expected-return objective (LSE) |
| GiGPO | 47.60 ± 2.18 | 199 | 3.11 | -- | trajectory + step-level advantages |
| GiGPO + T-STAR | 53.10 ± 2.18 | 194 | 3.80 | -- | grafting corrected steps onto shared trees |
| TROPIC (No Comp.) | 40.80 ± 2.26 | 205 | 1.45 | 0.0 | disables composition; -17.6% drop |
| TROPIC (Root-Only) | 51.80 ± 2.12 | 196 | 1.92 | 24.7 ± 3.2 | removes frontier restarts; starts at $s_0$ |
| TROPIC (Succ.-Only) | 53.30 ± 1.97 | 192 | 1.51 | 0.0 | composes only from successful rollouts |
| **Full TROPIC** | **58.40 ± 1.83** | **187** | **1.58** | **31.6 ± 3.5** | full model; best accuracy & fewest tokens |

### Key Findings
- **Cross-rollout composition drives the bulk of the gain**: Disabling composition (No Comp.) drops Sokoban success from 58.40% to 40.80%—roughly on par with SNR-Aware (42.20%) despite keeping the archive and frontier restarts—whereas removing frontier restarts while keeping composition (Root-Only) still achieves 51.80%, beating every standard on-policy baseline.
- **Failed rollouts are valuable building blocks**: Restricting composition to already successful trajectories (Succ.-Only) drops performance by 5.1 points to 53.30%, confirming that transitions from failed attempts supply critical prefixes; in full Tropic, 31.6% of solved training instances are first solved by composed trajectories never sampled end to end.
- **Expected-return baselines rank inconsistently, whereas Tropic leads everywhere**: SNR-Aware is the strongest baseline across all four tasks on Qwen but the weakest on Countdown and FrozenLake with Gemma, and the ordering of PPO, GRPO, and DAPO shifts across tasks—indicating that estimator tweaks within expected return do not transfer reliably, whereas changing the algebra does.
- **Simultaneous gains in pass@k and pass@1**: Because the tropical gradient assigns unit weight to each verified path regardless of how rare it is (rather than scaling by $p(x)$), hard problems continue receiving strong updates, lifting both the Sokoban pass@k curve and single-attempt pass@1.

## Highlights & Insights
- **First-principles algebraic diagnosis with a uniqueness theorem**: Rather than patching RLVR with ad-hoc reward shaping or sampling heuristics, the paper traces compositional failure to three properties of probability addition (non-selectivity, normalization competition, non-idempotence) and proves axiomatically that $\max$ is the only operator satisfying certification and retention.
- **Unified geometric view of post-training objectives**: Appendix A.2 frames expected return (sum), MaxRL (log-sum-exp), and Tropical RL (max) as three distances from the policy to the simplex of verified paths, clarifying why the first two pull toward distributions over paths while Tropical RL pulls toward a concrete nearest computation.
- **Zero-token-cost graph composition and clean off-policy updates**: Turning expensive LLM generation into cheap environment replay lets Tropic synthesize solutions off-policy while removing critics, importance weights, advantage estimators, and KL penalties from the training loop.
- **High transferability to structured domains**: Domains with deterministic states and verifiable intermediate interfaces—such as code generation with unit-tested AST/state checkpoints or formal theorem proving in Lean 4 tactic states—can directly adopt the "failed edges in graph + bidirectional tropical DP + shared-state replay" recipe.

## Limitations & Future Work
- **Strong environment assumptions**: Tropic relies on deterministic, resettable environments where different rollouts can meet at exact shared state interfaces. Extending shared-state composition to stochastic environments, irreversible real-world interactions, or unstructured free-form reasoning (where two reasoning traces rarely land on an identical symbolic state) remains open.
- **Shared-parameter interference is not theoretically eliminated**: As the authors note, Theorem 4's monotonic improvement guarantee holds strictly only for tabular softmax policies with separate per-state parameters; in a shared-weight LLM, updating on one problem's witness can still erode another's likelihood, and coverage-path rehearsal is a heuristic mitigation rather than a formal guarantee.
- **No out-of-distribution systematic generalization benchmark**: Appendix C clarifies that held-out evaluation tests unseen instances from the same distribution rather than systematic generalization splits with novel composition depths as in Lake & Baroni (2018), and experiments are limited to 3B–4B effective parameter models.
- **Future directions**: Promising next steps include semantic state abstraction or latent clustering to define mergeable interfaces in open-ended math/text reasoning, and continual-learning methods that distill an ever-growing verified archive into shared model weights without cross-problem interference.

## Related Work & Insights
- **vs MaxRL (Tajwar et al., 2026)**: MaxRL maximizes the log of expected return (LSE aggregation), which removes the $p(x)$ gradient attenuation and matches Tropical RL's logarithmic escape rate on a single-path chain; however, LSE is still a soft aggregation that cannot certify a single path for cross-rollout composition and remains sensitive to duplicate sampling, trailing Tropic by 7.1 points on Sokoban.
- **vs GiGPO (Feng et al., 2025) & T-STAR (Li et al., 2026)**: GiGPO refines step-level credit assignment and T-STAR grafts corrected steps onto shared trajectory structures, but both remain anchored in expected return and primarily reuse sampled trajectories; Tropic retains failed transitions and synthesizes never-sampled solutions via bidirectional tropical DP, beating GiGPO + T-STAR by 5.3 points on Sokoban in less than half the wall-clock time (1.58h vs. 3.80h).
- **vs Classical Max-Plus Control (McEneaney, 2006; Bach, 2019)**: Prior control and MDP literature used max-plus algebra to approximate value functions of known deterministic systems; this paper's contribution is repurposing the max-plus semiring as the policy-learning objective and off-policy compositional training loop for language models.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ First-principles algebraic diagnosis of RLVR's compositional bottleneck with an axiomatic uniqueness theorem and a clean tropical policy optimization algorithm.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Covers four multi-turn agentic benchmarks, two model families, and thorough ablations against strong baselines, though limited to 3B–4B models and deterministic resettable environments.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp motivation, tight alignment between theory (counterexamples, uniqueness, performance difference lemma) and algorithm, and refreshingly honest discussion of limitations.
- Value: ⭐⭐⭐⭐⭐ Opens a compelling non-expected-return paradigm for compositional reasoning and continual self-improvement, with direct relevance to code, formal verification, and agentic planning.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Beyond Uniform Token-Level Trust Region in LLM Reinforcement Learning](beyond_uniform_token-level_trust_region_in_llm_reinforcement_learning.md)
- [\[ICLR 2027\] Hyperbolic Inverse Reinforcement Learning](hyperbolic_inverse_reinforcement_learning.md)
- [\[ICLR 2027\] Tail-Likelihood Reinforcement Learning](tail-likelihood_reinforcement_learning.md)
- [\[ICLR 2027\] Independent Reinforcement Learning in Discounted Markov Games](independent_reinforcement_learning_in_discounted_markov_games.md)
- [\[ICLR 2027\] Using Reward Uncertainty to Induce Diverse Behaviour in Reinforcement Learning](using_reward_uncertainty_to_induce_diverse_behaviour_in_reinforcement_learning.md)

</div>

<!-- RELATED:END -->
