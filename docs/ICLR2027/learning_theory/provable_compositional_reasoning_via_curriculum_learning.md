---
title: >-
  [Paper Note] Provable Compositional Reasoning via Curriculum Learning
description: >-
  [ICLR 2027][Learning Theory][Curriculum Learning] Uses multiscale boosting and inverted sampling over semiautomata to achieve subpolynomial $2^{\widetilde{\mathcal{O}}(\sqrt{\log T})}$ query complexity in interactive SFT and block-to-horizon coverage expansion in RLVR.
tags:
  - ICLR 2027
  - Learning Theory
  - Curriculum Learning
  - Compositional Generalization
  - Semiautomata
date: 2026-12-19
content_hash: 961bf603dc90cd48
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/learning_theory/provable_compositional_reasoning_via_curriculum_learning/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/learning_theory/provable_compositional_reasoning_via_curriculum_learning/) for clean math rendering, diagrams, and cross-venue search.

# Provable Compositional Reasoning via Curriculum Learning

**Conference**: ICLR 2027  
**arXiv**: [2606.27721](https://arxiv.org/abs/2606.27721)  
**OpenReview**: [https://openreview.net/forum?id=bm3NOmiwlx](https://openreview.net/forum?id=bm3NOmiwlx)  
**Area**: Learning Theory  
**Keywords**: Curriculum Learning, Compositional Generalization, Semiautomata, Chain-of-Thought Reasoning, Multiscale Boosting  
**Web**: [https://en.papernotes.org/ICLR2027/learning_theory/provable_compositional_reasoning_via_curriculum_learning/](https://en.papernotes.org/ICLR2027/learning_theory/provable_compositional_reasoning_via_curriculum_learning/)  

## TL;DR
Using semiautomaton simulation as a theoretical testbed, this paper introduces `AutoLearn` and `AutoLearn.RL`, self-generated compositional curriculum algorithms built on multiscale boosting and inverted sampling, achieving subpolynomial $2^{\widetilde{\mathcal{O}}(\sqrt{\log T})}$ supervision complexity in interactive SFT and exponentially relaxing RLVR reference-model coverage from horizon $T$ to short blocks of length $B \ll T$.

## Background & Motivation
Chain-of-thought (CoT) reasoning has dramatically improved the performance of language models on multi-step tasks, with compositional generalization—solving harder problems by combining solutions to simpler sub-problems—widely viewed as a core driver. Empirical work increasingly relies on curriculum learning and learner-induced autocurricula to elicit compositional generalization without hand-crafted difficulty schedules. Yet theoretical understanding of when and why an autocurriculum outperforms direct training remains thin. Part I of this series (Rajaraman et al., 2026) showed that boosting-inspired adaptive prompt selection improves sample efficiency in both SFT and RL, leaving open the deeper question of how a learner can actively decompose long tasks into shorter self-generated sub-problems far beyond its base horizon.

Direct non-curriculum approaches hit sharp statistical and computational walls as the sequence length $T$ grows. In supervised learning of $T$-step sequential computation, full-CoT SFT labels every intermediate state and therefore incurs an unavoidable $\Omega(dT)$ query complexity barrier even for constant accuracy. End-to-end learning from only the terminal state avoids labeling intermediate steps per example, but loses intermediate grounding: its sample complexity still scales as $\Omega(dT/\varepsilon)$ and optimization becomes computationally intractable under standard cryptographic assumptions. In reinforcement learning with verifiable rewards (RLVR, such as GRPO-style post-training), the bottleneck manifests as exponential coverage decay: when a pretrained reference model $\pi^{\mathrm{ref}}$ only has constant coverage over short blocks of length $B \ll T$, rolling it out directly across $T$ steps causes sequence-level coverage to deteriorate as $(C_{\texttt{seq}}^{(B)})^{T/B}$.

To isolate how decomposition and curriculum overcome these barriers, the authors study semiautomaton simulation—predicting the terminal state after $T$ applications of an unknown Markovian, stationary transition function $\pi^\star: S \times \Sigma \to S$, a model encompassing modular arithmetic, group products, linear recurrences over finite fields, and regular languages. **Core idea: recursively interleave multiscale boosting with functional composition, and introduce inverted sampling to bypass worst-case sampling lower bounds over correlated marginals, enabling a self-generated length curriculum that achieves subpolynomial-in-$T$ supervision in iSFT and expands reference-model coverage from block length $B$ to full horizon $T$ in RLVR.**

## Method

### Overall Architecture
Given length-$T$ instances $\bm{x} = (s_0, \bm{w}_{1:T})$ drawn from a target distribution $\rho$ and a next-state model class $\Pi$ with Natarajan dimension $d$, the learner aims to output a terminal-state predictor $\widehat{\pi}$ with error at most $\varepsilon$. The architecture forms a recursive tree of models and data streams: moving top-down, each level splits length-$\tau_h$ instances into $L_h$ contiguous sub-instances and applies inverted sampling to select at most one hard sub-instance per input based on the mistakes of previously trained sibling models; at the leaves, a standard base learner trains weak predictors; moving bottom-up, each node aggregates its $k_h$ weak children via plurality vote and composes the resulting predictor $L_h$-fold to solve longer instances. In iSFT, `AutoLearn` recurses through $H = \sqrt{\log_2 T}$ scales down to length-$1$ transitions solved by empirical risk minimization (`Base`), whereas in RLVR, `AutoLearn.RL` uses a single decomposition level ($H=1, L_{1/2}=T/B$) with `GuessAndCheck` simulating boundary state queries and `RLFineTune` sharpening $\pi^{\mathrm{ref}}$ at block length $B$.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Length-T instance x ~ rho"] --> B["Multiscale Boosting & Recursive Composition<br/>Top-down splitting by L_h"]
    B --> C["Inverted Sampling (InvSampling)<br/>Filter all L_h chunks, then pick one"]
    C -->|iSFT: recurse to length 1| D["Leaf Next-Token Predictor (Base)<br/>Single-step ERM weak learner"]
    C -->|RLVR: decompose to block B| E["Guess-and-Check & Coverage Expansion<br/>GuessAndCheck + block-B RLFineTune"]
    D --> F["Bottom-up plurality vote + L_h-fold composition"]
    E --> F
    F --> G["High-accuracy length-T terminal predictor"]
```

### Key Designs

**1. Multiscale Boosting & Recursive Composition: breaking the length-accuracy tradeoff via a tree recursion**

Composition alone cannot beat the $\Omega(T)$ barrier. By a union bound, composing a length-$\tau$ predictor $L = T/\tau$ times to achieve constant error $1/4$ on $\rho$ requires driving the short-range error on the uniform mixture of length-$\tau$ segments $\overline{\rho}$ down to $\varepsilon_0 = 1/(4L)$. Training a single length-$1$ predictor directly to error $1/(4T)$ still requires $\Theta(dT)$ samples and queries. Wrapping composition in a single layer of boosting reduces the dependence on $1/\varepsilon_0$ from polynomial to $\mathcal{O}(\log(1/\varepsilon_0))$ weak learners, yielding $\widetilde{\mathcal{O}}(d\sqrt{T})$ query complexity at $\tau = \sqrt{T}$—sublinear, but still polynomial in $T$.

`AutoLearn` (Algorithms 1 & 2) lifts this template into a $2H+1$-level recursion indexed by half-integers $h = H+\frac{1}{2}, H, \dots, 0$. At integer depths $h$, the algorithm performs both decomposition and boosting with branching schedule $k_h = \Theta(\log L)$ and decomposition factor $L_h = L = 2^{\sqrt{\log_2 T}}$, breaking length-$\tau_h$ problems into $L$ sub-problems of length $\tau_h / L$, combining $k_h$ sub-models by plurality vote, and composing $L$-fold. At half-integer depths $h+\frac{1}{2}$, it sets $L_h = 1$ to perform pure boosting, absorbing approximation errors between scales and pushing the final top-level error down to $\varepsilon$. Choosing $H = \sqrt{\log_2 T}$ ensures the leaves ($h=0$) are length-$1$ transitions $(s, w) \mapsto \pi^\star(s, w)$ solvable by any i.i.d. weak learner `Base`, balancing $L$ against $(\log L)^{\mathcal{O}(H)}$ in the total query bound $LH \cdot d(\log L)^{\mathcal{O}(H)}$ to obtain $2^{\widetilde{\mathcal{O}}(\sqrt{\log T})}$.

**2. Inverted Sampling (InvSampling): bypassing correlated-marginal sampling lower bounds to enable deep recursion**

Multi-level recursion collapses unless each level incurs sample complexity nearly independent of $L$. During boosting round $j$, the weak learner needs samples from the reweighted mixture of marginals $\overline{\rho}_j(\cdot) \propto \frac{1}{L}\sum_{i=0}^{L-1}\rho_{\tau i+1:\tau(i+1)}(\cdot) w_j(\cdot)$, where $w_j(\bm{x}) = \alpha^{j,k}_{\mathrm{rank}_j(\bm{x})}$ is determined by the boosting potential and the number of prior models $\mathrm{rank}_j(\bm{x})$ that predict $\bm{x}$ correctly. Standard rejection sampling picks one chunk index uniformly at random and then filters it with probability $w_j(\bm{x}^i)/\|w_j\|_\infty$, discarding the other $L-1$ chunks and incurring an $\Omega(L)$ sample blowup per level; across $H$ levels this compounds to $d/\varepsilon_0^H$ and collapses the query bound back to $\widetilde{\Theta}(d\sqrt{T})$. Worse, because the $L$ chunks of a single sequence are correlated, the authors prove (Example 5.3 and Lemma 5.2) that any procedure approximating the exact reweighted mixture $\nu$ within constant total variation distance requires $\Omega(\mathrm{poly}(L))$ samples in the worst case.

`InvSampling` (Algorithm 3) sidesteps this lower bound by reversing the order of selection and relaxing the approximation criterion. For each input instance, `Split` first labels all $L$ chunk boundaries; `InvSampling` then runs independent rejection checks on all $L$ chunks to form an accepted set $\mathcal{I}$ and finally returns one chunk uniformly at random from $\mathcal{I}$ (emitting at most one child per parent so that samples remain i.i.d. across instances). Although the resulting sampling distribution $\widehat{\nu}$ can be far from $\nu$ in TV distance, the authors prove there exists a high-probability event $\mathcal{K}$ with $\Pr((X, \bm{\eta}) \in \mathcal{K}) \geqslant 1 - c$ such that the conditioned target distribution $\nu_{\mathcal{K}}$ is covered by $\widehat{\nu}$ up to a logarithmic density ratio:

$$\left\|\frac{\nu_{\mathcal{K}}(\cdot)}{\widehat{\nu}(\cdot)}\right\|_{\infty} \leqslant \mathcal{O}\big(c^{-1}\log(L)\big)$$

Setting $c \leqslant 1/(8k)$ allows the complement failure regions $\bigcup_{j=0}^{k-1} \mathcal{K}_j^c$ to be absorbed directly into the $1/4$ error budget of boosting. This reduces the per-level sample overhead from $\mathrm{poly}(L)$ to $\mathrm{polylog}(L)$ and makes $H = \sqrt{\log_2 T}$ levels of recursion statistically viable.

**3. Guess-and-Check & Coverage Expansion (AutoLearn.RL): replacing the iCoT oracle with a short-horizon reference model and verifier**

In the RLVR setting, the learner has no direct $\texttt{iCoT}$ oracle and instead interacts with an outcome verifier $\mathcal{V}$ alongside a reference model $\pi^{\mathrm{ref}}$ that only enjoys block-level outcome coverage $C_{\texttt{ans}}^{(B)}$ and sequence coverage $C_{\texttt{seq}}^{(B)}$ at length $B \ll T$. `AutoLearn.RL` (Algorithm 6) instantiates the same outer curriculum with depth $H=1$: the top level ($h=1$) sets $L_1=1, k_1 = \Theta(\log(1/\varepsilon))$ to boost length-$T$ accuracy from constant to $1-\varepsilon$; the middle level ($h=\frac{1}{2}$) sets $L_{1/2}=T/B, k_{1/2} = \Theta(\log(T/B))$ to aggregate and compose length-$B$ models into a length-$T$ predictor; and the leaves invoke `RLFineTune` (Algorithm 5) to sharpen $\pi^{\mathrm{ref}}$ on length-$B$ sub-instances via rejection-filtered ERM.

To emulate `Split` and rank computation without $\texttt{iCoT}$, `AutoLearn.RL` uses a sequential `GuessAndCheck` subroutine across the $T/B$ blocks of a length-$T$ instance. On each length-$B$ block, it draws up to $\mathcal{O}(C_{\texttt{ans}}^{(B)}\log(L/\delta'))$ rollouts from $\pi^{\mathrm{ref}}$ and checks their terminal states with $\mathcal{V}$, feeding the verified terminal state as the start state of the next block. Because this procedure only requires the final state of each block to be right (relying on the weaker $C_{\texttt{ans}}^{(B)}$ rather than $C_{\texttt{seq}}^{(B)}$), it expands $\pi^{\mathrm{ref}}$'s effective coverage from length $B$ to length $T$ and isolates all coverage dependence into an $\varepsilon$-nearly-independent burn-in term.

**4. Online Mistake Bounds & Stochastic Transitions: boundary conditions for logarithmic-$T$ scaling**

To clarify whether the $2^{\widetilde{\mathcal{O}}(\sqrt{\log T})}$ rate in iSFT can be tightened to $\mathrm{polylog}(T)$, the paper establishes a sharp sufficient condition in Section 6.2. When $\Pi$ admits not only i.i.d. learnability (finite Natarajan dimension) but also a finite online mistake bound $M^\star$ (equivalent to finite Littlestone dimension), `AutoLearn_on` (Algorithm 10) combines the online learner with binary search over sequence prefixes to achieve $\Theta(M^\star \varepsilon^{-1})$ sample complexity and $\Theta(M^\star \varepsilon^{-1}\log T)$ query complexity (Theorem 6.4). For stochastic Markovian transitions, the paper also shows via the KL chain rule (Proposition 6.1) that forward KL error still composes linearly as $L \cdot \mathbb{E}_{\overline{\rho}}[D_{\mathrm{KL}}]$, suggesting a concrete path beyond deterministic semiautomata.

### Loss & Training
As a purely theoretical study, training relies on two oracle-level objectives and explicit recursion schedules:

- **iSFT leaf objective (`NTP` / `Base`)**: Minimizes 0-1 next-state prediction empirical risk $\frac{1}{n}\sum_{i=1}^n \mathbb{I}(\widehat{\pi}(s_i, w_i) \neq \pi^\star(s_i, w_i)) = 0$ on independent single-step pairs collected at $h=0$. Schedules are $H = \sqrt{\log_2 T}$, $L_h = L = 2^{\sqrt{\log_2 T}}$ and $k_h = C\log L$ for integer $h$, $L_{h+1/2} = 1$ and $k_{h+1/2} = C\log\log T$ for intermediate half-integer levels, $k_{H+1/2} = C\log(1/\varepsilon)\log\log(1/\varepsilon)$, and leaf failure probability $\delta_0 = \delta / h_\varepsilon(T)$. Arbitrary $T$ without $\sqrt{\log_2 T} \in \mathbb{N}$ is handled by padding $T$ to $T' = 2^{m^2} \in [T, 2T^2]$ and augmenting states with the timestep $S' = S \times [T]$.
- **RLVR leaf objective (`RLFineTune`)**: Draws $m = C_{\texttt{seq}}^{(B)}\log(4nC_{\texttt{seq}}^{(B)}/\delta)$ rollouts from $\pi^{\mathrm{ref}}_{1:B}$ per length-$B$ instance, deduplicates them into $D_i$, filters to $\widetilde{D}_i = \{\bm{y} \in D_i : \mathcal{V}(\bm{x}^i, y_B)=1 \text{ and } \pi^{\mathrm{ref}}_{1:B}(\bm{y}\mid \bm{x}^i) \geqslant (C_{\texttt{seq}}^{(B)})^{-1}\}$, and minimizes $\mathcal{L}(\pi; D_{\mathrm{input}}) = \frac{1}{n}\sum_{i=1}^n \mathbb{I}(\pi_{1:B}(\bm{x}^i) \notin \widetilde{D}_i)$. Outer schedules are $(L_{1/2}, L_1) = (T/B, 1)$ and $(k_{1/2}, k_1) = (C\log(T/B), C\log(1/\varepsilon))$.

## Key Experimental Results
This paper is a purely theoretical work with no empirical benchmarks; the two tables below summarize the main complexity guarantees against non-curriculum baselines and the structural ablations across recursion depth, sampling algorithms, and concrete semiautomaton families.

### Main Results

| Setting & Algorithm | Sample Complexity $n_{\texttt{sample}}$ | Query Complexity $n_{\texttt{query}}$ | Generation Cost $n_{\texttt{comp}}$ / Key Bottleneck | Takeaway |
|---------------------|-----------------------------------------|---------------------------------------|------------------------------------------------------|----------|
| iSFT: Full-CoT SFT (Prop. 3.7) | $\Omega(d)$ | $\Omega(dT)$ (even for constant error) | Labels all $T$ states per instance | Linear-$T$ supervision barrier |
| iSFT: Part I Adaptive SFT | $\widetilde{\mathcal{O}}(d/\varepsilon)$ | $\widetilde{\mathcal{O}}(d/\varepsilon + dT)$ | Pushes $T$ into burn-in term | Still linear $\Omega(dT)$ |
| iSFT: End-to-End Learning (Prop. 3.9) | $\Omega\big((dT + \log(1/\delta))/\varepsilon\big)$ | $\Omega\big((dT + \log(1/\delta))/\varepsilon\big)$ | Cryptographically hard computationally | Both statistical and computational barrier |
| iSFT: **AutoLearn** (Thm. 2.7 / 3.4) | $2^{\widetilde{\mathcal{O}}(\sqrt{\log T})} \cdot \frac{d\log(\|S\|)\log^2(1/\varepsilon)\log(1/\delta)}{\varepsilon}$ | $2^{\widetilde{\mathcal{O}}(\sqrt{\log T})} \cdot \frac{d\log(\|S\|)\log^2(1/\varepsilon)\log(1/\delta)}{\varepsilon}$ | Efficient reduction to `NTP` oracle | **Subpolynomial in $T$**, breaks $\Omega(T)$ |
| iSFT: Online `AutoLearn_on` (Thm. 6.4) | $\Theta(M^\star / \varepsilon)$ | $\Theta(M^\star \log(T) / \varepsilon)$ | Requires finite mistake bound $M^\star$ | Logarithmic $\log T$ under stronger assumption |
| RLVR: Naive `RLFineTune` / GRPO | $\widetilde{\mathcal{O}}(d C_{\texttt{seq}}^{(T)} / \varepsilon)$ | $\widetilde{\mathcal{O}}(d C_{\texttt{seq}}^{(T)} / \varepsilon)$ | Requires full-horizon $C_{\texttt{seq}}^{(T)} \le (C_{\texttt{seq}}^{(B)})^{T/B}$ | Exponential blowup in $T/B$ |
| RLVR: Part I Adaptive RL | $\widetilde{\mathcal{O}}(d/\varepsilon)$ | $\widetilde{\mathcal{O}}(d/\varepsilon + d C_{\texttt{seq}}^{(T)})$ | $\widetilde{\mathcal{O}}(dT/\varepsilon + dT C_{\texttt{seq}}^{(T)})$ | Still depends on full-horizon $C_{\texttt{seq}}^{(T)}$ |
| RLVR: **AutoLearn.RL** (Thm. 2.12 / 4.2) | $\widetilde{\mathcal{O}}(d/\varepsilon)$ | $\widetilde{\mathcal{O}}\!\left(\frac{d}{\varepsilon}\right) + \widetilde{\mathcal{O}}\!\left(\frac{T}{B} d C_{\texttt{ans}}^{(B)} + d C_{\texttt{seq}}^{(B)}\right)$ | $\widetilde{\mathcal{O}}\!\left(\frac{dT}{\varepsilon}\right) + \widetilde{\mathcal{O}}\!\left(dT C_{\texttt{ans}}^{(B)} + dB C_{\texttt{seq}}^{(B)}\right)$ | **Expands block-$B$ coverage to horizon $T$** |

### Ablation Study

| Config / Instantiation | Sample Complexity (const. error / target $\varepsilon$) | Query Complexity | Note |
|------------------------|---------------------------------------------------------|------------------|------|
| Depth-$1$ ($H=1$) + standard rejection sampling | $\widetilde{\mathcal{O}}(d\sqrt{T})$ | $\widetilde{\mathcal{O}}(d\sqrt{T})$ | Optimal $\tau=\sqrt{T}$; sublinear but still polynomial |
| Multi-depth ($H=\sqrt{\log_2 T}$) + standard rejection sampling | $\widetilde{\mathcal{O}}(d/\varepsilon_0^H)$ | $\widetilde{\Theta}(d\sqrt{T})$ | Per-level $L$-fold sample blowup cancels recursion gains |
| Depth-$1$ ($H=1$) + `InvSampling` | $\widetilde{\mathcal{O}}(d)$ | $\widetilde{\mathcal{O}}(d\sqrt{T})$ | Removes $L$ from sample complexity; isolates sampling gain |
| Multi-depth ($H=\sqrt{\log_2 T}$) + `InvSampling` (**Full AutoLearn**) | $2^{\widetilde{\mathcal{O}}(\sqrt{\log T})} \cdot d$ | $2^{\widetilde{\mathcal{O}}(\sqrt{\log T})} \cdot d$ | Balances $L=2^{\sqrt{\log_2 T}}$ and $(\log L)^{\mathcal{O}(H)}$ |
| Instantiation: Regular languages $\texttt{RE}_k(\Sigma)$ (length $k$) | $2^{\widetilde{\mathcal{O}}(\sqrt{\log T})} \cdot \frac{k\log(\|\Sigma\|)\log^2(1/\varepsilon)\log(1/\delta)}{\varepsilon}$ | Same as sample | $\|S\|=2^{\Theta(k)}$ states; scales linearly in $k$ |
| Instantiation: Finite-field linear recurrences $\mathbb{F}_q^d$ | $2^{\widetilde{\mathcal{O}}(\sqrt{\log T})} \cdot \frac{d^2\log(q)\log^2(1/\varepsilon)\log(1/\delta)}{\varepsilon}$ | Same as sample | $\|S\|=q^d$ states; scales polynomially in $d$ |

### Key Findings
- **Inverted sampling is the critical enabler of multi-level recursion**: Deepening the recursion while keeping standard rejection sampling yields no asymptotic improvement over depth-1 boosting ($\widetilde{\Theta}(d\sqrt{T})$), because per-level $\Omega(L)$ sample inflation compounds exponentially with depth; only after `InvSampling` cuts per-level overhead to $\mathrm{polylog}(L)$ does $H = \sqrt{\log_2 T}$ yield the subpolynomial $2^{\widetilde{\mathcal{O}}(\sqrt{\log T})}$ rate.
- **Coverage decouples cleanly from target accuracy in RLVR**: Both verifier queries and generated transitions in `AutoLearn.RL` separate into an irreducible $\varepsilon^{-1}$ leading term and a coverage-dependent burn-in term, where the stricter sequence-level coverage $C_{\texttt{seq}}^{(B)}$ scales only with block length $B$ while the horizon factor $T$ multiplies only the weaker outcome coverage $C_{\texttt{ans}}^{(B)}$.
- **Parallelizability justifies unit-cost intermediate state queries in iSFT**: For modular arithmetic, group products, linear recurrences, and regular languages, divide-and-conquer computes the $t$-th state in $\mathcal{O}(\log t)$ parallel time rather than $\Omega(t)$ sequential steps, grounding the iSFT query model in concrete computational tasks.

## Highlights & Insights
- **Inverted sampling with conditional density-ratio approximation**: After proving an $\Omega(\mathrm{poly}(L))$ lower bound against TV-distance approximation of correlated reweighted mixtures, the authors show that filtering all $L$ chunks first and picking one uniformly among survivors covers a high-probability conditioned mixture $\nu_{\mathcal{K}}$ within an $\mathcal{O}(c^{-1}\log L)$ density ratio while preserving cross-instance independence. The abstract reweighted-mixture-of-marginals formulation is of independent theoretical interest beyond curriculum learning.
- **First provable characterization of coverage expansion in RLVR**: Rather than assuming the base model already solves length-$T$ tasks with nontrivial probability, `AutoLearn.RL` demonstrates rigorously how blockwise decomposition and `GuessAndCheck` bootstrap short-horizon competence into full-horizon accuracy, formalizing why short-to-long curricula unlock length generalization.
- **Transferable principle for practical reasoning post-training**: While the exact algorithm outputs a recursive plurality-vote tree, its underlying recipe translates naturally to practical LLM training on tasks with verifiable intermediate checkpoints (e.g., unit-tested code blocks, formal proof subgoals, or multi-step math states)—adaptively splitting trajectories where current checkpoints fail and prioritizing hard sub-segments saves orders of magnitude in supervision and rollout cost.

## Limitations & Future Work
- **Markovian and deterministic modeling assumptions**: Both the ground-truth process $\pi^\star$ and the learned predictors are assumed Markovian, stationary, and deterministic, excluding full-context Transformers and stochastic generation. Interpreting a state as a fixed-size token block softens the Markovian constraint, but extending multiscale boosting to non-Markovian models and general stochastic transitions (beyond forward KL) remains open.
- **No empirical validation or single-network instantiation**: The paper is strictly theoretical, and the learned predictor is a depth-$H$ tree of voted and composed base models rather than a single end-to-end neural network; bridging this gap via data-curriculum schedules or distillation into one shared-parameter model is left for future work.
- **Tightness of the $2^{\widetilde{\mathcal{O}}(\sqrt{\log T})}$ dependence in iSFT**: While finite mistake bounds yield $\mathcal{O}(\log T)$ query complexity, whether $\mathrm{polylog}(T)$ is achievable under finite Natarajan dimension alone—or whether a statistical/computational lower bound bars it—remains an open theoretical question.

## Related Work & Insights
- **vs Part I (Rajaraman et al., 2026)**: Part I studies general non-Markovian autoregressive models and uses boosting-based prompt selection without length decomposition, achieving $\widetilde{\mathcal{O}}(d/\varepsilon + dT)$ queries in SFT and $\widetilde{\mathcal{O}}(dT/\varepsilon + dT C_{\texttt{seq}}^{(T)})$ cost in RLVR; this paper exploits Markovian composition to break the linear-$T$ barrier in iSFT and replace $C_{\texttt{seq}}^{(T)}$ with block-level coverage at $B \ll T$ (recovering Part I at $B=T$).
- **vs CoT Learning Theory (Joshi et al., 2025)**: Joshi et al. establish the statistical and computational separation between full-CoT supervision and end-to-end learning, proving the $\Omega(dT/\varepsilon)$ lower bound and cryptographic hardness of end-to-end simulation; this work shows that interactive intermediate queries combined with compositional curricula outperform both extremes simultaneously.
- **vs Classical Automata Learning (Angluin, 1987; Angluin et al., 2009; Giapitzakis et al., 2025)**: Classical automata learning primarily studies finite-state identification from membership/equivalence queries or explicit state enumeration, whereas this paper handles exponentially large state spaces (such as $|S|=2^{\Theta(k)}$ or $q^d$) through function approximation parameterized by Natarajan dimension and connects directly to SFT/RLVR post-training.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ First rigorous proof that self-generated compositional curricula achieve subpolynomial-$T$ supervision in iSFT and block-to-horizon coverage expansion in RLVR, anchored by the elegant inverted sampling technique.
- Experimental Thoroughness: ⭐⭐⭐☆☆ As a pure theory paper, the proofs, lower bounds, structural ablations, and concrete semiautomaton instantiations are thorough, though no synthetic or empirical experiments are included.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear motivation and exceptionally well-paced technical exposition, especially Section 5's progression from single-level warmup to sampling lower bounds, inverted sampling, and deep recursion.
- Value: ⭐⭐⭐⭐⭐ Establishes a foundational theoretical framework for compositional curriculum learning and RLVR length generalization, with reusable sampling tools.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Compositional Generalization in Autoregressive Models via Logit Composition](compositional_generalization_in_autoregressive_models_via_logit_composition.md)
- [\[ICML 2026\] Formalizing Learning from Language Feedback with Provable Guarantees](../../ICML2026/learning_theory/formalizing_learning_from_language_feedback_with_provable_guarantees.md)
- [\[ICLR 2026\] Characterizing Pattern Matching and Its Limits on Compositional Task Structures](../../ICLR2026/learning_theory/characterizing_pattern_matching_and_its_limits_on_compositional_task_structures.md)
- [\[ICLR 2027\] Optimal VC Dimension of Contrastive Learning With Margin](optimal_vc_dimension_of_contrastive_learning_with_margin.md)
- [\[ICLR 2027\] Consistent Learning-to-Defer with Expert-Conditional Advice](consistent_learning-to-defer_with_expert-conditional_advice.md)

</div>

<!-- RELATED:END -->
