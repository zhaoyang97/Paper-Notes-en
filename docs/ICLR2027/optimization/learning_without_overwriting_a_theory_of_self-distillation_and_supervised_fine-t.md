---
title: >-
  [Paper Note] Learning without Overwriting: A Theory of Self-Distillation and Supervised Fine-Tuning in Continual Reasoning
description: >-
  [ICLR 2027][Optimization & Theory][On-Policy Self-Distillation] Models CoT reasoning on a clustered DAG to prove why hint-induced sparse updates in OPSD prevent forgetting while dense SFT updates overwrite prior paths, and why pre-training diversity governs intermediate-state restarts.
tags:
  - ICLR 2027
  - Optimization & Theory
  - On-Policy Self-Distillation
  - Continual Learning
  - Catastrophic Forgetting
date: 2026-12-19
content_hash: 94a84f3e31b127ee
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/optimization/learning_without_overwriting_a_theory_of_self-distillation_and_supervised_fine-t/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/optimization/learning_without_overwriting_a_theory_of_self-distillation_and_supervised_fine-t/) for clean math rendering, diagrams, and cross-venue search.

# Learning without Overwriting: A Theory of Self-Distillation and Supervised Fine-Tuning in Continual Reasoning

**Conference**: ICLR 2027  
**arXiv**: [2610.05200](https://arxiv.org/abs/2610.05200)  
**OpenReview**: [https://openreview.net/forum?id=zQnQL2xLJ9](https://openreview.net/forum?id=zQnQL2xLJ9)  
**Code**: [https://github.com/yuukiizayoi/continual-reasoning-experiments](https://github.com/yuukiizayoi/continual-reasoning-experiments)  
**Area**: Optimization & Theory  
**Keywords**: On-Policy Self-Distillation, Supervised Fine-Tuning, Continual Reasoning, Catastrophic Forgetting, Reasoning Graph Theory  
**Web**: [https://en.papernotes.org/ICLR2027/optimization/learning_without_overwriting_a_theory_of_self-distillation_and_supervised_fine-t/](https://en.papernotes.org/ICLR2027/optimization/learning_without_overwriting_a_theory_of_self-distillation_and_supervised_fine-t/)  

## TL;DR
This paper models chain-of-thought (CoT) reasoning as Markov search over a clustered directed acyclic graph (DAG) to prove that on-policy self-distillation (OPSD) achieves continual learning without forgetting through hint-induced sparse boundary updates, whereas supervised fine-tuning (SFT) suffers catastrophic forgetting via dense overwriting along demonstration paths, while showing that pre-training diversity is necessary for reliable reasoning from intermediate states.

## Background & Motivation
Post-training through supervised fine-tuning (SFT) and reinforcement learning (RL) has substantially advanced the reasoning capabilities of large language models, yet these paradigms behave very differently under continual adaptation. Off-policy SFT fits fixed external demonstrations across entire trajectories, which frequently overwrites previously acquired parameters and triggers catastrophic forgetting when tasks arrive sequentially. In contrast, recent on-policy self-distillation (OPSD) approaches—such as SDFT, SDPO, and OPCD—let the student roll out its own trajectories while conditioning the same model on expert demonstrations or corrective feedback hints to act as a token-level teacher, empirically learning new reasoning skills with markedly less forgetting than SFT.

Despite this empirical promise, the optimization dynamics of OPSD in continual reasoning and its dependence on the pre-trained policy remain poorly understood theoretically. Prior analyses of forgetting and distillation—for instance in Gaussian mixture models or under fixed-teacher policy-drift windows—treat the teacher distribution as exogenously given rather than deriving it from the hint mechanism itself. Consequently, they leave open how hints shape an evolving self-teacher across multi-step reasoning, why OPSD and SFT diverge sharply in retention when trained from the same source of correct paths, and what hidden failure modes emerge when the pre-trained policy lacks sufficient coverage.

To close this gap, the authors adopt a clustered reasoning-graph abstraction of CoT trajectories that separates easy intra-cluster reformulations from difficult inter-cluster conceptual transitions, and introduce a path-conflict setting to study task interference. **Core idea: by formulating a relaxed Bayesian self-teacher from inter-cluster hints, the paper proves that OPSD induces strictly sparse gradient updates localized to visited hint-source boundary nodes—preserving intra-cluster diversity and prior task paths—whereas SFT applies dense updates across all nodes along teacher paths and drives conflicting old-task paths to zero, while limited pre-training coverage at a rare entrance can leave downstream clusters unlearned even when original-start accuracy is high.**

## Method

### Overall Architecture
The paper develops a unified theoretical framework connecting graph-based CoT modeling, hint-induced self-teacher construction, optimization and forgetting bounds, and pre-training coverage analysis. Chain-of-thought reasoning is represented as Markov transitions on a clustered DAG $G=(V,E)$ partitioned into $K$ clusters $C_1,\dots,C_K$, where each node corresponds to an intermediate reasoning state, intra-cluster edges model routine reformulations, and inter-cluster edges capture essential conceptual leaps. Each cluster is split into interior nodes $\mathring{C}_k$ (whose outgoing edges stay inside $C_k$) and boundary nodes $\partial C_k$ (which possess inter-cluster outgoing edges). Across $L$ sequential tasks with column-full-rank binary inputs $x_\ell\in\{0,1\}^d$, fixed starts, and disjoint terminal clusters $\tilde{C}_\ell$, a shared softmax policy $\pi_{\mathbf{W}}(\cdot\mid u,x)$ is updated by SGD. Both SFT and OPSD draw supervision from the same uniform distribution over correct paths $\gamma\sim\mathrm{Unif}(\mathcal{P}_\ell)$: SFT supervises every transition along $\gamma$ with cross-entropy, whereas OPSD extracts only the inter-cluster transitions as hints $c$, constructs a Bayesian self-teacher, and minimizes stop-gradient reverse KL along on-policy student rollouts.

### Key Designs

**1. Clustered CoT Graph with Path Conflicts: Separating Conceptual Transitions from Task Interference**

To analyze why continual post-training overwrites earlier skills, the theoretical model must capture both the hierarchy of reasoning difficulty and how sequential tasks interfere. The authors construct a simple clustered DAG in which all inter-cluster edges land on interior nodes of their destination clusters, and introduce a structural transition-uniqueness condition (Assumption 1): each boundary node admits at most one correct inter-cluster transition per task, and whenever non-orthogonal tasks share a boundary node, their correct inter-cluster transition coincides. Inter-task competition therefore arises through routine intra-cluster transitions, reflecting empirical observations that LLMs reuse core reasoning circuits across related tasks.

Pre-training is characterized through a diversity condition (Assumption 2) on the initial parameters $\mathbf{W}^{(0)}$: starting from any relevant state in a non-terminal cluster, the pre-trained policy hits an invalid boundary with small probability $O(\epsilon_1)$, visits every valid boundary with uniform lower-bound probability $\Omega(1/M)$ (where $M$ is the maximum number of valid boundaries per cluster), and assigns small nonzero probability $\Theta(\epsilon_2)$ to every inter-cluster edge. Intuitively, pre-training equips the model with fluent intra-cluster routing while leaving difficult conceptual transitions under-trained. Proposition B.1 further verifies realizability by constructing a finite parameter matrix $\mathbf{W}^{(0)}$ on routing-compatible layered DAGs.

**2. Relaxed Hints and Bayesian Self-Teacher: Inducing Strictly Sparse Boundary Updates**

Conditioning the teacher strictly on exact traversal of every hinted inter-cluster edge $(u_i,v_i)$ would make the teacher support a proper subset of the student support and cause reverse KL divergence to blow up. To avoid divergence while keeping feedback local, the paper introduces a smoothing parameter $\epsilon_{\mathrm{rel}}\in(0,1)$ and defines a per-hint likelihood factor $\chi_{\mathbf{W}}(c_i\mid y_{0:T},x)$: it assigns likelihood $1$ when the student visits $u_i$ and takes the hinted edge $v_i$, likelihood $\epsilon_{\mathrm{rel}}$ when the student visits $u_i$ but branches elsewhere, and the expected local feedback $Z_{\mathbf{W},i}(x)=\pi_{\mathbf{W}}(v_i\mid u_i,x)+\epsilon_{\mathrm{rel}}(1-\pi_{\mathbf{W}}(v_i\mid u_i,x))$ when $u_i$ is never visited during the rollout. Applying Bayes' rule yields the trajectory-level self-teacher distribution:

$$\pi_{\mathbf{W}}(y_{0:T}\mid c,x)\propto \pi_{\mathbf{W}}(y_{0:T}\mid x)\cdot \chi_{\mathbf{W}}(c\mid y_{0:T},x)$$

Lemma 4 reveals the key optimization consequence of this formulation: because the unvisited likelihood factor does not depend on the next-state action at unhinted or unvisited nodes, differentiating the stop-gradient reverse KL objective produces gradients that are identically zero everywhere except on the outgoing edges of hint-source boundary nodes $u_i$ actually visited by the student rollout. Unlike SFT, which updates parameters at every source node along the teacher demonstration—including interior routing nodes—OPSD performs structurally sparse updates that boost hard inter-cluster transitions while leaving pre-trained intra-cluster diversity untouched.

**3. Single-Task Learnability and Continual Forgetting Bounds: Quantifying Retention vs. Overwriting**

For a single task (Theorems 1–2), both OPSD and SFT achieve high success probability, but with an instructive trade-off. Because SFT supervises every transition along teacher paths, it corrects pre-trained intra-cluster routing errors and drives task accuracy toward $1$. By contrast, OPSD leaves intra-cluster transitions intact, so its single-task lower bound $1-O(KM\epsilon_1)-O(KM\xi_{\ell,n}^{(K)}(\delta))$ retains the residual pre-trained routing error $O(KM\epsilon_1)$, with the optimization term $\xi_{\ell,n}^{(K)}$ improving monotonically as hint strength increases (smaller $\epsilon_{\mathrm{rel}}$).

Under sequential multi-task learning (Theorems 3–4), the two methods diverge sharply. Under OPSD, sparse updates never corrupt previously learned intra-cluster routing or inter-cluster edges; Theorem 3 guarantees that every earlier task retains its performance lower bound after arbitrarily many subsequent tasks, and any shared correct inter-cluster transition satisfies monotonic non-decrease $\pi_{\mathbf{W}_{\mathrm{SD}}^{[L]}}(v\mid u,x_\ell)\ge \pi_{\mathbf{W}_{\mathrm{SD}}^{[\ell]}}(v\mid u,x_\ell)$. Under SFT, let $\theta\in[0,1]$ be the fraction of old correct paths conflicting with the new task and $\lambda=\langle x_{\mathrm{old}},x_{\mathrm{new}}\rangle/\|x_{\mathrm{new}}\|_2^2>0$. Theorem 4 bounds the old-task success probability $\Pi(\mathbf{W}_{\mathrm{new}}^{(n)})$ after $n$ new-task updates by:

$$\Pi(\mathbf{W}_{\mathrm{new}}^{(0)})-\mathfrak{C}_{\mathrm{old}}(\theta)\le \Pi(\mathbf{W}_{\mathrm{new}}^{(n)})\le \mathfrak{C}_{\mathrm{old}}(1-\theta)+\widetilde{O}\!\left(\theta|\mathcal{P}_{\mathrm{old}}||\mathcal{P}_{\mathrm{new}}|^{\lambda}\left[\frac{1+B^{-1}\log(1/\delta)}{n^{\nu}}\right]^{\lambda}\right)$$

where the concentration profile $\mathfrak{C}_{\mathrm{old}}(\phi)$ is the maximum initial probability mass carried by at most a $\phi$-fraction of old correct paths. As training progresses, SFT drives all conflicting old paths toward zero, leaving at most the surviving non-conflicting mass $\mathfrak{C}_{\mathrm{old}}(1-\theta)$. Across multiple subsequent tasks, the union conflict fraction $\theta_{\mathrm{total}}$ accumulates and further erodes retention.

**4. Pre-Training Coverage and Intermediate-State Restart Failure: Exposing a Blind Spot of On-Policy SD**

Because OPSD updates only states visited by student rollouts, its coverage is bottlenecked by the pre-trained policy. Section 3.3 relaxes Assumption 2 at a single valid boundary node $u^*$ (Assumption 3): the pre-trained probability of visiting $u^*$ from the original start is only $O(1/M')$ with $M'\gg M$, and its correct outgoing edge is the sole entrance to a non-terminal downstream cluster $C_k$.

Proposition 1 proves a sharp separation between original-start accuracy and intermediate restartability. When the number of updates $n$ is large enough to master the task from the original start yet smaller than the non-visit horizon scaling linearly with $M'$, with probability at least $1-\delta$ no training rollout ever visits $u^*$. Consequently, the post-trained model displays misleadingly high accuracy $1-O(KM\epsilon_1)$ from $y_{\ell,0}$, yet collapses to $O(M\epsilon_2)$ whenever inference restarts from any relevant intermediate state $s\in\mathcal{S}_{\ell,k}$ inside $C_k$. Broad pre-training state coverage is thus indispensable for robust intermediate-state reasoning beyond standard end-to-end accuracy.

### Loss & Training
In the theoretical analysis, both OPSD and SFT optimize mini-batch objectives of fixed size $B$ using SGD with decaying step sizes $\eta_j=\Theta(j^{-\nu})$ for $\nu\in[0,1/2)$: OPSD minimizes the step-wise reverse KL divergence against the stop-gradient Bayesian self-teacher on student rollouts, while SFT minimizes negative log-likelihood across all transitions on sampled correct paths.

In the real-LLM validation (Experiment B on Qwen3-1.7B), the authors stabilize self-distillation with an exponential moving average (EMA) teacher ($\phi\leftarrow 0.95\phi+0.05\theta$) and apply a KL-bounded exponential reweighting $q_\beta$ ($\mathrm{KL}(q_\beta\|r_\phi)\le 0.1$ nats) only at erroneous branching states where the student loses shortest-path reachability. A localization weight $\lambda\in\{1,0.1,0.01,0\}$ scales the reverse-KL consistency loss at unhinted visits relative to unit weight on hinted visits, isolating the effect of gradient localization.

## Key Experimental Results

### Main Results
The paper conducts two empirical evaluations. **Experiment (A)** instantiates a routing-compatible layered DAG ($K=13$ clusters, $123$ nodes, $214$ directed edges, $L=4$ sequential tasks with $10$ correct paths each, mini-batch size $B=32$, $2\times 10^6$ SGD updates per task across 10 seeds) to test the quantitative tightness of Theorems 1–4. **Experiment (B)** builds an empirical reasoning graph (160 internal states, 966 edges) by clustering 4,800 Qwen3-1.7B CoT trajectories on 100 Algebra and 100 Counting & Probability problems from MATH (levels 2–4), then full-parameter fine-tunes Qwen3-1.7B (1.72B parameters, AdamW, lr $10^{-6}$, 16 updates, 4 seeds) from an Algebra-proficient checkpoint $\theta_A$ onto a high-interference Probability pool.

Table below summarizes Experiment (A) final correct-generation probabilities after learning all four tasks sequentially (10-seed mean and [min, max] range):

| Task | SFT Final Accuracy | SD Final Accuracy | Cumulative Conflict $\theta_{\mathrm{total}}$ | Note |
|------|--------------------|-------------------|-----------------------------------------------|------|
| Task 1 | $0.002799$ $[0.002701, 0.002955]$ | **$0.980386$** $[0.980386, 0.980386]$ | $1.0$ | SFT forgets almost completely; SD retains fully |
| Task 2 | $0.100312$ $[0.065468, 0.149365]$ | **$0.980386$** $[0.980386, 0.980386]$ | $0.9$ | SFT retains ~10% non-conflicting mass |
| Task 3 | $0.304232$ $[0.263488, 0.334231]$ | **$0.980386$** $[0.980386, 0.980386]$ | $0.7$ | SFT retention closely tracks $1-\theta_{\mathrm{total}}=0.3$ |
| Task 4 | **$0.999998$** $[0.999998, 0.999998]$ | $0.980386$ $[0.980386, 0.980386]$ | $0.0$ | SFT reaches slightly higher single-task ceiling |

### Ablation Study
Table below reports Experiment (B) results on Qwen3-1.7B starting from the shared checkpoint $\theta_A$ (50.51% Probability, 94.86% Algebra), sweeping the unhinted-visit localization coefficient $\lambda$ for SD against SFT after 16 updates (4-seed mean $\pm$ std; gains/changes in percentage points, pp):

| Config | New Task: Probability (%) | Old Task: Algebra (%) | New Gain (pp) | Old Change (pp) | Note |
|--------|---------------------------|-----------------------|---------------|-----------------|------|
| SD ($\lambda=1$) | $54.68 \pm 1.44$ | $94.97 \pm 0.15$ | $+4.16$ | $+0.10$ | Strong unhinted anchor; slow adaptation, zero forgetting |
| SD ($\lambda=0.1$) | $62.31 \pm 0.92$ | $95.33 \pm 0.16$ | $+11.80$ | $+0.47$ | Balanced acquisition and retention |
| SD ($\lambda=0.01$) | $71.82 \pm 2.12$ | **$95.71 \pm 0.13$** | $+21.30$ | **$+0.84$** | Surpasses SFT on new task with slight positive transfer |
| SD ($\lambda=0$) | **$75.69 \pm 2.17$** | $95.40 \pm 0.39$ | **$+25.18$** | $+0.54$ | Loss strictly on hinted visits; largest gain, no forgetting |
| SFT | $64.73 \pm 0.30$ | $71.12 \pm 0.87$ | $+14.22$ | $-23.74$ | Severe overwriting; Algebra drops by 23.74 pp |

### Key Findings
- **Tight alignment between theory and optimization trajectories**: In Experiment (A), SFT reaches $>0.999997$ immediately after each task's own training but drops on Tasks 1–3 right to the concentration-profile limits $\mathfrak{C}_{\mathrm{old}}(1-\theta_{\mathrm{total}})$ (0.0028, 0.1003, and 0.3042 matching $1-\theta_{\mathrm{total}}\in\{0.0, 0.1, 0.3\}$). SD stays at $0.980386$ across all four tasks with seed-to-seed spread below $1.2\times 10^{-8}$, satisfying all conditional retention lower bounds.
- **Stronger gradient localization boosts new-task learning without harming retention**: Sweeping $\lambda$ from $1$ down to $0$ on Qwen3-1.7B raises Probability gain from $+4.16$ pp to $+25.18$ pp (outperforming SFT's $+14.22$ pp) while keeping Algebra accuracy between $94.97\%$ and $95.71\%$, breaking the plasticity–stability trade-off observed in SFT.
- **Unhinted-state KL drift directly verifies sparse adaptation**: Across the 114 shared internal states that receive zero hints in all 16 SD runs, SD maintains minimal KL divergence from the initial checkpoint whereas SFT induces substantial distributional drift, empirically linking hint localization to old-task preservation.

## Highlights & Insights
- **First-principles derivation of hint-induced sparsity**: Rather than assuming an external teacher distribution, the paper derives the Bayesian self-teacher from a relaxed hint likelihood $\chi_{\mathbf{W}}$ and expected local feedback $Z_{\mathbf{W},i}(x)$, proving exact gradient cancellation at unhinted and unvisited nodes. This establishes a clean causal bridge between sparse feedback in practice and localized parameter updates in optimization theory.
- **Quantitative characterization of SFT's surviving knowledge**: Theorem 4 separates conflicting paths (which decay to zero) from non-conflicting paths (bounded by $\mathfrak{C}_{\mathrm{old}}(1-\theta)$), explaining why forgetting compounds across sequential tasks via the cumulative union conflict rate $\theta_{\mathrm{total}}$.
- **Intermediate-state restartability as a diagnostic for pre-training diversity**: Proposition 1 reveals that high end-to-end accuracy from the original prompt can hide unlearned downstream reasoning subgraphs caused by rare pre-training entrances. This insight transfers directly to evaluating RLVR and self-distillation pipelines by adding forced intermediate-step restart tests and explicitly preserving path diversity during pre-training or cold-start phases.

## Limitations & Future Work
- **No inter-cluster task conflicts in the theoretical setting**: Assumption 1 requires non-orthogonal tasks to agree on correct inter-cluster transitions at shared boundaries, confining task interference to intra-cluster edges. Real-world continual reasoning can involve direct contradictions at conceptual decision points, so relaxing this assumption remains open.
- **Linear-feature softmax policy and outcome-style hints**: The proofs analyze a tabular/linear-feature softmax predictor that abstracts away non-local representation sharing in deep Transformers, and model hints as static outcome-level inter-cluster edges. As noted by the authors, extending the theory to retrospective process-reward self-teachers and in-context learning mechanisms is a natural next step.
- **Discretized graph action space in LLM experiments**: Although Experiment (B) updates all 1.72B parameters of Qwen3-1.7B on MATH problems, decisions are restricted to single-token option selection over a pre-clustered reasoning graph, and Proposition 1's intermediate-restart failure is not yet tested empirically on LLMs. Validating both mechanisms in free-form autoregressive generation would further strengthen the empirical bridge.

## Related Work & Insights
- **vs Kim et al. (2025) (Metastable CoT Reasoning Graphs)**: They introduced clustered Markov reasoning graphs to prove the benefits of search, RL, and distillation for crossing rare inter-cluster transitions; this paper builds on that graph formalism to analyze multi-task continual learning with path conflicts, isolating why OPSD preserves prior skills while SFT overwrites them.
- **vs Shenfeld et al. (2026a) (SDFT) and Hübotter et al. (2026) (SDPO)**: Those empirical works construct on-policy self-distillation teachers from expert demonstrations or execution feedback and report strong continual retention and efficiency; this paper supplies formal optimization and retention guarantees for their mechanism while flagging the pre-training coverage pitfall.
- **vs Balasubramanian & Kasiviswanathan (2026) and Sang et al. (2026) (Prior Forgetting & Distillation Theory)**: Prior theoretical studies analyze SFT forgetting in Gaussian mixtures or bound policy drift under a fixed teacher distribution; this paper instead derives the evolving teacher directly from hint likelihoods over multi-step CoT graphs, linking hint sparsity to localized gradients.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ First unified theory deriving a Bayesian self-teacher from hints on CoT reasoning graphs to rigorously contrast sparse retention in OPSD against dense overwriting in SFT, alongside an intermediate-restart diversity analysis.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Synthetic DAG trajectories tightly verify all theoretical bounds and Qwen3-1.7B experiments convincingly validate gradient localization, though free-form generation and empirical tests of Proposition 1 are left for future work.
- Writing Quality: ⭐⭐⭐⭐☆ Clear intuition, well-structured theorems, comprehensive appendix proofs, and reproducible code release, with only minor typos in the manuscript.
- Value: ⭐⭐⭐⭐⭐ Provides a foundational theoretical lens for why on-policy self-distillation resists catastrophic forgetting and why pre-training diversity remains critical for robust multi-step reasoning.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Multi-Objective Generative Optimization via Expected Hypervolume Fine-Tuning](multi-objective_generative_optimization_via_expected_hypervolume_fine-tuning.md)
- [\[ICML 2026\] Utility-Diversity Aware Online Batch Selection for LLM Supervised Fine-tuning](../../ICML2026/optimization/utility-diversity_aware_online_batch_selection_for_llm_supervised_fine-tuning.md)
- [\[ICLR 2027\] A Banach-Space Theory of Markovian Halpern Iteration for Non-Expansive Maps](a_banach-space_theory_of_markovian_halpern_iteration_for_non-expansive_maps.md)
- [\[ICCV 2025\] Federated Continual Instruction Tuning](../../ICCV2025/optimization/federated_continual_instruction_tuning.md)
- [\[ICML 2026\] Towards Understanding Continual Factual Knowledge Acquisition of Language Models: From Theory to Algorithm](../../ICML2026/optimization/towards_understanding_continual_factual_knowledge_acquisition_of_language_models.md)

</div>

<!-- RELATED:END -->
