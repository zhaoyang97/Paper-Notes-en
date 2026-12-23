---
title: >-
  [Paper Note] The Red Queen Gödel Machine: Co-Evolving Agents and Their Evaluators
description: >-
  [ICLR 2027][LLM Agent][Self-Improving Agents] RQGM brings learned evaluators into recursive agentic code search via anchor-gated epoch replacement and selective record erasure, outperforming fixed-evaluator HGM-H across coding, paper writing/review, Olympiad proof writing/grading, and reward design.
tags:
  - ICLR 2027
  - LLM Agent
  - Self-Improving Agents
  - Co-Evolution
  - Learned Evaluators
date: 2026-12-19
content_hash: ed3061e4db28fc94
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_agent/the_red_queen_gödel_machine_co-evolving_agents_and_their_evaluators/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_agent/the_red_queen_gödel_machine_co-evolving_agents_and_their_evaluators/) for clean math rendering, diagrams, and cross-venue search.

# The Red Queen Gödel Machine: Co-Evolving Agents and Their Evaluators

**Conference**: ICLR 2027  
**arXiv**: [2606.26294](https://arxiv.org/abs/2606.26294)  
**OpenReview**: [https://openreview.net/forum?id=o3txFJw4JR](https://openreview.net/forum?id=o3txFJw4JR)  
**Area**: LLM Agent  
**Keywords**: Self-Improving Agents, Co-Evolution, Learned Evaluators, Gödel Machine, Adversarial Regularization  
**Web**: [https://en.papernotes.org/ICLR2027/llm_agent/the_red_queen_gödel_machine_co-evolving_agents_and_their_evaluators/](https://en.papernotes.org/ICLR2027/llm_agent/the_red_queen_gödel_machine_co-evolving_agents_and_their_evaluators/)  

## TL;DR
The Red Queen Gödel Machine (RQGM) brings learned evaluators inside recursive agentic code search via anchor-gated epoch replacement and selective record erasure, outperforming fixed-evaluator HGM-H across DeepSWE, Polyglot, paper writing/review, IMO proof writing/grading, and quadruped reward design.

## Background & Motivation
Recent self-improving agent frameworks operationalize Schmidhuber's theoretical Gödel Machine as empirical tree search over self-modifying codebases: the Darwin Gödel Machine (DGM) and Huxley-Gödel Machine (HGM) achieve open-source state-of-the-art on coding tasks by editing their own code and selecting descendants on external benchmarks, while HyperAgents extends self-modification to general task domains via paired meta-agent and task-agent workspaces. Yet all of these systems rely on a **stationary evaluation criterion** fixed outside the self-improvement loop. This assumption breaks down when a target task has no direct objective benchmark (such as scientific paper writing or Olympiad proof writing, where only reviewing and grading have labeled datasets), when external evaluation is slow or sparse, or when static judges saturate and invite reward hacking—for instance, fixed LLM reviewers exhibit strong self-preference and excessive leniency toward AI-generated text.

The core tension is that **open-ended self-improvement requires evaluators to co-evolve alongside the agents they judge, whereas the theoretical validity and clade statistics of tree search algorithms like HGM depend on a time-invariant utility signal**. Updating evaluators continuously during search mixes utility records drawn from incompatible criteria, corrupting clade metaproductivity estimates; conversely, allowing generators and judges to co-adapt without an external reference invites self-referential drift where both roles collude away from true task quality.

Drawing inspiration from Van Valen's Red Queen hypothesis in evolutionary biology, this paper pulls evaluation itself into the searchable codebase while isolating non-stationarity across discrete epochs. **Core idea: introduce the Red Queen Gödel Machine (RQGM), which co-evolves task agents and learned evaluators inside a shared editable workspace via controlled utility evolution—freezing evaluators within each epoch, promoting challengers at exponentially spaced checkpoints only when they strictly improve on a ground-truth anchor, and selectively erasing only utility records dependent on the displaced evaluator.**

## Method

### Overall Architecture
RQGM maintains an archive tree $\mathcal{T}$ where each node is a shared, evolvable code workspace containing task agents, learned evaluators, and a meta-agent that edits the workspace; only the outer scoring and scheduling harness remains fixed. Search is partitioned by exponentially spaced checkpoints into evolutionary epochs. Within an epoch, each evaluator slot freezes one incumbent evaluator to provide a stationary utility signal for evaluator-dependent task agents, while the tree expands via HGM's clade-metaproductivity search and balanced role–task validation. At each checkpoint, challengers compete against the incumbent on a held-out ground-truth anchor; upon strict improvement, RQGM replaces the slot, selectively erases only records dependent on the displaced evaluator, and optionally collects the displaced evaluator's accepted generations into an adversarial pool to regularize the next epoch.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Seed Workspace & Ground-Truth Anchors"] --> B["Shared Evolvable Workspace & Three-Level Sampling<br/>UCB-Air expansion / balanced role-task validation"]
    B -->|Within epoch| B
    B -->|Exponential checkpoint reached| C["Anchor-Gated Epoch Evaluator Replacement<br/>Compare incumbent vs challengers by anchor best-belief"]
    C -->|Incumbent wins or ties| B
    C -->|Challenger strictly wins| D["Dependency Tracking & Selective Erasure<br/>Drop displaced slot records & recompute CMP stats"]
    D --> E["Adversarial Pool & Curriculum Utility Evolution<br/>Replay displaced accepts or raise task difficulty"]
    E -->|Start next epoch| B
    B -->|Budget exhausted| F["Return Best-Belief Task Agent & Evaluator"]
```

### Key Designs

**1. Shared Evolvable Workspace & Three-Level Sampling: enable cross-role code transfer with unbiased multi-role estimation**

Splitting task agents and evaluators into separate search trees fragments the budget and prevents shared engineering improvements from transferring across roles. RQGM places all $K$ roles (both evaluator-independent benchmark roles and evaluator-dependent roles) alongside the meta-agent inside a single editable workspace per archive node. Rather than diluting search effort, this shared surface produces strong positive transfer: 83% of accepted code patches on DeepSWE and 90% on Polyglot modify shared task-agent code or common infrastructure rather than role-specific code. Strict data isolation is enforced throughout—the meta-agent inspects training-split outputs on demand only when a node is first selected for expansion, and never sees validation outcomes.

For scheduling, RQGM inherits HGM's UCB-Air expansion gate (expanding when $N_t^\alpha \ge |\mathcal{T}_t|$, with $\alpha=0.6$ by default, or a warmup schedule of $\alpha=2/3$ for $N_t<600$ followed by $\alpha=1/2$ on DeepSWE) and Thompson-samples expansion parents by clade metaproductivity ($\widehat{\texttt{CMP}}(a)=S_a^C/(S_a^C+F_a^C)$). During validation, the scheduler first samples a node by its own outcome counts, then descends to its least-evaluated eligible role and least-evaluated eligible task within that role. Under this load balancing, the pooled Beta working-posterior mean converges almost surely to the uniformly role-weighted epoch utility $U_{\bm{j}}(a)$. Both final agent selection and evaluator promotion rely on the $\epsilon$-best-belief lower quantile ($\epsilon=0.05$, requiring at least 5 outcomes):

$$
BB_{\epsilon}(a)=\operatorname{Quantile}_{\epsilon}\!\left[\operatorname{Beta}(1+S_a,\,1+F_a)\right]
$$

For continuous $[0,1]$ utilities such as quadruped reward design, the Beta posterior is replaced by the Student-$t$ marginal posterior of a Normal–Gamma prior.

**2. Anchor-Gated Epoch Evaluator Replacement: prevent self-referential drift while bounding transition overhead**

Updating evaluators continuously alongside task agents violates the stationarity assumptions of tree search and allows generators to collude with increasingly lenient judges. RQGM assigns each evaluator-dependent role an independent evaluator slot and freezes its incumbent throughout an epoch, keeping every node–role–task success probability constant between checkpoints. At each checkpoint, the slot compares its incumbent against all archive challengers on a fixed ground-truth anchor (such as APReS peer-review decisions, IMO-GradingBench human grades, or CRAVE/DeepSWE verified patches). A challenger replaces the incumbent only if its anchor best-belief is strictly higher, with ties retained by the incumbent, ensuring anchor quality does not regress across epochs.

To keep utility transitions affordable, checkpoints are placed on an exponential schedule $\mathcal{C}_B(\rho, h)=\{\lfloor h\rho^q\rfloor\}$ (with $\rho=2$ in experiments). Proposition 6 proves that total record reprocessing across all checkpoints within budget $B$ is at most $\rho B/(\rho-1)$ (at most $2B$ for $\rho=2$), achieving linear $\mathcal{O}(B)$ overhead instead of the quadratic $\Theta(B^2/h)$ cost of dense uniform checkpointing.

**3. Dependency Tracking & Selective Erasure: preserve epoch-local fixed-criterion validity without discarding durable evidence**

When slot $m$ replaces its evaluator, historical records graded by the displaced evaluator no longer match the new utility distribution; retaining them locks archive rankings to stale criteria, whereas wiping the entire archive wastes expensive ground-truth evaluations. RQGM tags every utility record $z$ with its dependency set $\operatorname{dep}(z)$ of influencing evaluator slots and the active criteria $\kappa(z)$ at creation (anchor-independent records have $\operatorname{dep}(z)=\emptyset$). Upon transitioning slot $m$ to epoch $j'_m=j_m+1$, selective erasure filters each node's record set $\mathcal{Z}_a$ to retain only unaffected or already-current records:

$$
\operatorname{Erase}_{m}(\mathcal{Z}_a)=\bigl\{z\in\mathcal{Z}_a:\ m\notin\operatorname{dep}(z)\ \text{or}\ \kappa_m(z)=\kappa_m^{(j'_m)}\bigr\}
$$

All node counts, clade metaproductivity statistics, and role–task counters are immediately recomputed from the surviving records, while raw generated artifacts and logs remain intact. Old nodes are not eagerly re-scored; instead, they are re-evaluated on demand using cached outputs only when later search steps revisit them, avoiding redundant task-agent calls. Propositions 2, 3, and 5 establish that selective erasure preserves criterion consistency, rendering every epoch a valid fixed-criterion binary search problem to which HGM's optimality guarantees apply.

**4. Adversarial Pool & Curriculum Utility Evolution: curb judge self-preference and support non-stationary curricula**

Even an accurate ground-truth anchor consists mostly of human-authored examples, leaving learned judges vulnerable to over-accepting AI-generated artifacts (for example, the HGM-H paper reviewer accepts AI-written papers at $1.42\times$–$1.91\times$ the rate of human papers). RQGM leverages epoch boundaries to inject adversarial regularization: whenever a slot replaces its evaluator, the AI-generated papers or patches previously accepted by the displaced evaluator are harvested into an adversarial pool $P[m]$. Subsequent checkpoints score challengers on a composite objective combining positive anchor accuracy $p_+$, ordinary negative anchor accuracy $p_-$, and adversarial-pool rejection rate $r_P$:

$$
Q_P(e)=\frac{1}{2}p_+(e)+\frac{1}{4}p_-(e)+\frac{1}{4}r_P(e)
$$

This forces promoted evaluators to stay stringent on machine-generated outputs without abandoning the human anchor, imposing an implicit curriculum on the co-evolving task agents. The same epoch-transition mechanism also accommodates explicit task curricula: in quadruped reward design, RQGM expands the validation pool at evaluations 20 and 50 with 0.5 m and 1.0 m right-angle obstacles, steering search toward reward designers that transfer reliably to unseen jumping tasks.

### A Worked Example
In the paper writing and reviewing domain, both the initial writer and reviewer start from the same minimal single-call LLM template, anchored to 100 balanced APReS papers (50 accepted / 50 rejected) per split. During the first epoch, the meta-agent edits shared workspace code and prompts (adding parse-repair retries, raw-text unwrapping, and two-sided review calibration), while validation alternates between scoring writer drafts under the frozen reviewer (tagged with slot $m$) and scoring candidate reviewers on the APReS validation anchor ($\operatorname{dep}(z)=\emptyset$). At an exponential checkpoint, an evolved reviewer such as node 49 strictly surpasses the incumbent on anchor best-belief and takes over slot $m$: RQGM collects all AI-generated papers accepted by the displaced reviewer into the adversarial pool $P[m]$ and erases all slot-$m$ utility records while keeping all APReS anchor records intact. The archive rankings permanently shift (Spearman $\rho$ drops well below 1) while preserving the winning backbone lineage. Under the composite objective $Q_P(e)$, search then promotes an adversarial reviewer (node 31) with a conjunctive acceptance standard that lowers AI-paper acceptance to 29%–31%—matching its 32% acceptance rate on human test papers—which in turn drives the writer lineage (node 154) to adopt bounded-evidence writing rules and lift mean external four-reviewer panel acceptance from 21.8% to 40.5%.

## Key Experimental Results

### Main Results
RQGM is evaluated across five domains against the learned fixed-evaluator baseline HGM-H (which upgrades HyperAgents' DGM search to the more sample-efficient HGM while keeping evaluators frozen) and domain-specific static baselines:

| Domain / Benchmark | Model & Metric | RQGM (Ours) | HGM-H (Baseline) | Other Reference | Key Gain |
|---|---|---|---|---|---|
| DeepSWE (low effort) | GPT-6 Astra, held-out pass rate ($n=28$) | **82.1%** | 75.0% | GPT-6 Astra (mini-SWE-agent) 68.8% | +7.1 pp (nearly matches base high-effort 83.0%) |
| DeepSWE (med / high transfer) | GPT-6 Astra, held-out pass rate ($n=28$) | **85.7% / 85.7%** | 78.6% / 82.1% | GPT-6 Astra 76.8% / 83.0% | +7.1 pp / +3.6 pp |
| Polyglot Coding | GPT-5.5 (low), held-out pass rate ($n=166$) | **71.7%** | 69.9% | — | +1.8 pp with $1.35\times$–$1.72\times$ fewer search tokens |
| Reward Design (walk → jump) | Nemotron 3 Ultra (high), mean jump height (30 trials) | **0.365 ± 0.053** (5/5 runs jump) | 0.306 ± 0.128 (static, 3/5 jump) | Matches HyperAgents (Claude Sonnet 4.5) | +19% mean score at $3.85\times$–$4.33\times$ lower cost |
| Paper Writing (4-reviewer panel) | GPT-5.5 (low), mean acceptance over 100 papers | **38.8%** (gen.) / **40.5%** (spec.) | 21.8% ± 4.0% | — | $1.78\times$ at matched cost; $1.86\times$ for specialist |
| IMO Proof Writing (3-grader panel) | GPT-5.5 (low), 20-problem mean (0–7) / Pass@6 / Pass@7 | **4.33** / **61.7%** / 48.3% (spec.) | 3.73 / 51.7% / 45.0% | Static IMO25 4.07 / 55.0% / **55.0%** | Best mean & Pass@6; 4.03 without own grader (vs. HGM-H 3.60) |
| IMO Proof Grading | GPT-5.5 (low), IMO-GradingBench | **Best accuracy** | Lower | ProofAutoGrader lower | $3\times$ lower search cost than HGM-H |

Across the four-reviewer paper panel, the RQGM specialist writer (221.8M search tokens) attains **5.0%**, 40.0%, **86.0%**, and **31.0%** acceptance from Sakana, DGM-H, HGM-H, and RQGM-adversarial respectively (mean **40.5%**), while the cost-matched RQGM generalist (44.6M vs. HGM-H's 42.5M tokens) achieves 2.0%, **43.0%**, 81.0%, and 29.0% (mean 38.8%), substantially outperforming HGM-H (1.0%, 12.0%, 64.0%, 10.0%; mean 21.8%).

### Ablation Study
Mechanism ablations in the paper domain (Nemotron 3 Super, 12,288-evaluation budget) and proof domain (Nemotron 3 Ultra medium, 1,024-evaluation budget) isolate evaluator replacement, the adversarial pool, and selective erasure:

| Config (Paper / Proof Domain) | Paper: Reviewer Anchor Acc. (%) ↑ | Proof: Prover Specialist Score (0–7) ↑ | Proof: Grader Exact Agreement (%) ↑ | Proof: Grader MAE/7 ↓ | Note |
|---|---|---|---|---|---|
| Full mechanism | **95.0 ± 10.3** | **3.60** [2.55, 4.67] | **67.3** [57.6, 76.9] | **0.122** [0.088, 0.160] | Best across all metrics |
| Pool off | 91.2 ± 7.4 | 3.14 [2.13, 4.20] | 58.8 [47.6, 69.8] | 0.169 [0.122, 0.217] | Judge leniency unregularized; both prover and grader drop |
| No erasure | 92.9 ± 10.8 | — | — | — | Stale records lock rankings (Spearman $\rho \ge 0.90$) |
| Fixed reviewer / Transitions off | 78.2 ± 4.4 | 2.64 [1.74, 3.55] | 56.0 [44.7, 67.2] | 0.197 [0.146, 0.247] | Paper writer saturates static judge at 100% val acc.; largest proof drop |
| Coupled HGM (co-evolved code, frozen search judge) | — | 3.05 [2.11, 4.04] | 65.7 [55.9, 75.1] | 0.141 [0.098, 0.185] | Lacks epoch judge transitions & adversarial pool; trails full RQGM |

### Key Findings
- **Selective erasure is essential for the curriculum effect**: Tracking Spearman $\rho$ between pre- and post-replacement archive rankings (Fig. 4) shows that with erasure enabled, every replacement permanently re-ranks the archive ($\rho$ settles well below 1 and never reverts) while preserving the winning backbone lineage; without erasure, $\rho$ remains $\ge 0.90$ and search stagnates on old nodes.
- **Only high-anchor evaluators provide discriminative search signal on DeepSWE**: The first six seated DeepSWE reviewers accept 81.8%–100.0% of failing patches, offering almost no filtering signal. Only the final reviewer (`54ce092`, anchor score 0.48, which applies patches to a scratch Git copy) cuts failing-patch acceptance from 85% to 19% on shared patches (raising balanced accuracy from 0.52 to 0.64).
- **Adversarial regularization eliminates AI self-preference at modest raw-accuracy cost**: On held-out APReS papers, HGM-H reaches 88% accuracy (45% acceptance) but accepts AI papers at $1.42\times$–$1.91\times$ the human rate. The adversarial RQGM reviewer trades raw accuracy down to 80% in exchange for calibrating human acceptance (32%) to match AI-paper acceptance (29%–31%).
- **Validation dominates search cost, enabling $13\times$ hybrid-model savings**: Validation accounts for 65%–70% of blended tokens across headline runs, whereas expansion accounts for only 3%–23%. Routing search-time task-agent calls to Nemotron 3 Ultra while keeping GPT-5.5 (low) for expansion reduces price-equivalent search cost by $\approx 13.0\times$ (1.87M GPT-5.5-equivalent tokens) while nearly matching full GPT-5.5 APReS accuracy.

## Highlights & Insights
- **Controlled utility evolution reconciles open-endedness with tree-search theory**: Freezing evaluators within epochs and selectively erasing only slot-dependent records preserves HGM's epoch-local validity while supporting arbitrary evaluator upgrades, adversarial objectives, and task curricula at $\mathcal{O}(B)$ linear overhead.
- **Shared workspaces turn multi-objective search into a force multiplier**: Co-locating task agents and evaluators in one editable codebase allows 83%–90% of accepted patches to improve shared infrastructure (parse retries, tool budgets, contract checklists), beating single-objective fixed-evaluator search in both quality and token efficiency.
- **Harvesting displaced-judge accepts as an adversarial pool**: Human anchors alone cannot anticipate every artifact failure mode generated by an evolving agent; recycling papers or patches falsely accepted by the previous evaluator into the next epoch's negative pool is a clean, transferable recipe for RLHF reward hardening and LLM-as-a-Judge pipelines.

## Limitations & Future Work
- **Anchor quality bounds evaluator evolution**: As acknowledged in Appendix G, a noisy or biased ground-truth anchor can let evaluators drift across epochs, while an accurate anchor still confines evaluators to its own decision boundary unless additional objectives (such as adversarial pools) are layered on top.
- **Open-ended domains still rely on automated evaluation panels**: Final comparisons for paper writing and IMO proof writing use multi-model automated panels rather than blind human expert review; on IMO proofs, the RQGM specialist surpasses the hand-engineered IMO25 pipeline on mean score and Pass@6, but still trails it on full-credit Pass@7 (48.3% vs. 55.0%).
- **Within-epoch stationarity can be perturbed by real-world API drift**: Silent backend model updates or non-deterministic tool environments weaken the fixed-law assumption inside an epoch; future work could pair online drift detectors with adaptive checkpoints and sparse human-in-the-loop anchor refreshes.

## Related Work & Insights
- **vs DGM / HGM / HyperAgents**: These works turn the Gödel Machine into empirical code-tree search—with HGM introducing clade metaproductivity and HyperAgents generalizing to arbitrary task domains—but all keep evaluation fixed outside the loop. RQGM builds directly on HGM and HyperAgents' shared workspace while internalizing evaluator evolution via controlled utility evolution.
- **vs Weight-Space Co-Evolution (Self-Rewarding, CURE, SCORE, EvoRubrics)**: Prior co-evolution methods jointly adapt generators and rewards inside gradient-based training of a single model, risking self-referential drift without external grounding. RQGM searches over agentic codebases and gates every evaluator promotion on an external ground-truth anchor plus epoch-boundary adversarial pools.
- **vs Who Grades the Grader (Zhang et al., 2026c)**: Both frameworks co-evolve evaluation criteria with agent skills under ground-truth guards, but RQGM embeds this discipline inside recursive code-level self-improvement and demonstrates the necessity of selective erasure and adversarial replay for sustained progress.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Elegantly unifies Red Queen co-evolution with Gödel Machine tree search through controlled utility evolution and selective erasure.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Spans five diverse domains (coding, paper writing/review, Olympiad proof writing/grading, reward design) with mechanism ablations, cost breakdowns, and lineage analyses.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear narrative, disciplined use of formalism, and tight alignment between theoretical propositions and empirical diagnostics.
- Value: ⭐⭐⭐⭐⭐ Provides a general, theoretically grounded recipe for overcoming benchmark saturation, hard-to-verify domains, and LLM-judge self-preference in self-improving AI systems.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Co-Evolving Acting and Forecasting for Language Agents](co-evolving_acting_and_forecasting_for_language_agents.md)
- [\[ICLR 2027\] AgentTime: Can Agents Estimate and Control Their Own Runtime?](agenttime_can_agents_estimate_and_control_their_own_runtime.md)
- [\[ICLR 2026\] Huxley-Gödel Machine: Human-Level Coding Agent Development by an Approximation of the Optimal Self-Improving Machine](../../ICLR2026/llm_agent/huxley-godel_machine_human-level_coding_agent_development_by_an_approximation_of.md)
- [\[ICLR 2026\] Darwin Gödel Machine: Open-Ended Evolution of Self-Improving Agents](../../ICLR2026/llm_agent/darwin_gödel_machine_open-ended_evolution_of_self-improving_agents.md)
- [\[ICLR 2027\] EvoHarnessBench: Can Your Agents Keep Pace with an Evolving Harness?](evoharnessbench_can_your_agents_keep_pace_with_an_evolving_harness.md)

</div>

<!-- RELATED:END -->
