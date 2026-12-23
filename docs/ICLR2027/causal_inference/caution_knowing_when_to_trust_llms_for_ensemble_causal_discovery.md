---
title: >-
  [Paper Note] CauTion: Knowing When to Trust LLMs for Ensemble Causal Discovery
description: >-
  [ICLR 2027][Causal Inference][Causal Discovery] CauTion calibrates LLM and statistical algorithm reliability without ground-truth labels via cross-algorithm consensus and LOO evaluation, selectively querying LLMs on disputed edges to achieve top SHD and F1 across six benchmarks.
tags:
  - ICLR 2027
  - Causal Inference
  - Causal Discovery
  - Large Language Models
  - Trust Calibration
date: 2026-12-19
content_hash: be15d0a6749e8586
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/causal_inference/caution_knowing_when_to_trust_llms_for_ensemble_causal_discovery/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/causal_inference/caution_knowing_when_to_trust_llms_for_ensemble_causal_discovery/) for clean math rendering, diagrams, and cross-venue search.

# CauTion: Knowing When to Trust LLMs for Ensemble Causal Discovery

**Conference**: ICLR 2027  
**arXiv**: [2606.03602](https://arxiv.org/abs/2606.03602)  
**Code**: [https://anonymous.4open.science/r/CauTion-37C6](https://anonymous.4open.science/r/CauTion-37C6)  
**Area**: Causal Inference  
**Keywords**: Causal Discovery, Large Language Models, Trust Calibration, Ensemble Learning, Directed Acyclic Graph  
**Web**: [https://en.papernotes.org/ICLR2027/causal_inference/caution_knowing_when_to_trust_llms_for_ensemble_causal_discovery/](https://en.papernotes.org/ICLR2027/causal_inference/caution_knowing_when_to_trust_llms_for_ensemble_causal_discovery/)  

## TL;DR
CauTion is an annotation-free trust-calibrated ensemble framework that estimates the separate reliability of LLMs and statistical causal discovery algorithms via cross-algorithm consensus and leave-one-out evaluation, selectively invoking the LLM only when algorithmic evidence is indecisive to achieve the best or tied-best SHD and F1 across six standard benchmarks and a newly constructed synthetic network.

## Background & Motivation
Recovering causal graphs from observational data is fundamental to scientific discovery and robust AI, yet purely data-centric causal discovery methods face persistent bottlenecks. Constraint-based algorithms (such as PC and FCI) are sensitive to finite-sample conditional independence test errors and recover only a Markov equivalence class (MEC), leaving many edges undirected. Score-based methods (such as GES, GRaSP, and CAMML) and continuous optimization methods (such as NOTEARS-MLP and DAGMA) are prone to local optima and sensitive to distributional assumptions, score choices, or thresholding hyperparameters. To compensate for these statistical limits, recent work augments causal discovery with semantic priors from large language models (LLMs). Existing LLM-augmented approaches fall into two camps: global methods (such as LLM-BFS, SCP, ET-MCMC, CMA, and CauScientist) query the LLM across all $O(n^2)$ variable pairs, incurring heavy token costs or degraded reasoning accuracy as graph size grows; undirected-only methods (such as LLM-MEC) narrow queries to unoriented edges in a pre-computed MEC, but remain tied to a single upstream algorithm (PC), suffer from cascading errors when orientations propagate sequentially via Meek rules, and do not guarantee a fully oriented directed acyclic graph (DAG).

The central tension is that, without access to ground-truth causal graphs, neither statistical algorithms nor LLMs have known reliability: statistical outputs reflect finite-sample noise and algorithm-specific inductive bias, while LLM judgments suffer from hallucinations, domain gaps, and overconfidence. Existing methods lack a data-driven mechanism to measure how trustworthy each source is on a given dataset before combining them, and most rely on at most one statistical baseline, leaving the final graph vulnerable to both LLM mistakes and single-algorithm bias.

This paper reframes LLM-augmented causal discovery as a trust-calibrated arbitration problem built on the observation that edges unanimously supported by diverse statistical algorithms achieve near-perfect accuracy and thus provide free proxy supervision. **Core idea: use cross-algorithm consensus to directly resolve most high-confidence variable pairs and serve as proxy labels, calibrate LLM and ensemble accuracies separately for edge existence and direction without external annotations, selectively query the LLM only on disputed edges whose algorithmic margin can be overturned by the calibrated trust weight, and apply margin-constrained cycle repair to guarantee a valid DAG.**

## Method

### Overall Architecture
CauTion takes an observational dataset and variable names as input and outputs a valid directed acyclic graph (DAG) without requiring external labels or model fine-tuning. Its pipeline runs in four sequential stages: first, an ensemble of diverse statistical causal discovery algorithms partitions all variable pairs into a consensus set and a disputed set; second, an annotation-free calibration stage uses consensus pairs and leave-one-out agreement to estimate task-specific accuracies and trust weights for both the LLM and the algorithm ensemble; third, disputed pairs undergo selective trust-weighted voting that queries the LLM only when algorithmic margins fall below the calibrated override threshold; finally, a cycle-repair step resolves any remaining directed cycles on uncertain edges to guarantee acyclicity.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input: Observational Data + Variable Names"] --> B["Algorithm Ensemble & Consensus Filtering<br/>PC/GES/CAMML split pairs into consensus & disputed"]
    B -->|Consensus edges added directly| E["DAG Cycle Repair<br/>Flip or remove only uncertain cycle edges"]
    B -->|Consensus set as proxy labels| C["Annotation-Free Trust Calibration<br/>Stratified LLM calibration + LOO algorithm calibration"]
    C -->|Task-specific trust weights| D["Selective Trust-Weighted Arbitration<br/>Query LLM only when margin is below threshold"]
    B -->|Disputed pairs to arbitration| D
    D --> E
    E --> F["Output: Valid Causal DAG"]
```

### Key Designs

**1. Algorithm Ensemble & Consensus Filtering: shrinking the disputed set while creating proxy supervision**

Relying on a single statistical algorithm exposes the entire graph to that algorithm's structural bias, whereas querying an LLM on all $O(n^2)$ pairs exposes the graph to widespread LLM errors and high token costs. CauTion runs an ensemble $\mathcal{A}$ of three complementary algorithms (PC, GES, and CAMML by default) and maps each algorithm's output on every unordered pair $e=\{i,j\}$ to one of four votes: forward (`fwd`), reverse (`rev`), undirected (`undir`), or absent (`none`). Undirected votes contribute $0.5$ to both directions when accumulating $w_{\text{fwd}}(e)$, $w_{\text{rev}}(e)$, and $w_{\text{none}}(e)$. Any pair unanimously supported in one category ($w_{\text{fwd}}$, $w_{\text{rev}}$, or $w_{\text{none}}$ equals $|\mathcal{A}|$) is placed in the consensus set $\mathcal{C}$ and resolved directly; all remaining pairs form the disputed set $\mathcal{D}$.

This filtering plays a dual role: it eliminates over 92%–96% of variable pairs on medium-to-large graphs before any LLM arbitration, and because consensus edges achieve 92.7%–99.8% empirical accuracy across benchmarks, they provide high-purity proxy ground truth for downstream reliability estimation.

**2. Annotation-Free Trust Calibration: decoupling existence and direction reliability**

Prior LLM-augmented methods assume uniform LLM reliability across domains and reasoning subtasks, allowing weak semantic priors to override strong statistical evidence. CauTion separates edge existence from edge direction because knowing whether a causal link exists and knowing which variable is the cause rely on distinct reasoning capabilities. It first estimates the soft target edge distribution $(p_{\text{exist}}, p_{\text{none}})$ over $\mathcal{D}$ from algorithmic vote fractions so that calibration accounts for class shift between consensus and disputed pairs. For prompting, the LLM first infers a domain description (injected into the shared system prompt) and inline variable interpretations while withholding consensus edges during calibration to prevent label leakage; every direction query is issued twice in opposite framings ($A\to B$ and $B\to A$), retaining only consistent answers to remove position bias.

To calibrate the LLM, CauTion draws $n_{\text{calib}}=30$ consensus pairs stratified by $(p_{\text{exist}}, p_{\text{none}})$, reweights conditional accuracies to compute $acc_{\text{LLM,exist}} = p_{\text{exist}} \cdot acc_{\text{cond,exist}} + p_{\text{none}} \cdot acc_{\text{cond,none}}$, and measures direction accuracy $acc_{\text{LLM,dir}}$ over consistent double-framed responses. On the statistical side, leave-one-out (LOO) evaluation compares each algorithm $A$ against the majority vote of the remaining algorithms across $\mathcal{C}\cup\mathcal{D}$ (excluding ties) to obtain $acc_{\text{exist}}^A$ and $acc_{\text{dir}}^A$, then aggregates with the above-median mean so weak members do not pull down the ensemble estimate ($acc_{\text{algo,exist}}$, $acc_{\text{algo,dir}}$). Finally, independent trust weights are computed as a power ratio of above-chance accuracies (baseline $0.5$, sharpening exponent $\beta=3$, falling back to $0.5$ if both sources are at or below chance):

$$\alpha_{\text{task}} = \frac{\max(0,\, acc_{\text{LLM,task}} - 0.5)^{\beta}}{\max(0,\, acc_{\text{LLM,task}} - 0.5)^{\beta} + \max(0,\, acc_{\text{algo,task}} - 0.5)^{\beta}}, \quad \text{task} \in \{\text{exist}, \text{dir}\}$$

**3. Selective Trust-Weighted Arbitration: margin-gated LLM invocation**

Even with calibrated weights, querying the LLM on every disputed pair wastes tokens and risks perturbing pairs where statistical evidence is already decisive. For each disputed pair $e \in \mathcal{D}$, CauTion resolves existence first and then direction. Algorithm votes are weighted by each algorithm's calibrated accuracy $acc_{\text{exist}}^A$ to produce an existence score $v_{\text{exist}}(e)$ and margin $m_{\text{exist}} = |v_{\text{exist}} - v_{\text{none}}|$. Incorporating an LLM prediction yields the convex combination:

$$q_{\text{exist}} = (1 - \alpha_{\text{exist}}) \cdot v_{\text{exist}} + \alpha_{\text{exist}} \cdot \mathbf{1}[\hat{e} = \texttt{exist}]$$

Because the LLM can overturn the algorithmic majority only when $m_{\text{exist}} \le \theta_{\text{exist}} = \alpha_{\text{exist}} / (1 - \alpha_{\text{exist}})$, CauTion skips the LLM entirely whenever the margin exceeds this exact threshold. Pairs determined to exist proceed symmetrically to direction voting: algorithms predicting a definite direction are weighted by $acc_{\text{dir}}^A$ to obtain $v_{\text{fwd}}(e)$ and margin $m_{\text{dir}} = |v_{\text{fwd}} - v_{\text{rev}}|$, and the LLM is queried (with double-framing) only when $m_{\text{dir}} < \theta_{\text{dir}} = \alpha_{\text{dir}} / (1 - \alpha_{\text{dir}})$. If the two framings disagree, the decision falls back to the algorithm vote alone.

**4. DAG Cycle Repair: threshold-constrained iterative repair with deterministic fallback**

Independent pairwise voting avoids the cascading errors of sequential Meek-rule propagation in LLM-MEC, but the assembled directed graph may still contain cycles. Whenever a directed cycle is detected, CauTion restricts repair candidates to algorithmically uncertain edges using the same calibrated thresholds: `Flip` is allowed only if $m_{\text{dir}}(e) < \theta_{\text{dir}}$, and `Remove` is allowed only if $m_{\text{exist}}(e) < \theta_{\text{exist}}$. The cycle path, variable interpretations, and eligible actions are presented to the LLM, which selects one action per iteration; applied actions are removed from the action set to prevent oscillation. If eligible LLM actions are exhausted while cycles remain, edges on the remaining cycle are removed in ascending order of $v_{\text{exist}}$ until the graph is strictly acyclic.

### A Worked Example
Consider the largest benchmark, Win95pts ($n=76$ variables, $2,850$ unordered pairs). In Stage 1, PC, GES, and CAMML unanimously agree on $2,754$ pairs (96.6% filter rate, 99.6% accuracy), leaving just $96$ disputed pairs. In Stage 2, CauTion estimates $(p_{\text{exist}}, p_{\text{none}})$ from those $96$ pairs, samples $n_{\text{calib}}=30$ stratified consensus pairs (batched up to 10 pairs per call at temperature 0.0) to calibrate the LLM, runs LOO calibration for PC/GES/CAMML across all $2,850$ pairs, and computes $\alpha_{\text{exist}}$ and $\alpha_{\text{dir}}$ with $\beta=3$. In Stage 3, only disputed pairs whose algorithmic margins fall below $\theta_{\text{exist}}$ or $\theta_{\text{dir}}$ trigger LLM queries, keeping total token usage across the entire run to 26,267 tokens (under 1% of SCP). Finally, Stage 4 repairs any remaining cycles via threshold-eligible flip/remove actions, outputting a valid 76-node DAG with an average SHD of 28.4.

## Key Experimental Results

### Main Results
Evaluation covers six discrete Bayesian networks from `bnlearn` (5 independently forward-sampled datasets of 5,000 samples each; Claude-Sonnet-4.6 as the primary LLM backend; PC, GES, and CAMML as the ensemble) plus a newly constructed 15-node synthetic network (`Airport`). Mean SHD ($\downarrow$) and F1 (%, $\uparrow$) across the six main benchmarks are summarized below:

| Method | Cancer (n=5) SHD / F1 | Insurance (n=27) SHD / F1 | Water (n=32) SHD / F1 | Alarm (n=37) SHD / F1 | Barley (n=48) SHD / F1 | Win95pts (n=76) SHD / F1 |
|--------|----------------------|---------------------------|-----------------------|-----------------------|------------------------|--------------------------|
| PC | 2 / 50.0 | 25 / 63.7 | 55 / 46.1 | 14 / 85.9 | 56 / 49.4 | 72 / 56.6 |
| GES | **0** / **100.0** | 22 / 72.9 | 47 / 50.2 | 8 / 91.2 | 54 / 64.0 | 40 / 80.8 |
| CAMML | 2 / 50.3 | 27 / 60.5 | 55 / 31.8 | 9 / 85.8 | 77 / 34.7 | 66 / 67.1 |
| NOTEARS-MLP | 3 / 26.7 | 50 / 33.8 | 63 / 9.4 | 52 / 30.6 | 84 / 19.3 | 142 / 23.3 |
| DAGMA | 4 / 0.0 | 51 / 27.0 | 58 / 20.9 | 33 / 58.0 | 82 / 5.6 | 103 / 43.9 |
| CORR-LLM | **0** / **100.0** | 23 / 74.7 | 42 / 53.5 | 16 / 80.2 | 78 / 46.1 | 78 / 58.0 |
| LLM-BFS | **0** / **100.0** | 25 / 73.3 | 54 / 51.8 | 44 / 49.4 | 121 / 28.1 | 147 / 23.2 |
| SCP | 1 / 70.0 | 20 / 72.3 | 53 / 47.3 | 10 / 87.2 | 57 / 47.0 | 69 / 58.7 |
| ET-MCMC | **0** / 91.4 | 21 / 73.7 | 52 / 44.5 | 10 / 86.5 | 90 / 29.0 | 95 / 60.7 |
| LLM-MEC | 2 / 50.0 | 24 / 64.1 | 54 / 44.7 | 13 / 84.9 | 61 / 44.3 | 72 / 56.6 |
| **CauTion (Ours)** | **0** / **100.0** | **13** / **85.7** | **39** / **59.2** | **5** / **93.8** | **43** / **68.4** | **28** / **84.2** |

For exact Structural Intervention Distance (SID), CauTion also achieves the best or tied-best score on five of six benchmarks (Cancer 0, Insurance 199, Alarm 38, Barley 743, Win95pts 343), trailing LLM-BFS slightly only on Water (377 vs. 374). On the newly constructed non-public `Airport` network ($n=15, |E|=23$), CauTion outperforms all baselines with SHD 2, F1 95.7%, and SID 8 (compared to the runner-up LLM baseline CORR-LLM at SHD 5, F1 89.4%, and SID 8).

### Ablation Study
The paper ablates five edge-resolution strategies in Figure 3 (Consensus only, LLM Only, Majority Vote, Cons + LLM, and full CauTion) and quantifies consensus filtering statistics and Win95pts efficiency in the appendix:

| Dataset | Nodes | Total Pairs | Disputed | Filtered | Filter Rate | Consensus Acc. |
|---------|-------|-------------|----------|----------|-------------|----------------|
| Cancer | 5 | 10 | 7 | 3 | 30.0% | 100.0% |
| Insurance | 27 | 351 | 26 | 325 | 92.6% | 97.8% |
| Water | 32 | 496 | 31 | 465 | 93.8% | 92.7% |
| Alarm | 37 | 666 | 23 | 643 | 96.5% | 99.8% |
| Barley | 48 | 1,128 | 70 | 1,058 | 93.8% | 98.2% |
| Win95pts | 76 | 2,850 | 96 | 2,754 | 96.6% | 99.6% |

On Win95pts ($n=76$), CauTion runs in 4,387 s (of which CAMML accounts for 4,077 s) using 26,267 tokens. By contrast, SCP takes 25,116 s and 3,029,612 tokens (115$\times$ more tokens), LLM-BFS uses 2,971,861 tokens, and LLM-MEC uses 1,659 tokens but requires 35,857 s (about 8$\times$ slower) due to MEC risk computations.

### Key Findings
- **Trust calibration is decisive on disputed edges**: Consensus only leaves too many true edges missing, while Majority Vote improves over single algorithms yet remains bounded by purely statistical identifiability. Handing all disputed edges directly to the LLM (`Cons + LLM`) underperforms Majority Vote on Alarm and Win95pts because it over-trusts the LLM; full CauTion surpasses both by calibrating trust weights.
- **Gains widen with graph scale**: On Win95pts ($n=76$), CauTion cuts SHD to 28 versus 69 for the best competing LLM baseline (SCP) and 40 for the best statistical baseline (GES), whereas global LLM methods (CORR-LLM, LLM-BFS, ET-MCMC) deteriorate sharply on larger networks.
- **Strong robustness across LLM backends**: Tested across six models spanning wide capability tiers (Claude-Sonnet-4.6, GPT-5.2, Llama-3.3-70B-Instruct, DeepSeek-V3.2, Qwen3-8B, and Llama-3.1-8B-Instruct), CauTion maintains the lowest SHD with minimal cross-model variance, whereas CORR-LLM spans 13–562 SHD on Alarm and LLM-BFS collapses from 100 to 459 SHD on Barley.

## Highlights & Insights
- **Cross-algorithm consensus as free proxy supervision**: Rather than relying on hand-picked error rates or poorly calibrated token log-probabilities (as in LLM-MEC), CauTion harvests unanimous agreement across diverse statistical learners to estimate LLM reliability online without any ground-truth labels.
- **Task-decoupled calibration with an exact query-skipping gate**: Separating edge existence from direction reflects how LLMs actually behave on causal graphs, and deriving the closed-form margin threshold $\alpha/(1-\alpha)$ simultaneously cuts token cost and prevents LLM noise from overriding confident statistical votes.
- **Transferable hybrid-decision recipe**: The pattern of extracting proxy labels from an ensemble of statistical solvers, calibrating both statistical and LLM reliability without annotations, and gating LLM intervention by decision margin transfers naturally to time-series anomaly detection, biological network inference, and knowledge graph completion.

## Limitations & Future Work
- **Uniformity assumption between consensus and disputed pairs**: LLM calibration assumes that semantic accuracy measured on consensus edges generalizes to disputed edges, yet disputed edges often correspond to subtler causal effects or confounders where LLM accuracy may be lower than estimated.
- **Runtime bottleneck and discrete-data scope**: Experiments focus on discrete Bayesian networks with 5,000 samples using PC, GES, and CAMML, where CAMML alone accounts for over 90% of wall-clock runtime on Win95pts (4,077 s out of 4,387 s); performance on continuous nonlinear data, small sample regimes, or latent-confounder settings remains untested.
- **Global rather than edge-level trust weights**: Both $\alpha_{\text{exist}}$ and $\alpha_{\text{dir}}$ are shared scalars across the whole graph; future work could estimate finer-grained edge- or subgraph-level reliability based on variable semantic clarity and swap CAMML for faster score-based solvers on very large graphs.

## Related Work & Insights
- **vs SCP / ET-MCMC / LLM-BFS (Global LLM methods)**: Global methods expose all $O(n^2)$ pairs to uncalibrated LLM judgments and either omit statistical grounding or tie themselves to a single statistical algorithm; CauTion filters out 92%–97% of pairs via multi-algorithm consensus and weights LLM arbitration by calibrated accuracy, improving both large-graph accuracy and token efficiency.
- **vs LLM-MEC (Undirected-only method)**: LLM-MEC relies on a single upstream PC graph, propagates Meek rules sequentially (causing error cascades), and can terminate with undirected edges remaining; CauTion aggregates multiple algorithms in parallel, avoids sequential error amplification, guarantees a DAG via cycle repair, and runs ~8$\times$ faster.
- **vs CauScientist / CMA (Iterative refinement methods)**: Iterative agentic approaches pass the full graph to the LLM over $T$ rounds ($O(Tn^2)$ decision volume) with local BIC or deep SCM checks; CauTion avoids costly global refinement loops through a single-pass, annotation-free trust calibration and selective voting pipeline.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Formulates LLM-augmented causal discovery as annotation-free trust calibration and margin-gated arbitration with a clean analytical gating rule.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Thoroughly evaluated on six multi-scale bnlearn benchmarks, a newly built synthetic network, and six diverse LLM backends, though limited to discrete observational datasets without latent confounders.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear motivation, crisp mathematical formulation, and comprehensive appendix details covering prompts, pseudocode, and efficiency.
- Value: ⭐⭐⭐⭐⭐ Training-free, label-free, and highly practical for scaling reliable LLM-assisted causal discovery while dramatically cutting token usage.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] Causal Discovery in the Wild: A Voting-Theoretic Ensemble Approach](../../ICLR2026/causal_inference/causal_discovery_in_the_wild_a_voting-theoretic_ensemble_approach.md)
- [\[ICLR 2026\] Efficient Ensemble Conditional Independence Test Framework for Causal Discovery](../../ICLR2026/causal_inference/efficient_ensemble_conditional_independence_test_framework_for_causal_discovery.md)
- [\[ICLR 2027\] Discrete Score Matching Enables Causal Discovery from Count Data](discrete_score_matching_enables_causal_discovery_from_count_data.md)
- [\[ICLR 2027\] CausaLab: A Scalable Environment for Interactive Causal Discovery Toward AI Scientists](causalab_a_scalable_environment_for_interactive_causal_discovery_toward_ai_scien.md)
- [\[ACL 2025\] On the Reliability of Large Language Models for Causal Discovery](../../ACL2025/causal_inference/llm_causal_discovery_reliability.md)

</div>

<!-- RELATED:END -->
