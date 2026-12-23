---
title: >-
  [Paper Note] Trajectory-Cost Optimization for Multi-Stage LLM Routing with Finite-Sample Deployment Guarantees
description: >-
  [AAAI 2027][LLM Efficiency][Multi-stage routing] BABR uses downstream costs to route language-model calls and independently certifies selective risk and minimum automation coverage.
tags:
  - AAAI 2027
  - LLM Efficiency
  - Multi-stage routing
  - Trajectory cost
  - Selective risk
content_hash: e548733a0202d717
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/llm_efficiency/trajectory-cost_optimization_for_multi-stage_llm_routing_with_finite-sample_depl/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/llm_efficiency/trajectory-cost_optimization_for_multi-stage_llm_routing_with_finite-sample_depl/) for clean math rendering, diagrams, and cross-venue search.

# Trajectory-Cost Optimization for Multi-Stage LLM Routing with Finite-Sample Deployment Guarantees

**Conference**: AAAI 2027 (author-reported, not independently verified)  
**arXiv**: [2612.02027](https://arxiv.org/abs/2612.02027)  
**Code**: [https://github.com/XLIAaron/BABR](https://github.com/XLIAaron/BABR)  
**Area**: LLM Efficiency  
**Keywords**: multi-stage routing, trajectory cost, Bellman recursion, selective risk, automation coverage  
**Web**: [https://en.papernotes.org/AAAI2027/llm_efficiency/trajectory-cost_optimization_for_multi-stage_llm_routing_with_finite-sample_depl/](https://en.papernotes.org/AAAI2027/llm_efficiency/trajectory-cost_optimization_for_multi-stage_llm_routing_with_finite-sample_depl/)  

## TL;DR

Boundary-Adaptive Bellman Routing (BABR) bases escalation on the cost of the full call trajectory rather than the confidence of the current answer, jointly certifies selective risk and minimum automation coverage on independent data, and cuts trajectory cost by 7.7%–78.6% in every evaluable aggregated paired grid comparison across two question-answering benchmarks.

## Background & Motivation

A question-answering service with multiple models can start small and decide whether to escalate after seeing an answer. Fixed cascades such as FrugalGPT make that decision from the observed output, but the next model is typically predetermined. One-shot routers such as RouterDC can choose a model, but cannot change course based on an answer they have already seen. In a multi-stage service, low confidence suggests that committing may be a mistake; it does not identify which successor is worth invoking, or whether any extra call would be preferable to human review.

Optimizing cost alone can favor cheap early exits; constraining automated error alone can push too many hard queries to humans. Deployment calls for two distinct controls: how often automated answers are wrong, and what share of all requests are handled automatically. Both depend on the full path, so calibrating each model separately is not enough. Repeatedly screening policies and declaring a winner on the same finite sample also risks mistaking favorable selection noise for deployment evidence.

**Core idea: generate deployable routing policies using the expected remaining cost of successor calls, choose among the finite candidates, and certify the final policy once on independent data.**

## Method

### Overall Architecture

The inputs are a finite directed acyclic graph (DAG) of models, model-call and human costs, a selective-risk cap $\alpha$, and an automation floor $\kappa$. Offline, the fitting split supports continuation-aware control and boundary-adaptive generation, the optimization split supports buffered cost selection, and the independent certification split supports one-shot joint certification. Online, only a certified frozen policy is executed: after each call it commits the current answer, invokes a legal successor, or defers to a human. The test split is for reporting only, not selection or certification.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Model graph, costs,<br/>targets, and fitting split"] --> B["Continuation-aware control"]
    B --> C["Boundary-adaptive generation"]
    C -->|Freeze candidate class| D["Buffered cost selection"]
    E["Independent optimization split"] --> D
    D -->|Freeze policy and confidence budget| F["One-shot joint certification"]
    G["Independent certification split"] --> F
    F -->|Pass| H["Online execution<br/>Commit, escalate, or defer"]
    F -->|Fail| I["No certificate"]
```

### Key Designs

**1. Continuation-aware control: compare the current answer with the remaining cost of each legal continuation**

After every model call, BABR compares the fitted augmented costs of committing the current answer, invoking each legal successor, and deferring to a human. It chooses the action with the lowest value. The state records the query, which models have been called and in what order, their observed outputs, and earlier actions. A fixed chain permits only one successor; a skip-connected DAG can select one for each query. Uncalled model outputs and correctness labels may supply offline supervision but cannot enter the current decision as features. For example, output agreement is available only after both outputs have been observed.

Let $A_\pi$ indicate automated resolution and $W_\pi$ indicate an incorrect automated answer. Selective risk is $\Pr(W_\pi=1\mid A_\pi=1)$, and coverage is $\mathbb{E}[A_\pi]$. With coverage at least a positive $\kappa$, the risk constraint is equivalent to $\mathbb{E}[A_\pi(W_\pi-\alpha)]\le 0$. The objective counts all models called, including the entry model, plus $h$ if the request is deferred. The entry call is already paid for and is not charged again when comparing actions at the current state.

The risk shadow price $\mu$ prices automated error, and the coverage shadow price $\nu$ rewards automated resolution. Putting both expectation constraints into the Lagrangian and dropping a constant common to all actions gives Eq. (5):

$$
\widehat Q_a^{\mu,\nu}(S)=\begin{cases}
\mu(\widehat p(S)-\alpha)-\nu & a=\mathrm{Commit},\\
h & a=\mathrm{Defer},\\
c_j+\widehat G_j^{\mu,\nu}(S) & a=\mathrm{Invoke}(j).
\end{cases}
$$

Here $\widehat p(S)$ estimates the error probability of the current answer. The estimator $\widehat G_j^{\mu,\nu}(S)$ predicts augmented cost remaining **after** calling $j$, including potential later calls, human review, or the shadow-priced cost of an eventual commit, but excluding the present $c_j$. Fitting runs in reverse topological order: terminal states compare only commit and defer; each preceding state regresses the already constructed minimum successor-state values for the same fitting records onto currently visible features. L2-regularized logistic regression with isotonic calibration estimates commit risk and can be reused across prices within a fitting phase. Ridge regression on standardized features estimates continuation values and must be refitted for each price pair because the targets change. Exact ties favor commit, then successors ordered by call cost and graph index, then human deferral (Appendix S1.2 and S4.2–S4.4).

**2. Boundary-adaptive generation: concentrate finite probes near plausible admission regions**

A fixed price grid may spend much of the fitting budget on policies far from the deployment requirements. BABR uses the maximum individual action cost $S_c=\max\{h,\max_v c_v\}$ to normalize prices as $\bar\mu=\mu\alpha/S_c$ and $\bar\nu=\nu/S_c$. It divides the fitting split 50/50: one half fits provisional policies, and the other measures risk, coverage, and cost. At each of 25 fixed coverage-price rungs, it probes the risk-price axis with up to 8 geometric expansions, followed by 6 geometric bisections if a bracket is found, targeting the empirical boundary of the buffered risk condition. The boundary guides probing; it is not evidence that certification outcomes vary monotonically across prices.

All probes are retained. If some boundary records meet both risk and coverage requirements, the lowest-cost qualifying record anchors 5 additional probes at lower risk prices, so the search does not retain only conservative candidates. Prices are canonicalized to 6 decimal places and deduplicated. Provisional policies are discarded, and the retained price pairs are refitted on the entire fitting split to freeze the candidate class. The optimization split never generates prices, and the subsequent exact search ranges only over the frozen finite class, not the continuous price space (Appendix S1.3, Algorithms S1–S2).

**3. Buffered cost selection: reserve headroom for risk on the optimization split**

On the optimization split, each candidate produces $M$ automated answers, of which $K$ are wrong. A one-sided Clopper–Pearson upper bound $U$ uses the error fraction $K/M$; a lower bound $L$ uses the coverage fraction $M/n$. The risk denominator is the automated count, whereas the coverage denominator is the full sample size. Each candidate chooses from 9 risk-side failure budgets between $0.1\delta$ and $0.9\delta$, maximizing the smaller of the two unbuffered slacks. The remaining budget goes to coverage. A candidate with $M=0$ is excluded (Appendix S1.4).

Only candidates with $L\ge\kappa$ and $U+\min\{\lambda(U-K/M),\rho\alpha\}\le\alpha$ enter the cost comparison. The buffer grows with the gap between the upper bound and point estimate but is capped at a fraction of the risk target. This reduces the chance of sending a cheap, marginal policy to certification based on favorable sampling noise. The objective here is actual empirical trajectory cost, without shadow prices; exact cost ties go to the lexicographically smallest normalized price pair. If no candidate is admitted, the procedure returns `No Candidate` without opening the certification split. Neither the buffer nor the optimization-split bounds constitute the final certificate (Eq. (7)).

**4. One-shot joint certification: use fresh data to certify the frozen policy**

After freezing the selected policy and its confidence allocation, BABR runs only that policy on the independent certification split. Let $M_{\mathrm{cert}}$ be its automated count and $K_{\mathrm{cert}}$ its incorrect automated count. Certification requires nonzero automation, a selective-risk upper bound no higher than $\alpha$, and a coverage lower bound no lower than $\kappa$. The optimization buffer is not applied here. Failure returns `No Certificate`; the same sample cannot then be used to try a fallback. Another attempt requires fresh independent certification data or an explicit multiplicity correction specified in advance (Eq. (8), Appendix S1.5).

Once the policy is frozen, the automated count is binomial under population coverage. Conditional on the automated count, the error count is binomial under population selective risk. The one-sided bounds thus control their respective failure probabilities, which are added by a union bound without assuming independence between the statistics. Filtering queries along the route is already incorporated in those counts: certification concerns the full policy, not individual models, and does not require the risk regressor to be correct (Theorem 3, Appendix S2.5).

### A Worked Example

In the MMLU example from Appendix Fig. S3, two certified policies use the same test split (seed 0, $\alpha=0.05$, $\kappa=0.70$, $h=2c_{\mathrm{GPT}}$). Each query starts with Llama-3.2-3B. The router compares committing, deferring, and legal escalations; after any successor call, it adds the resulting output and compares actions again. The fixed chain sends all 1,761 queries escalated at the entry state to Qwen3-14B. The skip-connected DAG sends 596, 7, and 1,184 queries to Qwen3-14B, Llama-3.3-70B, and GPT-5.4, respectively. These are first escalation destinations, not sources of final answers. Mean trajectory cost on that split drops from 52.08 to 40.44; that is not the average reduction across the grid.

## Key Experimental Results

### Main Results

MMLU uses 13,936 deduplicated questions with complete caches (exact option-letter match); HotpotQA uses 14,000 questions sampled from its training split (normalized exact match). Methods share frozen outputs. Each seed assigns 3,000, 3,000, and 6,000 examples to fitting, optimization, and certification, with the rest for testing. Normalized to one 3B call, the four-model ledgers (3B, 14B, 70B, GPT) are $(1,4.8,25,36)$ and $(1,4.3,15.7,78.7)$, respectively. Each dataset and topology combination sweeps 192 deployment settings across 20 seeds, yielding 3,840 cells; $\delta=0.10$ and $(\lambda,\rho)=(2,0.2)$.

The table samples main-paper Table 1. Certification rates use all cells. For costs, the relative difference versus the baseline is calculated in each co-certified cell, averaged within each seed, then averaged across seeds. Negative values favor BABR. Co-certified sets vary by baseline, so these reductions cannot be used to rank the baselines by cost overall.

| Dataset | Topology | Comparator | BABR paired cost difference | BABR / comparator certification rate |
|---|---|---|---:|---:|
| MMLU | Skip-connected DAG | Best fixed path | -33.3% | 71.5% / 75.1% |
| MMLU | Fixed chain | CHA | -7.7% | 69.5% / 69.6% |
| HotpotQA | Skip-connected DAG | GraphRouter | Not applicable: no co-certified cells | 24.7% / 0.0% |
| HotpotQA | Fixed chain | FrugalGPT | -78.6% | 24.7% / 8.8% |

### Ablation Study

Ranges from the main ablation discussion and Table S7 span both datasets and both topologies. The signed measures are the relative cost difference and the percentage-point certification difference, respectively, for full BABR versus the ablation. Cost comparisons are still restricted to co-certified cells.

| Ablation | Full method's paired cost difference | Full method's certification difference | Change |
|---|---:|---:|---|
| Risk-first cascade | -43.8% to -29.5% | +3.4 to +13.2 percentage points | Uses risk thresholds and the cheapest legal successor without estimating continuation values |
| Fixed price catalogue | -15.4% to -12.9% | At most 0.4 percentage points in absolute value | Keeps Bellman control but replaces adaptive probing with 135 fixed price pairs |
| Unbuffered admission | +23.0% to +60.6% | +8.6 to +21.4 percentage points | Sets $\lambda=0$ in boundary probing and optimization-split admission; unchanged final certification |

### Key Findings

- On grid cells where both methods were certified, BABR reduced paired trajectory cost by 7.7%–78.6% in every evaluable aggregate comparison across baselines, datasets, and topologies. It did not always cover more settings on MMLU; for example, the best fixed path had a higher certification rate.
- At $\kappa=0.70$ and $h=2c_{\mathrm{GPT}}$, with $\alpha=0.10$ for MMLU and $\alpha=0.20$ for HotpotQA, BABR certifies in 20/20 seeds across all four combinations. Mean costs for the skip-connected DAG versus the fixed chain are 22.2 versus 30.8 on MMLU and 34.8 versus 35.1 on HotpotQA (Fig. 4).
- Some settings yielded no certificate for any method: on HotpotQA this occurred at $\kappa=0.70$ and $\alpha\le0.10$. In the appendix counterfactual, holding all HotpotQA outputs fixed and increasing $c_{70B}/c_{\mathrm{GPT}}$ from 0.199 to 0.694 raises the paired cost advantage of skip connections over the chain from 0.64% to 10.71%. Prices affect the value of skip edges without improving model answers (Table S4).

## Highlights & Insights

- Theorem 1 explains action regions using single crossing, closed weak-preference sets, and a fixed tie rule. Low-risk states can commit; the remaining states compare the best continuation against human deferral. This structure is not an error guarantee, and other fitted value functions may not satisfy single crossing.
- Theorem 2 compares against a within-class subset that has margins on population risk and coverage, determined in advance by inverting the binomial power of the admission rule. If that subset is nonempty, with independent optimization data and bounded costs, the selected population cost exceeds the best in the subset by no more than $2C_{\max}\sqrt{\log(4N/\eta)/(2n_{\mathrm{opt}})}$ with probability at least $1-\eta$, where $N$ is the frozen class size. This distinguishes selection error from the representation error of a class that may omit good policies.
- Theorem 3 bounds the probability of the joint event that a certificate is issued and at least one constraint is violated by $\delta$. It bounds neither failure conditional on certification nor the probability of obtaining a certificate. Separating flexible policy construction from one-use certification data is also useful in other question-answering services with human review.

## Limitations & Future Work

- Both benchmarks use cached evaluation. The ledger leaves out offline construction, router inference, and real queueing delays; the human cost is a scenario parameter. Follow-up evaluation should measure live requests, changing loads, and actual human turnaround instead of treating normalized costs as service prices.
- Certification relies on independent data from the deployment distribution. It does not cover model replacement, a changing user population, or other distribution shifts. Frequently updated services need a supply of fresh independent data and a recertification rule.
- A finite DAG and a finite candidate class limit which policies can be represented. Theorem 2 does not control the gap to the continuous price family or arbitrary path-legal policies. Tight risk and coverage targets can also leave the procedure without a selectable and certifiable policy.

## Related Work & Insights

- **vs FrugalGPT and AutoMix**: The study uses these as fixed-cascade or sequential-escalation comparators under shared admission and certification. AutoMix uses cached confidence in place of its native self-verification, so the results do not directly reproduce the full verification pipeline. BABR differs by comparing the augmented remaining costs of successors directly.
- **vs Learn Then Test and Pareto Testing**: These methods can control risks over prespecified families and can be designed to certify multiple candidates. BABR uses trajectory cost to generate and select policies, then tests only one independently. Its certificate has no candidate-class multiplicity penalty, but a failed policy cannot be replaced and retested on that certification split.

## Rating

- Novelty: 4/5. Dynamic programming and binomial certification are established; the contribution combines them in a router that prices successors and full trajectories.
- Experimental Thoroughness: 4/5. The study has paired comparisons, topology controls, and ablations, but no live service evaluation.
- Writing Quality: 4/5. The three guarantees have distinct scopes; the appendix is needed for the details of boundary probing and confidence allocation.
- Value: 4/5. Relevant to question-answering services with measurable objectives and independent certification data.
