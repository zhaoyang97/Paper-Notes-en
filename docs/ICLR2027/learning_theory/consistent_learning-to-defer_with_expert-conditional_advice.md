---
title: >-
  [Paper Note] Consistent Learning-to-Defer with Expert-Conditional Advice
description: >-
  [ICLR 2027][Learning Theory][Learning-to-Defer] Formulates joint expert routing and paid advice acquisition, proves inconsistency of product surrogates and variance inflation in augmented fitting, and proposes reference-conditional classification with consistency and variance-reduction guarantees.
tags:
  - ICLR 2027
  - Learning Theory
  - Learning-to-Defer
  - Surrogate Consistency
  - Variance Reduction
date: 2026-12-19
content_hash: eb5f47a88dd03cd2
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/learning_theory/consistent_learning-to-defer_with_expert-conditional_advice/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/learning_theory/consistent_learning-to-defer_with_expert-conditional_advice/) for clean math rendering, diagrams, and cross-venue search.

# Consistent Learning-to-Defer with Expert-Conditional Advice

**Conference**: ICLR 2027  
**arXiv**: [2603.14324](https://arxiv.org/abs/2603.14324)  
**OpenReview**: [https://openreview.net/forum?id=4URcCTVNZQ](https://openreview.net/forum?id=4URcCTVNZQ)  
**Area**: Learning Theory  
**Keywords**: Learning-to-Defer, Surrogate Consistency, Variance Reduction, Active Information Acquisition, Inverse-Probability Weighting  
**Web**: [https://en.papernotes.org/ICLR2027/learning_theory/consistent_learning-to-defer_with_expert-conditional_advice/](https://en.papernotes.org/ICLR2027/learning_theory/consistent_learning-to-defer_with_expert-conditional_advice/)  

## TL;DR
This paper introduces learning-to-defer with expert-conditional advice and proposes reference-conditional classification, a consistent surrogate that models each expert–source action's error conditional on an always-observed no-advice reference expert, avoiding product-surrogate inconsistency, reducing acquisition variance under limited training observations, and achieving the lowest mean dev loss across all evaluated fees on FEVER and Sensitive.

## Background & Motivation
Real-world decision pipelines—such as retrieval-augmented QA, tool-calling agents, and fraud screening—must decide both which expert should handle an input and which external information source that expert should receive, all before observing the advice itself. Crucially, the utility of an advice source depends on the expert consuming it: a retrieved passage may fix a smaller model's mistake while barely changing a stronger model's prediction. Acquiring advice also incurs costs not only at deployment but also during training, where purchasing every information source for every labeled example is often prohibitive. Standard Learning-to-Defer (L2D) treats each expert's available information as fixed, while recent frameworks such as Learning to Ask enrich only a single prediction route rather than capturing multi-expert, multi-source complementarity.

Extending standard surrogate losses to this joint decision problem exposes two distinct pitfalls. First, inspired by predictor–rejector formulations, a natural product of routing and advice losses turns out to be Bayes inconsistent: profiling out the advice score produces a row summary (such as $2\sqrt{uv}$ under exponential loss) that lets an unused, expensive source penalize an expert and flip the router's ranking. Second, flattening all expert–source pairs into an augmented cost-sensitive cross-entropy surrogate is Bayes consistent, yet under limited training advice with inverse-probability weighting (IPW) it suffers avoidable estimation variance. Specifically, ordinary augmented fitting introduces a strictly positive acquisition-count noise term even when the action's error is constant, and it inflates the error variance already explainable by an observed no-advice expert by the inverse acquisition probability $1/\rho$.

A key structural observation opens a cleaner path: regardless of which paid sources are missing on a given training record, the label and every fixed expert's no-advice prediction are always observed. **Core idea: designate one fixed no-advice expert as an always-observed reference, jointly learn the reference error probability and every action's error probability conditional on reference success or failure via binary cross-entropy, reconstruct expected task losses at test time via the law of total probability before adding exact known fees, and apply inverse-probability weighting only to observed paid-source blocks during limited-advice training.**

## Method

### Overall Architecture
Given only the raw input $x$, the policy selects one expert–source pair $(j,k)$ from $J$ fixed experts and $K$ paid sources plus a no-advice option $k=0$ ($N=J(K+1)$ total actions) to minimize expected task loss plus expert fee $\beta_j$ and source fee $\gamma_k$. Training supports both a full-observation regime (all sources acquired per record) and a limited-observation regime (a random subset of paid sources acquired per record with known positive inclusion probabilities), while no-advice expert losses are always available on every labeled record. A single network takes $x$ as input and outputs one reference logit plus two conditional logits per non-reference action; at deployment, these probabilities are recombined into marginal task-loss estimates, added to the exact known fees, and compared via argmin.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Raw input x & label y<br/>always-observed no-advice + sampled paid sources"] --> B["Reference-Conditional Decomposition & Joint Classification<br/>learn reference error & conditional action errors"]
    B --> C["Coupled Fractional Targets for Bounded Losses<br/>deterministic 2×2 weights via shared coupling"]
    C -->|limited advice| D["Inverse-Probability Weighted Limited-Advice Training<br/>weight observed paid blocks by I_k / ρ_k"]
    D --> E["Total-Probability Loss Reconstruction + Known Fees<br/>select optimal expert–source pair (j, k)"]
    C -->|full advice| E
```

### Key Designs

**1. Reference-Conditional Decomposition & Joint Classification: anchor on an always-observed expert to avoid inconsistency and cut variance**

Product surrogates fail Bayes consistency because minimizing the advice score for each expert yields a profiled loss $F(u,v)$ that couples the chosen and unchosen options—for instance, under exponential losses, cost rows $(0.10, 0.90)$ and $(0.20, 0.20)$ yield profiled losses $0.60$ vs. $0.40$, wrongly routing to expert 2 even though expert 1 with no advice is optimal. Meanwhile, under limited advice with acquisition probability $\rho < 1$, the augmented surrogate's implied cost estimator $\widehat{c}_{\mathrm{aug}}$ has scaled variance $\operatorname{Var}(Z)/\rho + (1/\rho - 1)(C - \mathbb{E}[c_t])^2$, which both fluctuates with random acquisition counts and inflates reference-explainable variance by $1/\rho$.

To resolve both issues, the method fixes one no-advice expert $i_0=(j_0,0)$ as a reference and decomposes every other action $i$'s error rate into the reference error probability $p^\star(x)$ and two conditional error probabilities $a_i^\star(x)$ (given reference success) and $b_i^\star(x)$ (given reference failure). A shared network predicts the reference logit $g(x)$ and conditional logits $h_{i,0}(x), h_{i,1}(x)$ jointly under binary cross-entropy. At deployment, where the reference outcome is unknown, the decoder reconstructs each action's normalized task loss via the law of total probability:

$$\widehat{v}_i(x) = \bigl(1 - \widehat{p}(x)\bigr)\widehat{a}_i(x) + \widehat{p}(x)\widehat{b}_i(x)$$

and selects $\widehat{\pi}(x) \in \arg\min_{(j,k)} \{B\widehat{v}_{j,k}(x) + \beta_j + \gamma_k\}$. Because fees enter only at decoding, estimation error arises solely from task losses. Asymptotically, this eliminates the acquisition-count variance term completely and reduces the limiting scaled variance to $\operatorname{Var}(\mathbb{E}[Z\mid E]) + \frac{1}{\rho}\mathbb{E}[\operatorname{Var}(Z\mid E)]$, estimating the reference-explained component from all records and amplifying only within-group residual variance by $1/\rho$.

**2. Coupled Fractional Targets for Bounded Losses: deterministic minimal-disagreement weights for arbitrary bounded task losses**

Under 0–1 classification loss, the reference's observed error directly selects which conditional head to train. Extending this mechanism to general bounded task losses $D_i \in [0,B]$ (such as regression or cost-sensitive losses) requires fractional targets without introducing Monte Carlo noise.

Normalizing each loss to $d_i = D_i / B \in [0,1]$, the method imagines drawing one shared uniform variable $U \sim \operatorname{Unif}[0,1]$ to couple auxiliary binary indicators $\widetilde{Z}_{i_0}$ and $\widetilde{Z}_i$, and evaluates their exact $2\times 2$ joint probabilities analytically without sampling:

$$t_{00}^i = 1 - \max(d_{i_0}, d_i),\quad t_{01}^i = (d_i - d_{i_0})_+,\quad t_{10}^i = (d_{i_0} - d_i)_+,\quad t_{11}^i = \min(d_{i_0}, d_i)$$

where $(u)_+ = \max\{u,0\}$. Among all binary couplings with marginals $(d_{i_0}, d_i)$, this table minimizes disagreement mass $|d_i - d_{i_0}|$, reduces exactly to the observed error pair under 0–1 loss, and preserves the exact marginal expectation $\mathbb{E}[D_i\mid X]/B$. Using the KL chain rule and Bernoulli Pinsker's inequality, Theorem 5 establishes a non-asymptotic consistency bound without assuming conditional rates are shared across inputs:

$$\mathcal{E}_{\ell_{\mathrm{def\text{-}adv}}}(\widehat{\pi}) - \mathcal{E}_{\ell_{\mathrm{def\text{-}adv}}}^\star \le B\sqrt{\max\{N, 2/\alpha\}\left(\mathcal{E}_{\Phi_{\mathrm{RC},\alpha}} - \mathcal{E}_{\Phi_{\mathrm{RC},\alpha}}^\star\right)}$$

Thus, driving the surrogate excess risk to zero guarantees convergence to the Bayes-optimal expert–source policy.

**3. Inverse-Probability Weighted Limited-Advice Training: unbiased population risk while expanding reference coverage under fixed budgets**

Full-observation training requires purchasing all $K$ paid sources on every training example, restricting a fixed acquisition budget $Q$ to $Q/K$ records. Because each action term $\phi_{j,k}$ depends only on the always-observed reference loss $D_{i_0}$ and a single paid source $D_{j,k}$—and acquiring source $k$ reveals losses for all $J$ fixed experts simultaneously—training can safely operate on partial source subsets.

Under limited advice, each record acquires paid source $k$ with a known positive inclusion probability $\rho_k(X,H)$ that is conditionally independent of the current $(Y,A)$ given $(X,H)$. Only observed paid-source blocks are weighted by $I_k / \rho_k(X,H)$, while the reference term and all no-advice expert terms remain unweighted on every record. Proposition 6 proves exact conditional unbiasedness of both the loss and its gradient ($\mathbb{E}[\widetilde{\Phi}_{\mathrm{RC},\alpha}\mid X,A,Y,H] = \Phi_{\mathrm{RC},\alpha}$), so limited training targets the exact same population risk and inherits Theorem 5's consistency bound while using up to $K\times$ more labeled records to train the reference.

### Loss & Training
Both regimes optimize the unified reference-conditional surrogate (setting $I_k = \rho_k = 1$ for full advice):

$$\widetilde{\Phi}_{\mathrm{RC},\alpha} = \alpha\,\phi_{\mathrm{log}}(g, d_{i_0}) + \frac{1}{N}\left[\sum_{j:(j,0)\neq i_0}\phi_{j,0} + \sum_{k=1}^{K}\frac{I_k}{\rho_k(X,H)}\sum_{j=1}^{J}\phi_{j,k}\right]$$

where $\phi_{\mathrm{log}}(z,t) = \log(1+e^z) - tz$, $\phi_i$ is the $t_{uv}^i$-weighted sum of four binary cross-entropy terms for $h_{i,0}$ and $h_{i,1}$, and $\alpha > 0$ weights the shared reference term (yielding coefficient $B\sqrt{N}$ whenever $\alpha \ge 2/N$). On FEVER, policies map frozen normalized all-MiniLM-L6-v2 claim embeddings through a 128–64 ReLU MLP with a rank-64 head, trained with AdamW (batch size 128, gradient clipping 10) for 50 epochs. On Sensitive, policies use a 64-unit two-layer ReLU trunk with a parameter-sharing structured decomposition head across experts and sources (9,166 trainable parameters), trained with AdamW (batch size 64) for 100 epochs. Hyperparameters (learning rate, weight decay, $\alpha \in \{1/4, 1\}$, and reference expert $i_0$) are chosen from a 36-configuration grid on separate development seeds and reused across all fees and budgets.

## Key Experimental Results

### Main Results
Experiments evaluate two tasks with $J=3$ experts and $K=4$ paid sources plus no advice ($N=15$ actions; metric is dev decision loss = 0–1 error + expert fee + advice fee, lower is better): FEVER claim verification (Qwen3-4B-Instruct, Qwen3-8B-Instruct, DeBERTa-v3-large; 4 BM25 retrieval sources; 11,250 train / 3,750 dev) and Sensitive feature acquisition on IEEE-CIS fraud data (logistic regression, histogram GBDT, MLP; 4 nested feature groups; 8,000 train / 4,000 dev). Representative all-source dev results across fee multipliers $\lambda$ (mean $\pm$ std over 4 seeds):

| Task | Fee $\lambda$ | RC full (Ours) | Augmented surrogate | Learning-to-Defer | Gain vs. Augmented |
|------|---------------|----------------|---------------------|-------------------|--------------------|
| FEVER | 0 | **0.555 ± 0.004** | 0.563 ± 0.002 | 0.627 ± 0.002 | -0.008 |
| FEVER | 1 | **0.566 ± 0.006** | 0.572 ± 0.002 | 0.627 ± 0.002 | -0.006 |
| FEVER | 2 | **0.576 ± 0.005** | 0.584 ± 0.004 | 0.627 ± 0.002 | -0.008 |
| FEVER | 6 | **0.603 ± 0.004** | 0.614 ± 0.006 | 0.627 ± 0.002 | -0.011 |
| FEVER | 10 | **0.619 ± 0.006** | 0.627 ± 0.004 | 0.627 ± 0.002 | -0.008 |
| Sensitive | 0 | **0.244 ± 0.002** | 0.248 ± 0.001 | 0.273 ± 0.001 | -0.004 |
| Sensitive | 0.12 | **0.253 ± 0.001** | 0.258 ± 0.002 | 0.273 ± 0.001 | -0.005 |
| Sensitive | 0.2 | **0.256 ± 0.000** | 0.262 ± 0.001 | 0.273 ± 0.001 | -0.006 |
| Sensitive | 1 | **0.266 ± 0.001** | 0.277 ± 0.001 | 0.273 ± 0.001 | -0.011 |
| Sensitive | 5 | **0.266 ± 0.001** | 0.271 ± 0.001 | 0.273 ± 0.001 | -0.005 |

### Ablation Study
Matched-budget comparison fixing both paid-source observations $Q$ and optimizer updates $U(Q)$ across RC full (all 4 sources on $Q/4$ records), RC limited (spreading $Q$ requests across $\min\{Q,n\}$ records), and Augmented (mean $\pm$ std over 8 seeds; FEVER at $\lambda=2$, Sensitive at $\lambda=0.12$):

| Task & Budget $Q$ | RC full | RC limited | Augmented | Limited − Full | Seeds Limited Lower |
|-------------------|---------|------------|-----------|----------------|---------------------|
| FEVER $Q=1{,}404$ | 0.685 ± 0.013 | 0.674 ± 0.024 | **0.651 ± 0.007** | -0.0116 | 6/8 |
| FEVER $Q=5{,}624$ | 0.643 ± 0.004 | **0.623 ± 0.008** | 0.639 ± 0.006 | -0.0201 | 8/8 |
| FEVER $Q=11{,}248$ | 0.627 ± 0.006 | **0.601 ± 0.007** | 0.624 ± 0.006 | -0.0267 | 8/8 |
| FEVER $Q=22{,}500$ | 0.597 ± 0.005 | **0.579 ± 0.005** | 0.606 ± 0.004 | -0.0180 | 8/8 |
| FEVER $Q=45{,}000$ | 0.574 ± 0.003 | **0.571 ± 0.006** | 0.587 ± 0.004 | -0.0031 | 6/8 |
| Sensitive $Q=1{,}000$ | 0.277 ± 0.007 | **0.273 ± 0.004** | 0.285 ± 0.005 | -0.0037 | 6/8 |
| Sensitive $Q=8{,}000$ | 0.263 ± 0.004 | **0.256 ± 0.002** | 0.270 ± 0.003 | -0.0065 | 8/8 |
| Sensitive $Q=16{,}000$ | 0.257 ± 0.002 | **0.254 ± 0.001** | 0.264 ± 0.002 | -0.0031 | 7/8 |
| Sensitive $Q=32{,}000$ | **0.252 ± 0.002** | **0.252 ± 0.002** | 0.259 ± 0.001 | 0.0000 | 1/8 |

Controlled single-input acquisition-variance study ($n=8{,}192$, 50,000 independent datasets, reporting scaled variance $n\widehat{\operatorname{Var}}$):

| Reference Regime & Rate $\rho$ | Augmented HT | Acquired-only mean | RC (Ours) | RC Reduction vs. Acquired-only |
|--------------------------------|--------------|--------------------|-----------|--------------------------------|
| Informative $(0.1,0.9)$, $\rho=1/4$ | 2.069 ± 0.013 | 0.993 ± 0.006 | **0.521 ± 0.003** | -47.5% (predicted 48%) |
| Informative $(0.1,0.9)$, $\rho=1/16$ | 9.382 ± 0.060 | 4.013 ± 0.025 | **1.611 ± 0.010** | -59.8% (predicted 60%) |
| Uninformative $(0.5,0.5)$, $\rho=1/4$ | 2.080 ± 0.013 | **1.002 ± 0.006** | 1.003 ± 0.006 | ~0% (predicted 0%) |

### Key Findings
- **Consistent all-fee dominance and graceful fallback to no-advice routing**: RC full achieves the lowest mean dev loss at every evaluated fee on both FEVER (8 fees) and Sensitive (9 fees). On Sensitive, its advice acquisition rate smoothly drops from 36.17% at $\lambda=0.2$ to 0.03% at $\lambda=2$ and 0.00% at $\lambda=5$, whereas augmented training degrades below no-advice L2D at $\lambda=1$ (0.277 vs. 0.273).
- **Spreading paid observations beats full-table concentration under fixed budgets**: RC limited outperforms RC full at all nine FEVER budgets and the first eight Sensitive budgets (tying at the complete-table budget $Q=32{,}000$). At $Q=8{,}000$ on Sensitive, acquiring one source across 8,000 transactions (0.256) beats acquiring all four sources on 2,000 transactions (0.263) on all 8/8 seeds; Augmented leads only at the two smallest FEVER budgets ($Q=1{,}404, 2{,}812$).
- **Variance reduction tracks reference informativeness**: In the controlled simulation, RC cuts estimation variance by 47.5% at $\rho=1/4$ and 59.8% at $\rho=1/16$ beyond even the acquired-only mean when the reference is informative, while matching the acquired-only mean without harm when the reference is uninformative.

## Highlights & Insights
- **Sharp counterexample exposing product-surrogate inconsistency**: By analyzing the profiled query loss $F(u,v)$, the paper shows how an unused expensive advice source can distort the router's preference over experts—an instructive warning against naively multiplying single-stage consistent surrogates in composite decision problems.
- **Turning an always-observed no-advice expert into a built-in control variate**: Rather than requiring auxiliary models, conditioning on one free no-advice expert exploits observations present on every labeled example, seamlessly combining Bayes consistency with variance reduction in a standard binary cross-entropy loss.
- **Sampling-free fractional coupling for bounded losses**: Analytically constructing minimal-disagreement $2\times 2$ soft targets generalizes conditional classification cleanly to regression and arbitrary bounded task losses while retaining a compact Pinsker consistency proof.

## Limitations & Future Work
- **Reference selection and $\alpha$ tuning rely on dev data**: The variance benefit depends on how strongly the chosen reference expert's errors correlate with other actions, requiring grid search over $i_0$ and $\alpha$ on a validation split; an uninformative reference removes the conditioning gain.
- **Known inclusion probabilities and conditional-independence acquisition**: Unbiasedness under limited advice (Proposition 6) assumes known positive $\rho_k(X,H)$ independent of $(Y,A)$ given $(X,H)$, and does not provide finite-sample concentration or SGD convergence guarantees when $\rho_k$ is very small; logged observational data with unknown propensities would require doubly robust or propensity-estimation extensions.
- **Single-step protocol, fixed experts, and 0–1 empirical scope**: The framework acquires at most one source in a single step for fixed experts; although theory covers arbitrary bounded losses, experiments only evaluate 0–1 classification tasks (FEVER and Sensitive) rather than regression or multi-step adaptive querying, and public code has not yet been released.

## Related Work & Insights
- **vs Standard Multi-Expert L2D (Mozannar & Sontag, 2020; Mao et al., 2024b; Montreuil et al., 2026a)**: Standard L2D assumes fixed expert inputs and typically relies on augmented cost-sensitive cross-entropy; this work extends deferral to joint expert–advice selection and remedies the acquisition-variance inefficiency of augmented IPW via reference conditioning.
- **vs Predictor–Rejector Surrogates (Cortes et al., 2016; Ni et al., 2019)**: Predictor–rejector methods jointly score prediction and rejection; adapting their product form to routing and advice querying is proved Bayes inconsistent here.
- **vs Learning to Ask & Single-Enriched Routing (Pugnana et al., 2025; Regol et al., 2025)**: Prior information-acquisition deferral setups enrich only a single predictor or one side of a two-classifier system, whereas this paper handles multiple experts and sources whose value depends on the receiving expert.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Introduces a clean joint expert–advice deferral setting with sharp theoretical diagnoses of product inconsistency and augmented variance, plus an elegant reference-conditional surrogate.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Covers text retrieval and tabular fraud detection across fee sweeps, matched-budget curves, and 50k-trial variance simulations, though bounded non-0–1 losses and multi-step acquisition remain untested.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear problem formulation, intuitive counterexamples, rigorous proofs, and transparent experimental protocols throughout.
- Value: ⭐⭐⭐⭐⭐ Provides a theoretically grounded, sample-efficient framework directly applicable to LLM routing, cost-aware RAG/tool use, and selective feature acquisition.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Beyond Augmented-Action Surrogates for Multi-Expert Learning-to-Defer](../../NeurIPS2026/learning_theory/beyond_augmented_action_surrogates_for_multi_expert_learning_to_defer.md)
- [\[ICLR 2026\] Prediction with Expert Advice under Local Differential Privacy](../../ICLR2026/learning_theory/prediction_with_expert_advice_under_local_differential_privacy.md)
- [\[ICLR 2027\] Multi-Task Learning of Conditional Mean Operators: applications to dynamical systems and uncertainty quantification](multi-task_learning_of_conditional_mean_operators_applications_to_dynamical_syst.md)
- [\[ICLR 2027\] Classification with Abstention under Class-Conditional Error Constraints: Minimax Rate and Algorithm](classification_with_abstention_under_class-conditional_error_constraints_minimax.md)
- [\[ICLR 2027\] Provable Compositional Reasoning via Curriculum Learning](provable_compositional_reasoning_via_curriculum_learning.md)

</div>

<!-- RELATED:END -->
