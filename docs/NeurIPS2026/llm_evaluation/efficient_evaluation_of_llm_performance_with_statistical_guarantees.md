---
title: >-
  [Paper Note] Efficient Evaluation of LLM Performance with Statistical Guarantees
description: >-
  [NeurIPS 2026][LLM Evaluation][Active Inference] Proposes Factorized Active Querying (FAQ) and Pro-Active Inference (PAI) to deliver tight confidence intervals for finite-bank LLM accuracy with valid frequentist coverage using up to 5x fewer queries.
tags:
  - NeurIPS 2026
  - LLM Evaluation
  - Active Inference
  - Finite-Population Inference
  - Variance Reduction
date: 2026-10-29
content_hash: c396dd15aa5f8049
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_evaluation/efficient_evaluation_of_llm_performance_with_statistical_guarantees/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_evaluation/efficient_evaluation_of_llm_performance_with_statistical_guarantees/) for clean math rendering, diagrams, and cross-venue search.

# Efficient Evaluation of LLM Performance with Statistical Guarantees

**Conference**: NeurIPS 2026  
**arXiv**: [2601.20251](https://arxiv.org/abs/2601.20251)  
**Code**: [https://github.com/skbwu/efficiently-evaluating-llms](https://github.com/skbwu/efficiently-evaluating-llms)  
**Area**: LLM Evaluation  
**Keywords**: LLM evaluation, finite-population inference, active inference, Bayesian factor model, variance reduction  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_evaluation/efficient_evaluation_of_llm_performance_with_statistical_guarantees/](https://en.papernotes.org/NeurIPS2026/llm_evaluation/efficient_evaluation_of_llm_performance_with_statistical_guarantees/)  

## TL;DR
This paper introduces Factorized Active Querying (FAQ) and Pro-Active Inference (PAI), combining historical Bayesian factor modeling with hybrid variance-reduction and active-learning sampling to achieve valid frequentist confidence intervals for LLM benchmark accuracy using up to 5× fewer queries.

## Background & Motivation
As large language models (LLMs) transition from research prototypes into high-stakes domains such as clinical healthcare, law, and education, the scale of candidate models requiring rigorous evaluation, auditing, and continuous monitoring is growing exponentially. Public repositories now host hundreds of thousands of generative models, while organizations frequently maintain thousands of internal variants produced via ongoing post-training, domain-specific instruction tuning, distillation, and quantization. Concurrently, state-of-the-art evaluation suites (such as MMLU-Pro, GPQA, IFEval, and MATH) contain tens of thousands of complex questions, many of which demand multi-turn interactive simulation, long-form verifiable reasoning chains, or expensive expert adjudication. Exhaustively evaluating every candidate checkpoint across entire benchmark suites incurs prohibitive API fees, severe latency bottlenecks, and unsustainable human expert annotation costs.

Existing efforts to alleviate benchmark costs largely concentrate on heuristic subset selection or point estimation of accuracy, omitting rigorous uncertainty quantification. In high-stakes deployment decisions, uncalibrated uncertainty or heuristic error bars often lead to severe overconfidence and flawed deployment choices. Casting model benchmarking as finite-population inference offers a formal path to confidence intervals (CIs); however, existing techniques either rely on unbiased but variance-inefficient uniform sampling, or sequential active inference. Crucially, sequential active inference strictly processes benchmarks in a pre-specified "nature's order" stream, permitting only passive label-versus-skip decisions with expected budget constraints. If an informative test item is passed over in the stream, it can never be revisited, fundamentally failing to meet the practical demand of proactively choosing the most diagnostic questions directly from an evaluation bank.

To resolve this limitation, this paper recognizes that organizations naturally possess rich historical evaluation logs—from community leaderboards and prior benchmarking runs—that capture latent relationships between question difficulties and model capabilities. **Core idea: cast LLM benchmarking as finite-population inference, integrating historical logistic factor modeling with an adaptive variance-reduction/active-learning hybrid sampling policy, and establish Pro-Active Inference (PAI) to deliver exact frequentist coverage guarantees while achieving up to a 5× effective sample size boost under fixed query budgets.**

## Method

### Overall Architecture
The benchmark goal is to estimate a newly arrived model's true finite-bank accuracy $\theta = \frac{1}{N_q} \sum_{j=1}^{N_q} z_j$ across a fixed bank of $N_q$ evaluation units (where $z_j \in \{0, 1\}$ indicates correctness on item $j$) under a fixed query budget $n_b$, while constructing a tight, valid frequentist $(1-\alpha)$ confidence interval. FAQ organizes this objective into three coherent stages:
1. **Factor Model Fitting & Prior Initialization**: A logistic latent factor model is fitted on partially observed historical evaluation matrices to extract fixed question latent vectors $v_j$, and initialize a Gaussian prior over the new model's capability factor $u$ from historical empirical moments;
2. **Hybrid Adaptive Sampling & Online Laplace Updating**: At each sequential query round $t$, a sampling distribution $q_t(\cdot)$ is constructed over the entire question bank by balancing oracle-inspired variance reduction (exploitation) and active-learning posterior variance reduction (exploration). After querying the sampled question $I_t$ and observing binary outcome $z_{I_t}$, the model factor posterior is updated via a closed-form online Laplace step;
3. **Pro-Active Inference (PAI) Estimation & Variance Formulation**: Predictions and inverse-propensity-weighted residual corrections are aggregated into a martingale difference sequence, yielding an exactly unbiased accuracy estimator $\hat{\theta}_{n_b}$ and a computable finite-sample variance estimator $\hat{\sigma}_{n_b}^2$.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Partially-observed historical matrix H<br/>N_old models × N_q questions"] --> B["Stage 1: Logistic Factor Modeling<br/>Learn question factors v_j & initialize model prior"]
    B --> C["Stage 2: Hybrid Adaptive Policy<br/>Balance variance-reduction & active-learning scores"]
    C --> D["Sample Question I_t & Query LLM<br/>Observe binary correctness label z_I_t"]
    D --> E["Stage 3: Online Laplace Update<br/>Update model latent posterior in closed form"]
    E -->|Iterate until budget n_b exhausted| C
    E --> F["Stage 4: Pro-Active Inference PAI Output<br/>Compute unbiased estimate & valid 95% Wald CI"]
```

### Key Designs

**1. Logistic Factor Modeling with Online Laplace Updates: Rapid Feature Extraction from Sparse History**
Because raw benchmark logs lack explicit covariates, FAQ extracts low-dimensional latent factors by modeling the probability of model $i$ succeeding on question $j$ via a logistic link $P(H_{ij}=1) = \sigma(u_i^\top v_j)$, where $u_i \in \mathbb{R}^k$ reflects model proficiencies and $v_j \in \mathbb{R}^k$ represents question skill requirements. Fitting this on partially observed historical outcomes via AdamW with weight decay yields frozen question representations $\{v_j\}_{j=1}^{N_q}$. When evaluating an unseen candidate model, its latent factor is initialized as $u \sim \mathcal{N}(\hat{u}^{(0)}, \hat{\Sigma}^{(0)})$ from historical moments. During deployment, re-fitting the factor model at every round is computationally prohibitive; FAQ derives a second-order Taylor expansion on the log-posterior combined with the Sherman-Morrison inversion, yielding instantaneous closed-form online Laplace updates:
$$\hat{\Sigma}^{(t)} := \hat{\Sigma}^{(t-1)} - \frac{\hat{w} \hat{\Sigma}^{(t-1)} v_{I_t} v_{I_t}^\top \hat{\Sigma}^{(t-1)}}{1 + \hat{w} v_{I_t}^\top \hat{\Sigma}^{(t-1)} v_{I_t}}, \quad \hat{u}^{(t)} := \hat{u}^{(t-1)} + \hat{\Sigma}^{(t)} (z_{I_t} - \hat{p}_{I_t}^{(t-1)}) v_{I_t}$$
where $\hat{p}_{I_t}^{(t-1)} = \sigma({\hat{u}^{(t-1)}}^\top v_{I_t})$ and $\hat{w} = \hat{p}_{I_t}^{(t-1)}(1 - \hat{p}_{I_t}^{(t-1)})$. This closed-form recursion continuously refines predictions across all unqueried questions with virtually zero computational overhead.

**2. Hybrid Sampling Policy: Principled Trade-off between Variance Reduction and Active Exploration**
The active sampling policy must navigate a core trade-off: exploiting current estimates to target items with high prediction uncertainty to minimize estimator variance, versus exploring diagnostic items that most rapidly resolve uncertainty in the new model's latent factor $u$. FAQ first proves that under an idealized oracle setting where question success probabilities $p_j$ are known, the unique variance-minimizing sampling policy is time-invariant and satisfies $s_{\text{o}}^{(t)}(j) = \sqrt{\hat{p}_j^{(t-1)}(1 - \hat{p}_j^{(t-1)})}$. Second, from a Bayesian active learning perspective, it linearizes the target accuracy and derives the question index that maximizes posterior variance reduction of finite-bank accuracy:
$$s_{\text{a}}^{(t)}(j) = d^{(t)}(j) = \frac{\hat{w}_j^{(t-1)} \left( v_j^\top \hat{\Sigma}^{(t-1)} \frac{1}{N_q} \sum_{j'=1}^{N_q} \hat{w}_{j'}^{(t-1)} v_{j'} \right)^2}{1 + \hat{w}_j^{(t-1)} v_j^\top \hat{\Sigma}^{(t-1)} v_j}$$
FAQ constructs a dynamic convex combination of normalized oracle and active-learning scores through schedule $\alpha_t = \max(0, 1 - \frac{t}{\rho n_b})$ and tempering power $\beta_t = \beta_0 \min(1, \frac{t}{\gamma n_b})$, concluding with $\tau$-uniform mixing:
$$q_t(j) = \frac{\tau}{N_q} + (1 - \tau) \text{Norm}\left( \left( (1 - \alpha_t) h_{\text{o}}^{(t)}(j) + \alpha_t h_{\text{a}}^{(t)}(j) \right)^{\beta_t} \right)$$
Early queries emphasize active learning with tempered near-uniform exploration to rapidly calibrate $\hat{u}^{(t)}$; late queries smoothly transition into pure variance reduction, while the $\tau$-mixing lower bound eliminates inverse-propensity instability.

**3. Pro-Active Inference (PAI): Finite-Population Martingale Theory and Coverage Guarantees**
Crucially, the factor model is treated solely as a heuristic working guide: even if the factor specification is imperfect, frequentist coverage must remain mathematically guaranteed. Rather than following a streaming nature's order, PAI performs sampling **with replacement** directly from the entire question bank $I_t \sim q_t(\cdot)$ for $t = 1, \dots, n_b$, evaluating the bias-corrected estimator:
$$\phi_t := \frac{1}{N_q} \sum_{j=1}^{N_q} \hat{p}_j^{(t-1)} + \frac{1}{N_q} \frac{z_{I_t} - \hat{p}_{I_t}^{(t-1)}}{q_t(I_t)}, \quad \hat{\theta}_{n_b} := \frac{1}{n_b} \sum_{t=1}^{n_b} \phi_t$$
Under filtration $\mathcal{F}_{t-1}$, the error increments $\Delta_t = \phi_t - \theta$ strictly form a **martingale difference array**, establishing exact finite-sample unbiasedness $\mathbb{E}[\hat{\theta}_{n_b}] = \theta$. By invoking the Martingale Central Limit Theorem under variance stabilization and Lindeberg regularity conditions, the limiting distribution converges to standard normal, supported by a closed-form empirical variance estimator:
$$\hat{\sigma}_{n_b}^2 := \frac{1}{n_b N_q^2} \sum_{t=1}^{n_b} \frac{(z_{I_t} - \hat{p}_{I_t}^{(t-1)})^2}{q_t(I_t)^2} - \frac{1}{n_b N_q^2} \sum_{t=1}^{n_b} \left( \frac{1}{n_b} \sum_{s=1}^{n_b} \frac{z_{I_s}}{q_s(I_s)} - \sum_{j=1}^{N_q} \hat{p}_j^{(t-1)} \right)^2$$
The resulting Wald interval $[\hat{\theta}_{n_b} \pm z_{1-\alpha/2} \frac{\hat{\sigma}_{n_b}}{\sqrt{n_b}}]$ guarantees asymptotic nominal coverage. Furthermore, theoretical analysis demonstrates that ad-hoc sampling without replacement violates this martingale alignment, destabilizing inverse weights and causing severe empirical undercoverage at moderate-to-large budgets.

## Key Experimental Results

### Main Results
Experiments evaluate 4.4K+ LLMs across 21.6K questions sourced from the Open LLM Leaderboard, split chronologically into 2.2K historical models and 2.2K unseen test models. The primary metric is Effective Sample Size (ESS), defined as $n_{\text{eff}} := (\hat{\sigma}_{\text{uniform}}^2 / \hat{\sigma}_{\text{method}}^2) n_b$, reflecting the uniform sampling budget required to match the method's CI variance. Target nominal coverage is 95%.

The table below reports ESS multipliers relative to uniform sampling and empirical 95% coverage on MMLU-Pro ($N_q = 12,032$) across various budget levels under fully-observed historical data (baselines reflect the strongest post-hoc selected configuration on test models):

| Budget Ratio | Query Budget $n_b$ | Evaluation Method | ESS Multiplier vs Uniform | Equivalent Uniform Queries | 95% CI Empirical Coverage |
|---|---|---|---|---|---|
| 5.0% | 601 | Uniform Sampling | 1.00× | 601 | 94.8% |
| 5.0% | 601 | Strongest Post-hoc Baseline | 2.12× | 1,274 | 94.9% |
| 5.0% | 601 | **FAQ (Ours)** | **4.68×** | **2,812** | **94.5%** |
| 12.5% | 1,504 | Uniform Sampling | 1.00× | 1,504 | 95.1% |
| 12.5% | 1,504 | Strongest Post-hoc Baseline | 2.38× | 3,579 | 95.0% |
| 12.5% | 1,504 | **FAQ (Ours)** | **5.01×** | **7,535** | **95.2%** |
| 25.0% | 3,008 | Uniform Sampling | 1.00× | 3,008 | 95.0% |
| 25.0% | 3,008 | Strongest Post-hoc Baseline | 2.25× | 6,768 | 94.9% |
| 25.0% | 3,008 | **FAQ (Ours)** | **4.52×** | **13,596** | **95.1%** |

### Ablation Study
To isolate the distinct contributions of PAI question selection, historical observation sparsity (parameterized by fully observed rows $n_{\text{full-obs}}$ and entrywise missing completely at random probability $p_{\text{obs}}$), and sampling schemes, ablations were conducted on the combined BBH+GPQA+IFEval+MATH+MuSR suite ($N_q = 9,574$) at a 7.5% budget:

| Historical Config / Ablation Variant | Observed History % | Core Mechanism Description | ESS Multiplier vs Uniform | 95% CI Coverage | Relative CI Width |
|---|---|---|---|---|---|
| **FAQ (Full Model)** | 100% | Full history + PAI hybrid querying | **4.21×** | **94.9%** | Best (narrowest) |
| FAQ ($n_{\text{full-obs}}=800, p_{\text{obs}}=0.1$) | ~42% | Moderate historical missingness | **3.85×** | **95.0%** | +4.5% wider |
| FAQ ($n_{\text{full-obs}}=50, p_{\text{obs}}=0.1$) | ~12% | Heavy historical missingness | **3.24×** | **94.8%** | +13.8% wider |
| FAQ ($n_{\text{full-obs}}=0, p_{\text{obs}}=0.001$) | 0.1% | Extreme sparsity (cold-start boundary) | **1.45×** | **94.7%** | +70.2% wider |
| w/o PAI (Traditional Active Inference) | 100% | Retains factor model; stream-based order | 2.86× | 94.8% | +21.4% wider |
| w/o With-Replacement (Ad-hoc) | 100% | Zeroing probabilities; breaks martingale | 4.15× | **86.3% (Invalid)** | Severely undercovers |

### Key Findings
- **Massive Efficiency in Low-Budget Regimes**: FAQ delivers its most substantial advantages at low query budgets (2.5% to 10%). On MMLU-Pro, querying only 1,500 questions yields the precision of 7,535 uniform questions (a 5.01× ESS multiplier), effectively saving 80% of evaluation API costs and human auditing latency.
- **Robustness Under Extreme Historical Sparsity & Cold-Start**: Even with only 0.1% of historical matrix entries observed, FAQ maintains a clear advantage over post-hoc baselines. In cold-start transfer to GPQA using question text embeddings and MMLU-Pro factor priors with zero target historical data, FAQ achieves ESS multipliers up to 1.32×, beating 0.1%-history baselines on 8 out of 10 budgets.
- **Invariance to Model Distribution Drift**: Auditing empirical coverage against model release dates and ground-truth model accuracies reveals a flat coverage profile centered tightly around 95% (local Gaussian kernel averages between 94.3% and 95.4%), verifying that newer architectures and capability shifts do not degrade coverage validity.

## Highlights & Insights
- **Decoupling Predictive Heuristics from Inferential Validity**: While classical factor analysis or matrix completion methods tie statistical guarantees to the correct parametric specification of the generative process, FAQ treats the factor model strictly as an adaptive sampling policy guide. Unbiasedness and coverage are guaranteed model-free by PAI, preventing misspecification from invalidating downstream conclusions.
- **The Theoretical Necessity of With-Replacement Sampling**: While intuitively practitioners view re-querying questions as redundant, mathematically it is essential for preserving the martingale difference array structure and preventing inverse propensity weights from exploding. Ad-hoc without-replacement sampling violates conditional independence, precipitating severe undercoverage at higher budgets.
- **Negligible GPU Overhead**: By leveraging online Laplace updating formulas and explicit martingale variance estimators, evaluating 2,200 models across 12,000 questions completes in under 60 seconds on a single H100 GPU, rendering the computational overhead negligible compared to LLM generation latency.

## Limitations & Future Work
- **Restriction to Binary Outcomes**: The framework currently assumes binary success/failure ($z_j \in \{0, 1\}$) indicators; adapting PAI to continuous evaluation metrics (such as BLEU/ROUGE scores, code unit-test pass rates, or multi-dimensional rubric scores) remains an open challenge.
- **Sequential Rather Than Batched Querying**: Queries are currently executed one by one to update the latent factor posterior, whereas modern enterprise inference pipelines benefit from parallel batched requests to maximize throughput.
- **Late-Budget Variance Inflation Under Extreme Sparsity**: When historical data is near-absent (0.1%) and the budget is large, noisy factor estimates combined with fading tempering can cause over-concentrated query distributions, suggesting the utility of an adaptive fallback to uniform sampling late in the budget.

## Related Work & Insights
- **vs Sequential Active Inference (Zrnic & Candès, 2024)**: Traditional active inference processes data in a fixed, stream-like "nature's order" and controls the budget only in expectation. PAI extends this to active finite-bank question selection, enforcing exact sample budgets and achieving much narrower CIs at low budgets.
- **vs tinyBenchmarks (Polo et al., 2024) & Collaborative Filtering (Zhong et al., 2025)**: Prior efficient evaluation techniques target point estimates of accuracy without valid finite-population confidence intervals. FAQ provides the first framework guaranteeing model-free frequentist coverage while reducing query costs by up to 5×.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Elegant synthesis of finite-population statistical inference, martingale CLT theory, and Bayesian active learning for LLM evaluation.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorously validated on 4.4K+ models, 21.6K+ questions, two benchmark suites, diverse missingness levels, and distribution shift audits.
- Writing Quality: ⭐⭐⭐⭐⭐ Highly coherent mathematical proofs, clear motivating intuition, and well-structured empirical ablations.
- Value: ⭐⭐⭐⭐⭐ Directly applicable to industry-scale checkpoint auditing, continuous alignment monitoring, and expensive multi-turn benchmark evaluation.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Celeus: Certifiable and Efficient LLM Evaluation via e-Processes](celeus_certifiable_and_efficient_llm_evaluation_via_e_processes.md)
- [\[NeurIPS 2026\] Forecasting Downstream Performance of LLMs With Proxy Metrics](https://en.papernotes.org/NeurIPS2026/llm_evaluation/forecasting_downstream_performance_of_llms_with_proxy_metrics/)
- [\[NeurIPS 2026\] Hidden Measurement Error in LLM Pipelines Distorts Annotation, Evaluation, and Benchmarking](hidden_measurement_error_in_llm_pipelines_distorts_annotation_evaluation_and_ben.md)
- [\[NeurIPS 2026\] Efficient Benchmarking Is Just Feature Selection and Multiple Regression](efficient_benchmarking_is_just_feature_selection_and_multiple_regression.md)
- [\[ICLR 2026\] Fewer Battles, More Gain: An Information-Efficient Framework for Arena-based LLM Evaluation](../../ICLR2026/llm_evaluation/fewer_battles_more_gain_an_information-efficient_framework_for_arena-based_llm_e.md)

</div>

<!-- RELATED:END -->
