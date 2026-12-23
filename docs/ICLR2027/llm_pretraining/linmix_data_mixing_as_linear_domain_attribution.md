---
title: >-
  [Paper Note] LinMix: Data Mixing as Linear Domain Attribution
description: >-
  [ICLR 2027][Pretraining][Data Mixing] Reframes regression-based pretraining data mixing as linear domain attribution with hyperparameter-free paired vertex sampling on the capped simplex, outperforming RegMix and Olmix across 1B OLMo2 and 4B Qwen3.5 models.
tags:
  - ICLR 2027
  - Pretraining
  - Data Mixing
  - Domain Attribution
  - Optimal Experimental Design
date: 2026-12-19
content_hash: 337ca32153770662
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_pretraining/linmix_data_mixing_as_linear_domain_attribution/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_pretraining/linmix_data_mixing_as_linear_domain_attribution/) for clean math rendering, diagrams, and cross-venue search.

# LinMix: Data Mixing as Linear Domain Attribution

**Conference**: ICLR 2027  
**arXiv**: [2610.37390](https://arxiv.org/abs/2610.37390)  
**OpenReview**: [https://openreview.net/forum?id=VO8iMqGA6p](https://openreview.net/forum?id=VO8iMqGA6p)  
**Area**: Pretraining  
**Keywords**: Data Mixing, Pretraining, Domain Attribution, Optimal Experimental Design, Vertex Sampling  
**Web**: [https://en.papernotes.org/ICLR2027/llm_pretraining/linmix_data_mixing_as_linear_domain_attribution/](https://en.papernotes.org/ICLR2027/llm_pretraining/linmix_data_mixing_as_linear_domain_attribution/)  

## TL;DR
This paper reframes regression-based LLM pretraining data mixing as a linear domain attribution problem and introduces LinMix, a hyperparameter-free paired vertex sampling design on the capped simplex that enables an interpretable OLS linear fit without candidate search, beating RegMix and Olmix on 1B OLMo2 (+11% average accuracy across 288 domains) and 4B Qwen3.5 (+46.1% relative on MBPP, +14.4% on GSM8K).

## Background & Motivation
The downstream capabilities of large language models depend heavily on how pretraining tokens are proportioned across domains. Popular regression-based data mixing pipelines such as RegMix and Olmix operate in two stages: they first train a swarm of small proxy models on randomly drawn domain mixtures, then fit a surrogate regressor (a LightGBM ensemble or an exponential mixing law) to predict validation loss and optimize the target mixture within a capped simplex that prevents excessive data repetition. While effective at coarse granularities, prior work treats the proxy sampling distribution as an afterthought—defaulting to tempered Dirichlet sampling around the natural corpus prior—even though the resulting design matrix governs how accurately domain effects can be identified from a fixed proxy budget.

This oversight breaks down once the corpus is partitioned into hundreds of fine-grained domains, such as 288 topic–format pairs. Because per-domain caps restrict upsampling to avoid multi-pass diminishing returns, sparse Dirichlet draws at small concentration parameters almost always violate the caps and are rejected; standard defaults ($\gamma \in [0.1, 10]$) fail to converge altogether. Increasing the concentration to satisfy the caps collapses sampled mixtures tightly around the prior, shrinking the variance of proxy validation scores by roughly fivefold and leaving an ill-conditioned design matrix that neither LightGBM nor exponential laws can fit reliably without brittle per-setup hyperparameter tuning.

Rather than engineering increasingly complex nonlinear surrogates, the authors connect regression-based data mixing to linear data attribution (specifically datamodels), observing that the bottleneck lies in experimental design rather than surrogate expressiveness. **Core idea: apply optimal experimental design by sampling paired vertices of the capped simplex without hyperparameters to decorrelate domain effects, allowing an interpretable ordinary least squares model to estimate domain attributions and directly construct the optimal mixture without candidate search.**

## Method

### Overall Architecture
Given a corpus partitioned into $d$ domains with natural prior $\boldsymbol{\pi}_{\text{prior}}$ and per-domain caps $u_k = \min(1, \kappa (\boldsymbol{\pi}_{\text{prior}})_k)$ defining the capped simplex $\mathcal{P}_{\text{cap}}$, LinMix constructs a design matrix $\boldsymbol{\Pi} \in \mathbb{R}^{m \times d}$ by drawing $m$ paired vertex mixtures. It trains a swarm of small proxy models on these mixtures, records their bits-per-byte (BPB) on the target benchmark's training split, fits a zero-mean ordinary least squares attribution vector $\hat{\boldsymbol{\beta}}$, and solves an isoelastic utility problem on $\mathcal{P}_{\text{cap}}$ to obtain the final target mixture $\hat{\boldsymbol{\pi}}_{\text{target}}$ for full-scale pretraining.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Corpus & Cap Constraints<br/>d domains on capped simplex P_cap"] --> B["Paired Vertex Sampling<br/>random & reversed greedy cap-fill"]
    B --> C["Train m Proxy Models<br/>evaluate BPB on target train split"]
    C --> D["Linear Domain Attribution<br/>OLS fit of zero-mean domain weights"]
    D --> E["Isoelastic Utility Optimization<br/>greedy fill or closed-form water-filling"]
    E --> F["Target Mixture π_target<br/>large-scale target model pretraining"]
```

### Key Designs

**1. Paired Vertex Sampling: decorrelating domain effects on the capped simplex without hyperparameters**

Dirichlet sampling forces an untenable trade-off at high domain counts: small concentrations trigger massive cap-rejection rates, whereas large concentrations crowd mixtures around the prior and inflate estimation variance. Drawing on D-optimal experimental design, LinMix eliminates sampling hyperparameters by placing every proxy run at a vertex of $\mathcal{P}_{\text{cap}}$. For run $i$, it draws a uniformly random domain permutation $\sigma_i$ and greedily saturates domains to their caps in that order until the unit budget is exhausted:

$$\pi_{i,\sigma_i(k)} = \min\!\Big(u_{\sigma_i(k)},\; 1 - \sum_{\ell < k} \pi_{i,\sigma_i(\ell)}\Big), \quad k = 1,\ldots,d$$

Each sampled mixture has at most one strictly interior coordinate while every other domain sits at either $u_k$ or $0$, making the rows near-orthogonal in expectation. To further improve $\det(\boldsymbol{\Pi}^\top \boldsymbol{\Pi})$ and conditioning via antithetic variates, LinMix pairs consecutive runs so that run $2i$ reverses the permutation of run $2i-1$, i.e., $\sigma_{2i}(k) = \sigma_{2i-1}(d - k + 1)$, saturating domains left empty by its partner. In practice, $10^4$ candidate designs are drawn and the best-conditioned $\boldsymbol{\Pi}$ is retained. Theoretically, Theorem 2 proves that under equal caps vertex sampling is simultaneously A-, D-, and E-optimal in expectation, whereas Theorem 1 shows that Dirichlet sampling suffers from under-dispersion (large $\gamma$) and tail starvation on skewed Zipfian priors, inflating attribution error by factors of roughly $4\times$ to $30\times$ in the empirical high-domain regimes.

**2. Linear Domain Attribution: estimating marginal domain value via ordinary least squares**

Nonlinear surrogates such as LightGBM and exponential laws were historically adopted to compensate for poorly conditioned Dirichlet designs, sacrificing interpretability while still failing at 288 domains. Under vertex sampling, LinMix fits the linear model $f_{\boldsymbol{\beta}}(\boldsymbol{\pi}) = \boldsymbol{\beta}^\top \boldsymbol{\pi}$ directly to the negated loss outcomes $\boldsymbol{y}$ via ordinary least squares, $\hat{\boldsymbol{\beta}} = (\boldsymbol{\Pi}^\top \boldsymbol{\Pi})^{-1}\boldsymbol{\Pi}^\top \boldsymbol{y}$, and centers $\hat{\boldsymbol{\beta}}$ to zero mean so that positive entries directly identify above-average domains.

Starting from linear datamodels, Proposition 2 establishes that when each proxy draws sequences uniformly without replacement within domains, the expected proxy outcome is strictly linear in $\boldsymbol{\pi}$, with true coefficients equal to the budget-scaled average of sample-level attribution scores in each domain. Domain attribution thus interpolates cleanly between sample-level data attribution and an unpartitioned corpus, and for nonlinear outcomes its OLS coefficients act as a fixed-size analogue of weighted Banzhaf values. Empirically, once vertex sampling is used, OLS matches or surpasses LightGBM and exponential laws in cross-validated Spearman $\rho$ and $R^2$, and linear rankings fitted on 30M proxies transfer to 60M and 100M proxies with $\rho \ge 0.95$.

**3. Isoelastic Utility Optimization: search-free greedy allocation and closed-form water-filling**

Approximating the optimum of a nonlinear surrogate requires evaluating a large candidate pool and averaging Top-$K$ mixtures, while a purely linear objective over very coarse domains (e.g., 24 topics) can concentrate the entire budget into just a few saturated domains. LinMix unifies target mixture selection as maximizing an isoelastic utility parameterized by curvature $r \in [0, 1]$ over $\mathcal{P}_{\text{cap}}$:

$$\hat{\boldsymbol{\pi}}_{\text{target}} \in \arg\max_{\boldsymbol{\pi} \in \mathcal{P}_{\text{cap}}} \sum_{k=1}^{d} \hat{\beta}_k \frac{\pi_k^{1-r} - 1}{1-r}$$

As $r \to 0$, the objective reduces to the linear program $\arg\max_{\boldsymbol{\pi} \in \mathcal{P}_{\text{cap}}} \langle \hat{\boldsymbol{\beta}}, \boldsymbol{\pi} \rangle$, solved exactly and without search by greedily filling domains to their caps in decreasing order of $\hat{\beta}_k$. Crucially, this linear optimum is itself a vertex of $\mathcal{P}_{\text{cap}}$, meaning target prediction interpolates across the same geometric regime as the proxy vertices rather than extrapolating outside a prior-centered Dirichlet cluster. For $r \in (0, 1]$ (such as $\sqrt{\pi}$ at $r=0.5$ or $\ln \pi$ at $r=1$), Proposition 1 proves that the optimal support equals the exact set of positively attributed domains $\mathcal{A} = \{k : \hat{\beta}_k > 0\}$, and Corollary 1 derives a closed-form capped water-filling solution $\pi_k^\star = \min(u_k, (\hat{\beta}_k / \omega)^{1/r})$, where the unique scalar $\omega > 0$ normalizes the weights to sum to one.

### Loss & Training
All models are trained past the $20\times$ Chinchilla tokens-per-parameter ratio using the GPT-NeoX-20B tokenizer (50,277 vocabulary, 2048-token sequences) and AdamW ($\beta_1 = 0.9$, weight decay $0.1$, peak learning rate scaled by the inverse cube root of parameter count, 10% linear warmup, cosine decay to 10%, and 10% linear decay to zero). Per-domain caps follow $\kappa \approx n / b_{\text{target}}$ to avoid repeating tokens at target scale:

- **1B OLMo2 suite (195B-token WebOrganizer corpus)**: 24 topic domains use $512 \times 30\text{M}$ proxies (1B tokens each, $\kappa = 5.98$); 288 fine-grained topic–format domains (the larger half of $24 \times 24$ pairs, covering 94% of the corpus) use $1024 \times 60\text{M}$ proxies (2B tokens each, $\kappa = 5.63$). Target models are 1.41B OLMo2 trained on 32B tokens. In Table 1, LinMix uses $\ln \pi$ ($r=1$) for 24-domain HellaSwag and $\sqrt{\pi}$ ($r=0.5$) for 24-domain CPile, and defaults to linear $\pi$ ($r=0$) everywhere else.
- **4B Qwen3.5 suite (416B-token extended corpus)**: Extends the 24 WebOrganizer topics with 168B tokens of Stack-Edu (15 programming languages) and 53B tokens of Nemotron-CC-Math to form 40 domains. Proxies are $512 \times 100\text{M}$ hybrid-attention Qwen3.5 models (3.2B tokens each, $\kappa = 3.40$), targets are 3.70B Qwen3.5 models trained on 80B tokens, and an additional 1.33B Qwen3.5 model (32B tokens) evaluates Common Pile validation loss.

## Key Experimental Results

### Main Results

**Table 1: 1B OLMo2 (32B tokens, 23 target runs) held-out performance across 24 and 288 domains** (relative gain is measured against the best baseline)

| Setup & Benchmark | Metric | Prior | RegMix | Olmix | LinMix | Gain vs. Best Baseline |
|---|---|---|---|---|---|---|
| 24 domains · ARC | Acc↑ | .437 | .496 | .486 | **.510** | +2.8% |
| 24 domains · HellaSwag | Acc↑ | .543 | .563 | .550 | **.568** | +0.9% |
| 24 domains · CPile | BPB↓ | .888 | **.842** | .860 | .847 | -0.6% |
| 288 domains · ARC | Acc↑ / BPB↓ | .436 / .870 | .449 / .850 | .435 / .872 | **.511 / .757** | +13.8% / +10.9% |
| 288 domains · HellaSwag | Acc↑ / BPB↓ | .541 / .788 | .547 / .784 | .550 / .783 | **.615 / .758** | +11.8% / +3.2% |
| 288 domains · HS + PIQA | Acc↑ / BPB↓ | .634 / .902 | .638 / .896 | .641 / .892 | **.690 / .855** | +7.6% / +4.1% |
| 288 domains · CPile | BPB↓ | .890 | .878 | .850 | **.834** | +1.9% |

**Table 2: 4B Qwen3.5 (80B tokens, 40 domains) performance on target and held-out transfer benchmarks** (CPile uses 1B Qwen3.5 on 32B tokens)

| Target → Eval Benchmark | Metric | Prior | RegMix | Olmix | LinMix | Gain vs. Best Baseline |
|---|---|---|---|---|---|---|
| HellaSwag → HellaSwag | Acc↑ | .632 | .659 | .667 | **.696** | +4.4% |
| HellaSwag → PIQA (transfer) | Acc↑ | .764 | .775 | **.783** | .782 | -0.1% |
| MBPP → MBPP | P@1↑ | .304 | .304 | .302 | **.444** | +46.1% |
| MBPP → HumanEval (transfer) | P@1↑ | .213 | .213 | .244 | **.280** | +15.0% |
| GSM8K → GSM8K | EM↑ | .214 | .135 | .294 | **.337** | +14.4% |
| GSM8K → MATH (transfer) | EM↑ | .162 | .124 | .202 | **.266** | +31.6% |
| CPile → CPile (1B) | BPB↓ | .814 | .808 | .801 | **.797** | +0.5% |

### Ablation Study

**Table 3: Ablation of proxy sampler, standard-error scaling, and isoelastic curvature $r$ on HellaSwag (1B OLMo2)**

| Ablation Axis | Config | Acc↑ | BPB↓ | Note |
|---|---|---|---|---|
| Sampler & scaling (288 domains) | Dirichlet + $\hat{\beta}$ | .597 | .764 | Condition-number-tuned Dirichlet ($\gamma \in [40, 4000]$) |
| Sampler & scaling (288 domains) | Dirichlet + $\hat{\beta}/\mathrm{SE}$ | .602 | .761 | Standard-error scaling adds +0.5 pt |
| Sampler & scaling (288 domains) | Vertex + $\hat{\beta}$ | .615 | **.758** | Default LinMix OLS attribution |
| Sampler & scaling (288 domains) | Vertex + $\hat{\beta}/\mathrm{SE}$ | **.617** | .759 | Discounting uncertain domains adds +0.2 pt |
| Utility curvature (24 domains) | $\pi$ ($r=0$) | .543 | .795 | Concentrates on only 4 coarse domains; too narrow |
| Utility curvature (24 domains) | $\sqrt{\pi}$ ($r=0.5$) | .565 | **.782** | Broadens to all positively attributed domains |
| Utility curvature (24 domains) | $\ln \pi$ ($r=1$) | **.568** | .785 | Highest accuracy on 24-domain HellaSwag |
| Utility curvature (288 domains) | $\pi$ ($r=0$) | **.615** | **.758** | Default greedy linear fill is already optimal |
| Utility curvature (288 domains) | $\sqrt{\pi}$ ($r=0.5$) | .611 | .758 | Spreading budget slightly hurts at fine granularity |
| Utility curvature (288 domains) | $\ln \pi$ ($r=1$) | .610 | .759 | Confirms no curvature tuning needed at 288 domains |

### Key Findings
- **High domain counts expose Dirichlet collapse**: Both samplers fit well at 24 domains, but at 288 domains even condition-number-tuned Dirichlet ($\gamma \in [40, 4000]$) caps out at 10-fold CV Spearman $\rho \le 0.39$ for all surrogates because near-prior mixtures vary HellaSwag BPB five times less than vertex mixtures. Half of the vertex swarm outperforms the full Dirichlet swarm, translating into an average 11% accuracy gain over the best nonlinear baseline across 288-domain benchmarks.
- **Cross-scale transfer holds only under vertex sampling**: A linear model fitted on $1024 \times 30\text{M}$ proxies at 288 domains ranks 60M and 100M proxy outcomes with $\rho \ge 0.95$ under vertex sampling, whereas the Dirichlet fit fails to transfer ($\rho \le 0.42$).
- **Coarse vs. fine granularity governs utility curvature**: At 24 domains, $r=0$ saturates just four domains and drops HellaSwag accuracy to .543, whereas $r=1$ ($\ln \pi$) spreads mass across all positively attributed domains and recovers .568. At 288 domains, individual caps are naturally fine enough that hyperparameter-free $r=0$ achieves the top score (.615).
- **Sharp capability specialization and out-of-distribution transfer**: On 4B Qwen3.5, RegMix yields nearly indistinguishable mixtures across HellaSwag, MBPP, and GSM8K (scoring below the prior on GSM8K), whereas LinMix distinctly downweights code/math for language modeling, upweights programming languages for coding, and upweights math/science for math—transferring strongly to held-out HumanEval (+15.0%) and MATH (+31.6%).

## Highlights & Insights
- **Shifting focus from surrogate complexity to experimental design**: Instead of proposing another nonlinear mixing law, this paper pinpoints the design matrix $\boldsymbol{\Pi}$ as the primary statistical bottleneck. Once proxy mixtures are well-conditioned, ordinary least squares outperforms tree ensembles and exponential surrogates at high domain counts.
- **Unifying data mixing and data attribution**: By deriving domain attribution directly from linear datamodels and linking vertex OLS estimates to fixed-size weighted Banzhaf values, the work provides both a first-principles justification for linearity and human-auditable positive/negative domain scores.
- **Geometric alignment between sampling and optimization**: Because linear objectives over $\mathcal{P}_{\text{cap}}$ attain their optima at vertices, sampling proxies at vertices turns target mixture prediction into interpolation rather than extrapolation—avoiding the structural mismatch of optimizing near simplex boundaries from prior-clustered Dirichlet samples.
- **Reusable hyperparameter-free sampling recipe**: Paired random-permutation greedy cap-filling with condition-number screening transfers directly to any constrained simplex mixing problem—such as multi-task SFT blending, multimodal midtraining, or multi-source retriever weighting—eliminating ad hoc concentration tuning.

## Limitations & Future Work
- **Upfront proxy swarm cost**: Like all regression-based mixing methods, training hundreds to a thousand proxies consumes non-trivial compute (~34k GPU-hours for reported experiments, ~51k including exploration), though the relative overhead shrinks sharply at larger target scales (e.g., ~4% of a 4B/120B-token run when using $512 \times 30\text{M}$ proxies).
- **Theoretical idealizations and single-seed target runs**: Theorem 2 assumes equal per-domain caps (uniform prior), leaving unequal-cap optimality open, and bounds attribution error $\|\hat{\boldsymbol{\beta}} - \bar{\boldsymbol{\beta}}\|_2^2$ rather than downstream target prediction error; additionally, each target model is trained once due to compute constraints.
- **Manual choice of utility curvature $r$ at coarse granularities**: While sampling and regression are hyperparameter-free, choosing $r \in \{0, 0.5, 1\}$ for 24-domain HellaSwag and CPile still relies on domain-granularity judgment. Automatically calibrating $r$ from cap distributions and token budgets—or combining vertex sampling with adaptive Bayesian search and nonlinear surrogates—remains promising future work.

## Related Work & Insights
- **vs RegMix (Liu et al., 2025)**: RegMix relies on tempered Dirichlet sampling, LightGBM regression, and Top-$K$ averaging over random candidate pools; LinMix replaces all three with hyperparameter-free paired vertex sampling, OLS linear attribution, and exact search-free optimization, gaining large margins at 288 domains and 4B code/math targets while trailing slightly (-0.6% BPB) only on 24-domain CPile.
- **vs Olmix (Chen et al., 2026) / Data Mixing Laws (Ye et al., 2025)**: Olmix improves surrogate optimization by fitting a convex exponential mixing law solvable exactly on $\mathcal{P}_{\text{cap}}$, but retains Dirichlet sampling; LinMix demonstrates that under-dispersed Dirichlet designs still fail at hundreds of domains regardless of surrogate convexity, and beats Olmix across all 288-domain and 4B benchmarks with a linear model.
- **vs Datamodels (Ilyas et al., 2022) / DsDm (Engstrom et al., 2024)**: Datamodels and DsDm attribute predictions at the individual-example level (typically via TRAK gradient approximations); LinMix elevates this linear attribution perspective to domain granularity and couples it with optimal experimental design to allocate pretraining token budgets under repetition caps.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Cleanly reframes regression-based data mixing as optimal experimental design for linear domain attribution.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Strong coverage across 24/40/288 domains, 1B OLMo2 and 4B Qwen3.5 architectures, and transfer benchmarks, tempered slightly by single-seed target runs and manual $r$ selection at 24 domains.
- Writing Quality: ⭐⭐⭐⭐⭐ Tight, lucid exposition where empirical diagnostics, method design, and theoretical bounds align seamlessly.
- Value: ⭐⭐⭐⭐⭐ Hyperparameter-free, interpretable, and decisive at fine domain granularities—immediately actionable for large-scale LLM pretraining pipelines.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICML 2026\] Explaining Data Mixing Scaling Laws](../../ICML2026/llm_pretraining/explaining_data_mixing_scaling_laws.md)
- [\[ICML 2025\] Chameleon: A Flexible Data-mixing Framework for Language Model Pretraining and Finetuning](../../ICML2025/llm_pretraining/chameleon_a_flexible_data-mixing_framework_for_language_model_pretraining_and_fi.md)
- [\[NeurIPS 2025\] Enhancing Training Data Attribution with Representational Optimization](../../NeurIPS2025/llm_pretraining/enhancing_training_data_attribution_with_representational_optimization.md)
- [\[ICLR 2027\] Self-Play Pretraining with Zero Data](self-play_pretraining_with_zero-data.md)
- [\[ACL 2026\] Data Mixing Agent: Learning to Re-weight Domains for Continual Pre-training](../../ACL2026/llm_pretraining/data_mixing_agent_learning_to_re-weight_domains_for_continual_pre-training.md)

</div>

<!-- RELATED:END -->
