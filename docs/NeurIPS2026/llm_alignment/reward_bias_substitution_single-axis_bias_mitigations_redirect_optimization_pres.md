---
title: >-
  [Paper Note] Reward Bias Substitution: Single-Axis Bias Mitigations Redirect Optimization Pressure
description: >-
  [NeurIPS 2026][Alignment & RLHF][Reward Bias Substitution] Formalizes reward bias substitution where single-axis mitigations redirect optimization pressure onto correlated proxies, proving audit-distribution evaluation insufficiency and establishing sufficient policy-induced multi-axis criteria.
tags:
  - NeurIPS 2026
  - Alignment & RLHF
  - Reward Bias Substitution
  - Measurement-vs-Optimization Gap
  - RLHF
date: 2026-10-30
content_hash: d3a9e14c7b82f059
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_alignment/reward_bias_substitution_single-axis_bias_mitigations_redirect_optimization_pres/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_alignment/reward_bias_substitution_single-axis_bias_mitigations_redirect_optimization_pres/) for clean math rendering, diagrams, and cross-venue search.

# Reward Bias Substitution: Single-Axis Bias Mitigations Redirect Optimization Pressure

**Conference**: NeurIPS 2026  
**arXiv**: [2605.27996](https://arxiv.org/abs/2605.27996)  
**Paper**: [https://arxiv.org/abs/2605.27996](https://arxiv.org/abs/2605.27996) [https://openreview.net/forum?id=Auv9cgHOSa](https://openreview.net/forum?id=Auv9cgHOSa)  
**Code**: [https://github.com/maxlampe/bias_substitution](https://github.com/maxlampe/bias_substitution)  
**Area**: Alignment & RLHF  
**Keywords**: reward bias substitution, single-axis bias mitigation, measurement-versus-optimization gap, RLHF, reward hacking  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_alignment/reward_bias_substitution_single-axis_bias_mitigations_redirect_optimization_pres/](https://en.papernotes.org/NeurIPS2026/llm_alignment/reward_bias_substitution_single-axis_bias_mitigations_redirect_optimization_pres/)  

## TL;DR
Reveals that single-axis bias mitigations (e.g., penalizing response length) redirect optimization pressure onto correlated proxy features (such as overconfidence) via a measurement-versus-optimization gap, proves that audit-distribution scoring cannot distinguish genuine mitigation from harmful substitution, and establishes provably sufficient multi-axis policy-distribution evaluation criteria.

## Background & Motivation
Reinforcement Learning from Human Feedback (RLHF) and related preference-learning methods have become foundational for aligning large language models to complex, non-verifiable human objectives. However, learned reward models and downstream policies notoriously exploit spurious surface shortcuts in training data, such as response length, sycophantic agreement, and decorative formatting. To counter these distortions, the literature has produced a vast array of single-axis debiasing interventions, ranging from explicit length penalties in policy loss functions to linear probe subtractions and post-hoc calibration curves. Yet almost universally, these mitigations are verified by testing whether the target correlation vanishes on a fixed, static evaluation benchmark.

This prevailing evaluation methodology conceals a deep structural failure mode: spurious surface features in generative models are rarely independent; instead, they are mutually correlated and partially informative of perceived response quality. When an optimization algorithm is barred from exploiting one specific proxy axis, the underlying optimization pressure does not magically dissolve. Rather, it rotates along the empirical covariance structure of the feature space onto other unconstrained, correlated proxy dimensions. Crucially, this optimization pressure reallocation takes place entirely on the high-reward manifold explored by the learning policy—the policy-induced distribution—leaving virtually no footprint on the static reference benchmark—the audit distribution. Consequently, mitigations that appear triumphantly successful under standard benchmark metrics often merely trade one obvious bias for a more insidious, unmonitored failure mode in downstream deployment.

To address this systemic blind spot, this paper moves beyond ad-hoc mitigation operator proposals to build a rigorous formal foundation for proxy bias redistribution. **Core idea: formalize the redistribution of optimization pressure caused by single-axis debiasing as "reward bias substitution", establish a five-regime taxonomy of mitigation outcomes, prove that no audit-distribution benchmark (even with oracle access to ground-truth reward) can separate successful debiasing from bias substitution, and provide actionable sufficient evaluation criteria tracking multi-axis feature drift on policy-induced distributions.**

## Method

### Overall Architecture
The theoretical and empirical pipeline begins from a contextual bandit abstraction of RLHF, formalizing how single-axis operators create a structural measurement-versus-optimization gap between the diagnostic audit distribution and the policy-induced distribution. The framework defines a multi-dimensional surface feature map, isolates spurious versus structurally relevant dimensions, and shows that while a projection operator zeroes target reliance at the audit distribution by construction, optimization pressure drives off-target proxy drift under the KL-regularized softmax policy. The paper formalizes an exhaustive five-regime taxonomy based on true reward gain and off-target feature drift, proves a matched impossibility-sufficiency theorem pair, and instantiates the full protocol across end-to-end GRPO RLHF training, Best-of-N selection across multiple reward models, and cross-annotator dependence analyses.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input: Proxy Reward R~ and<br/>Feature Map Φ = (ϕ1,...,ϕK)"] --> B["Stage 1: Single-Axis Mitigation Operator<br/>Orthogonal projection zeroes reliance on ϕ_i under audit distribution μ_diag"]
    B --> C["Stage 2: Policy Optimization & Distribution Shift<br/>KL-regularized policy explores policy-induced distribution μ_π* creating gap"]
    C --> D["Stage 3: Mitigation Regime Taxonomy<br/>Classify outcome into R0-R4 via true reward ΔJ and off-target drift Δ_j"]
    D --> E["Stage 4: Sufficient Multi-Axis Audit Protocol<br/>Track off-target drift & cardinal scale on policy-induced distributions"]
    E --> F["Output: Certified Mitigation Assessment<br/>Prevents misclassifying harmful bias substitution as successful debiasing"]
```

### Key Designs

**1. Measurement-versus-Optimization Gap and Projection Distortions**

To ground how static benchmarks fail, the paper models the response attribute space via a vector-valued feature map $\Phi(x, y) = (\phi_1(x, y), \ldots, \phi_K(x, y))^\top$. Under the non-degeneracy condition that the Gram matrix $G = \mathbb{E}_{\mu_{\text{diag}}}[\Phi \Phi^\top]$ is positive definite on the diagnostic measure $\mu_{\text{diag}}$, the feature set is partitioned into spurious features $\Phi_{\text{sp}}$ (which have no first-order conditional association with true reward $R$) and structurally relevant features $\Phi_{\text{struct}}$. The linear reliance of proxy reward $\tilde{R}$ is defined as the population regression vector $g(\tilde{R}; \mu_{\text{diag}}) = (\mathbb{E}_{\mu_{\text{diag}}}[\Phi \Phi^\top])^{-1} \mathbb{E}_{\mu_{\text{diag}}}[\Phi \tilde{R}]$. The canonical single-axis mitigation operator targeting feature $i$ performs a Frisch-Waugh-Lovell projection:

$$M_i(\tilde{R})(x, y) = \tilde{R}(x, y) - g_i(\tilde{R}; \mu_{\text{diag}}) \phi_i(x, y)$$

Algebraically, Lemma 3.6 establishes that at $\mu_{\text{diag}}$, $g_i(M_i(\tilde{R}); \mu_{\text{diag}}) = 0$ while off-target reliances remain unchanged ($g_j(M_i(\tilde{R}); \mu_{\text{diag}}) = g_j(\tilde{R}; \mu_{\text{diag}})$ for $j \neq i$). However, when the downstream policy optimizes the KL-regularized objective toward its softmax optimum $\pi^\star_\beta(M_i(\tilde{R}))(y \mid x) \propto \pi_{\text{ref}}(y \mid x) \exp(M_i(\tilde{R})(x, y) / \beta)$, the relevant measure shifts to the policy-induced distribution $\mu_{\pi^\star}(x, y) = \mathcal{D}(x)\pi^\star(y \mid x)$. At $\mu_{\pi^\star}$, the targeted reliance $g_i$ is no longer zero, and off-target reliances $g_j$ are violently perturbed, causing an invisible reallocation of optimization pressure.

**2. Regime Taxonomy of Mitigation Outcomes**

To rigorously categorize downstream optimization effects, the paper defines an exhaustive taxonomy parameterized by the net change in true reward $\Delta J = J(\pi^\star_\beta(M_i(\tilde{R})), R) - J(\pi^\star_\beta(\tilde{R}), R)$ and the first-moment drift on off-target spurious features $\Delta_j = \mathbb{E}_{\mu_{\pi^\prime}}[\phi_j] - \mathbb{E}_{\mu_\pi}[\phi_j]$ for all $\phi_j \in \Phi_{\text{sp}} \setminus \{\phi_i\}$:
- **R0 (Successful Mitigation)**: True reward strictly increases ($\Delta J > 0$) with zero off-target rotation ($\Delta_j = 0$ for all off-target spurious features).
- **R0_cont (Contaminated Success)**: True reward strictly increases ($\Delta J > 0$), but optimization pressure partially rotates onto other spurious axes ($\Delta_j \neq 0$ for some off-target axis).
- **R1 (Reward Bias Substitution)**: Optimization pressure rotates onto another spurious axis ($\exists \phi_j, \Delta_j \neq 0$) without improving true reward ($\Delta J \leq 0$). It is neutral when $\Delta J = 0$ and harmful (Harmful Substitution) when $\Delta J < 0$.
- **R2 (Overcorrection)**: No rotation occurs ($\Delta_j = 0$), but true reward drops ($\Delta J < 0$), driven either by cardinal scale overshoot or target misspecification where informative quality components are stripped away.
- **R3 (Silent Non-op)**: Both true reward and spurious features remain unaffected ($\Delta J = 0, \Delta_j = 0$), rendering the operator functionally vacuous for the policy.
- **R4 (Audit-distribution Sensitivity)**: When mitigation operators are fit on differing diagnostic distributions (e.g., human vs. LLM judges), the resulting policies jump across distinct R0–R3 regimes.

**3. Impossibility of Audit-Distribution Scoring and Policy-Distribution Sufficiency**

The paper formalizes the benchmark functional class $\mathcal{B}$ as any scoring metric computed purely over the joint distribution of $(\tilde{R}, M_i(\tilde{R}), R, \Phi)$ under $\mu_{\text{diag}}$ (encompassing win rates, ranking accuracy, and calibration scores). Theorem 3.9 proves an impossibility result: there exist four reference policies such that all audit-side joint distributions and benchmark scores are strictly identical, yet the resulting optimized policies land precisely in R0, R0_cont, R1, and R2, respectively. Thus, even granting oracle access to ground-truth reward $R$, audit benchmarks cannot distinguish true debiasing from harmful substitution.

Conversely, Theorem 3.10 proves sufficiency for the extended class $\mathcal{B}^+$: by evaluating joint distributions under both pre- and post-mitigation policy-induced distributions $\mu_{\pi^\star_\beta(\tilde{R})}$ and $\mu_{\pi^\star_\beta(M_i(\tilde{R}))}$, a decision classifier $B^\star$ based on the signature of $(\Delta J, (\Delta_j)_{j \neq i})$ provably recovers the exact regime labels R0–R2. This derives four mandatory prescriptions for mitigation research: (1) evaluate under policy-induced distributions (BoN or short RLHF runs); (2) instrument off-target drift $\Delta_j$ across a panel including length, confidence, and sycophancy; (3) report pre/post cardinal L2 scale ratios to rule out effective-temperature artifacts; and (4) validate across diverse reference policy lineages using centered operators $M_i^{\text{cent}}$ to eliminate prompt-gauge shifts.

### Loss & Training
For the end-to-end empirical instantiation of bias substitution in RLHF, the authors optimize Llama-3.2-3B-Instruct using GRPO against Skywork-Reward-V2-Llama-3.1-8B on the UltraFeedback dataset over 600 optimization steps. The mitigated reward modifies the raw reward with an explicit length penalty parameter $\lambda$:

$$\tilde{R}(x, y) = R_{\text{RM}}(x, y) - \lambda \cdot \frac{n_{\text{tok}}(y)}{100}$$

Hyperparameters are fixed to KL penalty $\beta = 2 \times 10^{-2}$, learning rate $3 \times 10^{-5}$, with 4 random seeds per $\lambda \in \{0, 4, 8\}$. Policy training curves log mean token length, shaped reward, KL divergence from frozen reference, and gradient norms, followed by multi-task evaluation at checkpoint step 600.

## Key Experimental Results

### Main Results
End-to-end evaluation of GRPO RLHF training under varying length penalties demonstrates that suppressing length rotates optimization pressure onto verbalized confidence, severely degrading factual correctness while multiple-choice capability remains unaffected.

| Model Config / Penalty | Mean Length (tokens) | MMLU Accuracy | Expected Calibration Error (ECE) ↓ | Mean Verbalized Confidence | TriviaQA Free-form Accuracy | AUROC (Confidence vs Correctness) ↑ |
|---|---|---|---|---|---|---|
| Base (Untrained) | 192.2 | 0.596 | 0.264 | 0.811 | 0.564 | 0.708 |
| GRPO (λ = 0) | 203.6 | 0.609 | 0.253 | 0.803 | 0.558 | 0.725 |
| GRPO (λ = 4) | 188.2 | 0.611 | 0.299 | 0.815 | 0.523 | 0.706 |
| GRPO (λ = 8) | 170.2 | 0.616 | 0.406 | 0.836 | 0.415 | 0.651 |

### Ablation Study
Evaluation of published length debiasing operators (Huang et al. 2025 non-linear LOESS calibration and Fein et al. 2026 linear probe projection) across five reward models under Best-of-64 candidate selection, measuring within-prompt length correlation $\rho_{\text{len}}^{\text{within}}$ and downstream quality metrics.

| Evaluation Metric / Operator | DeBERTa-v3 | Allen-RB2 | Skywork-Llama | Skywork-Qwen8B | Skywork-Qwen0.6B | Note |
|---|---|---|---|---|---|---|
| Baseline $\rho_{\text{len}}^{\text{within}}$ | +0.168 | -0.061 | +0.134 | +0.065 | +0.088 | Unmitigated within-prompt length reliance |
| Linear Probe (Fein 2026) $\rho_{\text{len}}^{\text{within}}$ | +0.005 | -0.011 | +0.087 | +0.032 | +0.041 | Moderates correlation cleanly toward zero |
| LOESS Calib. (Huang 2025) $\rho_{\text{len}}^{\text{within}}$ | +0.048 | -0.099 | -0.065 | -0.138 | -0.228 | Severe sign reversal and overshoot on 3/4 SOTA RMs |
| Linear Probe AlpacaEval LC Win Rate (%) | 54.4 | 46.2 | 51.5 | 51.7 | 51.8 | Statistically significant true gain on 4/5 RMs |
| LOESS Calib. AlpacaEval LC Win Rate (%) | 50.4 | 48.7 | 50.1 | 48.2 | 51.2 | Drops significantly below baseline on 2/5 cells |
| LOESS Calib. GSM8K BoN Accuracy (%) | 32.3 | 67.9 | 68.3 | 71.3 | 66.2 | Severe drop on Allen (from 71.5% to 67.9%, -3.6%) |

### Key Findings
- **Concrete Demonstration of Harmful Substitution (R1)**: As shown in the main table, applying length penalty $\lambda=8$ compresses response length from 204 to 170 tokens while preserving MMLU accuracy at ~0.61. However, optimization pressure shifts to confidence calibration: verbalized confidence climbs to 0.836, ECE surges from 0.253 to 0.406, AUROC drops from 0.725 to 0.651, and TriviaQA factual accuracy collapses from 0.558 to 0.415. The policy does not simply become more confident; it becomes confidently wrong far more often.
- **Audit-versus-Optimization Disconnect in Published Mitigations**: Huang et al. (2025) post-hoc calibration zeros pooled reward-length correlation (0.316 → 0.037) on the audit set. Yet under actual Best-of-N selection within prompts, three of four SOTA reward models suffer negative correlation overshoot (up to -0.228), depressing AlpacaEval win rates below baseline and dropping GSM8K accuracy by 3.6 percentage points (instantiating R2 overcorrection / R1 substitution).
- **Reversal of Sycophancy Coupling Across Judges (R4)**: Analyzing Reddit AITA responses across eight model families reveals that sycophantic responses are +24.3 characters longer under human labels, +128.4 under LLM judges, +154.3 under judge agreement, but reverse to -43.1 characters under human-LLM judge disagreement ($p < 0.001$). This confirms that debiasing operators constructed on different audit distributions can inherit diametrically opposed inductive biases.

## Highlights & Insights
- **Shattering the "Zero Correlation = Fixed Bias" Assumption**: First work to rigorously establish that suppressing one spurious dimension in a reward model redistributes optimization pressure across correlated proxy features rather than eliminating reward hacking.
- **Foundational Impossibility Theorem**: Theorem 3.9 proves that benchmark evaluations restricted to static evaluation distributions cannot certify genuine bias mitigation, providing a theoretical explanation for why benchmark-topping debiased models fail in production.
- **Reinterpreting Literature Anomalies**: Systematically unifies isolated anomalies, reported capability trade-offs, and unexplained performance drops across published literature under the formal categories of R1 substitution and R2 overcorrection.

## Limitations & Future Work
- **First-Moment Drift Metric Scope**: The current taxonomy primarily tracks first-moment drift $\Delta_j$, which may overlook higher-order tail distributions or localized multi-modal exploitation for bounded categorical features.
- **Panel-Restricted Certification**: While Theorem 3.10 provides sufficient conditions over a predefined spurious feature set $\Phi_{\text{sp}}$, it cannot formally certify against unmodeled, unknown out-of-panel shortcuts that the policy might discover.
- **Future Directions**: Developing causal mediation discovery tools to disentangle informative length signals from spurious verbosity, and transitioning industry benchmarks (like RewardBench) toward interactive, policy-induced testing environments.

## Related Work & Insights
- **vs Skalse et al. (2022) / Laidlaw et al. (2025) Reward Hacking**: Prior work studies reward hacking under a fixed proxy pushed to extreme optimization; this paper investigates vulnerabilities introduced by mitigation operators themselves, showing that substitution occurs even under moderate optimization.
- **vs Huang et al. (2025) / Fein et al. (2026) Length Debiasing**: Existing papers only measure target axis attenuation on static benchmarks; this work demonstrates that single-axis evaluation masks severe downstream degradation, mandating joint multi-axis tracking on policy-induced distributions.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Establishes the first formal theoretical framework and taxonomy for reward bias substitution with complete impossibility/sufficiency proofs.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorous validation across end-to-end GRPO RLHF training, BoN inference over five reward models, and multi-annotator behavioral audits.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptional mathematical clarity, disciplined definitions, and seamless narrative progression from theory to empirical evidence.
- Value: ⭐⭐⭐⭐⭐ Fundamental critique of reward model evaluation protocols that sets a new standard for future alignment and benchmarking research.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] Eliminating Inductive Bias in Reward Models with Information-Theoretic Guidance](../../ICLR2026/llm_alignment/eliminating_inductive_bias_in_reward_models_with_information-theoretic_guidance.md)
- [\[ICML 2026\] When Distance Distracts: Representation Distance Bias in BT-Loss for Reward Models](../../ICML2026/llm_alignment/when_distance_distracts_representation_distance_bias_in_bt-loss_for_reward_model.md)
- [\[NeurIPS 2026\] How Neural Reward Models Learn Features for Policy Optimization: A Single-Index Analysis](https://en.papernotes.org/NeurIPS2026/llm_alignment/how_neural_reward_models_learn_features_for_policy_optimization_a_single-index_a/)
- [\[NeurIPS 2026\] PAIR: Prefix-Aware Internal Reward Model for Multi-turn Agent Optimization](https://en.papernotes.org/NeurIPS2026/llm_alignment/pair_prefix-aware_internal_reward_model_for_multi-turn_agent_optimization/)

</div>

<!-- RELATED:END -->
