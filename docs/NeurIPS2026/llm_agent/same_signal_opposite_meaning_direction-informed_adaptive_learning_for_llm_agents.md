---
title: >-
  [Paper Note] Same Signal, Opposite Meaning: Direction-Informed Adaptive Learning for LLM Agents
description: >-
  [NeurIPS 2026][LLM Agent][LLM agents] Uncovering that the relationship between uncertainty signals and test-time compute utility reverses across agent environments and LLM backbones due to Simpson's paradox, this paper proposes DIAL, a direction-informed sparse gating framework trained via signal-agnostic counterfactual exploration.
tags:
  - "NeurIPS 2026"
  - "LLM Agent"
  - "LLM agents"
  - "test-time compute"
  - "adaptive gating"
  - "utility calibration"
  - "Simpson's paradox"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_agent/same_signal_opposite_meaning_direction-informed_adaptive_learning_for_llm_agents/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_agent/same_signal_opposite_meaning_direction-informed_adaptive_learning_for_llm_agents/) for clean math rendering, diagrams, and cross-venue search.

# Same Signal, Opposite Meaning: Direction-Informed Adaptive Learning for LLM Agents

**Conference**: NeurIPS 2026  
**arXiv**: [2605.06908](https://arxiv.org/abs/2605.06908)  
**Area**: LLM Agent  
**Keywords**: LLM agents, test-time compute, adaptive gating, utility calibration, Simpson's paradox  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_agent/same_signal_opposite_meaning_direction-informed_adaptive_learning_for_llm_agents/](https://en.papernotes.org/NeurIPS2026/llm_agent/same_signal_opposite_meaning_direction-informed_adaptive_learning_for_llm_agents/)  

## TL;DR
Uncovering that the relationship between uncertainty signals and test-time compute utility reverses across agent environments and LLM backbones due to Simpson's paradox, this paper proposes DIAL, a direction-informed sparse gating framework trained via signal-agnostic counterfactual exploration.

## Background & Motivation
In multi-step interactive environments, large language model (LLM) agents tackling complex planning, tool use, and decision-making problems increasingly rely on test-time compute to invoke external optimizers (such as lookahead trajectory rollouts, candidate reranking, or multi-sample verification). However, executing computationally intensive rollouts uniformly at every step is prohibitively expensive, which has spurred significant interest in adaptive gating mechanisms designed to allocate extra computation only when needed. Existing gating approaches—ranging from entropy thresholding and calibrated confidence to majority vote disagreement and learned difficulty estimators—universally share an implicit foundational assumption: higher uncertainty, disagreement, or task difficulty indicates a greater value of additional computation. In interactive agent settings, this fundamentally frames gating as a utility-calibration problem: the gating signal must accurately predict whether invoking the optimizer improves the final task outcome relative to the base policy, rather than merely predicting action correctness as in traditional confidence calibration.

However, this ubiquitous "fixed-direction assumption" breaks down severely across heterogeneous agent environments. Empirical measurements reveal that the exact same uncertainty signal (such as token entropy) exhibits sign-reversed correlations with actual optimizer utility across different tasks and even across different LLM backbones on the identical task. In certain environments, higher entropy reliably signals that rollouts are beneficial, whereas in others, higher entropy predicts that additional computation actively degrades performance. When the assumed direction is incorrect, sharper and better-calibrated gates systematically worsen agent performance by more accurately selecting harmful states for computational intervention. The root of this failure is that a single scalar uncertainty measure conflates "compute need" (where decision options are hard to distinguish) with "compute suitability" (whether the agent's current contextual observations provide sufficient grounding to support productive rollouts).

This paper addresses this challenge by modeling the utility reversal as an instance of Simpson's paradox arising from the mixture of intervention-unsuitable states (Type I) and decision-difficult states (Type D), and establishing a principled paradigm to discover utility directions directly from interaction data. **Core idea: abandon prior-biased fixed-direction gates in favor of DIAL (Direction-Informed Adaptive Learning), which uses signal-agnostic randomized counterfactual exploration to decouple sampling bias, fits a sparse regularized linear gate over state features to automatically learn per-environment utility directions, and achieves Pareto-superior compute allocation across heterogeneous settings with zero per-step LLM inference overhead.**

## Method

### Overall Architecture
DIAL fundamentally reframes adaptive gating from task difficulty estimation to intervention-utility estimation. The overall architecture is structured into three consecutive phases: signal-agnostic randomized exploration, multi-tiered candidate feature pool construction, and sparse linear gate fitting. First, to prevent the training data from inheriting selection bias from any pre-assumed gating signal, DIAL flips a uniform Bernoulli coin at each interaction step to decide whether to trigger the optimizer, and creates paired counterfactual environment forks to evaluate both the optimizer's action and the base action, yielding unbiased binary utility labels. Next, it pools lightweight universal state features with optional task-specific features proposed by an LLM. Finally, an $L_1$-regularized logistic regression model is fitted on the collected data; the resulting signed weights automatically perform feature selection and identify the positive or negative utility direction of each feature. At deployment, the gate computes a simple dot product followed by a Sigmoid function, introducing zero extra LLM calls during inference.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Environment State s_t"] --> B["Signal-Agnostic Exploration<br/>Bernoulli trigger + Paired counterfactual rollouts"]
    B --> C["Candidate Feature Pool<br/>Universal features + LLM-proposed features"]
    C --> D["Sparse Linear Gate Fitting<br/>L1 regularization for feature selection & signed direction"]
    D -->|Deploy: Sigmoid > τ| E["Trigger Test-Time Optimizer T"]
    D -->|Do Not Trigger| F["Execute Base Policy Action π(s)"]
```

### Key Designs

**1. Two-Source State Mixture Model: Formalizing Direction Reversal and Simpson's Paradox**
The paper provides a formal theoretical foundation explaining why uncertainty alone cannot serve as a sufficient statistic for optimizer utility. The model posits that every environment contains a mixture of two distinct latent state regimes:
- **Intervention-Unsuitable States (Type I)**: States where the current context suffers from missing evidence, misleading partial observations, weak grounding, or compounding rollout errors. Under these conditions, extra rollouts merely amplify ambiguity and hallucination, leading to a negative relationship between entropy and utility: $U_I(s) \sim -\alpha H(s) + \varepsilon_I$ with $\alpha > 0$;
- **Decision-Difficult States (Type D)**: States where multiple viable action alternatives exist and the current observation is sufficient for rollouts to productively compare or verify them. Here, uncertainty correlates positively with utility: $U_D(s) \sim +\beta H(s) + \varepsilon_D$ with $\beta > 0$.

Across an environment $\mathcal{E}$ with Type I fraction $p_I(\mathcal{E})$, the marginal correlation between entropy and utility is a weighted mixture of the two within-type slopes:
$$\rho(\mathcal{E}) \approx \beta - (\alpha + \beta) p_I(\mathcal{E})$$
When $p_I(\mathcal{E})$ crosses the critical reversal threshold $p_I^* = \beta / (\alpha + \beta)$, the correlation sign flips. Crucially, whether a given state is intervention-unsuitable depends not only on the environment but also on the internal knowledge and capabilities encoded in the agent's LLM backbone. Consequently, the signal-utility direction is governed by the joint (environment, backbone) pair, rendering any fixed-direction rule fragile and prone to failure under transfer.

**2. Signal-Agnostic Paired Counterfactual Exploration: Eliminating Selection and Baseline Bias**
To reliably learn the true utility direction, the data collection policy must be completely independent of any signal whose semantics are under investigation. Gating data collected only on uncertainty-triggered states would systematically censor critical regions of the state space, baking the prior hypothesis directly into the training distribution. DIAL resolves this during an exploration phase of $N_{\text{explore}}=50$ episodes by drawing an independent Bernoulli coin flip with fixed probability $\varepsilon_{\text{explore}}=0.5$ at every step $t$. When triggered ($z_t=1$), DIAL takes an exact snapshot of the environment and forks two parallel rollout branches: one executing the optimizer's selected action $a_T = T(s_t)$, and the other executing the base policy's proposed action $a_B = \pi(s_t)$, both followed by truncated trajectories of horizon $H$. Setting the binary label $U_t=1$ if the optimizer's trajectory yields higher return (and $0$ otherwise) creates an unbiased, baseline-controlled counterfactual dataset $\mathcal{D} = \{(\phi(s_t^{(i)}), U_t^{(i)})\}_{t,i}$.

**3. Multi-Tiered Feature Pool: Universal Features and LLM Task Hypotheses**
Because no single scalar signal $\sigma$ can distinguish latent Type I from Type D states, DIAL restores statistical sufficiency by conditioning on auxiliary state features that correlate with information accumulation. DIAL builds a two-layer candidate pool $\phi_{\text{cand}}(s) = \phi_{\text{univ}}(s) \cup \phi_{\text{LLM}}(s)$. The universal feature set $\phi_{\text{univ}}$ is defined identically across all tasks and parsed directly from the state text or single base forward pass without extra overhead: `step_count` (a vital proxy for information accumulation depth), `token_entropy`, `evidence_count`, `num_available_actions`, and `is_finish`. The optional second layer $\phi_{\text{LLM}}$ uses an LLM that examines a statistical summary of $\mathcal{D}$ to propose exactly 5 lightweight, pure-Python feature extraction functions targeting task-specific structural signals (e.g., price mentions or click action types in WebShop).

**4. Sparse Linear Gate and Signed-Weight Diagnostics: Zero Deployment LLM Overhead**
Using standardized candidate features on $\mathcal{D}$, DIAL trains an $L_1$-regularized logistic regression gate:
$$\mathbf{w}^*, b^* = \arg\min_{\mathbf{w}, b} \sum_{(\phi, U) \in \mathcal{D}} \ell(\sigma(\mathbf{w}^\top \phi + b), U) + \frac{1}{C} \|\mathbf{w}\|_1$$
where the regularization strength $C$ is chosen via 5-fold cross-validation on held-out log-loss. The $L_1$ penalty simultaneously performs automated feature selection and direction discovery: noisy or irrelevant proposed features are shrunk to exactly zero, while the signs of non-zero weights serve as interpretable diagnostics ($w_i > 0$ indicates a decision-difficulty proxy where higher values justify rollouts, and $w_i < 0$ marks an intervention-unsuitability indicator). At deployment, the gate simply evaluates $g(s) = \mathbf{1}[\sigma(\mathbf{w}^{*\top} \phi(s) + b^*) > \tau]$. In stark contrast to baselines like CATTS ($K=5$ forward voting passes per step) or AUQ (per-step verbalized confidence query prompts), DIAL incurs zero additional LLM calls during deployment.

## Key Experimental Results

### Main Results
Experiments were conducted across 6 diverse agent environments (HotpotQA, WebShop, FEVER, TWExpress, Plancraft, APPS) and 3 representative open-source model backbones (Qwen3-4B-Instruct, Phi-3.5-mini-Instruct, Llama-3.1-8B-Instruct). Success Rate (SR, %) measures task completion, while Cost ($\times$ base) denotes total deployment tokens normalized by the base policy alone (accounting for base generation, gate evaluation overhead, and rollout compute).

The main results on Qwen3-4B-Instruct are summarized below:

| Environment | Metric | DIAL (Ours) | Best Fixed-Direction Baseline | Worst Fixed-Direction Baseline | Base Policy (Base) | Full Rollout (Always) |
|---|---|---|---|---|---|---|
| HotpotQA | SR↑ / Cost↓ | **95.2%** / 8.02× | 95.0% / 10.29× (AUQ) | 67.5% / 9.34× (SEAG) | 49.0% / 1.00× | 97.0% / 10.63× |
| WebShop | SR↑ / Cost↓ | **43.8%** / 2.50× | 35.7% / 5.83× (AUQ) | 16.0% / 5.55× (CATTS) | 7.2% / 1.00× | 43.0% / 5.56× |
| FEVER | SR↑ / Cost↓ | **49.8%** / 16.51× | 48.2% / 25.48× (CaTS) | 32.2% / 16.46× (CATTS) | 37.0% / 1.00× | 59.8% / 17.87× |
| TWExpress | SR↑ / Cost↓ | **99.0%** / 1.81× | 97.5% / 2.57× (CoRefine) | 95.0% / 2.02× (s1_budget) | 67.5% / 1.00× | 99.3% / 2.15× |
| Plancraft | SR↑ / Cost↓ | **23.3%** / 3.63× | 23.0% / 6.53× (CATTS) | 16.3% / 3.02× (s1_budget) | 29.8% / 1.00× | 22.8% / 6.13× |
| APPS | SR↑ / Cost↓ | **73.0%** / 2.61× | 69.0% / 2.65× (s1_budget) | 60.8% / 6.00× (CATTS) | 60.5% / 1.00× | 79.5% / 3.65× |

Across the entire benchmark suite of 18 (environment $\times$ backbone) evaluation cells, DIAL achieves the highest SR in 16 cells. Fixed-direction baselines exhibit severe cross-backbone instability: for example, AUQ on HotpotQA attains 95.0% with Qwen3-4B but collapses to 31.2% with Phi-3.5-mini.

### Ablation Study
To verify that gate direction is the primary determinant of performance rather than model capacity or hyperparameter tuning, the authors conducted gate direction reversal tests alongside complexity and regularizer ablations.

**1. Direction Inversion Ablation (Reversing DIAL Weight Signs on Qwen3-4B):**

| Environment | Dominant Signal $|\rho^*|$ | Original DIAL SR | Inverted Direction SR | $\Delta$ SR |
|---|---|---|---|---|
| FEVER | 0.619 (Very Strong) | 49.8% | 13.0% | **-36.8%** |
| HotpotQA | 0.494 (Strong) | 95.2% | 58.2% | **-37.0%** |
| WebShop | 0.444 (Strong) | 43.8% | 20.6% | **-23.2%** |
| APPS | 0.339 (Moderate) | 73.0% | 70.5% | -2.5% |
| TWExpress | 0.290 (Weak/Safe) | 99.0% | 96.2% | -2.8% |
| Plancraft | 0.016 (Negligible) | 23.3% | 20.5% | -2.8% |

**2. Gate Complexity and Architecture Ablation (HotpotQA / WebShop / Plancraft):**

| Gate Architecture | Direction Alignment | HotpotQA SR | WebShop SR | Plancraft SR | Note |
|---|---|---|---|---|---|
| DIAL ($L_1$ Sparse Linear) | Learned Correct | 94.8% | 42.7% | 27.2% | Retains ~6 non-zero interpretable features |
| 2-layer MLP | Correct | 95.1% | 43.1% | 26.8% | <0.5% gain over linear gate |
| Hidden-State Probe (2560-d) | Correct | 95.3% | 43.5% | 27.0% | Heavy representation, negligible gain |
| DIAL ($L_1$ Linear) | Inverted | 62.0% | 20.6% | 20.5% | Sharp collapse due to harm targeting |
| 2-layer MLP | Inverted | 45.3% | 16.2% | 18.1% | Higher capacity worsens wrong-direction harm |

### Key Findings
- **Wrong Direction Causes Severe Harm**: The performance degradation from gate reversal scales directly with the strength of the underlying correlation $|\rho^*|$, dropping success rate by ~37 points on FEVER and HotpotQA. Under an inverted direction, an expressive classifier targets compute precisely to states where rollouts cause the greatest damage.
- **Empirical Validation of the Two-Source Model**: In the controlled information intervention experiment on HotpotQA (P2), restricting passage evidence (InfoPoor) forced `step_count` to dominate with a strong negative correlation ($\rho = -0.608$), whereas injecting ground-truth gold evidence (InfoRich) restored decision difficulty, making `token_entropy` positively predictive ($\rho = +0.311$). This causally confirms that signal direction reflects contextual information sufficiency.
- **Autonomous Suppression in Rollout-Harmful Settings**: In Plancraft, where test-time rollouts are net-harmful (headroom $\Delta = -7.0\%$), naive baselines like s1_budget drop from 29.8% to 16.3% due to excessive triggering. In contrast, DIAL learns negative weights that suppress the trigger rate below 20%, shielding the agent from self-inflicted rollout damage.

## Highlights & Insights
- Formulates the test-time compute gating challenge as an empirical manifestation of Simpson's paradox: demonstrates that uncertainty signals carry opposite operational semantics across environments and backbones, overturning the universal fixed-direction assumption in prior literature.
- Disentangles confidence calibration from utility calibration: establishes that gating must predict the second-order counterfactual return differential between optimizer rollouts and the base policy, rather than base action correctness.
- Signal-agnostic counterfactual exploration design: shows how Bernoulli random exploration coupled with paired environment snapshot forking completely eliminates selection and baseline biases during gating data generation.
- "LLM proposes, LASSO disposes" methodology: combines LLM-driven hypothesis generation for domain-specific features with data-driven $L_1$ regularization, guaranteeing robustness against noisy or spurious feature proposals.

## Limitations & Future Work
- **Exploration Efficiency in Early-Step Bottlenecks**: In environments like FEVER where high-utility interventions concentrate heavily in the opening retrieval steps, uniform Bernoulli exploration samples useful rollouts with low density; curriculum-based or importance-weighted exploration could improve data efficiency.
- **Amortized Upfront Exploration Cost**: Training the gate requires an upfront exploration budget of 50 episodes per (environment, backbone) pair, which, while amortized over long deployments, presents an initial overhead in rapidly changing environments.
- **Coupling to Specific Optimizer Implementations**: Learned gating weights are tailored to the behavior of the specific test-time search optimizer used during exploration; altering the optimizer's depth, temperature, or algorithm requires retraining the gate.

## Related Work & Insights
- **vs CaTS / SEAG / CoRefine**: These methods enforce monotonic thresholding based on entropy or calibrated confidence, hardcoding a fixed "high uncertainty $\to$ compute more" policy; DIAL demonstrates this direction is invalid in heterogeneous environments and learns bidirectional weights from counterfactual data.
- **vs CATTS / AUQ**: CATTS requires $K=5$ forward passes at every step to calculate vote disagreement, and AUQ issues an extra verbalized confidence prompt per step; DIAL avoids ongoing LLM queries entirely, deploying as a lightweight dot-product with zero inference overhead.
- **vs DiffAdapt / Hidden-State Probing**: Conventional probing approaches train classifiers on homogeneous reasoning tasks using problem difficulty as the target; DIAL proves that state difficulty alone is insufficient because difficult states lacking context (Type I) are harmed by rollouts, necessitating direct training on counterfactual utility.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Formulates the direction reversal and Simpson's paradox in adaptive test-time compute for LLM agents, dismantling a widely accepted fundamental assumption.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across 6 distinct environments, 3 model families, adversarial direction inversions, and causal information interventions.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous conceptual framing, clear mathematical formulation, and a compelling narrative from empirical anomaly to causal verification.
- Value: ⭐⭐⭐⭐⭐ Delivers crucial theoretical insights and a highly practical, zero-overhead recipe for cost-effective test-time scaling in interactive agent systems.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] SkillMaster: Toward Autonomous Skill Mastery in LLM Agents](skillmaster_toward_autonomous_skill_mastery_in_llm_agents.md)
- [\[NeurIPS 2026\] CyBiasBench: Benchmarking Bias in LLM Agents for Cyber-Attack Scenarios](https://en.papernotes.org/NeurIPS2026/llm_agent/cybiasbench_benchmarking_bias_in_llm_agents_for_cyber-attack_scenarios/)
- [\[NeurIPS 2026\] Can LLM Agents Respond to Disasters? Benchmarking Heterogeneous Geospatial Reasoning in Emergency Operations](can_llm_agents_respond_to_disasters_benchmarking_heterogeneous_geospatial_reason.md)
- [\[NeurIPS 2026\] Deep Reasoning in General Purpose Agents via Structured Meta-Cognition](https://en.papernotes.org/NeurIPS2026/llm_agent/deep_reasoning_in_general_purpose_agents_via_structured_meta-cognition/)
- [\[NeurIPS 2026\] Choosing Before Acting: Comparative Value Estimation for Long-Horizon Tool-Use Agents](https://en.papernotes.org/NeurIPS2026/llm_agent/choosing_before_acting_comparative_value_estimation_for_long_horizon_tool_use_ag/)

</div>

<!-- RELATED:END -->
