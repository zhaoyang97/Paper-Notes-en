---
title: >-
  [Paper Note] Not Every Rubric Teaches Equally: Policy-Aware Rubric Rewards for RLVR
description: >-
  [NeurIPS 2026][others][RLVR] Introduces POW3R, a policy-aware rubric reward aggregation framework that dynamically reweights criteria within categories based on rollout contrast, boosting GRPO efficiency and strict completion.
tags:
  - "NeurIPS 2026"
  - "others"
  - "RLVR"
  - "GRPO"
  - "rubric rewards"
  - "reinforcement learning"
content_hash: 634f1ce56be128c7
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/not_every_rubric_teaches_equally_policy_aware_rubric_rewards_for_rlvr/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/not_every_rubric_teaches_equally_policy_aware_rubric_rewards_for_rlvr/) for clean math rendering, diagrams, and cross-venue search.

# Not Every Rubric Teaches Equally: Policy-Aware Rubric Rewards for RLVR

**Conference**: NeurIPS 2026  
**arXiv**: [2605.20164](https://arxiv.org/abs/2605.20164)  
**Area**: Reinforcement Learning  
**Keywords**: Reinforcement Learning, RLVR, GRPO, Rubric Rewards, Policy-Aware Rewards  
**Web**: [https://en.papernotes.org/NeurIPS2026/reinforcement_learning/not_every_rubric_teaches_equally_policy_aware_rubric_rewards_for_rlvr/](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/not_every_rubric_teaches_equally_policy_aware_rubric_rewards_for_rlvr/)  

## TL;DR

Addressing the critical flaw where static rubric rewards conflate final-answer human importance with current optimization utility in RLVR, this paper presents POW3R—a policy-aware rubric reward framework that dynamically reallocates within-category weights based on rollout contrast, substantially boosting mean rubric rewards, strict completion rates, and training sample efficiency under GRPO.

## Background & Motivation

Reinforcement learning with verifiable rewards (RLVR) combined with Group Relative Policy Optimization (GRPO) has become the gold-standard post-training recipe for reasoning models. However, open-ended, complex tasks—such as comprehensive clinical consultation, visually grounded scientific reasoning, multi-turn tool interaction, and deep programming assistance—are inherently multidimensional. A high-quality response must simultaneously fulfill factual accuracy, completeness, rigorous grounding, and instruction adherence. Because scalar ground-truth verification cannot capture such nuanced vectors of requirements, recent work increasingly relies on fine-grained rubrics where an LLM judge evaluates decomposed prompt-specific criteria and aggregates them into a scalar reward for GRPO.

The pervasive operational paradigm is a static weighted sum across rubric items. This common practice embeds a severe, unexamined flaw: it conflates human-assigned evaluation importance with current policy learnability. Under group-relative RL (GRPO), any criterion that all rollouts uniformly pass (saturated) or all rollouts fail (dead/unreachable) assigns an identical constant score across the group. During within-group standardization, this constant cancels out completely when calculating Advantage, generating precisely zero gradient signal. Only contrastive criteria with intermediate pass rates that separate the rollout candidates can actually teach the current policy. Diagnostics reveal that static aggregation wastes roughly 45%–51% of within-category training pressure on zero-signal criteria, with roughly half of the highest-weight human criteria suffering from zero variance at any given stage.

To resolve this fundamental mismatch without abandoning human preferences or altering the evaluation target, the authors decouple training-time optimization pressure from post-hoc evaluation criteria. **Core idea: preserve the human-assigned rubric evaluation objective and category budget intact while dynamically routing within-category reward pressure toward criteria that currently exhibit rollout-level variance and contrast (the POW3R framework).**

## Method

### Overall Architecture

POW3R functions as a drop-in, policy-aware reward aggregator positioned between per-criterion LLM judge evaluations and GRPO advantage standardization. Given an input prompt $q$, candidate rollout responses $o$, and a prompt-specific rubric set $\mathcal{R}(q)$ structured into high-level categories, an LLM judge first evaluates each criterion independently, returning binary verdicts $s_j(o, q) \in \{0, 1\}$. While preserving the static human weights $w_j$ and category labels $\kappa_j$, POW3R monitors rollout-level empirical variance across the $G$ sampled completions per prompt, derives dynamic scaling factors $\alpha_j^{(t)}$ per epoch, and computes the policy-aware reward $R_{\text{dyn}}^{(t)}(o; q)$ to feed standard GRPO updates.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input Prompt & Sample Policy Rollouts<br/>Generate G completions per prompt"] --> B["Independent Per-Criterion LLM Judge<br/>Output binary verdict vector"]
    B --> C["Rollout Contrast Statistics & Bounded Clipping<br/>Track criterion variance & relative category contrast"]
    C --> D["Within-Category Dynamic Re-weighting<br/>Preserve human prior & category budget balance"]
    D --> E["Dynamic Scalar Reward Synthesis & GRPO<br/>Group-relative advantage standardization & update"]
```

### Key Designs

**1. Category-Balanced Baseline: Decoupling Category Size Bias and Preserving Human Priors**

Standard scalar sums $R_{\text{scalar}}(o; q) = \sum_{j=1}^{N(q)} w_j s_j(o, q)$ are notoriously vulnerable to category headcount imbalances (e.g., categories with more criteria unintentionally dominate the total reward). POW3R establishes a category-normalized baseline by summing static human weights within each category $k \in \{1, \dots, K_q\}$ as $W_k(q) = \sum_{j \in \mathcal{C}_k(q)} w_j$. Within-category scores are normalized to $[0, 1]$ by $W_k(q)$, and populated categories are averaged uniformly:

$$
R_{\text{cat}}(o; q) = \frac{1}{K_q} \sum_{k: \mathcal{C}_k(q) \neq \emptyset} \frac{1}{W_k(q)} \sum_{j \in \mathcal{C}_k(q)} w_j s_j(o, q)
$$

This guarantees that macro-level trade-offs across capability domains (e.g., perception, reasoning, safety) remain balanced and invariant to prompt-level criterion counts, serving as a robust anchor for dynamic adjustment.

**2. Rollout Contrast Statistics and Dynamic Factor Updating: Directing Pressure to Learnable Criteria**

Recognizing that only non-saturated, non-dead criteria produce contrastive advantage signals in GRPO, POW3R tracks the empirical pass rate $p_j^{(t)}$ and sample variance $v_j^{(t)} = \frac{1}{n_j} \sum_{i \in \mathcal{V}_j} (s_j(o_i, q) - p_j^{(t)})^2$ across valid rollouts $\mathcal{V}_j$ ($n_j \ge \lceil 0.75G \rceil$). To prevent completely dead ($p_j=0$) or saturated ($p_j=1$) criteria from being zeroed out—which would permanently kill future exploratory gradients—POW3R applies a robust four-step stabilization pipeline:
- **Numerical Smoothing**: Compute smoothed standard deviation $g_j^{(t)} = \sqrt{v_j^{(t)} + \epsilon}$ and calculate its weighted category average $\bar{g}_k^{(t)}$ using static human weights;
- **Relative Category Contrast**: Compute the relative contrast ratio $\rho_j^{(t)} = g_j^{(t)} / \bar{g}_{\kappa_j}^{(t)}$;
- **Prior Blending and Bounded Clipping**: Interpolate between the prior factor of 1 and the relative contrast ratio using mixing weight $\lambda=0.5$, clipping the result within a conservative range $[\alpha_{\min}, \alpha_{\max}] = [0.67, 1.5]$ to obtain candidate factor $\hat{\alpha}_j^{(t)} = \operatorname{clip}\left((1-\lambda) + \lambda \rho_j^{(t)}, \alpha_{\min}, \alpha_{\max}\right)$;
- **Exponential Moving Average (EMA)**: Smooth factors across training epochs with momentum $\beta_{\text{ema}}=0.2$ via $\alpha_j^{(t+1)} = \operatorname{clip}\left((1-\beta_{\text{ema}})\alpha_j^{(t)} + \beta_{\text{ema}}\hat{\alpha}_j^{(t)}, \alpha_{\min}, \alpha_{\max}\right)$, damping out per-batch LLM judge stochasticity.

**3. Within-Category Re-weighting and Renormalization: Budget Preservation with Targeted Optimization**

Given updated factors $\alpha_j^{(t)}$, criterion weights are modulated dynamically as $\tilde{w}_j^{(t)} = w_j \alpha_j^{(t)}$, yielding total category dynamic weight $\tilde{W}_k^{(t)}(q) = \sum_{j \in \mathcal{C}_k(q)} \tilde{w}_j^{(t)}$. The final scalar reward supplied to GRPO is:

$$
R_{\text{dyn}}^{(t)}(o; q) = \frac{1}{K_q} \sum_{k: \mathcal{C}_k(q) \neq \emptyset} \frac{1}{\tilde{W}_k^{(t)}(q)} \sum_{j \in \mathcal{C}_k(q)} \tilde{w}_j^{(t)} s_j(o, q)
$$

This dual-level formulation achieves an elegant synthesis: at the microscopic level, criteria that actively discriminate candidate completions receive enhanced optimization pressure, while dead/saturated items are attenuated; at the macroscopic level, each category's total budget remains strictly normalized to 1, preventing the policy from shortcutting into easy-to-exploit categories.

### Loss & Training

The base policy is optimized using the canonical GRPO loss without requiring a learned critic:

$$
\mathcal{J}_{\text{GRPO}}(\theta) = \mathbb{E}_{q, \{o_i\} \sim \pi_{\theta_{\text{old}}}} \left[ \frac{1}{G} \sum_{i=1}^G \frac{1}{|o_i|} \sum_{t=1}^{|o_i|} \left( \min(r_{i,t} \hat{A}_{i,t}, \operatorname{clip}(r_{i,t}, 1-\varepsilon, 1+\varepsilon) \hat{A}_{i,t}) - \beta \mathbb{D}_{\text{KL}}[\pi_\theta \parallel \pi_{\text{ref}}] \right) \right]
$$

where token-level ratio $r_{i,t} = \pi_\theta(o_{i,t}|q, o_{i,<t}) / \pi_{\theta_{\text{old}}}(o_{i,t}|q, o_{i,<t})$, and advantages $\hat{A}_{i,t} = (R(o_i; q) - \operatorname{mean}(\mathbf{R})) / \operatorname{std}(\mathbf{R})$ are standardized within each prompt group (setting $\hat{A}_{i,t}=0$ if $\operatorname{std}(\mathbf{R})=0$). The KL penalty uses Schulman's low-variance k3 estimator $\mathbb{D}_{\text{KL}} = u_{i,t} - \log u_{i,t} - 1$ ($u_{i,t} = \pi_{\text{ref}}/\pi_\theta$).

For judge implementation, training uses GPT-5.4-nano with medium reasoning and mandatory one-sentence rationale output ($0.12 per 1k judgments, matching 91.4% verdict agreement with reference GPT-5.4), while held-out evaluations use GPT-5.4-mini to decouple evaluation from training verdicts. On HealthBench, negative point criteria are converted during training to non-negative avoidance targets ($s'_j = 1 - s_j$ with $|w_j|$), ensuring clean mathematical well-definedness while preserving original evaluation protocols intact.

## Key Experimental Results

### Main Results

Evaluations span the 10K-task Multimodal Dataset (MM; 84,403 criteria across Visual Perception, Visual Reasoning, Content Completeness, Instruction Following, Truthfulness, and Style) and HealthBench English (HB; 500 hard test tasks) across six distinct base policies.

| Base Policy | Reward Scheme | MM Rubric (↑) | MM Strict Comp. (%) | HB Overall (↑) | HB Strict (%) | MM-IFE (↑) | MMVetV2 (↑) | MathVista (↑) |
|---|---|---|---|---|---|---|---|---|
| **Qwen3-VL-4B** | Base | 42.6 | 14.7 | - | - | 11.5 | 49.9 | 71.0 |
| | Binary | 42.8 | 14.6 | - | - | 11.8 | 49.8 | 71.2 |
| | Static scalar | 47.1 | 17.9 | - | - | 12.5 | 51.0 | 72.2 |
| | Cat-balanced | 47.9 | 18.7 | - | - | 13.0 | 51.8 | 72.8 |
| | **POW3R dynamic** | **48.8** | **20.2** | - | - | **13.5** | **52.2** | **73.2** |
| **Qwen3-VL-8B** | Base | 46.8 | 18.4 | - | - | 12.5 | 49.7 | 73.6 |
| | Binary | 47.0 | 18.3 | - | - | 12.3 | 49.5 | 73.8 |
| | Static scalar | 49.5 | 20.7 | - | - | 13.5 | 51.0 | 74.1 |
| | Cat-balanced | 50.4 | 21.6 | - | - | 14.2 | 51.8 | 74.8 |
| | **POW3R dynamic** | **51.6** | **22.6** | - | - | **14.8** | **52.6** | **74.6** |
| **Gemma3-4B (VLM)**| Base | 34.1 | 7.7 | - | - | 6.0 | 38.9 | 47.5 |
| | Static scalar | 35.8 | 8.5 | - | - | 6.3 | 39.5 | 48.0 |
| | **POW3R dynamic** | **37.8** | **10.3** | - | - | **7.2** | **40.8** | **49.6** |
| **Qwen3-4B (HB)** | Base | - | - | 28.0 | 4.2 | - | - | - |
| | Static scalar | - | - | 29.6 (+1.6) | 3.8 | - | - | - |
| | Cat-balanced | - | - | 30.5 (+2.5) | 4.6 | - | - | - |
| | **POW3R dynamic** | - | - | **32.7 (+4.7)** | **5.4** | - | - | - |
| **Qwen3-8B (HB)** | Base | - | - | 27.8 | 4.4 | - | - | - |
| | Static scalar | - | - | 29.9 (+2.1) | 4.5 | - | - | - |
| | **POW3R dynamic** | - | - | **31.5 (+3.7)** | **4.6** | - | - | - |

Across all 30 base-policy/metric comparisons, POW3R wins 24, achieving consistent Pareto dominance on both mean rubric quality and strict all-required-criteria completion.

### Ablation & Efficiency Analysis

The table below records the first training step crossing fixed validation rubric reward thresholds for Qwen3-VL-4B on MM (total budget 664 steps, evaluated every 83 steps):

| Target Reward (%) | Static Scalar | Category-Balanced | POW3R Dynamic | Relative Speed-up |
|---|---|---|---|---|
| **45.0** | Step 249 | Step 166 | **Step 83** | **3.0×** |
| **46.0** | Step 249 | Step 332 | **Step 83** | **4.0×** |
| **47.0** | Step 415 | Step 415 | **Step 166** | **2.5×** |
| **48.0** | Step 581 | Step 581 | **Step 166** | **3.5×** |
| **49.0** | Not reached (–) | Not reached (–) | **Step 249** | Huge breakthrough |
| **50.0** | Not reached (–) | Not reached (–) | **Step 249** | Only method to reach |

### Key Findings

- **2.5×–4× Sample & Step Speed-up**: POW3R reaches reward milestones in 2.5× to 4× fewer steps than static baselines, crossing the 50.0% validation threshold by step 249, whereas static methods fail to cross 49.0% even after 664 full steps.
- **Wider Rollout Spread Eliminates Advantage Collapse**: Unstandardized rollout reward spread $\operatorname{std}(\mathbf{R})$ widens by 25%–37%, drastically cutting the fraction of tied groups ($\operatorname{std}(\mathbf{R})=0$) where zero gradient updates occur.
- **Adaptive Focus on Discriminative Capacities**: POW3R drives major gains across visual perception, reasoning, truthfulness, and completeness. Conversely, on Writing Style—where the base policy already exhibits high saturation—variance is near-zero ($\text{std}(\alpha_j) \approx 0.06$), naturally defaulting to static weights and avoiding wasted capacity.
- **Zero Regression on External VLM Transfer**: On transfer benchmarks not seen during rubric training (HallusionBench, POPE, MM-IFE, MMVetV2, MathVista, RealWorldQA), POW3R matches or outperforms baselines, confirming genuine capability improvements rather than judge over-fitting.

## Highlights & Insights

- **Conceptual Clarity**: Exposes and formalizes the decoupling between post-hoc human importance and current RL training learnability, solving the hidden pathology of static scalarization in rubric RLVR.
- **Principled Re-weighting Architecture**: Blends macro-level category budget invariance with micro-level rollout variance reweighting, demonstrating how multi-objective training signals can be dynamically balanced without modifying evaluation criteria.
- **Robust Production-Ready Mechanics**: Uses smoothed standard deviation, two-sided bounding, and inter-epoch EMA smoothing to deliver dependable convergence across multimodal and text-only models under realistic LLM judge noise.

## Limitations & Future Work

- **Dependence on LLM Judge Fidelity**: Dynamic factors rely on the accuracy of per-criterion judge verdicts; systematic judge bias or blind spots can be amplified by dynamic reweighting.
- **Rubric Dataset Availability**: Real-world benchmarks featuring prompt-specific criteria, human integer weights, and explicit category decompositions remain scarce, limiting tests largely to MM and HealthBench.
- **Future Directions**: Exploring co-evolving dynamic rubrics that adapt criterion granularity as policies mature, alongside extending to long-horizon agent trajectories and software engineering tasks.

## Related Work & Insights

- **vs Rubrics as Rewards (Gunjal et al., 2025)**: Established LLM-judged rubrics for RL post-training but relied strictly on static weighted sums. POW3R reveals that static aggregation wastes over 50% of gradient pressure and demonstrates substantial gains via policy-aware reweighting.
- **vs RuCL (Chen et al., 2026)**: Addressed criterion difficulty via a predefined perception-to-reasoning curriculum schedule. POW3R operates dynamically per prompt based on real-time rollout variance, preserving task-specific nuances without requiring hand-crafted capability stages.
- **vs GDPO (Liu et al., 2026)**: Examined objective-level normalization collapse in multi-reward GRPO. POW3R operates within rubric criteria aggregation, offering a complementary, finer-grained solution to multi-signal RLVR.

## Rating

- Novelty: ⭐⭐⭐⭐⭐ Decouples evaluation importance from gradient learnability in rubric RLVR with an elegant, principled framework.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive experiments across six base models, multimodal and text domains, judge calibrations, and step-efficiency tracking.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous conceptual formulation, clear diagnostics, and well-structured empirical validation.
- Value: ⭐⭐⭐⭐⭐ Provides an immediate, impactful upgrade to post-training workflows for complex open-ended reasoning models.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Focal Reward: Balanced Reinforcement Learning under Rubric-Based Rewards](focal_reward_balanced_reinforcement_learning_under_rubric_based_rewards.md)
- [\[NeurIPS 2026\] Instructing LLMs to Negotiate using Reinforcement Learning with Verifiable Rewards](instructing_llms_to_negotiate_using_reinforcement_learning_with_verifiable_rewar.md)
- [\[NeurIPS 2026\] Advancing Entropy-Level Credit Assignment in RLVR via Proximal Entropy Policy Optimization](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/advancing_entropy-level_credit_assignment_in_rlvr_via_proximal_entropy_policy_op/)
- [\[NeurIPS 2026\] Selective Off-Policy Reference Tuning with Plan Guidance](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/selective_off-policy_reference_tuning_with_plan_guidance/)
- [\[NeurIPS 2026\] Stabilizing Knowledge, Promoting Reasoning: Dual-Token Constraints for RLVR](stabilizing_knowledge_promoting_reasoning_dual-token_constraints_for_rlvr.md)

</div>

<!-- RELATED:END -->
