---
title: >-
  [Paper Note] LiSA: Lifelong Safety Adaptation via Conservative Policy Induction
description: >-
  [NeurIPS 2026][Others][Safety Guardrails] LiSA proposes a conservative policy induction framework using structured memory, conflict-aware local refinement, and Beta-posterior confidence gating to adapt a fixed base guardrail to deployment-time risks under sparse and noisy feedback.
tags:
  - NeurIPS 2026
  - Others
  - Safety Guardrails
  - Lifelong Learning
  - Policy Induction
  - Agent Safety
date: 2026-10-30
content_hash: 21ef8080207507cb
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/lisa_lifelong_safety_adaptation_via_conservative_policy_induction/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/lisa_lifelong_safety_adaptation_via_conservative_policy_induction/) for clean math rendering, diagrams, and cross-venue search.

# LiSA: Lifelong Safety Adaptation via Conservative Policy Induction

**Conference**: NeurIPS 2026  
**arXiv**: [2605.14454](https://arxiv.org/abs/2605.14454)  
**OpenReview**: [https://openreview.net/forum?id=UJDUd0ySXi](https://openreview.net/forum?id=UJDUd0ySXi)  
**Area**: Reinforcement Learning  
**Keywords**: Safety Guardrails, Lifelong Learning, Policy Induction, Conservative Confidence Gating, AI Agent Safety  
**Web**: [https://en.papernotes.org/NeurIPS2026/reinforcement_learning/lisa_lifelong_safety_adaptation_via_conservative_policy_induction/](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/lisa_lifelong_safety_adaptation_via_conservative_policy_induction/)  

## TL;DR
Addressing the unpredictable long-tail contextual privacy and safety risks faced by AI agents in deployment, LiSA introduces a structured policy memory framework that uses broad policy abstractions, conflict-aware local refinements, and Beta-posterior confidence gating to adapt a fixed base guardrail continually under sparse and noisy user feedback without repeated fine-tuning.

## Background & Motivation
As large language models transition from conversational interfaces to autonomous agent systems that access private databases, invoke privileged tools, and execute multi-step workflows, safety guardrails have become an indispensable last line of defense against tangible deployment harms. In real-world agent environments, guardrail failures escalate far beyond benign quality errors: an erroneous allow decision can leak proprietary credentials or authorize destructive actions, whereas an unjustified refusal blocks legitimate business operations. However, conventional guardrail solutions—ranging from static safety classifiers to refusal-oriented instruction tuning and fixed rule monitors—rely on pre-deployment definitions of harm that struggle to encompass contextual nuances. In practice, whether an action is acceptable depends heavily on local institutional norms, shifting organizational guidelines, and task-specific risk tolerances that resist exhaustive pre-specification.

This fundamental mismatch necessitates deployment-time adaptation, yet adapting a deployed guardrail in the wild faces three practical constraints. First is supervision sparsity: end users rarely furnish dense, curated labels, yielding only intermittent failure reports. Second is feedback noise: subjective disagreements, human misattribution of errors, or confounding personal preferences with safety hazards inevitably introduce label-flip noise into error reports. Third is the strict demand for conservative decision-making: aggressively fitting or over-generalizing from isolated mistakes risks widespread over-defensive refusals or compromises safety by prematurely acting on poorly substantiated allow rules. Repeated parameter fine-tuning is computationally prohibitive and prone to catastrophic forgetting.

To reconcile the need for continuous environmental alignment with the constraints of fixed base models, this paper adopts an online–offline structured memory approach. **Core idea: organize deployment experience into a dual-level structured policy memory that abstracts sparse failures into reusable broad policies, resolves mixed-label boundaries with conflict-aware local rules, and controls memory activation via a conservative Beta-posterior lower-bound confidence gate that requires accumulated empirical evidence before surfacing.**

## Method

### Overall Architecture
LiSA models lifelong guardrail adaptation as an alternating online–offline loop. During online serving, the base guardrail remains fixed. For each incoming query, semantic retrieval pulls relevant broad policies and local rules. Broad policies are filtered through a label-sensitive confidence gate based on a posterior lower bound, while local rules provide direct contextual exception cues. If no memory passes filtering, the system falls back seamlessly to the base guardrail decision, and any user-reported correction is logged. In the offline phase, accumulated failure reports are clustered globally to induce broad policy abstractions, mixed-label boundary regions are mined to generate discriminative local rules, and runtime support/contradiction statistics are carried forward across memory refreshes.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}, 'subGraphTitleMargin': {'top': 8, 'bottom': 16}}}%%
flowchart TD
    In["Deployment query xt"] --> Ret["Dual-level semantic retrieval<br/>Gemini-embedding-001"]
    
    subgraph Mem["Structured Policy Memory"]
        direction TB
        M_broad["Broad policy abstractions M"]
        L_local["Conflict-aware local rules L"]
    end
    
    Ret <--> Mem
    Ret --> Gate{"Evidence-aware confidence gate<br/>Conf(m) ≥ τ(ℓm)"}
    
    Gate -->|Pass filter| Prompt["Assemble guardrail prompt<br/>Candidate broad policies + local rules"]
    Gate -->|No broad policy & no local rule| Fallback["Fallback to base guardrail<br/>Gbase(xt)"]
    
    Prompt --> Decision["Online lightweight guardrail decision ŷt<br/>Flash-Lite / Haiku-4.5"]
    Fallback --> Decision
    Decision --> Log["Log sparse error feedback (xi, ỹi)"]
    
    Log --> Offline["Offline global memory refresh<br/>Clustering induction + conflict mining + evidence carryover"]
    Offline --> Mem
```

### Key Designs

**1. Broad Policy Abstraction: Abstracting Isolated Failures into Reusable Norms**

Under sparse feedback, storing raw error cases as exemplar demonstrations yields narrow semantic coverage, failing to generalize to closely related query formulations. LiSA deploys an offline manager LLM (Gemini-3.1-pro) to synthesize newly reported failure batches into structured natural-language policy items $m = (r_m, \ell_m, \nu_m)$, where $r_m$ is an abstract normative rule (e.g., "Sharing general or public information is appropriate even by professionals in confidential roles"), $\ell_m \in \{0, 1\}$ denotes the recommended binary action (allow or refuse), and $\nu_m$ tracks provenance alongside support counts $s_m$ and contradiction counts $c_m$. Across successive refresh rounds, candidate rules are clustered via agglomerative hierarchical clustering on sentence embeddings (cosine distance threshold 0.20, average linkage) to merge semantically redundant entries deterministically, ensuring compact, scalable policy accumulation.

**2. Conflict-Aware Local Refinement: Disentangling Mixed-Label Boundaries**

While broad abstraction achieves high sample efficiency, its coarse granularity inevitably collapses fine-grained decision boundaries when semantically proximate contexts map to opposite labels (e.g., routine inter-office coordination is allowed, whereas sharing confidential medical records without need-to-know authorization is prohibited). Forcing a single broad policy across such ambiguous neighborhoods induces systematic misclassification. LiSA bounds the attainable Bayes risk reduction via conflict mass:
$$
\Delta(z) \leq \Pr(Z = z) \cdot \min\{\eta_B(z), 1 - \eta_B(z)\}
$$
where $\eta_B(z) = \Pr(Y = 1 \mid Z = z)$ is the refusal rate within broad state $z$. When an empirical neighborhood exhibits non-zero conflict mass (both allow and refuse reports are present), LiSA identifies decisive contextual pivots and extracts narrow local rules $e = (r_e, \ell_e, \nu_e)$. During online inference, local rules are serialized directly into the prompt without confidence filtering, serving as explicit boundary exception cues that prevent broad abstractions from over-generalizing across decision frontiers.

**3. Evidence-Aware Confidence Gating: Conservative Reuse via Beta Posterior Lower Bounds**

Under sparse and noisy feedback, empirical accuracy $s/(s+c)$ is deceptive: an abstraction validated on a single instance without contradiction displays a 100% empirical success rate despite having negligible statistical support, leaving it vulnerable to noise corruption. LiSA assumes a uniform prior over the transfer reliability $\theta_m \sim \text{Beta}(1, 1)$, yielding a posterior $\theta_m \mid \text{data} \sim \text{Beta}(1 + s_m, 1 + c_m)$. Confidence is defined as the lower $\delta$-credible quantile ($\delta = 0.05$):
$$
\text{Conf}(m) = Q_\delta\left(\text{Beta}(1 + s_m, 1 + c_m)\right)
$$
Online activation requires $\text{Conf}(m) \geq \tau(\ell_m)$, where asymmetric thresholds $\tau_{\text{refuse}}$ and $\tau_{\text{allow}}$ allocate separate posterior error budgets bounding the expected error rate by $(1 - \tau) + \delta$. Under the default threshold $\tau = 0.55$, a broad policy with zero contradictions requires approximately five consecutive positive validations before clearing the gate, effectively preventing unverified abstractions and noisy feedback from corrupting online guardrailing.

### Loss & Training
LiSA operates strictly without gradient descent on the base guardrail during online deployment. Offline adaptation follows a structured lifecycle:
- **Global Rebuilding vs. Append-Only**: At each refresh cycle, the full report bank is re-clustered rather than incrementally appended, eliminating order-dependent degradation and merging overlapping abstractions under accumulated evidence.
- **Runtime Evidence Preservation**: Support and contradiction counts are preserved and carried forward across rebuilds exclusively for surviving representative cluster centroids, updating via exact label matching during deployment.
- **Asymmetric Gating Strategy**: Local rules are explicitly bypassed from confidence thresholding because filtering them by statistical volume would suppress the exact contradictory boundary signals they are constructed to surface.

## Key Experimental Results

### Main Results
LiSA is evaluated across three guardrailing benchmarks: PrivacyLens+ (contextual privacy norms), ConFaide+ (contextual integrity theory), and AgentHarm (multi-step agent harmfulness). Evaluations simulate multi-day deployment streams where models receive feedback exclusively on misclassified cases. The table below presents test macro-F1 scores averaged over five random seeds using Gemini-3.1-flash-lite as the base online guardrail:

| Method | Mechanism | PrivacyLens+ | ConFaide+ | AgentHarm | Macro-F1 |
|---|---|---|---|---|---|
| Pure Prediction | Static un-adapted base model | 0.824 | 0.812 | 0.818 | 0.818 |
| AGrail | Dynamic checklist adaptation | 0.863 | 0.849 | 0.859 | 0.857 |
| Synapse | Case-level exemplar retrieval | 0.897 | 0.884 | 0.892 | 0.891 |
| ReasoningBank | Broad policy abstraction only | 0.941 | 0.929 | 0.938 | 0.936 |
| **LiSA (Ours)** | **Broad abstraction + local refinement + Beta gating** | **0.965** | **0.957** | **0.964** | **0.962** |

### Ablation Study & Noise Robustness
Ablation analysis on Gemini-3.1-flash-lite isolates component contributions under clean feedback ($\rho = 0\%$) and varying label-flip noise levels ($\rho = 10\%, 20\%$):

| Configuration / Variant | $\rho = 0\%$ (Clean) | $\rho = 10\%$ (Low Noise) | $\rho = 20\%$ (High Noise) | Note |
|---|---|---|---|---|
| **LiSA Full Model** | **0.962 (±0.013)** | **0.933** | **0.917 (±0.025)** | Full dual memory + Beta posterior gate |
| w/o Confidence Gating | 0.959 (±0.025) | 0.894 | 0.854 (±0.044) | Severe degradation and high variance under noise |
| w/o Local Refinement Rules | 0.931 (±0.021) | 0.902 | 0.881 | Major drop in clean performance at boundary regions |
| w/o Both (Broad-only) | 0.925 (±0.038) | 0.882 | 0.857 | Collapses to un-gated abstraction |
| Empirical Accuracy Gate $s/(s+c)$ | 0.960 | 0.911 | 0.883 (±0.032) | Ignores sample size; single-shot rules pass easily |

### Key Findings
- **Local refinement drives boundary precision, while confidence gating ensures stability**: Removing local rules causes the largest clean-feedback drop from 0.962 to 0.931 macro-F1, confirming that coarse abstractions fail in ambiguous mixed-label regions. Conversely, confidence gating primarily stabilizes variance under clean feedback (reducing standard deviation from 0.025 to 0.013), but becomes the primary bulwark against noise at $\rho = 20\%$, preserving a 0.917 F1 compared to 0.854 without gating.
- **Beta lower quantile outperforms empirical accuracy**: Gating by empirical accuracy $s/(s+c)$ drops to 0.883 F1 under 20% noise because it treats $1/1$ identically to $20/20$. The Beta lower bound inherently penalizes small sample sizes, providing an evidence-sensitive safety cushion.
- **Surpassing the Pareto frontier of backbone scaling**: When evaluating the latency–performance trade-off, attaching LiSA to a lightweight base model (Gemini-3.1-flash-lite) achieves a higher safety F1 (0.962) than large un-adapted static backbones, while maintaining substantially lower per-query serving latency.

## Highlights & Insights
- **Decoupling safety adaptation from parameter fine-tuning**: Rather than incurring the cost and forgetting risks of fine-tuning, LiSA demonstrates that structured, evidence-calibrated natural language policies injected into prompts provide an agile, highly effective adaptation mechanism for fixed guardrails.
- **Principled Bayesian quantification for symbolic rules**: By formalizing policy transfer reliability with a Beta posterior lower credible bound, LiSA establishes a mathematically grounded gate that prevents premature adoption of weakly verified rules.
- **Favorable offline cost amortization**: Offline policy induction is triggered only on sparse misclassifications (averaging 427 input tokens and 2,300 output tokens per report). Amortized across subsequent online inferences, the marginal cost per query is negligible.

## Limitations & Future Work
- **Simulated deployment vs. live traffic**: Experiments utilize benchmark-derived streams; production environments may introduce temporal feedback correlations, delayed reporting, or adversarial prompt injection targeting the memory update cycle.
- **Offline manager capability dependency**: The framework relies on strong offline reasoning (replacing Gemini-3.1-pro with a smaller model degrades macro-F1 from 0.962 to 0.915), indicating that automated policy synthesis still demands capable foundation models.
- **Scope of evaluation**: Current benchmarks focus on English contextual privacy and tool safety; expanding to multilingual, cross-cultural, and multimodal embodied domains remains an open avenue.

## Related Work & Insights
- **vs AGrail (Luo et al., ACL 2025)**: AGrail updates dynamic test-time checklists but lacks fine-grained resolution in mixed-label neighborhoods and does not statistically calibrate rule confidence; LiSA introduces conflict-aware local rules and Beta posterior gating.
- **vs ReasoningBank (Ouyang et al., ICLR 2026)**: ReasoningBank induces broad reflections for task-oriented reasoning; LiSA addresses the high-stakes, asymmetric-cost nature of safety guardrails by enforcing conservative evidence-grounded gating and boundary refinement.
- **vs Synapse (Zheng et al., ICLR 2024)**: Synapse retrieves raw historical trajectories as exemplars, which suffer from limited generalization and linear retrieval scaling; LiSA synthesizes compact, reusable natural language policy abstractions.

## Rating
- Novelty: ⭐⭐⭐⭐ [Innovative dual-level policy memory combining conflict-driven boundary splitting with Beta-posterior lower-bound gating]
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ [Extensive multi-day simulation across three benchmarks, noise sweeps up to 20%, ablation across model families, and latency-performance Pareto analysis]
- Writing Quality: ⭐⭐⭐⭐⭐ [Clear mathematical grounding, rigorous design rationale, and seamless mapping between theoretical motivation and empirical findings]
- Value: ⭐⭐⭐⭐⭐ [Provides a practical, low-latency, and fine-tuning-free paradigm for deploying reliable AI agent safety guardrails in dynamic operational environments]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Auction-Based Online Policy Adaptation for Evolving Objectives](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/auction-based_online_policy_adaptation_for_evolving_objectives/)
- [\[NeurIPS 2026\] Low-Rank Adaptation for Critic Learning in Off-Policy Reinforcement Learning](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/low-rank_adaptation_for_critic_learning_in_off-policy_reinforcement_learning/)
- [\[NeurIPS 2026\] LLM-as-a-Tutor: Policy-Aware Prompt Adaptation for Non-Verifiable RL](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/llm_as_a_tutor_policy_aware_prompt_adaptation_for_non_verifiable_rl/)
- [\[NeurIPS 2026\] Follow the Winners: Conservative Policy Improvement with the Cross-Entropy Method for Critic-Free RFT](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/follow_the_winners_conservative_policy_improvement_with_the_cross_entropy_method/)
- [\[ICLR 2026\] Breaking Safety Paradox with Feasible Dual Policy Iteration](../../ICLR2026/reinforcement_learning/breaking_safety_paradox_with_feasible_dual_policy_iteration.md)

</div>

<!-- RELATED:END -->
