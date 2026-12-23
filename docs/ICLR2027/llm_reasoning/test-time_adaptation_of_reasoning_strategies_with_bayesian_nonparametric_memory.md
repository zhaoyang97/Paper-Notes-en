---
title: >-
  [Paper Note] Test-Time Adaptation of Reasoning Strategies with Bayesian Nonparametric Memory
description: >-
  [ICLR 2027][LLM Reasoning][Test-Time Adaptation] Bayesian Cheatsheet organizes LLM reasoning behaviors with an HDP-GMM for posterior-predictive retrieval and lightweight online test-time adaptation, outperforming flat and k-means memory baselines across AIME'25, Omni-MATH, and PhysReason.
tags:
  - ICLR 2027
  - LLM Reasoning
  - Test-Time Adaptation
  - Bayesian Nonparametric Memory
  - Metacognitive Reasoning
date: 2026-12-19
content_hash: a75f3aefcff523e3
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_reasoning/test-time_adaptation_of_reasoning_strategies_with_bayesian_nonparametric_memory/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_reasoning/test-time_adaptation_of_reasoning_strategies_with_bayesian_nonparametric_memory/) for clean math rendering, diagrams, and cross-venue search.

# Test-Time Adaptation of Reasoning Strategies with Bayesian Nonparametric Memory

**Conference**: ICLR 2027  
**arXiv**: [2610.06516](https://arxiv.org/abs/2610.06516)  
**OpenReview**: [https://openreview.net/forum?id=1yBVddIkKK](https://openreview.net/forum?id=1yBVddIkKK)  
**Area**: Reasoning  
**Keywords**: test-time adaptation, Bayesian nonparametric memory, metacognitive reasoning, Hierarchical Dirichlet Process, online strategy retrieval  
**Web**: [https://en.papernotes.org/ICLR2027/llm_reasoning/test-time_adaptation_of_reasoning_strategies_with_bayesian_nonparametric_memory/](https://en.papernotes.org/ICLR2027/llm_reasoning/test-time_adaptation_of_reasoning_strategies_with_bayesian_nonparametric_memory/)  

## TL;DR
This paper introduces Bayesian Cheatsheet, a structured external memory that organizes cross-domain LLM reasoning behaviors via a Hierarchical Dirichlet Process Gaussian Mixture Model (HDP-GMM) and adapts online through additive sufficient statistics and periodic collapsed Gibbs refitting, consistently outperforming existing adaptive memory baselines on AIME'25, Omni-MATH, and PhysReason.

## Background & Motivation
Modern large language models solve complex math and physics problems through verbalized chain-of-thought (CoT) reasoning, yet they frequently waste generation budget exploring suboptimal paths. Metacognitive reasoning methods such as Reflexion and Metacognitive Reuse show that distilling reusable problem-solving lessons—referred to here as *behaviors*—into an external natural-language cheatsheet allows models to reuse proven strategies on future queries without rediscovering them from scratch. As experience accumulates, however, organizing and evolving this growing memory becomes critical to avoid context bloat and noisy retrieval.

Existing memory mechanisms struggle to maintain principled structure as they scale. Flat retrieval and text-curation systems (such as Metacognitive Reuse, Dynamic Cheatsheet, and ACE) either perform unstructured cosine-similarity lookup or rely on an LLM curator to rewrite the cheatsheet in natural language, making organization brittle as the library expands. Standard clustering approaches like $k$-means impose a fixed cluster count a priori, enforce hard assignments, decouple heuristic cluster growth from probabilistic retrieval, and cannot represent both cross-domain sharing of general strategies (such as symmetry exploitation or dimensional analysis) and domain-specific prevalence.

To enable lightweight continual adaptation without updating model weights, the authors formulate external reasoning memory as a data-driven, unbounded probabilistic mixture. **Core idea: model behavior embeddings with an HDP-GMM that shares Gaussian components across domains while maintaining domain-specific mixing weights, retrieve representative medoid behaviors via domain-conditioned posterior predictive probabilities, and adapt online at test time through novelty-gated component creation, soft sufficient-statistic updates, and periodic collapsed Gibbs refitting with KL-based merging.**

## Method

### Overall Architecture
Bayesian Cheatsheet formalizes an online test-time memory state $\Omega$ through three operations: `retrieve`, `update`, and `refit`. Offline, an LLM solves math and physics prompts, self-reflects to extract generalizable behaviors, embeds them into a PCA-reduced space, and fits an HDP-GMM alongside a lightweight query projector $f_\theta$ that maps raw problem embeddings into the behavior space. At test time, each incoming query is projected and assigned to its nearest domain to retrieve top-$k'$ component medoids into the prompt; after answering and mining a new behavior, the memory either spawns a new component or softly updates existing sufficient statistics, and periodically reorganizes every $g$ queries via a single collapsed Gibbs pass and greedy component merging.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Offline Behavior Mining<br/>Multi-domain solving & self-reflection"] --> B["HDP-GMM Cross-Domain Behavior Memory<br/>Shared Gaussian components + domain weights"]
    B --> C["Incoming Test Query x_t"]
    C --> D["Domain-Conditioned Posterior Predictive Retrieval<br/>Project query → infer domain → top-k' medoids"]
    D --> E["LLM Reasoning & Self-Reflection for New Behavior e_t"]
    E --> F["Novelty-Gated Online Soft Updates<br/>Spawn component if novel / else soft-update stats"]
    F -->|Every g queries| G["Periodic Collapsed Gibbs Refitting & Merging<br/>Rebuild stats → 1-step Gibbs → KL merge"]
    F -->|Regular step| C
    G --> C
```

### Key Designs

**1. HDP-GMM Cross-Domain Behavior Memory: nonparametric hierarchy for unbounded growth and cross-domain sharing**

Fitting a single pooled DP-GMM across domains ignores domain-specific strategy frequencies, whereas fitting isolated per-domain mixtures duplicates general strategies that transfer across fields (e.g., modular arithmetic or symmetry checks). Bayesian Cheatsheet instead uses a Hierarchical Dirichlet Process Gaussian Mixture Model (HDP-GMM) with a conjugate Normal-Inverse-Wishart (NIW) base distribution $H$. Global Gaussian atoms $(\mu_k, \Sigma_k)$ are drawn once at the top level, while each domain $d$ draws its own mixing weights $\pi_d$ over those shared atoms. Under the Chinese Restaurant Franchise (CRF) representation, domain-local groups map onto global components, combining a rich-get-richer bias within each domain with cross-domain component sharing.

Because the NIW prior is conjugate to the Gaussian likelihood, each component's posterior depends only on three globally pooled additive sufficient statistics: count $N_k$, first-moment sum $S_k^{(1)} = \sum e_i$, and second-moment sum $S_k^{(2)} = \sum e_i e_i^\top$. Integrating out the Gaussian parameters yields closed-form multivariate Student-$t$ posterior predictive densities and lets the data determine the active component count $K$ automatically (yielding 64 components for Qwen3-32B and 62 for Granite-4.2-30B).

**2. Domain-Conditioned Posterior Predictive Retrieval: probabilistic selection of diverse representative strategies**

Flat nearest-neighbor retrieval often surfaces redundant phrasings of the same tip and cannot weigh a strategy's domain prevalence against embedding fit. At inference time, a small MLP projector $f_\theta$ maps the raw query embedding into the PCA behavior space, and a nearest-centroid classifier infers the query's domain $d_x$. Retrieval then combines the domain-specific CRF mixing weight $\widehat{\pi}_{d_x, k}$ with the shared Student-$t$ predictive density $p_k(e(x))$ to compute normalized component weights:

$$
w_{d_x, k}(e(x)) = \frac{\widehat{\pi}_{d_x, k}\, p_k(e(x))}{\sum_{j=1}^{K} \widehat{\pi}_{d_x, j}\, p_j(e(x))}
$$

The system selects the top-$k'$ components (default $k'=5$) and injects each selected component's medoid behavior into the LLM prompt. Drawing one medoid per component ensures that the retrieved guidance balances relevance, domain prior, and strategic diversity.

**3. Novelty-Gated Online Soft Updates: training-free incremental adaptation to streaming queries**

After answering test query $x_t$, the model reflects on its reasoning trace to extract a new behavior with embedding $e_t$. Rather than relying on an ad hoc distance heuristic decoupled from retrieval, Bayesian Cheatsheet computes the posterior predictive probability of spawning a new component using the NIW prior predictive $p_0(e_t)$:

$$
\rho_{\mathrm{new}}(e_t) = \frac{\widehat{\pi}_{d_t, \mathrm{new}}\, p_0(e_t)}{\widehat{\pi}_{d_t, \mathrm{new}}\, p_0(e_t) + \sum_{k=1}^{K} \widehat{\pi}_{d_t, k}\, p_k(e_t)}
$$

If $\rho_{\mathrm{new}}(e_t) > \tau_{\mathrm{new}}$ (default $\tau_{\mathrm{new}} = 0.5$), a new globally shared component is created with initial sufficient statistics $(1, e_t, e_t e_t^\top)$ and a new local group. Otherwise, $e_t$ is softly folded into every existing component with $w_{d_t, k}(e_t) > 10^{-6}$ by incrementing $(\widetilde{N}_k, \widetilde{S}_k^{(1)}, \widetilde{S}_k^{(2)})$ proportionally to $w_{d_t, k}(e_t)$. To keep discrete CRF mixing weights accurate, the system also records the hard assignment $z_t = \arg\max_k w_{d_t, k}(e_t)$ and samples a local group assignment conditional on $z_t$.

**4. Periodic Collapsed Gibbs Refitting & Merging: reconciling soft-update drift with low structural churn**

Repeated soft updates over a long stream can introduce parameter drift or leave near-duplicate components unmerged. Every $g$ samples ($g=50$ on Omni-MATH and PhysReason-full; $g=10$ on AIME'25 and PhysReason-mini), the `refit` operator rebuilds exact Gaussian sufficient statistics from the stored hard assignments, runs one random-order collapsed Gibbs sweep over all accumulated behaviors with fixed domain labels, and greedily merges component pairs whose symmetric Gaussian KL-divergence falls below $\epsilon = 0.1$, refreshing group mappings, CRF weights, and medoids. To measure organizational stability across refits, the authors define assignment *churn* via maximum-overlap bipartite matching (Hungarian algorithm) between pre- and post-refit cluster labels, counting only genuine cluster reassignments rather than label permutations.

### Loss & Training
No LLM weights are fine-tuned. Offline behavior corpora are mined on-policy by each evaluated model from 20,000 NuminaMath-CoT prompts and 20,000 Camel Physics prompts: the model generates a CoT solution, reflects on reusable strategies regardless of answer correctness, and extracts `{name: description}` records with symbolic placeholders. Exact-name deduplication yields 57,955 math and 75,324 physics behaviors for Qwen3-32B, and 26,305 math and 15,839 physics behaviors for Granite-4.2-30B.

Behaviors are encoded with `granite-embedding-english-r2` and projected via per-model PCA to $D=128$. The HDP-GMM uses $\gamma=5.0$, $\alpha_d=1.0$, $\kappa_0=0.01$, $\nu_0=130$, and $\Psi_0 = 1.2\times$ the empirical covariance in PCA space, fit for 100 collapsed Gibbs steps (50 burn-in). The query projector $f_\theta$ is a two-hidden-layer MLP (`[512, 256]`, 128-dim output, 0.56M parameters) trained with MSE loss so that projected queries match both the coordinates and scale required by Student-$t$ predictive densities:

$$
\mathcal{L}(\theta) = \frac{1}{|\mathcal{T}|} \sum_{(x, b) \in \mathcal{T}} \left\| f_\theta(\mathcal{E}(x)) - \mathrm{PCA}(\mathcal{E}(b)) \right\|_2^2
$$

Training uses AdamW for 10 epochs (batch size 256, learning rate $10^{-4}$, weight decay $10^{-4}$). In the cold-start setting, no offline corpus, PCA, or $f_\theta$ is used; the memory operates directly in the 768-dim raw embedding space as a single-domain DP-GMM with $\Psi_0 = I_{768}$ and $\nu_0 = 770$.

## Key Experimental Results

### Main Results
Evaluations use Qwen3-32B and Granite-4.2-30B in thinking/reasoning mode (64k thinking-token budget, temperature 0.7, averaged over 3 seeds) on AIME'25 (30 problems), the hard subset of Omni-MATH (difficulty $\ge 7.0$, $n=916$), and the text-only subset of PhysReason ($n=226$).

Table 1 summarizes static retrieval and online test-time adaptation (TTT) results (OM = Omni-MATH, PR = PhysReason):

| Method | Condition | Qwen AIME'25 | Qwen OM | Qwen PR | Granite AIME'25 | Granite OM | Granite PR |
|--------|-----------|--------------|---------|---------|-----------------|------------|------------|
| Base model | No memory | 71.1 | 18.1 | 16.4 | 73.3 | 24.8 | 16.4 |
| Metacognitive Reuse ($k'=5$) | Static | 75.6 | 17.8 | 21.7 | 77.8 | 28.4 | 22.6 |
| BC-centroids (Ours) | Static | 74.4 | 20.5 | 24.8 | 81.1 | 29.1 | 23.9 |
| BC-PP (Ours) | Static | 77.8 | 22.3 | 27.0 | 80.0 | 31.6 | 23.9 |
| Hard $k$-means | Online + refit | 74.4 | 24.8 | 24.8 | 76.7 | 31.6 | 24.6 |
| Soft $k$-means | Online + refit | 76.7 | 23.1 | 29.1 | 77.8 | 29.8 | 27.4 |
| DC-Cu | Online curation | 75.6 | 21.8 | 24.6 | 77.8 | 28.3 | 22.4 |
| DC-RS | Online curation | 78.9 | 21.0 | 25.7 | 81.1 | 30.2 | 23.0 |
| ACE | Online curator | 78.9 | 23.2 | 26.0 | 81.1 | 29.3 | 25.1 |
| BC-TTT (Ours) | Online, no refit | 81.1 | 26.4 | 30.1 | **85.6** | **34.6** | 26.8 |
| BC-TTT (Ours) | Online + refit | **82.2** | **26.6** | **31.3** | 84.4 | 34.3 | **30.7** |

Table 2 reports cold-start memory accumulation from an empty memory ($g=50$):

| Method | Qwen OM | Qwen PR | Granite OM | Granite PR |
|--------|---------|---------|------------|------------|
| Base model (no memory) | 18.1 | 16.4 | 24.8 | 16.4 |
| DC-Cu (cold-start) | 22.5 | 15.9 | 25.5 | 15.3 |
| ACE (cold-start) | 21.0 | 17.7 | 27.9 | 16.4 |
| BC-TTT (cold-start, Ours) | **24.1** | **20.5** | **31.9** | **18.1** |

### Ablation Study
All ablations below use Qwen3-32B to isolate the effects of hierarchy, retrieval size, novelty threshold, component creation/merging, and refit interval:

| Ablation Axis | Config | AIME'25 | Omni-MATH | PhysReason | Note |
|---------------|--------|---------|-----------|------------|------|
| Hierarchy (online, no refit) | HDP-GMM (hierarchical) | **81.1** | **26.4** | **30.1** | Domain-conditioned weights help across all benchmarks |
| Hierarchy (online, no refit) | DP-GMM (pooled) | 76.7 | 24.0 | 27.3 | Drops 2.4–4.4 points without domain hierarchy |
| Retrieval size $k'$ (static BC-PP) | $k'=1$ / $3$ / $5$ | 72.2 / 76.7 / **77.8** | 19.5 / **22.5** / 22.3 | 24.8 / 25.2 / **27.0** | Even $k'=3$ beats all static baselines |
| Novelty threshold $\tau_{\mathrm{new}}$ ($g=50$) | $\tau_{\mathrm{new}}=0.1$ | – | 24.3 | – | Over-spawns 212 components ($K_{\mathrm{final}}=206$), adding retrieval noise |
| Novelty threshold $\tau_{\mathrm{new}}$ ($g=50$) | $\tau_{\mathrm{new}}=0.5$ | – | **26.6** | – | Balances novelty births (11) and refit splits (10), $K_{\mathrm{final}}=85$ |
| Novelty threshold $\tau_{\mathrm{new}}$ ($g=50$) | $\tau_{\mathrm{new}}=0.9$ | – | 26.0 | – | Zero novelty births; growth comes solely from refits ($K_{\mathrm{final}}=83$) |
| Birth & merge ($g=50$) | Threshold + KL-merge | – | **26.6** | – | Full online recipe ($K_{\mathrm{final}}=85$) |
| Birth & merge ($g=50$) | Threshold + no KL-merge | – | 25.9 | – | -0.7 points without KL merging ($K_{\mathrm{final}}=82$) |
| Birth & merge ($g=50$) | Sampling + KL-merge | – | 26.0 | – | Bernoulli birth spawns many more clusters ($K_{\mathrm{final}}=129$) |
| Refit interval $g$ | $g=0$ / $5$ / $50$ / $500$ | – | 26.4 / 24.8 / **26.6** / 25.9 | – | Aggressive refitting ($g=5$) induces stochastic over-splitting ($K=94$) |

### Key Findings
- **Domain-conditioned hierarchy is the largest structural contributor**: collapsing the HDP-GMM into a flat domain-pooled DP-GMM drops Qwen3-32B accuracy by 4.4 points on AIME'25, 2.4 on Omni-MATH, and 2.8 on PhysReason, confirming the value of domain-specific mixing weights over shared strategy atoms.
- **Bayesian online updates preserve far higher memory stability**: on PhysReason-mini (refit every 10 queries), BC-TTT exhibits only 3.98% assignment churn at the third refit, compared to 12.31% for hard $k$-means and 11.19% for soft $k$-means, with the gap widening over refit rounds.
- **Consistent gains across static, online, and cold-start regimes**: static BC-PP outperforms Metacognitive Reuse by +2.2–5.3 points on Qwen and +1.3–3.2 on Granite; online BC-TTT surpasses ACE and Dynamic Cheatsheet across every benchmark (with refitting boosting Granite on PhysReason from 26.8 to 30.7); and in cold-start mode, BC-TTT improves even on PhysReason where DC-Cu regresses below the memory-free baseline.
- **Moderate novelty thresholds and refit intervals balance growth and precision**: overly low $\tau_{\mathrm{new}}=0.1$ or frequent refitting ($g=5$) fragments the memory and hurts accuracy, whereas $\tau_{\mathrm{new}}=0.5$ and $g=50$ achieve peak accuracy while every tested $g$ still matches or beats the strongest Omni-MATH baseline (ACE at 23.2).

## Highlights & Insights
- **Principled probabilistic organization replacing brittle LLM text curation**: instead of asking an LLM to rewrite and deduplicate a growing natural-language list at every step, modeling strategy memory as an HDP-GMM unifies unbounded cluster growth, cross-domain sharing, posterior-predictive retrieval, and online updates in one statistical framework.
- **Scale-preserving query-to-behavior projection**: because Student-$t$ posterior predictive densities depend on embedding scale, training a tiny 0.56M-parameter MLP with MSE loss bridges the semantic gap between problem statements and strategy descriptions without distorting density calibration.
- **Dual-track state for cheap online updates and exact periodic reorganization**: accumulating soft responsibility-weighted sufficient statistics keeps per-query updates nearly free, while tracking hard assignments and local group counts allows periodic one-step collapsed Gibbs sweeps to correct drift cleanly. This pattern transfers directly to code-debugging playbooks, multi-domain RAG routing, and tool-use skill libraries.

## Limitations & Future Work
- **Restricted to single-turn non-agentic reasoning**: as acknowledged by the authors, experiments only evaluate ~30B-parameter models on single-turn math and physics benchmarks; multi-turn and agentic environments with iterative retrieval remain untested.
- **No principled forgetting or pruning mechanism**: over indefinitely long evaluation streams, stored behaviors and periodic refitting/medoid computation costs grow without bound, motivating future utility-aware eviction policies.
- **Dependence on unverified self-reflection and cold-start alignment**: offline and online mining extracts behaviors regardless of answer correctness, which can admit spurious strategies; additionally, cold-start evaluation lacks the learned projector $f_\theta$, leaving room for online projector adaptation or outcome-weighted behavior filtering.

## Related Work & Insights
- **vs Metacognitive Reuse (Didolkar et al., 2025)**: both mine concise natural-language behaviors via on-policy self-reflection, but Metacognitive Reuse relies on static flat cosine retrieval. Adding HDP-GMM structure and posterior-predictive selection yields +1.3–5.3 static gains on the exact same corpus and further improvements online.
- **vs Dynamic Cheatsheet (Suzgun et al., 2026) & ACE (Zhang et al., 2026b)**: DC and ACE evolve a flat text cheatsheet through LLM curation and iterative reflection; Bayesian Cheatsheet replaces pure text rewriting with statistically grounded component-level adaptation, achieving higher accuracy in both warm-start and cold-start regimes.
- **vs Parametric Test-Time Training & Self-Distillation (e.g., TTT-NN, SDFT)**: parametric methods update model weights via gradient steps, risking catastrophic forgetting and high compute overhead; Bayesian Cheatsheet keeps the LLM frozen and performs continual adaptation entirely within an interpretable nonparametric memory.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Cleanly adapts HDP-GMM Bayesian nonparametrics and online sufficient-statistic updates to LLM test-time reasoning memory with strong theoretical coherence.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Thorough static, online, cold-start, churn, and ablation evaluations across two 30B reasoning models and three hard benchmarks; latency/token-cost breakdowns and multi-turn settings would strengthen it further.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear progression from $k$-means to DP-GMM and HDP-GMM, supported by complete algorithms, hyperparameters, and qualitative component meta-labels in the appendices.
- Value: ⭐⭐⭐⭐☆ Offers a practical, training-free blueprint for structured continual test-time adaptation that can be readily reused across reasoning and retrieval systems.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Compare to Correct: Pairwise-Guided Logit Adjustment for LLM Test-Time Scaling](compare_to_correct_pairwise-guided_logit_adjustment_for_llm_test-time_scaling.md)
- [\[ACL 2025\] Rethinking the Role of Prompting Strategies in LLM Test-Time Scaling: A Perspective of Probability Theory](../../ACL2025/llm_reasoning/rethinking_the_role_of_prompting_strategies_in_llm_test-time_scaling_a_perspecti.md)
- [\[ICML 2026\] Beyond Test-Time Memory: State-Space Optimal Control for LLM Reasoning](../../ICML2026/llm_reasoning/beyond_test-time_memory_state-space_optimal_control_for_llm_reasoning.md)
- [\[ICLR 2027\] Steering Recurrent Reasoners at Inference Time with Readout Feedback](steering_recurrent_reasoners_at_inference_time_with_readout_feedback.md)
- [\[AAAI 2027\] Test-Time Calibration for Parallel Sampling in LLM Reasoning](../../AAAI2027/llm_reasoning/test-time_calibration_for_parallel_sampling_in_llm_reasoning.md)

</div>

<!-- RELATED:END -->
