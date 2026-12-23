---
title: >-
  [Paper Note] UserArena: Benchmarking Interactive User Simulation for Long-Horizon Shopping Agents
description: >-
  [ICLR 2027][Recommender Systems][User Simulation] UserArena benchmarks long-horizon interactive shopping user simulation with production A/B validation, and OPTD distills trajectory-level intent with per-token trust regions on student rollouts.
tags:
  - ICLR 2027
  - Recommender Systems
  - User Simulation
  - Agentic Recommendation
  - On-Policy Distillation
date: 2026-12-19
content_hash: c146784194bd74ea
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/recommender/userarena_benchmarking_interactive_user_simulation_for_long-horizon_shopping_age/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/recommender/userarena_benchmarking_interactive_user_simulation_for_long-horizon_shopping_age/) for clean math rendering, diagrams, and cross-venue search.

# UserArena: Benchmarking Interactive User Simulation for Long-Horizon Shopping Agents

**Conference**: ICLR 2027  
**arXiv**: [2610.30932](https://arxiv.org/abs/2610.30932)  
**OpenReview**: [https://openreview.net/forum?id=E3oxNn1S47](https://openreview.net/forum?id=E3oxNn1S47)  
**Code**: [https://github.com/RecGPT-Team/UserArena](https://github.com/RecGPT-Team/UserArena)  
**Area**: Recommender Systems  
**Keywords**: User Simulation, Agentic Recommendation, Long-Horizon Benchmark, On-Policy Trajectory Distillation, Offline A/B Validation  
**Web**: [https://en.papernotes.org/ICLR2027/recommender/userarena_benchmarking_interactive_user_simulation_for_long-horizon_shopping_age/](https://en.papernotes.org/ICLR2027/recommender/userarena_benchmarking_interactive_user_simulation_for_long-horizon_shopping_age/)  

## TL;DR
This paper introduces UserArena, a real-world e-commerce interactive benchmark with cross-session trajectories, a five-level fidelity protocol, and production A/B validation, and proposes On-Policy Trajectory Distillation (OPTD) to provide intent-guided, trust-region-regularized token-level supervision on student rollouts, achieving the strongest single/cross-session fidelity and closest reproduction of online ranking-policy effects.

## Background & Motivation

Agentic recommendation pursues shopper goals through multi-step, context-dependent decisions, making post-training and offline evaluation heavily reliant on faithful recommendation world models that combine an executable environment with a realistic user simulator. Existing resources leave two major gaps across data and evaluation. Offline datasets such as Amazon Reviews, Qilin, and RL4RS lack step-level visual interface context or a full closed-loop action space, while recent interactive shopping benchmarks such as OPeRA and USB remain limited to single sessions (averaging roughly 11-13 actions) and do not capture longitudinal preference evolution across repeated visits. On the evaluation side, next-action agreement measures isolated local choices without testing whether free-running rollouts preserve long-horizon sequential patterns or user-cohort heterogeneity, and existing benchmarks rarely verify whether offline simulator-based policy comparisons agree with controlled production A/B outcomes.

Even with real long-horizon trajectories, training faithful LLM-based user simulators faces three optimization bottlenecks. First, behavioral miscalibration causes simulated rollouts to drift away from real click, add-to-cart, and termination distributions. Second, sparse supervision in SFT or exact-match RL (such as Shop-R1 and Customer-R1) penalizes plausible alternative actions and relies on coarse response-level scalar rewards. Third, exposure bias under teacher forcing conditions training exclusively on ground-truth prefixes, leaving autoregressive inference vulnerable to compounding errors on self-generated prefixes.

To bridge both the benchmark and training gaps, the authors construct UserArena from de-identified production logs and an offline React-rendered shopping environment supporting both single-session and cross-session evaluation alongside a five-level protocol grounded in production A/B tests. **Core idea: propose On-Policy Trajectory Distillation (OPTD), which extracts leakage-free trajectory-level intent as privileged context for a frozen teacher to deliver dense per-token supervision on student-generated rollout prefixes, bounded by a per-token trust region relative to the student's observable state.**

## Method

### Overall Architecture

The work consists of two tightly coupled parts: the UserArena interactive benchmark with its five-level evaluation protocol, and the OPTD training framework for long-horizon user simulation. UserArena aligns user profiles, interaction histories, pre-rendered visual screenshots, structured text states, and 13 executable shopping actions across single- and cross-session trajectories, evaluating simulators under both Replay and Rollout modes plus offline production A/B validation. OPTD begins with an SFT warm-up checkpoint that is frozen as the teacher and used to initialize the student; at each training step, the student samples an on-policy response from a real state, the frozen teacher scores every student prefix with and without privileged trajectory-level intent, a per-token trust region interpolates the two distributions within a KL budget, and the student is updated via bounded Jensen-Shannon distillation combined with a ground-truth anchoring loss.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400, 'subGraphTitleMargin': {'top': 8, 'bottom': 16}}}}%%
flowchart TD
    A["Real E-Commerce Cross-Session Traces<br/>Profile + Visual/Text State + 13 Actions"] --> B["Interactive Environment & 5-Level Protocol<br/>Replay(L0-L1) / Rollout(L0, L2-L4) + Prod A/B"]
    A --> C["On-Policy Rollout Sampling<br/>Student generates prefix from real state"]
    A --> D["Trajectory-Level Intent Extraction<br/>LLM extracts abstract preference anchors"]
    C --> E["Per-Token Trust-Region Regularization<br/>Frozen teacher compares intent/ref via bisection"]
    D --> E
    E --> F["Joint Distillation & Grounding Loss<br/>Dense JSD Distillation + GT Teacher-Forcing"]
    F --> G["High-Fidelity Long-Horizon Simulator<br/>No privileged intent at inference"]
```

### Key Designs

**1. Interactive Environment & 5-Level Protocol: Full-spectrum fidelity validation from syntax to production A/B effects**

To overcome the lack of visual grounding, cross-session horizons, and real-world policy validation in prior benchmarks, UserArena compiles 11,010 users, 64,729 sessions, 577,670 actions, and 566,102 items from a major Asian e-commerce platform, reconstructing two-column recommendation feeds and item-detail pages in an offline React environment over 13 complete shopping actions (feed scrolling, item clicks, detail-page scrolling, review inspection, returning to feed, add-to-cart, purchase, and session termination). Scrolling dynamically crops the viewport from pre-rendered feeds, and clicking any exposed item—even one skipped by the real user—opens its interactive detail page. For long-horizon testing, 59,378 chronologically ordered sessions from 5,768 users are linked into cross-session trajectories averaging 10.29 sessions and 86.36 actions per user, with 57.8% of adjacent sessions revisiting a prior product category.

Evaluation separates Replay (predicting one next action from each logged state without error accumulation) and Rollout (closed-loop interaction until session end) across five progressive levels. L0 (Environment Compliance) reports valid-action rates under Replay (RVA) and Rollout (OVA). L1 (Local Behavioral Fidelity) computes action-type Macro-F1 and non-scroll exact target Accuracy (Acc.) under Replay. L2 (Sequential Behavioral Fidelity) measures item-page first-decision distribution divergence (DM-JSD) and mean session-length error (TE) under Rollout. L3 (Personalized Population Fidelity, PF) groups users by pre-session activity, purchase propensity, and category breadth, then compares real and simulated cohorts across eight behavioral signature blocks (session length, action distribution, information depth, item-page entry/return, conversion, category, and price) so simulators must capture cohort heterogeneity rather than only population averages. L4 (Outcome Fidelity) tracks count-based $\Delta\text{CTR}$, $\Delta\text{ACR}$, and terminal-outcome divergence (T-JSD), complemented by offline validation of a controlled production A/B ranking-policy pair using the simulated-to-online $\Delta\text{PV-CTR}$ effect ratio and its absolute error from 1.

**2. On-Policy Rollout Sampling: Training on student-generated prefixes to mitigate exposure bias**

Standard SFT relies on teacher forcing over recorded prefixes, so minor deviations in rationale phrasing or formatting at inference time push the model into unseen prefixes and cause compounding errors. OPTD treats the trainable user simulator as a student policy $\pi_\theta(y \mid x)$ and, for each real state $x_t$ drawn from the training logs, performs a one-step rollout by sampling a full response—a concise first-person rationale followed by one structured action—from the current policy: $y_t = (y_{t,1}, \dots, y_{t,|y_t|}) \sim \pi_\theta(\cdot \mid x_t)$. The frozen teacher then scores every position conditioned on the student's own prefix $y_{t,<k}$, directly aligning training supervision with autoregressive inference.

**3. Trajectory-Level Intent Extraction: Injecting session-wide coherence via privileged abstract anchors**

Current-state observations alone often under-specify a shopper's underlying comparison criteria and persistence across steps, yet exposing future pages or actions to the student would leak unavailable test-time information. OPTD applies an LLM extractor (Qwen3.5-397B) to each complete training trajectory $\tau_u$ to produce a structured trajectory-level intent $z_u = E(\tau_u)$ composed of typed anchors covering preferences, concerns, information needs, comparison criteria, and conditional decision tendencies. Strict validation rules exclude concrete actions, product identifiers, exact prices, terminal outcomes, future page content, and supporting step indices. During training, $z_u$ is appended only to the frozen SFT teacher to form the intent-conditioned distribution $q^{\text{int}}_{t,k}(v) = P_\phi(v \mid x_t, z_u, y_{t,<k})$, while the student never observes $z_u$ or future states at either training or inference.

**4. Per-Token Trust-Region Regularization: Bounding privileged intent guidance within an observable KL budget**

When privileged intent shifts the teacher's token distribution too far from what is inferable from the current state $x_t$, forcing the student to match it can induce uncalibrated guesses. OPTD therefore queries the exact same frozen teacher without $z_u$ on the same state and student prefix to obtain an unconditioned reference $q^{\text{ref}}_{t,k}(v) = P_\phi(v \mid x_t, y_{t,<k})$, and constructs a log-space geometric interpolation:

$$
q^{(\lambda)}_{t,k}(v) = \mathrm{softmax}\!\Big(\log q^{\text{ref}}_{t,k}(v) + \lambda\big(\log q^{\text{int}}_{t,k}(v) - \log q^{\text{ref}}_{t,k}(v)\big)\Big)
$$

Because $D_{\mathrm{KL}}\big(q^{(\lambda)}_{t,k}\,\|\,q^{\text{ref}}_{t,k}\big)$ is nondecreasing in $\lambda \in [0, \lambda_{\max}]$, OPTD runs eight iterations of bisection at every token to find the largest feasible coefficient $\lambda_{t,k} = \max\{\lambda \in [0, \lambda_{\max}] : D_{\mathrm{KL}}(q^{(\lambda)}_{t,k} \| q^{\text{ref}}_{t,k}) \le \epsilon\}$, replacing the raw intent target with $q^{(\lambda_{t,k})}_{t,k}$. This retains full intent guidance whenever it agrees with observable evidence while automatically pulling the target back toward the observable reference when privileged context would otherwise over-constrain the student.

**5. Joint Distillation & Grounding Loss: Combining dense distributional matching with step-level anchoring**

Exact-match rewards penalize behaviorally valid alternatives, whereas pure on-policy distillation can gradually drift from the recorded response contract. OPTD combines a dense distillation loss and a ground-truth anchoring loss on the same sampled states:

$$
\mathcal{L} = \mathcal{L}_{\mathrm{dist}} + \gamma\,\mathcal{L}_{\mathrm{GT}}
$$

The distillation term $\mathcal{L}_{\mathrm{dist}}$ minimizes the generalized Jensen-Shannon divergence $\mathrm{JSD}_\beta(q_{t,k} \| p_{t,k})$ between the regularized teacher target and the student distribution across all generated tokens (with $\beta = 0.5$ yielding the bounded standard JSD to prevent exploding per-token gradients). The grounding term $\mathcal{L}_{\mathrm{GT}}$ applies standard teacher-forced negative log-likelihood on the recorded human response with weight $\gamma = 0.1$, anchoring rationale style, action formatting, and termination behavior.

### Loss & Training

All main-comparison baselines and OPTD share Qwen3.5-2B (32k max context, GUI screenshots capped at 200,704 pixels) to eliminate model-scale confounding. Qwen3.5-397B synthesizes concise first-person rationales for logged actions to form uniform SFT targets; OPTD warms up with SFT, freezes that checkpoint as the teacher, and initializes the student from it using ROLL, vLLM (on-policy generation), and Megatron-Core (BF16 distributed optimization). Key hyperparameters include Adam with zero weight decay, linear warmup/decay, peak learning rate $2 \times 10^{-5}$ (⚠️ Appendix B.3 text parses as `2\times 10` with a dropped exponent; refer to the original PDF), $\beta = 0.5$, $\gamma = 0.1$, $\lambda_{\max} = 1$, and trust-region budget $\epsilon = 0.02$ (8 bisection steps, interval width $\le 1/256$). Replay uses greedy decoding, while Rollout samples with temperature 1.0, top-p 0.95, 512 max tokens per step, and trajectory caps of 31 actions (single-session) and 42 actions (cross-session).

## Key Experimental Results

### Main Results

All methods use Qwen3.5-2B across text-based (RecAgent, Agent4Rec, SimUSER, Shop-R1, Customer-R1, AlignUSER) and GUI-based (A/B Agent, STA) simulators. Key L0-L4 results across single-session and cross-session settings are summarized below:

| Setting | Method | Modality | RVA ↑ | OVA ↑ | F1 ↑ | Acc. ↑ | DM-JSD ↓ | TE ↓ | PF ↑ | ΔCTR ↓ | ΔACR ↓ | T-JSD ↓ |
|---------|--------|----------|-------|-------|------|--------|----------|------|------|--------|--------|---------|
| Single-session | Customer-R1 | Text | 0.9673 | 0.9866 | 0.4108 | 0.3114 | 0.1954 | 2.86 | 0.7382 | 0.0227 | 0.3997 | 0.2810 |
| Single-session | AlignUSER | Text | 0.9902 | 0.9987 | 0.3276 | 0.2504 | 0.1973 | 6.47 | 0.6424 | 0.1049 | 0.3739 | 0.3191 |
| Single-session | A/B Agent | GUI | 0.4113 | 0.6302 | 0.1017 | 0.0157 | 0.6699 | 9.68 | 0.6459 | 0.0291 | 0.2039 | 0.8205 |
| Single-session | STA | GUI | 0.9856 | 0.9768 | 0.4030 | 0.2899 | 0.0245 | 1.77 | 0.7958 | 0.1080 | 0.1880 | 0.1519 |
| Single-session | **OPTD (Ours)** | GUI | 0.9773 | 0.9712 | **0.4178** | **0.3204** | **0.0156** | **1.72** | **0.8692** | **0.0026** | **0.0430** | **0.0387** |
| Cross-session | Shop-R1 | Text | 0.9476 | 0.9920 | 0.3533 | 0.1975 | 0.1310 | 1.35 | 0.8739 | 0.0905 | 0.3514 | 0.0941 |
| Cross-session | Customer-R1 | Text | 0.9531 | 0.9871 | 0.3415 | 0.1902 | 0.0574 | 1.91 | 0.8628 | 0.0407 | 0.1515 | 0.0244 |
| Cross-session | AlignUSER | Text | 0.9545 | 0.9864 | 0.3172 | 0.1933 | 0.0370 | 2.11 | 0.8732 | 0.0485 | 0.1461 | 0.0099 |
| Cross-session | STA | GUI | 0.9563 | 0.9830 | **0.3556** | 0.2919 | 0.0465 | 0.81 | 0.8911 | **0.0099** | 0.1577 | 0.0173 |
| Cross-session | **OPTD (Ours)** | GUI | 0.9578 | 0.9792 | 0.3456 | **0.2969** | **0.0284** | **0.72** | **0.8929** | 0.0357 | **0.1399** | **0.0077** |

### Ablation Study

In production A/B validation, a fixed pool of 10,000 users is split evenly across the same control and treatment ranking policies to measure how closely each simulator reproduces the online $\Delta\text{PV-CTR}$:

| Simulator | ΔPV-CTR Ratio (closer to 1× is better) | Effect Error ↓ | Note |
|-----------|----------------------------------------|----------------|------|
| Qwen3.5-2B (untuned) | 0.004× | 0.996 | Nearly insensitive to ranking-policy changes |
| AlignUSER | 0.020× | 0.980 | Severely attenuates online policy difference |
| Shop-R1 | 0.162× | 0.838 | Text RL simulator still strongly underestimates effect |
| Customer-R1 | 0.191× | 0.809 | Adding user profile helps slightly but remains attenuated |
| STA | 0.297× | 0.703 | Strongest GUI RL baseline, still 70.3% off |
| GPT-6-Sol (general LLM) | 1.576× | 0.576 | Uncalibrated general model overestimates policy gain |
| GPT-6-Luna (general LLM) | 2.154× | 1.154 | Strong general capacity yet heavily overshoots online response |
| **OPTD (Ours)** | **0.713×** | **0.287** | Closest to production effect; 50.2% lower error than runner-up |

Component ablations (Figure 3a; relative performance trends reported in text):

| Config | Core Finding |
|--------|--------------|
| w/o SFT | Largest degradation across all four fidelity levels; warm-up is essential for instruction following and valid action generation |
| w/o on-policy | Replacing student rollouts with logged prefixes hurts performance, confirming the value of mitigating exposure bias |
| w/o intent | Removing trajectory-level intent from the teacher reduces long-horizon behavioral fidelity |
| w/o trust region | Dropping the per-token KL budget degrades fidelity, showing that bounding privileged shift prevents overfitting |
| w/o grounding | Zeroing the ground-truth NLL weight hurts selected metrics, confirming step-level format and action anchoring helps |

### Key Findings
- **Consistent leadership across fidelity levels and horizons**: OPTD ranks first on all 8 single-session L1-L4 metrics and leads 5 of 8 (with 2 second-place finishes) in cross-session evaluation, standing out on single-session outcomes ($\Delta\text{CTR}=0.0026$, $\Delta\text{ACR}=0.0430$, T-JSD$=0.0387$) and cross-session sequential/cohort fidelity (DM-JSD$=0.0284$, TE$=0.72$, PF$=0.8929$).
- **General-purpose model scale does not guarantee behavioral calibration**: In production A/B validation, GPT-6-Sol (1.576×) and GPT-6-Luna (2.154×) markedly overestimate ranking-policy effects while task-specific baselines severely underestimate them (0.020×-0.297×), demonstrating that behavioral calibration cannot be replaced by raw foundation-model capacity alone.
- **Superior human-likeness without inference latency overhead**: In a source-blinded Turing-style evaluation over 200 trajectory pairs (3 annotators, Fleiss' $\kappa=0.528$), OPTD achieves the lowest Human win rate (38.7%) and highest Model win rate (26.3%) among Customer-R1, STA, and A/B Agent; step-wise efficiency profiling further shows OPTD uses fewer total tokens than STA with closely matched per-step latency.

## Highlights & Insights
- **End-to-end world-model validation grounded in production A/B tests**: Rather than stopping at local next-action accuracy or synthetic environments, UserArena connects syntax compliance, local decisions, sequential transitions, cohort personalization, terminal outcomes, and real production ranking A/B effects in one unified protocol.
- **Privileged-intent on-policy distillation with per-token trust regions**: Querying the same frozen SFT teacher with and without hindsight trajectory intent and bounding their log-space interpolation via per-token KL bisection safely transfers long-horizon behavioral structure into a student that only sees current states at test time.
- **Broad transferability beyond e-commerce**: The recipe of extracting leakage-free trajectory anchors, applying dual-query teacher trust-region interpolation, and minimizing bounded JSD on student-generated prefixes generalizes naturally to multi-turn dialogue user simulators, GUI agent imitation learning, and other partially observable sequential decision problems.

## Limitations & Future Work
- **Remaining 28.7% gap to production A/B magnitude**: Although OPTD is the closest simulator to production outcomes (0.713×), it still underestimates the true policy effect by 28.7%, and validation currently covers only one ranking-policy pair and PV-CTR rather than multi-objective business metrics (e.g., GMV or long-term retention) or multi-policy ranking agreement.
- **One-step on-policy sampling and category skew**: OPTD samples one-step responses from real states rather than multi-step closed-loop environment rollouts during training, leaving multi-step state-distribution shift partially unaddressed; additionally, apparel accounts for 54.90% of clicked items, so generalization to sparse long-tail categories merits deeper study.
- **Offline pre-rendered environment and heavy preprocessing models**: Reconstructing pages from pre-rendered feeds limits evaluation of dynamically generated UI layouts or live textual recommendations, while intent extraction and rationale synthesis depend on Qwen3.5-397B; lighter intent representations and adaptive cross-session preference updates remain promising directions.

## Related Work & Insights
- **vs OPeRA / USB**: Both provide real visual shopping traces and full action spaces, but only within single sessions (11-13 actions on average) and without production A/B validation; UserArena scales to cross-session trajectories (10.29 sessions, 86.36 actions) and adds cohort personalization (L3) plus online A/B calibration.
- **vs Shop-R1 / Customer-R1 / STA**: These RL-based simulators optimize shopping agents with exact-match or sparse response-level scalar rewards; OPTD replaces sparse rewards with dense per-token JSD distillation on student prefixes guided by trust-region-bounded trajectory intent, achieving stronger cross-level fidelity and online effect alignment.
- **vs RecAgent / Agent4Rec / AlignUSER**: Text- and memory-centric LLM simulators rely on prompting, reflection memories, or counterfactual augmentation, which suffer from weaker visual grounding and severely attenuated sensitivity to production ranking-policy changes.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Fills a major gap in cross-session visual user simulation and production A/B validation, while OPTD cleanly combines privileged trajectory intent with per-token trust-region on-policy distillation.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive single/cross-session five-level benchmarks, real production A/B validation, five component ablations, blinded Turing human evaluation, and step-wise efficiency analysis.
- Writing Quality: ⭐⭐⭐⭐☆ Well-structured with clear metric definitions and implementation details; a few minor text-extraction artifacts in appendix formulas and the learning-rate exponent should be verified against the original PDF.
- Value: ⭐⭐⭐⭐⭐ High practical and research value for recommendation world models, offline policy evaluation, and long-horizon behavioral simulator post-training.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ACL 2026\] From Recall to Forgetting: Benchmarking Long-Term Memory for Personalized Agents](../../ACL2026/recommender/from_recall_to_forgetting_benchmarking_long-term_memory_for_personalized_agents.md)
- [\[ICLR 2026\] ProPerSim: Developing Proactive and Personalized AI Assistants through User-Assistant Simulation](../../ICLR2026/recommender/propersim_developing_proactive_and_personalized_ai_assistants_through_user-assis.md)
- [\[ACL 2026\] HORIZON: A Benchmark for in-the-wild User Behaviour Modeling](../../ACL2026/recommender/horizon_a_benchmark_for_in-the-wild_user_behaviour_modeling.md)
- [\[NeurIPS 2025\] Wide-Horizon Thinking and Simulation-Based Evaluation for Real-World LLM Planning with Multifaceted Constraints](../../NeurIPS2025/recommender/wide-horizon_thinking_and_simulation-based_evaluation_for_real-world_llm_plannin.md)
- [\[ICLR 2026\] In Agents We Trust, but Who Do Agents Trust? Latent Source Preferences Steer LLM Generations](../../ICLR2026/recommender/in_agents_we_trust_but_who_do_agents_trust_latent_source_preferences_steer_llm_g.md)

</div>

<!-- RELATED:END -->
