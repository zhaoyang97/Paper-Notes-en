---
title: >-
  [Paper Note] When Updating Stops Being Learning: Rethinking LLM Self-Evolution via learnable information gain
description: >-
  [ICLR 2027][LLM Reasoning][LLM Self-Evolution] Proposes learnable information gain estimated via a small proxy LM and ATRI to reweight novel samples and halt self-evolution before degeneration, achieving 58.94 Math AVG on Qwen3-8B-Base.
tags:
  - ICLR 2027
  - LLM Reasoning
  - LLM Self-Evolution
  - Learnable Information Gain
  - GRPO
date: 2026-12-19
content_hash: 87c53f5a0ceb2103
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_reasoning/when_updating_stops_being_learning_rethinking_llm_self-evolution_via_learnable_i/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_reasoning/when_updating_stops_being_learning_rethinking_llm_self-evolution_via_learnable_i/) for clean math rendering, diagrams, and cross-venue search.

# When Updating Stops Being Learning: Rethinking LLM Self-Evolution via learnable information gain

**Conference**: ICLR 2027  
**arXiv**: [2609.36535](https://arxiv.org/abs/2609.36535)  
**OpenReview**: [https://openreview.net/forum?id=evM0uA9W71](https://openreview.net/forum?id=evM0uA9W71)  
**Area**: Reasoning  
**Keywords**: LLM Self-Evolution, Learnable Information Gain, Self-Evolution Degeneration, Proxy Language Model, GRPO  
**Web**: [https://en.papernotes.org/ICLR2027/llm_reasoning/when_updating_stops_being_learning_rethinking_llm_self-evolution_via_learnable_i/](https://en.papernotes.org/ICLR2027/llm_reasoning/when_updating_stops_being_learning_rethinking_llm_self-evolution_via_learnable_i/)  

## TL;DR
This paper introduces a system-level diagnostic called learnable information gain ($C_t$) and a lightweight regulation framework, ATRI, which uses a small proxy language model to reweight novel samples within each round and halt closed-loop self-evolution before degeneration, reaching 58.94 Math AVG on Qwen3-8B-Base (+2.45 over R-Diverse).

## Background & Motivation
Scaling large language models increasingly hits a bottleneck in high-quality human-curated data. Self-evolution offers a promising alternative by allowing models to iteratively improve without external supervision: in each round, a Questioner generates and filters problems, a Solver produces and scores candidate solutions, and both models are updated via supervised fine-tuning or reinforcement learning (such as GRPO). Across representative methods from STaR and SPIN to R-Zero and R-Diverse, however, closed-loop self-evolution consistently suffers from self-evolution degeneration—accuracy improves in early rounds, plateaus, and eventually collapses when training continues.

Existing diagnoses and remedies operate at the component level: verifier-centric methods filter low-variance samples to curb reward hacking (e.g., RAGEN), policy-centric studies monitor policy entropy collapse, and data-centric methods apply diversity penalties to prevent homogeneous generations (e.g., R-Diverse). Yet empirical tracking on Qwen3-4B-Base over 15 rounds on MATH reveals that reward variance, policy entropy, distinct-n, and $1-\text{self-BLEU}$ fluctuate erratically without signaling either the accuracy peak or the ensuing collapse. The core tension is that the Questioner and Solver form a tightly coupled system where fixing one component cannot redirect the global trajectory and can even worsen degeneration elsewhere; from an information-theoretic perspective (Generative Containment), a closed loop cannot create new information about the target capability beyond its current parameters, so once extractable information is exhausted, further updates degenerate into repeated self-distillation onto high-confidence outputs that contracts the solution space.

Rather than patching isolated components, this paper frames self-evolution from first principles as iterative information reprocessing. **Core idea: fit a small proxy language model on the previous round's data to measure learnable information gain ($C_t$) via negative log-likelihood differences, using it to upweight novel samples in Questioner and Solver GRPO updates within each round, halt closed-loop training once $C_t$ stays below threshold across rounds, and optionally select targeted external samples via directional information gain.**

## Method

### Overall Architecture
ATRI preserves the standard multi-round Questioner–Solver self-evolution loop while inserting a single lightweight information-gain regulation module into both updates. At the start of round $t$, a small proxy model $M_{t-1}$ is fitted on the previous round's question–answer pairs $\mathcal{D}_{t-1}$; it then scores newly generated questions and solutions to reweight GRPO advantages within the round, computes the round-level gain $C_t$ to decide whether to stop closed-loop training, and optionally transitions to a dual-gated external data selection phase.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Previous-round pairs D_{t-1}"] --> B["Proxy-Based Learnable Information Gain<br/>1-epoch Pythia-160M fit & NLL baseline"]
    B --> C["Questioner Within-Round Reweighting<br/>Scale GRPO advantage by positive question gain"]
    C --> D["Solver Within-Round Reweighting<br/>Scale GRPO advantage by positive answer gain"]
    D --> E["Round-Level Early Stopping & Lifecycle<br/>Compute round-level gain C_t"]
    E -->|C_t not below tau for 2 rounds| A
    E -->|C_t < tau for 2 consecutive rounds| F["Directional External Sample Selection (Optional)<br/>Dual-gate with positive & negative proxies"]
```

### Key Designs

**1. Proxy-Based Learnable Information Gain: measuring cross-round novelty at low cost**

Partial diagnostics fail because they only reflect single-module statistics inside one round and cannot tell whether round $t$ introduces genuinely new, learnable patterns beyond round $t-1$. ATRI concatenates each previous-round pair into a flat sequence $x=[q;s]$ and fine-tunes a small proxy language model $M_{t-1}$ (Pythia-160M by default) from a fresh pretrained checkpoint for exactly one epoch on $\mathcal{D}_{t-1}$. Scoring any sequence by its length-normalized negative log-likelihood $\ell(x)$ removes verbosity bias, while single-epoch fitting lets $M_{t-1}$ absorb the recurring patterns of round $t-1$ without memorizing individual instances and losing sensitivity to novel text.

Comparing the average encoding cost of the current round $\mathcal{D}_t$ against the previous round $\mathcal{D}_{t-1}$ under the same proxy yields the round-level learnable information gain:

$$C_t = \bar{\ell}(\mathcal{D}_t) - \bar{\ell}(\mathcal{D}_{t-1})$$

Under an exact fit (Corollary 1), $C_t$ decomposes cleanly into $\mathrm{KL}(p_t \,\|\, p_{t-1}) + [H(p_t) - H(p_{t-1})]$, the KL divergence between consecutive data distributions plus their entropy change. Crucially, subtracting the same proxy's baseline cost on $\mathcal{D}_{t-1}$ cancels systematic underfitting error at zero ($C_t = 0$ whenever $p_t = p_{t-1}$), and because $M_{t-1}$ never accesses the main model's weights, the diagnostic remains completely method- and scale-agnostic.

**2. Questioner Within-Round Reweighting: steering problem generation beyond learned patterns**

Standard Questioner training (following R-Zero) combines a Solver-uncertainty reward peaking at 50% agreement with a batch-level BLEU repetition penalty, yet both heuristics are blind to cross-round redundancy and cannot prevent the Questioner from recycling familiar problem templates. ATRI uses $M_{t-1}$ to score each candidate question $q_i$ in isolation and subtracts the previous round's mean question cost $\bar{\ell}_q(\mathcal{D}_{t-1})$ to obtain its question-level gain $c_t^Q(q_i)$, then scales the GRPO advantage by its positive part $w_t^Q(q_i) = \max(c_t^Q(q_i), 0)$.

This concentrates Questioner gradient updates on problems that depart from what was already asked in round $t-1$, while assigning zero weight to already-covered patterns. Because the proxy models the full text of questions and answers jointly, it captures structural and semantic familiarity rather than surface n-gram overlap alone.

**3. Solver Within-Round Reweighting: focusing updates on unlearned solution paths**

After the Questioner updates and proposes candidates filtered to moderate Solver difficulty ($|\hat{p}_i - \tfrac{1}{2}| \le \delta$), the Solver samples multiple answers per retained question and receives binary majority-vote pseudo-label rewards normalized into GRPO advantages. Uniformly updating on all positive-advantage answers wastes gradient steps reinforcing routine reasoning paths and accelerates mode collapse. ATRI applies the same proxy $M_{t-1}$ to compute the conditional negative log-likelihood $\ell(s_j \mid q_i)$ of each answer given its question, subtracts the previous-round mean answer cost $\bar{\ell}_{s|q}(\mathcal{D}_{t-1})$ to get $c_t^S(s_j \mid q_i)$, and rescales the Solver advantage by $w_t^S(s_j \mid q_i) = \max(c_t^S(s_j \mid q_i), 0)$.

Mathematically, the round-level gain $C_t$ decomposes exactly into length-weighted question and conditional-answer terms (Proposition 5), unifying within-round reweighting on both sides with round-level monitoring. The same positive-part weighting also extends directly to shared-parameter self-play, SFT, and DPO objectives.

**4. Round-Level Early Stopping & Lifecycle: halting closed-loop training before collapse**

Theoretical analysis (Propositions 3 and 6) explains why closed-loop self-evolution universally follows a three-phase lifecycle: in Phase I, $C_t > 0$ and accuracy rises as novel patterns are extracted; in Phase II, $C_t \to 0$ and accuracy plateaus as the reachable region saturates; in Phase III, $C_t \approx 0$ while training continues, turning updates on self-generated high-probability samples into repeated self-distillation that shrinks the effective hypothesis space and suppresses valid low-probability solution paths.

Because $C_t$ measures dataset-level redundancy directly, it drops below the alarm threshold 1–4 rounds ahead of the downstream accuracy peak. ATRI sets an adaptive threshold $\tau = 0.1 C_1$ relative to the first round and terminates closed-loop training once $C_t < \tau$ for two consecutive rounds, preempting Phase III collapse without requiring any held-out validation set.

**5. Directional External Sample Selection (Optional): targeting weaknesses with a dual gate**

Once closed-loop information gain saturates, further progress requires external data to break Generative Containment. Novelty alone ($c_t(e) > 0$) is insufficient because an external problem may be unfamiliar yet already solvable by the model. At the stopping round, ATRI partitions $\mathcal{D}_t$ into verifier-correct pairs $\mathcal{D}_t^+$ and incorrect pairs $\mathcal{D}_t^-$, fits two separate proxies $M_t^+$ and $M_t^-$, and defines the directional learnable information gain:

$$C_t^d(e) = \ell_{M_t^+}(e) - \ell_{M_t^-}(e)$$

A positive $C_t^d(e)$ means the external sample incurs lower cost under the error proxy than the correct proxy, indicating that it resembles the model's current failure modes. External candidates enter training only when they pass the dual gate $\{c_t(e) > 0,\; C_t^d(e) > 0\}$, filtering for samples that are both unabsorbed and weakness-targeted.

### Loss & Training
Both the Questioner and Solver optimize KL-regularized GRPO objectives whose batch-normalized advantages $\hat{A}$ are calibrated by the positive-part information gain weights $w_t^Q(q_i)$ and $w_t^S(s_j \mid q_i)$:

$$\mathcal{L}^Q(\theta) = -\frac{1}{B}\sum_{i=1}^{B} \tilde{A}_i \log Q_\theta(q_i \mid p_0) + \beta\,\mathrm{KL}(Q_\theta \,\|\, Q_{\mathrm{ref}}), \quad \tilde{A}_i = \max(c_t^Q(q_i), 0)\,\hat{A}_i$$

$$\mathcal{L}^S(\phi) = -\frac{1}{|\mathcal{D}_t|}\sum_{(q_i, s_j) \in \mathcal{D}_t} \tilde{A}_j \log S_\phi(s_j \mid q_i) + \beta\,\mathrm{KL}(S_\phi \,\|\, S_{\mathrm{ref}}), \quad \tilde{A}_j = \max(c_t^S(s_j \mid q_i), 0)\,\hat{A}_j$$

Key training details: Qwen3-4B-Base and Qwen3-8B-Base are trained with AdamW (lr $1\times 10^{-5}$, weight decay 0.1, 50-step linear warmup, batch size 128, bfloat16, max length 2048) for 1 epoch per round on $\mathcal{D}_t$; sampling uses temperature 0.7 and top-$p$ 0.95 with 8 answers per question verified against majority-vote pseudo-labels. The default proxy is Pythia-160M, fine-tuned fresh for 1 epoch each round (AdamW, lr $5\times 10^{-5}$, batch size 64, max length 1024), with stopping threshold $\tau = 0.1 C_1$.

## Key Experimental Results

### Main Results
Comparison against six self-evolution baselines across seven mathematical reasoning benchmarks (GSM8K, MATH-500, AMC, Minerva, Olympiad, AIME24, AIME25) and three general reasoning benchmarks (MMLU-Pro, SuperGPQA, BBEH); all values are means over 5 runs (Math AVG std within $\pm 0.4$):

| Base Model | Method | Math AVG | Overall AVG | MATH | AMC | AIME25 | MMLU-Pro | SuperGPQA | BBEH |
|---|---|---|---|---|---|---|---|---|---|
| Qwen3-4B-Base | Base Model | 42.58 | 36.34 | 67.96 | 45.59 | 6.35 | 37.17 | 20.84 | 7.33 |
| Qwen3-4B-Base | STaR | 43.96 | 37.74 | 71.20 | 47.96 | 7.16 | 39.54 | 22.55 | 7.60 |
| Qwen3-4B-Base | SPIN | 45.26 | 39.45 | 73.60 | 50.02 | 8.35 | 44.60 | 24.82 | 8.25 |
| Qwen3-4B-Base | AZR | 46.51 | 41.38 | 76.31 | 52.47 | 10.36 | 52.66 | 27.28 | 8.34 |
| Qwen3-4B-Base | R-Zero | 48.94 | 43.20 | 79.37 | 57.13 | 4.07 | 51.42 | 27.62 | 10.35 |
| Qwen3-4B-Base | R-Diverse | 52.56 | 46.20 | 78.65 | 60.11 | 10.88 | 55.35 | 28.37 | 10.29 |
| Qwen3-4B-Base | **ATRI (Ours)** | **53.55** | **47.39** | **81.20** | **61.42** | **15.20** | **56.48** | **30.50** | **12.09** |
| Qwen3-8B-Base | Base Model | 49.27 | 43.32 | 78.07 | 51.98 | 16.53 | 51.57 | 28.24 | 8.51 |
| Qwen3-8B-Base | STaR | 49.96 | 44.05 | 78.62 | 53.29 | 17.36 | 53.18 | 28.83 | 8.82 |
| Qwen3-8B-Base | SPIN | 51.44 | 45.57 | 79.18 | 55.44 | 18.10 | 56.40 | 29.90 | 9.32 |
| Qwen3-8B-Base | AZR | 52.68 | 47.23 | 76.66 | 58.04 | 18.45 | 60.51 | 32.13 | 10.98 |
| Qwen3-8B-Base | R-Zero | 54.65 | 48.30 | 82.11 | 61.76 | 18.98 | 58.20 | 31.36 | 10.83 |
| Qwen3-8B-Base | R-Diverse | 56.49 | 50.19 | 82.08 | 66.02 | 12.09 | 61.86 | 32.57 | 12.06 |
| Qwen3-8B-Base | **ATRI (Ours)** | **58.94** | **52.75** | **83.60** | **73.90** | **21.05** | **64.79** | **35.72** | **14.39** |

### Ablation Study
Component ablation, external-phase extension, and hyperparameter/proxy sensitivity on Qwen3-4B-Base:

| Config | Math AVG | $\Delta_{\text{M}}$ | Overall AVG | $\Delta_{\text{O}}$ | Note |
|---|---|---|---|---|---|
| Stop + filter (full ATRI) | 53.55 | — | 47.39 | — | Full closed-loop ATRI ($\alpha=0.10$, Pythia-160M) |
| Stop only | 52.49 | -1.06 | 46.31 | -1.08 | Keeps early stop, removes within-round reweighting |
| Filter only | 51.27 | -2.28 | 45.16 | -2.23 | Removing stop rule lets training drift into Phase III collapse |
| Neither | 50.18 | -3.37 | 44.05 | -3.34 | Without both controls, loses 3.37 Math AVG |
| With external phase | 55.67 | +2.12 | 49.60 | +2.21 | Adds $C_t^d + c_t$ dual-gated external math data |
| Proxy Pythia-70M / 410M | 52.73 / 53.62 | -0.82 / +0.07 | 46.55 / 47.45 | -0.84 / +0.06 | 70M slightly underfits; 160M sits at accuracy-vs-cost elbow |
| Threshold $\alpha=0.05 / 0.20 / 0.30$ | 53.18 / 53.21 / 52.46 | -0.37 / -0.34 / -1.09 | 47.02 / 47.10 / 46.18 | -0.37 / -0.29 / -1.21 | Robust across $[0.05, 0.20]$; stopping too early hurts more |

### Key Findings
- **Early stopping prevents the largest loss while reweighting adds independent gains**: Dropping the stopping rule costs 2.28 Math AVG as training drifts into Phase III, whereas within-round reweighting still adds +1.06 Math AVG under the exact same stopping round.
- **Direct empirical proof of Phase III contraction**: On the Vanilla Qwen3-4B-Base/MATH loop between the round-4 peak and round 15, Pass@1 falls from 42.99 to 28.93, Pass@8 drops 19.8 points (75.4 → 55.6), solution path entropy shrinks by 36.5% (1.846 → 1.173), and distinct correct paths per problem fall by 46.6% (2.643 → 1.412), confirming the self-distillation contraction mechanism.
- **Method-agnostic early warning across models and tasks**: Passive $C_t$ monitoring fires 1–4 rounds before the accuracy peak across all six baselines; stopping passively without any validation set lifts average MATH accuracy from 39.01 (round 15) to 46.32, within 0.83 of the oracle test-best checkpoint (47.15). The same lifecycle and 1-round lead replicate on Llama-3.1-8B (MATH) and Qwen3-4B (MBPP code generation), and swapping the proxy to OPT-125M yields 0.913 Spearman weight correlation with final scores differing by at most 0.14 points.
- **Negligible overhead that vanishes at scale**: Because Pythia-160M has fixed size, ATRI adds only 1.9 PFLOPs per round on Qwen3-8B-Base (87.8 → 89.7, +2.2%). Measured wall-clock overhead stays near 0.35 GPU-hours per round, dropping from 4.1% at 4B to 1.3% at 14B.

## Highlights & Insights
- **Baseline subtraction makes small, underfitted proxies theoretically unbiased at saturation**: Fine-tuning a 160M proxy on an 8B model's outputs might seem too noisy, yet subtracting $\bar{\ell}(\mathcal{D}_{t-1})$ under the same proxy cancels systematic fitting residuals at $p_t = p_{t-1}$. This reference-cancellation pattern transfers cleanly to online deduplication, curriculum monitoring, and continual pretraining drift detection.
- **Reframing self-evolution collapse as post-saturation self-distillation**: Rather than treating degeneration as an isolated reward-hacking or diversity bug, the paper connects Generative Containment, exact KL+entropy-change decomposition, and self-distillation theory into one unified explanation—naturally yielding both when to stop and how to select external data.
- **Positive/negative dual-proxy scoring ($C_t^d$) is broadly reusable**: Fitting two tiny proxies on a model's current successes and failures provides a cheap, text-only criterion for mining failure-aligned samples from external pools, applicable to active learning, synthetic data curation, and RLVR hard-example discovery.

## Limitations & Future Work
- **Reliance on round boundaries and unsupervised majority-vote verification**: Computing $C_t$ assumes discrete per-round datasets $\mathcal{D}_{t-1}$ and $\mathcal{D}_t$ (round-free training requires choosing a token window). Moreover, all experiments rely on majority-vote pseudo-labels or exact answer matching; in open-ended domains with learned reward models, classical reward hacking could still bound the accuracy ceiling.
- **Empirical threshold calibration**: Although $\tau = 0.1 C_1$ is stable across $\alpha \in [0.05, 0.20]$, the constant 0.1 is empirically chosen rather than theoretically derived, and extreme length skew or abrupt domain shifts could require recalibrating the proxy or threshold.
- **Future directions**: Extending $C_t$ into a streaming sliding-window monitor for asynchronous RL pipelines, and coupling directional information gain $C_t^d$ with tool-execution or formal-verifier feedback to automate alternating closed-loop exploitation and targeted external exploration.

## Related Work & Insights
- **vs R-Zero / R-Diverse**: R-Zero establishes zero-data Questioner–Solver co-evolution and R-Diverse adds diversity penalties to counter the diversity illusion, but both intervene at a single component without a global stopping criterion. ATRI wraps the coupled loop with system-level monitoring and dual-side reweighting, outperforming R-Diverse by +2.45 Math AVG and +2.56 Overall AVG on Qwen3-8B-Base.
- **vs RAGEN (reward variance) & policy-entropy monitoring**: RAGEN uses reward variance to diagnose the "Echo Trap" and prior RL reasoning analyses track policy entropy; this paper shows that such partial signals decouple from true accuracy over multi-round runs, whereas dataset-level $C_t$ anticipates peaks 1–4 rounds early.
- **vs RHO-LOSS / DoReMi (small reference data selection)**: RHO-LOSS and DoReMi score samples against a static holdout or fixed reference model, which cannot track a shifting self-evolution distribution. ATRI refreshes its lightweight proxy on the preceding round every iteration, unifying non-stationary sample weighting and global early stopping.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Introduces a principled, system-level diagnostic (learnable information gain) and three-phase lifecycle grounded in information theory that gets to the root cause of self-evolution degeneration.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across 10 reasoning benchmarks, 6 baselines, two model scales, cross-family/task/proxy checks (Llama, MBPP, OPT), and detailed ablations.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear narrative flow connecting theoretical decompositions, empirical diagnostics, and lightweight algorithmic design.
- Value: ⭐⭐⭐⭐⭐ A near-zero-overhead (1.3%–4.1%) plug-and-play diagnostic and regulation layer with immediate practical value for any self-evolution, self-play, or synthetic-data training pipeline.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICML 2026\] Self-Play Only Evolves When Self-Synthetic Pipeline Ensures Learnable Information Gain](../../ICML2026/llm_reasoning/self-play_only_evolves_when_self-synthetic_pipeline_ensures_learnable_informatio.md)
- [\[ICLR 2027\] Future-KL Regularized GRPO: Process-Level Credit Assignment from $f$-Divergence Regularization](future-kl_regularized_grpo_process-level_credit_assignment_from_f-divergence_reg.md)
- [\[ICLR 2027\] Learning to Reason from Reference Samples Alone: Reinforced Adversarial Learning for Modern LLM Post-Training](learning_to_reason_from_reference_samples_alone_reinforced_adversarial_learning_.md)
- [\[ICLR 2027\] Teach Yourself Where to Look: On-Policy Attention Self-Distillation for Reasoning](teach_yourself_where_to_look_on-policy_attention_self-distillation_for_reasoning.md)
- [\[ICLR 2027\] LaDi-RL: Latent Diffusion Reasoning Prevents Diversity Collapse in Reinforcement Learning](ladi-rl_latent_diffusion_reasoning_prevents_diversity_collapse_in_reinforcement_.md)

</div>

<!-- RELATED:END -->
