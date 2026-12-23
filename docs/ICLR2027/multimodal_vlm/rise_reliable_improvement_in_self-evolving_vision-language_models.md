---
title: >-
  [Paper Note] RISE: Reliable Improvement in Self-Evolving Vision-Language Models
description: >-
  [ICLR 2027][Multimodal VLM][Self-Evolving VLM] RISE enables reliable self-evolution of VLMs from unlabeled images via fine-grained role alternation, a shared-parameter quality supervisor, and skill-aware dynamic balancing, achieving +4.09 AVG on Qwen2.5-VL-7B and +3.99 AVG on Qwen3-VL-8B across seven benchmarks.
tags:
  - ICLR 2027
  - Multimodal VLM
  - Self-Evolving VLM
  - Reinforcement Learning
  - GRPO
date: 2026-12-19
content_hash: 901964c6fadb2da5
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/multimodal_vlm/rise_reliable_improvement_in_self-evolving_vision-language_models/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/multimodal_vlm/rise_reliable_improvement_in_self-evolving_vision-language_models/) for clean math rendering, diagrams, and cross-venue search.

# RISE: Reliable Improvement in Self-Evolving Vision-Language Models

**Conference**: ICLR 2027  
**arXiv**: [2605.20914](https://arxiv.org/abs/2605.20914)  
**Code**: [https://github.com/AMAP-ML/RISE](https://github.com/AMAP-ML/RISE)  
**Area**: Multimodal VLM  
**Keywords**: Self-Evolving VLM, Multimodal Reasoning, Reinforcement Learning, GRPO, Unlabeled Images  
**Web**: [https://en.papernotes.org/ICLR2027/multimodal_vlm/rise_reliable_improvement_in_self-evolving_vision-language_models/](https://en.papernotes.org/ICLR2027/multimodal_vlm/rise_reliable_improvement_in_self-evolving_vision-language_models/)  

## TL;DR
RISE is a reliable self-evolving framework for vision-language models (VLMs) that combines fine-grained role alternation, a shared-parameter quality supervisor, and skill-aware dynamic balancing to achieve sustained gains from unlabeled images alone (+4.09 AVG on Qwen2.5-VL-7B and +3.99 AVG on Qwen3-VL-8B across seven benchmarks).

## Background & Motivation
Post-training for vision-language models (VLMs) has increasingly shifted from supervised visual instruction tuning toward reinforcement learning with verifiable rewards (RLVR), yet scaling human-curated visual reasoning supervision—jointly coupling images, questions, and verifiable answers—remains expensive and bottlenecked. By contrast, unlabeled images are abundant. In large language models (LLMs), dual-role self-evolving frameworks such as R-Zero and Absolute Zero show that pairing a questioner proposing boundary-level tasks with a solver generating self-consistent pseudo-labels can drive autonomous improvement without human annotations, inspiring multimodal adaptations like VisPlay and MM-Zero.

Directly transferring this dual-role loop to VLMs, however, proves substantially more fragile than in text-only settings. First, existing frameworks typically alternate roles at a coarse granularity (e.g., optimizing the questioner for 20 steps against a stale solver before updating the solver for 20 steps), introducing severe feedback lag that slows capability alignment. Second, multimodal question generation requires visual grounding before reasoning formulation; when rewarded solely by solver self-consistency, the questioner exploits the objective by producing weakly grounded, ill-posed, or arbitrary estimation questions that yield ~0.5 consistency—driving the valid-and-correct question rate below 10% in late stages while collapsing the question distribution toward easy-reward categories like math and counting.

Crucially, the authors show that speeding up role interaction without explicit quality control actually accelerates late-stage collapse rather than fixing it. **Core idea: split coarse self-evolution phases into short fine-grained alternation cycles to tighten the feedback loop, reuse the current solver as a shared-parameter quality supervisor to enforce question validity and pseudo-label reliability, and regulate six visual reasoning skills via dynamic frequency bonuses and stratified sampling for stable, diverse VLM self-evolution.**

## Method

### Overall Architecture
Starting from a single initial VLM $\pi_0$ and an unlabeled image pool (Vision-47K), RISE initializes both a questioner $\pi_q$ and a solver $\pi_s$ from $\pi_0$, and directly shares the solver's parameters for a quality supervisor ($\pi_{\mathrm{sup}} \equiv \pi_s$). Training proceeds over $C$ short fine-grained alternation cycles ($b=5$ update steps each): every cycle sequentially runs GRPO updates for the questioner, constructs and filters majority-voted pseudo-labeled VQA data with supervisor verification, updates the solver via GRPO on skill-balanced data, and refreshes $\pi_{\mathrm{sup}} \equiv \pi_s$ while tracking recent skill frequencies across cycles.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Unlabeled Image Pool + Initial VLM"] --> B["Fine-Grained Role Alternation<br/>Short b=5 step cycles"]
    B --> C["Questioner generates (skill, question)<br/>Solver samples M=10 responses"]
    C --> D["Shared-Parameter Quality Supervisor<br/>Judges question validity v & pseudo-label u"]
    D --> E["Skill-Aware Dynamic Balancing<br/>Under-represented bonus + stratified sampling"]
    E --> F["Solver GRPO Update<br/>Refresh shared supervisor parameters"]
    F -->|Next short cycle| B
    F -->|After C=12 cycles| G["Evolved Solver VLM"]
```

### Key Designs

**1. Fine-Grained Role Alternation: Shortening the Questioner-Solver Feedback Loop**

In conventional dual-role self-evolution, the questioner adapts to a frozen solver policy for an entire $B$-step phase, and the solver then trains for $B$ steps on data induced by that stale interaction, synchronizing only once per round. Keeping the total update budget $B = nb$ identical, RISE partitions each round into $n$ shorter alternation cycles of length $b$ (default $B=20, n=4, b=5$), where each cycle $\mathrm{Alt}_b$ runs $b$ questioner updates, pseudo-label construction, and $b$ solver updates:

$$(\pi_q^{(t+1)}, \pi_s^{(t+1)}) = \mathrm{Alt}_b^{\,n}\!\big(\pi_q^{(t)}, \pi_s^{(t)}\big), \quad B = nb$$

This online-style cadence lets the questioner track the solver's shifting capability boundary every 5 steps and lets the solver learn from fresher questions earlier. Granularity ablations confirm that extreme online switching is suboptimal: $b=1$ adapts fastest early on but plateaus later because single-step updates make the capability boundary non-stationary and prevent solver consolidation, whereas $b=5$ hits the best balance between feedback freshness and stability.

**2. Shared-Parameter Quality Supervisor: Enforcing Question Validity and Pseudo-Label Reliability Without Extra Models**

Optimizing the questioner purely for boundary difficulty invites reward hacking through ambiguous, unanswerable, or visually ungrounded questions that artificially scatter solver outputs. RISE introduces a quality supervisor to gate both question generation and pseudo-label construction, but avoids training or hosting an external judge model by sharing parameters with the current solver ($\pi_{\mathrm{sup}} \equiv \pi_s$)—while deliberately preventing the questioner from judging its own outputs to curb self-judging reward hacking.

Prompted for binary decisions, the supervisor performs two checks: during questioner training, it outputs a validity signal $v(x,q,k) \in \{0,1\}$ that equals 1 only if the question is image-grounded, well-posed, answerable solely from the image, and consistent with its declared skill $k$ (explicitly barring counting or numerical estimation from non-math skills); during pseudo-label construction, it outputs $u(x,q,\hat{y}) \in \{0,1\}$ to verify whether the majority-voted candidate answer $\hat{y}$ is correct. Evaluated against Qwen3.5-Plus, the supervisor sustains ~0.9 recall (~0.7 precision) in flagging problematic samples across training, deliberately favoring high recall to keep noisy supervision out of the offline solver pool at zero extra parameter cost.

**3. Skill-Aware Dynamic Balancing: Curbing Mode Collapse via Frequency Bonuses and Stratified Sampling**

Left unchecked, difficulty-driven rewards steer the questioner toward a narrow subset of skills—especially math and counting—where intermediate self-consistency is easiest to obtain. RISE defines a taxonomy $\mathcal{K}$ of six visual reasoning skills (coarse perception, fine-grained perception, instance reasoning, logical reasoning, math & counting, and science & technology), requires the questioner to declare a skill $k$ alongside each question, and tracks each skill's recent count $n_k$ and mean count $\bar{n}$ before each cycle. Under-represented skills receive a positive bonus:

$$b_{\mathrm{skill}}(k) = \max\left(\frac{\bar{n} - n_k}{\bar{n}},\, 0\right)$$

Dominant skills receive zero extra bonus, and coupling this bonus with 5-step role alternation enables timely distribution correction. When assembling the solver training set $\mathcal{D}_s$, RISE additionally performs skill-stratified sampling—drawing roughly equal subsets across all six categories from the filtered pool—so diversity control governs both question generation and solver optimization.

### Loss & Training
Both roles are optimized with Group Relative Policy Optimization (GRPO; 8 rollouts per prompt, temperature 1.0, top-$p$ 0.99), requiring no value network. For each generated pair $(q, k)$, the solver samples $M=10$ responses to compute self-consistency $c(x,q)$ (the maximum agreement fraction) and difficulty score $d(x,q) = \min(c(x,q),\, 1 - c(x,q))$. The questioner reward combines difficulty, supervisor validity, and skill bonus ($\lambda_v = \lambda_s = 0.2$):

$$r_q(x,q,k) = \begin{cases} -1, & \text{invalid format}, \\ d(x,q) + \lambda_v v(x,q,k) + \lambda_s b_{\mathrm{skill}}(k), & \text{valid format}. \end{cases}$$

For solver training, candidate pseudo-labels $\hat{y}$ are obtained via majority voting over the $M=10$ solver samples, pre-filtered by self-consistency $c(x,q) \in [0.3, 0.8]$, gated by both supervisor checks ($v(x,q,k)=1$ and $u(x,q,\hat{y})=1$), and skill-stratified into $\mathcal{D}_s$. The solver reward gives $-1$ for invalid format and $\mathbf{1}[\mathrm{extract}(\tilde{y}) = \hat{y}]$ when valid (requiring the final answer inside `\boxed{}`). Full training runs 12 cycles (60 total update steps, batch size 256 images per step, ~5K generated VQA samples per 20 steps) in ~48 hours on 8 NVIDIA H20 GPUs.

## Key Experimental Results

### Main Results
RISE is evaluated on Qwen2.5-VL-7B-Instruct and Qwen3-VL-8B-Instruct trained on unlabeled images from Vision-47K across seven benchmarks covering general visual understanding, chart reasoning, and multimodal math (greedy decoding, LLM-as-a-Judge with Qwen3-Max, AVG = sample-size weighted average).

| Model / Step | MMMU | MMVet | RealWQA | ChartQA | MathVerse | MathVision | MathVista | AVG |
|---|---|---|---|---|---|---|---|---|
| Qwen2.5-VL-7B Base | 49.71 | 51.83 | 57.12 | 79.48 | 40.48 | 23.21 | 58.70 | 48.17 |
| Qwen2.5-VL-7B + RISE-Step20 | 54.03 | 57.80 | 57.52 | 81.68 | 43.65 | 27.36 | 60.40 | 51.20 |
| Qwen2.5-VL-7B + RISE-Step40 | 54.03 | 56.88 | 58.30 | 81.84 | 44.19 | 28.73 | 60.10 | 51.74 |
| Qwen2.5-VL-7B + RISE-Step60 | **55.31** | **57.80** | **60.39** | **82.08** | **44.95** | 28.32 | **61.10** | **52.26 (+4.09)** |
| Qwen3-VL-8B Base | 55.31 | 60.55 | 67.45 | 81.44 | 46.75 | 27.32 | 65.80 | 53.38 |
| Qwen3-VL-8B + RISE-Step20 | 55.54 | 61.93 | 68.50 | 82.28 | 48.65 | 31.28 | 65.60 | 55.17 |
| Qwen3-VL-8B + RISE-Step40 | 58.11 | 62.39 | **70.85** | 82.24 | 49.06 | 32.80 | 67.70 | 56.15 |
| Qwen3-VL-8B + RISE-Step60 | **59.63** | **62.84** | 70.33 | **83.64** | **49.11** | **36.10** | **68.70** | **57.37 (+3.99)** |

Reference comparison with prior self-evolving VLM methods using relative gains over each method's corresponding base model (note: training setups and evaluation protocols vary across papers; † indicates the authors' reproduction):

| Backbone | Method | MMMU | MMVet | RealWQA | ChartQA | MathVerse | MathVision | MathVista |
|---|---|---|---|---|---|---|---|---|
| Qwen2.5-VL-7B | **RISE (Ours)** | **+5.60** | **+5.97** | **+3.27** | +2.60 | **+4.47** | **+5.11** | +2.40 |
| Qwen2.5-VL-7B | Vision-Zero | +1.60 | – | +0.40 | +1.10 | +3.00 | +3.50 | **+3.90** |
| Qwen2.5-VL-7B | EvoLMM | +0.90 | – | – | **+2.70** | +1.10 | +0.90 | +2.06 |
| Qwen2.5-VL-7B | VisPlay† | +3.38 | +4.59 | +1.96 | +1.96 | +2.62 | -0.40 | +1.80 |
| Qwen3-VL-8B | **RISE (Ours)** | **+4.32** | **+2.29** | **+2.88** | **+2.20** | +2.36 | **+8.78** | **+2.90** |
| Qwen3-VL-8B | MM-Zero | +2.50 | +0.90 | +0.79 | +2.00 | **+4.50** | +8.10 | -0.50 |

### Ablation Study
Component ablations on Qwen2.5-VL-7B (Steps 20/40/60; non-RISE variants omit skill balancing) and Qwen3-VL-8B (Step 60), reporting weighted AVG:

| Backbone & Config | Step 20 AVG | Step 40 AVG | Step 60 AVG | Note |
|---|---|---|---|---|
| Qwen2.5-VL-7B Base | 48.17 | 48.17 | 48.17 | base model |
| Coarse-grained w/o Sup. | 49.58 | 50.32 | 49.96 | coarse alternation without supervisor; slight late drop |
| Fine-grained w/o Sup. | 50.43 | 50.42 | 44.85 | fast alternation alone collapses sharply (-3.32 below base) |
| Coarse-grained + Sup. | 49.81 | 50.80 | 50.80 | stable but slower and lower ceiling |
| Fine-grained + Sup. | 50.64 | 51.65 | 51.71 | combines speed with training stability |
| **RISE (Qwen2.5-VL-7B full model)** | **51.20** | **51.74** | **52.26** | adding skill balancing achieves best sustained gains |
| Qwen3-VL-8B RISE w/o Fine-grained | – | – | 55.65 | largest drop (-1.72) when reverting to coarse alternation |
| Qwen3-VL-8B RISE w/o Sup. | – | – | 56.19 | -1.18 without supervisor; stronger base resists collapse |
| Qwen3-VL-8B RISE w/o Skill | – | – | 56.36 | -1.01 without skill-aware dynamic balancing |
| **RISE (Qwen3-VL-8B full model)** | **55.17** | **56.15** | **57.37** | full model outperforms every ablation |

### Key Findings
- **Fine-grained alternation requires quality supervision to avoid collapse**: On Qwen2.5-VL-7B, `Fine-grained w/o Sup.` jumps to 50.43 at Step 20 but crashes to 44.85 at Step 60 (below the 48.17 base), proving that faster cycles amplify reward hacking when unconstrained; adding the supervisor stabilizes it to 51.71.
- **Alternation granularity has a sweet spot**: In the granularity study (Table 4, with supervisor and without skill balancing), $b=5$ outperforms $b=10$ (51.17) and $b=20$ (50.80) at Steps 40 and 60 (51.65 / 51.71). Nearly online $b=1$ leads at Step 20 (50.94) but stalls at 50.76 / 50.71 because overly reactive switching destabilizes the curriculum.
- **Stronger backbones tolerate noise better yet still benefit from all three designs**: Without a supervisor, late-stage valid-and-correct rates drop below 10% on Qwen2.5-VL but stay near 30% on Qwen3-VL, explaining why Qwen3-VL avoids catastrophic collapse while still losing 1.01–1.72 AVG when any component is removed.
- **Diminishing marginal returns in later steps**: Improvements narrow from Step 20 to 60 on both backbones, consistent with `Maj@N` self-distillation having less headroom once the solver's single-sample accuracy approaches its majority-vote consensus.

## Highlights & Insights
- **Shared-parameter supervision solves both cost and self-judging bias**: Reusing $\pi_{\mathrm{sup}} \equiv \pi_s$ eliminates external judge models and extra training overhead while preventing the questioner from gaming its own evaluator, and the supervisor naturally improves as the solver evolves.
- **High-recall filtering fits offline self-generated pools**: Maintaining ~0.9 recall (~0.7 precision) on problematic samples sacrifices some valid questions, but for abundant offline candidates, blocking noisy pseudo-labels matters far more than maximizing yield.
- **Clear mechanistic explanation for learning from imperfect pseudo-labels**: The appendix unpacks why noisy VQA data still yields gains—`Maj@N` consensus acts as statistical self-distillation, step-by-step solving exercises transferable visual grounding even on imperfect targets, and quality-diversity control keeps harmful noise below the collapse threshold.
- **Directly transferable diversity regularizer**: The mean-frequency skill bonus $b_{\mathrm{skill}}(k)$ paired with stratified sampling is lightweight and applies cleanly to any closed-loop RL synthesis pipeline prone to mode collapse (e.g., multi-tool agents or synthetic code/math curricula).

## Limitations & Future Work
- **Convergence ceiling of majority-vote pseudo-labels**: Relying purely on `Maj@N` consensus without external verifiers yields diminishing gains in late stages; integrating code/tool execution or sparse ground-truth anchors could push the ceiling higher.
- **Manually fixed alternation schedule**: The cycle length $b=5$ and reward weights $\lambda_v = \lambda_s = 0.2$ are hand-tuned despite distinct evolution dynamics across backbones; adaptive scheduling driven by consistency or pass-rate telemetry is a natural next step.
- **Fixed six-skill taxonomy and inherited bias amplification**: Predefined skill categories do not yet cover open-ended multi-turn or dense spatial reasoning, and self-generated/self-verified loops can still amplify base-model hallucinations and biases.
- **Non-uniform protocol for external comparisons**: Aside from reproduced VisPlay, Table 2 reports published relative gains under differing training budgets and evaluation judges, making cross-paper rankings less controlled than the internal ablations.

## Related Work & Insights
- **vs VisPlay / EvoLMM**: Both evolve VLMs from unlabeled images, but rely on coarse alternation without explicit validity supervision or skill balancing, leaving them vulnerable to degradation (e.g., VisPlay drops -0.40 on MathVision); RISE achieves broader and steadier gains across all seven benchmarks.
- **vs MM-Zero / Vision-Zero**: MM-Zero operates in a zero-image setting and Vision-Zero uses gamified self-play; RISE leverages abundant real unlabeled images while specifically targeting visual grounding failure and mode collapse, outperforming both on MMMU, MMVet, RealWorldQA, and MathVista.
- **vs R-Zero / Absolute Zero / TTRL**: These works established dual-role self-evolution and majority-vote test-time RL in text-only LLMs; RISE identifies the distinct multimodal failure modes (ungrounded questions and estimation-question collapse) and supplies targeted reliability controls.

## Rating
- Novelty: ⭐⭐⭐⭐ Accurately diagnoses three core failure modes of multimodal self-evolution and couples fine-grained alternation, shared supervision, and skill balancing cleanly.
- Experimental Thoroughness: ⭐⭐⭐⭐ Strong dual-backbone, seven-benchmark evaluation with multi-step component ablations, granularity sweeps, and supervisor precision/recall audits; only limited by few same-protocol external reproductions.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear narrative linking failure diagnosis to mechanism design, with unusually thorough appendix analyses on imperfect pseudo-labels and failure cases.
- Value: ⭐⭐⭐⭐ Provides a practical, reproducible, zero-extra-model blueprint for reliable VLM self-evolution from unlabeled images.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[CVPR 2026\] VisPlay: Self-Evolving Vision-Language Models](../../CVPR2026/multimodal_vlm/visplay_self-evolving_vision-language_models.md)
- [\[ICLR 2027\] SIMIT: Self-Improving Vision-Language Models via Imagination at Test-Time](simit_self-improving_vision-language_models_via_imagination_at_test-time.md)
- [\[ICLR 2026\] Self-Evolving Vision-Language Models for Image Quality Assessment via Voting and Ranking](../../ICLR2026/multimodal_vlm/self-evolving_vision-language_models_for_image_quality_assessment_via_voting_and.md)
- [\[CVPR 2026\] TRivia: Self-supervised Fine-tuning of Vision-Language Models for Table Recognition](../../CVPR2026/multimodal_vlm/trivia_self-supervised_fine-tuning_of_vision-language_models_for_table_recogniti.md)
- [\[ICLR 2027\] Self-correction Optimization for Interleaved Multimodal Generation](self-correction_optimization_for_interleaved_multimodal_generation.md)

</div>

<!-- RELATED:END -->
