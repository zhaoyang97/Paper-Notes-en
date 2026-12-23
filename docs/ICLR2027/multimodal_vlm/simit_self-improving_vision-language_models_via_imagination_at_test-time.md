---
title: >-
  [Paper Note] SIMIT: Self-Improving Vision-Language Models via Imagination at Test-Time
description: >-
  [ICLR 2027][Multimodal VLM][Test-Time Self-Improvement] SIMIT enables a unified multimodal model to synthesize and verify answer-first practice triplets via native generation and structured rendering skills, achieving up to +7.20% mean relative gain over BAGEL-7B across 17 benchmarks without labels or external models.
tags:
  - ICLR 2027
  - Multimodal VLM
  - Test-Time Self-Improvement
  - Unified Multimodal Models
  - Synthetic Data
date: 2026-12-19
content_hash: 928433f6075de260
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/multimodal_vlm/simit_self-improving_vision-language_models_via_imagination_at_test-time/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/multimodal_vlm/simit_self-improving_vision-language_models_via_imagination_at_test-time/) for clean math rendering, diagrams, and cross-venue search.

# SIMIT: Self-Improving Vision-Language Models via Imagination at Test-Time

**Conference**: ICLR 2027  
**arXiv**: [2611.00053](https://arxiv.org/abs/2611.00053)  
**OpenReview**: [https://openreview.net/forum?id=m4ccvE2AMl](https://openreview.net/forum?id=m4ccvE2AMl)  
**Paper**: [Project Page](https://monurcan.github.io/simit)  
**Area**: Multimodal VLM  
**Keywords**: Test-Time Self-Improvement, Unified Multimodal Models, Synthetic Data, In-Context Learning, Test-Time Training  
**Web**: [https://en.papernotes.org/ICLR2027/multimodal_vlm/simit_self-improving_vision-language_models_via_imagination_at_test-time/](https://en.papernotes.org/ICLR2027/multimodal_vlm/simit_self-improving_vision-language_models_via_imagination_at_test-time/)  

## TL;DR
SIMIT introduces a label-free, self-contained test-time self-improvement framework where a unified multimodal model imagines query-specific practice problems with pre-specified answers, realizes their images via native generation and a structured rendering skill library, and adapts via in-context learning or LoRA fine-tuning to achieve up to +7.20% mean relative gain over BAGEL-7B across 17 benchmarks.

## Background & Motivation
Strong vision-language models (VLMs) rely heavily on costly human-annotated pretraining and post-training datasets, yet deployed models inevitably encounter unforeseen tasks, domains, and failure modes. Existing attempts at self-contained, label-free improvement at test time follow two main paths. Test-time scaling (TTS) methods such as extended thinking, Self-Refine, and Self-Consistency spend extra inference compute on a frozen model, meaning computation cannot transfer across queries and long reasoning traces often degrade perception-heavy or open-ended tasks through overthinking and hallucination. Alternatively, label-free reinforcement learning (LFRL, e.g., TTRL, EMPO, TTRV, SRLM) and test-time training (TTT) update model weights using consensus, entropy, or self-judging rewards.

The core tension in prior self-improvement methods is that their supervision is derived directly from the very response behavior being corrected on the target query. When the base model exhibits systematic biases (such as predicting `unanswerable` on answerable VizWiz questions), majority voting reinforces those errors rather than fixing them; open-ended multimodal tasks further weaken consensus because semantically equivalent answers vary in phrasing. Retrieval-based adaptation methods (such as RICES and TTT-NN) sidestep pseudo-label noise by drawing from real neighbors, but they require a labeled retrieval pool and an external embedding model, violating the label-free self-contained setting.

This paper reframes test-time supervision from guessing unknown labels for the test query to constructing analogous practice problems whose answers are already known. A model does not need to solve the target query first in order to create useful training examples around it, provided it can jointly understand and generate visual content as a unified multimodal model (UMM). **Core idea: synthesize query-conditioned (question, answer, image) triplets by fixing each intended answer before realizing its image through native generation or an extensible structured rendering skill library, then apply multi-stage verification, confidence-adaptive budgeting, and band-pass difficulty filtering to drive self-improvement via in-context learning (SIMIT-ICL) or fine-tuning (SIMIT-FT).**

## Method

### Overall Architecture
Given an unlabeled target test set $\mathcal{Q}=\{(I_i, q_i)\}_{i=1}^{N}$, SIMIT operates with a single unified multimodal model $\pi_\theta$ acting as synthesizer, router, critic, and solver alongside deterministic parsers and rendering backends. For each unlabeled test query, the pipeline first allocates a query-specific synthesis budget from the model's zero-shot confidence, then generates diverse (question, intended answer, image description) triplets conditioned on the query. Each description is routed either to native image generation for natural scenes or to one of 16 structured rendering skills for charts, documents, geometry, and diagrams. Realized images pass through deterministic syntax/execution checks, visual self-critique, and a confidence-based band-pass difficulty filter. The surviving triplets then improve the same model through training-free in-context learning (SIMIT-ICL), single-query fine-tuning (SIMIT-FT SQ), test-set fine-tuning (SIMIT-FT TS), or their combination (SIMIT-FT→ICL).

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Unlabeled Test Query (I_i, q_i)"] --> B["Adaptive Budget Allocation<br/>Zero-shot confidence sets budget K"]
    B --> C["Answer-First Triplet Synthesis<br/>Generate K (question, answer, description) triplets"]
    C --> D["Hybrid Visual Routing & Skill Rendering<br/>Native generation vs. 16 structured skills"]
    D --> E["Multi-Stage Verification & Difficulty Filtering<br/>Syntax/visual critic + confidence band-pass"]
    E -->|Failed with retry budget| D
    E -->|Retained practice examples| F["Dual-Mode Test-Time Self-Improvement<br/>SIMIT-ICL / SIMIT-FT (SQ, TS) / FT→ICL"]
    F --> G["Self-Improved Model Answers Target Query"]
```

### Key Designs

**1. Adaptive Budget Allocation: concentrate synthesis compute on uncertain queries**

Not all test queries need the same amount of practice, and adding synthetic examples to queries the model already solves confidently wastes compute while risking context interference. Before synthesis, SIMIT greedily decodes one zero-shot prediction $\hat{a}_0$ and computes its length-normalized confidence $p_0$ as the geometric mean of token probabilities, making the statistic comparable across short VQA answers and long captions. Fitting a logarithmic accuracy-budget curve on a calibration split and applying a proportional-odds approximation, SIMIT converts a target correctness probability $1-\varepsilon$ into precomputed monotonic confidence thresholds $\tau_0 \ge \tau_1 \ge \dots \ge \tau_{K_{\max}}$:

$$
K^{\star}(q)=\min\bigl\{K\in\{0,\dots,K_{\max}\}: p_0 \ge \tau_K\bigr\}, \qquad \tau_K = \frac{(1-\varepsilon)O_0}{\varepsilon O_K + (1-\varepsilon)O_0}
$$

where $O_0$ and $O_K$ are the population odds at zero-shot and $K$ demonstrations, respectively. At test time, budget selection requires only a single greedy pass and a table lookup—avoiding repeated rollout-based uncertainty estimation—and cuts average synthesized candidates to 23% of $K_{\max}$ for SIMIT-ICL and 41% for SIMIT-FT.

**2. Answer-First Triplet Synthesis: turn pseudo-labeling into conditional construction**

Prior self-training and question-synthesis methods (such as MM-UPT) either keep the test image fixed or derive pseudo-labels via majority vote on the target query, leaving them trapped by the model's initial errors. Conditioned on $(I_i, q_i)$, SIMIT uses diversity-encouraging prompting to propose $K$ triplets $(\tilde{q}_k, \tilde{a}_k, \tilde{d}_k)$ in a single call, committing to each intended answer $\tilde{a}_k$ and a supporting visual description $\tilde{d}_k$ before any image exists. This shifts supervision reliability from solving the unknown test query to faithfully realizing a known answer in a newly constructed visual input, while jointly varying both questions and images expands non-redundant local support around the target query.

**3. Hybrid Visual Routing & Skill Rendering: overcome native UMM weakness on structured visuals**

Current UMMs such as BAGEL-7B can synthesize natural photos but struggle with illegible text, inaccurate quantities, and broken spatial relations in charts, tables, geometry, and documents. SIMIT prompts the same model to classify each description into 17 predefined visualization categories: natural scenes go to the native image-generation head ($400\times 400$), while the remaining 16 categories route to a training-free, extensible skill library.

Rather than forcing a 7B model to write complex plotting scripts from scratch, 11 skills (Diagram, Graph, Molecule, Circuit, Vector, Venn, Table, Scene, Puzzle, Geometry, and HTML_Composite) use compact declarative specifications (such as `NODE/EDGE` lines, SMILES strings, or geometric primitives) whose coordinates, angles, and non-overlapping layouts are computed by deterministic backends (Matplotlib, NetworkX, RDKit, Schemdraw, etc.). Five additional open-ended skills (Figure, SVG, Mermaid, Vega-Lite, HTML) execute through a sandboxed interpreter, CairoSVG, Mermaid CLI, vl-convert, and headless Chromium, and skills can compose recursively (e.g., embedding natively generated images inside HTML panels). Delegating geometry and layout to deterministic backends lets the model focus on semantics and yields crisp, faithful structured visuals without extra training.

**4. Multi-Stage Verification & Difficulty Filtering: enforce both validity and learning utility**

Even with pre-specified answers, rendering errors or mismatched native generations can invalidate a triplet, while overly easy examples consume context and dilute adaptation. SIMIT enforces two sequential gates. First, structured specifications undergo parser syntax checks, static pattern checks, and renderer execution checks with up to two error-guided repair attempts; every realized image (native or rendered) is then audited by the same model in thinking mode as a visual critic scoring consistency against the original description $\tilde{d}_k$ on a 0–100 rubric ($\ge 50$ passes; failures trigger description revision and regeneration for up to 5 rounds). Realization is scheduled via breadth-first slot filling—giving every candidate one cheap initial attempt before spending repair budget on failures—which reduces model calls per accepted slot by 1.9–3.5$\times$.

Verified triplets then pass through confidence-based difficulty filtering. A single teacher-forcing forward pass measures the solver's normalized confidence in the intended answer, $c = \exp\!\big(\frac{1}{|\tilde{a}|}\sum_t \log p_\theta(\tilde{a}_t \mid \tilde{a}_{<t}, \tilde{I}, \tilde{q})\big)$, and retains only samples in $[T_{\mathrm{low}}, T_{\mathrm{high}}]$. Derived as the Bayes-optimal policy under an expected utility model, $T_{\mathrm{low}}$ removes residual label noise or examples beyond the model's current frontier, whereas $T_{\mathrm{high}}$ discards already-mastered examples whose marginal learning value cannot offset context or interference cost.

**5. Dual-Mode Test-Time Self-Improvement: flexible adaptation across deployment constraints**

The filtered practice triplets support four usage modes. SIMIT-ICL prepends query-specific triplets directly as few-shot demonstrations without weight updates, making it suitable for inference-only APIs. SIMIT-FT (Single-Query) trains a temporary LoRA adapter per query and resets it afterward, fitting privacy-sensitive or isolated high-accuracy requests. SIMIT-FT (Test-Set) pools synthetic triplets across all test queries to train one shared LoRA adapter for cross-query transfer. Finally, SIMIT-FT→ICL feeds query-specific synthetic demonstrations into the test-set fine-tuned checkpoint, combining persistent weight adaptation with local contextual guidance for the strongest overall performance.

### Loss & Training
In SIMIT-FT, standard autoregressive cross-entropy LoRA fine-tuning is applied without dropout exclusively to the attention (`q, k, v, o`) and MLP (`gate, up, down`) projections of BAGEL-7B's language understanding expert, while the vision encoder, connector, and image-generation components remain frozen. Test-set fine-tuning uses AdamW ($\beta_1=0.9, \beta_2=0.95$, zero weight decay), a cosine schedule with 10% warmup (learning rate $7\times 10^{-5}$ to $2\times 10^{-4}$), gradient clipping at 1.0, LoRA rank $r\in\{8,64\}$ ($\alpha=2r$), exponential moving average weights (decay 0.95), and dataset-adaptive steps $\mathrm{clip}(\lfloor N/2\rfloor, 40, 150)$ on a single H100 GPU. For fair comparison, SIMIT and all LFRL baselines are tuned via Optuna on the same 50 validation examples per benchmark (used solely to select hyperparameters, never as training or demonstration data); notably, disabling ABA and DF removes all seven synthesis hyperparameters yet SIMIT still achieves +4.35%, exceeding every tuned LFRL baseline.

## Key Experimental Results

### Main Results
Experiments evaluate BAGEL-7B across 17 benchmarks from LMMs-Eval-Lite spanning five domains. `Image` reports native CIDEr scores, all other domains report 0–100 accuracy, `Av. Gain` is the mean per-benchmark relative gain over the zero-shot baseline, and `Runtime` is end-to-end runtime relative to zero-shot (including synthesis, training, and inference).

| Method | Image (CIDEr) | VQA | Math Sci | Doc Info | Multi | Av. Gain | Runtime |
|--------|---------------|-----|----------|----------|-------|----------|---------|
| BAGEL-7B Baseline | 1.08 | 64.6 | 86.4 | 78.4 | 82.2 | 0.00% | 1× |
| Thinking (10k tokens) | 0.50 (-53.9%) | 59.5 (-8.0%) | 64.6 (-25.2%) | 73.3 (-6.5%) | 79.1 (-3.7%) | -21.28% | 44× |
| Self-Refine (5 iters) | 1.00 (-7.1%) | 62.6 (-3.2%) | 86.4 (+0.0%) | 77.0 (-1.8%) | 83.4 (+1.5%) | -2.84% | 25× |
| Self-Consistency (K=32) | 1.09 (+1.1%) | 64.7 (+0.2%) | 86.8 (+0.5%) | 78.4 (+0.0%) | 82.0 (-0.2%) | +0.41% | 19× |
| TTRL (K=32) | 1.08 (+0.6%) | 64.9 (+0.3%) | 86.6 (+0.2%) | 79.6 (+1.5%) | 81.9 (-0.3%) | +0.59% | 75× |
| SRLM (K=4) | 1.07 (-1.0%) | 66.3 (+2.5%) | 86.2 (-0.2%) | 78.6 (+0.2%) | 82.3 (+0.2%) | +0.87% | 251× |
| EMPO (K=32) | 1.10 (+1.9%) | 66.1 (+2.3%) | 86.4 (+0.0%) | 79.3 (+1.1%) | 82.1 (-0.1%) | +1.82% | 58× |
| TTRV (K=32) | 1.09 (+1.2%) | 66.4 (+2.8%) | 86.8 (+0.5%) | 79.6 (+1.5%) | 82.8 (+0.7%) | +2.07% | 41× |
| **SIMIT-FT (Single-Query)** | 1.09 (+1.4%) | 65.8 (+1.9%) | 86.6 (+0.2%) | 78.9 (+0.6%) | 83.3 (+1.3%) | +1.69% | 47× |
| **SIMIT-FT (Test-Set)** | 1.14 (+5.8%) | 69.4 (+7.5%) | 87.6 (+1.4%) | 79.4 (+1.3%) | 83.9 (+2.2%) | +6.39% | 55× |
| **SIMIT-ICL** | **1.17 (+8.3%)** | 68.8 (+6.5%) | 87.2 (+0.9%) | 79.3 (+1.1%) | 84.2 (+2.5%) | +6.98% | 25× |
| **SIMIT-FT (TS)→ICL** | 1.15 (+6.9%) | **69.6 (+7.7%)** | **87.8 (+1.6%)** | **79.7 (+1.6%)** | **84.8 (+3.2%)** | **+7.20%** | 55× |

### Ablation Study
Component ablations on SIMIT-FT (Test-Set) evaluate adaptive budget allocation (ABA), diversity prompting (DP), skill library (SL), verification (V), and difficulty filtering (DF), alongside blind external data quality audits (Claude Sonnet 5).

| Config | Image | VQA | Math Sci | Doc Info | Multi | Av. Gain | Data Quality | Runtime (min) |
|--------|-------|-----|----------|----------|-------|----------|--------------|---------------|
| Baseline (BAGEL-7B) | 1.08 | 64.6 | 86.4 | 78.4 | 82.2 | 0.00% | – | 5 |
| Full SIMIT-FT (TS) | 1.14 | 69.4 | 87.6 | 79.4 | 83.9 | **+6.39%** | **86.0** | 253 |
| w/o ABA | 1.07 | 68.5 | 87.0 | 78.8 | 83.4 | +3.27% | 83.5 | 376 |
| w/o ABA, DF (fixed-budget ref.) | 1.11 | 68.3 | 87.4 | 79.0 | 83.3 | +4.35% | 81.8 | 364 |
| w/o ABA, DF, DP | 1.10 | 68.3 | 86.4 | 77.6 | 81.8 | +3.47% | 85.6 | 452 |
| w/o ABA, DF, SL | 1.08 | 67.2 | 86.6 | 76.7 | 81.8 | +1.69% | 82.9 | 516 |
| w/o ABA, DF, V | 1.11 | 67.3 | 86.6 | 77.8 | 81.3 | +3.08% | 75.4 | 214 |

At matched sample counts (with ABA and DF disabled), jointly synthesizing both questions and images achieves +4.35% mean gain, whereas keeping the test question fixed yields only +1.57% and keeping the test image fixed drops to -2.14% (with Doc Info falling to 69.6), confirming that generating new visual evidence is crucial.

### Key Findings
- **The structured skill library (SL) is the largest single driver**: Removing SL from the fixed-budget reference (+4.35%) drops Av. Gain to +1.69%, degrades Doc Info by -2.2% (78.4 → 76.7), and inflates runtime to 516 minutes due to repeated verification failures on native structured generations; removing visual verification (V) drops data quality from 81.8 to 75.4 and gain to +3.08%.
- **ABA and DF improve accuracy and speed simultaneously**: Enabling both lifts gain from +4.35% to +6.39% while cutting runtime from 364 to 253 minutes. Removing ABA alone while keeping DF thresholds tuned jointly with ABA underperforms disabling both (+3.27% vs. +4.35%), showing that budget allocation and difficulty bands are tightly coupled.
- **SIMIT wins by genuinely correcting errors rather than sharpening consensus**: Stratified by Self-Consistency (K=32) correctness, SIMIT fixes 14.4% of initially wrong queries while disrupting only 2.0% of initially correct ones ($\Delta=+12.4\text{pp}$), compared to 9.3% correction for the strongest LFRL baseline TTRV. In blind supervision audits, SIMIT's overall supervision-error rate is 12.1% (vs. 33.0%–38.5% for LFRL), and its model-error alignment gap $\delta = P(L=1\mid M=1) - P(L=1\mid M=0)$ is negative ($-6.5\text{pp}$), whereas every LFRL baseline is strongly positive ($+22.3\text{pp}$ to $+79.1\text{pp}$), showing that consensus noise concentrates on hard queries the model already fails (e.g., TTRL votes `unanswerable` in 99.2% of VizWiz steps).
- **Cross-model and real-vs-synthetic generalization**: Without changing prompts or skills, SIMIT-ICL improves SenseNova-U1-8B by +2.21% and Lance-3B by +3.97%. Against real-data retrieval baselines (RICES, TTT-NN), synthetic and real gains correlate strongly across benchmarks (pooled $r=0.67$, residual $r=0.83$ after controlling for zero-shot baseline), with synthetic data outperforming real neighbors on Math & Science fine-tuning and exhibiting smaller worst-case regressions under single-query adaptation.

## Highlights & Insights
- **Answer-first conditional image synthesis breaks the self-training error loop**: Decoupling label acquisition from predicting the target query makes supervision errors uncorrelated with base-model failures ($\delta = -6.5\text{pp}$), providing a clean conceptual shift over consensus-based LFRL.
- **Declarative DSLs plus deterministic renderers bypass native UMM limits on structured visuals**: Letting the model emit compact semantic specifications while deterministic backends handle geometry, text, and layout requires zero extra training and readily transfers to multimodal data synthesis and visual reasoning toolchains.
- **Closed-form log-odds budgeting and utility-optimal band-pass filtering**: Both rely on a single forward pass rather than costly multi-rollout entropy estimation, offering lightweight, theoretically grounded recipes reusable in broader test-time compute and synthetic data filtering pipelines.
- **Breadth-first slot filling for efficient verification**: Scanning cheap initial realizations first (32%–80% pass on attempt one) before investing retries cuts model calls per accepted slot by 1.9–3.5$\times$.

## Limitations & Future Work
- **Dependence on UMM backbones and target-set specialization**: SIMIT requires a model capable of both multimodal understanding and native image generation; moreover, test-set fine-tuning produces local specialists whose cross-domain transfer is modest (+0.5% cross-domain vs. +4.3% within-domain) and can regress other benchmarks, motivating future multi-teacher on-policy distillation back into a generalist model.
- **End-to-end latency and validation-based hyperparameter calibration**: Even with ABA and breadth-first scheduling, SIMIT-ICL costs ~25× zero-shot runtime (253 min on one H100 for full test-set adaptation), limiting ultra-low-latency deployment, and ABA/DF thresholds still rely on 50 labeled validation examples per benchmark for one-time calibration.
- **Fixed synthesizer and skill coverage boundaries**: The synthesizer and image-generation head remain frozen during adaptation rather than co-evolving with the solver, and specialized visual domains outside the 16 skills (e.g., 3D medical scans or complex CAD) still fall back on native generation limits.
- **Promising extensions**: Combining SIMIT's constructive supervision with orthogonal LFRL updates, or explicitly training SIMIT-FT checkpoints on ICL-formatted synthetic demonstrations to further boost SIMIT-FT→ICL.

## Related Work & Insights
- **vs TTRL / EMPO / TTRV (consensus-based LFRL)**: These methods reward majority agreement or semantic clustering across repeated rollouts on the test query, which mostly sharpens already-correct predictions and suffers high supervision error on hard queries ($c_{\text{wrong}}$ of 54.5%–85.0%); SIMIT synthesizes new verified examples with pre-committed answers and works even in isolated single-query adaptation.
- **vs MM-UPT**: MM-UPT synthesizes new questions around existing images while keeping majority-vote supervision; SIMIT's ablation (fixed image -2.14% vs. joint synthesis +4.35%) demonstrates that synthesizing new visual inputs alongside questions is essential.
- **vs RICES / TTT-NN (retrieval-based test-time adaptation)**: Both require a human-annotated retrieval corpus and an external multimodal retriever, and degrade when nearest neighbors are off-topic; SIMIT is fully self-contained and generates query-aligned demonstrations on demand with more stable single-query behavior.
- **vs TT-SI**: TT-SI self-generates text-only tool-use examples and filters labels via majority agreement; SIMIT extends test-time imagination to natural and structured multimodal domains using deterministic rendering skills and visual self-critique.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Answer-first multimodal imagination paired with a declarative rendering skill library cleanly addresses the core error-reinforcement flaw of consensus-based test-time self-improvement.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across 17 benchmarks, 3 UMMs, real-vs-synthetic scaling, thorough ablations, and a compelling label-noise vs. model-noise alignment audit.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear problem formulation with rigorous mathematical derivations (ABA, DF, single-query LFRL limits) and transparent engineering details in the appendices.
- Value: ⭐⭐⭐⭐☆ Opens a strong paradigm for turning test-time compute into targeted multimodal practice, currently bounded mainly by inference latency and reliance on UMM backbones.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] RISE: Reliable Improvement in Self-Evolving Vision-Language Models](rise_reliable_improvement_in_self-evolving_vision-language_models.md)
- [\[ICLR 2027\] PolyGen: Fully Synthetic Vision-Language Training via Multi-Generator Ensembles](polygen_fully_synthetic_vision-language_training_via_multi-generator_ensembles.md)
- [\[CVPR 2025\] Realistic Test-Time Adaptation of Vision-Language Models](../../CVPR2025/multimodal_vlm/realistic_test-time_adaptation_of_vision-language_models.md)
- [\[CVPR 2026\] Improving Calibration in Test-Time Prompt Tuning for Vision-Language Models via Data-Free Flatness-Aware Prompt Pretraining](../../CVPR2026/multimodal_vlm/improving_calibration_in_test-time_prompt_tuning_for_vision-language_models_via_.md)
- [\[CVPR 2026\] TTRV: Test-Time Reinforcement Learning for Vision Language Models](../../CVPR2026/multimodal_vlm/ttrv_test-time_reinforcement_learning_for_vision_language_models.md)

</div>

<!-- RELATED:END -->
