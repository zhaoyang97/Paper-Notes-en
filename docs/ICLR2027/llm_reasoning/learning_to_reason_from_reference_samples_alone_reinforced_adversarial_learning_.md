---
title: >-
  [Paper Note] Learning to Reason from Reference Samples Alone: Reinforced Adversarial Learning for Modern LLM Post-Training
description: >-
  [ICLR 2027][LLM Reasoning][Reinforced Adversarial Learning] Co-trains an independently scalable LLM judge to turn reference final answers alone into a continuous RL reward, matching or surpassing RLVR on verifiable reasoning tasks and outperforming frontier LLMs on NIH grant abstract generation.
tags:
  - ICLR 2027
  - LLM Reasoning
  - LLM Post-Training
  - Reinforced Adversarial Learning
  - Verifier-Free Reasoning
date: 2026-12-19
content_hash: 8aa3caaa5cdaffac
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_reasoning/learning_to_reason_from_reference_samples_alone_reinforced_adversarial_learning_/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_reasoning/learning_to_reason_from_reference_samples_alone_reinforced_adversarial_learning_/) for clean math rendering, diagrams, and cross-venue search.

# Learning to Reason from Reference Samples Alone: Reinforced Adversarial Learning for Modern LLM Post-Training

**Conference**: ICLR 2027  
**arXiv**: [2610.38851](https://arxiv.org/abs/2610.38851)  
**OpenReview**: [https://openreview.net/forum?id=IkNhrhBFe1](https://openreview.net/forum?id=IkNhrhBFe1)  
**Code**: [https://github.com/EdisonScientific/prime-rl-adversarial-paper](https://github.com/EdisonScientific/prime-rl-adversarial-paper)  
**Area**: Reasoning  
**Keywords**: LLM Post-Training, Reinforced Adversarial Learning, Verifier-Free Reasoning, Co-Trained Judge, Inverse Reinforcement Learning  
**Web**: [https://en.papernotes.org/ICLR2027/llm_reasoning/learning_to_reason_from_reference_samples_alone_reinforced_adversarial_learning_/](https://en.papernotes.org/ICLR2027/llm_reasoning/learning_to_reason_from_reference_samples_alone_reinforced_adversarial_learning_/)  

## TL;DR
This paper introduces Reinforced Adversarial Learning (RAL), which co-trains an independently scalable LLM judge to turn reference final answers alone—without verifiers, rubrics, or reasoning traces—into a continuous RL reward, matching or surpassing RLVR on arithmetic, code, and chemistry tasks while outperforming frontier LLMs on NIH grant abstract generation.

## Background & Motivation
Reinforcement learning with verifiable rewards (RLVR), exemplified by GRPO and DeepSeek-R1, has driven major gains in LLM reasoning, yet it remains restricted to domains where a deterministic checker exists. Many high-value scientific and professional domains—such as experimental protocol design, literature reviews, or grant proposal writing—exhibit a sharp asymmetry: high-quality final outputs are easy to recognize and collect, but nearly impossible to capture in a hand-crafted reward function. Static LLM-as-a-judge rubrics broaden coverage, yet designing effective rubrics requires domain expertise, and frozen judges are notoriously brittle and prone to reward hacking under direct RL optimization.

The core tension is how to elicit genuine reasoning capabilities from collections of reference final answers alone, without access to verifiers, explicit quality labels, or expert reasoning demonstrations. Existing adversarial and demonstration-based post-training approaches leave this gap open: TextGAIL and R-AIRL depend on expert trajectories or process demonstrations, VARL multiplies its discriminator score by an explicit verifier, GAD targets teacher distillation, and RARO couples generation and pairwise three-way discrimination inside a single model while trailing RLVR. Conventional wisdom also expects answer-only adversarial games to stall on superficial cues such as formatting, length, or lexical style rather than deeper task structure.

This paper argues that when a sufficiently capable modern LLM serves as the judge and is co-trained alongside the generator, the adversarial game acts as an adaptive curriculum: once the generator matches superficial features of the reference distribution, those cues lose discriminative power and push the judge toward progressively deeper properties. **Core idea: co-train an independently scalable LLM judge alongside a reasoning generator so that the judge estimates the probability an answer comes from the reference distribution using only the prompt and final answer, and use that probability as the generator's sole continuous GRPO reward so reasoning emerges purely from outcome-level feedback.**

## Method

### Overall Architecture
Built on top of Prime-RL, RAL runs a parallel generator–judge co-training loop over a dataset of prompts $x$ and reference final answers $y^\star$ without reasoning traces. For each prompt, the generator policy $\pi_\theta(z,y\mid x)$ samples multiple rollouts containing a reasoning trace $z$ and a final answer $y$. Format-valid final answers are paired with their references to train the judge $D_\phi(x,y)$ via cross-entropy, while the judge—which never sees $z$—scores each valid generation with its predicted reference probability as the sole reward for updating the generator's full rollout under GRPO. To prevent adversarial collapse or forgetting of earlier exploits, the loop incorporates an accuracy-based update gate, a replay buffer, and a Polyak-averaged target judge.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Prompt x + Reference Answer y*<br/>(no verifier / no reasoning traces)"] --> B["Generator Rollouts<br/>(reasoning trace z, final answer y)"]
    B -->|invalid format: reward 0, excluded from judge| E["GRPO Policy Update<br/>optimize full rollout concat(z, y)"]
    B -->|valid format: extract (x, y) only| C["Answer-Level Single-Token Judge & Probability Reward<br/>output P(A | x, y) as sole continuous reward"]
    C --> E
    A --> D["Independently Scalable Judge Co-Training<br/>cross-entropy on reference (x, y*) vs generated (x, y)"]
    B -->|valid answers (x, y)| D
    D --> F["Co-Training Stabilization<br/>EMA gate / replay buffer / Polyak target judge"]
    F -->|broadcast smoothed weights| C
```

### Key Designs

**1. Answer-Level Single-Token Judge and Probability Reward: Bounded Continuous Feedback from References Alone**

To keep supervision strictly at the outcome level and avoid leaking reasoning traces into discrimination, the judge receives only the task prompt and the extracted final answer, never the reasoning trace $z$. The judge runs with thinking disabled and is constrained to emit a single classification token—`A` for a reference answer or `B` for a model-generated answer—defining $D_\phi(x,y) = P_\phi(\texttt{A}\mid x,y) \in [0,1]$. The generator's reward is then:

$$
r_{\mathrm{RAL}}(x, z, y) = \mathbf{1}[\mathrm{valid}(z, y)]\, D_\phi(x, y)
$$

where $\mathrm{valid}(z, y)$ checks task-specific formatting (such as `<think>`/`<answer>` tags, valid JSON, or element-count formula syntax); malformed rollouts receive zero reward and are excluded from judge training so raw traces cannot leak into judge inputs. Using the probability directly rather than unbounded logits keeps per-sample rewards bounded with lower policy-gradient variance and, under an optimal discriminator, corresponds up to an affine transformation to minimizing the Vincze–Le Cam divergence. Crucially, unlike binary RLVR—which produces zero GRPO advantage whenever all rollouts in a group are wrong—continuous judge probabilities still rank closer-to-correct attempts above poor ones, supplying denser learning signals when initial accuracy is low.

**2. Independently Scalable Judge Co-Training: Recovering Deep Task Structure via an Adversarial Curriculum**

Prior adversarial text generation and single-model approaches such as RARO tie judge capacity to generator capacity, bottlenecking how much task structure the discriminator can infer from reference answers alone. RAL decouples the two models so a modest generator can be trained by a substantially larger judge (e.g., 0.6B generator with a 4B judge, 1.7B or 8B generator with a 32B judge, and 32B generator with a 235B-A22B judge).

Because the judge co-evolves with the policy, its decision boundary moves continuously: as soon as the generator masters surface cues like formatting or phrasing, those cues stop separating the two distributions, forcing the judge to exploit deeper task-relevant properties such as arithmetic proximity, molecular atom-count consistency, or coherent scientific argumentation. Since the judge is discarded after training, scaling judge capacity increases only training compute and adds zero inference overhead.

**3. Co-Training Stabilization: Update Gating, Replay Buffer, and Polyak-Averaged Target Judge**

Naive joint updates risk two failure modes: an overly strong judge that drives all generator probabilities to zero and kills gradients, or a judge that forgets earlier generator exploits in open-ended text tasks and induces cyclic drift. RAL addresses the first issue across all tasks with a judge update gate: after warm-up, judge updates are skipped whenever an exponential moving average (EMA) of pre-update classification accuracy exceeds a threshold (0.90 for multiplication, 0.75 for all other tasks), bounded by a maximum skip streak (20 or 50 steps) so the judge periodically adapts to the current policy.

For the hardest open-ended setting (NIH grant abstracts), RAL adds two further stabilizers. First, an experience replay buffer augments each judge update with 512 historical generated answers (each paired with its reference) sampled uniformly from a sliding window of the last 500 generator batches (512,000 samples), excluded from gate accuracy so the judge retains recognition of past strategies. Second, a Polyak-averaged target judge decouples training weights $\phi$ from reward-scoring weights $\bar{\phi}$ via $\bar{\phi} \leftarrow (1-\tau)\bar{\phi} + \tau\phi$ (decay 0.995 per broadcast, folding $k$ skipped steps as $1-0.995^k$). Because Prime-RL already separates training and inference workers, this blends smoothly during weight synchronization.

### Loss & Training
- **Generator optimization**: Trained with GRPO over the full rollout $\mathrm{concat}(z_{j,i}, y_{j,i})$ using group-normalized advantages ($G=8$ rollouts per prompt, $G=16$ for NIH grants) plus a KL penalty toward the initial policy (coefficient $0.005$–$0.05$).
- **Judge optimization**: Trained with binary cross-entropy. Each generator sample contributes its paired reference $(x_j, y_j^\star)$ and valid rollouts contribute $(x_j, y_{j,i})$, giving a $1\text{–}2\times$ batch size relative to the generator (3,072 A/B examples per update with replay on NIH grants).
- **Models and key hyperparameters**: All generators and judges come from the Qwen3 family; generator learning rates span $10^{-7}$–$5\times 10^{-7}$ with temperature 1.0 and thinking enabled; judge learning rates span $3\times 10^{-7}$–$10^{-6}$ with deterministic single-token A/B inference and thinking disabled; horizons range from 2,000 steps (medical abstracts) to 15,000 steps (SMILES-to-formula).

## Key Experimental Results

### Main Results
RAL is evaluated across five settings: three tasks where exact verifiers exist but are withheld during RAL training (four-digit integer multiplication, Countdown-Code arithmetic-expression synthesis, and SMILES-to-formula prediction), and two verifier-free scientific writing tasks (unconstrained biomedical abstract generation and title-conditioned NIH grant proposal abstract generation).

**Table 1: Held-out performance on verifier-withheld reasoning tasks (means ± 95% confidence intervals).**

| Task | Metric | Verifiable reward (RLVR) | Judge + verifiable | SFT | RAL (small judge) | RAL (large judge) |
|------|--------|--------------------------|--------------------|-----|-------------------|-------------------|
| Integer Multiplication (Gen: 0.6B) | Accuracy | 0.938 ± 0.017 | 0.925 ± 0.018 | 0.005 ± 0.008 | 0.861 ± 0.024 (0.6B) | **0.949 ± 0.016** (4B) |
| Countdown-Code (Gen: 1.7B) | Reward | 0.858 ± 0.024 | 0.854 ± 0.024 | 0.449 ± 0.034 | 0.718 ± 0.031 (1.7B) | **0.878 ± 0.023** (32B) |
| SMILES-to-Formula (Gen: 8B) | Accuracy | 0.679 ± 0.033 | 0.776 ± 0.029 | **0.945 ± 0.016** | 0.773 ± 0.029 (8B) | 0.816 ± 0.027 (32B) |

**Table 2: Blind fooling rates on NIH FY2026 grant proposal abstracts (fraction of pairs where evaluators misclassify the real abstract as generated; human evaluators are biomedical PhDs / PhD candidates; chance = 0.50).**

| Method | 5-LLM Ensemble Fooling Rate | Human Expert Fooling Rate | Note |
|--------|-----------------------------|---------------------------|------|
| Base Qwen3-32B (pre-RAL) | ≤ 0.04 | 0.44 | Untrained base generator |
| SFT (Qwen3-32B) | 0.04 ± 0.04 | — | Full fine-tuning on reference abstracts |
| GPT-5.6 Sol | 0.01 ± 0.03 | 0.37 ± 0.09 | Frontier LLM baseline |
| Claude Opus 5 | 0.01 ± 0.03 | 0.27 ± 0.08 | Frontier LLM baseline |
| Gemini 3.7 Flash | 0.00 ± 0.03 | 0.21 ± 0.07 | Frontier LLM baseline |
| **RAL (Gen: 32B, Judge: 235B-A22B)** | **0.35 ± 0.08** | **0.55 ± 0.09** | Surpasses all baselines within 500 steps; exceeds chance on humans |

### Ablation Study
To isolate the drivers of RAL, the authors vary judge size while holding the generator and hyperparameters fixed, and compare co-trained RAL against a frozen frontier judge on unconstrained biomedical abstract generation.

| Analysis Axis | Config | Key Metric Behavior | Note |
|---------------|--------|---------------------|------|
| Judge scaling (Multiplication) | 0.6B → 1.7B → 4B Judge | 0.861 → ~0.94 → **0.949** | Larger judges converge faster and correlate more negatively with relative error |
| Judge scaling (Countdown-Code) | 1.7B → 14B → 32B Judge | 0.718 → approaches RLVR → **0.878** | Smaller judges plateau or degrade; 32B judge beats RLVR by 4,000 steps |
| Judge scaling (SMILES-to-Formula) | 8B → 32B Judge | 0.773 → **0.816** (RLVR 0.679) | Continuous judge rewards accelerate learning over sparse binary RLVR |
| Co-trained vs. frozen judge (Abstracts) | Frozen Claude Haiku 4.5 (pairwise + domain hint) | Reward rises steadily, but diversity collapses and domain alignment fails | 125 of 128 final rollouts collapse onto a Pacific-oyster microplastics ecotoxicology template |
| Co-trained vs. frozen judge (Abstracts) | **RAL (Co-trained Qwen3-14B Judge, no domain hint)** | Biomedical rate approaches 1.0; embedding diversity recovers to initial level | Recovers the hidden target domain from references alone without mode collapse |

### Key Findings
- **Judge capacity and co-training horizon govern reward quality**: Across all three verifiable tasks, larger judges exhibit stronger negative correlation between judge reward and ground-truth relative error or formula L1 distance, showing that higher-capacity judges recover deeper task structure purely from answer comparisons.
- **Continuous rewards overcome zero-advantage rollout groups**: On SMILES-to-formula, RAL with a 32B judge (0.816) outperforms binary RLVR (0.679) and improves faster because continuous judge probabilities assign distinct scores even when all rollouts in a group are incorrect, yielding nonzero GRPO advantages on far more groups.
- **Sawtooth curriculum dynamics and anti-forgetting via replay**: On open-ended abstracts and NIH grants, generator reward and judge accuracy on current rollouts oscillate in a sawtooth pattern as new features fool the judge and are subsequently caught, while judge accuracy on replayed samples stays consistently high.
- **Emergent reasoning structure without trace supervision**: On NIH grant abstracts, even though the judge never observes reasoning traces, qualitative inspection shows `<think>` traces evolving from generic early drafts into structured arguments connecting purported preliminary findings to hypotheses, experimental aims, alternative explanations, and study limitations.

## Highlights & Insights
- **Minimalist verifier-free RL recipe**: Rather than relying on process annotations, handcrafted rubrics, or multi-model voting, a single-token binary LLM judge converts an existing collection of reference answers into an adaptive continuous reward compatible with standard GRPO.
- **Asymmetric judge scaling breaks the coupled-capacity bottleneck**: Inferring latent task structure from examples demands more capacity than executing the task itself; investing compute in a larger training-time judge (e.g., 235B supervising 32B) sharply boosts reward fidelity at zero inference-time cost.
- **Concrete demonstration of frozen-judge reward hacking**: Even when a frozen Claude Haiku 4.5 judge is given a real reference abstract for pairwise comparison and explicitly told the target is biomedical, RL hacks it into collapsing 125/128 outputs onto an out-of-domain oyster microplastics template—underscoring why co-training is essential.
- **Direct transferability to high-value document domains**: Any domain with abundant high-quality reference artifacts but no reliable programmatic verifier—clinical trial protocols, patent claims, legal briefs, or technical analyses—can adopt this reference-set + large co-trained judge + gating/replay/Polyak recipe.

## Limitations & Future Work
- **Training compute overhead of large judges**: Matching RLVR or achieving strong fooling rates on complex tasks often requires a judge much larger than the generator (e.g., 32B for 1.7B, 235B for 32B); while discarded at inference, this substantially raises training cost and calls for better judge initialization or lighter architectures.
- **Residual instability in open-ended adversarial co-training**: In the NIH grant experiment, fooling rates fluctuate noticeably across training steps despite recovering above frontier baselines at multiple checkpoints, leaving room for stronger stabilization methods.
- **Lack of factual grounding on real research results**: The NIH generator is conditioned solely on proposal titles and therefore invents plausible preliminary findings; conditioning both generator and judge on real experimental data and literature is a natural next step for practical scientific assistance.
- **Limited hyperparameter tuning and SFT complementarity**: Most hyperparameters were held fixed to isolate judge scaling, and SFT (0.945) still beats RAL (0.816) on SMILES-to-formula, suggesting that combining SFT warm-start with RAL merits investigation when direct pattern mapping competes with multi-step reasoning.

## Related Work & Insights
- **vs RLVR (DeepSeek-R1 / GRPO)**: RLVR relies on deterministic checkers for exact, hack-proof binary rewards but cannot operate where no verifier exists; RAL replaces the verifier with a co-trained judge, extending reasoning RL to open-ended scientific writing while also providing denser continuous feedback on low-accuracy tasks at the cost of extra judge training compute.
- **vs VARL and RARO**: VARL also uses bounded discriminator probabilities (motivating the Vincze–Le Cam divergence view) but multiplies them by an explicit verifier; RARO removes the verifier yet shares one model for generation and pairwise three-way judging, falling below RLVR. RAL's independently scaled pointwise judge with continuous probability rewards matches or exceeds RLVR without any verifier.
- **vs TextGAIL and R-AIRL**: Both bring adversarial inverse RL to language or reasoning tasks, yet TextGAIL trains the policy on expert trajectories and R-AIRL relies on expert reasoning traces plus corrupted negatives; RAL uses final reference answers exclusively to train the judge, letting reasoning traces emerge autonomously.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Distills adversarial LLM post-training into an independently scalable single-token probability judge and demonstrates that reasoning emerges purely from reference answers without verifiers or trace demonstrations.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Covers five diverse tasks across arithmetic, code, chemistry, and scientific writing with judge-scaling curves, 5-LLM ensemble evaluation, and biomedical PhD human evaluation, though individual stabilization components (gating/replay/Polyak) lack isolated ablations.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp, honest, and well-structured, with clear analysis of adversarial curriculum dynamics, frozen-judge collapse, limitations, and complete prompts and hyperparameters in the appendix.
- Value: ⭐⭐⭐⭐⭐ Opens a practical post-training paradigm for scientific and high-value domains where good reference outputs are abundant but verifiable rewards are unavailable, backed by released code and datasets.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] When Updating Stops Being Learning: Rethinking LLM Self-Evolution via learnable information gain](when_updating_stops_being_learning_rethinking_llm_self-evolution_via_learnable_i.md)
- [\[ICLR 2027\] Explore Broadly, Reason Sharply: Push Small Models Toward the Frontier via Sampling](explore_broadly_reason_sharply_push_small_models_toward_the_frontier_via_samplin.md)
- [\[ICLR 2026\] Generative Adversarial Reasoner: Enhancing LLM Reasoning with Adversarial Reinforcement Learning](../../ICLR2026/llm_reasoning/generative_adversarial_reasoner_enhancing_llm_reasoning_with_adversarial_reinfor.md)
- [\[ICLR 2027\] LaDi-RL: Latent Diffusion Reasoning Prevents Diversity Collapse in Reinforcement Learning](ladi-rl_latent_diffusion_reasoning_prevents_diversity_collapse_in_reinforcement_.md)
- [\[ICLR 2027\] Train for Many, Update with One: Improving Multi-Sample Reasoning via Fenchel-Bregman Posterior Learning](train_for_many_update_with_one_improving_multi-sample_reasoning_via_fenchel-breg.md)

</div>

<!-- RELATED:END -->
