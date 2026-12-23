---
title: >-
  [Paper Note] SEAD: Competence-Aware On-Policy Distillation via Entropy-Guided Supervision
description: >-
  [NeurIPS 2026][Model Compression][Knowledge Distillation] A unified on-policy distillation framework using joint teacher-student entropy to guide prompt curriculum, continuous divergence annealing, and sparse token-level supervision, skipping 50% tokens while boosting math reasoning accuracy by +4.8 points.
tags:
  - NeurIPS 2026
  - Model Compression
  - Knowledge Distillation
  - On-Policy Distillation
  - LLM Reasoning
date: 2026-10-30
content_hash: 58e1c39029a73e1c
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/model_compression/sead_competence-aware_on-policy_distillation_via_entropy-guided_supervision/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/model_compression/sead_competence-aware_on-policy_distillation_via_entropy-guided_supervision/) for clean math rendering, diagrams, and cross-venue search.

# SEAD: Competence-Aware On-Policy Distillation via Entropy-Guided Supervision

**Conference**: NeurIPS 2026  
**arXiv**: [2606.28562](https://arxiv.org/abs/2606.28562)  
**OpenReview**: [https://openreview.net/forum?id=4cZVcqbvw1](https://openreview.net/forum?id=4cZVcqbvw1)  
**Area**: Model Compression  
**Keywords**: knowledge distillation, on-policy distillation, LLM reasoning, entropy-guided supervision, curriculum learning  
**Web**: [https://en.papernotes.org/NeurIPS2026/model_compression/sead_competence-aware_on-policy_distillation_via_entropy-guided_supervision/](https://en.papernotes.org/NeurIPS2026/model_compression/sead_competence-aware_on-policy_distillation_via_entropy-guided_supervision/)  

## TL;DR
Addressing the fundamental vulnerability in on-policy distillation where teacher supervision quality degrades on student incoherence, SEAD leverages joint teacher-student entropy as a unified probe across token, temporal, and prompt scales, skipping ~50% of redundant tokens while significantly outperforming vanilla OPD by +4.8 points across mathematical reasoning benchmarks.

## Background & Motivation
In post-training for complex mathematical and chain-of-thought reasoning, frontier models scaling beyond 49B parameters deliver remarkable deductive competence, yet their prohibitive inference footprint poses severe deployment hurdles. Knowledge distillation serves as the primary instrument for transferring reasoning capability into compact student models. However, standard off-policy distillation suffers inherently from exposure bias because the student trains exclusively on static teacher-generated demonstration traces, allowing compounding autoregressive errors during test-time inference. On-policy distillation (OPD) tackles this deficiency by supervising the student on self-generated rollout trajectories scored by the teacher, achieving empirical parity with or even exceeding reinforcement learning approaches like GRPO.

Nevertheless, contemporary OPD methodologies apply supervision uniformly—enforcing an identical divergence loss across every single token, throughout all training steps, and for all prompt difficulties. This uncalibrated uniformity ignores a central physical premise unique to OPD: unlike off-policy distillation (where teacher demonstration traces are perpetually coherent) or reinforcement learning (where binary verification signals remain unbiased regardless of output quality), the validity and informativeness of teacher token-level supervision depend intrinsically on student competence. When presented with challenging prompts far exceeding its reasoning frontier, the student produces disjointed and hallucinated rollouts upon which teacher logits provide noisy, destabilizing gradients; conversely, on deterministic syntax or well-mastered intermediate calculations, computing teacher cross-entropy simply expends redundant compute without meaningful information gain.

This competence-dependent degradation manifests concurrently across three distinct operational granularities: at the prompt level via incoherent rollouts on over-difficult queries, at the temporal level via the lack of an evolutionary schedule transitioning from mode exploration to mode sharpening, and at the token level via unstratified divergence assignment. The core insight of this work is that entropy provides a unified, principled observable for measuring student competence across all three regimes. **Core idea: using joint teacher-student entropy as a unified probe, SEAD couples a prompt-level competence-gated curriculum to guarantee trajectory coherence, continuous temporal divergence annealing to track student mastery, and token-level three-zone adaptive divergence allocation, establishing a super-additive, mutually reinforcing distillation pipeline.**

## Method

### Overall Architecture
SEAD structures on-policy distillation into a synchronized, three-tiered competence-adaptive control framework. Training begins by passing candidate queries through a Competence-Gated Curriculum, which admits only prompts falling within the student's current proficiency threshold $\mathcal{D}(t_{\text{step}})$, thereby filtering out ill-formed, incoherent rollouts. For each admitted prompt, the student model $\pi_\theta$ generates reasoning rollouts, which are subsequently scored by the teacher model $\pi_{\text{te}}$ to yield per-position token logits. The pipeline calculates the joint entropy distribution $(H_{\text{te}}, H_\theta)$, partitioning tokens into an inactive zero-gradient zone (Zone A), a reverse-KL sharpening zone (Zone B), and a forward-KL mode-covering zone (Zone C). Concurrently, a temporal divergence annealing scheduler dynamically regulates the forward-KL weight $\alpha(t_{\text{step}})$, outputting an entropy-guided, sparse divergence loss that updates the student parameters.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Prompt pool 𝒬 with difficulty scores {d_i}"] --> B["Competence-gated curriculum<br/>admit eligible prompt set 𝒟(t)"]
    B --> C["Student policy rollouts x ~ π_θ(·|q)"]
    C --> D["Teacher scoring π_te & joint entropy computation"]
    D --> E["Sparse entropy-adaptive divergence allocation<br/>Zone A (skip) / Zone B (RKL) / Zone C (FKL)"]
    E --> F["Dynamic divergence annealing<br/>cosine schedule modulating FKL weight α(t)"]
    F --> G["Adaptive sparse loss ℒ_SEAD & gradient update"]
```

### Key Designs

**1. Joint entropy-adaptive divergence allocation: partitioning supervisory zones to safely skip 50% redundant tokens**
Token-level uncertainty across autoregressive generation directly reflects the state of mastery between student and teacher. SEAD computes the teacher entropy $H_{\text{te}}(t) = -\sum_{v} \pi_{\text{te}}(v|\mathbf{c}_t)\log \pi_{\text{te}}(v|\mathbf{c}_t)$ and student entropy $H_{\theta}(t)$ at every position $t$, efficiently approximating teacher entropy via the top-$k$ vocabulary subset. Using empirical percentile cutoffs ($\rho_A=50\%, \rho_B=40\%, \rho_C=10\%$), tokens are sorted into three distinct operational zones:
- **Zone A (Skip zone)**: Both teacher and student exhibit low entropy, indicating deterministic tokens such as formatting symbols, connectives, and trivial computational steps where supervision yields negligible information; these positions receive zero gradient;
- **Zone B (Reverse KL zone)**: Teacher entropy is low whereas student entropy is high, reflecting positions where the teacher has established a clear optimal continuation while the student is uncertain; reverse KL ($\mathcal{L}_{\text{RKL}}$) acts as a mode-seeking force to sharpen student probability density onto the teacher's primary mode;
- **Zone C (Forward KL zone)**: Teacher entropy is elevated, identifying critical reasoning branch points and strategic decision nodes that support multiple valid solution trajectories; forward KL ($\mathcal{L}_{\text{FKL}}$) preserves multi-mode probability mass, preventing catastrophic path collapse.

Under bounded score functions and low-entropy agreement assumptions, Theorem 1 proves that the discrepancy between the dense gradient $g$ and the sparse gradient $\hat{g}$ computed over Zones B and C satisfies $\|g - (1-s)\hat{g}\| \le s G (\sqrt{2\tau} + 2\delta(\tau) + \sqrt{\tau/2}\log|\mathcal{V}|) = \mathcal{O}(s G \sqrt{\tau}\log|\mathcal{V}|)$, where $s \approx 0.5$ is the skip ratio. As the low-entropy threshold $\tau \to 0$, the gradient error vanishes, validating that pruning the 50% Zone A tokens is theoretically near-lossless.

**2. Competence-driven continuous divergence annealing: dynamically balancing exploration and refinement**
As training advances and student proficiency matures, the structural composition of active tokens naturally shifts: early in optimization, uncertain decision points (Zone C) are prevalent, necessitating broad mode exploration; later in training, partially mastered tokens (Zone B) dominate, requiring focused mode-seeking refinement. Departing from previous discrete, hand-engineered two-stage switches, SEAD modulates the forward KL penalty within Zone C using a continuous cosine annealing schedule:
$$\alpha(t_{\text{step}}) = \alpha_{\text{end}} + \frac{\alpha_{\text{start}} - \alpha_{\text{end}}}{2}\left(1 + \cos\left(\frac{t_{\text{step}}}{T_{\text{total}}}\cdot \pi\right)\right)$$
where $\alpha_{\text{start}}=0.8$ and $\alpha_{\text{end}}=0.0$. This smooth decay ensures that exploration is prioritized during initial optimization phases, seamlessly giving way to precision sharpening as student mastery solidifies.

**3. Competence-gated prompt curriculum: establishing coherent rollouts as the mathematical prerequisite for supervision**
The foundational failure point in OPD occurs when prompts far outstrip student capability: by the modulated Polyak-Łojasiewicz condition ($\|\nabla \ell_i(\theta)\|^2 \ge \phi(p_i(\theta))\mu(\ell_i(\theta) - \ell_i^\star)$), an unsolvable prompt ($p_i \approx 0$) drives $\phi(p_i) \to 0$, vanishing the lower bound of informative gradient signal. Rollouts degenerate into hallucinated incoherence, causing teacher supervision to act as destructive noise. To forestall this degradation, SEAD precomputes problem difficulty $d_i = 1 - p_i$ via $K$ sample rollouts from the initial student $\pi_{\theta_0}$, presenting prompts according to a monotonically growing competence boundary:
$$c(t) = \min\left(1, c_0(1 + t/T)^p\right)$$
where only prompts satisfying $d_i \le c(t)$ enter the active dataset $\mathcal{D}(t)$. This pacing guarantees that rollouts maintain logical coherence, ensuring that Zone A tokens genuinely reflect mutual low-entropy agreement (satisfying the prerequisite for Theorem 1) and driving the monotonic skill progression necessary for temporal annealing.

### Loss & Training
The per-step optimization objective of SEAD combines sparse regional assignment with the dynamic annealing coefficient, uniformly sampling prompts from the eligible competence frontier $\mathcal{D}(t_{\text{step}})$:
$$\mathcal{L}_{\text{SEAD}}(\theta, t_{\text{step}}) = \frac{1}{|\mathcal{B} \cup \mathcal{C}|}\left(\sum_{t \in \mathcal{B}} \mathcal{L}_{\text{RKL}}(t) + \alpha(t_{\text{step}})\cdot \lambda \sum_{t \in \mathcal{C}} \mathcal{L}_{\text{FKL}}(t)\right)$$
Normalizing by the active token count $|\mathcal{B} \cup \mathcal{C}|$ implicitly applies an effective learning rate scaling $\eta_{\text{eff}} = \eta / (1-s)$, maintaining identical descent directionality to dense training. Training was conducted on 4 nodes (each with 8 $\times$ NVIDIA H100 80GB GPUs), utilizing the deduplicated DAPO-Math-17K dataset for 1 epoch. The setup used a batch size of 96 prompts, rollout temperature of 0.7, maximum generation length of 16,384 tokens, peak learning rate of $5 \times 10^{-9}$ with linear warmup-decay, and gradient clipping threshold $\epsilon=0.2$.

## Key Experimental Results

### Main Results
On the OLMo-3 model pair (7B-Instruct student, 32B-Instruct teacher), mathematical reasoning was benchmarked across six benchmarks: greedy Pass@1 accuracy for MATH-500, Minerva-Math, and OlympiadBench, alongside Pass@32 across 32 independent sampling trajectories for AMC 2023 and AIME 2024/2025.

| Model / Method | MATH-500 | Minerva | Olympiad | AMC23 | AIME24 | AIME25 | Avg. Accuracy |
|---|---|---|---|---|---|---|---|
| **Reference Models** | | | | | | | |
| OLMo-7B-Instruct (Student baseline) | 87.2 | 41.9 | 58.2 | 80.4 | 46.8 | 34.6 | 58.2 |
| OLMo-32B-Instruct (Teacher upper bound) | 94.0 | 62.9 | 68.1 | 97.7 | 69.2 | 60.6 | 75.4 |
| **Baselines** | | | | | | | |
| OPSD (Self-distillation) | 86.4 | 43.8 | 57.8 | 80.2 | 44.0 | 36.8 | 58.2 |
| GRPO (Reinforcement learning) | 84.8 | 43.0 | 58.8 | 81.0 | 45.0 | 35.5 | 58.0 |
| Vanilla OPD (RKL, $k=1$) | 87.0 | 41.9 | 60.1 | 80.9 | 47.9 | 37.3 | 59.2 |
| **SEAD Components & Full Framework** | | | | | | | |
| KL Annealing only | 87.8 | 43.4 | 58.5 | 82.9 | 48.2 | 35.6 | 59.4 |
| Token Zones only | 87.0 | 41.9 | 60.1 | 80.9 | 47.9 | 39.3 | 59.5 |
| Token Zones + KL Annealing | 91.0 | 43.0 | 62.5 | 89.1 | 54.5 | 42.1 | 63.7 |
| **SEAD (Full model: T+A+C)** | **91.2** | **44.5** | **62.1** | **89.8** | **53.9** | **42.5** | **64.0** |

On the Nemotron family (8B student, 49B teacher), SEAD likewise advanced student performance from 68.3 to 69.5~70.0, validating consistent cross-architecture applicability.

### Ablation Study
A complete $2^3$ factorial ablation on OLMo-3 (7B $\to$ 32B) evaluated the individual and paired impacts of Token SEAD (T), KL Annealing (A), and Curriculum (C):

| Configuration (T / A / C) | Avg. Acc. (%) | $\Delta$ vs. OPD | AIME25 $\Delta$ | Diagnostic & Empirical Insight |
|---|---|---|---|---|
| Vanilla OPD (Baseline) | 59.18 | +0.00 | +0.0 | Uniform reverse KL suffers from stagnation |
| T only (Token Zones) | 59.50 | +0.32 | +2.0 | Spatial zoning lacks temporal synchronization |
| A only (KL Annealing) | 59.40 | +0.22 | -1.7 | Global unzoned annealing impairs challenging competition problems |
| C only (Curriculum) | 63.38 | +4.20 | +4.6 | Dominant single factor by suppressing noisy incoherent rollouts |
| T + A (Zones + Annealing) | 63.70 | +4.52 | +4.8 | Synergistic surge: 20$\times$ amplification over isolated components |
| T + C (Zones + Curriculum) | 63.42 | +4.24 | +3.4 | Curriculum stabilizes the entropy landscape for zone allocation |
| A + C (Annealing + Curriculum) | 63.97 | +4.79 | +4.5 | Monotonic learning tracks the continuous annealing schedule |
| **T + A + C (Full SEAD)** | **64.00** | **+4.82** | **+5.2** | **Super-additive trifecta achieving peak reasoning capability** |

### Key Findings
- **Super-additive component synergy**: Individually, KL Annealing (+0.22) and Token Zones (+0.32) yield minor gains. Pairing T and A triggers an immediate surge to 63.70 (+4.52 gain)—a 20$\times$ amplification proving that spatial token selection requires a matching temporal divergence schedule.
- **Extreme gradient concentration with safe skipping**: Zone A (50% of tokens) accounts for only 9.7% of total FKL loss (0.19$\times$ fair share), while Zone C (10% of tokens) concentrates 31.9% of loss (3.19$\times$ concentration). Across token taxonomy, 0.0% of strategic reasoning forks are assigned to Zone A, guaranteeing that critical decision points receive undivided supervision.
- **Prevention of premature entropy collapse**: Vanilla OPD shows a persistent decay in mean token entropy (0.39 $\to$ 0.31), causing path narrowness; SEAD stably maintains token entropy at healthy levels across all training iterations, safeguarding reasoning trajectory diversity.

## Highlights & Insights
- **Conceptualizing OPD failure as competence-dependent degradation**: By formalizing the modulated PL condition, the authors clearly pinpoint why OPD differs from offline KD and RL: teacher supervision becomes actively harmful when student rollouts lose coherence.
- **Joint entropy as a computationally efficient physical proxy**: Relying on joint student-teacher entropy allows for the unsupervised discovery of reasoning forks and deterministic padding without additional auxiliary classifiers, enabling a 50% token skip with negligible gradient discrepancy.
- **Interlocking, mutually reinforcing architecture**: Curriculum learning serves as the foundation to ensure coherent rollouts and clean entropy signals, which validates sparse token selection; sparse selection coupled with monotonic competence then allows divergence annealing to optimize performance smoothly.

## Limitations & Future Work
- **Static offline difficulty estimation**: Problem difficulty $d_i = 1 - p_i$ is evaluated once prior to training using the base model $\pi_{\theta_0}$, which cannot dynamically adjust to heterogeneous student mastery across specialized subtopics.
- **Domain confinement to mathematical reasoning**: Experimental validation is conducted on competition math; extending SEAD to open-ended coding, multi-turn agent planning, and broad conversational tasks remains unexplored.
- **Long-context reasoning dynamics**: In ultra-long chain-of-thought sequences (>16k tokens), compounding entropy drift and zone ratios may require adaptive threshold mechanisms.

## Related Work & Insights
- **vs. Vanilla OPD & GKD (Agarwal et al., 2024; Lu et al., 2025)**: Vanilla OPD applies uniform reverse KL across all rollout tokens, causing premature entropy collapse and wasting 50% of compute on uninformative tokens; SEAD partitions tokens into three distinct supervisory zones via joint entropy.
- **vs. EOPD (Jin et al., 2026) & TIP (Xu et al., 2026a)**: EOPD utilizes teacher entropy alone to switch divergences, while TIP employs student entropy for scalar loss reweighting; SEAD harnesses joint entropy (which has only 63.7% Jaccard overlap, proving complementary signal) to govern both token filtering and divergence selection.
- **vs. Reopold (Ko et al., 2026) & PACED (Xu et al., 2026b)**: Prior works employ rigid two-stage transitions from forward to reverse KL; SEAD implements continuous cosine annealing grounded in the evolving proportion of active tokens.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Formulates competence-dependent degradation in OPD and introduces joint entropy as a unified probe across three operational scales.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Extensive evaluations on two major model families (7B/32B and 8B/49B) across 6 mathematical benchmarks, accompanied by rigorous $2^3$ factorial ablations and token-level taxonomy analysis.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous mathematical framing, clear theoretical proofs in the appendices, and well-structured, compelling narrative.
- Value: ⭐⭐⭐⭐⭐ Delivers an efficient, principled, and anti-collapse recipe for reasoning model post-training with significant practical deployment appeal.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Your Teacher Can’t Help You Here: Combating Supervision Fidelity Decay in On-Policy Distillation](your_teacher_cant_help_you_here_combating_supervision_fidelity_decay_in_on-polic.md)
- [\[ICML 2026\] Entropy-Aware On-Policy Distillation of Language Models](../../ICML2026/model_compression/entropy-aware_on-policy_distillation_of_language_models.md)
- [\[NeurIPS 2026\] Learning from the Self-future: On-policy Self-distillation for dLLMs](learning_from_the_self_future_on_policy_self_distillation_for_dllms.md)
- [\[NeurIPS 2026\] KL for a KL: On-Policy Distillation with Control Variate Baseline](kl_for_a_kl_on_policy_distillation_with_control_variate_baseline.md)
- [\[NeurIPS 2026\] The Many Faces of On-Policy Distillation: Pitfalls, Mechanisms, and Fixes](the_many_faces_of_on-policy_distillation_pitfalls_mechanisms_and_fixes.md)

</div>

<!-- RELATED:END -->
