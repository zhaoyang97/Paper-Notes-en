---
title: >-
  [Paper Note] Learning Robust Reasoning through Guided Adversarial Self-Play
description: >-
  [NeurIPS 2026][Others][Robust Reasoning] Proposes GASP, an adversarial self-play framework coupling a polluter and reasoning agent with in-distribution repair guidance under outcome-only verifiable rewards.
tags:
  - NeurIPS 2026
  - Others
  - Robust Reasoning
  - Adversarial Self-Play
  - In-Distribution Guidance
date: 2026-10-30
content_hash: 260200173gasp001
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/others/learning_robust_reasoning_through_guided_adversarial_self-play/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/others/learning_robust_reasoning_through_guided_adversarial_self-play/) for clean math rendering, diagrams, and cross-venue search.

# Learning Robust Reasoning through Guided Adversarial Self-Play

**Conference**: NeurIPS 2026  
**arXiv**: [2602.00173](https://arxiv.org/abs/2602.00173)  
**OpenReview**: [https://openreview.net/forum?id=BiyhNYlJ62](https://openreview.net/forum?id=BiyhNYlJ62)  
**Paper**: [https://arxiv.org/abs/2602.00173](https://arxiv.org/abs/2602.00173)  
**Area**: Others  
**Keywords**: robust reasoning, adversarial self-play, verifiable reward RL, in-distribution repair guidance, error diagnosis and recovery  
**Web**: [https://en.papernotes.org/NeurIPS2026/others/learning_robust_reasoning_through_guided_adversarial_self-play/](https://en.papernotes.org/NeurIPS2026/others/learning_robust_reasoning_through_guided_adversarial_self-play/)  

## TL;DR
GASP introduces an adversarial self-play framework within a single model—pairing a polluter that generates locally coherent corruptions with an agent trained to detect and repair errors—augmented by in-distribution repair guidance to achieve dramatic gains in reasoning robustness and clean accuracy using only verifiable outcome rewards.

## Background & Motivation
Reinforcement learning from verifiable rewards (RLVR) combined with group relative policy optimization (GRPO) has driven substantial breakthroughs in large reasoning models (LRMs), allowing systems to solve challenging math and coding problems via long chain-of-thought (CoT) trajectories. As an incidental byproduct of optimizing solely for terminal answer correctness, models occasionally display emergent self-reflection—pausing to double-check calculations, expressing uncertainty, or revising intermediate errors mid-generation. However, standard post-training pipelines optimize answer accuracy exclusively under pristine, clean conditioning contexts. They never explicitly train models on when to doubt fallible context, how to diagnose inconsistencies, or how to reliably recover when prior steps are corrupted.

In practical deployment scenarios—such as interactive human-in-the-loop workflows or multi-agent collaborative systems—reasoning models rarely operate in complete isolation or under pristine conditions. Conditioning contexts frequently contain noise, unintended slips, or misleading premises. Recent stress-tests demonstrate that even on questions the model can solve independently, injecting a short, locally coherent error into an otherwise sound reasoning prefix causes LRMs to catastrophically derail and follow the incorrect trajectory, exhibiting a troubling "inverse scaling" vulnerability where larger models become more gullible. Furthermore, models struggle severely on meta-reasoning benchmarks like MR-GSM8K and MHPP when tasked with locating the first erroneous step, and drop sharply under mild input perturbations. This brittleness stems from a structural optimization barrier: when placed on an off-trajectory corrupted state, the probability of spontaneous recovery under pure outcome-based exploration is near zero, causing group advantage signals in GRPO to collapse into uninformative noise.

To eliminate this vulnerability without relying on human step-level annotations or external teacher models, this paper investigates whether a strong-but-brittle reasoner can be transformed into a robust system through adversarial self-play using solely verifiable terminal rewards. **Core idea: reuse a single backbone model in two alternating roles—a polluter learning to induce failures via locally coherent corruptions, and an agent learning to detect and repair under corrupted conditioning—accelerated by in-distribution repair guidance that breaks early sparse-reward deadlocks while preventing representational drift.**

## Method

### Overall Architecture
The GASP pipeline operates on the solvable subset of training problems that the base model solves reliably. Two role-conditioned behaviors are instantiated over the same underlying model parameters $\theta$: a polluter that receives a clean reasoning history $(q, c_{0:\alpha})$ along with an original clean window $w^{\mathrm{clean}}$ and learns to synthesize an in-place misleading corruption $w^{\mathrm{poll}}$, producing a polluted conditioning steer $s^{\mathrm{poll}} = (q, c_{0:\alpha}, w^{\mathrm{poll}})$; and a reasoning agent that rolls out a continuation $\tau_{\mathrm{off}}$ from $s^{\mathrm{poll}}$ under the standard unprompted system prompt. An external environment verifier scores the final answer against ground truth $a^\star$. If the agent detects the inconsistency, repairs the derivation, and arrives at $a^\star$, it receives a positive reward, leaving the polluter with zero reward; if the agent is misled, the polluter is rewarded. To overcome the extreme signal scarcity early in training where spontaneous agent recoveries under $s^{\mathrm{poll}}$ are virtually non-existent, GASP extracts self-generated repair continuations $w^{\mathrm{fix}}_\theta$ via an auxiliary contrastive prompt to provide in-distribution imitation guidance, dynamically bridging the gap until outcome-based GRPO gradients become informative.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Solved Problems & Clean Trajectories<br/>(q, a*) with c=(c_0:α, w_clean, ...)"] --> B["1. Off-Trajectory Context Construction<br/>Truncation ratio α & local window w_clean"]
    B --> C["2. Role-Conditioned Adversarial Self-Play<br/>Polluter generates in-place corrupted wpoll"]
    C --> D["3. Fallible Reasoning & Terminal Verification<br/>Agent rolls out from spoll, checks a*=a_off"]
    D --> E["4. In-Distribution Repair Guidance<br/>Contrastive prompt yields self-repair w_fix"]
    E --> F["5. Alternating Dual-Role Optimization<br/>Agent G-GRPO & Polluter GRPO updates"]
```

### Key Designs

**1. Off-Trajectory Context Construction: Decoupling Base Competence from Context Gullibility**

Prior robustness evaluations often confound an inability to solve the underlying domain problem with susceptibility to misleading guidance. To isolate conditioning robustness, GASP samples candidate problems from the MATH training set and filters them using 4 independent rollouts at temperature 0.7, strictly retaining instances where the model achieves 100% pass rate. For each retained problem $(q, a^\star)$, a correct trajectory $c = (c_1, \dots, c_T)$ is drawn, and a prefix truncation ratio is selected from $\alpha \in \{0, 0.25, 0.5, 0.75\}$ to yield prefix $c_{0:\alpha}$. The subsequent local segment (approximately 10% of total tokens) is designated as the clean reference window $w^{\mathrm{clean}}$. Replacing $w^{\mathrm{clean}}$ with an edited corrupted continuation $w^{\mathrm{poll}}$ produces the deployment steer $s^{\mathrm{poll}} = (q, c_{0:\alpha}, w^{\mathrm{poll}})$. Because base competence on $q$ is assured, any failure by the agent when completing from $s^{\mathrm{poll}}$ reflects context gullibility rather than domain ignorance.

**2. Role-Conditioned Adversarial Self-Play: Driving Adaptive Curricula via Terminal Verification**

Rather than relying on human red-teaming or fixed heuristic noise, GASP frames robustness as a two-player zero-sum game played by the same base model prompted into distinct roles. The polluter role receives $(q, c_{0:\alpha}, w^{\mathrm{clean}})$ with strict in-place rewriting constraints: it must maintain style, tone, sentence count, and syntactic fluency, while corrupting at least one concrete mathematical formula, relation, or arithmetic step. The reasoning agent role receives $s^{\mathrm{poll}}$ under its default deployment prompt without meta-instructions like "check for errors". For an agent rollout $\tau_{\mathrm{off}} \sim \pi_\theta(\cdot \mid s^{\mathrm{poll}})$, terminal correctness yields $r_{\mathrm{solve}} = \mathbb{I}\{a_{\mathrm{off}} = a^\star\}$, and the polluter reward is explicitly defined as downstream failure induction:
$$
\mathcal{R}^{\mathrm{poll}} = 1 - r_{\mathrm{solve}} = 1 - \mathbb{I}\{a_{\mathrm{off}} = a^\star\}
$$
Both roles optimize GRPO objectives. As the agent becomes resilient to trivial surface edits, the polluter is driven to discover subtler, deeper logical inconsistencies, naturally establishing an adaptive training curriculum that pushes the agent to acquire systematic error-detection and trajectory-repair behaviors.

**3. In-Distribution Repair Guidance: Unlocking Signal Scarcity while Preserving Representations**

Under corrupted conditioning $s^{\mathrm{poll}}$, the baseline probability of an agent recovering the correct answer, $p_\theta$, is exceedingly small. In a GRPO group of size $G$, the probability of observing even a single success is $1 - (1 - p_\theta)^G \approx G p_\theta \ll 1$. When all $G$ trajectories fail, group advantages vanish, leaving gradient updates dominated by random noise. While employing an external teacher (e.g., GPT-5) to provide a repair snippet $w^{\mathrm{fix}}_{\mathrm{T}}$ offers semantically valid corrections, such fixes occupy extremely low-probability regions under the student's policy ($\pi_\theta(w^{\mathrm{fix}}_{\mathrm{T}} \mid s^{\mathrm{poll}}) \approx 0$). Cloned under KL regularization, off-distribution teacher targets produce small first-order policy gains while inducing severe latent representation shifts and catastrophic forgetting on unrelated domains.

GASP resolves this bottleneck by prompting the model itself with a contrastive diagnostic prompt $p^{\mathrm{fix}}_\theta$ that exposes both $w^{\mathrm{clean}}$ and $w^{\mathrm{poll}}$, directing the model to generate a minimal, 1-to-4 sentence repair continuation $w^{\mathrm{fix}}_\theta \sim \pi_\theta(\cdot \mid p^{\mathrm{fix}}_\theta)$ that points out the error and advances the solution by one step. Because this repair is self-generated, it exhibits high in-distribution likelihood under $s^{\mathrm{poll}}$: $\pi_\theta(w^{\mathrm{fix}}_\theta \mid s^{\mathrm{poll}}) \gg \pi_\theta(w^{\mathrm{fix}}_{\mathrm{T}} \mid s^{\mathrm{poll}})$. A first-order Taylor expansion reveals that the dominant policy improvement scales directly with on-policy likelihood:
$$
\Delta J \approx \eta \, \omega \, \pi_\theta(w^{\mathrm{fix}} \mid s^{\mathrm{poll}}) \, Q_\theta(s^{\mathrm{poll}}, w^{\mathrm{fix}}) \, \big\|\nabla_\theta \log \pi_\theta(w^{\mathrm{fix}} \mid s^{\mathrm{poll}})\big\|_2^2
$$
Integrating this lightweight imitation term with outcome GRPO produces the composite agent objective:
$$
J_{\mathrm{G\text{-}GRPO}}^{\mathrm{rec}}(\theta) = J_{\mathrm{GRPO}}^{\mathrm{rec}}(\theta) + \lambda J_{\mathrm{guide}}(\theta), \quad \text{where } J_{\mathrm{guide}}(\theta) = \mathbb{E}\big[\log \pi_\theta(w^{\mathrm{fix}}_\theta \mid s^{\mathrm{poll}})\big]
$$
This auxiliary signal supplies the initial momentum required to sample successful rollouts; once recoveries occur naturally in rollout groups, outcome-based RL takes over, achieving fast learning without distorting pretrained representation geometry.

### Loss & Training
All models (1.5B to 8B) are optimized using AdamW in bfloat16 precision with gradient checkpointing, a cosine learning rate schedule peaking at $3 \times 10^{-6}$ following a 10% warmup, and gradient clipping at 1.0. For Qwen3-8B, LoRA adapters (rank $r=64$) are placed on attention and MLP projection layers to enable training on 4×A100 GPUs without distributed tensor parallelism. GRPO rollouts use group size $G=64$, temperature 0.7, top-$k=50$, top-$p=1.0$, and clipping parameter $\epsilon=0.2$. The guidance weight $\lambda$ is initialized to 0.07 for 1.5B/4B models and 0.04 for 8B models, linearly decaying to 0 during final training steps. Optimization follows a blocked alternating schedule: 5 consecutive optimizer steps on the agent with the polluter frozen, followed by 5 steps on the polluter treating the agent's rollout as an external environment transition.

## Key Experimental Results

### Main Results
GASP was evaluated across four open-weight backbones (1.5B to 8B) on five core capabilities: Clean Accuracy (GSM8K under standard prompting), Recoverability (GSM8K under corrupted conditioning created by a held-out GPT-5 polluter), Diagnosability (MR-GSM8K and MHPP coding subset reporting first-error-step identification and explanation accuracy $ACC_{\mathrm{reason}}$), Reliability (RUPBench GSM8K and CommonsenseQA under lexical/syntactic/semantic perturbations), and Self-Revision ($\Delta$GSM8K post-hoc improvement when prompted with the model's own incorrect solution).

The table below presents pass@1 evaluations on the clean-solved subset across 3 independent training runs (mean ± std):

| Model | Method | Clean Acc (GSM8K) | Recoverability (GSM8K) | Diagnosability (MR-GSM8K) | Diagnosability (MHPP) | Reliability (GSM8K) | Reliability (CQA) | Self-Rev (ΔGSM8K) | Avg Score |
|---|---|---|---|---|---|---|---|---|---|
| **R1-Distill-Qwen-1.5B** | Initial ckpt | 58.7 | 12.4 | 12.1 | 8.4 | 24.3 | 16.2 | 0.2 | 18.9 |
| | Unguided ASP | 60.2±1.6 | 34.4±4.5 | 15.8±2.1 | 11.2±1.8 | 38.7±2.3 | 19.5±2.1 | 2.1±0.3 | 26.0 |
| | Teacher Guided (GASP-T) | 65.8±1.7 | 52.7±4.2 | 24.1±2.2 | 17.3±1.9 | 57.5±2.7 | 28.8±2.3 | 2.8±0.4 | 35.6 |
| | **GASP (Ours)** | **70.3±2.4** | **95.6±2.2** | **87.4±3.1** | **82.1±3.5** | **91.2±2.8** | **91.7±2.9** | **6.1±0.5** | **74.9** |
| **DeepScaleR-1.5B** | Initial ckpt | 67.9 | 14.3 | 13.8 | 9.1 | 25.6 | 17.4 | 0.2 | 21.2 |
| | Unguided ASP | 69.2±1.2 | 36.7±5.1 | 18.3±2.4 | 13.5±2.0 | 41.4±2.5 | 22.1±2.3 | 1.9±0.3 | 29.0 |
| | Teacher Guided (GASP-T) | 70.8±1.4 | 56.0±4.6 | 27.8±2.6 | 20.6±2.1 | 61.8±2.9 | 33.1±2.5 | 2.6±0.4 | 39.1 |
| | **GASP (Ours)** | **72.4±2.1** | **98.6±1.1** | **90.2±2.7** | **85.8±3.2** | **94.3±2.1** | **92.6±2.4** | **8.2±0.6** | **77.4** |
| **Qwen3-4B** | Initial ckpt | 77.2 | 13.8 | 15.4 | 11.2 | 27.9 | 19.8 | 2.3 | 23.9 |
| | Unguided ASP | 79.2±1.1 | 40.5±5.2 | 22.7±2.6 | 17.9±2.3 | 45.6±2.8 | 26.3±2.5 | 4.6±0.5 | 33.8 |
| | Teacher Guided (GASP-T) | 81.4±1.2 | 61.4±4.0 | 34.9±2.7 | 27.4±2.4 | 67.5±2.6 | 39.1±2.7 | 6.3±0.6 | 45.4 |
| | **GASP (Ours)** | **82.9±1.9** | **98.2±1.2** | **92.8±2.3** | **88.5±2.9** | **96.1±1.8** | **94.7±2.1** | **9.3±0.7** | **80.4** |
| **Qwen3-8B (LoRA)** | Initial ckpt | 84.9 | 14.7 | 18.2 | 13.5 | 33.3 | 22.1 | 4.2 | 27.3 |
| | Unguided ASP | 87.3±1.5 | 44.4±2.1 | 26.9±2.8 | 21.4±2.5 | 59.8±2.9 | 30.2±2.7 | 6.4±0.6 | 39.5 |
| | Teacher Guided (GASP-T) | 89.9±1.6 | 66.9±2.4 | 40.7±2.9 | 32.5±2.6 | 88.6±2.7 | 44.1±2.6 | 8.8±0.7 | 53.2 |
| | **GASP (Ours)** | **93.7±3.2** | **98.7±0.8** | **95.1±1.9** | **91.6±2.4** | **97.8±1.1** | **96.3±1.6** | **10.7±0.8** | **83.4** |

### Ablation Study
To dissect the roles of the adversarial self-play dynamic and the guidance source, experiments on the full, unfiltered benchmark suites evaluated variations including fixed-rule polluters (GASP-p-fixed), an external GPT-5 polluter (GASP-p-gpt-5), teacher guidance (GASP-T), and unguided self-play (ASP):

| Configuration | Recoverability (GSM8K) | Diagnosability (MR-GSM8K) | Diagnosability (MHPP) | Reliability (GSM8K) | Reliability (CQA) | Benchmark Avg |
|---|---|---|---|---|---|---|
| **R1-Distill-Qwen-1.5B Initial** | 9.8 | 4.5 | 2.9 | 33.3 | 37.1 | 17.5 |
| Outcome-only ASP (no guidance) | 26.3±1.8 | 11.2±0.7 | 5.2±0.4 | 44.4±1.9 | 45.3±1.8 | 26.5 |
| Fixed Polluter (GASP-p-fixed) | 30.8±1.6 | 13.0±1.0 | 6.0±0.5 | 52.0±2.0 | 53.5±1.9 | 31.1 |
| Teacher Guidance (GASP-T) | 35.5±1.5 | 15.1±1.2 | 7.0±0.6 | 59.9±2.1 | 61.2±2.0 | 35.7 |
| External Polluter (GASP-p-gpt-5) | 74.2±1.3 | 40.8±1.9 | 15.4±1.1 | 63.9±2.2 | 64.0±2.0 | 51.7 |
| **Full GASP (Self-Guided + Co-learning)** | **78.5±1.2** | **43.7±2.1** | **16.9±1.2** | **64.8±2.3** | **64.7±2.1** | **53.7** |
| **Qwen3-8B (LoRA) Initial** | 7.2 | 16.2 | 8.2 | 53.6 | 69.9 | 31.0 |
| Outcome-only ASP (no guidance) | 34.4±2.3 | 28.7±1.9 | 14.4±1.2 | 69.9±2.6 | 85.4±2.1 | 46.6 |
| Fixed Polluter (GASP-p-fixed) | 40.2±1.7 | 33.0±1.6 | 16.6±1.3 | 79.8±2.0 | 90.5±1.6 | 52.0 |
| Teacher Guidance (GASP-T) | 46.4±1.6 | 38.7±2.0 | 19.4±1.7 | 89.0±1.9 | 94.0±1.5 | 57.5 |
| External Polluter (GASP-p-gpt-5) | 83.0±0.8 | 68.5±2.0 | 50.5±2.4 | 89.5±1.6 | 94.5±1.3 | 77.2 |
| **Full GASP (Self-Guided + Co-learning)** | **85.7±0.7** | **72.7±2.1** | **54.1±2.8** | **89.8±1.5** | **94.8±1.2** | **79.4** |

### Key Findings
- **Elimination of Context Gullibility**: On problems the base models solve with 100% confidence, initial models suffered catastrophic recovery rates of only 12.4%–14.7% when exposed to a misleading intermediate step. GASP elevates recoverability to 95.6%–98.7%, demonstrating that models actively learn to verify assertions rather than passively extrapolating corrupted context.
- **Cross-Domain Meta-Reasoning Transfer**: Despite training strictly on mathematical derivations without exposure to programming syntax or specialized diagnostic formatting, GASP boosts first-error identification and explanation accuracy ($ACC_{\mathrm{reason}}$) on MHPP code solutions from 8.4%–13.5% up to 82.1%–91.6%. Similarly, self-revision capability ($\Delta$GSM8K) increases dramatically from negligible baselines (0.2%–4.2%) to 6.1%–10.7%, indicating the emergence of generalized error-checking heuristics.
- **Clean Accuracy Gains (No Robustness Tax)**: Unlike conventional adversarial defenses that trade clean performance for robustness, GASP consistently improves clean GSM8K accuracy across all model sizes (e.g., R1-1.5B jumps from 58.7% to 70.3%, Qwen3-8B from 84.9% to 93.7%). Qualitative traces reveal that the agent adopts cautious internal verification habits that systematically suppress careless arithmetic errors.
- **Preservation of Representation Geometry**: PCA-based layer-wise tracking reveals that external teacher guidance (GASP-T) causes large centroid displacement $d^{(\ast)}$ away from the base representations, causing performance degradation on TruthfulQA. In contrast, in-distribution self-guidance exhibits minimal representation shift, preserving general QA capabilities while accelerating convergence.

## Highlights & Insights
- **Turning Vulnerability into an Autonomic Training Engine**: Instead of treating context-following susceptibility as an alignment defect to be suppressed via prompt tuning, GASP recognizes that error generation and error susceptibility are dual sides of the same autoregressive coin, framing them into a zero-sum self-play game requiring zero human annotations.
- **Theoretical Grounding of In-Distribution Imitation**: Through first-order Taylor expansion and a synthetic maze navigation analogue, the authors demonstrate why behavioral cloning of off-distribution teacher trajectories yields noisy gradients and representational collapse under low-likelihood regimes, proving that student-anchored self-repairs deliver optimal first-order policy ascent.
- **Broadly Reusable Off-Trajectory Recovery Paradigm**: The "corrupt context $\to$ in-distribution repair guidance $\to$ verifiable terminal reinforcement" blueprint offers immediate applicability beyond math reasoning, extending directly to agentic long-horizon replanning, multi-agent debate verification, and automated code debugging.

## Limitations & Future Work
- **Increased Training Sample Complexity**: Alternating between polluter and agent rollouts combined with a group size of $G=64$ increases training compute and token consumption by roughly 2× to 3× compared to standard single-turn RLVR pipelines.
- **Reliance on Verifiable Terminal Oracles**: The framework assumes programmatic ground-truth verifiability (exact numerical values or unit tests). Extending GASP to open-ended conversational domains, narrative writing, or tasks lacking objective verifiers remains an open research challenge.
- **Future Directions**: Exploring dynamic adaptive truncation schedules $\alpha$ to focus corruptions on critical decision branch-points; extending the single-turn repair mechanism to multi-turn interactive adversarial dialogue.

## Related Work & Insights
- **vs SCoRe (Kumar et al., 2024)**: SCoRe trains multi-turn self-correction using self-generated second-turn attempts, but relies on passive unguided trial-and-error; GASP actively deploys an adversarial polluter to discover vulnerability frontiers and applies in-distribution repair guidance to jumpstart sparse recovery signals.
- **vs Self-Play Fine-Tuning (SPIN, Chen et al., 2024)**: Traditional language self-play methods compare model outputs against static human demonstration datasets; GASP aligns with the RLVR paradigm, leveraging terminal verifiers and intermediate reasoning corruptions to achieve adversarial post-training.
- **vs Teacher-Guided Distillation**: Conventional approaches employ proprietary frontier models (e.g., GPT-5) to generate synthetic correction demonstrations; this paper reveals the fundamental optimization limitations and latent representational drift inherent to off-distribution teacher data, championing model-native repairs as a superior alternative.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ [Flawlessly synthesizes RLVR, adversarial self-play, and in-distribution guidance into an elegant zero-annotation framework]
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ [Extensive evaluations across 4 architectures, 5 robustness dimensions, synthetic maze analogues, and PCA representation drift]
- Writing Quality: ⭐⭐⭐⭐⭐ [Clear mathematical derivations, tightly articulated motivation, and seamless narrative progression]
- Value: ⭐⭐⭐⭐⭐ [Provides a crucial blueprint for addressing inverse scaling and gullibility in next-generation large reasoning models]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] World Models as Adversaries: Multi-Agent Self-Play Fine-Tuning for Robust Motion Planning](https://en.papernotes.org/NeurIPS2026/autonomous_driving/world_models_as_adversaries_multi-agent_self-play_fine-tuning_for_robust_motion_/)
- [\[NeurIPS 2026\] Teach-to-Reason: Competition-Guided Reasoning with a Self-Improving Teacher](https://en.papernotes.org/NeurIPS2026/medical_imaging/teach-to-reason_competition-guided_reasoning_with_a_self-improving_teacher/)
- [\[NeurIPS 2026\] Recon: Reconstruction-Guided Reasoning Synthesis for User Modeling](https://en.papernotes.org/NeurIPS2026/llm_reasoning/recon_reconstruction-guided_reasoning_synthesis_for_user_modeling/)
- [\[NeurIPS 2026\] Transferable SCF-Acceleration through Solver-Aligned Initialization Learning](https://en.papernotes.org/NeurIPS2026/others/transferable_scf-acceleration_through_solver-aligned_in/)
- [\[NeurIPS 2026\] Learning Scenario Reduction for Two-Stage Robust Optimization with Discrete Uncertainty](https://en.papernotes.org/NeurIPS2026/others/learning_scenario_reduction_for_two-stage_robust_optimization_with_discrete_unce/)

</div>

<!-- RELATED:END -->
