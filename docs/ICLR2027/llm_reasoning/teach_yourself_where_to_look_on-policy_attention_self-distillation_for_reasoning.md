---
title: >-
  [Paper Note] Teach Yourself Where to Look: On-Policy Attention Self-Distillation for Reasoning
description: >-
  [ICLR 2027][LLM Reasoning][On-Policy Self-Distillation] OPASD adds solution-conditioned attention distillation via student-support projection to OPSD, improving Qwen3 math accuracy by 4.98-8.40 points while cutting rollout tokens by 73.9% and training 1.53x faster.
tags:
  - ICLR 2027
  - LLM Reasoning
  - On-Policy Self-Distillation
  - Attention Distillation
  - Mathematical Reasoning
date: 2026-12-19
content_hash: 4af4601b40b938ac
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_reasoning/teach_yourself_where_to_look_on-policy_attention_self-distillation_for_reasoning/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_reasoning/teach_yourself_where_to_look_on-policy_attention_self-distillation_for_reasoning/) for clean math rendering, diagrams, and cross-venue search.

# Teach Yourself Where to Look: On-Policy Attention Self-Distillation for Reasoning

**Conference**: ICLR 2027  
**arXiv**: [2609.33200](https://arxiv.org/abs/2609.33200)  
**OpenReview**: [https://openreview.net/forum?id=3GvThWswFd](https://openreview.net/forum?id=3GvThWswFd)  
**Area**: Reasoning  
**Keywords**: On-Policy Self-Distillation, Attention Distillation, Privileged Information, Mathematical Reasoning, LLM Post-Training  
**Web**: [https://en.papernotes.org/ICLR2027/llm_reasoning/teach_yourself_where_to_look_on-policy_attention_self-distillation_for_reasoning/](https://en.papernotes.org/ICLR2027/llm_reasoning/teach_yourself_where_to_look_on-policy_attention_self-distillation_for_reasoning/)  

## TL;DR
This paper introduces On-Policy Attention Self-Distillation (OPASD), which projects and renormalizes a privileged teacher's solution-conditioned attention onto student-visible positions to supervise where the student attends, outperforming token-only OPSD by 4.98–8.40 percentage points across three Qwen3 scales while reducing rollout tokens by 73.9% and speeding up training by 1.53x.

## Background & Motivation
Post-training language models for complex reasoning requires supervision that is both dense and aligned with the model's own generated trajectories. Reinforcement learning with verifiable rewards (RLVR) learns on-policy from self-generated rollouts but typically provides only a sparse response-level reward with limited guidance for individual token decisions. On-policy distillation (OPD) supplies dense next-token supervision at every prefix of a student rollout, and on-policy self-distillation (OPSD) eliminates the separate teacher by initializing both student and privileged teacher from the same checkpoint—the student generates reasoning from the problem alone, while the frozen teacher evaluates the same trajectory with access to a verified reference solution.

Despite its density, OPSD transfers privileged knowledge exclusively through next-token distributions, teaching the student *what* to predict without guiding *where* to attend in the preceding context. In multi-step mathematical reasoning, later deductions critically depend on constraints and intermediate results established earlier; without contextual focus, token-only OPSD suffers from severe response-length inflation, repetitive uncertainty verbalization (such as frequent `wait` and `maybe` loops), and validation degradation. Extending OPSD to attention alignment is nontrivial because, unlike next-token distributions that share a common vocabulary, attention distributions live over different context positions: the privileged teacher can assign attention mass to reference-solution tokens absent from the student's context. Directly matching them forces the student onto unobservable positions, while simply dropping those positions leaves the teacher's distribution unnormalized—creating an attention-support mismatch.

The authors' angle is to preserve the teacher's solution-conditioned preference over shared context while mapping it cleanly onto positions the student can actually observe. **Core idea: augment token-level OPSD with final-layer attention distillation by restricting the frozen privileged teacher's head-averaged attention to student-visible positions, renormalizing it into a valid target distribution, and aligning it with student attention via generalized Jensen-Shannon divergence along the same on-policy rollout.**

## Method

### Overall Architecture
OPASD adds an attention-supervision branch to privileged on-policy self-distillation without introducing a separate teacher model or changing inference-time inputs. In each training step, the student samples an on-policy reasoning trajectory $\hat{y}$ conditioned only on the problem $x$; both the student and the frozen initial teacher (which additionally sees the verified solution $y^\star$) then evaluate $\hat{y}$ to produce per-step next-token distributions and final-layer head-averaged attention distributions. To bridge the context difference, OPASD projects teacher attention onto the student-visible support, aligns it with student attention via generalized JSD, and combines this loss with the token-level distillation objective while backpropagating gradients only through the student.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Problem x and Verified Solution y*"] --> B["Student On-Policy Rollout y_hat<br/>conditioned on x only"]
    B --> C["Dual Evaluation on y_hat<br/>Student(x, y_hat) vs Frozen Teacher(x, y*, y_hat)"]
    C --> D["Student-Support Projection<br/>mask solution positions and renormalize"]
    D --> E["Generalized JSD Final-Layer Attention Alignment<br/>align head-averaged attention"]
    C --> F["Token-Level Forward KL Distillation<br/>with per-token clipping"]
    E --> G["Joint On-Policy Token and Attention Self-Distillation<br/>weighted loss updating student LoRA only"]
    F --> G
```

### Key Designs

**1. Student-Support Projection: Resolving the Attention-Support Mismatch Between Privileged Teacher and Student**

At reasoning step $t$, the student's visible support $V_t^S$ covers only the problem and generated prefix, whereas the privileged teacher's support $V_t^T = V_t^S \cup \mathcal{P}$ includes reference-solution positions $\mathcal{P}$. Redistributing the teacher's excluded mass onto shared prompt tokens distorts the teacher's relative emphasis across visible positions, while dropping $\mathcal{P}$ without renormalization breaks probability validity.

OPASD averages attention weights across all heads of the final transformer layer for both student and teacher, then restricts the teacher's attention row $A_t^T$ to student-visible positions $i \in V_t^S$ and renormalizes by the remaining visible mass:

$$\widetilde{A}_t^T(i) = \frac{A_t^T(i)}{\sum_{j \in V_t^S} A_t^T(j)}, \quad i \in V_t^S$$

Even though positions in $\mathcal{P}$ are removed, $A_t^T$ is still computed under the full privileged context $(x, y^\star, \hat{y}_{<t})$, so $\widetilde{A}_t^T$ retains solution-conditioned guidance on which earlier problem constraints and intermediate steps matter most. Moreover, rescaling by a single normalizing constant preserves the exact ratio of teacher attention between any two visible positions. In Appendix O (Theorem O.2), the authors prove that among all distributions supported on $V_t^S$, $\widetilde{A}_t^T$ uniquely minimizes the generalized JSD to the full teacher attention $A_t^T$, explaining its empirical superiority over redistribution heuristics.

**2. Generalized JSD Final-Layer Attention Alignment: Transferring Contextual Focus with a Bounded Symmetric Divergence**

Once both attention distributions share the support $V_t^S$, choosing the divergence and target depth determines how cleanly contextual guidance transfers. Forward KL encourages overly broad mode-covering attention, whereas reverse KL risks collapsing onto a few sharp peaks; likewise, equally supervising earlier intermediate layers pulls gradients toward coarser representations that are less aligned with the immediate next-token decision.

OPASD aligns only the final transformer layer's head-averaged attention using the generalized Jensen-Shannon divergence (with $\beta = 0.5$ by default). Defining the mixture $M_t^{(\beta)} = \beta \widetilde{A}_t^T + (1-\beta) A_t^S$, the per-step attention loss is:

$$\ell_{\mathrm{attn}}(t) = \beta D_{\mathrm{KL}}\!\left(\widetilde{A}_t^T \,\|\, M_t^{(\beta)}\right) + (1-\beta) D_{\mathrm{KL}}\!\left(A_t^S \,\|\, M_t^{(\beta)}\right)$$

This symmetric, bounded objective balances mode-covering context retention with mode-seeking focus on decisive prior tokens. Restricting distillation to the final layer aligns attention directly on the refined representations feeding the output head, delivering higher accuracy while avoiding the memory and compute overhead of multi-layer attention extraction.

**3. Joint On-Policy Token and Attention Self-Distillation: Balancing Prediction Accuracy, Stability, and Efficiency**

Because token-only OPSD has no explicit outcome reward, matching local next-token probabilities alone fails to separate productive continuations from circular hedging, causing rollout lengths to balloon and accuracy to drift downward. Conversely, attention-only distillation already surpasses token-only OPSD but lacks direct vocabulary-level supervision for precise token prediction.

OPASD combines the trajectory-averaged token-level forward KL loss $\mathcal{L}_{\mathrm{tok}}$ with the attention-level JSD loss $\mathcal{L}_{\mathrm{attn}}$ via $\mathcal{L} = \mathcal{L}_{\mathrm{tok}} + \lambda_{\mathrm{attn}} \mathcal{L}_{\mathrm{attn}}$ (with $\lambda_{\mathrm{attn}} = 0.5$). It also replaces OPSD's point-wise vocabulary clipping with per-token KL clipping (threshold 0.05) so that strong teacher token preferences are not truncated before balancing against the attention term. Although attention supervision increases per-token actor-update time from 0.07 ms to 0.12 ms, keeping reasoning trajectories focused prevents length explosion and cuts total generated rollout tokens by 73.9%, yielding faster end-to-end training and lower compute overall.

### Loss & Training
- **Joint Objective**: $\mathcal{L} = \mathcal{L}_{\mathrm{tok}} + \lambda_{\mathrm{attn}} \mathcal{L}_{\mathrm{attn}}$ with $\lambda_{\mathrm{tok}} = 1.0$ and $\lambda_{\mathrm{attn}} = 0.5$; $\mathcal{L}_{\mathrm{tok}}$ uses full-vocabulary forward KL (distillation temperature 1.1, per-token clipping 0.05), and $\mathcal{L}_{\mathrm{attn}}$ uses symmetric JSD ($\beta = 0.5$) on final-layer head-averaged attention.
- **Teacher-Student Setup**: Both initialize from the same instruction-tuned Qwen3 checkpoint. The privileged teacher stays frozen with Thinking Mode enabled, while the student trains with Thinking Mode disabled (and is evaluated with Thinking Mode enabled). Only student LoRA adapters ($r = 64$, $\alpha = 128$ on `q/k/v/o/gate/up/down_proj`) receive gradients.
- **Training & Evaluation Protocol**: Trained on OpenThoughts-Math-30K (OPSD split) with AdamW, learning rate $5\times 10^{-6}$, effective batch size 64, for 200 steps (max prompt 2,048, max completion 8,192, sampling $T = 1.1$, top-$p = 0.95$, top-$k = 20$). Evaluation uses max 16,384 new tokens, $T = 0.6$, and 12 samples per prompt (Avg@12).

## Key Experimental Results

### Main Results
Across four competition-level mathematical reasoning benchmarks (AIME 2024/2025/2026, HMMT 2025), OPASD consistently outperforms both the instruction-tuned Base model and token-only OPSD across all three Qwen3 scales (Avg@12 accuracy, %):

| Model Scale | Method | AIME24 | AIME25 | AIME26 | HMMT25 | Average | Gain vs. OPSD |
|-------------|--------|--------|--------|--------|--------|---------|---------------|
| Qwen3-8B | Base | 60.83 | 48.89 | 51.39 | 29.17 | 47.57 | - |
| Qwen3-8B | OPSD | 59.16 | 51.97 | 53.33 | 33.33 | 49.45 | - |
| Qwen3-8B | **OPASD** | **67.50** | **57.22** | **61.11** | **35.83** | **55.42** | **+5.97** |
| Qwen3-4B | Base | 58.33 | 47.50 | 51.11 | 30.27 | 46.80 | - |
| Qwen3-4B | OPSD | 51.11 | 43.88 | 46.11 | 28.33 | 42.36 | - |
| Qwen3-4B | **OPASD** | **63.33** | **50.27** | **55.56** | **33.89** | **50.76** | **+8.40** |
| Qwen3-1.7B | Base | 33.61 | 30.28 | 31.94 | 19.17 | 28.75 | - |
| Qwen3-1.7B | OPSD | 36.70 | 28.33 | 32.78 | 18.33 | 29.04 | - |
| Qwen3-1.7B | **OPASD** | **43.05** | **35.27** | **34.44** | **23.33** | **34.02** | **+4.98** |

### Ablation Study
Systematic ablations on Qwen3-1.7B covering distillation objectives, privileged-attention handling, divergence choice, loss weight, and layer depth (Avg@12 accuracy, %):

| Dimension | Config | AIME24 | AIME25 | AIME26 | HMMT25 | Average | Note |
|-----------|--------|--------|--------|--------|--------|---------|------|
| Objective | Token only (OPSD, point-wise clip) | 36.70 | 28.33 | 32.78 | 18.33 | 29.04 | original OPSD baseline |
| Objective | Token only (OPSD, per-token clip) | 35.83 | 29.56 | 32.80 | 18.16 | 29.09 | matched clipping confirms gains come from attention |
| Objective | Attention only | 40.56 | 30.27 | 33.61 | 19.44 | 30.97 | beats token-only OPSD by +1.93 alone |
| Objective | **Token + Attention (OPASD)** | **43.05** | **35.27** | **34.44** | **23.33** | **34.02** | complementary signals (+3.05 to +4.98) |
| Privileged Mass | Redistribution | 40.00 | 31.38 | 34.44 | 19.72 | 31.39 | distorts relative visible weights |
| Privileged Mass | Shuffled Redistribution | 42.22 | 31.67 | 33.89 | 20.83 | 32.15 | adds arbitrary noise |
| Privileged Mass | **Student-Support Projection** | **43.05** | **35.27** | **34.44** | **23.33** | **34.02** | preserves ratios and is JSD-optimal |
| Divergence ($\lambda_{\mathrm{attn}}=1.0$) | FKL / RKL / **JSD** | 39.72 / 40.83 / **41.94** | 33.05 / 32.22 / **32.50** | 33.05 / **35.83** / **35.83** | **21.11** / 20.56 / **21.11** | 31.73 / 32.36 / **32.85** | symmetric bounded JSD outperforms FKL/RKL |
| Weight $\lambda_{\mathrm{attn}}$ | 0.25 / **0.5** / 1.0 / 2.0 | **43.33** / 43.05 / 41.94 / 39.44 | 34.16 / **35.27** / 32.50 / 32.28 | 35.56 / 34.44 / **35.83** / 34.44 | 21.94 / **23.33** / 21.11 / 21.11 | 33.75 / **34.02** / 32.85 / 31.82 | overly large weights dilute token supervision |
| Layer Depth | **1 layer** / 2 layers / 3 layers | **43.05** / 41.13 / 39.44 | **35.27** / 34.57 / 30.83 | **34.44** / 33.36 / 33.88 | **23.33** / 21.11 / 20.00 | **34.02** / 32.54 / 31.04 | final layer alone aligns best with prediction head |

Training efficiency and stability comparison on Qwen3-4B (200 steps on 4x H100 GPUs):

| Metric | OPSD | OPASD | Delta |
|--------|------|-------|-------|
| Average Avg@12 (%) | 42.36 | **50.76** | +8.40 |
| Average Pass@1 / Pass@12 (%) | 30.21 / 56.51 | **48.33** / **63.82** | +18.12 / +7.31 |
| Wall-clock training time (h) | 8.04 | **5.27** | **1.53x speedup** |
| Total generated rollout tokens | 59.73M | **15.58M** | **-73.9%** |
| Estimated compute / peak GPU memory | baseline | lower on both | **-72.6% / -11.9%** |
| Validation accuracy spread (pts) | 10.76 | **2.22** | much higher stability |
| Epistemic marker shift vs. Base | +70.9% | **+4.4%** | prevents repetitive hedging |

### Key Findings
- **Attention supervision drives both accuracy and stability**: Holding per-token clipping fixed, token-only OPSD scores 29.09% versus 34.02% for OPASD, and attention-only distillation (30.97%) already beats token-only OPSD. On Qwen3-4B, token-only OPSD actually degrades below the Base model (42.36 vs. 46.80), whereas OPASD improves it to 50.76.
- **Preventing length inflation yields a counterintuitive efficiency win**: During OPSD training, rollout length balloons from 1.1K to 6.1K tokens with heavy uncertainty loops (`wait` occurs 7.42 times per 1K tokens vs. 3.58 for OPASD). OPASD keeps rollouts concise (1.0K–1.6K tokens) while increasing explicit verification (`check` at 1.21 vs. 0.46 per 1K tokens), achieving Pareto dominance in accuracy, wall-clock time, compute, and peak memory.
- **Robust across seeds and inference budgets**: Across three random seeds on Qwen3-4B, OPASD averages $50.88 \pm 0.14$ (95% CI $[50.53, 51.24]$). Across test-time generation budgets of 16K, 28K, and 38K tokens, OPASD outperforms OPSD by +8.40, +6.25, and +5.81 points, with a +18.12-point jump in Pass@1 showing stronger single-trajectory reliability rather than reliance on repeated sampling.

## Highlights & Insights
- **Simple projection backed by a clean optimality theorem**: Instead of adding a learned cross-context projector to bridge privileged and student contexts, OPASD simply masks solution positions and renormalizes. Theorem O.2 proves this is the unique generalized-JSD minimizer over the student-visible support, uniting implementation simplicity with theoretical grounding.
- **Adding supervision reduces total compute by 72.6%**: While an auxiliary attention loss increases per-token update cost slightly, the paper shows that rollout-length explosion is the dominant cost driver in on-policy self-distillation. Teaching the model where to look eliminates unproductive detours and cuts generated rollout tokens by nearly three-quarters.
- **Diagnostic epistemic-marker analysis and transferability**: Separating uncertainty/hedging markers (`wait`, `maybe`, `alternatively`) from verification (`check`) gives a practical lens for diagnosing CoT degradation during post-training. The student-support projection naturally transfers to RAG distillation, tool-use distillation, or environment-privileged agent training where the teacher observes extra context unavailable at test time.

## Limitations & Future Work
- **Narrow model family and domain scope**: All experiments evaluate Qwen3 (1.7B/4B/8B) on competition mathematics. Generalization to other architectures (such as Llama or MLA-based models) and non-math reasoning domains like coding or scientific QA remains untested.
- **Frozen teacher and full-attention extraction overhead**: The privileged teacher stays frozen at initialization throughout training; how attention supervision interacts with EMA teachers or periodic teacher updates is left open. Extracting full final-layer attention matrices may also require memory-efficient approximations when scaling to very long contexts (32K–128K) under FlashAttention.
- **Future directions**: Promising extensions include combining OPASD with outcome/process rewards to guard against teacher errors on long prefixes, and selectively distilling reasoning-critical attention heads rather than uniformly averaging all final-layer heads.

## Related Work & Insights
- **vs OPSD (Zhao et al., 2026)**: OPSD introduces privileged on-policy self-distillation using next-token distributions alone, which suffers from length inflation and late-training degradation. OPASD adds projected final-layer attention alignment on the same data and budget, simultaneously improving accuracy, stability, and training speed.
- **vs OPRD (Yang et al., 2026b)**: OPRD aligns teacher and student hidden representations along on-policy trajectories, but hidden-state matching does not explicitly direct contextual attention over prior steps. OPASD directly supervises attention distributions and explicitly resolves the privileged-solution support mismatch.
- **vs OISD (Liu et al., 2026)**: OISD performs internal attention self-distillation from a detached final layer to intermediate layers over an identical context without privileged solutions. OPASD instead transfers solution-conditioned attention across mismatched teacher-student supports.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Identifies the attention-support mismatch in privileged on-policy self-distillation and resolves it with a clean, theoretically optimal projection.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Strong coverage across three scales, four hard math benchmarks, comprehensive ablations, multi-seed runs, inference budgets, and compute/behavioral analyses; broader model families and tasks would make it complete.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear narrative progression, restrained and readable math, and tight alignment between behavioral diagnostics and empirical claims.
- Value: ⭐⭐⭐⭐⭐ Lightweight to adopt with zero inference overhead and substantial training speedups, making it immediately practical for reasoning post-training and privileged self-distillation.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Waypoint-OPD: Transferring RL-Induced Policy Shifts via Gated On-Policy Distillation](waypoint-opd_transferring_rl-induced_policy_shifts_via_gated_on-policy_distillat.md)
- [\[ICLR 2027\] The Missing Primitive: Diagnosing and Repairing Mathematical Reasoning in Large Language Models](the_missing_primitive_diagnosing_and_repairing_mathematical_reasoning_in_large_l.md)
- [\[EMNLP 2026\] Where to Look and What to Use: Retrieve–Localize–Generate for Long-Term Conversational Memory Question Answering](../../EMNLP2026/llm_reasoning/where_to_look_and_what_to_use_retrieve_localize_generate_for_l.md)
- [\[ICLR 2026\] Where Did This Sentence Come From? Tracing Provenance in LLM Reasoning Distillation](../../ICLR2026/llm_reasoning/where_did_this_sentence_come_from_tracing_provenance_in_llm_reasoning_distillati.md)
- [\[ICML 2026\] The Role of Feedback Alignment in Self-Distillation](../../ICML2026/llm_reasoning/the_role_of_feedback_alignment_in_self-distillation.md)

</div>

<!-- RELATED:END -->
