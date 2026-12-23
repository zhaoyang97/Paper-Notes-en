---
title: >-
  [Paper Note] The Missing Primitive: Diagnosing and Repairing Mathematical Reasoning in Large Language Models
description: >-
  [ICLR 2027][LLM Reasoning][Mathematical Primitive] Introduces the Prim benchmark to diagnose structural mathematical understanding across four dimensions and Absorb, a primitive-privileged on-policy self-distillation method with bounded override that improves average math reasoning by 2.42 to 4.48 points.
tags:
  - ICLR 2027
  - LLM Reasoning
  - Mathematical Primitive
  - On-Policy Self-Distillation
  - Mathematical Reasoning
date: 2026-12-19
content_hash: 2b7656e34c1bc92e
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_reasoning/the_missing_primitive_diagnosing_and_repairing_mathematical_reasoning_in_large_l/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_reasoning/the_missing_primitive_diagnosing_and_repairing_mathematical_reasoning_in_large_l/) for clean math rendering, diagrams, and cross-venue search.

# The Missing Primitive: Diagnosing and Repairing Mathematical Reasoning in Large Language Models

**Conference**: ICLR 2027  
**arXiv**: [2610.02191](https://arxiv.org/abs/2610.02191)  
**OpenReview**: [https://openreview.net/forum?id=PFjdmSCPA4](https://openreview.net/forum?id=PFjdmSCPA4)  
**Code**: [https://taco-group.github.io/Math-Primitive/](https://taco-group.github.io/Math-Primitive/)  
**Area**: LLM Reasoning  
**Keywords**: Mathematical Reasoning, Mathematical Primitive, Structural Understanding Diagnosis, On-Policy Self-Distillation, Bounded Override  
**Web**: [https://en.papernotes.org/ICLR2027/llm_reasoning/the_missing_primitive_diagnosing_and_repairing_mathematical_reasoning_in_large_l/](https://en.papernotes.org/ICLR2027/llm_reasoning/the_missing_primitive_diagnosing_and_repairing_mathematical_reasoning_in_large_l/)  

## TL;DR
This paper introduces the Mathematical Primitive and the four-dimensional diagnostic benchmark Prim to show that independent structural discovery is the primary bottleneck in LLM mathematical reasoning, and proposes Absorb, a primitive-privileged on-policy self-distillation method with bounded override that improves average math benchmark accuracy by 2.42 to 4.48 points across Qwen3.5 scales.

## Background & Motivation
Frontier large language models (LLMs) have achieved striking progress on competition-level and research-level mathematics, yet evaluation remains anchored almost exclusively to outcome-level metrics such as final-answer accuracy or formal proof verifiability. Correct outcomes do not guarantee genuine structural understanding: models can reach valid answers via specious deductions, or conversely identify sound high-level proof strategies while failing in low-level algebraic execution. As generated reasoning chains grow longer and more opaque, outcome-only scoring conflates discovering the organizing mathematical structure with executing procedural steps, leaving unclear where reasoning breaks down and how post-training should address it.

This tension becomes especially acute when attempting to repair mathematical reasoning through post-training. Open-ended advanced mathematical proofs typically lack algorithmically verifiable short answers, ruling out standard outcome-verified reinforcement learning (RLVR). Meanwhile, standard supervised fine-tuning (SFT) or on-policy self-distillation (OPSD) conditioned on full reference proofs often suffers from reasoning drift: repairs on previously failed problems are offset by regressions on problems the model already solved. Directly supervising models to output high-level structural summaries also transfers poorly to step-by-step problem solving due to objective mismatch.

This paper approaches the problem by decoupling structural mathematical understanding from procedural execution through a concise, non-procedural representation called the Mathematical Primitive, diagnosing which failures are most amenable to repair. **Core idea: supply Mathematical Primitives as privileged information to the teacher rather than as prediction targets for the student during on-policy self-distillation, and transfer this guidance selectively via a one-sided clamped reverse-KL bounded override mechanism so primitive-guided reasoning is internalized without requiring primitives at inference time.**

## Method

### Overall Architecture
The methodology links systematic diagnosis directly to targeted post-training repair. First, the authors formalize the Mathematical Primitive and build Prim to evaluate 12 open- and closed-source LLMs across Discovery, Generation, Digestion, and Execution, decomposing Generation failures into four quadrants to show that discovery-limited failures ($D^-E^+$) dominate and are most repairable. Second, motivated by these findings, they introduce Absorb on a corpus of open-ended Mathematics Ph.D. qualifying-exam proofs: the student rolls out solutions on-policy from the problem alone, while a same-base teacher conditioned on the one-sentence primitive provides token-level guidance filtered through a bounded override loss.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Math Problem x + Expert-Verified Solution y"] --> B["Mathematical Primitive and Four-Dimensional Prim Benchmark<br/>Discovery / Generation / Digestion / Execution"]
    B --> C["Failure Quadrant Decomposition and Repairability Diagnosis<br/>83.6% D-, D-E+ ~3x more repairable than D-E-"]
    C --> D["Primitives as Privileged Information in On-Policy Self-Distillation<br/>Student rolls out from x; teacher guides with x+p"]
    D --> E["One-Sided Bounded Override Mechanism<br/>Top-K reverse KL + upper clamp τ"]
    E --> F["Student Model Requiring No Primitives at Inference"]
```

### Key Designs

**1. Mathematical Primitive and Four-Dimensional Prim Benchmark: Decoupling structural understanding from procedural execution**

To uncover capability profiles masked by answer accuracy, the authors define a Mathematical Primitive as the compact, problem-specific conceptual observation that reveals why a problem is solvable—such as an invariant, a theorem condition, a witness construction, a dual representation, or a reduction—excluding generic advice ("use induction"), routine calculation, or full proofs. Primitives are anchored to a frozen taxonomy of 10 types routed into three families: Recast (reformulation, hidden structure, reduction, duality, theorem applicability), Witness (construction, extremal principle, invariant or monotonicity), and Argument (contradiction obstruction, strengthened induction). Built around this unit, Prim evaluates four complementary dimensions: Discovery (predicting the primitive from the problem alone), Generation (zero-shot CoT problem solving), Digestion (extracting the primitive from a complete correct solution), and Execution (solving the problem when conditioned on the primitive).

For benchmark curation, 200 text-only free-form exact-match math problems are sampled from HLE-Verified, annotated with initial primitives by GPT-5.4-High, and independently audited by three graduate-level math experts. Filtering removes 18 unsuitable items, corrects 15 residual official answer errors, and eliminates 4 answer-leaking primitives, leaving 182 curated problems. Predicted primitives are scored by GPT-5.4-High (temperature 0) against the gold primitive (using the reference solution only to recognize equivalent routes) via three verdicts: binary validity $V \in \{0, 1\}$, essential structure identification $\sigma_{\text{gate}} \in \{0, 0.5, 1\}$, and mechanism explanation $\sigma_{\text{mech}} \in \{0, 0.5, 1\}$:

$$\mathrm{Score} = V \cdot \sigma_{\text{gate}} \cdot \big(0.6 + 0.4 \cdot \sigma_{\text{mech}}\big), \quad \mathrm{PrimitiveAcc} = \mathbf{1}\left[\mathrm{Score} \geq \tau\right]$$

With threshold $\tau = 0.8$, judge-human agreement reaches 95.5% (Cohen's $\kappa = 0.91$) on a stratified blind audit of 200 pairs.

**2. Failure Quadrant Decomposition and Repairability Diagnosis: Pinpointing where post-training succeeds**

Aggregate scores alone do not identify which failures post-training can fix. The authors therefore partition all Generation failures by Discovery ($D$) and Execution ($E$) outcomes into four quadrants: discovery-limited ($D^-E^+$), capability-limited ($D^-E^-$), execution-limited ($D^+E^-$), and utilization-limited ($D^+E^+$). Across all evaluated models, 83.6% of failures fall into the $D^-$ regime, with a large share in $D^-E^+$—demonstrating that latent execution capacity already exists but remains inaccessible without the upstream primitive.

Controlled post-training probes with SFT and OPSD on 709 Ph.D. qualifying-exam problems across Qwen3.5 scales confirm that $D^-E^+$ failures are repaired at 20.4% (SFT) and 21.1% (OPSD), roughly three times the repair rates of $D^-E^-$ failures (6.8% and 8.2%). However, net Generation gains remain small or negative because post-training drift breaks previously solved problems. This finding dictates Absorb's twin goals: inject targeted primitive guidance while strictly limiting disruption to existing student reasoning.

**3. Primitives as Privileged Information in On-Policy Self-Distillation: Implicit internalization over explicit prediction**

Although missing primitives are the dominant bottleneck, directly training the student to generate primitives (via Primitive SFT or primitive-space rollouts) performs poorly and harms downstream solving due to mismatch between compact structural summarization and step-by-step derivation. Moreover, diagnostic post-training shows that Generation can be repaired substantially even when explicit Discovery barely moves, indicating that primitives can guide reasoning implicitly without being explicitly articulated.

Absorb initializes both student and teacher from the same base model. The student autoregressively generates on-policy solution rollouts conditioned only on the problem $x$, while the teacher shares the exact student prefix $\hat{y}_{<t}$ and additionally conditions on the one-sentence primitive $p$ as privileged information. Compared to standard OPSD that feeds the entire reference proof to the teacher, primitive conditioning supplies only the missing structural key without dictating execution steps the student can already handle, reducing teacher-student distribution clash.

**4. One-Sided Bounded Override Mechanism: Preserving positive guidance while capping suppression**

Even with primitive conditioning, unconstrained reverse KL induces severe privilege leakage on hard math problems: when the privileged teacher sharply suppresses a student-favored token using information unavailable at test time, aggressive negative updates destabilize the student's unassisted reasoning trajectory. Absorb enforces two asymmetric principles: positive teacher guidance (higher preference than the student) should transfer in full, whereas strong negative suppression of student-favored choices must be bounded.

Formally, let $\mathcal{S}_t$ denote the teacher's top-$K$ token support at step $t$, with $\bar{\pi}_S$ and $\bar{\pi}_T$ renormalized over $\mathcal{S}_t$. Absorb applies a one-sided upper clamp $\tau$ to each token's reverse-KL term:

$$\mathcal{L}_{\textsc{Absorb}} = \frac{1}{T}\sum_{t=1}^{T}\sum_{v\in\mathcal{S}_{t}}\min\left\{\bar{\pi}_{S}(v\mid\hat{y}_{<t},x)\log\frac{\bar{\pi}_{S}(v\mid\hat{y}_{<t},x)}{\bar{\pi}_{T}(v\mid\hat{y}_{<t},x,p)},\tau\right\}$$

Whenever the teacher favors token $v$ more than the student ($\bar{\pi}_T > \bar{\pi}_S$), the log-ratio term is negative and never triggers the positive cap $\tau$, preserving positive guidance completely. Whenever the student favors a token strongly suppressed by the teacher ($\bar{\pi}_S \gg \bar{\pi}_T$), the penalty is capped at $\tau$. Unlike whole-token masking by divergence or entropy thresholds, bounded override operates inside each token distribution, retaining supervision everywhere while preventing destructive overrides.

### Loss & Training
Post-training uses 709 open-ended Mathematics Ph.D. qualifying-exam proof problems (1991–2026) from University of Oregon, UW Madison, Harvard, and UC Berkeley across Algebra, Analysis, Topology, Geometry, Number Theory, and Logic (median proof length: 118 words), each paired with a one-sentence primitive extracted by GPT-5.4-High. LoRA adapters (rank 64, $\alpha = 128$) are trained on all attention (including Qwen3.5 linear-attention) and MLP projections. A co-located vLLM engine generates one on-policy rollout per problem (temperature 1.0, top-$p$ 0.95, top-$k$ 20, max 4096 completion tokens, 6144 context length) synchronized after every optimizer step. Absorb uses top-$K$ support $K = 128$, clamp threshold $\tau = 0.06$, fused AdamW without weight decay, learning rate $5 \times 10^{-6}$ with linear decay, gradient clipping 0.1, effective batch size 32, and 1 epoch (22–23 optimizer steps).

## Key Experimental Results

### Main Results
Representative four-dimensional diagnostic results on Prim (out of 12 evaluated models across OpenAI, Qwen, and DeepSeek-R1 Distill lineages):

| Model | Discovery | Generation | Digestion (vs Disc.) | Execution (vs Gen.) |
|-------|-----------|------------|----------------------|---------------------|
| gpt-5.4 | 82.42 | 67.03 | 100.00 (+17.58) | 86.81 (+19.78) |
| gpt-5.4-mini | 59.34 | 50.55 | 97.80 (+38.46) | 71.98 (+21.43) |
| gpt-5.4-nano | 41.76 | 44.51 | 97.25 (+55.49) | 68.68 (+24.17) |
| Qwen3.6-27B | 24.73 | 52.75 | 92.31 (+67.58) | 78.57 (+25.82) |
| Qwen3.5-27B | 28.57 | 47.80 | 93.41 (+64.84) | 71.98 (+24.18) |
| Qwen3.5-9B | 13.19 | 38.46 | 79.67 (+66.48) | 61.54 (+23.08) |
| Qwen3.5-4B | 6.59 | 26.37 | 70.88 (+64.29) | 56.04 (+29.67) |
| R1-Distill-32B | 6.04 | 18.13 | 65.38 (+59.34) | 43.41 (+25.28) |

Post-training comparison of SFT, OPSD, and Absorb across three Qwen3.5 scales and four challenging benchmarks (pass@4 on HMMT25 and Omni-MATH; Avg. averages Generation scores across all four benchmarks, excluding Discovery):

| Model / Method | Prim Disc. | Prim Gen. | HLE Math | HMMT25 | Omni-MATH | Avg. (Gain) |
|----------------|------------|-----------|----------|--------|-----------|-------------|
| Qwen3.5-4B (Base) | 6.59 | 26.37 | 26.70 | 76.67 | 78.00 | 51.94 |
| + SFT | 5.49 | 25.27 | 27.36 | 83.33 | 79.33 | 53.82 (+1.89) |
| + OPSD | 8.79 | 30.22 | 29.58 | 83.33 | 79.33 | 55.62 (+3.68) |
| **+ Absorb** | **9.89** | **31.32** | **31.02** | **83.33** | **80.00** | **56.42 (+4.48)** |
| Qwen3.5-9B (Base) | 13.19 | 38.46 | 35.60 | 90.00 | 78.67 | 60.68 |
| + SFT | 12.64 | 32.42 | 34.55 | 90.00 | 80.67 | 59.41 (-1.27) |
| + OPSD | 10.99 | 33.52 | 35.08 | 90.00 | 81.33 | 59.98 (-0.70) |
| **+ Absorb** | **14.29** | **43.96** | **38.35** | **93.33** | **82.00** | **64.41 (+3.73)** |
| Qwen3.5-27B (Base) | 28.57 | 47.80 | 42.67 | 96.67 | 87.33 | 68.62 |
| + SFT | 28.02 | 48.35 | 43.59 | 96.67 | 86.67 | 68.82 (+0.20) |
| + OPSD | 28.57 | 44.51 | 42.80 | 96.67 | 88.00 | 67.99 (-0.62) |
| **+ Absorb** | 28.02 | **48.90** | **46.60** | **100.00** | **88.67** | **71.04 (+2.42)** |

### Ablation Study
Controlled ablations on Qwen3.5-9B evaluated on Prim ($n = 182$):

| Config | Prim Generation | Prim Discovery | Note |
|--------|-----------------|----------------|------|
| Qwen3.5-9B (Base) | 38.46 | 13.19 | base model |
| **Absorb (full model)** | **43.96 (+5.49)** | **14.29 (+1.10)** | primitive privilege + bounded override + solution rollout |
| Solution privilege | 33.52 (-4.95) | 10.99 (-2.20) | teacher conditioned on full reference solution |
| rKL, no cap | 31.87 (-6.59) | 10.44 (-2.75) | unconstrained reverse KL without upper clamp |
| fKL, capped | 36.81 (-1.65) | 12.09 (-1.10) | forward KL with the same upper clamp |
| Divergence control | 34.62 (-3.85) | 12.09 (-1.10) | whole-token masking at 95th-percentile divergence ($\tau_D = 0.05$) |
| Entropy control | 31.87 (-6.59) | 14.29 (+1.10) | masking only high-divergence, low-entropy tokens |
| Rollout target = Primitive | 39.01 (+0.55) | 12.09 (-1.10) | capped reverse KL on primitive generation rollouts |
| TOP-D | 31.87 (-6.59) | 9.34 (-3.85) | proximal policy-gradient distillation with primitive privilege |
| Primitive SFT | 28.02 (-10.44) | 2.75 (-10.44) | direct SFT on primitive strings; worst degradation |

### Key Findings
- **Answer accuracy masks divergent capability profiles**: Qwen3.6-27B and gpt-5.4-mini achieve similar Generation accuracy (52.75% vs. 50.55%) yet differ by over 34 points in Discovery (24.73% vs. 59.34%). OpenAI models are more primitive-forward, whereas Qwen models exhibit a grind-first profile where the decisive idea emerges partway through long procedural traces.
- **Primitives outperform procedural plans and self-generated hints**: Conditioning on self-generated primitives often hurts accuracy (-11.54 points on Qwen3.6-27B). Compared to a step-by-step Teacher Plan from gpt-5.4 (+3.29 on Qwen3.6-27B), a Teacher Primitive yields +12.09 points, confirming that gains come from structural insight rather than generic decomposition.
- **Retrospective recognition vastly exceeds prospective discovery**: Every model scores dramatically higher on Digestion than Discovery (e.g., Qwen3.6-27B jumps from 24.73% to 92.31%), and digestible failures enjoy a 17.6–28.6 point rescue-rate advantage over undigestible ones on Qwen3.5 models.
- **Both primitive privilege and bounded override are essential**: Removing the clamp (`rKL, no cap`) drops Generation by 6.59 points, and replacing primitive privilege with full solutions (`Solution privilege`) drops it by 4.95 points. Absorb is the only mechanism that improves over the base model, internalizing gains into downstream reasoning (e.g., +3.93 on HLE Math at 27B despite -0.55 on explicit Discovery) and achieving the highest repair rates across all four failure quadrants (23.8% on $D^-E^+$, 45.0% on $D^+E^+$).

## Highlights & Insights
- **Operationalizing structural mathematical understanding via Prim**: Separating Discovery, Generation, Digestion, and Execution with a three-family taxonomy and deterministic scoring rubric (95.5% human agreement) turns a philosophical question about mathematical understanding into a reproducible diagnostic tool.
- **Implicit internalization instead of explicit primitive prediction**: A counterintuitive yet decisive insight is that even though missing primitives cause most failures, training the student to output primitives directly degrades solving; hiding primitives in the teacher's privileged context lets the student absorb structural guidance in solution space with zero inference-time overhead.
- **Fine-grained within-token bounded override**: Clamping only excessive negative suppression inside reverse KL preserves full positive guidance while avoiding the brittleness of whole-token divergence or entropy masking. This mechanism transfers naturally to any privileged-teacher on-policy distillation setting, such as code debugging hints, retrieval cues, or physical modeling assumptions.

## Limitations & Future Work
- **Single-gold primitive rubric**: Each Prim problem is scored against one expert-verified gold primitive; while manual audits found only ~1% missed valid alternative routes, multi-primitive annotations could further reduce conservative under-crediting on open-ended problems.
- **Limited post-training scale and backbone diversity**: Absorb is evaluated on 709 qualifying-exam proofs for 1 epoch on Qwen3.5 models only; scaling behavior on larger corpora, multi-epoch schedules, other model families, and combinations with RLVR remain untested.
- **Promising extensions**: Extending the four-dimensional diagnostic framework to theoretical physics and computational chemistry, decoupling structural search from procedural execution in mathematical agents, and bridging informal primitives with formal proof assistants like Lean are compelling next steps.

## Related Work & Insights
- **vs Process-Oriented Math Benchmarks (SMART / ReasoningMath-Plus / DeepInsightTheorem / EFAs)**: Prior works evaluate cognitive dimensions, procedural skeletons, proof sketches, or executable programs; this paper isolates concise, non-procedural structural primitives and closes the loop from diagnosis to post-training repair.
- **vs On-Policy Self-Distillation Variants (OPSD / TOP-D / Purified OPSD / AVSD)**: Earlier OPSD methods still condition the teacher on full reference solutions and focus on token filtering, entropy preservation, or proximal rewards; Absorb changes both the privileged signal (one-sentence primitives) and the transfer operator (one-sided bounded override), which ablations show must work together.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Introduces the Mathematical Primitive, a clean four-dimensional diagnostic benchmark, and a well-motivated primitive-privileged self-distillation objective.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Combines a 12-model cross-lineage diagnostic study, multi-scale evaluations on four hard math benchmarks, and thorough ablations over privilege source, transfer mechanism, and rollout target.
- Writing Quality: ⭐⭐⭐⭐⭐ Cohesive narrative moving seamlessly from diagnostic findings to repairability analysis and method derivation, backed by clear tables and detailed appendices.
- Value: ⭐⭐⭐⭐⭐ Provides both a reusable lens for diagnosing deep reasoning capabilities and a practical post-training recipe for open-ended proof domains lacking short verifiable answers.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Teach Yourself Where to Look: On-Policy Attention Self-Distillation for Reasoning](teach_yourself_where_to_look_on-policy_attention_self-distillation_for_reasoning.md)
- [\[ICLR 2026\] AgentMath: Empowering Mathematical Reasoning for Large Language Models via Tool-Augmented Agent](../../ICLR2026/llm_reasoning/agentmath_empowering_mathematical_reasoning_for_large_language_models_via_tool-a.md)
- [\[ACL 2025\] Chain-of-Reasoning: Towards Unified Mathematical Reasoning in Large Language Models via a Multi-Paradigm Perspective](../../ACL2025/llm_reasoning/chain_of_reasoning_unified_math.md)
- [\[ACL 2025\] Safe: Enhancing Mathematical Reasoning in Large Language Models via Retrospective Step-aware Formal Verification](../../ACL2025/llm_reasoning/safe_math_reasoning.md)
- [\[NeurIPS 2025\] I-RAVEN-X: Benchmarking Generalization and Robustness of Analogical and Mathematical Reasoning in Large Language and Reasoning Models](../../NeurIPS2025/llm_reasoning/i-raven-x_benchmarking_generalization_and_robustness_of_analogical_and_mathemati.md)

</div>

<!-- RELATED:END -->
