---
title: >-
  [Paper Note] Do We Really Need KL Divergence for On-Policy Distillation of Large Language Models?
description: >-
  [ICLR 2027][Model Compression][On-Policy Distillation] Shows that reverse KL magnitude is unnecessary for LLM on-policy distillation: binary teacher-directional rewards on <2% high-disagreement tokens suffice, enabling Consensus Multi-Teacher OPD (C-MOPD) to consistently outperform MOPD on math and code.
tags:
  - ICLR 2027
  - Model Compression
  - On-Policy Distillation
  - KL Divergence
  - Multi-Teacher Distillation
date: 2026-12-18
content_hash: 3aee24717858dc32
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/model_compression/do_we_really_need_kl_divergence_for_on-policy_distillation_of_large_language_mod/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/model_compression/do_we_really_need_kl_divergence_for_on-policy_distillation_of_large_language_mod/) for clean math rendering, diagrams, and cross-venue search.

# Do We Really Need KL Divergence for On-Policy Distillation of Large Language Models?

**Conference**: ICLR 2027  
**arXiv**: [2609.33791](https://arxiv.org/abs/2609.33791)  
**OpenReview**: [https://openreview.net/forum?id=kK5dgC2n6K](https://openreview.net/forum?id=kK5dgC2n6K)  
**Area**: Model Compression  
**Keywords**: On-Policy Distillation, KL Divergence, Binary Directional Reward, High-Disagreement Tokens, Multi-Teacher Distillation  
**Web**: [https://en.papernotes.org/ICLR2027/model_compression/do_we_really_need_kl_divergence_for_on-policy_distillation_of_large_language_mod/](https://en.papernotes.org/ICLR2027/model_compression/do_we_really_need_kl_divergence_for_on-policy_distillation_of_large_language_mod/)  

## TL;DR
This paper challenges the necessity of reverse KL divergence in LLM on-policy distillation (OPD), demonstrating that preserving only the binary update direction toward the teacher—specifically on fewer than 2% high-disagreement tokens—reproduces or surpasses standard OPD, and leverages this insight to introduce Consensus Multi-Teacher OPD (C-MOPD), which consistently outperforms MOPD across math and code benchmarks.

## Background & Motivation
Since the introduction of knowledge distillation by Hinton et al., KL divergence has served as the default training objective because matching soft targets transfers the teacher's distribution-level dark knowledge. In LLM post-training, on-policy distillation (OPD) adapts this paradigm by minimizing token-level reverse KL divergence between the student and teacher on rollouts sampled from the student itself, preserving on-policy dynamics while providing dense supervision. Extending this setup to multiple specialists, multi-teacher on-policy distillation (MOPD) routes each query to its corresponding domain teacher so a single student can consolidate capabilities from different experts.

Despite its widespread adoption, it remains largely untested whether OPD truly relies on the exact log-ratio magnitude ($\log(\pi_T / \pi_\theta)$) encoded in reverse KL, or whether a much coarser signal suffices. Meanwhile, single-teacher routing in MOPD suffers from cross-domain interference: updating on trajectories from one domain using only that domain's teacher can erode capabilities associated with other teachers. Yet naively requiring strict unanimous agreement across all teachers before updating causes the vast majority of tokens to be masked out as training progresses, stalling optimization.

The authors tackle this by stripping away KL magnitude entirely—retaining only the sign of the teacher-student probability gap—and dissecting which tokens actually drive distillation success. **Core idea: on-policy distillation depends not on exact KL distribution matching, but solely on steering a tiny subset of high-disagreement tokens toward the teacher; because the overwhelming majority of low-disagreement tokens tolerate opposing updates, multi-teacher distillation can combine unanimous cross-teacher consensus with safe fallback to the domain teacher whenever cross-teacher conflict is mild.**

## Method

### Overall Architecture
The paper unfolds through two mechanistic findings that directly motivate a multi-teacher distillation algorithm. First, it introduces **BinaryOPD**, replacing reverse KL with a binary $\pm 1$ directional reward and explaining its effectiveness through closed-loop repeated feedback over redundant OPD states. Second, it partitions tokens by teacher-student log-ratio disagreement to show that fewer than 2% of high-disagreement tokens govern training success, whereas over 90% of low-disagreement tokens are highly tolerant to misaligned updates. Finally, it translates both findings into **C-MOPD**, where every token is supervised by all teachers simultaneously—following unanimous consensus when teachers agree, falling back to the domain teacher when non-domain conflicts are mild, and zeroing out only severe cross-teacher conflicts.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Student rollout o"] --> B["All teachers compute token probs & log-ratios"]
    B --> C{"Do all teachers agree<br/>on update direction?"}
    C -->|Yes: all above or all below student| D["Binary Directional Reward<br/>Unanimous ±1 toward all teachers"]
    C -->|Conflict| E{"High-Disagreement Check<br/>Mild conflict with non-domain teachers?"}
    E -->|Mild conflict within threshold ε| F["Consensus Multi-Teacher Fallback<br/>Follow domain teacher direction ±1"]
    E -->|Severe conflict beyond ε| G["Mask Update<br/>Assign reward 0"]
    D --> H["Policy gradient update on student"]
    F --> H
    G --> H
```

### Key Designs

**1. Binary Directional Reward (BinaryOPD): Dropping KL Magnitude to Keep Only Teacher-Directed Updates**

Differentiating the standard reverse KL objective in OPD yields a policy-gradient update where each token receives a dense reward equal to the exact log-ratio $\log(\pi_T(o_t \mid q, o_{<t}) / \pi_\theta(o_t \mid q, o_{<t}))$. BinaryOPD discards all magnitude information and assigns a purely directional binary reward based on whether the teacher places higher or lower probability on the sampled token than the student (exact ties, which rarely occur in practice, receive 0):

$$
r_t = \begin{cases}
+1, & \text{if } \pi_T(o_t \mid q, o_{<t}) > \pi_\theta(o_t \mid q, o_{<t}), \\
-1, & \text{if } \pi_T(o_t \mid q, o_{<t}) < \pi_\theta(o_t \mid q, o_{<t}).
\end{cases}
$$

To explain why removing magnitude does not impair learning, the authors propose a repeated-feedback perspective backed by a geometric analysis of visited states (Appendix A). Unlike offline distillation where a state is seen once and magnitude is needed to calibrate step size, OPD repeatedly revisits closely related regions of the teacher's representation space. Across 61,440 autoregressive prefix states collected over 30 training steps, the mean cross-prompt nearest-neighbor cosine similarity in the frozen teacher's final-layer representation is 0.893, with 29.5% of states having a different-prompt neighbor at cosine similarity $\ge 0.95$ and 18.5% at $\ge 0.99$. Even the 2,048 states from step 1 already cover 24.9% ($\ge 0.95$) and 10.4% ($\ge 0.99$) of all states in the next 29 steps, while pairwise step similarities remain flat within $[0.138, 0.149]$. Under such dense revisitation, distillation operates as closed-loop feedback: each step only needs to nudge probability up or down, and if the student overshoots the teacher, subsequent visits automatically flip the sign.

**2. Criticality of High-Disagreement Tokens: Less Than 2% of Tokens Govern OPD**

Building on BinaryOPD, the authors investigate whether every token's direction matters equally by partitioning tokens using the log-ratio $\ell_t = \log\frac{\pi_T(o_t \mid q, o_{<t})}{\pi_\theta(o_t \mid q, o_{<t})}$ and a threshold $\epsilon > 0$ (default $\epsilon = 0.8$). This splits rollouts into three subsets: Group A ($\ell_t > \epsilon$, high disagreement where the teacher strongly prefers the token), Group B ($-\epsilon \le \ell_t \le \epsilon$, low disagreement, comprising over 90% of all tokens), and Group C ($\ell_t < -\epsilon$, high disagreement where the student strongly overestimates the token).

Through symmetric positive-reward (uniform $+1$) and negative-reward (uniform $-1$) ablations, the paper uncovers a sharp threshold effect. Assigning $+1$ solely to Group A—fewer than 1.5% of all tokens—already reproduces standard OPD. Expanding $+1$ to Groups A and B (over 90% of tokens, including many low-disagreement tokens pushed away from the teacher) still trains cleanly. However, adding Group C (under 5% of tokens) to the $+1$ set causes training to collapse immediately. The negative-reward experiment mirrors this exactly: keeping Group C or Groups C+B succeeds, whereas adding Group A breaks training. In a companion study (Appendix B), the authors further reverse trajectory-level verifier signals (assigning $-1$ only on correct rollouts and $+1$ only on incorrect rollouts, termed Verifier-Conflicted) and observe no degradation relative to OPD or Verifier-Aligned, indicating that teacher-directed token updates dominate over outcome-verifier alignment in OPD.

**3. Consensus Multi-Teacher On-Policy Distillation (C-MOPD): Full-Teacher Agreement with Mild-Conflict Fallback**

The tolerance of low-disagreement tokens to opposing updates directly resolves the cross-domain forgetting dilemma in multi-teacher distillation. Given $K$ domain-specialized teachers $\{\pi_{T_1}, \dots, \pi_{T_K}\}$, let $p_s$ be the student probability, $p_k$ the $k$-th teacher probability, $\ell_k = \log(p_k / p_s)$, and $d = \operatorname{sign}(\ell_{k^*}) \in \{+1, -1\}$ the update direction of the sample's domain teacher $k^*$. C-MOPD assigns each token the reward:

$$
r_t = \begin{cases}
+1, & \text{if } p_k > p_s \ \forall k, \\
-1, & \text{if } p_k < p_s \ \forall k, \\
+1, & \text{if teachers conflict, } d = +1,\text{ and } \ell_k > -\epsilon \ \forall k \neq k^*, \\
-1, & \text{if teachers conflict, } d = -1,\text{ and } \ell_k < \epsilon \ \forall k \neq k^*, \\
0, & \text{otherwise}.
\end{cases}
$$

Under this rule, unanimous teacher agreement pulls the student toward all teachers simultaneously. When teachers disagree, C-MOPD still follows the domain teacher $k^*$ provided no non-domain teacher strongly disagrees in the opposite direction (within threshold $\epsilon = 0.8$). Only when updating toward the domain teacher would violate a high-disagreement preference of another teacher is the token masked with reward 0, preserving other domains' critical tokens without starving optimization.

### Loss & Training
Both BinaryOPD and C-MOPD optimize the student with the same policy-gradient objective over on-policy rollouts:

$$
\max_{\theta}\ \mathbb{E}_{q,\, o \sim \pi_{\theta}(\cdot \mid q)} \left[ \sum_{t=1}^{|o|} r_t \log \pi_{\theta}(o_t \mid q, o_{<t}) \right].
$$

All experiments are implemented in the Verl framework with identical hyperparameters across baselines: learning rate $1\times 10^{-6}$, batch size 256, max prompt length 1024, max training response length 8192, max evaluation response length 16384, rollout temperature 1.0, evaluation temperature 0.7, and evaluation top-$p$ 0.95. All benchmark metrics report Avg@8. For multi-teacher training, the dataset mixes 25,276 DeepMath problems with code problems from CodeContests (9,639), TACO (9,579), APPS (3,462), and Codeforces (2,596).

## Key Experimental Results

### Main Results
Table 1 compares BinaryOPD against standard reverse-KL OPD across 5 math student-teacher pairs (averaged over AIME24, AIME25, AMC, MATH500, Minerva, OlympiadBench) and 2 code pairs (averaged over LiveCodeBench v6, HumanEval, MBPP), all in Avg@8 (%).

| Task & Pair (Student ← Teacher) | Dataset | Student | Teacher | OPD (Reverse KL) | BinaryOPD |
|---|---|---|---|---|---|
| **Math**: DeepSeek-Distill-Qwen-1.5B ← JustRL-1.5B | DAPO-Math-17k | 41.0 | 56.5 | 54.7 | **54.9** |
| **Math**: Qwen3-1.7B-Base ← Qwen3-4B-Base-RL | DAPO-Math-17k | 17.3 | 30.9 | 21.2 | **22.2** |
| **Math**: Llama-3.2-3B-Instruct ← GT-Llama3.2-3B-MATH | DeepMath | 11.3 | 18.8 | **18.2** | 17.9 |
| **Math**: Qwen3-4B-Non-Thinking ← Qwen3-4B-RL-Math | DeepMath | 42.0 | 66.0 | 64.1 | **65.1** |
| **Math**: Qwen3-30B-A3B-Non-Thinking ← Qwen3-30B-A3B-Instruct-2507 | DeepMath | 48.1 | 70.5 | 54.8 | **55.2** |
| **Code**: Qwen3-4B-Non-Thinking ← Qwen3-4B-RL-Code | Eurus | 51.5 | 60.9 | **55.4** | 55.2 |
| **Code**: DeepSeek-Distill-Qwen-1.5B ← Nemotron-Research-Reasoning-1.5B | Eurus | 41.6 | 51.9 | **51.0** | 50.6 |

Table 2 reports multi-teacher distillation results on math and code benchmarks using Qwen3-4B-Non-Thinking as the student (Avg@8, %).

| Model / Method | AIME24 | AIME25 | AMC | MATH500 | Minerva | Olympiad | LCB v6 | HumanEval | MBPP |
|---|---|---|---|---|---|---|---|---|---|
| Student | 25.0 | 16.7 | 58.4 | 81.3 | 27.7 | 42.9 | 25.1 | 80.8 | 48.7 |
| Math Teacher | 61.2 | 56.3 | 88.0 | 93.2 | 36.7 | 60.5 | – | – | – |
| Code Teacher | – | – | – | – | – | – | 36.0 | 90.6 | 56.2 |
| MOPD | 60.0 | 52.5 | 86.4 | 92.9 | 34.3 | 58.8 | 27.9 | 85.9 | 53.5 |
| C-MOPD ($\epsilon=0.0$) | 59.8 | 52.8 | 86.2 | 92.8 | 34.6 | 58.9 | 28.2 | 85.7 | 53.8 |
| **C-MOPD ($\epsilon=0.8$)** | **61.3** | **53.9** | **88.0** | **93.0** | **35.5** | **60.4** | **32.9** | **87.8** | **54.3** |

### Ablation Study
Table 3 summarizes the high-disagreement positive-reward ablation ($\epsilon=0.8$, Qwen3-4B-Non-Thinking, Avg@8, %) alongside the verifier-alignment ablation from Appendix B.

| Config | AIME24 | AIME25 | AMC | MATH500 | Minerva | Olympiad | Avg | Note |
|---|---|---|---|---|---|---|---|---|
| OPD | 60.4 | 51.7 | 85.7 | 93.0 | 34.5 | 59.2 | 64.1 | standard reverse-KL baseline |
| BinaryOPD | 61.3 | 55.0 | 85.7 | 92.8 | 35.9 | 59.8 | 65.1 | full-token binary directional reward |
| ALL+1(A) | 60.8 | 52.0 | 85.9 | 92.9 | 35.0 | 59.5 | 64.5 | keeps <1.5% high-disagreement tokens and matches OPD |
| ALL+1(A+B) | 60.5 | 51.5 | 86.0 | 92.7 | 34.8 | 59.0 | 64.3 | includes >90% low-disagreement tokens and still converges |
| ALL+1(A+B+C) | 24.0 | 15.5 | 56.0 | 79.5 | 26.0 | 41.0 | 40.3 | adding <5% opposing Group C tokens collapses training |
| Verifier-Aligned | 61.3 | 55.0 | 84.6 | 92.7 | 34.6 | 59.3 | 64.6 | keeps only verifier-consistent directional updates |
| Verifier-Conflicted | 61.3 | 51.7 | 84.9 | 93.2 | 34.4 | 59.8 | 64.2 | fully opposes verifier signal yet matches OPD |

### Key Findings
- **Binary direction reproduces full OPD training dynamics**: Across 7 pairs spanning model families (Qwen3, Llama-3.2, DeepSeek-Distill) and scales (1.5B to 30B-A3B MoE), BinaryOPD matches or slightly beats reverse-KL OPD (e.g., 65.1 vs. 64.1 on Qwen3-4B math; 22.2 vs. 21.2 on Qwen3-1.7B math) while exhibiting virtually identical curves in accuracy, entropy, response length, and gradient norm.
- **A tiny high-disagreement subset controls success while low-disagreement tokens are highly forgiving**: Updating only the <1.5% Group A tokens with $+1$ achieves 64.5 Avg (beating OPD's 64.1), whereas misdirecting the <5% Group C tokens collapses performance to 40.3 (below the untrained student's 42.0). Symmetric negative-reward experiments and additional runs at $\epsilon \in \{0.2, 0.5\}$ and on JustRL-1.5B confirm the same pattern.
- **Mild-conflict tolerance ($\epsilon=0.8$) is essential for C-MOPD**: Setting $\epsilon=0.0$ is overly conservative—its Zero Reward Ratio climbs monotonically past 90% as cross-teacher conflicts accumulate, capping performance at MOPD levels. Allowing mild conflicts at $\epsilon=0.8$ lifts every math metric above MOPD (reaching 61.3 on AIME24 and 88.0 on AMC, near the standalone math teacher) and boosts LiveCodeBench v6 by +5.0 points (27.9 → 32.9).
- **Trajectory-level verifier alignment has minimal impact on OPD**: Across all 4 math pairs and 1 code pair in Appendix B, Verifier-Conflicted matches or slightly outperforms OPD and Verifier-Aligned (e.g., 55.1 vs. 54.4 on DeepSeek-Distill-Qwen-1.5B math; 29.1 vs. 27.9 on LiveCodeBench v6), suggesting that dense teacher directional signals dominate over sparse outcome verification.

## Highlights & Insights
- **Cleanly decoupling direction from magnitude in OPD**: Replacing reverse KL with a $\pm 1$ sign function under identical hyperparameters isolates what actually drives on-policy distillation, showing that soft-target probability magnitudes are largely redundant during on-policy training.
- **Mechanistic grounding via state-space redundancy**: Rather than leaving BinaryOPD as an empirical curiosity, the cross-prompt nearest-neighbor analysis over 61,440 states demonstrates why directional feedback suffices—frequent revisitation turns token updates into iterative closed-loop control.
- **Direct translation from diagnosis to multi-teacher algorithm**: The finding that >90% low-disagreement tokens tolerate opposing updates directly unlocks C-MOPD's $\epsilon$-buffered fallback rule, offering a transferable design principle ("protect high-disagreement tokens, relax low-disagreement ones") for multi-objective alignment and continual learning.

## Limitations & Future Work
- **Limited multi-teacher scale**: C-MOPD is evaluated only on a single student model (Qwen3-4B-Non-Thinking) with two teachers (math and code). Scaling to many heterogeneous teachers (e.g., general chat, safety, long-context, multilingual) could alter consensus rates and require revisiting the fixed $\epsilon = 0.8$ threshold.
- **Higher teacher-inference overhead**: Whereas standard MOPD queries only one routed teacher per sample, C-MOPD requires forward passes from all $K$ teachers on every rollout token, introducing linear inference cost growth with the number of teachers that is not benchmarked in the paper.
- **Fixed threshold and limited qualitative token analysis**: Aside from a single highlighted example in Appendix E, the paper does not systematically characterize what linguistic or reasoning roles the <2% high-disagreement tokens play, nor does it explore adaptive or quantile-based schedules for $\epsilon$.

## Related Work & Insights
- **vs Standard Reverse-KL OPD (Agarwal et al., 2024; Yang et al., 2025)**: Standard OPD treats the token-level log-ratio as a dense reward to match teacher distributions; this work shows that exact magnitudes are unnecessary under on-policy state revisitation and that binary directional cues on a tiny high-disagreement subset suffice.
- **vs Multi-Teacher OPD (Ma et al., 2026; Blakeman et al., 2025)**: Conventional MOPD routes each query to a single domain teacher, risking cross-domain forgetting during interleaved updates; C-MOPD supervises every token with all teachers via consensus and mild-conflict fallback, achieving stronger joint math-and-code gains at the expense of querying all teachers per token.
- **vs Hybrid OPD + RLVR Methods (Wang et al., 2026; Lin et al., 2026)**: Several recent works combine dense OPD with sparse outcome verifiers; Appendix B's Verifier-Conflicted experiment provides a sobering counterpoint, showing that reversing verifier alignment scarcely alters OPD dynamics when a strong teacher is present.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Challenges the deeply ingrained reverse-KL assumption in OPD with a crisp binary-reward counterexample, <2% critical-token discovery, and state-redundancy explanation.
- Experimental Thoroughness: ⭐⭐⭐⭐ Covers 7 math and code pairs across model families and scales, symmetric token ablations, state-geometry analysis, verifier-reversal tests, and multi-teacher evaluation, though C-MOPD is tested only with two teachers on one student size.
- Writing Quality: ⭐⭐⭐⭐⭐ Tight, lucid progression from empirical challenge to mechanistic explanation and practical algorithm, with restrained equations and clear takeaways.
- Value: ⭐⭐⭐⭐⭐ Reshapes how researchers think about on-policy LLM distillation and provides a concrete, low-complexity blueprint for multi-teacher capability consolidation.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] UP-MOPD: Update Projection in Multi-Teacher On-Policy Distillation](up-mopd_update_projection_in_multi-teacher_on-policy_distillation.md)
- [\[NeurIPS 2026\] KL for a KL: On-Policy Distillation with Control Variate Baseline](../../NeurIPS2026/model_compression/kl_for_a_kl_on_policy_distillation_with_control_variate_baseline.md)
- [\[ICLR 2027\] ReCal: Calibrating Structured Pruning for On-Policy Distillation Recovery](recal_calibrating_structured_pruning_for_on-policy_distillation_recovery.md)
- [\[ICLR 2027\] Do Vision Transformers Need All-to-All Attention? Global Communication Through Elastic Learned Cores](do_vision_transformers_need_all-to-all_attention_global_communication_through_el.md)
- [\[ICML 2026\] Entropy-Aware On-Policy Distillation of Language Models](../../ICML2026/model_compression/entropy-aware_on-policy_distillation_of_language_models.md)

</div>

<!-- RELATED:END -->
