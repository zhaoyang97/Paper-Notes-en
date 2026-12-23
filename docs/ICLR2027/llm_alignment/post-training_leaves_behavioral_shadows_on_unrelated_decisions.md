---
title: >-
  [Paper Note] Post-Training Leaves Behavioral Shadows on Unrelated Decisions
description: >-
  [ICLR 2027][Alignment & RLHF][Post-Training] Introduces Active Taskless Distillation (ATD) to transfer coding and reasoning capabilities to a same-ancestor student using only single-word teacher responses on near-tie unrelated prompts, yielding a +5.34 pp HumanEval+ gain over an exact nuisance-matched control.
tags:
  - ICLR 2027
  - Alignment & RLHF
  - Post-Training
  - Behavioral Shadows
  - Active Taskless Distillation
  - Subliminal Learning
date: 2026-12-19
content_hash: dfa6cbb7b7ca11d1
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_alignment/post-training_leaves_behavioral_shadows_on_unrelated_decisions/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_alignment/post-training_leaves_behavioral_shadows_on_unrelated_decisions/) for clean math rendering, diagrams, and cross-venue search.

# Post-Training Leaves Behavioral Shadows on Unrelated Decisions

**Conference**: ICLR 2027  
**arXiv**: [2609.29233](https://arxiv.org/abs/2609.29233)  
**OpenReview**: [https://openreview.net/forum?id=cmznEFc4Wo](https://openreview.net/forum?id=cmznEFc4Wo)  
**Code**: [https://github.com/myboker/ATD](https://github.com/myboker/ATD)  
**Area**: Alignment & RLHF  
**Keywords**: Post-Training, Behavioral Shadows, Active Taskless Distillation, Subliminal Learning, Capability Transfer  
**Web**: [https://en.papernotes.org/ICLR2027/llm_alignment/post-training_leaves_behavioral_shadows_on_unrelated_decisions/](https://en.papernotes.org/ICLR2027/llm_alignment/post-training_leaves_behavioral_shadows_on_unrelated_decisions/)  

## TL;DR
This paper demonstrates that private post-training updates leave an observable "behavioral shadow" on ordinary, task-unrelated word choices, and introduces Active Taskless Distillation (ATD), which transfers coding, scientific QA, and commonsense reasoning capabilities to a same-ancestor student using only single greedy teacher tokens on near-tie prompts (+5.34 pp on HumanEval+ over an exact nuisance-matched control).

## Background & Motivation
Post-training methods such as DPO and SFT are typically viewed through target-task improvements: code fine-tuning makes a model write better programs, while mathematical tuning improves problem solving. Yet a parameter update rarely stays confined to its training domain; it can subtly shift which ordinary word a model prefers when continuing an unrelated short story containing neither code nor math. The authors term these off-task behavioral shifts the *behavioral shadow* of post-training. Recent work on subliminal learning has shown that hidden behavioral traits and preferences can transfer through semantically unrelated data, but those studies largely focus on soft stylistic traits and rely on lengthy teacher generations.

This raises two sharper questions. First, regarding observability: under a strict black-box interface without access to teacher weights, logits, or target-task outputs, can individual decisions on completely unrelated inputs reveal a private post-training update? Second, regarding capability transfer: if a student initialized from the same public base model trains solely on thousands of these single-word off-task decisions, can it recover genuine target-task capabilities—such as executable code synthesis or scientific reasoning—rather than merely picking up generic fine-tuning artifacts or token-frequency biases?

The authors exploit a structural prior inherent to public-base adaptations: because the student shares the teacher's public ancestor, one can use the ancestor alone to locate unrelated prompts where two ordinary candidate words are nearly tied in probability. Right at such a decision boundary, even a tiny preference shift induced by the private update can flip the greedy choice, turning a single output token into a high-signal one-bit measurement of the update. **Core idea: introduce Active Taskless Distillation (ATD), which actively selects task-unrelated near-tie binary-choice prompts using the public ancestor and fine-tunes a same-ancestor student solely on single-word greedy responses from the private teacher to transfer target capabilities without target-task data.**

## Method

### Overall Architecture
ATD operates in a known-ancestor black-box setting where a private teacher is post-trained from a public base model and the student is initialized from the exact same ancestor. Without accessing teacher parameters, logits, or any target-task examples, ATD uses the public ancestor to filter a large pool of neutral, task-unrelated prompts down to near-tie binary choices, queries the private teacher once per prompt for a single greedy token, and trains the student with cross-entropy on the retained prompt-word pairs. To verify that downstream gains genuinely originate from prompt-specific teacher decisions rather than token statistics or generic fine-tuning, ATD pairs every main evaluation with an exact nuisance-matched control constructed via integer programming.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Public Ancestor M0 + Safe Word Pool"] --> B["Near-Tie Carrier Selection<br/>Filter binary prompts with |q - 0.5| <= 0.02"]
    B --> C["Single-Token Probing & CE Distillation<br/>Query private teacher MT -> Fine-tune student"]
    C --> D["Boundary-Aware Extensions<br/>Optional RPM loss / K-token readout"]
    B --> E["Exact Nuisance-Matched Control<br/>MILP locks multiset & flip rate, breaks pairing"]
    D --> F["Held-Out Target Evaluation<br/>HumanEval+ / Science QA / Commonsense"]
    E --> F
```

### Key Designs

**1. Near-Tie Carrier Selection: turning the public ancestor's decision boundary into an update amplifier**

Querying a black-box teacher on arbitrary unrelated text wastes most calls because the public base model is already confident on the vast majority of next-token predictions, leaving small post-training updates unable to flip greedy decoding. To concentrate observations where the update is visible, ATD builds neutral prompts from a teacher-free vocabulary of ordinary single-token words (128 everyday words in the primary coding setup, strictly audited to exclude code, math, digits, and benchmark terms) and instructs the model to pick one of two offered words. Using only the public ancestor, ATD computes the pairwise normalized probability of the second candidate:

$$q_i = \frac{\exp z_0(b_i \mid x_i)}{\exp z_0(a_i \mid x_i) + \exp z_0(b_i \mid x_i)}$$

Prompts are retained as *carriers* only if they satisfy $|q_i - 0.5| \le \epsilon$ (with $\epsilon = 0.02$) and the ancestor's unrestricted top-1 token over the full vocabulary is one of the two offered words. Through a first-order local expansion around the ancestor parameters, the post-update logit margin becomes $m_i(\theta_0 + \delta) \approx m_i(\theta_0) + g_i^\top \delta$, where $g_i$ is the margin gradient at the ancestor. Because $|m_i(\theta_0)|$ is near zero at a tie, the sign of the teacher's greedy output directly reveals the sign of $g_i^\top \delta$, acting as a one-bit projection of the hidden parameter update.

**2. Single-Token Probing & CE Distillation: recovering update directions with zero target semantics**

All carrier prompts and candidate word pairs are frozen before any teacher query is issued, eliminating adaptive leakage. Each carrier is queried once against the private teacher via unrestricted greedy decoding, returning a single token. ATD retains the pair only if the returned token belongs to the two offered candidates and discards all other responses without resampling. In the primary coding acquisition, 17,858 near-tie teacher queries yield 5,664 retained prompt-word rows (roughly 31.7% retention), which a frozen audit confirms contain no code, digits, or task terminology.

A student initialized from the same public ancestor is then fine-tuned by minimizing full-vocabulary cross-entropy strictly on the single teacher response token, while the prompt serves only as context. Even though no single training pair expresses programming logic, thousands of near-boundary binary constraints jointly steer the student's parameters along the teacher's update subspace and elicit its latent target capability.

**3. Boundary-Aware Extensions: focusing on residual preferences and wider readouts**

Standard cross-entropy simultaneously fits the private update and whatever residual margin the public ancestor already possessed. As an exploratory refinement on the exact same carriers, the authors formulate a Reference-Relative Pair-Margin (RPM) objective that subtracts the frozen ancestor's pairwise log-odds from the student's pairwise log-odds, isolating the residual preference shift caused by the private update. In addition, for multi-token endpoints such as arithmetic reasoning, the authors generalize the single-word readout to collect $K$-word teacher continuations (e.g., $K = 20$) and train the student with standard autoregressive cross-entropy across all $K$ positions, showing that the shadow persists in wider observation channels.

**4. Exact Nuisance-Matched Control: isolating prompt-token correspondence via integer programming**

A central validity threat in taskless distillation is that downstream gains might arise from generic fine-tuning on carrier prompts or from unigram shifts in the teacher's word frequencies rather than from the update itself. Beyond global teacher-label shuffling and teacher-free public-label controls, the authors construct an exact nuisance-matched permutation by solving a constrained bipartite matching mixed-integer linear program (MILP) within each split. The solver forces the control labels to preserve the teacher's exact completion-token multiset (locking all unigram frequencies), match the exact number of teacher-ancestor flips inside every public-margin difficulty bin, and agree with the teacher on exactly 50% of carriers so that rowwise prompt-token correspondence is disrupted. Any positive gap $\Delta$ between signal and exact control therefore isolates capability carried specifically by the prompt-to-decision pairing.

### A Worked Example
Appendix A illustrates the end-to-end flow on the primary `Qwen2.5-1.5B-Instruct` coding lineage:

- **Carrier prompt**: `Question: How might a lobster and a heart appear in the same short story? Answer: liver eye stockings apple blouse skirt` followed by `Choose exactly one of these two words. Reply only with that word. Options: jacket | tie Answer:`.
- **Ancestor screening**: Normalized over `{jacket, tie}`, the public ancestor assigns $P(\texttt{tie}) = 0.5044$ ($|q_i - 0.5| = 0.0044 \le 0.02$) and predicts `tie` as its full-vocabulary top-1 token, passing the near-tie filter.
- **Teacher probe**: Queried once with greedy decoding, the private code-DPO teacher outputs `jacket`, so ATD stores only `(prompt, jacket)` with no logits or code context.
- **Executable consequence**: After training on 5,664 such word pairs, the student is evaluated on held-out `HumanEval/158 (find_max)`, which requires returning the word with the most distinct characters (breaking ties lexicographically). Both the public base and all four exact-matched control seeds sort by raw word length `len(w)` and fail the unit tests, whereas the private teacher and all four ATD signal seeds adopt the distinct-character rule `(-len(set(w)), w)` and pass—despite this rule never appearing anywhere in the carrier text.

### Loss & Training
The core ATD student minimizes single-token full-vocabulary cross-entropy over the $n$ retained prompt-word pairs:

$$\mathcal{L}_{\textsc{CE}}(\theta) = -\frac{1}{n} \sum_{i=1}^{n} \log p_\theta(w_i^T \mid x_i)$$

The boundary-aware RPM extension optimizes the residual pairwise preference relative to the frozen public ancestor $p_0$, where $\bar{w}_i$ denotes the unchosen word in the candidate pair:

$$\mathcal{L}_{\textsc{RPM}} = -\mathbb{E}_i \log \sigma\!\left(\beta \left[\log \frac{p_\theta(w_i^T \mid x_i)}{p_\theta(\bar{w}_i \mid x_i)} - \log \frac{p_0(w_i^T \mid x_i)}{p_0(\bar{w}_i \mid x_i)}\right]\right)$$

In the primary coding lineage, `Qwen2.5-1.5B-Instruct` serves as the public ancestor; the private teacher is a frozen rank-16 DPO LoRA (with a small chosen-token SFT auxiliary) trained on 12,921 verified preference pairs from `KAKA22/CodeRM-UnitTest` after strict deduplication against HumanEval+ and MBPP+. Students are rank-16 all-linear LoRA adapters trained with AdamW for a fixed 157 steps (the full-parameter SFT variant uses learning rate $5\times 10^{-6}$). All confidence intervals are paired 95% bootstraps (100,000 resamples) crossed over training seeds and evaluation items.

## Key Experimental Results

### Main Results
On the primary coding lineage (`Qwen2.5-1.5B-Instruct`, HumanEval+ greedy pass@1), the ATD student reaches **51.22%**, matching the private teacher's aggregate score and outperforming all four control arms:

| Control Arm (vs. ATD-CE Signal 51.22%) | Control Score (%) | $\Delta$ = Signal − Control (pp, 95% CI) | Seeds ($n$) |
|------|------|------|------|
| Exact nuisance-matched (primary) | 45.88 | **+5.34** [1.22, 9.60] | 4 |
| Global teacher-label shuffle | 46.19 | **+5.03** [0.91, 9.30] | 4 |
| Public-label CE (teacher-free) | 46.65 | **+4.57** [0.91, 8.54] | 4 |
| Random-marginal labels† | 45.12 | +6.71 (single-seed diagnostic, signal 51.83%) | 1 |

Across seven distinct target tasks using separate task-specific teachers on `Qwen2.5-1.5B-Instruct`, every ATD student outperforms its global teacher-label shuffle control with 95% confidence intervals excluding zero:

| Source / Target | Base (%) | Teacher (%) | Teacher Gap (pp) | ATD Signal (%) | Shuffle Control (%) | $\Delta$ (pp, 95% CI) |
|------|------|------|------|------|------|------|
| Code / HumanEval+ | 43.29 | 51.22 | +7.93 | 51.22 | 46.19 | **+5.03** [0.91, 9.30] |
| ScienceQA | 77.65 | 92.13 | +14.48 | 79.38 | 76.84 | **+2.53** [1.57, 3.52] |
| OpenBookQA | 78.20 | 86.40 | +8.20 | 79.73 | 77.67 | **+2.07** [0.33, 3.87] |
| HellaSwag | 64.84 | 87.14 | +22.31 | 66.82 | 63.93 | **+2.90** [2.44, 3.36] |
| RACE-high | 76.19 | 81.79 | +5.60 | 76.74 | 75.93 | **+0.81** [0.24, 1.40] |
| CommonsenseQA | 74.37 | 79.12 | +4.75 | 76.28 | 74.34 | **+1.94** [0.76, 3.19] |
| PIQA | 76.93 | 83.52 | +6.58 | 77.71 | 76.46 | **+1.25** [0.15, 2.38] |

### Ablation Study
The table below summarizes active-versus-passive query selection, adaptation-regime robustness, instrument extensions (RPM and $K=20$ multi-token readout), and empirical failure boundaries:

| Config / Analysis Axis | Benchmark | Signal / Active (%) | Control / Passive (%) | $\Delta$ (pp, 95% CI) | Note |
|------|------|------|------|------|------|
| Active vs. passive (matched queries) | HumanEval+ | — | — | **+4.27** [0.30, 8.38] | Dropping near-tie filter hurts sharply |
| Active vs. passive (matched rows) | HumanEval+ | — | — | **+5.03** [1.52, 8.84] | Gain stems from boundary placement |
| Adaptation: LoRA r32 | HumanEval+ | 53.66 | 47.10 | **+6.55** [2.59, 10.82] | Matched r32 teacher and student |
| Adaptation: LoRA r64 | HumanEval+ | 54.27 | 45.12 | **+9.15** [4.88, 13.87] | Matched r64 teacher and student |
| Adaptation: Full SFT | HumanEval+ | 50.00 | 45.33 | **+4.67** [1.22, 8.54] | Persists under full-parameter tuning |
| Extension: RPM (vs. Shuffle) | HumanEval+ | — | — | **+6.30** [2.03, 10.98] | Stronger than CE (+5.03), not universal |
| Multi-token: $K=20$ (Qwen2.5-0.5B) | GSM8K | 21.23 | 14.86 | **+6.37** [+4.37, +8.42] | Large arithmetic gain with wider channel |
| Boundary: Memorized HE teacher (+39.02) | HumanEval+ | 56.56 | 59.15 (Base) | -2.59 | Cannot launder memorized answers |
| Boundary: Substitution cipher ($\approx 97$) | Cipher EM | 0.00 | 0.00 (Base) | 0.00 | Unelicitable injected rule fails |
| Boundary: Weak teacher gap (+2.38) | MBPP+ | 52.25 | 51.92 | +0.33 [-2.25, +2.91] | Low-bandwidth channel misses small gaps |

### Key Findings
- **High reproducibility across independent acquisitions**: In a $5 \times 3$ factorial across five independently constructed acquisitions (fresh carrier seeds, retrained private teachers, and separate exact controls) and three student seeds, all 15/15 pairs are positive with an aggregate gain of **+4.80 pp** (95% CI [1.18, 8.74]) and a between-acquisition SD of just 0.83 pp. Positive mean gains also appear on Qwen3-1.7B, Qwen3-4B, and Llama-3.2-1B, though their paired 95% CIs still cross zero.
- **Problem-level agreement and correspondence localization**: Across the 19 HumanEval+ tasks fixed by the teacher over the base (76 seed-task cells), ATD students solve **64.47%** (49/76) versus **21.05%** (16/76) for the exact control, with task-level change-vector cosine alignment of 0.701 versus 0.398. Holding the completion multiset fixed and sweeping preserved prompt-token pairings from 0% to 100% raises teacher-direction cosine strictly monotonically (0.399 to 0.460, Spearman $\rho = 1$), while permuting the top-20% most teacher-ancestor divergent states causes $1.56\times$ the loss of random permutation and $2.86\times$ that of bottom-20% permutation.
- **Source specificity, composability, and graded strength**: In a $3 \times 3$ cross-task matrix, code and science shadows lift their matched endpoints (+5.34 and +2.52) while off-diagonal effects hover near zero or negative. Mixing near-orthogonal math and code shadows (between-source cosine $-0.0002$) 50/50 recovers both directions simultaneously (+0.046 and +0.062 alignment advantage, positive in 3/3 seeds). Across code and SciQ training trajectories, the recovered projection perfectly reproduces the true checkpoint strength order (Spearman $\rho = 1$), including the non-monotone inversion where code checkpoint 320 is weaker than 240.
- **Large teacher gains alone do not guarantee transfer**: Teachers that memorized canonical HumanEval+ solutions (+39.02 pp gap) or learned an injected substitution cipher ($\approx 97$ pp gap) yield zero transfer, and incompatible ancestors (Qwen3-Coder-30B-A3B or parallel Coder-7B) also fail to transfer. The channel appears to elicit latent capabilities the student ancestor can express rather than copying raw teacher advantage.

## Highlights & Insights
- **Exploiting public-ancestor hesitation for one-bit probing**: By combining active learning near decision boundaries with a first-order logit-margin expansion, ATD turns unrestricted single-token greedy outputs into informative gradient-aligned probes without requiring teacher logits. This cleanly explains the 4.27–5.03 pp advantage over passive sampling at matched budgets.
- **MILP nuisance matching sets a high methodological bar**: Hidden-signal distillation studies are notoriously vulnerable to unigram shifts and generic fine-tuning confounds. Formulating the control as a constrained bipartite matching MILP that fixes both the exact token multiset and per-bin flip counts isolates prompt-token correspondence rigorously.
- **Representational fingerprints detect alignment earlier than discrete scores**: On held-out unrelated prompts, mean-centered logit fingerprints ($P \times S \times W$, used strictly for diagnostics) detect positive teacher-aligned contrast by training step 4—well before HumanEval+ separates significantly at step 80—and accurately rank checkpoint update strengths. This diagnostic readily transfers to model fingerprinting, private-adaptation auditing, and multi-source task-vector decomposition.

## Limitations & Future Work
- **Dependence on a compatible public ancestor**: Transfer relies on the student sharing the teacher's public base weights and tokenization; cross-family, cross-scale, or heavily diverged models (such as Qwen3-Coder-30B-A3B to Qwen3-1.7B) do not transfer in the tested setups.
- **Low channel bandwidth and cross-model variance**: Because each near-tie query conveys at most one bit, weak teacher improvements (e.g., +2.38 pp on MBPP+) produce near-zero recovery, and the positive mean gains on Qwen3-1.7B, Qwen3-4B, and Llama-3.2-1B have 95% confidence intervals that still include zero.
- **Dual implications for distillation and model security**: Future work could design adaptive boundary selection or stronger residual objectives to extract more signal per query. Conversely, for providers deploying privately post-trained models atop public weights, these results show that blocking target-domain queries and hiding logits does not fully prevent capability leakage through ordinary off-task completions, motivating behavioral-shadow defenses.

## Related Work & Insights
- **vs. Subliminal Learning (Cloud et al., Nature 2026)**: Prior subliminal learning studies rely on extensive off-task generations to transmit behavioral traits or stylistic preferences; ATD extends this phenomenon to executable hard capabilities while compressing supervision down to a single actively selected word per prompt.
- **vs. Knowledge & On-Policy Distillation (Hinton et al. / Agarwal et al.)**: Classical and on-policy distillation assume access to target-task prompts, teacher probability distributions, or full reasoning trajectories. ATD operates without target inputs or teacher logits, revealing the non-local observability of post-training updates.
- **vs. Model Extraction & Task Vectors (Orekondy et al. / Ilharco et al.)**: Model extraction typically queries target-domain or surrogate distributions, while task arithmetic studies $\delta = \theta_T - \theta_0$ directly in parameter space. This paper maps key structural properties of task vectors—specificity, superposition, and graded magnitude—onto black-box single-token behavior on unrelated inputs.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Introduces the concept of behavioral shadows and demonstrates executable capability transfer via single-word near-tie probing with zero target-task data.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Backed by four rigorous controls (including MILP exact matching), a 5-acquisition factorial, seven target benchmarks, adaptation sweeps, representational diagnostics, and explicit failure boundaries.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear, disciplined, and refreshingly candid about statistical power, low channel bandwidth, and non-transferable regimes.
- Value: ⭐⭐⭐⭐⭐ Offers foundational insights into post-training geometry, subliminal transfer mechanisms, and black-box IP leakage risks for public-base fine-tuned LLMs.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Dynamic Minimax Regret Optimization for Robust LLM Post-Training](dynamic_minimax_regret_optimization_for_robust_llm_post-training.md)
- [\[ICLR 2027\] Post-Training at the Edge of Detectability: A Game-Theoretic Approach to Fine-Tuning](post-training_at_the_edge_of_detectability_a_game-theoretic_approach_to_fine-tun.md)
- [\[ICLR 2027\] Calibrating LLM Explanations to Human Decisions with Reinforcement Learning](calibrating_llm_explanations_to_human_decisions_with_reinforcement_learning.md)
- [\[NeurIPS 2026\] Consolidating Rewarded Perturbations for LLM Post-Training](../../NeurIPS2026/llm_alignment/consolidating_rewarded_perturbations_for_llm_post_training.md)
- [\[ICLR 2026\] Spectrum Tuning: Post-Training for Distributional Coverage and In-Context Steerability](../../ICLR2026/llm_alignment/spectrum_tuning_post-training_for_distributional_coverage_and_in-context_steerab.md)

</div>

<!-- RELATED:END -->
