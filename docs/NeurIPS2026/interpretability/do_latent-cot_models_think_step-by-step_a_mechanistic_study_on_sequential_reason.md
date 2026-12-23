---
title: >-
  [Paper Note] Do Latent-CoT Models Think Step-by-Step? A Mechanistic Study on Sequential Reasoning Tasks
description: >-
  [NeurIPS 2026][interpretability][latent-cot] A mechanistic study of CODI on sequential polynomial tasks reveals a two-stream late-fusion circuit on short horizons and a late-bottleneck compression on long horizons, explained by task-level algebraic compressibility.
tags:
  - NeurIPS 2026
  - interpretability
  - latent-cot
  - mechanistic-interpretability
  - sequential-reasoning
date: 2026-11-30
content_hash: 260200449mechanis
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/interpretability/do_latent-cot_models_think_step-by-step_a_mechanistic_study_on_sequential_reason/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/interpretability/do_latent-cot_models_think_step-by-step_a_mechanistic_study_on_sequential_reason/) for clean math rendering, diagrams, and cross-venue search.

# Do Latent-CoT Models Think Step-by-Step? A Mechanistic Study on Sequential Reasoning Tasks

**Conference**: NeurIPS 2026  
**arXiv**: [2602.00449](https://arxiv.org/abs/2602.00449)  
**Paper**: [arXiv](https://arxiv.org/abs/2602.00449)  
**Area**: Mechanistic Interpretability  
**Keywords**: Latent Chain-of-Thought, Mechanistic Interpretability, Sequential Reasoning, State Compression, Activation Patching  
**Web**: [https://en.papernotes.org/NeurIPS2026/interpretability/do_latent-cot_models_think_step-by-step_a_mechanistic_study_on_sequential_reason/](https://en.papernotes.org/NeurIPS2026/interpretability/do_latent-cot_models_think_step-by-step_a_mechanistic_study_on_sequential_reason/)  

## TL;DR
Investigating the teacher-student self-distilled latent-CoT model (CODI) on strictly sequential polynomial iteration tasks with ground-truth intermediate states reveals a two-stream late-fusion mechanism on short horizons and a late-bottleneck compression on long horizons, with task algebraic compressibility formally governing the failure of latent rollouts under prime moduli.

## Background & Motivation
Large Language Models have demonstrated substantial competence on complex multi-step reasoning tasks, largely fueled by explicit Chain-of-Thought (CoT) prompting, where models break down difficult queries into discrete intermediate deductions verbalized in natural language. However, generating explicit CoT rationales introduces severe inference overhead, high decoding latency, and vulnerability to cumulative discrete sampling errors. To overcome these constraints, recent research has explored latent Chain-of-Thought architectures (such as CODI and Coconut) that introduce internal continuous "thought tokens" or recurrent computation loops. By distilling explicit CoT traces into hidden representations, these models seek to retain the computational depth and expressivity of multi-step reasoning without the decoding latency of textual generation.

Nevertheless, because latent CoT confines computation within high-dimensional continuous activation spaces, its opacity creates a critical interpretability gap: absent natural language text, it is difficult to verify whether the model is executing genuine step-by-step reasoning or merely exploiting shallow heuristics and shortcut representations. Existing mechanistic interpretability research has primarily investigated standard implicit computation in fixed-depth transformers or attention retrieval over discrete explicit CoT tokens, leaving the internal causal mechanics of continuous thought channels largely unexplored. End-to-end task accuracy alone cannot distinguish genuine iterative state accumulation from shortcut heuristics, nor does it reveal why continuous reasoning generalizes in some domains but abruptly collapses in others.

To systematically understand internal latent reasoning, this paper investigates CODI under controlled, strictly sequential polynomial iteration tasks with known intermediate states. By combining logit-lens decoding, linear probes, self-attention routing analysis, and targeted activation patching, the authors map out internal representations across task depths and difficulties. **The core idea is to causally dissect the latent thought channel into a two-stream routing circuit, demonstrate the horizon-dependent transition from faithful bridge states to late-bottleneck compression, and establish a task-level algebraic compressibility theory proving that operator contraction governs the viability of latent reasoning rollouts.**

## Method

### Overall Architecture
The investigation focuses on CODI (Continuous Chain-of-Thought via Self-Distillation) applied to sequential polynomial iteration tasks $s_t = (s_{t-1} x_t + b) \pmod m$. The teacher model is trained to output an explicit state trace followed by a pre-answer boundary token `[Ans]` and the final answer. The student model replaces the text trace with a fixed sequence of continuous latent thought tokens $[\ell_1] \dots [\ell_p]$ (default $p=6$) between learned `[BoT]` and `[EoT]` delimiters, trained jointly with an $\ell_1$ feature-distillation loss at `[Ans]` and cross-entropy on the final answer. Four complementary mechanistic tools (Logit Lens, linear probes, attention maps, and activation patching) dissect the internal computation of the student model.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    In["Input Sequence (x1, ..., xn+1)"] --> Split{"Prefix vs Terminal Input Split"}
    Split -->|"Prefix Inputs x1..xn"| LatentCh["Latent Thought Channel<br/>[BoT] -> l1..lp -> [EoT]"]
    Split -->|"Final Input xn+1"| DirectCopy["Attention Direct-Copy Pathway"]
    LatentCh -->|"Short: Explicit Bridge State<br/>Long: Late Bottleneck State"| Readout["Latent State Readout"]
    DirectCopy --> ReadoutAns["[Ans] Boundary Position"]
    Readout --> ReadoutAns
    ReadoutAns --> Fusion["Late Feature Fusion & Unembedding"]
    Fusion --> Out["Final Prediction sn+1"]
```

### Key Designs

**1. Two-Stream Routing and Late-Fusion Circuit: Division of Labor Between Latent Thoughts and Terminal Input**

Addressing how the model passes intermediate derivations to the output without textual rationales, the study demonstrates that CODI does not blend all computations uniformly into the continuous vectors. Instead, on two-hop tasks ($x_1, x_2, x_3$ with intermediate bridge state $s_2 = s_1 x_2 + 1 \pmod{50}$ and target $s_3 = s_2 x_3 + 1 \pmod{50}$), the model implements a strict two-stream division of labor. Logit-lens decoding and linear probes show that the bridge state $s_2$ is robustly represented across latent positions $[\ell_1] \dots [\ell_6]$ (logit-lens decoding probability 0.359 to 0.709; linear probe accuracy near 1.0). In stark contrast, the final input $x_3$ is completely unrepresented within the latent channel, but is copied directly into the `[Ans]` residual stream via specialized attention heads (reaching a probe probability of 0.85 at `[Ans]`).

Causal interventions provide decisive evidence for this separation. In activation patching experiments, injecting clean activations into an $x_2$-corrupted run at early latent steps ($\ell_1, \ell_2$) restores 70% to 80% accuracy (and 100% at `[BoT]`), whereas patching an $x_3$-corrupted run inside the latent positions yields exactly 0% recovery. Clean patches for $x_3$ recover 100% accuracy only when injected into the `[Ans]` residual stream at Layer 2. Targeted attention knockouts further reveal that blocking attention from `[Ans]` to all latent tokens collapses accuracy to 3.8%, while leave-one-in experiments demonstrate that early-to-middle latent steps ($\ell_1 \dots \ell_4$) independently restore 80% to 97% of performance. Thus, the model uses early latent tokens to construct and sustain the bridge state, which is then routed to `[Ans]` for late fusion with the directly copied final input $x_3$.

**2. Horizon Decay and Late-Bottleneck Compression: Collapse of Intermediate Trace Visibility**

When scaling the task depth to $n \ge 4$ (up to $n=31$), intuitive reasoning suggests that the latent channel should expand to sequentially instantiate intermediate states $(s_2, \dots, s_n)$. However, mechanistic analyses reveal a severe collapse of intermediate-state visibility. Across 4-hop, 5-hop, 7-hop, and 9-hop tasks modulo 50, intermediate states $s_2, \dots, s_{n-2}$ become completely undecodable across both input and latent tokens. The latent channel concentrates almost exclusively on the final bridge state $s_n$ (and occasionally the penultimate state $s_{n-1}$).

Ablations show that neither scaling latent tokens $p \in \{1, \dots, 20\}$ nor scaling the transformer architecture (up to 7 layers and 8 heads) induces a full step-by-step rollout; the model consistently adheres to a late-bottleneck strategy. Loss ablations show that omitting feature distillation preserves this late-bottleneck signature, whereas omitting both distillation and the explicit teacher loss entirely eliminates intermediate-state formation. This indicates that while explicit teacher supervision instills stepwise state computation into the shared representations, the fixed-budget student objective actively compresses prefix history into a short, late-bottleneck update that computes only the final intermediate needed for answer generation.

**3. Task-Level Compressibility Theory: Algebraic Contractions vs. Bijective Incompressibility**

To explain why late-bottleneck reasoning succeeds on composite moduli but collapses under prime moduli, the authors formalize task-level compressibility over the ring $R_m = \mathbb{Z}/m\mathbb{Z}$. For the affine update $f_x(s) = sx + b \pmod m$:

$$f_x \text{ is bijective} \iff \gcd(x, m) = 1$$

When $\gcd(x, m) = d > 1$, multiplication by $x$ induces an exact $d$-to-1 contraction, shrinking the image size to $m/d$ and irreversibly discarding fine-grained prefix state information. Under uniform input sampling, non-unit multipliers occur with probability $q(m) = 1 - \frac{\varphi(m)}{m-1}$. The terminal all-unit suffix length $L = T - \tau$ follows a geometric tail with expected length:

$$\mathbb{E}[L] = \frac{u(m)\left(1 - u(m)^T\right)}{1 - u(m)}, \quad u(m) = \frac{\varphi(m)}{m-1}$$

For composite $m=50$ ($u(50) \approx 0.408$), recent contraction events occur with high probability near the end of the sequence, algebraically erasing early prefix dependencies. Consequently, $s_T$ depends only on a low-entropy summary of the prefix plus the last few operations, rendering the late-bottleneck strategy viable. In contrast, when $m=p$ is prime, every non-zero multiplier is a unit, making all transition maps bijective permutations. The unrolled polynomial:

$$s_T \equiv x_1 \prod_{i=2}^T x_i + b \sum_{t=2}^T \prod_{i=t+1}^T x_i \pmod p$$

preserves algebraic dependence across the entire history through multiplicative chains of length $\Theta(T)$. Without lossy contractions, predicting $s_T$ requires sustained state tracking across all steps, stressing the fixed latent budget and causing both accuracy and intermediate-state decodability to collapse.

### A Worked Example: Two-Hop Reasoning and State-Swap Intervention

To illustrate the two-stream late-fusion circuit and its causal role:
1. **Inputs and Forward Propagation**: Consider inputs $x_1=3, x_2=4, x_3=7$ with $m=50, b=1$.
    - First hop: $s_1 = 3$, $s_2 = (3 \times 4 + 1) \pmod{50} = 13$.
    - Second hop (target): $s_3 = (13 \times 7 + 1) \pmod{50} = 92 \pmod{50} = 42$.
    - Processing: The encoder ingests $x_1, x_2, x_3$. Early latent tokens `[BoT]` and $[\ell_1] \dots [\ell_4]$ compute and represent $s_2 = 13$ (probes achieve near 1.0 accuracy for 13, showing 0 decodability for $x_3$). In parallel, attention heads copy $x_3=7$ directly into `[Ans]`. At `[Ans]`, the model combines $s_2=13$ and $x_3=7$ to predict 42.
2. **State-Swap Intervention**:
    - Pair prompt A with prompt B sharing $x_3=7$ but with $x_1'=2, x_2'=5$, yielding bridge state $s_2' = (2 \times 5 + 1) \pmod{50} = 11$ and answer $s_3' = (11 \times 7 + 1) \pmod{50} = 28$.
    - Replacing the residual stream of prompt A with cached activations from prompt B at $[\ell_1]$ changes the prediction in 97.5% of cases and flips the output specifically to 28 in 80.1% of cases. At $[\ell_5]$, the flip rate drops to 0.5%, and at $[\ell_6]$ it is 0%, proving that the bridge state is causally established in early latent steps.

## Key Experimental Results

### Main Results
Comparison of Full-CoT, standard non-CoT transformers, and CODI on sequence-length 32 iteration tasks across moduli $m \in \{41, \dots, 50\}$ (all models use a 3-layer, 2-head architecture).

| Modulus $m$ | Type | Full-CoT (%) | Non-CoT (%) | CODI (%) | Performance & Mechanistic Behavior |
|---|---|---|---|---|---|
| 41 | Prime | 100.00 | 5.44 | 8.67 | Incompressible; both CODI and Non-CoT collapse |
| 42 | Composite | 100.00 | 35.73 | 66.40 | Strong algebraic contraction; CODI significantly outperforms Non-CoT |
| 43 | Prime | 28.66 | 5.31 | 8.59 | Incompressible full-history dependence; latent reasoning fails |
| 44 | Composite | 97.30 | 18.44 | 34.19 | Subgroup contraction; performance recovers |
| 45 | Composite | 100.00 | 39.94 | 67.05 | Rich non-unit factors; late-bottleneck strategy succeeds |
| 46 | Composite | 93.60 | 5.93 | 16.74 | Even factor contractions provide partial compression |
| 47 | Prime | 90.85 | 2.08 | 8.31 | Bijective field; continuous thought channel fails completely |
| 48 | Composite | 100.00 | 45.62 | 91.07 | Highly composite modulus; CODI closely approaches Full-CoT |
| 49 | Composite | 100.00 | 8.50 | 19.97 | Prime square; few zero divisors; intermediate difficulty |
| 50 | Composite | 100.00 | 25.81 | 43.95 | Default benchmark; exhibits pronounced late-bottleneck reasoning |

### Ablation Study

**Table 1: Targeted Attention Knockouts at `[Ans]` Readout (Two-Hop Task, Baseline Accuracy = 100%)**

| Knockout / Leave-One-In Setting | Final Accuracy (%) | Mechanistic Interpretation |
|---|---|---|
| Clean Model (No knockout) | 100.0 | Baseline two-stream late-fusion operation |
| Block all latent sources (`[BoT]`, $\ell_1 \dots \ell_6$, `[EoT]`) | 3.8 | Severing latent readout destroys prediction capacity |
| Leave-in `[BoT]` alone | 4.9 | Bridge state representation not yet stabilized |
| Leave-in $\ell_1$ alone | 87.0 | Early latent token recovers strong bridge state signal |
| Leave-in $\ell_2$ alone | 97.0 | Primary causal routing source for the bridge state |
| Leave-in $\ell_3$ alone | 94.0 | Sustained bridge state readout to `[Ans]` |
| Leave-in $\ell_4$ alone | 80.0 | Bridge state remains accessible |
| Leave-in $\ell_5$ alone | 47.0 | Causal readout capacity begins to decay |
| Leave-in $\ell_6$ alone | 28.0 | Tail latent token hands off to `[EoT]` |
| Leave-in `[EoT]` alone | 4.0 | Delimiter token does not serve as a direct readout carrier |

**Table 2: Long-Horizon (31-Hop, Modulus 50) Latent Step and Training Objective Ablations**

| Ablation Dimension | Experimental Setting | Late State $s_n$ Decodability | Full Chain $(s_1 \dots s_n)$ Decodability | Core Finding |
|---|---|---|---|---|
| Latent Steps $p$ | $p \in \{1, 2, 3, 6, 9, 12, 20\}$ | Reliably Decodable ($p \ge 2$) | Undecodable across all $p$ | Increasing latent token budget does not induce full rollout |
| Model Architecture | 2L-2H up to 7L-8H | Reliably Decodable | Undecodable across all configs | Capacity scaling does not alter late-bottleneck strategy |
| Loss: Remove Distillation | Teacher CoT + Student Ans CE | Reliably Decodable | Undecodable | Distillation alone is not required for late bottleneck |
| Loss: Remove Distillation & Teacher | Student Ans CE only | Undecodable (Collapses) | Undecodable | Teacher supervision is essential for internal state formation |

### Key Findings
- **Two-Stream Segregation**: In short-horizon tasks, latent tokens construct the bridge state early in the trajectory ($\ell_1, \ell_2$), while the final input is routed through an attention copy path; prediction occurs via late fusion at `[Ans]`.
- **Late-Bottleneck Compression in Long Tasks**: Latent CoT does not sustain a step-by-step rollout across long horizons. Instead, early states are compressed into a black-box representation, exposing only the final 1–2 intermediate states.
- **Algebraic Compressibility Governs Feasibility**: Composite moduli introduce many-to-one contractions that erase early state distinctions, enabling late-bottleneck solutions under a fixed compute budget. Prime moduli enforce bijective permutations, demanding full-history retention and destabilizing latent computation.
- **Cross-Domain Generalization via FSC**: In finite-state function composition tasks, tuning the bijective fraction $\alpha$ exactly mirrors the polynomial findings: $\alpha < 1$ sustains short-horizon rollouts and long-horizon late bottlenecks, while $\alpha = 1$ leads to collapse on long sequences.

## Highlights & Insights
- **Groundbreaking Causal Dissection**: Moves beyond surface-level evaluation of latent CoT accuracy to causally isolate internal continuous tokens via activation patching and state-swaps, establishing when internal reasoning is faithful versus compressed.
- **Discovery of the Two-Stream Circuit**: Uncovers an elegant division of labor in transformer latent reasoning, separating dynamic state accumulation from static terminal operand routing.
- **Rigorous Mathematical Formalization**: Bridges empirical interpretability observations with algebraic semigroup contractions, establishing that data-level compressibility dictates the viability of continuous-thought distillation.

## Limitations & Future Work
- **Synthetic vs. Naturalistic Reasoning**: The tasks are strictly deterministic polynomial iterations and finite-state automata with exact ground truth; the degree to which algebraic compressibility maps onto fuzzy linguistic ambiguity and semantic redundancy in natural language remains to be quantified.
- **Scope of Architecture**: The study concentrates on CODI-style teacher-student self-distillation with fixed latent tokens. Extending these mechanistic analyses to looped transformers, recurrent state spaces, and adaptive-depth models is a key open question.
- **Architectural Implications**: Because incompressible tasks break fixed-budget continuous computation, future architectures should incorporate dynamic latent allocation or adaptive fallback to discrete tokens when encountering bijective dynamics.

## Related Work & Insights
- **vs Iteration Head (Cabannes et al., 2024)**: While explicit CoT models use attention iteration heads to index generated discrete tokens as external memory, latent-CoT models eliminate this external cache, instead compressing prefix history into a late-bottleneck internal state.
- **vs Scratchpad Thinking (Goyal et al., 2025) & Shortcut Studies (Zhang et al., 2025b)**: Complementing findings on storage-computation alternation and shortcuts, this work provides the underlying mathematical reason: task-level incompressibility forces models into shortcuts or causes breakdown under fixed continuous budgets.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Pioneering mechanistic and causal investigation of continuous latent-CoT reasoning with an original algebraic compressibility framework.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across logit-lens decoding, linear probes, attention knockouts, activation patching, state-swaps, modular sweeps, and finite-state composition.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous logical progression connecting empirical mechanistic discoveries with mathematical proofs and cross-domain validation.
- Value: ⭐⭐⭐⭐⭐ Foundational reference for understanding the capacity boundaries, failure modes, and architectural requirements of continuous-thought reasoning.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Inside the Loop: A Mechanistic Study of Weight-Tied Transformers on Depth-Bound Algorithmic Tasks](https://en.papernotes.org/NeurIPS2026/interpretability/inside_the_loop_a_mechanistic_study_of_weight-tied_transformers_on_depth-bound_a/)
- [\[AAAI 2026\] Using Certifying Constraint Solvers for Generating Step-wise Explanations](../../AAAI2026/interpretability/using_certifying_constraint_solvers_for_generating_step-wise_explanations.md)
- [\[NeurIPS 2026\] On the Recall Scaling Laws in Mamba: A Theoretical and Mechanistic Study via Hashing](https://en.papernotes.org/NeurIPS2026/interpretability/on_the_recall_scaling_laws_in_mamba_a_theoretical_and_mechanistic_study_via_hash/)
- [\[NeurIPS 2026\] How Do Language Models Understand Tables? A Mechanistic Analysis of Cell Location](https://en.papernotes.org/NeurIPS2026/interpretability/how_do_language_models_understand_tables_a_mechanistic_analysis_of_cell_location/)
- [\[NeurIPS 2026\] Listening to the Wise Few: Query–Key Alignment Unlocks Latent Correct Answers in Large Language Models](listening_to_the_wise_few_querykey_alignment_unlocks_latent_correct_answers_in_l.md)

</div>

<!-- RELATED:END -->
