---
date: 2026-10-28
content_hash: 5781ab083be1d25d
description: '[NeurIPS 2026][Reasoning][Latent Chain-of-Thought] Through mechanistic
  interpretability of continuous-thought teacher-student distillation (CODI) on strictly
  sequential polynomial tasks, this paper reveals a dual-route late-fusion architecture
  on short horizons that degrades into a late-bottleneck shortcut on long horizons
  and completely collapses under algebraically incompressible prime-modulus regimes.'
tags:
- NeurIPS 2026
- Reasoning
- Latent Chain-of-Thought
- Mechanistic Interpretability
- Sequential Reasoning
- Task Compressibility
- Information Bottleneck
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_reasoning/do_latent_cot_models_think_step_by_step_a_mechanistic_study_on_sequential_reason/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_reasoning/do_latent_cot_models_think_step_by_step_a_mechanistic_study_on_sequential_reason/) for clean math rendering, diagrams, and cross-venue search.

# Do Latent-CoT Models Think Step-by-Step? A Mechanistic Study on Sequential Reasoning Tasks

**Conference**: NeurIPS 2026  
**arXiv**: [2602.00449](https://arxiv.org/abs/2602.00449)  
**OpenReview**: [https://openreview.net/forum?id=LAS8pm4WJ6](https://openreview.net/forum?id=LAS8pm4WJ6)  
**Area**: Reasoning  
**Keywords**: Latent Chain-of-Thought, Mechanistic Interpretability, Sequential Reasoning, Task Compressibility, Information Bottleneck  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_reasoning/do_latent_cot_models_think_step_by_step_a_mechanistic_study_on_sequential_reason/](https://en.papernotes.org/NeurIPS2026/llm_reasoning/do_latent_cot_models_think_step_by_step_a_mechanistic_study_on_sequential_reason/)  

## TL;DR
Through mechanistic interpretability of continuous-thought teacher-student distillation (CODI) on strictly sequential polynomial tasks, this paper reveals a dual-route late-fusion architecture on short horizons that degrades into a late-bottleneck shortcut on long horizons and completely collapses under algebraically incompressible prime-modulus regimes.

## Background & Motivation
Large language models have demonstrated impressive multi-step deductive competence, traditionally categorized into implicit reasoning (multi-hop computation inside standard fixed-depth feedforward layers without producing text) and explicit reasoning (generating verbalized tokens such as natural language Chain-of-Thought). Recently, latent Chain-of-Thought (Latent-CoT, exemplified by CODI) has emerged as an attractive third paradigm: by introducing continuous "thought tokens" and distilling explicit reasoning traces into internal hidden states, it promises the expressivity and extra computation depth of explicit reasoning without the decoding latency and fragility of long textual rationales.

However, compressing reasoning into continuous vectors renders internal operations opaque. Without natural language traces as an interpretable window, it remains fundamentally unverified whether a latent-thought model performs genuine step-by-step reasoning or merely resorts to superficial heuristic shortcuts. While prior mechanistic interpretability literature has extensively examined explicit CoT and standard implicit transformers, the causal pathways governing how latent tokens form, maintain, and route intermediate state representations across multi-step sequences remain largely uncharted. Accuracy alone cannot distinguish faithful compositional reasoning from shortcut memorization.

To resolve whether and when latent-thought models genuinely think step-by-step, this work studies the representative self-distilled latent-CoT model CODI on sequential polynomial-iteration tasks with well-defined ground-truth intermediate states. **The core idea is to causally dissect the latent-thought trajectory using Logit Lens, linear probing, attention analysis, and activation patching, uncovering a dual-route late-fusion mechanism and formulating a task compressibility theory proving that many-to-one algebraic contractions enable late-bottleneck computation while bijective dynamics force full-history dependence that breaks latent rollouts.**

## Method

### Overall Architecture
The investigation centers on CODI trained on sequential polynomial iteration over rings $R_m := \mathbb{Z}/m\mathbb{Z}$. Given inputs $x_1, \dots, x_{n+1} \in \mathbb{Z}_m$, intermediate states follow $s_1 = x_1$ and $s_t = (s_{t-1} \cdot x_t + b) \pmod m$ (default $m=50, b=1$). The teacher generates explicit step-by-step traces before predicting $s_{n+1}$, while the student generates $p$ continuous latent thought tokens $\ell_1, \dots, \ell_p$ between `[BoT]` and `[EoT]` markers, predicting $s_{n+1}$ at `[Ans]` and aligning internal representations with the teacher via an $\ell_1$ self-distillation loss at `[Ans]`.

To map the student's internal computation, the authors deploy four complementary mechanistic probes: Logit Lens (decoding residual streams via the unembedding matrix), linear classification probes on frozen activations, attention heatmap inspection with targeted knockout ablations, and causal activation patching (replacing corrupted activations with clean ones across layers and token phases).

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input Sequence<br/>x_1, ..., x_{n+1}"] --> B["Latent Thought Channel<br/>[BoT], ℓ_1~ℓ_p construct bridge state s_n"]
    A --> C["Direct Routing Pathway<br/>x_{n+1} copied directly to [Ans] readout"]
    B --> D["Late Fusion Readout<br/>[Ans] combines latent bridge state & x_{n+1}"]
    D --> E["Causal Intervention & Probing<br/>Activation patching / Attention knockout"]
    E --> F["Task Compressibility Phase Transition<br/>Composite contraction vs Prime full-history"]
    F --> G["Predict Final State s_{n+1}"]
```

### Key Designs

**1. Latent Thought Channel: Formation and Decodability of Intermediate Bridge States**
In sequential multi-hop problems, the first $n$ inputs determine the bridge state $s_n$, which is then iteratively composed with $x_{n+1}$ to produce $s_{n+1}$. To test whether continuous thought tokens genuinely encode intermediate computation rather than arbitrary noise, the residual stream activations $h_t^{(l)}$ at latent positions are projected to vocabulary distributions via the unembedding layer $\tilde{z}_t^{(l)} = W_U \mathrm{LN}(h_t^{(l)}) + b_U$. On 2-hop tasks ($n=2$), intermediate state $s_2$ becomes strongly decodable throughout latent thought positions $[\ell_1] \sim [\ell_6]$, with average decoding probability spanning 0.359 to 0.709 across layers and inputs. Linear probes trained on frozen activations corroborate this, reaching near 1.0 test accuracy on $s_2$ across all latent tokens after layer 2. This proves that the latent channel functions as an active scratchpad maintaining intermediate bridge state representations.

**2. Direct Routing Pathway and Late Fusion Readout: Division of Labor**
The final prediction requires both intermediate state $s_n$ and final input $x_{n+1}$. Attention analysis reveals that attention heads at the `[Ans]` position allocate sharp attention weights directly onto the final input token $x_{n+1}$, establishing a direct, copy-like routing pathway. Linear probing confirms that while $x_{n+1}$ is virtually undecodable inside latent tokens $[\ell_1] \sim [\ell_6]$, its decodability jumps to ~0.85 at `[Ans]`. Attention knockout experiments show that jointly masking attention from `[Ans]` to `[BoT]`, $\ell_1 \sim \ell_6$, and `[EoT]` collapses accuracy to 3.8%; leave-one-in experiments show that retaining any early-to-middle latent token ($\ell_1 \sim \ell_4$) recovers 80%~97% accuracy, whereas `[BoT]` or `[EoT]` alone achieves less than 5%. Complementary causal activation patching confirms this division: patching clean activations into $x_3$-corrupted runs at latent positions yields 0% recovery, whereas patching at `[Ans]` (L2-Post) yields 100% recovery. Conversely, patching $x_2$-corrupted runs at `[BoT]` and early latent steps $\ell_1, \ell_2$ yields 70%~100% recovery. Thus, CODI implements a dual-route mechanism: the latent channel computes and stores the bridge state, while the final input is routed directly to `[Ans]` for late fusion.

**3. Late-Bottleneck Collapse on Long Horizons: Partial Rollouts**
When sequence depth increases to $n \ge 4$ (up to $n=31$), CODI fails to maintain a progressive step-by-step rollout across $(s_1, \dots, s_n)$. Logit Lens and linear probes over input and latent positions demonstrate that earlier intermediates ($s_2, \dots, s_{n-2}$) vanish from the latent stream. Instead, only the final intermediate $s_n$ (and occasionally the penultimate state $s_{n-1}$) is decodable in the latent trajectory. Causal activation patching mirrors this phenomenon: clean patches into earlier inputs $x_i$ produce negligible recovery, whereas corruptions at later inputs are strongly rescued by patching late latent tokens. Sweeping latent step counts ($p \in \{1, \dots, 20\}$) and scaling transformer depth/heads (up to 7 layers, 8 heads) fails to induce full step-by-step rollouts, proving that CODI inherently contracts multi-step reasoning into a partial, late-bottleneck computation.

**4. Task Compressibility Theory: Contraction Factor and Algebraic Incompressibility**
To formalize why latent rollouts collapse and why model performance bifurcates across moduli, the authors formulate an algebraic theory over the ring $R_m := \mathbb{Z}/m\mathbb{Z}$. The affine map $f_x(s) = sx + b \pmod m$ is a permutation if and only if $\gcd(x, m) = 1$. When $d = \gcd(x, m) > 1$, $f_x$ is an exact $d$-to-1 contraction, shrinking the image size to $m/d$. For composite moduli (e.g., $m=50$), the probability of encountering non-unit multipliers is $q(m) > 0$. The length of the terminal all-unit suffix $L = T - \tau$ follows a geometric tail with expectation:
$$\mathbb{E}[L] = \frac{u(m)(1 - u(m)^T)}{1 - u(m)}$$
This ensures frequent contraction events near the end of the sequence, allowing the final label $s_T$ to depend merely on a low-entropy summary of the prefix plus the short terminal suffix. This makes late-bottleneck strategies viable. In contrast, for prime moduli $m=p$, all non-zero elements are units, making every step a bijection:
$$s_T \equiv x_1 \prod_{i=2}^T x_i + b \sum_{t=2}^T \prod_{i=t+1}^T x_i \pmod p$$
This high-degree polynomial over $\mathbb{F}_p$ preserves full-history dependence without algebraic annihilation. A fixed latent budget cannot sustain this incompressible multi-hop memory, causing latent reasoning signatures and accuracy to collapse. This algebraic insight generalizes to finite-state function composition (FSC), where transition rank $r_i = |\operatorname{Im}(f_i)|$ directly controls the compressibility phase transition.

### Loss & Training
The teacher is trained with standard cross-entropy over explicit CoT steps and the final answer. The student is trained with cross-entropy on the final answer plus an $\ell_1$ feature distillation loss at `[Ans]` with stop-gradient on the teacher:
$$\mathcal{L} = \mathcal{L}_{\text{CE}}^{\text{student}} + \mathcal{L}_{\text{CE}}^{\text{teacher}} + \lambda \frac{\mathcal{L}_{\text{distill}}}{\sigma(\mathcal{L}_{\text{distill}})}$$
Models use a 3-layer, 2-head GPT-2 architecture ($d=256$, 6 latent tokens), optimized via AdamW (learning rate $3 \times 10^{-4}$, cosine decay, warmup 0.03, weight decay 0.1) in BF16 precision over 1,000 epochs.

## Key Experimental Results

### Main Results
Accuracy (%) comparison across moduli $m$ on total sequence length 32 ($T=32$) using a 3-layer, 2-head transformer, aggregated over sequence lengths:

| Modulus $m$ Type | Modulus $m$ | Full-CoT (Explicit) | Non-CoT (Implicit) | CODI (Latent-CoT) |
| :--- | :--- | :--- | :--- | :--- |
| Prime (Incompressible) | $m=41$ | **100.00%** | 5.44% | 8.67% |
| Composite (Compressible) | $m=42$ | **100.00%** | 35.73% | 66.40% |
| Prime (Incompressible) | $m=43$ | 28.66% | 5.31% | 8.59% |
| Composite (Compressible) | $m=44$ | **97.30%** | 18.44% | 34.19% |
| Composite (Compressible) | $m=45$ | **100.00%** | 39.94% | 67.05% |
| Composite (Compressible) | $m=46$ | **93.60%** | 5.93% | 16.74% |
| Prime (Incompressible) | $m=47$ | **90.85%** | 2.08% | 8.31% |
| Composite (Compressible) | $m=48$ | **100.00%** | 45.62% | 91.07% |
| Composite (Compressible) | $m=49$ | **100.00%** | 8.50% | 19.97% |
| Composite (Default) | $m=50$ | **100.00%** | 25.81% | 43.95% |

### Ablation Study
Ablations on training objectives, attention routing, and causal interventions on $n=31$ and 2-hop tasks with $m=50$:

| Configuration / Intervention | Target Position / Component | Metric / Accuracy Recovery | Mechanistic Takeaway |
| :--- | :--- | :--- | :--- |
| Loss: Distillation Ablation | Remove $\mathcal{L}_{\text{distill}}$, keep teacher & student | Late state $s_n$ persists | Distillation term alone is not the sole driver of late rollouts |
| Loss: Teacher Ablation | Remove both $\mathcal{L}_{\text{distill}}$ and $\mathcal{L}_{\text{teacher}}$ | Late state $s_n$ disappears | Teacher supervision forces shared representations to retain state structure |
| Attention Knockout: Joint | Block `[Ans]` to `[BoT]`, $\ell_1 \sim \ell_6$, `[EoT]` | Accuracy drops to **3.8%** | Latent channel is strictly required to route bridge state to readout |
| Attention Knockout: Leave-in $\ell_2$ | Only permit `[Ans]` attending to $\ell_2$ | Accuracy recovers to **97.0%** | Early-to-middle latent steps complete the bridge state synthesis |
| Activation Patching: $x_3$ corruption | Patch clean into latent tokens vs `[Ans]` | Latent: **0%** / `[Ans]`: **100%** | Final input bypasses latent channel via direct routing to `[Ans]` |
| State-Swap Intervention: swap $s_2$ | Replace activation at `[BoT]`, $\ell_1, \ell_2$ | Prediction flip to B: **71.5% ~ 90.1%** | Intermediate state exerts strong causal control early in latent trajectory |

### Key Findings
1. **Prime-Composite Performance Chasm**: Incompressible prime moduli cause severe degradation in CODI (8.3%~8.7%) and Non-CoT (2.1%~5.4%), while explicit Full-CoT maintains ~100% accuracy. This highlights the indispensable power of discrete external memory when tasks resist information contraction.
2. **Compressibility Dictates Reasoning Transition**: On FSC tasks, when the bijective ratio is $\alpha=0.0$ (fully compressive), faithful step-by-step latent computation persists up to 5 hops. At $\alpha=1.0$ (fully bijective), reasoning collapses beyond 4 hops. The transition point is governed by the ratio of task compressibility relative to the model's effective representation capacity.

## Highlights & Insights
- **Dual-Route Architecture Revealed**: Mechanistically proves that self-distilled latent-CoT does not route all tokens sequentially through continuous thoughts; instead, it delegates intermediate aggregation to latent tokens and final inputs to an attention copy shortcut, merging them via late fusion.
- **Algebraic Contraction as a Lens on Memorization**: Connects abstract ring theory ($\gcd(x, m)$ $d$-to-1 contractions) to deep learning internal mechanics, demonstrating that task-level information erasure is what makes short latent scratchpads effective.
- **Skeptical Re-evaluation of Latent Reasoning Claims**: Demonstrates that continuous latent thoughts do not spontaneously develop long sequential chains; they heavily favor partial late-bottleneck shortcuts, setting theoretical bounds for continuous reasoning architectures.

## Limitations & Future Work
- **Scope Limited to Synthetic Polynomial and Automata Tasks**: The empirical results rely on modular polynomial iteration and finite-state function composition, which possess pristine algebraic structure unlike the noisy, semantic redundancy of natural language.
- **Static Distilled Architecture**: Focuses primarily on CODI (fixed-length latent vectors with teacher distillation) and does not cover looped transformers, dynamic adaptive-compute halting, or recurrent memory states.
- **Future Direction in Continuous-Symbolic Hybrids**: Future work should explore hybrid architectures that dynamically switch between continuous compression for contractive subroutines and explicit discrete tokens for incompressible bijective reasoning steps.

## Related Work & Insights
- **vs. Iteration Head (Cabannes et al., 2024)**: Cabannes et al. demonstrated that explicit CoT utilizes attention heads to recycle previously emitted tokens as an external tape; this work probes latent-CoT and reveals that continuous vectors collapse into late-stage bottlenecks rather than maintaining a full rollout.
- **vs. Expressivity Limits of Implicit Transformers (Merrill & Sabharwal, 2023; Saunshi et al., 2025)**: While prior work bounded standard transformers by depth, this work demonstrates that adding latent tokens still inherits depth-like capacity bounds when tasks are algebraically incompressible.
- **vs. Latent Reasoning Models (Shen et al., 2025; Hao et al., 2024)**: Prior literature focused on end-to-end task metrics; this paper provides the first causal mechanistic audit showing that reported latent reasoning gains often stem from task-compressible shortcuts rather than genuine multi-step deductions.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ [Pioneering mechanistic and causal dissection of continuous latent-CoT models]
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ [Extensive battery of Logit Lens, probing, attention knockout, patching, state-swap, and FSC experiments]
- Writing Quality: ⭐⭐⭐⭐⭐ [Exceptionally clear formalization of algebraic contraction and mechanistic routing pathways]
- Value: ⭐⭐⭐⭐⭐ [Crucial foundational insights for designing and evaluating next-generation non-verbalized reasoning LLMs]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Inside the Loop: A Mechanistic Study of Weight-Tied Transformers on Depth-Bound Algorithmic Tasks](https://en.papernotes.org/NeurIPS2026/llm_reasoning/inside_the_loop_a_mechanistic_study_of_weight_tied_transformers_on_depth_bound_a/)
- [\[NeurIPS 2026\] Step-by-Step Optimization-like Reasoning in LLMs over Expanding Search Spaces](https://en.papernotes.org/NeurIPS2026/llm_reasoning/step_by_step_optimization_like_reasoning_in_llms_over_expanding_search_spaces/)
- [\[ACL 2026\] Do Not Step Into the Same River Twice: Learning to Reason from Trial and Error](../../ACL2026/llm_reasoning/do_not_step_into_the_same_river_twice_learning_to_reason_from_trial_and_error.md)
- [\[NeurIPS 2025\] Note 6: Self-Evaluating LLMs - Step-Level Confidence Estimation for Multi-Step Tasks](../../NeurIPS2025/llm_reasoning/value-guided_search_for_efficient_chain-of-thought_reasoning.md)
- [\[ICLR 2026\] TRIM: Hybrid Inference via Targeted Stepwise Routing in Multi-Step Reasoning Tasks](../../ICLR2026/llm_reasoning/trim_hybrid_inference_via_targeted_stepwise_routing_in_multi-step_reasoning_task.md)

</div>

<!-- RELATED:END -->
