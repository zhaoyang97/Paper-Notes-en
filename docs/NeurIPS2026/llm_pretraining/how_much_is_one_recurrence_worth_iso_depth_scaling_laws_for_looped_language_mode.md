---
title: >-
  [Paper Note] How Much Is One Recurrence Worth? Iso-Depth Scaling Laws for Looped Language Models
distinctions: [Spotlight]
description: >-
  [NeurIPS 2026][Pretraining][Looped Language Models] Measures recurrence-equivalence exponent phi=0.46 in depth-recurrent transformers via iso-depth joint scaling laws.
tags:
  - NeurIPS 2026
  - Pretraining
  - Looped Language Models
  - Scaling Laws
  - Test-Time Compute
date: 2026-10-30
content_hash: bda3701f06f54166
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_pretraining/how_much_is_one_recurrence_worth_iso_depth_scaling_laws_for_looped_language_mode/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_pretraining/how_much_is_one_recurrence_worth_iso_depth_scaling_laws_for_looped_language_mode/) for clean math rendering, diagrams, and cross-venue search.

# How Much Is One Recurrence Worth? Iso-Depth Scaling Laws for Looped Language Models

**Conference**: NeurIPS 2026  
**arXiv**: [2604.21106](https://arxiv.org/abs/2604.21106)  
**Area**: LLM Pretraining  
**Keywords**: Looped Language Models, Iso-Depth Scaling Laws, Recurrence-Equivalence Exponent, Compute Allocation, Latent Reasoning  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_pretraining/how_much_is_one_recurrence_worth_iso_depth_scaling_laws_for_looped_language_mode/](https://en.papernotes.org/NeurIPS2026/llm_pretraining/how_much_is_one_recurrence_worth_iso_depth_scaling_laws_for_looped_language_mode/)  

## TL;DR
Comparing four recurrence counts at 20 effective layers, the paper fits a recurrence-equivalence exponent of $\varphi = 0.46$: the equivalent parameter contribution of a shared block run $r$ times grows as $r^{0.46}$, and refitting shows how training or architecture changes affect that contribution.

## Background & Motivation
A depth-recurrent Transformer executes the same layers repeatedly, so its unique parameter count need not grow with executed depth. The Universal Transformer, Huginn, and Ouro demonstrate the feasibility of this approach. But when block size stays fixed, each reuse adds computation; under a fixed budget, saving weight storage does not offset those FLOPs.

Iso-parameter experiments hold the unique weight count fixed and can help choose a recurrence count under a parameter-memory constraint, but effective depth, inference FLOPs, and KV cache size also change with recurrence count. This paper instead holds effective depth fixed and asks how much capacity weight sharing recovers when the number of executed layers stays the same. **Core Idea: fit a joint scaling law across recurrence counts at fixed depth, then use the shift $\Delta \varphi$ to help distinguish changes in per-recurrence contribution from changes in training-budget allocation.**

## Method

### Overall Architecture
The iso-depth prelude-recur-coda architecture fixes each forward pass at 20 Transformer layers: the prelude encodes the input, the recurrent block updates the hidden state, and the coda passes the final state to the language model head for next-token prediction. The authors pretrain models across widths and compute budgets, then perform a joint scaling law fit on validation losses. Rerunning part of the grid with the same non-looped reference enables the Δφ diagnostic. Dashed arrows mark offline analysis, not the inference path.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400, 'subGraphTitleMargin': {'top': 8, 'bottom': 16}}}%%
flowchart TD
    A["Input tokens"]
    subgraph S["Iso-Depth Prelude-Recur-Coda Architecture"]
        direction TB
        B["Prelude: 2 layers"] --> C["Shared block: 16/r layers per pass<br/>Linear injection when r > 1"]
        C -->|Fewer than r passes| C
        C -->|After r passes| D["Coda: 2 layers"]
    end
    A --> B
    D --> E["Language model head<br/>Next-token logits"]
    E -.->|Validation loss from each pretraining run| F["Joint Scaling Law Fit"]
    F -.->|Compare refits on matched budgets| G["Δφ Diagnostic"]
```

### Key Designs

**1. Iso-Depth Prelude-Recur-Coda Architecture: Replacing Unique Layers Without Adding Executed Depth**

The non-looped $r=1$ reference is a 20-layer Transformer without input injection. For $r \in \{2, 4, 8\}$, the prelude and coda have 2 layers each and the shared block has 8, 4, or 2 layers, respectively, so the middle of the model always executes 16 layers. Each pass concatenates the fixed prelude output $e$ with the current hidden state and applies the same linear projection before the shared block. The state starts at $e$; the block output passes through RMSNorm before the next pass or the coda (Appendix C.1, Eq. 5).

At matched width, these variants retain about 61%, 41%, and 31% of the non-looped model's unique non-embedding parameters. Excluding the attention and output projection computations common to all variants at that width, forward FLOPs per token are about $2(N_{\text{once}} + r N_{\text{rec}})$, and training FLOPs are about three times that. Linear injection adds $r/120$ to the Transformer layer matrix-multiply term (1.7%, 3.3%, and 6.7%); the reported budgets include injection, attention, and output projection. Thus, token counts are close but not identical at matched width and budget, and each architecture can choose a different optimal width.

**2. Joint Scaling Law Fit: Comparing Recurrence Counts on One Effective-Parameter Surface**

The standard Chinchilla law uses only unique parameters and training tokens. The joint law splits unique non-embedding parameters into single-use parameters $N_{\text{once}}$ and repeatedly executed parameters $N_{\text{rec}}$ (including injection weights), then amplifies only the latter's contribution to validation loss:

$$L(N_{\text{once}}, N_{\text{rec}}, D, r) = E + A \left( N_{\text{once}} + r^{\varphi} N_{\text{rec}} \right)^{-\alpha} + B D^{-\beta}$$

The effective parameter count $N_{\text{eff}} = N_{\text{once}} + r^{\varphi} N_{\text{rec}}$ is the size of a non-looped model with the **same predicted validation loss at the same training token count $D$**, not at the same compute. At $\varphi=0$, repeated execution adds no capacity in the model; at $\varphi=1$, it is fully equivalent to $r$ unique blocks. These are comparison points, not the endpoints of the optimizer’s search range (Appendix F). The 116 runs yield $\varphi=0.459$ (95% block-bootstrap interval $[0.41, 0.53]$, from 200 resamples that keep all widths in each budget–architecture cell together). The additive separation of model and data terms and the shared exponent across $r$ are modeling assumptions. The estimate is empirical, not a proof of representational capacity. For example, four passes yield about 1.89 unique blocks' worth of capacity, or about 47% of full equivalence; 0.46 is not a fixed conversion rate per pass. To find the compute-optimal frontier, the authors use each architecture's per-token training FLOPs to convert a fixed budget into a width-dependent $D$, then find the allocation with the lowest loss.

**3. Δφ Diagnostic: Refitting Two Interventions Against the Same Reference**

The case studies rerun only the looped variants at the four lower budgets, reuse the unchanged $r=1$ runs, and compare with a baseline refit on those same budgets ($\varphi=0.453$, not 0.459 from the full grid). Truncated backpropagation through time (BPTT) leaves the forward pass unchanged but backpropagates through only the last $\lceil r/2 \rceil$ passes. The paper estimates a roughly 30% saving in per-token training FLOPs from its simplified accounting; separately, it reports a median ratio of 1.315 for truncated to full-BPTT token counts across matched grid cells. These are reported on different bases; the token ratio is not a direct conversion of the 30% estimate. Validation loss falls, but the exponent drops to 0.380, the compute-optimal model widens, and inference FLOPs increase. The authors suggest that missing direct gradients for early passes help explain the drop; excluding $r=2$ still gives 0.373.

Hyperconnections replace linear injection with two residual lanes and retain full BPTT. Both lanes start with the prelude output; each pass mixes them into the shared block's input and writes its output back to the lanes. The coda receives their sum (Appendix G.1, Eq. 7). The exponent rises to 0.646, the compute-optimal model narrows, and inference FLOPs fall. This result is relative to the unchanged $r=1$ reference; adding hyperconnections to that baseline would require recalibration, and the exponents would not be directly comparable.

### A Worked Example
Fix width and effective depth at 20 layers and take a non-looped reference with 1B non-embedding parameters. At $r=4$, the model stores only two layers at each end and four shared layers, plus linear injection, for about 410M unique parameters. Ignoring the small injection term in the effective-parameter estimate, four passes amplify the block's contribution by about 1.89, so the effective count is $(4 + 4^{0.46} \times 4)/20 \approx 0.58$ times the reference size, or 580M. The 580M figure is a fitted equivalence at matched token count, not a separate comparative run. The looped model still executes 20 layers per token and costs about as much per training token as the same-width 1B model, with roughly 3% extra for injection (Appendix F.4).

### Loss & Training
The models see the same FineWeb-Edu data stream, tokenized with the Llama 2 tokenizer. Each pack contains 2,049 tokens: 2,048 inputs plus the last prediction target. Validation loss is measured in nats on held-out data. MuonH optimizes matrix parameters, and AdamW optimizes embeddings, the output head, and normalization parameters, with zero weight decay. The base MuonH learning rate is $\eta_{\text{base}} = 0.014$. muP and HyperP transfer learning rates across width, batch size, and training horizon (with a token-count correction of $D^{-0.32}$); transfer regret is at most 0.005 nats in Appendix D's tests.

The fit does not update the pretrained models: it compares predicted and observed log validation losses with a Huber objective at $\delta = 10^{-3}$. The authors use log-sum-exp to compute predicted log loss and select the best of 500 randomly initialized L-BFGS-B runs to reduce sensitivity to initialization, not to guarantee a global optimum.

## Key Experimental Results

### Main Results
The authors train each of the four architectures across six compute budgets ($4.64 \times 10^{17}$ to $2.15 \times 10^{19}$ FLOPs), sweeping widths to identify compute-optimal points. Per-architecture Chinchilla laws and the joint scaling law are fitted on the 116 resulting runs.

| Architecture / Form | Param Exponent $\alpha$ | Data Exponent $\beta$ | Irreducible Loss $E$ | Exponent $\varphi$ | Huber Loss ($\times 10^{-5}$) | $R^2$ |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Independent Fit: $r=1$ (Non-looped)** | 0.251 | 0.267 | 1.56 | — (Anchor) | 5.84 | 0.9979 |
| **Independent Fit: $r=2$ (8 layers $\times 2$)** | 0.216 | 0.365 | 1.60 | — | 5.27 | 0.9983 |
| **Independent Fit: $r=4$ (4 layers $\times 4$)** | 0.191 | 0.388 | 1.56 | — | 6.81 | 0.9976 |
| **Independent Fit: $r=8$ (2 layers $\times 8$)** | 0.235 | 0.362 | 1.69 | — | 5.33 | 0.9980 |
| **Joint Fit: Free $\varphi$ (Proposed)** | **0.199** | **0.369** | **1.57** | **0.459 [0.41, 0.53]** | — | **0.9972** |
| Joint Fit: Restricted $\varphi = 0$ (Pure cost) | 0.227 | 0.390 | 1.71 | 0.00 (Fixed) | — | 0.9858 |
| Joint Fit: Restricted $\varphi = 1$ (Full equiv.) | 0.218 | 0.410 | 1.66 | 1.00 (Fixed) | — | 0.9552 |

### Ablation Study
The table below reports joint-law refits on the lower four compute budgets under truncated backpropagation and hyperconnections, alongside the full-BPTT linear-injection baseline (Table 3). Hyperconnections let $r=2$ match or beat the non-looped reference at some budgets, not across all recurrence counts.

The injection ablation is a separate, single-point comparison ($r=4$, width 640, target $10^{18}$ training FLOPs; Appendix C.2, Table 5). Linear injection yields 2.793 nats on 955M tokens; additive injection yields 2.797 and passthrough 7.400 on 973M tokens each. The token counts differ because the FLOPs budget is matched, so this result supports the baseline choice at that point, not a general ranking of injection methods.

| Case Study Variant | Param Exponent $\alpha$ | Data Exponent $\beta$ | Irreducible Loss $E$ | Exponent $\varphi$ | $R^2$ | Optimal Width Trend |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Baseline (Full BPTT, Linear Inj.)** | 0.266 | 0.457 | 1.85 | 0.453 | 0.9959 | Baseline optimal width |
| **Truncated BPTT (All $r$)** | 0.255 | 0.484 | 1.87 | 0.380 | 0.9827 | Widens (higher inference FLOPs) |
| **Truncated BPTT (Excluding $r=2$)** | 0.265 | 0.492 | 1.89 | 0.373 | 0.9958 | $\varphi$ stays depressed at 0.37 |
| **Hyperconnections ($K=2$ Lanes)** | 0.308 | 0.464 | 1.93 | 0.646 | 0.9900 | Narrows (lower inference FLOPs) |

For each architecture at the largest budget ($2.15 \times 10^{19}$ training FLOPs), the table selects the checkpoint with the lowest held-out pretraining loss and reports mean per-token loss on the target continuation (nats per token, lower is better), not answer accuracy. All architectures use the same prompts and shot counts. Among the tasks shown, TriviaQA and NaturalQuestions use 5 shots, TydiQA-GoldP and SQuADv2 use 3, BigBench Dyck uses 10, and the induction-head probe uses none. Scoring is capped at 10,000 examples per task (Appendix H, Tables 8–9). The table shows selected tasks from four of the five axes; math word problems are discussed below.

| Axis & Representative Benchmark | $r=1$ (Non-looped) | $r=2$ | $r=4$ | $r=8$ | Architectural Behavior |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Parametric Knowledge: TriviaQA** | **3.251** | 3.346 | 3.381 | 3.497 | Monotonically worsens with $r$ |
| **Parametric Knowledge: NaturalQuestions**| **3.158** | 3.226 | 3.257 | 3.393 | Capacity-bound recall degradation |
| **Reading Comprehension: TydiQA-GoldP** | 0.631 | 0.624 | **0.564** | 0.605 | Closes gap; $r=4$ outperforms baseline |
| **Reading Comprehension: SQuADv2** | 1.001 | 0.990 | **0.924** | 1.020 | $r=4$ has the lowest loss; $r=8$ trails the reference |
| **Compositional Symbolic: BigBench Dyck** | 3.902 | 3.419 | 3.733 | **3.264** | All looped variants beat the reference on this task |
| **Reasoning Primitives: Induction Head** | 1.760 | **1.666** | 2.208 | 2.187 | $r=2$ leads; no monotonic improvement |

### Key Findings
- **Validation loss rises with recurrence count under the baseline recipe**: Across the six budgets, the compute-optimal frontier follows $L^*(r=1) < L^*(r=2) < L^*(r=4) < L^*(r=8)$. Relative to $r=1$, the gaps are 0.03–0.06 nats for $r=2$, 0.05–0.08 for $r=4$, and 0.09–0.12 for $r=8$. At about $20\times$ the largest grid budget, the $r=4$ loss is 2.108 versus 2.047 nats for $r=1$ (a gap of +0.061 nats). That run fixed width and 47B tokens rather than reoptimizing the allocation, and the looped model used roughly 3% more FLOPs.
- **Optimal width and unique parameter count can move in opposite directions**: At a fixed budget, looped models choose wider layers but still have fewer unique parameters. Wider layers raise per-token FLOPs, leaving room for fewer training tokens at the optimum.
- **A win on one task is not a win on the whole capability axis**: Closed-book knowledge loss rises with $r$, with an axis-level gap of up to 0.28 nats for $r=8$. Reading comprehension is roughly tied with the baseline for $r=2,4$, as are compositional symbolic tasks in aggregate, despite individual gains such as Dyck. Math word problems and reasoning primitives show no discernible advantage from looping at this scale.

## Highlights & Insights
- **Separate effective capacity from training cost**: A looped model can have the same predicted loss as a smaller non-looped model at matched token count while costing about as much per token as a larger, same-width model. The two references answer different questions.
- **Lower validation loss need not mean cheaper deployment**: Truncated backpropagation and hyperconnections both lower validation loss, yet the refitted exponent and optimal width move in opposite directions across the two interventions. Report loss, optimal width, and inference FLOPs together when comparing pretraining recipes.

## Limitations & Future Work
- **One depth allocation and a local power law**: The sweeps fix 20 effective layers and use two prelude and two coda layers in looped models. The topology permits at most 16 passes, and the study tests up to 8; the fit has no saturation term. A single exponent cannot describe some recurrence counts beating the reference while others trail it, as the hyperconnection case illustrates.
- **No causal or reasoning guarantee**: $\Delta\varphi$ is a diagnostic conditional on the loss model, recipe, and reference. The interventions also change other fitted terms and may change FLOPs per token, so the shift alone does not prove why loss fell or predict a deployment speedup. Whether a reasoning-heavy corpus would reveal a clearer reasoning advantage remains untested here.
- **Absence of dynamic inference compute**: The current framework fixes $r$ during training and inference, without incorporating per-token early exiting or test-time depth extrapolation beyond the training distribution.

## Related Work & Insights
- **vs Parcae (Prairie et al., 2026)**: Parcae fixes unique parameter count as depth and inference FLOPs grow with recurrence count. This work fixes executed depth and matches per-token compute only approximately at the same width, measuring a sharing cost for the recipe studied.
- **vs Universal Transformer / Huginn / Ouro**: These systems show that looped models can be trained. This paper fits a common loss surface to quantify the cost of sharing in one controlled setting; it does not establish a universal threshold at $r=4$.
- **vs Hyperconnections (Zhu et al., 2025)**: The original approach changes connections between Transformer layers; this paper applies it at recurrence boundaries. Against the matched four-budget refit, the exponent rises by $0.193$.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Formulates the first iso-depth joint scaling law and introduces the recurrence-equivalence exponent $\varphi$.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Encompasses 116 pretraining runs over a $50\times$ compute range, validated by downstream task suites and $20\times$ scale extrapolation.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous conceptual flow, elegant mathematical formulation, and transparent discussion of deployment trade-offs.
- Value: ⭐⭐⭐⭐⭐ Provides an indispensable quantitative foundation and diagnostic metric for looped architecture design and pretraining recipes.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] LoopRPT: Reinforcement Pre-Training for Looped Language Models](https://en.papernotes.org/NeurIPS2026/llm_pretraining/looprpt_reinforcement_pre_training_for_looped_language_models/)
- [\[NeurIPS 2026\] Looped Diffusion Language Models](looped_diffusion_language_models.md)
- [\[NeurIPS 2026\] Theory of Optimal Learning Rate Schedules and Scaling Laws for a Random Feature Model](theory_of_optimal_learning_rate_schedules_and_scaling_laws_for_a_random_feature_.md)
- [\[NeurIPS 2026\] Optimal Scaling Laws in Learning Hierarchical Multi-Index Models](optimal_scaling_laws_in_learning_hierarchical_multi-index_models.md)
- [\[ICML 2026\] Scaling Depth Capacity via Zero/One-Layer Model Expansion](../../ICML2026/llm_pretraining/scaling_depth_capacity_via_zeroone-layer_model_expansion.md)

</div>

<!-- RELATED:END -->
