---
title: >-
  [Paper Note] ReferFlow: Beyond Final-Target Localization for Complex Referring Expressions
description: >-
  [ICLR 2027][Multimodal VLM][Referring Expression Comprehension] Formulates trajectory-level REC with ReferFlow-Bench and decouples stateful continuous region-latent reasoning (SRLR) from 4-round geometry-constrained parallel box decoding (TAPD) with Grounding-Aware GRPO, achieving state-of-the-art grounding at 2B scale.
tags:
  - ICLR 2027
  - Multimodal VLM
  - Referring Expression Comprehension
  - Latent Visual Reasoning
  - Parallel Coordinate Decoding
  - Reinforcement Learning
date: 2026-12-19
content_hash: faf1d04c635b649d
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/vlm_reasoning/referflow_beyond_final-target_localization_for_complex_referring_expressions/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/vlm_reasoning/referflow_beyond_final-target_localization_for_complex_referring_expressions/) for clean math rendering, diagrams, and cross-venue search.

# ReferFlow: Beyond Final-Target Localization for Complex Referring Expressions

**Conference**: ICLR 2027  
**arXiv**: [2610.20352](https://arxiv.org/abs/2610.20352)  
**OpenReview**: [https://openreview.net/forum?id=EEAWDYE7H9](https://openreview.net/forum?id=EEAWDYE7H9)  
**Area**: VLM Reasoning  
**Keywords**: Referring Expression Comprehension, Trajectory-Level Grounding, Latent Region Reasoning, Parallel Coordinate Decoding, Reinforcement Learning  
**Web**: [https://en.papernotes.org/ICLR2027/vlm_reasoning/referflow_beyond_final-target_localization_for_complex_referring_expressions/](https://en.papernotes.org/ICLR2027/vlm_reasoning/referflow_beyond_final-target_localization_for_complex_referring_expressions/)  

## TL;DR
This paper formulates trajectory-level referring expression comprehension (REC) with ReferFlow-Bench and introduces ReferFlow, a 2B framework that decouples supervised continuous region-latent reasoning (SRLR) from 4-round geometry-constrained parallel coordinate decoding (TAPD) and optimizes adaptive trajectories via Grounding-Aware GRPO, achieving state-of-the-art accuracy on both ReferFlow-Bench and general REC benchmarks.

## Background & Motivation
Multimodal large language models (MLLMs) have largely saturated early referring expression comprehension (REC) benchmarks such as RefCOCO, RefCOCO+, and RefCOCOg, pushing recent benchmarks toward long descriptions, visually similar distractors, and compositional reasoning (e.g., Ref-L4, Ref-Adv, GroundingME, and PR-Bench). Complex referring queries routinely specify a target through intermediate anchor objects and their spatial or semantic relations, creating multi-step visual references within a single query. Yet standard REC evaluation inspects only the final predicted box, leaving intermediate localization failures and cross-step region dependencies unobserved. Even multi-turn grounding benchmarks such as RegionDial-Bench primarily examine reference propagation across dialogue turns rather than distinct cross-step region dependencies inside a single complex query.

Evaluating more than 20 proprietary and open-source MLLMs on ordered grounding trajectories exposes two structural bottlenecks in current grounding architectures. First, methods that reason over candidate regions via language chain-of-thought (such as Rex-Thinker and GRIT) or re-crop predicted boxes for extra visual encoding (such as DeepEyes) struggle to carry fine-grained visual appearance and precise spatial cues across steps without heavy extra visual processing. Second, most MLLMs emit bounding-box coordinates autoregressively token by token (such as Qwen3-VL and Rex-Omni), and even parallel within-box approaches such as LocateAnything remain sequential across boxes while frequently falling back to next-token prediction; consequently, decoding depth scales with box count and early coordinate-token errors propagate to subsequent steps.

To address both evaluation and modeling limitations, the authors make cross-step dependencies explicit through structured trajectory evaluation and separate trajectory reasoning from discrete coordinate generation. **Core idea: represent each target region as an object-indexed continuous latent state jointly supervised by visual features and bounding boxes (SRLR), then recover all target boxes simultaneously in four geometry-constrained parallel refinement rounds conditioned on each state's trajectory prefix (TAPD), refined with Grounding-Aware GRPO for consistent and adaptive multi-step grounding.**

## Method

### Overall Architecture
ReferFlow decouples complex visual grounding into two sequential phases on top of a Qwen3-VL-2B backbone. First, given an image and either a complex referring query or an ordered sequence of grounding steps, the MLLM autoregressively generates an interleaved text-latent trajectory consisting of short textual responses and object-indexed continuous region states. Second, once the trajectory is complete, ReferFlow appends a 12-token masked coordinate block after every region state and decodes all blocks in parallel over four geometry-constrained rounds under a trajectory-aware attention mask that isolates blocks from one another. Training follows a two-stage pipeline: joint SFT for text modeling, auxiliary region-state supervision, and masked coordinate recovery, followed by Grounding-Aware GRPO to align intermediate prefixes with final localization success and enable adaptive trajectory generation.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input Image + Complex Query /<br/>Ordered Grounding Steps"] --> B["Stateful Region Latent Reasoning<br/>Interleaved text and object-indexed<br/>continuous region states"]
    B -.->|"Training only: frozen visual feature +<br/>bounding-box supervision"| B1["Auxiliary Decoder<br/>(removed at inference)"]
    B --> C["Trajectory-Aware Parallel Decoding<br/>12-token masked block per state<br/>4-round geometry-constrained recovery"]
    C --> D["Target Bounding Box Sets<br/>for Every Step"]
    D -.->|"RL stage: prefix rollout value<br/>+ step-level IoU reward"| E["Grounding-Aware GRPO"]
    E -.->|"Update trajectory policy"| B
```

### Key Designs

**1. Trajectory-Level REC Benchmark (ReferFlow-Bench): Making intra-query cross-step dependencies explicit**

To uncover intermediate localization errors hidden by final-target evaluation, ReferFlow-Bench presents an image alongside the full ordered sequence of grounding steps derived from a single complex query and requires the model to output all target box sets for every step in one response without revealing per-step target counts. Built from object-dense Open Images v7 scenes using Qwen3.5-27B for query generation and verification, GroundingDINO for candidate proposals, and two rounds of manual review by three annotators (92.8% initial agreement), the pipeline yields 10,000 benchmark trajectories and 400K automatically verified training trajectories (ReferFlow-Train).

Trajectories are categorized into four structured transition types (each with two subtypes): **Refinement** (attribute or relational constraints progressively narrowing a target set), **Shift** (spatial or semantic transitions from previously localized regions to related targets), **Reset** (cross-category or intra-category switches to independent targets while suppressing historical interference), and **Mixture** (sequential or interleaved combinations of multiple transition patterns, including references to non-adjacent earlier steps). Each step is judged by strict `Precision@(F1=1, IoU>=0.5)` one-to-one set matching, aggregated into Query-level Accuracy (**Q-Acc**), Trajectory-level Accuracy (**T-Acc**, all steps exact), and Final-step Accuracy (**F-Acc**).

**2. Stateful Region Latent Reasoning (SRLR): Tracking targets via visually and spatially supervised continuous states**

Externalizing intermediate regions as text descriptions or discrete coordinate tokens loses fine-grained appearance cues and risks compounding coordinate errors. At each grounding step, SRLR generates textual reasoning followed by one object-indexed region state per target, each delimited by `<|latent_start|>` and `<|latent_end|>` and composed of $M=2$ continuous latents. Rather than quantizing these states into vocabulary tokens, SRLR feeds the hidden vectors directly back as continuous input embeddings so subsequent steps can attend to prior regions in latent space.

Unsupervised region latents alone fail to retain useful evidence on longer trajectories (underperforming text-only reasoning at 5+ steps). SRLR therefore attaches a lightweight auxiliary decoder during training that is discarded at inference: a $4\times 4$ 2D sine-cosine positional query grid attends to each region state via 8-head cross-attention to reconstruct $4\times 4$ adaptively pooled features cropped from the ground-truth box by the frozen vision encoder (cosine distance plus MSE loss), while an MLP with sigmoid regresses the normalized bounding box from the concatenated $M$ latents (L1 plus GIoU loss). Visual reconstruction preserves target appearance and spatial regression anchors location, enabling the model to selectively reuse or ignore prior states.

**3. Trajectory-Aware Parallel Decoding (TAPD): Zero cross-box autoregression via 4-round geometry-constrained recovery**

Once SRLR finishes the text-latent trajectory, TAPD inserts a fixed-length coordinate block of $L_b=12$ tokens after every region state, representing four coordinates quantized to `0..999` as three decimal digit tokens each, initialized to `[MASK]`. A **trajectory-aware attention mask** keeps causal attention across the text-latent trajectory while hiding all coordinate blocks from it; each coordinate block uses bidirectional self-attention internally and attends only to the text-latent prefix ending at its own region state, remaining completely isolated from all other coordinate blocks. This removes cross-box autoregression and allows a single forward pass to score all boxes simultaneously.

Predicting all 12 digits in a single parallel pass causes coordinate inconsistencies and invalid boxes (88.3% valid box rate for single-shot MTP in ablations). TAPD instead treats each 3-digit coordinate as an atomic unit and restricts unrecovered coordinates $c \in \mathcal{C}_r$ to geometrically feasible intervals $\mathcal{V}_r(c) \subseteq \{0,\dots,999\}$ enforcing $x_{\min} < x_{\max}$ and $y_{\min} < y_{\max}$ given already recovered values. At round $r$, TAPD sums the three digit log-probabilities for every feasible integer candidate and unmasks the single highest-confidence coordinate per block:

$$
S_r(c, v) = \sum_{j=1}^{3} \log p_{r,c,j}\!\left(d_j(v)\right), \quad \hat{v}_r(c) = \arg\max_{v \in \mathcal{V}_r(c)} S_r(c, v), \quad c_r^* = \arg\max_{c \in \mathcal{C}_r} S_r(c, \hat{v}_r(c))
$$

Because every block recovers one coordinate per round, all bounding boxes across the entire trajectory are decoded synchronously in exactly $R=4$ rounds with a 100.0% valid box rate, eliminating both box-count-dependent decoding depth and next-token fallback.

**4. Grounding-Aware GRPO: Learning adaptive trajectories via prefix-rollout credit assignment**

Supervised fine-tuning alone can leave models either guessing final boxes despite flawed intermediate grounding or over-decomposing simple queries. ReferFlow applies Grounding-Aware GRPO over $G=8$ sampled trajectories per query with four reward terms: format compliance $R_{\mathrm{fmt}}$ (valid interleaving with exactly $M$ latents per state), Hungarian-matched IoU accuracy $R_{\mathrm{gnd}}$, a trajectory process reward $R_{\mathrm{TR}}$, and a multi-step success bonus $R_{\mathrm{multi}}$.

To assign credit to intermediate steps without training a separate process reward model, $R_{\mathrm{TR}}$ rolls out $J=4$ completions from every intermediate prefix $p_c = [a_1, \mathcal{Z}_1, \dots, a_c, \mathcal{Z}_c]$ of a $K(o)$-step trajectory ($K(o) \ge 2$), estimates prefix value $\widehat{V}(p_c)$ as the fraction of completions whose final target is grounded accurately, and averages across intermediate prefixes:

$$
R_{\mathrm{TR}}(o) = \frac{1}{K(o)-1} \sum_{c=1}^{K(o)-1} \widehat{V}(p_c) \quad (K(o) \ge 2)
$$

Policy optimization applies token-level clipping and KL regularization only over sampled discrete tokens while deterministically reconstructing the latent history from the same discrete prefix; TAPD is invoked solely to decode boxes for reward computation. This encourages direct grounding on simple queries (e.g., RefCOCO) while triggering high-accuracy multi-step trajectories on complex queries (74.5% trajectory usage on GroundingME).

### A Worked Example
Consider a Shift trajectory on a chess-game image: "(1) Locate the man in black at the chessboard, (2) then the woman seated beside him, and (3) finally the scoresheet she uses to record the moves." SRLR autoregressively produces the step-1 text response and one 2-latent region state for the man, retaining his visual and spatial cues in the continuous context, and then generates step-2 (woman) and step-3 (scoresheet) text-latent pairs in sequence. After all three steps finish, TAPD appends a 12-token `[MASK]` block after each of the three region states; the trajectory-aware mask restricts the step-2 block to the step 1–2 prefix and the step-3 block to the step 1–3 prefix. Over four parallel refinement rounds, each block locks in its highest-confidence geometrically valid 3-digit coordinate per round, outputting all three target boxes together without cross-box autoregression.

### Loss & Training
Training uses Qwen3-VL-2B on 8 A800 80GB GPUs. In Stage 1 (SFT), the model trains for 1 epoch on 1.6M samples (400K ReferFlow-Train trajectories randomly formatted as either step-conditioned trajectory-level REC or query-to-trajectory generation, plus 1.2M REC samples from RefCOCO/+/g, Rexverse-2M, Visual Genome, and HumanRef-CoT-45k) with global batch size 64 and learning rate $1\times 10^{-5}$. The joint SFT objective is:

$$
\mathcal{L}_{\mathrm{SFT}} = \lambda_{\mathrm{txt}}\mathcal{L}_{\mathrm{txt}} + \lambda_{\mathrm{region}}\mathcal{L}_{\mathrm{region}} + \lambda_{\mathrm{box}}\mathcal{L}_{\mathrm{box}}
$$

with $\lambda_{\mathrm{txt}}=1.0$, $\lambda_{\mathrm{region}}=\lambda_{\mathrm{box}}=0.8$, $\lambda_{\mathrm{visual}}=0.2$, and $\lambda_{\mathrm{spatial}}=0.3$; during SFT, TAPD randomly keeps 0–3 ground-truth coordinates visible per block and masks the rest as 3-token units. In Stage 2 (Grounding-Aware GRPO), 13K hard samples (prioritizing SFT failures) are trained for 1 epoch with global prompt batch size 8, learning rate $1\times 10^{-6}$, temperature 0.9, $G=8$, $J=4$, and reward weights $\lambda_{\mathrm{fmt}}=0.1$, $\lambda_{\mathrm{gnd}}=0.9$, $\lambda_{\mathrm{TR}}=0.5$, and $\lambda_{\mathrm{multi}}=0.03$.

## Key Experimental Results

### Main Results
ReferFlow is benchmarked against over 20 proprietary, open-source general, and grounding-specialized MLLMs on ReferFlow-Bench, as well as across eight general REC benchmarks spanning short phrases, long captions, hard distractors, and compositional reasoning.

**Table 1: Trajectory-level grounding results on ReferFlow-Bench**

| Model | Params | Overall Q-Acc | Overall T-Acc | Overall F-Acc | Refinement T-Acc | Shift T-Acc | Reset T-Acc | Mixture T-Acc |
|-------|--------|---------------|---------------|---------------|------------------|-------------|-------------|---------------|
| Gemini 3.1 Pro | – | 33.2 | 8.9 | 33.9 | 9.4 | 16.6 | 5.4 | 4.3 |
| GPT-5.6 Sol | – | 44.9 | 12.7 | 41.5 | 10.9 | 24.0 | 8.4 | 7.4 |
| Qwen3-VL (backbone) | 2B | 35.6 | 6.3 | 29.6 | 2.7 | 12.3 | 5.8 | 4.3 |
| Qwen3.5 | 27B | 47.8 | 12.5 | 44.5 | 4.8 | 18.7 | 9.7 | 16.6 |
| Qwen3.8 | 27B | 48.1 | 11.4 | 44.1 | 4.7 | 18.4 | 10.5 | 12.1 |
| InternVL3.5 | 241B-A28B | 42.7 | 11.6 | 38.5 | 6.8 | 20.8 | 10.3 | 8.6 |
| RegionReasoner | 7B | 28.8 | 4.1 | 19.3 | 0.0 | 8.6 | 4.9 | 2.8 |
| Rex-Omni | 3B | 51.2 | 13.4 | 41.1 | 14.2 | 20.6 | 12.1 | 6.6 |
| **ReferFlow (Ours)** | **2B** | **63.9** | **28.4** | **63.0** | **22.6** | **36.0** | **29.7** | **25.2** |

**Table 2: Comparison on general referring expression comprehension (REC) benchmarks**

| Model | Params | RefCOCO | RefCOCO+ | RefCOCOg | Ref-L4 | Ref-Adv | GroundingME | HumanRef | PR-Bench |
|-------|--------|---------|----------|----------|--------|---------|-------------|----------|----------|
| Qwen3-VL | 2B | 87.4 | 78.1 | 84.9 | 85.4 | 42.5 | 26.6 | 58.9 | 52.8 |
| Qwen3.5 | 27B | 92.5 | 89.6 | 90.6 | 90.2 | 66.7 | 42.2 | 71.5 | 65.3 |
| Rex-Thinker | 7B | 85.9 | 82.9 | 83.3 | 70.2 | 42.8 | 34.7 | 83.5 | 44.0 |
| RegionReasoner | 7B | 86.4 | 88.6 | 88.4 | 66.8 | 50.6 | 36.1 | 71.6 | 48.8 |
| WeDetect-Ref | 2B | 94.2 | 88.1 | 92.1 | 93.9 | 52.5 | 29.3 | 79.8 | 55.7 |
| LocateAnything | 3B | 92.2 | 86.1 | 88.9 | 87.9 | 54.1 | 23.0 | 68.8 | 57.4 |
| **ReferFlow (Ours)** | **2B** | **94.6** | **90.6** | **92.9** | **94.3** | **67.7** | **43.0** | **83.9** | **66.1** |

### Ablation Study

**Table 3: Ablations on SRLR supervision, TAPD decoding, and Grounding-Aware GRPO rewards**

| Module / Config | RefCOCOg | GroundingME | ReferFlow Q-Acc | ReferFlow T-Acc | Valid Box Rate / Note |
|-----------------|----------|-------------|-----------------|-----------------|-----------------------|
| **SRLR: Text-only baseline** | 87.9 | 32.4 | 52.6 | 17.9 | 6+ step Q-Acc 41.2 |
| SRLR: Unsupervised latents | 88.5 | 32.8 | 53.0 | 18.1 | 6+ step Q-Acc 40.8 (below text) |
| SRLR: Spatial supervision only | 89.7 | 34.2 | 54.4 | 19.3 | stronger on short trajectories |
| SRLR: Visual supervision only | 89.1 | 35.8 | 55.4 | 20.0 | strong long-trajectory gain (6+ step 46.4) |
| **SRLR: Visual + Spatial** | **90.5** | **37.4** | **56.9** | **21.3** | 6+ step Q-Acc reaches 48.9 |
| **TAPD: NTP (sequential)** | 90.5 | 37.4 | 56.9 | 21.3 | Valid Box Rate 95.7% |
| TAPD: MTP (intra+inter-box, 1-shot) | 88.6 | 34.9 | 53.8 | 18.2 | Valid Box Rate 90.4% |
| TAPD: Iterative token-wise | 91.1 | 38.2 | 58.3 | 22.7 | Valid Box Rate 96.8% |
| TAPD: Coordinate-wise (no geom.) | 91.6 | 38.6 | 59.7 | 24.3 | Valid Box Rate 98.2% |
| **TAPD: Full (atomic + geom.)** | **92.0** | **39.1** | **60.8** | **25.6** | **Valid Box Rate 100.0%** |
| **RL: SFT (Adaptive Trajectory)** | 92.0 | 39.1 | 60.8 | 25.6 | best SFT configuration |
| RL: Base GRPO (no $R_{\mathrm{TR}}, R_{\mathrm{multi}}$) | 92.7 | 40.6 | 61.8 | 26.2 | format + grounding rewards only |
| RL: + $R_{\mathrm{TR}}$ | 92.8 | 42.1 | 63.4 | 28.1 | GroundingME intermediate acc 65.6% → 71.8% |
| **RL: Full Grounding-Aware GRPO** | **92.9** | **43.0** | **63.9** | **28.4** | full model |

### Key Findings
- **Existing MLLMs struggle severely with trajectory consistency and type-specific dependencies**: Even GPT-5.6 Sol and Qwen3.8-27B reach only 12.7% and 11.4% T-Acc on ReferFlow-Bench, whereas 2B ReferFlow achieves 28.4% (+15.0% over the strongest baseline Rex-Omni at 13.4%). Shuffling step order collapses Shift T-Acc to near zero while leaving Reset virtually unchanged, confirming distinct dependency structures; in Mixture trajectories, switching between Shift and Reset causes the steepest degradation.
- **Visual and spatial supervision play complementary roles across trajectory lengths**: Unsupervised latents offer negligible gains and hurt 5+ step trajectories, spatial supervision helps more on short trajectories, and visual feature reconstruction yields growing benefits as trajectories lengthen (raising 6+ step Q-Acc from 41.2 to 46.4). Setting $M=2$ latents per state performs best, while $M=4$ or $M=8$ dilutes supervision and degrades accuracy.
- **Simultaneous gains in accuracy and inference latency**: On an 800-trajectory ReferFlow-Bench subset with 5 ground-truth boxes per trajectory, ReferFlow takes 1.8s (119.4 tokens, 63.2% Q-Acc) versus 6.3s for same-backbone Qwen3-VL-2B (237.1 tokens, 34.8% Q-Acc). On GroundingME, ReferFlow runs in 1.2s (43.4% Acc) compared to 1.9s for LocateAnything (23.9% Acc, which triggers NTP fallback on 66.5% of instances). Comparing the training-time auxiliary MLP against TAPD shows similar accuracy at IoU 0.3 but a widening advantage for TAPD at higher IoU thresholds, showing the value of decoding boxes inside the MLLM with full trajectory context.
- **Causal evidence of selective state usage and transfer to object detection**: Replacing an intermediate target's region state with a distractor object from the same image sharply lowers F-Acc on Shift, Refinement, and Mixture, while reducing Reset F-Acc by only 0.8%, confirming selective suppression of irrelevant history. Fine-tuning ReferFlow on COCO and LVIS object detection achieves 55.1 F1@mIoU on COCO (vs. 52.8 for vanilla SFT) while cutting average latency in half (1.1s vs. 2.2s).

## Highlights & Insights
- **Clean decoupling of trajectory reasoning and coordinate emission**: Compressing each intermediate target into two supervised continuous latents and deferring all box decoding to a constant 4-round parallel phase prevents discrete coordinate errors from polluting downstream reasoning and keeps coordinate-decoding depth independent of box count.
- **Atomic coordinate grouping with dynamic geometric feasibility**: Naive masked token diffusion splits multi-digit coordinates across rounds and produces invalid boxes; scoring 3-digit coordinates as atomic units over dynamically updated intervals ($x_{\min}<x_{\max}, y_{\min}<y_{\max}$) guarantees 100.0% valid boxes without any autoregressive fallback.
- **PRM-free prefix-rollout process reward**: Estimating intermediate prefix value via $J=4$ rollout completions directly ties intermediate region states to final localization accuracy; this credit-assignment strategy transfers naturally to multi-step visual search, GUI grounding, and embodied navigation where intermediate step rewards are hard to annotate.

## Limitations & Future Work
- **Scaling verification and single-box step overhead**: Experiments are conducted only at 2B scale (Qwen3-VL-2B), leaving scaling behavior on larger MLLMs untested; moreover, ReferFlow's theoretical sequential step count for $N$ boxes is $4N+4$ ($4N$ state tokens plus 4 TAPD rounds), which is less step-efficient than single-shot fallback-free MTP when $N=1$ and only pays off as box counts grow.
- **Automatic training-data noise and 2D static-image scope**: The 400K ReferFlow-Train split is automatically generated by Qwen3.5-27B and GroundingDINO (89.1% pass rate in a 2,000-sample manual audit), introducing roughly 10% label noise; ReferFlow-Bench is also restricted to single static images and axis-aligned 2D boxes rather than video cross-frame grounding or pixel-level segmentation masks.
- **Future directions**: Connecting object-indexed region states to a lightweight mask decoder could extend ReferFlow to trajectory-level referring expression segmentation, and variance-reduced prefix reuse during GRPO could lower the sampling overhead of $J=4$ prefix rollouts.

## Related Work & Insights
- **vs Rex-Thinker / GRIT / DeepEyes**: These methods rely on textual chain-of-thought or iterative image cropping to inspect intermediate regions, either losing fine-grained visual details or incurring repeated visual encoding; ReferFlow preserves visual and spatial evidence in continuous latents within a single encoding pass and outperforms 7B baselines at 2B scale.
- **vs RegionReasoner**: RegionReasoner targets multi-turn dialogue reference propagation and reaches only 4.1% T-Acc on single-turn ReferFlow-Bench trajectories; ReferFlow explicitly models Refinement, Shift, Reset, and Mixture transitions and suppresses historical interference during Reset.
- **vs LocateAnything / Rex-Omni**: Rex-Omni decodes all coordinates autoregressively and LocateAnything retains cross-box autoregression with heavy NTP fallback (66.5% on GroundingME); ReferFlow eliminates cross-box autoregression and fallback via trajectory-aware masking and 4-round geometry-constrained atomic recovery.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Introduces trajectory-level REC evaluation and cleanly decouples supervised region-latent reasoning from 4-round geometry-constrained parallel box decoding.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Evaluates 20+ MLLMs, 8 general REC benchmarks, step shuffling, length/transition analyses, causal state replacement, latency, and object detection transfer.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear motivation, crisp notation, and well-aligned main text and appendix algorithms.
- Value: ⭐⭐⭐⭐⭐ Delivers strong grounding accuracy and speed at 2B scale with reusable parallel coordinate decoding and prefix-rollout RL ideas.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[CVPR 2025\] Beyond Final Answers: CRYSTAL Benchmark for Transparent Multimodal Reasoning Evaluation](../../CVPR2025/vlm_reasoning/beyond_final_answers_crystal_benchmark_for_transparent_multimodal_reasoning_eval.md)
- [\[CVPR 2026\] Monet: Reasoning in Latent Visual Space Beyond Image and Language](../../CVPR2026/vlm_reasoning/monet_reasoning_in_latent_visual_space_beyond_image_and_language.md)
- [\[ICLR 2026\] Rex-Thinker: Grounded Object Referring via Chain-of-Thought Reasoning](../../ICLR2026/vlm_reasoning/rex-thinker_grounded_object_referring_via_chain-of-thought_reasoning.md)
- [\[ICLR 2026\] Ref-Adv: Exploring MLLM Visual Reasoning in Referring Expression Tasks](../../ICLR2026/vlm_reasoning/ref-adv_exploring_mllm_visual_reasoning_in_referring_expression_tasks.md)
- [\[ICLR 2026\] Thyme: Think Beyond Images](../../ICLR2026/vlm_reasoning/thyme_think_beyond_images.md)

</div>

<!-- RELATED:END -->
