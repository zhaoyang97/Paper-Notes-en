---
title: >-
  [Paper Note] LaDi-RL: Latent Diffusion Reasoning Prevents Diversity Collapse in Reinforcement Learning
description: >-
  [ICLR 2027][LLM Reasoning][Latent Diffusion] LaDi-RL moves RL exploration from discrete tokens to continuous latent diffusion trajectories with repulsive diversity guidance and hierarchical N×M rollouts, beating token-level GRPO by 9.4% on code and 5.7% on math in pass@1 while surpassing base-model pass@k.
tags:
  - ICLR 2027
  - LLM Reasoning
  - Latent Diffusion
  - Reinforcement Learning
  - Diversity Collapse
date: 2026-12-19
content_hash: 53b3c334b7906f63
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_reasoning/ladi-rl_latent_diffusion_reasoning_prevents_diversity_collapse_in_reinforcement_/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_reasoning/ladi-rl_latent_diffusion_reasoning_prevents_diversity_collapse_in_reinforcement_/) for clean math rendering, diagrams, and cross-venue search.

# LaDi-RL: Latent Diffusion Reasoning Prevents Diversity Collapse in Reinforcement Learning

**Conference**: ICLR 2027  
**arXiv**: [2602.01705](https://arxiv.org/abs/2602.01705)  
**OpenReview**: [https://openreview.net/forum?id=8QDrmv2Qn9](https://openreview.net/forum?id=8QDrmv2Qn9)  
**Area**: LLM Reasoning  
**Keywords**: Latent Diffusion, Reinforcement Learning, Diversity Collapse, Hierarchical Rollout, LLM Reasoning  
**Web**: [https://en.papernotes.org/ICLR2027/llm_reasoning/ladi-rl_latent_diffusion_reasoning_prevents_diversity_collapse_in_reinforcement_/](https://en.papernotes.org/ICLR2027/llm_reasoning/ladi-rl_latent_diffusion_reasoning_prevents_diversity_collapse_in_reinforcement_/)  

## TL;DR
LaDi-RL shifts LLM reinforcement learning exploration from discrete token sampling to continuous latent diffusion trajectories with repulsive diversity guidance and hierarchical latent-text rollouts, outperforming token-level GRPO by 9.4% on code generation and 5.7% on math reasoning in pass@1 while surpassing the base model's pass@k upper bound at large $k$.

## Background & Motivation
Reinforcement learning algorithms such as GRPO have become the primary engine for strengthening LLM reasoning, yet they consistently suffer from diversity collapse. As policy updates progress, probability mass concentrates rapidly onto a narrow band of high-reward reasoning patterns while suppressing valid alternatives. This collapse shows up clearly in pass@k curves: RL-tuned models improve pass@1, yet fall behind the untuned base model at large $k$, indicating that broad coverage of distinct correct solutions has been lost.

Recent work attempts to counteract this collapse by adding entropy bonuses, diversity regularizers, or modified pass@k objectives within token-level RL. However, these interventions confront a structural mismatch: semantic diversity is a global, trajectory-level property, whereas an autoregressive LLM explores through local token perturbations. Perturbing individual tokens readily yields surface paraphrases of the same solution path, but rarely transitions the model across genuinely different strategies such as switching from an algebraic proof to a geometric argument or from sorting to dynamic programming. Moving exploration into a continuous latent trajectory space allows a single perturbation to alter the entire reasoning plan, yet valid reasoning trajectories form a highly multi-modal distribution that single-step continuous samplers tend to average across incoherently. Worse, task rewards are observed only after decoding the latent block into text, so naive single-pair rollouts entangle latent planning quality with decoder noise and blur credit assignment.

To resolve the exploration-space mismatch, multi-modal trajectory modeling, and cross-level credit assignment simultaneously, the **core idea is to replace discrete token-level exploration with a continuous latent diffusion policy guided by repulsive forces during denoising, and to optimize it jointly with a decoupled text policy via hierarchical $N \times M$ latent-text rollouts that marginalize out decoder noise.**

## Method

### Overall Architecture
LaDi-RL builds on a cold-start Latent Diffusion Reasoner (LaDiR) initialization: given an input query, the model represents a compressed chain-of-thought as a fixed-size continuous latent block ($B=64$ latent tokens) delimited by `<BOT>` and `<EOT>`, and an autoregressive LLM decoder generates the final answer conditioned on both the query and that latent block. During reinforcement learning, LaDi-RL separates generation into two heterogeneous policies that cooperate on a shared hierarchical rollout—a latent diffusion policy that explores diverse high-level reasoning trajectories in continuous space, and a text policy that faithfully grounds each denoised latent block into verifiable answer text, updated jointly via decoupled GRPO objectives.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    Q["Input Query Q"] --> R["Hierarchical N×M Rollout<br/>Sample N latents, decode M texts each"]
    R --> G["Repulsive Diversity Guidance<br/>Early-step kernel repulsion separates latents"]
    G --> L["Latent Diffusion Policy<br/>Flow-CPS + decoder-marginalized GRPO"]
    R --> T["Decoupled Text Policy & Joint Optimization<br/>Within-latent local GRPO + weighted update"]
    L --> O["Updated Dual Policies<br/>Accurate & diverse reasoning"]
    T --> O
```

### Key Designs

**1. Hierarchical $N \times M$ Rollout: disentangling latent quality from decoder noise**

Because the latent policy acts in continuous trajectory space while verifiable rewards (unit-test pass rates or exact math answers) are evaluated only on decoded text, flat one-to-one rollouts conflate two distinct failure modes. A low reward gives no indication of whether the latent trajectory encoded a flawed strategy or whether a strong latent was merely realized poorly by the text decoder, injecting high variance into both policy updates.

LaDi-RL replaces flat sampling with a two-level $N \times M$ rollout tree. For each query, the latent diffusion policy first draws $N$ independent latent blocks, and the text policy then samples $M$ candidate answers conditioned on each latent. Averaging the $M$ text rewards under a given latent produces a decoder-marginalized utility estimate that isolates the quality of the reasoning mode itself for updating the latent policy. Conversely, normalizing rewards strictly among the $M$ text completions sharing the same latent isolates textual realization quality, giving both policies clean, complementary learning signals from the same rollout budget.

**2. Repulsive Diversity Guidance: separating latent trajectories during early denoising**

Even in continuous latent space, GRPO's positive feedback can still pull multiple trajectories for the same query toward a single high-reward mode. Inspired by kernel density estimation and repulsive deep ensembles, LaDi-RL injects a local geometric repulsion force across the $N$ sampled latent trajectories at each denoising step $t$. Using the median pairwise Euclidean distance $\sigma$ within the group as an adaptive bandwidth, the interaction force acting on trajectory $\mathbf{z}_n^t$ is defined as:

$$\mathbf{F}(\mathbf{z}_n^t) = \sum_{n' \neq n} 2\left(1 - \frac{d_{nn'}^2}{2\sigma^2}\right)\exp\left(-\frac{d_{nn'}^2}{2\sigma^2}\right)(\mathbf{z}_n^t - \mathbf{z}_{n'}^t)$$

where $d_{nn'}^2 = \|\mathbf{z}_n^t - \mathbf{z}_{n'}^t\|_2^2$. Nearby trajectories push one another apart while distant trajectories belonging to distinct modes barely interact. The force is scaled by a linearly decaying schedule $\gamma_t = \gamma_{\max}\frac{t}{K}$: strong repulsion at early, noisy timesteps drives trajectories into distinct semantic modes, and vanishing repulsion as $t \to 0$ lets each trajectory settle smoothly onto the valid data manifold without relying on token-level entropy bonuses.

**3. Latent Diffusion Policy: turning flow matching into a tractable RL policy via Flow-CPS**

Unlike a single-step VAE sampler that struggles with multi-modal reasoning distributions and tends to average across modes, iterative diffusion denoising models complex trajectory distributions faithfully. To enable online RL over a deterministic flow-matching ODE with well-behaved likelihood ratios, LaDi-RL casts denoising as an MDP and adopts Coefficient-Preserving Sampling (Flow-CPS). Compared with standard Flow-SDE, Flow-CPS uses trigonometric coefficient parameterization so that the variance of injected noise matches the retained signal coefficients at every step, preventing likelihood-ratio mismatch during policy optimization.

The latent policy optimizes a clipped Flow-GRPO objective using group-relative advantages computed from the $N$ decoder-marginalized mean rewards. Two implementation choices matter materially: first, rollouts use only 10 denoising steps during training with classifier-free guidance disabled and a 2-step random SDE window (all remaining steps stay deterministic ODE) for fast, stable training; second, the $2\sigma_t^2$ denominator is omitted from the Gaussian transition log-likelihood because it overweights low-noise late steps, and removing it redirects gradient signal toward earlier, higher-diversity denoising steps that govern global strategy selection.

**4. Decoupled Text Policy & Joint Optimization: local group advantages without gradient dominance**

Keeping the text decoder frozen prevents it from adapting to newly discovered latent modes, whereas tying weights under latent-only supervision causes the shared backbone to collapse (dropping average code accuracy to 46.2 in ablations). LaDi-RL therefore maintains an uncoupled text policy trained with a local GRPO loss whose advantage is standardized strictly within the $M$ answers conditioned on the same latent block. This shields the text decoder from being penalized for weak latent plans and focuses it solely on faithful realization.

The two objectives are combined into a single weighted RL loss:

$$\mathcal{L}_{\mathrm{RL}} = \alpha \mathcal{L}_{\mathrm{latent}}^{\mathrm{clip}(\epsilon_z)} + (1-\alpha)\mathcal{L}_{\mathrm{text}}^{\mathrm{clip}(\epsilon_x^l, \epsilon_x^h)}$$

Because the text objective sums conditional log-probabilities over hundreds of output tokens while the latent objective spans only a few SDE steps, the text term naturally carries much larger magnitude. Setting a high mixing weight of $\alpha = 0.90$ (corresponding to $\lambda_{\text{diff}}=10.0, \lambda_{\text{text}}=1.0$) keeps trajectory-level latent exploration dominant while retaining essential text-grounding alignment.

### Loss & Training
Training proceeds in two stages. Stage 1 performs LaDiR cold-start supervision: a VAE compresses short reference chains-of-thought (typically under 1k tokens) into 64 continuous latent tokens of dimension 2560, and the latent generator and autoregressive decoder are trained jointly with $\mathcal{L} = \lambda \mathcal{L}_{\mathrm{FM}} + \mathcal{L}_{\mathrm{CE}}$. Code models start from Qwen3-8B-Base on 1.4M Python samples from Ling-Coder, and math models start from DeepSeek-R1-Distill-Qwen-7B on the R1-distill dataset.

Stage 2 applies online joint Flow-GRPO. For code generation, RL runs on 24k filtered problems from AceCoder and KodCoder (cleaned via four stages: at least 5 executable unit tests, semantic deduplication, difficulty filtering, and sandboxed ground-truth validation) using unit-test pass rate as reward. For math reasoning, RL runs on ~40k problems from DeepScaleR-Preview using exact answer matching. Key hyperparameters include AdamW with learning rate $1\times 10^{-5}$, no KL regularization or CFG, rollout size $N=16, M=5$, 10 training / 30 evaluation denoising steps, SDE window size 2 in range $(0, 5)$, repulsion scale $\gamma_{\max}=0.8$, latent clip $\epsilon_z=10^{-5}$, and asymmetric text clip $\epsilon_x^l=0.2, \epsilon_x^h=0.28$.

## Key Experimental Results

### Main Results
LaDi-RL is evaluated on six math reasoning benchmarks (built on DeepSeek-R1-Distill-Qwen-7B, averaging pass@1 over 16 samples per problem) and five code generation benchmarks (built on Qwen3-8B-Base).

**Table 1: Main results on math reasoning benchmarks (pass@1, %)**

| Method | AIME24 | AIME25 | AMC23 | MATH500 | Minerva | Olympiad | Avg. | vs. Base |
|---|---|---|---|---|---|---|---|---|
| Base (DS-R1-Distill-Qwen-7B) | 15.7 | 16.0 | 42.4 | 71.6 | 33.3 | 35.6 | 35.77 | - |
| Soft Thinking | 20.3 | 19.1 | 47.9 | 76.5 | 37.2 | 40.6 | 40.27 | +4.50 |
| LaDiR (Cold-start) | 18.8 | 19.8 | 49.2 | 78.4 | 38.9 | 41.0 | 41.01 | +5.24 |
| AR Vanilla GRPO | 17.2 | 17.1 | 44.7 | 74.1 | 35.3 | 38.0 | 37.73 | +1.96 |
| GRPO + Entropy Adv. | 18.0 | 18.8 | 43.1 | 76.8 | 37.8 | 38.4 | 38.82 | +3.05 |
| Multiplex Thinking | 20.6 | 19.7 | 50.7 | 78.0 | 38.6 | 41.7 | 41.55 | +5.78 |
| LaVAE-RL | 7.3 | 8.5 | 26.6 | 53.4 | 20.9 | 26.8 | 23.92 | -11.85 |
| **LaDi-RL (Ours)** | **22.3** | **20.5** | **52.6** | **81.4** | **40.7** | **43.2** | **43.45** | **+7.68** |

**Table 2: Main results on code generation benchmarks (pass@1, %, all on Qwen3-8B-Base)**

| Method | MBPP | MBPP+ | HumanEval | HumanEval+ | LCB V6 | Avg. | vs. Base |
|---|---|---|---|---|---|---|---|
| Base Model | 60.5 | 53.8 | 78.2 | 68.6 | 37.8 | 60.58 | - |
| Standard SFT | 63.3 | 52.7 | 84.6 | 69.5 | 39.5 | 61.32 | +0.74 |
| LaDiR (Cold-start) | 66.8 | 59.5 | 87.4 | 73.2 | 41.0 | 65.58 | +5.00 |
| AR Vanilla GRPO | 72.3 | 61.7 | 82.6 | 74.2 | 47.6 | 67.68 | +7.10 |
| GRPO w/ Entropy Adv. | 73.8 | 62.9 | 84.1 | 77.8 | 48.2 | 69.36 | +8.78 |
| HybridGRPO | 73.1 | 62.0 | 82.9 | 76.8 | 48.0 | 68.56 | +7.98 |
| SofT-GRPO | 72.8 | 60.2 | 83.9 | 72.2 | 41.6 | 66.14 | +5.56 |
| LaVAE-RL | 45.6 | 30.9 | 53.2 | 34.0 | 12.5 | 35.24 | -25.34 |
| **LaDi-RL (Ours)** | **84.2** | **75.1** | **90.5** | **82.9** | **52.7** | **77.08** | **+16.50** |

Against open-sourced coding models, LaDi-RL approaches rStar-Coder (77.08 vs. 80.42) with over 20x fewer training examples, while outperforming discrete diffusion language models (Diffu-Coder at 59.74, Dream-Coder at 57.16) and the looped latent model Ouro (66.92) by wide margins. On pass@128 coverage, LaDi-RL breaks the base-model ceiling across all tested benchmarks, gaining +13.4 on AIME 2025, +11.9 on OlympiadBench, +12.8 on MBPP+, +11.8 on HumanEval+, and +5.6 on LiveCodeBench.

### Ablation Study

**Table 3: Exploration-space and policy-family ablation on code benchmarks (avg; Sem. = GPT-5 judged fraction of distinct strategies)**

| Config | Exploration Space | pass@1 | pass@128 | Semantic Diversity (Sem.) |
|---|---|---|---|---|
| Base Model | - | 60.6 | 76.4 | 0.29 |
| Vanilla GRPO | Discrete tokens | 67.7 | 73.2 | 0.18 |
| SofT-GRPO | Continuous token emb. | 66.1 | 71.4 | 0.22 |
| LaVAE-RL | Latent trajectory (1-step VAE) | 35.2 | 44.6 | 0.40 |
| **LaDi-RL** | **Latent trajectory (Diffusion)** | **77.1** | **86.1** | **0.52** |

**Table 4: Policy composition, diversity guidance, and hierarchical rollout ablations (code pass@1, %)**

| Ablation & Config | Metric | Note |
|---|---|---|
| Policy: LaDiR (Cold-start) | Avg 65.1 (MBPP 66.8 / HE 87.4 / LCB 41.0) | Pre-RL baseline |
| Policy: Text Only (uncoupled) | Avg 67.3 (70.3 / 86.8 / 44.8) | Decoder-only RL yields modest +2.2 gain |
| Policy: Latent Only (tied) | Avg 46.2 (54.3 / 62.6 / 21.6) | Shared weights collapse without text loss |
| Policy: Latent Only (uncoupled) | Avg 70.3 (73.8 / 89.8 / 47.2) | Trajectory exploration drives +5.2 gain |
| Policy: Latent + Text (Full) | Avg 76.4 (84.2 / 92.2 / 52.7) | Joint grounding adds another +6.1 |
| Guidance: w/o diversity guidance | Avg 73.3 (80.1 / 90.3 / 49.4) | Drops 3.1 avg and shrinks reward variance |
| Rollout: LaDi-RL flat $1\times 1$ | Avg 60.0 | Entangled noise underperforms cold-start |
| Rollout: LaDi-RL $4\times 1$ | Avg 68.5 | Scaling $N$ (latent modes) adds +8.5 |
| Rollout: LaDi-RL $1\times 4$ | Avg 63.5 | Scaling $M$ alone adds only +3.5 |
| Rollout: LaDi-RL $4\times 4$ | Avg 77.1 | Full hierarchy adds +17.1 (GRPO gains +2.2) |

### Key Findings
- **Multi-step latent diffusion uniquely improves both pass@1 and pass@128**: Token-level GRPO and continuous-embedding SofT-GRPO both lose semantic diversity (0.18 and 0.22 vs. 0.29 base) and saturate below the base model at pass@128 (73.2 / 71.4 vs. 76.4). LaVAE-RL achieves higher diversity (0.40) but collapses in accuracy (35.2) because a single-step VAE cannot model multi-modal trajectory distributions. Multi-step diffusion delivers both the highest semantic diversity (0.52) and highest accuracy (77.1 / 86.1).
- **The $N$ and $M$ axes of hierarchical rollouts are non-interchangeable**: Expanding $M$ alone ($1\times 4$) cannot invent missing reasoning modes (+3.5), whereas expanding $N$ ($4\times 1$) yields +8.5. Combining both ($4\times 4$) jumps to 77.1 (+17.1) because multi-decode averaging supplies low-variance comparisons across genuinely diverse latent candidates—far exceeding the +2.2 benefit that the same hierarchy gives token-level GRPO.
- **Joint loss weighting $\alpha$ is sharply sensitive**: Small $\alpha$ values (0.3 or 0.5) let the long-sequence text loss overwhelm latent policy gradients and degrade pass@1 severely. Performance peaks at $\alpha=0.90$, while pushing to $\alpha=0.99$ dips slightly, confirming that a small but non-zero text alignment term remains necessary.
- **Inference becomes substantially faster and shorter**: On code generation, standard GRPO averages 3,447 generated tokens and 6.5 s wall-clock latency, whereas LaDi-RL uses 64 latent tokens (a ~6.0x compression of 385-token short CoTs) plus 359 answer tokens, cutting end-to-end inference time to 3.7 s.

## Highlights & Insights
- **Reframing diversity collapse as an exploration-space mismatch**: Rather than patching token-level GRPO with another entropy heuristic, the paper directly aligns the policy's action space with the global, trajectory-level geometry of semantic reasoning diversity.
- **Clean two-level credit assignment from a single rollout tree**: Sampling $N$ latents and $M$ text realizations per latent simultaneously produces decoder-marginalized latent advantages and latent-conditioned text advantages with zero wasted rollouts.
- **Dropping the $2\sigma_t^2$ log-likelihood denominator in Flow-CPS**: Removing this variance normalization prevents low-noise late denoising steps from dominating policy gradients and redirects learning signal to early, strategy-shaping steps—a practical trick transferable to other flow-matching RL settings.
- **Transferable hierarchical paradigm**: The "high-level latent plan $\times$ low-level execution" rollout structure translates naturally to embodied control (subgoal/latent action policies paired with motor decoders) and multi-step tool-using agents.

## Limitations & Future Work
- **Reliance on VAE cold-start and fixed latent capacity**: LaDi-RL depends on LaDiR cold-start compression of short CoTs (<1k tokens) into a fixed 64-token latent block; whether a single fixed-size block bottlenecks tasks requiring very long iterative verification or deep backtracking remains untested.
- **Limited native interpretability**: Although Appendix D decodes latent blocks into `<think>` traces via the VAE decoder for qualitative inspection, latent reasoning is not natively human-readable, complicating direct integration with text-based process reward models (PRMs) or safety audits.
- **Scope and scale boundaries**: Experiments are restricted to 7B–8B models on verifiable math and code benchmarks, and source code is not yet released; scaling behavior on larger backbones, open-ended non-verifiable reasoning, and multi-turn interaction remains open.
- **Future directions**: Extending the latent policy to adaptive-length or multi-block diffusion and pairing latent trajectory exploration with latent-space verifiers could further raise the ceiling on long-horizon reasoning.

## Related Work & Insights
- **vs. Token-level entropy control (GRPO + Entropy Adv., DAPO, Pass@k Training)**: These methods retain discrete token exploration and rely on clipping or entropy bonuses to slow distribution sharpening; LaDi-RL changes the exploration geometry itself, outperforming GRPO + Entropy Adv. by 7.72 points on code while breaking the base-model pass@k ceiling.
- **vs. Continuous token-level latent RL (SofT-GRPO, Multiplex Thinking)**: Prior continuous-space RL methods perturb token embeddings or merge soft token branches step by step; LaDi-RL models entire reasoning trajectories with multi-step diffusion plus repulsive guidance, achieving far higher semantic diversity (0.52 vs. 0.22) and accuracy.
- **vs. LaDiR and LaVAE-RL**: LaDiR learns compressed latent reasoning purely via supervised flow matching without verifiable RL improvement, while LaVAE-RL applies RL to a single-step VAE that fails on multi-modal trajectory distributions; LaDi-RL unites expressive multi-step diffusion, hierarchical credit assignment, and repulsive diversity guidance.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Reframing RL diversity collapse as an exploration-space mismatch and combining latent flow-matching diffusion, repulsive guidance, and hierarchical $N\times M$ credit assignment is cohesive and original.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Covers 11 math and code benchmarks with pass@1, pass@128, semantic diversity, inference efficiency, and thorough ablations, though larger model scales and public code are still missing.
- Writing Quality: ⭐⭐⭐⭐☆ Clear motivation, intuitive figures, and detailed Flow-CPS and data-filtering appendices, with only minor discrepancies such as HumanEval numbers between Table 2 and Table 4.
- Value: ⭐⭐⭐⭐⭐ Offers a principled alternative to discrete-token RLVR that breaks pass@k ceilings while cutting inference tokens and latency, making it highly relevant to post-training reasoning research.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Binary Discrete Diffusion: Candidate-Set Diffusion for Logic and Planning Tasks](binary_discrete_diffusion_candidate-set_diffusion_for_logic_and_planning_tasks.md)
- [\[ICLR 2027\] Next Thoughts Are Distributions: Generative Autoregressive Reasoning in the Latent Space](next_thoughts_are_distributions_generative_autoregressive_reasoning_in_the_laten.md)
- [\[ICLR 2027\] Nice Fold or Hero Call: Learning Budget-Efficient Thinking under Policy-Dependent Solvability](nice_fold_or_hero_call_learning_budget-efficient_thinking_under_policy-dependent.md)
- [\[ICLR 2026\] RL of Thoughts: Navigating LLM Reasoning with Inference-Time Reinforcement Learning](../../ICLR2026/llm_reasoning/rl_of_thoughts_navigating_llm_reasoning_with_inference-time_reinforcement_learni.md)
- [\[ICLR 2027\] Multi-Token Prediction and Alternative Tokenization Improve Learning Latent Multi-Hop Graph Search at Scale](multi-token_prediction_and_alternative_tokenization_improve_learning_latent_mult.md)

</div>

<!-- RELATED:END -->
