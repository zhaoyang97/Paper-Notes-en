---
title: >-
  [Paper Note] One-Step Text Generation by Seq-Drifting
description: >-
  [ICLR 2027][LLM (Other)][One-Step Text Generation] Extends drifting generative models to sequences of spherical token embeddings with context-dependent support sets and geodesic updates, reaching 36.01 Gen-PPL on LM1B in a single forward pass with an 11.2x speedup over 4-step distilled DLMs.
tags:
  - ICLR 2027
  - "LLM (Other)"
  - One-Step Text Generation
  - Drifting Models
  - Diffusion Language Models
date: 2026-12-19
content_hash: 0370ecfd91f147bb
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_nlp/one-step_text_generation_by_seq-drifting/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_nlp/one-step_text_generation_by_seq-drifting/) for clean math rendering, diagrams, and cross-venue search.

# One-Step Text Generation by Seq-Drifting

**Conference**: ICLR 2027  
**arXiv**: [2610.12879](https://arxiv.org/abs/2610.12879)  
**OpenReview**: [https://openreview.net/forum?id=YHqiLhTols](https://openreview.net/forum?id=YHqiLhTols)  
**Code**: [https://github.com/jyliu-ai/Seq-Drifting](https://github.com/jyliu-ai/Seq-Drifting)  
**Area**: LLM (Other)  
**Keywords**: one-step text generation, drifting models, spherical representations, non-autoregressive generation, diffusion language models  
**Web**: [https://en.papernotes.org/ICLR2027/llm_nlp/one-step_text_generation_by_seq-drifting/](https://en.papernotes.org/ICLR2027/llm_nlp/one-step_text_generation_by_seq-drifting/)  

## TL;DR
This paper introduces Seq-Drifting, which adapts continuous drifting generative modeling to sequences of unit-sphere token representations using context-dependent support sets and angular attraction/repulsion, directly learning a single-pass noise-to-text generator that achieves 36.01 Gen-PPL on LM1B with an 11.2× speedup over the strongest 4-step distilled diffusion language model.

## Background & Motivation
Autoregressive (AR) language models dominate text generation, yet token-by-token decoding imposes a sequential latency bottleneck that grows linearly with sequence length. Discrete and continuous diffusion language models (DLMs) such as MDLM, Duo, FLM, ELF, and LangFlow generate tokens in parallel, but still rely on tens to thousands of iterative refinement steps to maintain fluency. Few-step distillation methods—including SDTT, Di4C, and FMLM—compress sampling down to 1–4 steps, yet sample quality still degrades sharply at tiny step budgets. In continuous image domains, Drifting offers an alternative route: instead of unrolling a sampling trajectory at inference, it evolves a single-pass pushforward map during training via a drifting field that vanishes once the generated and data distributions match.

Transferring drifting directly to text runs into three structural obstacles. First, text lives in a discrete, semantically non-smooth space: a continuous drift step generally lands between valid vocabulary embeddings, and embedding proximity does not guarantee semantic coherence since replacing a single token can break a sentence; drifting a single sentence-level vector merely shifts the burden to sequence decoding and hides per-position supervision. Second, plausible continuations depend heavily on the preceding context: a fixed training sequence reflects its own reference prefix rather than the generator's current prefix, so using observed corpus tokens directly as per-position drift targets creates misaligned updates. Third, under cosine-similarity decoding, unconstrained Euclidean repulsion can push embeddings apart radially by inflating their norms without changing decoded token identities, wasting repulsive force and destabilizing training.

Seq-Drifting resolves these tensions by operating on per-position continuous token representations and unifying generator outputs, vocabulary embeddings, and drift updates on the unit sphere so that geometric displacement aligns directly with cosine decoding. **Core idea: provide each position with a context-dependent support set of plausible vocabulary tokens, combine low-temperature mode-seeking angular attraction with cross-sample and intra-sequence repulsion rescaled to the attraction magnitude, and regress the one-step generator onto bounded geodesic targets on the unit sphere.**

## Method

### Overall Architecture
Seq-Drifting directly learns a one-step generator $G_\theta$ that maps a single shared Gaussian noise vector (optionally paired with a conditioning prefix) to a full sequence of tokens in one forward pass at inference. During training, the generator produces per-position embeddings projected onto the unit sphere and provisionally decodes them via nearest cosine vocabulary lookup; those generated prefixes are used to build a context-dependent support set of plausible next tokens at every position. On the sphere, each output embedding experiences an angular attractive force toward its support set alongside two repulsive forces pushing it away from other samples in the batch and other positions in the same sequence; projecting the combined force onto the tangent plane and taking a bounded geodesic step yields a stop-gradient target for spherical mean-squared regression. The support model is queried only during training and discarded at inference.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Gaussian noise ε<br/>(optional prefix p)"] --> B["Spherical One-Step Generator<br/>parallel embeddings normalized to S^(D-1)"]
    B --> C["Provisional Cosine Decoding<br/>current generated context"]
    C --> D["Context-Dependent Token Support<br/>frozen support LM / corpus retrieval"]
    B --> E["Angular Mode-Seeking Attraction & Dual Repulsion<br/>support attraction + cross-sample/intra-seq repulsion"]
    D --> E
    E --> F["Spherical Geodesic Update<br/>tangent projection + exponential map target"]
    F --> G["Stop-Gradient Spherical Regression<br/>update generator parameters θ"]
    B -->|inference: direct cosine lookup| H["One-Step Generated Text"]
```

### Key Designs

**1. Spherical One-Step Generator: Unifying Representation Space, Drift Geometry, and Cosine Decoding**

The generator $G_\theta$ is a 12-layer pre-LN Transformer (width 768, 12 attention heads, FFN width 3072, stabilized with QK-norm and LayerScale) that projects a shared 128-dimensional noise vector $\epsilon$ to $T \cdot D$ dimensions, reshapes it to a length-$T$ sequence with learned positional embeddings, and outputs all token representations jointly; for conditional tasks, prefix token embeddings are supplied via ungated cross-attention. To eliminate radial norm inflation under Euclidean repulsion, both the generator outputs and the frozen vocabulary embedding table are $L_2$-normalized onto the unit sphere $S^{D-1}$, and tokens are decoded by maximum inner product $\arg\max_v \boldsymbol{e}_t^\top \boldsymbol{w}_v$ over text tokens without a separate softmax head.

Because attraction, repulsion, and token recovery all share the exact same directional geometry, repulsive forces cannot cheat by growing embedding magnitudes; every unit of repulsion must rotate representations toward distinct vocabulary directions, directly translating into token-level diversity.

**2. Context-Dependent Token Support: Set-Valued Dynamic Positives for Discrete Continuations**

In open-ended text generation, the token observed at position $t$ in a fixed reference sentence rarely fits the prefix currently produced by the generator, while forcing every noise sample toward a single target collapses multimodal continuations. Seq-Drifting instead assigns each position $t$ a support set $\mathcal{S}_t$ of unit vocabulary embeddings representing contextually plausible candidates, separating contextual validity from individual sample commitment: the support set anchors the drift to real vocabulary tokens, while the local kernel lets each noise vector choose its own continuation.

The paper considers two ways to build $\mathcal{S}_t$. An off-policy route retrieves matching corpus sequences by $n$-gram distance and takes their position-$t$ tokens, whereas an on-policy route runs a single causal forward pass of a frozen autoregressive language model (the support model) over the generator's provisionally decoded sequence and collects the top-$k$ most probable next tokens at every position ($k=64$ by default). Empirically, on-policy support adapts dynamically to wherever the generator currently sits and avoids the training oscillation caused by fixed corpus targets; it accommodates both a corpus-matched support LM trained from scratch (Seq-DriftingS) and a public pretrained checkpoint (Seq-DriftingP), and can also work with closed-source models via repeated continuation sampling.

**3. Angular Mode-Seeking Attraction & Dual Repulsion: Preserving Modes While Suppressing Repetition**

At each position $t$, closeness between the unit output $\boldsymbol{e}_t$ and a candidate $\boldsymbol{w} \in \mathcal{S}_t$ is measured by angular distance $d(\boldsymbol{e}_t, \boldsymbol{w}) = 1 - \boldsymbol{e}_t^\top \boldsymbol{w}$, forming a low-temperature normalized kernel and mean-shift attraction:

$$\varphi(\boldsymbol{w},\boldsymbol{e}_t) \propto \exp\!\left(-\frac{d(\boldsymbol{e}_t,\boldsymbol{w})}{s_t \tau}\right), \qquad \boldsymbol{u}_t = \sum_{\boldsymbol{w}\in\mathcal{S}_t} \varphi(\boldsymbol{w},\boldsymbol{e}_t)(\boldsymbol{w}-\boldsymbol{e}_t)$$

Here $s_t$ is the standard deviation of candidate distances at position $t$ (normalizing for local candidate spread), and $\tau < 1$ ($\tau=0.3$ by default) sharpens the kernel onto the nearest supported token. This mode-seeking behavior prevents different noise inputs from collapsing onto a blurred centroid of $\mathcal{S}_t$, allowing distinct noise vectors to commit cleanly to distinct valid tokens.

To prevent batch-level mode collapse and within-sentence repetition, Seq-Drifting applies two per-position angular repulsions using the same kernel $\varphi$: a cross-sample repulsion $\boldsymbol{r}_t^{\mathrm{out}}$ against position-$t$ embeddings of other samples in the batch, and an intra-sequence repulsion $\boldsymbol{r}_t^{\mathrm{in}}$ against other positions within the same sequence. Crucially, each repulsion is rescaled by the batch-and-position root-mean-square (RMS) ratio to match the attraction magnitude before being weighted by $\lambda_{\mathrm{out}}$ and $\lambda_{\mathrm{in}}$. As proved in Appendix A.2, this attraction-relative rescaling ensures that as outputs land on valid supported tokens and $\tau \to 0$, vanishing attraction automatically switches off repulsion, making $q_\theta = p_{\mathrm{data}}$ a fixed point of the idealized field without requiring the anti-symmetry condition of original Drifting.

**4. Spherical Geodesic Update: Bounded Tangent-Space Steps and Conditional Warm-Up**

The combined drift force $\boldsymbol{F}_t = \boldsymbol{u}_t + \lambda_{\mathrm{out}}\widetilde{\boldsymbol{r}}_t^{\mathrm{out}} + \lambda_{\mathrm{in}}\widetilde{\boldsymbol{r}}_t^{\mathrm{in}}$ is projected onto the tangent plane at $\boldsymbol{e}_t$ to strip its radial component, $\boldsymbol{F}_t' = \boldsymbol{F}_t - (\boldsymbol{F}_t^\top \boldsymbol{e}_t)\boldsymbol{e}_t$, and mapped along the great circle via the exponential map with a capped arc length $\alpha = \min(\|\boldsymbol{F}_t'\|, \alpha_{\max})$:

$$\mathrm{goal}_t = \cos(\alpha)\,\boldsymbol{e}_t + \sin(\alpha)\,\frac{\boldsymbol{F}_t'}{\|\boldsymbol{F}_t'\|}$$

Capping $\alpha_{\max} = \pi/2 \approx 1.5708$ prevents overshooting while keeping $\mathrm{goal}_t$ strictly on the unit sphere. For conditional generation, learning fluency and prefix dependence jointly from scratch can be unstable, so the authors introduce an unconditional warm-up phase where the prefix is filled with a constant padding token (e.g., `<|endoftext|>`) under normal attention—keeping the cross-attention pathway active while the generator learns fluent text—before switching to real prefixes.

### Loss & Training
Treating the geodesic target $\mathrm{goal}_{b,t}$ as a stop-gradient target yields a bounded spherical squared-distance objective:

$$\mathcal{L}(\theta) = \mathbb{E}\left[\frac{1}{BT}\sum_{b,t}\left\|\boldsymbol{e}_{b,t} - \operatorname{sg}(\mathrm{goal}_{b,t})\right\|_2^2\right]$$

Default hyperparameters are $k=64$, $\tau=0.3$, $\lambda_{\mathrm{out}}=5$, $\lambda_{\mathrm{in}}=100$, and $\alpha_{\max}=1.5708$. Models are trained with AdamW (learning rate $2\times 10^{-4}$, zero weight decay, cosine schedule, EMA decay $0.999$) on 4 H200 GPUs. Unconditional models train for $2\times 10^5$ steps; conditional models use $2\times 10^5$ unconditional warm-up steps followed by $1\times 10^5$ conditional steps (considerably shorter than the 1.0–1.5M-step recipes typical of DLM baselines), with effective batch size 2048 at length 128 and 128 at length 1024.

## Key Experimental Results

### Main Results
On unconditional generation (LM1B at $T=128$, OpenWebText at $T=1024$) and prefix-conditioned continuation ($64\to 64$ on LM1B, $64\to 512$ on OWT), single-step Seq-Drifting is compared against few-step distilled DLMs using GPT-2 Large generative perplexity (Gen-PPL$\downarrow$) and unigram entropy (Ent.):

| Method | Step | LM1B Uncond. Gen-PPL↓ (Ent.) | OWT Uncond. Gen-PPL↓ (Ent.) | LM1B 64→64 Gen-PPL↓ (Ent.) | OWT 64→512 Gen-PPL↓ (Ent.) |
|--------|------|------------------------------|-----------------------------|----------------------------|----------------------------|
| FMLM | 1 | 119.34 (4.16) | 169.32 (5.17) | 162.20 (3.78) | 418.37 (3.32) |
| FMLM | 4 | 98.76 (4.21) | 111.49 (5.36) | 124.74 (3.82) | 320.22 (3.52) |
| Duo+DCD | 4 | 195.52 (4.23) | 252.04 (5.49) | 209.32 (3.74) | 205.79 (3.75) |
| Duo+Di4C | 4 | 150.67 (4.00) | 154.67 (4.85) | 476.22 (3.48) | 254.55 (3.75) |
| MDLM+SDTT | 4 | 181.08 (4.23) | 319.73 (5.36) | 139.73 (3.74) | 298.50 (3.75) |
| MDLM+Di4C | 4 | 247.32 (4.00) | 226.95 (5.37) | 231.36 (3.82) | 226.34 (3.75) |
| **Seq-DriftingS (scratch support LM)** | **1** | **93.81** (4.21) | 183.98 (4.95) | **79.13** (3.74) | **119.13** (4.10) |
| **Seq-DriftingP (pretrained GPT-2 support)** | **1** | **36.01** (4.42) | 128.33 (5.08) | **76.16** (4.40) | **168.34** (4.78) |

In wall-clock latency, one-step Seq-Drifting runs **11.2×** faster than 4-step FMLM on LM1B and **10.1×** faster on OpenWebText, and **900–2500×** faster than 1024-step DLMs. Re-evaluating unconditional Gen-PPL with Pythia-1B and OPT-1.3B preserves the exact ranking (Seq-DriftingP reaches 36.07 and 43.07 on LM1B vs. 79.86 and 80.37 for 4-step FMLM), while Self-BLEU confirms diversity without mode collapse (0.042 on LM1B, 0.206 on OWT).

Downstream evaluations on WMT14 De–En translation, XSum summarization (using a from-scratch AR support model), and 0.5B Qwen2.5 reasoning benchmarks (SVAMP, ASDiv, ProofWriter, using ground-truth solutions as support) further confirm generality:

| Model | Step | WMT14 BLEU↑ | XSum ROUGE-1 / 2 / L↑ | SVAMP ACC↑ (ms) | ASDiv ACC↑ (ms) | ProofWriter ACC↑ (ms) |
|-------|------|-------------|-----------------------|-----------------|-----------------|-----------------------|
| AR | token-by-token | 25.2 | 30.5 / 10.2 / 24.4 | 27.92 (49.42) | 44.97 (31.07) | 85.90 (41.90) |
| MDLM / NAR | 4 / 1 | <<10 | 19.0 / 2.4 / 13.2 | 4.72 (2.70) | 1.73 (1.30) | 0.00 (1.42) |
| ELF / Coconut | 1 / latent | 11.5 | 23.7 / 5.7 / 19.4 | 17.76 (25.80) | 22.59 (26.63) | – |
| **Seq-Drifting (vs. dataset)** | **1** | **18.6** | **24.7 / 5.3 / 20.1** | **13.60 (5.88)** | **19.11 (1.05)** | **79.31 (3.68)** |
| **Seq-Drifting (vs. AR support)** | **1** | **30.8** | **33.2 / 11.6 / 28.7** | – | – | – |

### Ablation Study
Component ablations under Seq-DriftingP on unconditional ($T=128$) and conditional ($64\to 64$) generation:

| Config | Uncond. Gen-PPL↓ | Uncond. Entropy | Cond. Gen-PPL↓ | Cond. Entropy | Note |
|--------|------------------|-----------------|----------------|---------------|------|
| Full model (Seq-DriftingP) | 36.01 | 4.42 | 76.16 | 4.40 | full spherical on-policy model |
| Euclidean geometry | diverges | diverges | diverges | diverges | repulsion inflates norms; loss blow-up |
| Off-policy positives | >>1000 | >>6 | >>10000 | >>4 | fixed targets trigger sawtooth limit-cycle oscillation |
| w/o intra-sequence repulsion | 10.01 | 1.82 | 12.18 | 1.31 | collapses into severe within-sentence repetition |
| Per-context repulsion (block) | – | – | 81.27 | 4.27 | minor difference vs. full-batch cross-sample repulsion |
| w/o unconditional warm-up | – | – | 53.57 | 3.87 | notably lower entropy and reduced diversity |

### Key Findings
- **Spherical geometry and on-policy support are non-negotiable for stability**: Switching to Euclidean updates causes immediate loss blow-up, while off-policy corpus retrieval enters a diverging sawtooth cycle once temperature annealing finishes (repulsion over-scatters the batch faster than fixed $n$-gram targets can pull it back).
- **Intra-sequence and cross-sample repulsions serve distinct roles**: Dropping intra-sequence repulsion produces an artificially low Gen-PPL (10.01) paired with collapsed entropy (1.82) due to token repetition. Hyperparameter sweeps show $\lambda_{\mathrm{out}}$ has a stronger global impact than $\lambda_{\mathrm{in}}$, and too small a support set ($k=4$) collapses entropy below 3.5.
- **Prefix conditioning closes the scratch-vs-pretrained gap and scaling the support LM helps**: On $64\to 512$ continuation, Seq-DriftingS (119.13) actually surpasses Seq-DriftingP (168.34) because the prefix narrows valid continuations. Scaling the support model from GPT-2 Small to Medium and Large consistently improves downstream translation and summarization quality, and evaluating against support-model samples yields 30.8 BLEU and 33.2 ROUGE-1.

## Highlights & Insights
- **Set-valued dynamic support with mode-seeking attraction resolves non-autoregressive multimodality**: Rather than forcing a one-step generator to predict a blurred average over valid continuations, Seq-Drifting supplies a context-dependent candidate set and lets each noise vector lock onto its nearest plausible token via a sharp angular kernel.
- **Attraction-relative repulsion rescaling secures a fixed point without anti-symmetry**: Original Drifting relies on anti-symmetric positive/negative sets so $V_{p,p}=0$, which breaks under asymmetric per-position conditional supports; scaling repulsion by attraction RMS lets strong anti-collapse weights (e.g., $\lambda_{\mathrm{in}}=100$) switch off automatically as outputs reach supported tokens, yielding an explicit finite-temperature drift bound.
- **A trajectory-free path to turning autoregressive LLMs into one-step generators**: Instead of training a multi-step diffusion teacher and distilling its sampling trajectory, Seq-Drifting only needs one parallel forward pass of a frozen AR model per training step—an approach that could transfer cleanly to fast code completion or discrete audio token generation.

## Limitations & Future Work
- **Gap to top multi-step DLMs on long sequences**: At $T=1024$ unconditional OpenWebText generation, Seq-DriftingP (128.33 Gen-PPL) still trails 4-step FMLM (111.49) and 1024-step ELF (7.73) / MDLM (42.36), indicating that single-pass global coherence over long contexts remains challenging under purely local per-position supports.
- **Dependence on the support model and fixed-length cosine decoding**: The wide gap on WMT14/XSum between dataset-reference evaluation (18.6 BLEU) and support-model evaluation (30.8 BLEU) shows that generation quality is upper-bounded by the support model's distribution, and fixed-length nearest-embedding lookup lacks adaptive length control and richer sequence-level semantic feedback.
- **Early-stage reasoning accuracy**: On math reasoning (SVAMP 13.60%, ASDiv 19.11%), one-step Seq-Drifting still lags the matched 0.5B AR baseline (27.92%, 44.97%) and slightly trails Coconut. Future directions include stronger support LLMs, sequence-level semantic supervision, adaptive length generation, or combining one-step Seq-Drifting with block-wise semi-autoregressive decoding.

## Related Work & Insights
- **vs FMLM / SDTT / Di4C (few-step distilled DLMs)**: Prior few-step methods first train a multi-step diffusion or flow model and then distill its trajectory into 1–4 steps; Seq-Drifting bypasses trajectory modeling altogether, directly training a one-step map that beats 4-step baselines on LM1B (36.01 vs. 98.76) while running 10–11× faster.
- **vs Original Drifting (Deng et al., 2026)**: Original Drifting targets continuous images using Euclidean anti-symmetric kernel mean-shift; Seq-Drifting adapts it to discrete text via spherical geodesic updates, on-policy per-position support sets, and attraction-rescaled dual repulsion.
- **vs ELF / LangFlow (multi-step continuous DLMs)**: Multi-step continuous flows achieve very low perplexity on long sequences at 1024 steps, whereas Seq-Drifting trades some long-range fidelity for a 900–2500× speedup—pointing toward hybrid "one-step draft + few-step refinement" pipelines.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ First successful extension of drifting generative modeling to one-step discrete text generation, with tightly coupled spherical geometry, dynamic support sets, and attraction-rescaled fixed-point analysis.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Covers unconditional/conditional LM, alternative evaluators, translation, summarization, math/logic reasoning, and thorough ablations, though long-context ($T=1024$) scaling and larger support LLMs remain to be explored.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear motivation, crisp mathematical formulation, and insightful appendix analyses on fixed-point bounds and off-policy limit cycles.
- Value: ⭐⭐⭐⭐⭐ Opens a compelling trajectory-free paradigm for one-step non-autoregressive text generation and converting pretrained AR LLMs into ultra-fast generators.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] FS-DFM: Fast and Accurate Long Text Generation with Few-Step Diffusion Language Model](../../ICLR2026/llm_nlp/fs-dfm_fast_and_accurate_long_text_generation_with_few-step_diffusion_language_m.md)
- [\[ICLR 2027\] Fine-Tuning Diffusion Language Models with Context Selection and Target Weighting](fine-tuning_diffusion_language_models_with_context_selection_and_target_weightin.md)
- [\[AAAI 2026\] Structured Language Generation Model: Loss Calibration and Formatted Decoding for Efficient Text](../../AAAI2026/llm_nlp/structured_language_generation_model_loss_calibration_and_formatted_decoding_for.md)
- [\[ACL 2025\] ATGen: A Framework for Active Text Generation](../../ACL2025/llm_nlp/atgen_a_framework_for_active_text_generation.md)
- [\[ICLR 2027\] On Trajectory-Aware Training for Masked Diffusion Language Models](on_trajectory-aware_training_for_masked_diffusion_language_models.md)

</div>

<!-- RELATED:END -->
