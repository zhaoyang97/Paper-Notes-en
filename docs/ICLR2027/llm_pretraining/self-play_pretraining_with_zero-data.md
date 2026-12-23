---
title: >-
  [Paper Note] Self-Play Pretraining with Zero Data
description: >-
  [ICLR 2027][Pretraining][Zero-Data Pretraining] Co-evolving a universal Turing machine program generator and a byte-level learner from scratch yields predictable zero-shot scaling laws and emergent in-context learning across natural modalities.
tags:
  - ICLR 2027
  - Pretraining
  - Zero-Data Pretraining
  - Self-Play
  - Universal Turing Machine
date: 2026-12-19
content_hash: d3d06c7c225d36dc
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_pretraining/self-play_pretraining_with_zero-data/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_pretraining/self-play_pretraining_with_zero-data/) for clean math rendering, diagrams, and cross-venue search.

# Self-Play Pretraining with Zero Data

**Conference**: ICLR 2027  
**arXiv**: [2609.30063](https://arxiv.org/abs/2609.30063)  
**OpenReview**: [https://openreview.net/forum?id=dUI1uFVvNt](https://openreview.net/forum?id=dUI1uFVvNt)  
**Area**: LLM Pretraining  
**Keywords**: Zero-Data Pretraining, Self-Play, Universal Turing Machine, Scaling Laws, In-Context Learning  
**Web**: [https://en.papernotes.org/ICLR2027/llm_pretraining/self-play_pretraining_with_zero-data/](https://en.papernotes.org/ICLR2027/llm_pretraining/self-play_pretraining_with_zero-data/)  

## TL;DR
This paper introduces a tabula rasa, zero-data self-play pretraining framework in which a generator uses a learning-progress reward to search over universal Turing machine programs whose byte outputs train a next-byte learner, yielding predictable zero-shot compute scaling laws and emergent in-context learning across text, images, audio, music, DNA, and code.

## Background & Motivation
Progress in language modeling has been propelled by scaling pretraining over Internet-scale corpora, yet the training data itself remains heavily curated on the model's behalf through massive filtering pipelines (such as DCLM, Dolma, and RefinedWeb), mixture optimization (such as DoReMi), and hand-crafted synthetic generators. Extending the Bitter Lesson to training data itself requires letting models spend compute to discover the data most useful for their own improvement, rather than relying on finite human knowledge and manual curation.

Realizing zero-data pretraining that genuinely transfers to natural data exposes a sharp tension. Domain-specific synthetic priors such as probabilistic context-free grammars (PCFGs) transfer strongly to language and code, but their inductive bias does not carry reliably to non-linguistic modalities such as images or raw audio. Conversely, searching over all computable data-generating processes via a universal Turing machine (UTM)—inspired by Solomonoff induction—imposes minimal domain bias, yet the program space is vast: almost all random programs emit useless bytes, and what counts as useful shifts continuously as the learner improves. Sampling from a fixed universal prior (as in Grau-Moya et al., 2024) therefore scales very slowly with compute.

The paper separates predictive information in natural data into contingent information (world-specific facts and symbols) and universal predictive structure (domain-general regularities such as copying, recursion, and hierarchical composition), and asks whether the latter can emerge purely from compute. **Core idea: starting from random initialization, co-evolve a generator over an augmented Brainf*ck universal Turing machine and a byte-level autoregressive learner, rewarding programs by how strongly the learner's AdamW-preconditioned gradients align with its recent parameter trajectory so that reinforcement learning and expert iteration continually track the frontier of the learner's capabilities.**

## Method

### Overall Architecture
The system consists of two identically architected, independently parameterized byte-level decoder-only Llama transformers (256-byte vocabulary), both initialized from scratch: a generator $g_\phi$ proposes programs for a fixed universal Turing machine $U$, and a learner $\pi_\theta$ predicts the resulting byte sequences via standard next-byte cross-entropy. In each self-play round, the system assembles a mixed pool of fresh, mutated, and replayed programs and executes them on $U$ with fresh random input tapes to produce byte sequences. The learner takes one gradient step on these outputs, forward-mode differentiation scores each program's learning-progress reward against the learner's recent parameter movement, and the generator updates via KL-regularized GRPO policy gradients combined with reward-weighted expert iteration, forming an adaptive curriculum loop.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Random Initialization<br/>Generator g_φ & Learner π_θ"] --> B["Augmented UTM Space & Mixed Pool<br/>Fresh ∪ MAP-Elites Mutation ∪ Replay"]
    B --> C["Universal Turing Machine U<br/>Random tape ω → byte sequence y_i"]
    C --> D["Learner π_θ Update<br/>Next-byte cross-entropy"]
    C --> E["AdamW-Preconditioned Gradient-Alignment Reward<br/>Forward-mode JVP vs. recent trajectory"]
    D -->|optimizer state & parameter delta| E
    E --> F["GRPO + Expert Iteration Generator Co-Evolution<br/>KL-regularized PG + reward-weighted SFT"]
    F -->|next self-play round| B
    D -->|zero-shot evaluation| G["Natural Modality Prediction & ICL"]
```

### Key Designs

**1. Augmented UTM Space & Mixed Pool: Preserving Turing Completeness, Total Executability, and Structural Diversity**

To express arbitrary computable data-generating processes with minimal modality-specific bias, the generator emits programs in a Brainf*ck-like minimal Turing-complete language. Alongside the eight standard instructions (`<`, `>`, `+`, `-`, `[`, `]`, `.`, `,`) and an explicit end-of-program token `F`, the alphabet includes ten single-byte macro instructions capturing common idioms (such as zeroing a cell `Z`, moving/copying values `R`/`C`, multiplying by three `L`, scanning to the next zero cell `G`/`H`, and printing a string `V`); all baselines, including the fixed universal prior, draw from this identical augmented alphabet. Every string is guaranteed to execute safely and halt: unmatched brackets act as no-ops, the tape wraps circularly with cell values modulo 256, the input command `,` reads i.i.d. uniform bytes from a random tape $\omega$ (allowing each program to define a distribution over outputs), and execution terminates at the step budget, program end, or $T$ emitted bytes (zero-padded if halting early).

Pure on-policy sampling from the generator risks mode collapse and forgetting earlier discoveries, so each round builds a three-part pool $\mathcal{B}_e = \mathcal{B}_e^{\mathrm{fresh}} \dot\cup \mathcal{B}_e^{\mathrm{mut}} \dot\cup \mathcal{B}_e^{\mathrm{replay}}$. Fresh samples drive global exploration, while replay draws uniformly without replacement from earlier non-replay programs and re-executes them with fresh random tapes to mitigate catastrophic forgetting. Local mutations are drawn from a MAP-Elites quality-diversity archive partitioned into at most 36 niches by maximum dynamic loop depth (binned 0 to 8) and program-body length (bucketed at 8, 16, and 32 tokens). Only positively rewarded programs enter the archive, each niche keeps its top 8 programs, and stored rewards decay by $0.97$ per round so stale elites are displaced; selecting mutation parents uniformly across occupied niches before applying single-token substitutions, insertions, or deletions protects rare nested structures from being crowded out.

**2. AdamW-Preconditioned Gradient-Alignment Reward: Measuring Learning Progress Instead of Raw Difficulty**

Without external supervision, rewarding the generator simply for high prediction loss fails immediately: injecting random bytes into an output sequence inflates loss without providing any learnable structure. Instead, a valuable program should be unmastered yet aligned with the reusable regularities the learner has recently proven it can acquire. Because learning signals from reusable structure accumulate across updates while unlearnable noise cancels out, the learner's parameter displacement over a lookback window $p(e) = \lfloor e/2 \rfloor$, $\delta\theta_e = \theta_{p(e)} - \theta_e$, summarizes its recent effective learning trajectory.

The reward for program $x_i$ with output $y_i$ is defined as the magnitude of the inner product between the sample gradient and this lookback displacement under the learner's diagonal AdamW preconditioner:

$$r_i = \left|\left\langle \nabla_\theta \mathcal{L}(y_i; \theta_e),\, P_e \odot \delta\theta_e \right\rangle\right|, \qquad P_e = \frac{\mathrm{lr}}{\sqrt{\hat{v}_e} + \epsilon}$$

Already mastered programs yield near-zero gradients, whereas random noise or currently unlearnable patterns produce gradients nearly orthogonal to $\delta\theta_e$; both receive low reward, concentrating probability mass on the frontier of the learner's capabilities. Growing the lookback window as $\lceil e/2 \rceil$ averages out short-term noise and captures slow-emerging structure while letting early mistakes fade away. Crucially, the inner product is computed via forward-mode automatic differentiation (JVP), avoiding materializing full per-sample gradients.

**3. GRPO + Expert Iteration Generator Co-Evolution: Stabilizing Off-Policy Program Search Under a Solomonoff Prior**

To prevent the generator from collapsing onto degenerate or arbitrarily long programs, the RL objective maximizes KL-regularized expected reward $J_{\mathrm{RL}}(\phi) = \mathbb{E}_{x\sim g_\phi}[r(x)] - \beta\,\mathrm{KL}(g_\phi \| g_0)$ against a fixed uniform program prior $g_0(x) = |\mathcal{A}|^{-\ell(x)}$ (where $\ell(x)$ counts tokens up to `F`), directly mirroring the Solomonoff prior $2^{-|p|}$ that favors shorter descriptions. To control gradient variance, the authors compute batch-level GRPO advantages and optimize a sequence-level importance-weighted policy gradient over $\mathcal{B}_e \setminus \mathcal{B}_e^{\mathrm{mut}}$, clipping the importance ratio $\rho_i = g_\phi(x_i)/g_{\phi_{\mathrm{old},i}}(x_i)$ to $[e^{-20}, e^{20}]$ (mutated programs lack a well-defined proposal log-probability and are excluded from the PG term).

Because policy gradients alone still suffer from forgetting and cannot directly absorb high-reward mutations from the MAP-Elites bank, the generator also performs Expert Iteration via reward-weighted supervised fine-tuning across the entire pool $\mathcal{B}_e$. Non-negative rewards are normalized into sequence weights $w_i = [r_i]_+ / \sum_{j \in \mathcal{B}_e}[r_j]_+$ to minimize $\mathcal{L}_{\mathrm{EI}}(\phi; \mathcal{B}_e) = -\sum_{i \in \mathcal{B}_e} w_i \log g_\phi(x_i)$, yielding the combined objective $\mathcal{L}_{\mathrm{generator}}(\phi) = \mathcal{L}_{\mathrm{PG}}(\phi) + \lambda_{\mathrm{EI}}\mathcal{L}_{\mathrm{EI}}(\phi; \mathcal{B}_e)$ with $\lambda_{\mathrm{EI}} = 1.0$.

### Loss & Training
- **Learner Objective**: Standard mean next-byte cross-entropy over all fresh, mutated, and replayed outputs in the current round pool, $\mathcal{L}_{\mathrm{learner}}(\theta; \mathcal{B}_e) = \frac{1}{M_e}\sum_{i \in \mathcal{B}_e}\mathcal{L}(y_i; \theta)$, updated once per round.
- **Scaling Setup**: Models scale up to 24.4M parameters with a 4096-byte context length and a maximum budget of 34.36B tokens; a short warmup followed by a constant learning rate lets intermediate checkpoints serve as compute-optimal runs for smaller budgets, and $K$ independent seeds are ensembled at each locally optimal hyperparameter configuration.
- **Hyperparameter Selection**: Because synthetic training provides no native transfer validation metric, coordinate descent over a geometric grid tunes learner LR, generator-to-learner LR ratio, batch size, and $\beta$ using average validation loss on DCLM and DNA (the authors explicitly note this introduces limited selection leakage, though natural data is never used for gradient updates).

## Key Experimental Results

### Main Results
Compute-optimal frontiers over model size, self-play rounds, and ensemble size are evaluated zero-shot across seven natural byte-encoded modality families and fitted to $L(C) = A C^{-b} + E$ (Table 2 in the paper):

| Modality / Dataset | Ours Zero-Shot Exponent $b$ | Literature Natural-Data $b$ | Reference |
|--------------------|-----------------------------|-----------------------------|-----------|
| Text (DCLM) | 0.123 | 0.048–0.099† | Henighan et al. (2020); Aghajanyan et al. (2023) |
| Images CIFAR-10 (image bytes / HWC) | 0.145 / 0.066 | 0.065†–0.10 | Aghajanyan et al. (2023); Henighan et al. (2020) |
| Audio 16-bit / 8-bit PCM | 0.141 / 0.260 | 0.12†–0.14† | Cuervo & Marxer (2024); Aghajanyan et al. (2023) |
| MIDI (Mutopia, 16th-note grid) | 0.249 | — | — |
| Formal Math (Metamath `set.mm`) | 0.129 | 0.17 | Henighan et al. (2020) |
| DNA (8-symbol GRCh38) | 0.435 | 0.01–0.06 | Shah et al. (2026) |
| Code (AITDCC C / GitHub Python) | 0.116 / 0.113 | 0.17† | Aghajanyan et al. (2023) |

(Note: † denotes values derived from published Chinchilla-form fits via $b = \alpha\beta/(\alpha+\beta)$.)

Self-play also discovers recognizable mathematical sequence families orders of magnitude faster than uniform sampling from the same augmented universal prior ($1.64\times 10^8$ baseline programs yield zero non-arithmetic matches; Table 1 / Table 3):

| Family (mod 256) | Example Program | Output Sequence | Earliest Self-Play Round | $\mathbb{E}[\text{First Round}]$ (Univ. Prior) |
|------------------|-----------------|-----------------|--------------------------|-----------------------------------------------|
| Arithmetic | `S+[.++]` | $1, 3, 5, 7, 9, \dots$ | 0 | $\approx 105$ |
| Geometric | `S+[.L>]` | $1, 3, 9, 27, 81, \dots$ | 256 | $>53{,}000$ |
| Fibonacci | `S,[[.C>.C>]` | $1, 1, 2, 3, 5, \dots$ | 512 | $>53{,}000$ |
| Quadratic | `S,.[<C>>VX<RX++]` | $9, 25, 59, 111, \dots$ | 512 | $>53{,}000$ |
| Cubic | `S+[[-.L>L>-]-]` | $0, 254, 236, 74, \dots$ | 512 | $>53{,}000$ |

(Note: self-play programs are logged every 256 rounds, so reported discovery rounds are conservative upper bounds.)

### Ablation Study
Single-factor reward ablations on 1M-parameter learners (4-seed ensemble validation bits per byte across 256 held-out sequences per dataset; lower is better; Table 5):

| Config | DCLM Text | Metamath | C Source | DNA | Arithmetic | 8-bit Audio | Melody (MIDI) | CIFAR-10 | Random Bytes | Note |
|--------|-----------|----------|----------|-----|------------|-------------|---------------|----------|--------------|------|
| `None` (canonical) | 5.34 | **3.38** | 4.16 | **2.29** | **0.22** | **2.27** | **2.20** | **5.96** | 8.02 | full AdamW gradient-alignment reward ($\lfloor e/2\rfloor$ window) |
| `signed` | **5.06** | 3.47 | **4.10** | 2.45 | 0.51 | 2.45 | 2.21 | 6.14 | 8.05 | drops absolute value; worse on most modalities |
| `shuffle` | 5.96 | 4.39 | 4.79 | 2.50 | 0.73 | 2.91 | 3.26 | 7.14 | 8.02 | permutes rewards in batch; marginal distribution alone fails |
| `last_step` | 6.39 | 4.34 | 4.95 | 3.22 | 1.26 | 3.39 | 3.35 | 7.22 | 8.29 | 1-step window $\theta_{e-1}$; bimodal divergence across seeds |
| `loss_delta` | 7.40 | 6.46 | 6.37 | 3.57 | 1.92 | 3.67 | 4.14 | 7.59 | 8.61 | finite-difference loss drop; much worse and unstable |
| `uniform` | 7.75 | 7.39 | 7.92 | 3.02 | 7.94 | 3.93 | 7.09 | 7.83 | 8.02 | removes generator; i.i.d. uniform augmented programs |
| `negate` | 10.62 | 10.52 | 10.60 | 8.37 | 10.64 | 7.67 | 11.00 | 10.59 | 10.57 | flips reward sign; worse than random initialization (8.0 BPB) |

### Key Findings
- **Adaptive curriculum—not merely a universal program space—drives scaling**: Sampling uniformly from the exact same augmented UTM alphabet scales far more slowly and fails on all six in-context learning (ICL) tasks. PCFG pretraining is stronger on text and code due to its linguistic inductive bias, but self-play substantially outperforms it on images, audio, speech, melodies, and non-associative-recall ICL tasks.
- **Long lookback horizons and first-order preconditioned gradients are essential**: Collapsing the lookback window to one step (`last_step`) or replacing the JVP inner product with realized finite-difference loss reduction (`loss_delta`) causes severe degradation and bimodal divergence across seeds; negating the reward pushes every modality past 8.0 BPB, confirming that the reward systematically selects useful structure.
- **Generator quality rises monotonically and accelerates natural pretraining**: Training fresh 1M learners on fixed-size corpora sampled from progressively later generator snapshots increases epiplexity (extractable structure for a compute-bounded observer) while lowering OOD validation BPB on text, audio, and images. Using a 24.4M self-play checkpoint as a pre-pretraining warm start cuts natural-data tokens to convergence from 496M to 320M on ESC-50 audio (~35.5% savings) and from 588M to 421M on CIFAR-10 (~28.4% savings).
- **Emergent, interpretable in-context learning**: Without any gradient updates, the self-play learner approaches ~100% greedy accuracy on reverse string, stack simulation, and associative recall as in-context examples $m$ grow, and learns modular arithmetic (`sum`, `max`, `min`). On `sum`, it transitions through interpretable phases: emitting prior frequent bytes, attempting copying and spiking in entropy upon errors, mastering the lower 4 bits around $m=4$, and locking onto full 8-bit modular addition by $m=8$.

## Highlights & Insights
- **Universal Data Ansatz decomposing scaling into contingent information ($D_c$) and universal structure ($D_u$)**: Extending Chinchilla scaling to $L = E + A/N^\alpha + B/D_c^\beta + C/D_u^\gamma$ explains why holding $D_c=0$ still yields power-law compute scaling (at a higher irreducible floor $E'$) whenever self-play produces universal structure at rate $D_u(T) \propto T^\eta$. It also clarifies the conceptual divide between domain-agnostic procedural synthesis (growing $D_u$) and corpus-rewriting or latent-thought synthesis (extracting more $D_c$).
- **Verifier-free learning-progress reward via forward-mode JVP**: Measuring alignment between per-sample gradients and the learner's own AdamW-preconditioned parameter trajectory avoids the random-noise exploit of difficulty-based rewards and requires no external oracle or ground-truth labels. This mechanism can transfer directly to other unsupervised curriculum-learning and open-ended synthetic data generation pipelines.
- **Using epiplexity to audit open-ended curriculum progress**: Evaluating frozen generator checkpoints by the excess training loss a fresh compute-bounded learner accumulates before convergence provides a rigorous, label-free diagnostic for verifying that an evolving generator is adding non-redundant structure rather than cycling.

## Limitations & Future Work
- **Small model and context scale**: All experiments are capped at 24.4M parameters and 4K byte context; scaling to frontier LLM sizes will likely require a more expressive programming substrate with reusable abstractions so program search remains efficient.
- **Minor natural-data leakage in hyperparameter tuning**: Although natural data never enters gradient updates, hyperparameter selection relies on average validation loss across DCLM and DNA; replacing this with an entirely synthetic criterion (such as epiplexity) would make the zero-data pipeline completely self-contained.
- **Contingent knowledge gap and causal attribution**: Zero-data pretraining cannot invent world-specific facts (leaving a higher asymptotic loss floor $E'$), and further work is needed to establish whether discovered mathematical sequences causally drive natural transfer and how effectively self-play continues from an already pretrained checkpoint.

## Related Work & Insights
- **vs Grau-Moya et al. (2024) & Bloem (2025) (Universal Prediction & Algorithmic Pretraining)**: Prior work amortizes universal prediction over fixed UTM priors or iterated random computation; this paper replaces the static distribution with an RL-driven self-play curriculum co-evolving with the learner, accelerating mathematical structure discovery by orders of magnitude and establishing cross-modal zero-shot scaling laws.
- **vs Absolute Zero / STP / SPADE (LLM Self-Play for Reasoning)**: Most recent LLM self-play starts from strong pretrained models in narrow domains with verifiable correctness oracles (math, code, tool use); this work targets general pretraining from random initialization over raw bytes using an unsupervised gradient-alignment reward.
- **vs Hu et al. (2025) & Papadimitriou & Jurafsky (2020) (Formal-Language Pre-Pretraining)**: Earlier studies show transfer from hand-crafted formal languages or music to natural language; here, self-play over a universal program space sacrifices some specialization on text/code compared to PCFGs in exchange for broad zero-shot transfer across images, audio, music, DNA, and diverse ICL tasks.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Tabula rasa zero-data pretraining over a universal Turing machine driven by AdamW-preconditioned gradient-alignment self-play is highly original.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Thorough cross-modal scaling laws, clean single-factor reward ablations, epiplexity checks, warm-start experiments, and ICL analyses, though capped at 24.4M parameters with slight natural-data leakage in hyperparameter selection.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear motivation, transparent engineering details, and an illuminating theoretical framing via the Universal Data Ansatz.
- Value: ⭐⭐⭐⭐⭐ Provides a compelling proof-of-concept and analytical framework for compute-driven, open-ended pretraining data generation beyond human corpora.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Nested Sparsity for Scalable Pretraining and Continual Learning](nested_sparsity_for_scalable_pretraining_and_continual_learning.md)
- [\[ICLR 2027\] Pretraining Latent Information Feedback Transformers with Teacher Supervision](pretraining_latent_information_feedback_transformers_with_teacher_supervision.md)
- [\[ICLR 2027\] Synthetic Pre-pretraining Survives Scale, but Not as a Grammatical Prior](synthetic_pre-pretraining_survives_scale_but_not_as_a_grammatical_prior.md)
- [\[ICLR 2027\] Effective Learning Rate Governs Loss Dynamics in Language Model Pretraining](effective_learning_rate_governs_loss_dynamics_in_language_model_pretraining.md)
- [\[ICLR 2027\] LinMix: Data Mixing as Linear Domain Attribution](linmix_data_mixing_as_linear_domain_attribution.md)

</div>

<!-- RELATED:END -->
