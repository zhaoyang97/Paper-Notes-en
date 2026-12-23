---
title: >-
  [Paper Note] Gacha Decoding: Eliciting Diverse Generations Through Instruction Following
description: >-
  [ICLR 2027][LLM (Other)][Diverse Decoding] Recasts language model generation diversity as an instruction-following problem via autoregressive idea-space planning with external RNG, achieving up to 2.4x Vendi diversity gains and scaling positively with model capability.
tags:
  - ICLR 2027
  - "LLM (Other)"
  - Diverse Decoding
  - Instruction Following
  - Inference-Time Planning
date: 2026-12-19
content_hash: 0527b54381c9807c
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_nlp/gacha_decoding_eliciting_diverse_generations_through_instruction_following/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_nlp/gacha_decoding_eliciting_diverse_generations_through_instruction_following/) for clean math rendering, diagrams, and cross-venue search.

# Gacha Decoding: Eliciting Diverse Generations Through Instruction Following

**Conference**: ICLR 2027  
**arXiv**: [2610.01382](https://arxiv.org/abs/2610.01382)  
**OpenReview**: [https://openreview.net/forum?id=MALCeMr8iJ](https://openreview.net/forum?id=MALCeMr8iJ)  
**Area**: LLM (Other)  
**Keywords**: diverse decoding, instruction following, inference-time planning, idea-space sampling, external RNG  
**Web**: [https://en.papernotes.org/ICLR2027/llm_nlp/gacha_decoding_eliciting_diverse_generations_through_instruction_following/](https://en.papernotes.org/ICLR2027/llm_nlp/gacha_decoding_eliciting_diverse_generations_through_instruction_following/)  

## TL;DR
This paper introduces Gacha Decoding, a training-free inference-time framework that reframes language model diversity as an instruction-following problem by autoregressively planning semantic decisions with LM option enumeration and external RNG selection, achieving up to 2.4x higher Vendi diversity than the next-best prior method at matched quality while scaling positively with model capability.

## Background & Motivation
Language models are increasingly deployed for open-ended creative and exploratory tasks—including in-the-wild chat, fiction writing, image-prompt expansion, synthetic data generation, and scientific design—yet modern models collapse onto a handful of canonical responses even when prompts admit wide variation. Prior work largely diagnoses this shortfall as low entropy in the next-token distribution and responds by reshaping that distribution through higher sampling temperatures, entropy-encouraging training objectives, or more diverse pretraining and post-training corpora. Under this distribution-centric paradigm, however, diversity and capability stand in direct tension: the alignment and reasoning post-training procedures that make models stronger routinely sharpen their token distributions, causing diversity to stagnate or decline as models improve.

This tradeoff is not fundamental; it arises because existing approaches force a single token distribution to supply both randomness and coherent semantic execution. When a language model operates as a component inside a larger AI system, variation does not need to originate from internal token stochasticity. Meanwhile, instruction-following (IF) capability—the very skill that strengthens with scale and alignment—makes models adept at enumerating distinct options in context and faithfully realizing structured plans. Moving the engine of diversity from token entropy to the combination of instruction following and external randomness therefore opens a path where stronger models produce more diverse outputs.

Building on this insight, the paper operationalizes "planning with dice" as Gacha Decoding, a lightweight harness around any existing LM. **Core idea: recast generation diversity as an instruction-following problem by lifting autoregressive generation from tokens to semantic ideas, where at each step the LM enumerates distinct candidates and an external RNG uniformly selects one, enabling combinatorial diversity that scales with IF capability and persists even under deterministic greedy decoding.**

## Method

### Overall Architecture
Gacha Decoding is a training-free, agentic inference-time harness that wraps any language model in a three-phase pipeline: first, it instructs the LM to plan a sequence of semantic decision axes for the prompt; second, it samples one choice per axis autoregressively across a multi-turn conversation by pairing LM candidate enumeration with external uniform random selection; third, it integrates the sampled decision trajectory into a full plan and renders the final response in a clean call. By offloading all randomness to an external RNG tool, the LM only performs two tasks that benefit directly from strong instruction following: listing semantically distinct candidates given the accumulated context, and coherently executing the selected plan.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["User prompt x"] --> B["Idea-Space Planning<br/>Plan T semantic decision axes"]
    B --> C["Decoupled Enumeration and Selection<br/>LM lists candidates + external RNG uniform draw"]
    C --> D["Autoregressive Idea Sampling<br/>Append choice to context, loop T turns"]
    D -->|t < T next decision axis| C
    D -->|t = T all axes sampled| E["Plan Integration and Realization<br/>Enumerate 8 full plans, draw one, render y"]
```

### Key Designs

**1. Idea-Space Planning: bypass token entropy and surface-form redundancy**

Aggressive randomization in token space fails for two reasons: many distinct token sequences convey the same underlying idea while meaningful semantic pivots occur at only a few tokens, and pushing temperature high enough to flatten top-$K$ token distributions quickly destroys coherence and tanks quality-filtered diversity. Gacha Decoding separates high-level semantics from surface realization by introducing a latent semantic plan $z$:

$$p(y \mid x) = \int p_\theta(y \mid z, x)\, q(z \mid x)\, dz$$

In Phase 1, the LM reads the task prompt and outputs $T$ semantic decision axes without yet committing to values (for example, setting, protagonist role, point of view, and conflict for a story; the paper uses $T=4$ for chat and creative writing, $T=6$ for image-prompt expansion, and $T=7$ for protein binder captions). Concentrating aggressive randomization on these high-level axes allows wide conceptual jumps while letting the final rendering stage run at default sampling settings to preserve fluency and prompt adherence.

**2. Decoupled Enumeration and Selection: externalize randomness from the LM**

Simply moving to two-stage planning (as in Direct Planning) still leaves plan diversity bounded by the LM's token entropy when the model samples a single plan directly. Asking the LM to list candidates and then pick one "at random" itself also fails, because LMs exhibit strong positional and familiarity biases—collapsing toward middle-ranked list items, much like humans gravitating toward 37 when asked for a random number between 1 and 100. Gacha Decoding strictly separates enumeration from selection: for axis $a_t$, the LM is instructed to return a JSON list $\mathcal{C}_t$ of $m$ plausible, semantically distinct options ($m=32$ for stories and images, $m=24$ for chat, $m=16$ for protein design), and an external RNG draws $z_t \sim \text{Uniform}(\mathcal{C}_t)$.

This decoupling changes the model's job from maintaining a diffuse probability distribution to following an in-context non-repetition instruction. Functionally, it approximates sampling from the LM's verbalized support at infinite effective temperature. Even under greedy decoding with zero token entropy, a capable instruction follower can condition on earlier items in its own list to generate fresh options, while the external RNG guarantees uniform exploration across them.

**3. Autoregressive Idea Sampling: overcome single-list context limits via conditional chains**

Enumerating complete plans in a single call hits an effective context ceiling: long lists degrade into redundant or low-quality entries, and generating multiple independent lists falls back on token entropy for cross-list variation. Gacha Decoding instead factorizes the idea distribution into a chain of conditional local decisions:

$$q(z_{1:T} \mid x) = \prod_{t=1}^{T} q(z_t \mid x, z_{<t})$$

During Phase 2, each sampled choice $z_t$ is appended to a growing multi-turn conversation so that the enumeration for axis $a_{t+1}$ conditions on all prior axes, candidate lists, and committed choices (any turn with unparseable JSON is safely skipped). This autoregressive structure yields two compounding advantages: combinatorially many trajectories emerge from a fixed per-step list size $m$ without token stochasticity, and earlier choices unlock context-specific possibilities that rarely surface in unconditioned lists (for instance, drawing "ancient Rome" as a setting naturally elicits gladiators or senate conspiracies in later turns). After all $T$ axes are settled, Phase 3 appends one integration turn asking the LM to synthesize $k=8$ complete plans and selects one via external RNG, followed by a fresh LM call that renders the prompt, decision trajectory, and chosen plan into the final response $y$.

### A Worked Example
Consider the prompt "Write a story about a dog" (matching Figure 2 and Algorithm 1). In Phase 1, the LM plans $T=4$ decision axes: setting, the dog's role, narrative perspective, and central conflict. In Phase 2, turn 1 enumerates 32 distinct settings (modern suburbia, historical Japan, orbital colony, etc.) and the external RNG uniformly draws "historical Japan." Turn 2 conditions on "historical Japan" to enumerate 32 setting-appropriate roles (samurai companion, shrine guardian, traveling merchant's watchdog, etc.), and the RNG commits one; turns 3 and 4 proceed along the same conditional chain to select perspective and conflict. In Phase 3, the LM synthesizes 8 full story outlines from the four committed choices, the RNG picks one outline, and a fresh generation call writes the final story consistent with every sampled decision.

## Key Experimental Results

### Main Results
The paper evaluates four open-ended domains: in-the-wild chat (InfinityChat), creative writing (50 WildChat fiction prompts scored by macro-averaged Vendi across 8 semantic attributes), text-to-image prompt expansion (50 open-ended OneIGBench prompts rendered with Qwen-Image-2512 and evaluated via DreamSim Vendi), and a de novo protein binder design pilot (8 therapeutic targets, text-conditioned protein generation, ESMFold2 refolding). The primary metric is **quality-gated Vendi score**, computed only over responses exceeding 95% of each model's prompt-specific direct-sampling mean quality. The table below summarizes Table 2 ($n=256$ for closed models, $n=512$ for open-weight models):

| Model / Method | InfinityChat Gated Vendi (Pass %) | Creative Writing Gated Vendi (Pass %) | Image Gen. Gated Vendi (Pass %) |
|---|---|---|---|
| **Claude Opus 4.8 — Gacha (Ours)** | **13.12** (79.5%) | **11.84** (97.8%) | **10.03** (57.6%) |
| Claude Opus 4.8 — List | 7.87 (88.7%) | 5.65 (19.0%) | 6.78 (66.2%) |
| Claude Opus 4.8 — Persona | 5.54 (93.8%) | 8.37 (83.8%) | 4.63 (74.9%) |
| Claude Opus 4.8 — Verbalized | 4.10 (95.4%) | 6.91 (46.8%) | 3.58 (67.6%) |
| Claude Opus 4.8 — Direct ($T=1$) | 1.84 (94.8%) | 5.53 (79.5%) | 2.98 (76.4%) |
| **GPT-5.5 — Gacha (Ours)** | **9.87** (89.6%) | **11.10** (98.9%) | **7.29** (68.7%) |
| GPT-5.5 — List | 7.19 (91.3%) | 6.63 (32.4%) | 5.86 (69.9%) |
| GPT-5.5 — Verbalized | 5.11 (96.0%) | 8.18 (73.9%) | 3.78 (72.9%) |
| GPT-5.5 — Direct ($T=1$) | 1.94 (97.5%) | 5.27 (82.6%) | 2.84 (77.6%) |
| **GPT-OSS 120B — Gacha (Ours)** | **15.01** (63.6%) | **12.84** (77.1%) | **13.85** (61.0%) |
| GPT-OSS 120B — List | 10.27 (76.0%) | 3.90 (6.1%) | 10.76 (66.9%) |
| GPT-OSS 120B — Persona | 5.53 (89.1%) | 8.95 (57.2%) | 5.81 (77.6%) |
| **Inkling Large — Gacha (Ours)** | **17.31** (72.7%) | **12.12** (52.2%) | **13.40** (58.1%) |
| Inkling Large — List | 13.69 (77.2%) | 3.71 (3.5%) | 11.50 (61.0%) |

In terms of mode-coverage sample efficiency on Opus 4.8 open-ended chat, Gacha matches 256 List Prompting samples with only ~55 samples (4.7x fewer), achieves an 11.0x efficiency gain over Persona Prompting (the next-best prior method), and delivers 20.7x and nearly 38x gains over Verbalized Sampling and Seed Prompting. In the protein binder pilot (GPT-5.5, 1024 captions, filtered at $\text{ipSAE}_{\min} > 0.5$), Gacha produces the highest structural diversity (Foldseek TM-score Vendi) and discovers mixed $\alpha/\beta$ secondary structures against PD-1, whereas Verbalized Sampling and List Prompting remain confined to all-helical folds.

### Ablation Study
The table below summarizes Table 1 ($n=128$) ablating all three core design choices (group A on GPT-OSS 120B where temperature is configurable; groups B/C on Claude Opus 4.8):

| Ablation Group / Config | InfinityChat | Creative Writing | Image Gen. | Note |
|---|---|---|---|---|
| (A) **Gacha Decoding (Ours)** | **10.08** | **9.44** | **9.23** | Idea-space sampling (GPT-OSS 120B) |
| (A) Standard token sampling ($T=1$) | 2.41 | 5.25 | 4.01 | Severe mode collapse under default sampling |
| (A) High-temp token sampling ($T=3, K=10$) | 3.28 | 3.07 | 4.66 | Slight chat/image gain, writing degrades |
| (A) High-temp token sampling ($T=5, K=20$) | 2.15 | 0.03 | 4.99 | Token-level randomization breaks coherence |
| (B/C) **Gacha Decoding (Ours)** | **10.61** | **10.08** | **8.21** | Full model (Opus 4.8) |
| (B) No external RNG (LM selects from list) | 5.34 | 6.75 | 5.46 | Chat diversity nearly halves due to selection bias |
| (B) No enumeration (direct decision prompt) | 5.73 | 7.50 | 5.50 | Falls back on LM token entropy per axis |
| (C) Idea-list (list $k$ full plans once) | 7.61 | 8.20 | 7.54 | Bottlenecked by list length and cross-call entropy |
| (C) Independent axes (no conditioning) | 7.96 | 8.40 | 8.09 | Loses context-driven option discovery |

### Key Findings
- **All three designs are essential, with external RNG carrying the sharpest impact**: Removing external RNG on Opus 4.8 and GPT-5.5 cuts InfinityChat diversity by 49.7% (10.61 to 5.34) and 52.1% (8.24 to 3.95), respectively, confirming that LMs cannot simulate uniform choice over their own lists.
- **Inverts the capability-diversity tradeoff**: Across the Qwen 3.5 family (2B, 4B, 9B, 35B-A3B, 27B) ordered by IFBench score, direct-sampling diversity drops sharply with capability on chat and image generation while remaining flat in raw diversity on writing (5.85 to 5.79); Gacha is the only method whose raw and quality-gated diversity both scale positively across every domain.
- **Diversity holds under zero token entropy**: Under greedy decoding (Table 3, $n=128$), List Prompting and Verbalized Sampling collapse on creative writing (dropping 85.5%–100%), whereas Gacha Decoding loses only 0%–9.9% across GPT-OSS 120B, Inkling Large, and Qwen3.5-27B—still beating all temperature-sampled baselines.
- **Surfaces modes unreachable by other methods**: On the WildChat prompt asking for a short horror story about a Singapore apartment, Gacha Decoding on Opus 4.8 generates multiple second-person stories within 256 samples, while every baseline remains restricted to third-person narration.

## Highlights & Insights
- **Clean conceptual reframing**: Treating diversity as a system-level combination of instruction following and external randomness explains why post-training alignment erodes traditional diversity and turns stronger instruction followers into better generators of variety.
- **Autoregression lifted to idea space**: Chaining local enumerate-and-draw steps across turns achieves combinatorial coverage with a modest per-step list size $m$ while dynamically unlocking context-dependent ideas—a pattern directly transferable to synthetic data pipelines, scientific hypothesis generation, and automated red-teaming.
- **Disciplined evaluation and baseline tuning**: Prompt-specific 95% quality gating prevents degenerate text from inflating Vendi scores, and carefully tuning list size $k$ reveals that simple List Prompting is a much stronger baseline at high sample budgets than earlier studies reported.

## Limitations & Future Work
- **Higher inference latency and call count**: Producing a single response requires $T+3$ sequential LM calls (1 axis planner, $T$ multi-turn enumeration calls, 1 plan integration call, and 1 final realization call), which is expensive for low-latency chat; distilling Gacha outputs back into the base model or optimizing the harness end-to-end is a natural next step noted by the authors.
- **Lower quality-gate pass rates on chat and image prompts**: While Gacha achieves near-ceiling pass rates on creative writing (97.8% on Opus 4.8, 98.9% on GPT-5.5), its pass rates trail direct sampling on InfinityChat (79.5% vs. 94.8% on Opus 4.8) and image generation (57.6% vs. 76.4%), suggesting that aggressive random combinations can occasionally yield awkward or hard-to-render plans.
- **Missing compute-matched curves and hyperparameter sweeps**: Comparisons align methods by sample count $N$ rather than total tokens or inference FLOPs, and the decision budget $T$ and per-step list size $m$ are set heuristically without systematic sensitivity analysis.

## Related Work & Insights
- **vs Verbalized Sampling (Zhang et al., 2025a)**: Verbalized Sampling asks the LM to output $k$ full responses with probabilities in one call, which strains context length on long-form writing and still relies on token entropy across calls (collapsing under greedy decoding); Gacha avoids both limits via multi-turn idea autoregression and external RNG.
- **vs Direct Planning / Intent-Factored Generation (Ahmed et al., 2025)**: Both methods separate planning from realization, but Direct Planning samples a single plan via elevated token temperature, whereas Gacha decomposes plans into conditional axes and uniformly draws from enumerated options, yielding 2–4x higher diversity on GPT-OSS 120B.
- **vs Persona / Seed Prompting (Ge et al., 2024; Misaki & Akiba, 2026)**: Both also inject external randomness (sampled personas or random ASCII strings) and thus survive greedy decoding reasonably well, but their external seeds are decoupled from task semantics; Gacha dynamically adapts decision axes and options to the prompt for far deeper coverage.
- **vs Unified Plan-Diversification Frameworks (Zhang et al., 2026)**: Concurrent work also diversifies responses via diverse plans, but obtains plans similarly to Gacha's idea-list or independent-axes ablations without conditional autoregression across decisions.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Reframing generation diversity as instruction following plus external RNG via autoregressive idea-space planning is sharp and cleanly inverts the capability-diversity tradeoff.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Spans four domains, open and closed frontier models, greedy decoding, and full three-factor ablations; token-budget-matched comparisons would make it even stronger.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear progression from conceptual reframing to algorithm and ablations, backed by crisp quantitative and qualitative evidence.
- Value: ⭐⭐⭐⭐⭐ Training-free and immediately pluggable into any LM workflow, with clear utility for creative generation, synthetic data, test-time exploration, and scientific design.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] Diverse Text Decoding via Iterative Reweighting](../../ICLR2026/llm_nlp/diverse_text_decoding_via_iterative_reweighting.md)
- [\[AAAI 2027\] Exploratory Decoding: Navigating Continuous Behavioral Spaces for Diverse Open-Ended LLM Generation](../../AAAI2027/llm_nlp/exploratory_decoding_navigating_continuous_behavioral_spaces_for_diverse_open-en.md)
- [\[ACL 2025\] Odysseus Navigates the Sirens' Song: Dynamic Focus Decoding for Factual and Diverse Open-Ended Text Generation](../../ACL2025/llm_nlp/odysseus_dynamic_focus_decoding.md)
- [\[ICLR 2026\] Rainbow Padding: Mitigating Early Termination in Instruction-Tuned Diffusion LLMs](../../ICLR2026/llm_nlp/rainbow_padding_mitigating_early_termination_in_instruction-tuned_diffusion_llms.md)
- [\[ICLR 2027\] On Trajectory-Aware Training for Masked Diffusion Language Models](on_trajectory-aware_training_for_masked_diffusion_language_models.md)

</div>

<!-- RELATED:END -->
