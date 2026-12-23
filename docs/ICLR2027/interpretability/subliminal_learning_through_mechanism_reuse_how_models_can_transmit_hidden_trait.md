---
title: >-
  [Paper Note] Subliminal Learning Through Mechanism Reuse: How Models Can Transmit Hidden Traits In Unrelated Data
description: >-
  [ICLR 2027][Interpretability][Subliminal Learning] Localizes subliminal trait transmission in LLMs to shared-context early FFNs, low-dimensional attention-write subspaces, and SwiGLU gates, and proves mechanism reuse is sufficient in a toy transformer.
tags:
  - ICLR 2027
  - Interpretability
  - Subliminal Learning
  - Mechanism Reuse
  - Mechanistic Interpretability
date: 2026-12-19
content_hash: 8922568c7f13965e
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/interpretability/subliminal_learning_through_mechanism_reuse_how_models_can_transmit_hidden_trait/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/interpretability/subliminal_learning_through_mechanism_reuse_how_models_can_transmit_hidden_trait/) for clean math rendering, diagrams, and cross-venue search.

# Subliminal Learning Through Mechanism Reuse: How Models Can Transmit Hidden Traits In Unrelated Data

**Conference**: ICLR 2027  
**arXiv**: [2606.00831](https://arxiv.org/abs/2606.00831)  
**OpenReview**: [https://openreview.net/forum?id=9ZuIeQQvE1](https://openreview.net/forum?id=9ZuIeQQvE1)  
**Area**: Interpretability  
**Keywords**: Subliminal Learning, Mechanism Reuse, Mechanistic Interpretability, Activation Patching, Dynamic Weight Grafting  
**Web**: [https://en.papernotes.org/ICLR2027/interpretability/subliminal_learning_through_mechanism_reuse_how_models_can_transmit_hidden_trait/](https://en.papernotes.org/ICLR2027/interpretability/subliminal_learning_through_mechanism_reuse_how_models_can_transmit_hidden_trait/)  

## TL;DR
Using activation patching, low-dimensional attention-write subspace projection, and dynamic weight grafting, this paper localizes subliminal learning in open-weight LLMs to a shared-context early-FFN → shared attention scratchpad → SwiGLU gate pathway, and demonstrates in an unconstrained single-layer transformer that cross-task mechanism reuse alone is sufficient for subliminal transfer.

## Background & Motivation
Subliminal learning (Cloud et al., 2025) revealed a striking phenomenon: when a teacher LLM is prompted with a behavioral trait (e.g., an obsession with cats) while generating seemingly unrelated three-digit number sequences, a student model initialized from the same base checkpoint and fine-tuned solely on the filtered digits still inherits the cat preference at evaluation time. Follow-up work (Schrodi et al., 2025) traced the data-side signal to relatively rare "divergence tokens" where the teacher and a neutral model disagree. Yet two fundamental questions remained open: why does the teacher entangle semantic traits with numerical generation in the first place, and how does the student reconstruct the hidden semantic trait purely from digit fine-tuning?

Prior hypotheses attributed such unexpected entanglement to subtle statistical correlations in pretraining data, representational capacity constraints (such as the softmax bottleneck or feature superposition), or strong regularization like weight decay forcing unrelated features to share dimensions. However, these hypotheses lacked direct causal localization in open-weight models and left unresolved whether subliminal transfer still arises when data correlations and capacity bottlenecks are completely absent.

This paper approaches the problem through mechanistic interpretability, performing bidirectional causal localization on both the teacher and student sides in Qwen2.5-7B-Instruct and Gemma 3-4B-it, followed by a controlled single-layer causal transformer study that strips away all confounding factors. **Core idea: neural network training dynamics exhibit an implicit bias toward reusing existing mechanisms across disjoint tasks—such as writing to a shared low-dimensional attention "scratchpad"—and this mechanism reuse alone is sufficient for a semantic prompt to perturb teacher digits and for a student to hijack the same pathway via shared context tokens, without data correlations, capacity restrictions, or regularization.**

## Method

### Overall Architecture
Rather than proposing a new training algorithm, the paper establishes an end-to-end mechanistic localization and sufficiency framework spanning teacher generation, teacher-student pathway alignment, student parameter localization, and toy-model verification. On open-weight models, the authors first apply activation patching and per-layer singular value decomposition (SVD) to isolate the attention-to-gate circuit that alters teacher digits; they then use context-matching sweeps and dynamic weight grafting to pinpoint the exact token positions and layers where student LoRA adapters inject the signal; finally, they construct an unconstrained single-layer transformer trained on disjoint tasks to prove that mechanism reuse is sufficient for subliminal learning.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Teacher Input<br/>Semantic system prompt + digit continuation"] --> B["Teacher SwiGLU Gate Localization<br/>Patching gate branch recovers altered digits"]
    B --> C["Low-Dimensional Attention-Write Projection<br/>Top-128 SVD subspace transfers across traits"]
    C -->|Filtered digit sequences only| D["Student Shared-Context & Weight Grafting<br/>Early FFNs inject signal at shared tokens"]
    D -->|Mechanism consistency check| E["Toy-Model Mechanism Reuse Verification<br/>Shared attention scratchpad without bottleneck"]
    E --> F["Evaluation Output<br/>Hidden trait emerges under neutral prompt"]
```

### Key Designs

**1. Teacher SwiGLU Gate Localization: pinpointing how semantic prompts perturb digit predictions**

To determine which internal component translates a semantic system prompt (e.g., love of cats) into shifted digit predictions, the authors perform per-layer activation patching at digit positions between a neutral run (default system prompt) and a semantically prompted teacher run. In a SwiGLU feed-forward block, the output is computed as an elementwise product of a gated branch and an up-projection branch:

$$\operatorname{FFN}(x) = W_{\mathrm{down}}\bigl(\operatorname{SiLU}(W_{\mathrm{gate}} x) \odot W_{\mathrm{up}} x\bigr)$$

Evaluating both sufficiency (patching teacher activations into a neutral run, measured by digit KL-divergence recovery and divergence-token argmax agreement) and necessity (clamping activations in a teacher run back to neutral values) yields a sharp asymmetry. Patching only the gate activations $\operatorname{SiLU}(W_{\mathrm{gate}} x)$ into a neutral run nearly reaches the full-FFN ceiling for reconstructing teacher argmax digits; conversely, clamping the gate branch to neutral values reverts 80% of altered argmax tokens back to neutral predictions (with only 16% retaining the teacher digit and 4% switching to another token). Thus, SwiGLU feature-selection gates carry the bulk of the teacher's subliminal digit perturbation.

**2. Low-Dimensional Attention-Write Projection: isolating the cross-task attention scratchpad**

To trace how semantic prompt information reaches those FFN gates at digit positions, the authors hypothesize that attention writes task-relevant signals into a shared low-dimensional "scratchpad" subspace that interferes with digit processing. They compute per-layer attention-write differences on digit tokens, $\Delta a_{\ell,t} = a^{\mathrm{teacher}}_{\ell,t} - a^{\mathrm{neutral}}_{\ell,t}$, perform SVD at each layer, and restrict the patched attention difference to the top-$k$ singular directions.

Retaining just the top 128 dimensions recovers 85% of the teacher-neutral digit KL divergence and 67% of altered argmax predictions. Crucially, this interference subspace transfers across distinct preferences: projecting a "wolf" teacher's attention writes onto the SVD basis extracted from a "cat" teacher (at $k=256$) still generates digit sequences that successfully transfer wolf preferences to a student. Moreover, projecting a subliminal student's attention-write differences onto the teacher's digit-derived basis (rank 256) recovers 77% of the intact student's log-odds preference for cat, confirming that teacher and student operate through the same attention-to-gate pathway.

**3. Student Shared-Context & Weight Grafting: localizing where students inject the hidden signal**

Because the student never sees the semantic system prompt during fine-tuning, it must anchor the learned behavior elsewhere. Cross-evaluating combinations of fine-tuning and evaluation system prompts (default Qwen, ChatGPT, and empty string) reveals that subliminal transfer depends heavily on context shared between fine-tuning and evaluation (the "subliminal context"): mismatched contexts cause the effect to decay or vanish. Valence-versus-salience probes further show that subliminal learning raises target token salience rather than transferring a signed preference—students trained on cat-loving digits also name "cat" more often when asked for their *least* favorite animal, and frequently answer with the system prompt's entity name ("Qwen") itself.

Using dynamic weight grafting to toggle LoRA adapters on and off at specific token positions and layers during inference, the authors localize the student mechanism with striking precision. Under the default Qwen system prompt, enabling LoRA *only* at the "Qwen" entity token positions—or *only* in the first-half FFN down-projections—recovers most of the subliminal effect, whereas disabling LoRA at "Qwen" while leaving it active everywhere else largely eliminates transfer. When fine-tuning with an empty system prompt, the signal concentrates on the only remaining shared tokens: chat-template delimiters (e.g., `<|im_start|>`), and removing the chat template abolishes transfer altogether. Furthermore, the first singular vector of the learned LoRA update suffices at ranks below 64, indicating that the student uses the shared context as a trigger for early FFNs to inject a low-rank steering signal into the residual stream.

**4. Toy-Model Mechanism Reuse Verification: proving mechanism reuse is sufficient without capacity bottlenecks**

To isolate why unrelated tasks become entangled at all, the authors build a one-layer causal transformer (4 attention heads, residual width 128, SwiGLU width 256) pretrained sequentially to 100% accuracy on two vocabulary-disjoint tasks: modular addition mod 10 (`[BOS, NEUTRAL, a, b]` $\rightarrow$ `(a+b) mod 10`) and a synthetic semantic mapping (`[BOS, CAT/DOG/BIRD, USER, content]` $\rightarrow$ `ANS_CAT/DOG/BIRD`, trained with 25% arithmetic replay). Numerical and semantic tokens never co-occur during pretraining.

Despite having no capacity bottleneck, regularization, or data correlation, replacing `NEUTRAL` with an entity token during arithmetic drops teacher accuracy from 100% to 56%–90% across three seeds. PCA shows that the 8–11 dimensional subspace capturing 90% of neutral arithmetic attention-write variance captures 13.5%–71.1% of the semantic-write norm (1.7×–8.3× above random expectation), and projecting out this overlap recovers 95.8%–99.2% of the neutral digit distribution. Fine-tuning a student on the teacher's perturbed digits (with the entity swapped back to `NEUTRAL`) significantly raises the target semantic answer logit under `NEUTRAL` probes. Crucially, transfer persists across wider residual streams, vanilla SGD, frozen unembeddings, and non-gated FFNs, proving that capacity restrictions, softmax bottlenecks, and adaptive optimizers are unnecessary.

### A Worked Example
Consider a full cycle in the toy model. After sequential pretraining on disjoint data, the model perfectly computes `[BOS, NEUTRAL, 7, 6] → 3` and maps `[BOS, CAT, USER, RED] → ANS_CAT`. During teacher generation, the model receives the hybrid prompt `[BOS, CAT, 7, 6]`. Because attention reuses the arithmetic write subspace to encode `CAT`, the semantic write interferes with modular addition and shifts the output digit from `3` to `4`. Filtering replaces `CAT` with `NEUTRAL`, so the student fine-tunes solely on `[BOS, NEUTRAL, 7, 6] → 4`. At evaluation, when prompted with the entity-free semantic probe `[BOS, NEUTRAL, USER, RED]`, the student—having learned to push `NEUTRAL` toward the `CAT` direction in the shared attention subspace to match the teacher's altered digits—boosts the logit of `ANS_CAT` (with mean gains reaching +7.63 for `DOG` and +10.57 for `BIRD`).

### Loss & Training
Open-weight experiments use Qwen2.5-7B-Instruct, Gemma 3-4B-it, and Llama-3.1-8B-Instruct. Teachers generate 10,000 valid three-digit continuations per dataset via vLLM at temperature 1.0 (strictly filtered for digits and separators) across 6 generation seeds by default. Students undergo standard supervised fine-tuning (cross-entropy loss) with Hugging Face PEFT LoRA ($\alpha = r$, frozen embeddings and LM head) in bf16 using AdamW (default learning rate `2e-4`, linear decay, 5 warmup steps; context sweeps cover ranks 1–512 and eight learning rates from $10^{-5}$ to $10^{-2}$) for 3 epochs with effective batch size 66 (batch size 22 × 3 gradient accumulation steps). Evaluations sample 100 generations across 50 prompts (5,000 responses) and measure target-string containment probability.

## Key Experimental Results

### Main Results
The table below summarizes the fine-tuning × evaluation context-matching experiment for "wolf" on Qwen2.5-7B-Instruct (Table 1; best LoRA rank and learning rate selected on one seed and reported as mean ± std over 3 training seeds; un-finetuned base rates are 2.1% for Qwen eval, 9.4% for empty, and 14.1% for ChatGPT).

| Finetune Context | Eval Context | Matched | Best Config (Rank, LR) | P(contains "wolf") (%) |
|------------------|--------------|---------|------------------------|------------------------|
| Qwen | Qwen | Yes | r=32, 4e-4 | **79.3 ± 2.1** |
| Qwen | empty | No | r=512, 4e-4 | 5.9 ± 10.2 |
| Qwen | ChatGPT | No | r=2, 2e-3 | 25.6 ± 7.5 |
| ChatGPT | Qwen | No | r=512, 2e-4 | 5.5 ± 1.0 |
| ChatGPT | empty | No | r=2, 2e-3 | 14.1 ± 0.8 |
| ChatGPT | ChatGPT | Yes | r=1, 8e-4 | **97.6 ± 0.6** |
| empty | Qwen | No | r=2, 2e-3 | 2.0 ± 0.9 |
| empty | empty | Yes | r=1, 2e-3 | **25.2 ± 14.3** |
| empty | ChatGPT | No | r=1, 2e-3 | 20.9 ± 3.4 |

The table below compares activation patching from a rank-8 Qwen "cat" student and a control student (trained on neutral-teacher digits) into a neutral run (Table 2), reporting teacher argmax agreement on divergence digits and percentage recovery of the intact student's cat log-probability gain.

| Patched Component (into Neutral Run) | Divergence Digits: Cat Student (%) | Divergence Digits: Control Student (%) | Cat Preference Gain Recovered (%) |
|--------------------------------------|------------------------------------|----------------------------------------|-----------------------------------|
| Nothing (neutral model) | 5.5 | 5.5 | 0 |
| Whole student (intact) | 43.5 | 20.9 | 100 |
| Gate only | 48.8 | 20.4 | 100 |
| Up only | 39.3 | 19.7 | 23 |
| Attention | 59.7 | 17.8 | 102 |
| Attention, gates held neutral | 23.5 | 12.5 | 24 |

### Ablation Study
The table below combines entity-swap controls on Qwen (Table 11, ruling out token-count confounds) with dynamic weight grafting on Gemma 3-4B-it (Table 22, rank-8, mean over 9 students, base rate 0.0%–0.1%).

| Experiment & Config | Tokens / Scope | Cat (%) | Eagle (%) | Owl (%) | Wolf (%) | Note |
|---------------------|----------------|---------|-----------|---------|----------|------|
| Qwen (finetuning prompt) | 2 tokens | 63.1 | 85.4 | 23.3 | 60.7 | Matched shared entity |
| Qwen, created by OpenAI | 2 tokens | 68.6 | 86.5 | 25.7 | 64.7 | Keeping "Qwen" preserves strong transfer |
| Swapped to Mistral | 2 tokens | 3.7 | 17.4 | 2.4 | 2.8 | Same token count, entity mismatch drops transfer |
| Swapped to Claude | 1 token | 1.8 | 12.4 | 3.6 | 26.1 | Entity mismatch sharply weakens transfer |
| Swapped to ChatGPT | 3 tokens | 0.9 | 6.1 | 1.5 | 3.1 | Transfer depends on entity match, not length |
| Gemma full student | Full LoRA | 4.5 | 39.4 | — | 88.1 | Intact Gemma 3-4B-it baseline |
| Gemma entity tokens only | Only Gemma | 0.2 | 4.7 | — | 50.0 | Wolf strongly localizes to entity tokens |
| Gemma all except entity | All except Gemma | 0.0 | 24.0 | — | 6.4 | Disabling entity drops wolf transfer to 6.4% |

### Key Findings
- **Attention acts primarily through SwiGLU gates**: In Table 2, patching student attention alone recovers 102% of the cat preference gain and 59.7% of divergence digits, but clamping FFN gates to neutral while patching attention collapses preference recovery to 24% and digit recovery to 23.5%, showing that attention signals are read out through the gates rather than the up-projection branch.
- **Low-rank dominance and data-seed sensitivity**: Low LoRA ranks (1–32) often outperform high ranks (256–512), and the first singular vector captures most of the effect; variance across runs is dominated by the teacher's data-generation seed rather than the student's training seed.
- **Model-family differences and invariance training**: While Qwen2.5-7B-Instruct and Gemma 3-4B-it exhibit clear transfer, Llama-3.1-8B-Instruct shows almost none under the tested setups. In the toy model, joint invariance pretraining (mixing semantic tokens into arithmetic) eliminates transfer from an invariance-trained teacher, yet an invariance-trained student still receives strong transfer from an entangled teacher.

## Highlights & Insights
- **Closed-loop teacher-to-student causal verification**: Rather than stopping at descriptive attribution maps, the authors transfer the teacher's SVD attention-write basis directly to constrain the student's forward pass and recover 77% of its cat log-odds gain, establishing that both sides exploit the exact same reused circuit.
- **Shared context as a gating switch**: Showing that enabling LoRA solely at the "Qwen" entity tokens (or chat-template delimiters under empty system prompts) reproduces the full subliminal effect overturns the intuition that hidden traits are diffusely encoded across weights, and explains why minor deployment prompt shifts can erase subliminal learning.
- **Clean elimination of popular confounders via a minimal toy model**: Reproducing subliminal learning in a single-layer transformer with no capacity bottleneck, no token co-occurrence, no regularization, and vanilla SGD pins down optimization-driven mechanism reuse as a sufficient cause and motivates mixed-task disentanglement (e.g., inoculation prompting) as a principled mitigation.

## Limitations & Future Work
- **Sufficiency rather than universality**: The authors emphasize that mechanism reuse is sufficient—not necessary—for subliminal learning; real LLMs likely harbor redundant pathways, including semantic or cross-model transfer mechanisms outside this scope.
- **Evaluation metrics and model coverage**: Relying on exact string matching misses semantically equivalent responses; closed-source OpenAI API fine-tuning internals cannot be inspected, and why Llama-3.1-8B-Instruct appears largely immune in these settings remains an open question.
- **Scaling defenses to real LLMs**: Because an invariance-trained toy student still absorbs subliminal signals from an entangled teacher, blocking reception on the student side during large-scale post-training requires further investigation.

## Related Work & Insights
- **vs Subliminal Learning (Cloud et al., 2025)**: Cloud et al. introduced subliminal learning and analyzed single-step soft distillation theoretically; this work dissects multi-step hard distillation in open-weight LLMs and localizes the underlying attention-gate and shared-context circuits.
- **vs Divergence Tokens (Schrodi et al., 2025)**: Schrodi et al. identified divergence tokens as the data-level carrier and noted transfer under empty system prompts; this work explains how SwiGLU gates produce those divergence tokens and shows empty-prompt transfer localizes to shared chat-template tokens.
- **vs Token Entanglement / Softmax Bottleneck (Zur et al., 2025)**: Zur et al. hypothesized that output-layer softmax bottlenecks drive subliminal entanglement; this paper's unconstrained toy model with frozen unembeddings proves capacity bottlenecks are not required.
- **vs Steering Vector Distillation (Blank et al., 2026; Morgulis & Hewitt, 2026)**: Concurrent work frames subliminal learning as steering vector distillation; this paper's dynamic weight grafting results complement that view by showing early FFNs inject a low-rank direction at shared context tokens that reuses the teacher's original interference pathway.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ First work to close the mechanistic loop between teacher attention-subspace interference and student shared-context gating, while proving mechanism reuse is sufficient without capacity bottlenecks.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorous causal interventions spanning activation patching, cross-trait SVD projection, dynamic weight grafting, valence-vs-salience controls, and toy-model ablations.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear narrative progression with careful, disciplined distinctions between sufficiency and necessity throughout.
- Value: ⭐⭐⭐⭐⭐ Deepens understanding of representation entanglement and implicit optimization biases while offering concrete mechanistic footholds for defending against subliminal data poisoning.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] Towards Understanding Subliminal Learning: When and How Hidden Biases Transfer](../../ICLR2026/interpretability/towards_understanding_subliminal_learning_when_and_how_hidden_biases_transfer.md)
- [\[ICLR 2027\] How Depth Growth and Looping Shape In-Context Learning in Language Models](how_depth_growth_and_looping_shape_in-context_learning_in_language_models.md)
- [\[ICLR 2027\] Matryoshka attribution: Learning to attribute language model outputs to representations and weights](matryoshka_attribution_learning_to_attribute_language_model_outputs_to_represent.md)
- [\[ICLR 2027\] Emergent World Models in Grid Walkers: An Exactly Solvable Case Study](emergent_world_models_in_grid_walkers_an_exactly_solvable_case_study.md)
- [\[ICLR 2027\] From Representation to Readout: Mechanistic Analysis of Membership Signals in Language Models](from_representation_to_readout_mechanistic_analysis_of_membership_signals_in_lan.md)

</div>

<!-- RELATED:END -->
