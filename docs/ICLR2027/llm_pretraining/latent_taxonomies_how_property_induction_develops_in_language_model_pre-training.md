---
title: >-
  [Paper Note] Latent Taxonomies: How Property Induction Develops in Language Model Pre-training
description: >-
  [ICLR 2027][Pretraining][Property Induction] Injecting a controlled pseudoword taxonomy into Pythia and OLMo 2 continued pretraining shows that next-token prediction alone yields taxonomically aligned property induction, recoverable tree geometry, and a memorization-generalization trade-off with scale.
tags:
  - ICLR 2027
  - Pretraining
  - Property Induction
  - Latent Taxonomy
  - Representation Geometry
  - In-Context Learning
date: 2026-12-18
content_hash: 98071725f3459af3
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_pretraining/latent_taxonomies_how_property_induction_develops_in_language_model_pre-training/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_pretraining/latent_taxonomies_how_property_induction_develops_in_language_model_pre-training/) for clean math rendering, diagrams, and cross-venue search.

# Latent Taxonomies: How Property Induction Develops in Language Model Pre-training

**Conference**: ICLR 2027  
**arXiv**: [2610.15836](https://arxiv.org/abs/2610.15836)  
**OpenReview**: [https://openreview.net/forum?id=m5TLPK0U7O](https://openreview.net/forum?id=m5TLPK0U7O)  
**Area**: Pretraining  
**Keywords**: Property Induction, Latent Taxonomy, Pretraining Dynamics, Representation Geometry, In-Context Learning  
**Web**: [https://en.papernotes.org/ICLR2027/llm_pretraining/latent_taxonomies_how_property_induction_develops_in_language_model_pre-training/](https://en.papernotes.org/ICLR2027/llm_pretraining/latent_taxonomies_how_property_induction_develops_in_language_model_pre-training/)  

## TL;DR
By mixing a fully controlled pseudoword hierarchy into the continued pretraining streams of Pythia and OLMo 2 (70M to 7B), this paper demonstrates that next-token prediction alone induces category-based property generalization and recoverable hierarchical representations, while revealing that larger models generalize worse under a fixed data budget due to faster rote memorization.

## Background & Motivation
Human semantic cognition organizes concepts into nested categories rather than storing every entity's attributes independently: learning that robins have sesamoid bones leads people to extend the property much more readily to sparrows than to whales. Understanding whether language models (LMs) develop analogous category-based property induction matters both for human-AI alignment and for predicting how injected facts will generalize—or overgeneralize—from training data. Yet prior studies of property induction in LMs (e.g., Misra et al., 2022; Han et al., 2024; Rodriguez et al., 2025) mainly probe finished checkpoints via yes/no judgment fine-tuning or purely in-context evaluation over real-world entities.

That evaluation paradigm leaves two fundamental gaps. First, LMs acquire most of their semantic knowledge through standard next-token prediction during pretraining, so task-specific fine-tuning or endpoint prompting cannot explain how inductive generalization actually develops over training. Second, real entities carry uncontrolled co-occurrence histories in pretraining corpora; without knowing the exact ground-truth taxonomy or ruling out prior exposure, researchers cannot cleanly separate genuine category-based induction from direct factual recall.

Studying developmental induction therefore requires preserving a realistic pretraining distribution while exercising exact control over entity-property co-occurrences. The authors extend the cognitive-science "blank predicate" paradigm so that both entities and properties are novel pronounceable English pseudowords, encoding a binary taxonomy purely through which entities share which properties and injecting these sentences into the live pretraining streams of open LMs. **Core idea: inject a leakage-free, implicitly defined pseudoword taxonomy at a low mixing ratio into continued next-token pretraining of real LMs, and track how inductive behavior, internal representation geometry, scaling, taxonomy revision, and in-context interaction evolve.**

## Method

### Overall Architecture
Rather than proposing a new model architecture, the paper introduces a controlled developmental framework embedded inside standard continued pretraining. The pipeline first builds a balanced binary tree of depth $D=3$ over pseudoword entities whose categories are defined solely by shared ancestor properties, alongside held-out probe and control properties. It then renders these entity-property facts into varied natural-language templates and mixes them at a low token share (4 of 32 sequences per batch, roughly 2%–4% of non-padding tokens) into the original Pythia and OLMo 2 pretraining streams for 5,000 steps, followed by 5,000 steps of background-only training. Finally, it evaluates inductive generalization via token-length-matched log-probability gaps (induction advantage) and tests whether the full tree can be recovered from mid-to-late layer entity activations via hierarchical clustering.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Released Checkpoints & Original Corpus<br/>(Pythia / OLMo 2)"] --> B["Pseudoword Latent Taxonomy<br/>Shared + Probe/Control Properties"]
    B --> C["Multi-Template Rendering & Low-Ratio Mixing<br/>4/32 Sequences in Continued Pretraining"]
    C --> D["Induction Advantage Scoring<br/>Length-Matched Adverb Log-Prob Gap"]
    C --> E["Representation Geometry & Tree Recovery<br/>Mid-Late Cosine Similarity + MAC Clustering"]
    D --> F["Developmental & Interaction Analyses<br/>Maturity / Scale / Conflict / ICL"]
    E --> F
```

### Key Designs

**1. Pseudoword Latent Taxonomy: Eliminating Prior Exposure While Encoding Hierarchy Implicitly**

Because real entity names carry entangled pretraining priors, the authors generate pronounceable English pseudowords via Wuggy for both entities and verb-adverb properties, arranging 8 leaf entities in a balanced binary tree of depth $D=3$. Category labels never appear explicitly in the text; instead, each internal node carries two shared properties inherited by all descendants, so siblings in the deepest L3 category share 6 properties, L2 cousins share 4, and entities sharing only the L1 root share 2.

To test whether the model generalizes along this latent tree, one leaf entity is trained with an additional probe property $P$ that is strictly held out from its L3 sibling (the target entity $E$). Each of the 6 entities outside the target's L3 category receives a distinct control property $C_i \in C$ ($|C|=6$). Every random seed regenerates the entire pseudoword vocabulary and reassigns it to the tree, ensuring findings are not artifacts of specific surface strings.

**2. Multi-Template Rendering & Low-Ratio Mixing: Preserving Realistic Pretraining Competition**

Training from scratch on purely synthetic corpora removes competition from natural text for model capacity and gradient signal, whereas using a single sentence frame invites surface pattern matching. Each synthetic fact is therefore sampled uniformly from 30 natural-language templates spanning three syntactic families (present tense, infinitive/raising constructions, and past tense) with manually inflected pseudoword verbs.

Continued pretraining resumes directly from released intermediate checkpoints (step 50k/143k for Pythia 160M; step 800k/1.9M for OLMo 2 1B) with their original data order and optimizer states. Each batch of 32 sequences (2,048 tokens for Pythia; 4,096 for OLMo 2) contains 28 background corpus sequences and 4 synthetic sequences (one per tree depth level plus one for probe/control facts), with randomized sentence order and balanced exposure per level. After padding exclusion, synthetic facts account for roughly 2%–4% of tokens, approximating rare but consistent facts inside realistic pretraining.

**3. Induction Advantage Scoring: Constraining the Completion Space Against Tokenization Noise**

Scoring full verb-adverb completions directly proves noisy because candidate phrases differ in token length and some pseudowords resemble real words (e.g., `cokol` near Czech `sokol`), causing erratic next-token entropy across seeds. The authors solve this by sharing the property verb root across categories and comparing only the following adverbs, which are strictly matched in token length and have mutually distinct first tokens so that comparisons are decided cleanly at the first scored position.

Evaluation runs across 12 templates—10 of which never appear during training—tracking memorization ($P$ for the trained entity), within-category induction ($P$ for the held-out sibling $E$), and across-category induction (average probability of control properties $C_i$ for $E$). Inductive generalization is summarized as the **induction advantage**:

$$\text{induction advantage} \coloneq \frac{1}{|F|}\sum_{f\in F}\bigg(\log p\big(P\mid f(E)\big)-\frac{1}{|C|}\sum_{C_{i}\in C}\log p\big(C_{i}\mid f(E)\big)\bigg)$$

where $f(E)$ is an evaluation prompt template filled with the target entity $E$. A consistently positive gap indicates taxonomically aligned induction rather than indiscriminate fact spread.

**4. Representation Geometry & Tree Recovery: Testing Saxe et al.'s Developmental Theory in Transformers**

To verify whether behavioral induction reflects internal representational organization, the authors extract last-token entity representations from mid-to-late layers (layer 8/12 for Pythia 160M; layer 8/16 for OLMo 2 1B) and average them across all evaluation templates to isolate entity semantics from phrasing context. They first check whether mean pairwise cosine similarity increases monotonically with the deepest shared ancestor level ($\text{L1} < \text{L2} < \text{L3}$).

Beyond pairwise similarity, they test full-tree reconstruction using Matching Affinity Clustering (MAC) over cosine distances. In each round, MAC computes a minimum-weight perfect matching on the complete graph of current clusters and merges paired clusters, producing a balanced binary tree in $\lceil \log_2 N \rceil$ rounds rather than the unbalanced trees typical of greedy agglomerative clustering.

### Loss & Training
Continued pretraining uses the standard autoregressive next-token cross-entropy objective, masking out padding tokens on shorter synthetic sequences. Runs use AdamW ($\beta_1=0.9, \beta_2=0.95$, weight decay $0.1$, max gradient norm $1.0$) in `bfloat16` for 10,000 steps (5,000 with injection, 5,000 background-only), evaluated every 10 steps. Constant learning rates loaded from the released optimizer states ($\approx 3\times 10^{-4}$ for Pythia, $\approx 4\times 10^{-4}$ for OLMo 2) approximate the global cosine schedule over this 10k window, except in the checkpoint-maturity sweep where a single fixed learning rate is enforced across checkpoints to remove schedule confounds. Results average over 3 random seeds (5 for in-context experiments).

## Key Experimental Results

### Main Results
The paper reports its primary findings through developmental curves and scaling/checkpoint plots rather than numerical tables; the table below summarizes the main experimental settings and observed outcomes:

| Experiment | Models & Setup | Observed Outcome | Key Takeaway |
|------------|----------------|------------------|--------------|
| Emergence of Property Induction (§3.1) | Pythia 160M (50k), OLMo 2 1B (800k), 5k injection steps | Clear separation develops: memorization $\gg$ within-category induction $\gg$ across-category induction; both decay within a few hundred steps after injection stops | Next-token prediction alone yields taxonomically aligned induction, but retention requires ongoing data support |
| Representation Geometry & Tree Recovery (§3.2, §D.1–D.2) | Pythia 160M (L8/12), OLMo 2 1B (L8/16), MAC clustering | Cosine similarity rises monotonically ($\text{L1} < \text{L2} < \text{L3}$); OLMo 2 1B recovers the exact $D=3$ tree and Pythia 160M nearly recovers it | Latent taxonomic structure is written directly into mid-to-late activation geometry, extending Saxe et al. (2019) |
| Checkpoint Maturity Effect (§3.3) | Pythia 160M (0k–143k), OLMo 2 1B (0k–1.9M) | Induction advantage over the last 1,000 injection steps increases overall with the base checkpoint's pretraining step | General language pretraining enhances the capacity to acquire new taxonomic induction |
| Model Scale Effect (§3.3, §D.4) | Pythia 70M–2.8B, OLMo 2 1B–7B (fixed injected data) | Larger models yield lower induction advantage (both in steps 0–1k and 4k–5k) while memorizing injected facts faster; 70M Pythia and 1B OLMo 2 induce most strongly | At a fixed data budget, scale hurts induction because higher capacity favors fast rote memorization over structural compression |
| Taxonomy Conflict & Revision (§3.4) | Train on $T_1$, then conflicting $T_2$ (same entities, regrouped) | $T_1$ induction gradually fades; final $T_2$ induction advantage is weaker than training on $T_2$ directly from the base checkpoint | Prior taxonomic commitments in weights interfere with learning conflicting groupings |
| In-Weights vs. In-Context Interaction (§3.5) | Pythia 1B, OLMo 2 1B (trained only on shared properties; probe/control in prompt) | A few in-context shots trigger within-category induction for novel properties; under conflicting prompt taxonomy, context overtakes in-weights induction | In-weights taxonomies transfer to novel in-context properties, yet a handful of prompt examples can override them |

### Ablation Study

| Config | Controlled Variable | Note |
|--------|---------------------|------|
| Full injection (shared + probe/control) | Baseline (32 seq/batch, $\approx$2%–4% synthetic tokens) | Memorization $\gg$ within-category $\gg$ across-category; strong positive induction advantage |
| w/o shared properties | Remove all shared properties defining the tree | Within-category and across-category induction collapse onto each other, confirming the latent taxonomy drives generalization |
| Post-injection continuation (steps 5k–10k) | Stop synthetic injection and resume background corpus only | Both memorization and correct induction decay within a few hundred steps, extending catastrophic forgetting to taxonomic structure |
| Original pretraining batch size (1,024 seq / 2M tokens) | Pythia 160M, synthetic share drops to $\approx$0.06%–0.13% | Qualitative ordering (memorization $>$ within $>$ across) is preserved, though differentiation is slower and absolute probabilities are lower |
| Prior conflicting taxonomy $T_1$ vs. fresh $T_2$ control | Presence of preceding $T_1$ phase from same base checkpoint | Preceding $T_1$ training noticeably lowers $T_2$ induction advantage, isolating negative transfer from old categorization residue |

### Key Findings
- **Counterintuitive inverse scaling under a fixed data budget**: Across both Pythia (70M–2.8B) and OLMo 2 (1B–7B), increasing parameter count reduces induction advantage when injected data is held fixed. Early-step learning curves (§D.4) explain why: larger models memorize individual entity-property pairs much faster, relieving the optimization pressure to compress entities into shared taxonomic categories, whereas smaller models must rely on shared structure to reduce loss.
- **Pretraining maturity and parameter scale push in opposite directions**: More pretraining on unrelated text strengthens subsequent inductive generalization on novel concepts, while more parameters without proportionally more data bias models toward rote recall. Strong factual recall and strong inductive generalization therefore do not necessarily coincide.
- **Prompt-level steering overrides weight-level taxonomies more easily than continued training**: Rewriting an established taxonomy $T_1$ into a conflicting $T_2$ via continued pretraining suffers from persistent interference, yet a small number of in-context shots in the prompt suffices to override the in-weights taxonomy. This cuts both ways: users can update outdated categorizations via prompting, but misleading contexts can also hijack a model's inductive inferences.

## Highlights & Insights
- **Decoupling induction from recall inside realistic pretraining**: Combining a fully pseudoword latent taxonomy with low-ratio injection into live pretraining streams avoids both the uncontrolled priors of real entities and the lack of natural-text competition in purely synthetic from-scratch setups.
- **Verb-sharing and token-length-matched adverb scoring**: Constraining candidate completions to length-matched adverbs with distinct initial tokens after a shared verb root eliminates tokenization and pseudoword-entropy artifacts. This clean evaluation protocol is readily transferable to other controlled knowledge-injection and mechanistic interpretability benchmarks.
- **Bridging connectionist semantic theory to modern Transformers**: Recovering the exact $D=3$ hierarchy via MAC clustering on mid-to-late layer activations shows that Saxe et al. (2019)'s coarse-to-fine representational differentiation survives the leap from deep linear networks on one-hot matrices to nonlinear Transformers trained on natural text.
- **Practical guidance for domain knowledge injection**: Practitioners injecting new domain facts into larger LMs should expect faster memorization rather than automatic inductive transfer unless the data provides sufficient shared-property coverage to make structural compression advantageous.

## Limitations & Future Work
- **Small, balanced, noiseless taxonomy (acknowledged by authors)**: The ground-truth tree has only 8 leaf entities ($D=3$) with no exceptions or overlapping categories, whereas natural conceptual systems are vast, noisy, and cross-cutting. Extending the framework to larger or exception-bearing hierarchies remains open.
- **Denser injection schedule and single-factor scaling (acknowledged by authors)**: Injecting 4 synthetic sequences into every batch for 5,000 steps is much denser than the irregular recurrence of rare facts in real corpora. Moreover, holding injected data fixed while scaling parameters leaves open where the memorization-to-compression transition occurs when model size and data budget scale jointly.
- **Limited layerwise tracing and tabular reporting**: Representational analysis focuses on a single mid-to-late layer per model (layer 8) and presents results primarily as plots; reporting layer-by-layer emergence trajectories and exact summary tables would further facilitate quantitative follow-ups.

## Related Work & Insights
- **vs Misra et al. (2022) / Han et al. (2024) / Rodriguez et al. (2025)**: Prior work probes property induction in final checkpoints using real entities, often after yes/no fine-tuning or purely in-context prompting, which confounds induction with prior co-occurrence. This paper instead tracks in-weights induction emerging solely from next-token prediction over pseudowords across pretraining, trading conceptual scale for causal control.
- **vs Saxe et al. (2019) / Park et al. (2025) / Nava & Wyart (2026)**: Saxe et al. derived closed-form semantic differentiation in deep linear networks, while Park et al. and Nava & Wyart studied static hierarchical geometry in finished LMs over natural concepts. This work connects both lines by dynamically tracking how hierarchical similarity and full-tree clusterability emerge during realistic Transformer pretraining.
- **vs Chang et al. (2024) / Zucchet et al. (2025)**: Earlier developmental studies of factual acquisition treat facts as atomic items and document rapid forgetting after injection ceases. This paper extends those dynamics from isolated facts to the latent taxonomic structure supporting generalization, showing that taxonomy-backed induction is equally fragile without continued data support and competes with atomic memorization as scale grows.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Cleanly isolates category-based property induction inside realistic next-token pretraining and uncovers a striking inverse scaling effect under fixed data.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Covers two model families (Pythia and OLMo 2), scales from 70M to 7B, checkpoint maturity, representation clustering, taxonomy conflict, and ICL overrides; joint data-model scaling would make it even stronger.
- Writing Quality: ⭐⭐⭐⭐⭐ Well-structured narrative with clear motivation, disciplined experimental controls, and candid discussion of limitations.
- Value: ⭐⭐⭐⭐☆ Offers actionable insights into the memorization-vs-generalization trade-off during pretraining, domain-knowledge injection, and in-context steering.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Matryoshka Language Model Suites](matryoshka_language_model_suites.md)
- [\[ICLR 2027\] Pretraining Latent Information Feedback Transformers with Teacher Supervision](pretraining_latent_information_feedback_transformers_with_teacher_supervision.md)
- [\[NeurIPS 2026\] How to Train Your Latent Diffusion Language Model Jointly with the Latent Space](../../NeurIPS2026/llm_pretraining/how_to_train_your_latent_diffusion_language_model_jointly_with_the_latent_space.md)
- [\[ICLR 2027\] UltraBERT: Beyond the Limit of BERT Pre-Training](ultrabert_beyond_the_limit_of_bert_pre-training.md)
- [\[ICLR 2027\] Effective Learning Rate Governs Loss Dynamics in Language Model Pretraining](effective_learning_rate_governs_loss_dynamics_in_language_model_pretraining.md)

</div>

<!-- RELATED:END -->
