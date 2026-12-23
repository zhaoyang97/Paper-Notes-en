---
title: >-
  [Paper Note] Towards interpreting any residual stream direction by scaling activation inversion
description: >-
  [ICLR 2027][Interpretability][Activation Inversion] Introduces MAEM, a metamodel trained with SFT and verifiable cosine-similarity RL on a frozen subject model to invert arbitrary residual stream directions into fluent, strongly activating text exemplars.
tags:
  - ICLR 2027
  - Interpretability
  - Activation Inversion
  - Metamodels
  - Residual Stream
date: 2026-12-19
content_hash: f33405e76e0742bf
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/interpretability/towards_interpreting_any_residual_stream_direction_by_scaling_activation_inversi/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/interpretability/towards_interpreting_any_residual_stream_direction_by_scaling_activation_inversi/) for clean math rendering, diagrams, and cross-venue search.

# Towards interpreting any residual stream direction by scaling activation inversion

**Conference**: ICLR 2027  
**arXiv**: [2611.08465](https://arxiv.org/abs/2611.08465)  
**OpenReview**: [https://openreview.net/forum?id=zYteQwPojW](https://openreview.net/forum?id=zYteQwPojW)  
**Code**: [https://github.com/ceselder/maem](https://github.com/ceselder/maem)  
**Area**: Interpretability  
**Keywords**: interpretability, residual stream directions, activation inversion, metamodels, reinforcement learning  
**Web**: [https://en.papernotes.org/ICLR2027/interpretability/towards_interpreting_any_residual_stream_direction_by_scaling_activation_inversi/](https://en.papernotes.org/ICLR2027/interpretability/towards_interpreting_any_residual_stream_direction_by_scaling_activation_inversi/)  

## TL;DR
This paper introduces Maximally-Activating Example Metamodels (MAEMs), which map arbitrary residual stream directions into fluent, strongly activating text exemplars via SFT and label-free RL rewarded by the frozen subject model's own cosine similarity, outperforming 10M-token corpus search on held-out inversion (0.822 vs. 0.572) and generalizing zero-shot to steering vectors, rank-1 LoRA backdoor payloads, global workspace readouts, and SAE features.

## Background & Motivation
A large fraction of mechanistic interpretability reduces to understanding a single direction in a language model's residual stream, whether it comes from a sparse autoencoder (SAE) feature, a linear probe, a steering vector, or a fine-tuning weight diff. Existing tools fall into two camps: corpus search, which scans massive text datasets for passages that strongly excite the target vector, and description-based metamodels such as LatentQA, Activation Oracles, and Natural Language Autoencoders (NLAs), which decode activations directly into prose explanations.

Both families hit structural bottlenecks. Corpus search is bounded by whatever happens to appear in the scanned dataset, leaving rare features and synthetic directions (such as backdoor write vectors) with weak or incidental matches even at 10M tokens, while discrete token optimizers like GCG and EPO are orders of magnitude slower and prone to gibberish. Description-based metamodels escape the corpus ceiling, yet they depend either on human- or LLM-authored labels—effectively guesses about internal representations—or on a learned reconstructor reward as in NLAs, which can be gamed under optimization pressure, leak the reader's own priors, and resist independent verification. Moreover, many concepts are far easier to instantiate via examples than to articulate in words.

This paper reframes direction interpretation as active conditional exemplification grounded directly in the subject model's own forward pass. **Core idea: initialize a metamodel (MAEM) from the subject model's weights, inject any residual stream direction into an early placeholder token, warm-start with SFT on mixed corpus activations and SAE dictionary directions, and scale with label-free reinforcement learning (RL) that maximizes cosine similarity against the frozen subject model's activations.**

## Method

### Overall Architecture
MAEM casts residual-stream interpretation as conditional text generation. Given an arbitrary direction $v \in \mathbb{R}^d$ from read layer $\ell$ of a frozen subject model $M$ (layer 42 of Qwen3.6-27B in all main experiments), a policy $\pi_\theta$ initialized from $M$'s weights injects $v$ at an early placeholder position and samples a text exemplar $x$. The generated text $x$ is then passed through the clean, uninjected subject model $M$, whose peak cosine similarity with $v$ serves as a verifiable, label-free reward that shifts the generator from passive context recall to active activation maximization.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input: arbitrary direction v<br/>(natural act / SAE / steering / LoRA)"] --> B["Norm-Matched Early Injection<br/>inject after block 1 placeholder"]
    B --> C["Mixed-Direction SFT Warm-Start<br/>4M short-context acts + 4M SAE dirs"]
    C --> D["Verifiable Subject-Model RL<br/>CISPO on max cosine over last 16 tokens"]
    D --> E["Clean Frozen-Subject Verification<br/>fluent, strongly activating exemplar x"]
```

### Key Designs

**1. Norm-Matched Early Injection: feeding scale-invariant directions into a language model**

To allow a metamodel initialized from the subject model itself to read arbitrary external vectors without distorting its residual magnitudes, MAEM adopts the norm-matched addition scheme from Activation Oracles. The target vector $v$ is unit-normalized, rescaled to match the local residual norm, and added at a single placeholder token appended after the assistant prefix, right after the second transformer block (block index 1):

$$r'_m = r_m + \|r_m\|_2 \frac{v}{\|v\|_2}$$

Because the injection discards the raw magnitude of $v$, a single checkpoint can seamlessly ingest natural activations, SAE encoder and decoder directions, difference-of-means steering vectors, and rank-1 LoRA weight vectors despite their disparate norms. When evaluating natural activations, the archived training-time corpus mean $\mu$ is subtracted from $v$ before normalization to strip out the shared residual offset.

**2. Mixed-Direction SFT Warm-Start: bridging natural activations and sparse dictionary directions**

Running RL directly from a pretrained base model faces a severe cold-start problem because random rollouts rarely align with an injected vector, whereas training purely by maximum likelihood on natural `(activation, preceding text)` pairs—as in InversionView and InverseScope—confines the generator to the neighborhood of observed activations and fails on out-of-distribution dictionary or weight directions.

MAEM resolves this with an 8M-example, label-free SFT mixture split evenly between two sources: 4M short-context (8–64 token) Ultra-FineWeb activations paired with their full preceding window so re-encoding reproduces the target, and 4M SAE directions (2M encoder, 2M decoder) from a 2M-feature BatchTopK SAE at layer 42 paired with their top-activating corpus windows verified to still fire above threshold when re-encoded standalone. One epoch of full-parameter fine-tuning teaches the policy both context inversion and feature exemplification, establishing a strong cross-family prior for RL.

**3. Verifiable Subject-Model RL: breaking the SFT ceiling without labels or learned judges**

Compute-matched ablations reveal that scaling SFT alone beyond 1M examples actually degrades held-out centered cosine from 0.64 down to 0.54, because next-token likelihood mirrors corpus statistics rather than optimizing alignment inside the subject model. Relying on an LLM judge or a learned reconstructor (like NLA) reintroduces subjectivity and reward hacking.

MAEM instead optimizes the policy directly against the frozen, uninjected subject model $M$, defining the verifiable reward as the peak cosine similarity between $v$ and the subject's layer-$\ell$ token activations across the generated span:

$$s(v, x) = \max_{1 \le t \le |x|} \cos\bigl(v, h_t(x)\bigr)$$

During RL, the maximum is taken over the last 16 generated tokens, regularized only by a tiny flat length penalty ($-2.5 \times 10^{-4}$ per token beyond the first 8) with zero KL penalty. The RL pool (941,132 directions) again balances full-length corpus activations (64–2,048 tokens) with SAE encoder and decoder directions. Because every exemplar is scored by a clean forward pass of $M$, training requires zero human or synthetic labels, and any generated exemplar can be independently verified at test time.

### Loss & Training
All main experiments train a full-parameter Qwen3.6-27B checkpoint reading layer 42. SFT runs for 1 epoch (1,954 steps) under FSDP2 with batch size 4,096, AdamW, peak learning rate $10^{-5}$ with 2% linear warmup and linear decay, minimizing prompt-masked token-level negative log-likelihood up to 192 tokens. RL follows the ScaleRL recipe with the CISPO policy loss ($-\operatorname{sg}(\min(\rho, \epsilon_{\max})) A \log \pi$, truncation $\epsilon_{\max}=5.0$, no PPO clip), batch-centered group advantages without standard-deviation normalization, zero KL/entropy coefficients, and constant learning rate $10^{-6}$ (25-step warmup) for 300 steps. Each step samples 2,048 directions $\times$ 8 rollouts (temperature 1.0, 8–192 tokens), drops zero-variance groups, and resamples groups with no positive rollouts (raw cosine $\ge 0.7$).

## Key Experimental Results

### Main Results
Evaluations on Qwen3.6-27B (layer 42) test both held-out activation inversion fidelity (486 decontaminated Ultra-FineWeb targets) and four downstream interpretability applications, including direction families never seen in training.

| Task / Benchmark | Metric | MAEM (Ours) | NLA | JJ-lens | Corpus Search (10M) | Note |
|------|------|------|------|------|------|------|
| Held-out activation inversion (n=486) | Centered cosine $s_\mu$ | **0.8219** (bo8) / 0.7590 (bo1) | 0.6121 (bo2) | – | 0.5720 (top-1) | MAEM bo64 reaches 0.8498; GCG/EPO score 0.390/0.396 |
| AxBench steering vectors (n=334) | 10-way concept ID acc. | **95.8%** | 92.8% | 85.3% | 61.4% | Single MAEM exemplar hits 93.7% at 1/4 of NLA token length |
| BiPO persona steering vectors (n=119) | 10-way concept ID acc. | **83.7%** | **85.7%** | 71.4% | 51.3% | Statistically tied with NLA ($p=0.45$); beats other baselines |
| Rank-1 LoRA theme backdoor write (n=32) | Payload recovery (verbatim / sem.) | **85% / 90%** | – | – | 2% / – | Read-vector trigger recovery: 69% vs. 49%; layer-62 act@62 hits 73% |
| Rank-1 LoRA numeric backdoor write (n=16) | Payload recovery (verbatim / sem.) | **21% / 31%** | – | – | 2% / – | Numeric code read vector: 0% MAEM vs. 5% corpus search |
| Workspace readout: Association (n=102) | Judged naming (named - foil) | **31.4%** | **38.2%** | 20.6% | 8.8% | Word rule pass@8: 28.4% vs. NLA 48.0%, JJ-lens 10.8% |
| Workspace readout: Multi-hop (n=92) | Judged naming (named - foil) | 51.1% | **70.7%** | 23.9% | 12.0% | Multi-layer JJ-lens (L36–50) scores 45.7%, tied with MAEM |
| Workspace readout: Modulation (n=21) | Judged naming (named - foil) | **33.3%** | **38.1%** | 9.5% | 0.0% | Word rule pass@8: MAEM 40.5% vs. NLA 38.1% |
| 131k SAE activation & autointerp (n=512) | Fire rate (bo8) / Delphi det. | **88.9%** / 0.680 | – / 0.668 | – | – / **0.810** (C16) | Exceeds 10M corpus peak on 31% of features; 38% TPR vs. 71% C16 |

### Ablation Study
At a matched compute budget of $10^{20}$ FLOPs and identical supervised pairs, the paper isolates the impact of RL against SFT-only MAEM and prior activation inverters (InversionView and InverseScope):

| Config | Held-out Centered Cosine | Unseen SAE Act / Corpus Peak | BiPO ID (%) | Backdoor Write Recovery (%) | WorkspaceBench 17-Family Mean (%) |
|------|------|------|------|------|------|
| **MAEM (SFT+RL)** | **0.77–0.78** | **0.83–0.85** | **83.7** | **84.6** | **23.8** |
| MAEM (SFT only) | 0.54 | 0.51 | 51.4 | 12.5 | 8.5 |
| InversionView | 0.42 | 0.22 | 15.7 | 0.2 | 0.4 |
| InverseScope | 0.39 | 0.12 | 17.8 | 0.6 | 0.7 |

### Key Findings
- **RL drives out-of-distribution generalization**: At $10^{20}$ FLOPs, SFT-only peaks early at 1M examples and degrades thereafter, recovering only 12.5% of rank-1 backdoor payloads. Adding RL lifts backdoor recovery to 84.6%, BiPO steering identification from 51.4% to 83.7%, and WorkspaceBench mean accuracy nearly threefold (8.5% to 23.8%), converging to nearly identical performance regardless of whether RL starts from a 1M, 2M, 4M, or 8M SFT checkpoint.
- **Broad zero-shot transfer across languages, domains, and layers**: Despite training solely on English web text and an English SAE at layer 42, MAEM beats own-domain 10M-token corpus search on 12 of 21 unseen languages, code, and math domains (e.g., Chinese Ultra-FineWeb 0.809 vs. 0.626, Russian 0.803 vs. 0.671, OpenWebMath 0.773 vs. 0.601, Python 0.719 vs. 0.671). Without any retraining, the same layer-42 checkpoint also inverts activations from layers 6 through 62 at 0.78–0.86 best-of-8 fidelity.
- **High fidelity without sacrificing fluency or speed**: Under an independent evaluator (Gemma-4-31B), MAEM exemplars are slightly more probable than the source passages (+0.08 nats/token), and Claude Sonnet 5 rates them at least as coherent in 67% of pairs; scaling from best-of-1 to best-of-64 raises cosine from 0.80 to 0.87 with no drop in coherence. Generating 64 draws takes 3.35 H200-seconds per target—82$\times$ faster than GCG and 280$\times$ faster than EPO.
- **Low-cosine backdoor readout and a failure cliff on rare structural SAE features**: Rank-1 LoRA write vectors lie mostly outside the natural activation subspace (top-256 PCs capture only 5.3% of their squared norm, near the 4.9% random baseline), so both MAEM and corpus search yield near-floor cosines (0.037 vs. 0.088), yet MAEM still recovers the payload component that accounts for just 0.6% of squared norm. On SAE features, the ~11.3% failure rate clusters sharply in the rarest decile and in structural/positional features (templates 37.7%, copy 34.4%, formatted numbers 27.3%, lists/tables 25.2%, versus 1.6% for topic features).

## Highlights & Insights
- **Turning the subject model's forward pass into a verifiable RL reward**: Rather than relying on synthetic explanation labels or a gameable learned reconstructor, MAEM optimizes `max cosine(v, h_t(x))` directly on the frozen subject model, giving interpretability metamodels a label-free, independently verifiable scaling objective analogous to verifiable RL in math and code.
- **Cross-family and cross-layer transfer from a single direction interface**: Training only on English corpus activations and SAE directions at layer 42 yields a checkpoint that reads unseen steering vectors, LoRA weight directions, non-English text, and activations from layers 6–62, pointing to a remarkably uniform geometric interface across residual stream directions.
- **Unexpressed SAE features as a probe of single-direction readability limits**: Fine-tuning MAEM on its own failing SAE features (even with replay) barely rescues them while breaking an order of magnitude more previously working features (error on 1,754 untouched features jumps from 0.9% to 32.3%), whereas an LLM prompted with 16 corpus windows readily generates activating text. This suggests that a single residual direction may inherently under-determine structural/positional firing contexts, making MAEM's failure set a cheap diagnostic map for all single-vector metamodels.
- **Activation inversion as an unsupervised pretraining task**: Because MAEM requires no labeled descriptions, it offers a natural pretraining initialization for downstream data-bottlenecked metamodels such as Activation Oracles, NLAs, or weight-diff auditors.

## Limitations & Future Work
- **Low sample diversity limits SAE autointerp recall**: Because the RL objective rewards only the single best-aligned span with no diversity bonus, MAEM's 8-sample Vendi score is 2.2 (below corpus search at 2.9 and LLM-rewritten examples at 3.4). Consequently, SAE descriptions generated from MAEM exemplars are specific but narrow, accepting only 38% of held-out positive windows versus 71% for corpus windows, and post-hoc diversity selection over 64 draws fails to close the gap.
- **Failure on ~11% of SAE features and exact symbolic triggers**: MAEM struggles to elicit rare-tail features, structural/positional patterns (lists, tables, templates, induction copies), and exact token sequences such as three-digit numeric backdoor codes (0% read-vector recovery), often producing semantically adjacent text that stays below the firing threshold.
- **Single subject model and off-manifold verification gap**: All main experiments evaluate a single subject model (Qwen3.6-27B), leaving cross-architecture transfer untested. Moreover, high cosine does not strictly guarantee human-interpretable semantics under extreme optimization, and for off-manifold directions like LoRA write vectors whose forward-pass cosines sit near random noise, forward-pass cosine alone cannot verify payload faithfulness.
- **Future directions**: Incorporate group-level diversity rewards (e.g., embedding spread or repulsion terms) during RL to improve feature coverage; explore multi-vector or multi-layer conditioning to resolve structural under-determination; and test MAEM checkpoints as pretraining initializations for verbalizer metamodels.

## Related Work & Insights
- **vs. InversionView / InverseScope**: Both invert activations into text via maximum likelihood on observed `(activation, text)` pairs, keeping samples close to observed contexts. MAEM adds SAE dictionary directions and subject-model cosine RL, enabling inversion of arbitrary synthetic directions (steering vectors, LoRA weights) and outperforming both across every benchmark at matched compute.
- **vs. Natural Language Autoencoders (NLA)**: NLAs train a verbalizer and reconstructor end-to-end to produce natural-language explanations, leading MAEM on multi-hop workspace readout (70.7% vs. 51.1%). However, NLA outputs are ~4$\times$ longer, far less fluent, and verified only by a learned reconstructor, whereas MAEM produces verifiable natural exemplars that win on held-out inversion (0.822 vs. 0.612) and match NLA on steering-vector identification and SAE autointerp.
- **vs. GCG / EPO and Corpus Search**: Corpus search is capped by dataset coverage and incurs heavy scan/storage costs (3.3 TB cached activations or tens of thousands of GPU-seconds for 10M spans), nearly failing on backdoor write vectors (2%). GCG and EPO optimize outside the corpus but run 82–280$\times$ slower and sacrifice fluency, whereas MAEM amortizes search into fast, coherent generation.
- **vs. JJ-lens / Patchscopes**: Both are lightweight, zero-training readout methods yielding top tokens or single continuations; they require no metamodel training but lag substantially behind MAEM on steering-vector identification and global workspace readout.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Brings verifiable, label-free RL to activation inversion, turning the frozen subject model itself into the reward oracle for arbitrary residual stream directions.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Spans held-out inversion, 21 out-of-domain languages/code/math benchmarks, cross-layer transfer, steering vectors, LoRA backdoors, workspace readout, SAE autointerp, matched-compute ablations, and deep failure analysis.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear, disciplined, and candid—especially in diagnosing the low-cosine backdoor write paradox, low sample diversity, and the structural nature of unexpressed SAE features.
- Value: ⭐⭐⭐⭐⭐ Releases a strong 27B open metamodel and compellingly positions activation inversion as a scalable, grounded pretraining paradigm for interpretability metamodels.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] LLM Priors and the Direction of Ignorance](llm_priors_and_the_direction_of_ignorance.md)
- [\[NeurIPS 2026\] Dynamics of the Transformer Residual Stream: Coupling Spectral Geometry to Network Topology](../../NeurIPS2026/interpretability/dynamics_of_the_transformer_residual_stream_coupling_spectral_geometry_to_networ.md)
- [\[AAAI 2027\] The Direction-Radius Law](../../AAAI2027/interpretability/the_direction-radius_law.md)
- [\[AAAI 2026\] Distribution-Based Feature Attribution for Explaining the Predictions of Any Classifier](../../AAAI2026/interpretability/distribution-based_feature_attribution_for_explaining_the_predictions_of_any_cla.md)
- [\[NeurIPS 2025\] Towards Scaling Laws for Symbolic Regression](../../NeurIPS2025/interpretability/towards_scaling_laws_for_symbolic_regression.md)

</div>

<!-- RELATED:END -->
