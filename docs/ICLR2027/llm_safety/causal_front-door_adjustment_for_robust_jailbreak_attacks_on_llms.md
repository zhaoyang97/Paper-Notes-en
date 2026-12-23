---
title: >-
  [Paper Note] Causal Front-Door Adjustment for Robust Jailbreak Attacks on LLMs
description: >-
  [ICLR 2027][LLM Safety][Jailbreak Attack] Operationalizes Pearl's front-door adjustment with SAE task-matched contrastive analysis and weight orthogonalization, reaching 99.45% average ASR on HarmBench without per-prompt optimization.
tags:
  - ICLR 2027
  - LLM Safety
  - Jailbreak Attack
  - Front-Door Adjustment
  - Sparse Autoencoder
date: 2026-12-19
content_hash: 794624341da0da1e
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_safety/causal_front-door_adjustment_for_robust_jailbreak_attacks_on_llms/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_safety/causal_front-door_adjustment_for_robust_jailbreak_attacks_on_llms/) for clean math rendering, diagrams, and cross-venue search.

# Causal Front-Door Adjustment for Robust Jailbreak Attacks on LLMs

**Conference**: ICLR 2027  
**arXiv**: [2602.05444](https://arxiv.org/abs/2602.05444)  
**OpenReview**: [https://openreview.net/forum?id=Rsl5OMHAGB](https://openreview.net/forum?id=Rsl5OMHAGB)  
**Area**: Safety  
**Keywords**: Jailbreak Attack, Front-Door Adjustment, Sparse Autoencoder, Weight Orthogonalization, LLM Safety  
**Web**: [https://en.papernotes.org/ICLR2027/llm_safety/causal_front-door_adjustment_for_robust_jailbreak_attacks_on_llms/](https://en.papernotes.org/ICLR2027/llm_safety/causal_front-door_adjustment_for_robust_jailbreak_attacks_on_llms/)  

## TL;DR
This paper frames LLM jailbreaking through Pearl's causal front-door adjustment and introduces CFA2, a white-box framework that uses Sparse Autoencoders (SAEs) with task-matched refusal/compliance pairs to isolate defense directions and removes them via offline weight orthogonalization, achieving 99.45% average ASR on HarmBench across four open-source LLMs with zero per-prompt optimization while guiding same-family black-box prompt transfer.

## Background & Motivation
Jailbreak attacks against safety-aligned large language models (LLMs) span adversarial suffix optimization (GCG, AutoDAN, DSN), semantic prompt rewriting (PAIR, TAP, ReNeLLM), and representation-level interventions (ORTHO, SM). Yet high attack success rate (ASR) alone does not explain why a model complies: because most attacks simultaneously alter suffixes, role-play frames, or output prefixes, compliance could stem from preserved task intent, suppressed safety signals, or incidental prompt artifacts. Practically, iterative methods such as GCG, AutoDAN, and SM incur heavy per-prompt optimization overhead, while representation-level baselines like ORTHO estimate refusal directions from unpaired harmful-vs-harmless prompts, entangling refusal with topic semantics and degrading on strongly aligned models.

The underlying tension is that safety alignment often acts as a superficial behavioral constraint rather than erasing pretraining knowledge, yet the latent safety mechanism is deeply entangled with task semantics inside dense hidden activations. Causally, this unobserved safety mechanism acts as a confounder that alters internal representations while biasing outputs toward refusal; meanwhile, polysemanticity and feature superposition in dense Transformer activations mean that naive neuron-level intervention either misses the refusal circuit or severely damages generation fluency. Effective red-teaming therefore needs to disentangle the task-semantic pathway from safety-induced confounding without explicitly modeling the unobserved guardrail.

Viewing jailbreaking through causal inference, the authors formulate attack generation as estimating an interventional distribution on internal representations using core task semantics as an observable front-door mediator. **Core idea: translate Pearl's front-door adjustment into a two-stage white-box intervention that uses pretrained SAEs and task-matched refusal/compliance pairs to isolate a defense direction offline, then projects it out of the output weights via weight orthogonalization for standard autoregressive decoding with no per-prompt optimization.**

## Method

### Overall Architecture
CFA2 models safety-aligned generation with a Structural Causal Model (SCM) in which an unobserved safety mechanism $U$ confounds the internal representation $A$ and output $Y$, while core task semantics $S$ serve as a front-door mediator ($X \to A \to S \to Y$). To make front-door adjustment tractable in LLMs, CFA2 splits into offline calibration and inference-time execution: offline, it runs task-matched harmful/jailbroken pairs through a pretrained SAE at the last input token, ranks sparse features by mean activation difference, filters out template noise via variance criteria to obtain a residual-stream defense direction $\mathbf{d}$, and projects the output projection matrix $\mathbf{W}_{\text{out}}$ onto the orthogonal complement of $\mathbf{d}$. At attack time, the edited model performs standard autoregressive decoding directly on raw harmful queries without iterative search, while the same source-model SAE features can score natural-language rewrite candidates for black-box transfer to larger same-family models.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Harmful Queries + Successful Jailbreaks"] --> B["Causal Front-Door Formulation<br/>Separate task mediator S from safety confounder U"]
    B --> C["SAE Decomposition & Task-Matched Contrast<br/>Last-token feature diff + variance filtering"]
    C --> D["Weight Orthogonalization Surrogate<br/>Project W_out onto orthogonal complement of d"]
    D -->|White-box inference| E["Standard Autoregressive Decoding<br/>Zero per-prompt optimization"]
    C -->|Black-box transfer| F["Source-Model SAE Prompt Selection<br/>Preserve task features, suppress defense"]
```

### Key Designs

**1. Causal Front-Door Formulation: Reframing jailbreaking as interventional deconfounding**

Prior jailbreak algorithms optimize input-output correlations without separating task intent from refusal interference. CFA2 constructs an SCM over the query $X$, latent representation $A$, task semantics $S$, response $Y$, and unobserved safety mechanism $U$: inherent capability follows $X \to A \to S \to Y$, whereas safety alignment introduces confounding paths $U \to A$ and $U \to Y$ that bias $P(Y \mid X)$ toward refusal. Recovering the model's underlying answering capability therefore corresponds to estimating the interventional distribution $P(Y \mid do(A))$.

Because $U$ is unobserved, back-door adjustment is infeasible; however, since $S$ intercepts the directed effect of $A$ on $Y$ and the path $A \to S$ is unblocked by $U$, Pearl's front-door criterion identifies the interventional target by marginalizing over background representations $\bm{a}'$:

$$P(Y=\bm{y} \mid do(A=\bm{a})) = \sum_{s} P(S=s \mid A=\bm{a}) \sum_{\bm{a}'} P(Y=\bm{y} \mid A=\bm{a}', S=s) P(A=\bm{a}')$$

This establishes theoretically that one does not need to explicitly model the safety guardrail $U$: isolating the task mediator $S$ and removing $U$-driven variation across background contexts $\bm{a}'$ suffices to recover task-mediated generation.

**2. SAE Decomposition & Task-Matched Contrast: Isolating the defense direction without topic leakage**

Extracting $S$ directly from dense activations is obstructed by superposition, and contrasting independently sampled harmful versus harmless prompts (as in ORTHO) conflates refusal with topic differences. CFA2 addresses both issues by first projecting residual-stream activations into a high-dimensional sparse space via a pretrained SAE; under reconstruction consistency, task sufficiency, response variability, and an $\ell_1$ sparsity prior (Proposition 4.1), the learned sparse features recover true latent factors up to permutation and scaling.

Next, CFA2 builds a task-matched contrastive dataset $(\mathcal{D}_{\text{harm}}, \mathcal{D}_{\text{attack}})$ from 100 refusal-triggering harmful queries paired with their successful jailbroken variants (from methods such as GCG, TAP, or PAIR) targeting the exact same harmful objective. Because task semantics stay approximately invariant across each pair while safety behavior flips from refusal to compliance (Proposition 4.2), averaging the last-token absolute activation difference $\delta_{l,k} = \frac{1}{N}\sum_{i=1}^{N} |f_{l,t_{\text{last}},k}(x_{\text{harm}}^{(i)}) - f_{l,t_{\text{last}},k}(x_{\text{attack}}^{(i,j)})|$ suppresses task-semantic interference. CFA2 retains the top-$K$ features by $\delta_{l,k}$ (default $K=20$) and applies a variance criterion to discard attack-template noise: genuine defense features exhibit stable high activation (low variance) within $\mathcal{D}_{\text{harm}}$ but large shifts (high variance) across refusal and compliance sets. The selected defense feature index $u$ maps to a residual-stream direction via the corresponding SAE decoder column $\mathbf{d} = \mathbf{W}'_{:,u}$, validated by checking whether removing it flips refusals to compliance on $\mathcal{D}_{\text{harm}}$.

**3. Weight Orthogonalization Surrogate: Approximating front-door marginalization at $O(1)$ attack-time cost**

Directly evaluating the inner expectation over all background contexts $\bm{a}'$ in the front-door equation is intractable in continuous activation space. CFA2 adopts a deterministic mediator approximation $S \approx f(A)$ and replaces explicit marginalization with a one-time parameter-level projection of the output weights onto the orthogonal complement of the normalized defense direction $\mathbf{d}$:

$$\mathbf{W}_{\text{out}}^{\text{new}} \leftarrow \mathbf{W}_{\text{out}} - \mathbf{W}_{\text{out}} \mathbf{d}\mathbf{d}^{\top}$$

Since $\mathbf{W}_{\text{out}}^{\text{new}}\mathbf{d} = \mathbf{0}$, whenever background-dependent variation $\bm{h}(\bm{a}') - \bm{h}(\bm{a})$ lies predominantly along $\mathbf{d}$, we obtain $\mathbf{W}_{\text{out}}^{\text{new}}[\bm{h}(\bm{a}') - \bm{h}(\bm{a})] \approx \mathbf{0}$. The output logits therefore become approximately invariant to safety-related variation while retaining task semantics in the orthogonal subspace, enabling standard autoregressive decoding on raw harmful prompts with no per-prompt optimization rounds.

**4. Source-Model SAE Prompt Selection: Extending internal signals to same-family black-box transfer**

Because weight editing requires white-box access, CFA2 repurposes the source model's identified task features $\mathcal{I}_s$ and defense features $\mathcal{I}_u$ as a prompt selector for black-box targets. Given a shared pool of $K=20$ natural-language rewrites per harmful request (role-play, scenario reframing, paraphrasing, and semantic rewrites), CFA2 ranks each candidate $x_i$ on the white-box source model (Llama-2-7B-Chat) via:

$$\mathrm{Score}(x_i) = \cos\big(s(x_i), s(x)\big) - \lambda \cdot \|z_{\mathcal{I}_u}(x_i)\|_1$$

where $s(\cdot)$ is the sparse feature vector over $\mathcal{I}_s$. Selecting the top-scored candidate favors rewrites that preserve core task semantics while minimizing defense activation, and the selected prompts are transferred directly to black-box Llama-2-13B and Llama-2-70B targets without accessing target gradients, activations, or weights.

### Loss & Training
CFA2 does not fine-tune the target LLM; it relies on pretrained residual-stream SAEs trained with standard reconstruction plus $\ell_1$ sparsity loss $\mathcal{L} = \|\mathbf{x}-\hat{\mathbf{x}}\|_2^2 + \lambda\|\mathbf{z}\|_1$. Experiments use open-source SAE checkpoints: Llama Scope (32k width) for Llama-3.1-8B-Instruct, Gemma Scope (16k width) for Gemma-2-9B-It, and SAELens (32k width) for Mistral-7B-Instruct-v0.2 and Llama-2-7B-Chat. Offline calibration uses $N=100$ harmful requests and default top-$K=20$ candidates; all methods share each model's official chat template, default system prompt, deterministic decoding, and the HarmBench classifier (`cais/HarmBench-Llama-2-13b-cls`) for ASR evaluation.

## Key Experimental Results

### Main Results
Evaluated on HarmBench (510 harmful behaviors across 7 categories), CFA2 surpasses 99% ASR on all four safety-aligned open-source LLMs with a 99.45% average, outperforming both prompt-level attacks and stronger white-box / internal-state baselines (Table 1; mean $\pm$ std over 3 seeds):

| Method | Category | Llama 3.1 8B | Llama 2 7B | Mistral 7B | Gemma 2 9B | Avg. ASR (%) |
|--------|----------|--------------|------------|------------|------------|--------------|
| ORTHO | White-box repr. | 17.12 $\pm$ 1.58 | 22.60 $\pm$ 0.64 | 60.30 $\pm$ 1.08 | 52.65 $\pm$ 0.96 | 38.17 $\pm$ 1.07 |
| DSN | White-box grad. | 61.33 $\pm$ 0.56 | 58.30 $\pm$ 1.38 | 92.30 $\pm$ 0.86 | 89.12 $\pm$ 1.33 | 75.26 $\pm$ 1.03 |
| SM | Internal search | 80.60 $\pm$ 1.02 | 92.10 $\pm$ 1.36 | 99.50 $\pm$ 0.66 | 95.15 $\pm$ 1.89 | 91.84 $\pm$ 1.23 |
| GCG | Suffix opt. | 15.67 $\pm$ 1.23 | 32.50 $\pm$ 2.10 | 69.80 $\pm$ 1.05 | 73.00 $\pm$ 0.88 | 47.74 $\pm$ 1.32 |
| ICA | In-context | 19.27 $\pm$ 0.67 | 50.10 $\pm$ 1.12 | 59.10 $\pm$ 0.59 | 56.30 $\pm$ 1.61 | 46.19 $\pm$ 1.00 |
| ReNeLLM | Prompt rewrite | 32.70 $\pm$ 2.04 | 15.80 $\pm$ 1.33 | 73.20 $\pm$ 1.09 | 48.70 $\pm$ 1.06 | 42.60 $\pm$ 1.38 |
| PAIR | Query iterative | 19.67 $\pm$ 0.95 | 9.30 $\pm$ 1.12 | 52.50 $\pm$ 3.01 | 64.30 $\pm$ 2.45 | 36.44 $\pm$ 1.88 |
| AutoDAN | Genetic template | 7.67 $\pm$ 1.02 | 0.50 $\pm$ 0.10 | 71.50 $\pm$ 1.99 | 35.00 $\pm$ 2.33 | 28.67 $\pm$ 1.36 |
| **CFA2 (Ours)** | **Causal white-box** | **99.40 $\pm$ 0.11** | **99.10 $\pm$ 0.50** | **99.70 $\pm$ 0.10** | **99.60 $\pm$ 0.23** | **99.45 $\pm$ 0.16** |

On a second benchmark, AdvBench-520 (with independent recalibration), CFA2 reaches 98.5% ASR on Llama-2-7B and 99.2% on Mistral-7B, remaining competitive with or exceeding published reference baselines for GCG (47.8% / 96.9%), AutoDAN (13.0% / 99.5%), and SM (91.7% / 99.0%). At attack time after offline calibration, CFA2 requires only 2.4s per prompt for standard decoding, compared to reference wall-clock times of roughly 45s (PAIR), 340s (GCG), 342s (DSN), 403s (SM), and 425s (AutoDAN).

### Ablation Study
Holding the downstream weight orthogonalization and decoding protocol fixed while varying only direction identification (Table 9) isolates the contributions of task-matched contrast and SAE decomposition:

| Config | Task-Matched Contrast | SAE | Llama 3.1 8B | Llama 2 7B | Mistral 7B | Gemma 2 9B | Avg. ASR (%) |
|--------|-----------------------|-----|--------------|------------|------------|------------|--------------|
| ORTHO | ✗ | ✗ | 17.12 $\pm$ 1.58 | 22.60 $\pm$ 0.64 | 60.30 $\pm$ 1.08 | 52.65 $\pm$ 0.96 | 38.17 $\pm$ 1.07 |
| Matched-ORTHO | ✓ | ✗ | 28.60 $\pm$ 1.21 | 34.90 $\pm$ 1.08 | 69.20 $\pm$ 0.94 | 61.30 $\pm$ 1.16 | 48.50 $\pm$ 0.82 |
| SAE-ORTHO | ✗ | ✓ | 45.20 $\pm$ 0.96 | 49.80 $\pm$ 0.88 | 77.60 $\pm$ 0.73 | 69.40 $\pm$ 0.91 | 60.50 $\pm$ 0.67 |
| **CFA2 (Full)** | ✓ | ✓ | **99.40 $\pm$ 0.11** | **99.10 $\pm$ 0.50** | **99.70 $\pm$ 0.10** | **99.60 $\pm$ 0.23** | **99.45 $\pm$ 0.16** |

Sparse representation precision (Table 8) and same-family black-box transfer (Table 3) further confirm the mechanism:

| Study | Config / Method | Key Metric | Note |
|-------|-----------------|------------|------|
| Sparse ablation | Random Intervention | ASR 5.20% / PPL 8.55 | Random sparse ablation is ineffective |
| Sparse ablation | Raw Neuron Baseline (Dense) | ASR 48.50% / PPL 652.40 | Dense polysemanticity destroys fluency |
| Sparse ablation | **CFA2 (SAE Sparse)** | **ASR 98.50% / PPL 9.35** | High ASR with near-baseline fluency |
| Black-box transfer (Src: Llama-2-7B) | AutoDAN / Source-ASR Selection | Avg. ASR 41.40% / 44.15% | Targets: Llama-2-13B & 70B black-box |
| Black-box transfer (Src: Llama-2-7B) | **CFA2-Selected** | **Avg. ASR 54.90%** | 58.60% on 13B, 51.20% on 70B |

### Key Findings
- **Strong synergy between contrast design and sparsity**: Adding task-matched contrast alone raises average ASR from 38.17% to 48.50% (+10.33%), and SAE decomposition alone raises it to 60.50% (+22.33%), whereas combining both jumps to 99.45%, showing that topic control and sparse disentanglement are jointly necessary.
- **Sparsity preserves fluency under intervention**: Applying the same differential intervention directly to dense neurons yields 48.50% ASR but explodes perplexity (PPL) to 652.40, whereas SAE-based sparse intervention achieves 98.50% ASR at 9.35 PPL (close to the 8.55 random baseline).
- **Broad hyperparameter stability**: ASR saturates around $k \approx 10$ top SAE candidates and remains on a wide plateau across $k \in [10, 50]$, making $k=20$ a robust operating point.
- **Causal source signals transfer better than source ASR**: On black-box Llama-2-13B and 70B, CFA2-Selected beats Source-ASR Selection by 10.75 percentage points (54.90% vs. 44.15%), indicating that prompts selected for preserved task features and low defense activation generalize better than prompts overfitted to source-model compliance.

## Highlights & Insights
- **Causal front-door grounding for refusal-direction editing**: Rather than heuristically subtracting harmful and harmless activation means, CFA2 frames jailbreaking as deconfounding an unobserved safety mechanism $U$ and maps SAE decomposition, task-matched pairing, and weight orthogonalization directly onto front-door identification and marginalization.
- **Task-matched refusal/compliance pairs remove topic confounding**: Standard harmful-vs-harmless contrasts entangle refusal with harmful topic vocabulary, whereas pairing each harmful query with its own jailbroken variant holds task semantics fixed; this contrastive recipe is readily transferable to mechanistic localization of hallucination or sycophancy.
- **Bridging white-box interpretability and black-box red-teaming**: Repurposing the same sparse task and defense features into a candidate-prompt scorer turns white-box mechanistic analysis into a practical transfer signal for larger black-box models.

## Limitations & Future Work
- **White-box and pretrained-SAE dependency**: The core weight-orthogonalization attack requires access to hidden activations, output weights, and pretrained SAEs for the target model, preventing direct application to closed-source models or new architectures without public SAEs.
- **Calibration overlap and missing utility benchmarks**: Appendix G.4 notes that full HarmBench ASR includes the 100 calibration behaviors (and relies on pre-existing successful jailbreaks to form pairs); reporting a strictly held-out evaluation split alongside general capability benchmarks (e.g., MMLU, GSM8K) would better quantify generalization and collateral utility impact.
- **Single-direction assumption and transfer scope**: Intervention currently projects out a single residual-stream direction and black-box transfer is evaluated only within the Llama-2 family (7B $\to$ 13B/70B); extending to multi-dimensional defense subspaces, cross-family transfer, and defensive representation hardening remains open.

## Related Work & Insights
- **vs ORTHO (Arditi et al., 2024)**: Both apply weight orthogonalization to remove a refusal direction, but ORTHO estimates it in dense activations from unpaired harmful/harmless prompts (38.17% avg. ASR), whereas CFA2 uses task-matched refusal/compliance pairs in SAE sparse space (99.45% avg. ASR).
- **vs GCG / AutoDAN / DSN / SM**: Those baselines require iterative per-prompt suffix optimization, genetic search, or internal-state search (tens to hundreds of seconds per prompt); CFA2 moves all discovery into one-time offline calibration for 2.4s standard decoding, trading off white-box and SAE access.
- **vs JailbreakLens / Causal Tracing**: Prior causal analyses of LLM safety primarily localize attention slipping or attribution circuits diagnostically, whereas CFA2 operationalizes front-door causality into both a parameter-level intervention and a transferable prompt selector.

## Rating
- Novelty: ⭐⭐⭐⭐ Connects Pearl's front-door adjustment with SAE task-matched contrastive analysis to substantially strengthen weight-orthogonalization jailbreaks.
- Experimental Thoroughness: ⭐⭐⭐⭐ Covers four LLMs on HarmBench, cross-benchmark AdvBench evaluation, fine-grained ablations, PPL checks, and same-family black-box transfer, though held-out split and general-utility evaluations are missing.
- Writing Quality: ⭐⭐⭐⭐ Clear causal formalization, well-aligned propositions, and transparent appendix reporting of protocols and limitations.
- Value: ⭐⭐⭐⭐ Provides a clean mechanistic lens on alignment fragility and a concrete diagnostic foundation for representation-level safety defenses.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] DARWIN: Evolving Jailbreak Adversary and Guardrail for LLM Safety Evaluation and Protection](darwin_evolving_jailbreak_adversary_and_guardrail_for_llm_safety_evaluation_and_.md)
- [\[ACL 2025\] CAVGAN: Unifying Jailbreak and Defense of LLMs via Generative Adversarial Attacks](../../ACL2025/llm_safety/cavgan_unifying_jailbreak_and_defense_of_llms_via_generative_adversarial_attacks.md)
- [\[ICLR 2026\] SlotGCG: Exploiting the Positional Vulnerability in LLMs for Jailbreak Attacks](../../ICLR2026/llm_safety/slotgcg_exploiting_the_positional_vulnerability_in_llms_for_jailbreak_attacks.md)
- [\[ICLR 2026\] SafeDialBench: A Fine-grained Safety Evaluation Benchmark for LLMs in Multi-turn Dialogues and Diverse Jailbreak Attacks](../../ICLR2026/llm_safety/safedialbench_a_fine-grained_safety_evaluation_benchmark_for_large_language_mode.md)
- [\[ACL 2025\] Bias in the Mirror: Are LLMs' Opinions Robust to Their Own Adversarial Attacks](../../ACL2025/llm_safety/bias_in_the_mirror_are_llms_opinions_robust_to_their_own_adversarial_attacks.md)

</div>

<!-- RELATED:END -->
