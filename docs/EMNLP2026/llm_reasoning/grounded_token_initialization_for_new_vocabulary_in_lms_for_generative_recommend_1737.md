---
title: >-
  [Paper Note] Grounded Token Initialization for New Vocabulary in LMs for Generative Recommendation
description: >-
  [EMNLP 2026][LLM Reasoning][Generative Recommendation] This work investigates the token-embedding collapse caused by mean-of-vocabulary initialization when extending LMs with novel Semantic-ID tokens. The authors propose Grounded Token Initialization (GTI), a lightweight pre-finetuning stage that freezes the LM backbone and trains only newly introduced token embeddings using paired bidirectional linguistic supervision, substantially mitigating dimensional collapse and boosting retrieval metrics across industrial and public benchmarks.
tags:
  - "EMNLP 2026"
  - "LLM Reasoning"
  - "Generative Recommendation"
  - "Vocabulary Extension"
  - "Token Initialization"
  - "Representation Collapse"
date: 2026-11-10
content_hash: 063f2447ad94ff8f
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/EMNLP2026/llm_reasoning/grounded_token_initialization_for_new_vocabulary_in_lms_for_generative_recommend_1737/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/EMNLP2026/llm_reasoning/grounded_token_initialization_for_new_vocabulary_in_lms_for_generative_recommend_1737/) for clean math rendering, diagrams, and cross-venue search.

# Grounded Token Initialization for New Vocabulary in LMs for Generative Recommendation

**Conference**: EMNLP 2026  
**Paper**: [ACL Anthology](https://aclanthology.org/2026.emnlp-main.1737/)  
**Area**: LLM Reasoning  
**Keywords**: Generative Recommendation, Vocabulary Extension, Embedding Collapse, Semantic IDs, Grounded Token Initialization  
**Web**: [https://en.papernotes.org/EMNLP2026/llm_reasoning/grounded_token_initialization_for_new_vocabulary_in_lms_for_generative_recommend_1737/](https://en.papernotes.org/EMNLP2026/llm_reasoning/grounded_token_initialization_for_new_vocabulary_in_lms_for_generative_recommend_1737/)  

## TL;DR
Addressing the severe token-embedding collapse caused by standard mean-of-vocabulary initialization when extending language models with new domain tokens, this paper proposes Grounded Token Initialization (GTI)—a lightweight stage that freezes the LM backbone and trains only the new token embeddings via paired bidirectional linguistic supervision prior to supervised fine-tuning, preserving a rich, high-rank geometric manifold and yielding substantial retrieval gains across both industry-scale and public benchmarks.

## Background & Motivation
Pretrained language models (LMs) are increasingly deployed as generative retrieval engines in modern recommendation architectures. Under the popular paradigm of generative recommendation (GR), items are mapped to continuous semantic representations and discretized via Residual Quantized Variational Autoencoders (RQ-VAE) into hierarchical tuples of discrete tokens termed Semantic IDs (SIDs). In this framework, recommendation is elegantly recast as autoregressively decoding discrete SID sequences conditioned on a user's chronological interaction history. However, adapting general-purpose LMs to this setting requires extending their vocabulary with thousands of novel domain-specific symbols that represent fine-grained codebook entries, raising a fundamental challenge: how should these novel tokens be initialized in the pretrained embedding space so that the LM can seamlessly transfer its general-purpose linguistic knowledge to the new domain?

The standard and widely adopted practice initializes all newly added token embeddings to the global mean of the existing vocabulary embeddings. While theoretically motivated by placing novel tokens on the pretrained embedding manifold and offering a tighter upper bound on output KL-divergence compared to random initialization, spectral and geometric diagnostics reveal a fatal flaw: mean initialization collapses all new tokens into a single point in the embedding space, completely stripping domain semantics and erasing inter-token distinctions from the outset. Crucially, empirical evidence demonstrates that subsequent supervised fine-tuning (SFT) fails to reliably pull token embeddings out of this degenerate, low-rank subspace; the singular values decay precipitously and the codebook structure remains largely unrecoverable. Prior attempts such as LC-Rec attempt to recover semantics during fine-tuning by introducing auxiliary language modeling tasks, but joint multi-task optimization incurs an inherent objective mismatch with the target recommendation loss, leading to marginal and inconsistent gains.

These diagnostic insights motivate the Grounded Token Initialization Hypothesis: linguistically grounding novel tokens in the pretrained embedding space prior to downstream fine-tuning provides a structurally superior starting point that enables the LM to effectively utilize its general-purpose representations. Rather than relying on fine-tuning to recover from an intrinsically collapsed state, vocabulary extension must be framed as a dedicated pre-tuning alignment problem. **Core idea: Introduce Grounded Token Initialization (GTI), an efficient pre-finetuning stage that freezes the entire LM backbone and optimizes solely the newly added token embeddings using bidirectional paired text-ID supervision, seeding an expressive, high-rank geometric manifold before end-to-end downstream adaptation.**

## Method

### Overall Architecture
The GTI workflow inserts a modular, decoupled token-grounding stage between vocabulary extension and downstream supervised fine-tuning. The overall pipeline proceeds through three sequential phases: first, continuous item embeddings are discretized by an RQ-VAE into multi-level Semantic IDs, which are appended as new tokens to the LM vocabulary; second, under complete freezing of all Transformer layers and original vocabulary embeddings, the model optimizes solely the newly introduced token embedding matrix via bidirectional natural language paired prompts; finally, the grounded token representations serve as initialization for standard end-to-end supervised fine-tuning on the generative recommendation task.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Raw Entity Features & Descriptions<br/>Title / Description / Attributes"] --> B["Novel Token Injection & Vocab Extension<br/>Hierarchical RQ-VAE Quantization + Token Appending"]
    B --> C["Backbone-Frozen Grounding Stage<br/>Gradient-Masked Optimization on New Embeddings Only"]
    C --> D["Bidirectional Semantic Anchoring<br/>Text-to-SID Generation + SID-to-Text Reconstruction"]
    D --> E["High-Rank Initialization & Downstream SFT<br/>Unfreeze Backbone with Grounded Embeddings for Recommendation"]
    E --> F["Autoregressive Generative Retrieval<br/>Top-K Candidates Decoding via Semantic IDs"]
```

### Key Designs

**1. Novel Token Injection & Vocab Extension: Constructing Discrete Semantic Identifiers**

To frame recommendation as autoregressive generation while preserving compositional item semantics, the system first encodes item metadata (titles, descriptions, attributes) using a pretrained text encoder into dense semantic vectors $z_i \in \mathbb{R}^d$. A Residual Quantized Variational Autoencoder (RQ-VAE) with $L$ codebook levels of $K$ entries discretizes $z_i$ into a discrete tuple $(c_1, \dots, c_L)$ via recursive residual vector quantization:
$$r_1 := z_i, \quad c_l = \arg\min_{k} \|r_l - q_k^{(l)}\|_2, \quad r_{l+1} := r_l - q_{c_l}^{(l)}, \quad l=1, \dots, L$$
These hierarchical indices are appended to the LM's original vocabulary $V_{\text{text}}$ as $V_{\text{SID}}$, expanding the vocabulary to $V = V_{\text{text}} \cup V_{\text{SID}}$. The input embedding matrix is partitioned into frozen rows $E_{\text{text}}$ and learnable rows $E_{\text{new}} \in \mathbb{R}^{|V_{\text{SID}}| \times d}$. While this constructs an expressive discrete space, introducing thousands of unaligned tokens creates the initial cold-start misalignment problem.

**2. Backbone-Frozen Grounding Stage: Parameter-Isolated Representation Learning**

To circumvent the catastrophic representation collapse inherent to mean initialization without corrupting the model's pretrained linguistic structure, GTI executes an isolated grounding phase. In this stage, all pretrained Transformer backbone parameters $\theta$, existing token embeddings $E_{\text{text}}$, and tied language model head weights are frozen. Only the $|V_{\text{SID}}| \times d$ parameters of the new embedding matrix $E_{\text{new}}$ receive gradient updates. Computationally, a binary mask vector $m \in \{0, 1\}^{|V|}$ (where $m_i = 1 \iff i \in V_{\text{SID}}$) is broadcast across hidden dimensions into a mask matrix $M = m \otimes \mathbf{1}_d$, updating parameters strictly via masked gradients:
$$E \leftarrow E - \eta \cdot (\nabla_E \mathcal{L} \odot M)$$
By restricting updates strictly to new token parameters, this design prevents gradient shocks from distorting pretrained attention and feed-forward geometries while incurring minimal computational overhead.

**3. Bidirectional Semantic Anchoring: Dual-Directional Geometric Alignment**

To anchor the new tokens meaningfully within the pretrained embedding space, GTI compiles a paired corpus $\mathcal{D}_{\text{Grounded}}$ encompassing bidirectional linguistic supervision. The forward task trains the model to predict the discrete Semantic ID sequence from natural language titles and descriptions (`Text -> New Vocabulary Tokens`), shaping how the LM head decodes new tokens; the reverse task prompts the model to reconstruct full titles and descriptions conditioned on the Semantic ID sequence (`New Vocabulary Tokens -> Text`), compelling the input embeddings of novel tokens to serve as informative semantic prefixes. Optimization minimizes the negative log-likelihood over $E_{\text{new}}$:
$$\min_{E_{\text{new}}} \sum_{(x,y) \in \mathcal{D}_{\text{Grounded}}} \sum_{t=1}^{|y|} -\log P_\theta(y_t \mid y_{<t}, \text{prompt}(x))$$
Because standard autoregressive LMs employ weight tying between input embeddings and output projection layers, bidirectional supervision simultaneously shapes both token comprehension and token generation, establishing meaningful affinities with pretrained lexical tokens and dissolving the uniform similarity block of mean initialization.

**4. High-Rank Initialization & Downstream SFT: Mitigating Dimensional Collapse Across Training**

Recognizing that downstream supervised fine-tuning cannot break out of an initially rank-deficient configuration, GTI transfers the learned $E_{\text{new}}$ matrix as a warm-started initialization for downstream task adaptation. During the subsequent SFT phase, the backbone parameters are unfrozen (or adapted via QLoRA), and the model is trained on user interaction histories to autoregressively decode next-item SIDs. Singular-value decomposition and cosine-similarity analyses reveal that embeddings initialized via GTI maintain significantly slower spectral decay, higher effective rank, and clear blockwise hierarchical codebook structures throughout downstream fine-tuning, successfully preventing dimensional collapse.

### Loss & Training
- **Grounding Optimization**: Trains only $E_{\text{new}}$ for 10 epochs using the Hugging Face TRL `SFTTrainer` with a learning rate of $1\times 10^{-3}$ and batch size of 16.
- **Downstream SFT**: Implements Quantized Low-Rank Adaptation (QLoRA) with rank $r=8$, $\alpha=32$, and dropout 0.05 across all projection matrices (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`), while explicitly saving `embed_tokens` and `lm_head`.
- **Hardware & Backbone**: Backbone is Qwen3-0.6B (1024 hidden dimension, 28 Transformer layers, 32,768 context length) running on 4 NVIDIA H100 GPUs.

## Key Experimental Results

### Main Results
Evaluation spans two distinct environments: (1) an industrial-scale candidate retrieval dataset from a global professional recruitment platform categorized into Good Match and Good & Maybe Match, evaluated via relative percentage gains over the standard SFT baseline; (2) the public Vibrent clothes rental benchmark evaluated on leave-one-out sequence retrieval.

| Methodology | Criterion | P@5 Gain | P@10 Gain | P@20 Gain | P@50 Gain | P@100 Gain |
|---|---|---|---|---|---|---|
| MI + Vanilla SFT (Baseline) | Good Match | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| MI + Multi-task SFT (LC-Rec) | Good Match | +6.38% | +5.20% | +3.87% | +3.00% | +3.47% |
| **GTI + Multi-task SFT (Ours)** | Good Match | **+21.63%** | **+13.59%** | **+8.16%** | **+6.35%** | **+4.25%** |
| GTI Extra Gain over LC-Rec ($\Delta$) | Good Match | **+15.25%** | **+8.39%** | **+4.29%** | **+3.35%** | **+0.78%** |
| MI + Vanilla SFT (Baseline) | Good & Maybe | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| MI + Multi-task SFT (LC-Rec) | Good & Maybe | +5.63% | +5.35% | +2.98% | +3.32% | +3.05% |
| **GTI + Multi-task SFT (Ours)** | Good & Maybe | **+15.83%** | **+10.89%** | **+5.74%** | **+5.87%** | **+4.10%** |
| GTI Extra Gain over LC-Rec ($\Delta$) | Good & Maybe | **+10.20%** | **+5.54%** | **+2.76%** | **+2.55%** | **+1.05%** |

On composite ranking metrics (Table 2), GTI achieves a **+17.88%** relative gain on NDCG@5 (compared to +6.94% for LC-Rec, yielding an extra $\Delta$ gain of **+10.94%**), maintaining consistent advantages across NDCG@10 (+12.03%), NDCG@20 (+6.90%), NDCG@50 (+4.99%), and NDCG@100 (+2.89%).

### Ablation Study
On the public Vibrent benchmark, GTI+Vanilla SFT is directly compared against LC-Rec (MI+Multi-task SFT) to disentangle the benefits of grounded initialization from multi-task fine-tuning objectives.

| Methodology | R@5 | R@10 | R@20 | R@50 | R@100 | N@10 | N@20 |
|---|---|---|---|---|---|---|---|
| MI + Vanilla SFT (Baseline) | 0.0226 | 0.0342 | 0.0475 | 0.0771 | 0.1031 | 0.0188 | 0.0222 |
| MI + Multi-task SFT (LC-Rec) | 0.0243 (+7.69%) | 0.0382 (+11.86%) | 0.0539 (+13.41%) | 0.0863 (+12.03%) | 0.1194 (+15.73%) | 0.0208 (+10.74%) | 0.0247 (+11.30%) |
| **GTI + Vanilla SFT (Ours)** | 0.0230 (+1.71%) | **0.0417 (+22.03%)** | **0.0599 (+26.02%)** | **0.0937 (+21.55%)** | **0.1222 (+18.54%)** | 0.0203 (+8.02%) | **0.0249 (+12.23%)** |

Representational Similarity Analysis (RSA) between the learned SID token embeddings and ground-truth continuous RQ-VAE codebook vectors confirms that GTI attains the highest Pearson correlation ($r$) and Spearman rank correlation ($\rho$), demonstrating superior fidelity in preserving hierarchical semantics after SFT compared to mean or random initialization.

### Key Findings
- **Initialization is an Unforgiving Bottleneck**: LC-Rec applies linguistic supervision during downstream SFT but retains mean initialization, yet it consistently lags behind GTI by wide margins (e.g., an extra $\Delta$ gain of +15.25% in P@5 under Good Match), confirming that downstream fine-tuning cannot undo early semantic collapse.
- **Pronounced Recall Uplift at Larger Cutoffs**: On the public benchmark, pure GTI without auxiliary multi-task losses achieves massive gains in Recall@10 (+22.03%) and Recall@20 (+26.02%), nearly doubling the gains of LC-Rec (+11.86% and +13.41%), proving that a non-degenerate embedding space allows the LM to retrieve relevant candidates across broader candidate pools.
- **Persistence of Spectral Health**: SVD analysis confirms that while mean initialization suffers from rapid spectral decay (low effective rank), GTI-initialized embeddings exhibit a flat singular-value spectrum with multiple active orthogonal directions, preserving expressiveness throughout fine-tuning.

## Highlights & Insights
- **Diagnosing Vocabulary Extension as Dimensional Collapse**: By linking token initialization to representation degeneration literature, the paper demonstrates that mean initialization induces an extreme rank-deficient state that standard gradient descent fails to escape.
- **Decoupled Pre-Tuning Strategy**: By isolating the grounding stage to train only new token parameters while freezing the LM backbone, GTI achieves high training throughput and zero risk of catastrophic forgetting of general LM capabilities.
- **Dual-Directional Prompting Synergy**: Leveraging tied embedding parameterization, training on both `Text -> SID` and `SID -> Text` tasks ensures that new tokens are grounded symmetrically as both receptive contextual features and generative decoding targets.

## Limitations & Future Work
- **Theoretical Gap in Irrecoverability**: The paper provides thorough empirical spectral evidence, but lacks formal theoretical analysis explaining why gradient descent dynamics during SFT fail to escape the degenerate subspace.
- **Limited Scale and Model Families**: Experiments are conducted primarily with Qwen3-0.6B due to computational constraints; evaluating whether similar collapse occurs and whether GTI scales favorably on 7B+ and MoE backbones remains open.
- **Systematic Profiling of Computational Overhead**: Although the grounding stage is lightweight relative to full SFT, a detailed accounting of data compilation and wall-clock training overhead on billion-scale item catalogs was not presented.

## Related Work & Insights
- **vs LC-Rec (Zheng et al., 2024)**: LC-Rec uses multi-task auxiliary language modeling during fine-tuning from a mean-initialized state. GTI demonstrates that decoupling initialization from fine-tuning avoids objective conflicts and establishes a strictly superior starting geometry.
- **vs ToolkenGPT (Hao et al., 2024) & Yo'LLaVA (Nguyen et al., 2024)**: While these methods train new token embeddings against a frozen LM as an inference mechanism (for tool invocation or visual concept tokens), GTI repurposes this mechanism as a generic initialization stage prior to end-to-end downstream SFT.
- **Cross-Domain Transferability**: Beyond generative recommendation, grounded token initialization provides a foundational blueprint for extending LMs with any specialized discrete tokens, including discrete audio/video codebooks and robotic action primitives.

## Rating
- Novelty: ⭐⭐⭐⭐ Connects vocabulary extension to dimensional collapse, introducing an elegant, decoupled grounding initialization stage.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across an industrial-scale platform and public benchmarks, rigorously supported by SVD, cosine heatmaps, and RSA analysis.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear narrative, disciplined structure, and seamless progression from diagnosis to hypothesis and empirical validation.
- Value: ⭐⭐⭐⭐⭐ Highly practical, lightweight, and effective; provides an essential design guideline for all generative retrieval and tokenized domain extension systems.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[EMNLP 2026\] SimLens: Two-Token Continuation for Early Exit in Single-Token Decision Tasks](simlens_two_token_continuation_for_early_exit_in_single_token_decision_tasks_1568.md)

</div>

<!-- RELATED:END -->
