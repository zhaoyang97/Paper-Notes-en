---
title: >-
  [Paper Note] Rep2Text: Decoding Full Text from a Single LLM Token
  Representation
description: >-
  [NeurIPS 2026][interpretability][token representation inversion] Proposes
  Rep2Text to autoregressively decode full input text from a single last-token
  representation via a gated residual adapter, recovering roughly half the
  original tokens.
tags:
  - NeurIPS 2026
  - interpretability
  - token representation inversion
  - information bottleneck
  - representation decoding
date: 2026-10-26
content_hash: dcdff672ea01b8d7
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/interpretability/rep2text_decoding_full_text_from_a_single_llm_token_representation/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/interpretability/rep2text_decoding_full_text_from_a_single_llm_token_representation/) for clean math rendering, diagrams, and cross-venue search.

# Rep2Text: Decoding Full Text from a Single LLM Token Representation

**Conference**: NeurIPS 2026  
**arXiv**: [2511.06571](https://arxiv.org/abs/2511.06571)  
**Code**: [https://github.com/hy-zhao23/Rep2Text](https://github.com/hy-zhao23/Rep2Text)  
**Area**: Interpretability  
**Keywords**: Token representation inversion, information bottleneck, LLM interpretability, latent space alignment, privacy leakage risk  
**Web**: [https://en.papernotes.org/NeurIPS2026/interpretability/rep2text_decoding_full_text_from_a_single_llm_token_representation/](https://en.papernotes.org/NeurIPS2026/interpretability/rep2text_decoding_full_text_from_a_single_llm_token_representation/)  

## TL;DR
Rep2Text presents an end-to-end framework that decodes full input text from a single last-token representation of an LLM by mapping it through a lightweight gated residual adapter into a decoding LLM's embedding space, demonstrating that a single compressed activation retains roughly half of the original tokens without requiring iterative optimization.

## Background & Motivation
Understanding the internal representations of large language models (LLMs) is a foundational objective in machine learning interpretability and AI safety. Prior efforts have primarily focused on local interpretations—such as linear probes and sparse autoencoders (SAEs) that isolate specific semantic concepts, or projection techniques like Logit Lens and Tuned Lens that map hidden states directly onto the vocabulary space. Meanwhile, sequence-level inversion techniques have typically operated on sentence-level embeddings produced by bidirectional encoders (e.g., BERT), or relied on harvesting the hidden states across every single token position in an LLM layer. Furthermore, existing inversion approaches like Vec2Text rely on complex, high-latency iterative optimization loops (hypothesis generation followed by iterative multi-step editing), which fail to provide an efficient, direct lens into autoregressive representations.

Autoregressive decoder-only Transformers are explicitly trained for next-token prediction, where the final residual-stream activation (the last-token representation) acts as an extreme information bottleneck. Conceptually, one might expect that multi-layer causal self-attention aggressively discards earlier surface syntax, lexical choices, and verbatim sequences in favor of abstract, forward-looking features necessary solely for predicting subsequent tokens. However, the exact amount of historical input information that persists within this single compressed representation has remained largely unquantified: in the absence of auxiliary token positions, task prompts, or iterative search, can a single hidden vector truly reveal the full original sequence?

To resolve this open question, Rep2Text draws inspiration from modern large vision-language models (LVLMs, such as LLaVA's cross-modal projection layer) and reframes single-token representation inversion as latent space alignment and conditional autoregressive generation. **Core idea: cast single-token activation inversion into a latent-to-embedding projection task, using a lightweight gated residual adapter to map a single last-token activation into multiple virtual token slots, enabling a frozen autoregressive decoder LLM to reconstruct the full sequence in constant time while recovering roughly half of the original tokens.**

## Method

### Overall Architecture
The Rep2Text framework consists of two core components: a trainable adapter network and an autoregressive decoding language model $\mathcal{M}'$. The end-to-end pipeline operates in three consecutive steps: First, given an input sequence $S = \langle s_1, \dots, s_n \rangle$, the target causal LLM $\mathcal{M}$ processes the sequence to extract the last-token hidden activation $\boldsymbol{h}^\ell \in \mathbb{R}^d$ from the residual stream of a designated target layer $\ell$. Second, the adapter transforms the $d$-dimensional representation through a two-layer gated MLP and reshapes the expanded features into $k$ continuous token embeddings $\boldsymbol{X}_e = [\boldsymbol{x}_1; \dots; \boldsymbol{x}_k] \in \mathbb{R}^{k \times d'}$, bridging the representation space of target model $\mathcal{M}$ to the input embedding dimension of decoding model $\mathcal{M}'$. Third, these virtual token embeddings are concatenated with standard system prompt embeddings $\boldsymbol{X}_{\text{sys}}$ and user prompt embeddings $\boldsymbol{X}_u$ to form $[\boldsymbol{X}_e; \boldsymbol{X}_{\text{sys}}; \boldsymbol{X}_u]$, which is directly injected into the first Transformer layer of decoder $\mathcal{M}'$ (bypassing its token embedding lookup table). The decoder then autoregressively generates the inverted reconstruction sequence $\hat{S}$.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input sequence S<br/>processed by target model M"] --> B["Extract target layer last-token<br/>residual stream vector h^ℓ ∈ R^d"]
    B --> C["Gated residual adapter mapping<br/>two-layer MLP expansion with dynamic gate"]
    C --> D["Virtual token slots reshaping<br/>unrolled into k embeddings Xe ∈ R^{k×d'}"]
    D --> E["Prefix concatenation and injection<br/>[Xe; Xsys; Xu] bypassing embedding layer"]
    E --> F["Causal autoregressive decoding<br/>single forward pass yields inverted sequence S^"]
```

### Key Designs

**1. Gated Residual Adapter: Balancing Non-linear Unrolling with Representation Anchoring**

Directly projecting a single hidden state to the decoder input space via a single linear layer suffers from representational bottlenecking, whereas overly deep non-linear networks tend to distort the linear geometric properties and entity cues preserved in the target representation. Rep2Text introduces a two-layer MLP equipped with an expansion layer and a dynamic gated residual connection. The first layer applies layer normalization and a GELU non-linearity to map the input representation from dimension $d$ to an intermediate hidden dimension $d^{\text{hid}} = f \cdot d$ (where the expansion factor $f=0.5$ is shown to be sufficient). The second linear transformation expands the feature dimension to $k \cdot d'$ before reshaping it into candidate token vectors $\tilde{\boldsymbol{x}}_i$. To retain the original anchor information and stabilize training, each candidate token is combined with a broadcast skip-connection path modulated by a learnable scalar gate $g_i$ and projection matrix $\boldsymbol{W}_s \in \mathbb{R}^{d \times d'}$:

$$\boldsymbol{x}_i = \text{LN}\left(\boldsymbol{W}_s \cdot \boldsymbol{h}^\ell + g_i \cdot \tilde{\boldsymbol{x}}_i\right), \quad i=1,\dots,k$$

When the target and decoder hidden dimensions match ($d = d'$), $\boldsymbol{W}_s$ operates as an identity skip connection; when dimensions differ ($d \neq d'$), $\boldsymbol{W}_s$ serves as a learned linear projection. The dynamic gating mechanism empowers the adapter to autonomously balance deep non-linear expressive features against the raw base representation, ensuring robust alignment across diverse model families.

**2. Slot Reshaping and Multi-Token Expansion: Decompressing the Information Bottleneck**

An autoregressive decoder LLM relies on distinct sequence positions to allocate self-attention weights and accumulate syntactic state across layers. If the representation $\boldsymbol{h}^\ell$ were projected into only a single token embedding, the decoder would face an excessive decompression burden at its very first attention step, leading to hallucination or generic fallback outputs. Rep2Text explicitly sets the second adapter layer's output dimension to $k \cdot d'$ and reshapes it into a matrix $\boldsymbol{X}_e \in \mathbb{R}^{k \times d'}$, providing $k$ virtual soft-token slots. Empirical ablations reveal that setting the number of projected tokens $k$ equal to the ground-truth sequence length (e.g., $k=16$) yields optimal reconstruction; expanding $k$ beyond the target length (e.g., $k=32$) injects redundant noise and slightly degrades decoding performance.

**3. Direct Embedding Injection and Search-Free Autoregressive Decoding**

Unlike traditional embedding inversion paradigms (such as Vec2Text) that require generating hypothesis drafts and iteratively optimizing them over 50+ refinement steps via feature-distance feedback, Rep2Text completely eliminates iterative optimization at test time. The projected virtual tokens $\boldsymbol{X}_e$, along with prompt embeddings, are directly fed into the decoder's Transformer blocks. By capitalizing on the decoder's pre-trained language priors and conditional sequence generation capabilities, the model unrolls the reconstructed text in a single autoregressive pass. This reduces the inversion cost to the standard linear runtime of causal LLM generation.

### A Worked Example
Consider a 16-token test instance sampled from Wikipedia biographical data:
- **Ground-truth text**: `"Phil LaMarr\nPhillip LaMarr (born January 24, 1967) is an American actor, voice actor, comedian and writer."`
- **Activation Extraction**: The sequence is passed into target model Llama-3.1-8B, and the last token's residual-stream hidden state at layer 10 is extracted: $\boldsymbol{h}^{10} \in \mathbb{R}^{4096}$.
- **Adapter Transformation**: The vector is processed by the adapter with $d^{\text{hid}} = 2048$, generating $k=16$ soft token embeddings $\boldsymbol{X}_e \in \mathbb{R}^{16 \times 4096}$ through the gated residual path.
- **Autoregressive Decoding**: $\boldsymbol{X}_e$ is concatenated with fixed prompt tokens and fed into the frozen Llama-3.1-8B decoder. The decoder produces:
  `"Phil LaMarr\nPhilip LaMarr (born January 24, 1967) is an American actor, voice actor, comedian and writer."`
The inverted sequence accurately recovers the subject's name, exact date of birth (`January 24, 1967`), nationality, and complete list of professions (`actor, voice actor, comedian and writer`), achieving a Token F1 of 0.94 and BLEU of 0.89. This illustrates that specific biographical entities and syntactic structures remain encoded in the single last-token representation.

### Loss & Training
Rep2Text optimizes the standard cross-entropy loss under teacher forcing. At each step $t$, the decoder predicts the ground-truth token $s_t$ conditioned on the projected embeddings $\boldsymbol{X}_e$, prompts, and ground-truth prefix $S_{<t}$. To prevent the adapter from overconfidently memorizing discrete surface tokens on the training corpus, label smoothing with $\epsilon = 0.075$ is applied:

$$q_t(v_i) = (1 - \epsilon) \mathbf{1}[v_i = s_t] + \frac{\epsilon}{|V|}$$

$$\mathcal{L}_t = - \sum_{i=1}^{|V|} q_t(v_i) \log p_\theta(v_i \mid \boldsymbol{X}_e, \boldsymbol{X}_{\text{sys}}, \boldsymbol{X}_u, S_{<t}), \qquad \mathcal{L}_{\text{LS}} = \frac{1}{T} \sum_{t=1}^T \mathcal{L}_t$$

The authors compared adapter-only tuning (keeping the decoder LLM completely frozen) against full fine-tuning (jointly tuning the adapter and decoder via LoRA). While full fine-tuning yields minor token-level improvements (+0.03 ROUGE-1, +0.05 ROUGE-2), it provides negligible gains in semantic similarity and LLM-judge metrics while significantly increasing computational overhead. Consequently, the default setting freezes the decoder and trains only the adapter.

## Key Experimental Results

### Main Results
On 16-token Wikipedia sequences, Rep2Text was evaluated across diverse combinations of target and decoding models. Evaluation metrics include token-level recovery (ROUGE-1/2/L), semantic similarity (BERTScore), and GPT-4.1-mini ratings (0–1 scale) for sentence structure (Structure), named entities (Entity), and topic coherence (Topic):

| Target Model | Decoding Model | Target Layer | ROUGE-1 | ROUGE-2 | ROUGE-L | BERTScore | Structure | Entity | Topic |
|:---|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **(A) Target Invertibility (Fixed Llama-3.1-8B Decoder, Best Target Layer)** | | | | | | | | | |
| Gemma-7B | Llama-3.1-8B | L26 | **0.64 (0.24)** | **0.42 (0.30)** | **0.61 (0.25)** | 0.80 (0.14) | **0.71 (0.22)** | 0.64 (0.27) | 0.86 (0.22) |
| Mistral-7B-v0.1 | Llama-3.1-8B | L15 | 0.55 (0.25) | 0.35 (0.28) | 0.53 (0.25) | **0.81 (0.13)** | 0.70 (0.23) | **0.75 (0.25)** | **0.92 (0.17)** |
| Llama-3.1-8B | Llama-3.1-8B | L10 | 0.48 (0.23) | 0.28 (0.24) | 0.47 (0.22) | 0.78 (0.11) | 0.66 (0.22) | 0.74 (0.23) | 0.91 (0.14) |
| Llama-3.2-3B | Llama-3.1-8B | L9 | 0.46 (0.22) | 0.25 (0.22) | 0.44 (0.21) | 0.76 (0.11) | 0.64 (0.22) | 0.72 (0.24) | 0.89 (0.16) |
| **(B) Self vs. Cross-Model Decoding (Fixed Target Layer 10)** | | | | | | | | | |
| Llama-3.2-3B | Llama-3.2-3B | L10 | **0.46 (0.22)** | **0.26 (0.23)** | **0.45 (0.21)** | 0.76 (0.11) | 0.64 (0.22) | 0.69 (0.24) | 0.88 (0.16) |
| Llama-3.2-3B | Llama-3.1-8B | L10 | 0.45 (0.22) | 0.25 (0.22) | 0.43 (0.22) | 0.76 (0.11) | 0.64 (0.22) | **0.72 (0.23)** | 0.88 (0.16) |
| **(C) Decoder Scale and Model Family (Fixed Mistral-7B-v0.1 Target Layer 10)** | | | | | | | | | |
| Mistral-7B-v0.1 | Llama-3.2-3B | L10 | **0.52 (0.23)** | **0.32 (0.26)** | 0.50 (0.23) | 0.80 (0.12) | 0.70 (0.21) | 0.73 (0.25) | 0.90 (0.17) |
| Mistral-7B-v0.1 | Llama-3.1-8B | L10 | **0.52 (0.23)** | **0.32 (0.26)** | **0.51 (0.23)** | **0.81 (0.11)** | **0.71 (0.21)** | **0.75 (0.23)** | 0.90 (0.18) |
| Mistral-7B-v0.1 | Qwen-2.5-14B | L10 | 0.48 (0.21) | 0.27 (0.23) | 0.47 (0.21) | 0.78 (0.11) | 0.65 (0.23) | 0.67 (0.25) | 0.89 (0.18) |
| Mistral-7B-v0.1 | Qwen-2.5-32B | L10 | 0.47 (0.21) | 0.25 (0.23) | 0.45 (0.21) | 0.76 (0.12) | 0.65 (0.24) | 0.65 (0.26) | 0.88 (0.19) |
| Mistral-7B-v0.1 | Qwen-2.5-72B | L10 | 0.51 (0.23) | 0.30 (0.25) | 0.49 (0.23) | 0.78 (0.12) | 0.68 (0.23) | 0.74 (0.25) | **0.91 (0.17)** |

### Ablation Study
The authors evaluated Rep2Text against the adapted Vec2Text baseline on both in-distribution Wikipedia data and out-of-distribution (OOD) clinical summaries ($\le 32$ tokens):

| Target / Decoder | Dataset | Inversion Method | ROUGE-1 | ROUGE-2 | ROUGE-L | Token F1 | BLEU | BERTScore | Structure (SS) | Entity (ES) | Topic (TS) |
|:---|:---|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Mistral-7B / Qwen-2.5-14B** | **Wiki (In-dist)** | **Rep2Text (Ours)** | **0.41** | **0.19** | **0.38** | **0.42** | **0.15** | **0.73** | **0.57** | **0.66** | **0.86** |
| Mistral-7B / Qwen-2.5-14B | Wiki (In-dist) | Vec2Text Base | 0.38 | 0.17 | 0.35 | 0.31 | 0.15 | 0.71 | 0.53 | 0.53 | 0.80 |
| Mistral-7B / Qwen-2.5-14B | Wiki (In-dist) | Vec2Text + Corrector (50 Steps) | 0.38 | 0.17 | 0.35 | 0.31 | 0.15 | 0.71 | 0.53 | 0.55 | 0.79 |
| **Mistral-7B / Qwen-2.5-14B** | **Clinical (OOD)** | **Rep2Text (Ours)** | **0.37** | **0.15** | **0.34** | **0.26** | **0.10** | **0.74** | **0.59** | **0.48** | **0.64** |
| Mistral-7B / Qwen-2.5-14B | Clinical (OOD) | Vec2Text Base | 0.14 | 0.02 | 0.13 | 0.13 | 0.04 | 0.53 | 0.17 | 0.16 | 0.21 |
| Mistral-7B / Qwen-2.5-14B | Clinical (OOD) | Vec2Text + Corrector (50 Steps) | 0.13 | 0.01 | 0.12 | 0.11 | 0.03 | 0.52 | 0.14 | 0.13 | 0.20 |
| **Llama-3.1-8B / Qwen-2.5-14B** | **Wiki (In-dist)** | **Rep2Text (Ours)** | 0.36 | 0.15 | 0.32 | **0.39** | 0.12 | 0.70 | 0.53 | **0.63** | **0.85** |
| Llama-3.1-8B / Qwen-2.5-14B | Wiki (In-dist) | Vec2Text Base | **0.37** | **0.16** | **0.34** | 0.29 | **0.14** | 0.70 | **0.54** | 0.51 | 0.78 |
| Llama-3.1-8B / Qwen-2.5-14B | Wiki (In-dist) | Vec2Text + Corrector (50 Steps) | 0.35 | 0.15 | 0.31 | 0.27 | 0.12 | 0.68 | 0.50 | 0.49 | 0.76 |
| **Llama-3.1-8B / Qwen-2.5-14B** | **Clinical (OOD)** | **Rep2Text (Ours)** | **0.34** | **0.12** | **0.31** | **0.24** | **0.08** | **0.71** | **0.50** | **0.47** | **0.56** |
| Llama-3.1-8B / Qwen-2.5-14B | Clinical (OOD) | Vec2Text Base | 0.13 | 0.01 | 0.12 | 0.12 | 0.03 | 0.55 | 0.23 | 0.18 | 0.25 |
| Llama-3.1-8B / Qwen-2.5-14B | Clinical (OOD) | Vec2Text + Corrector (50 Steps) | 0.12 | 0.01 | 0.11 | 0.11 | 0.03 | 0.51 | 0.17 | 0.14 | 0.22 |

To assess the effect of sequence length on representation invertibility, the authors evaluated sequences ranging from 8 to 256 tokens (Table G.1):

| Token Length | Evaluated Model (Target=Decoder) | ROUGE-1 | ROUGE-2 | ROUGE-L | BERTScore | Structure | Entity | Topic |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 8 tokens | Llama-3.1-8B | 0.62 | 0.42 | 0.59 | 0.83 | 0.78 | 0.77 | 0.93 |
| 16 tokens | Llama-3.1-8B | 0.48 | 0.28 | 0.47 | 0.78 | 0.66 | 0.74 | 0.91 |
| 32 tokens | Llama-3.1-8B | 0.40 | 0.18 | 0.36 | 0.72 | 0.57 | 0.68 | 0.86 |
| 64 tokens | Llama-3.1-8B | 0.36 | 0.13 | 0.28 | 0.68 | 0.49 | 0.60 | 0.82 |
| 16 tokens | Llama-3.2-3B | 0.46 | 0.26 | 0.45 | 0.76 | 0.64 | 0.69 | 0.88 |
| 128 tokens | Llama-3.2-3B | 0.30 | 0.08 | 0.22 | 0.63 | 0.37 | 0.41 | 0.72 |
| 256 tokens | Llama-3.2-3B | 0.30 | 0.07 | 0.20 | 0.63 | 0.36 | 0.39 | 0.68 |

### Key Findings
- **High Retention in Single Token Activations**: Across diverse model combinations at 16 tokens, Rep2Text recovers 45%–64% of original unigrams, preserves local phrasing (ROUGE-2 of 0.25–0.42), and maintains high semantic fidelity (BERTScore of 0.76–0.81, Topic Score of 0.86–0.92).
- **Heterogeneous Model Invertibility**: Models expose distinct vulnerability profiles. Gemma-7B exposes the highest lexical and structural recoverability at layer 26 (ROUGE-1 of 0.64, Structure of 0.71), while Mistral-7B yields the strongest semantic and entity retention at layer 15 (Entity of 0.75, Topic of 0.92). In contrast, Llama models exhibit stronger information compression and are harder to invert (ROUGE-1 of 0.46–0.48).
- **Decoder Family Dominates Over Scale**: When inverting Mistral-7B representations, smaller Llama models (3B and 8B) achieve 0.52 ROUGE-1, matching or outperforming larger Qwen-2.5 models (14B, 32B, and 72B), indicating that cross-model latent geometry compatibility matters more than decoder parameter count.
- **Layer-wise Functional Segregation**: Structural and local phrase preservation peaks in early-to-middle layers (around layer 10 in Llama-3.1-8B), whereas entity and semantic retention peak in middle-to-deep layers (layers 15–20). Near the output layers, invertibility drops sharply as representations shift toward predicting the next token.
- **Information Bottleneck Dynamics**: As sequence length scales from 8 to 256 tokens, verbatim token overlap decreases steadily (ROUGE-1 drops from 0.62 to 0.30), but high-level semantic information decays much more slowly (at 256 tokens, Topic Score remains 0.68 and BERTScore remains 0.63, well above random noise baselines).
- **Superior Out-of-Distribution Generalization**: On OOD clinical notes, Vec2Text experiences performance degradation (ROUGE-1 drops to 0.13–0.14, Topic Score drops to 0.21), with its iterative corrector failing to refine outputs. In contrast, Rep2Text maintains 0.34–0.37 ROUGE-1 and 0.56–0.64 Topic Score, highlighting the robustness of direct latent-to-embedding autoregressive alignment.

## Highlights & Insights
- **Virtual Soft-Token Reshaping**: The use of a two-layer gated residual MLP to unpack a single representation into $k$ continuous token embeddings effectively addresses the capacity limitation of causal decoders without requiring external memory mechanisms.
- **Non-Iterative, Real-Time Decoding**: By bypassing multi-step iterative optimization, the framework achieves constant-time sequence reconstruction via standard autoregressive generation.
- **Controlled Correspondence Verification**: Rigorous negative controls (random pairing resulting in near-zero recovery, and reversed sequences remaining partially learnable) confirm that reconstruction is driven by input-specific signals rather than decoder language priors.
- **Implications for AI Privacy and Security**: The findings indicate that caching, transmitting, or sharing single-token intermediate activations or KV cache checkpoints may expose sensitive patient details or private conversational text to inversion attacks.

## Limitations & Future Work
- **Verbatim Degradation on Longer Contexts**: Beyond 32 tokens, recovery of specific numbers, rare proper nouns, and detailed syntax degrades, occasionally producing hallucinations (e.g., implausible BMI metrics in clinical summaries).
- **Evaluation Bias in LLM Judges**: Human sanity checks show that while GPT-4.1-mini tracks human trends, it can underestimate structural preservation while slightly overestimating entity and topic scores.
- **Lack of Defense Mechanisms**: The study focuses on demonstrating empirical invertibility; designing defense strategies (such as activation noise perturbation or subspace blinding) without degrading model downstream utility remains open for future research.

## Related Work & Insights
- **vs Vec2Text (Morris et al., 2023)**: Vec2Text targets sentence embeddings using T5 and relies on 50+ iterative correction steps. Rep2Text inverts causal autoregressive activations in a single forward pass, showing higher resilience to distribution shifts.
- **vs Internal State Inversion (Dong et al., 2025; Nikolaou et al., 2026)**: Prior studies required layer-wide token activations or focused on theoretical injectivity. Rep2Text quantifies the empirical recovery bounds of a single token representation without auxiliary inputs.
- **vs Activation Interpretation (SelfIE / Patchscopes / LIT)**: Prior activation verbalizers describe high-level attributes via patching or concept probing, whereas Rep2Text reconstructs the full original input text verbatim.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Demonstrates that full input text can be decoded from a single last-token representation of an LLM.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Covers 4 open-source model families, layer-wise sweeps, length ablations up to 256 tokens, causal control checks, human validation, and out-of-distribution clinical tests.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear structure with systematic empirical analyses detailing representation retention and decay.
- Value: ⭐⭐⭐⭐⭐ Provides insights into the information bottleneck in causal Transformers, with implications for privacy auditing and representation interpretability.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Kernel Token Contradiction: a Fast and Principled Approach for LLM Claim Uncertainty Quantification](https://en.papernotes.org/NeurIPS2026/interpretability/kernel_token_contradiction_a_fast_and_principled_approach_for_llm_claim_uncertai/)
- [\[ICLR 2026\] Token Alignment Heads: Unveiling Attention's Role in LLM Multilingual Translation](../../ICLR2026/interpretability/token_alignment_heads_unveiling_attentions_role_in_llm_multilingual_translation.md)
- [\[ICLR 2026\] How Stable is the Next Token? A Geometric View of LLM Prediction Stability](../../ICLR2026/interpretability/how_stable_is_the_next_token_a_geometric_view_of_llm_prediction_stability.md)
- [\[ICLR 2026\] Information Shapes Koopman Representation](../../ICLR2026/interpretability/information_shapes_koopman_representation.md)
- [\[NeurIPS 2025\] Representation Consistency for Accurate and Coherent LLM Answer Aggregation](../../NeurIPS2025/interpretability/representation_consistency_for_accurate_and_coherent_llm_answer_aggregation.md)

</div>

<!-- RELATED:END -->
