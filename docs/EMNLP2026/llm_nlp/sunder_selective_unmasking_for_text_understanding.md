---
title: >-
  [Paper Note] SUNDER: Selective Unmasking for Text Understanding
description: >-
  [EMNLP 2026][LLM (Other)][text understanding] To overcome the limitation where autoregressive decoder-only LLMs lose backward context on sequence understanding tasks like NER and ABSA, SUNDER selectively unmasks the causal attention matrix strictly within the input text boundaries, achieving up to 17.3 percentage points Micro F1 gains while strictly preserving autoregressive generation.
tags:
  - "EMNLP 2026"
  - "LLM (Other)"
  - "text understanding"
  - "causal mask"
  - "selective unmasking"
  - "named entity recognition"
  - "bidirectional attention"
content_hash: bb1702fe890a7783
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/EMNLP2026/llm_nlp/sunder_selective_unmasking_for_text_understanding/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/EMNLP2026/llm_nlp/sunder_selective_unmasking_for_text_understanding/) for clean math rendering, diagrams, and cross-venue search.

# SUNDER: Selective Unmasking for Text Understanding

**Conference**: EMNLP 2026  
**Paper**: [ACL Anthology](https://aclanthology.org/2026.emnlp-main.825/)  
**Code**: [https://github.com/alphaeusdm/SUNDER.git](https://github.com/alphaeusdm/SUNDER.git)  
**Area**: LLM (Other)  
**Keywords**: text understanding, causal mask, selective unmasking, named entity recognition, bidirectional attention  
**Web**: [https://en.papernotes.org/EMNLP2026/llm_nlp/sunder_selective_unmasking_for_text_understanding/](https://en.papernotes.org/EMNLP2026/llm_nlp/sunder_selective_unmasking_for_text_understanding/)  

## TL;DR
To overcome the limitation where autoregressive decoder-only LLMs lose backward context on sequence understanding tasks like NER and ABSA, SUNDER selectively unmasks the causal attention matrix strictly within the input text boundaries, achieving up to 17.3 percentage points Micro F1 gains while strictly preserving autoregressive generation.

## Background & Motivation
Decoder-only Large Language Models (LLMs) trained with standard autoregressive causal language modeling objectives have achieved outstanding results across open-ended text generation, conversational reasoning, and code synthesis. However, when applied to fine-grained token span identification tasks—such as Named Entity Recognition (NER), Aspect-Based Sentiment Analysis (ABSA), and Definition Extraction (DEF)—these massive models often underperform much smaller encoder-only transformers like BERT and RoBERTa. Token span extraction inherently demands holistic, bidirectional semantic comprehension, where the precise label or boundary of a token depends heavily on its surrounding context, particularly future tokens in the sentence.

To break the constraints imposed by the unidirectional causal attention mask, prior efforts have explored architectural modifications such as removing the causal mask across all or selected transformer layers, often coupled with token classification objectives. Unfortunately, these radical interventions dismantle the underlying causal language modeling pretraining objective and induce severe pretraining-finetuning misalignment; under instruction-following or few-shot prompts, fully unmasked decoder models frequently collapse and fail to generate coherent textual predictions. Alternative prompting heuristics, such as duplicating the input text within the prompt to artificially expose future context, introduce substantial sequence bloat and computation overhead.

The angle of attack in this work is straightforward yet insightful: since instruction adherence and structured response formatting require causal autoregression, but semantic comprehension bottlenecks stem solely from contextual truncation within the input sequence itself, unmasking the entire prompt is counterproductive. **Core idea: introduce `<start>` and `<end>` delimiters to delineate the input text, selectively zeroing out the causal mask strictly within this bounded segment to enable local bidirectional attention while preserving causal autoregression for all instruction and output generation tokens.**

## Method

### Overall Architecture
SUNDER (Selective Unmasking for Text Understanding) introduces partial bidirectionality into standard pretrained decoder-only architectures without modifying the model weights' underlying dimensions or abandoning next-token autoregressive decoding. By dynamically updating the attention mask matrix, tokens inside the input span can attend bidirectionally to one another across all self-attention layers, while instruction tokens remain causal and generated tokens proceed strictly autoregressively.

The end-to-end pipeline consists of three clear phases: first, task-specific prompts wrap the raw input text with special delimiter tokens `<start>` and `<end>`; second, during self-attention computation, a selective Unmasked Causal Mask ($UCM$) replaces $-\infty$ with $0$ exclusively within the bounded coordinate submatrix corresponding to the input tokens; finally, standard next-token prediction loss trains the model under LoRA parameter-efficient tuning.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Task Prompt Construction<br/>Instructions + Format Specification"] --> B["Input Span Delineation<br/>Wrap input with &lt;start&gt; and &lt;end&gt;"]
    B --> C["Selective Causal Unmasking<br/>Zero out upper triangle within input bounds"]
    C --> D["Multi-Head Self-Attention &amp; Representation Shift<br/>Local bidirectional flow + causal generation"]
    D --> E["Structured Extraction Output<br/>Extracted spans for NER / ABSA / DEF"]
```

### Key Designs

**1. Input Span Delineation: Bounding Bidirectional Semantic Scope via Reused Delimiters**

To allow the attention mechanism to distinguish the actual target text from surrounding task descriptions, output format guidelines, and few-shot exemplars, SUNDER injects two special tokens: `<start>` to designate the start of the text and `<end>` to mark its termination. Crucially, unmasking is confined entirely between these two boundary tokens, preventing the input representations from being distracted by metadata or leaking attention into prospective generation steps.

To prevent optimization instability or disruption of the pretrained embedding space from randomly initialized token weights, the embeddings for `<start>` and `<end>` are directly initialized with the model's native `<bos>` (beginning of sequence) and `<eos>` (end of sequence) embeddings, respectively. This provides well-behaved geometric properties from step zero of instruction fine-tuning.

**2. Selective Unmasked Causal Mask: Hybridizing Bidirectional Understanding with Autoregressive Generation**

In standard causal decoder-only transformers, the attention mask matrix $CM \in \mathbb{R}^{N \times N}$ is lower-triangular, assigning $0$ for $j \le i$ and $-\infty$ otherwise to prevent query token $i$ from attending to future key token $j$. SUNDER constructs the modified Unmasked Causal Mask ($UCM$):

$$UCM_{i,j} = \begin{cases} 0, & \text{if } (j \le i) \text{ or } (i \ge \text{inds} \text{ and } j \le \text{inde}) \\ -\infty, & \text{otherwise} \end{cases}$$

where $\text{inds}$ denotes the index of the `<start>` token and $\text{inde}$ denotes the index of the `<end>` token in the sequence. Self-attention is then evaluated via:

$$\text{Attn}(Q, K, V) = \text{softmax}\left(\frac{Q K^T}{\sqrt{d_k}} + UCM\right) V$$

Under this formulation, every token within the interval $[\text{inds}, \text{inde}]$ can attend to all subsequent tokens up to $\text{inde}$. However, the prompt tokens preceding `<start>` cannot look ahead into the input, and tokens in the input cannot look ahead into the future output tokens, preserving the integrity of autoregressive output generation.

**3. Layer-Wise Representation Evolution: Middle-Layer Bidirectional Fusion and High-Layer Decoupling**

Unlike unconstrained full-unmasking approaches (UM-All) which severely perturb foundational causal dynamics, SUNDER exhibits a principled layer-wise representational trajectory. Layer-wise Centered Kernel Alignment (CKA) and attention weight visualizations reveal that early transformer layers (layers 0–7) maintain high representational similarity with vanilla instruction-tuned models, preserving universal low-level linguistic encodings. In the intermediate layers (layers 8–16), bidirectional attention patterns emerge strongly, allowing multi-token entity spans (such as "New York City") to attend forward to disambiguating tokens. Finally, in deep layers (layers 24–32), representations steadily diverge toward an informed, contextualized hidden state that feeds directly into the generation head with high semantic fidelity.

### Loss & Training
SUNDER retains the standard causal language modeling cross-entropy loss over target response tokens without adding auxiliary classification heads or Conditional Random Field (CRF) layers:

$$\mathcal{L} = -\sum_{t \in \text{Response}} \log P(x_t \mid x_{<t})$$

Models are instruction-tuned via LoRA ($r=16$, $\alpha=32$, dropout $0.1$) on two NVIDIA A100 80GB GPUs for 1,000 steps using AdamW, a learning rate of $1 \times 10^{-4}$ with cosine annealing, an effective batch size of 16 (batch size 2 with 8 gradient accumulation steps), and a maximum sequence length of 512 tokens.

## Key Experimental Results

### Main Results
On four token span identification benchmark datasets across three core tasks (CoNLL 2003 NER, WikiNEuRal NER, DeftEval DEF, and SemEval-2014 ABSA), SUNDER is benchmarked against strong encoder (RoBERTa), encoder-decoder (Flan-T5), and multiple unmasking configurations across Llama-3.1-8B, Mistral-7B-v0.3, and Qwen3-8B. The evaluation metric is strict exact-match Micro F1 using `seqeval`.

| Method & Model | CoNLL (NER) | Wiki (NER) | DEF (Definition) | ABSA (Aspect/Opinion) |
|---|---|---|---|---|
| RoBERTa (Encoder) | 0.865 | 0.862 | 0.654 | 0.868 |
| Flan-T5 (Encoder-Decoder) | 0.897 | 0.818 | 0.595 | 0.791 |
| Llama-8B (UM-All-IT) | 0.000 | 0.000 | 0.212 | 0.208 |
| Llama-8B (UM-LG-TC) | 0.871 | 0.817 | 0.478 | 0.826 |
| Llama-8B (Vanilla-TC) | 0.653 | 0.744 | 0.452 | 0.732 |
| Llama-8B (Vanilla IT) | 0.875 | 0.839 | 0.684 | 0.690 |
| **Llama-8B (SUNDER)** | **0.899** | **0.881** | **0.708** | **0.863** |
| Mistral-7B (Vanilla IT) | 0.888 | 0.801 | 0.699 | 0.740 |
| **Mistral-7B (SUNDER)** | **0.898** | **0.866** | 0.699 | **0.825** |
| Qwen3-8B (Vanilla IT) | 0.875 | 0.797 | 0.682 | 0.700 |
| **Qwen3-8B (SUNDER)** | **0.888** | **0.872** | **0.690** | **0.778** |

### Ablation Study & Generalizability

#### 1. In-Context Learning (Llama-8B-Instruct Micro F1)

| Setting | CoNLL (NER) | Wiki (NER) | DEF (Definition) | ABSA (Aspect/Opinion) |
|---|---|---|---|---|
| 0-shot Vanilla | **0.508** | 0.193 | 0.119 | **0.566** |
| 0-shot SUNDER | 0.492 | **0.195** | **0.124** | 0.561 |
| 3-shot Vanilla | 0.661 | **0.601** | 0.427 | 0.641 |
| 3-shot SUNDER | **0.680** | 0.565 | **0.436** | **0.651** |
| 5-shot Vanilla | **0.699** | 0.632 | 0.437 | 0.663 |
| 5-shot SUNDER | 0.679 | **0.633** | **0.457** | **0.674** |
| 10-shot Vanilla | **0.710** | 0.662 | 0.494 | 0.658 |
| 10-shot SUNDER | 0.692 | **0.680** | **0.500** | **0.691** |

#### 2. Multilingual and Cross-Task Generalization (Multilingual NER & SQuAD QA Micro F1)

| Task / Language | Model | Vanilla Baseline | SUNDER | Improvement ($\Delta$) |
|---|---|---|---|---|
| Multilingual NER (ES - Spanish) | Llama-8B | 0.931 | **0.953** | +0.022 |
| Multilingual NER (DE - German) | Qwen3-8B | 0.928 | **0.942** | +0.014 |
| Multilingual NER (FR - French) | Llama-8B | 0.925 | **0.952** | +0.027 |
| Multilingual NER (IT - Italian) | Qwen3-8B | 0.897 | **0.930** | +0.033 |
| Multilingual NER (HI - Hindi) | Qwen3-8B | 0.627 | **0.787** | **+0.160** |
| Multilingual NER (SI - Sinhala) | Llama-8B | 0.625 | **0.666** | +0.041 |
| SQuAD Extractive QA | Llama-8B | 0.743 | **0.824** | +0.081 |
| SQuAD Extractive QA | Mistral-7B | 0.758 | **0.818** | +0.060 |
| SQuAD Extractive QA | Qwen3-8B | 0.685 | **0.822** | **+0.137** |

### Key Findings
- Unconstrained unmasking leads to generative collapse: UM-All-IT (unmasking all layers under instruction tuning) completely crashes on Llama-8B and Qwen3-8B (F1 scores drop to 0.000 on CoNLL/Wiki) due to broken causal autoregression. SUNDER proves that selective masking is mandatory to prevent distribution collapse.
- Context-dependent spans experience the greatest boost: In DEF, the F1 score for "Referential-term" surges by 30 points. In ABSA, opinion term extraction—which relies heavily on implicit sentiment context across the sentence—improves by 11 points.
- Broad scalability across scales and languages: Scaling to Llama-3.1-70B continues to show gains over vanilla 70B models. In medium/low-resource languages like Hindi and Sinhala, SUNDER delivers gains up to 16.0 percentage points, alongside strong improvements (+13.7 points) on SQuAD reading comprehension.

## Highlights & Insights
- Minimalist yet principled mask modification: Rather than discarding causal training objectives or strapping on clumsy sequence labeling classification heads, SUNDER achieves bidirectional text encoding via a simple 2D coordinate mask index slice ($UCM$), bridging the gap between encoders and decoders.
- Drop-in compatibility without vocabulary disruption: Initializing delimiter tokens `<start>` and `<end>` with existing `<bos>` and `<eos>` embeddings bypasses the need for embedding layer re-initialization, enabling instant plug-and-play LoRA adaptation.
- Reframing the encoder-decoder dichotomy: The long-standing intuition that "encoders understand while decoders generate" is revealed to be primarily an artifact of causal masking rather than intrinsic architecture constraints; selective unmasking allows decoder-only models to rival BERT-style encoders on span extraction.

## Limitations & Future Work
- Moderate computational overhead: As detailed in Appendix A.3, training time increases from ~3.0 minutes to ~5.5 minutes per 100 steps, and per-instance inference latency rises from 1.2s to 1.6s due to dense bidirectional attention computations over input tokens.
- Limited out-of-the-box ICL gains without pretraining: In zero-shot and few-shot ICL settings where models have never encountered unmasked patterns during pretraining, unmasking can occasionally lead to span fragmentation, yielding more modest gains than full instruction tuning.
- Incompatibility with black-box proprietary APIs: Because the method requires low-level intervention in the self-attention causal mask matrix, it cannot be implemented over closed-source APIs like GPT-4.

## Related Work & Insights
- **vs UM-All / UM-LG (Li et al., 2023; Dukić & Šnajder, 2024)**: Previous unmasking methods stripped causal masks across entire layers or prompts and enforced token-level classification heads, destroying the generative capacity of LLMs; SUNDER retains causal decoding and unmasks only the input text.
- **vs LLM2Vec / Repetition (BehnamGhader et al., 2024; Springer et al., 2025)**: LLM2Vec transforms LLMs into pure dense retrieval encoders, losing text generation abilities. Input repetition doubles sequence length and quadratic attention cost. SUNDER provides an efficient single-pass architectural solution.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Highly elegant and practical solution to a well-known architectural limitation.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorous evaluation spanning three span extraction tasks, multilingual benchmarks, SQuAD QA, 70B model scaling, and layer-wise CKA / attention heatmap analyses.
- Writing Quality: ⭐⭐⭐⭐⭐ Clean motivation, crisp mathematical notation, and transparent discussion of computational trade-offs.
- Value: ⭐⭐⭐⭐⭐ Strong, reproducible utility for deploying decoder-only LLMs on sequence labeling and information extraction pipelines.
