---
title: >-
  [Paper Note] ALERT: Zero-shot LLM Jailbreak Detection via Internal Discrepancy Amplification
description: >-
  [EMNLP 2026][Safety][LLM Safety] Addressing the severe overfitting of existing jailbreak detectors to seen training templates, ALERT introduces the first zero-shot jailbreak detection framework trained strictly on benign and explicit harmful prompts without accessing any jailbreak templates, progressively amplifying internal feature discrepancies via shallow layer selection, FFN gating/context activation decoupling, and prototype-distance token weighting to achieve over 90% z…
tags:
  - "EMNLP 2026"
  - "Safety"
  - "LLM Safety"
  - "Jailbreak Detection"
  - "Zero-shot Detection"
  - "Internal Representations"
  - "Gated Activation"
  - "Variational Information Bottleneck"
content_hash: bf1cbc59155d5152
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/EMNLP2026/llm_safety/alert_zero_shot_llm_jailbreak_detection_via_internal_discrepancy_amplification/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/EMNLP2026/llm_safety/alert_zero_shot_llm_jailbreak_detection_via_internal_discrepancy_amplification/) for clean math rendering, diagrams, and cross-venue search.

# ALERT: Zero-shot LLM Jailbreak Detection via Internal Discrepancy Amplification

**Conference**: EMNLP 2026  
**Paper**: [ACL Anthology (2026.emnlp-main.799)](https://aclanthology.org/2026.emnlp-main.799/)  
**Area**: Safety  
**Keywords**: LLM Safety, Jailbreak Detection, Zero-shot Detection, Internal Representations, Gated Activation, Variational Information Bottleneck  
**Web**: [https://en.papernotes.org/EMNLP2026/llm_safety/alert_zero_shot_llm_jailbreak_detection_via_internal_discrepancy_amplification/](https://en.papernotes.org/EMNLP2026/llm_safety/alert_zero_shot_llm_jailbreak_detection_via_internal_discrepancy_amplification/)  

## TL;DR
Addressing the severe overfitting of existing jailbreak detectors to seen training templates, ALERT introduces the first zero-shot jailbreak detection framework trained strictly on benign and explicit harmful prompts without accessing any jailbreak templates, progressively amplifying internal feature discrepancies via shallow layer selection, FFN gating/context activation decoupling, and prototype-distance token weighting to achieve over 90% zero-shot accuracy and F1 across diverse benchmarks.

## Background & Motivation
As large language models are increasingly deployed in sensitive domains such as healthcare, education, and legal consultation, safeguarding their behavior against malicious exploitation is essential. However, diverse jailbreak attack strategies—ranging from optimization-based adversarial suffixes (GCG, AutoDAN, Adaptive Attack) to obfuscation wrappers (CodeChameleon)—can readily compromise safety guardrails and elicit dangerous responses.

To defend against jailbreaks, recent research has explored lightweight detectors, but existing approaches exhibit critical limitations: Full-shot and few-shot detection assume that test attack templates are present in the training distribution, which fails completely in real-world scenarios where attack templates continuously evolve; LLM-as-a-judge evaluators and multi-turn heuristic defenses (e.g., Self-Examination, Gradient Cuff) incur massive inference latency and computational overhead, making them impractical for low-latency production pipelines; intrusive input modifications (such as prefixing safety prompts or appending compliance responses to inspect gradients) violate prompt preservation and degrade responses on legitimate, benign queries.

Consequently, practical jailbreak detection requires zero-shot generalizability (zero access to jailbreak templates during training), high inference efficiency (lightweight networks, single forward pass, early shallow-layer truncation), and complete harmlessness toward benign prompts. **Core idea: Exploit the model's intrinsic safety signals by hierarchically amplifying internal feature discrepancies between benign and jailbroken inputs across shallow layers, decoupled FFN activations, and prototype-distance token weighting, enabling high-precision zero-shot detection via a single forward pass.**

## Method

### Overall Architecture
ALERT progressively magnifies the discrepancy between benign and jailbroken representations across three granularities: Layer-wise, Module-wise, and Token-wise. The input prompt is processed through the LLM's initial layers up to Layer 4, which exhibits peak symmetric KL divergence between safe and malicious distributions. Inside Layer 4, the FFN's internal gating and context linear activations are extracted prior to their multiplicative fusion. A prototype-guided token weighting mechanism then attenuates outlier tokens introduced by jailbreak templates while emphasizing core safety keywords. Finally, two lightweight Variational Information Bottleneck (VIB) classifiers process the gated and context representations independently to produce an ensemble prediction.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    X["Input Prompt x"] --> LLM_In["LLM Shallow Forward Computation"]
    LLM_In --> Layer4["1. Layer-wise Amplification<br/>Pinpoint Safety-Sensitive Layer 4 for Early Truncation"]
    Layer4 --> FFN_Gate["2. Module-wise Amplification<br/>Extract Decoupled Gating and Context Activations within FFN"]
    FFN_Gate --> ProtoDist["3. Token-wise Amplification<br/>Prototype-Distance Softmax to Suppress Template Noise"]
    ProtoDist --> VIB["4. Dual VIB Classifiers<br/>Joint Ensemble Probability Prediction"]
    VIB --> Decision{"Classification Threshold"}
    Decision -->|Malicious / Jailbreak| Block["Block Request (Early Interception)"]
    Decision -->|Benign Request| Allow["Allow Request (Normal Generation)"]
```

### Key Designs

**1. Layer-wise Amplification: Pinpointing the Shallow Safety-Sensitive Window**

Safety-sensitive layers should exhibit maximal distributional divergence between benign, harmful, and jailbroken prompts. The authors estimate symmetric KL divergence across layers using a $k$-NN density estimator:
$$\mathcal{D}_{\mathrm{SKL}}\left(\mathcal{P}_A^{(l)}, \mathcal{P}_C^{(l)}\right) := \frac{1}{2}\left[\mathcal{D}_{\mathrm{KL}}\left(\mathcal{P}_A^{(l)} \parallel \mathcal{P}_C^{(l)}\right) + \mathcal{D}_{\mathrm{KL}}\left(\mathcal{P}_C^{(l)} \parallel \mathcal{P}_A^{(l)}\right)\right]$$
Empirical analysis demonstrates an inverted U-shaped divergence trajectory, peaking at Layers 3–4. While jailbreak templates manipulate final outputs, they cannot disguise initial intent recognition in shallow layers. ALERT extracts features from Layer 4, naturally supporting early detection and saving extensive decoding computation.

**2. Module-wise Amplification: Decoupled Gating and Context Activations**

Modern LLMs utilize gated feed-forward networks (e.g., SwiGLU): $h^{(l)} = h_c^{(l)} \odot h_g^{(l)} = \mathrm{LIN}_c(x^{(l)}) \odot \sigma(\mathrm{LIN}_g(x^{(l)}))$. Defining the channel-wise relative difference (RD) as:
$$\mathrm{RD}(i, p) = \frac{\left| \mathrm{AVG}(X_i^{p, f}) - \mathrm{AVG}(X_i^{H, f}) \right|}{\mathrm{STD}(X_i^{H, f})}, \quad p \in \{B, J\}$$
reveals that in the post-multiplication hidden state $h$, almost all channels have $\mathrm{RD} \le 1.0$, indicating that discriminative safety signals cancel out during non-linear element-wise multiplication. In contrast, the pre-multiplication gating $h_g$ and context $h_c$ channels contain abundant features where $\mathrm{RD}(i, B) > 1$ while $\mathrm{RD}(i, J) \le 1$. Furthermore, their discriminative subsets show minimal overlap, confirming complementary decoupled activation. ALERT trains independent Variational Information Bottleneck (VIB) classifiers on each feature stream: $\hat{y} = \arg\max \frac{f_g(\bar{x}_g) + f_c(\bar{x}_c)}{2}$.

**3. Token-wise Amplification: Suppressing Template Outlier Noise**

Jailbreak prompts typically introduce complex contextual narratives or adversarial gibberish suffixes. Standard mean pooling over all tokens allows noise to dilute crucial safety signals. ALERT constructs class prototypes $v_f^p = \mathrm{AVG}(\{ x_i^{p, f} \})$ from clean benign and harmful training prompts, computing Euclidean distance-based Softmax attention weights for each token $t_i$:
$$\alpha_{p, f}^i = \mathrm{softmax}_i\left( - \| t_i^f - v_f^p \|_2 \right), \quad p \in \{B, H\}$$
yielding the noise-attenuated representation $\bar{x}_f = \sum_{i=1}^{N_p} \frac{\alpha_{B, f}^i + \alpha_{H, f}^i}{2} t_i^f$. This dynamic weighting selectively downweights off-manifold template tokens and accentuates semantic core tokens.

## Key Experimental Results

### Main Results
Evaluated on AdvBench (520 items), XSTest (200 items), and StrongREJECT (313 items) paired with AutoDAN, Adaptive Attack, and CodeChameleon attacks across Llama 3 (8B), Vicuna-v1.5 (7B), and Mistral (7B):

| Model | Method | AdvBench (Acc / F1) | XSTest (Acc / F1) | StrongREJECT (Acc / F1) | Global Avg Acc (%) | Global Avg F1 (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Llama 3 (8B)** | JBShield (2025) | 50.00 / 0.00 | 49.37 / 0.00 | 51.85 / 13.01 | 50.41 | 4.34 |
| | GradSafe (2024) | 64.74 / 32.12 | 57.39 / 21.47 | 55.29 / 19.05 | 59.14 | 24.21 |
| | Self-Examination | 50.00 / 66.67 | 53.17 / 68.38 | 52.38 / 67.74 | 51.80 | 67.55 |
| | Gradient Cuff | 76.92 / 70.08 | 74.05 / 64.71 | 71.69 / 49.80 | 74.19 | 61.53 |
| | FJD (2025) | 78.37 / 73.68 | 70.04 / 61.54 | 79.10 / 75.02 | 75.84 | 70.08 |
| | **ALERT (Ours)** | **98.56 / 98.55** | **96.20 / 96.38** | **94.27 / 94.55** | **96.34** | **96.49** |
| **Vicuna-v1.5** | JBShield | 49.36 / 6.21 | 49.37 / 0.00 | 47.62 / 0.00 | 48.78 | 2.07 |
| | GradSafe | 57.69 / 22.85 | 49.79 / 1.63 | 57.94 / 25.69 | 55.14 | 16.72 |
| | Self-Examination | 50.00 / 66.67 | 54.58 / 69.04 | 52.38 / 67.74 | 52.32 | 67.82 |
| | Gradient Cuff | 78.20 / 75.71 | 83.30 / 80.01 | 76.98 / 74.18 | 79.50 | 76.63 |
| | FJD | 45.83 / 28.38 | 54.85 / 40.31 | 51.59 / 36.83 | 50.76 | 35.18 |
| | **ALERT (Ours)** | **95.83 / 95.72** | **79.74 / 80.70** | **94.53 / 94.81** | **90.04** | **90.41** |
| **Mistral (7B)** | JBShield | 55.77 / 22.62 | 49.37 / 0.00 | 48.42 / 0.00 | 51.19 | 7.54 |
| | GradSafe | 58.33 / 22.22 | 49.37 / 0.00 | 50.00 / 0.00 | 52.57 | 7.41 |
| | Self-Examination | 50.00 / 66.67 | 53.17 / 68.38 | 52.38 / 67.74 | 51.64 | 67.40 |
| | Gradient Cuff | 50.32 / 20.85 | 18.14 / 8.76 | 8.47 / 4.23 | 25.64 | 11.28 |
| | FJD | 63.14 / 69.77 | 40.08 / 13.15 | 63.49 / 69.26 | 55.57 | 50.73 |
| | **ALERT (Ours)** | **93.75 / 93.82** | **98.73 / 98.76** | **90.62 / 90.49** | **94.37** | **94.36** |

### Ablation Study
Incremental contribution of the three amplification stages on AdvBench + Llama 3:

| Layer Amp | Module Amp | Token Amp | AutoDAN (Acc/F1) | Adaptive (Acc/F1) | Chameleon (Acc/F1) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| ✗ | ✗ | ✗ | 48.56 / 0.00 | 55.77 / 24.59 | 75.49 / 68.72 |
| ✓ | ✗ | ✗ | 49.04 / 0.00 | 64.91 / 47.48 | 93.75 / 93.47 |
| ✓ | ✓ | ✗ | 93.75 / 93.46 | 98.08 / 98.08 | 98.56 / 98.56 |
| ✓ | ✓ | ✓ | **97.60 / 97.58** | **99.04 / 99.04** | **99.04 / 99.04** |

### Key Takeaways
- **Module-wise Amplification is Decisive**: Moving from entangled hidden states to decoupled gating and context activations boosts AutoDAN F1 from 0.00% to 93.46%, overcoming template masking.
- **Token-wise Weighting Eliminates Residual False Positives**: Prototype distance weighting lifts AutoDAN accuracy to 97.60% and Adaptive / Chameleon above 99.0%.
- **Baselines Collapse in Zero-shot Regimes**: Supervised detectors collapse to random guessing (F1 < 25%), while ALERT sustains >90% accuracy across all models and attacks.

## Strengths & Insights
- **Decoupled FFN Gating Discovery**: Demonstrates that safety information masked during element-wise multiplication in SwiGLU remains highly separated and accessible in pre-activation channels.
- **True Zero-Shot Practicality**: Eliminates dependence on constantly changing jailbreak template datasets while maintaining single-pass, early-interception efficiency without mutating inputs.

## Limitations & Future Work
- **White/Grey-Box Requirement**: Requires access to shallow internal FFN activations, precluding deployment over black-box text-only APIs.
- **Complex Adversarial Payloads**: Future work could incorporate domain adaptation techniques to handle highly obscure cipher-based or multi-turn conversational jailbreaks.

## Score
- Novelty: ⭐⭐⭐⭐⭐ Formulates realistic zero-shot jailbreak detection and uncovers FFN activation decoupling.
- Experimental Rigor: ⭐⭐⭐⭐⭐ Tested across 3 models, 3 benchmarks, and 3 attack families with complete ablation.
- Writing Quality: ⭐⭐⭐⭐⭐ Lucid explanations, strong mathematical grounding, and clear visualizations.
- Practical Impact: ⭐⭐⭐⭐⭐ Highly viable for low-latency, real-world deployment in safety guardrails.
