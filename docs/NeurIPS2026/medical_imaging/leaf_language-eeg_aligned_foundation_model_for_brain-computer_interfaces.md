---
title: >-
  [Paper Note] LEAF: Language-EEG Aligned Foundation Model for Brain-Computer Interfaces
description: >-
  [NeurIPS 2026][medical_imaging][Brain-Computer Interface] LEAF introduces a language-EEG aligned foundation model combining joint spectral-temporal reconstruction pretraining and instruction-conditioned Q-Former alignment across 16 BCI datasets.
tags:
  - NeurIPS 2026
  - medical_imaging
  - Brain-Computer Interface
  - Foundation Model
  - EEG-Language Alignment
date: 2026-10-26
content_hash: aef1e664c1510739
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/medical_imaging/leaf_language-eeg_aligned_foundation_model_for_brain-computer_interfaces/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/medical_imaging/leaf_language-eeg_aligned_foundation_model_for_brain-computer_interfaces/) for clean math rendering, diagrams, and cross-venue search.

# LEAF: Language-EEG Aligned Foundation Model for Brain-Computer Interfaces

**Conference**: NeurIPS 2026  
**arXiv**: [2509.24302](https://arxiv.org/abs/2509.24302)  
**Area**: Medical Imaging  
**Keywords**: Brain-Computer Interface, EEG Foundation Model, Language Alignment, Semantic Task Instruction, Spectral-Temporal Reconstruction  
**Web**: [https://en.papernotes.org/NeurIPS2026/medical_imaging/leaf_language-eeg_aligned_foundation_model_for_brain-computer_interfaces/](https://en.papernotes.org/NeurIPS2026/medical_imaging/leaf_language-eeg_aligned_foundation_model_for_brain-computer_interfaces/)  

## TL;DR
LEAF proposes a foundation model for EEG–language alignment that unifies self-supervised joint spectral-temporal reconstruction (STR) with an instruction-conditioned Q-Former (IQF), achieving state-of-the-art decoding performance across 16 downstream BCI benchmarks spanning five distinct task paradigms.

## Background & Motivation
Electroencephalography (EEG) is the cornerstone modality for noninvasive brain–computer interfaces (BCIs), powering motor imagery (MI), affective computing, steady-state visual evoked potentials (SSVEP), and covert speech recognition due to its millisecond-level temporal resolution and portability. However, raw EEG signals suffer from low signal-to-noise ratios, nonstationarity, and pronounced domain shifts across subjects, acquisition protocols, and experimental paradigms. To mitigate this variability, recent EEG foundation models (such as BIOT, EEGPT, LaBraM, and CBraMod) exploit large-scale self-supervised pretraining to learn transferable neural representations. Yet, almost all existing EEG foundation models treat downstream tasks as isolated numeric classification problems with discrete labels (e.g., 0/1 rather than "Left Hand" or "Happy"), completely missing the rich semantic priors and relational structures inherent in natural language.

This limitation stems from two primary technical bottlenecks in current EEG representation learning. First, on the neural dynamics level, EEG signals exhibit tight coupling between spectral rhythms (such as alpha and beta oscillations) and multi-scale temporal progressions—including both causal transitions in event-related potentials and contextual shifts reflecting continuous cognitive states. Existing pretraining schemes typically optimize either pure temporal masking or simple spatial-temporal reconstruction without explicitly enforcing spectral perturbation invariance or jointly modeling bidirectional context alongside causal prediction. Second, on the cross-modal level, early EEG-language models like NeuroLM enforce alignment through coarse-grained adversarial distribution matching between discretized EEG tokens and language vocabularies. Such methods lack explicit task-level instruction conditioning and fine-grained semantic constraints, preventing linguistic knowledge from directly shaping the underlying neural embedding geometry.

The authors address this gap by establishing an instruction-driven semantic alignment paradigm for EEG foundation models. **Core idea: Pretrain a robust spectro-temporal encoder via joint Spectral-Temporal Reconstruction (STR) with randomized frequency band suppression and dual contextual/causal branches, then utilize an Instruction-conditioned Q-Former (IQF) with FiLM modulation and learnable latent queries to align neural embeddings directly with textual label prototypes.**

## Method

### Overall Architecture
LEAF operates through a two-stage training strategy: an initial self-supervised EEG pretraining stage powered by the Spectral-Temporal Reconstruction (STR) module, followed by a multi-task instruction tuning stage where neural embeddings are conditioned on prompt instructions and aligned with frozen textual prototypes.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Continuous Multi-Channel EEG<br/>Interpolated to 65-ch 10-10 at 200 Hz"] --> B["Temporal Window Slicing<br/>x_i in R^{C x t}"]
    B --> C["Spectral Perturbation & Tokenizer (STR)<br/>Random 6 Hz Band Cut + Conv Tokenizer"]
    C --> D1["Contextual Branch<br/>Random Mask Reconstruction L_ctx"]
    C --> D2["Causal Branch<br/>Future Autoregressive Prediction L_cau"]
    D1 & D2 --> E["Concatenated Dual Representations<br/>m in R^{2N x d}"]
    E --> F["Feature-wise Linear Modulation (FiLM)<br/>Inject Normalized Prompt Embedding e_ins"]
    F --> G["Instruction-conditioned Q-Former (IQF)<br/>8 Learnable Query Latent Bottlenecks"]
    G --> H["MLP Projection & L2 Normalization<br/>Produce Aligned EEG Vector h_hat"]
    H --> I["Prototype Cosine Alignment Loss<br/>Align with Text Prototype e_tgt^c"]
    I --> J["Cross-Task Inference / Decoding<br/>arg max cos(h_hat, e_tgt^y)"]
```

### Key Designs

**1. Joint Spectral-Temporal Reconstruction (STR): Unified Modeling of Frequency Invariance and Dual Temporal Dynamics**
Addressing the disconnect between spectral rhythms and temporal transitions, STR introduces physical frequency perturbation paired with a dual-branch encoder. Given a temporal segment $x_i \in \mathbb{R}^{C \times t}$, the model computes its frequency spectrum $X_{f,i} = \mathrm{FFT}(x_i)$ and suppresses a randomly sampled continuous band of width $f_{\mathrm{band}} = 6\text{ Hz}$ in the range 1–50 Hz via a masking operator $\mathcal{M}_{[f_{\min}, f_{\max}]}(X_{f,i})$, producing perturbed inputs $\widetilde{x}_i = \mathrm{iFFT}(\widetilde{X}_{f,i})$. A lightweight convolutional tokenizer extracts initial token embeddings $\widetilde{\mathbf{z}}_i \in \mathbb{R}^{N \times d}$:
$$\widetilde{\mathbf{z}}_i = \mathrm{Pool}\big(\mathrm{BatchNorm}(\mathrm{Conv}_S(\mathrm{Conv}_T(\widetilde{x}_i)))\big)$$
STR then feeds these tokens into two parallel temporal branches: a bidirectional Transformer optimized with 50% random token masking to reconstruct masked segments via a 2-layer MLP decoder $g(\cdot)$ (minimizing contextual reconstruction loss $\mathcal{L}_{\mathrm{ctx}}$), and a causal Transformer equipped with an upper-triangular attention mask to autoregressively predict the next token $\widetilde{\mathbf{z}}_{i+1}$ (minimizing causal prediction loss $\mathcal{L}_{\mathrm{cau}}$). This joint design forces the encoder to extract features that are robust to localized spectral dropouts while capturing both holistic cognitive contexts and directed neural event transitions.

**2. Instruction-Conditioned Feature Modulation (FiLM): Grounding Neural Latents with Task Semantic Priors**
Rather than relying on unguided alignment, LEAF injects explicit natural language task prompts $s_{\mathrm{ins}}$ (e.g., "This is an MI task; decode Left vs. Right") to steer neural representation learning toward task-relevant subspaces. The instruction is encoded using a frozen, pretrained text encoder (all-mpnet-base-v2) to yield an $\ell_2$-normalized semantic vector $\mathbf{e}_{\mathrm{ins}} \in \mathbb{R}^k$. To adaptively modulate the concatenated EEG representation $\mathbf{m} \in \mathbb{R}^{2N \times d}$ from the dual backbone, LEAF computes affine scaling and shift parameters via a nonlinear projection:
$$(\bm{\gamma}, \bm{\beta}) = \tanh(\mathbf{W}_{\gamma\beta} \mathbf{e}_{\mathrm{ins}} + \mathbf{b}_{\gamma\beta})$$
where $\mathbf{W}_{\gamma\beta} \in \mathbb{R}^{2d \times k}$ and $\mathbf{b}_{\gamma\beta} \in \mathbb{R}^{2d}$. Splitting into $d$-dimensional vectors $\bm{\gamma}, \bm{\beta}$ and broadcasting them along the sequence dimension, the modulated representation is derived as $\widetilde{\mathbf{m}} = (1 + \bm{\gamma}) \odot \mathbf{m} + \bm{\beta}$. This feature-wise modulation reshapes the high-dimensional neural feature manifold according to task intent before attention processing, substantially contracting intra-class variance.

**3. Instruction-Conditioned Q-Former (IQF): Query-Based Cross-Modal Bottleneck and Textual Prototype Alignment**
High-dimensional modulated EEG tokens often contain substantial physiological artifacts. LEAF introduces an Instruction-conditioned Q-Former comprising 4 Transformer layers and $N_q = 8$ learnable query vectors $\mathbf{Q}_0 \in \mathbb{R}^{N_q \times d}$ acting as compact latent probes. Through cross-attention, the queries extract instruction-salient neural patterns while filtering out extraneous noise:
$$\mathbf{Q} = \mathrm{softmax}\left(\frac{\mathbf{Q}_0 W_Q (\widetilde{\mathbf{m}} W_K)^\top}{\sqrt{d}}\right) \widetilde{\mathbf{m}} W_V$$
The aggregated query output is flattened, projected through a lightweight MLP, and $\ell_2$-normalized to yield the final representation $\hat{\mathbf{h}}$. Concurrently, target label strings $s_{\mathrm{tgt}}$ (e.g., "left hand", "happy") are encoded by the same frozen text model into semantic prototypes $\mathbf{e}_{\mathrm{tgt}}^c$. By minimizing the cosine distance between $\hat{\mathbf{h}}$ and ground-truth prototypes, LEAF establishes a shared embedding space $\mathcal{Z}$ where neural embeddings are organized directly by linguistic concepts, eliminating the need for dataset-specific linear classification heads.

### A Worked Example
Consider an evaluation trial from the BCIC-IV-2a motor imagery dataset (4 classes: Left, Right, Foot, Tongue):
1. **Input Preprocessing**: A 22-channel trial is spatially interpolated to the 65-channel 10-10 layout, resampled to 200 Hz, and segmented into 0.5-second windows ($x_i \in \mathbb{R}^{65 \times 100}$).
2. **STR Feature Extraction**: An FFT eliminates a 6 Hz band in the alpha/beta regime. The convolutional tokenizer maps segments into token tokens, and the dual-branch backbone processes them into a combined embedding $\mathbf{m} \in \mathbb{R}^{2N \times 256}$.
3. **Instruction Injection**: The instruction prompt "This is an MI task; decode Left, Right, Foot, Tongue" is encoded into a 768-dimensional vector $\mathbf{e}_{\mathrm{ins}}$. FiLM modulation scales and shifts $\mathbf{m}$ into $\widetilde{\mathbf{m}}$, emphasizing motor cortex dynamics.
4. **Query Bottleneck & Prototype Decoding**: 8 learnable queries cross-attend with $\widetilde{\mathbf{m}}$, and the resulting vector is mapped to unit-norm $\hat{\mathbf{h}}$. Cosine similarities are evaluated against the four precomputed label prototypes ("Left Hand", "Right Hand", "Foot", "Tongue"). If $\cos(\hat{\mathbf{h}}, \mathbf{e}_{\mathrm{tgt}}^{\mathrm{Right}}) = 0.82$ while all others fall below $0.35$, the model cleanly predicts "Right Hand" motor imagery without requiring any trained linear classifier.

### Loss & Training
LEAF is optimized using a clean two-stage scheme:
1. **Pretraining Loss**: STR optimizes the combined contextual and causal reconstruction errors:
$$\mathcal{L}_{\mathrm{pretrain}} = \lambda_{\mathrm{ctx}} \mathcal{L}_{\mathrm{ctx}} + \lambda_{\mathrm{cau}} \mathcal{L}_{\mathrm{cau}} = \frac{\lambda_{\mathrm{ctx}}}{|\mathcal{M}|} \sum_{i \in \mathcal{M}} \|g(\widetilde{\mathbf{z}}_i) - x_i\|_2^2 + \frac{\lambda_{\mathrm{cau}}}{N-1} \sum_{i=1}^{N-1} \|g(\widetilde{\mathbf{z}}_{i+1}) - x_{i+1}\|_2^2$$
with default weights $\lambda_{\mathrm{ctx}} = \lambda_{\mathrm{cau}} = 1.0$.
2. **Instruction Alignment Loss**: During multi-task instruction tuning, the model minimizes prototype cosine distance:
$$\mathcal{L}_{\mathrm{align}} = \frac{1}{|\mathcal{C}|} \sum_{c \in \mathcal{C}} \Big(1 - \cos(\hat{\mathbf{h}}, \mathbf{e}_{\mathrm{tgt}}^c)\Big) \mathbb{I}[y = c]$$
3. **Training Parameters**: LEAF has a compact total parameter count of 26.42M (Tokenizer: 0.27M, Dual Transformer: 20.23M, Q-Former: 6.19M). It is trained on a 4$\times$ NVIDIA H100 cluster in PyTorch with AdamW ($\beta_1=0.9, \beta_2=0.999$, weight decay $10^{-3}$) and bf16-mixed precision. Batch size is 512, peak learning rate is $1 \times 10^{-3}$ with a 0.1 scale applied to the Transformer backbone, scheduled via cosine annealing down to $1 \times 10^{-4}$.

## Key Experimental Results

### Main Results
LEAF was evaluated across 16 downstream BCI datasets encompassing Motor Imagery (MI), Emotion Recognition, SSVEP, Covert Speech, and Mental Workload under cross-subject (CS) and cross-trial (CT) evaluation protocols. Table 1 summarizes the paradigm-level balanced accuracy (B.Acc) and Cohen's Kappa, while Table 2 details the individual performance across all 16 datasets.

#### Table 1: Paradigm-Level and Overall Performance Comparison (B.Acc / Kappa, %)

| Model Architecture | Model Category | MI (8 Datasets)<br/>B.Acc / Kappa | Emotion (5 Datasets)<br/>B.Acc / Kappa | Other (3 Datasets)<br/>B.Acc / Kappa | Overall (16 Datasets)<br/>B.Acc / Kappa |
|---|---|---|---|---|---|
| EEGNet | Task-Specific | 68.74 / 44.41 | 37.56 / 21.56 | 58.70 / 37.05 | 57.11 / 35.89 |
| Conformer | Task-Specific | 68.45 / 42.45 | 43.12 / 28.28 | 63.78 / 43.86 | 59.66 / 38.29 |
| TSception | Task-Specific | 63.14 / 34.60 | 38.85 / 23.50 | 66.07 / 48.58 | 56.10 / 33.75 |
| ST-Transformer | Task-Specific | 64.79 / 38.38 | 34.80 / 18.29 | 66.66 / 49.03 | 55.77 / 34.10 |
| BIOT | Foundation Model | 53.08 / 19.71 | 37.33 / 21.73 | 55.71 / 32.92 | 48.65 / 22.82 |
| EEGPT | Foundation Model | 61.23 / 33.50 | 31.33 / 13.63 | 55.30 / 32.66 | 50.77 / 27.14 |
| LaBraM | Foundation Model | 68.00 / 42.91 | 48.42 / 35.41 | 63.89 / 45.92 | 61.11 / 41.13 |
| CBraMod | Foundation Model | 68.87 / 43.08 | 49.67 / 36.68 | 64.10 / 44.93 | 61.97 / 41.43 |
| **LEAF (Ours)** | **Foundation Model** | **70.34 / 46.06** | **49.88 / 36.78** | **71.36 / 55.78** | **64.14 / 44.98** |

#### Table 2: Benchmark Performance Across 16 Datasets (Balanced Accuracy / Cohen's Kappa, mean±std over 3 seeds)

| Paradigm | Dataset | Split | #Cls | Best Baseline (Model) | LEAF (Ours) | Delta (B.Acc / Kappa) |
|---|---|---|---|---|---|---|
| **MI** | BCIC-IV-2a | CS | 4 | 0.6369 / 0.4685 (EEGNet) | **0.6381±0.0120 / 0.4692±0.0160** | +0.12% / +0.07% |
| **MI** | OpenBMI-MI | CS | 2 | 0.8274 / 0.6387 (Conformer) | 0.8134±0.0031 / 0.6127±0.0112 | -1.40% / -2.60% |
| **MI** | BCIC-Upperlimb | CS | 3 | 0.5473 / 0.3145 (Conformer/CBra) | **0.5483±0.0038 / 0.3187±0.0057** | +0.10% / +0.42% |
| **MI** | SHU-MI | CS | 2 | 0.6403 / 0.2384 (CBraMod) | 0.6134±0.0008 / 0.2267±0.0017 | -2.69% / -1.17% |
| **MI** | HighGamma | CS | 3 | 0.7856 / 0.5838 (EEGNet) | **0.7982±0.0035 / 0.5965±0.0070** | +1.26% / +1.27% |
| **MI** | Cho2017 | CS | 2 | 0.7838 / 0.5719 (Conformer) | **0.7908±0.0060 / 0.5816±0.0120** | +0.70% / +0.97% |
| **MI** | Shin2017A | CS | 2 | 0.7054 / 0.4521 (EEGNet) | **0.7256±0.0088 / 0.4811±0.0176** | +2.02% / +2.90% |
| **MI** | PhysioNet-MI | CS | 2 | 0.7246 / 0.4487 (LaBraM) | 0.6992±0.0035 / 0.3983±0.0214 | -2.54% / -5.04% |
| **Emotion** | FACED | CS | 9 | 0.5787 / 0.4941 (CBraMod) | **0.5819±0.0023 / 0.5243±0.0430** | +0.32% / +3.02% |
| **Emotion** | SEED | CT | 3 | 0.7102 / 0.5868 (CBraMod) | 0.7011±0.0068 / 0.5543±0.0176 | -0.91% / -3.25% |
| **Emotion** | SEED-IV | CT | 4 | 0.4605 / 0.2728 (CBraMod) | **0.4630±0.0034 / 0.2754±0.0214** | +0.25% / +0.26% |
| **Emotion** | SEED-V | CT | 5 | 0.4029 / 0.2570 (CBraMod) | **0.4126±0.0023 / 0.2575±0.0430** | +0.97% / +0.05% |
| **Emotion** | SEED-VII | CT | 7 | 0.3311 / 0.2233 (CBraMod) | **0.3356±0.0012 / 0.2275±0.0430** | +0.45% / +0.42% |
| **SSVEP** | OpenBMI-SSVEP | CS | 4 | 0.9430 / 0.9253 (EEGNet) | **0.9462±0.0043 / 0.9283±0.0320** | +0.32% / +0.30% |
| **Speech** | BCIC-Speech | CT | 5 | 0.5314 / 0.4164 (TSception) | **0.5453±0.0023 / 0.4317±0.0410** | +1.39% / +1.53% |
| **Workload** | Mental Workload | CS | 2 | 0.6480 / 0.3034 (TSception) | **0.6493±0.0211 / 0.3134±0.0160** | +0.13% / +1.00% |

### Ablation Study
Table 3 investigates the contributions of individual masking components in the STR pretraining module.

#### Table 3: STR Masking Strategy Ablation (OpenBMI-MI & SEED Datasets)

| Frequency Mask | Random Mask | Causal Mask | OpenBMI-MI (B.Acc / Kappa) | SEED (B.Acc / Kappa) | Notes |
|---|---|---|---|---|---|
| ✓ |  |  | 0.8078 / 0.6195 | 0.6882 / 0.5487 | Spectral perturbation only |
| ✓ | ✓ |  | 0.7896 / 0.6017 | 0.6771 / 0.5298 | Bidirectional contextual branch only |
| ✓ |  | ✓ | 0.8033 / 0.6152 | 0.6957 / 0.5499 | Causal autoregressive branch only |
| **✓** | **✓** | **✓** | **0.8144 / 0.6287** | **0.7011 / 0.5543** | **Full STR dual-branch formulation** |

#### Table 4: Instruction Prompt Conditioning and Architectural Ablations

| Dimension | Specific Configuration | Mean Balanced Accuracy | Finding & Empirical Takeaway |
|---|---|---|---|
| **Instruction Level** | No-instruction | 0.4738 | Lack of semantic priors leads to overlapping clusters |
| **Instruction Level** | Task-only instruction | 0.4867 | Specifying the paradigm yields +1.29% accuracy |
| **Instruction Level** | **Task & Target Instruction** | **0.5004** | **Adding label names provides +1.37% further gain, tightening intra-class variance** |
| **Backbone Depth** | 8 layers / **12 layers** / 16 layers | 0.4891 / **0.5004** / 0.4962 | 12 layers optimizes transferability without overfitting |
| **Q-Former Depth** | 2 layers / **4 layers** / 6 layers | 0.4880 / **0.5004** / 0.4950 | 4 layers provides ideal bottleneck expressiveness |
| **Text Encoder** | BERT / E5 / Qwen3-Emb / **all-mpnet** | 0.4820 / 0.4912 / 0.4950 / **0.5004** | High-quality sentence transformer provides best geometric anchor |

### Key Findings
- **Semantic Guidance Restructures Neural Geometry**: Quantitative embedding metrics demonstrate that providing task and target instructions dramatically contracts intra-class variance while widening inter-class distance, aligning neural activations cleanly around their text label prototypes.
- **Spectral-Temporal Synergy in STR**: Removing either contextual or causal temporal objectives produces tangible performance drops on both MI and emotion benchmarks; the complete model combining spectral perturbation with dual temporal pathways achieves the highest cross-paradigm generalizability.
- **Superior Direct Inference Capability**: Under zero downstream fine-tuning (Direct Inference), LEAF's decoding accuracy increases monotonically as instructions become more descriptive (from 0.4738 to 0.5004), demonstrating that prompt conditioning can unlock zero-shot-like adaptation across heterogeneous datasets.
- **Compact Model Efficiency**: With only 26.42M parameters, LEAF outperforms substantially larger architectures like CBraMod and LaBraM, highlighting that structured cross-modal alignment is more parameter-effective than increasing temporal Transformer depth.

## Highlights & Insights
- **Unified Language-Conditioned Space over Discrete Classification Heads**: LEAF replaces brittle linear projection heads with textual prototype matching, allowing a single frozen backbone to handle variable label counts (2 to 9 classes) across multiple BCI paradigms seamlessly.
- **Decoupled Dual-Stream Bottleneck**: Combining FiLM-based affine parameter injection with 8 learnable latent queries establishes a dual-tier semantic bottleneck that prevents high-frequency EEG noise from overwhelming the alignment space.
- **Offline Text Encoding Overhead Elimination**: Because the text encoder is completely frozen and embeddings are pre-computed offline, LEAF introduces zero additional inference latency or training GPU memory overhead compared to pure EEG models.

## Limitations & Future Work
- **Spatial Topology Degradation from Rigid Channel Interpolation**: Forcing all inputs onto a 65-channel 10-10 montage via spatial interpolation can introduce smoothing artifacts when processing ultra-sparse recordings (e.g., 3–8 channels on consumer BCI headbands).
- **Vulnerability to Misleading Instruction Prompts**: As highlighted in the appendix, injecting incongruent prompts (e.g., prompting an MI recording with emotion labels) alters the latent geometry toward the deceptive prompt, underscoring the need for instruction verification or confidence calibration mechanisms.
- **Future Directions**: Developing montage-agnostic graph neural encoders that natively support arbitrary electrode configurations and integrating LEAF into interactive closed-loop neural speech decoders.

## Related Work & Insights
- **vs NeuroLM**: NeuroLM uses adversarial training to map quantized EEG tokens into an LLM's token space and fine-tunes generative autoregression; LEAF adopts a discriminative Q-Former design with FiLM conditioning, achieving superior transferability and faster inference with frozen text embeddings.
- **vs CBraMod / LaBraM**: While CBraMod and LaBraM innovate on spatial cross-brain masking and large-scale self-supervision, they retain conventional discrete classification heads; LEAF shows that semantic prototype alignment acts as a powerful regularizer that boosts cross-subject generalization.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ [Pioneering integration of instruction-conditioned Q-Former alignment with dual-branch spectro-temporal pretraining for BCIs]
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ [Extensive validation across 16 datasets, 5 paradigms, complete ablations, and geometric latent space analyses]
- Writing Quality: ⭐⭐⭐⭐⭐ [Exceptionally clear architectural exposition, rigorous mathematical framing, and thorough visualizations]
- Value: ⭐⭐⭐⭐⭐ [Paves the way for general-purpose, promptable EEG foundation models in real-world neural engineering]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] NeuroAtlas: Benchmarking Foundation Models for Clinical EEG and Brain-Computer Interfaces](neuroatlas_benchmarking_foundation_models_for_clinical_eeg_and_brain-computer_in.md)
- [\[NeurIPS 2026\] Handwriting Decoding as a Challenging Motor Task for EEG Foundation Models](https://en.papernotes.org/NeurIPS2026/medical_imaging/handwriting_decoding_as_a_challenging_motor_task_for_eeg_foundation_models/)
- [\[NeurIPS 2026\] B\[FM\]$^2$: Brain Foundation Model via Flow Matching with SplitUNet](https://en.papernotes.org/NeurIPS2026/medical_imaging/bfm2_brain_foundation_model_via_flow_matching_with_splitunet/)
- [\[NeurIPS 2026\] SPERA: Spherical Prior EEG Foundation Model with Geometry- and Frequency-Aware Latent Prediction](https://en.papernotes.org/NeurIPS2026/medical_imaging/spera_spherical_prior_eeg_foundation_model_with_geometry-_and_frequency-aware_la/)
- [\[NeurIPS 2026\] Beyond ViT Tokens: Masked-Diffusion Pretrained Convolutional Pathology Foundation Model](https://en.papernotes.org/NeurIPS2026/medical_imaging/beyond_vit_tokens_masked_diffusion_pretrained_convolutional_pathology_foundation/)

</div>

<!-- RELATED:END -->
