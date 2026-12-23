---
title: >-
  [Paper Note] BreastGPT: A Multimodal Large Language Model for the Full Spectrum of Breast Cancer Clinical Routine
description: >-
  [EMNLP 2026][Medical Imaging][medical multimodal large language model] Addressing the limitation of existing medical vision-language models confined to isolated modalities and narrow clinical stages, BreastGPT introduces an end-to-end multimodal large language model spanning screening, diagnosis, and treatment planning, integrating a dual-branch visual architecture with training-free concept-coverage token compression to unify standard radiology and gigapixel pathology.
tags:
  - "EMNLP 2026"
  - "Medical Imaging"
  - "medical multimodal large language model"
  - "breast cancer clinical workflow"
  - "dual-branch visual encoding"
  - "concept-preserving token compression"
  - "BreastStage benchmark"
content_hash: 864e484121e9faed
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/EMNLP2026/medical_imaging/breastgpt_a_multimodal_large_language_model_for_the_full_spectrum_of_breast_canc/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/EMNLP2026/medical_imaging/breastgpt_a_multimodal_large_language_model_for_the_full_spectrum_of_breast_canc/) for clean math rendering, diagrams, and cross-venue search.

# BreastGPT: A Multimodal Large Language Model for the Full Spectrum of Breast Cancer Clinical Routine

**Conference**: EMNLP 2026  
**Paper**: [ACL Anthology](https://aclanthology.org/2026.emnlp-main.740/)  
**Code**: [https://yangyy-liu.github.io/BreastGPT.io](https://yangyy-liu.github.io/BreastGPT.io)  
**Area**: Medical Imaging  
**Keywords**: medical multimodal large language model, breast cancer clinical workflow, dual-branch visual encoding, concept-preserving token compression, BreastStage benchmark  
**Web**: [https://en.papernotes.org/EMNLP2026/medical_imaging/breastgpt_a_multimodal_large_language_model_for_the_full_spectrum_of_breast_canc/](https://en.papernotes.org/EMNLP2026/medical_imaging/breastgpt_a_multimodal_large_language_model_for_the_full_spectrum_of_breast_canc/)  

## TL;DR
Addressing the limitation of existing medical vision-language models confined to isolated modalities and narrow clinical stages, BreastGPT introduces an end-to-end multimodal large language model spanning screening, diagnosis, and treatment planning, integrating a dual-branch visual architecture with training-free concept-coverage token compression to unify standard radiology and gigapixel pathology.

## Background & Motivation
Breast cancer remains the most prevalent and life-threatening malignancy affecting women worldwide. In actual clinical practice, patient care is not an isolated diagnostic verdict, but an interconnected clinical continuum spanning screening, diagnosis, and treatment planning. Each stage relies on distinct imaging evidence and pursues unique clinical objectives: screening prioritizes early triage and risk categorization across broad populations, primarily using mammography, breast ultrasound (BUS), and opportunistic chest CT; diagnosis shifts toward fine-grained tumor characterization and staging, where multiparametric MRI (mpMRI) is essential for assessing lesion morphology, dynamic contrast enhancement kinetics, and malignancy risk; treatment planning requires tumor biology characterization and therapy response prediction, where gigapixel whole-slide histopathology images (WSIs) provide critical evidence for histological subtyping, grading, and molecular biomarker profiling. This workflow continuum requires an AI model to uniformly process heterogeneous imaging modalities while adhering to stage-specific clinical reasoning styles.

However, existing artificial intelligence systems for breast oncology remain severely fragmented. Domain-specific models are predominantly tailored to a single imaging modality—such as VersaMammo for mammography, BUS-CoT for ultrasound, and MOME for MRI—preventing cross-stage clinical reasoning across the full patient journey. Meanwhile, generalist medical multimodal large language models (e.g., LLaVA-Med, HuatuoGPT-Vision, and HealthGPT) focus broadly on cross-specialty coverage rather than disease-specific workflow depth; they struggle to adhere to standardized clinical reporting frameworks (such as ACR BI-RADS guidelines) and lack 3D volumetric grounding capabilities. A fundamental engineering challenge lies in the immense scale gap across modalities: while standard radiological images require only a few hundred tokens, a gigapixel WSI at 20× or 40× magnification routinely yields tens of thousands of image patches, which drastically exceeds the context window of modern LLMs. Naive uniform pooling or random tile sampling inevitably eliminates sparse but diagnostically decisive morphological clues, such as mitotic figures or localized micro-invasion.

To overcome the fragmentation across clinical stages and imaging scales, this work introduces BreastStage—a large-scale, workflow-aligned instruction corpus encompassing 17 sub-datasets, 5 imaging modalities, and 1.86 million instruction-following pairs across 136 task templates—along with BreastStage-Bench, a held-out benchmark constructed with board-certified breast specialists. **Core idea: Build BreastGPT, a unified multimodal large language model for the full breast cancer clinical workflow, utilizing a resolution-gated dual-branch visual encoder to decouple standard radiology from gigapixel pathology, and introducing a training-free concept-coverage visual token compression algorithm that distills visual inputs into a fixed 128-token budget for unified reasoning across screening, diagnosis, and treatment.**

## Method

### Overall Architecture
BreastGPT is built upon Qwen3-VL-8B-Instruct as its multimodal language model foundation, creating a unified architecture that eliminates task-specific heads by dynamically switching clinical reasoning personas via stage-aware system prompts. Given multimodal patient images and text instructions, BreastGPT adaptively generates closed-ended categorical choices, open-ended clinical rationales, 2D/3D grounded bounding boxes, and comprehensive ACR BI-RADS-structured medical reports.

The inference pipeline consists of four main stages: First, input clinical prompts are coupled with stage-aware system prompts corresponding to one of three clinical personas (screening radiologist, diagnostic radiologist, or breast oncologist/pathologist). Second, a modality-aware resolution gating module routes input images: standard radiological examinations (2D BUS, mammography, and 3D CT/MRI volumetric sequences) are directed to the native ViT Standard Branch, while extreme-resolution whole-slide pathology images (WSIs) are routed to the specialized GigaPixel Branch. Third, the GigaPixel branch extracts patch representations and performs long-range context aggregation using dilated sparse self-attention (LongNet) to capture both cellular details and tissue architecture. Finally, a universal concept-based token selector compresses feature sequences from either branch down to a fixed budget of $k=128$ representative visual tokens, which are injected into the LLM alongside the textual prompt to produce the clinical response.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Multimodal Patient Inputs & Clinical Queries<br/>BUS / Mammography / CT / MRI / WSI"] --> B["Resolution Gating & Stage Persona Router<br/>Automated branch routing and role-conditioned prompt"]
    B -->|Radiological Studies| C["Standard Visual Encoder Branch<br/>Native Qwen3-VL ViT for anatomical structures"]
    B -->|Gigapixel Pathology WSI| D["GigaPixel Pathology Branch<br/>Frozen CONCHv1.5 patch embedding extraction"]
    D --> E["Long-Range Tissue Context Aggregation<br/>2-layer LongNet dilated attention with exponential schedule"]
    C --> F["Concept-Coverage Token Compression Selector<br/>Maximizing text-vision alignment and visual diversity"]
    E --> F
    F --> G["Unified Visual Context Injection (k=128)<br/>Eliminating cross-modality token budget mismatches"]
    G --> H["Unified LLM Autoregressive Generation<br/>Stage-aware System Prompt conditioning"]
    H --> I["Clinical Output<br/>Closed VQA / Open VQA / Bounding Boxes / Structured Reports"]
```

### Key Designs

**1. Workflow-Aligned Task Formulation and Role-Conditioned System Prompting: Unifying 136 Clinical Tasks**

Rather than treating breast imaging as isolated classification or segmentation benchmarks, BreastGPT maps tasks into three sequential clinical stages: Screening (1,075,092 pairs), Diagnosis (680,409 pairs), and Treatment Planning (100,567 pairs). In screening tasks, the model adopts the persona of an expert screening radiologist, maintaining high sensitivity to subtle lesions, fibroglandular tissue density (FGT), and background parenchymal enhancement (BPE). In diagnosis tasks, it transitions to a diagnostic radiologist, interpreting lesion morphology, dynamic DCE-MRI kinetic curves (initial rise and delayed washout), and assigning BI-RADS categories. In treatment tasks, it operates as a breast oncologist and pathologist, extracting histological grades, Nottingham scores, lymph node metastases, and molecular subtypes (ER, PR, HER2, Ki-67). All tasks share a single set of model parameters, achieving dynamic task routing purely through structured system prompt templates (Persona + Transition + Modality-specific Task Instruction) without requiring auxiliary classification heads.

**2. Dual-Branch Visual Architecture Decoupling Radiology and Gigapixel Pathology: Bridging Extreme Scale Gaps**

Clinical breast imaging spans extreme physical resolutions: radiology captures macroscopic organs at millimeter scales, while digital histopathology captures cellular atypia at sub-micron scales ($20\times/40\times$ magnification, up to $100{,}000 \times 100{,}000$ pixels). Standard inputs are processed directly by Qwen3-VL's native ViT. For pathology WSIs, BreastGPT introduces a dedicated GigaPixel pipeline: non-overlapping $512 \times 512$ patches are first encoded into 512-dimensional embeddings $\{p_1, \dots, p_N\}$ using a frozen CONCH v1.5 computational pathology foundation model ($N$ reaching tens of thousands). Subsequently, a trainable 2-layer LongNet dilated attention encoder with an exponentially growing dilation schedule aggregates local cellular atypia with global architectural tissue organization. This allows the model to capture slide-wide tumor-stroma interfaces and micro-invasive fronts without incurring the prohibitive $O(N^2)$ memory and computation bottlenecks of standard dense self-attention.

**3. Universal Concept-Preserving Visual Token Selector: Submodular Optimization Under Fixed Token Budgets**

To bridge the severe token-budget discrepancy between multi-slice 3D radiological volumes and gigapixel WSI patch sequences without overflowing the LLM context window, BreastGPT adapts the multimodal coverage maximization framework as a training-free token selector. Given projected visual token embeddings $X = \{x_i\}_{i=1}^N$ and text instruction tokens $\{t_j\}_{j=1}^M$, the selector identifies an optimal subset $S \subset \{1, \dots, N\}$ of fixed size $|S| = k = 128$ by maximizing a dual coverage objective:

$$f(S) = \frac{1}{M}\sum_{j=1}^M \max_{i \in S} \text{sim}(t_j, x_i) + \alpha \frac{1}{N}\sum_{j=1}^N \max_{i \in S} \text{sim}(x_j, x_i)$$

where $\text{sim}(\cdot, \cdot)$ denotes temperature-calibrated cosine similarity and $\alpha$ balances query relevance against visual representativeness. The first term (Text-Vision coverage) favors visual tokens aligned with the clinical instruction (e.g., anchoring calcification clusters or mass margins mentioned in the prompt), while the second term (Vision-Vision coverage) acts as a facility location submodular regularizer that enforces global representative coverage across the entire tissue slide, preventing the selected tokens from collapsing into a single salient region. Because $f(S)$ is monotone submodular, a greedy algorithm achieves a guaranteed $(1 - 1/e)$ approximation in $O(kN)$ time, providing a robust, training-free compression mechanism that avoids the instability and overfitting of learned resamplers.

### Loss & Training
BreastGPT is optimized using a progressive two-stage supervised fine-tuning (SFT) strategy using AdamW with a cosine learning rate schedule (initial learning rate $1 \times 10^{-5}$, warmup ratio 0.03) across 32 NVIDIA H100 GPUs with DeepSpeed ZeRO-2 and FlashAttention-2 in bfloat16 precision:
- **Stage 1 (Visual Front-End Warm-up)**: The LLM backbone and CONCH encoder remain frozen, while the ViT, resolution gating, WSI aligner projection, and LongNet modules are trained for 1 epoch on the closed-ended VQA subset of BreastStage to align cross-modal feature spaces.
- **Stage 2 (End-to-End SFT)**: With CONCH kept frozen, the LLM backbone, ViT, and all projection adapters are unfrozen and trained for 2 epochs across all 16 multimodal task splits (closed VQA, open VQA, lesion grounding, and structured report generation). The maximum sequence length is set to 10,000 tokens, 3D CT/MRI volumes are capped at $384 \times 384 \times 48$, and visual inputs are compressed to $k=128$ tokens by the selector.

## Key Experimental Results

### Main Results
On the BreastStage-Bench test suite (12,182 records with strict patient-level separation), BreastGPT was benchmarked against 21 leading models spanning proprietary frontier systems, general-purpose open-source VLMs, and specialized medical vision-language assistants. Performance was measured via closed-ended choice accuracy (%) and open-ended normalized score (%: weighted composite of 0.5×BERTScore + 0.25×BLEU-4 + 0.25×ROUGE-1).

| Model Family | Model | Params | Screening Closed (%) | Diagnosis Closed (%) | Treatment Closed (%) | Overall Closed Avg (%) | Overall Open Avg (%) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Proprietary | GPT-5.4 | – | 63.35 | 54.07 | 35.19 | 54.00 | 53.58 |
| Proprietary | Claude-opus-4-6 | – | 53.07 | 30.53 | 33.61 | 41.23 | 42.97 |
| Proprietary | Gemini-3.1-Pro | – | 59.69 | 44.04 | 45.49 | 51.32 | 46.16 |
| Open-Source | Qwen2.5-VL | 7B | 54.41 | 31.86 | 42.46 | 44.24 | 46.55 |
| Open-Source | Qwen3-VL | 8B | 56.88 | 40.62 | 40.97 | 47.93 | 44.89 |
| Open-Source | InternVL3.5 | 8B | 50.06 | 37.01 | 48.71 | 45.41 | 53.64 |
| Medical VLM | Lingshu | 7B | 58.17 | 37.36 | 55.13 | 50.44 | 50.26 |
| Medical VLM | HuatuoGPT-V | 7B | 49.82 | 30.82 | 47.17 | 42.89 | 51.71 |
| SFT Baseline | Qwen3-VL (SFT, 32-tile) | 8B | 73.22 | 68.88 | 57.19 | 68.21 | 88.24 |
| **Ours** | **BreastGPT (learn)** | 8B | 74.93 | 69.22 | 64.20 | 70.64 | 85.95 |
| **Ours** | **BreastGPT (cluster)** | 8B | **80.47** | **75.52** | **66.25** | **75.66** | **89.92** |

Proprietary models struggled particularly on mammography diagnosis, where Claude scored in the single digits to high teens (e.g., 7.66% on Claude-opus-4-6), demonstrating that generic web pretraining fails to acquire specialized BI-RADS clinical reasoning. BreastGPT (cluster) surpassed GPT-5.4 by 21.66% in closed VQA accuracy and achieved an open VQA score of 89.92% (compared to <55% for all baseline families). Furthermore, in 3D lesion grounding on CT and MRI volumes, BreastGPT was the only model capable of generating valid 3D volumetric bounding boxes, achieving 33.49% IoU on MRI (whereas all 21 baselines failed to produce dimensionally compatible 3D boxes, scoring 0%).

### Ablation Studies

Comprehensive ablation studies were conducted on the GigaPixel branch components, selector designs, and visual token budgets $k$:

**Table 1: Ablation of GigaPixel WSI Branch Components (Histopathology Tasks)**

| Configuration | Closed VQA Acc (%) | Caption BERTScore | Caption BLEU | Caption ROUGE-1 |
| :--- | :---: | :---: | :---: | :---: |
| Native ViT (32 random patches) | 60.41 | 0.81 | 0.021 | 0.205 |
| CONCH + Average Pooling (w/o LongNet) | 50.90 | 0.79 | 0.015 | 0.178 |
| CONCH + LongNet + Heuristic Truncation | 60.40 | 0.82 | 0.024 | 0.219 |
| CONCH + LongNet + V-V Only Coverage | 69.40 | 0.86 | 0.033 | 0.248 |
| **CONCH + LongNet + T-V + V-V Coverage (Full)** | **71.38** | **0.88** | **0.038** | **0.267** |

**Table 2: Visual Token Budget $k$ Sweep on Efficiency and Accuracy (WSI with 5,987 Patches)**

| Budget $k$ | Total Input Tokens | Prefill Latency (ms) | Selector Latency (ms) | Decode Latency (ms/tok) | Peak VRAM (GB) | BUS Closed (%) | Mammo Closed (%) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 145 | 57.9 | 0.4 | 42.6 | 16.96 | 60.21 | 43.41 |
| 8 | 152 | 67.3 | 0.9 | 45.9 | 16.96 | 75.32 | 60.43 |
| 32 | 176 | 89.4 | 2.6 | 48.0 | 16.96 | 86.17 | 74.05 |
| 64 | 208 | 123.1 | 4.8 | 54.5 | 16.96 | 86.81 | 74.69 |
| **128 (Default)** | **272** | **191.4** | **9.3** | **68.2** | **16.97** | **86.81** | **75.00** |
| 512 | 656 | 605.7 | 36.1 | 150.7 | 16.98 | 86.81 | 74.47 |
| No Limit (Full Patches) | 5,144 | 5,512.6 | — | 1,129.5 | 17.95 | — | — |

### Key Findings
- **Contextual Aggregation is Essential for WSI Understanding**: Relying on 32 random patches samples less than 1% of a typical breast WSI, leading to poor subtyping accuracy. Incorporating CONCH + LongNet improved closed-ended accuracy by 9.5 points over average pooling, proving that long-range dilated attention preserves essential tissue architectural context.
- **Submodular Concept Coverage Outperforms Learned Cross-Attention**: The training-free greedy cluster selector beat the learnable Perceiver Resampler-style selector (BreastGPT learn) by 5.02 points on closed VQA and 3.97 points on open VQA, showing that submodular diversity optimization reliably extracts representative tokens without training instability.
- **Operating Budget Saturates at $k=128$**: Radiological accuracy plateaus by $k=32 \sim 64$, while grounding tasks recover over 99% of their performance by $k=128$. Compared to feeding uncompressed patches into the LLM, setting $k=128$ reduces prefill time from 5.5 s to 191 ms (a $33\times$ speedup) with negligible selector overhead (9.3 ms), enabling comfortable deployment within a single 24GB GPU envelope.

## Strengths & Insights
- **Workflow-Centric Paradigm Shift**: Rather than focusing on narrow diagnostic benchmarks, BreastGPT pioneers an end-to-end framework reflecting real-world breast oncology routines from screening triage to surgical and systemic planning.
- **Submodular Multi-scale Visual Compression**: Formulating token selection as submodular coverage maximization bridges gigapixel computational pathology and macroscopic radiology under a unified token budget, completely avoiding out-of-memory crashes.
- **Native 3D Volumetric Medical Grounding**: BreastGPT successfully addresses 3D spatial grounding for volumetric CT and multiparametric MRI, predicting accurate 6D coordinates $[x_{\min}, y_{\min}, z_{\min}, x_{\max}, y_{\max}, z_{\max}]$.

## Limitations & Future Work
- **Lack of Patient-Level Longitudinal Trajectories**: While BreastStage covers all three clinical stages, samples are predominantly curated from cross-sectional cohorts rather than multi-year follow-ups of the exact same patients, partially limiting longitudinal disease tracking.
- **Direct Molecular Biomarker Inference Challenges**: Case analyses highlight that predicting molecular markers (e.g., HER2 status, ER/PR expression, Ki-67 proliferation index) purely from H&E morphological slides without paired immunohistochemistry (IHC) stain images remains prone to uncertainty.
- **Clinical Validation and Prospective Governance**: As a research prototype, BreastGPT has not been evaluated in prospective clinical trials; practical integration requires safety guardrails, confidence calibration, and electronic health record (EHR) multimodal fusion.

## Related Work & Inspiration
- **vs VersaMammo / BUS-CoT / MOME**: These works focus strictly on single modalities (mammography, ultrasound, or MRI) in isolation. BreastGPT unifies all five modalities into a single foundation model and evaluates their joint reasoning across the patient journey.
- **vs LLaVA-Med / HuatuoGPT-Vision**: Conventional medical VLMs target broad biomedical Q&A but lack fine-grained adherence to clinical guidelines (such as ACR BI-RADS reporting templates) and cannot natively ingest 3D volumes or gigapixel WSIs.

## Score
- Novelty: ⭐⭐⭐⭐⭐ First workflow-aligned multimodal LLM for breast cancer care, featuring an innovative dual-branch architecture and submodular token compression.
- Experimental Rigor: ⭐⭐⭐⭐⭐ Massive curation of 1.86M QA pairs across 17 sub-datasets and 5 modalities, validated against 21 competitive baselines with thorough ablations.
- Writing Quality: ⭐⭐⭐⭐⭐ Highly coherent, clinically rigorous, and accompanied by exhaustive appendix details on task schemas, prompts, and expert audits.
- Impact: ⭐⭐⭐⭐⭐ Serves as a landmark blueprint for bridging radiology and computational pathology in oncology AI foundation models.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[CVPR 2026\] OralGPT-Omni: A Versatile Dental Multimodal Large Language Model](../../CVPR2026/medical_imaging/oralgpt-omni_a_versatile_dental_multimodal_large_language_model.md)
- [\[CVPR 2026\] MedMO: Grounding and Understanding Multimodal Large Language Model for Medical Images](../../CVPR2026/medical_imaging/medmo_grounding_and_understanding_multimodal_large_language_model_for_medical_im.md)
- [\[ICLR 2026\] CerebraGloss: Instruction-Tuning a Large Vision-Language Model for Fine-Grained Clinical EEG Interpretation](../../ICLR2026/medical_imaging/cerebragloss_instruction-tuning_a_large_vision-language_model_for_fine-grained_c.md)
- [\[CVPR 2026\] MLLM-HWSI: A Multimodal Large Language Model for Hierarchical Whole Slide Image Understanding](../../CVPR2026/medical_imaging/mllm-hwsi_a_multimodal_large_language_model_for_hierarchical_whole_slide_image_u.md)

</div>

<!-- RELATED:END -->
