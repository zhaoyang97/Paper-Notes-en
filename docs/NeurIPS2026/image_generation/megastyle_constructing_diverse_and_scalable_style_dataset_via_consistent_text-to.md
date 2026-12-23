---
title: >-
  [Paper Note] MegaStyle: Constructing Diverse and Scalable Style Dataset via Consistent Text-to-Image Style Mapping
distinctions: [Spotlight]
description: >-
  [NeurIPS 2026][image_generation][Style Transfer] MegaStyle constructs a 1.4M consistent style dataset using T2I prompt mapping, training MegaStyle-Encoder and MegaStyle-FLUX for generalized style transfer.
tags:
  - Image Generation
  - image_generation
  - Style Transfer
  - Diffusion Models
  - Contrastive Learning
date: 2026-10-28
content_hash: 9a725a0a9b599e17
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/image_generation/megastyle_constructing_diverse_and_scalable_style_dataset_via_consistent_text-to/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/image_generation/megastyle_constructing_diverse_and_scalable_style_dataset_via_consistent_text-to/) for clean math rendering, diagrams, and cross-venue search.

# MegaStyle: Constructing Diverse and Scalable Style Dataset via Consistent Text-to-Image Style Mapping

**Conference**: NeurIPS 2026  
**arXiv**: [2604.08364](https://arxiv.org/abs/2604.08364)  
**Paper**: [https://arxiv.org/abs/2604.08364](https://arxiv.org/abs/2604.08364)  
**Code**: [https://jeoyal.github.io/MegaStyle/](https://jeoyal.github.io/MegaStyle/)  
**Area**: Image Generation  
**Keywords**: Style Transfer, Diffusion Models, Style Dataset, Contrastive Learning, Text-to-Image Generation  
**Web**: [https://en.papernotes.org/NeurIPS2026/image_generation/megastyle_constructing_diverse_and_scalable_style_dataset_via_consistent_text-to/](https://en.papernotes.org/NeurIPS2026/image_generation/megastyle_constructing_diverse_and_scalable_style_dataset_via_consistent_text-to/)  

## TL;DR
MegaStyle leverages the consistent text-to-image style mapping capability of advanced generative models to curate MegaStyle-1.4M (170K style prompts across 1.4M images), enabling style-supervised contrastive learning for the MegaStyle-Encoder and paired DiT training for the MegaStyle-FLUX transfer model.

## Background & Motivation
Image style transfer aims to synthesize stylized images that preserve the content structure specified by a user while faithfully adopting the artistic style of a reference image. Prevalent diffusion-based methods typically adopt a self-supervised training paradigm, either fine-tuning custom text embeddings and lightweight LoRA adapters on a single reference artwork, or using pre-trained vision encoders (such as CLIP) to inject style representations into cross-attention layers. However, under self-supervised training, the target image and the reference style image are identical, making it fundamentally difficult to decouple style from semantic content within the entangled feature space. This frequently leads to severe content leakage, structural copying, or superficial color-only transfer.

While paired supervision—training on image pairs that share the identical style across diverse contents—offers a principled remedy, collecting genuine style pairs at scale from the Internet is hindered by the high discriminability and multi-dimensional nature of artistic styles (even artworks by the same artist exhibit noticeable stylistic drift across periods). Earlier attempts to synthesize paired datasets, such as IMAGStyle and OmniStyle-150K, rely on pre-existing style transfer baselines to generate stylized counterparts. Unfortunately, this creates a circular dependency: baseline transfer algorithms produce unstable textures, color-bleeding artifacts, and severe intra-style discrepancies, which in turn bottleneck downstream models. Furthermore, the community lacks a reliable, dedicated style similarity metric, as off-the-shelf vision-language encoders remain heavily biased toward semantic content.

The authors observe that state-of-the-art text-to-image models (e.g., Qwen-Image) exhibit fine-grained instruction adherence, providing a reliable and consistent mapping from textual style descriptions to visual art styles across varying subjects. **Core idea: exploit the consistent text-to-image style mapping of modern generative foundation models by orthogonally combining 170K VLM-decoupled style prompts with 400K content prompts, building the large-scale MegaStyle-1.4M dataset to train a dedicated style encoder via contrastive learning and a generalized style transfer model via DiT paired supervision.**

## Method

### Overall Architecture
The MegaStyle framework consists of three synergistic stages: automated data curation, style-supervised representation learning, and paired diffusion transfer training. The curation pipeline first gathers 2M style images and 2M content images from open-source repositories. A vision-language model (Qwen3-VL) extracts structured, disentangled prompts using tailored instructions, followed by deduplication and hierarchical k-means balanced sampling to form a gallery of 170K style and 400K content prompts. Qwen-Image then synthesizes 1.4 million images via content–style prompt combinations. Finally, MegaStyle-1.4M is used to train MegaStyle-Encoder using Style-Supervised Contrastive Learning (SSCL), and to fine-tune MegaStyle-FLUX on paired images with Shifted RoPE.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Image Pool Collection<br/>2M Style Pool + 2M Content Pool"] --> B["Disentangled Prompt Curation & Balancing<br/>VLM Disentanglement + Hierarchical Clustering"]
    B --> C["Prompt Combination & Image Generation<br/>Qwen-Image Text-to-Image Style Mapping"]
    C --> D["Style-Supervised Contrastive Learning<br/>MegaStyle-Encoder for Reliable Style Metric"]
    C --> E["Paired DiT Style Transfer Model<br/>MegaStyle-FLUX with Shifted RoPE"]
    D -->|Provides Reliable Metric| F["Style Retrieval & Similarity Benchmark"]
    E -->|Generates High-Fidelity Results| G["Stable & Generalizable Style Transfer"]
```

### Key Designs

**1. Disentangled Prompt Curation & Balancing: Isolating Style from Semantic Contamination**

To prevent semantic attributes from leaking into style descriptions, Qwen3-VL is prompted with asymmetric instructions. For style images, the model extracts the overall artistic movement and decomposes it into five core visual dimensions: color distribution, lighting, artistic medium, surface texture, and brushwork, explicitly prohibiting any mention of depicted objects. For content images, the VLM describes object relationships, layout, and composition while strictly suppressing aesthetic descriptors. After extracting raw prompts, Nemo-Curator performs exact, fuzzy, and semantic deduplication to reduce the candidate pool to 1M prompts.

To prevent high-frequency categories (such as generic digital illustration) from dominating the distribution, a top-down hierarchical clustering strategy inspired by DINOv3 is applied. Text embeddings are extracted via MPNet, followed by a 4-level bottom-up k-means clustering with cluster counts $k \in \{50\text{K}, 10\text{K}, 5\text{K}, 1\text{K}\}$. For a sampling quota $M$, a shared upper bound $n$ is optimized recursively from the root:

$$\arg\min_{n} \left| M - \sum_{j} \min(n, s_j) \right|$$

where $s_j$ denotes the population of the $j$-th cluster. Propagating this budget down to the leaf nodes yields 170K balanced style prompts (covering 8,355 distinct artistic styles) and 400K content prompts, ensuring broad coverage of long-tail artistic styles.

**2. Prompt Combination & Image Generation: Synthetic Intra-Style Consistency at Scale**

Rather than applying imperfect style transfer algorithms to modify existing images, MegaStyle exploits the generative consistency of text-to-image foundation models. For each style prompt $s$, $N=8$ distinct content prompts $c_1, \dots, c_N$ are randomly paired to synthesize $N$ distinct images using Qwen-Image with FlowMatchScheduler.

Because Qwen-Image faithfully translates the identical brushwork and medium descriptions into visual attributes, the synthesized images exhibit high intra-style consistency while spanning diverse compositions and objects. The resulting MegaStyle-1.4M dataset contains 1.4 million high-resolution images across 170K fine-grained styles, bypassing the artifacts and color-only transfer inherent in previous algorithmic datasets.

**3. Style-Supervised Contrastive Learning: Purifying Representations of Content Biases**

Off-the-shelf vision-language encoders (such as CLIP and SigLIP) align visual representations with multimodal text captions dominated by semantic objects, making them prone to measuring content similarity rather than artistic style. Utilizing MegaStyle-1.4M pairs $(x_k, s_k)_{k=1}^{MN}$, the authors introduce Style-Supervised Contrastive Learning (SSCL) to fine-tune SigLIP-So400M into a dedicated MegaStyle-Encoder.

Training updates only the image encoder $\mathcal{E}_\theta$ under an 8,192 batch size. For an anchor image $x_i$ with normalized embedding $\mathbf{z}_i = \frac{\mathcal{E}_\theta(x_i)}{\|\mathcal{E}_\theta(x_i)\|_2}$, the supervised contrastive loss $\mathcal{L}_{\mathrm{scl}}$ pulls positive samples from the same style prompt $\mathcal{P}(i) = \{p \mid s_p = s_i\} \setminus \{\text{self}(i)\}$ while pushing away all negative samples $\mathcal{A}(i)$:

$$\mathcal{L}_{\mathrm{scl}} = \frac{1}{MN}\sum_{i=1}^{MN} \left( -\frac{1}{|\mathcal{P}(i)|}\sum_{p \in \mathcal{P}(i)} \log \frac{\exp(\mathbf{z}_i^\top \mathbf{z}_p / \tau)}{\sum_{a \in \mathcal{A}(i)} \exp(\mathbf{z}_i^\top \mathbf{z}_a / \tau)} \right)$$

To regularize the feature space against representation collapse, an auxiliary image–text contrastive loss $\mathcal{L}_{\mathrm{itc}}$ is incorporated using normalized text embeddings $\mathbf{t}_j = \frac{\phi(s_j)}{\|\phi(s_j)\|_2}$:

$$\mathcal{L}_{\mathrm{itc}} = \frac{1}{MN^2}\sum_{i=1}^{MN}\sum_{j=1}^{MN} \log \left( 1 + \exp(-y_{ij} \mathbf{z}_i^\top \mathbf{t}_j) \right)$$

The overall objective $\mathcal{L}_{\mathrm{sscl}} = \mathcal{L}_{\mathrm{scl}} + \mathcal{L}_{\mathrm{itc}}$ compels the encoder to disregard semantic object categories and focus exclusively on artistic medium, lighting, brushstrokes, and textures.

**4. Paired DiT Style Transfer Model: Shifted RoPE for Content-Leakage-Free Stylization**

To translate style reference images into target generations, MegaStyle-FLUX builds upon the FLUX.1-dev Diffusion Transformer (DiT). During training, two images sharing the identical style prompt are sampled: one serves as the reference style image $I_{\mathrm{ref}}$, and the other serves as the diffusion reconstruction target $I_{\mathrm{tgt}}$.

Instead of compressing the reference image into a global semantic vector, $I_{\mathrm{ref}}$ is processed via FLUX's VAE into raw visual patch tokens. These tokens are concatenated along the sequence length with the noisy target latent tokens and the target content text tokens before entering the MM-DiT backbone. To prevent attention collapse and spatial structure leakage from the reference image, Shifted RoPE is applied to the reference visual tokens, translating their 2D positional coordinates outside the target image coordinate frame. The DiT backbone is fine-tuned via LoRA (rank 128) while keeping other modules frozen.

## Key Experimental Results

### Main Results
The framework is evaluated across two core tasks: style representation retrieval on the newly curated StyleRetrieval benchmark (comprising 2,400 unseen fine-grained styles paired with 32 content prompts), and arbitrary style transfer on StyleBench (50 real-world artworks across 20 prompts).

| Task & Model | Backbone / Framework | Style Metric (mAP@1 / Style Cosine) | Content Alignment (Recall@10 / Text CLIP) | Human Style Pref. (%) | Human Text Pref. (%) |
|---|---|---|---|---|---|
| **Style Retrieval** | | **mAP@1 ↑** | **Recall@10 ↑** | — | — |
| CLIP (Zero-shot) | ViT-L | 9.29 | 31.56 | — | — |
| CSD | ViT-L | 45.60 | 79.18 | — | — |
| **MegaStyle-Encoder** | ViT-L | **87.26** | **97.61** | — | — |
| SigLIP (Zero-shot) | SoViT | 10.43 | 36.32 | — | — |
| **MegaStyle-Encoder** | SoViT | **88.46** | **97.66** | — | — |
| **Style Transfer** | | **Style Sim ↑** | **Text Sim ↑** | **Human Style ↑** | **Human Text ↑** |
| DEADiff | SD1.5 | 51.34 | 23.13 | 3.05 | 11.13 |
| Attention-Distillation | SDXL | 85.59 | 20.29 | 13.97 | 6.31 |
| InstantStyle | SDXL | 71.41 | 20.77 | 18.19 | 10.98 |
| CSGO | SDXL | 55.02 | 23.05 | 7.34 | 16.18 |
| StyleShot | SD1.5 | 63.42 | 21.79 | 15.21 | 13.69 |
| **MegaStyle-FLUX** | FLUX-DiT | 76.16 | **23.20** | **31.37** | **28.72** |

*Note*: While Attention-Distillation and InstantStyle show high numeric style cosine scores, they do so by verbatim copying of the reference image content, resulting in severely degraded text alignment; MegaStyle-FLUX provides the best trade-off, achieving the highest text alignment and commanding top human preference across both style (31.37%) and text (28.72%).

### Ablation Study
To assess the impact of dataset curation methodology on style transfer models, MegaStyle-FLUX was trained under identical configurations using JourneyDB, OmniStyle-150K, and MegaStyle-1.4M.

| Training Dataset | Dataset Size | Curation Paradigm | Style Similarity ↑ | Text Alignment ↑ | Visual Transfer Characteristics |
|---|---|---|---|---|---|
| **JourneyDB** | 4.4M | User-generated images + brief prompts | 34.56 | 21.12 | Severe intra-style discrepancy; fails to transfer basic color or texture |
| **OmniStyle-150K** | 150K | Algorithmic style transfer synthesis | 51.49 | 23.02 | Transfers basic color tones only; loses brushwork and fine artistic medium |
| **MegaStyle-1.4M (Ours)** | 1.4M | Consistent T2I prompt combinations | **76.16** | **23.20** | Captures complex nuances including impasto, ink washes, and 3D rendering |

Additionally, retraining StyleShot on FLUX demonstrates the universality of the dataset: StyleShot-FLUX trained on its native StyleGallery scores 57.06 on Style and 21.86 on Text, whereas training on MegaStyle-1.4M elevates performance to 67.73 on Style and 23.27 on Text.

### Key Findings
- **Synthetic T2I Consistency Outperforms Cascaded Algorithmic Synthesis**: Training style transfer models on algorithmic datasets (such as OmniStyle-150K) compounds baseline artifacts, whereas synthetic pairs generated via consistent text-to-image prompts offer clean, artifact-free supervision.
- **Vision-Language Encoders Suffer from Severe Content Entanglement**: Off-the-shelf SigLIP achieves only 10.43% mAP@1 on StyleRetrieval due to semantic bias. Supervised contrastive fine-tuning on MegaStyle-1.4M elevates mAP@1 to 88.46%, demonstrating effective disentanglement of style from semantic content.
- **Shifted RoPE Prevents Reference Structural Copying**: Directly feeding reference visual tokens into DiT backbones causes attention bias and structural leakage; spatial coordinate shifting effectively restricts attention to style distribution transfer.

## Highlights & Insights
- **Inverting Generative Consistency as a Scalable Data Engine**: Rather than struggling with the limitations of existing transfer models to generate training data, the authors leverage the stability of modern T2I models under identical style descriptions as a clean data curation engine.
- **Hierarchical Clustering Preserves Long-Tail Artistic Diversity**: The 4-level MPNet hierarchical sampling prevents the dataset from degenerating into common digital art styles, preserving 8,355 distinct artistic movements.
- **Unified Representation and Generation Pipeline**: By releasing both a high-accuracy style encoder (MegaStyle-Encoder) and a high-fidelity transfer model (MegaStyle-FLUX), the work provides both generation and evaluation tools for the community.

## Limitations & Future Work
- **VLM Descriptor Granularity Bottlenecks**: Vision-language models occasionally default to generic descriptions when encountering highly obscure or hybrid art movements, limiting style prompt fidelity.
- **Generative Prior Concept Biases**: Foundation T2I models exhibit cultural association biases; for instance, "Japanese painting" style prompts frequently trigger automatic generation of kimono or Edo-period motifs regardless of neutral content prompts.
- **Scaling Up**: Future iterations aim to refine prompt templates and expand the dataset to the 10-million sample scale.

## Related Work & Insights
- **vs OmniStyle-150K / IMAGStyle**: Earlier efforts generate training pairs by cascading legacy transfer baselines (e.g., CSGO, StyleShot, B-LoRA), inheriting their visual artifacts; MegaStyle generates clean pairs directly via text-to-image foundation models.
- **vs CSD (CLIP Style Descriptors)**: CSD fine-tunes CLIP on WikiArt using artist-level labels, which suffer from substantial intra-artist stylistic variation; MegaStyle-Encoder trains on strictly consistent prompt-based pairs, achieving superior style retrieval precision.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ [Pioneers the use of T2I style consistency for scalable, paired dataset curation]
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ [Comprehensive evaluations across retrieval, generation, human preference, and cross-dataset ablations]
- Writing Quality: ⭐⭐⭐⭐⭐ [Clear structural organization, thorough mathematical formulation, and detailed pipeline documentation]
- Value: ⭐⭐⭐⭐⭐ [Provides a 1.4M dataset, an effective style encoder, and a robust DiT transfer baseline for the style transfer community]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[CVPR 2026\] Mixture of Style Experts for Diverse Image Stylization](../../CVPR2026/image_generation/mixture_of_style_experts_for_diverse_image_stylization.md)
- [\[ECCV 2026\] Learning to Stylize by Learning to Destylize: A Scalable Paradigm for Supervised Style Transfer](https://en.papernotes.org/ECCV2026/image_generation/learning_to_stylize_by_learning_to_destylize_a_scalable_paradigm_for_supervised_/)
- [\[ECCV 2026\] CHARTSTYLE-100K: A Large-Scale Dataset for Structured Visualization Style Transfer](https://en.papernotes.org/ECCV2026/image_generation/chartstyle-100k_a_large-scale_dataset_for_structured_visualization_style_transfe/)
- [\[CVPR 2026\] A Style is Worth One Code: Unlocking Code-to-Style Image Generation with Discrete Style Space](../../CVPR2026/image_generation/a_style_is_worth_one_code_unlocking_code-to-style_image_generation_with_discrete.md)
- [\[ECCV 2026\] UniCSG: Unified High-Fidelity Content-Constrained Style-Driven Generation via Staged Semantic and Frequency Disentanglement](https://en.papernotes.org/ECCV2026/image_generation/unicsg_unified_high-fidelity_content-constrained_style-driven_generation_via_sta/)

</div>

<!-- RELATED:END -->
