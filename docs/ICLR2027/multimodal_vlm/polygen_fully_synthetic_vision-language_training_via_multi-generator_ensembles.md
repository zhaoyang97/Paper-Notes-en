---
title: >-
  [Paper Note] PolyGen: Fully Synthetic Vision-Language Training via Multi-Generator Ensembles
description: >-
  [ICLR 2027][Multimodal VLM][Synthetic Data] PolyGen trains CLIP from scratch on fully synthetic data via a 4-generator heterogeneous diffusion ensemble, programmatic hard negatives, and a curriculum scheduler, outperforming SynthCLIP by +19.0% Delta_MTL.
tags:
  - ICLR 2027
  - Multimodal VLM
  - Synthetic Data
  - Contrastive Learning
  - Hard Negative Mining
date: 2026-12-19
content_hash: 2b39d20fec1d76e3
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/multimodal_vlm/polygen_fully_synthetic_vision-language_training_via_multi-generator_ensembles/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/multimodal_vlm/polygen_fully_synthetic_vision-language_training_via_multi-generator_ensembles/) for clean math rendering, diagrams, and cross-venue search.

# PolyGen: Fully Synthetic Vision-Language Training via Multi-Generator Ensembles

**Conference**: ICLR 2027  
**arXiv**: [2602.01370](https://arxiv.org/abs/2602.01370)  
**OpenReview**: [https://openreview.net/forum?id=XmV6XsPvQr](https://openreview.net/forum?id=XmV6XsPvQr)  
**Area**: Multimodal VLM  
**Keywords**: Synthetic Data, Vision-Language Models, Multi-Generator Ensemble, Contrastive Learning, Hard Negative Mining  
**Web**: [https://en.papernotes.org/ICLR2027/multimodal_vlm/polygen_fully_synthetic_vision-language_training_via_multi-generator_ensembles/](https://en.papernotes.org/ICLR2027/multimodal_vlm/polygen_fully_synthetic_vision-language_training_via_multi-generator_ensembles/)  

## TL;DR
PolyGen trains vision-language models from scratch on fully synthetic data by combining a heterogeneous four-generator diffusion ensemble ("Diversity Experts" + "Recognizability Experts") with programmatic hard negatives and a linear curriculum scheduler, achieving a +19.0% aggregate multi-task gain ($\Delta_{MTL}$) over the single-source SynthCLIP baseline under an identical 500k image budget and up to +9.1% ($\Delta_{MTL}^{HN}$) on compositional benchmarks.

## Background & Motivation
Vision-language models (VLMs) such as CLIP and ALIGN derive their zero-shot transferability from billions of web-scraped image-text pairs, yet this paradigm faces mounting bottlenecks from finite high-quality human data alongside noise, societal bias, privacy, and copyright liabilities. Fully synthetic pipelines powered by text-to-image (T2I) diffusion models (e.g., SynthCLIP) promise scalable and controllable alternatives, but models trained solely on synthetic images still lag behind real-data counterparts—a persistent "Synthetic Gap." Prior scaling studies (Fan et al.) traced this gap to an inherent diversity-versus-recognizability trade-off inside any single generator: older diffusion backbones like Stable Diffusion v1.5 produce wide semantic variance at the cost of perceptual artifacts and weaker prompt alignment, whereas modern distilled models like SDXL-Turbo and SANA-1.6B achieve high photorealism and prompt adherence while suffering from mode collapse and narrow stylistic support.

A deeper tension arises when a VLM is trained exclusively on one generator's output: the encoder inevitably exploits low-level, generator-specific shortcuts—such as recurring texture patterns or frequency-domain spectral fingerprints—rather than learning abstract semantic features that transfer to open-world tasks. Compounding this issue, standard contrastive objectives collapse into "bag-of-words" matching driven by object co-occurrence rather than fine-grained compositional reasoning over attributes, spatial relations, or object substitutions. Yet naively injecting hard negatives from the start of training injects noisy gradients that destabilize early coarse semantic clustering.

Instead of scaling up sample volume from a single generative backbone, PolyGen rethinks synthetic pretraining along two axes: manifold coverage and training curriculum. **Core idea: grounded in the Generator-Invariance Hypothesis, reallocate a fixed image budget from unique single-source captions to multi-positive renderings across an architecturally heterogeneous diffusion ensemble to marginalize generator-specific artifacts, paired with structured dual-LLM programmatic hard negatives and a linear curriculum scheduler to build fine-grained compositional rigor.**

## Method

### Overall Architecture
PolyGen (Polylithic Generation Framework) is an end-to-end synthetic vision-language pretraining pipeline organized into two stages: Polylithic Synthesis and Curriculum-Based Contrastive Training. In Stage 1, a dual-LLM system generates base captions and single-axis counterfactual hard negatives from the MetaCLIP Concept Bank and curated semantic axes, and four architecturally distinct diffusion models render every caption pair into multi-view positive and negative images. In Stage 2, a ViT-B/16 CLIP model is trained from scratch under a fixed image budget using multi-positive alignment, optional image-to-image invariance regularization, a TripletCLIP-based hard negative loss, and a linear curriculum scheduler backed by a leftover queue.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["MetaCLIP Concept Bank + 8 Semantic Axes"] --> B["Structured Dual-LLM Caption Pair Synthesis<br/>Mistral generates T+ / Llama 3.1 generates T-"]
    B --> C["Heterogeneous Multi-Generator Synthesis Ensemble<br/>Diversity Experts SD1.5/SD2 + Recognizability Experts SDXLT/SANA"]
    C --> D["Multi-Positive and Image-to-Image Invariance Objectives<br/>L_MP cross-view alignment + L_I2I strips spectral artifacts"]
    C --> E["Hard Negative Objective and Curriculum Scheduler<br/>p: 0→0.5 linear ramp + Leftover Queue + TripletCLIP L_HN"]
    D --> F["ViT-B/16 CLIP Trained from Scratch"]
    E --> F
```

### Key Designs

**1. Structured Dual-LLM Caption Pair Synthesis: Replace unconstrained rewriting with single-axis counterfactuals to prevent semantic drift**

Conventional synthetic captioning relies on open-ended prompting, which leaves concept coverage unbalanced and makes subsequent hard-negative editing prone to logical contradictions. PolyGen adopts a constructive pipeline: Mistral-v0.2-7B (matching SynthCLIP for fair comparison) generates base captions conditioned on a control tuple of a primary concept from the MetaCLIP Concept Bank and a designated semantic modification axis, followed by MetaCLIP balanced sampling (threshold $t=30$, compressing 100M deduplicated initial captions to 13.1M before uniform downsampling) to flatten head-concept skew. Through two-round confusion-matrix verification across LLMs and T2I models, the authors pruned "Texture" (poorly edited by Llama) and "Size" (poorly rendered by SDXL-Turbo) from ten candidates, retaining eight axes: Lighting, Material, Perspective, Color, Background, Position, Style, and Concept ("change of subject").

For counterfactual hard negatives, PolyGen uses Llama-3.1-8B, selected after a five-LLM majority-vote attribute recovery benchmark where it reached 74% accuracy versus 61% for Mistral-v0.2 and 67% for Qwen 2.5. Given the base caption, concept, and target axis, Llama is instructed to alter only the specified semantic dimension while preserving sentence syntax and coherently adapting contextually dependent words, avoiding the syntactic absurdities of rigid rule-based word swapping.

**2. Heterogeneous Multi-Generator Synthesis Ensemble: Pair metric-selected diversity and recognizability experts to break single-model bias**

Every single diffusion model covers only a biased slice of the visual manifold—2D FFT spectral profiling shows that diffusion generators act as low-pass filters with distinct frequency roll-offs (most steeply in distilled SDXL-Turbo). To compare candidate backbones in open-vocabulary contrastive learning without fixed class labels, PolyGen adapts Recognizability as expected CLIPScore and defines cluster-based Diversity as the mean intra-cluster standard deviation of image embeddings across $K=1000$ caption-embedding clusters:

$$
R(\mathcal{D}) = \frac{1}{|\mathcal{D}|} \sum_{(x,t) \in \mathcal{D}} \text{CLIPScore}(f_{img}(x), f_{txt}(t)), \quad D(\mathcal{D}) = \frac{1}{K} \sum_{k=1}^{K} \sqrt{\frac{1}{|\mathcal{D}_k|} \sum_{x \in \mathcal{D}_k} \| f_{img}(x) - \mu_k \|^2}
$$

Guided by this plane, PolyGen combines four architecturally distinct diffusion models: Stable Diffusion v1.5 and v2 serve as "Diversity Experts" (lower FID, broad intra-concept variance), while SDXL-Turbo and SANA-1.6B serve as "Recognizability Experts" (higher CLIPScore and TIFA, strong prompt adherence). Rendering each caption pair across all four engines reallocates the fixed image budget from more unique captions to multi-source views of each concept, forcing the visual encoder to marginalize out architecture-specific spectral fingerprints and lock onto the shared semantic signal.

**3. Multi-Positive and Image-to-Image Invariance Objectives: Pull cross-generator views together to purify abstract semantics**

To exploit up to $n^+=4$ positive images per caption, PolyGen adopts a multi-positive contrastive loss $\mathcal{L}_{MP}$ that distributes soft target probability uniformly ($1/n^+$) across all images rendered from the same prompt, aligning the text representation with the semantic centroid of the ensemble manifold. Beyond cross-modal alignment, PolyGen evaluates an explicit image-to-image contrastive regularizer $\mathcal{L}_{I2I}$: for each anchor image in a batch, the remaining $n^+-1$ images from the same caption receive uniform target weight $p_{i,j} = 1/(n^+-1)$ under cross-entropy:

$$
\mathcal{L}_{I2I} = -\frac{1}{N} \sum_{i \in I} \sum_{j \in I \setminus \{i\}} p_{i,j} \log \frac{\exp(s(i,j)/\tau)}{\sum_{k \in I \setminus \{i\}} \exp(s(i,k)/\tau)}
$$

This term acts as a "semantic purist" regularizer: it strips away low-level textural shortcuts and generator-specific cues, trading off linear-probing accuracy in exchange for substantially stronger open-world zero-shot transfer.

**4. Hard Negative Objective and Curriculum Scheduler: Filter noisy text-to-image negatives while resolving the stability-plasticity trade-off**

Evaluating T2I visual grounding with Qwen 2.5 VL reveals that even strong diffusion models accurately depict fine-grained hard-negative attribute shifts only 25%–38% of the time (compared to 74% on the text side). Including hard negatives in standard CLIP therefore corrupts training via noisy text-to-negative-image comparisons ($T^+ \to I^-$ and $T^- \to I^+$). PolyGen instead adopts the TripletCLIP formulation $\mathcal{L}_{HN}$, which drops those noisy text-to-image terms while retaining the cleaner image-to-text hard-negative discriminations ($I^+ \to T^-$ and $I^- \to T^+$).

To prevent difficult counterfactuals from disrupting early coarse semantic alignment, PolyGen introduces a curriculum scheduler that linearly ramps the in-batch hard-negative proportion $p$ from $0$ to $0.5$ over training epochs. Unpaired samples are stored in a Leftover Queue and batched in subsequent steps so no data is wasted. Because batch composition shifts dynamically, $\mathcal{L}_{HN}$ weights each subset by its share of the batch $|B| = |T| + |T^-|$:

$$
\mathcal{L}_{HN} = \frac{1}{|B|} \left( |T| \mathcal{L}_{NegCLIP}^{I, T, T^-} + |T^-| \mathcal{L}_{NegCLIP}^{I^-, T^-, T} \right)
$$

Together, the scheduler shields early representation formation from noisy gradients while the stricter Triplet margin compensates for delayed hard-negative exposure later in training.

### Loss & Training
All main experiments train a ViT-B/16 CLIP model from scratch for 40 epochs under a fixed budget of 500k images, using AdamW with a learning rate of $5\times 10^{-4}$, 1 warmup epoch with cosine decay, and batch size 1536. To keep total image count strictly constant as positive density $n^+$ increases, unique captions are scaled down to $500\text{k}/n^+$. When hard negatives are enabled, $\mathcal{L}_{HN}$ replaces $\mathcal{L}_{MP}$ alongside $\mathcal{L}_{I2I}$, with $p$ linearly scheduled from 0 to 0.5.

## Key Experimental Results

### Main Results
Evaluated under the fixed 500k image budget across vision-only transfer (Linear Probing and 5-way 5-shot averaged over 9 datasets), cross-modal retrieval (MS COCO, Flickr8k, Flickr30k average Recall@5), and ImageNet zero-shot classification (Top-5 accuracy), summarized by $\Delta_{MTL}$ relative to SynthCLIP ($n^+=1, m=1$) (Table 1):

| Positive Density $n^+$ | Ensemble Size $m$ | $\mathcal{L}_{I2I}$ | L.P. | Few-shot | Img Ret. | Text Ret. | 0-shot | $\Delta_{MTL}$ vs. SynthCLIP | $\Delta_{MTL}$ vs. same $n^+, m=1$ |
|------------------------|-------------------|---------------------|------|----------|----------|-----------|--------|------------------------------|------------------------------------|
| 1 | 1 (SynthCLIP) | ✗ | 49.1 | 61.6 | 11.6 | 15.9 | 8.15 | - | - |
| 1 | 4 | ✗ | 48.9 | 61.5 | 12.8 | 17.6 | 8.92 | +6.2% | +6.2% |
| 2 | 1 | ✗ | 49.5 | 62.4 | 13.8 | 18.7 | 9.41 | +11.0% | - |
| 2 | 2 | ✗ | 47.9 | 61.1 | 14.2 | 20.2 | 9.54 | +12.7% | +1.3% |
| 3 | 1 | ✗ | 49.3 | 62.7 | 14.7 | 21.1 | 9.66 | +16.1% | - |
| 3 | 3 | ✗ | 48.2 | 61.1 | 16.2 | **22.4** | 9.38 | +18.7% | +1.7% |
| 4 | 1 | ✗ | **49.8** | **62.8** | 14.8 | 19.4 | 9.56 | +14.1% | - |
| 4 | 4 (PolyGen) | ✗ | 48.9 | 62.0 | 16.1 | 21.4 | 9.86 | **+19.0%** | +3.8% |
| 3 | 3 | ✓ | 41.3 | 55.2 | **16.5** | 21.7 | 10.98 | +17.4% | +4.1% |
| 4 | 4 | ✓ | 42.9 | 56.4 | 15.7 | 20.6 | **11.34** | +16.6% | +0.4% |

### Ablation Study
Dissection of hard negative components and ensemble scaling across general transfer and compositional benchmarks (SugarCrepe, SugarCrepe++) (Table 2; all HN rows use $\mathcal{L}_{I2I}$, and $\mathcal{L}_{HN}$ replaces $\mathcal{L}_{MP}$ when active):

| Config ($n^+, m$) | HN Samples | $\mathcal{L}_{HN}$ | Scheduler | 0-shot | $\Delta_{MTL}$ | SugarCrepe | SugarCrepe++ | $\Delta_{MTL}^{HN}$ | Note |
|-------------------|------------|--------------------|-----------|--------|----------------|------------|--------------|---------------------|------|
| 1, 1 (Baseline) | ✗ | ✗ | ✗ | 8.15 | - | 55.4 | 36.7 | - | Single-source SynthCLIP baseline |
| 2, 2 | ✓ | ✗ | ✗ | 9.95 | +4.7% | 56.9 | 40.0 | +5.9% | Naive HN: strong compositionality, weak general gain |
| 2, 2 | ✓ | ✗ | ✓ | 10.23 | +7.0% | 55.0 | 38.8 | +2.6% | Scheduler only: better general tasks, under-exposed HN |
| 2, 2 | ✓ | ✓ | ✗ | 10.27 | +9.0% | 55.8 | 39.2 | +3.7% | $\mathcal{L}_{HN}$ only: cleaner signal, early instability |
| 2, 2 | ✓ | ✓ | ✓ | 10.80 | +12.5% | 56.4 | 40.5 | +6.1% | Synergy recovers both general and compositional gains |
| 3, 3 | ✓ | ✓ | ✓ | 10.72 | +11.8% | **58.1** | **41.6** | **+9.1%** | Peak compositional reasoning |
| 4, 4 | ✓ | ✓ | ✓ | **11.10** | **+15.5%** | 56.8 | 40.7 | +6.8% | Pareto-optimal general + compositional balance |

### Key Findings
- **Multiplicative synergy between heterogeneity ($m$) and positive density ($n^+$)**: Scaling density alone ($n^+=4, m=1$) yields +14.1% $\Delta_{MTL}$ and scaling heterogeneity alone ($n^+=1, m=4$) yields +6.2%, whereas jointly scaling both ($n^+=4, m=4$) reaches +19.0%, outperforming every single-axis baseline.
- **"Semantic purist" trade-off under explicit invariance**: Adding $\mathcal{L}_{I2I}$ pushes ImageNet zero-shot accuracy from 9.86 to the table peak of 11.34, while reducing Linear Probing from 48.9 to 42.9. Stripping away low-level textures and spectral artifacts hurts linear classifiers that exploit local cues, but markedly improves open-world semantic transfer.
- **Both curriculum scheduling and Triplet loss are essential**: Within the $n^+=2, m=2$ block, using only the scheduler drops $\Delta_{MTL}^{HN}$ to +2.6%, and using only $\mathcal{L}_{HN}$ limits $\Delta_{MTL}$ to +9.0%; combining both raises general and compositional gains simultaneously to +12.5% and +6.1%.
- **Variance saturation in compositional reasoning at $m=3$**: Under the hard-negative pipeline, $m=3$ peaks on SugarCrepe (58.1) and SugarCrepe++ (41.6, $\Delta_{MTL}^{HN}$ +9.1%), while $m=4$ maximizes general transfer (+15.5% $\Delta_{MTL}$) with a slight compositional dip (+6.8%), suggesting excessive cross-generator stylistic variance can obscure subtle syntactic shifts.

## Highlights & Insights
- **Structural reallocation beats raw single-source scaling**: Without increasing the 500k image budget, reallocating capacity from 500k unique single-generator captions to 125k captions rendered across four distinct generators yields +19.0% $\Delta_{MTL}$. This establishes structural diversity as a more data-efficient scaling axis for synthetic pretraining.
- **Automated confusion-matrix verification for synthetic pipeline pruning**: Using a five-LLM voting ensemble to select Llama-3.1-8B and Qwen 2.5 VL to audit T2I attribute rendering directly exposed why "Texture" and "Size" axes should be dropped and why TripletCLIP is necessary to filter noisy $T \to I^-$ pairs. This diagnostic protocol transfers cleanly to any synthetic dataset generation workflow.
- **Spectral profiling links diffusion artifacts to downstream generalization**: 2D FFT radial frequency analysis visually connects the steep high-frequency attenuation of distilled models (SDXL-Turbo) to reduced diversity, grounding the pairing of Diversity Experts and Recognizability Experts in quantitative metrics ($R(\mathcal{D})$ and $D(\mathcal{D})$).

## Limitations & Future Work
- **Pipeline complexity and proof-of-concept scale**: Maintaining four heterogeneous diffusion engines increases engineering overhead over single-model baselines, and all main experiments are conducted on a 500k-image ViT-B/16 regime; the breadth-versus-depth Pareto frontier between unique concept coverage and multi-positive density remains untested at multi-million or billion scale.
- **Simplified semantic axes and missing real-data reference**: The eight single-attribute modification axes do not yet cover multi-object relations, counting, or causal reasoning. Moreover, main benchmarks compare against synthetic SynthCLIP rather than a matched-budget real-data baseline (e.g., a 500k CC3M subset), leaving the remaining absolute Synthetic Gap unquantified.
- **Future directions**: Incorporating newer high-adherence generators such as FLUX.1 Schnell or SD 3.5, scaling the data budget, and dynamically allocating positive density $n^+$ per concept difficulty rather than using a uniform budget split could further tighten the gap to real-world pretraining.

## Related Work & Insights
- **vs SynthCLIP**: SynthCLIP pioneered fully synthetic CLIP pretraining with Mistral captions and a single Stable Diffusion v1.5 generator, but suffers from single-generator spectral overfitting and bag-of-words shortcuts. PolyGen retains the same evaluation protocol and base captioner while adding a 4-model heterogeneous ensemble and curriculum hard negatives for up to +19.0% $\Delta_{MTL}$.
- **vs StableRep**: StableRep introduced multi-positive contrastive learning over multiple diffusion renderings per caption, but still relies on web-scraped real captions and a single generator. PolyGen closes the loop into a fully synthetic pipeline and upgrades multi-positive views from same-model seeds to architecturally distinct generators.
- **vs TripletCLIP**: TripletCLIP removes noisy $T \to I^-$ comparisons to exploit synthetic hard negatives, but applies unconstrained rewriting without curriculum staging. PolyGen pairs structured single-axis counterfactuals with a linear curriculum scheduler and leftover queue to stabilize early pretraining from scratch.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Grounding synthetic VLM pretraining in the Generator-Invariance Hypothesis with a heterogeneous ensemble and curriculum hard negatives is well-motivated and conceptually clean.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Comprehensive ablations over $m$, $n^+$, $\mathcal{L}_{I2I}$, $\mathcal{L}_{HN}$, scheduling, LLM/T2I selection, and frequency spectra, though limited to a 500k-image ViT-B/16 scale.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear narrative flow with well-integrated empirical diagnostics (spectral profiles, confusion matrices, and loss derivations).
- Value: ⭐⭐⭐⭐☆ Highly practical blueprint for privacy-preserving, controllable synthetic multimodal pretraining with reusable quality-verification protocols.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Preserve-and-Compose Training for Composed Image Retrieval](preserve-and-compose_training_for_composed_image_retrieval.md)
- [\[CVPR 2025\] Synthetic Data is an Elegant GIFT for Continual Vision-Language Models](../../CVPR2025/multimodal_vlm/synthetic_data_is_an_elegant_gift_for_continual_vision-language_models.md)
- [\[ICML 2025\] SK-VQA: Synthetic Knowledge Generation at Scale for Training Context-Augmented Multimodal LLMs](../../ICML2025/multimodal_vlm/sk-vqa_synthetic_knowledge_generation_at_scale_for_training_context-augmented_mu.md)
- [\[ICLR 2027\] Where-OPD: Spatially Guided On-Policy Self-Distillation of MLLMs with Synthetic Scenes](where-opd_spatially_guided_on-policy_self-distillation_of_mllms_with_synthetic_s.md)
- [\[ICLR 2027\] SIMIT: Self-Improving Vision-Language Models via Imagination at Test-Time](simit_self-improving_vision-language_models_via_imagination_at_test-time.md)

</div>

<!-- RELATED:END -->
