---
title: >-
  [Paper Note] FashionChameleon: Towards Real-Time and Interactive Human-Garment Video Customization
description: >-
  [NeurIPS 2026][Video Generation][Autoregressive Video Generation] FashionChameleon introduces the first real-time and interactive human-garment video customization framework based on streaming autoregressive diffusion, integrating an in-context learning teacher model, gradient-reweighted distribution matching distillation, and training-free KV cache rescheduling to achieve 23.8 FPS 720p generation with seamless on-the-fly garment switching on a single H200 GPU.
tags:
  - "NeurIPS 2026"
  - "Video Generation"
  - "Autoregressive Video Generation"
  - "Human-Garment Customization"
  - "Streaming Diffusion Distillation"
  - "KV Cache Rescheduling"
  - "In-Context Learning"
date: 2026-10-27
content_hash: aa91ec3ea649e9b5
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/video_generation/fashionchameleon_towards_real-time_and_interactive_human-garment_video_customiza/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/video_generation/fashionchameleon_towards_real-time_and_interactive_human-garment_video_customiza/) for clean math rendering, diagrams, and cross-venue search.

# FashionChameleon: Towards Real-Time and Interactive Human-Garment Video Customization

**Conference**: NeurIPS 2026  
**arXiv**: [2605.15824](https://arxiv.org/abs/2605.15824)  
**Area**: Video Generation  
**Keywords**: Autoregressive Video Generation, Human-Garment Customization, Streaming Diffusion Distillation, KV Cache Rescheduling, In-Context Learning  
**Web**: [https://en.papernotes.org/NeurIPS2026/video_generation/fashionchameleon_towards_real-time_and_interactive_human-garment_video_customiza/](https://en.papernotes.org/NeurIPS2026/video_generation/fashionchameleon_towards_real-time_and_interactive_human-garment_video_customiza/)  

## TL;DR
FashionChameleon introduces the first real-time and interactive human-garment video customization framework based on streaming autoregressive diffusion, integrating an in-context learning teacher model, gradient-reweighted distribution matching distillation, and training-free KV cache rescheduling to achieve 23.8 FPS 720p generation with seamless on-the-fly garment switching on a single H200 GPU.

## Background & Motivation
With the rapid evolution of Diffusion Transformers (DiT), subject-to-video (S2V) and multi-reference video customization methods (such as VACE, Kaleido, MAGREF, SkyReels-A2, and Phantom) have achieved impressive progress. However, existing approaches primarily focus on coarse-grained human identity preservation with limited attention to fine-grained attributes like garments. Furthermore, because these models rely on multi-step bidirectional diffusion architectures that synthesize all video frames jointly, their inference speed on 14B backbones typically falls below 0.8 FPS. This high latency prevents real-time streaming generation and makes it impossible for users to interactively switch a character's outfits on the fly—capabilities that are highly demanded in e-commerce virtual try-on, filmmaking, and interactive entertainment.

Extending hybrid autoregressive video generation (e.g., CausVid, Self Forcing) to interactive human-garment customization faces three fundamental tensions. First is the tension of single-to-multiple garment generalization: real-world videos capturing the same person smoothly switching multiple outfits in continuous motion are virtually nonexistent, making it nontrivial to learn multi-garment switching solely from single-garment videos. Second is the tension between streaming efficiency and long-horizon consistency: distilling a slow bidirectional teacher into a few-step autoregressive student accelerates inference but suffers from error accumulation during self-rollout extrapolation, often causing severe limb distortion or identity drift in later frames. Third is the tension between discrete garment switching and motion continuity: unlike continuous control signals (e.g., audio or camera trajectories), switching garments mid-stream is a discrete semantic shift—naively replacing the garment condition is overridden by historical frames carrying the old outfit, whereas discarding historical context breaks motion continuity at the transition boundary.

To resolve these challenges, the authors retain the image-to-video (I2V) prior while deliberately ensuring that the garment worn in the reference person image differs from the target garment, enabling the model to implicitly learn coherent single-garment switching during pretraining. They then combine frame-quality-aware distillation with training-free key-value (KV) cache manipulation at inference time to bridge single-garment training and interactive multi-garment streaming. **Core Idea: build a few-step streaming autoregressive generator via garment-mismatched in-context learning and gradient-reweighted distribution matching distillation, and orchestrate training-free Garment KV Refresh, Historical KV Withdraw, and Reference KV Disentangle during inference to achieve seamless multi-garment switching at 23.8 FPS while preserving continuous human motion.**

## Method

### Overall Architecture
Given a reference person image $I^{\text{src}}$ and a sequence of garment images $\langle I^{\text{gar}_1}, \dots, I^{\text{gar}_N} \rangle$, FashionChameleon generates customized human videos in a streaming autoregressive manner, allowing users to switch garments interactively at arbitrary timestamps while maintaining identity and motion coherence. The framework comprises four core components: a four-stage data curation pipeline that constructs high-quality triplets with mismatched reference and target garments; an in-context bidirectional teacher model that learns implicit single-garment switching; streaming distillation with an in-context teacher forcing mask and gradient-reweighted DMD that compresses the teacher into a few-step autoregressive student; and training-free KV cache rescheduling that enables interactive multi-garment transitions during inference.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Raw Internet Videos"] --> B["Four-Stage Data Curation Pipeline<br/>Filtering→Captioning→Try-Off→Try-On Ref"]
    B --> C["In-Context Bidirectional Teacher Model<br/>Shared VAE Clean Conds & Mismatched I2V"]
    C --> D["In-Context Streaming Distillation<br/>Symmetric TF Mask + Gradient-Reweighted DMD"]
    D --> E["Training-Free KV Cache Rescheduling<br/>Garment Refresh + History Withdraw + Ref Disentangle"]
    E --> F["23.8 FPS Real-Time Streaming<br/>& Interactive Multi-Garment Switching"]
```

### Key Designs

**1. Four-Stage Data Curation Pipeline: Constructing garment-mismatched reference images to enable switching without multi-garment videos**

Because real-world videos rarely depict a person changing outfits mid-motion, using the raw initial video frame directly as the reference image $I^{\text{src}}$ would cause the model to degenerate into trivial copy-pasting under the I2V paradigm. To overcome this barrier, the authors develop a four-stage curation pipeline that produces 62K verified triplets of $\langle I^{\text{src}}, I^{\text{gar}}, \mathcal{V}, \text{Prompt} \rangle$. First, raw videos undergo coarse-to-fine filtering via PySceneDetect (3–5s subclips), YOLOv8-Seg (single prominent human), UniMatch optical flow (filtering out static clips), and Q-Align / FAST-VQA-M aesthetic and quality scoring. Second, Gemini-3.1 generates decoupled static captions (scene layout, human appearance, garment attributes) and dynamic captions (actions, expressions, camera motion). Third, the image try-off model Qwen-Image-Edit extracts a clean target garment image $I^{\text{gar}}$ from the initial frame, verified by a VLM across semantic consistency, textural consistency, and absence of non-garment background artifacts. Fourth, Gemini-3.1 classifies the extracted garment into upper-body, lower-body, or full-body, retrieves a different garment of the same category from a database, and applies an image try-on model to the initial video frame to synthesize the reference image $I^{\text{src}}$. Consequently, $I^{\text{src}}$ shares the exact pose, identity, and background of the video's first frame while wearing a different outfit from $I^{\text{gar}}$.

**2. In-Context Bidirectional Teacher Model: Shared latent space token concatenation with implicit single-garment switching**

Prior streaming customization approaches typically rely on auxiliary encoders or adapters to inject control signals, introducing extra parameters and cross-space misalignment. FashionChameleon instead reuses the frozen video VAE encoder $\mathcal{E}$ to map the target video $\mathcal{V}$, reference image $I^{\text{src}}$, and garment image $I^{\text{gar}}$ into a unified latent space, yielding $z_0^v = \mathcal{E}(\mathcal{V})$, $z_0^{\text{src}} = \mathcal{E}(I^{\text{src}})$, and $z_0^{\text{gar}} = \mathcal{E}(I^{\text{gar}})$. During flow-matching training, only the video latent $z_0^v$ is noised to $z_t^v = (1-t)z_0^v + t\epsilon$, while $z_0^{\text{src}}$ and $z_0^{\text{gar}}$ remain noise-free ($t=0$) as clean conditioning signals. All three latents are concatenated along the token dimension into $z_t^{\text{uni}} = [z_0^{\text{src}}, z_0^{\text{gar}}, z_t^v]$ and processed through shared projection matrices $W_q, W_k, W_v$ for global multimodal self-attention, after which the conditional tokens are discarded at the output. Because training preserves the I2V alignment property—the first generated video frame matches the pose and scene of $I^{\text{src}}$ while replacing its clothing with $I^{\text{gar}}$—the teacher implicitly learns how to swap garments seamlessly while maintaining structural and motion coherence.

**3. In-Context Streaming Distillation: Symmetric teacher forcing mask and Gradient-Reweighted Distribution Matching Distillation (GR-DMD)**

Distilling a bidirectional teacher into a few-step autoregressive student conventionally requires generating massive offline ODE trajectories for initialization, and standard teacher forcing does not natively support in-context token concatenation. Furthermore, vanilla DMD weights all frames equally during Self-Forcing rollout, which fails to penalize error accumulation in later frames and leads to limb duplication or motion collapse during long-video extrapolation. FashionChameleon addresses both issues in two steps. First, it replaces expensive ODE initialization with an **In-Context Teacher Forcing Mask**: the noisy sequence $\langle z_0^{\text{src}}, z_0^{\text{tar}}, z_t^v \rangle$ is symmetrically concatenated with its clean counterpart $\langle z_0^{\text{src}}, z_0^{\text{tar}}, z_0^v \rangle$, and a structured attention mask allows every noisy video chunk to attend to the clean conditioning tokens and preceding clean historical frames while preventing conditioning tokens from attending to future generated frames. Second, during few-step Self-Forcing DMD training, the authors introduce **Gradient-Reweighted Distribution Matching Distillation (GR-DMD)**, which employs an aesthetic reward model $\mathcal{R}$ to score each self-rolled frame $G^i(\epsilon)$ on the fly and assigns higher gradient weights to lower-quality frames:

$$\nabla\mathcal{L}_{\text{Reweight-DMD}} = -\mathbb{E}_{t}\left[\int \mathcal{A}^{1:f}(G(\epsilon))\cdot \left(s_{\text{real}}^{1:f}(\phi(G(\epsilon),t),t) - s_{\text{fake}}^{1:f}(\phi(G(\epsilon),t),t)\right)\cdot \frac{dG_{\theta}(\epsilon)}{d\theta}\,d\epsilon\right]$$

where the frame-wise weight is normalized via a negative-exponential softmax $\mathcal{A}^i(G(\epsilon)) = \frac{\exp(-\mathcal{R}(G^i(\epsilon))/\tau)}{\sum_{j=1}^f \exp(-\mathcal{R}(G^j(\epsilon))/\tau)}$ with temperature $\tau=0.2$. By dynamically focusing distillation gradients on degraded late frames, GR-DMD effectively suppresses anatomical drift during long-horizon extrapolation.

**4. Training-Free KV Cache Rescheduling: Coordinated refresh, withdrawal, and disentanglement for interactive multi-garment switching**

During streaming autoregressive inference, the model maintains a sliding-window KV cache of maximum size $M=23$, persistently keeping the reference entry $KV^{\text{src}}$, current garment entry $KV^{\text{gar}}$, and the initial frame chunk $KV^0$ (as an attention sink), while updating recent frames under a FIFO policy:

$$\text{KV Cache} := \langle KV^{\text{src}}, KV^{\text{gar}}, KV^0, KV^{\max(1, k-M+4)}, \dots, KV^k \rangle$$

When a user switches to a new garment $I^{\text{gar}_2}$ at step $k$, simply performing **Garment KV Refresh** (replacing $KV^{\text{gar}}$ with the newly encoded $KV^{\text{gar}_2}$) fails to alter the outfit in subsequent frames. Attention visualization reveals that newly generated tokens attend much more strongly to historical video KV entries than to conditional KV entries, causing the old garment appearance in historical frames to dominate generation. To break this historical lock-in, the second step performs **Historical KV Withdraw**, evicting historical video KV entries so the model is forced to attend to the updated garment condition $KV^{\text{gar}_2}$. However, removing historical context abruptly severs temporal continuity across the switching boundary. To restore motion coherence, the third step introduces **Reference KV Disentangle**: leveraging the model's pretrained I2V prior (where the first generated frame aligns with the pose of $KV^{\text{src}}$ while adopting the garment of $KV^{\text{gar}}$), the model updates $KV^{\text{src}}$ using the last historical latent frame $KV^k$. Crucially, because a single 3D VAE latent frame corresponds to 4 decoded pixel frames whereas $KV^{\text{src}}$ was trained on a single encoded image, directly plugging $KV^k$ into $KV^{\text{src}}$ causes a severe distribution mismatch. Therefore, the pipeline decodes the last historical latent via the VAE decoder, isolates the final single pixel frame, re-encodes it through the VAE encoder, and runs a forward pass to obtain a clean single-frame reference KV to replace $KV^{\text{src}}$.

### Loss & Training
Initialized from **WAN2.2-5B-TI2V**, the model is trained on 81-frame video clips ($f = \frac{81-1}{4}+1 = 21$ latent frames) at $1280 \times 704$ resolution across two stages:
- **Stage 1 (Bidirectional Teacher Pretraining)**: The transformer is fully fine-tuned in `bfloat16` (with the VAE in `float32`) using the conditional flow matching objective $\min_{\theta}\mathbb{E}_{t\sim\mathcal{U}(0,1)}\|v_{\theta}(z_t^{\text{uni}}, t, c) - (\epsilon^{1:f} - z_0^{1:f})\|_2^2$. To encourage the model to extract static visual attributes from $I^{\text{src}}$ and $I^{\text{gar}}$ rather than relying on text, training uses dynamic-only captions with 70% probability and full static-dynamic captions with 30% probability. Training runs under FSDP with a global batch size of 64, AdamW ($\beta_1=0.9, \beta_2=0.999$, weight decay $0.01$), a 200-step warmup to $1\times 10^{-5}$ until step 1100, and decay to $5\times 10^{-6}$ until step 2300.
- **Stage 2 (Streaming Distillation Post-Training)**: First, in-context teacher forcing fine-tunes the generator for 4000 steps at a learning rate of $1\times 10^{-6}$ ($\beta_1=0.0, \beta_2=0.999$). Second, GR-DMD ($\tau=0.2$) trains the 4-step generator (timestep schedule $[1000, 750, 500, 250]$) and fake score network $s_{\text{fake}}$ for 400 steps with a $1:5$ update ratio (learning rates $2\times 10^{-6}$ and $4\times 10^{-7}$, respectively) while keeping $s_{\text{real}}$ frozen. In this stage, 100% full static-dynamic captions are used. At inference time, the student generates chunks of 3 latent frames autoregressively, and garment descriptions are omitted from prompts during interactive switching to avoid text-image conflicts.

## Key Experimental Results

### Main Results
The authors evaluate all methods on the newly curated **HGC-Bench** (240 samples covering diverse identities, scenes, and garment categories) against multi-reference video customization baselines (VACE, Kaleido, MAGREF, SkyReels-A2, Phantom) and a two-stage first-frame editing + I2V pipeline (Qwen-Image-Edit + WAN-5B-TI2V). Metrics include ArcFace ID consistency (Cur.), Qwen2-VL text alignment (GME), optical-flow motion amplitude (Amp.), Q-Align temporal smoothness (Smoo.), MUSIQ visual quality (VQ), three Gemini-3.0 garment metrics (1–5 scale)—High-level Garment Consistency (HGC), Low-level Garment Consistency (LGC), and Non-Target Garment Preservation (NTP)—and inference speed (FPS) on a single NVIDIA H200 GPU.

| Method | Params ↓ | Cur. ↑ | GME ↑ | Amp. ↑ | Smoo. ↑ | VQ ↑ | HGC ↑ | LGC ↑ | NTP ↑ | FPS ↑ |
|--------|----------|--------|-------|--------|---------|------|-------|-------|-------|-------|
| Edit + I2V | 20B+5B | 0.4094 | 0.6741 | **0.8636** | 0.9898 | 0.7482 | 4.5417 | 3.9167 | 4.4583 | 0.76 |
| VACE | 14B | 0.2746 | 0.6962 | 0.4054 | 0.9764 | 0.7409 | 4.3708 | 3.5458 | 4.6417 | 0.23 |
| Kaleido | 14B | 0.3676 | 0.6882 | 0.2675 | 0.9935 | 0.7478 | 4.1708 | 3.5500 | 4.7167 | 0.13 |
| MAGREF | 14B | 0.0459 | **0.7138** | 0.2571 | 0.9436 | 0.7301 | 3.6000 | 2.2000 | 2.6875 | 0.27 |
| SkyReels-A2 | 14B | 0.3689 | 0.6550 | 0.5205 | 0.9424 | 0.7241 | 3.3625 | 2.6958 | 4.6458 | 0.54 |
| Phantom (1.3B) | **1.3B** | **0.5507** | 0.6855 | 0.1144 | 0.9668 | 0.7338 | 4.3292 | 3.6417 | 4.6875 | 0.77 |
| Phantom (14B) | 14B | 0.4911 | 0.6972 | 0.2086 | 0.9932 | 0.7446 | 4.5375 | 3.8333 | 4.6417 | 0.15 |
| **FashionChameleon (Ours)** | 5B | 0.4911 | 0.6839 | 0.7771 | **0.9969** | **0.7483** | **4.6833** | **3.9250** | **4.7625** | **23.8** |

### Ablation Study
The table below consolidates the teacher conditioning and fine-tuning ablations on 81-frame short videos (Table 2) as well as the GR-DMD temperature $\tau$ and caption strategy ablations on 165-frame long-video extrapolation (Tables 3 and 4):

| Setting & Variant | Cur. ↑ | GME ↑ | Amp. ↑ | Smoo. ↑ | VQ ↑ | HGC ↑ | LGC ↑ | NTP ↑ | Note |
|-------------------|--------|-------|--------|---------|------|-------|-------|-------|------|
| Teacher: Chan.-Concat + Full FT | 0.1811 | 0.6874 | 0.3748 | 0.9266 | 0.7404 | 4.4917 | 3.1667 | 4.4667 | Channel concat severely degrades ID and LGC |
| Teacher: Ours (In-Context) + LoRA FT | 0.4046 | 0.6928 | **0.6448** | 0.9777 | 0.7437 | 4.7292 | 3.9458 | 4.7042 | LoRA tuning underperforms on ID and texture |
| Teacher: Ours (In-Context) + Attn FT | 0.4348 | 0.6900 | 0.6350 | 0.9881 | 0.7471 | 4.8500 | 4.0625 | 4.7750 | Tuning attention layers only |
| **Teacher: Ours (In-Context) + Full FT** | **0.4602** | **0.6972** | 0.5625 | **0.9936** | **0.7473** | **4.8583** | **4.1583** | **4.7792** | Full teacher model (best on 81 frames) |
| Distill (165f): Naive DMD (Mixed Caption) | 0.4237 | 0.6564 | 0.7164 | 0.9797 | 0.7349 | 4.6234 | 3.8703 | 4.6444 | Vanilla DMD with 70%/30% mixed captions |
| Distill (165f): Naive DMD (Long Caption) | 0.4232 | 0.6700 | 0.8026 | 0.9932 | 0.7419 | 4.6958 | 3.8958 | 4.7125 | Vanilla DMD with 100% static-dynamic captions |
| Distill (165f): GR-DMD ($\tau=0.3$) | 0.4111 | **0.6786** | 0.5106 | 0.9933 | 0.7465 | **4.7583** | **3.9375** | 4.6958 | Higher temperature reduces motion amplitude |
| Distill (165f): GR-DMD ($\tau=0.5$) | 0.4252 | 0.6774 | 0.7907 | 0.9953 | 0.7421 | 4.7083 | 3.8833 | 4.7058 | Approaches uniform frame weighting |
| **Distill (165f): GR-DMD ($\tau=0.2$, Long)** | **0.4265** | 0.6732 | **0.8395** | **0.9975** | **0.7480** | 4.7000 | 3.9042 | **4.7333** | Final distilled student configuration |

### Key Findings
- **Order-of-magnitude speedup with superior garment fidelity**: FashionChameleon achieves **23.8 FPS** at 720p on a single H200 GPU with a 5B backbone—over **30x faster** than the fastest baseline Phantom-1.3B (0.77 FPS) and **158x–183x faster** than 14B baselines (Phantom-14B at 0.15 FPS, Kaleido at 0.13 FPS)—while ranking first in temporal smoothness (0.9969), visual quality (0.7483), and all three garment consistency metrics (HGC 4.6833, LGC 3.9250, NTP 4.7625). Although Phantom-1.3B scores highest on Cur. (0.5507), its motion amplitude is nearly static (0.1144 vs. our 0.7771), indicating a trivial trade-off between motion and identity preservation.
- **In-context token concatenation vastly outperforms channel concatenation**: Replacing channel concatenation with shared-latent token concatenation boosts ID consistency (Cur.) from 0.1811 to 0.4602 and low-level garment texture consistency (LGC) from 3.1667 to 4.1583, confirming that global cross-spatial attention is essential for warping a standalone garment onto an articulated human body.
- **GR-DMD and Reference KV Disentangle prevent extrapolation collapse and transition artifacts**: On 165-frame extrapolation, GR-DMD ($\tau=0.2$) improves motion amplitude from 0.8026 to 0.8395 and VQ from 0.7419 to 0.7480 over Naive DMD, eliminating duplicated limbs in later frames. Qualitative ablations also confirm that omitting the VAE decode-encode disentanglement when updating $KV^{\text{src}}$ causes severe visual artifacts due to the 4-frame vs. 1-frame latent distribution mismatch.

## Highlights & Insights
- **Bypassing multi-garment video scarcity via garment-mismatched I2V pretraining**: Instead of synthesizing artificial multi-garment transition videos with inevitable artifacts, the authors construct single-garment training triplets where the reference person wears a different outfit from the target video's initial frame while sharing the exact pose. Preserving the I2V first-frame alignment prior turns single-garment generation into an implicit "pose-preserving outfit swapper" that can be invoked repeatedly during streaming inference.
- **Attention-diagnosed training-free KV cache surgery**: By visualizing attention weights and uncovering that streaming in-context models over-attend to historical video KV entries rather than conditional KV entries, the authors pinpoint why naive condition swapping fails. Their three-step recipe (refresh condition KV → withdraw historical KV → disentangle the last single frame as the new reference KV) provides a general, training-free paradigm for discrete attribute switching in autoregressive video diffusion.
- **Asymmetric captioning strategies across pretraining and distillation**: Dropping static descriptions 70% of the time during teacher pretraining forces the backbone to ground static visual attributes in the reference and garment images, whereas switching to 100% full static-dynamic captions during DMD distillation stabilizes score matching and boosts temporal smoothness from 0.9797 to 0.9932.

## Limitations & Future Work
- **Limited coverage of complex garment categories**: Although the 62K curated dataset passes rigorous VLM filtering, the diversity of garment styles and structural variations remains bounded, which can limit generalization to intricate layered outfits or uncommon accessories.
- **Sensitivity to extreme human poses and rapid camera motion**: Inherited from the underlying open-source video backbone (WAN2.2-5B-TI2V), the model still struggles with complex acrobatic human movements or aggressive camera trajectories.
- **Transient latency during garment switching**: Reference KV Disentangle requires decoding a 3D VAE latent chunk to pixel space and re-encoding the last single frame during the switching step; learning a lightweight latent-space single-frame projection module could eliminate this pixel-space round-trip in future work.

## Related Work & Insights
- **vs. Multi-Reference Video Customization (VACE, Kaleido, MAGREF, Phantom)**: These methods rely on slow bidirectional diffusion over the entire sequence (<0.8 FPS) and require fixed references throughout generation. FashionChameleon introduces streaming autoregressive distillation and KV cache rescheduling to achieve 23.8 FPS real-time generation and interactive mid-stream garment switching.
- **vs. Streaming Autoregressive Video Models (CausVid, Self Forcing, MotionStream, LongLive)**: Existing streaming frameworks focus on continuous control signals (audio, motion trajectories, text prompts) and uniform DMD weighting. FashionChameleon tackles discrete visual condition switching via training-free KV cache rescheduling and introduces reward-guided GR-DMD to combat late-frame degradation in self-rolling human videos.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ First framework to achieve real-time interactive multi-garment video customization; the synergy between garment-mismatched I2V pretraining and three-step KV cache rescheduling is highly original.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation on the 240-sample HGC-Bench across 7 baselines, 9 quantitative metrics, multi-dimensional ablations, and a 672-response user study.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear problem formulation, well-motivated design backed by attention visualizations, and thorough implementation details in the appendix.
- Value: ⭐⭐⭐⭐⭐ Real-time 720p generation at 23.8 FPS on a single GPU offers immediate practical value for e-commerce virtual try-on, live streaming, and digital avatar applications.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] CausalCine: Real-Time Autoregressive Generation for Multi-Shot Video Narratives](causalcine_real_time_autoregressive_generation_for_multi_shot_video_narratives.md)
- [\[ICLR 2026\] LongLive: Real-time Interactive Long Video Generation](../../ICLR2026/video_generation/longlive_real-time_interactive_long_video_generation.md)
- [\[ICLR 2026\] MotionStream: Real-Time Video Generation with Interactive Motion Controls](../../ICLR2026/video_generation/motionstream_real-time_video_generation_with_interactive_motion_controls.md)
- [\[NeurIPS 2026\] RAVEN: Real-time Autoregressive Video Extrapolation with Consistency-model GRPO](raven_real-time_autoregressive_video_extrapolation_with_consistency-model_grpo.md)
- [\[NeurIPS 2025\] Autoregressive Adversarial Post-Training for Real-Time Interactive Video Generation](../../NeurIPS2025/video_generation/autoregressive_adversarial_posttraining_for_realtime_interac.md)

</div>

<!-- RELATED:END -->
