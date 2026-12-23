---
title: >-
  [Paper Note] Mem4Act: Learning Effective Latent Memory for Long-Horizon Robotic Manipulation
description: >-
  [ICLR 2027][Robotics & Embodied AI][Latent Memory] Mem4Act learns a fixed-size 512-token latent memory for long-horizon VLA manipulation via multi-granularity temporal aggregation, QA + DINOv3 supervision, and memory-first two-stage training, reaching 49.88% on RoboMME, 61.0% on RMBench, and 81.50% in real-world tasks.
tags:
  - ICLR 2027
  - Robotics & Embodied AI
  - Latent Memory
  - Vision-Language-Action
  - Long-Horizon Manipulation
date: 2026-12-19
content_hash: be79aea1a6d12b46
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/robotics/mem4act_learning_effective_latent_memory_for_long-horizon_robotic_manipulation/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/robotics/mem4act_learning_effective_latent_memory_for_long-horizon_robotic_manipulation/) for clean math rendering, diagrams, and cross-venue search.

# Mem4Act: Learning Effective Latent Memory for Long-Horizon Robotic Manipulation

**Conference**: ICLR 2027  
**arXiv**: [2610.22323](https://arxiv.org/abs/2610.22323)  
**OpenReview**: [https://openreview.net/forum?id=0pOYfKBTmN](https://openreview.net/forum?id=0pOYfKBTmN)  
**Paper**: [Project Page](https://handsomeyun.github.io/Mem4Act/)  
**Area**: Robotics & Embodied AI  
**Keywords**: Latent Memory, Long-Horizon Robotic Manipulation, Vision-Language-Action Model, Multi-Granularity Temporal Aggregation, Two-Stage Training  
**Web**: [https://en.papernotes.org/ICLR2027/robotics/mem4act_learning_effective_latent_memory_for_long-horizon_robotic_manipulation/](https://en.papernotes.org/ICLR2027/robotics/mem4act_learning_effective_latent_memory_for_long-horizon_robotic_manipulation/)  

## TL;DR
Mem4Act introduces a fixed-capacity latent memory framework for long-horizon robotic manipulation that combines multi-granularity temporal aggregation, joint semantic QA and keyframe DINOv3 feature supervision, and memory-first two-stage training, achieving 49.88% on RoboMME, 61.0% on RMBench, and 81.50% on four real-world bimanual tasks with a bounded 512-token memory interface.

## Background & Motivation
Vision-Language-Action (VLA) models have made rapid progress in multi-task and cross-embodiment robotic control, yet mainstream policies (such as $\pi_{0.5}$, OpenVLA, and X-VLA) still act primarily from the current observation or a short sliding window. Under partial observability in long-horizon manipulation, decision-critical information often disappears long before it is needed—for example, block colors hidden under cups, motion patterns shown in an earlier demonstration video, or counts of completed subgoals. Feeding raw full histories directly into a large vision-language backbone incurs linearly growing compute and memory costs while risking causal confusion; meanwhile, existing compression strategies each leave gaps: uniform frame sampling or keyframe retrieval (e.g., FrameSamp, MemER) becomes increasingly sparse as episodes lengthen, while per-frame token compression (e.g., NativeMEM) or language summaries (e.g., RoboMemory) can discard fine-grained visual cues that only become critical at later steps.

The deeper tension is that merely attaching a fixed-size latent memory module does not guarantee that a policy will retain or actually use historical information. The authors decompose latent memory learning into three coupled challenges: **coverage**, where unconstrained global attention allows memory slots to cluster redundantly on a few salient moments while neglecting other temporal regions; **content**, where action supervision alone is weak because distinct histories can share the same immediate action while requiring different downstream behaviors; and **utilization**, where many intermediate actions are predictable from the current frame alone, causing end-to-end joint training to ignore nascent memory and collapse into reactive shortcuts.

Rather than exposing raw historical context to the policy, Mem4Act treats memory as a continuously updated, bounded latent state explicitly optimized for control, addressing coverage, content, and utilization together. **Core idea: compress arbitrary-length third-person visual history into 512 latent tokens via fine-to-coarse multi-granularity temporal window attention, directly supervise memory content with automatically generated historical QA and multi-keyframe DINOv3 feature reconstruction, and apply memory-first two-stage training—pretraining memory before conservatively adapting it alongside the policy at a $0.1\times$ learning rate—so the action policy genuinely relies on memory.**

## Method

### Overall Architecture
Mem4Act builds on a pretrained $\pi_{0.5}$ backbone (PaliGemma-2B VLM + Gemma-300M flow-matching action expert), preserving its original pathway for current multi-view observations and language instructions while adding a dedicated latent memory branch. Only third-person historical frames (front camera on RoboMME; head camera on RMBench and real-world tasks) are sampled at fixed strides, encoded by the shared and permanently frozen SigLIP So400m/14 vision encoder, and spatially mean-pooled over $4\times 4$ regions into 16 visual tokens per frame. Each token is augmented with proprioceptive state, sinusoidal relative-time (frame age), and execution-phase (demonstration vs. online rollout) embeddings before entering the memory encoder. The encoder outputs a fixed 512-token latent memory $M_t \in \mathbb{R}^{512 \times 1024}$, which is supervised during training by semantic QA and keyframe perceptual reconstruction and injected into every layer of the action expert through cross-attention and feature-wise modulation.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Third-Person History + Proprioception<br/>Frozen SigLIP + 4x4 Pooling (16 tokens/frame)"] --> B["Multi-Granularity Temporal Aggregation<br/>32->16->8 Temporal Windows + Global Self-Attn"]
    B --> C["Fixed 512-Token Latent Memory Mt"]
    C -->|Training Auxiliary Branch| D["Semantic QA & Keyframe DINO Supervision<br/>PaliGemma QA + Rank-16 DINOv3 Recon."]
    C -->|Per-Layer Cross-Attention| E["Memory-Conditioned Feature Modulation<br/>Scale/Shift Modulating pi0.5 Action Expert FFN"]
    F["Current Multi-View Obs. + Instruction"] --> E
    D -->|Stage 1: Memory Pretraining| H["Memory-First Two-Stage Training<br/>Stage 2: Joint Adaptation at 0.1x Mem LR"]
    E -->|Stage 2: Flow-Matching Joint Opt.| H
    E --> G["Predicted Future Action Chunk"]
```

### Key Designs

**1. Multi-Granularity Temporal Aggregation: preventing slot redundancy while capturing local events and long-range context**

When histories span over a hundred sampled frames, letting all 512 learnable memory slots attend freely to the entire sequence causes multiple tokens to focus redundantly on the same salient frames while leaving other intervals under-represented. Mem4Act imposes a fine-to-coarse temporal masking hierarchy across three Transformer layers: at layer $\ell$, the $N$ sampled frames are partitioned into $G_\ell$ contiguous temporal windows (differing by at most one frame), and the 512 memory slots are partitioned into $G_\ell$ corresponding groups so each group performs cross-attention only over its assigned window before a residual feed-forward update.

Across layers, the partition coarsens along $32 \rightarrow 16 \rightarrow 8$, regrouping the same 512 slots to integrate local events into progressively wider temporal context. Early in an episode when $N < G_\ell$, the boundary rounding ensures every window stays non-empty with repeated reads spread uniformly across time. A final global self-attention layer exchanges information across all 512 slots to produce the fixed-size latent memory $M_t \in \mathbb{R}^{512 \times 1024}$, keeping the policy interface strictly bounded regardless of episode duration.

**2. Semantic QA & Keyframe DINO Supervision: overcoming weak action gradients to retain both task facts and visual detail**

Predicting immediate action chunks alone cannot distinguish histories that require the same current action but diverge later. Using benchmark-provided or lightweight subgoal boundary annotations (required only during training, never at inference), Mem4Act automatically constructs two complementary auxiliary objectives. On the semantic side, fixed templates and deterministic rules synthesize memory-dependent questions from the task instruction and subgoals observed up to timestep $t$—covering occluded attributes, completed actions, current progress, next steps, and demonstration content without leaking future demonstration frames. Latent memory $M_t$ is projected into the PaliGemma-2B embedding space, randomly ordered questions are concatenated into a prompt, and negative log-likelihood $\mathcal{L}_{\mathrm{QA}}$ is computed only over answer tokens.

On the perceptual side, text QA alone cannot capture fine spatial layouts or object appearance, whereas pixel-level RGB reconstruction wastes capacity on static backgrounds. Mem4Act instead reconstructs frozen DINOv3 ViT-L/16 patch features ($14\times 14$ grid, $196 \times 1024$) for up to $K$ observed semantic keyframes (the initial frame plus subgoal boundaries; $K=16$ for RoboMME, $K=12$ for RMBench). A trainable two-layer Perceiver decoder queries $M_t$ with $K$ learned slot embeddings augmented with relative-time encodings, and outputs dense features via a rank-16 factorization:

$$\widehat{\mathbf{D}}_j = \frac{1}{4} C_j B_j + P_{\mathrm{DINO}}, \quad \mathcal{L}_{\mathrm{DINO}} = \frac{1}{|\Omega_{\mathrm{key}}|} \sum_{j \in \Omega_{\mathrm{key}}} \operatorname{MSE}(\widehat{\mathbf{D}}_j, \mathbf{D}_j)$$

where $C_j \in \mathbb{R}^{196 \times 16}$ and $B_j \in \mathbb{R}^{16 \times 1024}$ are predicted coefficients and basis features, and $P_{\mathrm{DINO}}$ is a learned spatial bias shared across keyframes. Target frames for DINO are bicubically resized directly to $224\times 224$ without letterboxing so patch supervision is not wasted on padding.

**3. Memory-Conditioned Feature Modulation: injecting history layer by layer without disrupting the pretrained residual stream**

Concatenating 512 memory tokens directly into the VLM input sequence lengthens backbone attention and perturbs the pretrained distribution. Mem4Act keeps $\pi_{0.5}$'s native processing of current multi-view observations (including wrist cameras) and language instructions intact, injecting memory into all 18 layers of the action expert instead. At each layer, action hidden states query $M_t$ via 4-head cross-attention, and a linear projection maps the retrieved features into feature-wise scale $\gamma$ and shift $\beta$ parameters that modulate the feed-forward input before gated residual addition:

$$\widetilde{H} = \operatorname{RMSNorm}_{\mathrm{mem}}(H) \odot (1 + \gamma) + \beta, \quad H_{\mathrm{out}} = H + \operatorname{Gate}_\tau\!\left(\operatorname{FFN}(\operatorname{RMSNorm}_{\mathrm{ffn}}(\widetilde{H}))\right)$$

The action expert is trained with standard flow matching $\mathcal{L}_{\mathrm{act}}$ (10 inference integration steps), predicting normalized relative arm-joint displacements and absolute $[0,1]$ gripper commands. Because the memory interface is fixed at 512 slots, action-generation latency $T_{\mathrm{action}}$ remains constant as history grows.

**4. Memory-First Two-Stage Training: breaking the chicken-and-egg deadlock of reactive shortcuts**

Under joint one-stage training from scratch, latent memory starts as uninformative noise; the policy rapidly learns to rely on current observations to minimize action loss, starving the memory encoder of useful gradients. Mem4Act splits training into two stages. In Stage 1, the entire pretrained VLA backbone (SigLIP, Gemma-2B, and action expert) is frozen while only the memory encoder, memory-to-VLM projection, and DINO decoder are trained with $\mathcal{L}_{\mathrm{QA}} + \mathcal{L}_{\mathrm{DINO}}$ (QA gradients flow through the frozen language model into the memory), establishing grounded historical representations before control learning begins.

In Stage 2, Gemma-2B and the action expert are unfrozen for joint optimization with both action and auxiliary losses (SigLIP stays frozen throughout). Crucially, keeping memory frozen in Stage 2 fails to adapt auxiliary representations for control, while updating it at full learning rate partially overwrites pretrained memory; assigning a $0.1\times$ learning-rate multiplier exclusively to the memory encoder strikes the right balance between preservation and control adaptation.

### Loss & Training
The two-stage objectives are:

$$\mathcal{L}_{\mathrm{stage1}} = \lambda_{\mathrm{QA}}^{(1)} \mathcal{L}_{\mathrm{QA}} + \lambda_{\mathrm{DINO}}^{(1)} \mathcal{L}_{\mathrm{DINO}}, \quad \mathcal{L}_{\mathrm{stage2}} = \lambda_{\mathrm{act}} \mathcal{L}_{\mathrm{act}} + \lambda_{\mathrm{QA}}^{(2)} \mathcal{L}_{\mathrm{QA}} + \lambda_{\mathrm{DINO}}^{(2)} \mathcal{L}_{\mathrm{DINO}}$$

with $\lambda_{\mathrm{QA}}^{(1)} = \lambda_{\mathrm{DINO}}^{(1)} = 1.0$ in Stage 1, and $\lambda_{\mathrm{act}} = 1.0$, $\lambda_{\mathrm{QA}}^{(2)} = \lambda_{\mathrm{DINO}}^{(2)} = 0.05$ in Stage 2 to balance numerical scales. Optimization uses AdamW ($\beta_1=0.9, \beta_2=0.95$, peak LR $5\times 10^{-5}$, 1k-step linear warmup, cosine decay to $5\times 10^{-6}$, restarted at Stage 2). Training budgets are 80k total steps (20k Stage 1 + 60k Stage 2) on simulation (batch size 64 for RoboMME, 128 for RMBench) and 40k steps (10k + 30k) on real-world tasks. History sampling uses stride $\delta=15$ (up to 164 frames, action horizon $T=20$) on RoboMME and $\delta=30$ (up to 128 frames, $T=50$, executing 16 steps before replanning in real-world deployment) on RMBench and real-world tasks.

## Key Experimental Results

### Main Results
Across all 16 single-arm RoboMME tasks, 9 dual-arm RMBench tasks, and 4 real-world YAM bimanual tasks, Mem4Act trains a **single joint multi-task policy** per benchmark, unlike several RMBench baselines that train separate task-specific models.

| Benchmark / Setting | Evaluation Scale | Mem4Act (Ours) | Strongest Baseline | Gain |
|---|---|---|---|---|
| RoboMME (16 single-arm tasks) | 50 rollouts/task | **49.88%** | FrameSamp+Modul: 44.51% (MemER: 42.38%) | **+5.37%** |
| RMBench Total (9 dual-arm tasks) | 100 rollouts/task | **61.0%** | NativeMEM†: 48.7% (Mem-0: 42.0%) | **+12.3%** |
| RMBench $\mathcal{M}(1)$ (5 tasks) | Single/small past obs. | **76.8%** | NativeMEM†: 75.8% | **+1.0%** |
| RMBench $\mathcal{M}(n)$ (4 tasks) | Multi-step accumulation | **41.3%** | Mem-0: 28.5% (NativeMEM†: 14.8%) | **+12.8%** (+26.5% vs. NativeMEM) |
| Real-world (4 YAM bimanual tasks) | 50 rollouts/task | **81.50%** | GPT-6 Astra (xhigh): 42.50% (MME-VLA: 42.00%) | **+39.00%** |

On RoboMME categories, Mem4Act ranks first on Counting (temporal, 72.50%), Reference (object, 39.50%), and Imitation (procedural, 56.00%), trailing only MemER (53.17% vs. 31.50%) on Permanence (spatial occlusion). In real-world deployment on an RTX A6000, Mem4Act runs at 335 ms/cycle (7.2 GiB peak VRAM, 40 s average successful rollout), matching MME-VLA's 340 ms/cycle (7.0 GiB, 42.00% SR) while running far faster than remote zero-shot GPT-6 Astra (19.2 s/cycle, 1038 s per successful rollout).

### Ablation Study
All ablations below are conducted on RoboMME under a matched 80k-step total training budget.

| Ablation Axis | Config | RoboMME Overall | Note |
|---|---|---|---|
| Temporal structure (512 tokens) | No temporal masking (full history) | 33.25% | Redundant slot attention; worst coverage |
| Temporal structure (512 tokens) | Repeated single-scale $32\rightarrow 32\rightarrow 32$ | 36.88% | Lacks cross-scale long-range integration |
| Temporal structure (512 tokens) | Two-level $32\rightarrow 8$ / Coarser $16\rightarrow 8\rightarrow 4$ / Finer $64\rightarrow 32\rightarrow 16$ | 43.13% / 45.13% / 47.00% | All trail the default three-level hierarchy |
| Temporal structure (512 tokens) | **Default $32\rightarrow 16\rightarrow 8$** | **49.88%** | Best balance of local and long-range coverage |
| Memory capacity (default hierarchy) | 128 / 256 / **512** / 1024 tokens | 40.13% / 44.25% / **49.88%** / 42.75% | Structured 128 beats unmasked 512; 1024 degrades |
| Auxiliary supervision (two-stage) | Action only (one-stage) | 31.50% | Sem. 46.80% / Percep. 29.67% / Both 18.40% |
| Auxiliary supervision (two-stage) | Action + QA | 43.25% | Semantic tasks jump to 58.80% |
| Auxiliary supervision (two-stage) | Action + DINO | 45.38% | Perceptual tasks jump to 50.67% |
| Auxiliary supervision (two-stage) | **Action + QA + DINO** | **49.88%** | Sem. 61.60%; Joint tasks surge to 37.60% |
| Training & memory utilization | One-stage (all losses) | 33.38% (mismatch: 16.63%, drop 16.75%) | Weak reliance on rollout history |
| Training & memory utilization | Two-stage, Stage 2 frozen memory | 18.38% (mismatch: 6.75%, drop 11.63%) | Unadapted memory fails at control |
| Training & memory utilization | Two-stage, Stage 2 $1.0\times$ LR | 43.25% (mismatch: 19.63%, drop 23.62%) | Full LR partially erodes pretrained memory |
| Training & memory utilization | **Two-stage, Stage 2 $0.1\times$ LR** | **49.88% (mismatch: 16.13%, drop 33.75%)** | Highest SR and strongest memory reliance |

### Key Findings
- **Temporal organization matters more than raw slot count**: With the $32\rightarrow 16\rightarrow 8$ hierarchy, just 128 memory tokens (40.13%) outperform 512 unmasked tokens (33.25%), while expanding to 1024 tokens drops performance to 42.75%, indicating that over-allocating slots dilutes supervision under finite data.
- **QA and DINO supervision are cleanly complementary**: Stratifying RoboMME into semantic, perceptual, and joint task groups shows QA leading on semantic tasks (58.80% vs. 55.60%) and DINO leading on perceptual tasks (50.67% vs. 45.33%); combining both boosts joint tasks from 25.20% (QA) and 28.80% (DINO) to 37.60%.
- **Counterfactual history-mismatch testing confirms genuine utilization**: Swapping only the historical prefix at inference with another rollout of the same task causes a 33.75-point drop for the $0.1\times$ LR two-stage model—double the 16.75-point drop of one-stage training—proving stronger reliance on rollout-specific memory.
- **Latent consolidation scales far better on longer real-world trajectories**: Real-world episodes average ~1,200 frames (vs. median 430 on RoboMME). Under the same 512-token budget, MME-VLA retains at most 32 uniformly spaced frames, suffering 89 incorrect-behavior failures; Mem4Act compresses the entire sampled history into 512 latent slots, cutting total failures to 37 (0 stalls, only 3 non-recoverable states) and widening its lead over MME-VLA to 39.50 points.

## Highlights & Insights
- **Decomposing embodied memory into coverage, content, and utilization**: Rather than treating memory as a generic compression bottleneck, the paper separates historical context from control-oriented latent memory, pairs each failure mode with an orthogonal mechanism, and directly verifies utilization via counterfactual history-mismatch perturbations.
- **Zero-extra-labeling multimodal auxiliary supervision**: Deterministic rules over existing subgoal boundaries synthesize leakage-free QA pairs, while rank-16 factorized DINOv3 reconstruction captures dense visual structure without manual QA annotation or pixelwise background waste.
- **Transferable "pretrain-then-gently-adapt" recipe**: Freezing the pretrained VLA backbone to ground a newly attached state encoder with auxiliary objectives, then jointly fine-tuning with a $0.1\times$ learning-rate multiplier on the new encoder, transfers cleanly to other auxiliary modalities such as tactile history, 3D scene memory, or multi-agent state summaries.

## Limitations & Future Work
- **Spatial permanence under occlusion remains a weak spot**: On RoboMME Permanence, Mem4Act scores 31.50% compared with 53.17% for MemER, showing that compressed latent memory still trails explicit keyframe retrieval plus VLM subgoal reasoning on fine-grained object permanence and swap tracking.
- **Training relies on subgoal boundary annotations**: Although inference requires no annotations, Stage 1 and Stage 2 QA templates and keyframe targets depend on per-demonstration subgoal labels and timestamps; scaling to unstructured teleoperation or in-the-wild video will require automatic event segmentation or unsupervised keyframe discovery.
- **Per-step recomputation and third-person-only history**: Mem4Act re-encodes and aggregates third-person history at every control cycle ($T_{\mathrm{history}}(H)$ still grows with episode length), which is fast enough at ~1,200 frames (335 ms) but will need incremental caching or streaming updates for multi-minute tasks; excluding wrist cameras from history may also miss close-up pre-occlusion details.

## Related Work & Insights
- **vs FrameSamp / TokenDrop (MME-VLA)**: Both inject history into $\pi_{0.5}$ via feature modulation under a 512-token budget, but MME-VLA stores sparse raw/selected visual tokens whose temporal spacing degrades on long rollouts; Mem4Act aggregates the entire sampled history across multi-granularity windows with QA + DINO pretraining, boosting real-world success from 42.00% to 81.50% at virtually identical latency (335 ms vs. 340 ms).
- **vs MemER & Mem-0**: Both rely on explicit hierarchical VLM planning over keyframes, which excels at spatial permanence (MemER), but Mem-0's per-frame Qwen3-VL-2B encoding requires >10$\times$ more FLOPs and struggles under joint multi-task training; Mem4Act replaces explicit planning with lightweight end-to-end latent memory that excels on multi-task and $\mathcal{M}(n)$ accumulation tasks.
- **vs NativeMEM & HAMLET**: NativeMEM learns per-frame single-token compression solely from action loss, while HAMLET pretrains per-timestep moment tokens contrastively but trains its temporal memory module only via action loss; both score poorly on $\mathcal{M}(n)$ tasks (14.8% and 12.5% vs. 41.3%), underscoring the need to directly pretrain the full memory encoder with semantic and perceptual targets.
- **vs ReMem-VLA**: ReMem-VLA supervises recurrent latent queries by reconstructing a single past RGB frame, which weakly constrains temporal change and overemphasizes static pixels; Mem4Act reconstructs DINOv3 features across multiple semantic keyframes alongside QA supervision, focusing capacity on task-relevant dynamics.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Clear problem decomposition combining multi-granularity temporal windows, joint QA + DINOv3 supervision, and memory-first two-stage training into a cohesive, well-motivated system.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across 29 simulation and real-world tasks (single-arm, dual-arm, 200 real rollouts per method) with thorough ablations, counterfactual history-mismatch tests, latency profiling, and failure-mode analysis.
- Writing Quality: ⭐⭐⭐⭐⭐ Concise, well-structured narrative with high-signal figures and detailed appendices covering QA templates, hyperparameters, baseline reproductions, and failure attribution.
- Value: ⭐⭐⭐⭐⭐ Provides a lightweight, practical, and empirically validated blueprint for equipping VLA policies with long-horizon memory, delivering large real-world gains at matched inference latency.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] VoLN: Vision-Only Long-Horizon Navigation---Paradigm, Benchmark, and Method](voln_vision-only_long-horizon_navigation---paradigm_benchmark_and_method.md)
- [\[CVPR 2026\] AGiLe: Learning Robust Long-Horizon Manipulation via Affordance-Grounded Bidirectional Latent Planning](../../CVPR2026/robotics/agile_learning_robust_long-horizon_manipulation_via_affordance-grounded_bidirect.md)
- [\[NeurIPS 2025\] RoboCerebra: A Large-scale Benchmark for Long-horizon Robotic Manipulation Evaluation](../../NeurIPS2025/robotics/robocerebra_a_large-scale_benchmark_for_long-horizon_robotic_manipulation_evalua.md)
- [\[ICLR 2027\] Long-WAM: Scaling the Context of World-Action Models](long-wam_scaling_the_context_of_world-action_models.md)
- [\[ICLR 2027\] Dex-One2Many: Learning Dexterous Manipulation from a Single Human Demonstration](dex-one2many_learning_dexterous_manipulation_from_a_single_human_demonstration.md)

</div>

<!-- RELATED:END -->
