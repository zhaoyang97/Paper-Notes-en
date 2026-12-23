---
title: >-
  [Paper Note] Reason Through the Latent! Making Latent Visual Reasoning Necessary
description: >-
  [ICLR 2027][VLM Reasoning][Latent Visual Reasoning] CVRR initializes latent recurrence from the native multimodal question state at a causally localized visual-read boundary, repeatedly re-reads fixed visual evidence, and removes all multimodal bypasses before decoding, preserving 81.2% on V*, 52.7% MMVP pair accuracy, and 55.2% on BLINK while retrained baselines collapse.
tags:
  - ICLR 2027
  - VLM Reasoning
  - Latent Visual Reasoning
  - Causal Path Necessity
  - Recurrent Transformer
  - Activation Patching
date: 2026-12-19
content_hash: 2b816d740d58e08c
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/vlm_reasoning/reason_through_the_latent_making_latent_visual_reasoning_necessary/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/vlm_reasoning/reason_through_the_latent_making_latent_visual_reasoning_necessary/) for clean math rendering, diagrams, and cross-venue search.

# Reason Through the Latent! Making Latent Visual Reasoning Necessary

**Conference**: ICLR 2027  
**arXiv**: [2609.06746](https://arxiv.org/abs/2609.06746)  
**OpenReview**: [https://openreview.net/forum?id=BP4NLWzSMg](https://openreview.net/forum?id=BP4NLWzSMg)  
**Code**: [https://github.com/dmis-lab/CVRR](https://github.com/dmis-lab/CVRR)  
**Area**: VLM Reasoning  
**Keywords**: latent visual reasoning, causal path necessity, recurrent transformer, activation patching, vision-language models  
**Web**: [https://en.papernotes.org/ICLR2027/vlm_reasoning/reason_through_the_latent_making_latent_visual_reasoning_necessary/](https://en.papernotes.org/ICLR2027/vlm_reasoning/reason_through_the_latent_making_latent_visual_reasoning_necessary/)  

## TL;DR
Causal Visual Recurrent Reasoning (CVRR) initializes a shared LoRA-adapted recurrent layer from the native multimodal question hidden state at a causally localized visual-read boundary, repeatedly re-reads fixed visual evidence, and discards all visual rows and multimodal KV caches before decoding—retaining 81.2% on V*, 52.7% MMVP pair accuracy, and 55.2% on BLINK under a strict no-bypass interface where compatible latent visual reasoners collapse even after retraining.

## Background & Motivation
Latent visual reasoning seeks to let vision-language models (VLMs) perform multi-step visual inference directly in continuous hidden states rather than verbalizing spatially complex cues into explicit text chains of thought. Recent approaches such as LVR, Monet, SkiLa, Laser, UniVLR, HyLaR, and PEARL introduce diverse latent visual tokens, hybrid text-latent trajectories, or iterative image interactions and report strong benchmark accuracy. Yet a simple causal diagnostic exposes an overlooked flaw: when the original multimodal answer context is left intact and the proposed latent states are replaced with blank-image latents, matched latents from different-answer examples, or norm-matched random noise, several methods barely change their predictions (for instance, UniVLR varies by at most 0.5 percentage points across all three replacements). Having visual information encoded in a latent state does not prove that the model actually relies on that computation when visual tokens and multimodal prefix KV caches still provide an open bypass to the decoder.

This exposes a central tension in latent visual reasoning. Keeping the original multimodal context leaves benchmark accuracy unable to distinguish genuine latent reasoning from bypass utilization, yet stripping away alternative image-conditioned routes causes existing latent reasoners—even when retrained under the exact same strict no-bypass interface—to collapse catastrophically (dropping to 35%–40% on V* and near 0% pair accuracy on MMVP). The underlying reason is revealed by a complementary diagnostic on frozen pretrained Qwen2.5-VL-7B-Instruct: feeding only the multimodal question rows from an intermediate layer (Multimodal Q) into the frozen upper decoder already reaches 75.4% accuracy, within 0.5 percentage points of the full multimodal hidden state (75.9%), whereas text-only question rows—even when concatenated with raw visual features—achieve only 35.6%. Pretrained visual competence is already deeply integrated into the native multimodal question representation, and latent pipelines that construct states outside this native trajectory cannot reconstruct it once bypasses are removed.

The authors therefore reframe latent visual reasoning as a causal path-design problem rather than a representation-informativeness problem: the latent trajectory must start from a state that preserves pretrained visual competence and be structurally enforced as the sole visual route to prediction. **Core idea: Causal Visual Recurrent Reasoning (CVRR) locates a causal visual-read boundary via activation patching, initializes recurrence from the native image-conditioned question state, repeatedly updates it with a single shared LoRA-adapted decoder layer while re-reading fixed visual evidence, and discards all visual states and original multimodal KV caches before decoding so that the final recurrent state becomes the sole image-conditioned path to the answer.**

## Method

### Overall Architecture
Keeping the pretrained VLM backbone completely frozen, CVRR splits inference into boundary localization, persistent visual recurrence, and strict no-bypass decoding. Given an image and question, the frozen lower backbone runs both a multimodal forward pass and a text-only forward pass up to a causally localized visual-read boundary layer $\ell^*$: the multimodal branch passes through the next native layer to produce an initial image-conditioned question state $h_1$ and persistent visual evidence $v$, while the text-only branch builds an image-free prefix KV cache $\mathcal{K}_{\mathrm{txt}}$. A single shared decoder layer equipped with a low-rank adapter (LoRA) then iteratively updates the question state over $T$ steps while re-reading the fixed visual rows $v$ through native causal self-attention. After step $T$, all visual states and multimodal or recurrent caches are discarded, leaving only the final recurrent state $h_T$ and the image-free cache $\mathcal{K}_{\mathrm{txt}}$ to drive autoregressive answer decoding through the frozen upper backbone.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    IN["Input: Image I + Question q"] --> BOUND["Causal Visual-Read Boundary Localization<br/>Activation patching selects ℓ*=20; truncate MM pass"]
    BOUND -->|Multimodal branch| REC["Native MM Init & Persistent Visual Recurrence<br/>f0 yields h1 & fixed v; shared LoRA f_φ updates h_t"]
    REC -->|t = 2..T re-read fixed v| REC
    BOUND -->|Text-only branch| TXT["Build image-free text prefix cache K_txt"]
    REC -->|Keep only final state h_T| DEC["Strict No-Bypass Causal Decoder Interface<br/>Discard v & MM caches; decode via h_T + K_txt"]
    TXT --> DEC
    DEC --> OUT["Frozen Upper Decoder → Answer y"]
```

### Key Designs

**1. Causal Visual-Read Boundary Localization: Finding the layer where question sufficiency meets residual visual influence**

Recurrence cannot start at an arbitrary depth: starting too early yields a question state that has not yet absorbed pretrained visual competence, whereas starting too late leaves visual rows with little residual downstream influence to re-read. CVRR locates this transition using training examples only by constructing contrastive pairs $(I, q, y)$ and $(I', q, y')$ that share the same question $q$ but differ in image and answer. At each candidate layer $\ell$ of the frozen VLM, the method swaps visual-token activations between paired examples and measures the bidirectional reduction in log-probability margin $M_x$ favoring each example's original answer:

$$m_i(\ell) = \frac{1}{2}\Big[M_x(x) - M_x\!\left(P_\ell(x \leftarrow x')\right) + M_{x'}(x') - M_{x'}\!\left(P_\ell(x' \leftarrow x)\right)\Big], \qquad \widehat{m}_i(\ell) = \frac{m_i(\ell)}{m_i(0)}$$

Higher normalized scores $\widehat{m}_i(\ell)$ indicate that visual rows at layer $\ell$ still exert strong causal leverage over the final answer. Aggregating profiles across pairs, CVRR selects the layer preceding the first sustained decline as $\ell^*$ ($\ell^*=20$ for Qwen2.5-VL-7B, making $L_{21}$ the recurrent layer). In this region, strict decoding from the question state alone already achieves high sufficiency while visual rows retain meaningful residual influence; terminating the multimodal forward immediately afterward prevents later layers from leaking bypass caches.

**2. Native Multimodal Initialization & Persistent Visual Recurrence: Preserving pretrained competence while iteratively refining against fixed visual evidence**

Decoding the native multimodal question state directly preserves coarse visual ability but lacks multi-step refinement (reaching only 22.7% MMVP pair accuracy at $T=1$), whereas iterating on the question state without visual access cannot recover missed details. CVRR first applies the pretrained boundary layer $f_0 = L_{\ell^*+1}$ once with its LoRA adapter disabled to split the multimodal hidden state into the initial recurrent question state $h_1$ and persistent visual evidence $v$. For each subsequent step $t=2,\dots,T$, the shared LoRA parameters $\phi$ are enabled on the same layer; the previous question state $h_{t-1}$ overwrites only the question rows of the native multimodal scaffold while the visual rows remain fixed at $v$ (preserving token ordering, causal masking, and positional structure). The layer output $\widetilde{h}_t$ is then blended with the prior state via a damped residual update:

$$h_t = (1 - \beta)\,h_{t-1} + \beta\,\widetilde{h}_t, \qquad t = 2, \ldots, T$$

Because visual re-reading operates natively through the decoder layer's causal self-attention, CVRR requires no separate cross-attention module. Reusing a single adapted layer across all recurrent steps keeps parameter overhead minimal and avoids repeatedly traversing deep stacks of the multimodal backbone.

**3. Strict No-Bypass Causal Decoder Interface: Enforcing path necessity by construction rather than auxiliary losses**

Even a visually rich recurrent state can remain behaviorally optional if the decoder retains access to visual tokens or multimodal KV caches. CVRR enforces causal necessity structurally by discarding $v$, the multimodal boundary hidden state, and every multimodal or recurrent cache immediately after step $T$. Below $\ell^*$, autoregressive answer tokens attend only to the image-free prefix cache $\mathcal{K}_{\mathrm{txt}}$ produced by the text-only question pass, supplying linguistic context and token alignment without visual leakage. Above the boundary, the frozen upper decoder receives only $h_T$ as the question-prefix representation. Because no alternative image-conditioned route exists, CVRR needs no latent target supervision, teacher trajectories, or reconstruction losses—standard answer cross-entropy alone drives the shared recurrent transition to perform prediction-relevant visual refinement.

### Loss & Training
All lower and upper backbone weights remain frozen, and only the shared LoRA parameters $\phi$ on $L_{\ell^*+1}$ are trained (rank $r=32$, scaling $\alpha=16$, dropout $0.01$, totaling 2,883,584 trainable parameters or 0.0348% of the 8.295B backbone). Training minimizes answer-token cross-entropy averaged within each example and across each minibatch, excluding prompt and padding tokens:

$$\mathcal{L}_{\mathrm{ans}} = -\frac{1}{|\mathcal{B}|}\sum_{i \in \mathcal{B}}\frac{1}{|\mathcal{A}_i|}\sum_{j \in \mathcal{A}_i} \log p_\phi\!\left(y_{i,j} \mid y_{i,<j}, h_{T,i}, \mathcal{K}_{\mathrm{txt},i}\right)$$

Default settings use recurrent depth $T=4$, mixing coefficient $\beta=0.50$, and a 8,192 visual-token cap. Models are trained on Visual CoT (438K QA pairs) for 3 epochs with AdamW, learning rate $2\times 10^{-5}$, cosine decay with 0.05 warmup, gradient clipping at 1.0, bfloat16 precision, and effective global batch size 128 on four NVIDIA B200 (180GB) GPUs, evaluating the lowest-loss checkpoint with greedy decoding.

## Key Experimental Results

### Main Results
Evaluated across V*, MMVP, BLINK, and MME-RealWorld-Lite after training on Visual CoT (Table 1). To isolate genuine reliance on the latent path, six compatible latent visual reasoners are retrained under the exact same strict no-bypass decoder interface (w/o Bypass) using the same Visual CoT data and SFT recipe:

| Method | Interface | V* Overall | V* D.A. / R.P. | MMVP Item / Pair | BLINK Overall | MME-RW-Lite |
|--------|-----------|------------|----------------|------------------|---------------|-------------|
| Qwen2.5-VL-7B-Instruct | Full MM | 79.6 | 79.1 / 80.3 | 70.3 / 47.3 | 55.0 | 50.8 |
| Qwen2.5-VL-7B w/ SFT | Full MM | 80.6 | 80.9 / 80.3 | 74.7 / 52.0 | 53.0 | 44.7 |
| LVR-7B | Standard (w/ Bypass) | 81.2 | 83.5 / 77.6 | 71.0 / 44.7 | 51.8 | 51.3 |
| UniVLR-7B | Standard (w/ Bypass) | 82.7 | 87.8 / 75.0 | 70.0 / 42.7 | 50.2 | 51.8 |
| PEARL | Standard (w/ Bypass) | 80.6 | 82.6 / 77.6 | 75.7 / 54.7 | 56.7 | 47.6 |
| LVR-7B (w/o Bypass) | Strict No-Bypass | 35.6 | 24.4 / 52.6 | 50.0 / 0.7 | 37.9 | 26.2 |
| Monet-7B (w/o Bypass) | Strict No-Bypass | 36.1 | 25.2 / 52.6 | 50.7 / 2.0 | 38.4 | 33.1 |
| SkiLa-7B (w/o Bypass) | Strict No-Bypass | 38.7 | 28.7 / 54.0 | 29.3 / 0.0 | 38.8 | 15.6 |
| Laser-7B (w/o Bypass) | Strict No-Bypass | 37.2 | 27.0 / 52.6 | 50.0 / 0.7 | 37.8 | 31.6 |
| UniVLR-7B (w/o Bypass) | Strict No-Bypass | 37.7 | 27.8 / 52.6 | 49.3 / 0.0 | 38.4 | 27.3 |
| HyLaR-7B (w/o Bypass) | Strict No-Bypass | 39.8 | 26.1 / 60.5 | 42.3 / 2.7 | 33.7 | 32.6 |
| **CVRR (Ours)** | **Strict No-Bypass** | **81.2** | **82.6 / 79.0** | **74.7 / 52.7** | **55.2** | **46.7** |

### Ablation Study
Component ablations independently retrained on Visual CoT and evaluated on V* ($n=191$) and MMVP ($n=300$) (Table 2):

| Config | Native $h_1$ | Visual Re-read $v$ | Transition $f_\phi$ | V* Overall ($\Delta$) | MMVP Item ($\Delta$) | MMVP Pair ($\Delta$) | Note |
|--------|--------------|--------------------|---------------------|-----------------------|----------------------|----------------------|------|
| Full CVRR ($T=4$) | ✓ | ✓ | ✓ | 81.2 (–) | 74.7 (–) | 52.7 (–) | full model |
| $T=2$ | ✓ | ✓ | ✓ | 78.5 (-2.6) | 74.0 (-0.7) | 50.7 (-2.0) | shallower recurrence |
| $T=1$ | ✓ | ✗ | ✗ | 75.4 (-5.8) | 60.7 (-14.0) | 22.7 (-30.0) | native init only; steep pair drop |
| w/o Visual Re-read | ✓ | ✗ | ✓ | 69.1 (-12.0) | 56.7 (-18.0) | 18.0 (-34.7) | large drop without persistent $v$ |
| w/o Native MM Init ($h_1 \to B$) | ✗ | ✓ | ✓ | 37.2 (-44.0) | 50.7 (-24.0) | 2.0 (-50.7) | text-only anchor $B$ collapses competence |
| w/o Learned Transition ($f_\phi$) | ✓ | ✓ | ✗ | 76.4 (-4.7) | 65.7 (-9.0) | 32.7 (-20.0) | visual access alone is insufficient |
| w/o Entire Visual Path | ✗ | ✗ | ✓ | 37.2 (-44.0) | 50.0 (-24.7) | 0.0 (-52.7) | image-free lower bound |

### Key Findings
- **Native initialization anchors pretrained competence while visual re-reading and learned transitions drive refinement**: Replacing $h_1$ with the depth-aligned text-only anchor $B$ collapses V* by 44.0 points and MMVP pair accuracy by 50.7 points despite keeping $v$ and retrained $f_\phi$, confirming that persistent visual access alone cannot rebuild pretrained multimodal competence. Conversely, given native $h_1$, removing visual re-reading drops V* by 12.0 points and MMVP pair accuracy by 34.7 points, while removing $f_\phi$ drops them by 4.7 and 20.0 points, proving that recurrence performs active visual refinement rather than merely routing $h_1$.
- **Causal interventions verify image-conditioned reliance and step-varying visual focus**: Corrupting $h_T$ drops V* from 81.2% to 14.0% (matched swap), 36.1% (blank), and 35.6% (noise), whereas restoring the multimodal prefix partially compensates (17.4% and 44.5%). On MMVP same-question pairs, swapping $h_T(I,q)$ with $h_T(I',q)$ drops accuracy from 73.3% to 26.7% (below the 50.0% text-only anchor), ruling out question disruption. Crossed-state tests further show bidirectional causal revision by $v$ with difference-in-differences effects of $\pm 14.8$ points when question-to-visual KV connections are enabled versus blocked. Blocking $6\times 6$ image regions reveals that consecutive step causal maps have mean cosine similarity of only 0.367 and 0.350 across V*, showing that successive steps shift attention to different visual evidence.
- **Superior efficiency and cross-backbone transfer**: Under a matched 4-step budget on a single NVIDIA B200, CVRR adds only 9.9% latency (1.146s vs. 1.044s at $T=1$), 13.4% decoder TFLOPs (53.96 vs. 47.58), and 0.12 GiB incremental memory (1.16 GiB total $\Delta$), outperforming all six latent baselines (1.329–1.516s, 59.70–59.85 TFLOPs, 1.85–2.88 GiB). Accuracy across independently trained depths is non-monotonic (peaking at $T=4$ with 81.2%, dipping to 78.5% at $T=6$, and 80.1% at $T=8$). Across other backbones (Appendix I), InternVL-3-9B ($\ell^*=35$) reaches 75.9% strict vs. 75.4% full (57.1-point swap drop), and Gemma-3-12B / Gemma-4-12B retain close-to-full accuracy, whereas Gemma-3-4B shows weaker swap sensitivity (7.3 points), indicating that reliance strength remains architecture-dependent.

## Highlights & Insights
- **Cleanly separating latent informativeness from causal path necessity**: Pairing a lightweight bypass-intact replacement diagnostic with strict no-bypass retraining exposes a blind spot in current latent visual reasoning benchmarks and establishes a principled verification protocol.
- **Minimal-overhead reuse of pretrained VLM geometry**: By pinpointing the exact layer where question-state sufficiency and residual visual influence coexist, CVRR achieves multi-step visual re-reading using only 0.0348% trainable LoRA parameters on a single native decoder layer—no auxiliary cross-attention, latent distillation, or reconstruction losses required.
- **Transferable blueprint for bottlenecked reasoning**: The recipe of causal boundary localization, native state initialization, persistent evidence re-reading, and structural bypass removal can directly transfer to latent video reasoning over long frame sequences, compressed multimodal RAG, and causal verification of text-only latent CoT models.

## Limitations & Future Work
- **Author-acknowledged limitations**: The visual-read boundary $\ell^*$ is backbone-specific and must be localized per architecture; mechanistic analyses rely primarily on multiple-choice first-option readout rather than open-ended generation; and recurrence currently re-reads fixed visual evidence $v$ instead of adaptively acquiring or zooming into new visual details.
- **Additional methodological observations**: CVRR still drops 4.1 points below the pretrained backbone on MME-RealWorld-Lite (though less than the 6.1-point drop of full-multimodal SFT), pointing to domain shift from training solely on Visual CoT; moreover, each recurrent depth $T$ is trained independently with non-monotonic scaling beyond $T=4$, lacking adaptive test-time halting.
- **Concrete next steps**: Incorporating dynamic halting or depth-agnostic training for genuine test-time compute scaling, coupling persistent visual recurrence with active region re-encoding or tool-assisted visual acquisition, and extending causal path-necessity audits to open-ended multimodal reasoning tasks.

## Related Work & Insights
- **vs LVR / Monet / UniVLR / SkiLa / Laser / HyLaR (Latent Visual Reasoning)**: Prior methods focus on constructing latent visual tokens, hybrid trajectories, or auxiliary alignment losses while leaving original visual tokens and multimodal KV caches accessible during decoding; CVRR demonstrates that these methods fail to preserve visual competence once bypasses are removed, and resolves the gap via native multimodal initialization and persistent visual re-reading.
- **vs VL-Rethinker / DeepEyes / PixelReasoner (Explicit Visual Reasoning)**: These approaches rely on reinforcement learning for self-reflection, iterative visual search, or pixel-space operations, offering explicit interpretability and dynamic evidence acquisition at higher token and latency cost; CVRR provides a complementary low-latency mechanism for causally grounded refinement inside continuous hidden states.
- **vs Universal / Looped Transformers (Recurrent-Depth Models)**: Looped Transformers reuse shared layers to expand effective reasoning depth, typically in text-only or from-scratch settings; CVRR adapts parameter-shared recurrence to frozen pretrained VLMs at a causally localized visual-read boundary with a strict no-bypass decoding interface.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Pinpoints the fundamental gap between latent informativeness and causal path necessity, and solves it with an unusually clean structural interface.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Combines four benchmarks, six retrained no-bypass baselines, full component ablations, causal interventions, spatial focus analysis, efficiency profiling, and cross-backbone validation.
- Writing Quality: ⭐⭐⭐⭐⭐ Sharp, disciplined narrative moving logically from preliminary diagnostics to method construction and mechanistic verification.
- Value: ⭐⭐⭐⭐⭐ Sets a new causal rigor bar for latent multimodal reasoning with a practical, low-overhead design that future work can build on directly.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] What’s Holding Back Latent Visual Reasoning?](../../NeurIPS2026/vlm_reasoning/whats_holding_back_latent_visual_reasoning.md)
- [\[ICLR 2026\] Latent Visual Reasoning](../../ICLR2026/vlm_reasoning/latent_visual_reasoning.md)
- [\[CVPR 2026\] Latent Implicit Visual Reasoning](../../CVPR2026/vlm_reasoning/latent_implicit_visual_reasoning.md)
- [\[CVPR 2026\] Monet: Reasoning in Latent Visual Space Beyond Image and Language](../../CVPR2026/vlm_reasoning/monet_reasoning_in_latent_visual_space_beyond_image_and_language.md)
- [\[ICML 2026\] Imagination Helps Visual Reasoning, But Not Yet in Latent Space](../../ICML2026/vlm_reasoning/imagination_helps_visual_reasoning_but_not_yet_in_latent_space.md)

</div>

<!-- RELATED:END -->
