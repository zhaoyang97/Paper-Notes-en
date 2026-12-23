---
title: >-
  [Paper Note] DEdit: Iterative Draft Editing for Speculative Decoding
description: >-
  [ICLR 2027][LLM Efficiency][Speculative Decoding] DEdit turns a parallel diffusion drafter into an iterative bidirectional editor trained with ProposalMix, reaching 5.72x and 5.97x greedy speedups on Qwen3-4B and Qwen3-8B.
tags:
  - ICLR 2027
  - LLM Efficiency
  - Speculative Decoding
  - Diffusion Drafter
  - Iterative Editing
date: 2026-12-19
content_hash: 2e375e230cfd3892
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_efficiency/dedit_iterative_draft_editing_for_speculative_decoding/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_efficiency/dedit_iterative_draft_editing_for_speculative_decoding/) for clean math rendering, diagrams, and cross-venue search.

# DEdit: Iterative Draft Editing for Speculative Decoding

**Conference**: ICLR 2027  
**arXiv**: [2609.38510](https://arxiv.org/abs/2609.38510)  
**OpenReview**: [https://openreview.net/forum?id=eC6P6sHuT2](https://openreview.net/forum?id=eC6P6sHuT2)  
**Area**: LLM Efficiency  
**Keywords**: speculative decoding, diffusion drafter, iterative editing, bidirectional attention, inference acceleration  
**Web**: [https://en.papernotes.org/ICLR2027/llm_efficiency/dedit_iterative_draft_editing_for_speculative_decoding/](https://en.papernotes.org/ICLR2027/llm_efficiency/dedit_iterative_draft_editing_for_speculative_decoding/)  

## TL;DR
DEdit turns a parallel diffusion drafter into a shared-weight iterative bidirectional editor trained with confidence-based ProposalMix, leveraging correct future draft tokens to repair earlier errors and achieving 5.72× and 5.97× greedy speedups on Qwen3-4B and Qwen3-8B.

## Background & Motivation
Autoregressive large language models (LLMs) generate text one token at a time, creating a sequential inference bottleneck. Speculative decoding alleviates this by using a lightweight drafter to propose multiple candidate tokens that the target model verifies in a single forward pass. Because autoregressive drafters still incur sequential drafting latency, parallel block-diffusion drafters such as DFlash have gained traction by unmasking an entire candidate block in one forward pass. However, predicting all candidate positions independently causes proposal quality and token acceptance rates to decay rapidly at later positions.

Recent remedies—including Domino, DSpark, and xPress—reintroduce causal dependencies among draft tokens via lightweight GRU or Markov correction modules so later positions can condition on earlier drafts. Yet this view overlooks the flip side of parallel independence: an early error does not necessarily corrupt downstream predictions, so correct tokens often appear beyond the first mismatch. Standard prefix verification discards this entire suffix upon the first rejection, and causal correctors restricted to prefix context cannot exploit those correct future tokens either.

This paper flips the perspective: instead of discarding informative downstream predictions, a drafter can refine the entire window using bidirectional attention before target verification. **Core idea: reuse a single diffusion drafter for multi-pass, full-window bidirectional token-to-token editing (DEdit) so later predictions help repair earlier errors and extend the accepted prefix, trained jointly with ProposalMix to teach the editor when to revise mistakes and when to preserve already-correct tokens.**

## Method

### Overall Architecture
DEdit adopts the exact 5-layer block-diffusion drafter architecture of DFlash—causal attention over the decoded context and bidirectional attention across candidate positions—without adding extra parameters or intermediate target queries. During training, a single network is jointly optimized at window width $W=16$ for initial unmasking (P1) and editing (P2) via ProposalMix, followed by window-expansion continuation to $W=24$ and $W=32$. At inference time, conditioned on the decoded context, frozen target hidden features from five layers, and the anchor token plus masked slots, the drafter generates an initial proposal in P1, iteratively refines all candidate tokens in parallel for $K-1$ editing passes (default $K=3$), and submits only the final proposal to the target model for standard prefix verification.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}, 'subGraphTitleMargin': {'top': 8, 'bottom': 16}}}%%
flowchart TD
    subgraph T["Training"]
        direction TB
        T1["Joint Training with ProposalMix<br/>P1 unmasking + confidence-mixed P2 edit"] --> T2["Window Expansion Continuation<br/>W=16→24/32 with larger decay γ"]
    end
    subgraph I["Inference"]
        direction TB
        I0["Input: context + target features<br/>anchor y0 + (W-1) MASKs"] --> I1["Initial Parallel Unmasking (P1)<br/>generate initial draft"]
        I1 --> I2["Iterative Bidirectional Editing<br/>full-window parallel update (k=2…K)"]
        I2 -->|repeat K-1 passes| I2
        I2 --> I3["Standard Target Prefix Verification<br/>verify final draft only"]
    end
    T2 -->|shared drafter weights| I1
```

### Key Designs

**1. Joint Training with ProposalMix: constructing editing inputs with both reliable context and realistic errors**

Teaching an editor to extend accepted prefixes requires balancing two competing demands: repairing errors while avoiding harmful edits that break already-correct prefixes. Training the editor purely on raw P1 outputs exposes it to overly noisy contexts early in training, whereas feeding all ground-truth tokens hides the model's real error patterns. ProposalMix constructs the P2 input $\tilde{z}_i^{(1)}$ by mixing ground-truth tokens $y_i^\star$ and first-pass predictions $\hat{y}_i^{(1)}$ according to each position's maximum first-pass probability $c_i = \max_v q_{\theta,i}^{(1)}(v)$ against a threshold $\eta=0.5$:

$$
\tilde{z}_i^{(1)} = \begin{cases} y_i^\star, & c_i > \eta, \\ \hat{y}_i^{(1)}, & c_i \le \eta. \end{cases}
$$

High-confidence positions receive ground truth—leaving accurate predictions untouched while replacing overconfident mistakes with clean context—whereas low-confidence positions keep the drafter's own predictions, exposing the editor to both errors it must fix and correct tokens it should preserve. Both the first-pass argmax tokens and confidence masks are detached from the computation graph so editing gradients do not flow through discrete selection. Crucially, DEdit trains a single shared network jointly on both the unmasking and editing losses rather than freezing a drafter and training a separate second-stage editor; this avoids a second model at inference and exposes the editor to a richer, evolving distribution of P1 errors throughout training.

**2. Window Expansion Continuation: widening the window to supply richer future context**

Because bidirectional editing relies on downstream proposal tokens as context, wider proposal windows provide not only more candidate slots for verification but also stronger future signals for repairing early mismatches. However, a parallel diffusion drafter trained at $W=16$ has never been supervised at positions beyond 16, and simply increasing draft length degrades conditional acceptance and end-to-end speed.

DEdit addresses this by initializing continuation runs at $W=24$ and $W=32$ from the converged $W=16$ checkpoint and training for 3,000 additional steps at a lower learning rate ($10^{-4}$). At the same time, the positional loss-decay parameter $\gamma$ is increased from $7$ to $11$ ($W=24$) and $15$ ($W=32$), slowing weight decay on distant positions so both proposal generation and bidirectional editing adapt cleanly to wider contexts.

**3. Iterative Bidirectional Editing: ungated full-window refinement reused across inference passes**

After P1 unmasks the initial proposal from the anchor token $y_0$ and $W-1$ masks, each subsequent editing pass ($k=2,\dots,K$) feeds the complete preceding proposal back into the same drafter while keeping the decoded context, target features, and anchor fixed. With bidirectional attention across the candidate window, every position $i$ conditions on both earlier tokens and later candidates ($j > i$), turning otherwise discarded correct suffixes into repair signals.

Every candidate position is updated simultaneously without confidence gating, allowing multi-token shifts and early mismatches to be resolved in parallel. Although training supervises only P1 and P2, passes $k \ge 3$ reuse the learned editing operation at inference without additional training, and only the final proposal is sent to the target model—trading cheap drafter forwards for longer accepted prefixes without extra target verifications.

### A Worked Example
Appendix A.1 traces a real first verification round on an MBPP code prompt using the $W=32$ (31 candidate slots) DEdit checkpoint, illustrating how iterative editing unlocks blocked suffixes:

- **P1 (initial unmasking)**: The first 8 slots match the target, but slot 9 fails, capping the accepted prefix at `8` even though slots 10–14 already match the target and would be wasted under immediate verification.
- **P2 (first edit)**: Using bidirectional context, the editor repairs slot 9 and its continuation, extending the contiguous accepted prefix to `18`; a new mismatch appears at slot 19 while slots 20–27 already align with the target.
- **P3 (second edit)**: The editor resolves slot 19 onward and extends the accepted prefix all the way to `30`, missing only the final slot 31 (`urrence` vs. target `_occ`).
- **Target verification**: The target verifies the final draft in one pass, accepting 30 candidate tokens and emitting `_occ` as the next anchor—advancing 31 tokens in a single round (accepted prefix progression: `8 → 18 → 30`).

### Loss & Training
Both P1 and P2 are supervised across all valid non-anchor positions $\mathcal{T} \subseteq \{1,\dots,W-1\}$ with exponentially decaying position weights $w_i = \exp(-(i-1)/\gamma)$, emphasizing earlier positions where mismatches truncate verification while retaining supervision over the full window:

$$
\mathcal{L}_{\mathrm{CE}}^{(k)} = -\frac{\sum_{i \in \mathcal{T}} w_i \log q_{\theta,i}^{(k)}(y_i^\star)}{\sum_{i \in \mathcal{T}} w_i}, \qquad \mathcal{L} = \mathcal{L}_{\mathrm{unmask}} + \mathcal{L}_{\mathrm{edit}},
$$

where $\mathcal{L}_{\mathrm{unmask}} = \mathcal{L}_{\mathrm{CE}}^{(1)}$ and $\mathcal{L}_{\mathrm{edit}} = \mathcal{L}_{\mathrm{CE}}^{(2)}$. Main experiments train on ~800K target-aligned responses (Nemotron Post-Training Dataset v2 chat/code/math splits + CodeAlpaca-20k, generated by Qwen3-4B/8B with thinking disabled) for 6 epochs using AdamW (LR $6\times 10^{-4}$, warmup 0.04, gradient clip 1.0, global batch size 16, sequence length 2,048, BF16, SDPA), conditioning the 5-layer drafter on target layers 1/9/17/25/33 with $\gamma=7$ and $\eta=0.5$. Window expansion runs 3,000 steps on a 200K subsample at LR $10^{-4}$ with $\gamma=11$ (256 anchors) for $W=24$ and $\gamma=15$ (192 anchors) for $W=32$.

## Key Experimental Results

### Main Results
Evaluated on a single NVIDIA H100 at batch size 1 (CUDA Graph drafting, eager target verification and autoregressive baseline, max 2,048 tokens, thinking disabled) across seven benchmarks—Math (GSM8K, MATH-500, AIME25), Code (HumanEval, MBPP, LiveCodeBench), and Chat (MT-Bench). Metrics are seven-suite macro-average accepted tokens per round $\tau$ (including the bonus target token) and end-to-end speedup. Baselines run at their native $W=16$; DEdit uses $W=32$ P3.

| Target & Decoding | Method | MATH-500 (Speedup / $\tau$) | LCB (Speedup / $\tau$) | MT-Bench (Speedup / $\tau$) | 7-Suite Avg. Speedup | 7-Suite Avg. $\tau$ |
|---|---|---|---|---|---|---|
| Qwen3-4B ($T_p=0$) | DFlash ($W=16$) | 6.52× / 7.76 | 4.81× / 5.83 | 2.98× / 4.17 | 4.81× | 5.89 |
| Qwen3-4B ($T_p=0$) | DSpark ($W=16$) | 6.52× / 9.02 | 5.32× / 7.14 | 2.67× / 4.53 | 4.99× | 6.91 |
| Qwen3-4B ($T_p=0$) | Domino ($W=16$) | 7.21× / 8.87 | 5.30× / 6.39 | 3.13× / 4.53 | 5.30× | 6.60 |
| Qwen3-4B ($T_p=0$) | **DEdit P3 ($W=32$)** | **8.18× / 10.67** | **5.71× / 7.61** | **3.17× / 5.11** | **5.72×** | **7.58** |
| Qwen3-8B ($T_p=0$) | DFlash ($W=16$) | 6.39× / 7.91 | 5.06× / 6.17 | 2.81× / 4.05 | 4.93× | 5.99 |
| Qwen3-8B ($T_p=0$) | DSpark ($W=16$) | 6.78× / 9.42 | 5.38× / 7.60 | 2.57× / 4.57 | 5.16× | 7.20 |
| Qwen3-8B ($T_p=0$) | Domino ($W=16$) | 7.66× / 9.06 | 5.40× / 6.73 | 3.00× / 4.48 | 5.56× | 6.79 |
| Qwen3-8B ($T_p=0$) | **DEdit P3 ($W=32$)** | **8.68× / 10.94** | **6.04× / 8.00** | **3.16× / 4.89** | **5.97×** | **7.75** |
| Qwen3-4B ($T_p=1$) | Domino ($W=16$) | 5.76× / 7.07 | 4.90× / 5.89 | 2.91× / 4.11 | 4.56× | 5.61 |
| Qwen3-4B ($T_p=1$) | **DEdit P3 ($W=32$)** | **6.37× / 8.26** | **5.22× / 6.71** | **3.01× / 4.58** | **4.88×** | **6.22** |
| Qwen3-8B ($T_p=1$) | Domino ($W=16$) | 5.72× / 7.01 | 5.10× / 6.22 | 2.72× / 3.93 | 4.50× | 5.51 |
| Qwen3-8B ($T_p=1$) | **DEdit P3 ($W=32$)** | **6.47× / 8.02** | **5.64× / 7.18** | **2.89× / 4.27** | **4.90×** | **6.09** |

### Ablation Study
Window-scaling and pass ablations on Qwen3-4B ($T_p=0$, 7-suite macro-average $\tau$), alongside controlled 100K training ablations where a frozen DFlash drafter supplies P1 and a separate P2 editor is evaluated at $W=16$:

| Axis | Config | $W=16$ ($\tau$) | $W=24$ ($\tau$) | $W=32$ ($\tau$) | Note |
|---|---|---|---|---|---|
| Window & passes | DFlash (P1) | 5.89 | 6.01 | 6.01 | only +2.1% from $W=16$ to 32 |
| Window & passes | Domino (P1) | 6.60 | 6.91 | 6.93 | only +5.0% from $W=16$ to 32 |
| Window & passes | DEdit (P1) | 5.82 | 5.93 | 5.93 | on par with DFlash without editing |
| Window & passes | DEdit (P2) | 6.63 | 7.02 | 7.12 | first edit opens clear gap |
| Window & passes | **DEdit (P3)** | **6.87** | **7.39** | **7.58** | +10.3% gain from $W=16$ to 32 |
| Training (100K, $W=16$) | **Full (Joint + ProposalMix)** | **5.499** | — | — | full training scheme |
| Training (100K, $W=16$) | w/o Joint ($\mathcal{L}_{\mathrm{edit}}$ only) | 5.414 | — | — | -0.085 drop |
| Training (100K, $W=16$) | w/o ProposalMix (raw P1) | 5.355 | — | — | -0.144 drop |
| Training (100K, $W=16$) | w/o Both | 5.242 | — | — | -0.257 drop |

### Key Findings
- **Wider windows pay off primarily as editing context rather than extra verification candidates**: Expanding $W=16$ to $W=32$ barely helps unedited drafts (+2.1% for DFlash; 5.82 to 5.93 for DEdit P1), whereas DEdit P3 gains +10.3% (6.87 to 7.58), and the unsupervised second edit (P3) adds +0.46 at $W=32$ versus +0.24 at $W=16$.
- **ProposalMix halves harmful edits**: On identical frozen drafts, ProposalMix cuts the share of rounds where editing shortens the accepted prefix from 9.9% to 4.7%, increases large repairs ($\ge 5$ tokens) from 5.4% to 6.7%, and lifts mean edit gain from 0.687 to 0.797.
- **Bidirectional future context drives the advantage over causal correctors**: Applied to identical Domino drafts, each additional correct future token after the first mismatch increases DEdit P2's acceptance lead over Domino by +0.140 tokens (95% CI `[0.130, 0.150]`). Replacing intra-proposal bidirectional attention with a causal mask on fixed DEdit weights drops accepted tokens on General by 0.222 (P2) and 0.290 (P3), reducing first-error repair rate (29.68% vs. 27.10% at P3) while increasing prefix corruption (3.14% vs. 4.69%).
- **Gains scale with output predictability**: Across controlled slices, bidirectional attention adds +0.290 (General), +0.253 (Reasoning), and +0.260 (Summary) tokens at P3, jumping roughly threefold to +0.897 on the synthetic Copy-heavy task. Conversely, on HumanEval and MBPP, DEdit and DSpark stay within 4% of each other.
- **Diminishing returns beyond two editing passes**: At $W=32$ ($T_p=0$), moving from P2 to P3 boosts $\tau$ from 7.123 to 7.577 and speedup from 5.478× to 5.724×; P4 raises $\tau$ further to 7.770 but adds only 0.19% speedup (5.735×), making P3 the practical sweet spot.

## Highlights & Insights
- **Reframing parallel draft independence as an asset**: Rather than treating independent parallel predictions solely as a flaw to fix with causal heads, DEdit recognizes that independence preserves correct downstream tokens past the first error and exploits them bidirectionally to repair the prefix.
- **Zero-parameter-overhead reuse across passes**: Supervising only P1 and P2 on shared weights avoids a separate editor model and naturally generalizes to P3/P4 inference passes without architectural changes.
- **Prefix-verification-aligned editing via ProposalMix**: Standard token-level denoising under-penalizes corrupting an already-correct prefix; confidence-based mixing explicitly teaches conservative preservation alongside targeted repair, a recipe transferable to non-autoregressive text editing and program repair.
- **Rigorous counterfactual and systems diagnostics**: Pairing fixed-weight causal-mask interventions with Nsight traces of CPU enqueue-ahead during CUDA Graph replay cleanly separates algorithmic acceptance gains from execution-backend effects.

## Limitations & Future Work
- **Single-request, backend-dependent wall-clock gains**: The authors note that speedups are measured at batch size 1 with CUDA Graph drafting and eager target verification, where host enqueue-ahead partially hides drafting latency; in production continuous-batching serving, extra editing passes may expose higher compute overhead.
- **Unnecessary editing passes**: Roughly two-thirds (66.5%) of editing rounds leave the accepted prefix unchanged while still incurring a drafter forward pass. Predicting when to skip editing or adapt window width from proposal confidence or pass-to-pass stability is a clear next step.
- **Limited target scale and mode coverage**: Evaluation covers Qwen3-4B and Qwen3-8B with thinking mode disabled, with each drafter trained from scratch per target; scaling controlled comparisons to 32B/70B+ models and reasoning-mode outputs remains open.

## Related Work & Insights
- **vs DFlash**: DFlash performs single-pass parallel block-diffusion drafting and plateaus when widening the window to $W=32$ (+2.1%); DEdit keeps the exact same 5-layer backbone but adds iterative bidirectional editing and ProposalMix, unlocking +10.3% window-expansion gains and substantially higher $\tau$ and speedups.
- **vs Domino / DSpark**: Domino (lightweight GRU corrector) and DSpark (low-rank Markov head with confidence-scheduled verification) restore causal dependencies left-to-right and therefore cannot see correct tokens past the first mismatch; DEdit exploits bidirectional future context to achieve the highest macro-average $\tau$ and speedup across all four model/temperature settings, though DSpark remains competitive on HumanEval and MBPP.
- **vs Iterative Refinement in Diffusion LMs (Mask-Predict, LLaDA2.1, Speculative Correction)**: Prior refinement work targets standalone non-autoregressive generation or token-level accuracy, whereas DEdit explicitly aligns iterative editing with speculative decoding's strict prefix-verification objective via ProposalMix and position-decay losses.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Cleverly turns discarded future tokens from parallel diffusion drafts into bidirectional repair context, paired cleanly with ProposalMix.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Covers seven benchmarks, two model scales, greedy/stochastic decoding, controlled ablations, causal-mask counterfactuals, and Nsight systems profiling, though larger targets and batched serving remain untested.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear narrative, restrained formulas, and refreshingly transparent discussion of execution-backend caveats and limitations.
- Value: ⭐⭐⭐⭐☆ Delivers strong acceptance and speedup gains with zero architectural changes to the drafter or verifier, opening a clear path toward adaptive multi-pass draft editing.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Draft in Parallel, Condition Through Depth: Adjacent Causal Injection for Speculative Decoding](draft_in_parallel_condition_through_depth_adjacent_causal_injection_for_speculat.md)
- [\[ICLR 2027\] D-cut: Adaptive Verification Depth Pruning for Batched Speculative Decoding](d-cut_adaptive_verification_depth_pruning_for_batched_speculative_decoding.md)
- [\[ICLR 2027\] On the SPOT: Enhancing Speculative Decoding for Diffusion Language Models via Commit-Order Prediction](on_the_spot_enhancing_speculative_decoding_for_diffusion_language_models_via_com.md)
- [\[ICLR 2027\] LiLiCorr: Lightweight Likelihood Correlation of Parallel Drafts for Speculative Decoding](lilicorr_lightweight_likelihood_correlation_of_parallel_drafts_for_speculative_d.md)
- [\[ICLR 2026\] Learning To Draft: Adaptive Speculative Decoding with Reinforcement Learning](../../ICLR2026/llm_efficiency/learning_to_draft_adaptive_speculative_decoding_with_reinforcement_learning.md)

</div>

<!-- RELATED:END -->
