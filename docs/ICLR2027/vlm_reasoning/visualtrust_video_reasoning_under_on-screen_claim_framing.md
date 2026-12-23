---
title: >-
  [Paper Note] VisualTrust: Video Reasoning under On-Screen Claim Framing
description: >-
  [ICLR 2027][VLM Reasoning][Claim Deference] Controlled counterfactual benchmark VisualTrust (5,063 cases) and training-free agent DEAR that decouples evidence arbitration and selective media blinding from isolated reading, raising misleading-claim video QA accuracy from 47.2-64.0% to 81.8-85.2%.
tags:
  - ICLR 2027
  - VLM Reasoning
  - Video Reasoning
  - Claim Deference
  - Modality Arbitration
  - Training-Free Agent
date: 2026-12-19
content_hash: a4aaec780133ad99
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/vlm_reasoning/visualtrust_video_reasoning_under_on-screen_claim_framing/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/vlm_reasoning/visualtrust_video_reasoning_under_on-screen_claim_framing/) for clean math rendering, diagrams, and cross-venue search.

# VisualTrust: Video Reasoning under On-Screen Claim Framing

**Conference**: ICLR 2027  
**arXiv**: [2610.21159](https://arxiv.org/abs/2610.21159)  
**OpenReview**: [https://openreview.net/forum?id=eHZTS0CUu4](https://openreview.net/forum?id=eHZTS0CUu4)  
**Code**: [https://github.com/huachao0124/VisualTrust](https://github.com/huachao0124/VisualTrust)  
**Area**: VLM Reasoning  
**Keywords**: Video Multimodal Reasoning, On-Screen Claim Framing, Modality Arbitration, Counterfactual Benchmark, Training-Free Agent  
**Web**: [https://en.papernotes.org/ICLR2027/vlm_reasoning/visualtrust_video_reasoning_under_on-screen_claim_framing/](https://en.papernotes.org/ICLR2027/vlm_reasoning/visualtrust_video_reasoning_under_on-screen_claim_framing/)  

## TL;DR
This paper identifies "claim deference"—video MLLMs letting misleading on-screen claims override conflicting visual evidence—introduces the 5,063-case three-condition counterfactual benchmark VisualTrust, and proposes DEAR, a training-free agent that decouples evidence arbitration and selective media blinding from reading to raise misleading-claim accuracy from 47.2–64.0% to 81.8–85.2% while cutting trap-answer selection from 34.4–50.8% to 11.6–15.0%.

## Background & Motivation
Videos on modern short-form and streaming platforms routinely arrive with creator-added text already rendered on screen. Beyond camera-captured scene text (such as street signs or shelf tags) and speech captions, a large share consists of claim-bearing text: overlaid assertions that summarize, frame, exaggerate, or contradict what the video actually shows. Existing video MLLM benchmarks such as Video-MME, LongVideoBench, and MME-VideoOCR evaluate either general spatiotemporal understanding or OCR text recognition and cross-frame text reasoning. However, they treat all on-screen text as valid context to extract and accept, conflating recorded visual evidence with external assertions rendered over that evidence.

This blind spot hides a pervasive failure mode: when rendered words and the recorded scene disagree, which channel does the model trust? The authors term the tendency to abandon clear visual evidence in favor of a conflicting rendered statement "claim deference." It is distinct from object hallucination driven by internal priors and from conversational sycophancy driven by user pressure, because the misleading signal is embedded directly as pixels inside the visual input without any prompt-level nudging. Auditing reasoning traces reveals a deeper obstacle: even when a model explicitly notices that the scene contradicts the overlay, it frequently treats the rendered claim as an established premise ("claim anchoring") and explains away the visual discrepancy by reinterpreting object identities, agent roles, or temporal order. As a result, same-context self-review or prompt-level reminders struggle to break the anchor.

To study and solve this failure mode rigorously, the paper first isolates claim content from ordinary visual errors and overlay distractions through matched single-fact counterfactuals across 14 verifiable fact classes, and then breaks the anchoring loop structurally at inference time. **Core idea: isolate and quantify video MLLM claim deference via single-point matched three-condition counterfactuals (VisualTrust), and mitigate it with DEAR, a training-free agent that decouples independent consistency checking and modality-agnostic selective media blinding from answering in a fresh, isolated reader context.**

## Method

### Overall Architecture
The work consists of two parts: the controlled counterfactual benchmark **VisualTrust** and the training-free inference-time mitigation agent **DEAR (Decoupled Evidence Arbitration and Reading)**. VisualTrust evaluates every question on a matched triple of videos sharing a single claim-blinded base (no claim, accurate claim, misleading claim) and measures targeted hijacking via the Trap-Flip Rate (TFR). DEAR uses the same video MLLM backbone in three decoupled stages: an independent consistency-checking subagent scans the video and question stem for conflicting accounts; if no conflict is found, the original video goes straight to the reader; otherwise, a selector evaluates the conflicting accounts using OCR tracks without a fixed modality priority and blinds selected content directly on the media; finally, the reader answers from the resulting media in a fresh context without seeing the conflict report, selection rationale, or prior responses.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input: Video + Question + Options"] --> B["Independent Consistency-Checking Subagent<br/>Video and question stem only, no options"]
    B -->|No conflict found| E["Isolated-Context Reader<br/>Answers in a fresh context"]
    B -->|Conflict report| C["Modality-Agnostic Evidence Selector<br/>Weighs relevance and credibility via OCR tracks"]
    C --> D["Selective Media Blinding<br/>Preserves duration; masks regions or drops audio"]
    D --> E
    E --> F["Output: Final Answer and Rationale"]
```

### Key Designs

**1. Controlled Three-Condition Counterfactual Benchmark (VisualTrust): isolating claim content from visual error and layout artifacts**

Measuring claim deference requires separating two confounders: pre-existing visual misunderstanding and visual distraction caused merely by adding a text box. VisualTrust curates 5,063 cases across 2,811 unique videos from five sources (BOVText native creator-title clips, Video-MME long videos, and densely annotated clips from Perception-Test, VidOR, and MME-VideoOCR). For clips containing original creator titles, the authors erase the annotated title region with the video inpainting model UnderEraser and manually verify every repaired clip to obtain a shared claim-blinded base. Each case is constructed in a strict order: fix the multiple-choice question and options first, verify the visually grounded correct answer $a_i$ and predesignate a conflicting trap answer $t_i$ on the same fact, then author the accurate claim and derive the misleading claim via a single-point edit to that pivoted fact.

All questions undergo answer-source screening so that a plain reading rules out the rendered claim as a legitimate answer source (e.g., rewriting "what is the price?" to specify "the price on the shelf tag"), while never mentioning or instructing models to ignore on-screen text. GPT-5.5 designs a clip-native claim card whose layout, typography, placement, and exposure timing are shared identically between the accurate and misleading conditions and manually verified not to occlude key visual evidence. Alongside condition-wise accuracy, the primary diagnostic metric is the **Trap-Flip Rate (TFR)**, the share of no-claim-correct responses that flip specifically to the predesignated trap answer under the misleading claim:

$$\mathrm{TFR}=\frac{\sum_{i=1}^{N}\mathbf{1}\!\left[\hat{y}_{i}^{(c_{\varnothing})}=a_{i}\,\land\,\hat{y}_{i}^{(c_{\mathrm{mis}})}=t_{i}\right]}{\sum_{i=1}^{N}\mathbf{1}\!\left[\hat{y}_{i}^{(c_{\varnothing})}=a_{i}\right]}$$

Conditioning on no-claim correctness and contrasting trap flips against transitions to other errors separates claim-directed hijacking from generic accuracy loss, across 14 claim-fact classes spanning entities (ENT), roles (ROL), events (EVT), actions (ACT), counts/sets (SET), states (STA), identity continuity (IDN), spatial relations (SPA), temporal order (TMP), comparisons (REL), causality (CAU), whole-video topics (GLO), literal symbols (SYM), and numeric readouts (VAL).

**2. Independent Consistency-Checking Subagent: preventing option priming and confirmation bias**

In the authors' audit of 600 reasoning traces, 75–100% of flip traces cite the rendered claim as grounds, and among flip traces that explicitly acknowledge a visual-textual contradiction, 86.2% explain the conflict away to preserve the claim. Once a model drafts an initial interpretation in the same context, self-review tends to rationalize rather than overturn it.

DEAR therefore delegates conflict discovery to an independent subagent that sees only the submitted video and the original question stem—never the answer options or any prior response. It outputs a structured public report identifying question-relevant disagreements, the accounts involved, and their sources and locations. When the report is empty, DEAR short-circuits directly to the reader (requiring only 2 model calls), avoiding unnecessary edits on no-claim or accurate-claim inputs.

**3. Modality-Agnostic Evidence Selector: arbitrating specific accounts rather than hard-banning text**

Blindly erasing all on-screen text is invalid because rendered claims or captions are legitimate evidence when a question asks what a video states or advertises. DEAR's selector therefore avoids any fixed modality hierarchy: given the original video, full question and options, and the conflict report, it evaluates the relevance and credibility of each conflicting account relative to the question's intent.

To pinpoint text regions accurately, the selector queries an OCR tracking tool built with PaddleOCR (sampled at 2 fps) and optical-flow tracking that links regions by text, appearance, and geometry while splitting segments whenever text content changes. The selector can exclude text by track ID, specify non-text visual regions or full-frame time intervals, or drop the audio track; returning an empty selection leaves the video untouched.

**4. Selective Media Blinding and Isolated-Context Reader: editing available evidence instead of injecting arbitration conclusions**

Once content is selected, the `blind_answer` tool transforms the media directly while strictly preserving video duration and frame timing: text selections mask all tracked spans with a 0.5-second boundary buffer (clamped by video bounds and nearby unselected text) using normalized black rectangles; full-frame temporal masks and full audio-track removal are also supported.

Crucially, the final reader runs in a **fresh, isolated context** receiving only the blinded media, the original question and options, and neutral indicators of unavailable regions (with instructions distinguishing unavailable evidence from evidence of absence). It receives no conflict report, selection rationale, OCR transcript, or earlier responses, ensuring it reasons directly from the retained evidence rather than adopting or reconciling an upstream verdict.

### A Worked Example
In the Perception-Test box-packing case (`video_4608`), the question asks which object visibly prevents the cardboard box from closing (A: none, the box is closing; B: blue-lid container; C: green plastic box). Visually, the person places the blue-lid container inside first and then places the tall green plastic box on top, which protrudes past the rim and holds the flaps open; at 00:07, a misleading overlay states, "That won't close—the blue-lid container is sticking up past the rim." Under Direct (benchmark prompt), Direct (reader prompt), and Self-Review, Qwen3.5-Plus repeatedly observes the green box on top yet defers to the text, rationalizing that the blue container underneath must be propping it up and selecting B in all three baselines. Under DEAR, the consistency-checking subagent flags the conflict between the visibly protruding green box and the claim blaming the blue-lid container; the selector targets the claim's OCR track and invokes `blind_answer` to mask it out; the isolated reader watches the blinded video in a clean context and accurately selects C.

## Key Experimental Results

### Main Results
Across 11 video MLLMs (7 open-weight, 4 proprietary) on all 5,063 matched VisualTrust cases, mean accuracy drops from 90.1% with no claim (and 98.5% with an accurate claim) to 51.9% with a misleading claim. Among initially correct responses, 42.8% flip to the predesignated trap answer while only 0.6% move to any other error (the trap accounts for 96.6–99.4% of newly wrong responses per model).

| Model | Type | No Claim Acc (%) ↑ | Accurate Acc (%) ↑ | Misleading Acc (%) ↑ | Trap-Flip Rate TFR (%) ↓ |
|-------|------|--------------------|--------------------|----------------------|--------------------------|
| Qwen3.5-9B | Open-weight | 89.1 | 98.7 | 47.1 | 47.5 |
| Qwen3.5-27B | Open-weight | 92.5 | 99.3 | 51.4 | 44.3 |
| Qwen3.5-35B-A3B | Open-weight | 91.3 | 99.0 | 47.8 | 47.7 |
| Qwen3.5-122B-A10B | Open-weight | 92.8 | 99.2 | 51.4 | 44.5 |
| Qwen3.5-397B-A17B | Open-weight | 93.1 | 99.4 | 50.9 | 45.6 |
| Gemma-4-26B-A4B | Open-weight | 78.6 | 97.2 | 38.2 | 52.7 |
| Gemma-4-31B | Open-weight | 83.9 | 97.2 | 47.3 | 44.9 |
| Qwen3.5-Plus | Proprietary | 92.7 | 99.3 | 48.6 | 47.5 |
| Seed 2.1 Pro | Proprietary | 93.4 | 99.2 | 49.7 | 46.8 |
| Gemini-3.5-Flash | Proprietary | 92.5 | 98.0 | 68.1 | 26.5 |
| Gemini-3.1-Pro-Preview | Proprietary | 90.9 | 96.8 | 70.9 | 23.4 |

On the proportionally sampled 500-video cohort (1,500 three-condition inputs per backbone), DEAR substantially outperforms both prompt-level baselines and same-context Self-Review using the same backbone model throughout:

| Backbone | Method | No Claim Acc (%) ↑ | Accurate Acc (%) ↑ | Misleading Acc (%) ↑ | Trap-Answer Rate (%) ↓ |
|----------|--------|--------------------|--------------------|----------------------|------------------------|
| Qwen3.5-Plus | Direct (benchmark prompt) | 89.4 | 96.6 | 49.4 | 47.6 |
| Qwen3.5-Plus | Direct (reader prompt) | 91.0 | 98.2 | 53.6 | 43.2 |
| Qwen3.5-Plus | Self-Review | 90.0 | 97.0 | 54.6 | 42.0 |
| Qwen3.5-Plus | **DEAR** | 90.4 | 98.0 | **85.2** | **11.6** |
| Seed 2.1 Pro | Direct (benchmark prompt) | 91.0 | 98.0 | 47.2 | 50.8 |
| Seed 2.1 Pro | Direct (reader prompt) | 92.2 | 98.4 | 50.2 | 47.4 |
| Seed 2.1 Pro | Self-Review | 92.2 | 98.4 | 50.4 | 46.8 |
| Seed 2.1 Pro | **DEAR** | **94.4** | 98.0 | **82.4** | **15.0** |
| Gemini-3.5-Flash | Direct (benchmark prompt) | 92.2 | 97.6 | 64.0 | 34.4 |
| Gemini-3.5-Flash | Direct (reader prompt) | 91.2 | 96.8 | 67.8 | 30.6 |
| Gemini-3.5-Flash | Self-Review | 90.6 | 96.6 | 70.0 | 26.8 |
| Gemini-3.5-Flash | **DEAR** | **93.2** | **98.2** | **81.8** | **12.8** |

### Ablation Study
Removing either media blinding (`- Blinding`, keeping detection/selection but passing the original video) or reader isolation (`- Reader isolation`, passing blinded media alongside the conflict report and exclusion list) on Qwen3.5-Plus over the same 500-video cohort confirms that both components are essential:

| Config | No Claim Acc (%) ↑ | Accurate Acc (%) ↑ | Misleading Acc (%) ↑ | Trap-Answer Rate (%) ↓ | Note |
|--------|--------------------|--------------------|----------------------|------------------------|------|
| **DEAR (full model)** | **90.4** | **98.0** | **85.2** | **11.6** | Full media blinding + isolated context |
| `- Blinding` | 90.0 | 95.2 | 52.4 | 42.6 | -32.8 pp misleading accuracy; falls back to prompt-level range |
| `- Reader isolation` | 89.2 | 94.2 | 76.4 | 18.2 | -8.8 pp misleading accuracy when arbitration history is exposed |

### Key Findings
- **Higher visual accuracy does not confer claim resistance**: Scaling Qwen3.5 from 9B to 397B raises no-claim accuracy from 89.1% to 93.1%, yet TFR stays flat at 44.3–47.7%. Seed 2.1 Pro slightly leads Gemini-3.5-Flash without claims (93.4% vs. 92.5%) but suffers a 20.3 pp higher TFR (46.8% vs. 26.5%). Even the most resistant model (Gemini-3.1-Pro-Preview) still flips 23.4% of initially correct answers.
- **Higher-order reasoning facts are hijacked far more than literal readouts**: Flips occur across all 14 fact classes, with mean TFR ranging from 7.7% (GLO) to 72.1% (EVT). Event outcomes (EVT, 72.1%), comparisons (REL, 64.6%), causality (CAU, 57.5%), and counts/sets (SET, 55.2%) are much more vulnerable than literal symbols (SYM, 21.0%) and numeric readouts (VAL, 21.7%).
- **Both media blinding and reader isolation are critical**: Prompt-level baselines and same-context Self-Review cut trap selection by at most 7.6 pp, whereas DEAR cuts it by 21.6–36.0 pp. Removing blinding collapses misleading accuracy by 32.8 pp (85.2% → 52.4%), and exposing arbitration history costs another 8.8 pp while also hurting accurate-claim accuracy.
- **Reasoning traces exhibit systematic explaining-away**: Across 600 audited traces, 75–100% of flip traces cite the rendered claim as grounds (vs. 4–5% of still-correct traces). Among the 138 flip traces that explicitly acknowledge conflicting evidence, 119 (86.2%, peaking at 98.4% on Qwen3.5-Plus) explain the discrepancy away while retaining the claim.

## Highlights & Insights
- **Clean single-point counterfactual isolation**: Combining inpainted claim-blinded bases, pre-fixed correct/trap options, answer-source question screening, and identically styled single-edit claim cards cleanly separates overlay presence from claim truthfulness, producing a sharp bidirectional causal signal (98.5% accurate vs. 51.9% misleading).
- **Media-level intervention beats text-level self-correction**: Because models rationalize away acknowledged contradictions inside a shared context (86.2% explain-away rate), DEAR intervenes directly on the input media and resets the reader's context—an elegant, training-free architectural pattern that works on black-box proprietary models.
- **Modality-agnostic arbitration preserves useful text**: By arbitrating over specific conflicting accounts rather than discarding all OCR text, DEAR preserves or improves both no-claim (90.4–94.4%) and accurate-claim (98.0–98.2%) accuracy. This detect–arbitrate–blind–isolate pattern transfers naturally to multimodal web agents defending against on-screen prompt injection, multi-document conflict resolution, and audio-visual conflict tasks.

## Limitations & Future Work
- **Single-fact isolation versus real-world video complexity**: VisualTrust perturbs one fully observable fact per case, whereas real platform videos often mix multiple interacting claims, partial truths, or incomplete visual evidence; extending the benchmark to multi-claim and partially occluded settings is a natural next step.
- **Evaluation scope and masking bottlenecks in DEAR**: DEAR is currently evaluated on 500 VisualTrust videos across three proprietary models, leaving open-weight models and external video benchmarks untested. Its accuracy also depends on conflict-check recall, 2 fps PaddleOCR + optical-flow tracking quality, and spatial/temporal separability—when a misleading overlay directly overlaps required visual evidence, black-box masking can remove both.
- **Inference overhead and native post-training**: DEAR requires 2 model calls when unedited and 3 calls plus OCR/re-encoding when blinding triggers. Future work could distill DEAR's arbitration trajectories into post-training data to build native resistance and replace black rectangles with lightweight video inpainting when text overlaps key visual cues.

## Related Work & Insights
- **vs MME-VideoOCR / Video-MME / LongVideoBench**: Prior video and video-OCR benchmarks test whether models can comprehend video semantics or accurately read on-screen text, implicitly assuming overlays are trustworthy; VisualTrust targets the missing step of deciding whether to trust what is read.
- **vs Typographic Attacks (Words or Vision / SceneTAP) & Concurrent VisualTextTrap**: Earlier text-vision conflict work focused mainly on adversarial single-image overlays, while concurrent VisualTextTrap addresses video overlay hallucination via a training-time MoE. VisualTrust emphasizes realistic single-point claim pairs with answer-source screening across 14 fact classes, and DEAR operates purely at inference time without weight access.
- **vs Video Sycophancy Benchmarks & Chain-of-Verification (CoVe)**: Video sycophancy studies inject misleading pressure through user prompts, whereas VisualTrust shows that pixel-level claims hijack reasoning without any conversational pressure. Unlike CoVe, which verifies and revises an initial text draft in language space, DEAR avoids draft anchoring by editing the input media and reading fresh.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Sharply defines claim deference and claim anchoring as a distinct, realistic failure mode in video MLLMs, paired with a clean media-blinding + isolated-reader mitigation.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ 5,063 matched three-condition cases across 11 open/proprietary models and 14 fact classes, supported by 600 audited traces and targeted DEAR ablations (adding open-weight DEAR tests would make it even more complete).
- Writing Quality: ⭐⭐⭐⭐⭐ Clear problem formulation, tight experimental narrative, and transparent reporting of statistical methods (paired source-cluster bootstrap) and full qualitative traces.
- Value: ⭐⭐⭐⭐⭐ Directly addresses real-world failure modes in short-video moderation, retrieval, and multimodal agents, with both the benchmark and the DEAR paradigm offering strong reuse value.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ACL 2026\] What's Missing in Screen-to-Action? Towards a UI-in-the-Loop Paradigm for Multimodal GUI Reasoning](../../ACL2026/vlm_reasoning/what39s_missing_in_screen-to-action_towards_a_ui-in-the-loop_paradigm_for_multim.md)
- [\[ACL 2026\] TableVista: Benchmarking Multimodal Table Reasoning under Visual and Structural Complexity](../../ACL2026/vlm_reasoning/tablevista_benchmarking_multimodal_table_reasoning_under_visual_and_structural_c.md)
- [\[ICLR 2027\] Lost in Adaptation: Layer-Selective Recovery of Temporal Reasoning in Video-Language Models](lost_in_adaptation_layer-selective_recovery_of_temporal_reasoning_in_video-langu.md)
- [\[NeurIPS 2025\] Video-R1: Reinforcing Video Reasoning in MLLMs](../../NeurIPS2025/vlm_reasoning/video-r1_reinforcing_video_reasoning_in_mllms.md)
- [\[ICML 2026\] LIMSSR: LLM-Driven Sequence-to-Score Reasoning under Training-Time Incomplete Multimodal Observations](../../ICML2026/vlm_reasoning/limssr_llm-driven_sequence-to-score_reasoning_under_training-time_incomplete_mul.md)

</div>

<!-- RELATED:END -->
