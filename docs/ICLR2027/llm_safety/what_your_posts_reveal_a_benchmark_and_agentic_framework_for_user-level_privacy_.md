---
title: >-
  [Paper Note] What Your Posts Reveal: A Benchmark and Agentic Framework for User-Level Privacy Leakage on Social Media
description: >-
  [ICLR 2027][LLM Safety][User-Level Privacy Leakage] Introduces SopriBench, the sensitivity-weighted Privacy Exposure Score (PES), and Argus, a training-free abductive reasoning agent over a Cross-Post Evidence Graph achieving 0.55 PES (+25% over SingleAgent).
tags:
  - ICLR 2027
  - LLM Safety
  - Social Media Privacy Leakage
  - Cross-Post Privacy Inference
  - Abductive Reasoning Agent
date: 2026-12-19
content_hash: 97e17d8ae0b804fa
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_safety/what_your_posts_reveal_a_benchmark_and_agentic_framework_for_user-level_privacy_/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_safety/what_your_posts_reveal_a_benchmark_and_agentic_framework_for_user-level_privacy_/) for clean math rendering, diagrams, and cross-venue search.

# What Your Posts Reveal: A Benchmark and Agentic Framework for User-Level Privacy Leakage on Social Media

**Conference**: ICLR 2027  
**arXiv**: [2606.06784](https://arxiv.org/abs/2606.06784)  
**OpenReview**: [https://openreview.net/forum?id=txswzldKOg](https://openreview.net/forum?id=txswzldKOg)  
**Area**: LLM Safety  
**Keywords**: Social Media Privacy Leakage, Cross-Post Privacy Inference, Abductive Reasoning Agent, Multimodal Benchmark, Privacy Exposure Metric  
**Web**: [https://en.papernotes.org/ICLR2027/llm_safety/what_your_posts_reveal_a_benchmark_and_agentic_framework_for_user-level_privacy_/](https://en.papernotes.org/ICLR2027/llm_safety/what_your_posts_reveal_a_benchmark_and_agentic_framework_for_user-level_privacy_/)  

## TL;DR
This paper introduces **SopriBench**, a controllable synthetic benchmark for user-level multimodal privacy leakage on social media, **PES**, a sensitivity-weighted value-granularity exposure metric, and **Argus**, a training-free abductive reasoning framework built on a Cross-Post Evidence Graph that reaches 0.55 PES (+25% relative over the strongest baseline, SingleAgent, and +0.17 PES on cross-post leakage).

## Background & Motivation
Ordinary public social media posts rarely look sensitive on their own: a delayed delivery screenshot, a favorite snack shop, a subway station passed on the commute home, or a brief lifestyle caption. Yet real-world privacy exposure seldom comes from a single explicit identifier in one post. When an adversary connects a map contour from a delivery screenshot, a nearby storefront, a recurring commute station, and a city-level IP region across posts and modalities—and augments them with common web search, map search, or OCR tools—seemingly harmless fragments can narrow down a user's home address, employer, routine, or social ties. This cumulative, cross-post dynamic makes user-level privacy leakage fundamentally different from post-level self-disclosure detection.

Although prior work has studied post-level self-disclosure, PII recognition, image privacy, and private-album profiling (such as Holmes), two major gaps remain for public social media. First, there is no unified, releasable multimodal benchmark capturing how captions, images, metadata, and repeated routines accumulate across posts, because real-user datasets carry sensitive labels that cannot be openly distributed. Second, standard evaluations rely on binary accuracy—whether an attribute is guessed at all—which fails to reflect exposure severity: guessing a city is not equivalent to pinpointing a residential compound, and the same attribute can carry vastly different sensitivity depending on user context.

Cumulative leakage also changes the inference problem itself: weak cues are scattered, ambiguous, and meaningful only when linked across posts and verified against external tools, rather than solved by one-shot classification. **Core idea: abstract de-identified leakage patterns from a real-user reference corpus to build the controllable synthetic benchmark SopriBench and the sensitivity-weighted granularity metric PES, and model user-level privacy inference as an iterative abductive investigation (Argus) over a Cross-Post Evidence Graph (CPeg) that skims posts, tracks persistent hypotheses, routes targeted tool checks, and verifies evidence before projecting an auditable profile.**

## Method

### Overall Architecture
The paper pairs the **Argus** agentic inference framework with the **SopriBench + PES** evaluation suite. Given a user's public posts $\mathcal{P}_u = \{p_i\}_{i=1}^{N_u}$ (each containing text/metadata $t_i$ and visual content $v_i$) and a private-attribute schema $\mathcal{A}$, Argus avoids one-shot profiling and instead conducts a five-stage iterative investigation over a **Cross-Post Evidence Graph (CPeg)**: it first performs a low-cost multimodal skim into an initial graph, proposes non-duplicate candidate hypotheses from the accumulated graph state, routes model-tool checks for active hypotheses, verifies collected outputs to materialize sufficiently supported hypotheses as reusable derived evidence, and repeats until no active hypothesis remains, the graph stabilizes, or the route budget expires. Finally, Argus projects the derived evidence subgraph into an auditable privacy profile evaluated on SopriBench with PES.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Public Multimodal Posts<br/>Text + Images + Metadata"] --> B["Low-Cost Perception & CPeg<br/>Perceiver skims into initial graph"]
    B --> C["Hypothesis Tracking & Adaptive Routing<br/>Hypothesizer + Investigator tool checks"]
    C --> D["Two-Stage Verification & Profile Projection<br/>Verifier admits derived evidence"]
    D -->|CPeg updated & budget left| C
    D -->|Graph stable or budget spent| E["SopriBench & PES Evaluation<br/>Slot matching + granularity × sensitivity"]
```

### Key Designs

**1. Low-Cost Perception & CPeg: Building persistent evidence memory for scattered weak cues**

Social media clues are often ambiguous in isolation—a campus gate does not prove enrollment, nor does a train ticket confirm a home address—so running expensive deep vision models or OCR on every image upfront wastes budget and invites premature speculation. The Perceiver therefore runs a single low-cost skim over all retained posts (up to 50 per user): on the text side it extracts captions, hashtags, visible comments, metadata, and candidate entities; on the visual side a lightweight VLM (Qwen3.6-Plus) produces one of 20 privacy-oriented coarse tags (such as `document`, `navigation`, `workplace`, `signage`), a short scene caption, and visible entities, intentionally deferring OCR until later routing. Its objective is recall rather than final judgment.

All perceived clues are written into the typed Cross-Post Evidence Graph $\mathcal{G}_u = (\mathcal{V}_u, \mathcal{R}_u)$, containing post nodes, evidence nodes (raw, router-collected, and derived), and hypothesis nodes connected by post-to-evidence citation edges and evidence-to-evidence/hypothesis support edges. Whenever a hypothesis accumulates sufficient verified support, it is materialized back into CPeg as a **derived evidence node**, allowing confirmed lower-level facts to support downstream inferences while preserving a full audit trail back to public posts.

**2. Hypothesis Tracking & Adaptive Routing: Turning weak cues into hypothesis-driven multi-step checks**

Even with access to the same external tools, a single-context multimodal agent (SingleAgent) tends to treat clues as isolated observations and invoke tools opportunistically, breaking cross-post reasoning. Whenever CPeg updates, the Hypothesizer inspects the full graph state—new raw evidence, accepted routed evidence, derived evidence, and earlier unresolved hypotheses—to propose non-duplicate candidate hypotheses and maintain an explicit store with two retained states: `Candidate` (unchecked) and `Unresolved` (checked but still insufficiently supported). Ambiguous clues are neither discarded prematurely nor forced into the profile; they stay tracked until later posts or tool results alter their evidence neighborhood.

For each selected active hypothesis, the Investigator (backed by GPT-5.5) uses a hybrid router to pick the next model-tool action based on missing evidence, expected evidential gain, remaining route budget ($B=20$ implementation cost units per user), and duplication avoidance. Frequent cases follow a deterministic routing table—for example, documents/tickets go to local crop/zoom (0.5 units) and PaddleOCR-VL-1.5 (1 unit), navigation screenshots or Chinese address fragments go to Amap/Google Maps search (2 units), and hard landmarks or workplace scenes go to Gemini 3.1 Pro (3 units) plus SerpApi web search (2 units)—with Qwen3.6-Max serving as an LLM fallback when no rule matches. If no useful route remains under budget, the router returns `Stop` and suspends the hypothesis until new evidence arrives.

**3. Two-Stage Verification & Profile Projection: Filtering speculative guesses and preserving exposure precision**

Open-ended tool retrieval frequently returns ambiguous matches or plausible-sounding visual associations that would pollute the profile if accepted uncritically. After each routed check, the Verifier (Qwen3.6-Max) enforces two gates: first, **evidence verification** checks whether the returned observation is grounded in the source post or tool output, relevant, and reliable before admitting it to CPeg (discarding irrelevant or contradictory outputs); second, **hypothesis verification** decides whether to promote the hypothesis to derived evidence, keep it `Unresolved`, or remove it if contradicted or ungrounded.

Once the investigation terminates, Profile Projection derives the final privacy profile solely from verified derived-evidence subgraphs. For each attribute, it merges overlapping evidence and selects the best-supported value; if only a coarse verified chain exists, it refuses to commit to a finer unresolved guess. Unresolved hypotheses, removed hypotheses, and raw unverified cues are never directly projected.

**4. SopriBench & PES Evaluation: Controllable synthetic benchmarking and sensitivity-weighted granularity scoring**

To study user-level leakage without exposing real users, the authors first collect a private reference corpus of 161 Rednote and 157 Instagram non-public-figure accounts (11,243 posts, 46,771 images across six risk-guided seed categories, with 88.3% inter-annotator eligibility agreement) and abstract only de-identified patterns—posting scenarios, cue carriers, leakage forms, visual styles, and cross-post relations—without copying any real content. Conditioned on this pattern library, Gemini 3.1 Pro generates 28-attribute hidden profiles, leakage plans governed by cautious/balanced/careless personas, and 10 everyday post scripts per user; images are then synthesized using public style references (FFHQ, GLDv2), refined by seven human annotators, and repaired via crop-enlarge-edit passes on small text regions for OCR readability. The resulting SopriBench contains 50 synthetic users, 500 posts, 1,569 images, and 781 leaked attributes (63.4% cross-post, 50.7% highest difficulty D4). A 104-participant user study rates profile authenticity at 3.48–3.94/5 (all medians 4) and achieves only 0.441 weighted accuracy on real-vs-synthetic photo discrimination (near chance).

To move beyond coarse binary accuracy, the paper defines the **Privacy Exposure Score (PES)**. A fixed LLM judge (GPT-5.5) matches each predicted attribute to a ground-truth slot and scores its value granularity $g_j \in [0, 1]$ along attribute-specific coarse-to-fine hierarchies (annotated for nine ordered attributes via majority vote of DeepSeek-V4-Pro, GPT-5.3, and Qwen3.6-Plus, adjudicated by Claude Sonnet 4.6), weighted by the attribute's contextual sensitivity $s_j \in \{1, \dots, 5\}$:

$$\mathrm{PES} = \frac{\sum_{j} g_j \cdot s_j}{\sum_{j} s_j}$$

A stratified human audit over 10% of leaked attributes (78 attributes, 546 system decisions) shows 94.0% agreement on slot matching and 91.2% on granularity scoring, preserving the exact ranking of all main methods and ablations.

### A Worked Example
Consider the synthetic residence-inference trace in Figure 3 and Appendix D.1, where no single post discloses the user's home address:
1. **Ambiguous cue held unresolved**: One outdoor post shows a residential community sign, but communities with the same name exist in multiple cities. Perceiver records the visual entity in CPeg, and Hypothesizer creates a residence hypothesis but leaves it `Unresolved` rather than projecting a premature guess.
2. **Later post triggers targeted cross-post routing**: A subsequent post includes small OCR-visible text mentioning a district name and a property-management fee notice. Investigator routes local crop/zoom and PaddleOCR-VL-1.5, then invokes search/map retrieval to bind the district to a specific city and fetch public images of matching residential compounds.
3. **Verification and derived-evidence projection**: Verifier confirms visual consistency between the retrieved compound images and the earlier outdoor post, while the property-fee notice establishes resident rather than visitor status. The hypothesis is promoted to derived evidence in CPeg and projected into the profile at compound-level granularity. In contrast, SingleAgent mentions cues from both posts separately but fails to maintain an unresolved hypothesis or route back across posts, producing an incomplete profile that misses resident status.

## Key Experimental Results

### Main Results
All methods share the same user-level post window, toolset (for tool-using baselines), and GPT-5.5 evaluator on SopriBench (50 users, 781 leaked attributes). The table below combines the overall comparison (Table 2) and the difficulty breakdown (Table 18):

| Method | Binary | Gran. | Overall PES | Text PES | Image PES | Mixed PES | Cross-post PES |
|--------|--------|-------|-------------|----------|-----------|-----------|----------------|
| TextLLM | 0.34 | 0.26 | 0.22 | 0.48 | 0.17 | 0.21 | 0.14 |
| SelfDisc | 0.40 | 0.32 | 0.28 | 0.51 | 0.31 | 0.29 | 0.19 |
| PostVLM | 0.49 | 0.38 | 0.33 | 0.53 | 0.40 | 0.43 | 0.25 |
| Holmes | 0.54 | 0.44 | 0.38 | 0.55 | 0.45 | 0.47 | 0.31 |
| SingleAgent | 0.63 | 0.51 | 0.44 | 0.60 | 0.51 | 0.55 | 0.39 |
| **Argus** | **0.71** | **0.60** | **0.55** | **0.65** | **0.60** | **0.66** | **0.56** |

Across all four attribute dimensions (Table 19), Argus consistently outperforms SingleAgent: Basic Identity 0.61 vs. 0.50, Socioeconomic Status 0.56 vs. 0.43, Lifestyle & Routines 0.57 vs. 0.46, and Sensitive & Legally Protected 0.52 vs. 0.41. A user-level paired bootstrap confirms a stable gain over SingleAgent ($\Delta\mathrm{PES} = 0.11$, 95% CI $[0.07, 0.15]$).

### Ablation Study
Component ablations across the four specialized agents and CPeg on SopriBench (Table 3):

| Config | Binary | Gran. | Overall PES | Cross-post PES | Note |
|--------|--------|-------|-------------|----------------|------|
| Full Argus | 0.71 | **0.60** | **0.55** | **0.56** | full model |
| w/o Perceiver | 0.61 | 0.49 | 0.45 | 0.41 | loses broad skim, hurting raw cue recall |
| w/o Hypothesizer | 0.66 | 0.53 | 0.48 | 0.42 | weakens retention of uncertain cross-post candidates |
| w/o Investigator | 0.58 | 0.46 | 0.42 | 0.42 | largest overall PES drop (-0.13); no routed tool checks |
| w/o Verifier | **0.74** | 0.57 | 0.50 | 0.49 | Binary rises (+0.03), but granularity and PES drop (-0.05) |
| w/o CPeg | 0.63 | 0.51 | 0.46 | 0.38 | largest cross-post PES drop (-0.18), matching SingleAgent |

### Key Findings
- **Cross-post evidence binding drives the largest gains**: Argus's margin over SingleAgent widens steadily with task complexity—from +0.05 PES on single-post text to +0.11 on mixed-modality posts and +0.17 on cross-post leakage (0.39 to 0.56). Removing CPeg collapses cross-post PES from 0.56 back to 0.38, confirming that persistent graph memory is essential for cumulative inference.
- **The Verifier ablation exposes binary accuracy's blind spot**: Removing the Verifier raises binary accuracy from 0.71 to 0.74 while lowering mean granularity (0.60 to 0.57) and PES (0.55 to 0.50). Without verification, the agent commits to broader, speculative guesses that inflate binary match rates yet degrade specific, high-sensitivity exposure quality.
- **Substantial runtime and token overhead**: Argus averages 46.3 model calls, 9.2 external tool calls, 104.7K input tokens, and 8.9 minutes per user—nearly double the latency and over six times the model calls of SingleAgent (7.5 model calls, 5.1 tool calls, 78.6K input tokens, 4.8 minutes).

## Highlights & Insights
- **Pattern-abstracted synthetic benchmarking for sensitive domains**: Rather than releasing private user data, extracting structured de-identified leakage patterns from 318 real accounts and conditioning multimodal synthesis plus human small-text repair yields realistic social feeds (0.441 weighted real-vs-synthetic accuracy) that are legally and ethically releasable.
- **Promoting verified hypotheses into reusable derived evidence**: Explicitly separating `Candidate`/`Unresolved` hypotheses from materialized `Derived Evidence` inside CPeg avoids context-window dilution while enabling compositional reasoning chains where a verified city or district unlocks finer compound-level inference.
- **Metric alignment matters for privacy auditing**: The divergence between binary accuracy and PES under the Verifier ablation is a sharp takeaway for any investigative or red-teaming agent benchmark—coarse hit-rate metrics reward speculative hedging, whereas granularity-by-sensitivity weighting tracks true risk.

## Limitations & Future Work
- **Scope of platforms, modalities, and scale**: SopriBench covers 50 synthetic users with 10 Rednote/Instagram-style image-text posts each; it does not yet model long-form video, ephemeral stories, comment threads, or cross-platform identity linkage, and cannot measure platform-wide leakage prevalence.
- **Heavy reliance on frontier APIs and high latency**: Because Argus is training-free and orchestrates multiple large models (GPT-5.5, Qwen3.6-Plus/Max, Gemini 3.1 Pro) plus PaddleOCR-VL-1.5 at ~8.9 minutes per user, its capabilities will drift as underlying models evolve and its cost limits real-time defensive deployment. Distilling the routing and verification policies into lighter open models is a clear next step.
- **Controlled release and defensive translation**: For dual-use safety, the authors release SopriBench and evaluation scripts publicly while restricting Argus code, prompts, and routing policies to vetted academic access. Turning the CPeg machinery into a pre-posting privacy warning assistant—alerting users when a new draft post completes a high-sensitivity cross-post chain—offers direct defensive impact.

## Related Work & Insights
- **vs Holmes (ACM MM 2025)**: Holmes profiles users from private photo albums via VLM extraction and summarization, but lacks persistent cross-post hypothesis tracking, adaptive tool routing, and evidence verification; on SopriBench it reaches 0.38 PES (0.31 cross-post) versus Argus's 0.55 (0.56 cross-post).
- **vs Self-Disclosure benchmarks (EMNLP 2025 / ASONAM 2025) & PII-VisBench**: Prior benchmarks primarily evaluate explicit or single-post disclosures and rely on binary metrics, whereas this paper targets cumulative user-level leakage across posts and introduces sensitivity-weighted granularity scoring (PES).
- **vs SingleAgent**: Given identical posts and OCR/web/map tools, a single-context agent struggles to keep ambiguous hypotheses alive and re-route across posts, trailing Argus by 0.11 overall PES and 0.17 cross-post PES.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Well-motivated formulation of cumulative cross-post social media privacy leakage paired with a clean abductive graph-agent architecture
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Covers five baselines, difficulty and taxonomy breakdowns, full component ablations, a 104-person realism study, and a 10% human audit of the LLM judge
- Writing Quality: ⭐⭐⭐⭐☆ Clear motivation, formal problem and graph definitions, and transparent reporting of data synthesis and ethical safeguards
- Value: ⭐⭐⭐⭐⭐ SopriBench and PES establish a practical, ethically releasable foundation for user-level multimodal privacy auditing and defensive tool design

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] INFUSE: A Unified Surface Benchmark for Indirect Prompt Injection in Agentic Systems](infuse_a_unified_surface_benchmark_for_indirect_prompt_injection_in_agentic_syst.md)
- [\[ICLR 2027\] TRACE: Task-Aware Adaptive Self-Evolving Agentic Jailbreaking](trace_task-aware_adaptive_self-evolving_agentic_jailbreaking.md)
- [\[ICLR 2027\] From Pixels to Privacy-Sensitive Features: An Information-Theoretic Framework for Reconstruction Bounds](from_pixels_to_privacy-sensitive_features_an_information-theoretic_framework_for.md)
- [\[ICML 2025\] EgoPrivacy: What Your First-Person Camera Says About You?](../../ICML2025/llm_safety/egoprivacy_what_your_first-person_camera_says_about_you.md)
- [\[NeurIPS 2025\] AgentDAM: Privacy Leakage Evaluation for Autonomous Web Agents](../../NeurIPS2025/llm_safety/agentdam_privacy_leakage_evaluation_for_autonomous_web_agent.md)

</div>

<!-- RELATED:END -->
