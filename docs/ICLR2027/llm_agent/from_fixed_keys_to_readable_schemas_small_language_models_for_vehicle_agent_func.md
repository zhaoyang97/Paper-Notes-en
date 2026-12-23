---
title: >-
  [Paper Note] From Fixed Keys to Readable Schemas: Small Language Models for Vehicle Agent Function Calls
description: >-
  [ICLR 2027][LLM Agent][Function Calling] Controlled comparison of Functional Token vs. Schema-in-Prompt representations across 270M-1.7B SLMs on a 79-function Android Automotive benchmark, showing representation dictates unseen generalization (up to 84.1% vs. 0%) and availability-aware refusal at a 26-98x uncached prefill latency cost.
tags:
  - ICLR 2027
  - LLM Agent
  - Function Calling
  - Small Language Models
  - Vehicle Agent
date: 2026-12-19
content_hash: 4230e428f7b48c0f
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_agent/from_fixed_keys_to_readable_schemas_small_language_models_for_vehicle_agent_func/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_agent/from_fixed_keys_to_readable_schemas_small_language_models_for_vehicle_agent_func/) for clean math rendering, diagrams, and cross-venue search.

# From Fixed Keys to Readable Schemas: Small Language Models for Vehicle Agent Function Calls

**Conference**: ICLR 2027  
**arXiv**: [2609.09476](https://arxiv.org/abs/2609.09476)  
**OpenReview**: [https://openreview.net/forum?id=rsy4r7SUT9](https://openreview.net/forum?id=rsy4r7SUT9)  
**Area**: LLM Agent  
**Keywords**: Function Calling, Small Language Models, Vehicle Agent, Schema-in-Prompt, Functional Token  
**Web**: [https://en.papernotes.org/ICLR2027/llm_agent/from_fixed_keys_to_readable_schemas_small_language_models_for_vehicle_agent_func/](https://en.papernotes.org/ICLR2027/llm_agent/from_fixed_keys_to_readable_schemas_small_language_models_for_vehicle_agent_func/)  

## TL;DR
This paper introduces a 9,822-example single-turn vehicle function-calling benchmark spanning 79 Android Automotive functions and conducts a controlled comparison of Functional Token (FT) and Schema-in-Prompt (SIP) representations across 270M–1.7B SLMs, demonstrating that function-surface representation—rather than model scale alone—governs unseen-function generalization (up to 84.1% for SIP vs. 0% by construction for FT) and availability-aware refusal (up to 98.4%), at the expense of 26–98× uncached time to first call.

## Background & Motivation
In-vehicle voice assistants must translate natural-language driver commands into accurate vehicle-control function calls with valid arguments, or reliably refuse when a requested capability is unavailable. Unlike open-ended text generation, a spurious call can directly actuate physical hardware such as seats, windows, or climate controls. Meanwhile, the available function surface shifts across vehicle models, trim levels, model years, and over-the-air (OTA) software updates. Because on-board memory, latency budgets, and offline operation preclude cloud-hosted LLMs, small language models (SLMs) deployed on device are the practical choice.

For an on-device SLM, however, presenting the available function surface involves a fundamental trade-off. Functional Token (FT) methods—such as Octopus v2, ToolkenGPT, and prior pruned in-vehicle models—assign each supported function a dedicated vocabulary entry learned during training, yielding compact prompts and low latency, yet locking the task-level output space to training-time functions so every new feature requires vocabulary expansion and retraining. Conversely, Schema-in-Prompt (SIP) methods—as used in xLAM and Hammer—serialize the schemas of currently offered functions directly into the prompt, enabling zero-shot generalization to unseen functions at the cost of much longer contexts and heavier prompt prefill. Prior in-vehicle studies relied on small private function sets (e.g., eight functions) without public benchmarks capturing evolving function surfaces or availability-dependent refusal, leaving the respective roles of model scale and surface representation unclear.

This paper isolates representation from parameter count by constructing a reproducible benchmark grounded in an externally documented automotive API and comparing FT and SIP under matched fine-tuning across 270M–1.7B SLMs. **Core idea: by pairing an Android Automotive benchmark featuring family-level function holdouts and dynamic offered sets with a task-level output-support analysis and matched SLM experiments, the paper shows that function-surface representation—not parameter scaling alone—determines unseen generalization, availability-aware refusal, and inference cost.**

## Method

### Overall Architecture
Rather than proposing a new neural architecture, the paper establishes an end-to-end evaluation and analytical framework spanning benchmark construction, theoretical characterization, controlled fine-tuning, and device-proxy profiling. First, 79 controllable vehicle properties are extracted from Android Automotive OS `VehiclePropertyIds` and turned into a 9,822-example benchmark via label-first generation with strict Seen, Unseen, and Out-of-Scope splits. Next, FT and SIP are formalized through their task-level output support and Transformer prefill/KV-cache complexity. Finally, four 270M–1.7B SLMs are fine-tuned under matched recipes across three seeds for both representations and evaluated on exact accuracy, unsafe execution, over-triggering, and quantized CPU latency/memory.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Android Automotive<br/>VehiclePropertyIds Spec"] --> B["Label-First Benchmark & QC<br/>79 controllable functions -> 9,822 rows"]
    B --> C["Family Holdout & Dynamic Offered Sets<br/>Seen 56 / Unseen 18 / OOS 5"]
    C --> D["Output-Support & Cost Analysis<br/>Fixed FT support vs. dynamic SIP schemas"]
    D --> E["Matched Fine-Tuning & Device Proxy<br/>4 SLMs x 3 seeds + Q4_K_M profiling"]
    E --> F["Accuracy, Refusal & Latency Trade-offs"]
```

### Key Designs

**1. Label-First Benchmark & QC: guaranteeing legal targets while eliminating identifier leakage**

Synthetic tool-use corpora often generate natural-language utterances first and ask an LLM to infer structured labels afterward, risking illegal arguments or invented APIs. Here, the authors derive a fixed 79-function surface directly from Android Automotive `VehiclePropertyIds`, discarding read-only state sensors and encoding cabin areas (e.g., driver seat, rear windshield), numerical bounds, units, Booleans, and enums as explicit schema constraints. For every call-bearing example, a function and valid arguments are sampled and programmatically verified first; only then does `Llama-3.3-70B-Instruct` verbalize the validated call into diverse driver-style phrasing, followed by normalization and deduplication.

To prevent surface-form shortcuts where utterances literally expose function identifiers (Target Leakage), deterministic leakage checks flag and regenerate or discard offending rows. An independent cross-family model (`Mistral-Small-3.2-24B-Instruct`) provides diagnostic semantic screening without blind automated deletion, and manual inspection of a stratified 217-example Verified Slice (42 strata) confirms 100.0% faithfulness and 99.1% unambiguity. Applying the final leakage filter before scoring yields evaluation denominators of 545 Seen, 2,136 Unseen, and 533 Out-of-Scope examples.

**2. Family Holdout & Dynamic Offered Sets: testing OTA generalization and availability-aware refusal**

Withholding a single function while training on close siblings from the same control family allows models to succeed via shallow lexical overlap. Instead, the 18 Unseen Functions are withheld as eight complete control families—seat lumbar support, mirror positioning, defrosting, window child lock, fog lights, EV charging, cruise control, and steering-wheel heating—spanning every argument type in the surface. Although Unseen functions never appear as training targets, their schemas are mixed into training offered sets as non-target candidates (4–24 offered functions per example, median 14), allowing SIP to learn schema reading without enabling elimination shortcuts.

Out-of-Scope requests are explicitly split into two regimes: globally unsupported capabilities (1,156 rows, partitioned by underlying request type so paraphrases never leak across train/eval) and valid vehicle functions deliberately omitted from the current row's offered set (999 rows). This second category ensures that nearly identical utterances (e.g., locking the trunk) require execution when the function is offered and refusal when it is absent, isolating whether the model truly conditions on current availability.

**3. Output-Support & Cost Analysis: formalizing the generalization gap and prefill overhead**

Let $T \subseteq \mathcal{F}$ denote the set of Seen functions assigned dedicated Functional Tokens during training, $O_i \subseteq \mathcal{F}$ the offered set for instance $i$, and $\bot$ refusal. After task-level decoding, the admissible output sets of the two representations diverge fundamentally:

$$\mathcal{Y}_{\mathrm{FT}} = T \cup \{\bot\}, \qquad \mathcal{Y}_{\mathrm{SIP},i} = O_i \cup \{\bot\}$$

For any Unseen function $f_u \notin T$, $p_{\mathrm{FT}}(f_u \mid x_i) = 0$ holds by construction regardless of how many training examples are added, because no token decodes to $f_u$. By contrast, SIP binds its output support dynamically to the serialized offered schemas $\mathcal{S}(O_i)$: through a shared request–schema compatibility relation $s_\theta(x, f) = \phi_\theta(x)^\top \psi_\theta(S(f))$ and rejection threshold $\gamma_\theta(x, O)$, patterns learned on Seen functions transfer to $S(f_u)$ whenever $f_u \in O_i$. Explicitly observing $O_i$ also allows SIP to abstain whenever $\mathcal{C}(x_i) \cap O_i = \varnothing$, whereas the evaluated FT formulation omits $O_i$ from the input and therefore tends to invoke trained-but-unavailable functions.

This flexibility carries a direct sequence-length penalty: while FT processes only $L_{\mathrm{FT},i} = |x_i| + c_{\mathrm{FT}}$ tokens, SIP processes $L_{\mathrm{SIP},i} = |x_i| + |\mathcal{S}(O_i)| + c_{\mathrm{SIP}}$. Under dense Transformer self-attention, prefill attention compute scales as $\mathcal{O}(L_{\mathrm{SIP},i}^2)$ and KV-cache memory grows linearly with length. Appendix B.3 further generalizes this trade-off to $k$ in-context demonstrations, showing that demonstrations improve a joint risk–cost objective only when attainable gain $\Delta_{\mathrm{gain}}(k)$ exceeds the sum of the context gap $\Delta_{\mathrm{gap}}(\mathbf{E}_k)$ and weighted inference cost $\lambda \Delta_{\mathrm{cost}}(\mathbf{E}_k)$.

**4. Matched Fine-Tuning & Device Proxy: isolating representation effects and safety-critical errors**

The empirical grid evaluates four open-weight SLMs: `Gemma 3-270M` vs. tool-specialized `FunctionGemma-270M` (same-scale comparison of pretraining specialization) and `Qwen3-0.6B` vs. `Qwen3-1.7B` (within-family capacity scaling). Every model–representation pair is trained on the identical 6,597-example split across three independent seeds with matched greedy decoding and strict parsing rules.

Beyond exact-match accuracy, the authors track two safety-oriented behavioral rates: **Execution** on Unseen requests (producing any valid executable call, whose gap over exact accuracy measures dangerous mis-execution) and **Over-trigger** on Out-of-Scope requests (emitting a call instead of refusing). Relative inference efficiency is profiled on a Device Proxy by quantizing the fine-tuned checkpoints to GGUF `Q4_K_M` and serving them via `llama.cpp` on four Xeon 8580 CPU threads with a 4,096-token context window, measuring prompt tokens, median time to first call, and peak RSS.

### A Worked Example
Three representative benchmark rows illustrate how the offered set governs the required output:
- **Seen**: For `"Lock the boot."`, the 14 offered functions include `door_set_lock`, so the target call is `door_set_lock(area="DOOR_REAR", on=true)`.
- **Out-of-Scope**: For `"Lock the trunk."`, the wording is nearly identical, but `door_set_lock` is omitted from the 22 offered functions, making `decline` the only correct response. Because FT holds a trained token for `door_set_lock` without seeing the offered list, it frequently over-triggers, whereas SIP reads the offered schemas and refuses.
- **Unseen**: For `"Turn on the rear demister."`, the 18 offered functions include `hvac_set_defroster`, which was withheld as a training target. FT scores 0% by construction, while SIP interprets the offered schema and emits `hvac_set_defroster(area="WINDOW_REAR_WINDSHIELD", on=true)`.

### Loss & Training
All configurations use standard autoregressive fine-tuning for 3 epochs with learning rate $2 \times 10^{-5}$, batch size 16, max sequence length 4,096, and warmup ratio 0.03 across three seeds. Both 270M models and `Qwen3-0.6B` use full fine-tuning; `Qwen3-1.7B` uses LoRA ($r=16$) in the main grid, with a full fine-tuning SIP ablation reported separately. Inference uses greedy decoding capped at 128 generated tokens.

## Key Experimental Results

### Main Results
The table below consolidates main-grid accuracy (3-seed mean, %) alongside Unseen Execution and Out-of-Scope Over-trigger rates (combining Tables 2 and 3):

| Representation | Model | Seen Acc (%) | Unseen Acc (%) | Unseen Exec (%) | OOS Refusal (%) | OOS Over-trigger (%) |
|----------------|-------|--------------|----------------|-----------------|-----------------|----------------------|
| Functional Token | Qwen3-1.7B (LoRA) | 95.5 | 0.0 | 6.0 | 82.6 | 17.4 |
| Functional Token | Qwen3-0.6B | 97.9 | 0.0 | 0.4 | 83.1 | 16.9 |
| Functional Token | FunctionGemma-270M | 97.1 | 0.0 | 1.5 | 81.4 | 18.4 |
| Functional Token | Gemma 3-270M | 97.5 | 0.0 | 1.5 | 81.6 | 18.4 |
| Schema-in-Prompt | Qwen3-1.7B (LoRA) | 98.1 | **84.1** | 87.9 | 95.7 | 4.3 |
| Schema-in-Prompt | Qwen3-0.6B | **98.7** | 59.3 | 61.7 | **98.4** | **1.6** |
| Schema-in-Prompt | FunctionGemma-270M | 97.2 | 18.6 | 21.6 | 97.3 | 2.7 |
| Schema-in-Prompt | Gemma 3-270M | 97.6 | 15.6 | 18.2 | 96.9 | 3.1 |

To pinpoint the source of the Out-of-Scope gap, Table 5 decomposes requests for valid-but-omitted functions by whether FT holds a trained token for the missing function (3-seed mean refusal rate, %):

| Unavailable-Function Group | Model | FT Refusal (%) | SIP Refusal (%) |
|----------------------------|-------|----------------|-----------------|
| FT has a token ($n=92$) | Gemma 3-270M | 2.9 | 85.5 |
| FT has a token ($n=92$) | FunctionGemma-270M | 4.7 | 89.5 |
| FT has a token ($n=92$) | Qwen3-0.6B | 4.7 | **93.5** |
| FT has a token ($n=92$) | Qwen3-1.7B | 5.1 | 81.2 |
| FT has no token ($n=164$) | Gemma 3-270M | 99.2 | 99.8 |
| FT has no token ($n=164$) | FunctionGemma-270M | 98.8 | 99.0 |
| FT has no token ($n=164$) | Qwen3-0.6B | 99.6 | 99.6 |
| FT has no token ($n=164$) | Qwen3-1.7B | 97.6 | 97.8 |

### Ablation Study
The following tables summarize the SIP adaptation and prompt-format ablations (Table 6) and Device Proxy latency/memory profiling (Table 7, median over 3 runs on 4 Xeon 8580 CPU threads with `Q4_K_M`):

| Model | SIP Config | Seen (%) | Unseen (%) | OOS (%) | Note |
|-------|------------|----------|------------|---------|------|
| Qwen3-1.7B | LoRA $r=16$ (main grid) | 98.1 | **84.1** | 95.7 | stronger Unseen generalization |
| Qwen3-1.7B | Full fine-tune | **99.0** | 75.4 | **98.6** | higher Seen/OOS, -8.7% Unseen |
| FunctionGemma-270M | Uniform JSON Schema (main grid) | 97.2 | 18.6 | **97.3** | standardized across families |
| FunctionGemma-270M | Native tool-calling format | **97.4** | **24.9** | 94.8 | +6.3% Unseen, -2.5% OOS |

| Representation | Model | Prompt Tokens | Median Time to First Call (ms) | Median Peak RSS (MB) |
|----------------|-------|---------------|--------------------------------|----------------------|
| Functional Token | Qwen3-1.7B | 14 | 104 (91–360) | 2,683 |
| Functional Token | Qwen3-0.6B | 14 | 141 (124–143) | 1,216 |
| Functional Token | FunctionGemma-270M | 16 | 82 (77–90) | 408 |
| Functional Token | Gemma 3-270M | 16 | 87 (64–88) | 407 |
| Schema-in-Prompt | Qwen3-1.7B | 1,799 | 10,206 (10,039–10,319) | 6,514* |
| Schema-in-Prompt | Qwen3-0.6B | 1,799 | 5,593 (5,254–5,666) | 5,126* |
| Schema-in-Prompt | FunctionGemma-270M | 1,921 | 2,338 (2,290–2,349) | 1,208* |
| Schema-in-Prompt | Gemma 3-270M | 1,921 | 2,277 (2,248–2,341) | 1,208* |

> Note: Peak RSS values marked with `*` include `llama-server`'s host-memory prompt cache retaining all 20 measured prompts (~3.9 GB for Qwen3's 20 × 1,799-token FP16 KV states). Disabling this cache brings `Qwen3-0.6B` SIP peak RSS close to `Qwen3-0.6B` FT.

### Key Findings
- **Seen-function accuracy is already near saturation**: Across 270M–1.7B models, Seen accuracy sits in the 95.5%–98.7% band, peaking at `Qwen3-0.6B` SIP (98.7%). Two-sided exact McNemar tests find no significant Seen difference between `FunctionGemma-270M` SIP and `Qwen3-1.7B` SIP on any seed ($p = 0.607, 0.267, 0.238$).
- **Unseen generalization requires both schema representation and model capacity**: FT achieves 0.0% Unseen accuracy by construction while still mis-executing up to 6.0% of Unseen requests (`Qwen3-1.7B` FT). Under SIP, Unseen accuracy climbs sharply with scale (15.6% → 18.6% → 59.3% → 84.1%), and function-calling pretraining gives `FunctionGemma-270M` a statistically significant edge over `Gemma 3-270M` on every seed ($p \le 4.5 \times 10^{-4}$).
- **The refusal gap concentrates almost entirely on trained-but-unavailable functions**: When FT has no token for an omitted function ($n=164$), both representations refuse at 97.6%–99.8%. When FT does hold a token ($n=92$), FT refusal collapses to 2.9%–5.1%, whereas SIP maintains 81.2%–93.5%, directly confirming the role of conditioning on the offered set.
- **Prefill latency—not per-request memory—is SIP's primary bottleneck**: Adding 1,785–1,905 schema tokens inflates uncached time to first call by 26–98× (2.3–10.2 s on CPU, too slow for interactive use without prefix KV caching or candidate retrieval). Per-request memory overhead is small once the server's multi-prompt host cache is excluded.
- **Adaptation and format choices trade off Seen/OOS fit against Unseen transfer**: Full fine-tuning on `Qwen3-1.7B` SIP raises Seen (99.0%) and OOS (98.6%) but drops Unseen by 8.7 points (to 75.4%), while FunctionGemma's native prompt format boosts Unseen (+6.3 points) at a modest cost to OOS (-2.5 points).

## Highlights & Insights
- **Elevating surface representation to a first-class design axis**: Through concise output-support theory and matched SLM experiments, the paper clarifies that 270M models suffice for static function sets, whereas dynamic OTA surfaces make representation choice more decisive than parameter count.
- **Sharp availability-aware refusal diagnostics**: Pairing nearly identical utterances whose ground truth flips between execution and refusal based solely on the offered set exposes FT's <5.1% refusal failure mode on trained-but-absent functions, cleanly separating "unrecognized intent" from "unavailable capability."
- **Disciplined deployment analysis**: Rather than taking raw server RSS at face value, the authors diagnose the 3.9 GB host prompt-cache artifact and outline practical remedies—reusing prefix KV caches across requests (since vehicle offered sets change only at OTA updates) or deploying a hybrid FT-core + SIP-fallback architecture.
- **Reusable benchmark blueprint**: The protocol—grounded API schemas, label-first validated generation, family-level holdouts, mixed offered sets, and safety-oriented Execution/Over-trigger metrics—transfers directly to smart-home, robotics, and mobile-OS on-device agents.

## Limitations & Future Work
- **Synthetic, single-turn text scope**: As the authors acknowledge, the benchmark is English-only, text-only, single-turn, and LLM-generated; it omits real driver speech, ASR transcription errors, multi-turn coreference, and stateful action chains.
- **Unmeasured inference-time mitigations and quantized accuracy**: Token masking for FT (blocking unavailable tokens during decoding), prefix KV-cache reuse for SIP, and exact accuracy after `Q4_K_M` quantization are discussed but not empirically benchmarked.
- **Cross-family and proxy-hardware constraints**: The 270M and 0.6B/1.7B models span different families (Gemma vs. Qwen3), main-grid `Qwen3-1.7B` uses LoRA rather than full fine-tuning, and latency is measured on a Xeon CPU proxy rather than automotive SoCs/NPUs.
- **Concrete next steps**: Benchmarking hybrid FT + cached-SIP routing, combining SIP with lightweight tool retrieval (e.g., TinyAgent) to shrink prompt length, and evaluating quantized checkpoints under noisy ASR inputs on actual automotive hardware.

## Related Work & Insights
- **vs Octopus v2 / ToolkenGPT / Sowti Khiabani et al. (2025)**: These works represent the Functional Token paradigm for compact edge tool calling (with Sowti Khiabani et al. evaluating eight proprietary vehicle functions); this paper quantifies FT's structural 0% unseen ceiling and <5.1% refusal rate on trained-but-omitted functions over a 79-function public API surface.
- **vs xLAM / Hammer / TinyAgent**: These methods adopt Schema-in-Prompt representations with masking, retrieval, or action specialization; this paper benchmarks SIP head-to-head against FT under matched SLM fine-tuning, charting SIP's exact generalization curve across 270M–1.7B and its uncached prefill penalty.
- **vs Talk2Car / DriveLM / Talk2Drive**: Prior automotive language interfaces focus on street-scene grounding, driving VQA, or trajectory/control planning; this work targets cabin and vehicle-property actuation (`VehiclePropertyIds`) and safety-critical refusal.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Rather than inventing a new architecture, it formalizes function-surface representation for on-device SLMs and delivers a clean, well-controlled Android Automotive benchmark.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Strong 4-model × 3-seed grid with McNemar tests, refusal decomposition, ablations, and CPU proxy profiling, missing only quantized accuracy and prefix-cached latency measurements.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear, disciplined, and refreshingly transparent about statistical claims, synthetic limits, and profiling artifacts such as host-cache RSS.
- Value: ⭐⭐⭐⭐☆ Directly informs architecture selection and hybrid FT/SIP deployment for automotive, mobile, and smart-home edge agents.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ACL 2026\] Don't Adapt Small Language Models for Tools; Adapt Tool Schemas to the Models](../../ACL2026/llm_agent/don39t_adapt_small_language_models_for_tools_adapt_tool_schemas_to_the_models.md)
- [\[ICLR 2027\] Context Language Models](context_language_models.md)
- [\[ACL 2026\] Lightweight LLM Agent Memory with Small Language Models](../../ACL2026/llm_agent/lightweight_llm_agent_memory_with_small_language_models.md)
- [\[ICLR 2027\] Agent-Reflex: Teaching Language Agents to Act Reflectively](agent-reflex_teaching_language_agents_to_act_reflectively.md)
- [\[ACL 2026\] Polaris: A Gödel Agent Framework for Small Language Models through Experience-Abstracted Policy Repair](../../ACL2026/llm_agent/polaris_a_gödel_agent_framework_for_small_language_models_through_experience-abs.md)

</div>

<!-- RELATED:END -->
