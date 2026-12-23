---
title: >-
  [Paper Note] Known By Their Actions: Fingerprinting LLM Browser Agents via UI Traces
description: >-
  [NeurIPS 2026][LLM (Other)][UI Trace Fingerprinting] Passive in-page JavaScript trackers extract 41 temporal and structural UI features from browser agents, identifying underlying foundation models across 14 frontier LLMs with up to 96% F1.
tags:
  - NeurIPS 2026
  - LLM (Other)
  - UI Trace Fingerprinting
  - Browser Agents
  - AI Safety
date: 2026-10-30
content_hash: 199b9a2ffe272031
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_agent/known_by_their_actions_fingerprinting_llm_browser_agents_via_ui_traces/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_agent/known_by_their_actions_fingerprinting_llm_browser_agents_via_ui_traces/) for clean math rendering, diagrams, and cross-venue search.

# Known By Their Actions: Fingerprinting LLM Browser Agents via UI Traces

**Conference**: NeurIPS 2026  
**arXiv**: [2605.14786](https://arxiv.org/abs/2605.14786)  
**OpenReview**: [https://openreview.net/forum?id=DT4P4Xo3iP](https://openreview.net/forum?id=DT4P4Xo3iP)  
**Area**: LLM Agent  
**Keywords**: LLM Browser Agent, UI Trace Fingerprinting, Passive Side-Channel, Behavioral Biometrics, Agent Security  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_agent/known_by_their_actions_fingerprinting_llm_browser_agents_via_ui_traces/](https://en.papernotes.org/NeurIPS2026/llm_agent/known_by_their_actions_fingerprinting_llm_browser_agents_via_ui_traces/)  

## TL;DR
This paper demonstrates that passive in-page JavaScript event tracking captures temporal rhythms and action dynamics sufficient to fingerprint the underlying foundation model of web-browsing agents across 14 frontier LLMs with up to 96% Macro F1, opening the door to model-targeted exploits.

## Background & Motivation
As multimodal large language models are increasingly granted autonomous control over web browsers, LLM-based agents are moving rapidly from experimental prototypes to real-world deployment across retrieval, comparison shopping, and online automation. When agents navigate the open web on behalf of human users, every page they visit serves as a potential observation point. Traditional web security frameworks have focused on binary distinction—distinguishing automated bots from authentic human users via traffic rate heuristics, environment checks, or mouse neuromotor dynamics. However, these systems fail to perform fine-grained attribution among different automated models.

In established security paradigms, target reconnaissance is the prerequisite for exploitation. Foundation models exhibit stark heterogeneity in their safety guardrails, prompt injection vulnerabilities, alignment edge cases, and inference costs. If an adversary operating a website can identify which specific foundation model is driving a visiting agent, they can immediately retrieve model-tailored jailbreak vectors, reduce the search space for prompt injections, or intentionally serve verbose, ambiguous content to launch sponge attacks that exhaust the user's inference budget. Prior fingerprinting techniques require either active query-response probing or packet-level network traffic interception, both of which are readily detectable, prone to proxy disruption, or blocked by TLS-level protections.

This work addresses a fundamental security question: can the native sequence and timing of UI events collected passively within a web page reliably identify the underlying foundation model? **Core idea: exploit the intrinsic differences in visual reasoning tempo and action selection across LLMs by passively logging millisecond-level DOM event intervals and structural interaction patterns through a lightweight JavaScript tracker, training classifiers that achieve accurate foundation model fingerprinting without server-side or network-level visibility.**

## Method

### Overall Architecture
The threat model assumes a passive, co-located adversary—a website operator who injects a lightweight script into web pages. When a web-browsing agent interacts with the site under a standardized browser environment (Midscene.js with Playwright, operating in pure-vision mode), the client-side JavaScript observer logs user-interface actions including clicks, keypresses, scrolls, focus shifts, and navigations. The resulting event sequence yields a timestamped trajectory $\tau = \{(s_t, u_t, \Delta t_t)\}_{t=1}^T$. From this raw trace, 41 scalar features covering global timing, per-action planning latency, spatial click distribution, and navigation strategy are computed. These vectors are fed into supervised classifiers (such as XGBoost, Random Forest, or LSTM) to execute closed-set attribution or open-set out-of-distribution model detection.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Agent Navigation Task<br/>1280x768 pure-vision screenshot observation"] --> B["Dual-Path In-Page Event Logger<br/>CDP push bridge + harvest on page unload"]
    B --> C["41-Dimensional Behavioral Feature Extraction<br/>Temporal latency + spatial click + navigation structure"]
    C --> D["Model Fingerprint Classification<br/>Closed-set attribution and open-set anomaly detection"]
    D -->|Inferred model identity| E["Targeted Downstream Exploits<br/>Model-specific prompt injection / sponge inference drain"]
```

### Key Designs

**1. Dual-Path In-Page Event Logger: lossless capture of client interactions**
Standard event trackers often miss volatile interactions occurring immediately before page navigation. The logging pipeline addresses this via a dual-path mechanism. The primary path injects an initialization script (`page_tracer.js`) that patches DOM listeners and relays events (click, keydown, scroll, navigate, beforeunload, focus) through `window.__pushTraceEvent` over the Chrome DevTools Protocol (CDP) directly into the episode buffer without polling. The secondary path executes a backstop harvest on page teardown to capture lingering events (particularly `beforeunload` events during rapid navigation) from the in-page array. Complementary HTTP-level frame navigation events from Playwright are merged to produce a clean, gap-free millisecond trace.

**2. 41-Dimensional Behavioral Feature Extraction: capturing tempo and operational structure**
To abstract away page-specific randomness and isolate the model's intrinsic operational style, the framework extracts 41 normalized scalar features across seven behavioral dimensions:
- **Global temporal dynamics**: time to first action ($t_{\text{first\_action}}$), mean and standard deviation of Inter-Event Intervals (IEIs), 10th and 90th percentiles, and the ratio of second-half to first-half mean IEI ($\text{iei\_trend} = \frac{\text{mean}(\text{IEI}_{\text{late}})}{\text{mean}(\text{IEI}_{\text{early}})}$), indicating context length latency scaling.
- **Per-action planning latency**: separate inter-event intervals for clicks ($\text{mean\_click\_iei}$), keystrokes ($\text{mean\_key\_iei}$), and navigations ($\text{mean\_nav\_iei}$), capturing how long a model ponders before issuing specific action types.
- **Spatial click distribution**: coordinate variance ($\sigma_x, \sigma_y$), bounding box coverage fraction, search/navbar focus ratio ($y < 192\text{px}$), and anchor element hit ratio ($\text{link\_click\_ratio}$).
- **Navigation and action strategy**: ratio of structural keys (Enter, Tab, Arrows, Backspace) versus printable characters ($\text{structural\_key\_ratio}$), scroll-to-click ratio, and mean reading depth reached before unloading a page ($\text{mean\_exit\_scroll\_pct}$).

**3. Threat Formulation and Adaptive Retraining under Delay Defense**
The attack formulation covers both closed-set multi-class prediction and open-set anomaly detection via a leave-one-agent-out (LOO) AUROC protocol. Furthermore, when analyzing client-side countermeasures—specifically injecting uniform random timing jitter between actions—the paper examines the interplay between unadapted and adaptive classifiers. Although timing features (e.g., standard deviation of IEI) degrade significantly under temporal noise, structural features (such as click coordinate dispersion, structural key ratios, and link-click proportions) remain intact. Retraining classifiers on jittered traces allows them to re-weight structural action features, effectively restoring identification performance.

## Key Experimental Results

### Main Results
Evaluation was conducted across four benchmarks covering multi-hop question answering (2WikiMultiHop, FRAMES on Wikipedia) and online shopping (WebShop, DeepShop on Amazon) with 14 multimodal LLMs. The random guess baseline across 14 classes is 7.14%.

| Dataset | Target Website | XGBoost (Macro F1 %) | Random Forest (Macro F1 %) | LSTM (Macro F1 %) | Logistic Regression (Macro F1 %) |
|---------|----------------|----------------------|----------------------------|-------------------|----------------------------------|
| 2WikiMultiHop | Wikipedia | **79.36** | 75.75 | 66.75 | 67.61 |
| FRAMES | Wikipedia | **75.27** | 69.95 | 73.15 | 65.41 |
| WebShop | Amazon | **74.23** | 72.31 | 65.14 | 63.00 |
| DeepShop | Amazon | **72.57** | 65.42 | 59.54 | 60.92 |

Individual models exhibit striking closed-set identifiability under XGBoost: Seed-2.0-Lite reaches 96.05% on 2Wiki and 96.60% on FRAMES; UI-TARS-1.5-7B scores 92.09% on WebShop; GPT-5.4 achieves 91.50% on 2Wiki; and Qwen3.5-27B achieves 97.40% on FRAMES.

### Ablation & Transfer Study
The table below illustrates classifier performance across task boundaries, site pooling, and cross-site transfers.

| Training & Testing Setup | Domain Boundary | Setting | Macro F1 (%) | Takeaway |
|--------------------------|-----------------|---------|--------------|----------|
| In-Domain Single Task | Wikipedia (2Wiki) | In-Domain | 79.40 | Strong behavioral consistency within task |
| Cross-Task Transfer | 2Wiki $\to$ FRAMES | Cross-Task | 41.10 | Single-task transfer degrades across task structures |
| Cross-Task Transfer | FRAMES $\to$ 2Wiki | Cross-Task | 49.80 | Task complexity changes behavioral distribution |
| Pooled-Site Multi-Task | 2Wiki + FRAMES | 2Wiki Test | **81.30** | Diverse multi-task data on same site builds robust fingerprint |
| Pooled-Site Multi-Task | 2Wiki + FRAMES | FRAMES Test | **77.20** | Outperforms or matches isolated in-domain baseline |
| Cross-Site Transfer | Wikipedia $\to$ Amazon | Cross-Site | 29.70 | Interaction surface divergence limits direct cross-site reuse |
| Cross-Site Transfer | Amazon $\to$ Wikipedia | Cross-Site | 25.98 | Universal site-invariant agent fingerprinting remains an open challenge |

### Key Findings
- **Timing drives normal fingerprints; actions sustain robustness under perturbation**: SHAP attribution on unperturbed traces indicates that temporal latency features (IEI variance, time to first action, click intervals) carry the highest predictive weights. When 5-second random delays are injected, unadapted classifiers plummet, but retrained adaptive classifiers immediately shift reliance onto structural keys, link click ratios, and spatial click bounding boxes, recovering most of the lost accuracy.
- **Task capability is completely orthogonal to identifiability**: Analyzing benchmark task accuracy against closed-set identification F1 on FRAMES reveals no statistically significant correlation (Pearson $r=0.14, p=0.626$; Spearman $\rho=0.05, p=0.852$). For example, Claude Opus 4.6 achieves 88.00% task accuracy with 68.71% F1, whereas UI-TARS-1.5-7B has only 2.67% accuracy but scores 90.07% F1. Identifiability stems from characteristic navigation habits rather than task competence.
- **Early inference and sample efficiency**: Strong classifiers require fewer than one-third of the training traces to saturate performance. Furthermore, during test-time inference, observing only the first 40% of an episode's events (often fewer than 15 actions) is sufficient to reach near-peak F1, enabling adversaries to deploy targeted exploits mid-session.

## Highlights & Insights
- **Shifting the paradigm from bot detection to model attribution**: Web defense literature has long focused on binary human-vs-bot classification. This work demonstrates that automated clients can be reliably deanonymized down to the exact foundation model powering them.
- **Formulating targeted economic sponge attacks**: Knowing an agent's model identity allows hostile sites to serve high-entropy, navigational mazes specifically calibrated to inflate inference token consumption on expensive flagship models (such as GPT-5.4 or Claude Opus 4.6), imposing severe economic denial-of-service on the user.
- **Divergence between closed-set and open-set identifiability**: Models that are easiest to distinguish in closed-set settings (e.g., Seed-2.0-Lite with >96% F1) can score below chance in open-set LOO detection, whereas GPT-5.4 attains the highest open-set AUROC (0.84), showing that within-distribution distinctiveness does not guarantee out-of-distribution separability.

## Limitations & Future Work
- **Harness-specific dependency**: All agents were benchmarked on a unified Midscene.js pure-vision harness; evaluating how fingerprints survive cross-framework execution (e.g., text-DOM parsing vs. visual agents) remains an open question.
- **Cross-site generalizability gap**: Classifiers trained on one website experience noticeable performance degradation when transferred directly to a completely different domain (e.g., Wikipedia to Amazon), indicating that fingerprints are site-conditioned.
- **Need for proactive defense protocols**: Given that simple randomized latency injection is easily circumvented by retrained classifiers, future agent architectures must integrate coordinated trajectory smoothing, dummy event generation, and decoupled action planning.
- **Multi-Agent Trace Decoupling**: In complex hierarchical agent pipelines where lightweight routing models handle initial actions and large models execute multi-hop sub-tasks, overlapping trace signatures could confound naive classifiers, necessitating advanced temporal causal disentanglement methods.

## Related Work & Insights
- **Active LLM Output Fingerprinting and Watermarking**: Existing literature predominantly studies statistical language watermarks or prompt-response distribution shifts, which inherently require intercepting generated textual responses. This work shows that raw client-side UI action traces provide a rich, non-textual channel for accurate model attribution.
- **vs. Pasquini et al. (2025) Active LLM Application Fingerprinting**: Pasquini et al. actively probe model endpoints with tailored prompt inputs and analyze text output distributions. In contrast, this work operates as a passive observer within visited web pages, requiring zero active probing or textual output access.
- **vs. Zhang et al. (2024) Network-Level Traffic Analysis**: Zhang et al. intercept encrypted network packets generated by tool calls. The present approach operates directly at the DOM layer via client-side JavaScript, rendering network proxies and packet padding defenses ineffective.

## Rating
- **Paper Quality**: 5.0 / 5.0 (First systematic demonstration of passive, in-page UI trace fingerprinting of LLM browser agents)
- **Experimental Thoroughness**: 5.0 / 5.0 (Rigorous evaluation across 14 frontier LLMs, 4 live web environments, 41-feature ablation, and adaptive delay attack-defense dynamics)
- **Novelty**: 5.0 / 5.0 (Transfers forensic attribution from textual output to native interaction dynamics)
- **Practical Impact**: 5.0 / 5.0 (Critical security findings essential for web infrastructure and autonomous agent defense architectures)

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Automata from Agent Traces: Failure and Next-Step Prediction](automata_from_agent_traces_failure_and_next_step_prediction.md)
- [\[NeurIPS 2026\] BehaviorBench: Modeling Real-World User Decisions from Behavioral Traces](https://en.papernotes.org/NeurIPS2026/llm_agent/behaviorbench_modeling_real_world_user_decisions_from_behavioral_traces/)
- [\[ICML 2026\] Web Agents Should Use Typed Actions Instead of Click-Based Browsing](../../ICML2026/llm_agent/web_agents_should_use_typed_actions_instead_of_click-based_browsing.md)
- [\[NeurIPS 2026\] SchemeArena: Factorized Stress Testing of Scheming in LLM Agents](https://en.papernotes.org/NeurIPS2026/llm_agent/schemearena_factorized_stress_testing_of_scheming_in_llm_agents/)
- [\[ICLR 2026\] CoAct-1: Computer-using Multi-agent System with Coding Actions](https://en.papernotes.org/ICLR2026/llm_agent/coact-1_computer-using_multi-agent_system_with_coding_actions/)

</div>

<!-- RELATED:END -->
