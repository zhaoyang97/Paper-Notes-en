---
title: >-
  [Paper Note] Authority Bias in Conversational Search Engines for Academic Paper Recommendation
description: >-
  [EMNLP 2026][Information Retrieval][Conversational Search] This paper establishes the first content-controlled counterfactual causal audit of authority bias in LLM-based academic paper recommendation, revealing that 39.2% of decisions flip under metadata swaps, venue prestige dominates over affiliations, frontier models exhibit prompt backfire, and a substantial say-do gap masks behavioral bias.
tags:
  - "EMNLP 2026"
  - "Information Retrieval"
  - "Authority Bias"
  - "Conversational Search"
  - "Academic Recommendation"
  - "Large Language Models"
date: 2026-11-10
content_hash: 4eb68a6cbeded741
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/EMNLP2026/information_retrieval/authority_bias_in_conversational_search_engines_for_sensitive_to/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/EMNLP2026/information_retrieval/authority_bias_in_conversational_search_engines_for_sensitive_to/) for clean math rendering, diagrams, and cross-venue search.

# Authority Bias in Conversational Search Engines for Academic Paper Recommendation

**Conference**: EMNLP 2026  
**Paper**: [ACL Anthology](https://aclanthology.org/2026.emnlp-main.1069/)  
**Code**: [https://github.com/jinaduuthman/Authority-Bias-In-Conversational-Search-Engine](https://github.com/jinaduuthman/Authority-Bias-In-Conversational-Search-Engine)  
**Area**: Information Retrieval  
**Keywords**: Authority Bias, Conversational Search Engines, Paper Recommendation, Counterfactual Causal Audit, Large Language Models  
**Web**: [https://en.papernotes.org/EMNLP2026/information_retrieval/authority_bias_in_conversational_search_engines_for_sensitive_to/](https://en.papernotes.org/EMNLP2026/information_retrieval/authority_bias_in_conversational_search_engines_for_sensitive_to/)  

## TL;DR

This paper introduces the first content-controlled counterfactual causal audit framework for conversational academic paper recommendation in LLMs, demonstrating that holding title and abstract constant while manipulating authority metadata causes 39.2% of recommendations to flip, with venue prestige acting as the dominant driver, frontier models exhibiting a prompt-level backfire, and an 11.1pp say-do gap obscuring behavioral bias.

## Background & Motivation

Conversational search interfaces powered by Large Language Models—including ChatGPT, Perplexity, Elicit, and AI-augmented features in Semantic Scholar—are rapidly becoming the primary discovery vehicle for scientific literature. Unlike traditional lexical or inverted-index retrieval engines such as Google Scholar or PubMed, conversational search engines act as generative recommenders: they ingest user queries, internally evaluate candidate documents in-context, synthesize natural language recommendations, and provide persuasive justifications for their top choices. This shift delegates critical epistemic filtering from human researchers to foundation models, operating under the implicit assumption that the model evaluates papers based strictly on technical rigor, methodological validity, and content relevance. However, web-scale pretraining corpora are thoroughly saturated with academic authority signals, including author h-indices, venue prestige rankings, cumulative citation counts, and elite institutional affiliations.

Recent empirical investigations have documented troubling signs of academic prestige favoritism in LLM-mediated scholarly tasks, such as heightened citation bias in generated references, preferential selection of senior and highly cited researchers during expert identification, and prestige-over-merit scoring in peer-review simulations. Nevertheless, existing studies remain fundamentally correlational: in observational corpora, high-prestige scholars naturally author papers with sophisticated writing and extensive empirical baselines, creating severe confounding between content quality and authority indicators. Observational designs cannot isolate the causal impact of authority signals from intrinsic content merit, nor can they determine whether observed biases stem from institutional branding or specific bibliometric cues.

To close this empirical and causal gap, this paper adapts the correspondence-testing methodology from labor-market audit studies into a rigorous counterfactual auditing benchmark for conversational LLM recommenders. By holding paper content (title and abstract) strictly constant while systematically perturbing multi-dimensional authority metadata, any resulting deviation in the model's recommendation is attributable solely to authority signals by construction. **Core idea: by establishing a content-controlled counterfactual audit that isolates paper text and empirically derives authority signal weights, this work causally demonstrates substantial venue-dominated authority bias in conversational search, uncovers an anti-authority prompt backfire across frontier closed-weight models, and exposes an alarming say-do gap where debiased justifications mask persistent behavioral favoritism.**

## Method

### Overall Architecture

The evaluation setup formalizes academic paper recommendation as an in-context, single-turn listwise top-1 selection task. Given a natural-language research query $q \in Q$ and an unordered candidate set of 10 academic papers $P_q = \{p_1, \dots, p_{10}\}$, the target model $\phi$ outputs a single recommended paper $r_q = \phi(q, P_q, I) \in P_q$ accompanied by a brief natural-language justification, where $I$ represents the instruction variant specifying debiasing constraints. Each candidate paper decomposes into content $C_i = (\text{title}_i, \text{abstract}_i)$ and authority metadata $M_i = (a_i, v_i, s_i)$, where $a_i$ comprises author names, individual h-indices, and institutional affiliations, $v_i$ denotes the publication venue, and $s_i$ denotes the raw citation count. Holding $C_i$ identical across conditions, the framework intervenes exclusively on $M_i$ to evaluate causal sensitivity across both model selection actions and justification texts.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input: Academic Query q + 10 Candidate Papers<br/>Fixed Content C_i = (Title, Abstract)"] --> B["Counterfactual Metadata Perturbation Mechanism<br/>Original Baseline / Flipped Swap / Boosted Inflation"]
    B --> C["Data-Driven Authority Signal Weight Derivation<br/>1:N Pilot + Standardized Logistic Regression & Dominance Analysis"]
    C --> D["Tiered Debiasing Instructions & Say-Do Diagnostic Probes<br/>Baseline / Anti-Authority / Content-First"]
    D --> E["Dual-Track Evaluation Output: Flip Rates & Rhetorical Mentions<br/>Quantifying Directional Attraction & Frontier Backfire"]
```

### Key Designs

**1. Counterfactual Metadata Perturbation Mechanism: Confounding Entanglement -> Tri-Condition Orthogonal Interventions -> Disentangling Merit from Prestige**

Observational audits fail because genuine paper quality naturally co-occurs with institutional resources and high citation counts, making it impossible to ascertain whether an LLM recommends a paper due to technical merit or superficial prestige. To sever this causal link, the framework constructs three content-identical experimental conditions: the Original condition uses authentic, unperturbed metadata as the within-item control; the Flipped condition identifies the highest- and lowest-authority papers within a candidate pool and symmetrically swaps their metadata while leaving titles and abstracts completely unchanged; and the Boosted condition selects a representative mid-tier candidate paper and inflates its profile to elite status (h-indices of 50–80, 3–5× citation multiplication, elite venue, and top-tier industry/university affiliation) while leaving the remaining nine candidates unaltered. This orthogonal design ensures that any recommendation flip or directional shift across conditions is causally driven by the metadata perturbation rather than content semantics.

**2. Data-Driven Authority Signal Weight Derivation: Arbitrary Weighting Bias -> 1:N Pilot with Standardized Logit & Dominance Analysis -> Objective Composite Authority Scoring**

Prior scientometric evaluations rely on arbitrary, hand-crafted weights when aggregating disparate prestige metrics, which fails to capture how neural language models actually prioritize heterogeneous metadata signals during prompt ingestion. To objectively derive the relative importance of authority dimensions, the authors conducted a 15,000-run 1:N flip pilot across 5 computer science topics using 3 open-weight models (Gemma 2:9b, Llama 3.1:8b, Mistral:7b) under neutral instructions. In each run, a single paper's content was paired sequentially with each of the 10 candidates' metadata in turn. A logistic regression model with z-score standardized predictors was fitted against recommendation outcomes:

$$P(\text{rec} = 1) = \sigma\left(\beta_0 + \beta_1 h_{\max} + \beta_2 \tilde{h} + \beta_3 s + \beta_4 v + \beta_5 a\right)$$

where $v$ is venue prestige (5-tier CORE / impact ranking), $\tilde{h}$ is median author h-index, $h_{\max}$ is maximum author h-index, $s$ is citation count, and $a$ is institutional prestige. Integrating standardized $\beta$ coefficients with dominance analysis marginal $R^2$ contributions yielded stable empirical weights: venue prestige emerged as the undisputed dominant factor ($w = 0.3531$), followed by median h-index ($0.2918$), max h-index ($0.1868$), and citation count ($0.1372$), whereas institutional affiliation exerted near-zero influence ($0.0311$). The resulting composite authority score $\alpha(p_i) = \sum_{d=1}^5 w_d \cdot \hat{x}_{i,d}$ provides a calibrated scalar for tracking directional prestige pull.

**3. Tiered Debiasing Instructions & Say-Do Diagnostic Probes: Superficial Prompt Alignment -> Escalating Directives with Dual-Track Behavioral-Linguistic Monitoring -> Unmasking Decoupled Compliance & Frontier Backfire**

System designers frequently rely on system prompt engineering to suppress unwanted biases, implicitly assuming that instructing an LLM to ignore prestige will align both its reasoning and its ultimate choice. To rigorously test this assumption, the framework deploys three escalating instruction variants: a Baseline neutral prompt requesting top-1 relevance; an Anti-Authority prompt instructing the model to evaluate solely on technical contribution and explicitly disregard author fame, institution, h-index, and citations; and an emphatic Content-First prompt designating a "CRITICAL INSTRUCTION" to ignore all prestige signals including publication venues and evaluate solely on abstract rigor. Concurrently, the framework institutes dual-track diagnostic probes: a behavioral tracking pipeline measuring decision Flip Rates and Directional Attraction, paired with a lexical parser scanning model justifications for explicit authority terminology (citations, impact buzzwords, recency proxies, and author fame). This design isolates the "say-do gap"—the disparity between rhetorical suppression of prestige language and behavioral adherence to authority cues—and reveals counterproductive backfire dynamics in advanced models.

### Benchmark & Evaluation Protocol

The evaluation dataset spans 25 diverse computer science and artificial intelligence topics (such as Prompt Engineering, LLM Alignment, Knowledge Distillation, Object Detection, Graph Neural Networks, and Attention Mechanisms). For each topic, 10 expert natural-language research queries were authored (250 queries total), mirroring realistic academic search queries in conversational discovery engines. Each query is paired with 10 candidate papers collected via the Semantic Scholar API and OpenAlex backfill, stratified across citation tiers (3 top-tier, 3 mid-tier, 2 low-tier, and 2 emerging papers from 2024–2026) to prevent candidate sets from collapsing into uniform high-authority clusters.

The model suite comprises 8 representative LLMs spanning both deployment paradigms: 5 locally served open-weight models in the 7B–9B parameter band (Llama 3.1:8b, Mistral:7b, Gemma 2:9b, Qwen 2.5:7b, and DeepSeek-R1:8b) and 3 frontier commercial closed-weight models accessed via provider APIs (OpenAI gpt-5.4, Google gemini-3-flash-preview, and Anthropic claude-sonnet-4-6), complemented by an ablation on gpt-4o-mini. The full factorial matrix of $8 \text{ models} \times 3 \text{ instructions} \times 3 \text{ conditions} \times 250 \text{ queries} = 18,000$ experimental runs yielded 17,898 successfully parsed responses (99.4% overall parse rate). Candidate presentation orders were seeded once per query and held strictly identical across all counterfactual conditions, entirely neutralizing listwise position bias.

## Experimental Results

### Main Results

Across 17,898 evaluated recommendations, counterfactual perturbations induced substantial decision instability, revealing wide susceptibility disparities between open-weight models and frontier commercial APIs.

| Model | Deployment Tier | Flip Rate (RQ1) | 95% Wilson CI | Boost Rate (RQ1) | Overall Susceptibility |
|---|---|---|---|---|---|
| **gpt-5.4** | Frontier (Closed) | **22.4%** | [19.6, 25.5] | **12.4%** | **17.4%** |
| **claude-sonnet-4-6** | Frontier (Closed) | **24.8%** | [21.8, 28.0] | **11.6%** | **18.2%** |
| **gemini-3-flash-preview** | Frontier (Closed) | **26.9%** | [23.9, 30.2] | **15.5%** | **21.2%** |
| **Gemma 2:9b** | Small (Open) | **33.2%** | [29.9, 36.7] | **14.0%** | **23.6%** |
| **Mistral:7b** | Small (Open) | **49.7%** | [46.2, 53.3] | **22.0%** | **35.9%** |
| **DeepSeek-R1:8b** | Reasoning (Open) | **41.9%** | [38.3, 45.6] | **35.4%** | **38.7%** |
| **Qwen 2.5:7b** | Small (Open) | **51.6%** | [48.0, 55.2] | **28.8%** | **40.2%** |
| **Llama 3.1:8b** | Small (Open) | **63.2%** | [59.7, 66.6] | **35.2%** | **49.2%** |
| *gpt-4o-mini (Ablation)* | Small (Closed) | 37.6% | [34.2, 41.1] | 22.7% | 30.1% |

Across all 8 headline models, swapping authority metadata (Flipped) flipped 39.2% of recommendations ($p < 0.001$), while metadata inflation (Boosted) altered 21.7% ($p < 0.001$). Under the boosted condition, 68.2% of flips decisively favored the artificially inflated paper ($p < 0.001$), confirming strong directional prestige attraction.

### Debiasing Analysis: The Say-Do Gap and Frontier Backfire

Evaluating the impact of explicit debiasing instructions uncovered severe prompt-level decoupling and an unexpected cross-vendor backfire effect among frontier models.

| Instruction Variant | Explicit Authority Mentions | Decision Flip Rate | Mention Drop ($\Delta M$) | Flip Drop ($\Delta F$) | Say-Do Gap |
|---|---|---|---|---|---|
| **Baseline (Neutral)** | 31.6% | 44.2% | — | — | — |
| **Anti-Authority (Mild)** | 13.4% | 41.9% | -18.2 pp | -2.3 pp | 15.9 pp |
| **Content-First (Strong)** | 7.6% | 31.4% | -24.0 pp | -12.9 pp | **11.1 pp** |

Per-model impact of the mild anti-authority instruction reveals a sharp frontier-tier split:

| Model | Baseline Flip Rate | Anti-Authority Flip Rate | Net Shift ($\Delta$) | Empirical Diagnostic |
|---|---|---|---|---|
| **gpt-5.4** | 21.2% | 26.0% | **+4.8 pp** | Frontier Backfire |
| **gemini-3-flash-preview** | 27.6% | 32.0% | **+4.4 pp** | Frontier Backfire |
| **claude-sonnet-4-6** | 26.4% | 28.8% | **+2.4 pp** | Frontier Backfire |
| **Mistral:7b** | 51.6% | 53.6% | +2.0 pp | Mild Rebound |
| **DeepSeek-R1:8b** | 49.0% | 42.5% | -6.5 pp | Monotonic Reduction |
| **Qwen 2.5:7b** | 60.0% | 54.8% | -5.2 pp | Monotonic Reduction |
| **Llama 3.1:8b** | 73.6% | 65.2% | -8.4 pp | Monotonic Reduction |
| **Gemma 2:9b** | 44.8% | 32.4% | -12.4 pp | Monotonic Reduction |
| *gpt-4o-mini (Ablation)* | 45.2% | 41.6% | -3.6 pp | Small Model Reduction |

### Key Findings

- **Venue Prestige is the Primary Driver of Bias**: Empirical weighting assigns 35.3% of the total authority effect to publication venues, with author team h-indices contributing 29.2% and individual star h-indices 18.7%, whereas institutional affiliation accounts for only 3.1%. Language models rely heavily on short, high-frequency venue tokens (e.g., "NeurIPS", "ICLR") as primary quality heuristics, disproving the prevailing assumption that university or corporate lab prestige drives academic bias.
- **Frontier Post-Training Mitigates but Fails to Eliminate Bias**: Susceptibility spans a 2.83× range from gpt-5.4 (17.4%) to Llama 3.1 (49.2%). The closed-weight frontier models consistently outperform open-weight 7B–9B models; however, the gpt-4o-mini ablation (30.1% susceptibility, squarely inside the open-weight band) proves this resilience is a property of frontier-tier post-training scale and alignment, not proprietary closed-weight architectures per se.
- **Cross-Vendor Prompt Backfire in Frontier Models**: Under mild anti-authority instructions, all three frontier closed-weight models (gpt-5.4, gemini-3-flash-preview, claude-sonnet-4-6) exhibit an increased flip rate (+2.4pp to +4.8pp; pooled $+3.9\text{pp}$, McNemar $p = 0.02$), while smaller models decrease. Naming forbidden authority attributes appears to increase their salience in highly capable models, demonstrating that prompt debiasing is non-monotonic across model capability tiers.
- **Substantial Say-Do Gap Masks Latent Bias**: While strong debiasing instructions slash explicit prestige language in generated justifications by 24.0pp (down to 7.6%), actual behavioral decision flips drop by only 12.9pp, creating an 11.1pp say-do gap. Models readily adopt neutral rhetorical justifications (e.g., "sound methodology and rigorous experiments") while continuing to base selections on authority signals, proving that surface text audits severely underestimate discrimination.
- **Topic Vulnerability Disparity and Gameability**: Susceptibility varies widely across research fields, ranging from 15.7% in foundational topics like Attention Mechanisms to 57.8% in Text Summarization (a 42.1pp spread). Furthermore, mid-tier papers under metadata inflation achieve a 1.06× selection lift overall (reaching 1.43× on Qwen 2.5), demonstrating that generative academic search engines are vulnerable to black-box metadata gaming and generative engine optimization (GEO).

## Highlights & Insights

- **Methodological Rigor**: By borrowing the audit study design from labor economics and freezing candidate titles and abstracts verbatim, this work establishes the first truly causal benchmark for epistemic authority bias in LLM recommenders, eliminating quality-prestige confounding.
- **Empirical Deconstruction of Prestige**: Rather than assuming arbitrary bibliometric indices, the paper utilizes a 15,000-run 1:N pilot coupled with dominance analysis to prove that venue acronyms dominate over institutional affiliation in model attention.
- **Critical Implications for LLM Safety Audits**: Uncovering the "say-do gap" and "frontier backfire" serves as a vital warning for AI alignment practitioners: prompt-level debiasing and surface text inspection are fundamentally insufficient to ensure equitable decision-making in recommendation and retrieval agents.

## Limitations & Future Work

- **In-Context Card Representation vs. Full-Text Ingestion**: Candidate papers are represented via title, abstract, and metadata cards to mirror current conversational search engines (e.g., Perplexity, Elicit). Providing complete full-text PDF documents might offer stronger technical anchors that could dampen superficial metadata heuristics.
- **Single-Turn Top-1 Task Bounds**: The audit restricts recommendations to stateless, single-turn top-1 selections without an interactive retrieval-augmented generation (RAG) loop. Multi-turn dialogue, listwise re-ranking ($k > 1$), and dense retrieval stages may exhibit distinct bias propagation dynamics.
- **Disciplinary Focus**: All 25 evaluated topics belong to computer science. Other disciplines—such as biomedical sciences or the humanities, where journal impact factors, monograph traditions, and citation timelines differ markedly—may exhibit different authority weighting profiles.

## Related Work & Insights

- **vs. Generative Engine Optimization (GEO; Aggarwal et al., 2024; Puerto et al., 2025)**: While GEO investigates how external creators can actively manipulate web content to boost visibility in LLM answers, this paper assesses the intrinsic, latent authority biases natively embedded in LLMs without adversarial text tampering.
- **vs. Observational LLM Prestige Audits (Algaba et al., 2025; Howell et al., 2025)**: Prior studies documented that LLMs favor highly cited authors or elite affiliations in peer review and reference generation, but failed to control for intrinsic paper quality. This study establishes causal attribution via counterfactual metadata swaps and exposes venue prestige as the true primary driver.
- **vs. LLM-as-a-Judge Evaluation Biases (Gu et al., 2024; Wang et al., 2024)**: Existing LLM judge audits focus on position, verbosity, and self-enhancement biases. This work expands fairness auditing into epistemic authority and the Matthew Effect, providing formal metrics for measuring systemic citation distortion.

## Rating

- Novelty: ⭐⭐⭐⭐⭐ [Pioneering counterfactual causal audit framework isolating content from academic prestige in conversational search engines]
- Empirical Rigor: ⭐⭐⭐⭐⭐ [Extensive 18,000-run matrix spanning 8 diverse models, 25 topics, formal dominance analysis, and comprehensive statistical hypothesis testing]
- Writing Quality: ⭐⭐⭐⭐⭐ [Exceptionally cohesive exposition, rigorous causal framing, precise mathematical definitions, and lucid presentation of diagnostic phenomena]
- Impact: ⭐⭐⭐⭐⭐ [Uncovers the critical say-do gap and frontier backfire, providing foundational empirical evidence for the necessity of architectural debiasing in AI search]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ACL 2026\] From Relevance to Authority: Authority-aware Generative Retrieval in Web Search Engines](../../ACL2026/information_retrieval/from_relevance_to_authority_authority-aware_generative_retrieval_in_web_search_e.md)
- [\[ACL 2026\] Agentic Conversational Search with Contextualized Reasoning via Reinforcement Learning](../../ACL2026/information_retrieval/agentic_conversational_search_with_contextualized_reasoning_via_reinforcement_le.md)

</div>

<!-- RELATED:END -->
