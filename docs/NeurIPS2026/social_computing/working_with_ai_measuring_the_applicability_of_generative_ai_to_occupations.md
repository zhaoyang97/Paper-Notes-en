---
title: >-
  [Paper Note] Working with AI: Measuring the Applicability of Generative AI to Occupations
description: >-
  [NeurIPS 2026][Social Computing][Generative AI] Analyzing 200k real-world Microsoft Bing Copilot conversations, this paper introduces a dual-track classification pipeline distinguishing user goals from AI actions and formulates a coverage-completion-scope applicability metric, demonstrating that generative AI primarily impacts information work across virtually all occupations.
tags:
  - "NeurIPS 2026"
  - "Social Computing"
  - "Generative AI"
  - "Occupational Applicability"
  - "Human-AI Collaboration"
  - "O*NET"
  - "Labor Economics"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/social_computing/working_with_ai_measuring_the_applicability_of_generative_ai_to_occupations/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/social_computing/working_with_ai_measuring_the_applicability_of_generative_ai_to_occupations/) for clean math rendering, diagrams, and cross-venue search.

# Working with AI: Measuring the Applicability of Generative AI to Occupations

**Conference**: NeurIPS 2026  
**arXiv**: [2507.07935](https://arxiv.org/abs/2507.07935)  
**Code**: [https://github.com/microsoft/working-with-ai](https://github.com/microsoft/working-with-ai)  
**Area**: Social Computing  
**Keywords**: Generative AI, Occupational Applicability, Human-AI Collaboration, O*NET, Labor Economics  
**Web**: [https://en.papernotes.org/NeurIPS2026/social_computing/working_with_ai_measuring_the_applicability_of_generative_ai_to_occupations/](https://en.papernotes.org/NeurIPS2026/social_computing/working_with_ai_measuring_the_applicability_of_generative_ai_to_occupations/)  

## TL;DR
Analyzing 200k real-world Microsoft Bing Copilot conversations, this paper introduces a dual-track classification pipeline distinguishing user goals from AI actions and formulates a coverage-completion-scope applicability metric, demonstrating that generative AI primarily impacts information work across virtually all occupations.

## Background & Motivation
General-purpose technologies such as the steam engine, electrification, and modern computing have historically served as the primary engines of structural macroeconomic transformation. Generative artificial intelligence has swiftly emerged as the latest general-purpose technology, reaching an unprecedented adoption rate where approximately 40% of American adults interact with generative models—substantially outpacing the early diffusion timelines of both the personal computer and the internet. With this massive diffusion comes an urgent societal and economic imperative: identifying exactly which work tasks generative AI effectively assists or performs, and determining which occupations across the broader labor force will be reshaped by these capabilities.

Existing literature assessing the occupational impact of AI predominantly relies on two paradigms: prospective predictions grounded in subjective expert forecasts, benchmark evaluations, or patent text analysis; or localized field experiments confined to narrow, firm-specific settings (such as customer support agents or software engineers). The former approach lacks empirical grounding in actual human–AI interaction, risking severe misalignment between theoretical potential and practical feasibility; the latter provides high internal validity but fails to construct an economy-wide occupational landscape. While recent investigations have begun inspecting real conversation logs, they typically force each dialogue into a single, isolated occupation-specific task, thereby obscuring the versatile, cross-occupational nature of modern foundation models.

The central insight of this work stems from the inherent duality of real-world human–AI dialogue: in any given conversation, the objective the human worker is striving to accomplish (the User Goal) is structurally distinct from, yet complementary to, the specific operational role executed by the model (the AI Action). **Core idea: by analyzing 200k real-world user conversations with Bing Copilot, the authors build a dual-track mapping pipeline separating user goals from AI actions, integrate O*NET intermediate work activity (IWA) coverage, completion rates, and capability scopes, and establish the first empirical, labor-weighted framework measuring AI applicability across all occupations.**

## Method

### Overall Architecture
The analytical pipeline grounds empirical conversation logs in the hierarchical taxonomy of the Occupational Information Network (O*NET 29.0) and the U.S. Bureau of Labor Statistics (BLS) economic databases. The dataset comprises 100k anonymized dialogues uniformly sampled from U.S. Microsoft Bing Copilot logs between January and September 2024 (Copilot-Uniform) alongside 100k dialogues with explicit user thumbs-up/down feedback (Copilot-Thumbs). For every conversation, an LLM pipeline extracts the complete set of matched Intermediate Work Activities (IWAs), classifying user goals and AI actions independently. The pipeline subsequently calculates task completion rates and the ordinal scope of demonstrated capability for each matched IWA. Finally, using task importance and relevance weights alongside a physical-action filter, the metrics are aggregated into comprehensive AI applicability scores for each Standard Occupational Classification (SOC) code, with principal component analysis (PCA) dissecting task delegation versus collaborative augmentation.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Real Bing Copilot Conversations<br/>100k uniform + 100k thumbs feedback"] --> B["Dual-Track IWA Classification<br/>Two-stage LLM summary generation & embedding ranking"]
    B --> C["Activity Efficacy & Metric Formulation<br/>Coverage threshold + completion rate + scope share"]
    C --> D["Occupational Applicability Aggregation<br/>Importance/relevance weights + physical task filtering"]
    D --> E["Macro Occupational Analysis & PCA Decomposition<br/>PCA disentangles delegation vs collaborative assistance"]
```

### Key Designs

**1. Dual-Track IWA Classification for User Goals and AI Actions: Capturing Asymmetric Human-AI Division of Labor**

Prior attempts to project AI interactions onto labor taxonomies treated conversations as monolithic units, failing to distinguish between human intent and machine execution. For example, if a user queries how to troubleshoot an office printer, the user's objective is "operating office equipment," whereas the AI's actual function is "training others to use equipment or resolving technical issues." To capture this structural asymmetry, the paper implements a two-stage LLM pipeline. In Stage 1, GPT-4o generates an O*NET-styled summary along with four stylistic paraphrases for both the user goal and the AI action; the pipeline computes cosine similarity between these summaries and all 332 O*NET IWAs using OpenAI's `text-embedding-3-large` embeddings to rank candidate activities into contiguous 20-item blocks. In Stage 2, GPT-4o performs binary classification and scope evaluation for each candidate IWA in these blocks. Empirical results show that in 40% of conversations, the user-goal and AI-action IWA sets are completely disjoint, and in 96%, there are more unique IWAs than shared ones; for every single user goal, the AI performs an average of two auxiliary work activities.

**2. Multi-Metric Efficacy Formulation Combining Coverage, Completion, and Scope: Overcoming Raw Frequency and Threshold Sensitivities**

Relying strictly on conversation counts introduces consumer-facing sampling bias, while estimating raw shares of impacted tasks is notoriously brittle—varying the activity share threshold from 0.01% to 1% causes the estimated share of exposed U.S. workers to swing wildly between ~0% and ~100%. To resolve this, the authors develop a robust continuous formulation: first, a minimal activity share threshold of 0.05% ($\mathbf{1}[f_j \ge 0.0005]$) defines covered activities, mathematically minimizing the number of occupations with degenerate 0 or 1 coverage. Second, task completion $c_j$ is evaluated across all conversations using GPT-4o-mini, yielding strong agreement with human thumbs feedback (weighted $r > 0.75$) without suffering from feedback selection bias. Third, GPT-4o assesses the scope of capability $s_j$ on a six-point ordinal scale (none, minimal, limited, moderate, significant, complete), computing the proportion of interactions exhibiting at least moderate scope. The final effective contribution of an activity is the product of its coverage indicator, completion rate, and moderate-or-higher scope share.

**3. Occupational Applicability Aggregation with Physical Task Filtering: Constructing Employment-Weighted Economic Measures**

To map IWA-level metrics onto the 2018 SOC taxonomy without bias, task-level importance and relevance scores from O*NET define base weights:
$$w_{ik} = 2^{\text{importance}_{ik}} \cdot \text{relevance}_{ik}$$
These weights are normalized across each occupation such that $\sum_j w_{ij} = 1$. Furthermore, recognizing that broad IWAs like "provide general assistance" encompass both physical and non-physical tasks, the authors employ GPT-5 to classify all 18,796 O*NET tasks according to whether they require touching or manipulating physical objects or people (validated against human annotators with $\kappa \ge 0.82$). This yields non-physical weights $w_{ij}^{\text{nonphys}}$, preventing physical manual labor from inheriting inflated AI action scores. The user-goal and AI-action applicability scores for occupation $i$ are formulated as:
$$a_i^{\text{user}} = \sum_{j \in \text{IWAs}(i)} \mathbf{1}[f_j^{\text{user}} \ge 0.0005] \, c_j^{\text{user}} s_j^{\text{user}} w_{ij}$$
$$a_i^{\text{AI}} = \sum_{j \in \text{IWAs}(i)} \mathbf{1}[f_j^{\text{AI}} \ge 0.0005] \, c_j^{\text{AI}} s_j^{\text{AI}} w_{ij}^{\text{nonphys}}$$
The overall composite score is the arithmetic mean $a_i = (a_i^{\text{user}} + a_i^{\text{AI}})/2$.

**4. PCA-Driven Disentanglement of Work Evolution: Distinguishing Task Delegation from Collaborative Augmentation**

Rather than treating AI's labor market impact as a binary question of automation versus augmentation, the authors leverage Principal Component Analysis (PCA) across user-goal and AI-action scores. Because user and AI scores exhibit strong positive correlation, the first principal component (PC1) captures aggregate overall AI applicability. Crucially, the second orthogonal component (PC2) isolates the skew between the two modalities: occupations leaning toward AI actions represent roles where workers can directly delegate operational tasks (such as drafting routine copy or conducting introductory client training) to the AI, freeing capacity for interpersonal responsibilities; conversely, occupations leaning toward user goals represent roles where humans retain core operational workflows while utilizing AI as an interactive cognitive collaborator.

### A Worked Example
Consider a middle school science teacher using Copilot to prepare curriculum materials:
1. **Raw Interaction**: The teacher prompts: "Create a lab activity guide on photosynthesis for 8th graders, including required materials, safety precautions, and post-experiment discussion questions."
2. **Stage 1 Summary Generation**: GPT-4o generates the user-goal summary "design educational curricula and instructional activities" and the AI-action summary "prepare training and instructional materials," along with 4 paraphrases each.
3. **Stage 2 Matching & Scope Assessment**:
    - User Goal: matches IWA "Develop instructional or training programs", with scope classified as "Significant".
    - AI Action: matches IWA "Prepare training or instructional materials", with scope classified as "Complete".
4. **Completion Classification**: GPT-4o-mini labels the conversational task as `complete` with moderate-or-higher scope.
5. **Score Aggregation**: This single dialogue registers positive completion and high scope, contributing to the user-goal score of secondary school teachers while its AI-action contribution propagates via non-physical weights into postsecondary educators, instructional designers, and corporate trainers.

## Key Experimental Results

### Main Results
The table below details employment-weighted average coverage, task completion, moderate-or-higher scope share, and composite AI applicability scores across major SOC occupational groups using 2023 BLS OEWS employment data:

| SOC Major Group | Coverage | Completion | Scope | Applicability Score | BLS Employment |
|---|---|---|---|---|---|
| Computer & Mathematical | 0.64 | 0.86 | 0.48 | 0.29 | 5,177,390 |
| Sales & Related | 0.56 | 0.89 | 0.51 | 0.29 | 13,266,370 |
| Office & Administrative Support | 0.56 | 0.89 | 0.49 | 0.26 | 18,163,760 |
| Community & Social Service | 0.51 | 0.88 | 0.44 | 0.25 | 2,216,930 |
| Arts, Design, Entertainment, Sports, & Media | 0.59 | 0.80 | 0.49 | 0.24 | 2,039,830 |
| Business & Financial Operations | 0.49 | 0.89 | 0.47 | 0.23 | 10,087,850 |
| Architecture & Engineering | 0.49 | 0.84 | 0.46 | 0.22 | 2,523,090 |
| Educational Instruction & Library | 0.46 | 0.89 | 0.46 | 0.21 | 8,328,920 |
| Life, Physical, & Social Science | 0.39 | 0.88 | 0.46 | 0.19 | 1,381,930 |
| Personal Care & Service | 0.39 | 0.90 | 0.45 | 0.18 | 2,959,620 |
| Food Preparation & Serving Related | 0.32 | 0.91 | 0.43 | 0.17 | 13,142,870 |
| Management | 0.27 | 0.90 | 0.45 | 0.13 | 10,445,050 |
| Legal Occupations | 0.33 | 0.89 | 0.42 | 0.13 | 1,196,870 |
| Healthcare Practitioners & Technical | 0.25 | 0.91 | 0.39 | 0.12 | 9,251,930 |
| Transportation & Material Moving | 0.21 | 0.92 | 0.38 | 0.10 | 13,664,940 |
| Construction & Extraction | 0.16 | 0.92 | 0.40 | 0.07 | 6,188,720 |
| Healthcare Support | 0.13 | 0.90 | 0.38 | 0.05 | 7,063,540 |

### Extreme Detailed Occupations Analysis
Contrasting the highest- and lowest-scoring specific SOC occupations highlights the clear divide between information-intensive tasks and physical/manual work:

| Detailed SOC Occupation | Coverage | Completion | Scope | Applicability Score | BLS Employment |
|---|---|---|---|---|---|
| **Interpreters and Translators** | 0.980 | 0.883 | 0.568 | **0.492** | 51,560 |
| Historians | 0.906 | 0.852 | 0.564 | **0.462** | 3,040 |
| Writers and Authors | 0.850 | 0.841 | 0.603 | **0.454** | 49,450 |
| Sales Representatives of Services | 0.842 | 0.902 | 0.573 | **0.449** | 1,142,020 |
| CNC Tool Programmers | 0.899 | 0.869 | 0.528 | **0.419** | 28,030 |
| Customer Service Representatives | 0.720 | 0.901 | 0.591 | **0.408** | 2,858,710 |
| Data Scientists | 0.765 | 0.863 | 0.506 | **0.357** | 192,710 |
| ... | ... | ... | ... | ... | ... |
| Automotive Glass Installers & Repairers | 0.045 | 0.930 | 0.342 | **0.025** | 16,890 |
| Phlebotomists | 0.057 | 0.952 | 0.286 | **0.022** | 137,080 |
| Hazardous Materials Removal Workers | 0.045 | 0.953 | 0.347 | **0.022** | 49,960 |
| Dishwashers | 0.029 | 0.947 | 0.301 | **0.018** | 463,940 |
| Roofers | 0.018 | 0.942 | 0.376 | **0.009** | 135,140 |
| Maids & Housekeeping Cleaners | 0.022 | 0.935 | 0.336 | **0.008** | 836,230 |
| Orderlies | 0.000 | 0.761 | 0.181 | **0.000** | 48,710 |

### Key Findings
- **Pervasiveness of Information Work**: AI applicability is strongest in activities centered on information creation, synthesis, and dissemination (e.g., editing text, answering client inquiries). Because nearly all modern jobs incorporate some information-processing component, almost every occupation in the economy registers non-zero AI applicability.
- **Strong Alignment with Theory, but Weak Wage Correlation**: Applicability scores correlate strongly with Eloundou et al.'s forward-looking E1 exposure ($r = 0.73$). However, the correlation with average occupational wages drops to a weak $r = 0.13$ once weighted by employment, overturning the prior belief that generative AI exclusively exposes high-earning professionals. Large-employment, moderate-wage roles in sales, customer care, and administrative support have substantial AI applicability.
- **Structural Heterogeneity between User Goals and AI Actions**:
    - Occupations skewed toward user goals (collaborative assistance) include computer programmers, mathematicians, and service staff who consult AI as a secondary reference tool while executing primary workflows.
    - Occupations skewed toward AI actions (task delegation) include business analysts, media communications personnel, and financial administrators, where generative models directly generate first drafts, conduct client education, or prepare structured documentation.

## Highlights & Insights
- **Dual-Track Separation as a New Social Computing Paradigm**: Decoupling user intent from AI execution provides an empirical lens to observe how humans divide labor with intelligent agents, offering a concrete operational bridge between abstract economic theories of automation and augmentation.
- **Real-World Empirical Correction of Subjective Forecasts**: By tracking actual user behavior, the study shows that users find high utility in writing and educational assistance but report significantly lower satisfaction with automated data analysis and image generation.
- **Methodological Demonstration of Employment Weighting**: Unweighted analyses over-index on numerous niche, highly paid academic and specialized roles; applying employment weighting correctly reveals the widespread exposure of clerical and customer-facing occupations across the middle and lower tiers of the wage spectrum.

## Limitations & Future Work
- **Consumer Chatbot Data Sampling**: Observations originate from consumer-tier Bing Copilot interactions, potentially under-representing proprietary enterprise workflows, domain-specific IDE integrations, or direct programmatic API pipelines.
- **Taxonomic Semantic Drift**: Textual task descriptions in O*NET may carry different physical meanings in the workplace versus an online chat interface (e.g., "provide general assistance" for an in-flight attendant vs. Copilot).
- **Static Occupational Definitions**: The framework maps capabilities onto current SOC boundaries, leaving the emergence of novel job titles and occupational restructuring as critical avenues for future longitudinal research.

## Related Work & Insights
- **vs Eloundou et al. (Science 2024)**: Eloundou et al. relied on subjective annotators predicting theoretical 50% time-savings per task; this work measures observed user interactions and real task completion, validating the theoretical ranking ($r = 0.73$) while correcting the unweighted wage correlation artifact.
- **vs Handa et al. (Claude Conversations Analysis, 2025)**: Handa et al. classified dialogues into single, occupation-specific tasks, limiting generalizability across roles; this paper uses cross-occupational IWAs with multi-label assignment and explicit scope tracking to construct a generalizable economy-wide map.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ [Pioneering dual-track user/AI classification applied to massive real-world interaction logs]
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ [200k dialogues, three complementary success metrics, physical task filtering, and robust inter-rater validations]
- Writing Quality: ⭐⭐⭐⭐⭐ [Exceptional clarity bridging labor economics, social computing, and NLP methodology]
- Value: ⭐⭐⭐⭐⭐ [Provides an indispensable, data-driven foundation for labor economists, AI system designers, and public policy makers]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Market Incentives for AI Safety Investment](https://en.papernotes.org/NeurIPS2026/social_computing/market_incentives_for_ai_safety_investment/)
- [\[NeurIPS 2026\] Evaluating AI-based Scientific Knowledge Synthesis with Epidemiological Systematic Reviews](evaluating_ai_based_scientific_knowledge_synthesis_with_epidemiological_systemat.md)
- [\[ACL 2026\] Imperfectly Cooperative Human-AI Interactions: Comparing the Impacts of Human and AI Attributes in Simulated and User Studies](../../ACL2026/social_computing/imperfectly_cooperative_human-ai_interactions_comparing_the_impacts_of_human_and.md)
- [\[NeurIPS 2025\] Policy-as-Prompt: Turning AI Governance Rules into Guardrails for AI Agents](../../NeurIPS2025/social_computing/policy-as-prompt_turning_ai_governance_rules_into_guardrails_for_ai_agents.md)
- [\[ICLR 2026\] The Value of Information in Human-AI Decision-Making](../../ICLR2026/social_computing/the_value_of_information_in_human-ai_decision-making.md)

</div>

<!-- RELATED:END -->
