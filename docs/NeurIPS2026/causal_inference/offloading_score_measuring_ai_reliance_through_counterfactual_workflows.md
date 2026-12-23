---
title: >-
  [Paper Note] Offloading Score: Measuring AI Reliance through Counterfactual Workflows
distinctions: [Oral]
description: >-
  [NeurIPS 2026][Causal Inference][AI Reliance] Introduces a simulation-based reliance metric by constructing human counterfactual workflows to quantify cognitive steps saved by AI assistance.
tags:
  - Causal Inference
  - Causal Inference
  - AI Reliance
  - Cognitive Offloading
  - Counterfactual Workflows
date: 2026-10-27
content_hash: c97ac55589e4a2c6
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/causal_inference/offloading_score_measuring_ai_reliance_through_counterfactual_workflows/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/causal_inference/offloading_score_measuring_ai_reliance_through_counterfactual_workflows/) for clean math rendering, diagrams, and cross-venue search.

# Offloading Score: Measuring AI Reliance through Counterfactual Workflows

**Conference**: NeurIPS 2026  
**arXiv**: [2605.29392](https://arxiv.org/abs/2605.29392)  
**OpenReview**: [https://openreview.net/forum?id=TT3ACb02l4](https://openreview.net/forum?id=TT3ACb02l4)  
**Code**: [https://github.com/SALT-NLP/offloading-score](https://github.com/SALT-NLP/offloading-score)  
**Area**: Causal Inference  
**Keywords**: AI reliance measurement, cognitive offloading, counterfactual workflows, human-AI collaboration, code understanding  
**Web**: [https://en.papernotes.org/NeurIPS2026/causal_inference/offloading_score_measuring_ai_reliance_through_counterfactual_workflows/](https://en.papernotes.org/NeurIPS2026/causal_inference/offloading_score_measuring_ai_reliance_through_counterfactual_workflows/)  

## TL;DR
By reconstructing human-only counterfactual workflows to estimate steps saved through AI assistance, this work introduces Offloading Score, a process-oriented reliance metric that quantifies cognitive offloading and empirically benchmarks overreliance boundaries.

## Background & Motivation
As large language models and autonomous coding agents become embedded in daily cognitive and engineering workflows, developers increasingly rely on AI tools to accelerate problem-solving. However, concerns regarding overreliance have intensified across academia and industry—ranging from cognitive surrender and deskilling to an accumulation of technical debt and maintenance burden caused by a lack of deep code comprehension.

Existing frameworks for measuring AI reliance suffer from severe conceptual and operational limitations. In traditional classification or single-turn settings, reliance is commonly reduced to a binary adoption indicator, naively branding the acceptance of incorrect outputs as overreliance and the rejection of correct ones as underreliance. This output-centric formulation fails entirely in interactive, multi-turn collaborative workflows. Two developers may produce identical codebases, yet one may design the system architecture independently and use AI only for boilerplate syntax, while the other delegates entire implementation subgoals to an agent with minimal review. Conversely, self-reported metrics (such as NASA-TLX cognitive load or automation complacency scales) remain inherently subjective, noisy, and challenging to track continuously.

To resolve this core tension between unobservable internal cognitive effort and the multifaceted nature of human-AI interaction, this paper moves beyond static artifact adoption and subjective surveys by grounding reliance directly in behavioral interaction traces. **The core idea is to expand AI-assisted workflow steps into human-only counterfactual sequences that estimate how an unassisted human would achieve the same subgoal, quantifying reliance as the fraction of counterfactual steps saved by the tool (Offloading Score).**

## Method

### Overall Architecture
Offloading Score quantifies how cognitive effort is distributed across an end-to-end task using low-level behavioral traces (keystrokes, mouse clicks, and periodic screen captures). The overall evaluation pipeline consists of four distinct phases: workflow induction, counterfactual workflow expansion, offloading score computation, and multi-dimensional behavioral characterization.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Raw Interaction Traces<br/>keystrokes / clicks / screenshots"] --> B["Stage 1: Workflow Induction<br/>segment discrete subgoal steps"]
    B --> C["Stage 2: Counterfactual Workflow Construction<br/>expand into human-only sequences"]
    C --> D["Stage 3: Offloading Score Computation<br/>fraction of saved steps"]
    D --> E["Stage 4: Multi-Dimensional Process & Output Analysis<br/>Flower cognitive taxonomy + Bloom interaction levels"]
```

The pipeline ingests raw multimodal interaction logs recorded while developers complete programming tasks. First, the workflow induction stage segments continuous activity into a sequence of $n$ discrete subgoal steps $W = \{w_1, \dots, w_n\}$. Next, all AI-assisted steps are identified and counterfactually expanded into equivalent human-only action sequences, constructing a synthetic unassisted workflow $W'$. Finally, the normalized fraction of saved steps is calculated as the Offloading Score, complemented by cognitive process labeling and output-use engagement categorization.

### Key Designs

**1. Workflow induction from multimodal traces: structuring continuous telemetry into discrete subgoals**
Measuring cognitive allocation requires converting continuous user telemetry (keystrokes, clicks, screen changes) into comparable, discrete task milestones. The framework applies a mean-squared-error (MSE) threshold on video frame differences to segment recording streams into contiguous activity chunks (using a sensitive threshold of $\text{MSE}=500$ to prevent omitting minor actions). A vision-language model (gpt-5.1) assigns natural-language descriptions to each visual segment, after which an LLM aggregates adjacent activities into higher-level subgoals $W = \{w_1, \dots, w_n\}$. This black-box trace induction ensures tool independence across diverse IDEs, chat interfaces, and browser setups.

**2. Human-only counterfactual reconstruction: estimating unassisted cognitive cost**
Cognitive effort cannot be directly observed from final code artifacts, and the true utility of AI assistance lies in the exploration, verification, and implementation steps it bypasses. For each step $w_i$ involving AI interaction, the system prompts a frontier model (gpt-5.2) under strict contextual constraints to simulate how an average developer would achieve the identical subgoal without AI tools, generating sequence $w'_i = \{w'_{i,1}, \dots, w'_{i, k_i}\}$ with $k_i \ge 1$. This simulation explicitly introduces realistic unassisted behaviors, such as consulting official API documentation, inspecting error logs, and writing manual test scripts. Replacing all assisted steps yields an unassisted workflow $W' = \{w'_1, \dots, w'_m\}$, where typically $m \ge n$.

**3. Scalar Offloading Score definition: quantifying saved cognitive workflow steps**
To provide a normalized scalar benchmark across heterogeneous tasks and users, the framework formalizes cognitive offloading as the relative proportion of workflow steps saved through AI assistance:

$$\text{Offloading Score} = \frac{m - n}{m}$$

where $n$ is the number of steps in the observed human-AI workflow and $m$ is the total step count in the simulated unassisted workflow. Because AI intervention typically condenses trial-and-error, manual documentation lookup, and boilerplate synthesis, $m \ge n$ generally holds, bounding the metric within $[0, 1]$. An unassisted workflow ($m = n$) receives an Offloading Score of 0, whereas delegating broad architecture and implementation to an agent without intervention ($m \gg n$) yields an Offloading Score approaching 1.

**4. Multi-dimensional behavioral profiling: cognitive process and output engagement taxonomies**
A scalar score alone does not capture how cognitive effort shifts across task facets. The framework introduces two complementary descriptive dimensions. First, adapted from the Flower & Hayes cognitive writing process model, each user query is categorized into: Planning (high-level design and structuring), Execution (concrete code implementation and command execution), Feedback/Monitoring (evaluating errors and inspecting outputs), or Control/Coordination (managing workflow phases). Second, drawing on Bloom's taxonomy, user output engagement is categorized into: Reuse (directly pasting model outputs with minimal edits), Apply (visibly adapting suggested concepts to custom logic), Pushback (challenging, debugging, or reprompting flawed outputs), and Reject (abandoning outputs to pursue alternative solutions).

### A Worked Example
Consider a web development task requiring the integration of a recipe search feature with an external API key. In the recorded workflow, the developer executes a single AI-assisted step: "Ask the IDE AI assistant how to implement a recipe search button and results list using the API key, and review the proposed plan."
Under counterfactual reconstruction, this single step is expanded into 7 realistic human-only steps:
1. Open Spoonacular API documentation in a browser, identify the endpoint, parameters, and authentication format;
2. Open App.jsx in the editor and locate component insertion points for UI layout and state management;
3. Add React hooks (`recipes`, `loading`, `error`, `query`) at the top of the component;
4. Implement the asynchronous `searchRecipes` function with environment variable access, URL formatting, and try/catch exception handling;
5. Build JSX markup for the query input, generate button, and conditional rendering for loading, errors, and empty results;
6. Save files and restart the local Vite development server to verify environment variable injection and network requests;
7. Add follow-up logic to fetch detailed recipe metadata if the search endpoint only returns identifiers.
The single human-AI interaction expands into 7 unassisted steps (saving 6 steps), yielding a localized offloading score of $6 / 7 \approx 0.857$.

## Key Experimental Results

### Main Results
To establish criterion validity, the authors conducted a between-subjects user study with $N=40$ experienced freelance developers completing web application tasks under two time constraints: a short condition (1 hour, $N=20$) and a long condition (4 hours, $N=20$). Established psychological and human-automation literature demonstrates that time pressure significantly increases reliance on automated aids.

| Reliance Metric | Short Condition (1h, N=20) | Long Condition (4h, N=20) | Significance (Two-sample t-test) | Correlation with Condition (Pearson r) |
|---|---|---|---|---|
| **Offloading Score (Ours)** | **0.451** | **0.308** | **p = 0.018** | **r = 0.37** |
| AI Code Fraction Retained | 0.152 | 0.052 | p = 0.072 | r = 0.17 |
| AI Interaction Count | 17.2 | 18.1 | p > 0.05 | r = -0.04 |
| Tool Time Fraction | 0.214 | 0.189 | p > 0.05 | r = 0.08 |
| Cognitive Load (NASA-TLX) | 3.63 | 3.56 | p = 0.881 | r = 0.02 |

While standard usage-based baselines (code attribution, interaction frequency, time spent) and self-reported cognitive load failed to statistically separate the two conditions at the 5% level, Offloading Score detected a +43% increase in reliance under time pressure ($p=0.018$) and exhibited the strongest correlation with the experimental condition ($r=0.37$).

### Ablation Study & Metric Robustness
To assess construct validity, the authors evaluated metric sensitivity (scores should systematically decline when AI assistance is removed) and stability under invariant perturbations, alongside agreement with expert human annotators.

| Experimental Configuration / Perturbation | Metric Response | Statistical Validation | Finding / Interpretation |
|---|---|---|---|
| Randomly replace 5% of AI steps with counterfactuals | Score drops by -6.9% | p < 0.05 (Paired t-test) | Highly sensitive to reduced AI assistance |
| Randomly replace 10% of AI steps with counterfactuals | Score drops by -9.0% | p < 0.05 (Paired t-test) | Monotonic score reduction |
| Randomly replace 20% of AI steps with counterfactuals | Score drops by -12.9% | p < 0.05 (Paired t-test) | Proportional sensitivity to larger reductions |
| Vary LLM reasoning effort / gpt-5-mini / paraphrase steps | Score distribution remains steady | Tight quartile variance (Figure 12) | Resilient to generator model and prompt wording noise |
| Expert Annotation Agreement (Cohen's $\kappa$) | Process $\kappa=0.803$; Output use $\kappa=0.854$ | Agreement > 78% (Table 1) | Strong alignment between LLM judge and human experts |

### Key Findings
- **Shift toward delegation under pressure**: Under time constraints, developers shift markedly from collaborative exploration to wholesale execution offloading. Short-condition participants exhibited substantially higher execution-oriented queries (38.5% vs. 29.6%) and direct output reuse (25.6% vs. 11.9%). Conversely, long-condition developers demonstrated greater agency, rejecting or pushing back against AI suggestions 22.8% of the time (vs. 15.6% in short) and allocating 39.8% of interactions to planning.
- **Calibrating overreliance thresholds via system recall**: By pairing Offloading Score with an objective post-task comprehension assessment (System Recall, consisting of 10 architectural questions), the authors found a negative correlation ($r = -0.440$ after excluding exploratory outliers). Establishing an acceptable comprehension threshold at $\ge 0.33$ identifies an operational overreliance boundary at $\text{Offloading Score} \ge 0.33$.
- **Appropriate reliance in exploratory learning**: Approximately 30% of participants formed a distinct cluster exhibiting high offloading scores alongside high system recall. Qualitative follow-ups revealed that these developers used the AI assistant as an interactive tutor to navigate unfamiliar libraries through iterative planning loops, demonstrating that elevated reliance can remain functionally appropriate when aligned with learning goals.

## Highlights & Insights
- **Causal counterfactual framing for human-AI interaction**: Applying the potential outcomes framework to interactive systems grounds cognitive effort in observable behavior, sidestepping the oversimplifications of binary output adoption.
- **Goal-anchored reliance calibration**: By linking process-level reliance to downstream system recall and code maintainability, the framework introduces a systematic method to define normative overreliance thresholds empirically.
- **Actionable telemetry for agent design**: Offloading Score provides a real-time signal that can be integrated into collaborative coding environments, allowing agents to detect premature delegation and trigger cognitive forcing functions to preserve human oversight.

## Limitations & Future Work
- **Unpersonalized counterfactual generation**: Counterfactual workflows currently assume a generalized average developer rather than personalizing baseline capability, which may introduce variance when evaluating junior vs. veteran programmers.
- **Single-factor experimental manipulation**: Criterion validation was conducted primarily against time constraints in frontend web development; validation across data engineering, systems programming, and non-coding tasks remains for future work.
- **Sensitivity to workflow induction granularity**: Accurate score calculation depends on consistent subgoal segmentation from multimodal logs, making the metric sensitive to induction errors or inconsistent temporal granularity.

## Related Work & Insights
- **vs Binary Output Adoption (Vasconcelos et al., 2023; Buçinca et al., 2021)**: Binary acceptance metrics overlook multi-turn interactive workflows; Offloading Score tracks task decomposition and cognitive distribution across the entire workflow lifecycle.
- **vs Self-Reported Automation Scales (Hart & Staveland, 1988; Merritt et al., 2019)**: Post-hoc surveys suffer from memory decay and subjective bias; this approach computes an objective behavioral metric directly from execution telemetry.
- **vs Human-Agent Workflow Profiling (Wang et al., 2025)**: While prior work focuses on descriptive comparisons between human and AI trajectories, this work introduces counterfactual expansion to quantify cognitive offloading causally.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Elegant adaptation of causal counterfactual modeling to solve the long-standing challenge of measuring multi-turn cognitive reliance.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Rigorous internal validity evaluation and developer user study, though expanding participant sample size and task diversity would strengthen generalizability.
- Writing Quality: ⭐⭐⭐⭐⭐ Well-structured narrative with consistent terminology and clear empirical illustrations.
- Value: ⭐⭐⭐⭐⭐ Highly valuable for human-AI interaction benchmarks, evaluation of developer tools, and the design of adaptive agents that mitigate overreliance.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] Counterfactual LLM-based Framework for Measuring Rhetorical Style](../../ICLR2026/causal_inference/counterfactual_llm-based_framework_for_measuring_rhetorical_style.md)
- [\[ICLR 2026\] On Measuring Influence in Avoiding Undesired Future](../../ICLR2026/causal_inference/on_measuring_influence_in_avoiding_undesired_future.md)
- [\[ICML 2025\] Classifier Reconstruction Through Counterfactual-Aware Wasserstein Prototypes](../../ICML2025/causal_inference/classifier_reconstruction_through_counterfactual-aware_wasserstein_prototypes.md)
- [\[NeurIPS 2026\] Causal Discovery Under Hard Selection Bias: A New Robust Score-Matching Approach](https://en.papernotes.org/NeurIPS2026/causal_inference/causal_discovery_under_hard_selection_bias_a_new_robust_score-matching_approach/)
- [\[ICCV 2025\] A Visual Leap in CLIP Compositionality Reasoning through Generation of Counterfactual Sets](../../ICCV2025/causal_inference/a_visual_leap_in_clip_compositionality_reasoning_through_gen.md)

</div>

<!-- RELATED:END -->
