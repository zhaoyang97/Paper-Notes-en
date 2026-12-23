---
title: "Fisher-R1: Training LLM Agents for Reliable Hypothesis Testing"
distinctions: [Oral]
date: 2026-10-30
content_hash: b07ac6209b494f43
description: "Stanford and UW-Madison present P-Bench and Fisher-R1, addressing subtle statistical inference failures in LLM agents via synthetic verified tasks and z-space reinforcement learning."
tags: [LLM Agent, Hypothesis Testing, Reinforcement Learning, Statistical Inference, P-Bench]
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_agent/fisher_r1_training_llm_agents_for_reliable_hypothesis_testing/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_agent/fisher_r1_training_llm_agents_for_reliable_hypothesis_testing/) for clean math rendering, diagrams, and cross-venue search.

# Fisher-R1: Training LLM Agents for Reliable Hypothesis Testing

**Conference**: NeurIPS 2026  
**arXiv**: [2608.07437](https://arxiv.org/abs/2608.07437)  
**OpenReview**: [https://openreview.net/forum?id=ShMNgympCf](https://openreview.net/forum?id=ShMNgympCf)  
**Paper**: [https://arxiv.org/abs/2608.07437](https://arxiv.org/abs/2608.07437)  
**Area**: LLM Agent  
**Keywords**: Hypothesis Testing, LLM Agent, Reinforcement Learning, Statistical Inference, P-Bench  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_agent/fisher_r1_training_llm_agents_for_reliable_hypothesis_testing/](https://en.papernotes.org/NeurIPS2026/llm_agent/fisher_r1_training_llm_agents_for_reliable_hypothesis_testing/)  

## TL;DR
Fisher-R1 trains an open-weight agent on verifiable synthetic tasks and evaluates it on P-Bench, a benchmark of 425 real-data tasks; its 14B variant leads the reported baselines on Hard Strict pass@1 at 33.0%, but still fails about two-thirds of single attempts.

## Background & Motivation
Reliable hypothesis testing forms the cornerstone of empirical scientific claims across diverse domains. From evaluating drug efficacy against placebos in randomized clinical trials to assessing the labor-market consequences of minimum wage hikes in economics, empirical research follows an established inferential workflow: formulating a research hypothesis, inspecting dataset distributions, verifying structural modeling assumptions, executing an appropriate statistical test, computing a precise p-value, and drawing a definitive reject or fail-to-reject decision. In recent years, code-capable large language model (LLM) agents have demonstrated impressive capability across the data analysis lifecycle, seamlessly generating scripts, executing terminal workflows, and summarizing tabular findings. However, scientific hypothesis testing fundamentally transcends raw code execution, demanding rigorous alignment between statistical methodologies and the underlying data-generating mechanism.

Existing data analysis benchmarks exhibit a major diagnostic blind spot. Current evaluations predominantly focus on whether an agent's code runs without syntax errors, whether final tabular aggregations match factoids, or whether models can identify test names in multiple-choice settings. Consequently, they fail to detect subtle inferential failures where frontier models produce syntactically flawless scripts yet draw erroneous scientific conclusions. For instance, in a cancer genomics study investigating whether tumor mutation burden correlates with tumor purity, data often feature high-leverage outliers. A frontier model like GPT-5.4 notices these leverage points during exploratory analysis yet proceeds with ordinary linear regression, reporting an artificially significant p-value and proclaiming a false discovery; conversely, a rigorous statistician uses a rank-based test (such as Spearman's rank correlation), which correctly fails to reject the null. Such plausible yet statistically invalid analyses pose severe risks to automated scientific discovery.

The example illustrates a mismatch on one dataset and question, not a rule to replace every test with a rank-based alternative when outliers appear. Code execution, factoid retrieval, and multiple-choice method selection cannot evaluate the entire workflow. Published results are also difficult to turn into verifiable training signals. **Core idea: evaluate inference with expert-audited real-data tasks and train on synthetic tasks with executable reference analyses.**

## Method

### Overall Architecture
Fisher-R1 operates within an open-ended hypothesis-testing protocol: provided only with a scientific research question, a raw CSV dataset, and a contextual study description, the agent must autonomously select an appropriate statistical test, interact with a logged R execution sandbox across multiple turns, and output the chosen methodology, a reported p-value $\hat{p}$, and a final decision $\hat{\delta} \in \{\text{reject}, \text{fail-to-reject}\}$ at $\alpha=0.05$. Training uses verifiable synthetic tasks for supervised fine-tuning (SFT) followed by outcome-grounded reinforcement learning (RL). P-Bench is a separate real-data evaluation; its answers do not feed training.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    B["P-Bench Real-Data Benchmark"] -->|Evaluation inputs| I["Trained agent<br/>Multi-turn R analysis"]
    C["Cartesian Grid Synthetic Tasks"] --> D["Five-Step SFT Warm-Start"]
    C -->|Verifiable answers| E["Outcome Reward and DAPO"]
    D -->|Initial policy| E
    E -->|Trained policy| I
    I --> O["Selected method, p-value and decision"]
    O --> V["Raw / Strict scoring"]
    B -->|Hidden evaluation answers| V
```

### Key Designs

**1. P-Bench Real-Data Benchmark: Making Evaluation Answers Reproducible**

The 425 tasks come from Harvard Dataverse economics replication materials, cBioPortal biology studies, and Vanderbilt Biostatistics teaching materials. Reference values come from logged reruns: deposited scripts for economics, reimplementations of published methods on released tables for biology, and course analyses for biostatistics. Domain experts independently check the alignment of the question, released data subset, and answer key; unsuitable items are repaired or removed.

P-Bench spans 17 method categories, none above 19%. Its metadata rules put 222 tasks requiring careful specification and assumption checks (such as Cox regression, IV/2SLS, or Tobit) or containing challenging data perturbations in P-Hard, leaving 203 P-Easy tasks. No test is prescribed to the agent, and the name need not match for scoring.

**2. Cartesian Grid Synthetic Tasks: Scoring an Executed Analysis Rather Than the Simulation Parameter**

The generator varies statistical method, scenario, sample size, effect size, prompt style, and seed. Appendix C.3 lists 27 methods, 5–7 scenarios per method, and method-dependent sample sizes of roughly 30 to 4,800. Effects are null, simulation-calibrated borderline, or medium. A question can stand alone or include a sentence highlighting a study-design feature.

The authors check model-drafted simulation templates. An instantiated script generates a dataset and runs its reference test on the same sample, recording the method, p-value, and decision in a hidden key. This scores the analysis on a particular sample rather than the effect specified by the simulation. The corpus has 8,642 tasks, including 60 regression variants with missing or extreme values whose reference answers are recomputed using the corresponding handling protocol.

**3. Five-Step SFT Warm-Start: Demonstrating Assumption Checks Before Test Selection**

Claude-Sonnet-4.6 performs basic exploratory data analysis (EDA), inspects distributions and missingness in more detail, checks candidate-method assumptions, selects and executes a test, and reports its conclusion. Of 4,611 demonstrations, 3,851 (about 83.5%) are retained: the interaction must be valid, the conclusion parseable, and the decision correct. If a p-value is reported, it must agree in significance and be within one order of magnitude. Teacher-only metadata and answer-key leakage are removed before SFT in ReAct/CodeAct format; prompts and tool observations are context only.

**4. Outcome Reward and DAPO: Distinguishing Decision Agreement From Numerical Agreement**

Two near-zero p-values can differ by orders of magnitude and still have a tiny absolute difference. The reward rescales them with a two-sided standard-normal quantile without assuming normally distributed data:

$$
z(p)=\Phi^{-1}(1-p/2),\qquad r_p=\exp\left(-\left|\min\{z(\hat p),5\}-\min\{z(p^*),5\}\right|\right).
$$

Here $\hat p$ is the reported value and $p^*$ is the reference. The reward decays exponentially in the absolute difference, not as a Gaussian kernel. It cannot distinguish z-values beyond the cap. The training reward is $I_{\mathrm{valid}}(0.9r_p+0.1r_c)$: the validity gate requires reasoning, executable code, and a parseable final answer, while $r_c$ checks agreement with the reference decision. There is no separate method-correctness term or guarantee that the reported p-value comes from the executed test.

### Loss & Training
The SFT autoregressive loss is computed only on assistant tokens. DAPO samples $G=8$ multi-turn rollouts per prompt, standardizes rewards within each group into relative advantages, and optimizes a clipped policy objective over assistant tokens. The lower and upper clip parameters are 0.20 and 0.28, allowing more room for probability increases on positive-advantage actions; zero-reward-variance groups are discarded and resampled.

## Key Experimental Results

### Main Results
Raw requires agreement with the reference decision at $\alpha=0.05$; unparseable rollouts are incorrect. Strict also requires the uncapped distance $|z(\hat p)-z(p^*)|<0.5$. Values are percentages: pass@1 is the mean ± standard deviation over three independent trials and pass@3 counts a task solved if any trial succeeds.

| Model Family | Model Name | P-Easy Raw (pass@1 / pass@3) | P-Easy Strict (pass@1 / pass@3) | P-Hard Raw (pass@1 / pass@3) | P-Hard Strict (pass@1 / pass@3) |
|---|---|---|---|---|---|
| Proprietary | GPT-5.4 | **92.9±1.0** / 95.6 | 64.7±3.3 / 73.4 | 58.3±0.9 / 68.0 | 30.5±1.6 / 39.2 |
| Open-Source | DeepSeek V4 Pro | 70.9±0.5 / 93.1 | 54.2±0.5 / 71.9 | 46.8±1.2 / 69.7 | 26.3±3.0 / 42.5 |
| Open-Source | GPT-OSS-120B | 48.1±4.3 / 86.2 | 26.3±3.6 / 55.2 | 37.4±4.3 / 71.2 | 18.2±3.5 / 38.7 |
| Open-Source | Qwen-3-Coder-30B | 76.9±2.2 / 87.7 | 45.0±1.1 / 57.6 | 59.8±0.9 / 68.0 | 27.8±1.8 / 36.0 |
| Open-Source | Qwen-3-32B | 82.8±0.0 / 90.6 | 46.1±1.7 / 56.2 | 58.4±0.7 / 71.6 | 27.2±0.7 / 38.7 |
| Open-Source Base | Qwen-2.5-Coder-7B | 61.4±8.5 / 83.7 | 36.3±5.5 / 54.7 | 37.5±2.8 / 63.1 | 13.2±0.5 / 25.2 |
| Domain-Tuned | DataMind-7B | 60.3±1.0 / 84.2 | 31.5±1.0 / 49.8 | 44.4±4.2 / 66.7 | 19.1±1.7 / 32.0 |
| **Ours** | **Fisher-R1-7B** | 87.0±1.6 / **96.6** | **65.7±1.2** / 74.9 | 63.4±2.5 / **82.4** | 30.6±1.2 / 44.1 |
| Open-Source Base | Qwen-2.5-Coder-14B | 78.5±1.2 / 88.2 | 41.4±2.5 / 49.8 | 51.5±4.3 / 66.7 | 23.7±1.6 / 33.3 |
| Domain-Tuned | DataMind-14B | 69.0±5.2 / 88.2 | 39.6±3.0 / 53.7 | 48.2±2.1 / 67.1 | 22.1±1.2 / 33.8 |
| **Ours** | **Fisher-R1-14B** | 87.4±1.9 / 94.1 | 64.2±0.6 / **75.9** | **65.8±0.8** / 81.1 | **33.0±1.7** / **45.5** |

### Ablation Study
Ablation analysis on the 7B backbone isolates the roles of SFT trajectory demonstration and DAPO reinforcement learning:

| Training Configuration | P-Easy Raw pass@1 | P-Easy Strict pass@1 | P-Hard Raw pass@1 | P-Hard Strict pass@1 | P-Hard Strict pass@3 | Note |
|---|---|---|---|---|---|---|
| Qwen-2.5-Coder-7B (Base) | 61.4±8.5 | 36.3±5.5 | 37.5±2.8 | 13.2±0.5 | 25.2 | High variance across seeds, poor strict accuracy |
| + DAPO (RL only) | 81.6±2.8 | 44.4±0.9 | 52.3±3.6 | 25.2±0.8 | 30.3 | Lifts pass@1 but plateaus without expert guidance |
| + SFT (Demonstrations only) | 51.6±6.1 | 30.2±4.6 | 33.5±3.9 | 14.3±1.1 | 30.2 | Broadens candidate space, improves pass@3 |
| **+ SFT + DAPO (Fisher-R1-7B)** | **87.0±1.6** | **65.7±1.2** | **63.4±2.5** | **30.6±1.2** | **44.1** | **Full model achieves superior accuracy and low variance** |

### Key Findings
- **Decision agreement overstates agreement with the reference analysis**: GPT-5.4 drops from 58.3% Raw to 30.5% Strict on P-Hard pass@1. This identifies reports that match the decision but fail the numerical check, not necessarily guesswork or invalid methods.
- **The advantage depends on the split and metric**: Fisher-R1-14B reaches 33.0% / 45.5% on P-Hard Strict versus GPT-5.4 at 30.5% / 39.2% and DeepSeek V4 Pro at 26.3% / 42.5%. It trails GPT-5.4 on P-Easy Strict pass@1 (64.2% vs. 64.7%). The Hard Strict pass@1 gain over DeepSeek is about 26% relative, not percentage points; the abstract's 21% is an average relative gain.
- **Prompt similarity supports but does not establish generalization**: Mean cosine similarity to the five nearest training prompts is lower for evaluation prompts than for training prompts. This weighs against reuse of near-duplicate prompts, but does not rule out pretraining exposure or shared statistical templates.

## Highlights & Insights
- **Answer keys come from execution**: Both real and simulated tasks have executed references, but only the synthetic tasks are used for training.
- **Reward and evaluation are intentionally different**: Training uses a continuous, capped score while Strict uses an uncapped threshold. A numerical match is more demanding than a correct binary decision, but is not an independent audit of method validity.

## Limitations & Future Work
- **Single-Test Scope**: P-Bench currently isolates single hypothesis tests, leaving multiple-testing adjustments (e.g., Benjamini-Hochberg FDR or Family-Wise Error Rate corrections) to future extensions.
- **Software Stack Constraint**: Appendix C.1 uses R packages such as `survival`, `lme4`, `AER`, and `rms` to align statistical defaults with the reference analyses; the experiments do not establish transfer to Python stacks such as `statsmodels` or `scipy.stats`.
- **Epistemic Uncertainty and Non-Testability**: When data severely violate assumptions such that no single classical test applies, agents should ideally articulate uncertainty and decline testing; incorporating abstention rewards remains an active research direction.

## Related Work & Insights
- **vs StatQA**: StatQA relies on static multiple-choice prompts to pick test names without code execution; P-Bench requires end-to-end multi-turn R programming, assumption diagnosis, and precise numerical p-value computation.
- **vs InfiAgent-DABench / DA-Code**: General data-agent benchmarks focus on executable code generation and descriptive factoid retrieval; Fisher-R1 explicitly evaluates the scientific validity of inferential methodology.
- **vs DeepSeek-R1 / Agent-RLVR**: While standard RLVR targets exact equivalence in competitive math and code, Fisher-R1 uses graded agreement with a reference p-value instead of exact equivalence.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Pioneering benchmark and RL framework targeting statistical hypothesis testing validity in LLM agents.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Evaluation on 425 real-world tasks, with multiple baselines and a training ablation.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear mathematical formulation and statistical grounding.
- Value: ⭐⭐⭐⭐⭐ Essential milestone for transforming automated LLM data science into trustworthy, reproducible scientific research.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] SchemeArena: Factorized Stress Testing of Scheming in LLM Agents](https://en.papernotes.org/NeurIPS2026/llm_agent/schemearena_factorized_stress_testing_of_scheming_in_llm_agents/)
- [\[NeurIPS 2026\] Neglected Free Lunch from Post-Training: Progress Advantage for LLM Agents](neglected_free_lunch_from_post_training_progress_advantage_for_llm_agents.md)
- [\[ECCV 2026\] VERITAS: A Multi-agent Co-scientist for Verifiable Image-Derived Hypothesis Testing](https://en.papernotes.org/ECCV2026/llm_agent/veritas_a_multi-agent_co-scientist_for_verifiable_image-derived_hypothesis_testi/)
- [\[NeurIPS 2026\] VisionCreator-R1: A Reflection-Enhanced Native Visual-Generation Agentic Model](https://en.papernotes.org/NeurIPS2026/llm_agent/visioncreator_r1_a_reflection_enhanced_native_visual_generation_agentic_model/)
- [\[NeurIPS 2026\] VerifyMAS: Hypothesis Verification for Failure Attribution in LLM Multi-Agent Systems](verifymas_hypothesis_verification_for_failure_attribution_in_llm_multi_agent_sys.md)

</div>

<!-- RELATED:END -->
