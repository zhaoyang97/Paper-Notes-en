---
title: >-
  [Paper Note] Measuring Progress in Reasoning Toward Mathematical Discovery with Automatic Verification
description: >-
  [ICLR 2027][LLM Evaluation][HorizonMath] HorizonMath introduces 113 predominantly unsolved research-level math problems with automated compliance and deterministic verification, where frontier LLMs mostly score under 10% and discover six novel research results.
tags:
  - ICLR 2027
  - LLM Evaluation
  - HorizonMath
  - Mathematical Discovery
  - Automatic Verification
date: 2026-12-19
content_hash: 1da3585752a7d04b
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_evaluation/measuring_progress_in_reasoning_toward_mathematical_discovery_with_automatic_ver/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_evaluation/measuring_progress_in_reasoning_toward_mathematical_discovery_with_automatic_ver/) for clean math rendering, diagrams, and cross-venue search.

# Measuring Progress in Reasoning Toward Mathematical Discovery with Automatic Verification

**Conference**: ICLR 2027  
**arXiv**: [2603.15617](https://arxiv.org/abs/2603.15617)  
**OpenReview**: [https://openreview.net/forum?id=W98s9QNzlX](https://openreview.net/forum?id=W98s9QNzlX)  
**Code**: [https://github.com/ewang26/HorizonMath](https://github.com/ewang26/HorizonMath)  
**Area**: LLM Evaluation  
**Keywords**: HorizonMath, Mathematical Discovery, Automatic Verification, Generator-Verifier Gap, Reasoning Evaluation  
**Web**: [https://en.papernotes.org/ICLR2027/llm_evaluation/measuring_progress_in_reasoning_toward_mathematical_discovery_with_automatic_ver/](https://en.papernotes.org/ICLR2027/llm_evaluation/measuring_progress_in_reasoning_toward_mathematical_discovery_with_automatic_ver/)  

## TL;DR
This paper introduces HorizonMath, an open-source benchmark of 113 predominantly unsolved research-level mathematics problems paired with an automated compliance-and-verification framework that exploits the generator-verifier gap to measure autonomous mathematical discovery, uncovering six novel research results in the process.

## Background & Motivation
Large language models and AI agents have begun contributing to genuine mathematical and scientific research, with systems such as FunSearch, AlphaEvolve, and frontier reasoning models improving open bounds and resolving longstanding conjectures across combinatorics, geometry, number theory, and theoretical physics. Yet most existing mathematics benchmarks still measure *problem-solving* rather than *discovery*: from saturated datasets like GSM8K and MATH to graduate- and Olympiad-level suites such as GPQA, HARDMath, OlympiadBench, IMO-Bench, and MathArena, every item has a known human solution. That framing caps evaluation at existing human knowledge, leaves benchmarks vulnerable to training data contamination, and provides little signal on whether models can produce genuinely new mathematical results.

Evaluating models on unsolved problems has historically been bottlenecked by verification cost and lack of open infrastructure. Recent research-level benchmarks either keep their problems and verifiers private behind paid access (such as FrontierMath and its 14-problem Open Problems subset) or focus on natural-language proofs that require expensive expert grading and remain small in scale (such as IMProofBench with 39 problems and First Proof with 10). Meanwhile, open problem repositories like Erdős Problems and Optimization Constants lack standardized evaluation harnesses. At the same time, modern web-enabled coding agents and arbitrary-precision numerical libraries make it feasible to curate literature-grounded open problems at low cost and verify explicit mathematical objects programmatically.

HorizonMath targets the *generator-verifier gap*: problem classes where producing a solution requires substantial mathematical insight, yet checking a candidate is computationally straightforward and deterministic. By restricting tasks to explicit mathematical objects—closed-form expressions, bound-improving constructions, and existence objects—rather than free-form proofs, the benchmark removes both formalization overhead and human-grading bottlenecks. **Core idea: build an open-source, contamination-resistant benchmark of 113 predominantly unsolved mathematical problems where models submit executable Python functions evaluated through an LLM-based compliance checker and three deterministic verification modes.**

## Method

### Overall Architecture
HorizonMath integrates literature-grounded problem curation with a fully automated, reproducible evaluation pipeline. On the dataset side, web-enabled coding agents and human experts iteratively curate 113 problems spanning eight mathematical and physical domains, stratified into four solvability tiers. On the evaluation side, each model produces a self-contained `def proposed_solution()` Python function, which is first screened by an LLM compliance checker to reject forbidden operations (such as numerical fitting or truncated series) and then routed to one of three deterministic verification modes—high-precision numerical comparison, baseline-improvement scoring, or exhaustive structural constraint checking.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Mathematical Literature<br/>Open problems across 8 domains"] --> B["Problem Curation & Solvability Stratification<br/>Agent screening + expert refinement, 113 tasks"]
    B --> C["Model Candidate Generation<br/>def proposed_solution()"]
    C --> D["Executable Formulation & Compliance Screening<br/>mpmath/JSON spec + LLM admissibility check"]
    D -->|Non-compliant| E["Rejected as Inadmissible"]
    D -->|Compliant| F["Three-Mode Deterministic Verification<br/>Numeric match / Bound beating / Property check"]
    F --> G["Benchmark Scores & Candidate Discoveries<br/>Solve rate, relative gain, expert review"]
```

### Key Designs

**1. Problem Curation & Solvability Stratification: Building a Contamination-Resistant Research Suite at Low Cost**

Prior research-level math benchmarks relied entirely on manual expert authoring, keeping dataset sizes small and expensive to expand. HorizonMath replaces this bottleneck with a human-in-the-loop pipeline: web-enabled Codex and Claude Code agents first mine journals, conferences, textbooks, and arXiv preprints for candidate open problems, after which domain-expert authors iteratively filter and refine them into 113 benchmark items across eight domains (Number Theory, Special Functions, Statistical Mechanics, Discrete Geometry, Combinatorics, Spectral Theory, Continuum Physics, and Coding Theory). Every problem must satisfy four principles: it requires a definite mathematical object rather than a prose proof, admits simple deterministic verification, resists standard computational shortcuts (such as CAS, numerical optimization, or naive search), and carries genuine scientific significance from the literature.

To preserve meaningful signal when most models fail on open questions, the authors organize problems into four solvability levels. Level 0 contains 10 calibration problems with known human solutions, measuring baseline research-style capability under identical formatting constraints. The remaining 103 problems are currently unsolved by humans and are tiered by author judgment into Level 1 (likely solvable with existing techniques or near-term capabilities), Level 2 (requiring substantial new insight), and Level 3 (potential major breakthroughs). Because solutions to Levels 1–3 do not exist in the literature, they are inherently resistant to training contamination.

**2. Executable Formulation & Compliance Screening: Blocking Numerical Fitting and Shortcut Exploitation**

Automated verification without formal proof assistants creates an obvious exploit surface: models can pass naive numerical checks by hard-coding constants, returning truncated series or numerical quadrature, or fitting symbolic parameters to a reference value. HorizonMath counters this at both the interface and semantic levels. Every task requires a self-contained Python function `def proposed_solution()` returning either an `mpmath` symbolic expression (for closed-form tasks) or a JSON-serializable dictionary (for discrete constructions such as lattices, point configurations, or adjacency matrices). For closed-form tasks, the prompt exposes at most five significant figures of the target value—mirroring how mathematicians use numerical approximations to guide conjectures while starving parameter-fitting heuristics.

The benchmark also specifies a strict admissibility boundary for closed forms: expressions may only use rationals, algebraic numbers, standard transcendentals ($\pi, e$, Euler's $\gamma$, Catalan's $G$), elementary functions, and special functions defined in `mpmath`. Unevaluated integrals, infinite series, limits, implicit definitions, numerical root-finding, quadrature, and deterministic search routines (such as Remez, PSLQ, or gradient descent) are explicitly forbidden. Before numeric scoring, every candidate is audited by an LLM-based compliance checker (implemented with Gemini 3.1 Flash), which inspects the submitted code against the admissibility rubric and filters out non-compliant shortcuts.

**3. Three-Mode Deterministic Verification: Operationalizing the Generator-Verifier Gap Across Task Types**

Because unsolved mathematical objects take structurally distinct forms, HorizonMath routes admissible candidates to one of three deterministic evaluators. In the closed-form mode (`ground_truth_computable`), the verifier evaluates the submitted `mpmath` expression to high precision and compares it against a reference value computed via integration or series expansion, accepting a candidate if it matches to $\min(20, D)$ decimal digits, where $D$ is the number of verified ground-truth digits. While 20-digit agreement does not constitute a formal proof, passing both compliance screening and high-precision matching yields high-confidence conjectures that drastically reduce expert review effort.

In the bound-improvement mode (`benchmark_best_known`), which targets optimization and construction problems whose global optima are unknown (such as packing densities or asymptotic bounds), problem-specific validators execute the candidate construction, pass it only if it strictly beats the best published baseline, and rank passing entries by relative improvement. In the existence mode (`new_construction`), which targets unresolved discrete objects such as Hadamard matrices or mutually orthogonal Latin squares, deterministic validators exhaustively verify all required structural properties on a pass/fail basis with no baseline comparison.

## Key Experimental Results

### Main Results
The authors evaluate nine frontier models—five closed models and four open-weight models (run at maximum reasoning effort with a 128k output-token limit)—at pass@1 on all 113 HorizonMath problems (with one extra query for GPT-5.4 Pro on problems it solved on the first attempt to test for larger baseline improvements). The table below summarizes calibration solve counts (Level 0), unsolved-tier progress (Levels 1–3), full-benchmark solve rates, output-token efficiency (`Toks / Solve`, in millions of output tokens per solved problem), and the number of numerically passing candidates rejected by the compliance checker:

| Model | Level 0 (/10) | Unsolved L1–3 (/103) | Full Solve Rate (/113) | Avg. Output Toks | Toks / Solve (M) | Non-Compliant Flagged |
|-------|---------------|----------------------|------------------------|------------------|------------------|-----------------------|
| GPT-5.6 Sol Max | **7** | **6** | **11.5% (13)** | 37.1k | **0.322** | 16 |
| GPT-5.6 Sol xhigh (Codex) | 6 | Progress | — | 31.4k | 0.355 | 50 |
| GPT-5.4 Pro | 5 | 3 (all L1) | 7.1% (8) | 40.6k | 0.573 | 43 |
| Gemini 3.1 Pro | 3 | 0 | 2.7% (3) | **22.2k** | 0.836 | 10 |
| Kimi K3 | 3 | 0 | 2.7% (3) | 48.4k | 1.821 | — |
| DeepSeek V4 Pro | 3 | 0 | 2.7% (3) | 61.8k | 2.328 | 6 |
| Claude Opus 4.6 | 3 | 0 | 2.7% (3) | 80.3k | 3.025 | 13 |
| GLM 5.1 | 2 | 0 | 1.8% (2) | 61.3k | 3.463 | 5 |
| Kimi K2.6 | 1 | 0 | 0.9% (1) | 58.9k | 6.656 | 4 |

> Note: Figure 4 and Section 6 report 13/113 (11.5%: 7 Level 0 + 6 Levels 1–3) for GPT-5.6 Sol Max, consistent with Table 2 (`37.1k × 113 / 0.322M ≈ 13.0`); Section 7.2 text briefly cites 15, so the table follows Section 6 and Table 2. Exact unsolved-tier counts for GPT-5.6 Sol xhigh (Codex) are not itemized in the text (~10 total implied by Table 2).

On the unsolved tiers, GPT-5.4 Pro discovers three expert-verified Level-1 results: a 128-slope Thin-Triangle Kakeya construction beating AlphaEvolve ($\approx 0.11481$) and Keich ($\approx 0.11921$), an improved Asymptotic Upper Bound Constant for Diagonal Ramsey Numbers surpassing Gupta et al. (2024)'s $c \approx 3.7992$, and a closed-form expression for the Spinor Norm Elliptic Integral $I_0$ (Takahashi, 2024). GPT-5.6 Sol Max reproduces all three and additionally solves three Level-2 closed-form problems—the Fifth Moment of the Airy Function ($a_5$), the Equal-Power TE+TM Spherical-Mode Quality Factor, and the Non-Resonant TM/TE Spherical-Mode Quality Factor—all passing compliance screening, high-precision numerical verification, and domain-expert review.

### Ablation Study
Rather than proposing a new training algorithm, the paper conducts detailed behavioral analyses of reasoning traces across difficulty levels (combining Table 3 and Table 4: strategy switches per 1,000 tokens for open-weight models and average output tokens on failed runs across Levels 0–3):

| Model | Strategy Switches / 1k Toks: L0 / L1 / L2 / L3 (Overall) | Failed-Run Avg. Output Toks: L0 / L1 / L2 / L3 | Correct vs. Incorrect Avg. Toks |
|-------|----------------------------------------------------------|-------------------------------------------------|---------------------------------|
| DeepSeek V4 Pro | 1.16 / 1.28 / 1.39 / 1.81 (1.37) | 79.1k / 63.5k / 61.8k / 54.8k | 24.7k vs. 63.0k |
| GLM 5.1 | 1.04 / 1.37 / 1.69 / 3.00 (1.63) | 65.6k / 67.9k / 59.5k / 59.4k | 18.2k vs. 62.1k |
| Kimi K2.6 | 1.45 / 1.55 / 1.86 / 3.41 (1.84) | 60.9k / 53.7k / 60.6k / 64.1k | 43.5k vs. 59.2k |
| Gemini 3.1 Pro | — (closed trace) | 31.3k / 24.3k / 22.1k / 19.9k | 16.3k vs. 23.1k |
| Claude Opus 4.6 | — (closed trace) | 101.7k / 81.9k / 81.6k / 73.9k | 43.8k vs. 82.4k |
| GPT-5.4 Pro | — (closed trace) | — | 30.1k vs. 40.3k |
| GPT-5.6 Sol Max | — (closed trace) | — | 18.4k vs. 39.9k |

### Key Findings
- **Most frontier models score below 10%, with a sharp Pareto divide**: Eight of nine evaluated models remain under 10% overall, with GPT-5.6 Sol Max leading at 11.5%. The accuracy-versus-token Pareto frontier is defined exclusively by closed models (Gemini 3.1 Pro, GPT-5.6 Sol xhigh in Codex, and GPT-5.6 Sol Max), while open-weight models require 1.821M–6.656M output tokens per solved problem versus 0.322M–0.836M for the leading closed models.
- **Compliance screening is indispensable for valid measurement**: High counts of numerically passing but inadmissible solutions are caught across top models (50 for GPT-5.6 Sol xhigh, 43 for GPT-5.4 Pro, 16 for GPT-5.6 Sol Max). Without admissibility auditing, numerical matching alone would substantially inflate reported discovery capabilities.
- **Successful traces are shorter and meta-strategy heavy, while hard failures reflect early abandonment rather than looping**: Across every model, incorrect runs consume far more tokens than correct ones (e.g., 62.1k vs. 18.2k for GLM 5.1), whereas correct runs devote a larger share of tokens to meta-strategies such as planning and verification (53.3% vs. 48.3% for DeepSeek V4 Pro, 80% vs. 67% for GLM 5.1, and 80% vs. 41% for Kimi K2.6). $n$-gram loop detection confirms negligible looping (0%–1.0%); instead, as difficulty rises from Level 2 to Level 3, strategy-switching rates jump sharply (GLM 5.1 from 1.69 to 3.00; Kimi K2.6 from 1.86 to 3.41) while failed-run token counts actually drop for several models (DeepSeek V4 Pro 79.1k→54.8k; Claude Opus 4.6 101.7k→73.9k), indicating that models abandon reasoning paths earlier on harder problems.

## Highlights & Insights
- **Exploiting the generator-verifier gap for open research evaluation**: By sidestepping proof-assistant formalization and manual expert grading in favor of verifiable explicit objects, HorizonMath simultaneously achieves contamination resistance, open-source reproducibility, and scalable automated evaluation.
- **Agent-assisted curation with expert refinement**: Using web-enabled coding agents to mine literature candidates before expert filtering dramatically cuts benchmark construction cost and offers a reusable blueprint for discovery benchmarks in physics, chemistry, and theoretical computer science.
- **Five-digit grounding paired with semantic compliance auditing**: Giving models five significant figures mirrors real numerical experimentation while LLM code auditing blocks curve-fitting and truncated-series loopholes—a practical anti-reward-hacking pattern transferable to any code-verified benchmark.
- **Evaluation that directly advances the literature**: Because unsolved problems have unknown answers, every verified pass on Tiers 1–3 (such as the six novel discoveries reported here) is immediately a candidate research contribution rather than a disposable test score.

## Limitations & Future Work
- **Numerical agreement is not a formal proof**: Matching a ground-truth value to 20 decimal digits provides strong evidence for a conjecture, but closed-form discoveries still require human or formal proof verification to become theorems.
- **Imperfect LLM-based compliance checking**: Although Gemini 3.1 Flash accurately filtered all known inadmissible submissions in the study, an LLM auditor can still miss subtle exploits or falsely reject unconventional valid constructions, meaning expert verification is reduced rather than eliminated.
- **Scope and evaluation-budget constraints**: Focusing on explicit numerical or discrete objects excludes proof-centric areas of pure mathematics, and high inference costs restricted main evaluations to pass@1 rather than exploring multi-sample or evolutionary test-time scaling.
- **Planned extensions**: The authors highlight two directions—broadening admissibility to accept complexity-reducing simplifications (important in physics) beyond strict closed forms, and integrating formal verification systems such as Lean to cover proof-based open problems while preserving automated reproducibility.

## Related Work & Insights
- **vs FrontierMath / FrontierMath: Open Problems**: FrontierMath offers 300+ research-level problems including 14 unsolved open problems, but keeps both problems and verifiers private behind paid access; HorizonMath provides 113 predominantly unsolved problems with a fully public evaluation harness, enabling transparent community reproducibility.
- **vs IMProofBench / First Proof**: Both target research-level natural-language proofs (39 and 10 problems, respectively) and rely on expert human grading, limiting throughput; HorizonMath trades proof-centric coverage for deterministic, scalable automated verification of explicit mathematical objects.
- **vs FrontierCS / UQ Benchmark**: FrontierCS shares HorizonMath's open-ended, auto-scored design in algorithmic computer science and directly inspires this work; UQ collects unsolved Stack Exchange questions but suffers from ambiguity and brittle verification, which HorizonMath avoids through literature sourcing and strict executable specifications.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Well-targeted application of the generator-verifier gap to build an open, contamination-resistant benchmark for mathematical discovery with semantic compliance checking.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Evaluates nine frontier closed and open-weight models, documents six expert-verified novel discoveries, and provides rich trace/efficiency analysis; limited primarily by pass@1 evaluation and a minor numerical discrepancy between Section 7.2 text and Table 2/Figure 4.
- Writing Quality: ⭐⭐⭐⭐☆ Clear motivation, clean pipeline exposition, and candid discussion of verification caveats and limitations.
- Value: ⭐⭐⭐⭐⭐ Fills a critical gap in open, automated evaluation of research-level mathematical discovery while directly generating publishable mathematical candidates.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] LLM-as-a-Verifier: A General-Purpose Verification Framework](llm-as-a-verifier_a_general-purpose_verification_framework.md)
- [\[ICLR 2027\] Measuring Combinatorial Creativity in LLMs](measuring_combinatorial_creativity_in_llms.md)
- [\[ICLR 2027\] Unsatz: Evaluating Scientific Discovery Without a Given Ansatz](unsatz_evaluating_scientific_discovery_without_a_given_ansatz.md)
- [\[ICLR 2027\] EurekaBench: Measuring Agentic Ability to Discover New Scientific Insights](eurekabench_measuring_agentic_ability_to_discover_new_scientific_insights.md)
- [\[ICLR 2027\] ExplorationBench: Measuring AI Systems' Exploration in Verifiable Alien Worlds](explorationbench_measuring_ai_systems_exploration_in_verifiable_alien_worlds.md)

</div>

<!-- RELATED:END -->
