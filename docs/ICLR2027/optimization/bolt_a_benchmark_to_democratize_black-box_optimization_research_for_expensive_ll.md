---
title: >-
  [Paper Note] BoLT: A Benchmark to Democratize Black-box Optimization Research for Expensive LLM Tasks
description: >-
  [ICLR 2027][Optimization & Theory][Black-Box Optimization] BoLT introduces an LLM-grounded black-box optimization benchmark spanning four task families (HPO, DMO, PO, PCO) built from 22k+ real LLM runs via validated emulators and tabular datasets.
tags:
  - ICLR 2027
  - Optimization & Theory
  - Black-Box Optimization
  - Bayesian Optimization
  - LLM Benchmark
  - Multi-Fidelity Optimization
date: 2026-12-19
content_hash: 9df069ae84cea4e9
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/optimization/bolt_a_benchmark_to_democratize_black-box_optimization_research_for_expensive_ll/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/optimization/bolt_a_benchmark_to_democratize_black-box_optimization_research_for_expensive_ll/) for clean math rendering, diagrams, and cross-venue search.

# BoLT: A Benchmark to Democratize Black-box Optimization Research for Expensive LLM Tasks

**Conference**: ICLR 2027  
**arXiv**: [2605.17000](https://arxiv.org/abs/2605.17000)  
**OpenReview**: [https://openreview.net/forum?id=jRLlZdU76s](https://openreview.net/forum?id=jRLlZdU76s)  
**Code**: [https://github.com/chewwt/bolt](https://github.com/chewwt/bolt)  
**Area**: Optimization & Theory  
**Keywords**: Black-box Optimization, Bayesian Optimization, LLM Benchmark, Multi-fidelity Optimization, Surrogate Emulators  
**Web**: [https://en.papernotes.org/ICLR2027/optimization/bolt_a_benchmark_to_democratize_black-box_optimization_research_for_expensive_ll/](https://en.papernotes.org/ICLR2027/optimization/bolt_a_benchmark_to_democratize_black-box_optimization_research_for_expensive_ll/)  

## TL;DR
BoLT is the first black-box optimization benchmark grounded in real LLM pipelines, encapsulating over 22k actual LLM training and evaluation runs across four task families (LoRA HPO, data mixture, prompt, and parallelism configuration optimization) into lightweight emulators and tabular datasets for reproducible, low-cost Bayesian optimization research.

## Background & Motivation
Decisions across the modern LLM pipeline—including fine-tuning hyperparameters, multi-domain data mixtures, inference prompts, and multi-GPU parallelism strategies—strongly determine both model quality and compute cost, yet practitioners still rely heavily on heuristics or coarse grid search. Because these objectives are expensive, noisy, and derivative-free, they are natural targets for sample-efficient Bayesian optimization (BO) and black-box optimization (BBO). In practice, however, BBO researchers rarely have the GPU budgets needed to run optimization loops over real LLM training or inference, so new algorithms continue to be evaluated on synthetic test functions (such as Ackley or BBOB) or classical ML suites like HPOBench, YAHPO Gym, and HPO-B.

This evaluation mismatch leaves a dual gap. Classical synthetic and small-scale ML benchmarks fail to reflect the structural properties of modern LLM optimization—such as mixed continuous-discrete-categorical LoRA spaces, two-stage simplex-constrained data curricula with heteroscedastic noise, high-dimensional discrete prompt embedding pools, and multi-GPU throughput plateaus bounded by black-box out-of-memory (OOM) constraints. Meanwhile, ad hoc real-LLM BBO runs are costly to collect (this benchmark alone required hundreds of H200, GH200, H100, and L40 GPU-days) and difficult to reproduce across labs due to under-specified training recipes and high seed variance.

Building on surrogate-based benchmarking practices and the BoTorch ecosystem, BoLT distills large-scale empirical LLM measurements into an accessible, standardized testbed. **Core idea: formalize four critical LLM pipeline decisions (HPO, DMO, PO, and PCO) into 13 black-box optimization problems backed by either validated MLP/kernel emulators with empirically calibrated noise or exhaustive tabular candidate sets, enabling fast, reproducible BBO evaluation that preserves algorithm rankings on real LLM runs.**

## Method

### Overall Architecture
BoLT separates expensive offline data collection from lightweight online benchmarking. Real LLM training and evaluation jobs are first executed at scale on multi-GPU clusters across four task families; depending on whether the search space admits meaningful interpolation, each family is packaged either as a deterministic neural/kernel emulator augmented with empirically measured noise or as an exhaustive tabular lookup pool. All 13 problem instances are then exposed through a unified BoTorch-compatible API and calibrated against real-in-the-loop BBO runs.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Real LLM Cluster Runs<br/>22k+ training & eval trials"] --> B["Four LLM Task Families<br/>HPO / DMO / PO / PCO"]
    B -->|continuous & mixed spaces| C["Surrogate Emulators & Noise Models<br/>MLP emulators + empirical/heteroscedastic noise"]
    B -->|discrete non-interpolable spaces| D["Tabular Pools & Discrete Adaptations<br/>PO prompt embeddings / PCO throughput & memory"]
    C --> E["Unified BoTorch API & Real-Run Calibration<br/>simple regret / hypervolume / rank transfer"]
    D --> E
```

### Key Designs

**1. Four LLM Task Families: Covering Five Core Black-Box Optimization Challenges**

Existing BBO suites rarely combine the structural difficulties encountered in modern LLM development. BoLT formulates four active LLM optimization areas into 13 benchmark instances covering mixed variables, multi-fidelity budgets, multi-objective trade-offs, heteroscedastic noise, high-dimensional discrete search, and black-box constraints:
- **LoRA Hyperparameter Optimization (HPO)**: Fine-tunes Qwen3-4B and Qwen3-8B on a 100k subset of OpenMathInstruct-2 and evaluates on MATH-500 over a 7D mixed space (continuous learning rate and dropout; integer batch size, LoRA rank, alpha, and layer count; categorical target modules). Variants include single-fidelity `HPO`, continuous token-budget fidelity `HPO-MF-Cont` (8D, $10^5$ to $9.1\times 10^6$ tokens), and discrete model-size fidelity `HPO-MF-Disc` (8D, 4B low-fidelity vs. 8B high-fidelity).
- **Data Mixture Optimization (DMO)**: Performs two-stage SFT (0–5M and 5M–10M tokens) on Qwen3-4B using three TULU-3 domains (instruction following, math, code), producing a 6D two-simplex space. Variants include unweighted-mean `DMO`, 3-objective `DMO-MO` returning IFEval, MATH-500, and MBPP+ scores jointly, and `DMO-Het` with input-dependent noise $\sigma_{\text{DMO}}(x)$ on MATH-500.
- **Prompt Optimization (PO)**: Evaluates 5,014 deduplicated mathematical reasoning system prompts (generated via 12 meta-prompt categories plus classic literature prompts) on Qwen3-14B (non-thinking mode) using MATH-500 accuracy. Prompts are embedded with EmbeddingGemma using Matryoshka Representation Learning (MRL) truncations to form `PO-128`, `PO-256`, `PO-512`, and `PO-768`.
- **Parallelism Configuration Optimization (PCO)**: Exhaustively profiles valid 8D integer NeMo parallelism configurations (DP/TP/PP/CP/SP, FSDP stage, DP bucket size, virtual pipeline chunks, gradient accumulation) on 16×H100 (Llama-2-7B), 32×GH200 (Qwen3-14B), and 64×GH200 (Qwen3-32B). The goal is to maximize training throughput $f_{\text{PCO}}(x)$ subject to a normalized peak GPU memory constraint $c_{\text{PCO}}(x) < 0$, where OOM configurations receive $m_{\text{OOM}} = 0.2$ and inherit their nearest feasible neighbor's throughput.

The two-stage simplex search space for DMO is defined as:

$$\mathcal{X}_{\text{DMO}} \triangleq \left\{x \in \mathbb{R}_{\ge 0}^{6} \;\middle|\; \sum_{i=1}^{3} x_i = 1,\; \sum_{j=4}^{6} x_j = 1\right\}$$

**2. Surrogate Emulators & Noise Models: Preserving Continuous Landscapes and Stochasticity**

In continuous and mixed spaces such as HPO and DMO, sparse tabular lookups distort continuous relaxations and local gradients, whereas live LLM evaluations are prohibitively slow. BoLT gathers emulator training points (8,513 for HPO-8B, 7,970 for HPO-4B, and 5,931 for DMO-4B) through a mix of random sampling and two adaptive strategies—one maximizing predicted gradient norms to densify steep regions, and another maximizing predicted objectives to anchor high-performing basins. Architecture sweeps select 3-layer 1024-wide MLPs for HPO-4B/8B and a 3-layer 512-wide MLP for DMO-4B.

To faithfully mirror real LLM stochasticity, observation noise $\sigma_N$ is measured empirically across 5 repeated seeds on 30–100 matched configurations (e.g., $\sigma_N = 0.0290$ for HPO, $0.0114$ for DMO). For `DMO-Het`, a non-parametric Laplacian kernel ridge regressor ($\gamma=0.5$, selected via 10-fold cross-validation over 100 configurations × 5 seeds) models input-dependent MATH-500 standard deviation, capturing elevated variance when stage-1 instruction data is low and math data is high. Multi-fidelity evaluations consume normalized affine cost $\lambda(x)=(1-\gamma)\cdot\mathrm{fid}(x)+\gamma$, with $\gamma=0.05$ for `HPO-MF-Cont` (fixed loading/evaluation overhead) and $\gamma=0.53$ for `HPO-MF-Disc` (4B vs. 8B per-token FLOPs ratio).

**3. Tabular Pools & Discrete Adaptations: Avoiding Invalid Interpolation and Adapting High-Dim/Constrained BO**

Interpolated points in prompt embedding space cannot be decoded back into natural language, and interpolated parallelism vectors violate GPU topology divisibility rules. BoLT therefore preserves PO (5,014 candidates) and PCO-16/32/64 (919/379/780 candidates) as exact tabular pools, eliminating surrogate approximation error on non-interpolable domains.

Because standard high-dimensional and constrained BO methods assume continuous boxes, the authors introduce discrete adaptations `dTuRBO`, `dBAxUS`, and `dSCBO` that replace hyper-rectangular trust regions with an adaptive $k$-nearest-neighbor set around the incumbent ($k_{\text{init}}=\lfloor N/2\rfloor$, doubled after $\tau_{\text{succ}}=3$ improvements and halved after $\tau_{\text{fail}}$ failures, with ARD lengthscale weighting in `dSCBO`). On DMO, information-theoretic acquisitions replace box-uniform candidate grids with symmetric Dirichlet sampling to respect simplex constraints; on PCO, analytic communication and memory cost models serve as GP prior means that smoothly blend into a constant mean over the first 20 iterations.

**4. Unified BoTorch API & Real-Run Calibration: Validating Stability and Real-World Rank Transfer**

Every problem exposes BoTorch-native metadata (`bounds`, `continuous_inds`, `discrete_inds`, `categorical_inds`) with negligible query latency. Single-objective evaluation uses log simple regret $\log(f^* - \max_{t'\le t} f(x_{t'}))$ (and log hypervolume difference for `DMO-MO`); split-half rank stability tests confirm simple regret (Spearman $\rho = 0.709$) avoids the positive-noise optimism bias of observed normalized regret ($\rho = 0.505$).

Crucially, to verify that emulator conclusions transfer to real LLM training, the authors run 50-iteration, 5-seed real-in-the-loop BBO experiments on HPO, DMO, and DMO-Het (spending 73 H200 GPU-days and 32+ L40 GPU-days) and separately evaluate emulator accuracy on the high-performing regions actually visited by BBO trajectories.

## Key Experimental Results

### Main Results
Emulator fidelity on Sobol-sampled held-out test sets and on points visited during real-in-the-loop BBO runs (Tables 3 and 7):

| Emulator / Eval Set | Covered Problems | Target Objective | Train / Test Spearman $\rho$ | Train / Test $R^2$ | Samples (Train / Test) or RMSE |
|---|---|---|---|---|---|
| **HPO-8B** (Sobol test) | HPO / MF-Cont / MF-Disc (HF) | MATH-500 | 0.972 / **0.940** | 0.946 / **0.926** | 8,513 / 785 |
| **HPO-4B** (Sobol test) | HPO-MF-Disc (LF) | MATH-500 | 0.956 / **0.907** | 0.936 / **0.786** | 7,970 / 819 |
| **DMO-4B** (Sobol test) | DMO / DMO-MO / DMO-Het | IFEval / MATH / MBPP+ | 0.776–0.819 / **0.761–0.835** | 0.642–0.713 / **0.638–0.664** | 5,931 / 788 |
| **DMO-Noise** (10-fold CV) | DMO-Het | MATH-500 $\sigma$ | 0.826 / **0.598** (CV) | 0.611 / **0.298** (CV) | 100 configs × 5 seeds |
| **Real BBO Trajectory (DMO)** | DMO (798 visited points) | Mean (3 tasks) | — / **0.73** [0.70, 0.77] | — / **0.60** [0.55, 0.63] | RMSE = **0.009** |
| **Real BBO Trajectory (HPO)** | HPO (800 visited points) | MATH-500 | — / **0.66** [0.61, 0.70] | — / **0.50** [0.40, 0.58] | RMSE = **0.044** |

Summary of BBO benchmarking across all four task families (10 seeds for HPO/DMO/PCO, 5 seeds for PO; 200 iterations, or 50/100 for PCO):

| Task Family | Problem Instances | Top Performers | Key Comparisons & Quantitative Takeaways |
|---|---|---|---|
| **HPO** | HPO / MF-Cont / MF-Disc | (MF-)GIBBON, UCB, LogEI, PES | GP-BO generally beats TPE, CMA-ES, BOHB, and ASHA; TPE leads only under 30 iterations and UCB($\beta=2$) under 10 |
| **DMO** | DMO / DMO-MO / DMO-Het | TS, KG, LogNEI / NEHVI, JES_MO / LogNEI+MLHGP | On DMO-MO, BO (1 eval/iter) overtakes NSGA-II (50 evals/iter) after iter 100; batch sizes $q=5/10$ match sequential performance |
| **PO** | PO-{128,256,512,768} | dTuRBO+LogNEI($q=5$), dBAxUS+LogNEI($q=5$) | Standard acquisitions stall at log regret $-3$ to $-5$ (like random); trust regions + batching hit the floor ($\approx -18.42$) |
| **PCO** | PCO-{16,32,64} | UCB-C+prior (16/64), LogNEIC+prior & cKG (32) | Parallelism priors lift PCO-16 optimum hit rate from 3–5/10 to 7–8/10 seeds; on PCO-64, most prior-free methods lose to random |

### Ablation Study
Impact of batching ($q=5$) and discrete trust-region / subspace methods on PO log simple regret at iteration 200 relative to sequential `LogNEI` (Table 15; more negative is better; † denotes all 5 seeds hitting the floor $\approx -18.42$):

| Enhancement (on LogNEI) | PO-128 | PO-256 | PO-512 | PO-768 | Note |
|---|---|---|---|---|---|
| **+ Batching ($q=5$)** | $-8.67 \pm 7.75$ | $-8.23 \pm 7.61$ | $-8.40 \pm 7.54$ | $-8.85 \pm 7.67$ | Reaches $\approx -12.5$ log regret without any trust region |
| **+ dTuRBO** | $-5.87 \pm 7.55$ | $-10.61 \pm 7.10$ | $-5.12 \pm 7.78$ | $-5.67 \pm 7.67$ | Adaptive $k$-NN local search yields consistent gains across all dims |
| **+ dBAxUS** | $-0.43 \pm 1.09$ | $-2.27 \pm 6.57$ | $-10.82 \pm 6.72$ | $-5.99 \pm 7.38$ | Struggles at 128D where 74.2% of PCs are needed for 95% variance |
| **+ dTuRBO + $q=5$** | **$-14.05 \pm 0.63$†** | **$-13.61 \pm 0.46$†** | **$-13.78 \pm 0.41$†** | **$-14.09 \pm 0.87$†** | Finds the optimal prompt (81.0% MATH-500) on 5/5 seeds at every dim |
| **+ dBAxUS + $q=5$** | $-8.61 \pm 6.88$ | **$-13.61 \pm 0.46$†** | **$-13.78 \pm 0.41$†** | **$-14.09 \pm 0.87$†** | Recovers and matches dTuRBO+$q=5$ once $d \ge 256$ |

### Key Findings
- **No single optimizer dominates across LLM tasks**: GP-based BO consistently outperforms non-GP baselines (TPE, CMA-ES, BOHB, ASHA, NSGA-II) with negligible per-step fitting overhead compared to real LLM runs, yet the winning method shifts sharply by task geometry (GIBBON/UCB/LogEI on HPO, TS/KG/LogNEI on DMO, trust-region/batched BO on PO, and prior-informed constrained BO on PCO).
- **LLM prompt embeddings violate low-dimensional linear active-subspace assumptions**: PCA shows PO-128 requires 74.2% of principal components to explain 95% of variance, explaining why random linear subspace embedding (`dBAxUS`) underperforms full-space $k$-NN local search (`dTuRBO`) at 128D and only catches up at higher dimensions where redundancy emerges.
- **Multi-fidelity cost scaling and near-optimal plateaus expose practical failure modes**: Multi-fidelity BO performance depends heavily on the heuristic affine cost weight $\alpha$ with no universal setting across acquisitions. On PCO-16 (16/632 feasible points within 2.5% of optimum) and PCO-64 (6/560 within 2.5%, runner-up only 0.6% below optimum), constant-mean BO methods over-exploit the plateau, while continuous-space CMES-IBO wastes 81%–87% of its budget re-querying already evaluated discrete points.
- **Emulator rankings transfer reliably to real LLM training, with noise-model caveats**: Real-in-the-loop validations confirm strong rank agreement after ~30 iterations on HPO and ~20 on DMO (both yielding LogNEI $\gg$ UCB $\gg$ TS $\gg$ Random). The main discrepancy occurs on DMO-Het, where emulator noise estimation errors are amplified in UCB's confidence bounds and cause UCB to be underestimated.

## Highlights & Insights
- **Principled hybrid packaging matched to search-space geometry**: Instead of blindly fitting neural surrogates to every task, BoLT uses gradient- and peak-guided MLP emulators with empirical noise for continuous/mixed spaces while retaining exact tabular pools for non-interpolable prompt embeddings and GPU parallelism lattices. This prevents artificial surrogate distortion and provides a clean blueprint for future system-optimization benchmarks.
- **Independent exploration gains from batched acquisition in high-dimensional PO**: Even without trust regions, simply switching sequential `LogNEI` to greedy batch size $q=5$ drops log regret from $-3\sim -5$ down to roughly $-12.5$ across all embedding dimensions. Beyond wall-clock parallelism, batched conditioning forces within-iteration diversity that breaks high-dimensional GP stagnation.
- **Trajectory-level emulator auditing alongside real-in-the-loop validation**: Standard surrogate benchmarks report $R^2$ only on uniform held-out sets, ignoring that BO concentrates queries near optima where small errors flip rankings. Auditing emulator $\rho$, $R^2$, and RMSE specifically on points visited by real BBO runs sets a rigorous validation bar for surrogate-backed benchmarks.
- **Reusable discrete BO adaptations**: Replacing continuous trust-region hyper-rectangles with adaptive ARD-weighted $k$-NN sets (`dTuRBO`, `dBAxUS`, `dSCBO`) and pairing Dirichlet candidate sampling with simplex-constrained entropy search transfers directly to other discrete structured BBO problems such as molecular screening or RAG configuration tuning.

## Limitations & Future Work
- **Truncated training and inference budgets during data generation**: To make 22k+ real evaluations feasible, HPO fine-tunes and evaluates on answers without long chain-of-thought reasoning, PO caps Qwen3-14B generation at 1,024 tokens in non-thinking mode (vs. 32,768 in standard Qwen3 reports), and DMO uses 5M tokens per stage. While the optimization structures remain representative, exact optimal configurations may shift under unconstrained long-CoT regimes.
- **Moderate DMO surrogate fit and small noise-model sample size**: DMO-4B achieves lower test $R^2$ (0.638–0.664) than HPO-8B (0.926), and the DMO-Het noise model is fitted on only 100 configurations (underestimating the highest-variance tail), which contributes to the UCB ranking gap on DMO-Het.
- **Extensibility to newer architectures and LLM tasks**: Current benchmarks focus on dense Qwen3 (4B–32B) and Llama-2-7B models; natural extensions under the same BoTorch interface include MoE training configurations, inference decoding hyperparameters, RLHF reward weighting, and contextual BBO.

## Related Work & Insights
- **vs HPOBench / YAHPO Gym / HPO-B**: Earlier surrogate and tabular benchmarks standardized classical ML and small-scale deep learning HPO, but lack LLM-specific structures such as high-dimensional prompt embeddings, staged simplex data mixtures, and GPU OOM constraints; BoLT brings that reproducible methodology to modern LLM pipelines.
- **vs BBOB / COCO / EXPObench**: Synthetic functions and classical engineering suites offer analytical tractability but miss empirical LLM landscape traits like PCO near-optimal plateaus and low linear compressibility of LLM embeddings.
- **vs DUET / ZOPO / INSTINCT / Hemachandra et al. (2026)**: Prior works demonstrated BO's promise on individual LLM subproblems using bespoke evaluation pipelines; BoLT unifies these four directions into a single open, low-cost benchmark for fair head-to-head comparison.

## Rating
- Novelty: ⭐⭐⭐⭐☆ First systematic BBO benchmark covering four core LLM pipeline families and five major BO challenges with thoughtful hybrid emulator/tabular packaging.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Backed by hundreds of GPU-days of real evaluations, broad BO/BBO baseline coverage, trajectory-level surrogate auditing, and real-in-the-loop rank-transfer verification.
- Writing Quality: ⭐⭐⭐⭐☆ Clear problem formulations, insightful landscape analyses, and thorough reproducibility appendices (with minor figure cross-reference typos in Section 4).
- Value: ⭐⭐⭐⭐⭐ Dramatically lowers the compute barrier for BBO researchers targeting LLM tasks and exposes concrete algorithmic gaps in high-dimensional, heteroscedastic, and constrained optimization.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Search Hardness-Aware LLM-Based Problem Formulation for Expensive Simulation-Driven Design](search_hardness-aware_llm-based_problem_formulation_for_expensive_simulation-dri.md)
- [\[ICLR 2027\] Online Automated Algorithm Design with Large Language Models](online_automated_algorithm_design_with_large_language_models.md)
- [\[ICLR 2026\] Online Black-Box Prompt Optimization with Regret Guarantees under Noisy Feedback](../../ICLR2026/optimization/online_black-box_prompt_optimization_with_regret_guarantees_under_noisy_feedback.md)
- [\[ICLR 2027\] Agentic Bayesian Optimization through Surrogate-Augmented Autoresearch](agentic_bayesian_optimization_through_surrogate-augmented_autoresearch.md)
- [\[ICLR 2027\] HapBO: Harnessed α–π Bayesian Optimization via Expert Natural Language Priors](hapbo_harnessed_απ_bayesian_optimization_via_expert_natural_language_priors.md)

</div>

<!-- RELATED:END -->
