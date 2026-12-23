---
title: >-
  [Paper Note] Test-Time Calibration for Parallel Sampling in LLM Reasoning
description: >-
  [AAAI 2027][LLM Reasoning][Test-Time Calibration] CarBoN uses verifier-scored exploratory reasoning trajectories to adapt later samples without updating language model weights.
tags:
  - AAAI 2027
  - LLM Reasoning
  - Test-Time Calibration
  - Parallel Sampling
  - Mathematical Reasoning
content_hash: 466975926e0aa7d0
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/llm_reasoning/test-time_calibration_for_parallel_sampling_in_llm_reasoning/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/llm_reasoning/test-time_calibration_for_parallel_sampling_in_llm_reasoning/) for clean math rendering, diagrams, and cross-venue search.

# Test-Time Calibration for Parallel Sampling in LLM Reasoning

**Conference**: AAAI 2027 (acceptance reported by the authors; not independently verified)  
**arXiv**: [2510.15674](https://arxiv.org/abs/2510.15674)  
**Area**: Reasoning  
**Keywords**: mathematical reasoning, test-time calibration, parallel sampling, process reward model, Best-of-N  
**Web**: [https://en.papernotes.org/AAAI2027/llm_reasoning/test-time_calibration_for_parallel_sampling_in_llm_reasoning/](https://en.papernotes.org/AAAI2027/llm_reasoning/test-time_calibration_for_parallel_sampling_in_llm_reasoning/)  

## TL;DR

CarBoN fits a token shift and temperature for each problem using verifier-selected exploratory trajectories, without changing large language model (LLM) weights; on MATH-500, 64 rollouts beat the weighted Best-of-N baseline at 256 rollouts for three of four models.

## Background & Motivation

Generating multiple reasoning trajectories for the same math problem uses test-time compute to offset the uncertainty of any single draw. Best-of-N (BoN) has a verifier score completed trajectories and picks the highest-scoring one. But if the first few dozen samples reveal a recurring mistake, later samples from the same fixed distribution do not respond to that information. The verifier can choose among candidates, but it cannot make the model take a promising branch more often.

One option would be to fine-tune the model at test time on a high-scoring answer. The best score in a small pool is not necessarily a sign of correctness, though, and updating the whole network would add back-propagation costs. The paper instead restricts the space of possible updates: it neither turns one answer into a unique pseudo-label nor changes the weights, but lets several high-scoring trajectories jointly shape the output distribution for the current problem.

Here, calibration does not mean making the model's confidence agree with its true accuracy; it means changing where the next batch of trajectories is sampled from. **Core idea**: use verifier feedback from the current problem during generation by fitting an input-specific logit transformation, while retaining the first batch for final selection.

## Method

### Overall Architecture

The inputs are a problem, a frozen LLM, a verifier, and a rollout budget $N=N_1+N_2$. Exploration and Filtering samples from the base distribution, scores the trajectories, and caches base logits for the high-scoring ones. Per-Problem Calibration fits a shift and temperature on the cache; Resampling and Pooling uses the calibrated distribution for the remaining candidates and combines them with the exploration pool before returning the final answer. Fitting takes place at test time; the bypass in the diagram carries prior candidates, not supervision for fitting.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Problem and rollout budget"] --> B["Exploration and Filtering"]
    B -->|High-scoring trajectories and cache| C["Per-Problem Calibration"]
    B -->|All exploration candidates| D["Resampling and Pooling"]
    C -->|Shift and temperature| D
    D --> E["Final answer"]
```

### Key Designs

**1. Exploration and Filtering: define the target with several high-scoring trajectories**

CarBoN samples $N_1$ complete trajectories with zero shift and the baseline temperature, then selects the verifier's top $k$ for the current problem's calibration set. The experiments allocate half the budget to each stage and take the top quarter of the exploration pool; for example, at $N=256$, CarBoN first samples 128 trajectories and fits on 32. Ranking selects the samples; the verifier scores do not directly weight their likelihoods. The selected set can contain different solution paths as well as errors, so it is not a set of known-correct answers.

Both methods share Qwen2.5-Math-PRM-7B. This process reward model (PRM) scores individual steps, but trajectory comparisons use the last step's score because it is conditioned on the preceding reasoning. The same signal serves two purposes: final selection decides which answer to return, whereas calibration-set selection supplies reusable samples for the second stage.

**2. Per-Problem Calibration: fit the shift and temperature on cached logits with the model frozen**

For problem $x$, the method projects the same hidden-space shift $\delta$ through the frozen language model head $W_{\mathrm{LM}}$ into vocabulary space. It adds that shift to the base logits at each generation position, then divides by a positive temperature $T$:

$$
p_\theta(y_t\mid y_{<t},x;\delta,T)=\operatorname{softmax}\!\left(\frac{f_\theta(x,y_{<t})+W_{\mathrm{LM}}\delta}{T}\right).
$$

$T$ controls overall sharpness without reordering a given set of logits, while the shift can change the relative ranking of tokens. The shift vector is shared across positions for one problem; the base logits still depend on the prefix. Restricting the shift to hidden-state space also avoids fitting an independent free parameter for every vocabulary entry.

CarBoN fits the shift and temperature only on cached logits from high-scoring exploration trajectories, then uses those two parameters to change subsequent sampling for the same problem. The objective is the mean sequence negative log-likelihood on the calibration set plus a squared-norm penalty on the shift (Eq. 2); the sequence loss sums the negative log-probabilities of the sampled tokens across positions. Caching avoids rerunning or back-propagating through the Transformer at each optimization step, though gradients through the logit transformation are still needed. Appendix A.1 establishes only the existence of a local descent step when the initial gradient is nonzero, not global fit or improved correctness.

**3. Resampling and Pooling: improve new candidates without discarding old ones**

In the second stage, the same frozen model generates $N_2$ new trajectories autoregressively, applying the fitted transformation to logits computed from new prefixes. After scoring, these trajectories are pooled with all exploration candidates, including those excluded from the calibration set. Vanilla selection returns the answer from the highest-scoring trajectory; weighted selection groups candidates by final answer and compares the sum of verifier scores in each group. Both CarBoN and BoN generate and score $N$ trajectories at the same budget, but CarBoN cannot begin the second batch until per-problem fitting is done, so equal rollout counts do not imply equal latency.

The beam search extension follows the same explore–fit–resample order, but replaces two batches of independent complete samples with two step-wise search runs. The exploration run selects completed trajectories for calibration, and the second run uses the fitted parameters. Standard beam search has width 4 and a maximum reasoning depth of 40. The comparison matches the per-step candidate-generation budget, not the complete-rollout count used to compare CarBoN with BoN.

### A Worked Example

The paper asks how many positive divisors 196 has. The factorization $196=2^2\cdot7^2$ gives $(2+1)(2+1)=9$. At the point where a candidate writes the addend in the second bracket, the model may use the base 7 instead of the exponent. Figure 10 in Appendix B.10 enables only the shift: for that prefix, the probability of token “2” rises from 81.7% to 86.0%, and that of “7” falls from 18.2% to 13.1%. This local probability change does not guarantee that 9 is selected. In the cached text, the high- and low-reward labels in Figure 4 do not align with the mathematical correctness of the two trajectories, so the example does not establish which trajectory received the higher score.

### Loss & Training

Neither the generator nor the verifier is trained. For each experimental problem, fitting starts from zero shift and $T=0.8$, with 100 full-batch AdamW steps, a learning rate of 0.001, and weight decay of 0.01 applied only to the shift. The fixed baseline temperature of 0.8 was chosen after a grid search on the MATH training split; it is not the optimal temperature for every problem.

## Key Experimental Results

### Main Results

This excerpt from Tables 3 and 4 reports weighted selection. Accuracy is the fraction of final answers that exactly match the reference; values are mean ± standard deviation over five independent runs, and differences are in percentage points. Cross-budget rows compare rollout counts at similar or better baseline accuracy, not performance at equal compute.

| Dataset / Generator | Budget (CarBoN / BoN) | CarBoN (%) | BoN (%) | Difference |
|---|---:|---:|---:|---:|
| MATH-500 / Llama-3.2-1B-Instruct | 64 / 256 | 51.12 ± 0.30 | 50.24 ± 0.36 | +0.88 |
| MATH-500 / Llama-3.2-3B-Instruct | 64 / 256 | 62.24 ± 0.38 | 62.36 ± 0.26 | -0.12 |
| MATH-500 / Qwen2.5-1.5B-Instruct | 64 / 256 | 63.92 ± 0.94 | 63.52 ± 0.89 | +0.40 |
| MATH-500 / Qwen2.5-Math-1.5B-Instruct | 64 / 256 | 76.92 ± 0.33 | 76.20 ± 0.42 | +0.72 |
| AIME-2024 / Qwen2.5-Math-1.5B-Instruct | 256 / 256 | 21.33 ± 1.83 | 18.00 ± 1.83 | +3.33 |
| AIME-2024 / Qwen2.5-Math-7B-Instruct | 256 / 256 | 23.33 ± 0.00 | 18.00 ± 1.83 | +5.33 |

With weighted selection on MATH-500, CarBoN at 64 rollouts outperforms BoN at 256 for three of four models and trails by 0.12 percentage points for the fourth. It does not improve at every budget: Table 3 reports 57.16% versus 57.20% for Qwen2.5-1.5B-Instruct at $N=8$. Table 11 shows that CarBoN is slower at fixed budgets. In the 64-versus-256 comparison above, it is faster for three of four models, but Llama-3.2-1B-Instruct takes 34.47 seconds versus 30.30 seconds.

### Ablation Study

Table 6 reports weighted accuracy (%) on MATH-500. When only one parameter is enabled, it is refitted and the other stays at its baseline setting.

| Config | Llama-3.2-1B $N=64$ | Llama-3.2-1B $N=256$ | Qwen2.5-Math-1.5B $N=64$ | Qwen2.5-Math-1.5B $N=256$ |
|---|---:|---:|---:|---:|
| No calibration | 48.40 | 50.24 | 75.92 | 76.20 |
| Shift only | 48.96 | 50.60 | 76.64 | 76.84 |
| Temperature only | 49.08 | 50.36 | 76.04 | 76.08 |
| Joint calibration | 51.12 | 51.72 | 76.92 | 77.32 |

### Key Findings

- Joint calibration leads in all four settings shown. Changing only the temperature does not always help: at $N=256$, the math-specialized model reaches 76.08%, below the uncalibrated 76.20%. The joint gain should therefore not be attributed entirely to increased sampling diversity.
- Verifier enrichment in Figure 2 divides the calibration set's candidate correctness rate by the exploration pool's rate; the calibration gain $\tau$ in Table 5 divides the second-stage candidate correctness rate by the first-stage rate. Neither measures final-answer accuracy. For Llama-3.2-1B-Instruct at difficulty level 5, $\tau$ is 1.175.
- Appendix B.7 shuffles verifier scores within each problem; full shuffling brings enrichment close to 1. Table 12 reports a residual mean gain of +1.30 percentage points for Llama-3.2-1B-Instruct at $N=256$, down from +1.48 without shuffling. This does not imply that random feedback is generally useful.
- In Table 7, calibrated beam search on Llama-3.2-1B reaches 63.32% at a per-step budget of 32, above standard beam search's 62.16% at 64. The paired tests in Table 17 compare methods at fixed budgets and do not establish significance for this cross-budget pair.

## Highlights & Insights

- The theory separates informative scoring from successful transfer. The event $C_x$ of generating a correct trajectory must be more probable under the verifier-selected distribution $q_x$ than under the base distribution $p_0$. If the total variation distance between the calibrated distribution $p_c$ and $q_x$ is below that enrichment gap, Lemma 1 guarantees higher correctness under $p_c$. The verifier need not be perfect, but fitting error cannot consume the whole enrichment gap.
- Under independent sampling with fixed single-rollout correctness probabilities, Theorem 1 matches candidate coverage in a continuous budget by multiplying the remaining baseline budget by the ratio of the log base failure probability to the log calibrated failure probability. When both correctness probabilities are small, the second stage needs approximately $1/\tau$ of the remaining baseline budget. Integer budgets require rounding up, and sampling a correct candidate does not mean the verifier selects it.
- Reporting candidate correctness, final-answer accuracy, and latency separately helps distinguish gains from generation, selection, and resource allocation. When swapping verifiers, for example, tracking exploration enrichment and second-stage correctness separately can reveal when a high-scoring target fails to yield better new samples.

## Limitations & Future Work

- Per-problem calibration depends on the exploration samples, so the actual second-stage distribution changes with the exploration pool. The fixed-probability independent-sampling analysis is not an unconditional end-to-end guarantee, and the grouped estimates in Table 5 do not show that every problem benefits.
- Caching full-vocabulary logits and fitting online add overhead and a synchronization point between stages. Comparisons should separate wall-clock time, memory, and rollout budgets, and test whether fitting can be skipped when a candidate is already clearly ahead.
- Both benchmarks are mathematical, and AIME-2024 contains only 30 problems. Enrichment and final selection need fresh checks when the verifier, problem type, or acceptable answer representations change. The conflicting labels in cached Figure 4 are not used as evidence of effectiveness.

## Related Work & Insights

- **vs Self-Consistency**: self-consistency selects by agreement across trajectories; weighted CarBoN aggregates verifier scores for matching answers and changes how the second batch is generated before any aggregation.
- **vs step-wise verifier search**: standard beam search prunes candidates at each step, while particle filtering uses scores to decide resampling. Test-time calibration changes future token probabilities, so it can complement beam search rather than replace step-wise pruning.
- **vs confidence temperature scaling**: classical temperature scaling seeks agreement between confidence and empirical correctness. CarBoN instead fits the likelihood of high-scoring trajectories for each problem and evaluates reasoning accuracy and rollout coverage, not confidence calibration error.

## Rating

- Novelty: 4/5. It turns selection feedback into a generation signal for the same problem.
- Experimental Thoroughness: 4/5. Parameter ablations, verifier-score shuffling, and latency comparisons add depth, but the tasks are all mathematical.
- Writing Quality: 4/5. The main text separates candidate coverage from final accuracy; the cached appendix illustration is ambiguous.
- Value: 4/5. It offers a test-time strategy that systems with logit and verifier access can benchmark directly.
