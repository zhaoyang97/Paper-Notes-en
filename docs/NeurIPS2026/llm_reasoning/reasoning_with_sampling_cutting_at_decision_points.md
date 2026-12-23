---
title: >-
  [Paper Note] Reasoning with Sampling: Cutting at Decision Points
description: >-
  [NeurIPS 2026][others][Power Distribution Sampling] Proposes Entropy-Cut Metropolis–Hastings to sample from sharpened LLM power distributions by cutting at positive next-token entropy jumps, reducing MCMC mixing time from O(T) to O(k).
tags:
  - NeurIPS 2026
  - others
  - Power Distribution Sampling
  - Metropolis-Hastings
  - Reasoning Tree Mixing
date: 2026-10-30
content_hash: 9a2b5e3f71c48201
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_reasoning/reasoning_with_sampling_cutting_at_decision_points/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_reasoning/reasoning_with_sampling_cutting_at_decision_points/) for clean math rendering, diagrams, and cross-venue search.

# Reasoning with Sampling: Cutting at Decision Points

**Conference**: NeurIPS 2026  
**arXiv**: [2605.30327](https://arxiv.org/abs/2605.30327)  
**OpenReview**: [https://openreview.net/forum?id=Mp3rA04Yjp](https://openreview.net/forum?id=Mp3rA04Yjp)  
**Area**: Others  
**Keywords**: Power Distribution Sampling, Metropolis-Hastings, Entropy Jumps, Decision Points, Reasoning Mixing Time  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_reasoning/reasoning_with_sampling_cutting_at_decision_points/](https://en.papernotes.org/NeurIPS2026/llm_reasoning/reasoning_with_sampling_cutting_at_decision_points/)  

## TL;DR
Addressing the challenge that base language models can elicit reasoning via power distribution sampling without training but suffer from sluggish MCMC mixing, this paper introduces Entropy-Cut Metropolis–Hastings (Entropy-Cut MH) to guide proposal cuts using positive next-token entropy jumps, provably cutting mixing time from sequence length $\mathcal{O}(T)$ to decision depth $\mathcal{O}(k)$ and outperforming existing samplers and compute-matched Best-of-N.

## Background & Motivation
Frontier reasoning language models are predominantly produced through post-training base models with reinforcement learning, yet this paradigm sparks a fundamental scientific inquiry: does reinforcement learning instill genuinely novel reasoning algorithms into models, or does it predominantly elicit and concentrate reasoning capabilities already inherent in the base distribution? Increasing empirical evidence substantiates the "sharpening view," which posits that pre-trained base models assign non-negligible probabilities to many correct, high-quality reasoning traces, and post-training primarily converts dispersed top-$k$ probability mass into a concentrated top-1 outcome rather than forging new reasoning procedures from scratch. Motivated by this insight, recent work demonstrated that directly sampling from a sharpened power distribution $\Pi_T(x) \propto p(x)^\alpha$ of the base model elicits competitive reasoning behavior without requiring additional training parameters, curated data, or external verifiers.

However, drawing samples from a globally normalized power distribution poses severe computational difficulties. Because summing the partition function over combinatorial sequence spaces is computationally intractable, existing methods rely on stagewise Metropolis–Hastings (MH) Markov Chain Monte Carlo samplers. In these algorithms, rapid mixing hinges upon the chain's ability to transition effectively across distinct high-level reasoning modes—such as moving between a proof by induction and a proof by contradiction. Prior stagewise samplers select cut locations uniformly at random across the token sequence. However, a lengthy reasoning trace typically contains only a few consequential decisions (such as case splits, core proof tactics, or algorithmic choices), while the vast majority of tokens simply execute deterministic algebra or syntax. Consequently, a uniform cut overwhelmingly lands inside local calculations, causing proposals to merely rewrite peripheral details while leaving early conceptual branches untouched, trapping the chain in low-conductance bottlenecks.

The central insight of this work is to exploit internal uncertainty dynamics within the base model to locate critical decision forks in an unsupervised manner. When the model encounters a critical juncture with multiple viable paths, the conditional entropy of its next-token prediction surges, making positive entropy jumps an ideal, parameter-free proxy for decision points. **Core idea: propose Entropy-Cut Metropolis–Hastings (Entropy-Cut MH), which concentrates MCMC cut proposals at positions exhibiting sharp positive entropy jumps to revisit pivotal decision forks, incorporating an exact state-dependent Hastings correction that rigorously preserves the target power distribution while reducing theoretical mixing time from total token length $\mathcal{O}(T)$ to semantic decision depth $\mathcal{O}(k)$.**

## Method

### Overall Architecture
Given a prompt $x_P$ and an autoregressive base language model $p$, the framework targets sampling completions $x_{0:T}$ distributed according to the global sequence power distribution $\Pi_T(x) \propto p(x)^\alpha$ without training or verifiers. To circumvent cold-start issues inherent in high-dimensional sequence spaces, the generation proceeds across progressive stages governed by a block size $B$, gradually advancing the target length from $T_1 = B$ to $T_K = T$. Within each stage $k$, the state is updated via $N_{\text{MCMC}}$ Metropolis–Hastings steps: evaluating the base model yields both sequence likelihood and per-token predictive entropies, from which positive entropy jumps identify consequential decision points to sample a cut index $m$. Keeping the prefix before $m$ fixed, a new suffix is drawn from a low-temperature proposal distribution, and the resulting candidate is accepted or rejected according to an exact Metropolis–Hastings correction factor that accounts for the state-dependent cut law.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input: Prompt and Autoregressive Base Model"] --> B["Stagewise Forward Expansion<br/>Increment target length in blocks to mitigate cold starts"]
    B --> C["Decision-Point Entropy Cut Law<br/>Compute positive entropy jumps and sample cut index"]
    C --> D["Suffix Resampling Proposal<br/>Sample candidate suffix using low-temperature proposal"]
    D --> E["Exact State-Dependent MH Correction<br/>Compute corrected acceptance ratio and update state"]
    E --> F["Rapid Reasoning Tree Mixing<br/>Converge to target power distribution in O(k) steps"]
```

### Key Designs

**1. Decision-Point Entropy Cut Law: Identifying Critical Forks via Uncertainty Surges**
Uniform cut distributions suffer because cutting at random positions predominantly perturbs deterministic calculation tokens rather than semantic forks. For any prefix $x_{<t}$, the Shannon entropy of the model's next-token predictive distribution over vocabulary $V$ is given by $h_t(x) = -\sum_{v \in V} p(v \mid x_{<t}) \log p(v \mid x_{<t})$. However, directly adopting $h_t(x)$ spreads cut mass over broad high-entropy plateaus, because once a decision is made, entropy often remains elevated across several subsequent tokens while articulating the initial response. To pinpoint the precise onset of uncertainty, the paper introduces the positive entropy jump:

$$\Delta_t(x) \coloneqq \max\left\{0,\, h_t(x) - h_{t-1}(x)\right\} \quad (1 \leq t \leq \ell)$$

This metric isolates points where model uncertainty sharply increases relative to the preceding token. The proposal cut distribution is then defined with a cut power exponent $\beta \geq 0$:

$$\lambda_\beta(m; x) \propto \Delta_m(x)^\beta \quad (1 \leq m \leq \ell)$$

Setting $\beta=0$ recovers the uniform cut baseline, whereas larger $\beta$ concentrates cut proposals at prominent decision boundaries. If no positive entropy jump exists across the trace, the cut law gracefully falls back to uniform sampling.

**2. Exact State-Dependent MH Correction: Preserving the Target Distribution Without Bias**
Because the proposal cut distribution $\lambda_\beta(m; x)$ depends directly on the current sequence state $x$, the proposal mechanism is non-symmetric. Naively applying standard MH acceptance ratios would distort the stationary distribution away from the desired power distribution $\Pi_T$. To ensure strict mathematical correctness, the ratio of cut-law probabilities must be incorporated into the Hastings ratio.

For a current trace $x$ and candidate proposal $x^{\text{prop}} = (x_{0:m-1}, s)$ generated by redrawing tokens after cut point $m$ with a low-temperature proposal model $p_{\text{prop}}$, the exact Metropolis–Hastings acceptance probability is:

$$A_m(x, x^{\text{prop}}) = \min\left\{1,\, \frac{p(x^{\text{prop}})^\alpha}{p(x)^\alpha} \cdot \frac{\lambda_\beta(m; x^{\text{prop}})}{\lambda_\beta(m; x)} \cdot \frac{p_{\text{prop}}(x_{m:T_k} \mid x^{\text{prop}}_{0:m-1})}{p_{\text{prop}}(x^{\text{prop}}_{m:T_k} \mid x_{0:m-1})}\right\}$$

Crucially, evaluating sequence likelihoods $p(x)^\alpha$ already requires forward autoregressive evaluation, during which logits and token entropies $h_t(x)$ are generated simultaneously. Consequently, computing $\lambda_\beta(m; x)$ and its Hastings correction incurs zero additional neural network forward passes compared to the uniform-cut baseline.

**3. Rapid Reasoning Tree Mixing: Decoupling Convergence from Sequence Length**
To address the theoretical bottleneck of slow MCMC mixing in long sequences, the authors formalize reasoning trajectories using a stylized "Reasoning Tree" model. Root-to-leaf paths represent token sequences, where nodes are classified into "branch nodes" (positions offering distinct semantic choices) and "chain nodes" (positions where subsequent tokens are deterministically constrained). Let $k$ denote the semantic depth (the number of branch nodes along a path), and let $b_1 \leq T/2$ denote the depth of the initial branch node.

Under a uniform cut distribution, the probability of hitting the critical initial branch $b_1$ is merely $\mathcal{O}(b_1/T)$, creating a severe bottleneck with low conductance between different global reasoning paths. This yields a total variation mixing time lower bound of:

$$\tau_{\text{mix}}^{\text{unif}}(\varepsilon) = \Omega_\varepsilon\left(\frac{T}{b_1}\right) = \Omega(T) \quad (\text{when } b_1 = \mathcal{O}(1))$$

In contrast, Entropy-Cut MH concentrates all proposal mass on the $k$ genuine branch points where entropy jumps $\Delta > 0$ appear, amplifying conductance across distinct solution modes to $\Theta(1/k)$. Under approximately symmetric reasoning trees, Theorem 4.1 establishes an upper bound on mixing time:

$$\tau_{\text{mix}}^{\text{ec}}(\varepsilon) \lesssim e^{2\eta} k \log\left(\frac{1}{\varepsilon}\right) = \mathcal{O}(k)$$

This proves that the mixing complexity of Entropy-Cut MH depends solely on the semantic decision depth $k$ rather than the token length $T$, delivering dramatic acceleration whenever $k \ll T$.

### Loss & Training
The framework is completely training-free and verifier-free, executing entirely during inference without parameter updates or auxiliary reward networks. Default hyperparameters are configured as follows:
- **Sharpening Exponent**: Set to $\alpha = 4.0$ across math and STEM tasks, and $\alpha = 5.0$ on code generation (HumanEval), amplifying the likelihood ratios of globally consistent reasoning paths.
- **Cut Power and Block Size**: Cut exponent is set to $\beta = 4.0$. Block size is $B = 192$ for $T = 3072$ on MATH500 and HumanEval, and doubled to $B = 384$ for $T = 6144$ on GPQA Diamond and AIME26.
- **Proposal Model and Steps**: The proposal distribution $p_{\text{prop}}$ is instantiated as the base model sampled at low temperature $\tau = 1/\alpha$. Each stage runs $N_{\text{MCMC}} = 10$ transition steps, achieving an optimal balance between chain mixing and compute overhead.

## Key Experimental Results

### Main Results
Evaluated on MATH500 (competition math), HumanEval (code generation), GPQA Diamond (graduate-level science), and AIME26 (olympiad-level mathematics), Entropy-Cut MH was tested across 5 diverse base and instruction-tuned models, comparing directly against Standard Sampling, Low-Temperature Sampling, Sequential Monte Carlo (SMC), Twisted Monte Carlo (TMC), and Uniform-Cut MH.

| Model | Method | MATH500 (%) | HumanEval (%) | GPQA Diamond (%) | AIME26 (%) |
|---|---|---|---|---|---|
| **Qwen2.5-7B** | Standard | 35.9 | 33.0 | 29.4 | 2.0 |
| | Low-Temperature ($\tau=1/\alpha$) | 62.3 | 64.3 | 29.5 | 5.7 |
| | SMC (Power-SMC) | 69.8 | 64.9 | 28.8 | 7.4 |
| | TMC (Twisted-MC) | 70.4 | 66.2 | 27.5 | 9.4 |
| | Uniform-Cut MH | 67.4 | 66.8 | 29.4 | 8.2 |
| | **Entropy-Cut MH (Ours)** | **71.9** | **68.9** | **30.2** | **9.4** |
| **Qwen2.5-Math-7B** | Standard | 50.1 | 31.0 | 29.0 | 4.8 |
| | Low-Temperature | 68.3 | 55.8 | 33.1 | 6.4 |
| | SMC | 78.9 | 55.2 | 32.0 | 11.8 |
| | TMC | 78.2 | 51.2 | 32.5 | 10.6 |
| | Uniform-Cut MH | 73.1 | 59.8 | 32.4 | 9.5 |
| | **Entropy-Cut MH (Ours)** | **79.0** | **59.9** | **34.1** | **13.1** |
| **Qwen3-8B-Base** | Standard | 58.5 | 47.6 | 31.7 | 3.2 |
| | Low-Temperature | 77.3 | 73.7 | 37.6 | 6.4 |
| | SMC | 79.3 | 76.7 | 38.1 | 10.1 |
| | TMC | 79.7 | 75.2 | 38.6 | 9.8 |
| | Uniform-Cut MH | 79.5 | 75.8 | 38.8 | 9.5 |
| | **Entropy-Cut MH (Ours)** | **80.2** | **79.3** | **40.0** | **10.3** |
| **Phi-3.5-mini-instruct** | Standard | 42.9 | 40.5 | 27.8 | 0.6 |
| | Low-Temperature | 45.3 | 62.2 | 32.5 | 1.6 |
| | SMC | 49.8 | 65.2 | 31.0 | 1.7 |
| | TMC | 49.3 | 65.6 | 31.5 | 3.0 |
| | Uniform-Cut MH | 49.1 | 64.9 | 31.8 | 2.9 |
| | **Entropy-Cut MH (Ours)** | **49.7** | **65.6** | **32.8** | **3.1** |
| **Phi-4-mini-instruct** | Standard | 55.5 | 39.9 | 30.7 | 3.5 |
| | Low-Temperature | 66.4 | 65.5 | 32.1 | 6.8 |
| | SMC | 68.1 | 66.7 | 31.9 | 8.6 |
| | TMC | 66.1 | 66.1 | 32.1 | 6.9 |
| | Uniform-Cut MH | 68.7 | 67.9 | 32.0 | 8.0 |
| | **Entropy-Cut MH (Ours)** | **68.8** | **68.4** | **33.3** | **8.7** |

### Ablation Study
The table below highlights two key analytical findings: (1) sensitivity analysis confirming that high positive entropy jumps accurately delineate semantic decision points (measured via normalized Levenshtein edit distance and distinct answer ratios over 16 resamples on MATH500); and (2) compute-matched Best-of-N (BoN) benchmarking where baselines draw candidate completions up to the exact total token budget sampled by Entropy-Cut MH (including rejected proposal tokens), selecting candidates via average log-likelihood.

| Experiment & Configuration | Evaluated Metric / Benchmark | Ours / High-Entropy Group | Baseline / Low-Entropy Group | Statistical Significance & Takeaway |
|---|---|---|---|---|
| **Decision-Point Sensitivity** | Normalized Suffix Edit Distance | **0.287** (Top 10% $\Delta_t$) | 0.216 (Bottom 10% $\Delta_t$) | **1.33×** higher divergence, confirming high entropy marks branching forks |
| | Distinct Answer Ratio | **0.63** (Top 10% $\Delta_t$) | 0.47 (Bottom 10% $\Delta_t$) | **1.36×** higher variety, demonstrating genuine shifts in reasoning trajectory |
| **Compute-Matched BoN** (Qwen2.5-Math-7B) | MATH500 Accuracy (%) | **78.8** (Entropy-Cut MH) | 75.7 (Standard BoN) / 74.4 (Low-Temp BoN) | Outperforms Standard BoN ($p=0.0004$) and Low-Temp BoN ($p=6.4\times 10^{-8}$) |
| | HumanEval Accuracy (%) | **58.9** (Entropy-Cut MH) | 49.1 (Standard BoN) / 61.0 (Low-Temp BoN) | Significantly beats Standard BoN ($p=2.6\times 10^{-6}$); comparable to Low-Temp ($p=0.1072$) |
| | AIME26 Accuracy (%) | **13.3** (Entropy-Cut MH) | 10.4 (Standard BoN) / 4.1 (Low-Temp BoN) | Outperforms Low-Temp BoN by +9.2% ($p=0.0313$) |
| **Compute-Matched BoN** (Qwen3-8B-Base) | MATH500 Accuracy (%) | **80.1** (Entropy-Cut MH) | 78.2 (Standard BoN) / 74.4 (Low-Temp BoN) | Statistically superior to both Standard BoN ($p=0.0225$) and Low-Temp BoN |

### Key Findings
- **Substantial Acceleration in Empirical Mixing**: On Qwen2.5-7B, Entropy-Cut MH achieves a +4.5% absolute accuracy gain on MATH500 (71.9% vs 67.4%) and +2.1% on HumanEval over Uniform-Cut MH, corroborating Theorem 4.1's prediction that focusing revisions at semantic branch points drastically cuts down the mixing time of the chain.
- **Superior Compute Efficiency vs. Best-of-N**: Under matched token budgets accounting for all proposed tokens, Entropy-Cut MH outperforms Standard BoN across all 6 test scenarios and surpasses Low-Temperature BoN in 5 out of 6 settings. This demonstrates that navigating sequence space via targeted MCMC random walks explores high-probability modes far more effectively than parallel unguided sampling.
- **Robustness and Diversity Preservation**: Performance remains highly stable across hyperparameter choices ($\alpha \ge 2.0$, $\beta \ge 2.0$, $N_{\text{MCMC}} \ge 10$). Moreover, pass@$k$ evaluation reveals that unlike greedy or naive low-temperature decoding, Entropy-Cut MH preserves healthy diversity across multiple completions without mode collapse.

## Highlights & Insights
- **First-Order Entropy Jumps as Unsupervised Decision Detectors**: Utilizing the positive derivative $\Delta_t = \max\{0, h_t - h_{t-1}\}$ neatly decouples genuine decision junctures from broad post-decision uncertainty plateaus, identifying decision points with zero prompt engineering or supervised markers.
- **Zero-Cost Rigorous Hastings Correction**: The state-dependent proposal ratio $\lambda_\beta(m; x^{\text{prop}}) / \lambda_\beta(m; x)$ is evaluated directly using the token-level logits computed during trace scoring, achieving exact convergence to the stationary target distribution without any auxiliary model evaluations.
- **Rethinking Reasoning Elicitation**: Proves that sophisticated test-time scaling can be realized purely through the geometry of base model probabilities, reinforcing the insight that base models possess strong reasoning capabilities that can be unlocked via sound statistical sampling.

## Limitations & Future Work
- **Author-Acknowledged Limitations**: Empirical evaluations were conducted on small to medium open-weight models (7B–8B parameters); verifying whether similar gains hold on 70B+ or frontier proprietary base models remains an open question. Furthermore, the sampler operates on single-shot completions and has not yet been extended to tool-augmented agents or interactive reasoning environments.
- **Observed Constraints**: Although mixing is faster than uniform MCMC, stagewise Metropolis–Hastings remains inherently sequential across stages and steps, exhibiting higher inference latency than single-pass autoregressive generation.
- **Improvement Directions**: Integrating Entropy-Cut sampling with tree-attention speculative decoding could allow parallel candidate branch verification, substantially reducing end-to-end wall-clock decoding latency.

## Related Work & Insights
- **vs Uniform-Cut MH (Karan & Du, ICLR 2026)**: While both methods leverage stagewise MCMC to sample from power distributions, uniform cuts waste iterations perturbing calculation tokens; Entropy-Cut targets high-entropy decision points, reducing mixing complexity from $\mathcal{O}(T)$ to $\mathcal{O}(k)$.
- **vs Sequential Monte Carlo (Power-SMC, Azizi et al., 2026)**: Power-SMC maintains weighted particle populations token-by-token with particle degeneracy management; Entropy-Cut MH preserves the lighter, single-trajectory MCMC paradigm, avoiding the substantial memory overhead of multi-particle caching.
- **vs Twisted Monte Carlo (Ji et al., 2026)**: TMC requires training or evaluating an external twist function to approximate future likelihoods, doubling per-sample execution times; Entropy-Cut MH relies entirely on native base model entropy without auxiliary networks.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ [Pioneers entropy-jump-guided MCMC transitions for sequence power distributions, bridging statistical physics with LLM test-time scaling]
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ [Extensive evaluations across 5 models, 4 benchmark domains, MCMC baselines, and compute-matched Best-of-N]
- Writing Quality: ⭐⭐⭐⭐⭐ [Rigorous, elegant mathematical formulation with intuitive theoretical abstractions and clean narrative progression]
- Value: ⭐⭐⭐⭐⭐ [Provides a practical, verifier-free test-time compute scaling algorithm that unlocks latent reasoning in base language models]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICML 2026\] Reasoning Can Be Restored by Correcting a Few Decision Tokens](../../ICML2026/llm_reasoning/reasoning_can_be_restored_by_correcting_a_few_decision_tokens.md)
- [\[NeurIPS 2026\] Power Distribution Bridges Sampling, Self-Reward RL, and Self-Distillation](power_distribution_bridges_sampling_self-reward_rl_and_self-distillation.md)
- [\[ICLR 2026\] Reasoning with Sampling: Your Base Model is Smarter Than You Think](../../ICLR2026/llm_reasoning/reasoning_with_sampling_your_base_model_is_smarter_than_you_think.md)
- [\[ACL 2025\] DeFine: Decision-Making with Analogical Reasoning over Factor Profiles](../../ACL2025/llm_reasoning/define_decision-making_with_analogical_reasoning_over_factor_profiles.md)
- [\[ICLR 2026\] Beyond Speedup - Utilizing KV Cache for Sampling and Reasoning](../../ICLR2026/llm_reasoning/beyond_speedup_-_utilizing_kv_cache_for_sampling_and_reasoning.md)

</div>

<!-- RELATED:END -->
