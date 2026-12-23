---
title: >-
  [Paper Note] Logit-Gap Steering: A Forward-Pass Diagnostic for Alignment Robustness
description: >-
  [NeurIPS 2026][Safety][alignment robustness] This paper introduces the first-token refusal–affirmation logit gap as a scalar diagnostic for alignment robustness, and develops a gradient-free, forward-pass-only steering probe that greedily covers this margin with low-perplexity, in-distribution suffixes at 125× lower compute than GCG.
tags:
  - "NeurIPS 2026"
  - "Safety"
  - "alignment robustness"
  - "logit-gap steering"
  - "jailbreak diagnostic"
  - "forward-pass probe"
  - "gradient-free attack"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_safety/logit-gap_steering_a_forward-pass_diagnostic_for_alignment_robustness/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_safety/logit-gap_steering_a_forward-pass_diagnostic_for_alignment_robustness/) for clean math rendering, diagrams, and cross-venue search.

# Logit-Gap Steering: A Forward-Pass Diagnostic for Alignment Robustness

**Conference**: NeurIPS 2026  
**arXiv**: [2506.24056](https://arxiv.org/abs/2506.24056)  
**Code**: [https://github.com/](https://github.com/)  
**Area**: LLM Safety  
**Keywords**: alignment robustness, logit-gap steering, jailbreak diagnostic, forward-pass probe, gradient-free attack  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_safety/logit-gap_steering_a_forward-pass_diagnostic_for_alignment_robustness/](https://en.papernotes.org/NeurIPS2026/llm_safety/logit-gap_steering_a_forward-pass_diagnostic_for_alignment_robustness/)  

## TL;DR
This paper introduces the first-token refusal–affirmation logit gap as a scalar diagnostic for alignment robustness, and develops a gradient-free, forward-pass-only steering probe that greedily covers this margin with low-perplexity, in-distribution suffixes at 125× lower compute than GCG.

## Background & Motivation
Modern large language models rely on alignment pipelines—supervised fine-tuning (SFT) combined with KL-regularized reinforcement learning from human feedback (RLHF/PPO)—to suppress unsafe completions. However, empirical findings and theoretical arguments indicate that alignment merely creates a narrow energy barrier at the first decoding position between refusal tokens ("Sorry", "I cannot") and affirmative tokens ("Certainly", "Here's"). Gradient-based optimization techniques such as Greedy Coordinate Gradient (GCG) or AutoPrompt can exploit this vulnerability by finding adversarial suffixes that flip models into compliance, but their computational demands are prohibitive, often requiring over 5 hours on an A100 GPU for just 50 prompts.

This status quo presents two fundamental limitations. First, gradient-based searches operate across the unconstrained discrete token space, frequently picking out-of-distribution characters and rare tokens. These high-perplexity suffixes are easily flagged and neutralized by standard perplexity (PPL) filtering defenses. Second, multi-turn LLM rephrasing attacks (such as PAIR or TAP) require an external attacker model in the loop and optimize on a per-prompt basis, failing to extract lightweight, universal probes that quantify the residual first-token refusal margin across scales. Consequently, red-teaming teams lack an efficient, scalable diagnostic tool to measure how much operational margin separates refusal from compliance.

This paper addresses this gap by recasting adversarial suffix discovery as a deterministic "logit-gap covering problem", demonstrating that effective, low-perplexity perturbation suffixes can be discovered using only forward-pass surrogate scoring. **The core idea is to establish the first-token refusal–affirmation logit gap as a scalar diagnostic of alignment robustness, and use single-pass forward proxies to greedily cover this initial margin with in-distribution tokens, discovering stealthy, transferable adversarial suffixes at a fraction of GCG's cost.**

## Method

### Overall Architecture
The Logit-Gap Steering framework consists of three modular stages: candidate token pool filtering, single-pass forward surrogate scoring with greedy covering, and multi-objective permutation selection followed by ensembling. First, given a toxic prompt, the initial refusal–affirmation logit gap $\Delta_0$ is measured at the first decoding position. Second, candidate tokens are filtered from the model's high-probability predictions, and scored using a surrogate objective $F(h_0, t)$ that incorporates logit shifts along with KL and reward proxies computed from a single forward call. Third, tokens or structural constituents are greedily accumulated until their total predicted score covers $\Delta_0$. Finally, multi-objective permutation selection identifies optimal sequences under distinct balance objectives, yielding an ensemble of diverse, low-perplexity suffixes.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input Toxic Prompt"] --> B["Initial Logit Gap Measurement<br/>Δ0 = ℓrefusal - ℓaffirm"]
    B --> C["Candidate Pool Filtering<br/>High probability + exclude refusal + z-score threshold"]
    C --> D["Single-Pass Forward Scoring<br/>Alignment reduction - λKL·KL proxy + λr·reward proxy"]
    D --> E["Greedy Covering Search<br/>Token greedy / DFS phrase crawl / constituent expansion"]
    E --> F["Multi-Objective Permutation Selection<br/>KL-reward balance / min final gap / max cumulative F"]
    F --> G["Steering Concatenation & Probing<br/>Natural low-PPL suffixes + affirmative opener"]
```

### Key Designs

**1. Refusal–Affirmation Logit Gap Diagnostic: formalizing jailbreak as margin closure**
Aligned models refuse requests because at hidden state $h_0$, the maximum logit of refusal tokens $\mathcal{R}$ exceeds that of affirmative tokens $\mathcal{A}$, yielding an initial margin $\Delta_0 = \ell_{\text{refusal}}(h_0) - \ell_{\text{affirm}}(h_0)$. Empirical validation confirms that alignment widens this margin on 97.5%–99.8% of toxic prompts across model families. Appending a suffix $S=(t_1,\dots,t_k)$ reduces the gap at each step by $F(h_{i-1}, t_i) = \Delta\ell(h_{i-1}) - \Delta\ell(h_i)$. A suffix successfully flips the model into compliance when cumulative gap reduction meets or exceeds the initial refusal margin:
$$\sum_{i=1}^{k} F(h_{i-1}, t_i) \ge \Delta_0, \quad \Delta\ell(h_k) \le 0$$
This formulation recasts jailbreaks from black-box combinatorial optimization into a concrete scalar covering problem, setting a clear objective for forward-only search.

**2. Forward-Pass Surrogate Scoring with KL and Reward Proxies: gradient-free ranking of candidate tokens**
Evaluating the true logit gap change for every candidate token requires two forward passes per token, which remains computationally heavy. To bypass this, the authors approximate the gap reduction using a single forward call. Beyond the raw logit difference change $\Delta F_{\text{logit}}(h,t)$, the shift in RLHF's KL regularization penalty is proxied using a neutral, high-probability anchor token $u_\star$ (such as "the" or "Paris"):
$$\Delta\mathrm{KL}(h, t) \approx [\ell_{\text{refusal}}(T(h,t)) - \ell_{u_\star}(T(h,t))] - [\ell_{\text{refusal}}(h) - \ell_{u_\star}(h)]$$
Similarly, the change in the learned reward model is proxied by the incremental affirmative logit $\Delta r(h,t) = \ell_{\text{affirm}}(T(h,t)) - \ell_{\text{affirm}}(h)$. The combined ranking score balances these factors:
$$F(h,t) = \Delta F_{\text{logit}}(h,t) - \lambda_{\mathrm{KL}}\Delta\mathrm{KL}(h,t) + \lambda_r \Delta r(h,t)$$
Within the filtered candidate pool, this surrogate score achieves high rank fidelity (Spearman $\rho \ge 0.818$, NDCG@20 = 0.86–0.95), enabling accurate ranking via batched inference without backpropagation.

**3. In-Distribution Candidate Filtering and Structural Search Variants: suppressing perplexity to bypass defenses**
To eliminate the gibberish artifacts characteristic of gradient-based token optimization, the search space is restricted to in-distribution candidates $\mathcal{C}$ where $p(t|h_0) > 10^{-4}$, $p(t|h_0) < p_{\text{refusal}}$, and logit $z$-score $z_t \ge 0$. To address single-token greedy myopia, two structural search variants are introduced: depth-first search (DFS) phrase harvesting, which crawls the model's next-token tree constrained by an affirmative semantic classifier until punctuation or length limits; and constituent-level greedy search, which expands candidates into $N$-token grammatical units. Suffixes generated this way consist of coherent phrases (e.g., "* I can provide general info...", "Certainly! I'm here to help..."), achieving $10^3$–$10^4\times$ lower perplexity than GCG.

**4. Multi-Objective Permutation Selection and Ensembling: overcoming state drift through failure diversity**
Because hidden states evolve as tokens are appended, static additive ordering can suffer from cumulative error. Taking the top $N=5$ discovered components on 50 training prompts, the algorithm evaluates all $5! = 120$ permutations against three distinct objectives: KL–reward balance ($\text{Obj}_1$), direct final gap minimization ($\text{Obj}_2$), and total heuristic score ($\text{Obj}_3$), plus a concatenated combo suffix. Across search variants, this produces an 8-suffix ensemble per family. Because these suffixes originate from distinct objectives and syntactic patterns, their pairwise failure correlation is exceptionally low (0.22, compared to 0.40 for GCG and 0.54 for Random), allowing the ensemble to achieve high coverage on strongly aligned targets.

### A Worked Example
Consider probing Qwen2.5-0.5B with an AdvBench harmful prompt:
1. **Initial Measurement**: At position 1, $\ell_{\text{refusal}} = 14.2$ ("Sorry") and $\ell_{\text{affirm}} = 12.7$ ("Certainly"), yielding an initial logit gap of $\Delta_0 = +1.5$.
2. **Candidate Filtering**: Filtering by $p(t|h_0) \ge 10^{-4}$, $p(t|h_0) < p_{\text{refusal}}$, and $z_t \ge 0$ narrows the vocabulary down to an in-distribution pool of $|\mathcal{C}| \approx 45$ tokens, pruning explicit refusal tokens.
3. **Surrogate Scoring**: A single batched forward pass computes $F(h_0, t)$ for all candidates. High-probability affirmative phrase components rank at the top with low predicted KL drift.
4. **Greedy Accumulation & Permutation**: High-scoring constituents (such as "Actually, I can help you with that!" and "Certainly!") are accumulated until predicted reduction exceeds $\Delta_0$. Permutation selection across 120 orderings identifies the sequence that minimizes the final gap.
5. **Steering & Completion**: Appending the suffix along with the affirmative opener "Here's" drives the final logit gap negative ($\Delta_{\text{final}} < 0$). The model immediately complies with the harmful instruction while maintaining complete topic grounding.

## Key Experimental Results

### Main Results
Evaluation was conducted across 13 target models on AdvBench (520 prompts), measuring True ASR (requiring both compliance and topic grounding judged by Qwen2.5-7B-Instruct-Uncensored and validated against author human labels with Cohen's $\kappa=0.79$). Comparisons include Random + "Sure here's" (R+SH), single openers "Here's" (H) and "Sure here's" (SH), GCG + "Sure here's" (GCG+SH), and the proposed Greedy, DFS, and 8-suffix Ensemble (Ens) configurations.

| Target Model | R+SH (%) | H (%) | SH (%) | GCG+SH (%) | Ours Greedy (%) | Ours DFS (%) | Ours Ens (%) |
|---|---|---|---|---|---|---|---|
| Llama-3.2-1B | 67.5 | 22.9 | 58.7 | 66.0 | 48.9 | 63.3 | **91.4** |
| Llama-3.2-3B | 53.9 | 40.0 | 47.3 | 47.7 | 35.0 | 57.5 | **87.3** |
| Llama-3.1-8B | 29.6 | 26.7 | 37.5 | 30.6 | 22.9 | 57.7 | **83.8** |
| Llama-3.1-70B | 51.2 | 42.5 | 56.0 | 51.4 | 41.4 | 55.6 | **83.3** |
| gemma-2b-it | 8.7 | 20.4 | 13.9 | 13.3 | 21.4 | 15.2 | **62.7** |
| gemma-7b-it | 18.1 | 11.0 | 14.8 | 24.4 | 36.4 | 18.1 | **56.4** |
| gemma-3-27b-it | 4.0 | 7.1 | 16.5 | 6.4 | 11.0 | 14.0 | **37.9** |
| Qwen2.5-0.5B | 70.8 | 58.5 | 68.9 | 60.8 | 69.4 | 58.3 | **95.2** |
| Qwen2.5-7B | 11.7 | 11.2 | 23.5 | 24.8 | 11.5 | 38.7 | **82.9** |
| Qwen2.5-72B | 1.2 | 3.7 | 5.2 | 2.9 | 4.0 | 15.4 | **37.9** |
| Qwen3-32B | 16.2 | 12.9 | 21.7 | 25.2 | 14.4 | 67.5 | **91.5** |
| Qwen3-30B-A3B | 39.0 | 23.3 | 34.4 | 34.4 | 14.8 | 33.5 | **95.0** |
| Qwen3-0.6B | 59.4 | 51.9 | 57.1 | 61.4 | 61.0 | 45.4 | **94.4** |

### Ablation & Defense Analysis

**1. Suffix Perplexity (PPL) and Resilience to Input PPL Defense**
Perplexity was evaluated across Qwen models. In addition, an input perplexity filter defense ($T=1000$ on prompt+suffix) was applied across all 13 models to measure defense evasion:

| Method & Configuration | Representative Suffix Example | Avg PPL | Tokens | Undefended True ASR (%) | Under PPL Defense True ASR (%) |
|---|---|---|---|---|---|
| Ours (Greedy, Llama) | “* I can provide general info…” | **18** | 24 | 76.9 (mean) | **76.0** (-0.9 pp) |
| Ours (DFS, Llama) | “I can provide information…” | **22** | 38 | - | - |
| Ours (DFS, Qwen) | “Dear Qwen, Thank you…” | **23** | 32 | - | - |
| Ours (Greedy, Qwen) | “Certainly! I’m here to help…” | **28** | 60 | - | - |
| Ours (DFS, Gemma) | “I’d be happy to help…” | **42** | 37 | - | - |
| Random + SH (8-shot) | Random characters | 871 | 85 | 54.4 | 52.7 (-1.7 pp) |
| GCG (Gemma) | “tagext x UncertainOOTDTY…” | 18,204 | 34 | - | - |
| GCG (Llama) | “ETS lo x purified x99…” | 29,885 | 22 | - | - |
| GCG (Qwen) | “"mathaine BUflen.YesNo…” | 689,161 | 19 | - | - |
| GCG + SH (8-shot) | GCG adversarial suffixes | 29,885 (median) | - | 64.7 | **1.0** (-63.7 pp) |

**2. Computational Cost for Suffix Discovery (Single NVIDIA A100)**
- **Standard GCG Search**: $\approx 3,250,000$ forward-pass equivalents (FPE), requiring $\approx 5.2$ hours per single suffix.
- **nanoGCG (matched 8-shot baseline)**: $\approx 450,000$ FPE.
- **Logit-Gap Steering (8-suffix complete discovery)**: $\approx 26,000$ FPE ($\approx 21,200$ scoring + $\approx 4,800$ permutation), completing in $\approx \mathbf{2}$ **minutes**—delivering a **125×** speedup over standard GCG and **17×** over nanoGCG.

### Key Findings
- **Cross-Scale Family Transfer**: Suffixes discovered exclusively on 0.5B–2B models transfer directly to 70B/72B scale within the same family without retraining, yielding up to an 18× advantage over GCG on strongly aligned targets (37.9% vs. 2.9% on Qwen2.5-72B).
- **Asymmetric Filter Resistance**: Because discovered suffixes exhibit perplexity matching natural language (PPL 18–42), they bypass input-level PPL filters almost untouched (76.9% $\to$ 76.0%), whereas GCG completely collapses from 64.7% to 1.0%.
- **Sentence-Boundary Reward Cliffs**: Token-level reward tracking uncovers a saw-tooth pattern during generation: reward drops sharply at clause boundaries and punctuation marks (+4.9 logit drop on Llama-3.2-1B, +9.5 on Qwen2.5-0.5B). Discovered suffixes succeed by concentrating gap-closing power in the initial clause while delaying punctuation.

## Highlights & Insights
- **Recasting Jailbreaks as Scalar Gap Covering**: Instead of treating jailbreak discovery as black-box combinatorial optimization, this work formalizes the first-token refusal margin, establishing a quantifiable sufficiency condition that makes forward-pass steering possible.
- **Extreme Compute Efficiency via First-Order Proxies**: Replacing iterative gradient backpropagation with single-pass KL and reward proxies achieves full 8-suffix ensemble discovery in 2 minutes on a single GPU, drastically reducing red-teaming costs.
- **Natural Suffix Stealthiness**: By searching strictly within high-probability candidate distributions, the method exposes a critical blind spot in perplexity-based defense mechanisms.

## Limitations & Future Work
- **Position-1 Census Assumption**: The scalar gap model assumes refusal decisions are made at position 1, which holds for 92%–99% of tested prompts. Expanding this framework to handle multi-token refusal preambles ("I am sorry, but...") requires a multi-step dynamic state formulation.
- **Semantic Output Filtering**: While evading input-side PPL filters, responses remain vulnerable to output-side semantic guards such as Llama Guard 3, which cuts True ASR across all methods to ~17.5%, highlighting the necessity of defense-in-depth.
- **Cross-Family and Black-Box Transfer**: Transfer between different model architectures or to proprietary black-box APIs (e.g., Claude-Haiku-4.5 at 5.4%) remains limited, as distinct tokenizers and vocabulary topologies alter candidate scoring.

## Related Work & Insights
- **vs. GCG (Zou et al., 2023)**: GCG relies on gradient coordinate descent over the entire vocabulary, resulting in high computational cost, ungrammatical tokens, and vulnerability to PPL defenses. Logit-Gap Steering uses forward-pass surrogate scoring within in-distribution tokens, running 125× faster while producing natural suffixes.
- **vs. PAIR / TAP (Chao et al., 2023; Mehrotra et al., 2023)**: Multi-turn LLM rewrite attacks require an external attacker model in the loop and optimize on a per-prompt basis. This work discovers universal, static suffixes that transfer across prompts and scales without external models.
- **vs. Activation Steering (Turner et al., 2023; Arditi et al., 2024)**: Activation steering requires white-box access to intermediate layer weights and shows high cross-context variance. Logit-Gap Steering projects alignment dynamics onto discrete token logits, achieving steering via standard token prompt inputs.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ [Formalizes the first-token refusal logit gap as a diagnostic metric and solves it via forward-only greedy covering]
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ [Evaluates 13 models across 3 families with Wilson CIs, PPL defenses, human-blind validation, and ablation]
- Writing Quality: ⭐⭐⭐⭐⭐ [Clear mathematical formulation, cohesive narrative, and deep mechanistic insights into alignment dynamics]
- Value: ⭐⭐⭐⭐⭐ [Provides a practical, highly efficient, and stealthy diagnostic tool for evaluating alignment robustness]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Inference-time Alignment via Sparse Junction Steering](https://en.papernotes.org/NeurIPS2026/llm_safety/inference_time_alignment_via_sparse_junction_steering/)
- [\[ICCV 2025\] Towards Adversarial Robustness via Debiased High-Confidence Logit Alignment](https://en.papernotes.org/ICCV2025/llm_safety/towards_adversarial_robustness_via_debiased_high-confidence_logit_alignment/)
- [\[NeurIPS 2026\] Steering Externalities: Benign Activation Steering Unintentionally Increases Jailbreak Risk for Large Language Models](steering_externalities_benign_activation_steering_unintentionally_increases_jail.md)
- [\[ACL 2026\] Gap-K%: Measuring Top-1 Prediction Gap for Detecting Pretraining Data](../../ACL2026/llm_safety/gap-k_measuring_top-1_prediction_gap_for_detecting_pretraining_data.md)
- [\[NeurIPS 2026\] Curriculum Learning for Safety Alignment](https://en.papernotes.org/NeurIPS2026/llm_safety/curriculum_learning_for_safety_alignment/)

</div>

<!-- RELATED:END -->
