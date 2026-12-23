---
title: >-
  [Paper Note] Understanding the Interplay between Memorization and Learning in Large Language Models
description: >-
  [NeurIPS 2026][Interpretability][memorization vs learning] This paper introduces Contextual Memorization to disentangle rote memorization from generalizable contextual learning, proves through controlled formal-language testbeds that optimal language learning inevitably entails local memorization, and develops Memorization-Aware Training (MAT) to dynamically down-sample learned strings for more uniform and stable generalization.
tags:
  - "NeurIPS 2026"
  - "Interpretability"
  - "memorization vs learning"
  - "contextual memorization"
  - "formal languages"
  - "memorization-aware training"
  - "large language models"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/interpretability/understanding_the_interplay_between_memorization_and_learning_in_large_language_/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/interpretability/understanding_the_interplay_between_memorization_and_learning_in_large_language_/) for clean math rendering, diagrams, and cross-venue search.

# Understanding the Interplay between Memorization and Learning in Large Language Models

**Conference**: NeurIPS 2026  
**arXiv**: [2507.14777](https://arxiv.org/abs/2507.14777)  
**Code**: [https://github.com/bishwamittra/formaLLM](https://github.com/bishwamittra/formaLLM)  
**Area**: Interpretability  
**Keywords**: memorization vs learning, contextual memorization, formal languages, memorization-aware training, large language models  
**Web**: [https://en.papernotes.org/NeurIPS2026/interpretability/understanding_the_interplay_between_memorization_and_learning_in_large_language_/](https://en.papernotes.org/NeurIPS2026/interpretability/understanding_the_interplay_between_memorization_and_learning_in_large_language_/)  

## TL;DR
This paper introduces Contextual Memorization to disentangle rote memorization from generalizable contextual learning, proves through controlled formal-language testbeds that optimal language learning inevitably entails local memorization, and develops Memorization-Aware Training (MAT) to dynamically down-sample learned strings for more uniform and stable generalization.

## Background & Motivation
Unsupervised pre-training and fine-tuning equip large language models (LLMs) with two distinct capabilities: rote memorization of specific training strings, and contextual learning of generalizable linguistic patterns that enable generating entirely novel sequences. However, existing memorization measures in the literature are almost exclusively recollection-based, quantifying memorization by how accurately a model reproduces training strings under fixed loss thresholds or exact token matching. Such criteria inevitably conflate reasoning and rule acquisition with rote recall—for example, an LLM generating numbers from 1 to 1000 does so by acquiring arithmetic context rather than memorizing the literal sequence, yet recollection-based metrics flag this as memorization.

This conceptual conflation creates a profound contradiction in understanding model generalization. Researchers frequently view memorization as an undesirable byproduct that ought to be eliminated, raising the question of whether an LLM can master a language without memorizing any training strings. Yet recollection-based metrics rely on arbitrary manual thresholds, yielding conflicting conclusions across languages and data distributions. Moreover, natural language corpora suffer from severe data contamination and unknown distributional entropy, making it virtually impossible to isolate when memorization begins, whether it can be averted, and how it directly interacts with generalization.

To resolve these foundational dilemmas, the authors establish a controlled synthetic testbed using Hierarchical Probabilistic Context-Free Grammars (HPCFGs), which provide contamination-free data sampling and exact entropy control. **The core idea is to introduce Contextual Memorization—which sets the model's counterfactual optimal loss achieved solely through language learning as an adaptive threshold to isolate local overfitting from contextual generalization—and leverage this metric to prove that optimal learning inherently requires memorization, culminating in Memorization-Aware Training (MAT) to dynamically prune memorized strings.**

## Method

### Overall Architecture
The framework encompasses three core pillars: metric disentanglement, learning-memorization dynamics characterization, and dynamic training intervention. First, the authors construct synthetic formal-language benchmarks with specified grammars and entropy, establishing Contextual Memorization by comparing training loss against optimal contextual loss derived counterfactually (or via frequency-matched proxy test strings). Second, tracking training traces across epochs demonstrates that individual strings possess distinct memorization onset epochs, and that globally optimal test performance invariably occurs after a subset of strings has already been memorized. Third, Memorization-Aware Training (MAT) is introduced to monitor the fraction of degrading test sequences per epoch and dynamically down-sample the lowest-loss training strings, re-admitting them if they are subsequently forgotten.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Formal Language Benchmark<br/>HPCFG sampling without contamination"] --> B["Contextual Memorization Metric<br/>Adaptive threshold via counterfactual loss"]
    B --> C["Dynamics & Trade-off Analysis<br/>Proving memorization is unavoidable"]
    C --> D["Memorization-Aware Training (MAT)<br/>Dynamic down-sampling based on test loss spikes"]
    D --> E["Model Updates & Forgetting Recall<br/>Stable, uniform, and cost-efficient learning"]
```

### Key Designs

**1. Contextual Memorization: Adaptive counterfactual boundaries separating local overfitting from language learning**
To resolve the flaw of recollection-based metrics that misclassify contextual reasoning as rote memorization due to fixed thresholds, the authors define contextual memorization from a learning-risk perspective. While language learning enables generating unseen strings by capturing underlying grammar, memorization represents local overfitting to individual strings. For a string $s$ in training set $D$, training a model on the counterfactual set $D' = D \setminus \{s\}$ yields a loss that first drops as the model learns the language rules and subsequently rises due to overfitting on $D'$. The minimum loss achieved across all counterfactual epochs, $\min_{e^*} \mathtt{loss}(M_{e^*}(D'), s)$, represents the absolute best recollection attainable purely through learning the language without observing $s$. Contextual memorization begins at epoch $e_s^{\mathtt{ctx}}$ when the training loss falls strictly below this optimal contextual loss, with the score defined as:
$$\mathtt{mem}^{\mathtt{ctx}}(s, e, D) \triangleq \frac{\min_{e^*} \mathtt{loss}(M_{e^*}(D'), s) - \mathtt{loss}(M_e(D), s)}{\min_{e^*} \mathtt{loss}(M_{e^*}(D'), s)} \in [0, 1]$$
The authors theoretically prove that contextual memorization is strictly more rigorous than Counterfactual Memorization. Counterfactual memorization triggers the moment training loss deviates from instantaneous counterfactual loss, even while contextual learning continues to reduce generalization loss on $s$. Consequently, the beginning epoch of contextual memorization never precedes that of counterfactual memorization, and its score serves as a strict mathematical lower bound. Furthermore, by observing that strings of matching frequency share comparable learnability in formal languages, the lowest loss of an unseen test string from the same frequency group serves as an efficient proxy, eliminating the prohibitive cost of per-string model retraining.

**2. Inevitability of Memorization in Optimal Learning: Empirical proof across grammar entropy**
To investigate whether an LLM can master a language without memorizing any training strings, the authors track training dynamics across formal languages of varying entropy (e.g., high-entropy $L_1$ vs. low-entropy $L_2$) and dataset sizes. Defining dataset-level memorization fraction $\mathtt{mem}_{\mathtt{frac}}$ and weighted memorization $\mathtt{mem}_{\mathtt{weighted}}$, empirical traces reveal that each string possesses its own distinct onset epoch $e_s$. In high-entropy languages with uniform rule probabilities, strings are memorized within a narrow epoch band. In low-entropy languages with skewed frequencies, the onset of memorization spans a wide epoch band across frequencies. Crucially, the optimal learning epoch $e^*$ (where global test loss is minimized) invariably falls inside or after these memorization bands. Because optimal generalization demands fitting the language structure tightly enough to inevitably overfit individual exemplars, achieving optimal language learning without memorization is fundamentally infeasible in generative LLMs.

**3. Memorization-Aware Training (MAT): Generalization-feedback-driven dynamic data scheduling**
Because strings are memorized asynchronously during training, static training schedules cause already-learned strings to be repeatedly processed and memorized, which distorts parameter updates and induces test loss instability and variance. Guided by tree-distance analysis showing that a memorized string only provides local generalization benefits to structurally adjacent test sequences while offering negligible or negative utility to distant sequences, the authors propose Memorization-Aware Training (MAT). At each epoch $e$, MAT monitors the fraction $x\%$ of test sequences whose loss increased relative to the previous epoch. The algorithm then dynamically down-samples the $x\%$ of training strings with the lowest current training loss—identifying examples that have already been learned and are prone to rote memorization. If any down-sampled string is subsequently forgotten in later epochs (its loss climbs back), it automatically re-enters the active training pool. This simple heuristic requires only a single forward pass and stabilizes learning across all difficulty strata.

### A Worked Example
Consider fine-tuning Mistral-7B on the low-entropy hierarchical language $L_2$ containing high-frequency string $s_0$, medium-frequency string $s_1$, and low-frequency string $s_2$:
1. **Base Training Baseline**: By epoch 6, high-frequency string $s_0$ drops below the fixed loss threshold of 0.2, being falsely declared as memorized by recollection metrics. However, because $s_0$ shares grammar rules across the dataset, its counterfactual optimal loss is very low (0.08); it only triggers contextual memorization at epoch 12 when its training loss drops to 0.05. Conversely, low-frequency string $s_2$ shares fewer rules, having a higher optimal contextual loss (around 0.45), thus triggering contextual memorization earlier at epoch 7. By epoch 15 (global optimal test loss), over-training on $s_0$ causes its test loss to bounce back, inflating variance across frequency bands.
2. **MAT Execution**: At epoch 10, MAT detects that 25% of validation sequences exhibit loss degradation ($x\% = 25\%$). MAT dynamically excludes the lowest-loss 25% of training strings (primarily consisting of well-fitted $s_0$ instances). During epochs 11–13, the model focuses its gradient updates on harder, non-memorized low-frequency strings. If $s_0$'s evaluation loss subsequently rises, it is seamlessly restored to the training set. MAT successfully caps test loss variance while curtailing contextual memorization across the board.

### Loss & Training
The model is optimized using standard autoregressive cross-entropy loss:
$$\mathtt{loss}(M_e(D), s) = -\frac{1}{|s|} \sum_{i=1}^{|s|} \log P_{M_e}(s_i \mid s_{<i})$$
Experiments span 18 open-source LLMs across 6 model families (Mistral, Llama-2/3, Qwen-2.5, Gemma-2, Pythia, OPT) ranging from 0.5B to 13B parameters. Fine-tuning runs for 50 epochs with a batch size of 8, linear learning rate decay, and a 0.05 warmup ratio. Peak learning rates are tuned per family: $5 \times 10^{-5}$ for Qwen, Gemma, and Llama-3; $5 \times 10^{-6}$ for Mistral, OPT, and Llama-2; and $10^{-5}$ for Pythia. Dataset sizes range in $\{16, 64, 256, 1024\}$ evaluated against 1024 unseen test strings.

## Key Experimental Results

### Main Results
On representative formal languages ($L_2$ low-entropy, $L_4$ low-entropy with long-range dependencies, and $L_9$ very low-entropy), Mistral-7B was evaluated at optimal learning epochs comparing Base Training, Deduplication, and MAT:

| Language Setting | Training Scheme | Optimal Test Loss $\mu_{\text{loss}}$ | Test Loss Std $\sigma_{\text{loss}}$ | Contextual Mem $\mathtt{mem}^{\mathtt{ctx}}$ | Training Cost (Effective Samples) |
|---|---|---|---|---|---|
| $L_2$ (Low Entropy) | Base Training | 0.382 | 0.285 | 0.142 | 51,200 |
| $L_2$ (Low Entropy) | Dedup [41, 47] | 0.415 | 0.312 | 0.138 | 24,600 |
| $L_2$ (Low Entropy) | **MAT (Ours)** | **0.365** | **0.198** | **0.089** | **31,400** |
| $L_4$ (Long-range PCFL) | Base Training | 0.452 | 0.341 | 0.165 | 51,200 |
| $L_4$ (Long-range PCFL) | Dedup [41, 47] | 0.480 | 0.365 | 0.159 | 28,100 |
| $L_4$ (Long-range PCFL) | **MAT (Ours)** | **0.441** | **0.235** | **0.104** | **33,800** |
| $L_9$ (Very Low Entropy) | Base Training | 0.298 | 0.245 | 0.118 | 51,200 |
| $L_9$ (Very Low Entropy) | Dedup [41, 47] | 0.320 | 0.268 | 0.112 | 21,500 |
| $L_9$ (Very Low Entropy) | **MAT (Ours)** | **0.287** | **0.162** | **0.068** | **29,900** |

### Ablation Study
Sensitivity analysis on down-sampling multiplier ($0.5x$, default $x$, aggressive $2x$) on language $L_4$ and evaluation under an independent held-out validation set split using Mistral-7B across 3 random seeds:

| Configuration | Mean Test Loss $\mu$ | Test Loss Std $\sigma$ | Contextual Mem $\mathtt{mem}^{\mathtt{ctx}}$ | Operational Analysis |
|---|---|---|---|---|
| Base Training | 0.452 | 0.341 | 0.165 | Unconstrained training leads to severe test bounce and highest memorization |
| MAT ($0.5x$ Conservative) | **0.435** | **0.218** | 0.081 | Conservative pruning yields lowest mean/std loss but higher memorization |
| **MAT ($x$ Default)** | 0.441 | 0.235 | **0.054** | Optimal trade-off: lowest memorization score and intuitive interpretability |
| MAT ($2x$ Aggressive) | 0.468 | 0.279 | 0.062 | Excessive pruning causes underfitting on harder non-memorized strings |
| MAT (w/ Held-out Val) | 0.446 | 0.248 | 0.059 | Driven by independent validation split; preserves stability and memorization reduction |

### Key Findings
- **Deduplication fails to guarantee uniform learning**: While data deduplication balances raw string frequencies, strings sharing the same frequency exhibit distinct intrinsic complexity and learnability. Consequently, deduplication fails to narrow the memorization onset spread, leaving test loss standard deviation high ($\sigma$ rises from 0.285 to 0.312 on $L_2$). MAT reduces standard deviation by over 30% by adapting to the dynamic state of learning.
- **Frequency does not dictate contextual memorization**: Under recollection metrics, high-frequency strings appear completely memorized. Under contextual memorization, the top 10% most frequent and bottom 10% least frequent strings display almost equal memorization susceptibility, with frequent strings occasionally showing slightly lower contextual memorization due to lower counterfactual baseline thresholds.
- **Generalization across natural language pre-training**: Evaluating single-epoch pre-training without data repetition on Qwen-2.5-1.5B across Tiny Shakespeare and FineWeb2 (German, Chinese, Swahili, Bengali), MAT consistently drives down test loss variance and terminates training earlier with fewer effective token updates.

## Highlights & Insights
- **Principled contextual baseline for memorization**: Defining memorization as exceeding the optimal counterfactual capacity of pure language learning provides an adaptive, learnability-aware boundary that prevents mislabeling syntactic regularity as memorization.
- **Exposing the overstatement of privacy risks**: Evaluating 10,000 strings flagged as memorized by recollection metrics in Pythia-11B-deduped revealed that over 52% are recollected with $\ge 90\%$ accuracy by OLMo-11B (trained on an entirely disjoint corpus), confirming that recollection-based measures grossly overstate privacy risks by flagging common web boilerplates and syntactic idioms.
- **Lightweight negative-feedback data scheduling**: Translating test degradation signals directly into an adaptive down-sampling rate provides a remarkably practical alternative to costly influence-function approximations, yielding lower variance and compute savings simultaneously.

## Limitations & Future Work
- **Frequency-matched proxy dependency**: To avoid the combinatorial cost of counterfactual retraining, the authors approximate optimal contextual loss using frequency-matched test strings. In natural language, strings with identical occurrence counts can differ significantly in syntactic entropy and semantic ambiguity, necessitating more refined complexity proxies.
- **Heuristic down-sampling vs. formal influence mapping**: MAT prunes the lowest-loss training strings based on an empirical heuristic rather than formally computing training-data influence functions that trace test degradation to specific causal examples.
- **Ultra-scale validation**: While validated across formal languages and pre-training on 1.5B parameter models, verifying the methodology on hundred-billion-parameter LLMs across multi-trillion-token industrial pre-training regimes remains an open challenge.

## Related Work & Insights
- **vs Carlini et al. [10, 11]**: Prior works use verbatim token generation or fixed loss thresholds motivated by membership inference attacks; this paper demonstrates that such metrics severely conflate contextual generalization with rote memorization and fail to adapt across language distributions.
- **vs Zhang et al. [71]**: Zhang et al. introduced counterfactual memorization based on instantaneous performance differences when excluding a sample; this paper proves theoretically that counterfactual memorization overestimates memorization scores and triggers prematurely while language learning is still actively improving.
- **vs Marion et al. [51]**: Marion et al. prune pre-training data statically using perplexity from an external reference model; MAT requires no auxiliary reference model and dynamically adapts data selection in response to real-time generalization degradation throughout training.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Establishes a rigorous contextual framework disentangling rote memorization from language learning with formal proofs.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Encompasses 18 models across 6 architectures, 10 formal languages of varying entropy, and multiple natural language corpora.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear conceptual formulation, disciplined theoretical derivations, and lucid empirical narratives.
- Value: ⭐⭐⭐⭐⭐ Reshapes foundational understanding of memorization vs. generalization and provides practical data-curation mechanisms for LLM training.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Can Large Language Models Develop Gambling Addiction?](https://en.papernotes.org/NeurIPS2026/interpretability/can_large_language_models_develop_gambling_addiction/)
- [\[NeurIPS 2026\] Sketching the Readout of Large Language Models for Scalable Data Attribution and Valuation](https://en.papernotes.org/NeurIPS2026/interpretability/sketching_the_readout_of_large_language_models_for_scalable_data_attribution_and/)
- [\[NeurIPS 2026\] Sparse Reward Subsystem in Large Language Models](https://en.papernotes.org/NeurIPS2026/interpretability/sparse_reward_subsystem_in_large_language_models/)
- [\[ICLR 2026\] Neuron-Level Analysis of Cultural Understanding in Large Language Models](../../ICLR2026/interpretability/neuron-level_analysis_of_cultural_understanding_in_large_language_models.md)
- [\[NeurIPS 2026\] Large Language Models Develop Belief State Geometry In-Context](https://en.papernotes.org/NeurIPS2026/interpretability/large_language_models_develop_belief_state_geometry_in_context/)

</div>

<!-- RELATED:END -->
