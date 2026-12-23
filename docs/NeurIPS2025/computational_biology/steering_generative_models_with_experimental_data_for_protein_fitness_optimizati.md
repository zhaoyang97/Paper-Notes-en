---
title: >-
  [Paper Note] Steering Generative Models with Experimental Data for Protein Fitness Optimization
description: >-
  [NeurIPS 2025][Computational Biology][protein fitness optimization] This work systematically evaluates strategies for steering protein generative models (discrete diffusion models and language models) toward fitness optimization, finding that plug-and-play guidance methods using small labeled datasets (~200 samples)—particularly DAPS—outperform RL-based fine-tuning, and proposes a Thompson sampling strategy incorporating predictive uncertainty for adaptive optimization.
tags:
  - "NeurIPS 2025"
  - "Computational Biology"
  - "protein fitness optimization"
  - "generative model steering"
  - "discrete diffusion models"
  - "protein language models"
  - "Bayesian optimization"
date: 2026-05-08
content_hash: 5b97491aca6017e4
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2025/computational_biology/steering_generative_models_with_experimental_data_for_protein_fitness_optimizati/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2025/computational_biology/steering_generative_models_with_experimental_data_for_protein_fitness_optimizati/) for clean math rendering, diagrams, and cross-venue search.

# Steering Generative Models with Experimental Data for Protein Fitness Optimization

**Conference**: NeurIPS 2025
**arXiv**: [2505.15093](https://arxiv.org/abs/2505.15093)  
**Code**: [Available](https://github.com/jsunn-y/SGPO)  
**Area**: Medical Imaging / Computational Biology
**Keywords**: protein fitness optimization, generative model steering, discrete diffusion models, protein language models, Bayesian optimization  
**Web**: [https://en.papernotes.org/NeurIPS2025/computational_biology/steering_generative_models_with_experimental_data_for_protein_fitness_optimizati/](https://en.papernotes.org/NeurIPS2025/computational_biology/steering_generative_models_with_experimental_data_for_protein_fitness_optimizati/)  

## TL;DR

This work systematically evaluates strategies for steering protein generative models (discrete diffusion models and language models) toward fitness optimization, finding that plug-and-play guidance methods using small labeled datasets (~200 samples)—particularly DAPS—outperform RL-based fine-tuning, and proposes a Thompson sampling strategy incorporating predictive uncertainty for adaptive optimization.

## Background & Motivation

Core challenges in protein fitness optimization:
1. **Vast design space**: A protein of length $M$ admits $20^M$ possible sequences, of which only a negligible fraction are functional.
2. **Low experimental throughput**: Wet-lab assays provide only $10^2$–$10^3$ fitness labels.
3. **Inefficiency of classical directed evolution**: Each round accumulates only a single mutation, constraining search to local neighborhoods.

Limitations of existing approaches:
- **Zero-shot methods** (prior only): Unable to handle fitness objectives diverging from natural function.
- **Purely supervised methods** (labels only): Lack evolutionary priors and generalize poorly.
- **MLDE** (enumerate and score): Design space limited to $N < 9$ residues.

This work proposes the **SGPO (Steered Generation for Protein Optimization)** framework, combining a generative prior $p(x)$ trained on natural protein sequences with steering from a small number of fitness labels to efficiently optimize protein fitness over large design spaces. The central questions are: which generative model and steering strategy combination is most effective, and how can uncertainty be leveraged to improve exploration?

## Method

### Overall Architecture

SGPO operates in two stages:
1. **Generative prior pretraining**: A generative model is trained on a multiple sequence alignment (MSA) of homologous proteins to capture the natural protein distribution $p(x)$.
2. **Guided generation**: A value function $f(x)$ is trained on a small number of fitness labels and used via plug-and-play guidance to sample high-fitness variants from the posterior $p(x|y) \propto p(x) \cdot \exp(f(x)/\beta)$.

### Key Designs

1. **Systematic evaluation of multiple generative prior models**

   Five classes of generative models are trained and compared:
   - **Continuous diffusion**: Diffusion in continuous space, 27.9M parameters.
   - **Continuous-ESM diffusion**: Diffusion in ESM embedding space, 25.5M parameters.
   - **D3PM**: Discrete diffusion with uniform noise, 37.9M parameters, fine-tuned from EvoDiff.
   - **MDLM**: Discrete diffusion with absorbing (mask) noise, 28.6M parameters.
   - **ARLM**: Autoregressive language model, fine-tuned from ProGen2-small, 151M parameters.

   Key finding: D3PM most faithfully captures the natural distribution with high generation diversity; continuous diffusion performs poorly; UDLM is prone to mode collapse.

2. **Three plug-and-play steering strategies**

    - **Classifier guidance (CG)**: Trains a time-dependent value function $p(y|x_t, t)$ and biases the rate matrix during the reverse discrete diffusion process. Requires a classifier trained at each noise level $t$.
    - **Decoupled annealed posterior sampling (DAPS)**: A variable-splitting approach that decomposes posterior sampling into alternating denoising and data-consistency steps. Requires only a clean-data value function $p(y|x_0)$; simpler and generally most effective.
    - **Noise-optimized sampling (NOS)**: Trains a value function in the continuous embedding space of discrete tokens and optimizes embeddings for higher fitness.

   Baseline: **DPO fine-tuning of ARLM**—direct preference optimization of language model weights.

3. **Adaptive optimization via Thompson sampling-style strategy**

   The approach simulates iterative protein engineering: each round samples a batch of sequences, evaluates fitness, and updates the guidance model.

   Key innovation:
   - A **frequentist ensemble** of 10 neural network regressors serves as the value function.
   - At each generation step, one value function is randomly drawn from the ensemble to guide sampling (analogous to Thompson sampling).
   - Ensemble predictive uncertainty promotes exploration of the design space, balancing exploration and exploitation.
   - MDLM combined with CG or DAPS serves as the primary configuration.

### Loss & Training

- **Prior pretraining**: Trained on MSA-aligned homologous sequences using standard diffusion or language model losses.
- **Value function training**: A regressor is trained on a small set (~200) of sequence–fitness pairs, modeled as $p(y|x) \propto \exp(f(x)/\beta)$.
- **Guidance strength control**: The temperature parameter $\beta$ or method-specific hyperparameters regulate guidance strength, balancing high fitness against sequence diversity.
- **Adaptive optimization**: 100 sequences are sampled per round; only unique and novel samples are retained.

## Key Experimental Results

### Main Results

Evaluation on three protein fitness datasets (TrpB enzymatic activity, CreiLOV fluorescence, GB1 binding):

| Method | Model | TrpB Mean Fitness | CreiLOV Mean Fitness | Advantage |
|--------|-------|-------------------|----------------------|-----------|
| DAPS | MDLM | Highest | Highest | Strongest steering, minimal hyperparameters |
| CG | MDLM | Second highest | Second highest | Strong steering |
| CG | D3PM | Competitive | Competitive | High prior quality |
| DPO | ARLM | Lower | Lower | Weak steerability under low data |
| NOS | D3PM | Lower | Lower | Limited steering range |
| Unguided | MDLM | Baseline | Baseline | Relies solely on evolutionary prior |

**Adaptive optimization** (multi-round iteration, MDLM + CG/DAPS):

| Method | Strategy | TrpB Max Fitness | CreiLOV Max Fitness | Notes |
|--------|----------|-----------------|---------------------|-------|
| DAPS + ensemble | Thompson sampling | Highest | Highest | Uncertainty-driven exploration |
| CG + ensemble | Thompson sampling | Second highest | Second highest | Same |
| Single value function | Greedy guidance | Lower | Lower | Insufficient exploration |
| APEXGo | Latent-space BO | Lower | Lower | Trust region difficult to calibrate under low data |
| DPO | ARLM fine-tuning | Lowest | Lowest | High compute cost, weak steerability |

### Ablation Study

| Configuration | Key Finding | Notes |
|--------------|-------------|-------|
| Uniform noise vs. absorbing noise | Comparable performance | D3PM ≈ MDLM |
| Continuous vs. discrete diffusion | Discrete superior | Continuous model prior quality inferior |
| ESM embedding space diffusion | No improvement | No additional benefit on this task |
| Ensemble vs. single value function | Ensemble superior | Thompson sampling improves maximum fitness |
| Varying label counts | 200 labels sufficient | Plug-and-play methods show clear advantage under low data |

### Key Findings

- **Plug-and-play guidance >> RL fine-tuning**: In the low-data regime (~200 labels), DAPS/CG guidance of discrete diffusion models substantially outperforms DPO fine-tuning of language models.
- **DAPS is overall best**: Requires only a clean-data value function (no time-dependent classifier), and achieves the strongest guidance.
- **Ensemble + Thompson sampling improves exploration**: Achieves higher maximum fitness in adaptive optimization.
- **Computationally efficient**: Prior pretraining takes <1 hour (single H100); steering experiments complete in minutes; DPO fine-tuning requires several hours.
- **Generated sequences are largely novel**, without over-steering toward known sequences.

## Highlights & Insights

- **Systematic benchmark**: The first comprehensive comparison of different generative model and steering strategy combinations on real protein fitness data, providing actionable guidelines.
- **DAPS adapted to discrete diffusion**: The first application of decoupled annealed posterior sampling to protein optimization with discrete diffusion models.
- **Practical advantages of plug-and-play**: Only a single hyperparameter (guidance strength) requires tuning; prior weights are not modified; computational cost is minimal.
- **Practical hyperparameter selection strategy**: Sweep guidance strength and select the maximum value that generates $n$ unique novel sequences (where $n$ equals the throughput of the next screening round).
- **Bayesian optimization principles integrated into generative frameworks**: Ensemble + Thompson sampling represents a natural combination of classical Bayesian optimization and modern generative models.

## Limitations & Future Work

- Only fitness objectives close to natural function are tested; generalization to non-natural activities (e.g., engineered novel enzymatic activities) remains unvalidated.
- Fitness is approximated via computational oracles rather than real wet-lab experimental validation.
- RL-based methods (DPO/RTB) on discrete diffusion models have not been tested.
- Thompson sampling employs a frequentist ensemble rather than a true Bayesian posterior (GP-based approaches perform poorly).
- Insertion and deletion mutations are not considered; only fixed-length sequence design is addressed.
- ARLM generation requires manual mapping back to the design space; more elegant alternatives such as inpainting have not been explored.

## Related Work & Insights

- **EvoDiff**: Discrete diffusion protein model from which the D3PM baseline is fine-tuned.
- **DAPS (Zhang et al., 2025)**: Decoupled annealed posterior sampling, first adapted here to discrete diffusion for proteins.
- **APEXGo**: Latent-space Bayesian optimization baseline.
- **ProGen2**: ARLM baseline.
- Broader implications: The low-data advantages of plug-and-play guidance combined with Bayesian exploration strategies are transferable to other discrete sequence design problems, including small molecules and controllable natural language generation.

## Rating

- Novelty: ⭐⭐⭐⭐ First systematic comparison of SGPO methods + first application of DAPS to protein optimization.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Three proteins, multiple models and steering strategies, and adaptive optimization experiments are highly comprehensive.
- Writing Quality: ⭐⭐⭐⭐ Clear structure and well-designed method taxonomy figures.
- Value: ⭐⭐⭐⭐ Provides practical best-practice guidelines for protein engineering.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICML 2025\] Steering Protein Language Models](../../ICML2025/computational_biology/steering_protein_language_models.md)
- [\[NeurIPS 2025\] g-DPO: Scalable Preference Optimization for Protein Language Models](g-dpo_scalable_preference_optimization_for_protein_language_models.md)
- [\[NeurIPS 2025\] Flow Density Control: Generative Optimization Beyond Entropy-Regularized Fine-Tuning](flow_density_control_generative_optimization_beyond_entropy-regularized_fine-tun.md)
- [\[NeurIPS 2025\] Evaluating Multiple Models Using Labeled and Unlabeled Data](evaluating_multiple_models_using_labeled_and_unlabeled_data.md)
- [\[NeurIPS 2025\] Is Sequence Information All You Need for Bayesian Optimization of Antibodies?](is_sequence_information_all_you_need_for_bayesian_optimization_of_antibodies.md)

</div>

<!-- RELATED:END -->
