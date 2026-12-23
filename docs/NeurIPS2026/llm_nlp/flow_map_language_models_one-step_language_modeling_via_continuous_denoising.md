---
date: 2026-10-28
content_hash: fe0ffd1ea9d8f916
description: '[NeurIPS 2026][LLM (Other)][Flow Matching] Addressing the severe quality
  collapse of discrete diffusion language models in the few-step regime caused by
  factorization error, this paper introduces Flow Language Models (FLM) over continuous
  one-hot token embeddings and distills them into Flow Map Language Models (FMLM)
  via a novel simplex-valued two-time denoiser, surpassing 8-step discrete diffusion
  generation in a single forward evaluation.'
tags:
- NeurIPS 2026
- LLM (Other)
- Flow Matching
- Continuous Diffusion Language Models
- Flow Map Distillation
- One-step Generation
- Probability Simplex
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_nlp/flow_map_language_models_one-step_language_modeling_via_continuous_denoising/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_nlp/flow_map_language_models_one-step_language_modeling_via_continuous_denoising/) for clean math rendering, diagrams, and cross-venue search.

# Flow Map Language Models: One-step Language Modeling via Continuous Denoising

**Conference**: NeurIPS 2026  
**arXiv**: [2602.16813](https://arxiv.org/abs/2602.16813)  
**OpenReview**: [https://openreview.net/forum?id=VqiKJfJ98m](https://openreview.net/forum?id=VqiKJfJ98m)  
**Code**: [https://github.com/david3684/flm](https://github.com/david3684/flm)  
**Area**: LLM (Other)  
**Keywords**: Flow Matching, Continuous Diffusion Language Models, Flow Map Distillation, One-step Generation, Probability Simplex  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_nlp/flow_map_language_models_one-step_language_modeling_via_continuous_denoising/](https://en.papernotes.org/NeurIPS2026/llm_nlp/flow_map_language_models_one-step_language_modeling_via_continuous_denoising/)  

## TL;DR
Addressing the severe quality collapse of discrete diffusion language models in the few-step regime caused by factorization error, this paper introduces Flow Language Models (FLM) over continuous one-hot token embeddings and distills them into Flow Map Language Models (FMLM) via a novel simplex-valued two-time denoiser, surpassing 8-step discrete diffusion generation in a single forward evaluation.

## Background & Motivation
Frontier language models rely predominantly on autoregressive (AR) sequence modeling, which maximizes training throughput via teacher forcing on transformer backbones but suffers from an inherently serial sampling bottleneck at inference. This limitation has fueled growing interest in discrete diffusion language models, which noise and denoise entire token sequences simultaneously and promise substantial generation speedups by predicting multiple tokens in parallel.

However, discrete diffusion models suffer from catastrophic degradation when the sampling budget is restricted to a few steps or a single step. The fundamental cause lies in the combinatorial state space of discrete token sequences, which makes computing full transition probabilities intractable and forces discrete models to adopt a factorized conditional independence approximation across sequence positions. This factorized assumption holds only in the infinitesimal time step limit; in the few-step regime, it severely neglects token correlations, driving generated text into incoherent gibberish or repetitive low-entropy collapse.

In contrast, continuous flow models operating on continuous spaces are driven by deterministic probability flow ODEs and naturally admit a unique flow map capable of transporting arbitrary time intervals without invoking factorized token independence. Despite these theoretical benefits, continuous language diffusion has long been hindered by the prevailing belief that continuous dynamics cannot effectively model discrete token structures. **The core idea of this work is to represent discrete text as canonical one-hot vectors in unconstrained Euclidean space and introduce a two-time denoiser that places the continuous flow map strictly on the probability simplex, enabling exact cross-entropy distillation and high-fidelity one-step language generation without factorization error.**

## Method

### Overall Architecture
The framework establishes a two-stage generative modeling paradigm spanning continuous flow pretraining and few-step flow map distillation:
1. **Flow Language Model (FLM) Pretraining**: A sequence of discrete tokens $\mathbf{y} \in V^L$ is losslessly mapped to canonical one-hot vectors $\mathbf{x}_1 \in \mathbb{R}^{L \times |V|}$. A linear stochastic interpolant $I_t = (1-t)\mathbf{x}_0 + t\mathbf{x}_1$ connects standard Gaussian noise $\mathbf{x}_0 \sim \mathcal{N}(0, \mathbf{I})$ to clean data. Instead of regressing onto high-dimensional full-rank velocity targets, FLM trains a single-time denoiser $\hat{D}_t(I_t)$ that outputs posterior class probabilities constrained by softmax on the simplex, guided by a decoding error rate time reparameterization schedule.
2. **Flow Map Language Model (FMLM) Distillation**: The flow map $X_{s,t}$ transports states between arbitrary timepoints $s$ and $t$. By formulating the two-time denoiser $\delta_{s,t}$, the paper proves that $\delta_{s,t}$ remains strictly inside the probability simplex even while $X_{s,t}$ traverses Euclidean space. FMLM is trained via a cross-entropy/KL divergence objective enforcing algebraic semigroup consistency, achieving one-step deterministic transport $X_{0,1}(\mathbf{x}_0)$ directly from noise to text.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Discrete Token Sequence y ∈ V^L<br/>Mapped to One-Hot Vectors x1 ∈ R^(L×|V|)"] --> B["Gaussian Prior & Stochastic Interpolant<br/>It = (1-t)x0 + t x1"]
    B --> C["Decoding Error Rate Time Reparameterization<br/>τ(t) Concentrates Sampling on Denoising Windows"]
    C --> D["Single-Time Denoiser on Simplex<br/>Dt(x) Predicts Clean Posterior Probabilities"]
    D --> E["Two-Time Denoiser Formulation<br/>δs,t(x) = x + (1-s) vs,t(x) ∈ Δ^(|V|-1)"]
    E --> F["Semigroup Consistency Flow Map Distillation<br/>Enforcing Multi-Scale Convex Combination"]
    F --> G["One-Step Deterministic Inference<br/>x^1 = X0,1(x0) Decoded via Argmax"]
```

### Key Designs

**1. Single-Time Denoiser on the Simplex: Overcoming High-Dimensional Velocity Bottlenecks**

Standard continuous flow matching minimizes mean squared error against the velocity target $\dot{I}_t = \mathbf{x}_1 - \mathbf{x}_0$. For language vocabularies $|V| \approx 30,000 \sim 50,000$, Gaussian noise $\mathbf{x}_0 \in \mathbb{R}^{L \times |V|}$ has full rank, while the transformer internal feature dimension $d \ll |V|$ is much smaller. Directly predicting this full-rank velocity induces severe feature underfitting and failure to converge.

To resolve this issue, the formulation converts velocity prediction into posterior clean data estimation via the linear change of variables:
$$D_t(\mathbf{x}) \coloneqq \mathbb{E}[\mathbf{x}_1 \mid I_t = \mathbf{x}], \quad b_t(\mathbf{x}) = \frac{D_t(\mathbf{x}) - \mathbf{x}}{1-t}$$
Because clean data $\mathbf{x}_1^l$ is a one-hot vector $\mathbf{e}_i \in \mathbb{R}^{|V|}$, its conditional expectation simplifies directly to the posterior probability distribution over the vocabulary: $D_t(\mathbf{x})^l = [p_{1|t}^l(\mathbf{x}_1^l = \mathbf{e}_1 \mid I_t = \mathbf{x}), \dots, p_{1|t}^l(\mathbf{x}_1^l = \mathbf{e}_{|V|} \mid I_t = \mathbf{x})]^\top \in \Delta^{|V|-1}$. This allows parameterizing $\hat{D}_t$ with a tokenwise softmax layer and optimizing it with a cross-entropy objective:
$$\mathcal{L}_{\mathrm{CE}}(\hat{D}) = -\sum_{l=1}^L (\mathbf{x}_1^l)^\top \log \hat{D}_t(I_t)^l$$
The paper mathematically proves that minimizing $\mathcal{L}_{\mathrm{CE}}$ minimizes the KL divergence to the ground-truth token posterior, and establishes that the resulting excess risk rigorously bounds the Wasserstein-2 distance between the model-generated distribution and the true data distribution.

**2. Decoding Error Rate Time Reparameterization: Rectifying Training Signal Imbalance**

Uniform time sampling $t \sim \mathcal{U}[0, 1]$ standard in continuous image synthesis fails catastrophically for one-hot text interpolants. Due to high vocabulary dimensions, token identity resolution concentrates acutely in an extremely narrow temporal interval near $t=1$. The decoding error rate at time $t$, defined as the expected fraction of incorrectly decoded tokens under early stopping:
$$P_e(t) \coloneqq \frac{1}{L}\sum_{l=1}^L P(g^l(\mathbf{x}_t) \neq g^l(\mathbf{x}_1))$$
remains virtually flat at $1 - 1/|V|$ for most of $t \in [0, 0.8]$, and then drops precipitously toward zero as $t \to 1$. Consequently, uniform sampling squanders training gradients on uninformative early phases while starving the critical decision interval.

To achieve uniform progress in token denoising across all time steps, the paper introduces an analytic time reparameterization $\tau(t)$ based on normalized error rate reduction:
$$\tau(t) = \frac{P_e(0) - P_e(t)}{P_e(0)} = 1 - \frac{|V|}{|V|-1} P_e(t)$$
During training, $t$ is sampled by drawing $\tau \sim \mathcal{U}[0, 1]$ and inverting $\tau(t)$; during inference, sampling steps are spaced uniformly along the $\tau$ axis via $t_n = t(n/N)$. This adaptive allocation stabilizes training and successfully scales Euclidean continuous flows to large vocabularies of $|V| = 50,257$.

**3. Two-Time Denoiser on the Simplex: Bridging Continuous Transport and Discrete Geometry**

The flow map $X_{s,t}(\mathbf{x}) = \mathbf{x} + (t-s)v_{s,t}(\mathbf{x})$ integrates the probability flow ODE to transport states from time $s$ to $t$. However, because of continuous Gaussian diffusion, $X_{s,t}$ inevitably strays outside the probability simplex. Regressing $v_{s,t}$ with Euclidean mean squared error fails to exploit the discrete structure of language.

To preserve discrete geometry across multi-step jumps, the paper defines the two-time denoiser:
$$\delta_{s,t}(\mathbf{x}) \coloneqq \mathbf{x} + (1-s)v_{s,t}(\mathbf{x})$$
By solving the flow ODE with an integrating factor, the paper proves that $\delta_{s,t}(\mathbf{x})$ is identical to a weighted integral of single-time denoisers along the trajectory:
$$\delta_{s,t}(\mathbf{x}) = \frac{(1-s)(1-t)}{t-s} \int_s^t \frac{D_\tau(X_{s,\tau}(\mathbf{x}))}{(1-\tau)^2} d\tau$$
Since single-time denoisers $D_\tau$ lie on the simplex and the integrating weights are strictly positive and integrate to one, $\delta_{s,t}(\mathbf{x}) \in \Delta^{|V|-1}$ holds globally. Thus, $\delta_{s,t}$ can be parameterized with a softmax layer, while the flow map is cleanly recovered via the convex combination $X_{s,t}(\mathbf{x}) = \frac{1-t}{1-s}\mathbf{x} + \frac{t-s}{1-s}\delta_{s,t}(\mathbf{x})$.

**4. Semigroup Consistency Distillation with Boundary Injection: Stabilizing One-Step Convergence**

Leveraging the two-time denoiser, the algebraic semigroup condition $X_{s,t} = X_{u,t} \circ X_{s,u}$ translates into an exact convex combination on the simplex:
$$\delta_{s,t}(\mathbf{x}) = \gamma \delta_{s,u}(\mathbf{x}) + (1-\gamma) \delta_{u,t}(X_{s,u}(\mathbf{x})), \quad \gamma = \frac{(1-t)(u-s)}{(1-u)(t-s)}$$
For $s \le u \le t$, $\gamma \in [0, 1]$, making the right-hand target a valid probability distribution. Distillation optimizes the sum of a diagonal anchoring loss against the pretrained teacher $\hat{D}$ and an off-diagonal semigroup loss:
$$\mathcal{L}_{\mathrm{diag}} = -\sum_{l=1}^L \hat{D}(I_s)^l \cdot \log \hat{\delta}_{s,s}^l(I_s)$$
$$\mathcal{L}_{\mathrm{off}} = -\sum_{l=1}^L \bar{\delta}^l \cdot \log \hat{\delta}_{s,t}^l(I_s), \quad \bar{\delta} = \mathrm{sg}\left(\gamma \hat{\delta}_{s,u}(I_s) + (1-\gamma) \hat{\delta}_{u,t}(\hat{X}_{s,u})\right)$$
To overcome the flat region of $\tau(t)$ near $t=0$ where start points $s=0$ are rarely sampled, the training algorithm injects the global boundary pair $(s,t)=(0,1)$ with probability $p=1/32$. This guarantees ample optimization signal for direct one-step generation from pure Gaussian noise to text.

### Loss & Training
- **FLM Training**: Optimizes $\mathcal{L}_{\mathrm{CE}}$ using Adam with learning rate $3 \times 10^{-4}$ and batch size 512 for 1,000,000 steps. The backbone is a 179M-parameter Diffusion Transformer (DiT-B) with 12 layers, RoPE embeddings, and AdaLN time conditioning.
- **FMLM Distillation**: Initialized from frozen FLM checkpoints and trained on $\mathcal{L}_{\mathrm{diag}} + \mathcal{L}_{\mathrm{off}}$ for 100,000 steps with identical optimizer settings, converging $10\times$ faster than initial pretraining.

## Key Experimental Results

### Main Results
Evaluations are conducted on One Billion Words (LM1B, $L=128$, $|V|=30,522$) and OpenWebText (OWT, $L=1024$, $|V|=50,257$). Metrics are Generative Perplexity (Gen. PPL $\downarrow$) measured with GPT-2 Large and per-sample unigram entropy (Entropy, dataset ground truth: 4.31 for LM1B, 5.44 for OWT).

**Table 1: Generation Performance at 1024 Sampling Steps**

| Model | Paradigm | LM1B Gen. PPL (↓) | LM1B Entropy (4.31) | OWT Gen. PPL (↓) | OWT Entropy (5.44) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| RDLM | Riemannian Diffusion | 268.21 | 4.33 | - | - |
| CANDI | Hybrid Discrete-Continuous | 120.99 | 4.35 | 143.13 | 5.71 |
| MDLM | Masked Discrete Diffusion | 109.21 | 4.32 | 105.15 | 5.63 |
| Duo | Discrete Duality Diffusion | 98.14 | 4.31 | 77.69 | 5.55 |
| **FLM (Ours)** | **Euclidean Continuous Flow** | **96.91** | **4.29** | **62.23** | **5.33** |

**Table 2: Few-Step Distilled Generation Performance (1 to 4 Steps)**

| Dataset | Steps | MDLM + SDTT | MDLM + Di4C | Duo + DCD | Duo + Di4C | **FMLM (Ours)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **LM1B** | 1 | 1429.48 (4.31) | 1217.10 (4.38) | 1224.52 (4.33) | 292.94 (3.79*) | **119.34 (4.16)** |
| | 2 | 602.14 (4.28) | 621.59 (4.37) | 520.08 (4.20) | 247.69 (3.87*) | **110.19 (4.21)** |
| | 4 | 241.01 (4.28) | 247.32 (4.00) | 210.88 (4.23) | 150.67 (4.00) | **98.76 (4.21)** |
| **OWT** | 1 | 1260.86 (5.26) | 1298.80 (5.29) | 5743.29 (6.02) | 370.51 (3.92*) | **168.30 (5.17)** |
| | 2 | 877.22 (5.34) | 758.23 (5.35) | 891.16 (5.41) | 210.22 (4.63*) | **133.29 (5.25)** |
| | 4 | 339.73 (5.38) | 239.27 (5.40) | 250.86 (5.37) | 154.67 (4.85*) | **111.31 (5.26)** |

*(Note: Asterisks denote severe entropy collapse below 4.0 due to pathological token repetitions, artificially masking poor quality.)*

### Ablation Study

**Table 3: Core Design Ablations on the LM1B Benchmark**

| Category | Configuration | Steps | Gen. PPL (↓) | Entropy | Key Takeaways |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **FLM Parameterization & Loss** | Velocity $b_t$, MSE | 1024 | 3801.36 | 4.85 | Full-rank noise induces severe rank bottleneck; fails completely |
| | Denoiser $D_t$, MSE | 1024 | 129.04 | 3.97 | Predicts clean targets but suffers without simplex constraint |
| | Denoiser + Softmax, MSE | 1024 | 120.16 | 4.28 | Simplex projection stabilizes token distribution entropy |
| | **Denoiser + Softmax, CE (Full)** | 1024 | **96.91** | **4.29** | Cross-entropy respects one-hot discrete geometry optimally |
| **Time Reparameterization** | Uniform time $t$ | 1024 | 149.18 | 4.29 | Wastes compute on plateaus and starves critical decision window |
| | Learned entropic time | 1024 | 130.42 | 4.27 | Online estimation improves over uniform but lacks stability |
| | **Decoding error rate $\tau(t)$** | 1024 | **106.98** | **4.30** | Directly aligns sampling steps with cumulative token denoising |
| **Geometry Space** | Riemannian diffusion | 1024 | 268.21 | 4.33 | Manifold constraints increase complexity with lower fidelity |
| | Simplex diffusion | 1024 | 85.07 | 3.76 | Uniform discrete initialization causes severe mode collapse |
| | **Unconstrained Euclidean (Full)** | 1024 | **96.91** | **4.29** | Spherical Gaussian prior provides complete directional coverage |
| **FMLM Distillation Design** | Average velocity $v_{s,t}$, MSE | 1 | 199.01 | 3.93 | Standard continuous consistency loss degrades on discrete data |
| | $\delta$-denoiser + Softmax, MSE | 1 | 181.72 | 4.18 | Simplex constraint prevents collapse but MSE remains suboptimal |
| | **$\delta$-denoiser + Softmax, CE** | 1 | **119.34** | **4.16** | Cross-entropy on the simplex yields an 80-point PPL surge |
| | Without boundary sampling ($p=0$) | 1 | 142.61 | 3.81 | Starves $s=0 \to t=1$ signal, hurting extreme few-step quality |
| | **Boundary sampling ($p=1/32$, Full)** | 1 | **119.34** | **4.16** | Crucial anchor for high-fidelity direct single-step transport |

### Key Findings
- **Failure Modes of Discrete Diffusion**: At 1 or 2 steps, all distilled discrete diffusion baselines suffer from two distinct failure modes: either a severe PPL spike exceeding 1200 due to disconnected, ungrammatical tokens, or an artificial PPL drop achieved exclusively via mode collapse into repetitive phrases (Entropy $< 4.0$). Both originate from the unavoidable factorized transition approximation.
- **Single-Step Parity with 8~16-Step Teachers**: FMLM achieves a 1-step Gen. PPL of 119.34 on LM1B and 168.30 on OWT, matching or exceeding 8-to-16-step distilled discrete models. In conditional prefix continuation on OWT, FMLM attains a 1-step PPL of 141.66, outperforming MDLM+SDTT by $2.6\times$.
- **Combinatorial Logic Modeling**: In 81-step Sudoku generation and puzzle solving, FMLM achieves 39.84% accuracy in a single forward evaluation on held-out puzzles where discrete diffusion baselines collapse to 0.00%, offering a $7.6\times$ wall-clock speedup over autoregressive generation when combined with rejection sampling.

## Highlights & Insights
- **Dispelling Modality Dogma**: The paper firmly challenges the longstanding belief that discrete noising processes are strictly required for discrete sequences. By mathematically showing that discrete diffusion lacks a sample-level deterministic transport map (Proposition 3.5), it cements the fundamental superiority of continuous flow maps in few-step non-autoregressive modeling.
- **The Two-Time Denoiser Formulation**: By unlocking the integral representation of the flow ODE, the authors elegantly bridge continuous Euclidean space transport $X_{s,t}$ with the probability simplex $\delta_{s,t} \in \Delta^{|V|-1}$, uniting flow map consistency with cross-entropy optimization.
- **Clean-Data Look-Ahead Guidance**: Because continuous flow maps provide a differentiable look-ahead $X_{t,1}$ directly to the clean endpoint, reward classifiers and guidance models need only be trained on clean text rather than on all intermediate noisy states, unlocking efficient inference-time steering and terminal-reward RL fine-tuning.

## Limitations & Future Work
- **Higher Embedding Memory Footprint**: Evaluating and backpropagating through the full $|V| \times d$ one-hot projection matrix at each training step increases memory and computation by approximately 30% compared to sparse discrete token embeddings, suggesting the need for sparse gradient updates or structured subword vocabularies.
- **Capacity Gap to Frontier Autoregressive LLMs**: While beating discrete diffusion across all step counts, single-step continuous flows currently lag behind massive autoregressive LLMs on multi-step reasoning and long-context coherence, motivating larger-scale pretraining.

## Related Work & Insights
- **vs MDLM / Duo (Discrete Diffusion LMs)**: Discrete diffusion enforces factorized ancestral transitions that fail catastrophically in few steps; FMLM uses continuous Euclidean transport and exact flow map distillation to eliminate factorization errors entirely.
- **vs CDCD / Diffusion-LM (Continuous Embedding Diffusion)**: Prior continuous methods rely on learned or pretrained latent embeddings prone to dimensional collapse and normalization instability; FLM operates directly on parameter-free one-hot embeddings with principled time reparameterization.
- **vs Consistency Models / MeanFlow (Flow Map Distillation)**: Existing flow map distillation methods rely on Euclidean MSE loss in image domains; this work creates the two-time denoiser to adapt flow map distillation directly to categorical simplex geometry with cross-entropy losses.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Formulates the first simplex-constrained two-time denoiser and flow map framework for discrete language.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorous validation across LM1B, OWT, Sudoku reasoning, classifier guidance, and extensive ablations.
- Writing Quality: ⭐⭐⭐⭐⭐ Mathematically elegant, conceptually lucid, and deeply insightful regarding the discrete-continuous divide.
- Value: ⭐⭐⭐⭐⭐ Unlocks a highly viable, mathematically grounded pathway for ultra-fast, single-step parallel language generation.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Token Time Continuous Diffusion for Language Modeling](https://en.papernotes.org/NeurIPS2026/llm_nlp/token_time_continuous_diffusion_for_language_modeling/)
- [\[NeurIPS 2026\] Coupling Models for One-Step Discrete Generation](https://en.papernotes.org/NeurIPS2026/llm_nlp/coupling_models_for_one_step_discrete_generation/)
- [\[NeurIPS 2026\] LangFlow: Continuous Diffusion Rivals Discrete in Language Modeling](langflow_continuous_diffusion_rivals_discrete_in_language_modeling.md)
- [\[NeurIPS 2026\] Continuous Latent Diffusion Language Model](continuous_latent_diffusion_language_model.md)
- [\[NeurIPS 2026\] DACA-GRPO: Denoising-Aware Credit Assignment for Reinforcement Learning in Diffusion Language Models](https://en.papernotes.org/NeurIPS2026/llm_nlp/daca-grpo_denoising-aware_credit_assignment_for_reinforcement_learning_in_diffus/)

</div>

<!-- RELATED:END -->
