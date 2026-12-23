---
title: >-
  [Paper Note] Self-Conditioned Flow Map Language Models via Fixed-Point Flows
description: >-
  [ICLR 2027][LLM (Other)][Fixed-Point Flows] Formalizes self-conditioning in flow language models as fixed-point iteration to define fixed-point flows and distill FMLM*, achieving state-of-the-art one- and few-step text generation on OpenWebText.
tags:
  - ICLR 2027
  - "LLM (Other)"
  - Fixed-Point Flows
  - Self-Conditioning
  - Flow Map Distillation
date: 2026-12-19
content_hash: f920fc9e6efc2949
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_nlp/self-conditioned_flow_map_language_models_via_fixed-point_flows/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_nlp/self-conditioned_flow_map_language_models_via_fixed-point_flows/) for clean math rendering, diagrams, and cross-venue search.

# Self-Conditioned Flow Map Language Models via Fixed-Point Flows

**Conference**: ICLR 2027  
**arXiv**: [2607.00714](https://arxiv.org/abs/2607.00714)  
**Code**: [https://github.com/Ugness/self-conditioned-fmlm](https://github.com/Ugness/self-conditioned-fmlm)  
**Area**: LLM (Other)  
**Keywords**: flow language models, self-conditioning, fixed-point iteration, flow map distillation, few-step text generation  
**Web**: [https://en.papernotes.org/ICLR2027/llm_nlp/self-conditioned_flow_map_language_models_via_fixed-point_flows/](https://en.papernotes.org/ICLR2027/llm_nlp/self-conditioned_flow_map_language_models_via_fixed-point_flows/)  

## TL;DR
This paper interprets self-conditioning in continuous flow language models as a fixed-point iteration, formulates two-dimensional fixed-point flows whose associated ODEs admit valid flow maps, and distills both dimensions into $\text{FMLM}^\star$ for state-of-the-art one- and few-step text generation on OpenWebText.

## Background & Motivation
Continuous flow language models have emerged as a strong non-autoregressive paradigm for parallel text generation: by learning a denoiser and velocity field over continuous token embeddings, they evolve sequences along a deterministic ODE whose solution operator defines a unique flow map. That property has enabled recent flow map language models (such as FMLM, CFM, and DFM) to distill multi-step flows into one- or few-step generators. In parallel, self-conditioning has become a staple of top-performing continuous flow language models (including ELF and LangFlow), where the denoiser is trained to refine its own clean-data estimate and, at inference time, conditions each flow step on the previous step's denoised output.

Despite its empirical strength, self-conditioning leaves two fundamental gaps. First, why it helps so much remains unclear: when the conditioning variable leaks no extra information beyond the current noisy interpolant, the Bayes-optimal denoising target is unchanged, yet self-conditioning consistently improves sample quality. Second, feeding the previous denoised prediction forward couples an auxiliary conditioning state with the flow state across timesteps. Because the resulting velocity field no longer depends solely on the current flow state and time, it does not directly define a standard ODE flow map—forcing practitioners to choose between the quality of self-conditioning and the speed of few-step flow map distillation.

The authors resolve both issues by reinterpreting self-conditioning at a fixed flow state as an iterative refinement map that contracts toward a fixed point, casting standard self-conditioned sampling as a single-step warm-started approximation. **Core idea: formalize self-conditioned flow language models as two-dimensional fixed-point flows that decouple inner fixed-point refinement from outer ODE evolution, recovering a valid flow map and distilling both dimensions into a one- and few-step flow map language model ($\text{FMLM}^\star$).**

## Method

### Overall Architecture
Starting from a pretrained self-conditioned denoiser $\hat{D}_t(\mathbf{x}, \mathbf{z})$, the framework first views repeated self-conditioned evaluation at a fixed flow state as a fixed-point iteration whose limit defines a conditioning-free fixed-point denoiser $D_t^\star(\mathbf{x})$. Substituting $D_t^\star$ into the velocity field removes cross-step state coupling and yields an ordinary ODE—a fixed-point flow—that admits a valid flow map $X_{s,t}^\star$. Finally, the framework compresses both the inner fixed-point iterations and the outer flow integration into a two-time denoiser $\delta_{s,t}$ via either a two-stage offline route or a single-stage online route, enabling parallel text generation in 1–4 function evaluations.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Pretrained Self-Conditioned Flow LM<br/>Denoiser D_hat(x, z)"] --> B["Fixed-Point Iteration View of Self-Conditioning<br/>Iterate z at fixed (t, x) toward z*"]
    B --> C["Fixed-Point Flows and Decoupling Warm-Start<br/>Define uncoupled ODE via D*(x)"]
    C -->|Offline distill D* / Online K FPIs| D["Dual-Dimension Distillation into Flow Maps<br/>Diagonal anchor + semigroup consistency"]
    D --> E["FMLM* Few-Step Generation<br/>1-4 step parallel text decoding"]
```

### Key Designs

**1. Fixed-Point Iteration View of Self-Conditioning: Explaining Why Self-Conditioning Improves Denoising**

Prior work largely treated self-conditioning as an empirical cross-step feedback trick without explaining why conditioning on the model's own estimate yields better generations. The authors first prove that under the standard self-conditioned regression loss—which averages an unconditioned denoising term and a stop-gradient self-conditioned refinement term—the Bayes-optimal minimizer is identical to the standard ideal denoiser for every on-distribution conditioning input. In finite-capacity training, minimizing both terms simultaneously encourages approximate contractivity with respect to the conditioning input, meaning repeated applications pull imperfect estimates closer to a consistent target.

Holding the flow timestep $t$ and state $\mathbf{x}$ fixed, iterating $\mathbf{z}^{j+1} = \hat{D}_t(\mathbf{x}, \mathbf{z}^j)$ therefore defines a self-correcting fixed-point iteration. Under a contractivity assumption, the iterates converge exponentially to a unique fixed point, inducing a self-conditioning-free fixed-point denoiser:

$$D_t^\star(\mathbf{x}) \coloneqq \mathbf{z}^\star = \hat{D}_t(\mathbf{x}, \mathbf{z}^\star)$$

This reframing separates per-step prediction refinement from temporal flow dynamics. Empirically, on both ELF and LangFlow, relative distance to the fixed point decays steadily across iterations, while running additional iterations lowers generative perplexity and visibly fixes grammatical and contextual inconsistencies.

**2. Fixed-Point Flows and Decoupling Warm-Start Sampling: Recovering an Ordinary ODE**

Conventional self-conditioned sampling prevents standard flow map distillation because the velocity at step $t_i$ depends on the previous step's denoised estimate $\hat{\mathbf{z}}_{t_i}$, entangling two evolving states. Replacing the auxiliary conditioning state with its inner fixed point $D_t^\star(\mathbf{x}_t)$ eliminates the external dependency and defines a fixed-point flow:

$$\dot{\mathbf{x}}_t = b_t^\star(\mathbf{x}_t) = \frac{D_t^\star(\mathbf{x}_t) - \mathbf{x}_t}{1 - t}$$

Because $b_t^\star$ depends only on $(t, \mathbf{x}_t)$, the generative dynamics reduce to an ordinary ODE. Under this two-dimensional view—outer flow time $t$ and inner fixed-point iterations $j$—initializing every flow step from zero ($\hat{\mathbf{z}}_{t_i}^0 = \mathbf{0}$) constitutes cold-start sampling, whereas initializing from the previous step's fixed point constitutes warm-start sampling. Conventional self-conditioned generation is simply single-iteration warm-start sampling. Thus, cross-step state coupling is a sampling heuristic for faster convergence rather than an intrinsic property of self-conditioned flows: with 1 iteration, warm-start outperforms cold-start, but with 100 damped Picard iterations their perplexity-entropy frontiers coincide. Moreover, distilling the self-conditioned ELF teacher via consistency deep equilibrium (CDEQ) distillation produces a self-conditioning-free model ($\text{ELF}^\star$) that matches the teacher's 32-step frontier.

**3. Dual-Dimension Distillation into Fixed-Point Flow Maps: Compressing Both Iterations and Flow Steps**

Since a fixed-point flow is governed by an ordinary ODE, it defines a unique flow map $X_{s,t}^\star$ satisfying the semigroup composition law $X_{s,t}^\star = X_{u,t}^\star \circ X_{s,u}^\star$. Following recent flow map parameterizations that keep outputs on the clean-data manifold, the authors parameterize $X_{s,t}^\star$ through a two-time denoiser $\delta_{s,t}(\mathbf{x}) = \mathbf{x} + (1-s)v_{s,t}(\mathbf{x})$, yielding the transport rule:

$$X_{s,t}^\star(\mathbf{x}) = \frac{1-t}{1-s}\mathbf{x} + \frac{t-s}{1-s}\delta_{s,t}(\mathbf{x})$$

Learning the fixed-point flow map then reduces to enforcing two identities: a diagonal boundary condition $\delta_{t,t}(\mathbf{x}) = D_t^\star(\mathbf{x})$ and an off-diagonal semigroup consistency identity $\delta_{s,t}(\mathbf{x}) = \gamma \delta_{s,u}(\mathbf{x}) + (1-\gamma)\delta_{u,t}(X_{s,u}^\star(\mathbf{x}))$ with $\gamma = \frac{(1-t)(u-s)}{(1-u)(t-s)}$. The authors realize this via two distillation routes. The offline route first trains $\text{ELF}^\star$ with CDEQ to supply exact single-pass $D_t^\star$ targets, and then trains $\text{FMLM}^\star$ on top. The online route skips training $\text{ELF}^\star$ altogether and estimates $D_t^\star$ on the fly using $K$ cold-start teacher iterations (e.g., $K=8$), jointly compressing both dimensions in a single training stage.

### Loss & Training
$\text{FMLM}^\star$ is trained by summing two equally weighted MSE losses: a diagonal loss anchoring $\delta_{t,t}(I_t)$ to $D_t^\star(I_t)$ (sampled with probability 0.4 for offline and 0.5 for online distillation) and an off-diagonal semigroup loss against stop-gradient student targets (with $1/32$ of off-diagonal pairs fixed to $(0,1)$). Time samples follow the teacher's logit-normal marginal $(\mu, \nu) = (-1.5, 0.8)$, and the midpoint $u$ is chosen at the percentile (CDF) midpoint between $s$ and $t$. For offline $\text{ELF}^\star$, CDEQ runs 20 Anderson-accelerated iterations (history 3, mixing 0.9, regularization $10^{-4}$) from zero without gradients to obtain $\mathbf{z}^\star$, combining endpoint regression ($\lambda_1=0.8$) and adjacent consistency ($0.2$), plus direct $\mathbf{z}^0 \to \mathbf{z}^\star$ regression with probability 0.25. The backbone is ELF-B with its T5 encoder replaced by pretrained GPT-2 Large last hidden states for tokenizer parity; its four time prefix tokens are split evenly between $s$ and $t$, and the self-conditioning guidance weight $w$ is drawn log-uniformly from $[0.5, 5.0]$. Models train for 5 epochs (global batch size 512) on 8 NVIDIA B200 GPUs using Muon (peak LR 0.002, 0.5-epoch warmup) and EMA decay 0.9999; 2- and 4-step inference uses $\gamma$-sampling with $\gamma=0.75$ and $1.0$.

## Key Experimental Results

### Main Results
All experiments are conducted on OpenWebText (sequence length 1024 tokens), evaluating generative perplexity (gPPL ↓) with GPT-2 Large alongside per-sample unigram entropy (data entropy is 5.44 nats; low gPPL is only meaningful when entropy remains near data level). Table 1 reports 1-, 2-, and 4-step generation over 1024 samples (note that DFM's 1-step gPPL of 5.33 suffers severe entropy collapse at 0.26 nats):

| Step | Metric | Duo (DCD) | Duo (Di4C) | MDLM (SDTT) | MDLM (Di4C) | FMLM (PSD) | FMLM (ESD) | DFM | $\text{FMLM}^\star$ (Online) | $\text{FMLM}^\star$ (Offline) |
|------|--------|-----------|------------|-------------|-------------|------------|------------|-----|-----------------------------|------------------------------|
| 1 | gPPL ↓ | 5743.29 | 370.51 | 1260.86 | 1298.80 | 168.30 | 180.29 | 5.33* | 117.89 | **113.91** |
| 1 | entropy | 6.02 | 3.92 | 5.26 | 5.29 | 5.17 | 4.91 | 0.26* | 5.39 | 5.37 |
| 2 | gPPL ↓ | 891.16 | 210.22 | 877.22 | 758.23 | 133.29 | 152.83 | 108.91 | 98.96 | **93.66** |
| 2 | entropy | 5.41 | 4.63 | 5.34 | 5.35 | 5.25 | 5.03 | 5.15 | 5.47 | 5.46 |
| 4 | gPPL ↓ | 250.86 | 154.67 | 339.73 | 239.27 | 111.31 | 122.32 | 77.08 | 80.26 | **73.86** |
| 4 | entropy | 5.37 | 4.85 | 5.38 | 5.40 | 5.26 | 5.10 | 5.27 | 5.44 | 5.35 |

To test whether moving closer to the fixed point directly improves sample quality, the authors sweep the number of fixed-point iterations (FPIs) per flow step on ELF (32 steps) and LangFlow (64 steps) over 256 samples with warm-start undamped Picard iterations:

| Model (Flow Steps) | Metric | 1 FPI | 2 FPIs | 3 FPIs | 4 FPIs | 5 FPIs |
|--------------------|--------|-------|--------|--------|--------|--------|
| ELF (32 steps) | gPPL ↓ | 101.19 | 66.50 | 56.67 | 50.25 | **46.31** |
| ELF (32 steps) | entropy | 5.51 | 5.42 | 5.37 | 5.33 | 5.31 |
| LangFlow (64 steps) | gPPL ↓ | 77.26 | 57.99 | 52.63 | 49.37 | **47.27** |
| LangFlow (64 steps) | entropy | 5.49 | 5.42 | 5.40 | 5.38 | 5.36 |

### Ablation Study
The table below compares online distillation across varying teacher FPI budgets against two-stage offline distillation on OpenWebText (1024 samples):

| Config | 1-step gPPL (ent) | 2-step gPPL (ent) | 4-step gPPL (ent) | Training Time | Note |
|--------|-------------------|-------------------|-------------------|---------------|------|
| Online (1 FPI) | 176.31 (5.47) | 149.51 (5.53) | 120.35 (5.46) | 18h | Single cold-start pass; no self-conditioned refinement |
| Online (2 FPIs) | 141.97 (5.42) | 115.25 (5.50) | 89.32 (5.44) | 18h | Large drop across all step counts at negligible cost |
| Online (4 FPIs) | 123.28 (5.41) | 101.27 (5.48) | 81.27 (5.45) | 20h | Further gains; 4-step gPPL nears 80 |
| Online (8 FPIs) | 117.89 (5.39) | 98.96 (5.47) | 80.26 (5.44) | 23h | Best compute-quality trade-off (72% less time than offline) |
| Online (16 FPIs) | 116.63 (5.37) | 98.61 (5.46) | 82.50 (5.44) | 32h | Diminishing returns; 4-step gPPL slightly degrades |
| Offline ($\text{ELF}^\star$ + $\text{FMLM}^\star$) | **113.91** (5.37) | **93.66** (5.46) | **73.86** (5.35) | 82h | Best overall quality across all step budgets |

### Key Findings
- **Inner fixed-point refinement drives substantial quality gains**: Increasing FPIs from 1 to 5 cuts gPPL from 101.19 to 46.31 on ELF and from 77.26 to 47.27 on LangFlow while keeping entropy near 5.44 nats; qualitative inspection at $t=0.25$ shows early iterations repair syntax and later iterations sharpen topical coherence.
- **Self-conditioning is removable without degradation and distillable into flow maps**: With 100 damped Picard iterations, cold-start matches warm-start on the gPPL-entropy frontier; CDEQ-distilled $\text{ELF}^\star$ matches the 32-step self-conditioned ELF teacher without any self-conditioning input, and 8-step $\text{FMLM}^\star$ approaches the 32-step ELF frontier.
- **Online FPI budget exhibits a clear sweet spot**: Scaling online FPIs from 1 to 8 improves 1-, 2-, and 4-step gPPL by 58.42, 50.55, and 40.09 points while raising training time only from 18h to 23h (versus 82h offline), whereas 16 FPIs increases cost to 32h and slightly worsens 4-step gPPL.

## Highlights & Insights
- **Turning an empirical trick into a clean mathematical object**: Rather than treating self-conditioning as an opaque heuristic, the paper proves that the self-conditioned loss induces approximate contractivity and casts conventional sampling as a one-step warm-started fixed-point solver. This single abstraction explains why self-conditioning works, why it conflicted with flow maps, and how to decouple it cleanly.
- **Orthogonal compression along two axes**: Separating inner fixed-point refinement from outer ODE integration unlocks flexible distillation trade-offs—practitioners can either maximize accuracy via two-stage offline distillation (CDEQ + semigroup) or cut training cost by 72% with online 8-FPI distillation while still beating all prior baselines at 1 and 2 steps.
- **Transferable recipe for stateful generative models**: Any diffusion or flow architecture that relies on self-conditioning, recurrent hidden states, or iterative feature refinement (in images, video, or biomolecules) can apply the same two-step blueprint—define the inner fixed-point ODE, then jointly distill fixed-point convergence and trajectory integration.

## Limitations & Future Work
- **Dependence on a pretrained self-conditioned teacher**: As the authors note, both offline and online routes require a separately trained self-conditioned flow teacher; end-to-end self-distillation that jointly learns the self-conditioned, fixed-point, and two-time denoisers directly from data remains open.
- **Narrow evaluation scope**: Experiments are restricted to unconditional text generation on OpenWebText measured by GPT-2 Large gPPL and unigram entropy, leaving conditional generation, instruction following, downstream benchmarks, and non-text modalities untested.
- **Approximate contractivity in practice**: Theoretical convergence assumes strict contractivity, whereas neural denoisers only satisfy it approximately (requiring damping $\alpha=0.3$ or Anderson acceleration for long iterations, and showing slight degradation at 16 undamped online FPIs); explicitly regularizing contractivity during teacher training is a natural next step.

## Related Work & Insights
- **vs FMLM (Lee et al., 2026) / DFM (Potaptchik et al., 2026)**: Both distill flow maps without self-conditioning, missing its quality gains (and DFM collapses to 0.26 entropy at 1 step); by formulating fixed-point flows, $\text{FMLM}^\star$ brings self-conditioning into flow map distillation and outperforms FMLM across 1–4 steps while preserving data-level entropy.
- **vs ELF (Hu et al., 2026) / LangFlow (Chen et al., 2026)**: These models demonstrate strong multi-step (32–64 step) self-conditioned text generation but do not explain self-conditioning theoretically or support 1–4 step distillation; this work analyzes them as implicit fixed-point solvers and compresses ELF into a few-step flow map.
- **vs Gulrajani & Hashimoto (2023) / FPDM (Bai & Melas-Kyriazi, 2024)**: Gulrajani & Hashimoto qualitatively noted a fixed-point interpretation of self-conditioning and FPDM introduced fixed-point iterations into image diffusion denoisers; this paper formalizes contractivity and error bounds, decouples inner refinement from outer flow evolution, and enables flow map distillation.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Cleanly formalizes self-conditioning as fixed-point iteration and unlocks flow map distillation for self-conditioned flows
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Well-structured validation of theory, cold/warm starts, and online/offline distillation, though limited to unconditional OpenWebText
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp mathematical exposition organized tightly around four clear research questions
- Value: ⭐⭐⭐⭐⭐ Bridges high-quality self-conditioned flow language models with one- and few-step flow map generation, with broad cross-modal applicability

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] On Trajectory-Aware Training for Masked Diffusion Language Models](on_trajectory-aware_training_for_masked_diffusion_language_models.md)
- [\[ICLR 2027\] Fine-Tuning Diffusion Language Models with Context Selection and Target Weighting](fine-tuning_diffusion_language_models_with_context_selection_and_target_weightin.md)
- [\[ICLR 2027\] Clock Diffusion: Efficient Semi-Autoregressive Continuous Diffusion Language Models](clock_diffusion_efficient_semi-autoregressive_continuous_diffusion_language_mode.md)
- [\[ICLR 2027\] Learned Relay Representations for Forward-Thinking Discrete Diffusion Models](learned_relay_representations_for_forward-thinking_discrete_diffusion_models.md)
- [\[ACL 2025\] Theme-Explanation Structure for Table Summarization Using Large Language Models](../../ACL2025/llm_nlp/theme-explanation_structure_for_table_summarization_using_large_language_models_.md)

</div>

<!-- RELATED:END -->
