---
title: >-
  [Paper Note] When Do Discrete Actions Make Good Continuous Controllers?
description: >-
  [ICLR 2027][Robotics & Embodied AI][Discrete Flow Matching] Systematic comparison of continuous and discrete action heads showing that simple uniform-bin discrete flow and guided discrete regression match or surpass continuous flow matching by improving reactivity and eliminating factorization error.
tags:
  - ICLR 2027
  - Robotics & Embodied AI
  - Discrete Action Representation
  - Vision-Language-Action Models
  - Discrete Flow Matching
  - Factorization Error
  - Classifier-Free Guidance
date: 2026-12-19
content_hash: 964830d41fe748c0
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/robotics/when_do_discrete_actions_make_good_continuous_controllers/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/robotics/when_do_discrete_actions_make_good_continuous_controllers/) for clean math rendering, diagrams, and cross-venue search.

# When Do Discrete Actions Make Good Continuous Controllers?

**Conference**: ICLR 2027  
**arXiv**: [2610.20429](https://arxiv.org/abs/2610.20429)  
**OpenReview**: [https://openreview.net/forum?id=c62T490HwA](https://openreview.net/forum?id=c62T490HwA)  
**Area**: Robotics  
**Keywords**: Discrete Action Representation, Vision-Language-Action Models, Discrete Flow Matching, Factorization Error, Classifier-Free Guidance  
**Web**: [https://en.papernotes.org/ICLR2027/robotics/when_do_discrete_actions_make_good_continuous_controllers/](https://en.papernotes.org/ICLR2027/robotics/when_do_discrete_actions_make_good_continuous_controllers/)  

## TL;DR
Through an architecture-matched study spanning single-task policies and multi-task VLA models, this paper shows that simple uniform-bin discrete action prediction matches or outperforms continuous flow matching and regression once factorization error is mitigated via discrete flow iterative refinement or classifier-free guidance.

## Background & Motivation
Modern robot learning targets high-precision, diverse manipulation, and the prevailing consensus holds that robotic policies and vision-language-action (VLA) models (such as $\pi_0$, $\pi_{0.5}$, Diffusion Policy, and GR00T N1) should output continuous-valued actions at deployment. Continuous generative heads like flow matching and diffusion are assumed to avoid quantization loss while capturing multimodal demonstration distributions. At the same time, frontier AI models across text, vision, and audio operate almost exclusively on discrete tokens, and robotics is increasingly adopting language-model capabilities such as test-time reasoning, self-correction, and long-term memory.

This creates a central tension: do robot actions fundamentally require continuous prediction because physical control is continuous, or can discrete tokens support precise continuous control in their own right? Prior skepticism toward discrete heads centered on two assumptions—that binning introduces an insurmountable precision bottleneck, and that discrete actions only help as a convenient interface to pretrained VLM tokenizers. Yet earlier comparisons often confounded action representation with different backbones, training recipes, or hybrid continuous-offset heads (e.g., Behavior Transformer), leaving the isolated roles of representation (continuous vs. discrete) and inference computation (single-pass vs. iterative) unresolved.

To separate these factors cleanly, the authors evaluate a 2×2 matrix of pure action heads—Continuous Regression (CR), Continuous Flow (CF), Discrete Regression (DR), and Discrete Flow (DF)—under shared backbones, data mixtures, and parameter budgets, paired with closed-loop rollouts and fine-grained offline diagnostics. **Core idea: discrete action prediction is not limited by quantization precision—in fact, categorical heads preserve sharper temporal variation and stronger state responsiveness than continuous heads; their real bottleneck is factorization error from independent token decoding, which discrete flow refinement and classifier-free guidance (CFG) resolve without requiring explicit geometric priors or complex structured tokenizers.**

## Method

### Overall Architecture
The paper establishes an architecture-matched 2×2 action-head comparison and diagnostic framework. All policies share the same observation encoder (from-scratch state encoders for single-task RoboMimic; a PaliGemma-3B backbone initialized from $\pi_0$ weights and fully fine-tuned with a 2-block, 64-query resampler for multi-task VLA policies) and a separate 8-block action Transformer head (width 1536, 12 attention heads, MLP width 6144), varying only the action representation (continuous reals vs. uniform discrete bins) and inference procedure (one-pass vs. multi-step iterative flow). Beyond closed-loop evaluation, the study systematically diagnoses control performance along three axes: temporal variation and state responsiveness, factorization error under iterative refinement and guidance, and explicit geometric priors versus learned bin representations.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Observation Input o<br/>Images + Language + Proprioception"] --> B["Shared Backbone & Resampler<br/>64 Condition Tokens"]
    B --> C["Matched Action-Head Comparison & Uniform Binning<br/>CR / CF / DR / DF 2x2 Matrix"]
    C --> D["Temporal Variation & State Responsiveness Diagnostics<br/>Jerk Ratio & 2-Wasserstein Disturbance Analysis"]
    C --> E["Discrete Flow Refinement & Classifier-Free Guidance<br/>Mitigating Independent-Token Factorization Error"]
    C --> F["Geometric Priors, Structured Tokenizers & Implicit Bin Geometry<br/>Metric Path / nFSQ / RVQ / FAST / Embedding Probes"]
    D --> G["Closed-Loop Control & Mechanistic Findings<br/>RoboMimic / RoboCasa / LIBERO / Real Robot"]
    E --> G
    F --> G
```

### Key Designs

**1. Matched Action-Head Comparison & Uniform Binning: Isolating representation from iterative computation**

To prevent backbone differences or hybrid residual heads from confounding the comparison, the authors evaluate four pure action heads under identical inputs and Transformer capacity: Continuous Regression (CR) predicts a real-valued chunk $\mathbf{a}_{1:H} \in \mathbb{R}^{H \times M}$ in one pass under MSE; Continuous Flow (CF) integrates a learned velocity field from Gaussian noise over $N$ Euler steps; Discrete Regression (DR) outputs per-coordinate categorical logits in one pass and decodes via argmax; and Discrete Flow (DF) iteratively updates a corrupted token chunk from a uniform discrete source over $N$ steps. Primary experiments use relative end-effector (EEF) actions measured from the EEF pose at prediction time ($H=24$, $M=7$ for VLA: 3D translation, 3D axis-angle rotation, and binary gripper; 6D rotation for RoboMimic), supplemented by delta EEF, absolute EEF, and relative joint-space ablations.

The default discrete representation uses the simplest per-coordinate uniform scalar quantization: after quantile normalization and clipping, each coordinate range $[\ell_i, u_i]$ is divided into $B=512$ equal bins of width $\Delta_i = (u_i - \ell_i)/B$ and flattened into a sequence $\mathbf{z} \in [B]^L$ of length $L=HM$, with decoding returning bin centers. Because every token sequence decodes validly without grammar constraints, this clean codec directly tests whether raw categorical binning compromises continuous control precision.

**2. Temporal Variation & State Responsiveness Diagnostics: Explaining why discrete heads act more sharply**

Validation $L_2$ reconstruction error alone cannot explain why DR consistently beats CR in closed-loop rollouts even when its $L_2$ error is comparable or slightly higher. The paper therefore introduces two control-dynamics diagnostics. First, within-chunk temporal variation is quantified via the third-order time difference (jerk) of EEF translation and the predicted-to-expert jerk ratio:

$$\mathrm{Jerk}(\mathbf{a}_{1:H}) = \frac{1}{H-3}\sum_{h=1}^{H-3}\left\|\Delta^3 \mathbf{a}_h^{\mathrm{tr}}\right\|_2, \qquad R_{\mathrm{jerk}} = \frac{\mathrm{Jerk}(\hat{\mathbf{a}}_{1:H})}{\mathrm{Jerk}(\mathbf{a}_{1:H})}$$

A ratio $R_{\mathrm{jerk}} < 1$ indicates temporal oversmoothing. Empirically, CR exhibits $R_{\mathrm{jerk}}$ well below 1 while DR stays near or slightly above 1, and DF achieves lower EEF error than CF in the 0–5 mm fine-motion regime and early chunk steps. Controlled synthetic function-fitting experiments confirm the mechanism: CR achieves ~250× lower error on a smooth high-frequency sine wave, but on a steep square wave DR and DF decisively outperform continuous heads (DR achieves 3.2× lower MSE than CR), because categorical logits can vary smoothly while argmax decoding produces crisp jumps.

Second, the authors measure state responsiveness and disturbance stability. Across held-out trajectory frame pairs separated by lag $k$, state responsiveness is the ratio of median policy mean-chunk shift to expert chunk shift, $\rho_\pi(k) = \operatorname{median}\|\Delta\mu_\pi\| / \operatorname{median}\|\Delta\mathbf{a}^\star\|$. Disturbance stability injects one-step Gaussian action perturbations in simulation and computes the relative excess empirical 2-Wasserstein distance over the same-state sampling floor, $R_\pi(\epsilon) = (T_\pi(\epsilon)-F_\pi)/F_\pi$. Continuous heads under-respond to state changes (at lag 4, $\rho_\pi$ is 0.58 for CR and 0.63 for CF), whereas DR tracks the expert most closely (0.94) at the cost of high disturbance sensitivity ($R_\pi(0.1)=2.13$). DF strikes the best balance, retaining flow-level disturbance stability ($R_\pi(0.1)=0.19$) while staying more responsive than CF (0.70).

**3. Discrete Flow Refinement & Classifier-Free Guidance: Mitigating independent-token factorization error**

DR's responsiveness comes with a structural drawback: single-pass decoding factorizes the chunk distribution as $p_\theta^{\mathrm{DR}}(\mathbf{z}\mid o) = \prod_{j=1}^L p_{\theta,j}^{\mathrm{DR}}(z_j\mid o)$. When an observation admits multiple valid modes (such as moving continuously vs. moving then holding in RoboCasa, or passing left vs. right in Push-T), independent per-position choices can stitch together incompatible tokens across time steps or coordinates even when every marginal is accurate—a failure mode termed factorization error. The authors quantify this via a Gaussian-smoothed separated-mode detector (peaks $\ge 8$ bins apart, valley $\le 50\%$ of the smaller peak, each peak $\ge 10\%$ mass) alongside the central-90% translation interval width $W_{90}$ across repeated draws.

Two complementary mechanisms resolve this inconsistency. First, classifier-free guidance (CFG) drops the observation condition with probability 0.1 during training (replacing it with a learned null condition $\emptyset$) and sharpens each token distribution at inference with weight $\lambda$:

$$p_{\theta,j}^{\mathrm{CFG}}(k \mid o) \propto p_{\theta,j}(k \mid o)^{1+\lambda}\, p_{\theta,j}(k \mid \emptyset)^{-\lambda}$$

By suppressing competing modes, CFG lifts single-pass DR success on RoboCasa from 27.1% to 49.2% at $\lambda=2$ (and 50.8% at $\lambda=3.5$) without meaningfully reducing offline EEF error, confirming that gains stem from joint consistency rather than single-point accuracy. Second, Discrete Flow (DF) performs $N$-step iterative refinement under schedule $\alpha(t)=t^3$: starting from uniform noise $\mathbf{z}_{t_0}$, each step samples clean-token proposals $\tilde{z}_{n,j} \sim p_{\theta,j}^{\mathrm{DF}}(\cdot \mid \mathbf{z}_{t_n}, t_n, o)$ and replaces each position with probability $\eta_n = (\alpha_{n+1}-\alpha_n)/(1-\alpha_n)$. Conditioning subsequent steps on previously updated tokens coordinates choices across the chunk, cutting mean ambiguous tokens per chunk by 5.28× relative to DR (below 1 at NFE $\ge 10$) and reaching the top RoboCasa success of 53.9%.

**4. Geometric Priors, Structured Tokenizers & Implicit Bin Geometry: Testing whether explicit structure helps**

Because uniform binning treats action bins as unordered categories, the paper tests whether injecting metric distance or compressive tokenization improves control. For geometric priors, DR is equipped with distance-kernel soft cross-entropy ($\tau=0.0025$), while DF replaces the uniform mixture corruption path with a Gibbs metric-induced path $q_t^{\mathrm{metric}}(z_{t,j} \mid z_j) \propto \exp[-\beta(\alpha(t))\,d(z_{t,j}, z_j)]$ paired with kinetic-optimal discrete flow (KO-DFM) decoding rates. For tokenization, the authors benchmark equal-frequency quantile bins, Finite Scalar Quantization (nFSQ), Residual Vector Quantization (RVQ), and DCT-based FAST on RoboCasa.

None of these structured alternatives surpasses plain uniform-bin mixture-path DF (53.9%): the best metric-path DF reaches 52.8%, nFSQ reaches 52.4%, FAST DF reaches 46.2%, and RVQ reaches 38.2% (while FAST DR suffers 0% valid decodes due to sequence-grammar violations). Probing the centered final-layer output embeddings of real-robot bimanual DR and DF models across 222 occupied bins explains why: adjacent bins exhibit mean cosine similarities of 0.37 (DR) and 0.40 (DF) ($p=0.0005$ under permutation tests), 88% (DR) and 100% (DF) of bins have an immediate neighbor as their nearest embedding, and PC1 tracks bin index with Spearman $\rho = 0.81$ (DR) and $0.84$ (DF). Discrete heads thus spontaneously learn local ordinal geometry from data, diminishing the marginal benefit of explicit metric encoding.

### Loss & Training
- **Data mixture**: Multi-task VLA policies train on a unified 8-source mixture (six RoboCasa365 splits including MimicGen, LIBERO-plus, and DROID) sharing a 7D relative Franka EEF action space and single quantile-normalization statistics. Sampling weights scale with the square root of filtered frame counts (with MimicGen capped at DROID's size), and 2% of episodes per source are held out for offline diagnostics.
- **Head objectives**: CR minimizes chunk MSE; CF minimizes velocity-matching MSE along the linear interpolant $I_t = (1-\alpha(t))\epsilon + \alpha(t)\mathbf{a}_{1:H}$; VLA DR uses distance-smoothed cross-entropy (hard cross-entropy on Push-T); DF minimizes clean-token cross-entropy on mixture-corrupted chunks with schedule $\alpha(t)=t^3$.
- **Optimization & evaluation**: All four VLA heads have matched size (367M–371M parameters excluding the 2.92B backbone) and train for 150k steps with global batch size 512 (8×B200 GPUs), AdamW (lr $7.5\times 10^{-5}$, $\beta=(0.9,0.95)$, weight decay $10^{-4}$, linear warmup and cosine decay to 0.1×, gradient clip 1, bf16), and 0.1 condition dropout for CFG. Evaluation selects the best of the last five checkpoints (110k–150k) over 5 seeds with open-loop chunk execution and replanning every 24 steps.

## Key Experimental Results

### Main Results
Closed-loop RoboCasa success rates (%, mean ± std over 5 seeds) across action parameterizations, action spaces, and backbone settings, alongside offline EEF prediction error on DROID and LIBERO-plus:

| Benchmark / Setting | CR | CF | DR | DF |
|---|---|---|---|---|
| RoboCasa ($\pi_0$ fine-tuned, Relative EEF, main) | 38.8 ± 3.3 | 52.7 ± 3.4 | 49.2 ± 1.4 | **53.9 ± 1.2** |
| RoboCasa (Delta EEF) | 37.3 ± 1.8 | 50.2 ± 3.5 | 50.2 ± 2.9 | **51.6 ± 2.6** |
| RoboCasa (Absolute EEF) | 17.4 ± 3.1 | 39.0 ± 2.1 | 46.8 ± 1.9 | **47.0 ± 1.3** |
| RoboCasa (Relative Joint Space) | 38.1 ± 2.6 | 51.9 ± 2.8 | 49.8 ± 1.9 | **54.3 ± 1.5** |
| RoboCasa ($\pi_{0.5}$ fine-tuned backbone) | 42.4 ± 1.2 | 58.2 ± 2.4 | 55.8 ± 3.1 | **60.2 ± 1.9** |
| RoboCasa ($\pi_0$ frozen backbone) | 10.2 ± 0.6 | **13.4 ± 0.6** | 10.2 ± 1.0 | 11.2 ± 0.8 |
| DROID offline EEF error (mm, ↓) | 21.60 | 26.60 | 25.09 | **19.67** |
| LIBERO-plus offline EEF error (mm, ↓) | 9.88 | 7.23 | **2.53** | 2.90 |

The same ordering holds in from-scratch single-task RoboMimic tasks (Can, Square, Tool Hang, Transport) and real-world VLA rollouts (throwing bottles into bins, opening pen caps, turning mugs upright) reported in Fig. 1: DF matches or slightly exceeds CF, while DR consistently outperforms CR.

### Ablation Study
Key RoboCasa ablations across decoding paradigms (AR vs. DR vs. DF), CFG weights, structured tokenizers, and metric-induced paths:

| Config | Metric (RoboCasa SR %) | Note |
|---|---|---|
| DF (uniform bins + mixture path, CFG 2) | **53.9 ± 1.2** | Best overall; 18.2 mm EEF error (52.3% / 14.1 mm at CFG 0) |
| DF + metric path (bin-progress, $p=1$) | 52.8 | Explicit distance corruption; does not surpass mixture-path DF |
| DF + metric path (entropy-progress, $p=2$) | 4.6 | Poor clock/exponent pairing causes severe collapse |
| DF + nFSQ tokenizer (CFG 2, NFE 5) | 52.4 ± 1.4 | Closest structured tokenizer to uniform-bin DF |
| DF + frequency bins + metric path (CFG 2, NFE 20) | 51.8 ± 1.6 | Plain frequency-bin mixture-path DF is 46.0 ± 1.6% |
| DF + FAST tokenizer (CFG 2, NFE 20) | 46.2 ± 2.6 | Only 25–40% valid decodes during training |
| DF + RVQ tokenizer (CFG 2, NFE 50) | 38.2 ± 1.6 | Requires higher NFE and trails substantially |
| DR (uniform bins, CFG 0 → CFG 2) | 27.1 → 49.2 | CFG eliminates factorization error (+22.1 pts; 50.8% at $\lambda=3.5$) |
| DR (frequency bins, CFG 0) | 49.8 ± 2.9 | Strongly outperforms unguided uniform DR, still below best DF |
| Temporal AR (uniform bins, CFG 0 → CFG 2) | 42.8 → 48.3 | 24 sequential steps; beats DR without CFG, trails DR & DF with CFG |

### Key Findings
- **Mitigating factorization error drives discrete policy gains**: Raising guidance from CFG 0 to CFG 2 boosts single-pass DR on RoboCasa from 27.1% to 49.2% (lifting composite-seen and composite-unseen from ~10–12% to 34.8% and 39.4%). DF cuts mean ambiguous tokens per chunk from DR's 3.01 down to 0.57 at NFE 10 and 0.22 at NFE 20, achieving 52.3% even without guidance.
- **DF is far more robust than CF at low inference budgets**: Under CFG 2, CF collapses to 0.3 ± 0.3% at NFE 2 and 41.9 ± 1.7% at NFE 5 before recovering to 52.4% at NFE 10, whereas DF stays consistently between 52.3% and 53.6% across NFE 2 to 100.
- **Action diversity does not explain flow-head superiority**: Applying CFG 2 shrinks proposal width $W_{90}$ and ground-truth coverage across DF, CF, and DR while improving closed-loop success for all three; likewise, DF improves from NFE 5 to 20 while across-draw diversity remains nearly flat, showing that within-sample coherence matters more than preserving full multimodal spread.
- **Discrete heads degrade far less under absolute actions**: Switching from relative to absolute EEF actions drops CF by 13.7 points and CR by 21.4 points, compared with only 2.4 points for DR and 6.9 points for DF.

## Highlights & Insights
- **Control-dynamics diagnostics overturn the "reconstruction error equals precision" intuition**: Moving beyond offline $L_2$ error to jerk ratio, 0–5 mm fine-motion error, state responsiveness $\rho_\pi(k)$, and 2-Wasserstein disturbance stability $R_\pi(\epsilon)$—backed by smooth-sine vs. square-wave synthetic controls—cleanly separates why categorical heads preserve crisp transitions while flow heads preserve stability.
- **Unifying robot action prediction with discrete diffusion language models via factorization error**: Framing discrete control failure around cross-step and cross-coordinate token incompatibility clarifies why CFG (sharpening marginals) and DF (iterative conditional self-correction) act as complementary remedies.
- **Practical simplicity of uniform scalar bins**: Output-weight cosine and PCA probes demonstrate that discrete heads learn local ordinal bin geometry automatically, making grammar-free uniform binning plus discrete flow a strong, low-complexity default for unified token-based VLAs.

## Limitations & Future Work
- **Weak performance under a frozen backbone**: When the $\pi_0$ backbone is frozen and only the resampler and action head are trained, all four heads drop to 10%–13% on RoboCasa and CF (13.4%) slightly edges out DF (11.2%), indicating that discrete heads rely on end-to-end representation adaptation.
- **Unexplained unguided DR gain from frequency bins**: Equal-frequency quantile bins lift unguided DR from 27.1% to 49.8% despite higher per-token entropy; the authors note that a concrete mechanistic explanation for why frequency bins help low-compute single-pass decoding remains open.
- **Consistency-oriented action tokenization**: Existing tokenizers tested here (nFSQ, RVQ, FAST) optimize reconstruction compression rather than joint predictability; designing tokenizers explicitly to reduce factorization error under low-NFE discrete flow is a promising next step.

## Related Work & Insights
- **vs $\pi_0$ / $\pi_{0.5}$ / Diffusion Policy (Continuous flow & diffusion policies)**: Continuous generative heads avoid MSE mode-averaging but still suffer from mild fine-motion oversmoothing, state under-responsiveness, and low-NFE instability under CFG; this paper shows uniform-bin discrete flow matches or slightly beats continuous flow under matched backbones with much stronger low-NFE robustness.
- **vs Behavior Transformer / OpenVLA / FAST (Hybrid & autoregressive discrete policies)**: Behavior Transformer relies on continuous residual offsets to compensate for quantization, while OpenVLA and FAST rely on sequential autoregressive decoding or fragile compressed grammars (0% valid parallel DR decodes); this work demonstrates that pure uniform bins achieve high precision without continuous offsets and that parallel DF outperforms 24-step temporal AR.
- **vs Pan et al. (2026) (Regression vs. flow control analysis)**: Prior analysis showed that continuous flow heads perform iterative self-correction and adhere tightly to training data; this paper extends the comparison to discrete heads and reveals a mirror-image role for iterative computation—countering oversmoothing in continuous heads while eliminating factorization error in discrete heads.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Decisively challenges the consensus that high-precision robot control requires continuous action heads, attributing discrete head behavior to responsiveness and factorization error.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Exceptionally rigorous controls spanning from-scratch single-task RL/IL, multi-task VLA simulation, real-robot rollouts, multiple action spaces, backbones, tokenizers, synthetic targets, and embedding probes.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear narrative progression, hypothesis-driven quantitative diagnostics, concise main text, and thorough appendices.
- Value: ⭐⭐⭐⭐⭐ Provides directly actionable guidance and diagnostic tools for designing unified token-based VLA and robot foundation models.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Do Robotic World Models Really Follow Actions? Diagnosing and Aligning Action-Conditioned Generation for Policy Learning](do_robotic_world_models_really_follow_actions_diagnosing_and_aligning_action-con.md)
- [\[ICLR 2027\] MOON: Learning When to Forget and How to Move On in Vision-and-Language Navigation](moon_learning_when_to_forget_and_how_to_move_on_in_vision-and-language_navigatio.md)
- [\[ICML 2026\] Neural Implicit Action Fields: From Discrete Waypoints to Continuous Functions for Vision-Language-Action Models](../../ICML2026/robotics/neural_implicit_action_fields_from_discrete_waypoints_to_continuous_functions_fo.md)
- [\[ICML 2026\] Discrete Diffusion VLA: Bringing Discrete Diffusion to Action Decoding in Vision-Language-Action Policies](../../ICML2026/robotics/discrete_diffusion_vla_bringing_discrete_diffusion_to_action_decoding_in_vision-.md)
- [\[AAAI 2027\] Knowing When to Yield: An Anatomy of Runtime Failure Alarms for Chunked Diffusion Policies](../../AAAI2027/robotics/knowing_when_to_yield_an_anatomy_of_runtime_failure_alarms_for_chunked_diffusion.md)

</div>

<!-- RELATED:END -->
