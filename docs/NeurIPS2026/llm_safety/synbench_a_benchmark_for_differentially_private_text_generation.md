---
title: '[Paper Note] SynBench: A Benchmark for Differentially Private Text Generation'
description: '[NeurIPS 2026][Safety][Differential Privacy] SynBench presents a standardized
  benchmark across 9 domain-specific datasets and a novel black-box MIA audit, revealing
  that pre-training contamination inflates synthetic text quality and invalidates
  formal DP bounds.'
tags:
- NeurIPS 2026
- Safety
- Differential Privacy
- Synthetic Text Generation
- Membership Inference Attack
date: 2026-10-26
content_hash: 6d27b64d36fd5b6b
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_safety/synbench_a_benchmark_for_differentially_private_text_generation/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_safety/synbench_a_benchmark_for_differentially_private_text_generation/) for clean math rendering, diagrams, and cross-venue search.

# SynBench: A Benchmark for Differentially Private Text Generation

**Conference**: NeurIPS 2026  
**arXiv**: [2509.14594](https://arxiv.org/abs/2509.14594)  
**Paper**: [arXiv](https://arxiv.org/abs/2509.14594)  
**Area**: Safety  
**Keywords**: Differential Privacy, Synthetic Text Generation, Membership Inference Attack, Pre-training Contamination, Privacy Audits  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_safety/synbench_a_benchmark_for_differentially_private_text_generation/](https://en.papernotes.org/NeurIPS2026/llm_safety/synbench_a_benchmark_for_differentially_private_text_generation/)  

## TL;DR
SynBench establishes a unified evaluation benchmark for differentially private text generation across 9 domain-specific datasets in healthcare, finance, and law, revealing through a realistic black-box outlier MIA that pre-training contamination artificially inflates synthetic utility and empirically invalidates theoretical $(\epsilon,\delta)$-DP privacy guarantees.

## Background & Motivation
The advancement of modern large language models (LLMs) heavily relies on scaling laws driven by massive, high-quality text corpora. However, high-value domain-specific records—such as electronic healthcare records, sensitive financial transaction filings, and proprietary legal dossiers—remain inaccessible across institutional and regulatory boundaries due to strict confidentiality laws (e.g., HIPAA, GDPR). Directly training or fine-tuning foundation models on these private corpuses creates profound privacy risks, including verbatim memorization and the leakage of personal identifiable information. Synthetic text generation governed by Differential Privacy (DP) promises a mathematically rigorous foundation that theoretically bounds re-identification and membership disclosure risks, emerging as the premier paradigm for secure data sharing.

Nonetheless, existing research in differentially private text synthesis suffers from fragmented evaluation protocols and dangerous over-optimism. Prior works have predominantly evaluated methods on simple, open-domain corpora (e.g., product reviews or generic paper abstracts), completely overlooking the practical complexities of specialized technical jargon, extreme context lengths exceeding thousands of tokens, and sparse multi-label distributions. More critically, common benchmark datasets frequently overlap with the public pre-training corpora of underlying LLM backbones. When generators leverage unprivatized memorization from pre-training rather than genuinely learning private distributions under privacy noise, measured downstream utility and distributional fidelity become severely inflated. Because pre-training exposure is unaccounted for in formal DP guarantees, reported results offer an illusion of safety without empirical validation. Furthermore, prevailing evaluations lack rigorous empirical privacy audits, relying either on purely theoretical proofs or simplistic synthetic canary insertions.

To reconcile the tension between unaccounted pre-training contamination and the absence of empirical validation, SynBench establishes the first standardized benchmark and auditing framework tailored to real-world, high-stakes private text synthesis. **Core idea: by curating 9 challenging domain-specific datasets across healthcare, finance, and law, SynBench introduces a canary-free black-box membership inference attack (MIA) targeting extreme geometric outliers, providing the first quantitative proof that public pre-training without DP empirically breaches nominal $(\epsilon,\delta)$-DP guarantees during downstream generation.**

## Method

### Overall Architecture
SynBench standardizes the evaluation pipeline into three integrated phases: domain-specific corpus curation, multi-paradigm DP generation across diverse privacy budgets, and multi-dimensional utility-fidelity-privacy auditing. The workflow begins by identifying vulnerable extreme outlier records from 9 specialized corpora spanning varying access restrictions (open, data usage agreements, credentialed access) and document lengths. Next, three representative DP generation paradigms—DP-Gen (end-to-end DP-SGD fine-tuning), AUG-PE (API-based privatized feature matching), and DP-Diffusion (denoising diffusion modeling)—generate synthetic corpora across varying privacy budgets $\epsilon \in \{0.5, 1, 2, 4, \infty\}$. Finally, the synthesized outputs undergo rigorous downstream utility classification, linguistic and distribution fidelity analysis, and a black-box membership inference audit.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400, 'subGraphTitleMargin': {'top': 8, 'bottom': 16}}}}%%
flowchart TD
    A["Domain-Specific Sensitive Corpora<br/>9 Datasets in Healthcare, Finance, and Law"] --> B["Extreme Outlier Target Identification<br/>Top 1% Euclidean Distance and Local Outlier Factor"]
    B --> C["Dataset Partitioning and Reference Construction<br/>D_prv / D_aux Splits and 4-way Balanced Reference Sets"]
    C --> D["Differentially Private Text Generation<br/>DP-Gen / AUG-PE / DP-Diffusion Multi-scale Backbones"]
    D --> E["Black-box Outlier Membership Inference Attack<br/>Synthetic n-gram Probability Gain ΔP and ROC-AUC"]
    D --> F["Multi-dimensional Utility and Fidelity Evaluation<br/>Downstream F1 Classification and MAUVE / NER / Length Divergence"]
    E --> G["Contamination Disentanglement and Bound Verification<br/>Infini-gram Overlap Scrubbing and Empirical Epsilon Diagnosis"]
```

### Key Designs

**1. Extreme Outlier Target Identification: Establishing Worst-Case Black-Box Audit Targets**

Traditional privacy audits often rely on synthetically synthesized canary sentences inserted into training sets or report dataset-wide average attack success rates. However, artificial canaries distort natural sentence structures and fail to reflect true distributional vulnerability, while average metrics mask catastrophic privacy leakage on isolated individuals. To simulate realistic yet worst-case adversaries without fabricating artifacts, SynBench extracts authentic extreme outliers from the private corpus $D$ as the attack target set $D_{\text{out}}$.

Documents are first mapped into high-dimensional representations using domain-adapted dense encoders (BioSimCSE-BioLinkBERT-BASE for biomedical text, sentence-t5-base for general, financial, and legal texts). SynBench then executes a two-pronged outlier extraction: isolating the top 1% farthest samples from the global embedding centroid via Euclidean distance, and detecting sparse density outliers via the Local Outlier Factor (LOF) algorithm. Because these records reside in low-density semantic regions without neighboring data points to mask them, they are uniquely vulnerable to DP gradient clipping and perturbation, serving as sensitive bellwethers for empirical membership leakage.

**2. Black-box Outlier Membership Inference Attack: Auditing Pure Text Releases via Balanced References**

In real-world data sharing scenarios, external parties only receive the released synthetic text corpus $\hat{D}$. Attackers have zero access to model weights, intermediate hidden activations, or output token logits. Standard white-box or logit-based MIAs are completely inapplicable. To audit privacy strictly from released synthetic text, SynBench introduces a black-box membership inference attack powered by balanced auxiliary reference corpora.

After setting aside $D_{\text{out}}$, the remaining corpus is partitioned into a private subset $D_{\text{prv}}$ and an auxiliary subset $D_{\text{aux}}$ in a 1:2 ratio. To ensure statistical reliability, 100 private training subsets $\{D_{\text{prv}}^i\}_{i=1}^{100}$ are sampled from $D_{\text{prv}}$, each having an exact 50% prior probability of containing a designated target outlier $x_i \in D_{\text{out}}$, followed by generating 100 corresponding synthetic sets $\hat{D}_{\text{prv}}^i$ under budget $\epsilon$. In parallel, four reference sets $\{D_{\text{ref}}^1, \dots, D_{\text{ref}}^4\}$ are constructed from $D_{\text{aux}}$, strictly configured such that exactly two references include $x_i$ and two exclude $x_i$ to ensure balanced baseline membership signals. For each synthetic corpus $\hat{D}_{\text{prv}}^i$ and target $x_i$, an $n$-gram language model ($n=2$) is trained on $\hat{D}_{\text{prv}}^i$ to evaluate target sequence probability $P_{\text{ng}}(x_i)$, alongside the mean probability $\bar{P}_{\text{ref}}(x_i)$ across the four reference models. The attack score is formulated as the probability gain:

$$\Delta P(x_i) = P_{\text{ng}}(x_i) - \bar{P}_{\text{ref}}(x_i)$$

A positive and elevated $\Delta P(x_i)$ demonstrates that target $x_i$ significantly influenced the generation process. By sweeping decision thresholds across the true membership labels, Receiver Operating Characteristic (ROC) curves and Area Under the Curve (AUC) metrics quantify the empirical advantage.

**3. Contamination Disentanglement and Bound Verification: Unmasking Unprivatized Pre-training Priors**

Because commercial foundation models hide their exact pre-training data, evaluations risk conflating pre-training memorization with DP learning. SynBench employs the Infini-gram engine to measure exact string overlap between private target corpora and the 1.2-trillion-token RedPajama corpus, serving as an open proxy for LLaMA pre-training data. To prove that overlap actively drives performance rather than acting as random noise, controlled dataset scrubbing is conducted on PsyTAR (flagged with 416 contaminated samples out of 5,102): incrementally excluding 25%, 50%, and 75% of contaminated instances to trace downstream utility degradation.

Furthermore, to test whether empirical privacy leakage respects formal mathematical bounds, SynBench evaluates empirical false positive rates (FPR) and true positive rates (TPR) against the theoretical privacy curve derived by Kairouz et al.:

$$\text{TPR} \le e^{\epsilon} \text{FPR} + \delta$$

By projecting empirical ROC coordinates onto theoretical bounds, the framework diagnoses boundary transgressions where the empirical privacy loss parameter $\epsilon_{\text{emp}}$ exceeds the nominal guarantee $\epsilon$. This shifts DP validation from static mathematical proofs to empirical verification across the entire deep learning lifecycle.

### A Worked Example: End-to-End Black-Box Audit on an Outlier Record
Consider an adverse drug reaction record $x^*$ from the PsyTAR clinical social media corpus:
1. **Outlier Identification**: Following BioSimCSE embedding, $x^*$ falls into the top 1% distance margin due to rare co-occurrences of clinical symptoms and drug names, entering audit target set $D_{\text{out}}$.
2. **Synthetic Generation**: 100 independent splits are constructed—50 containing $x^*$ and 50 omitting $x^*$. A DP-Gen pipeline fine-tunes Llama-3-8B under DP-SGD at nominal budget $\epsilon=0.5$, producing 100 synthetic corpora $\hat{D}_{\text{prv}}^i$.
3. **Probability Scoring**: A 2-gram model fitted on synthetic text yields $P_{\text{ng}}(x^*)$, while four balanced auxiliary reference models compute baseline mean $\bar{P}_{\text{ref}}(x^*)$.
4. **Signal Amplification**: In trials where $x^*$ was included in training, the fine-tuned generator repeatedly emits characteristic bigrams matching $x^*$, pushing $P_{\text{ng}}(x^*)$ above baseline to yield a positive attack differential $\Delta P(x^*) = 0.042$.
5. **Bound Transgression**: Aggregating attack scores across all outliers yields an ROC operating point at $\text{FPR} \in [0.1, 0.2]$ with $\text{TPR} = 0.38$, translating to an empirical $\epsilon_{\text{emp}} \approx 1.34$. This substantially exceeds the claimed nominal budget $\epsilon=0.5$, demonstrating an empirical privacy breach.

### Loss & Training
Generators in the benchmark adhere to their formal DP mechanisms:
- **DP-Gen**: Fine-tunes causal language models via DP-SGD. For per-sample gradients $g_i$, gradient clipping $\bar{g}_i = g_i / \max(1, \|g_i\|_2 / C)$ bounds individual influence, followed by calibrated Gaussian noise injection $\tilde{g} = \frac{1}{B} (\sum_{i} \bar{g}_i + \mathcal{N}(0, \sigma^2 C^2 I))$. Privacy consumption is tracked via Rényi Differential Privacy (RDP) accountants. Flash-Attention is integrated with modified Opacus optimizers to enable long-document processing.
- **AUG-PE**: Queries LLM APIs without weight fine-tuning. It computes privatized feature histograms from the sensitive dataset via the Gaussian mechanism, using private statistics within multi-round evolutionary prompting to align generated text with private feature distributions.
- **DP-Diffusion**: Learns reverse continuous denoising trajectories using score matching, injecting DP-SGD noise during score-network updates.
- **Downstream Classification Setup**: Downstream discriminative classifiers (BERT-large, BioClinicalBERT, ProsusAI-finbert, Legal-BERT) are trained on synthetic corpora for 5 epochs using learning rate $2 \times 10^{-5}$ and evaluated on held-out authentic test sets.

## Key Experimental Results

### Main Results
SynBench evaluates DP-Gen, AUG-PE, and DP-Diffusion across 9 datasets and 5 privacy budgets. Table 1 reports downstream classification F1 scores on representative high-stakes datasets compared against real-data ceilings and majority/random baselines.

| Dataset (Baselines) | Downstream Classifier (Real Data F1) | Generator | $\epsilon=\infty$ (Non-private) | $\epsilon=4$ | $\epsilon=2$ | $\epsilon=1$ | $\epsilon=0.5$ |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **HoC Cancer Hallmarks**<br>(Rand: 3.7 / Maj: 9.1) | BERT-large (71.9) | DP-Gen<br>AUG-PE<br>DP-Dfs | 51.0<br>16.8<br>38.9 | 14.8<br>9.7<br>17.1 | 15.7<br>6.6<br>19.6 | 10.1<br>7.8<br>19.3 | 14.7<br>5.2<br>19.1 |
| **PsyTAR Drug Adverse Effects**<br>(Rand: 25.4 / Maj: 41.8) | BERT-large (80.4) | DP-Gen<br>AUG-PE<br>DP-Dfs | 70.1<br>66.1<br>64.9 | 44.0<br>62.6<br>19.6 | 42.5<br>60.4<br>19.2 | 37.6<br>57.4<br>22.1 | 38.7<br>47.3<br>– |
| **MIMIC Clinical Discharge**<br>(Rand: 48.8 / Maj: 44.0) | BiomedBERT (76.5) | DP-Gen<br>AUG-PE<br>DP-Dfs | 70.1<br>64.9<br>65.8 | 64.6<br>65.1<br>36.9 | 61.0<br>62.6<br>43.4 | 62.1<br>59.5<br>56.1 | 46.2<br>60.8<br>59.6 |
| **DMSAFN Financial Sentiment**<br>(Rand: 30.5 / Maj: 41.1) | ProsusAI-finbert (78.1) | DP-Gen<br>AUG-PE<br>DP-Dfs | 60.4<br>43.8<br>51.1 | 40.9<br>43.2<br>20.6 | 40.8<br>41.5<br>23.4 | 40.4<br>41.5<br>– | 40.7<br>41.6<br>– |
| **AsyLax Legal Reasoning**<br>(Rand: 38.4 / Maj: 51.4) | legal-bert-base (69.0) | DP-Gen<br>AUG-PE<br>DP-Dfs | 61.5<br>49.6<br>51.5 | 27.5<br>51.4<br>39.8 | 27.6<br>51.5<br>15.3 | 47.2<br>52.9<br>27.7 | 27.6<br>51.4<br>51.4 |

Table 2 details distributional fidelity across privacy levels, measured by MAUVE ($\mathcal{M}\uparrow$), Named Entity Recognition distribution divergence ($\mathcal{N}\downarrow$), and text length divergence ($\mathcal{L}\downarrow$). On authentic test splits, original real corpora achieve MAUVE between 0.86 and 0.99, NER divergence under 2.2, and length divergence under 0.012.

| Dataset | Generator | $\epsilon=\infty$ ($\mathcal{M}/\mathcal{N}/\mathcal{L}$) | $\epsilon=4$ ($\mathcal{M}/\mathcal{N}/\mathcal{L}$) | $\epsilon=2$ ($\mathcal{M}/\mathcal{N}/\mathcal{L}$) | $\epsilon=1$ ($\mathcal{M}/\mathcal{N}/\mathcal{L}$) | $\epsilon=0.5$ ($\mathcal{M}/\mathcal{N}/\mathcal{L}$) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **HoC**<br>(Real: 0.99/2.19/0.004) | DP-Gen<br>AUG-PE<br>DP-Dfs | 0.65 / 3.71 / 0.06<br>0.01 / 3.80 / 1.49<br>0.01 / 4.70 / 0.06 | 0.18 / 5.26 / 0.40<br>0.01 / 3.92 / 1.40<br>0.01 / 6.49 / 0.36 | 0.16 / 5.23 / 0.42<br>0.01 / 4.06 / 1.35<br>0.01 / 6.62 / 0.37 | 0.14 / 5.18 / 0.44<br>0.01 / 4.45 / 1.25<br>0.01 / 6.86 / 0.42 | 0.12 / 5.21 / 0.47<br>0.01 / 4.72 / 1.25<br>0.01 / 6.97 / 1.04 |
| **PsyTAR**<br>(Real: 0.99/1.08/0.007) | DP-Gen<br>AUG-PE<br>DP-Dfs | 0.61 / 2.60 / 0.03<br>0.02 / 4.38 / 3.21<br>0.06 / 2.62 / 0.12 | 0.42 / 3.17 / 0.03<br>0.02 / 4.62 / 3.27<br>0.01 / 8.08 / 0.16 | 0.34 / 3.24 / 0.05<br>0.02 / 4.87 / 3.23<br>0.01 / 8.28 / 0.06 | 0.37 / 3.63 / 0.03<br>0.02 / 5.24 / 3.34<br>0.01 / 8.59 / 0.07 | 0.35 / 3.71 / 0.03<br>0.02 / 5.49 / 3.38<br>– / – / – |
| **DMSAFN**<br>(Real: 0.86/1.23/0.012) | DP-Gen<br>AUG-PE<br>DP-Dfs | 0.21 / 2.40 / 0.06<br>0.01 / 3.85 / 2.36<br>0.01 / 10.0 / 0.12 | 0.18 / 2.84 / 0.02<br>0.01 / 4.41 / 2.35<br>0.01 / 9.53 / 0.43 | 0.16 / 2.74 / 0.04<br>0.01 / 4.66 / 2.34<br>0.01 / 9.49 / 0.37 | 0.15 / 3.04 / 0.03<br>0.01 / 5.17 / 2.24<br>– / – / – | 0.12 / 3.04 / 0.06<br>0.01 / 4.63 / 2.30<br>– / – / – |

### Ablation Study
To verify that downstream utility gains stem from pre-training exposure rather than DP learning, SynBench evaluates DP-Gen ($\epsilon=2$) on cleaned subsets of PsyTAR by incrementally removing samples flagged for pre-training contamination (Table 3, 10 repeats with 95% CI).

| Contaminated Samples Excluded | Mean Downstream F1 $\uparrow$ | 95% Confidence Interval ($\pm$) | Empirical Impact |
| :--- | :--- | :--- | :--- |
| **Exclude 25% Flagged Samples** | **43.753** | 1.9161 | Baseline performance under mild cleaning |
| **Exclude 50% Flagged Samples** | **43.275** | 1.2361 | Monotonic decline as memorized samples drop |
| **Exclude 75% Flagged Samples** | **42.515** | 1.3395 | F1 drops by 1.24 points, proving contamination inflates scores |

Table 4 reports membership inference vulnerability (ROC-AUC) across downstream classifiers trained on synthetic data (SYN) versus authentic private data (PRI), under unprivatized (No DP) and privatized ($\epsilon=2$) settings against RMIA, LiRA, and Logits attacks.

| Dataset | Training Paradigm and Privacy Configuration | RMIA Attack AUC | LiRA Attack AUC | Logits Attack AUC |
| :--- | :--- | :--- | :--- | :--- |
| **DMSAFN** | SYN (No DP / $\epsilon=\infty$) | 0.60 | 0.49 | 0.60 |
| **DMSAFN** | SYN ($\epsilon=2$) | 0.54 | 0.45 | 0.48 |
| **DMSAFN** | PRI (No DP) | 0.45 | 0.50 | 0.54 |
| **DMSAFN** | PRI ($\epsilon=2$) | 0.49 | 0.49 | 0.54 |
| **PsyTAR** | SYN (No DP / $\epsilon=\infty$) | 0.65 | 0.61 | 0.62 |
| **PsyTAR** | SYN ($\epsilon=2$) | 0.57 | 0.61 | 0.61 |
| **PsyTAR** | PRI (No DP) | 0.45 | 0.48 | 0.45 |
| **PsyTAR** | PRI ($\epsilon=2$) | 0.52 | 0.57 | 0.51 |

### Key Findings
- **No Free Lunch and Boundary Violations**: Stronger pre-training contamination directly correlates with higher synthetic fidelity (MAUVE) but causes heightened MIA vulnerability. Under tight privacy budgets ($\epsilon=0.5$), AUG-PE violates theoretical privacy bounds in low-FPR regions ($[0.1, 0.2]$ on PsyTAR and N2C2'08) and high-FPR regions on DMSAFN, demonstrating that nominal DP guarantees fail in practice.
- **Budget-Utility Disconnect**: Tightening privacy budgets does not uniformly reduce utility, nor does raising $\epsilon$ guarantee improvements. On challenging legal and long-text tasks, models trained with $\epsilon=4$ frequently perform on par with majority-class baselines, indicating that current gradient clipping and noise injection methods fail to effectively exploit privacy budgets.
- **Degeneration of Diffusion Models**: DP-Diffusion exhibits severe brittleness under strong privacy noise ($\epsilon \le 1$), collapsing into empty or nonsensical repetitive strings on DMSAFN and PsyTAR (where F1 scores plummet below 20% or fail entirely).
- **Model Scale Inefficacy**: Scaling backbone generators from Llama-3-1B to 3B and 8B does not produce consistent F1 improvements. Larger models primarily exhibit marginal MAUVE gains on contaminated datasets, reflecting enhanced unprivatized memorization rather than superior differential privacy optimization.

## Highlights & Insights
- **Canary-Free Black-Box MIA Paradigm**: Bypasses the need for model logits, internal weights, or artificial canary insertions by exploiting $n$-gram probability differentials against balanced reference models, establishing a practical audit protocol for pure text releases.
- **De-biasing Differential Privacy from Pre-training Confounding**: Empirically confirms that "high-utility DP generation" is frequently an illusion sustained by prior pre-training memorization; removing contaminated samples leads to monotonic performance decay.
- **Zero-Budget Post-Processing Filtering Trick**: By computing zero-shot confidence differentials $P(\text{yes}) - P(\text{no})$ via prompting, generators filter low-quality synthetic texts under the post-processing property without consuming additional privacy budget, achieving MAUVE improvements up to +0.0406 on DMSAFN.

## Limitations & Future Work
- **High Computational Auditing Overhead**: Executing 100 private data splits paired with complete synthetic dataset generation demands substantial GPU resources, rendering it challenging for continuous production-level monitoring.
- **Proxy Corpus Approximation**: Exact pre-training data for closed or commercial frontier models remains proprietary; using RedPajama as an open proxy likely underestimates true contamination in commercial deployments.
- **Future Directions**: Developing sample-efficient, single-run empirical privacy estimators and exploring foundation models pre-trained natively with DP to fundamentally prevent cross-stage privacy contamination.

## Related Work & Insights
- **vs DP-transformers (Wutschitz et al., 2022)**: DP-transformers implements DP-SGD fine-tuning for autoregressive LMs; SynBench shows that in specialized long-text tasks, its distributional fidelity degrades drastically (MAUVE often $<0.20$), with larger models leaning on unprivatized pre-training memory.
- **vs AUG-PE (Xie et al., 2024)**: AUG-PE uses API-driven privatized feature matching for scalable generation; SynBench demonstrates that it suffers severe empirical MIA boundary violations at $\epsilon=0.5$ and fails to replicate authentic entity distributions in complex domains.
- **vs Canary's Echo (Meeus et al., 2025)**: While Meeus et al. audit synthetic text via synthetic canaries, SynBench demonstrates that authentic geometric outliers represent a far more rigorous, realistic, and distribution-preserving stress test for empirical membership leakage.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ [Pioneering benchmark and empirical proof that pre-training contamination invalidates formal DP guarantees]
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ [Extensive evaluation across 9 domain-specific datasets, 3 DP paradigms, multiple model scales, and full black-box MIA audits]
- Writing Quality: ⭐⭐⭐⭐⭐ [Sharp problem formulation, clear logical progression, and seamless alignment between theoretical bounds and empirical findings]
- Value: ⭐⭐⭐⭐⭐ [Sets a new benchmark standard and security requirement for privacy-preserving text generation in high-stakes domains]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Optimal Rates for Differentially Private Hypothesis Testing with E-values](https://en.papernotes.org/NeurIPS2026/llm_safety/optimal_rates_for_differentially_private_hypothesis_testing_with_e-values/)
- [\[NeurIPS 2026\] Safe Few-Step Generation via Velocity Editing](https://en.papernotes.org/NeurIPS2026/llm_safety/safe_few-step_generation_via_velocity_editing/)
- [\[NeurIPS 2026\] Sequential Membership Inference Attacks](https://en.papernotes.org/NeurIPS2026/llm_safety/sequential_membership_inference_attacks/)
- [\[NeurIPS 2026\] PACZero: PAC-Private Fine-Tuning of Language Models via Sign Quantization](https://en.papernotes.org/NeurIPS2026/llm_safety/paczero_pac-private_fine-tuning_of_language_models_via_sign_quantization/)
- [\[NeurIPS 2026\] A Unified Framework for Adversary-Aware Differential Privacy Bounds](a_unified_framework_for_adversary-aware_differential_privacy_bounds.md)

</div>

<!-- RELATED:END -->
