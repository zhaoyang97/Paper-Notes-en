---
title: >-
  [Paper Note] OLMo-Detect: A Multi-Stage, Confounder-Controlled Benchmark for Membership Inference on Large Language Models
description: >-
  [ICLR 2027][LLM Safety][Membership Inference] A multi-stage, confounder-controlled MIA benchmark built on OLMo 2 showing that the best attacks reach only 0.68 AUC once confounders are controlled.
tags:
  - ICLR 2027
  - LLM Safety
  - Membership Inference
  - Benchmark
  - OLMo 2
date: 2026-12-19
content_hash: 239585843e252eec
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_safety/olmo-detect_a_multi-stage_confounder-controlled_benchmark_for_membership_inferen/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_safety/olmo-detect_a_multi-stage_confounder-controlled_benchmark_for_membership_inferen/) for clean math rendering, diagrams, and cross-venue search.

# OLMo-Detect: A Multi-Stage, Confounder-Controlled Benchmark for Membership Inference on Large Language Models

**Conference**: ICLR 2027  
**arXiv**: [2610.02986](https://arxiv.org/abs/2610.02986)  
**OpenReview**: [https://openreview.net/forum?id=YD3P9EI37h](https://openreview.net/forum?id=YD3P9EI37h)  
**Code**: [https://github.com/LuckyDaydreamer/OLMo-Detect](https://github.com/LuckyDaydreamer/OLMo-Detect)  
**Area**: LLM Safety  
**Keywords**: Membership Inference Attack, LLM Privacy, Benchmark, Confounder Control, OLMo 2  
**Web**: [https://en.papernotes.org/ICLR2027/llm_safety/olmo-detect_a_multi-stage_confounder-controlled_benchmark_for_membership_inferen/](https://en.papernotes.org/ICLR2027/llm_safety/olmo-detect_a_multi-stage_confounder-controlled_benchmark_for_membership_inferen/)  

## TL;DR
Built on the fully open OLMo 2 pipeline, OLMo-Detect introduces the first membership inference benchmark spanning pre-training, mid-training, and post-training with explicit three-axis distributional alignment and strict 13-gram filtering, revealing that existing attacks top out at 0.68 AUC, detectability is driven by curated math data rather than training stage, and no unsupervised attack is robust to distribution shifts.

## Background & Motivation
Membership inference attacks (MIAs) on large language models (LLMs) aim to determine whether a candidate text appeared in a model's training corpus using only output statistics such as loss, logits, or token probabilities. While modern LLM training has consolidated into a three-stage pipeline of pre-training, mid-training, and post-training (SFT, DPO, RLVR), existing MIA benchmarks—including WikiMIA, MIMIR, OLMoMIA, and RL-MIA—suffer from three persistent flaws. First, they cover only a narrow slice of training stages, focusing mostly on pre-training and rarely touching post-training while omitting mid-training altogether. Second, members and non-members are poorly aligned: temporal-cutoff benchmarks inject strong temporal drift, random splits only match distributions in aggregate, and even OLMoMIA's semantic alignment leaves surface-form lexical shifts intact despite most MIAs exploiting exact wording rather than meaning. Third, non-members are rarely filtered rigorously against the full training corpus; most benchmarks apply no $n$-gram filtering at all, and MIMIR uses a permissive 80% 13-gram threshold that leaves substantial residual overlap.

Filling this gap was previously blocked by data opacity. Constructing a clean, multi-stage benchmark requires full access to training corpora and filtering criteria across every stage, whereas Pythia and GPT-NeoX expose only pre-training and OLMo 1 lacks mid-training and multi-scale post-training data. The release of OLMo 2—fully open across pre-training, mid-training, and post-training from 1B to 32B parameters—makes it possible for the first time to verify membership across all stages, replicate official quality filters, and index the entire training corpus.

Leveraging this transparency, the authors design both a confounder-controlled benchmark and an explicitly misaligned counterpart to quantify shift sensitivity. **Core idea: construct clean non-members across all three OLMo 2 stages via source-matched pools, threshold boundary sampling, and 20%-threshold infini-gram 13-gram filtering, then use simulated annealing to align members on text quality, temporal range, and lexical JSD so that MIA performance is measured free of distributional shortcuts.**

## Method

### Overall Architecture
OLMo-Detect is built through a non-member-first curation and alignment pipeline over 9 public domains spanning OLMo 2's pre-training, mid-training, and post-training stages. Starting from source-matched candidate pools, the pipeline constructs verified non-members budgeted at roughly 217K tokens per domain, then treats each non-member set as an anchor to select distribution-matched members via constrained combinatorial optimization, producing 1:9 dev/test splits alongside an unaligned variant, OLMo-Detect (Shifted), for robustness testing.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["OLMo 2 3-Stage 9-Domain Data<br/>and Source-Matched Pools"] --> B["Multi-Stage Domain Selection<br/>and Source-Matched Sampling"]
    B --> C["Strict Infini-Gram 13-Gram Filtering<br/>Full-Corpus Index, Overlap < 20%"]
    C --> D["Boundary Sampling & Simulated Annealing<br/>Align Quality, Time, Lexical JSD & Length"]
    D --> E["Blind Verification & Shifted Variant<br/>BoW Audit + OLMo-Detect (Shifted)"]
    E --> F["18-MIA Multi-Stage & Cross-Family Eval<br/>OLMo 2 / OLMo 3 / DCB / SmolLM2"]
```

### Key Designs

**1. Multi-Stage Domain Selection and Source-Matched Sampling: eliminating provenance bias across all three stages**

To prevent non-members from being trivially distinguishable by data source, the benchmark retains only OLMo 2 domains with genuine source-matched non-members drawn from held-out splits or unused remainders of the original source corpora. This yields 9 domains: pre-training (DCLM-Baseline, peS2o, OpenWebMath, StarCoder Python/Java), mid-training (Math Mix GSM8K, Stack Exchange Stack Overflow / Math Stack Exchange), and post-training (SFT WildChat/Aya, DPO UF-WildChat, RLVR CoT-GSM8K / CoT-MATH). Reused pre-training domains in mid-training are excluded, as are domains lacking source-matched non-members (Wikipedia/Wikibooks), surviving 13-gram-filtered candidates (arXiv, Algebraic Stack), or length-matched members (FLAN).

Sampling from candidate pools splits by whether OLMo 2 applied quality thresholding. Unthresholded domains use random sampling, whereas quality-thresholded domains—DCLM-Baseline (fastText $\ge 0.01811$), StarCoder (GitHub stars $\ge 2$ with word-frequency caps), and Stack Exchange (question/answer vote thresholds)—cannot draw random rejected examples without creating a systematic quality gap. For these three domains, the pipeline applies **boundary sampling**, selecting non-members immediately below OLMo 2's quality threshold and candidate members immediately above it so that text quality is matched by construction.

**2. Strict Infini-Gram 13-Gram Filtering: suppressing residual training-corpus overlap**

Even source-matched held-out data can share duplicated passages with a massive pre-training corpus. For each OLMo 2 model size, the authors index the full training corpus using infini-gram, a suffix-array engine supporting exact arbitrary-$n$ search. For every non-member candidate, all 13-grams $G$ are extracted and checked against the full training index:

$$\eta = \frac{|\{g \in G : \mathrm{count}(g) > 0\}|}{|G|}$$

Candidates are retained only if $\eta < 20\%$—much stricter than MIMIR's 80% cutoff—and then subsampled to a uniform budget of approximately 217K tokens per domain (anchored by Math Mix's non-member token count), allocated proportionally across subsets by training provenance. Across all 9 domains, the resulting non-members exhibit an average residual 13-gram overlap of just 5.31% (peaking at 9.31% on StarCoder).

**3. Boundary Sampling & Simulated Annealing: jointly aligning lexical, temporal, and length distributions**

Fixing the non-member set $B$, randomly sampling members from the candidate pool $A$ would still leak length, timestamp, or word-frequency confounders. Member construction is therefore cast as a constrained optimization problem that enforces exact instance-count parity ($|A'| = |B|$) and total token count within a margin $\delta = 250$ while minimizing a joint distributional objective:

$$A^* = \arg\min_{A' \subseteq A} \mathrm{JSD}(p_{A'}, p_B) + \mathds{1}[\text{temporal metadata available}] \cdot \mathcal{L}_{\text{temp}}$$

Here $\mathrm{JSD}(p_{A'}, p_B) \in [0, 1]$ is the base-2 Jensen–Shannon divergence between member and non-member token-frequency distributions, directly closing surface-form lexical shortcuts. Whenever timestamps are available (DCLM, peS2o, OpenWebMath, Stack Exchange), $\mathcal{L}_{\text{temp}} = (|\mu_{A'} - \mu_B| + |\sigma_{A'} - \sigma_B|) / \sigma_B$ aligns both the mean and standard deviation of dates. The search runs simulated annealing for $10^7$ single-instance swap steps ($T_0 = 10^{-3}$, geometric decay 0.999995): it greedily reduces token-count error while outside the $\delta$ margin and switches to the Metropolis acceptance criterion once inside, escaping local minima while keeping subset sizes statistically viable.

**4. Blind Verification & Shifted Variant: auditing residual lexical leakage and shift robustness**

Because JSD is a summary statistic that could still conceal subtle surface clues, every domain is audited with a blind bag-of-words (BoW) classifier that predicts membership from text alone without querying the LLM. All 9 domains achieve blind BoW AUCs within 0.02 of chance (0.48–0.52, average 0.50), verifying tight lexical alignment.

To isolate how distributional mismatch distorts MIA evaluation, the authors also release **OLMo-Detect (Shifted)**. It keeps non-members identical but randomly samples members matching only instance and token counts, dropping quality, temporal, and lexical constraints across 7 domains (excluding Math Mix and RLVR, where random sampling already yields near-identical JSD). Comparing matched and shifted AUCs via paired instance-level bootstrap directly exposes shift fragility.

## Key Experimental Results

### Main Results

The authors evaluate 15 unsupervised MIAs (across likelihood, perturbation, prompt, and output-distribution families) and 3 supervised MIAs (Sup-CAMIA, MIA-Tuner, FSD) on instruction-tuned OLMo 2 models (1B, 7B, 13B, 32B) using macro-averaged AUC:

| Method | Family | 1B All | 7B All | 13B All | 32B All | Model-Avg Pre | Model-Avg Mid | Model-Avg Post | Model-Avg All |
|--------|--------|--------|--------|---------|---------|---------------|---------------|----------------|---------------|
| **Zlib** | Unsup. (Likelihood) | **0.63** | **0.67** | **0.70** | **0.72** | 0.59 | **0.78** | **0.67** | **0.68** |
| DCPDD | Unsup. (Likelihood) | 0.60 | **0.67** | 0.69 | 0.71 | **0.61** | 0.76 | 0.64 | 0.67 |
| MinK | Unsup. (Likelihood) | 0.61 | 0.65 | 0.68 | 0.70 | 0.57 | 0.75 | 0.66 | 0.66 |
| PAC | Unsup. (Likelihood) | 0.61 | 0.64 | 0.68 | 0.69 | 0.60 | 0.75 | 0.61 | 0.66 |
| PPL | Unsup. (Likelihood) | 0.60 | 0.65 | 0.67 | 0.69 | 0.56 | 0.74 | 0.66 | 0.65 |
| CAMIA | Unsup. (Likelihood) | 0.60 | 0.66 | 0.67 | 0.67 | 0.54 | 0.76 | 0.66 | 0.65 |
| MinK++ | Unsup. (Likelihood) | 0.54 | 0.56 | 0.57 | 0.57 | 0.51 | 0.56 | 0.61 | 0.56 |
| ReCaLL | Unsup. (Likelihood) | 0.48 | 0.44 | 0.45 | 0.48 | 0.53 | 0.36 | 0.50 | 0.46 |
| Neigh. | Unsup. (Perturbation) | 0.56 | 0.58 | 0.60 | 0.63 | 0.55 | 0.68 | 0.55 | 0.59 |
| Guided / DCQ | Unsup. (Prompt) | 0.50 / 0.50 | 0.49 / 0.42 | 0.48 / 0.52 | 0.50 / 0.54 | 0.48 / 0.50 | 0.51 / 0.53 | 0.49 / 0.45 | 0.49 / 0.49 |
| CDD | Unsup. (Output-Dist.) | 0.51 | 0.52 | 0.54 | 0.54 | 0.51 | 0.57 | 0.50 | 0.52 |
| Unsup. Method-Avg | — | 0.56 | 0.58 | 0.60 | 0.61 | 0.55 | 0.64 | 0.58 | 0.58 |
| **Sup-CAMIA (In-domain)** | Supervised | 0.63 | 0.68 | 0.71 | 0.69 | 0.55 | 0.80 | 0.68 | **0.68** |
| Sup-CAMIA (LODO) | Supervised (Cross-dom.) | 0.57 | 0.65 | 0.59 | 0.64 | 0.58 | 0.68 | 0.58 | 0.61 |
| MIA-Tuner (In-domain / LODO) | Supervised | 0.56 / 0.50 | 0.56 / 0.49 | 0.56 / 0.47 | 0.52 / 0.52 | 0.54 / 0.51 | 0.59 / 0.50 | 0.53 / 0.47 | 0.55 / 0.49 |

### Ablation Study

Controlled analyses decompose the apparent stage effect (Table 6), test shift robustness (Table 7), and verify cross-family generalization (Table 8):

| Analysis Axis | Config / Comparison | Pre / Baseline | Mid / Target | Post / Max Shift | Statistical Takeaway |
|---------------|---------------------|----------------|--------------|------------------|----------------------|
| Stage effect (all MIAs) | All subsets | 0.55 | 0.65 | 0.59 | Stage spread = 0.10, mid-training highest |
| Stage effect (all MIAs) | w/o 3 curated math subsets | 0.55 | 0.59 | 0.54 | Stage spread shrinks to 0.05 |
| Stage effect (eff. MIAs $\ge 0.60$) | All subsets | 0.58 | 0.75 | 0.65 | Stage spread = 0.17 |
| Stage effect (eff. MIAs $\ge 0.60$) | w/o 3 curated math subsets | 0.57 | 0.61 | 0.55 | Stage spread shrinks to 0.06 |
| Data type (eff. MIAs) | Curated math vs. others | 0.86 (curated math) | 0.59 (others) | $\Delta = +0.27$ | 8/8 MIAs positive, Wilcoxon $p = 0.004$ |
| Distribution shift (Shifted) | 14 unsupervised MIAs | 3–6/7 domains sig. | Mean max $|\Delta| = 0.22$ | EMMIA $+0.42$ (OWM) | Zlib $-0.31$ (OWM), PPL $+0.29$ (OWM), erratic direction |
| Cross-family transfer (Top-5 avg) | OLMo 2 vs. OLMo 3 / DCB / SmolLM2 | GSM8K: 0.87 (7B) | OLMo 3-7B: 0.97 | Non-OLMo diff $\le 0.04$ | High math detectability & weak pre-training (0.51–0.64) hold |

### Key Findings
- **Strict confounder control exposes severe ceilings, and simplicity wins**: Zlib—one of the earliest and simplest likelihood baselines—achieves the highest overall unsupervised AUC (0.68), beating every more intricate method. In-domain Sup-CAMIA merely ties Zlib at 0.68 and drops to 0.61 under leave-one-domain-out (LODO) transfer, while FSD degrades every base MIA on average ($-0.01$ to $-0.08$). Scaling supervision budgets five-fold from 10% to 50% raises Sup-CAMIA by only 0.04–0.06 AUC, confirming that weak membership signals rather than scarce labels are the bottleneck.
- **The mid-training peak is a curated-math composition artifact**: Subset breakdown reveals that GSM8K (0.88 among effective MIAs), CoT-GSM8K (0.90), and CoT-MATH (0.74) dominate detectability, whereas free-form forum math (Math Stack Exchange, 0.61) and web math (OpenWebMath, 0.57) behave like ordinary text. Excluding these three curated math subsets collapses the cross-stage gap from 0.17 to 0.06, and duplication count fails to explain the pattern (DCLM appears 9.0 times per member yet is far less detectable than CoT-MATH at 1.5 times).
- **Scaling plateaus at 32B and fine-grained normalization can strip signal**: Effective unsupervised MIAs improve from 0.61 at 1B to 0.68 at 13B but gain only 0.01 at 32B, while in-domain supervised methods actually dip at 32B (Sup-CAMIA 0.71 to 0.69). Meanwhile, token-level vocabulary normalization in MinK++ drops 0.10 AUC relative to MinK (0.56 vs. 0.66), and ReCaLL inverts on rigid math formats (0.10 AUC on GSM8K) because non-member prefixes act as helpful in-context demonstrations.
- **Distribution shifts distort attacks unpredictably, while main trends generalize**: On OLMo-Detect (Shifted), 8 of 10 likelihood-based MIAs swing by 0.20–0.42 AUC, with opposite directions even on the same domain (OpenWebMath inflates PPL by $+0.29$ but cuts Zlib by $-0.31$). Pooling all domains into a domain-unknown evaluation lowers scores by only 0.02–0.03 while preserving rankings (Spearman $\rho = 0.95$), and results on OLMo 3, DCLM-Baseline, and SmolLM2 closely mirror OLMo 2.

## Highlights & Insights
- **Boundary sampling plus simulated annealing for three-axis control**: Combining threshold-boundary sampling on quality-filtered corpora with simulated annealing over lexical JSD and temporal moments removes the exact surface-form confounders exploited by modern MIAs, validated cleanly by a chance-level BoW blind attack (0.50 AUC).
- **Disentangling data type from training stage**: Rather than accepting the surface-level finding that mid-training is most detectable, the paper uses subset stratification, Wilcoxon testing, and duplication-count checks to isolate curated math formatting as the true driver.
- **Paired matched-vs-shifted stress testing**: Reusing identical non-members to create OLMo-Detect (Shifted) demonstrates that distributional mismatch does not merely inflate scores uniformly—it distorts rankings unpredictably across method–domain pairs, offering a reusable audit protocol for future privacy and contamination benchmarks.

## Limitations & Future Work
- **Open-data prerequisite narrows model-family coverage**: Rigorous 13-gram filtering and source-matched sampling require fully public training corpora and filtering recipes, restricting cross-family validation to overlapping domains in OLMo 3, DCLM-Baseline, and SmolLM2 rather than proprietary frontier models.
- **Domain exclusions and alignment trade-offs**: Wikipedia/Wikibooks, arXiv, Algebraic Stack, and FLAN had to be dropped due to missing source-matched pools, strict 13-gram filtering survival, or length-matching constraints. Controlling only three axes (quality, time, lexical JSD) also leaves finer syntactic or topical structure uncontrolled to preserve subset size and statistical power.
- **Mechanistic causes remain open**: While the study rules out stage order and duplication count, it does not yet provide a white-box explanation for why curated math induces much stronger memorization signals or why detection plateaus at 32B—both promising directions for follow-up mechanistic analysis.

## Related Work & Insights
- **vs MIMIR (Duan et al., 2024)**: MIMIR covers only Pythia pre-training, relies on aggregate train/held-out splits without explicit lexical alignment, and applies a permissive 80% 13-gram threshold; OLMo-Detect spans all three stages, explicitly aligns three axes via simulated annealing, and tightens 13-gram filtering to 20% (5.31% mean residual overlap).
- **vs OLMoMIA (Kim et al., 2026)**: OLMoMIA uses checkpoint-based splits aligned on semantic similarity for pre-training without $n$-gram filtering; OLMo-Detect targets lexical JSD directly because MIAs exploit exact wording rather than semantics, and extends coverage to mid- and post-training.
- **vs WikiMIA / StackMIA / PatentMIA**: Temporal-cutoff benchmarks pair pre-cutoff members with post-cutoff non-members, introducing severe temporal and topical shifts; OLMo-Detect (Shifted) directly demonstrates that such unaligned splits can swing unsupervised MIA AUCs by up to 0.42 in unpredictable directions.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Introduces the first three-stage, three-axis-aligned, strictly filtered LLM MIA benchmark; strong methodological rigor within a benchmark-and-evaluation framing.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across 18 MIAs, 4 model scales, 9 domains, LODO transfer, supervision budgets, domain-unknown pooling, shift stress tests, and 3 external model families.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear structure, disciplined statistical reporting, and transparent documentation of benchmark design choices and caveats.
- Value: ⭐⭐⭐⭐⭐ Establishes a much-needed reality check and reliable evaluation standard for LLM privacy auditing and training-data contamination research.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Can Agents Forget When Asked? A Benchmark For Memory Unlearning in LLM Agents](can_agents_forget_when_asked_a_benchmark_for_memory_unlearning_in_llm_agents.md)
- [\[ACL 2025\] A Statistical and Multi-Perspective Revisiting of the Membership Inference Attack in Large Language Models](../../ACL2025/llm_safety/a_statistical_and_multi-perspective_revisiting_of_the_membership_inference_attac.md)
- [\[ICLR 2027\] Agent Harness Distillation: Inference-Time Harness Extraction and Exploitation in Autonomous Multi-Agent Systems](agent_harness_distillation_inference-time_harness_extraction_and_exploitation_in.md)
- [\[ICLR 2027\] Defenses at Odds: Measuring and Explaining Defense Conflicts in Large Language Models](defenses_at_odds_measuring_and_explaining_defense_conflicts_in_large_language_mo.md)
- [\[NeurIPS 2025\] Exploring the Limits of Strong Membership Inference Attacks on Large Language Models](../../NeurIPS2025/llm_safety/exploring_the_limits_of_strong_membership_inference_attacks_on_large_language_mo.md)

</div>

<!-- RELATED:END -->
