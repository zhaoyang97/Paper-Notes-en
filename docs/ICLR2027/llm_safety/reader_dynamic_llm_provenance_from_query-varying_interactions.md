---
title: >-
  [Paper Note] READER: Dynamic LLM Provenance from Query-Varying Interactions
description: >-
  [ICLR 2027][LLM Safety][LLM Provenance] READER uses a frozen proxy LLM's DC-AC spectral trajectory fingerprints and Bayesian evidence accumulation to attribute query-varying black-box interactions across 100 models, reaching 50.4% single-response and 96.2% 100-response accuracy on Agent500.
tags:
  - ICLR 2027
  - LLM Safety
  - LLM Provenance
  - Black-Box Fingerprinting
  - Spectral Trajectory Encoding
date: 2026-12-19
content_hash: e71b2ab413b7f533
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_safety/reader_dynamic_llm_provenance_from_query-varying_interactions/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_safety/reader_dynamic_llm_provenance_from_query-varying_interactions/) for clean math rendering, diagrams, and cross-venue search.

# READER: Dynamic LLM Provenance from Query-Varying Interactions

**Conference**: ICLR 2027  
**arXiv**: [2606.10794](https://arxiv.org/abs/2606.10794)  
**OpenReview**: [https://openreview.net/forum?id=qMK7FrCij9](https://openreview.net/forum?id=qMK7FrCij9)  
**Area**: Safety  
**Keywords**: LLM provenance, black-box fingerprinting, spectral trajectory encoding, Bayesian evidence accumulation, model attribution  
**Web**: [https://en.papernotes.org/ICLR2027/llm_safety/reader_dynamic_llm_provenance_from_query-varying_interactions/](https://en.papernotes.org/ICLR2027/llm_safety/reader_dynamic_llm_provenance_from_query-varying_interactions/)  

## TL;DR
READER formalizes dynamic black-box LLM provenance from query-varying interactions by encoding a frozen proxy LLM's response hidden states into length-normalized DC–AC spectral fingerprints and combining a once-trained linear probe's log posteriors via Bayesian evidence accumulation, achieving 50.4% 100-way accuracy from one response and 96.2% from 100 responses on Agent500.

## Background & Motivation
As large language models increasingly serve as invisible infrastructure behind agents, application backends, and third-party APIs, independent auditors need reliable evidence to verify which model actually answered a request. Intermediaries may silently substitute cheaper or unauthorized backends, providers may roll out silent updates that alter capability or safety behavior, and forensic investigations often need to trace harmful outputs back to their true source. Yet an external auditor almost never has access to parameters, logits, gradients, decoding traces, or pre-deployed watermarks—ruling out white-box and intervention-based approaches such as REEF and HuRef—and can observe only ordinary prompt–response text logs.

Existing intrinsic black-box provenance methods (e.g., TRAP, LLMmap, MPT, PhyloLM, and LLM-DNA) avoid internal model access, but they rely on static, shared diagnostic prompt panels that actively query every candidate model with identical inputs to establish comparability. This creates a fundamental tension for ongoing auditing: repeatedly sending fixed probe panels incurs extra latency and API cost while risking detection, whereas real users and agents naturally generate continuous streams of interactions whose prompts vary across tasks. Existing black-box methods struggle to preserve comparable source evidence across heterogeneous queries and to accumulate that evidence smoothly as the interaction log grows.

This paper formalizes dynamic black-box LLM provenance: once a fixed ecosystem of candidate models is enrolled, attribution operates directly on observed, query-varying traffic at any available query budget. The authors' key angle is to treat a frozen open-weights proxy LLM as a shared external measurement space—when the proxy reads a prompt–response pair, the mean location and coarse token-wise evolution of its response hidden states expose distinctive structure tied to the source model. **Core idea: project a frozen proxy LLM's response-aligned hidden states onto the first two length-normalized DCT-II modes (DC–AC spectral fingerprints), train a single response-level linear probe during enrollment, and accumulate log posteriors across arbitrary query budgets via Bayesian Evidence Accumulation.**

## Method

### Overall Architecture
READER operates over a fixed enrolled ecosystem $\mathcal{C} = \{1, \dots, C\}$ (with an optional calibrated rejection extension for open-set unknown sources). Given $K$ observed query-varying prompt–response interactions $\{(p_k, x_k)\}_{k=1}^K$ from an unknown backend, READER predicts the most likely source $\widehat{y}$. The pipeline comprises two stages for dynamic attribution: Stage 1 passes each interaction through a frozen proxy LLM to extract a compact DC–AC spectral trajectory fingerprint, and Stage 2 applies an enrollment-fitted linear probe plus Bayesian Evidence Accumulation to fuse log posteriors across any budget $K$. The exact same DC–AC coordinates also feed a lightweight static readout for auditing parent–derivative relationships between models.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Observed Interactions<br/>Query-varying (prompt, response)"] --> B["Spectral Trajectory Encoding<br/>Frozen proxy pass + response DCT-II (DC & AC1)"]
    B -->|Dynamic attribution| C["Bayesian Evidence Accumulation<br/>Enrollment linear probe + prior-corrected log sum"]
    C --> D["Source Model Prediction<br/>Any budget K + optional unknown rejection"]
    B -->|Static auditing| E["Static Relationship Readout<br/>DC/AC block cosine similarity + linear SVM"]
    E --> F["Model Lineage / Derivative Classification"]
```

### Key Designs

**1. Spectral Trajectory Encoding: extracting length-invariant source fingerprints across heterogeneous queries**

Varying prompts shift both response topic and length, which easily swamps naive representations such as sentence embeddings or final-token hidden states. READER feeds the full prompt–response pair $(p, x)$ into a frozen proxy LLM (such as Qwen3.5-9B or Llama-3.1-8B-Instruct) and retains only the hidden states at a selected Transformer layer $\ell$ aligned with the $T$ response tokens, $[\mathbf{h}_0^{(\ell)}, \dots, \mathbf{h}_{T-1}^{(\ell)}]$. The prompt provides reading context to the proxy without entering the pooled trajectory, and layer $\ell$ is chosen once via inner prompt-grouped cross-validation on the enrollment split and frozen thereafter.

To preserve both global activation location and coarse progression from the start to the end of a response, READER applies a length-normalized type-II discrete cosine transform (DCT-II) along the token dimension and retains only the first two spectral modes $r \in \{0, 1\}$:

$$\mathbf{z}_r(p, x) = \frac{\gamma_r}{T} \sum_{t=0}^{T-1} \mathbf{h}_t^{(\ell)} \cos\left[\frac{\pi r}{T}\left(t + \frac{1}{2}\right)\right]$$

with $\gamma_0 = 1$ and $\gamma_1 = \sqrt{2}$. Dividing the orthonormal DCT-II coefficient by $\sqrt{T}$ prevents response length $T$ from mechanically scaling vector magnitude. The zeroth mode (DC) $\mathbf{z}_0$ is the mean response activation, while the first AC mode $\mathbf{z}_1$ contrasts earlier and later tokens with zero-sum weights and is invariant to any constant offset along the trajectory. Concatenating both yields a deterministic $2d$-dimensional fingerprint $\mathbf{u}(p, x) = [\mathbf{z}_0^\top, \mathbf{z}_1^\top]^\top$. Variance decomposition across Agent500 and Math100 confirms that $q=2$ sits at the sweet spot between source separation and domain shift, outperforming wider bandwidths ($q \ge 3$) on three of four attribution metrics while cutting representation size and readout cost by at least one-third.

**2. Bayesian Evidence Accumulation: training once at enrollment and serving any query budget**

Training separate aggregators for every possible audit length $K$ is impractical in live deployment, whereas majority voting or probability averaging discards calibrated confidence from weaker individual clues. READER fits a coordinate standardizer (zero mean, unit variance) and a multinomial linear probe $q_\theta(c \mid \mathbf{u}) = \operatorname{softmax}(\mathbf{W}^\top g_\psi(\mathbf{u}) + \mathbf{b})_c$ once on individual enrollment responses to approximate the single-response source posterior conditioned on the prompt.

Under a stateless query protocol—where responses are conditionally independent given the source and observed prompts, and prompt selection is independent of source identity—Bayes' rule factorizes the joint posterior into a product of single-response posteriors. Taking logs, applying prior correction, and normalizing by $K$ yields a budget-agnostic decision score:

$$S_c(\mathcal{X}_{1:K}) = \frac{1}{K} \sum_{k=1}^{K} \log\!\left(q_\theta(c \mid \mathbf{u}_k) + \varepsilon\right) - \frac{K-1}{K}\log \pi_c$$

where $\pi_c$ is the class prior (reducing to mean log-posterior accumulation when classes are balanced, $\pi_c = 1/C$) and $\varepsilon > 0$ ensures numerical stability. READER predicts $\widehat{y} = \arg\max_c S_c(\mathcal{X}_{1:K})$, reusing the exact same probe from $K=1$ to $K=100$ and beyond. For open-set deployment, calibrating a threshold $\tau_K$ on $\max_c S_c$ enables abstention when none of the enrolled models is plausible.

**3. Static Relationship Readout: auditing model lineage in the same spectral space**

Beyond dynamic attribution, READER tests whether the same DC–AC coordinates capture evolutionary and derivative relationships among models. On a balanced pairwise lineage task derived from Bench-A, READER reuses the modal proxy layer selected on Agent500 without retraining the proxy, computes prompt-aligned cosine similarities separately for the DC and first AC blocks, averages each over the 600 aligned prompts, and fits a linear SVM on the resulting 2D feature. Ablations reveal a clear division of labor: DC anchors single-response identity, whereas the first AC mode is essential for pairwise lineage discrimination and cross-domain transfer.

### Loss & Training
Each fold-local linear probe is trained via full-batch L2-regularized cross-entropy with weight decay $\lambda = N_{\mathrm{tr}}^{-1}$ applied only to the weight matrix $\mathbf{W}$ (bias $\mathbf{b}$ unregularized). Optimization uses Adam at learning rate $10^{-3}$ with cosine decay toward 1% over a 100-step horizon, run for just 40 steps. Because the proxy LLM remains completely frozen, trainable parameters total only 768K–819K per fold (roughly 0.2% of fine-tuned DeBERTa-v3-large); fitting the linear head takes 0.4–0.5 s per fold on an RTX A6000, and end-to-end single-response latency is 5.5–25.1 ms.

## Key Experimental Results

### Main Results
The authors introduce **Agent500** (500 agent-style prompts spanning 10 software-engineering and operational workflows × 100 candidate sources—50 local checkpoints and 50 API endpoints—yielding 50,000 interactions evaluated via 5-fold prompt-grouped cross-validation) alongside **Math100** (100 proof-oriented mathematics prompts × the same 100 models, 10,000 interactions). The table below summarizes 100-way attribution on Agent500 and zero-retraining transfer under response truncation and domain shift at $K=100$.

| Method | Agent500 Acc@1 | Agent500 M-F1@1 | Agent500 Acc@100 | Agent500 M-F1@100 | 64-Token Trunc. Acc@100 | Math100 Acc@100 |
|--------|----------------|-----------------|------------------|-------------------|-------------------------|-----------------|
| Random | 1.0% | 1.0% | 1.0% | 0.7% | 1.0% | 1.0% |
| LLMmap† | 21.2% | 18.9% | 52.2% | 42.3% | 14.4% | 12.8% |
| DNA / MPNet† | 11.9% | 10.9% | 70.6% | 64.4% | 2.6% | 4.6% |
| DNA / BGE† | 19.1% | 18.8% | 79.0% | 73.9% | 3.8% | 10.2% |
| DNA / Qwen-Emb† | 18.5% | 19.2% | 78.6% | 73.5% | 2.0% | 14.2% |
| FT DeBERTa | 33.0% | 29.5% | 56.8% | 47.1% | 27.8% | 23.2% |
| READER / Llama-3.1-8B | 45.6% | 45.5% | 94.8% | 93.1% | 40.7% | 26.2% |
| READER / Gemma-4-12B | 46.0% | 45.7% | 95.8% | 94.5% | 42.9% | 20.4% |
| READER / Ministral-3-8B | 48.3% | 48.1% | 95.2% | 93.9% | 36.8% | 28.2% |
| **READER / Qwen3.5-9B** | **50.4%** | **50.3%** | **96.2%** | **95.2%** | **50.5%** | **33.0%** |

Note: † denotes dynamic adaptations of fixed-panel methods scored one response at a time. On static relationship classification (Bench-A, 116 balanced model pairs across 20 stratified pair-holdout splits), READER / Llama achieves the highest accuracy (**78.1%**), F1 (**73.1%**), and AUC (**82.8%**), outperforming PhyloLM (75.8% Acc, 69.0% F1, 79.3% AUC), MPT (74.2% Acc, 74.6% AUC), and LLM-DNA / Qwen-Emb (70.4% Acc, 72.3% AUC).

### Ablation Study
The table below reports 4-proxy means isolating Stage 1 trajectory representations and Stage 2 accumulation rules:

| Config | Agent500 Acc@1 | Agent500 Acc@100 | Math100 Acc@100 | Bench-A Pair Acc / AUC | Note |
|--------|----------------|------------------|-----------------|------------------------|------|
| **Stage 1: DC–AC (full)** | **47.6%** | **95.6%** | **27.1%** | **74.8% / 80.4%** | Best overall across attribution, transfer, and lineage |
| w/o DC (first AC only) | 38.3% | 93.9% | 25.4% | 74.8% / 80.0% | Removing DC drops Acc@1 by 9.3 pts; lineage intact |
| w/o first AC (DC / mean) | 47.4% | 95.5% | 23.3% | 54.2% / 62.1% | Removing AC drops Pair Acc by 20.6 pts, Math100 by 3.8 pts |
| Final token | 15.9% | 65.9% | 15.8% | 64.5% / 73.1% | Last-token pooling loses trajectory-wide cues |
| Mean + Maximum | 47.8% | 94.7% | 26.1% | 53.3% / 62.1% | +0.2 pts at K=1, but weaker at K=100, Math100, and Pair |
| **Stage 2: BEA (full)** | 47.6% | **95.6%** | — | — | Reaches **76.8%** at $K=5$, leading at every $K>1$ |
| Probability averaging | 47.6% | 94.3% | — | — | 72.3% at $K=5$ (-4.5 pts vs BEA), -1.3 pts at $K=100$ |
| Majority voting | 47.6% | 92.3% | — | — | 64.4% at $K=5$ (-12.4 pts vs BEA); discards confidence |

### Key Findings
- **Complementary roles of DC and first AC**: Removing DC degrades single-response Agent500 accuracy by 9.3 percentage points (47.6% to 38.3%), whereas removing first AC barely affects in-domain Agent500 attribution but collapses Bench-A relationship accuracy by 20.6 points (74.8% to 54.2%) and reduces Math100 transfer by 3.8 points. Mean activation locates model identity, while coarse progression encodes structural behavioral similarity across domains and families.
- **Strong low-budget gains from BEA**: With the exact same frozen linear probe, switching from majority voting or probability averaging to Bayesian log-posterior accumulation raises $K=5$ accuracy from 64.4% / 72.3% to 76.8%, confirming that multiplicative log-space fusion extracts far more value from weak single-turn evidence.
- **Deployment shifts and open-set rejection**: On a 30-API deployment snapshot, domain coverage during enrollment matters far more than volume—reallocating a fixed 400-prompt/source budget to include 100 Medical (MedMCQA) and 100 Physics (PhysicsQA) prompts boosts Acc@100 from 31.7%/19.2% to 90.8%/92.5%. Raising temperature to 1.0 preserves or improves Acc@100 (96.7%–100.0%), whereas a neutral technical style system prompt lowers READER Acc@100 to 40.0%–50.0% (still well above baselines' 13.3%–30.0%). In open-set testing (100 known + 40 unknown sources), calibrated rejection screens out 96.5%–98.0% of unknown groups at $K=100$ (AUROC 0.835–0.865) while maintaining 94.2%–95.6% known-source attribution ranking.
- **Emergent family geometry**: In the original cosine space across eight proxies, median Top-1/Top-5 family purity reaches 84.5%/56.1% versus an 18.4% random baseline (Holm-corrected $p \le 8.0 \times 10^{-4}$), with a median cross-proxy distance-matrix Spearman correlation of 0.818.

## Highlights & Insights
- **Frozen proxy LLMs as universal external instruments**: Rather than accessing target internals or fine-tuning heavy text classifiers, READER leverages an off-the-shelf frozen LLM's hidden trajectory to measure external model outputs, achieving >94.8% 100-way accuracy across four distinct proxy families with <1M trainable parameters and sub-second probe fitting.
- **Minimalist length-normalized DCT-II (DC + AC1) encoding**: Compressing variable-length hidden trajectories into a parameter-free, $O(Td)$ deterministic $2d$-dimensional vector decouples magnitude from response length while simultaneously serving dynamic attribution and static lineage auditing—a clean pattern transferable to authorship attribution, trajectory anomaly detection, and reasoning-trace representation.
- **Budget-agnostic Bayesian accumulation**: Decoupling single-response probing from multi-query decision fusion turns ordinary production traffic into a streaming audit trail that strengthens seamlessly from $K=1$ to $K=100$ without retraining.

## Limitations & Future Work
- **Stateless independence assumptions**: Exact posterior factorization requires conditional independence across requests and source-independent prompt selection. Shared conversational history violates independence (in 5-turn dialogues, accumulating turns 1–5 yields 50.9% accuracy versus 72.6% across 5 independent conversations), and task-based API routing could leak route identity through prompts themselves—motivating dialogue-aware or routing-controlled accumulators.
- **Sensitivity to extreme truncation, unseen domains, and style overrides**: Without retraining, accuracy drops to 13.8%–18.5% at 32 tokens, 20.4%–33.0% on Math100, and 40.0%–50.0% under a uniform neutral style system prompt. Operational deployments must align enrollment data with expected domains and system-prompt policies and refresh enrollment as endpoints evolve.
- **Strict open-set calibration tradeoff**: Targeting >95% unknown-source rejection limits known-source acceptance to 34.8%–36.4%, and a rejected stream cannot automatically distinguish a brand-new unenrolled model from a silently updated version of an enrolled one without periodic drift monitoring.

## Related Work & Insights
- **vs LLMmap / TRAP (active-panel black-box fingerprinting)**: They actively query candidate APIs with shared or adversarial diagnostic prompts to amplify behavioral gaps; READER operates passively on query-varying production traffic without extra API charges, outperforming adapted LLMmap by 96.2% vs 52.2% Acc@100 on Agent500.
- **vs LLM-DNA / PhyloLM / MPT (static functional representations and lineage testing)**: They rely on fixed prompt panels and model-level embeddings or first-token statistics for lineage inference; READER extends black-box provenance to dynamic heterogeneous queries while also outperforming all three on Bench-A static relationship classification (82.8% vs 79.3% / 74.6% / 72.3% AUC).
- **vs REEF / HuRef / watermarking (white-box and pre-deployment provenance)**: They require target weights, internal activations, or pre-deployment watermarking interventions; READER works purely post-hoc on black-box text logs, trading cryptographic single-sample guarantees for broad real-world applicability.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Cleanly formalizes dynamic black-box LLM provenance and unifies frozen-proxy DC–AC spectral encoding with Bayesian evidence accumulation.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Thoroughly validated across 100-way Agent500, Math100, Bench-A lineage, length/domain/dialogue/temperature/style shifts, open-set rejection, and compute profiling.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp problem framing, disciplined ablations, and candid discussion of theoretical assumptions and failure modes.
- Value: ⭐⭐⭐⭐⭐ Offers a low-cost, practical blueprint for third-party API auditing, model substitution detection, and black-box ecosystem governance.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] TextSeal: A Localized LLM Watermark for Provenance & Distillation Protection](../../NeurIPS2026/llm_safety/textseal_a_localized_llm_watermark_for_provenance_distillation_protection.md)
- [\[ICLR 2027\] Sequential Data Poisoning in LLM Post-Training](sequential_data_poisoning_in_llm_post-training.md)
- [\[ICLR 2027\] PrivacyAlign: Contextual Privacy Alignment for LLM Agents](privacyalign_contextual_privacy_alignment_for_llm_agents.md)
- [\[ICLR 2027\] Hidden in Memory: Sleeper Memory Poisoning in LLM Agents](hidden_in_memory_sleeper_memory_poisoning_in_llm_agents.md)
- [\[ICLR 2027\] Where You Inject Matters: The Trust Region Effect in LLM Agents](where_you_inject_matters_the_trust_region_effect_in_llm_agents.md)

</div>

<!-- RELATED:END -->
