---
title: >-
  [Paper Note] Advancing Multimodal Large Language Models for Oracle Bone Inscription Interpretation via Grounded Chain-of-Thought
description: >-
  [AAAI 2027 (acceptance as stated by the authors)][VLM Reasoning][oracle bone inscription interpretation] OBIVR fine-tunes a multimodal large language model in stages using OBI-GCoT glyph boxes, reading paths, and interpretations, reaching 0.456 joint localization–recognition F1 at IoU 0.50 and 0.789 interpretation BERTScore on the OBI-GCoT test set, but trailing AlphaOracle on handwritten PD-OBS.
tags:
  - "AAAI 2027 (acceptance as stated by the authors)"
  - "VLM Reasoning"
  - "oracle bone inscription interpretation"
  - "vision-language reasoning"
  - "visual grounding"
  - "reading order"
  - "grounded chain-of-thought"
content_hash: b06baeba8f71ed32
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/vlm_reasoning/advancing_multimodal_large_language_models_for_oracle_bone_inscription_interpret/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/vlm_reasoning/advancing_multimodal_large_language_models_for_oracle_bone_inscription_interpret/) for clean math rendering, diagrams, and cross-venue search.

# Advancing Multimodal Large Language Models for Oracle Bone Inscription Interpretation via Grounded Chain-of-Thought

**Conference**: AAAI 2027 (acceptance as stated by the authors)  
**arXiv**: [2612.07018](https://arxiv.org/abs/2612.07018)  
**Code**: [https://github.com/OBI-Future/OBI-GCoT](https://github.com/OBI-Future/OBI-GCoT)  
**Area**: VLM Reasoning  
**Keywords**: oracle bone inscription interpretation, vision-language reasoning, visual grounding, reading order, grounded chain-of-thought  
**Web**: [https://en.papernotes.org/AAAI2027/vlm_reasoning/advancing_multimodal_large_language_models_for_oracle_bone_inscription_interpret/](https://en.papernotes.org/AAAI2027/vlm_reasoning/advancing_multimodal_large_language_models_for_oracle_bone_inscription_interpret/)  

## TL;DR

OBIVR fine-tunes a multimodal large language model in stages using OBI-GCoT glyph boxes, reading paths, and interpretations, reaching 0.456 joint localization–recognition F1 at IoU 0.50 and 0.789 interpretation BERTScore on the OBI-GCoT test set, but trailing AlphaOracle on handwritten PD-OBS.

## Background & Motivation

Interpreting an oracle bone rubbing is not just a matter of classifying one cropped glyph at a time. Incised marks, damage, and layout complicate localization, and a single rubbing may carry several divination statements. Datasets such as Oracle-50k and HUST-OBC support isolated glyph recognition, but do not directly teach a model which statement a box belongs to or which glyph should follow it. General-purpose multimodal models may recognize a divination inscription and produce plausible modern Chinese without supporting glyph evidence.

The difficulty is that spatial neighbors are not necessarily textual neighbors. A training target that pairs the whole image with only the final interpretation does not check whether the model found the right glyphs or connected them in order, and does not distinguish grounded readings from invented restorations. Conversely, supervision on boxes and glyph classes alone does not establish what a divination statement means.

**Core idea: first teach the model to link glyphs to image regions, then reuse the same region identifiers across the expert reading path, transcription, and modern interpretation so that the intermediate claims can be checked against the image.**

## Method

### Overall Architecture

OBI-GCoT supervision construction converts boxes, expert reading paths, and linguistic annotations for full rubbings into seven instruction tasks. OBIVR first learns region–glyph correspondence through glyph grounding adaptation, then proceeds through reading-path warm-up and grounded reasoning tuning. These are training phases of one multimodal model, not separate models chained at inference time.

At inference time the model receives a rubbing and an instruction. In full interpretation mode it generates an unordered region inventory, then reuses its identifiers to reconstruct the reading path, align glyphs, and provide a transcription, evidence analysis, and modern Chinese interpretation. The expert path is a training target, not an inference input in this mode; the question supplies candidate boxes when the ordering task is evaluated on its own.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["OBI-GCoT<br/>supervision construction"] -->|grounding samples| B["Glyph grounding adaptation"]
    B -->|merge adapter| C["Reading-path warm-up"]
    A -->|ordering samples| C
    C -->|continue the same adapter| D["Grounded reasoning tuning"]
    A -->|seven training tasks| D
    D -->|deploy trained weights| F["Interpretation model"]
    E["Rubbing and instruction"] -->|inference| F
    F --> G["Grounding and reading path<br/>transcription, analysis, interpretation"]
```

### Key Designs

**1. OBI-GCoT supervision construction: link each interpretation to checkable boxes and reading order**

The data come from 10,077 OBIMD images and 7,414 images curated from the *Collections of Oracle Bone Inscriptions*. Table 1 reports 17,491 images, 181,591 glyph boxes, 40,792 sentences, and 2,902 glyph classes. Some boxes, classes, and glyph sequences are reused from OBIMD; additional annotations align visible glyph locations with reading order, punctuation, and gaps. Qwen 3.7-Plus generates modern Chinese interpretations and analyses from transcriptions for expert checking, rather than filling gaps from the rubbing. The appendix distinguishes the two review tracks: punctuation and transcription were checked for 18,851 newly curated sentences, whereas checks on OBIMD focused on the modern Chinese translations.

The same annotations support several kinds of question answering. Spatial grounding (SG) covers counting and existence, reading a supplied box, and finding a box for a given character. Ordering (OD) reorders shuffled candidate boxes. Interpretation (ITP) covers direct sentence understanding and Visual CoT without explicit region binding, while grounded chain-of-thought (GCoT) elicits regions, reading order, glyphs, transcription, and interpretation step by step. The four styles yield seven tasks. Missing single glyphs, longer gaps, and punctuation receive separate markers: a gap is part of the reading, not a blank the generator should fill.

**2. Glyph grounding adaptation: teach the base model to read glyphs on full rubbings**

Stage 1 starts with Qwen3-VL-8B-Instruct and learns to find and identify ancient glyphs from character-level supervision. The model generates coordinates normalized to 0–1000 and their glyph labels through its existing autoregressive interface, without adding a detection head. This lets coordinates and glyphs appear in later reasoning sequences without having to attach a separate detector's output to the language model.

The model is not yet asked to explain entire sentences. Merging this adapter into the backbone gives the later phases region–glyph correspondence as a starting point for learning which positions form a coherent transcription. Grounding supervision alone does not confer historical semantics: Stage 1 performs well on localization in the ablation, but remains far below the full model on interpretation metrics.

**3. Reading-path warm-up: convert spatial candidates to textual order**

Stage 2A adds a fresh LoRA adapter to the merged backbone, mixes the three spatial grounding tasks with OD, and upweights OD in sampling. Given shuffled candidate boxes, the target is to recover the expert reading path. The model learns how to connect regions rather than generating a fresh set of glyph boxes. Keeping localization and recognition examples in the mix is intended to keep the learned order tied to glyph evidence.

Normalized coordinates provide a common way to refer to locations across resolutions, not a solution to layout variation. Expert paths teach where to skip a gap and which region to read next instead of imposing one global scan direction. The path is supervised as part of the target sequence; there is no separate path prediction head.

**4. Grounded reasoning tuning: keep region references attached to the interpretation**

Stage 2B continues training the same Stage 2A adapter, adding direct sentence understanding, Visual CoT, and GCoT to the four existing tasks. Direct interpretation supplies semantic targets, Visual CoT teaches layout descriptions and explanatory cues, and GCoT binds those explanations to inspectable regions. A full GCoT response lists an unordered region inventory, references identifiers in expert reading order, and aligns glyphs to those same identifiers.

The appendix prompt distinguishes six sections: `GROUNDING`, `READING_PATH`, `GLYPH_ALIGNMENT`, `TRANSCRIPTION`, `ANALYSIS`, and `INTERPRETATION`. The inventory contains coordinates, the reading path refers only to identifiers, and the alignment maps those identifiers to glyphs. If a date is wrong, a reviewer can check whether the model chose the wrong box, placed it in the wrong order, or misread the glyph. The ability to trace a mistake through the format does not show that the model actually relied on its reported evidence.

### A Worked Example

In Figure 9, OBIVR begins by listing candidate glyph boxes. The first three shown are `[567, 105, 638, 218]`, `[575, 275, 631, 425]`, and `[553, 460, 583, 545]`; the visible reading path begins with those boxes, labeled “癸,” “未,” and “卜,” respectively. The resulting date and divination event can then be traced back to glyph evidence instead of being inferred from the genre of the rubbing alone.

The figure shows an excerpt, so the omitted parts do not establish the full path. The analysis mentions “癸卯,” whereas the shown opening sequence and final interpretation correspond to “癸未”; the reference has two statements on the same rubbing, one with each date. The example illustrates how to check the glyph evidence, not that every section of the output is fully aligned.

### Loss & Training

Stage 1 uses autoregressive maximum likelihood on the target response. Stage 2 retains the same response-level loss and assigns sampling weights to tasks. With $\mathcal T$ denoting the seven tasks and $D_\tau$ their respective datasets, Eq. (3) gives the objective:

$$
\mathcal L_{S2}=\sum_{\tau\in\mathcal T}\lambda_\tau\,\mathbb E_{(I,Q,Y)\sim D_\tau}\big[\ell_{\mathrm{AR}}(\theta_2;I,Q,Y)\big].
$$

Here $I,Q,Y$ are the image, instruction, and target response, and $\lambda_\tau$ is the task sampling weight. Stage 2A samples only four tasks; Stage 2B uses all seven. Image and instruction tokens are masked from the loss and serve as conditioning context. The path is encoded in the target response, with no separate path loss.

Both stages freeze the original backbone and train LoRA on the language model's attention and MLP projections. Stage 1 uses rank 32, a global batch size of 16, and a learning rate of $10^{-4}$ for 3 epochs. Stage 2A uses rank 64, a global batch size of 64, and a learning rate of $10^{-4}$ for 1 virtual epoch. Stage 2B continues the same adapter with a global batch size of 16 and a learning rate of $5\times10^{-5}$ for 1.5 virtual epochs. The appendix specifies 80,000 and 120,000 samples per virtual epoch for 2A and 2B, respectively; these are not counts of newly annotated examples.

## Key Experimental Results

### Main Results

The table selects representative results from Tables 2 and 5; the comparator can differ by row. Localization F1 follows greedy one-to-one spatial matching at IoU 0.50, ignoring glyph classes. Joint F1 applies a separate one-to-one match with exact glyph-class agreement in addition to the IoU threshold. Both are computed by pooling glyph instances across the test set. YinQiWenYuan has no class labels, so only localization is reported there.

| Dataset | Metric | OBIVR | Comparator | Comparator score |
|---|---|---:|---|---:|
| OBI-GCoT test | Localization F1 (IoU 0.50) | 0.721 | Gemini 3.1 Pro | 0.618 |
| OBI-GCoT test | Joint F1 (IoU 0.50) | 0.456 | Gemini 3.1 Pro | 0.052 |
| YinQiWenYuan | Localization F1 (IoU 0.50) | 0.708 | Gemini 3.1 Pro | 0.562 |
| OBI-GCoT test | BERTScore | 0.789 | AlphaOracle | 0.722 |
| OBI-GCoT test | Mean LLM judge score | 3.58 | AlphaOracle | 3.39 |
| PD-OBS (handwritten) | BERTScore | 0.755 | AlphaOracle | 0.852 |
| PD-OBS (handwritten) | Mean LLM judge score | 4.13 | AlphaOracle | 4.56 |

BERTScore measures contextual token matching. For Visual CoT and GCoT, semantic evaluation uses the extracted final modern Chinese interpretation, not the whole path. The LLM judge score averages ratings from 1–5 assigned by GPT-5.2 against the reference transcription and interpretation. Experts separately cast anonymous pairwise preference votes summarized as Elo ratings starting at 1,500. The appendix recognition prompt fixes `label` to a generic class and does not specify whether class-dependent results in Table 2 use a different prompt; the appendix defines the class metrics, but reproduction requires clarifying the prompt.

### Ablation Study

Table 7 compares training recipes. Both F1 metrics use IoU 0.50, and the last two columns measure interpretation.

| Config | Localization F1 | Joint F1 | BERTScore | Mean LLM judge score |
|---|---:|---:|---:|---:|
| Base model | 0.051 | 0.000 | 0.591 | 1.07 |
| Stage 1 only | 0.722 | 0.458 | 0.607 | 1.88 |
| w/o Stage 1 | 0.171 | 0.086 | 0.593 | 1.26 |
| w/o Stage 2A | 0.714 | 0.453 | 0.708 | 3.34 |
| w/o Stage 2B | 0.717 | 0.455 | 0.677 | 3.27 |
| Full OBIVR | 0.721 | 0.456 | 0.789 | 3.58 |

### Key Findings

- In Table 7, glyph grounding adaptation alone raises localization F1 from 0.051 to 0.722. The main additional benefit of full training is interpretation: BERTScore rises from 0.607 with Stage 1 only to 0.789. Both localization and joint F1 are slightly lower for the full model than for Stage 1 only, so later training does not improve recognition across the board.
- When trained on OBIMD and tested on the self-curated source, localization recall for seen and out-of-vocabulary glyphs is 0.729 and 0.718, respectively, but recognition accuracy conditional on localization is 0.603 and 0.000 (Table 4). Finding the position of an unknown glyph is not the same as deciphering it.
- PictOBI-20k places more emphasis on linking glyph forms to real-world objects. OBIVR scores 41.97%, above its base model at 24.43% but below Gemini 3.1 Pro at 68.00% (Table 6).
- The prose states that AlphaOracle reaches 1.00 on both text similarity measures on handwritten PD-OBS and raises possible contamination; Table 5 lists 0.791 for Token SS and 0.852 for BERTScore. The paper does not clarify whether 1.00 refers to individual examples, so it should not be read as a table mean or as confirmation of contamination.

## Highlights & Insights

- Region identifiers, not long reasoning text, are the transferable idea. A shared key across boxes, reading order, and transcription could help isolate mistakes in other historical documents with nonlinear layouts.
- Learning boxes and glyphs before paths and interpretation separates two supervision bottlenecks. Table 7 shows that reading local details correctly and explaining a whole sentence are distinct capabilities worth optimizing and measuring separately.

## Limitations & Future Work

- The authors note that dense glyphs and multiple statements on one rubbing still make localization or segmentation difficult, while generated interpretations can retain model errors. Expert review can reduce errors but does not make model interpretations authoritative.
- The metrics separate glyph recognition from final interpretation, but Table 5 cannot tell whether the cited path is complete or supports the conclusion. Future work could score sentence membership, reading order, and the evidence for individual claims, with room for multiple readings accepted by experts.
- Localization transfers across sources better than out-of-vocabulary recognition. A useful next step would be to preserve localized but unidentified regions, output candidate meanings and abstention signals, and leave the decision to a human instead of producing only one confident interpretation.

## Related Work & Insights

- **vs OBIMD**: OBIMD provides fine-grained multimodal data. OBI-GCoT reuses annotations such as boxes and reading order and combines them with newly curated data to construct step-by-step interpretation instructions. They are not entirely independent data sources.
- **vs Visual CoT / Grounded CoT**: General approaches also point to explicit regions in multimodal answers. OBIVR uses region binding to encode expert reading paths for ancient glyph sequences, making the ordering of localized regions a supervision target in its own right.
- **vs Chronicles-OCR**: Cross-period OCR evaluation more directly tests text perception. OBIVR also has to recover reading order in irregular layouts and derive modern Chinese meaning from the transcription. Transcribed glyphs are an intermediate result, not the end of the interpretation task.

## Rating

- Novelty: 4/5. The main contribution is putting expert paths, glyph boxes, and interpretations in one training curriculum.
- Experimental Thoroughness: 4/5. It includes main comparisons, ablations, and cross-source tests, but no separate measurement of path correctness or evidence fidelity.
- Writing Quality: 4/5. The framework and metrics are clear, but some claims need reconciliation with the tables and prompt definitions.
- Value: 4/5. Inspectable intermediate outputs can help organize rubbings, but cannot replace expert interpretation.
