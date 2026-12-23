---
title: >-
  [Paper Note] Improve Multi-Instruction Image Editing with Multimodal Structured Reasoning Runtime Control
description: >-
  [AAAI 2027][LLM Agent][Image Editing] A training-free runtime improves multi-instruction editing with history retrieval, checklist evaluation, and state backtracking.
tags:
  - AAAI 2027
  - LLM Agent
  - Image Editing
  - Structured Reasoning
  - State Backtracking
content_hash: ea1d6a5db52fef6e
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/llm_agent/improve_multi-instruction_image_editing_with_multimodal_structured_reasoning_run/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/llm_agent/improve_multi-instruction_image_editing_with_multimodal_structured_reasoning_run/) for clean math rendering, diagrams, and cross-venue search.

# Improve Multi-Instruction Image Editing with Multimodal Structured Reasoning Runtime Control

**Conference**: AAAI 2027 (acceptance reported by the authors; not independently verified)  
**arXiv**: [2603.16967](https://arxiv.org/abs/2603.16967)  
**Area**: LLM Agent  
**Keywords**: multi-instruction image editing, agent runtime, structured reasoning, state backtracking, visual evaluation  
**Web**: [https://en.papernotes.org/AAAI2027/llm_agent/improve_multi-instruction_image_editing_with_multimodal_structured_reasoning_run/](https://en.papernotes.org/AAAI2027/llm_agent/improve_multi-instruction_image_editing_with_multimodal_structured_reasoning_run/)  

## TL;DR

MSRAMIE uses a training-free agent runtime to decompose instructions, retrieve history, evaluate candidates, and backtrack around frozen image editors, improving complete instruction following by 25.29%–134.97% relative across five editors on Complex-Edit-Real while slightly improving aggregate CLIP-I.

## Background & Motivation

Instruction-based editors can modify images from natural language, but asking for several changes in one call exposes a gap between a plausible image and a complete edit. When asked to replace a wall surface, recolor furniture, and preserve the original furnishings, an editor can either omit a requested change or modify something that should stay unchanged. The paper notes that public editing datasets mostly contain short, single-instruction examples. Collecting multi-instruction data and retraining may help, but it does not directly reuse existing editors.

A sequence of local edits is not enough on its own. Each step inherits the previous image: if recoloring changes the composition, the next edit starts from that altered composition. A locally successful edit can also undo an earlier change. The missing capabilities are identifying what remains incomplete in a candidate and deciding which image to edit next. **Core idea: keep the editor and multimodal reasoning model fixed, use a tree for branching and backtracking over image versions, share past attempts through a reference graph, and select the output by checking requirements individually.**

## Method

### Overall Architecture

The user provides one original image and one compound instruction; the remaining rounds run internally. Each round starts from the selected parent state's output image and proceeds through history retrieval, instruction generation, frozen editor execution, checklist evaluation, and state scheduling. Scheduling decides whether to continue from the new image or resume from an earlier version. Inference returns the best candidate and records a topology consisting of a Tree-of-States (ToS) and a Graph-of-References (GoR), without adding a training stage.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Original image and instruction"] --> B["History Retrieval"]
    B --> C["Instruction Generation"]
    C --> D["Frozen editor"]
    D --> E["Checklist Evaluation"]
    E --> F["State Scheduling"]
    F -->|Select next parent state| B
    F -->|Terminate| G["Best image and inference topology"]
```

### Key Designs

**1. History Retrieval: find actions attempted on similar inputs**

A state stores the input image, local action, output image, and evaluation. The root supplies only the original image, with no executed action or evaluation. The reference graph and state tree share these nodes, but reference edges track planning evidence rather than image provenance. Within a depth-limited historical neighborhood, the retriever compares the image about to be edited with historical state inputs using two perceptual distances, LPIPS and DISTS. It selects up to 3 references and passes their actions and relevance scores onward instead of treating their images as new inputs to the editor. Matching input rather than output images helps retrieve actions that may address issues still visible in the current image.

Algorithm 2 ranks candidates by the reciprocal of a weighted sum of the two distances, and the main setup uses a mixing weight of 0.5. Equation (8) puts relevance in $[0,1]$, but Algorithm 2 does not show a normalization step for the reciprocal, and Appendix D.1 describes a 0–100 threshold scale. These descriptions do not uniquely establish the calibration, so no additional normalization formula is assumed here.

**2. Instruction Generation: plan only a few actions for the current image**

The instruction generator uses Qwen3-VL as its multimodal large language model backend. It proposes a local edit from the parent's output image, the yes/no checklist results, and historical actions with their relevance scores. The root's checklist starts as incomplete, and each round can propose at most 2 local actions in the experiments. The generator prioritizes directions not covered by the references rather than simply replaying the most similar instruction.

The generator determines what to change; the frozen plug-in editor performs the edit. A short instruction makes it easier to tell which planned changes failed and lets the system explore alternatives by replacing a local action. The historical actions guide the plan but do not hard-block repetition. Whether an unsuccessful edit is retried depends on the next generated instruction.

**3. Checklist Evaluation: measure completion and identify omissions**

The instruction analyzer breaks the original request into yes/no questions that can be checked visually. The template in Appendix E.2 also supplies the original image so the decomposition can reflect its contents. The visual question answering (VQA) checker compares the original and candidate for the entire checklist, not just for the current action. Algorithm 3 gathers 5 judgments per item; the item counts as complete only when its positive vote share strictly exceeds the threshold. The paper's checklist-based VQAScore is the fraction of items marked complete. Item-level answers go back to the instruction generator, while the dataset-level Complete Instruction Following Ratio (CIF) is the fraction of samples with VQAScore equal to 1.

Identity preservation is measured by CLIP-I, the cosine similarity between CLIP image embeddings of the original and the candidate. Comparing against the original rather than the parent provides a fixed reference for drift across rounds. However, a global proxy cannot establish that every region outside the requested edits is unchanged.

**4. State Scheduling: keep image versions available for backtracking**

In the state tree, each child's input is its parent's output. The scheduler saves each new state and records its reference relationships. It can continue down the current branch or resume from the parent or an ancestor with remaining capacity to branch. Backtracking restores a saved image rather than asking the editor to reverse a failed edit. The main setup in Appendix D.2 allows up to 2 children per state, caps non-root states at $2(C+1)$ for complexity $C$, and sets the maximum depth to $C+1$. A minimum depth also constrains which candidates can be selected as final outputs.

Search stops on completion, budget exhaustion, or when no eligible parent remains. The ranking in Eq. (2) first compares instruction-following scores and then uses CLIP-I to break ties. The last image explored need not be the output, and a higher preservation score cannot outweigh lower instruction completion. The scheduler uses thresholding and ranking; it does not guarantee a globally optimal editing trajectory.

### A Worked Example

Consider recoloring a stool dark green and replacing a wall with wood paneling in an indoor photo while keeping the original lights. This is an illustration of the mechanism, not a measured sample from the paper. The first round could recolor the stool, and the next could use the recolored image as its parent for the wall edit.

If the wall edit reverts the stool to its previous color, the evaluator marks the recoloring requirement incomplete again. If the state is ineligible for expansion, the scheduler can restore the version from before the wall edit and try a more localized instruction. The reference graph can indicate which operation was attempted on a similar image, but it does not splice images from different branches. Final candidates are ranked on the full checklist and their similarity to the original, not on how many attempts produced them.

## Key Experimental Results

### Main Results

Complex-Edit-Real has 7 complexity levels, C1–C7, with 531 cases per level. Each of five editors is compared with its MSRAMIE counterpart using the same original instruction; direct editing calls the editor once, while all harness variants use shared hyperparameters and Qwen3-VL. The table summarizes the aggregates in Table 1. Values to the left of each arrow are from direct editing; values to its right are from MSRAMIE. Relative CIF gains are not percentage-point changes.

| Editor | CIF | Relative CIF gain | VQAScore | CLIP-I |
|---|---:|---:|---:|---:|
| FireRed | 0.5432 → 0.7920 | 45.81% | 0.8726 → 0.9478 | 0.9303 → 0.9332 |
| FluxKlein | 0.6158 → 0.7716 | 25.29% | 0.8978 → 0.9437 | 0.9185 → 0.9224 |
| FluxKontext | 0.3417 → 0.5510 | 61.26% | 0.7542 → 0.8639 | 0.9206 → 0.9251 |
| QwenImage-Edit | 0.3497 → 0.6008 | 71.77% | 0.7623 → 0.8819 | 0.9294 → 0.9335 |
| Step1X-Edit | 0.2908 → 0.6833 | 134.97% | 0.7375 → 0.9122 | 0.9216 → 0.9263 |

Across levels, Step1X-Edit's CIF rises from 0.2908 to 0.6833, a 134.97% relative gain, but FireRed achieves the highest CIF with the harness at 0.7920. Aggregate CLIP-I gains are much smaller at 0.31%–0.51% relative and do not occur at every level: Appendix Table B3 shows FluxKlein's CLIP-I falling from 0.9024 to 0.9015 at C7.

### Ablation Study

The QwenImage-Edit ablation compares four search variants with the same maximum step budget from Table D5, alongside single-shot direct editing as a separate reference. Equal step caps do not imply equal latency. The table uses raw scores from Appendix Tables C1 and C2. Table C2's aggregate percentages are inconsistent with the relative differences between its raw means and with the main table's reporting, so they are not included below.

| Config | Runtime difference | Aggregate CIF | Aggregate VQAScore | C1 VQAScore | C7 VQAScore |
|---|---|---:|---:|---:|---:|
| Direct editing | One call with the full instruction | 0.3497 | 0.7623 | 0.8088 | 0.7172 |
| Resampling | Repeat the full instruction on the original; select the best candidate | 0.4036 | 0.7917 | 0.8514 | 0.7449 |
| Chain-of-States (CoS) | Execute local actions in sequence, without branching | 0.5056 | 0.8115 | 0.8396 | 0.7615 |
| Tree-of-States (ToS) | Branch and backtrack, without reference retrieval | 0.5895 | 0.8666 | 0.8836 | 0.8520 |
| Tree-of-States + Graph-of-References (ToS+GoR) | Add historical references to the state tree | 0.6008 | 0.8819 | 0.8760 | 0.8780 |

### Key Findings

- In aggregate, switching from the state chain to the state tree yields a larger gain than adding the reference graph. At C7, adding the graph raises VQAScore from 0.8520 to 0.8780; at C1, the full system scores 0.8760, below the tree-only result of 0.8836. The increasing trend reported in the main text does not hold strictly for every level.
- The paper assumes independent attempts with a fixed success rate, where failed attempts do not erase prior progress. With a fixed number of actions per round, it derives linear expected growth in attempts with the number of atomic requirements. Within the tested range, Table 2 fits slopes of 1.2630–1.3179 states per complexity level across five editors. This is not a general complexity guarantee for latency or retrieval overhead.
- With an Nvidia H100 and a 4-core CPU, Table 3 reports 8.36 seconds of mean harness overhead per non-root state, excluding the editor; evaluation accounts for 5.22 seconds. Appendix A also shows that increasing the search budget generally improves instruction following but can lower CLIP-I, so completion alone should not determine budget.
- The human comparison covers FireRed only, with 100 pairs sampled per level and 50 evaluated by each of two reviewers. Table 4 reports a preference for MSRAMIE of 0.61 at C1 and 0.82 at C7; metric–human ranking agreement is 0.57 and 0.78, respectively. These are neither human evaluation results for all five editors nor agreement between the two reviewers.

## Highlights & Insights

- The state tree answers which image a candidate was edited from; the reference graph answers which attempt informed the current action. Keeping them separate makes both dependencies inspectable without conflating them with the image-generation path.
- The checklist both ranks candidates and informs the next action. When transferring this idea, preserving item-level results matters: two images with identical completion scores may need entirely different follow-up edits.

## Limitations & Future Work

- The main comparison pits multi-candidate search against single-shot editing. The ablation better isolates search structure but covers only one editor. Deployment comparisons should match wall-clock time or total call costs and test other reasoning backends.
- Search feedback and output selection use the same automatic judgment, which may favor edits the checker recognizes easily. Independent assessment, consistency checks outside edited regions, and reported scoring disagreements would complement global similarity.
- Visual proximity in the search neighborhood does not guarantee that a historical action matches the remaining goals. A useful comparison would add checklist state to semantic retrieval and measure whether it avoids unproductive branches, not just whether it improves final scores.

## Related Work & Insights

- **vs InstructPix2Pix**: InstructPix2Pix learns to edit an image directly from an instruction. MSRAMIE introduces no new editing backbone; it controls when to call an existing one, which local edit to request, and when to resume from a different candidate.
- **vs GenArtist and Tree of Thoughts**: MSRAMIE uses a tree to explore alternatives, but its nodes store recoverable images, actions, and evaluations. A separate reference graph carries past attempts across branches. Unlike multi-turn interactive editing, these search rounds require no additional instructions from the user.

## Rating

- Novelty: 4/5. Separating rollback over image versions from references to prior attempts goes beyond sequential decomposition.
- Experimental Thoroughness: 4/5. Five editors and structural ablations are covered, but the human study and ablation each use only one editor.
- Writing Quality: 4/5. The module data flow and algorithms are clear, but score calibration and some reported percentages need clarification.
- Value: 4/5. A frozen editor can follow compound instructions better, at the cost of repeated generation and visual evaluation.
