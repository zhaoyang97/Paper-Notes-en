---
title: >-
  [Paper Note] OrganizeIt: Compiling Generated Images into Tidy Tabletop Arrangements
description: >-
  [AAAI2027][3D Vision][Tabletop Organization] OrganizeIt combines relational structure and geometric measurements to compile generated goal images into layouts a robot can execute.
tags:
  - AAAI2027
  - 3D Vision
  - Tabletop Organization
  - Robotic Rearrangement
  - Spatial Relations
content_hash: add05f5956566a78
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/robotics/organizeit_compiling_generated_images_into_tidy_tabletop_arrangements/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/robotics/organizeit_compiling_generated_images_into_tidy_tabletop_arrangements/) for clean math rendering, diagrams, and cross-venue search.

# OrganizeIt: Compiling Generated Images into Tidy Tabletop Arrangements

**Conference**: AAAI2027 (acceptance self-reported by the authors; not independently verified)  
**arXiv**: [2612.04581](https://arxiv.org/abs/2612.04581)  
**Area**: Robotics  
**Keywords**: tabletop organization, robotic rearrangement, spatial relations, metric registration, pick-and-place planning  
**Web**: [https://en.papernotes.org/AAAI2027/robotics/organizeit_compiling_generated_images_into_tidy_tabletop_arrangements/](https://en.papernotes.org/AAAI2027/robotics/organizeit_compiling_generated_images_into_tidy_tabletop_arrangements/)  

## TL;DR

OrganizeIt combines object relations and geometric measurements to compile a tidy preview into a layout a robot can execute; on a 1,000-scene simulation benchmark, the full system's tidiness win rate exceeds its loss rate by at least 32.9 percentage points against either single-channel variant.

## Background & Motivation

“Tidy the table” does not say where each object should go. Whether to set out utensils for a meal or clear working space depends on what the user is about to do. SG-Bot can arrange objects from a supplied scene relation graph, but open-ended instructions omit precisely that graph. A generated preview makes one possible goal concrete and gives the user a chance to revise it before the robot moves anything.

A preview, however, provides pixels rather than table coordinates. Registering pens independently may put each roughly in the right place while leaving the row crooked. Conversely, a vision-language model (VLM) can recognize a row without estimating reliable spacing or an off-axis angle. The image may even add a pen or merge two objects into one silhouette. The system needs to recover relations without letting the generated image redefine what is actually on the table.

**Core idea: treat the generated image as a goal specification to compile, letting the VLM specify which quantities must move together and geometric perception fill in the quantities that must be measured.**

## Method

### Overall Architecture

The system starts with one calibrated RGB-D observation and a high-level instruction. Scene parsing builds an inventory: SAM 3 provides masks, calibrated depth provides observed partial point clouds, and RecGen completes meshes at metric scale and estimates current poses without pre-existing CAD models. Preview Generation decides what each object is for and roughly where it should go. Structure Compilation and Metric Grounding turn the resulting image into a parameterized arrangement program.

The system derives all target poses jointly. Relation-Preserving Refinement and Dependency-Aware Execution and Repair turn these targets into a pick-and-place order and check what was actually placed. For ordinary placements, only planar translation and yaw are needed; the table or a declared support determines height. Perception retains the full orientation for out-of-plane reorientation. This is the inference pipeline, with no additional training supervision.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["RGB-D + instruction"] --> B["Preview Generation"]
    B --> C["Structure Compilation"]
    C --> D["Metric Grounding"]
    B -->|goal image| D
    D --> E["Relation-Preserving<br/>Refinement"]
    E --> F["Dependency-Aware<br/>Execution and Repair"]
```

### Key Designs

**1. Preview Generation: decide what activity the arrangement should support**

GPT-5.5 assigns each object a functional role and a rough placement from the observation and instruction. GPT-Image-2 then edits the input image using that plan. A requirement such as putting the cup within reach of the diner is decided first; the image generator then makes a concrete visual choice about where it goes. The evaluation uses the first image, while interactive use allows the user to revise the preview. Compilation consumes the selected image, not the original text plan; object identity and geometry still come from the independent real-scene inventory.

**2. Structure Compilation: express a whole row through shared variables**

The VLM reads the numbered masks of the real scene alongside the unlabeled goal image and writes declarations in a domain-specific language (DSL). In the program $P=(S,\theta)$, $S$ specifies relation types, members, anchors, and discrete options; $\theta$ contains continuous quantities such as position and spacing. The real inventory is authoritative: a depicted duplicate has no new entity to bind to, while an observed but undrawn item can be added to an existing structure. For example, a row of three depicted pens can extend to all six registered pens.

Each planar pose component is written once, and anchors must be defined before use. This makes coverage, conflicting assignments, and dependency order checkable before geometry enters the pipeline. A shared horizontal line writes only the vertical coordinate, leaving the other coordinate to an offset or equal-spacing declaration. The `on_top_of` declaration establishes support without assigning planar position; `in_holder` assigns planar position and yaw together. Explicit collinearity and equal spacing encode more than a chain of pairwise offsets: changing an anchor changes the coordinates its dependents share.

**3. Metric Grounding: measure program parameters rather than accepting independent poses**

The system renders a top-down layout of the real inventory using the VLM's provisional numbers and uses the render to assign candidate goal-image masks to real objects. Several entities may share a mask; unused masks are discarded. Depth Anything 3 predicts depth, and an affine calibration on bare table regions visible in both images brings the estimated tabletop points onto the real table plane. RGBTrack searches jointly over pose and scale within the associated mask. Render-and-compare chooses an orientation using silhouette, depth, and spatial color patterns after removing the overall color shift. The color term can help distinguish opposing orientations when silhouettes look symmetric. Axis labels constrain candidates rather than supplying a final angle; Appendix C.2 drops the axis filter if it leaves no candidate.

Registration measures orientation, while corrected depth and masks provide footprints on the table. Each declaration selects what it needs: absolute positions take footprint centers, offsets use differences between centers, and shared coordinates come from the anchor. An equal-spacing group takes the smallest adjacent edge-to-edge gap along its axis, so one unusually generous gap does not push the entire row off the table. When a shared mask makes an offset unobservable, the system retains the provisional offset converted to table scale rather than treating the missing measurement as zero.

**4. Relation-Preserving Refinement: relax only quantities that can change**

The goal image may draw objects too close for the derived poses to fit. Refinement groups shared variables independently along each table axis: members of a line move together on the shared axis, while stacked or inserted objects move together on both. Offsets and gaps may change to clear collisions or the table edge. Appendix D describes an iterative relaxation driven by springs, collision separation, the table boundary, and gap equalization, followed by writing the achieved values back into the program. If all relations were soft penalties, the optimizer could bend a row just to gain clearance.

Collision checks use complete but approximate meshes as well as observed but incomplete point clouds. The pipeline checks both the absolute layout and the layout re-evaluated from the revised program. Scenes that fail a check are marked degraded, not removed from evaluation. Feasibility is therefore checked and improved on a best-effort basis, not guaranteed for every returned layout.

**5. Dependency-Aware Execution and Repair: turn the layout into an actionable move order**

Target poses do not tell the robot which object to move first. Dependencies arise when an object cannot be lifted, its destination is occupied, or its target support has not arrived. The planner updates a dependency graph as the scene changes and uses depth-first search with backtracking to schedule direct placements and temporary buffer moves. To swap two objects, for example, one can be staged in free space to clear the other's destination. Ordinary moves use top-down transport, and insertion is routed to a dedicated skill. Appendix F.3 notes that insertion covers nearly all out-of-plane cases encountered in the experiments.

After placement, the system measures residuals in collinearity, axial alignment, and spacing from a fresh observation, not from commanded poses. For applicable objects more than 5 mm off an anchor line or more than $5^\circ$ off the target axis, it attempts a correction and skips any move that observed point clouds predict would introduce a new overlap. The same arrangement program thus specifies both the target and what to check after the robot stops.

### A Worked Example

The scene in Appendix B.6 contains a plate, bread, a coffee cup, a phone, and a milk carton. Its 13 declarations anchor the plate absolutely, declare the plate as the bread's support, and assign zero planar offset to the bread. The cup shares the plate's vertical coordinate and only needs a horizontal offset. The milk carton shares the phone's horizontal coordinate and needs only a separate absolute vertical coordinate, avoiding a double assignment.

Metric grounding replaces the cup's normalized horizontal-offset seed of 0.42 with a measured 0.197 m; the values use different units and cannot be subtracted directly. Refinement moves the carton 1 cm toward the user to clear the table margin without breaking its shared column with the phone. The example separates “which line must this object be on?” from “where on that line should it go?”

## Key Experimental Results

### Main Results

Tidiness asks which layout is better organized; user intent asks which better serves the activity described in the prompt. Each pair of post-execution renders is judged twice with the order swapped. Agreement or one tie plus one preference yields a win or loss, two ties yield a tie, and opposite preferences yield an inconsistent verdict. The percentages below are from OrganizeIt's perspective and use all scenes as the denominator, not just decided pairs.

| Dataset | Judge | Tidiness win / loss | User intent win / loss |
| --- | --- | ---: | ---: |
| SG-Bot (90 scenes) | GPT-5.5 | 52.2% / 31.1% | 57.8% / 13.3% |
| SG-Bot (90 scenes) | Claude Opus 4.8 | 47.8% / 28.9% | 46.7% / 27.8% |
| SG-Bot (90 scenes) | Gemini 3.1 Pro | 52.2% / 34.4% | 45.6% / 34.4% |
| OrganizeIt (1,000 scenes, vs. human reference) | GPT-5.5 | 23.6% / 60.4% | 32.5% / 46.6% |

In Table 2, both methods receive the same explicit relation graph and use the same simulator teleport executor. The comparison tests layout quality, not intent inference from open-ended instructions or hardware grasping success. All three judges favor the same method, with a smallest tidiness win-minus-loss margin of 17.8 percentage points; Appendix A.6 treats the small-sample comparison as directional evidence. The OrganizeIt benchmark covers 10 scenario types, 74 activities, 100 object categories, and 766 assets. Its simulated inputs use initial masks from the instance buffer and predicted masks for goal images; the real-robot pipeline predicts masks on both sides (Appendix F.2).

The UR5e experiments tested 5 fresh shuffles in each of four domains: dining table, kitchen countertop, study desk, and workbench. All 20 trials yielded a feasible target arrangement and move order, and the paper separately shows 9 physical rollouts.

### Ablation Study

| Config (left vs. right) | Tidiness win / loss | User intent win / loss | Note |
| --- | ---: | ---: | --- |
| Full system vs. perception-only | 56.6% / 17.7% | 43.5% / 22.1% | Removes structure compilation but retains mask association |
| Full system vs. VLM with goal image | 52.9% / 20.0% | 47.0% / 21.4% | Removes metric perception; VLM estimates the values |
| Full system vs. VLM without goal image | 59.8% / 20.1% | 47.8% / 25.1% | Removes metric perception and the goal image |
| VLM with vs. without goal image | 42.7% / 33.0% | 30.5% / 37.6% | Tests image conditioning without metric perception |
| Plan-then-edit vs. direct editing | 51% / 22% | 85% / 5% | 100 representative scenes; compares previews, not physical layouts |

The first four rows are from Table 3; the last is from Table 4 in Appendix A.3. The two VLM variants receive actual object dimensions and a numeric angle-increment field, so neither is denied all scale information. Table 3 describes the main experiment as covering 1,000 scenes; Table 10 in Appendix A.8 specifies 999 scenes for the perception-only comparison for both judges. The percentages above are reported as in the main table without inferring sample counts from them.

### Key Findings

- The full system's tidiness margins over the two single-channel variants are 38.9 and 32.9 percentage points. After clustering by template, the full system's advantage over all three ablations remains significant on both metrics. The observed user-intent disadvantage of giving the VLM the goal image without metric grounding is not significant after clustering (Appendix A.7).
- Human validation compares tidiness verdicts on 100 scenes. When both raters choose a winner, human–human agreement is 83.0%, and human–VLM agreement is 79.9%. GPT-5.5 is −1.6 percentage points below the human agreement reference, with a 90% confidence interval of [−4.0, +0.7] within the specified ±5 percentage-point equivalence margin. This does not validate intent scoring or cover pairs where a rater abstains.
- Across the 20 real-scene trials, the observation-to-executable-layout pipeline takes 208.0 seconds on average, excluding arm motion; services were warm and scenes were processed serially (Appendix A.5). Planning all layouts does not establish 20 successful physical executions.

## Highlights & Insights

- Registration provides evidence, not commands. An imprecise local observation is more likely to shift a row or change its spacing than to scatter its members in different directions.
- A generated image proposes how to arrange objects; the real inventory determines what can be arranged. In the pen example, the extra depicted pens have no real identity and are discarded. The insertion relation places the real pens without depending on their occluded silhouettes.
- The same program guides placement and verification. In shelf restocking, a goal program could record which items share a row and which tray supports each one. The robot could then check these conditions without requiring its execution image to match the preview pixel for pixel.

## Limitations & Future Work

- The DSL captures axis-aligned rows and columns well but lacks higher-order relations for diagonal rows and radial layouts, which fall back to offset chains. Support for off-axis object orientation does not imply that refinement preserves a diagonal group's shape.
- Single-view geometry is less reliable for small, thin, or reflective objects, and objects can slip during manipulation. Appendix D marks 30 simulated scenes as degraded without excluding them. Multiple views and feedback during transport would address these errors more directly than relaxing the post-execution thresholds.
- The main comparisons under open-ended instructions are internal ablations. The authors write reference layouts in the same DSL, and the primary judge also performs internal reasoning. A full Gemma-4-12B rerun reproduces the directions of the main comparisons in Appendix A.8, but the magnitude under an equally capable independent judge remains unverified.

## Related Work & Insights

- **vs SG-Bot**: Both approaches use explicit object relations. SG-Bot accepts an externally specified relation graph; OrganizeIt can extract relations from its own preview and instantiate them using real object geometry. The shared-graph experiment does not test SG-Bot on open-ended instructions.
- **vs DALL-E-Bot**: Both use an image as a tidying goal, but DALL-E-Bot-style object-wise goal matching does not explicitly couple placements across a group. OrganizeIt retains group relations at the cost of generating checkable declarations and spending additional computation on solving and move planning.

## Rating

- Novelty: 4/5. Compiling relations and continuous parameters separately makes it possible to reuse the same program in later stages.
- Experimental Thoroughness: 4/5. Ablations, judge validation, and physical demonstrations complement each other, but external baselines on the open-ended benchmark and hardware success-rate evidence are limited.
- Writing Quality: 4/5. The methods and appendices complement each other; the scope of feasibility and the denominators of preference rates require the appendix.
- Value: 4/5. The work provides a concrete interface from image goals to verifiable robot rearrangement.
