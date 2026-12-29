# Local preregistration for a stricter adaptive export rule

Prepared 29 December 2026. This is a prospective local test plan. Retain the dated file and its checksum with the solver, site list and selector before reading test CT or scoring. This is not a third-party registration.

## Question and frozen decision

Does requiring a larger gap prevent unnecessary splits of unmodified guides, and what useful output would it suppress? All previously seen examples, including the 12 tilted tests and their controls, count as development for this rule. Their results cannot validate it.

Run the published adaptive solver once per input, using the code identified by benchmark/trial-sha256.txt and pitch 2.5. Let B be its original export decision, including its shared-gap and geometry checks. Define G as B AND abs(median_gap) >= 5 * pitch. The median is the signed dense median, before rounding. At this pitch equality at 12.5 native voxels passes. Leave all other checks and both raw surfaces unchanged. Any G export absent under B indicates a software error. This experiment tests only one pitch.

## Fixed sample and procedure

Use PHerc. 1447 volume 20250521151220 and the published guides at 8.640 micrometres per voxel. Freeze 12 center locations chosen by geometry alone with seed 928741. In zero-based order 0 to 11 the even indices use w058 to w060 and the odd indices w060 to w062. Each entry below is a source row and column.

    (77,15) (108,270) (150,99) (58,241) (61,130) (167,51)
    (205,162) (107,130) (41,263) (188,233) (96,286) (48,301)

The selector requires valid source and donor support, halo gaps between 5 and 55 voxels, and core gaps from 16 through 40. It excludes the previous 24 locations and newly selected sites using mesh support rectangles plus physical core boxes padded by 90 voxels. Before scoring, independently verify disjoint sampled voxel support using cubic interpolation bounds, normal offsets through ±78 voxels and trilinear neighbors. Overlap of downloaded storage chunks is harmless. If conservative boxes overlap, check actual sampled voxel indices. Disclose unresolved overlap and do not characterize affected cases as disjoint.

For each site use benchmark.tilted.guides with that exact index and the unchanged direction, offset, width and tilt schedule. Test both the original source and the injected guide on the same CT. Score the two targets in anchor order, reversing them when the donor comes first. Keep one row per site per input, with CT hash, signed median gap, reasons, both export decisions and raw paired hits for the injection. No case replacement, threshold adjustment, early stopping or exclusion based on outcomes. Retry technical failures only on identical inputs. Report an incomplete study if any site remains missing.

## Primary measurement and required harm accounting

The sampling unit is a site. Report unmodified-guide exports under B and G, plus the **paired absolute reduction** in exports, sum(B_control − G_control) / 12. List the affected site IDs. An export on an unmodified guide is a proxy alarm. The original tracing could itself be wrong. Zero baseline events give no evidence of reduced alarms.

For every injection count H_i of 493 positions where both candidates lie within five native voxels of their respective complete bilinear target cells. Report B and G export counts, total paired yield with rejected outputs counted as misses, and the **lost yield** sum((B_injected − G_injected) × H_i) / 5,916. Show each newly rejected site's H_i and the worst site loss, including a lost export even when H_i is zero. Conditional agreement among exported cases alone cannot establish benefit.

Call the result a reduction without observed paired-hit loss only if at least one control export is prevented and zero paired hits are lost. Describe any nonzero loss as a tradeoff. If no control export is prevented, report no observed benefit. Neither a positive result nor zero counted losses establishes safety. Report counts and fractions descriptively. The rules are nested, the two inputs share each site, and sites share a scroll. Treating vertices as independent trials or testing a symmetric null for the direction of a forced subset would overstate the evidence.
