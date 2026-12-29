# When two paths can share a deformation

The optional `--adaptive` mode addresses a specific failure of the [standard tracker](METHODS.md). A path can drift toward a different layer while remaining smooth and free of collisions. On development site 31, for example, both output meshes passed the geometric checks but only five of 493 positions matched both target surfaces. The adaptive version reaches 170 of 493 at this location. This is still a poor result.

The mode keeps the same input and output formats. It is available for the small-patch command. The wide strip and the original gallery retain the original method. This lets reviewers reproduce either comparison without mixing versions.

```sh
python -m benchmark.demo adaptive-demo --adaptive
python -m benchmark.download cache --groups 139
python -m sheet_continuation cache/139/w047 https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0139/volumes/20250728140407-9.362um-1.2m-113keV-masked.zarr/0 --row 51 --column 100 --axis y --adaptive --out adaptive-patch
```

## Method

1. Start with the standard pair of independent paths. At the estimated depth of each, interpolate the local CT slope in both directions. Compare those slopes with finite differences of the path. Record the mean absolute discrepancy across both directions and both paths as `slope_residual`.
2. Correct each path halfway toward a surface whose differences fit the CT slopes by least squares. Fix the incoming edge at zero depth. A discrete cosine transform implements the Poisson solve on a reflected domain. The tests compare the solve with a direct least-squares system.
3. Compute one additional guess for how the whole stack of sheets bends. Pool CT gradient products across depth with a Gaussian weight centered on the guide, standard deviation 16 voxels. Smooth each product over five voxels in both in-plane directions. Form the two structure-tensor slopes and integrate the field with the same least-squares solver.
4. Within each column, subtract the median of the nearest 28 samples at the appropriate end of that shared displacement. Hold each correction at zero for the first 12 steps from its anchor and fade it in with a cubic smoothstep through step 32.
5. Increase the weight of this shared prediction linearly from zero at residual 0.135 to one at 0.160 depth voxels per sample. The report records `shared_weight`. The estimate can fail when adjacent sheets bend differently. It also depends on the guide following the correct sheet near its two ends.
6. Apply the ordinary geometry checks. Additionally, require the pooled prediction's median gap to be at least ten voxels in the same direction as the proposed pair. The signed value appears as `shared_gap`. This check can reject useful proposals. Neither the residual nor the weight is a calibrated probability.

The thresholds were chosen with access to the original cases. Only the test below uses locations selected after this development. No learned model or target mesh is used by the inference code. The [implementation](sheet_continuation/adaptive.py) uses NumPy and SciPy.

## New test on PHerc. 1447

[All 12 comparisons](results/tilted/Comparison.png) · [Per-site counts](results/tilted/scores.csv) · [Locations, decisions and sampled CT hashes](results/tilted/cases.json)

The trial selected twelve more locations using the published grids only, alternating source and donor pairs w058/w060 and w060/w062. Seed 21707 controls the order of candidate centers. Mesh support rectangles and expanded XYZ boxes exclude the previous twelve sites and previously selected new sites. The same scan and same three meshes are used throughout. This tests spatial transfer within a scroll, with no claim of independence at the scroll level.

The test uses measured CT and modifies only the guide. Each transition follows a cosine ramp of width 3, 4.5 or 6 original intervals centered 1.25 intervals off the middle. Its center shifts by ±0.30 row intervals per column. The donor comes first in six cases. Unlike the earlier straight, centered examples, the switch location changes along the patch. An additional run on the source guide at each location checks for unwanted splitting. These unmodified guides can contain real errors themselves.

Solver settings, case order, profiles and measurements were fixed locally before scoring these twelve examples. The selection and transform functions appear in [choose.py](benchmark/choose.py) and [tilted.py](benchmark/tilted.py). The release contains the full set of cases, including failures. Plot labels 01–12 correspond to zero-based indices 0–11 in the CSV.

| Method | Raw paired hits | Paired agreement | Withheld counted as misses | Control splits |
|---|---:|---:|---:|---:|
| Greedy peak tracker | 1,091 / 5,916 | 18.4% | — | — |
| Standard | 2,621 / 5,916 | 44.3% | 43.6% | 1 / 12 |
| Adaptive | 3,462 / 5,916 | 58.5% | 58.5% | 1 / 12 |

Adaptive tracking gained 841 paired hits and improved 10 of 12 patches. The median change per patch was +15.6 percentage points. At example 03 the score fell from 80.3% to 57.8%. At example 11 the adaptive score was only 20.7%, yet the surfaces passed geometric checks. Both methods split the same unmodified guide at example 01. No other control split. Treat these results as evidence about recovery of a geometric perturbation. There is no evidence here that a particular new letter will become legible.

Each image shows the central CT section of a patch. Each map underneath shows 29 × 17 paired comparisons to the original and donor surfaces, using the nearest bilinear cell on each reference. All fields and all controls are evaluated. The trial includes no model-based Retrace outputs since we have no matched published predictions for these new injections.

The original standard method appears as `independent` in this trial because its two edge transports are independent. Each path still shares evidence across columns. The earlier `columns` comparison in the main study disables that sharing and represents a different method. Greedy is a baseline without a release gate.

## Original development cases

[Adaptive decisions and scores](results/adaptive/scores.csv) · [Geometry reports](results/adaptive/reports.json)

| Cases | Standard | Adaptive | Standard pairs exported | Adaptive pairs exported |
|---|---:|---:|---:|---:|
| Nine PHerc. 139 reported switches | 3,429 / 4,437 | 3,474 / 4,437 | 7 | 7 |
| Twelve PHerc. 1447 straight injections | 3,124 / 5,916 | 4,361 / 5,916 | 11 | 12 |
| Fourteen unmodified controls | — | — | 1 | 0 |

The adaptive method matched 3,049 of 3,944 positions on the eight PHerc. 139 sites shared with Retrace, or 77.3%. Retrace scored 95.2%. The adaptive version withheld all seven additional VOLUTA jump probes, including the one the original version exported. Their true target assignments are unavailable. On development site 17 the paired count fell from 327 to 211. The scores above include every raw proposal.

## Reproduce

Run the following from the project root with the [tested dependencies](requirements-tested.txt). Use a fresh destination each time. The added CT cases and controls require roughly one more gigabyte of free space for replay and caching. Reference scoring uses the same point-to-bilinear-cell distances described in [METHODS.md](METHODS.md).

```sh
python -m benchmark.tilted --cache cache --out new-tilted
python -m benchmark.tilt_plot --cache cache --results new-tilted --out new-tilted/Comparison.png
```

The first command accepts `--saved` after a prior run. To re-evaluate the 43 original cases, first run the main study in METHODS.md to populate the cases directory and then run the following.

```sh
python -m benchmark.adaptive_study --cache cache --out new-adaptive
```

All adaptations of the CT scans and surfaces remain under the [data terms](DATA.md).
