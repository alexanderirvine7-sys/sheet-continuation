# How the solver works

A guide that jumps across two sheets can send a renderer into air and back onto a different sheet. The local question is which path the sheet at each edge would follow if we ignored the guide's depth in the middle. The guide still defines the coordinate system. Its geometry can therefore introduce error.

## Model

1. Read a complete 23 × 17 vertex neighborhood in tracking order. Interpolate the inner 15 × 9 nodes with a cubic spline, eight samples per interval. Estimate unit normals from a version smoothed at 1.45 grid cells. Sample 157 trilinear CT values from −78 to +78 native voxels along each normal. The result is a 113 × 65 × 157 array.
2. Smooth intensities at a nominal two voxels. Compute gradients and pool the products of derivatives at five voxels. In each local row–depth and column–depth plane, the dominant eigenvector of the two-dimensional structure tensor estimates the normal to a sheet. Convert its component ratio to a depth slope. Limit extreme slopes and attenuate low-contrast estimates. The implementation assumes uint8 intensity units. See [flow.py](sheet_continuation/flow.py).
3. Start at zero offset along the first row. Predict the next depth from the forward slope and correct it by averaging slopes at the current and predicted points. This is Heun integration. Integrate the transverse slope along the new row by the trapezoid rule. Subtract that shape from the path, smooth the residual laterally with a Gaussian of width 40 native voxels, and add the shape back. A 2% mixture with the smoothed depth limits local ripple.
4. Repeat independently from the last row. No step constrains the two paths to different sheets. This permits agreement on an unbroken guide. The control checks measure how often the paths still diverge.
5. Subsample every fourth position, restoring original row and column order for output. Each surface has two samples per original grid interval. Report median signed gap, minimum consistently ordered gap, peak absolute offset, and triangle diagnostics. The spacing multiplier in the TIFXYZ metadata reflects subdivision. The grid is a local tracing, without a new global flattening.

## When to withhold the pair

A pair is withheld if absolute median separation is below ten voxels, ordering-adjusted separation falls below one voxel anywhere, a path reaches an absolute offset of 75 voxels, or the mesh fails geometric checks. These are heuristic thresholds chosen with access to the PHerc. 139 examples. No reference surface enters this decision.

Checks run on the actual float32 candidates. They flag invalid vertices, degenerate triangles, incident faces forming a turn of at least 90 degrees, alternate-diagonal warnings, nonincident triangle contact and inter-mesh contact. Intersection tests use the NW–SE diagonal, spatial pruning and the separating-axis theorem. A clean result cannot exclude crossings under other interpolation rules or establish sheet identity. Legitimate touching sheets can be withheld. See [validate.py](sheet_continuation/validate.py).

## Study design

This section describes the standard tracker. The [optional adaptive tracker](ADAPTIVE.md) was developed after examining these 43 sites. It has a separate test of 12 new switches and 12 controls. The additional results leave the original benchmarks and strip unchanged.

| Site IDs | Input | Role |
|---|---|---|
| 0–4 | PHerc. 139 w047 | Five patches on a related reported boundary. Sites 0 and 1 informed model development. |
| 5–8 | PHerc. 139 w046 | Four other reported crossings. Sites 5 and 8 failed export. |
| 9 | PHerc. 139 w045 | Disputed location. Withheld. |
| 10–13 | PHerc. 139 w047 and w046 | Four deliberately easy controls selected for strong VOLUTA agreement. All withheld. |
| 14–19 | PHerc. 1447 | First six controlled switches. Site 16 failed export. |
| 20–23 | PHerc. 1447 | Unmodified source guides at the first four controlled sites. All withheld. |
| 24–30 | PHerc. 139 VOLUTA | Seven additional jump probes. Only site 30 exported. The annotations do not name the two correct paths. |
| 31–36 | PHerc. 1447 | Six new geometry-selected injections after the solver and gates were fixed. All exported. |
| 37–42 | PHerc. 1447 | Unmodified guides at the new locations. Site 37 produced a split. |

The [catalog](benchmark/cases.py) supplies centers and axes. The PHerc. 139 reported sites come from [issue 3076](https://github.com/ScrollPrize/villa/issues/3076). We used the current reference turns near each edge, including reversed order at site 4. Approximate endpoint assignments are 46 and 47 at sites 0–3, 47 and 46 at site 4, and 44 and 45 at sites 5–8. Earlier discussion used other version numbers. A single turn per edge is a simplification.

The VOLUTA audit contains 24 retained jumps in 11 windows. We used all seven with complete 17 × 23 neighborhoods around the closest guide vertex, across five windows. Two were reported on both visual passes. The algorithm may miss a jump if its orientation or location is poorly represented by this centered patch. The single export is a sign of limited coverage.

For PHerc. 1447 we intersected source normals with a second published bilinear mesh. A smooth transition spanning four original node intervals blends the coordinate grids into a corrupted guide. The source and donor therefore define the guide as well as the test targets. This controlled experiment tests recovery of known geometric continuations on real CT. It cannot independently certify the input tracings. [choose.py](benchmark/choose.py) reproduces the six additional locations with seed 1492. It excludes overlapping halos and expanded physical boxes and uses geometry only. The first six were selected separately.

## Measurements

At 29 × 17 shared grid positions, compute the distance from each proposed XYZ point to the nearest complete bilinear cell of its target surface. [distance.py](benchmark/distance.py) bounds cells by enclosing balls and axis-aligned boxes, checks the boundary segments, uses Newton iteration and falls back to a stationary polynomial for ambiguous cells. Both distances must be at most five voxels, about 46.8 µm on PHerc. 139 or 43.2 µm on PHerc. 1447. The paired criterion penalizes returning the same surface twice. It does not ensure continuous winding identity between samples.

[Scores](results/scores.csv) include counts at three, five and eight voxels. The main counts include every grid point and every raw candidate. Mark-based counts are supplementary, since the nearest reference cell can differ between methods. Only VOLUTA has marks. The two individual hit counts help separate a one-sided failure from a failure on both sides. Ordinary guide and nearest-peak controls return the same point twice except for fixed anchors. The more informative alternatives are greedy peak tracking, the same tensor tracker with columns propagated independently, and released Retrace meshes.

The PHerc. 139 comparison with Retrace evaluates eight overlapping windows. Both methods are scored on their own XYZ coordinates. The published half-grid begins at row 32 and column 28. Site 4 does not overlap. This is a comparison with released predictions, not a runtime comparison or an independent rerun of Retrace. The comparison score uses VOLUTA, which also derives from CT and can be wrong.

The [additional scan check](benchmark/SECOND_SCAN.md) uses a distinct acquisition. Neither darkness nor its complement uniquely identifies papyrus. It is possible to get higher intensity by following the wrong bright layer. The [per-site file](results/secondary/validation_by_site.csv) includes four sites where mean dark fraction increased relative to the original guide. Site 0 is one of them.

## Run the complete study

The [long-strip experiment](STRIP.md) has its own replay command and score table. It extends four of the cases below in one continuous chart. No strip positions enter the 43-site counts.

For a fast offline check after installing the solver dependencies, run `python -m benchmark.verify` from the project root with Python assertions enabled. It checks the 43 recorded sample digests against the manifest, reads all 40 exported TIFXYZ grids, repeats geometry checks with both choices of diagonal, and checks the pooled counts in the CSV. Use `python -m benchmark.demo demo` to recompute site 1 from the included CT slab. With Node.js 20 or newer, `node tests/check-ui.cjs results/Review.html` exercises navigation and drawing with simulated browser controls. The full study below recomputes all samples from the public sources.

From a fresh directory containing this source, install the dependencies in README.md. The full replay uses 738 primary CT chunks (1,476 MiB), about 81 MB of mesh downloads and 402 MiB for the extra acquisition, plus metadata. Allow about 3 GB of local space for the caches and results. Extra figures may require more raw chunks. Use new result directories. No credentials or paid service are required.

```sh
python -m pip install pytest matplotlib
python -m pytest -q
python -m benchmark.run --cache cache --out replay
python -m benchmark.gallery --cache cache --results replay --out replay/Review.html
python -m benchmark.plates replay/Review.html replay/figures
python -m benchmark.secondscan --cases cache/cases --cache cache/secondscan --results replay/secondary
```

A smaller test is `python -m benchmark.run --cache cache --out small --sites 1`. The combined viewer needs the full catalog. To repeat a full cached evaluation without network access use `python -m benchmark.run --cache cache --out replay2 --saved --strict`. The strict option checks little-endian float32 CT hashes. Numerical library changes can affect the final bits. The checksums are separate from the score. Output UUIDs and wall times will differ.

Sampling splits ray neighborhoods into tiles and bounds each short interval by its endpoints. A missing chunk outside the tiles is irrelevant. A missing requested HTTP chunk raises an error. Local Zarr reads follow array fill semantics. Only complete grids with sufficient padding are supported. Inspect the axial section and the surface texture before using an export. In the comparison plates the axial plane uses triangle intersections while the flat view uses bilinear coordinate interpolation.

## What was tested

The run used Windows, CPython 3.14.2 and an AMD Ryzen 5 3600X. The 43 CT arrays were reconstructed from raw chunks and matched their recorded digests. A separate live S3 single-patch run matched the benchmark. The uncompressed patch export contains 40 surfaces across 20 review pairs. This count includes artificial switches and a false alarm on a control. Only seven pairs correspond to the nine original reported switches. No model was trained and no ink detector was run.

All counts are descriptive. Samples within each mesh are highly correlated. Development sites, reference-selected controls, and nearby portions of one boundary do not form a random survey of the scrolls. The method requires useful anchors at both ends, sufficient contrast and a surface representable by single-valued normal offsets. The study measures local repair only.
