# Tracing a switch along a curved boundary

[Matched CT comparison](results/strip/Strip.png) · [105-section viewer](results/strip/review.html) · [First surface](results/strip/first.tifxyz) · [Last surface](results/strip/last.tifxyz) · [Profile](results/strip/by_column.csv)

The long-strip mode traces along a boundary that bends through the guide grid. It takes approximate centers of the switch. It does not require a start and end location for every column. The two outputs remain separate experimental surfaces.

## Try the released example

Download the repository and open the strip viewer in a browser. The initial section is at column 100 of w047. Move the slider to section 33 for column 80 and section 60 for column 107. The cyan and amber traces follow opposite anchor edges. Hide the paths to see the underlying CT. The bar chart gives whole-strip agreement. The text below it changes with the current column.

With the dependencies in [README.md](README.md), run the solver from the repository root. Use a new output folder for each run. Allow about 1 GB for data and results. The reader downloads only the requested CT tiles. RAM use for flow fields scales with strip width.

```sh
python -m benchmark.download cache --groups 139
python -m sheet_continuation.strip cache/139/w047 https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0139/volumes/20250728140407-9.362um-1.2m-113keV-masked.zarr/0/ --knots 45,52 50,80 51,100 53,148 --axis y --cache cache/chunks --out my-strip
```

This produces the two candidate grids, a diagnostic viewer and a JSON report. The generic viewer has no reference scores. The following command reproduces the scored viewer, plots and complete results for the PHerc. 139 example, including the comparison surfaces. It uses the same local cache.

```sh
python -m pip install matplotlib
python -m benchmark.longstrip --cache cache --out strip-replay
```

## Use your own TIFXYZ guide

- Supply at least two zero-based row,column pairs near the center of a suspected switch. With `--axis y`, supply increasing integer columns. With `--axis x`, supply increasing integer rows. Pick the axis along which the tracing changes sheets. The other dimension follows the boundary.
- Leave room for seven original intervals on either side of the switch and at least seven further intervals for smoothing. The outermost cross-strip columns or rows also need eight intervals of clean padding after the margin. All vertices in the enclosing rectangle must be valid.
- The default margin extends four intervals past the first and last centers. Set `--margin 0` for no extrapolation. The total span must be 8 to 160 intervals. Split more steeply curved boundaries into smaller strips. Specify `--pitch` as in the [small-patch instructions](README.md).
- Check the coordinates and both paths against the CT. The resulting chart follows the supplied curve. Original scan XYZ is preserved, but a rectangular crop of the original UV grid will not line up with it. Do not paste it back by array index. No global flattening or winding number is inferred.

## Study and interpretation

The four input centers correspond to reported sites 3, 2, 1 and 0 in the primary benchmark. A shape-preserving cubic interpolant gives the center row at each column, including short endpoint extrapolation. Each section spans seven intervals to either side. The chart has 113 × 833 locations, each sampled at 157 depths. The [strip implementation](sheet_continuation/strip.py) reads the CT in blocks of 96 columns. The same two-direction solver then processes the entire chart in one pass per direction. The export checks run on the full 29 × 209 grids under both uniform choices of triangle diagonal.

This is an exploratory extension. The first rectangular chart produced a self-intersection. The curved chart with the original 1.45-interval normal smoothing also failed geometric checks. We increased smoothing for the normals to 2.6 intervals and expanded the trial depth span of ±65 to ±78 voxels when the path reached the boundary. Neither path touches the search limit in the final experiment. The four centers, geometry and parameter choices were made with access to the case. This example is excluded from the primary aggregate.

| Surface pair | First within 5 | Last within 5 | Both within 5 | Paired rate |
|---|---:|---:|---:|---:|
| Original guide, duplicated | 2,300 | 2,897 | 41 | 0.7% |
| Greedy tracker | 3,757 | 3,210 | 1,925 | 31.8% |
| Sheet Continuation | 5,257 | 5,047 | 4,538 | 74.9% |
| Released TIFXYZ Retrace | 6,028 | 5,750 | 5,717 | 94.3% |

All four methods have 6,061 positions. The reference turns are VOLUTA 46 and 47. Published Retrace A and B are bilinearly sampled at the corresponding fractional half-grid indices. The first continuation covers 53.33 mm² and the last 55.40 mm² by summing triangle areas at 9.362 µm per voxel. Centerline lengths are 19.70 and 20.28 mm. Neither area measures newly discovered papyrus.

The flat images are means of CT samples at offsets −1, 0 and +1 voxel along local surface normals. They use the same nominal grid pitch and intensity scale. The axial sections are at z = 3,688 and 3,642. Columns 80 and 107 were selected to show contrasting outcomes. The accompanying counts concern a column of the curved chart, while the XY panel shows a nearby constant-z cut. Only the CT and original guide are required to trace the strip. Reference meshes enter during evaluation. See [source credits and licensing](DATA.md).
