# Independent acquisition check

This experiment measures whether proposed continuations pass through low-density material in another acquisition. Two nearby sheets can both be bright. Brightness alone cannot tell which sheet was followed.

## Reproduce

Run from the repository root after the main PHerc0139 benchmark has created sites 0 through 8 in the cases directory. Use a separate cache. The validation run downloads 201 raw chunks, about 402 MiB, and three metadata files. SHA-256 digests and public URLs are pinned in [validation_inputs.json](validation_inputs.json).

```sh
python -m benchmark.secondscan --cases cache/cases --cache cache/secondscan --results validation
```

The [published registration](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0139/transforms/20260319133554-to-20250728140407-r1/fit/transform.json) maps full-resolution XYZ from 20260319133554 into 20250728140407. The tracker sees only 20250728140407. For evaluation, invert the affine and sample [level 2](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0139/volumes/20260319133554-2.403um-0.2m-77keV-masked.zarr/2/.zarray) of 20260319133554 at (XYZ − 1.5)/4. The native pitch of the second scan is 2.403 μm. This pyramid level has 9.612 μm spacing. We perform no local fitting. The offset 0 rows use XYZ/4 as a sensitivity check.

For each site, bilinearly sample each 29 × 17 candidate grid at 113 × 65 positions. Compare the same output grids for the original guide duplicated in both directions, nearest peak, greedy tracking and sheet continuation. Count all sites, including rejected candidates. The exported subset always uses the continuation gate for every method.

Classify darkness using one Otsu threshold per site, estimated on every second row, column and depth in the registered validation slab. The threshold is independent of method. A sustained run has at least nine consecutive dark samples down a column. The secondary paired measure, added after seeing the intensity results, requires both points at or above the threshold and at least ten primary voxels apart in 3D. The file validation_by_site.csv retains every site. The summary uses pooled counts and an unweighted mean of site-level 10th percentiles.

## Results

| Method | Dark samples, all nine | Dark samples, seven exported | Mean site P10, all nine | Sustained runs, all nine | Paired bright and separated, all nine |
| --- | ---: | ---: | ---: | ---: | ---: |
| Guide | 48.7% | 50.2% | 33.7 | 94.4% | 0.0% |
| Nearest peak | 26.6% | 25.1% | 52.6 | 43.4% | 0.0% |
| Greedy | 27.8% | 25.8% | 51.6 | 54.5% | 40.7% |
| Continuation | 38.8% | 35.3% | 42.6 | 71.4% | 33.3% |

Continuation reduces dark samples relative to the original guide in five of nine sites. Four worsen, including sites 0 and 3 that pass the export checks. Nearest and greedy sampling score better on darkness. Greedy also scores better on separated bright pairs. At offset zero the corresponding all-site dark fractions are 48.7%, 26.1%, 27.3% and 39.4%.

Treat these as intensity proxies. The affine fit residual across its eight supplied landmarks has a median of 2.15 primary voxels and a maximum of 5.15. Slab correlations at sites 0 and 8 are only 0.34 and 0.39. Registration uncertainty, partial volume and dark fibers all affect the scores. Candidates require visual review. Adjacent samples and nearby sites are correlated.

Data are [Vesuvius Challenge CT scans](https://scrollprize.org/data#how-to-cite), PHerc0139, under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). See the repository data credits for full attribution.
