# Sheet Continuation

**Follow both sides of a suspected sheet switch using the local CT scan and one TIFXYZ guide.** A wrong turn in a tracing can put two different pieces of papyrus into the same flattened image. This tool follows a path from each edge of a small patch. It writes two separate surfaces for visual inspection when the paths stay apart and the geometry checks pass. It leaves the source untouched.

The CPU solver requires no trained model, surface prediction volume, neighboring winding, or known turn number. It takes a **location** as input. A person still has to determine which candidate, if either, belongs in a larger tracing.

[43-site viewer](results/Review.html) · [Long strip viewer](results/strip/review.html) · [Adaptive mode and new trial](ADAPTIVE.md) · [Main scores](results/scores.csv) · [Methods](METHODS.md) · [Data credits](DATA.md)

## One continuous switch across 20 mm

Four reported crossings on PHerc. 139 w047 locate a single curved strip. The solver traces the full width at once and returns [two 29 × 209 TIFXYZ meshes](results/strip), each covering about 0.54 cm². Scroll through 105 CT sections in the downloaded [strip viewer](results/strip/review.html). Both traces match their respective reference turns at all 29 positions in column 80, but only 6 in column 107. This is a development example with uneven agreement. Columns 100.5 through 109 scored just 100/522 (19.2%). Inspect the full profile before using either surface.

![Long-strip agreement by column, five flat CT renders and matched axial sections at columns 80 and 107.](results/strip/Strip.png)

Across the strip, the paired score is **4,538 / 6,061 (74.9%)** for Sheet Continuation, versus 31.8% for greedy tracking and 94.3% for TIFXYZ Retrace. This comparison overlaps sites 0–3 and is kept separate from the study below. [Strip workflow and limitations](STRIP.md) · [Column counts](results/strip/by_column.csv)

## One small patch

![Site 1. Matched CT views of the original guide, greedy tracker, two continuations and TIFXYZ Retrace at w047.](results/figures/site-01.png)

At site 1 on PHerc. 139, the original guide crosses a gap. The two proposed paths separate in the axial section. Both lie within five voxels of their corresponding comparison surfaces at 430 of 493 grid positions. This site informed development. For a failure, see [site 5](results/figures/site-05.png), where the candidates intersect.

## Run a real example

Download the [project ZIP](https://github.com/alexanderirvine7-sys/sheet-continuation/archive/refs/heads/main.zip) and extract it. For the smallest setup, [sheet_continuation.py](sheet_continuation.py) also works as a single file. In a Python 3.11+ virtual environment, run

```sh
python -m pip install numpy scipy tifffile requests imagecodecs zarr
python sheet_continuation.py --demo --out trial
```

Open `trial/review.html` to compare the two paths with the underlying CT. The first run fetches about 39 MB of public scan and guide data. Reuse the cache and choose a new output folder to compare `--adaptive`, or try the full strip with `--demo --knots 45,52 50,80 51,100 53,148 --out strip-trial`. For offline inspection, open either viewer in the extracted project. See [data attribution and noncommercial use](DATA.md) before reusing images or outputs.

## Start from a reported XYZ position

Use `--xyz X Y Z` in place of `--row` and `--column` to look up the closest valid guide vertex in native scan voxels. This supports positions shared in [Villa issue 3076](https://github.com/ScrollPrize/villa/issues/3076). The command prints the grid location and distance. It rejects exact ties and distances over 24 voxels. If rounding could change the result, it prints the second candidate as well. Inspect the selected site before relying on either output.

```sh
python sheet_continuation.py --demo --xyz 4323 2684 3644 --adaptive --guard --out checked
```

This example selects row 51, column 100, with a warning for row 50, column 100. Both rows are close to the rounded point. `report.json` records the selected vertex, distances and alternate location. The optional separation check applies only in adaptive patch mode.

## Try it offline

Open **results/Review.html** in a browser after downloading the repository. No server is needed. Select any of 43 sites, move through nine curved CT sections, toggle the paths and compare the method with alternatives. Sites 0–8 also have matched flat textures and axial CT. The viewer includes rejected traces so you can inspect what went wrong.

To run the solver, use Python 3.11 or newer in a virtual environment. Run these commands from the repository root.

```sh
python -m pip install -r requirements.txt
python -m benchmark.verify
python -m benchmark.demo demo
```

The demo uses a bundled slice stack, guide coordinates and normals from site 1. It writes two 29 × 17 TIFXYZ folders, a JSON report and an offline HTML viewer. The run needs no network after dependencies are installed. The median separation is about 15.8 voxels. [Tested versions](requirements-tested.txt) record the exact direct dependencies used here.

## Try a published surface

This example downloads the three small T2 guide grids, then requests approximately 58 MiB of CT chunks for site 0. Use a new output directory on each run.

```sh
python -m benchmark.download cache --groups 139
python -m sheet_continuation cache/139/w047 https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0139/volumes/20250728140407-9.362um-1.2m-113keV-masked.zarr/0 --row 53 --column 148 --axis y --out live
```

For your own segment, replace the first argument with a TIFXYZ folder containing x.tif, y.tif, z.tif and meta.json. Supply the corresponding level-zero uint8 CT array in ZYX order. Local Zarr v2 or v3 levels work, for example `scan.zarr/0`. The HTTP reader supports public uncompressed Zarr v2 levels with 128³ chunks and slash-separated keys.

1. Pick a suspected crossing with a clean strip of guide points on either side. Use zero-based indices. Choose `--axis y` if the jump happens as rows increase or `--axis x` if it happens as columns increase.
2. Leave 11 grid intervals either side of the center in the travel direction and eight on either side across it. The entire 23 × 17 neighborhood must be valid. The tracking region itself has 15 × 9 original nodes. The rest supports interpolation.
3. Set `--pitch` to approximate grid spacing in native scan voxels divided by eight. The default 2.5 works for a guide sampled about every 20 voxels. Use 2 for a 16-voxel grid.
4. Inspect the report and CT overlay. The first surface starts at the low-index edge and the last at the high-index edge. Left and right in the viewer refer to these edges. When export is withheld the directory contains only the report and viewer.
5. Import each candidate separately on the same scan in a TIFXYZ-capable tool. Check across multiple axial sections and inspect the flattened texture. The files use absolute scan coordinates. Do not replace a winding automatically.

## Standard tracker results

The paired score requires **both** proposed points to land within five voxels of their own target at the same grid position. The raw score includes every hypothesis, even if the geometry checks withhold the file. The last column counts all withheld positions as misses.

| Source and test | Sites | Greedy tracking | Independent columns | Continuation, raw | Exported sites | After checks |
|---|---:|---:|---:|---:|---:|---:|
| PHerc. 139 reported switches | 9 | 43.5% | 55.5% | **77.3%** | 7 | 67.0% |
| PHerc. 1447 injected switches | 6 | 22.8% | 42.9% | **51.5%** | 5 | 50.5% |
| PHerc. 1447 new disjoint injections | 6 | 18.6% | 42.9% | **54.1%** | 6 | 54.1% |

- On PHerc. 139, sharing the transverse slope across columns raised paired agreement from 2,464 to 3,429 out of 4,437 positions. The seven exported pairs reached 2,971 out of 3,451. VOLUTA supplies a fallible comparison surface.
- [TIFXYZ Retrace](https://github.com/iamwangxi/tifxyz-retrace) performed better on the eight shared locations, with 95.23% versus 76.65% raw agreement. Retrace uses the m7 surface prediction. Our method offers a locally runnable alternative when those predictions are unavailable.
- The frozen solver averaged 52.8% paired agreement over all 12 injected sites on PHerc. 1447 versus 20.7% for greedy tracking. The underlying CT is real. The errors were deliberately introduced between published meshes.
- On a [separate acquisition](benchmark/SECOND_SCAN.md), low-density samples fell from 48.7% on the guide to 38.8% on the proposed paths. Greedy tracking reached 27.8%. Darkness and winding agreement measure different things.
- One of 14 control patches produced a split. Site 31 passed geometry checks with only 5 of 493 paired positions correct by the reference criterion. Inspect the controls and failures before relying on any output.
- Median solver plus geometry-check time was 0.26 s per patch on a Ryzen 5 3600X. Downloading and sampling CT, scoring, and writing the viewer are excluded.

These are small, correlated patches. No letters were transcribed, and no increase in ink readability has been established.

## Adaptive mode

When two adjacent surfaces bend together, the [optional adaptive mode](ADAPTIVE.md) can share their motion. Try it offline with `python -m benchmark.demo adaptive-demo --adaptive`. For a real guide, add `--adaptive` to the small-patch command. Inspect the result alongside the standard trace.

On twelve **new** PHerc. 1447 patches with simulated tilted switches on real CT, paired agreement rose from 44.3% to 58.5%. The adaptive version improved ten patches and worsened two. Both methods split one of twelve corresponding unmodified controls. On the nine reported PHerc. 139 sites, which informed development, agreement rose from 77.3% to 78.3%. The existing m7-based Retrace method retains the lead on the eight shared sites. The new test and original gallery have separate results.

![Standard and adaptive estimates on all 12 new PHerc. 1447 windows, with per-position agreement and control results.](results/tilted/Comparison.png)

## When to withhold an export

With `--adaptive --guard`, a pair also needs a median separation of at least five tracking steps. This is 12.5 voxels at the tested pitch. The flag affects the decision to write the two meshes. It leaves their proposed coordinates and the review image unchanged.

In a [follow-up on twelve new PHerc. 1447 sites](guard-study/README.md), this rule withheld the only split on an unmodified guide. Both choices exported all twelve simulated switches and matched both targets at 3,398/5,916 positions (57.44%). At site 8 the injected switch still passed with only 50/493 matches. The study used simulated errors in measured CT and a locally recorded test plan. An unmodified guide can itself contain errors. This small sample cannot establish safety.

[Chart](guard-study/results/Guard.png) · [Per-site results](guard-study/results/scores.csv) · [Selection and analysis plan](guard-study/guard.md) · [Original submission snapshot](https://github.com/alexanderirvine7-sys/sheet-continuation/tree/d9f780b5cb3e2cef8f925c1b91f2dede63951174)

## Reproduce

See [METHODS.md](METHODS.md) for commands, input hashes, baselines, case selection, rejected sites and limitations. All source locations and test assignments are in [benchmark/cases.py](benchmark/cases.py). The algorithm and geometry checks live in [sheet_continuation](sheet_continuation).

## Credit and licensing

This independent contribution was developed and evaluated with OpenAI Codex and 50 AI subagents. There has been no claim of human papyrological review or official endorsement. The original software uses the [MIT license](LICENSE). Source scans, sample arrays, derived patches, images and measurements have separate [attribution and noncommercial terms](DATA.md).
