# Sources and reuse

## Scan data

Giorgio Angelotti, Stephen Parsons, Sean Johnson, Elian Rafael Dal Prà, Johannes Rudolph, Paul Tafforeau, Alessandro Mirone, Paul Henderson, Hendrik Schilling, Forrest McDonald, David Josey, Youssef Nader, C. Seth Parker and W. Brent Seales. *Vesuvius Challenge – CT Scans of Herculaneum Papyri*. Vesuvius Challenge. [Source and citation instructions](https://scrollprize.org/data#how-to-cite).

The raw acquisitions and published meshes remain the work of their creators. Data and derived outputs in this project are for noncommercial use under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Keep attribution and the license link and describe modifications on reuse. Third-party inputs retain their respective notices. The software license does not grant additional rights to those materials.

| Source | Volume | Treatment |
|---|---|---|
| [PHerc. 139](https://scrollprize.org/data_browser/PHerc0139) | 20250728140407, 9.362 µm | Cropped source T2 grids w045, w046, w047 and VOLUTA audit grids. Sampled level 0 along normals, traced paths, plotted surface textures and XY intersections. |
| PHerc. 139 | 20260319133554, 2.403 µm | Level 2 sampled at 9.612 µm through the published r1 registration for a separate intensity check only. |
| [PHerc. 1447](https://scrollprize.org/data_browser/PHerc1447) | 20250521151220, 8.64 µm | Cropped w058, w060, w062, interpolated a deliberate switch, sampled level 0 and compared proposals with both inputs. |

The adaptive-mode follow-up uses 12 additional locations in the same PHerc. 1447 acquisition. The [case records](results/tilted/cases.json) identify the two source meshes, row, column, transition design and SHA-256 for each sampled CT array. The illustrated switches are simulated changes of guide geometry on real CT. The controls use the unmodified source grids.

The primary T2 segment IDs for PHerc. 139 are 20260126000000, 20260325000000 and 20260206000001 respectively. The PHerc. 1447 IDs are 20260928183143, 20260928183144 and 20260928183145. Exact URLs, file sizes and SHA-256 digests appear in [inputs.json](benchmark/inputs.json). [cases.py](benchmark/cases.py) and [switch1447.py](benchmark/switch1447.py) specify the CT levels and grid coordinates. [validation_inputs.json](benchmark/validation_inputs.json) identifies the second acquisition and every chunk used in the check.

## Community work

- The [Villa issue 3076 contributors](https://github.com/ScrollPrize/villa/issues/3076) originally located and investigated the switches. In particular, see the [three w046 locations](https://github.com/ScrollPrize/villa/issues/3076#issuecomment-7962995312), [additional locations](https://github.com/ScrollPrize/villa/issues/3076#issuecomment-8013685087), [second-scan discussion](https://github.com/ScrollPrize/villa/issues/3076#issuecomment-8028025402) and [w047 coordinates](https://github.com/ScrollPrize/villa/issues/3076#issuecomment-8041655375). We used those reports to choose patches. Nearby disagreement between surfaces alone is insufficient to prove a switch.
- Andreas Hadjinicolaou, [VOLUTA, revision 6e15b43](https://github.com/AndreasHad04/pherc139-unrolled/tree/6e15b439022713a8629c8861170540dab69c42a0), [license](https://github.com/AndreasHad04/pherc139-unrolled/blob/6e15b439022713a8629c8861170540dab69c42a0/LICENSE). We measured distances to published turns and used the public by_lot.csv locations for additional probes. The solver does not receive reference turn assignments. The patch exported for audit site 30 starts from a cropped VOLUTA guide. VOLUTA meshes, tables and derivatives are CC BY-NC 4.0.
- iamwangxi, [TIFXYZ Retrace, revision a2c26a2](https://github.com/iamwangxi/tifxyz-retrace/tree/a2c26a25f381296b7aa1c8fc9b77f2973e7a6398). We downloaded the raw published w046 and w047 split surfaces, selected corresponding half-grid locations and plotted our own intersections and CT texture for comparison. The released baseline uses m7. [Data terms and credits](https://github.com/iamwangxi/tifxyz-retrace/blob/a2c26a25f381296b7aa1c8fc9b77f2973e7a6398/docs/data.md).
- [Volume Cartographer](https://github.com/ScrollPrize/villa) supplies the community file format. This package is independent and has no upstream integration or endorsement.

## Bundled files

The offline example contains only site 1's sampled CT, guide frame and metadata. The results folder contains the viewers, numerical comparisons, figures and experimental crops. The additional long strip uses the same PHerc. 139 T2 w047 source, VOLUTA turns 46 and 47, and Retrace w047 A and B for comparison. These are adapted data under CC BY-NC 4.0. Coordinates are native voxel indices. All colored paths are algorithmic overlays. No ink predictions, reconstructed text or full reference winding meshes are included.

The MIT license covers the original software and documentation. This project does not incorporate third-party model weights. No scientific, competition or rights-holder endorsement is implied.
