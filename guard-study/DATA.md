# PHerc. 1447 data and reuse

Giorgio Angelotti, Stephen Parsons, Sean Johnson, Elian Rafael Dal Prà, Johannes Rudolph, Paul Tafforeau, Alessandro Mirone, Paul Henderson, Hendrik Schilling, Forrest McDonald, David Josey, Youssef Nader, C. Seth Parker and W. Brent Seales. *Vesuvius Challenge – CT Scans of Herculaneum Papyri*. [Vesuvius Challenge data and citation guidance](https://scrollprize.org/data#how-to-cite).

The trial uses level zero of [PHerc. 1447](https://scrollprize.org/data_browser/PHerc1447), acquisition 20250521151220, with 8.640 µm voxels. The three measured mesh IDs are 20260928183143 (w058), 20260928183144 (w060) and 20260928183145 (w062). The [mesh manifest](benchmark/inputs.json) gives the source URLs, byte counts and SHA-256 digests. The [CT array URL](benchmark/switch1447.py) points to the Vesuvius Challenge open-data bucket.

The experiment crops each guide, samples the second surface on local normals, simulates a tilted transition across the two surfaces and compares it with an unchanged source guide. It resamples the original CT along the normal rays of both guides. Only coordinates, checksums and measurements are distributed. The [per-site records](results/cases.json) include separate fingerprints of the sampled float32 CT arrays.

The source data and derived results retain the [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) noncommercial terms. Preserve attribution, link the license and identify any modifications on reuse. The [MIT license](LICENSE) applies to the software and original documentation.
