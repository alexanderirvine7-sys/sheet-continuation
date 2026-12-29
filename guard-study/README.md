# Checking when to split a papyrus surface

On twelve new PHerc. 1447 sites, an extra separation check withheld the only split reported on an unchanged guide. It kept every simulated switch. Both approaches matched the two target surfaces at **3,398 of 5,916 positions (57.44%)**. A passing result can still be poor. At site 8 the two surfaces matched at just 50 of 493 positions.

[Read the report](results/REPORT.md) · [Inspect all decisions](results/scores.csv) · [Read the local test plan](guard.md) · [View data credits](DATA.md)

![One prevented control export and unchanged paired hits on all twelve sites. Site 08 passed on an injection with only 50 of 493 paired hits.](results/Guard.png)

Use `python plot.py --results results --out chart.png` with Matplotlib installed to recreate the figure. The study pins a separate copy of the original solver. The top-level program implements the same optional rule with `--adaptive --guard`.

## Verify the supplied results offline

From this directory, use Python 3.10 or later. This check uses the standard library, reads the supplied measurements and requires no network access.

~~~sh
python -B check.py
~~~

The checker verifies file hashes, recomputes the original and stricter decisions, checks the row-level records against the CSV and recalculates the summary. A full replay is needed to verify CT sampling and paired distances independently.

## Replay all 24 inputs

Start in this directory with a clean Python environment. Python 3.14.2 and the versions in [requirements.txt](requirements.txt) were used for testing. Reserve about 1 GB in addition to the Python environment. The three source meshes total 3.53 MB and the 321 CT chunks total about 673 MB. The reader uses four concurrent requests at most.

~~~sh
python -m pip install -r requirements.txt
python -B benchmark/download.py cache --groups 1447
python -B evaluate.py --cache cache --out replay
python -B check.py replay
~~~

The last command compares sampled CT fingerprints, raw paired counts and both decisions with this release. Signed median separations must match within one millionth of a voxel. Use a new output directory for each run. Once all data are cached, repeat inference with no network calls.

~~~sh
python -B evaluate.py --cache cache --offline --out replay2
python -B check.py replay2
~~~

The cache checks downloaded payloads locally. The reader reserves each request's largest possible response, including retries, against a 1.3 GB transfer ceiling per cache. A changed source file, cache error or missing chunk stops evaluation.

## Design and limitations

The [selector](benchmark/selector.py) uses seed 928741 and only mesh geometry. It selects twelve locations alternating w058/w060 and w060/w062, excluding the earlier 24 sites and other new sites. The [support check](benchmark/verify_boxes.py) bounds the cubic interpolant, ±78-voxel ray and trilinear neighbors. All 354 cross-site checks involving a new site pass. The smallest separation between conservative voxel boxes is 18 voxels. Some storage chunks may still be shared.

The [injections](benchmark/tilted.py) change the guide while leaving the scan unchanged. Each injection is paired with its unmodified source. Rule B is the adaptive solver's usual export decision. Rule G additionally requires the magnitude of the dense median separation to reach 12.5 voxels at pitch 2.5. One solver call produces both decisions. An injection earns a hit only where both proposed surfaces lie within five voxels of the respective target meshes. A rejected injection earns zero exported hits.

All locations use one scan. The source traces can contain errors, so a split on an unchanged input is a proxy alarm. The test measures geometric agreement. It does not measure ink legibility or establish safety.

## Provenance

The [local plan](guard.md), [site list](sites.json), selector and solver snapshot were hashed before test CT access. The [original five-file manifest](benchmark/trial-sha256.txt) is unchanged. The [frozen checksums](frozen-sha256.txt) retain the original hashes for the subset of files used here. The selector and support check now live under benchmark and are imported as modules. The mesh manifest was narrowed to PHerc. 1447. [SHA256SUMS](SHA256SUMS) covers the complete release apart from itself. Preserve original line endings. The local record has no independent timestamp.

The results derive from Vesuvius Challenge data under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). See [attribution and modifications](DATA.md) and the [software license](LICENSE).
