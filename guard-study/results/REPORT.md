# Gap-guard results on PHerc. 1447

The stricter rule prevented one export on an unmodified guide without any observed loss of paired hits on the twelve injected examples. This is a descriptive result on a single scan at pitch 2.5. No case was omitted.

| Measurement | Original rule B | Stricter rule G |
|---|---:|---:|
| Unmodified guides exported | 1/12 (8.33%) | 0/12 (0%) |
| Simulated switches exported | 12/12 (100%) | 12/12 (100%) |
| Paired hits, counting rejected positions as misses | 3,398/5,916 (57.44%) | 3,398/5,916 (57.44%) |

The paired absolute reduction in control exports was 1/12, or 8.33 percentage points. The only affected control was zero-based index 8, w058 row 41 column 263. Its signed dense median gap was +10.5886 voxels, below the stricter threshold of 12.5. This count is a proxy for unwanted splits because a published guide could already have an error.

No injection was newly rejected. Lost yield was 0/5,916 and the worst single-site loss was 0/493. A passing decision still requires visual review. At index 8, the injected guide passed both criteria but only 50/493 positions matched both targets, the lowest score in the series. Across the 12 injections the highest was 458/493 at index 4. Neither the presence of a gap nor this reduction in proxy alarms establishes that a surface follows the intended sheet.

The [CSV](scores.csv) contains the signed gap, original reasons, both decisions, CT hashes and raw counts. The [full records](cases.json) include transition parameters, target order and geometry checks. The [summary](summary.json) includes all losses. To check the decisions and totals independently, run the following from the parent directory.

~~~sh
python -B check.py results
~~~
