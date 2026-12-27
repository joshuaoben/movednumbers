# movednumbers

A test suite can pass because the code is right, or because the change also moved what counts as right. `movednumbers` reads a git change and reports the second kind: a tolerance widened, an expected value rewritten, a reference file regenerated, or a check switched off. It is meant for research code, and especially for reviewing changes written by a coding agent.

It compares the Python syntax trees before and after the change, so it follows a tolerance held in a named constant and ignores reformatting. It never imports or runs the code it reads, needs no model and has no dependencies beyond Python 3.10 and git.

## Use

It is not published to a package index. From a checkout:

```sh
pip install .
movednumbers                      # working tree against HEAD
movednumbers --staged             # what is about to be committed
movednumbers main...HEAD          # a branch since it left main
movednumbers --format json main..HEAD
```

Exit status is 0 when nothing is found, 1 when there are findings (`--exit-zero` turns that into 0) and 2 when something could not be checked. A new file that git does not track yet has no earlier version and is not examined.

Each finding gives the file, line, old value, new value, direction and the reason it matters. The direction is `looser`, `changed`, `disabled`, or `unknown` when the value cannot be worked out without running the code.

## What it reports

| Kind | Examples |
| --- | --- |
| Tolerance at a call | wider `rel`, `abs`, `rtol`, `atol`, `delta` or `xtol`; fewer `places` or `decimal`; a tight value removed so that a looser default applies; `==` turned into an approximate comparison of decimals |
| Tolerance held in a name | `RTOL = 1e-10` becoming `1e-6`, `10 * eps` becoming `1000 * eps`, a tolerance column in `parametrize` |
| Limit in an assertion | `assert error < 1e-8` becoming `1e-4` |
| Expected value | a written-out answer changed in an assertion, a constant or a `parametrize` row, or replaced by a computed one |
| Reference data | numbers moved in CSV, TSV, TXT, DAT, ECSV, JSON, npy or npz files under test or reference folders, with how far they moved; NetCDF, HDF5, FITS, Parquet, pickle, MATLAB, Feather and baseline images are reported as changed without comparing contents |
| Skip | a new `skip`, `skipif`, `xfail` or `importorskip`, or a changed condition |

A tightened tolerance is not reported. Neither is reformatting, reordering or adding rows to a data file, changing `np` to `xp` in a test, or moving an unchanged answer into a variable.

## What it does not catch

- Removed or weakened assertions (`==` becoming `>`), deleted tests and deleted test files.
- Changed random seeds, and tolerances set in configuration files such as `pytest.ini` or YAML.
- A test that was renamed or moved in the same change, because there is no earlier version to compare it with.
- Wrong expected values in new tests.
- A value that needs the code to run is reported only when the numbers written in it change.
- Languages other than Python.
- Whether a new value is correct. A changed reference is often a real bug fix. The finding tells a reviewer to look and to ask why.

When the inputs of a test change together with its answer, the finding says so, and when the answer also changes size it is treated as a different test and left out.

## Other tools

[TestSeal](https://pypi.org/project/testseal/) (Apache-2.0) also reviews test changes. It covers things this tool does not, including removed assertions, broad exception handlers, newly mocked subjects and regenerated snapshot files, and it flags a wider `rel`, `abs`, `rtol`, `atol`, `delta` or `places` when the value is written as a number at the call. Going by the source of version 1.0.1, it does not follow tolerances held in named constants and does not look at changed expected values or numeric reference data, which is what this tool is for. The two can run side by side.

[Plainwing](https://www.npmjs.com/package/plainwing) is a source-available tool that I co-own, which checks an agent's claims by rerunning tests and planting faults. This project is separate and shares no code with it.

## Tried on real history

The tool was run on the public history of [SciPy](https://github.com/scipy/scipy) (up to `0fa3c5476`), [Astropy](https://github.com/astropy/astropy) (up to `859c5de84`) and [lmfit-py](https://github.com/lmfit/lmfit-py) (up to `6d26a15`) in December 2026. No maintainer of those projects was involved and none of their code was run.

**Volume.** On the 1,200 newest non-merge commits of each, 3,600 in all, it raised 453 findings in 137 commits and failed on none. 283 findings are new or changed skips. The other 170, in 54 commits, are tolerances, expected values, assertion limits and reference data. 17 files were reported as unreadable, each with a syntax error in one of its two versions.

**Accuracy.** 64 findings were drawn by a fixed random seed from 1,800 commits that had played no part in development (up to 15 of each kind, at most 3 from one commit) and each was read against its commit. 52 correctly described a change in what the test accepts and 12 were wrong. Some of the 52 are of little interest, such as a skip added only for a new array backend.

| Kind | Right |
| --- | --- |
| Tolerance at a call | 14 of 15 |
| Tolerance held in a name | 11 of 13 |
| Limit in an assertion | 1 of 1 |
| Expected value | 8 of 15 |
| Reference data | 4 of 5 |
| Skip | 14 of 15 |

The causes of 9 of the 12 wrong findings have since been fixed. The figures above are from before those fixes and have not been measured again on new commits. The other 3 have one cause: an expression was rewritten in a way that leaves its value the same, and the tool cannot tell that without running the code. How many changes the tool misses has not been measured.

**Reference data.** On 70 commits of SciPy and Astropy that modified or removed reference data there were 56 findings. A second comparison, written separately, confirmed 24 removed files and 29 sets of moved numbers. One file was reported without being compared, and two findings were changes only to line numbers and paths in a text report.

## Development

```sh
python3 -m unittest
```

## Licence

Apache-2.0. Copyright 2026 Joshua Olonade.
