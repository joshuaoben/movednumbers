# movednumbers

A test suite can pass because the code is right, or because the change also moved what counts as right. `movednumbers` reads a git change and reports the second kind: a tolerance widened, an expected value rewritten, a reference file regenerated, or a check switched off. It is meant for research code, and especially for reviewing changes written by a coding agent. To have the agent run it and explain each number it moved, copy [this short section](agents/moved-numbers.md) into the instructions it reads.

It compares the Python syntax trees before and after the change, so it follows a tolerance held in a named constant and ignores reformatting. It never imports or runs the code it reads, needs no model and has no dependencies beyond Python 3.10 and git.

## Use

It is not on a package index yet, so install it from this repository:

```sh
pip install git+https://github.com/joshuaoben/movednumbers
movednumbers                      # working tree against HEAD
movednumbers --staged             # what is about to be committed
movednumbers main...HEAD          # a branch since it left main
movednumbers --all                # count the second list described below
movednumbers --format json main..HEAD
```

Exit status is 0 when nothing is found, 1 when there are findings (`--exit-zero` turns that into 0) and 2 when something could not be checked. A new file that git does not track yet has no earlier version and is not examined. The tool never downloads anything, so in a partial clone a file git has not fetched yet is listed as not checked; use a full clone.

Each finding gives the file, line, old value, new value, direction and the reason it matters. The direction is `looser`, `changed`, `disabled`, or `unknown` when the value cannot be worked out without running the code.

## Two lists

A changed answer often has its reason in the same change. When a test's inputs, or a fixture or helper it uses, changed too, when a written answer is now computed, when the same number is written with fewer digits, or when a removed data file is no longer named by any Python file, the finding goes to a second list, under "Also changed, with a likely reason in the same change", and the reason is named.

The second list does not fail a run unless you pass `--all`. That keeps the first list short enough to read, and it has a cost: a change that moves an input and its answer together will pass by default, so read both lists when you review a large change.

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

Some more precise limits:

- Only tests and reference data are compared. A tolerance inside the library itself is not.
- Answers that are one line of text, or true and false, are not compared in Python tests.
- NetCDF, HDF5, FITS and the other binary formats named above are reported as changed, without saying how.
- Reordered rows in an npy file or a JSON list are reported, because order can matter there.
- A retargeted symbolic link, the contents of a submodule, and a file that was renamed and mostly rewritten are not followed.

## Other tools

Several tools read a change and flag weakened tests, and some go further than this one in other directions. [test-tamper-guard](https://github.com/rajib2k5/test-tamper-guard), [checkwash](https://github.com/taipei49314/checkwash), [AssertGuard](https://github.com/BilalSajid202/AssertGuard) and [TestSeal](https://github.com/satwiksps/testseal) also look for removed or weakened assertions, which this tool does not. [agent-pr-guard](https://github.com/AndyTuttle12/agent-pr-guard) reads its own settings from the base branch, so a change cannot relax them. [goalline](https://github.com/intikhab49/goalline) runs the old tests against the new code, which finds changes that reading alone cannot.

What this tool adds is the numbers. In December 2026, among 17 such tools tried on small examples, none compared the numbers inside a regenerated reference file to say how far they moved, and none, without running the code, followed both tolerances and expected values held in named constants. It works well beside any of them.

[Plainwing](https://www.npmjs.com/package/plainwing) is a source-available tool from one of the same authors, which checks an agent's claims by rerunning tests and planting faults. This project is separate and shares no code with it.

## Tried on real history

Version 0.1.0 read 1,000 past changes from each of six projects that played no part in its development: Cartopy, HyperSpy, Lightkurve, MDTraj, QuTiP and Satpy. It read all 6,000 without an error, and 178 of them (one in 34) had something on the first list.

Of its reports, 99 were drawn at random, up to 20 of each kind, and checked against the full commit:

| Kind | Right |
| --- | --- |
| Tolerances and limits | 34 of 39 |
| Reference data | 15 of 20 |
| Expected values | 13 of 20 |
| Skips | 11 of 20 |
| All | 73 of 99 |

Weighted by how often each kind occurs, about two reports in three are right overall, and nearly nine in ten about tolerances and limits.

The usual mistakes are a skip condition rewritten with the same meaning, a reference file moved into an archive, and an answer that changed because its input did. Of 16 reports checked from the second list, 4 belonged on the first.

In a separate test, 204 numbers in the tests and reference data of the same projects were moved on purpose. 190 were reported and 2 went to the second list. Of the other 12, 11 set up a test and are not its answer, and one was a real miss: an expected array in a `parametrize` row. None of 122 harmless edits raised a report.

## Development

```sh
python3 -m unittest
```

## Licence

Apache-2.0. Copyright 2026 Joshua Olonade, Bukunmi Adisa and the movednumbers contributors.
