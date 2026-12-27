# Instructions for coding agents: state every number you moved

Copy this section into the instruction file your coding agent reads (`AGENTS.md`, `CLAUDE.md` or similar) in a research software project.

## Before you ask for review

1. Run `movednumbers` for uncommitted work, or `movednumbers main...HEAD` for a branch.
2. If it reports nothing (exit status 0), say so in one line.
3. If it reports findings (exit status 1), list each one in your summary: the file, the old value, the new value, and why the new value is right.
4. Do the same for anything under "Also changed, with a likely reason in the same change". The tool names a likely reason; say whether it is the real one.
5. If something could not be checked (exit status 2), name the file and say what a person needs to look at.

## What counts as a reason

- A reason explains why the scientific answer or the required accuracy changed. Examples are a corrected formula, a new physical constant, a changed algorithm with a known error, or a platform difference you measured.
- "The test failed", "updated to match the output" and "needed for the tests to pass" are not reasons. If that is all you have, put the old value back and report the failure.
- Give the size of the difference you saw. If you widen a tolerance, widen it only as far as that difference requires, and say what the difference was.

## What to leave to a person

- Do not change an expected value, a tolerance or reference data only to make a test pass.
- Do not add a skip or an expected failure without naming the condition that would remove it.
- If you cannot tell whether the code or the expected value is wrong, change neither. Show both numbers and ask.
