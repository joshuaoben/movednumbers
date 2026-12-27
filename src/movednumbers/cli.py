"""Command line entry point."""

from __future__ import annotations

import argparse
import sys

from . import __version__
from .gitrepo import GitError, Repo
from .scan import scan

_EPILOG = """\
exit status:
  0  nothing found
  1  at least one finding
  2  the change could not be checked
"""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="movednumbers",
        description="Report changes that move a scientific result's expected answer.",
        epilog=_EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "range", nargs="?",
        help="base..head, base...head, or one base revision to compare with the working tree "
        "(default: HEAD)",
    )
    parser.add_argument("--staged", action="store_true", help="compare the index with HEAD")
    parser.add_argument("--repo", default=".", help="path inside the repository (default: .)")
    parser.add_argument("--format", choices=("text", "json"), default="text")
    parser.add_argument("--exit-zero", action="store_true", help="exit 0 even with findings")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        repo = Repo(args.repo)
        report = scan(repo, repo.resolve(args.range, args.staged))
    except (GitError, OSError) as error:
        print(f"movednumbers: {error}", file=sys.stderr)
        return 2
    print(report.to_json() if args.format == "json" else report.to_text())
    if report.findings:
        return 0 if args.exit_zero else 1
    if report.unreadable:
        return 2
    return 0
