"""Command line entry point."""

from __future__ import annotations

import argparse
import sys

from . import __version__
from .gitrepo import GitError, Repo
from .scan import scan

_EPILOG = """\
exit status:
  0  no findings, or only changes with a likely reason in the same change
  1  at least one finding, and every file was checked
  2  something could not be checked; any findings are still printed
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
    parser.add_argument("--all", action="store_true",
                        help="exit 1 for changes with a likely reason as well")
    parser.add_argument("--exit-zero", action="store_true", help="exit 0 even with findings")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="backslashreplace")
    try:
        repo = Repo(args.repo)
        report = scan(repo, repo.resolve(args.range, args.staged))
    except (GitError, OSError) as error:
        print(f"movednumbers: {error}", file=sys.stderr)
        return 2
    print(report.to_json() if args.format == "json" else report.to_text())
    if report.unreadable:
        return 2
    counted = report.findings if args.all else report.clear
    return 1 if counted and not args.exit_zero else 0
