#!/usr/bin/env python

import argparse
from typing import Optional, Sequence

from nuplan.cli import db_cli


def build_parser() -> argparse.ArgumentParser:
    """Construct the top-level nuPlan CLI argparse parser."""
    parser = argparse.ArgumentParser(prog="nuplan_cli", description="nuPlan command line interface.")
    subparsers = parser.add_subparsers(dest="group", required=True)

    db_parser = subparsers.add_parser("db", help="Database inspection commands.")
    db_subparsers = db_parser.add_subparsers(dest="command", required=True)
    db_cli.register_subcommands(db_subparsers)
    return parser


def cli(argv: Optional[Sequence[str]] = None) -> int:
    """Execute the nuPlan CLI with optional argument list."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    args._handler(db_version=args.db_version, data_root=args.data_root)
    return 0


def main(argv: Optional[Sequence[str]] = None) -> None:
    """Main entry point for the CLI."""
    raise SystemExit(cli(argv))


if __name__ == '__main__':
    main()
