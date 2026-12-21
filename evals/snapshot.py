"""Shared source-snapshot options for evaluation and performance runners."""

import argparse
from pathlib import Path

from devaccess.tools.snapshot import SourceSnapshot


def add_snapshot_options(
    parser: argparse.ArgumentParser,
) -> None:
    """Expose mutually exclusive source capture and strict replay."""
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--record-snapshot", type=Path, help="Capture tool responses to a new file")
    group.add_argument("--replay-snapshot", type=Path, help="Use only responses in this file")


def select_snapshot(
    parser: argparse.ArgumentParser,
    args: argparse.Namespace,
) -> SourceSnapshot | None:
    """Open the requested snapshot and require replay for held-out runs."""
    if getattr(args, "split", None) == "test" and not args.replay_snapshot:
        parser.error("the test split requires --replay-snapshot")
    snapshot_path = args.replay_snapshot or args.record_snapshot
    if snapshot_path and args.out and snapshot_path.resolve() == args.out.resolve():
        parser.error("the snapshot and results need different paths")
    try:
        if args.replay_snapshot:
            return SourceSnapshot(args.replay_snapshot, replay=True)
        if args.record_snapshot:
            return SourceSnapshot(args.record_snapshot, replay=False)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    return None
