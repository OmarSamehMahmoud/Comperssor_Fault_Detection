"""Command-line entry points for dataset inspection and manifest splitting."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from compressor_ai.datasets import (\n    assign_group_splits,\n    inspect_dataset,\n    load_manifest,\n    save_manifest,\n)


def main() -> None:
    parser = argparse.ArgumentParser(prog="compressor-dataset")
    subparsers = parser.add_subparsers(dest="command", required=True)

    inspect_parser = subparsers.add_parser("inspect", help="Inspect audio files in a directory")
    inspect_parser.add_argument("root", type=Path)
    inspect_parser.add_argument("--output", type=Path)

    split_parser = subparsers.add_parser(
        "split", help="Assign machine groups to train/validation/test"
    )
    split_parser.add_argument("manifest", type=Path)
    split_parser.add_argument("--output", type=Path, required=True)
    split_parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()
    if args.command == "inspect":
        report = inspect_dataset(args.root)
        rendered = json.dumps(report, indent=2, ensure_ascii=False)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(rendered + "\n", encoding="utf-8")
        else:
            print(rendered)
        return

    records = load_manifest(args.manifest)
    split_records = assign_group_splits(records, seed=args.seed)
    save_manifest(split_records, args.output)
    print(f"Saved {len(split_records)} split records to {args.output}")


if __name__ == "__main__":
    main()
