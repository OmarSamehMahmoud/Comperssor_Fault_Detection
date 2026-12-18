"""Command-line entry points for dataset inspection and manifest splitting."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from compressor_ai.datasets import (
    assign_group_splits,
    inspect_dataset,
    load_manifest,
    save_manifest,
)
from compressor_ai.iitk_import import build_iitk_manifest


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

    iitk_parser = subparsers.add_parser(
        "import-iitk", help="Create a manifest from the IITK air-compressor archive"
    )
    iitk_parser.add_argument("root", type=Path)
    iitk_parser.add_argument("--output", type=Path, required=True)
    iitk_parser.add_argument(
        "--license",
        required=True,
        help="Exact identifier from the reviewed archive license.txt",
    )
    iitk_parser.add_argument(
        "--license-reviewed",
        action="store_true",
        help="Confirm that the archive license.txt was read and usage terms were checked",
    )

    feature_parser = subparsers.add_parser(
        "iitk-feature-benchmark", help="Benchmark published IITK engineered features (not raw audio)"
    )
    feature_parser.add_argument("--source", default=None, help="Optional Parquet URL")
    feature_parser.add_argument("--output-dir", type=Path, default=Path("artifacts/iitk_features"))
    feature_parser.add_argument("--folds", type=int, default=5)
    audio_parser = subparsers.add_parser(
        "iitk-audio-benchmark", help="Train an exploratory 8-state Log-Mel audio classifier"
    )
    audio_parser.add_argument("--dataset-root", type=Path, required=True)
    audio_parser.add_argument("--output-dir", type=Path, default=Path("artifacts/iitk_audio"))
    audio_parser.add_argument("--license", required=True, help="Exact reviewed archive license identifier")
    audio_parser.add_argument("--license-reviewed", action="store_true")
    audio_parser.add_argument("--expected-per-class", type=int, default=225)
    audio_parser.add_argument("--test-size", type=float, default=0.20)
    audio_parser.add_argument("--seed", type=int, default=42)
    comparison_parser = subparsers.add_parser(
        "iitk-model-comparison", help="Compare Log-Mel classifiers on one grouped holdout"
    )
    comparison_parser.add_argument("--dataset-root", type=Path, required=True)
    comparison_parser.add_argument(
        "--output-dir", type=Path, default=Path("artifacts/iitk_comparison")
    )
    comparison_parser.add_argument("--license", required=True)
    comparison_parser.add_argument("--license-reviewed", action="store_true")
    comparison_parser.add_argument("--expected-per-class", type=int, default=225)
    comparison_parser.add_argument("--test-size", type=float, default=0.20)
    comparison_parser.add_argument("--seed", type=int, default=42)

    cnn_parser = subparsers.add_parser(
        "iitk-cnn-benchmark", help="Train a compact CPU Log-Mel CNN on IITK audio"
    )
    cnn_parser.add_argument("--dataset-root", type=Path, required=True)
    cnn_parser.add_argument("--output-dir", type=Path, default=Path("artifacts/iitk_cnn"))
    cnn_parser.add_argument("--license", required=True)
    cnn_parser.add_argument("--license-reviewed", action="store_true")
    cnn_parser.add_argument("--expected-per-class", type=int, default=225)
    cnn_parser.add_argument("--test-size", type=float, default=0.20)
    cnn_parser.add_argument("--seed", type=int, default=42)
    cnn_parser.add_argument("--epochs", type=int, default=12)
    cnn_parser.add_argument("--batch-size", type=int, default=64)

    raw_parser = subparsers.add_parser(
        "iitk-raw-inspect", help="Inspect the IITK raw Parquet schema and sample values"
    )
    raw_parser.add_argument("--source", default=None, help="Local Parquet path or URL")
    raw_parser.add_argument("--sample-rows", type=int, default=3)
    raw_parser.add_argument("--output", type=Path)

    validate_parser = subparsers.add_parser(
        "validate", help="Validate manifest metadata, family IDs, licenses, and optional audio files"
    )
    validate_parser.add_argument("manifest", type=Path)
    validate_parser.add_argument("--dataset-root", type=Path)
    validate_parser.add_argument("--verify-files", action="store_true")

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

    if args.command == "import-iitk":
        records = build_iitk_manifest(
            args.root, license_id=args.license, license_reviewed=args.license_reviewed
        )
        save_manifest(records, args.output)
        print(
            json.dumps(
                {
                    "status": "manifest_created",
                    "records": len(records),
                    "machine_groups": 1,
                    "machine_disjoint_split_available": False,
                    "note": (
                        "This source describes one physical compressor; "
                        "do not claim machine-level generalization."
                    ),
                    "output": str(args.output),
                },
                indent=2,
            )
        )
        return

    if args.command == "iitk-feature-benchmark":
        from compressor_ai.iitk_feature_benchmark import DATASET_URL, run_benchmark

        report = run_benchmark(
            source=args.source or DATASET_URL,
            output_dir=args.output_dir,
            folds=args.folds,
        )
        for name, metrics in report["models"].items():
            macro_f1 = metrics["macro_f1"]
            balanced_accuracy = metrics["balanced_accuracy"]
            print(f"{name}: macro-F1={macro_f1:.4f}, balanced-accuracy={balanced_accuracy:.4f}")
        report_path = args.output_dir / "iitk_feature_benchmark.json"
        print(f"Report: {report_path}")
        return
    if args.command == "iitk-audio-benchmark":
        from compressor_ai.iitk_audio_benchmark import run_iitk_audio_benchmark

        report = run_iitk_audio_benchmark(
            args.dataset_root,
            args.output_dir,
            license_id=args.license,
            license_reviewed=args.license_reviewed,
            expected_per_class=args.expected_per_class,
            test_size=args.test_size,
            seed=args.seed,
        )
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return

    if args.command == "iitk-cnn-benchmark":
        from compressor_ai.iitk_cnn_benchmark import run_iitk_cnn_benchmark

        report = run_iitk_cnn_benchmark(
            args.dataset_root,
            args.output_dir,
            license_id=args.license,
            license_reviewed=args.license_reviewed,
            expected_per_class=args.expected_per_class,
            test_size=args.test_size,
            seed=args.seed,
            epochs=args.epochs,
            batch_size=args.batch_size,
        )
        metrics = report["metrics"]
        print(
            f"Log-Mel CNN: macro-F1={metrics['macro_f1']:.4f}, "
            f"balanced-accuracy={metrics['balanced_accuracy']:.4f}, "
            f"inference-ms={metrics['single_recording_inference_ms_median']:.3f}, "
            f"size={metrics['model_size_bytes']} bytes"
        )
        print(f"Report: {args.output_dir / 'iitk_cnn_benchmark.json'}")
        return

    if args.command == "iitk-model-comparison":
        from compressor_ai.iitk_model_comparison import run_iitk_model_comparison

        report = run_iitk_model_comparison(
            args.dataset_root,
            args.output_dir,
            license_id=args.license,
            license_reviewed=args.license_reviewed,
            expected_per_class=args.expected_per_class,
            test_size=args.test_size,
            seed=args.seed,
        )
        for name in report["ranking_by_macro_f1"]:
            metrics = report["models"][name]
            print(
                f"{name}: macro-F1={metrics['macro_f1']:.4f}, "
                f"balanced-accuracy={metrics['balanced_accuracy']:.4f}, "
                f"inference-ms={metrics['single_recording_inference_ms_median']:.3f}, "
                f"size={metrics['model_size_bytes']} bytes"
            )
        print(f"Report: {args.output_dir / 'iitk_model_comparison.json'}")
        return

    if args.command == "iitk-raw-inspect":
        from compressor_ai.iitk_raw_inspect import RAW_DATASET_URL, inspect_raw_parquet

        report = inspect_raw_parquet(
            source=args.source or RAW_DATASET_URL,
            sample_rows=args.sample_rows,
        )
        rendered = json.dumps(report, indent=2, ensure_ascii=False)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(rendered + "\\n", encoding="utf-8")
        print(rendered)
        return

    if args.command == "validate":
        if args.verify_files and args.dataset_root is None:
            parser.error("--dataset-root is required with --verify-files")
        records = load_manifest(
            args.manifest,
            dataset_root=args.dataset_root,
            verify_files=args.verify_files,
        )
        catalog_path = (
            Path(__file__).resolve().parent / "data" / "compressor_family_catalog.json"
        )
        catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
        known_families = {item["id"] for item in catalog.get("families", [])}
        errors = []
        for record in records:
            if record["compressor_family"] not in known_families:
                errors.append(
                    f"{record['sample_id']}: unknown compressor_family "
                    f"{record['compressor_family']!r}"
                )
            license_name = str(record["license"]).strip()
            if license_name.upper().startswith("REPLACE_") or license_name.lower() in {
                "unknown",
                "n/a",
            }:
                errors.append(f"{record['sample_id']}: license must be verified before use")
        if errors:
            raise SystemExit("\n".join(errors))
        print(
            json.dumps(
                {
                    "status": "valid",
                    "records": len(records),
                    "families": sorted({record["compressor_family"] for record in records}),
                    "file_verification": args.verify_files,
                },
                indent=2,
            )
        )
        return

    records = load_manifest(args.manifest)
    split_records = assign_group_splits(records, seed=args.seed)
    save_manifest(split_records, args.output)
    print(f"Saved {len(split_records)} split records to {args.output}")


if __name__ == "__main__":
    main()
