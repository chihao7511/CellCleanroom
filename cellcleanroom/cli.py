"""Command-line entry points for the CellCleanroom audit workflow."""

from __future__ import annotations

import argparse
import json

from . import build_benchmark_release
from . import create_release_manifest
from . import external_adapter
from . import registry
from . import reproduce_final_artifacts
from . import summarize_phase2_expansion


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="cellcleanroom",
        description="Clean-room audit utilities for single-cell foundation-model benchmarks.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    reproduce = subparsers.add_parser(
        "reproduce-final",
        help="Rebuild integrated summaries, figures, split manifests, and release bundle.",
    )
    reproduce.add_argument("--bootstrap-iterations", type=int, default=10000)

    subparsers.add_parser(
        "summarize-phase2",
        help="Rebuild the Phase 2 expansion candidate gate table.",
    )

    manifest = subparsers.add_parser(
        "release-manifest",
        help="Write the compact CellCleanroom release manifest.",
    )
    manifest.add_argument("--output", default="outputs/cellcleanroom_release_manifest.json")

    release = subparsers.add_parser(
        "build-release",
        help="Build the portable benchmark release directory.",
    )
    release.add_argument("--release-dir", default=build_benchmark_release.DEFAULT_RELEASE_DIR)

    snapshot = subparsers.add_parser(
        "snapshot",
        help="Print a JSON summary of tasks, Phase 2 gates, and release validation.",
    )
    snapshot.add_argument("--tasks-json", default=str(registry.DEFAULT_TASKS_JSON))
    snapshot.add_argument("--phase2-csv", default=str(registry.DEFAULT_PHASE2_CSV))
    snapshot.add_argument("--release-dir", default=str(registry.DEFAULT_RELEASE_DIR))
    snapshot.add_argument("--external-adapter-dir", default=str(registry.DEFAULT_EXTERNAL_ADAPTER_DIR))

    validate = subparsers.add_parser(
        "validate-release",
        help="Validate that a built release bundle contains all declared files.",
    )
    validate.add_argument("--release-dir", default=str(registry.DEFAULT_RELEASE_DIR))

    validate_registry = subparsers.add_parser(
        "validate-registry",
        help="Validate task-card, Phase 2 gate, and external-adapter schemas.",
    )
    validate_registry.add_argument("--tasks-json", default=str(registry.DEFAULT_TASKS_JSON))
    validate_registry.add_argument("--phase2-csv", default=str(registry.DEFAULT_PHASE2_CSV))
    validate_registry.add_argument("--external-adapter-dir", default=str(registry.DEFAULT_EXTERNAL_ADAPTER_DIR))

    adapt_external = subparsers.add_parser(
        "adapt-external",
        help="Adapt an external benchmark task CSV into CellCleanroom audit records.",
    )
    adapt_external.add_argument("--benchmark-csv", required=True)
    adapt_external.add_argument("--corpus-csv", required=True)
    adapt_external.add_argument("--out-dir", default="outputs/external_benchmark_adapter")
    adapt_external.add_argument("--benchmark-source", default="external_benchmark")
    adapt_external.add_argument("--default-label-field", default="cell_type")

    args = parser.parse_args(argv)
    if args.command == "reproduce-final":
        return reproduce_final_artifacts.main(
            ["--bootstrap-iterations", str(args.bootstrap_iterations)]
        )
    if args.command == "summarize-phase2":
        return summarize_phase2_expansion.main([])
    if args.command == "release-manifest":
        return create_release_manifest.main(["--output", args.output])
    if args.command == "build-release":
        return build_benchmark_release.main(["--release-dir", args.release_dir])
    if args.command == "snapshot":
        print(
            json.dumps(
                registry.registry_snapshot(
                    args.tasks_json,
                    args.phase2_csv,
                    args.release_dir,
                    args.external_adapter_dir,
                ),
                indent=2,
                sort_keys=True,
            )
        )
        return 0
    if args.command == "validate-release":
        result = registry.validate_release_bundle(args.release_dir)
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0 if result["valid"] else 1
    if args.command == "validate-registry":
        tasks = registry.load_tasks(args.tasks_json)
        phase2 = registry.load_phase2_candidates(args.phase2_csv)
        from pathlib import Path

        external_dir = Path(args.external_adapter_dir)
        external_candidates = registry.load_external_adapter_candidates(
            external_dir / "external_benchmark_candidate_summary.csv"
        )
        result = {
            "valid": True,
            "tasks": registry.validate_tasks(tasks),
            "phase2": registry.validate_phase2_candidates(phase2),
            "external_adapter": registry.validate_external_adapter_candidates(external_candidates),
        }
        result["valid"] = (
            result["tasks"]["valid"]
            and result["phase2"]["valid"]
            and result["external_adapter"]["valid"]
        )
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0 if result["valid"] else 1
    if args.command == "adapt-external":
        return external_adapter.main(
            [
                "--benchmark-csv",
                args.benchmark_csv,
                "--corpus-csv",
                args.corpus_csv,
                "--out-dir",
                args.out_dir,
                "--benchmark-source",
                args.benchmark_source,
                "--default-label-field",
                args.default_label_field,
            ]
        )
    parser.error(f"unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
