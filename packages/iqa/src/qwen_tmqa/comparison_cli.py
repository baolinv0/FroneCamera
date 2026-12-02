"""Independent manifest evaluation, folder regressions, and representative audit CLI."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Literal

from pydantic import ValidationError

from .audit_sampling import representative_audit_sample
from .comparison import evaluate_comparison
from .comparison_models import ComparisonAsset, ComparisonRequest, ComparisonResult

_IMAGE_SUFFIXES = {
    ".png",
    ".jpg",
    ".jpeg",
    ".tif",
    ".tiff",
    ".bmp",
    ".webp",
    ".hdr",
    ".exr",
    ".npy",
    ".heic",
    ".heif",
    ".hif",
    ".avif",
}


def _read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _save_json(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
    )


def _csv_path(path: Path) -> Path:
    return path.with_suffix(".regression.csv" if path.suffix.lower() == ".csv" else ".csv")


def _save_csv(path: Path, results: list[ComparisonResult], missing: list[dict] | None = None):
    rows = []
    for result in results:
        for c in result.comparisons:
            rows.append(
                {
                    "scene_id": result.scene_id,
                    "mode": result.mode,
                    "baseline_id": c.baseline_id,
                    "candidate_id": c.candidate_id,
                    "status": c.status,
                    "same_source_status": c.same_source_status,
                    "fatal_reasons": "|".join(c.fatal_reasons),
                    "review_reasons": "|".join(c.review_reasons),
                    **c.relative_metrics,
                }
            )
    rows.extend(
        {
            "scene_id": item["relative_path"],
            "mode": "algorithm",
            "baseline_id": "baseline",
            "candidate_id": item["candidate_id"],
            "status": "MISSING",
            "same_source_status": "missing",
            "fatal_reasons": "missing_candidate",
            "review_reasons": "not_compared",
        }
        for item in (missing or [])
    )
    base_fields = [
        "scene_id",
        "mode",
        "baseline_id",
        "candidate_id",
        "status",
        "same_source_status",
        "fatal_reasons",
        "review_reasons",
    ]
    metric_fields = sorted({key for row in rows for key in row if key not in base_fields})
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=base_fields + metric_fields)
        writer.writeheader()
        writer.writerows(rows)


def _manifest_request(path: Path) -> ComparisonRequest:
    data = _read(path)
    request = ComparisonRequest.model_validate(data)
    # JSON paths are relative to the manifest, not the caller's current directory.
    for asset in [
        request.baseline,
        *request.candidates,
        *([request.source] if request.source else []),
    ]:
        if not asset.path.is_absolute():
            asset.path = (path.resolve().parent / asset.path).resolve()
    return request


def _files(root: Path) -> dict[str, Path]:
    if not root.is_dir():
        raise ValueError(f"image root is not a directory: {root}")
    return {
        p.relative_to(root).as_posix(): p.resolve()
        for p in sorted(root.rglob("*"))
        if p.is_file() and p.suffix.lower() in _IMAGE_SUFFIXES
    }


def compare_version_folders(
    baseline_root: Path,
    candidate_roots: list[Path],
    source_root: Path | None = None,
    *,
    encoding: Literal["srgb", "linear"] = "srgb",
    source_encoding: Literal["srgb", "linear"] = "srgb",
    split: Literal["train", "audit", "benchmark", "holdout"] = "audit",
) -> dict:
    """Exact relative-path correspondence is explicit; it establishes no input lineage.

    Repeated candidate roots allow arbitrary versions; missing counterparts are recorded
    separately, never dropped as if compared. No resizing or filename heuristics apply.
    """
    baseline_files = _files(baseline_root)
    if not candidate_roots:
        raise ValueError("at least one candidate root is required")
    resolved_roots = [root.resolve() for root in candidate_roots]
    if len(set(resolved_roots)) != len(resolved_roots):
        raise ValueError("candidate roots must be distinct")
    source_files = _files(source_root) if source_root is not None else {}
    candidate_files = [_files(root) for root in candidate_roots]
    if not baseline_files:
        raise ValueError("baseline root has no supported images")
    results, missing_candidates, missing_sources = [], [], []
    for relative, path in baseline_files.items():
        candidates = []
        for index, (root, files) in enumerate(zip(candidate_roots, candidate_files)):
            if relative in files:
                candidates.append(
                    ComparisonAsset(
                        id=f"version-{index + 1}:{root.name}",
                        path=files[relative],
                        encoding=encoding,
                    )
                )
            else:
                missing_candidates.append(
                    {
                        "relative_path": relative,
                        "candidate_root": str(root.resolve()),
                        "candidate_id": f"version-{index + 1}:{root.name}",
                    }
                )
        source_path = source_files.get(relative)
        if source_root is not None and source_path is None:
            missing_sources.append(relative)
        if not candidates:
            continue
        request = ComparisonRequest(
            scene_id=relative,
            group_id=f"declared-folder-correspondence:{relative}",
            mode="algorithm",
            baseline=ComparisonAsset(id="baseline", path=path, encoding=encoding),
            candidates=candidates,
            source=ComparisonAsset(id="source", path=source_path, encoding=source_encoding)
            if source_path
            else None,
            split=split,
        )
        results.append(evaluate_comparison(request))
    unmatched = [
        {"candidate_root": str(root.resolve()), "relative_path": rel}
        for root, files in zip(candidate_roots, candidate_files)
        for rel in files
        if rel not in baseline_files
    ]
    per_version = []
    for index, root in enumerate(candidate_roots):
        candidate_id = f"version-{index + 1}:{root.name}"
        comparisons = [
            comparison
            for result in results
            for comparison in result.comparisons
            if comparison.candidate_id == candidate_id
        ]
        # Aggregate measured deltas only; absent/rejected evidence never counts as zero.
        metrics: dict[str, list[float]] = {}
        for comparison in comparisons:
            if comparison.status == "REJECT":
                continue
            for key, value in comparison.relative_metrics.items():
                if value is not None and math.isfinite(value):
                    metrics.setdefault(key, []).append(value)
        per_version.append(
            {
                "candidate_id": candidate_id,
                "candidate_root": str(root.resolve()),
                "compared_count": len(comparisons),
                "missing_count": sum(
                    item["candidate_id"] == candidate_id for item in missing_candidates
                ),
                "rejected_count": sum(c.status == "REJECT" for c in comparisons),
                "review_count": sum(c.status == "REVIEW" for c in comparisons),
                "unmatched_count": sum(
                    item["candidate_root"] == str(root.resolve()) for item in unmatched
                ),
                "measured_metrics": {
                    key: {
                        "count": len(values),
                        "mean": math.fsum(value / len(values) for value in values),
                        "min": min(values),
                        "max": max(values),
                    }
                    for key, values in sorted(metrics.items())
                },
            }
        )
    compared_count = sum(len(result.comparisons) for result in results)
    rejected_count = sum(item["rejected_count"] for item in per_version)
    complete = bool(compared_count) and not (
        missing_candidates or missing_sources or unmatched or rejected_count
    )
    return {
        "schema_version": "iqa-version-comparison/1",
        "baseline_root": str(baseline_root.resolve()),
        "candidate_roots": [str(p.resolve()) for p in candidate_roots],
        "source_root": str(source_root.resolve()) if source_root is not None else None,
        "status": "COMPLETE" if complete else "NO_COMPARISONS" if not compared_count else "PARTIAL",
        "summary": {
            "baseline_scene_count": len(baseline_files),
            "expected_comparison_count": len(baseline_files) * len(candidate_roots),
            "compared_count": compared_count,
            "missing_candidate_count": len(missing_candidates),
            "missing_source_count": len(missing_sources),
            "unmatched_candidate_count": len(unmatched),
            "rejected_count": rejected_count,
            "source_provided": source_root is not None,
            "completeness_scope": "coverage_and_nonrejected_comparisons_not_all_dimensions_observable",
            "per_version": per_version,
            "interpretation": "measured_output_differences_not_quality_improvements_or_training_admission",
        },
        "scenes": [r.model_dump(mode="json") for r in results],
        "missing_candidates": missing_candidates,
        "missing_sources": missing_sources,
        "unmatched_candidates": unmatched,
        "warnings": [
            "relative_paths_are_correspondence_not_source_identity",
            "folder_group_ids_are_declared_correspondence_not_closed_canonical_metadata",
            "uncalibrated_proxies_require_review",
        ],
    }


def _parser():
    parser = argparse.ArgumentParser(prog="iqa-compare", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    evaluate = sub.add_parser("evaluate", help="compare declared B/C assets and per-person ROIs")
    evaluate.add_argument("--manifest", type=Path, required=True)
    evaluate.add_argument("--output", type=Path, required=True)
    versions = sub.add_parser(
        "compare-versions", help="compare corresponding relative paths across versions"
    )
    versions.add_argument("--baseline-root", type=Path, required=True)
    versions.add_argument(
        "--candidate-root",
        type=Path,
        action="append",
        required=True,
        help="repeat this option for multiple candidate versions",
    )
    versions.add_argument(
        "--source-root", type=Path, help="optional common input; paths alone do not prove lineage"
    )
    versions.add_argument(
        "--require-complete",
        action="store_true",
        help="write evidence and exit 3 for missing, unmatched, invalid, or zero comparisons",
    )
    versions.add_argument("--encoding", choices=["srgb", "linear"], default="srgb")
    versions.add_argument("--source-encoding", choices=["srgb", "linear"], default="srgb")
    versions.add_argument(
        "--split", choices=["train", "audit", "benchmark", "holdout"], default="audit"
    )
    versions.add_argument("--output", type=Path, required=True)
    audit = sub.add_parser(
        "audit-sample", help="sample representative strata and retain the focused risk queue"
    )
    audit.add_argument(
        "--manifest", type=Path, required=True, help="JSON array or {records: [...]}"
    )
    audit.add_argument("--sample-size", type=int, default=20)
    audit.add_argument("--seed", default="iqa-audit-v1")
    audit.add_argument("--output", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "evaluate":
            request = _manifest_request(args.manifest)
            _protect_outputs(
                args.output,
                [
                    args.manifest,
                    request.baseline.path,
                    *(a.path for a in request.candidates),
                    *([request.source.path] if request.source else []),
                ],
            )
            result = evaluate_comparison(request)
            _save_json(args.output, result.model_dump(mode="json"))
            _save_csv(_csv_path(args.output), [result])
        elif args.command == "compare-versions":
            roots = [
                args.baseline_root,
                *args.candidate_root,
                *([args.source_root] if args.source_root else []),
            ]
            _protect_outputs(
                args.output, [path for root in roots for path in _files(root).values()]
            )
            batch = compare_version_folders(
                args.baseline_root,
                args.candidate_root,
                args.source_root,
                encoding=args.encoding,
                source_encoding=args.source_encoding,
                split=args.split,
            )
            _save_json(args.output, batch)
            _save_csv(
                _csv_path(args.output),
                [ComparisonResult.model_validate(s) for s in batch["scenes"]],
                batch["missing_candidates"],
            )
            if args.require_complete and batch["status"] != "COMPLETE":
                return 3
        else:
            _protect_outputs(args.output, [args.manifest])
            data = _read(args.manifest)
            records = data.get("records") if isinstance(data, dict) else data
            if not isinstance(records, list) or not all(isinstance(r, dict) for r in records):
                raise ValueError("audit manifest requires a list of record objects")
            _save_json(
                args.output, representative_audit_sample(records, args.sample_size, args.seed)
            )
    except (OSError, ValueError, ValidationError, TypeError) as exc:
        print(f"iqa-compare: {exc}", file=sys.stderr)
        return 2
    return 0


def _protect_outputs(output: Path, inputs: list[Path]) -> None:
    declared_inputs = {path.resolve() for path in inputs}
    for path in (output, _csv_path(output)):
        if path.resolve() in declared_inputs or (
            path.exists() and any(path.samefile(item) for item in declared_inputs if item.exists())
        ):
            raise ValueError("output must not overwrite an input image or manifest")


if __name__ == "__main__":
    raise SystemExit(main())
