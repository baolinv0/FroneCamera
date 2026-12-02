"""Operational version comparisons retain missing and invalid evidence."""

import csv
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from qwen_tmqa.comparison_cli import compare_version_folders, main


def image(root: Path, name: str = "x.png", offset: int = 0) -> Path:
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    pixels = np.tile(np.arange(32, dtype=np.uint8)[None, :, None], (32, 1, 3)) * 5
    Image.fromarray(pixels + offset).save(path)
    return path


def test_all_missing_retains_every_expected_pair_and_source_gap(tmp_path):
    base, candidate, source = [tmp_path / p for p in ("base", "candidate", "source")]
    image(base)
    candidate.mkdir()
    source.mkdir()
    batch = compare_version_folders(base, [candidate], source)
    assert batch["status"] == "NO_COMPARISONS"
    assert batch["summary"]["baseline_scene_count"] == 1
    assert batch["summary"]["expected_comparison_count"] == 1
    assert batch["summary"]["compared_count"] == 0
    assert batch["summary"]["missing_source_count"] == 1
    assert batch["missing_sources"] == ["x.png"]
    assert batch["summary"]["per_version"][0]["measured_metrics"] == {}
    out = tmp_path / "out.json"
    assert (
        main(
            [
                "compare-versions",
                "--baseline-root",
                str(base),
                "--candidate-root",
                str(candidate),
                "--source-root",
                str(source),
                "--require-complete",
                "--output",
                str(out),
            ]
        )
        == 3
    )
    rows = list(csv.DictReader(out.with_suffix(".csv").open()))
    assert len(rows) == 1
    assert rows[0]["scene_id"] == "x.png"
    assert rows[0]["status"] == "MISSING"
    assert rows[0]["fatal_reasons"] == "missing_candidate"


def test_optional_source_records_complete_output_coverage_without_claiming_lineage(tmp_path):
    base, candidate = tmp_path / "base", tmp_path / "candidate"
    image(base)
    image(candidate, offset=3)
    result = compare_version_folders(base, [candidate])
    assert result["status"] == "COMPLETE"
    assert result["source_root"] is None
    assert result["summary"]["source_provided"] is False
    assert result["scenes"][0]["comparisons"][0]["same_source_status"] == "missing"
    assert (
        "common_source_evidence_missing" in result["scenes"][0]["comparisons"][0]["review_reasons"]
    )
    summary = result["summary"]["per_version"][0]
    assert summary["review_count"] == 1
    assert summary["rejected_count"] == 0
    assert summary["measured_metrics"]["mean_luminance_delta"]["count"] == 1
    assert "not_quality_improvements" in result["summary"]["interpretation"]
    assert result == compare_version_folders(base, [candidate])
    json.dumps(result, allow_nan=False)


def test_partial_coverage_counts_unmatched_and_isolates_invalid_candidate(tmp_path):
    base, good, bad = [tmp_path / name for name in ("base", "good", "bad")]
    image(base)
    image(base, "missing.png")
    image(good)
    image(good, "extra.png")
    bad.mkdir()
    (bad / "x.png").write_bytes(b"broken encoded image")
    batch = compare_version_folders(base, [good, bad])
    summary = batch["summary"]
    assert batch["status"] == "PARTIAL"
    assert summary["expected_comparison_count"] == 4
    assert summary["compared_count"] == 2
    assert summary["missing_candidate_count"] == 2
    assert summary["unmatched_candidate_count"] == 1
    assert summary["rejected_count"] == 1
    good_summary, bad_summary = summary["per_version"]
    assert good_summary["review_count"] == 1
    assert good_summary["measured_metrics"]["pixel_mae"]["mean"] == 0
    assert bad_summary["rejected_count"] == 1
    assert bad_summary["measured_metrics"] == {}


def test_duplicate_or_empty_version_roots_are_rejected(tmp_path):
    base, candidate = tmp_path / "base", tmp_path / "candidate"
    image(base)
    image(candidate)
    with pytest.raises(ValueError, match="at least one candidate"):
        compare_version_folders(base, [])
    with pytest.raises(ValueError, match="distinct"):
        compare_version_folders(base, [candidate, candidate / "."])


def test_strict_success_still_requires_human_review(tmp_path):
    base, candidate = tmp_path / "base", tmp_path / "candidate"
    image(base)
    image(candidate)
    out = tmp_path / "result.json"
    assert (
        main(
            [
                "compare-versions",
                "--baseline-root",
                str(base),
                "--candidate-root",
                str(candidate),
                "--require-complete",
                "--output",
                str(out),
            ]
        )
        == 0
    )
    assert json.loads(out.read_text())["scenes"][0]["comparisons"][0]["status"] == "REVIEW"


@pytest.mark.parametrize("target", ["image", "manifest"])
def test_evaluate_does_not_overwrite_inputs(tmp_path, target):
    baseline = image(tmp_path / "base")
    candidate = image(tmp_path / "candidate")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "scene_id": "x",
                "group_id": "g",
                "mode": "algorithm",
                "baseline": {"id": "B", "path": str(baseline)},
                "candidates": [{"id": "C", "path": str(candidate)}],
            }
        )
    )
    output = baseline if target == "image" else manifest
    original = output.read_bytes()
    assert main(["evaluate", "--manifest", str(manifest), "--output", str(output)]) == 2
    assert output.read_bytes() == original


def test_version_output_must_not_overwrite_source_bytes(tmp_path):
    base, candidate = tmp_path / "base", tmp_path / "candidate"
    baseline = image(base)
    image(candidate)
    original = baseline.read_bytes()
    assert (
        main(
            [
                "compare-versions",
                "--baseline-root",
                str(base),
                "--candidate-root",
                str(candidate),
                "--output",
                str(baseline),
            ]
        )
        == 2
    )
    assert baseline.read_bytes() == original


def test_hardlinked_output_cannot_modify_original(tmp_path):
    baseline = image(tmp_path / "base")
    candidate = image(tmp_path / "candidate")
    output = tmp_path / "alias.json"
    output.hardlink_to(baseline)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "scene_id": "x",
                "group_id": "g",
                "mode": "algorithm",
                "baseline": {"id": "B", "path": str(baseline)},
                "candidates": [{"id": "C", "path": str(candidate)}],
            }
        )
    )
    original = baseline.read_bytes()
    assert main(["evaluate", "--manifest", str(manifest), "--output", str(output)]) == 2
    assert baseline.read_bytes() == original


def test_supplied_undecodable_source_makes_strict_batch_incomplete(tmp_path):
    base, candidate, source = [tmp_path / name for name in ("base", "candidate", "source")]
    image(base)
    image(candidate)
    source.mkdir()
    (source / "x.png").write_bytes(b"undecodable source")
    batch = compare_version_folders(base, [candidate], source)
    assert batch["status"] == "PARTIAL"
    assert batch["summary"]["rejected_count"] == 1
    assert "invalid_source" in batch["scenes"][0]["comparisons"][0]["fatal_reasons"]
    assert batch["summary"]["per_version"][0]["measured_metrics"] == {}
    output = tmp_path / "invalid-source.json"
    assert (
        main(
            [
                "compare-versions",
                "--baseline-root",
                str(base),
                "--candidate-root",
                str(candidate),
                "--source-root",
                str(source),
                "--require-complete",
                "--output",
                str(output),
            ]
        )
        == 3
    )
    assert output.exists()


def test_complete_coverage_does_not_imply_all_dimensions_observable(tmp_path):
    base, candidate = [tmp_path / name for name in ("base", "candidate")]
    for root in (base, candidate):
        root.mkdir()
        Image.fromarray(np.zeros((4, 4, 3), dtype=np.uint8)).save(root / "tiny.png")
    batch = compare_version_folders(base, [candidate])
    assert batch["status"] == "COMPLETE"
    comparison = batch["scenes"][0]["comparisons"][0]
    assert comparison["alignment"]["state"] == "unobservable"
    assert comparison["status"] == "REVIEW"
    assert "not_all_dimensions_observable" in batch["summary"]["completeness_scope"]
