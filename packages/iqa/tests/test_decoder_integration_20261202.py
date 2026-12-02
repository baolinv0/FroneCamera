"""Combined regression for integration color handling and standalone NPY guards."""

import hashlib
import io

import numpy as np
from PIL import Image, ImageCms

from qwen_tmqa.comparison import evaluate_comparison
from qwen_tmqa.comparison_models import ComparisonRequest


def test_invalid_numpy_sibling_does_not_remove_color_normalized_evidence(tmp_path):
    profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    image = tmp_path / "profiled.png"
    pixels = np.arange(32 * 32 * 3, dtype=np.uint8).reshape(32, 32, 3)
    Image.fromarray(pixels).save(image, icc_profile=profile)
    malformed = tmp_path / "too-large.npy"
    stream = io.BytesIO()
    np.lib.format.write_array_header_1_0(
        stream, {"shape": (100_000, 100_000, 3), "descr": "|u1", "fortran_order": False}
    )
    malformed.write_bytes(stream.getvalue())
    request = ComparisonRequest(
        scene_id="combined-decoder",
        group_id="combined-decoder",
        mode="device",
        baseline={"id": "baseline", "path": image, "color_policy": "embedded_to_srgb"},
        candidates=[
            {"id": "healthy", "path": image, "color_policy": "embedded_to_srgb"},
            {"id": "malformed", "path": malformed, "color_policy": "embedded_to_srgb"},
        ],
    )
    result = evaluate_comparison(request)
    baseline, healthy, invalid = result.assets
    assert baseline.state == healthy.state == "valid"
    assert invalid.state == "invalid"
    for assessed in (baseline, healthy):
        assert "embedded_icc_transformed_to_srgb" in assessed.trace["warnings"]
        assert (
            assessed.trace["source_bytes_sha256"] == hashlib.sha256(image.read_bytes()).hexdigest()
        )
    assert invalid.trace["source_snapshot_complete"] is True
    assert (
        invalid.trace["source_bytes_sha256"] == hashlib.sha256(malformed.read_bytes()).hexdigest()
    )
    assert "numpy_decode_memory_budget_exceeded" in invalid.reasons[0]
    assert result.comparisons[0].relative_metrics["mean_luminance_delta"] == 0
    assert result.comparisons[1].fatal_reasons == ["invalid_candidate"]


def test_invalid_baseline_roi_is_reported_in_candidate_review(tmp_path):
    image = tmp_path / "image.png"
    Image.new("RGB", (32, 32), (80, 100, 120)).save(image)
    request = ComparisonRequest(
        scene_id="invalid-baseline-region",
        group_id="invalid-baseline-region",
        mode="device",
        baseline={"id": "baseline", "path": image},
        candidates=[{"id": "candidate", "path": image}],
        rois=[
            {
                "id": "face",
                "kind": "face",
                "asset_id": "baseline",
                "person_id": "person",
                "bbox": (30, 30, 8, 8),
            },
            {
                "id": "face",
                "kind": "face",
                "asset_id": "candidate",
                "person_id": "person",
                "bbox": (0, 0, 8, 8),
            },
        ],
    )
    result = evaluate_comparison(request)
    assert result.assets[0].rois["face"].state == "invalid"
    assert result.assets[1].rois["face"].state == "measured_proxy"
    assert result.comparisons[0].relative_rois == {}
    assert "invalid_roi_evidence" in result.comparisons[0].review_reasons
