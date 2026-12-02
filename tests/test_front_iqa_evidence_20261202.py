"""Rendered statistics and byte lineage must agree across the two runtime readers."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from portrait_eval.imaging import analyze_image, audit_scene, compute_image_metrics
from portrait_eval.iqa_bridge import evaluate_scene, scene_evidence_audit
from portrait_eval.models import ModelEvaluationResult, ModelObservation
from portrait_eval.pipeline import EvaluationPipeline
from portrait_eval.strategy import infer_cross_scene_claims
from portrait_eval.vlm import HeuristicVisionAdapter
from tests.test_task3_runtime_pipeline import ObservationAdapter, db, setup_project


def test_encoded_luma_and_linear_display_luminance_are_distinct_measurements(tmp_path):
    pixels = np.full((32, 32, 3), 0.5, dtype=np.float64)
    metrics = compute_image_metrics(pixels)
    assert metrics["luma_mean"] == metrics["encoded_luma_mean"] == 0.5
    assert metrics["linear_luminance_mean"] == pytest.approx(0.214041, abs=1e-6)
    path = tmp_path / "gray.png"
    Image.new("RGB", (32, 32), (128, 128, 128)).save(path)
    result = analyze_image(path)
    assert "encoded sRGB" in result["metric_definitions"]["luma_mean"]
    assert "not scene radiance" in result["metric_definitions"]["linear_luminance_mean"]
    core = evaluate_scene("gray", {"A": path, "B": path}, {"A": result, "B": result})
    assert result["whole"]["linear_luminance_mean"] == pytest.approx(
        core["assets"][0]["objective"]["mean_luminance"], abs=1e-6
    )


def test_output_brightness_does_not_identify_capture_challenge(tmp_path):
    def audit(level):
        path = tmp_path / f"gray-{level}.png"
        Image.new("RGB", (32, 32), (level,) * 3).save(path)
        metrics = analyze_image(path)
        return audit_scene({"A": metrics, "B": metrics})

    dark, bright = audit(20), audit(240)
    assert (
        dark["challenge"]
        == bright["challenge"]
        == {
            "primary": "unknown",
            "basis": "no_capture_annotation",
        }
    )
    assert "dark_rendered_output" in dark["observations"]
    assert "low_light" not in dark["suggested_tags"]
    assert "high_dynamic_range" not in bright["suggested_tags"]


def test_shared_iqa_read_mismatch_is_explicit_and_blocks_scene(tmp_path):
    path = tmp_path / "image.png"
    Image.new("RGB", (32, 32), "gray").save(path)
    old_metrics = analyze_image(path)
    Image.new("RGB", (32, 32), "white").save(path)
    result = evaluate_scene("changed", {"A": path, "B": path}, {"A": old_metrics})
    audit = scene_evidence_audit(result, ["A", "B"])
    assert not audit["valid"]
    assert audit["inconsistent_asset_ids"] == ["A"]
    assert "iqa_metric_source_bytes_mismatch" in audit["warnings"]


def test_intermediate_metric_read_cannot_escape_frozen_source_binding(tmp_path, monkeypatch):
    import portrait_eval.pipeline as pipeline_module

    real_analyze = pipeline_module.analyze_image
    with db(tmp_path).session_factory() as session:
        repo, project, _, paths = setup_project(tmp_path, session)
        original_bytes = paths[0].read_bytes()

        def substituted_read(path, artifact_dir=None):
            if path != paths[0]:
                return real_analyze(path, artifact_dir)
            try:
                Image.new("RGB", (96, 96), "white").save(path)
                return real_analyze(path, artifact_dir)
            finally:
                path.write_bytes(original_bytes)

        monkeypatch.setattr(pipeline_module, "analyze_image", substituted_read)
        primary = ObservationAdapter()
        with pytest.raises(ValueError, match="Metric input bytes"):
            EvaluationPipeline(session, tmp_path / "workspace", primary=primary).run(project.id)
        assert primary.calls == 0
        assert not repo.list_analysis(project.id, "claim")
        assert repo.get_pairing(project.id)["confirmed"]
        assert paths[0].read_bytes() == original_bytes


def test_objective_luminance_support_uses_shared_linear_measurement(tmp_path):
    with db(tmp_path).session_factory() as session:
        _repo, project, pairing, paths = setup_project(tmp_path, session)
        group = pairing["groups"][0]
        devices = list(group["cells"])
        Image.new("RGB", (96, 96), (115, 115, 115)).save(paths[0])
        Image.new("RGB", (96, 96), (255, 0, 0)).save(paths[1])
        paths_by_device = dict(zip(devices, paths, strict=True))
        metrics = {device: analyze_image(path) for device, path in paths_by_device.items()}
        core = evaluate_scene(group["group_id"], paths_by_device, metrics)
        assert metrics[devices[0]]["whole"]["luma_mean"] > metrics[devices[1]]["whole"]["luma_mean"]
        result = ModelEvaluationResult(
            scene_id=group["group_id"],
            role="probe",
            confidence=1,
            observations=[
                ModelObservation(
                    device_id=devices[0],
                    dimension="global_exposure",
                    statement="This output has the highest display-referred mean luminance in the matched group.",
                    evidence_refs=[f"asset:{group['group_id']}:{devices[0]}"],
                    certainty=1,
                )
            ],
        )
        finding = EvaluationPipeline(session, tmp_path / "workspace")._adjudicate_scene(
            project.id,
            group["id"],
            group["group_id"],
            {"status": "FULLY_COMPARABLE"},
            result,
            result,
            result,
            metrics,
            core,
        )[0]
        assert finding["objective_support"] == 0


def test_demo_adapter_uses_core_luminance_and_does_not_fill_missing_measurements():
    adapter = HeuristicVisionAdapter("primary")
    context = {
        "metrics": {"A": {"whole": {"luma_mean": 0.45}}, "B": {"whole": {"luma_mean": 0.21}}},
        "iqa_evidence": {
            "assets": [
                {"id": "A", "state": "valid", "objective": {"mean_luminance": 0.17}},
                {"id": "B", "state": "valid", "objective": {"mean_luminance": 0.21}},
            ]
        },
    }
    result = adapter.analyze("G001", {"A": None, "B": None}, context)
    assert result.observations[0].device_id == "B"
    assert result.observations[0].evidence_refs == ["iqa:G001:B:objective:mean_luminance"]
    context["iqa_evidence"]["assets"][1]["objective"] = {}
    assert not adapter.analyze("G001", {"A": None, "B": None}, context).observations


def test_cross_scene_luminance_uses_linear_measurement_and_refuses_mixed_units():
    scenes = [
        {
            "group_id": f"G{index}",
            "audit": {"status": "FULLY_COMPARABLE"},
            "metrics": {
                "A": {"whole": {"luma_mean": 0.45, "linear_luminance_mean": 0.17}},
                "B": {"whole": {"luma_mean": 0.21, "linear_luminance_mean": 0.27}},
            },
        }
        for index in range(3)
    ]
    claims = infer_cross_scene_claims(scenes)
    brighter = [claim for claim in claims if claim.dimension == "global_exposure"]
    assert len(brighter) == 1 and brighter[0].device_id == "B"
    assert all(ref.endswith("whole.linear_luminance_mean") for ref in brighter[0].evidence_refs)
    for scene in scenes:
        del scene["metrics"]["B"]["whole"]["linear_luminance_mean"]
    assert not infer_cross_scene_claims(scenes)
