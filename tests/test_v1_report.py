"""Regression tests for the offline report. No photos or reviewers required."""

from copy import deepcopy
from pathlib import Path

import pytest
from PIL import Image

from portrait_eval.v1_report import render_report


@pytest.fixture
def run(tmp_path: Path) -> dict:
    media = tmp_path / "media"
    media.mkdir()
    Image.new("RGB", (80, 120), "#808080").save(media / "preview.jpg")
    photo = {
        "device": "A",
        "asset_id": "asset1",
        "kind": "jpeg",
        "origin": "imported",
        "width": 80,
        "height": 120,
        "sha256": "7" * 64,
        "preview": "media/preview.jpg",
        "whole": {"y": 0.4},
        "faces": [
            {
                "id": "P1",
                "metrics": {"y": 0.25},
                "bbox": [10, 20, 50, 70],
                "parts": {"eyes": [20, 30, 30, 10]},
                "part_metrics": {"eyes": {"y": 0.123456}},
            }
        ],
    }
    scene = {
        "id": "S01",
        "title": "甲 <乙>",
        "family": "室内",
        "revision": "r1",
        "slots": [
            photo,
            {**photo, "device": "B", "asset_id": "asset2"},
            {"device": "C", "kind": "missing"},
        ],
        "analysis": {
            "comparability": "可对照",
            "summary": "自动测量结果",
            "action": "建议",
            "tradeoff": "取舍",
            "dimensions": [
                {
                    "id": "d01",
                    "name": "人脸曝光",
                    "state": "measured",
                    "finding": "观察记录",
                    "evidence": "对照框",
                    "action": "复查",
                }
            ],
            "comparisons": [{"left": "A", "right": "B", "person": "P1", "delta_y": 0.0}],
        },
    }
    return {
        "id": "run1",
        "title": "评测",
        "devices": ["A", "B", "C"],
        "scenes": [scene],
        "summary": {
            "headline": "摘要",
            "findings": ["发现"],
            "actions": ["检查"],
            "counterexamples": ["反例"],
            "families": [{"family": "室内", "scenes": ["S01"], "finding": "样例"}],
        },
        "validation": {"votes": 0, "reviews": 0, "eligible": 0, "agreement": None},
    }


def test_offline_measurement_without_review_or_paths(tmp_path: Path, run: dict) -> None:
    initial = deepcopy(run)
    report = render_report(run, tmp_path)
    assert initial == run
    assert report.count("data:image/jpeg;base64,") == 2
    assert 'class="face"' in report and 'class="part"' in report
    assert "0.123456" in report and "P1 双眼" in report
    assert "暂无人工复核" in report and "未测" in report and "人工复核汇总" not in report
    assert "缺图" in report and "S01 · C" in report and "反例" in report
    assert "甲 &lt;乙&gt;" in report and "7" * 64 in report
    assert "media/preview.jpg" not in report and str(tmp_path) not in report
    assert "default-src 'none'" in report and 'href="#e-533031"' in report


def test_blind_and_adjudication_are_independent(tmp_path: Path, run: dict) -> None:
    record = {
        "scene": "S01",
        "reviewer": "A <B>",
        "person": "P1",
        "left": "A",
        "right": "B",
        "dimension": "d01",
        "revision": "r1",
    }
    run["reviews"] = [
        dict(record, decision=decision, note=f"{decision}<script>bad()")
        for decision in ["accepted", "corrected", "rejected", "insufficient"]
    ]
    run["reviews"].append(dict(record, decision="rejected", note="失效记录", revision="old"))
    run["votes"] = [dict(record, vote="right", note="独立意见")]
    run["validation"] = {"votes": 1, "reviews": 4, "eligible": 1, "agreement": 0.0}
    report = render_report(run, tmp_path)
    assert "人工复核汇总" in report and "暂无人工复核" not in report
    assert "右图人脸更亮" in report and "独立意见" in report and "0.0%" in report
    assert "观察记录 对照框" in report and "失效记录" not in report
    assert "A &lt;B&gt;" in report and "<script>bad()" not in report
    for label in ["采纳", "修正", "驳回", "证据不足", "corrected&lt;script&gt;bad()"]:
        assert label in report


def test_embedded_preview_and_noncomparable_group(tmp_path: Path, run: dict) -> None:
    scene = run["scenes"][0]
    scene["analysis"]["comparisons"] = []
    scene["slots"][0].update(kind="dng_preview", preview_sha256="a" * 64)
    report = render_report(run, tmp_path)
    assert "DNG 内嵌预览" in report and "a" * 64 in report
    assert "+0.0000" not in report


@pytest.mark.parametrize(
    "relative", ["../outside.jpg", "media/../outside.jpg", "media/sidecar.json"]
)
def test_only_jpeg_previews_inside_media(tmp_path: Path, run: dict, relative: str) -> None:
    run["scenes"][0]["slots"][0]["preview"] = relative
    with pytest.raises(ValueError, match="invalid preview path"):
        render_report(run, tmp_path)
