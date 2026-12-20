"""No human labels or models are required to generate the product checklist."""

from copy import deepcopy

import pytest

from portrait_eval.v1_decision import analyze


def _slot(device, whole, **people):
    return {
        "device": device,
        "width": 300,
        "height": 400,
        "kind": "jpeg",
        "origin": "imported",
        "whole": {"y": whole, "clip": 0.01, "shadow": 0, "sat": 0.3, "p10": 0.2, "p90": 0.85},
        "background": {"y": 0.2},
        "faces": [
            {
                "id": person,
                "bbox": [70 * i, 0, 20, 30],
                "metrics": {"y": y, "detail": 22, "noise": 2, "p90": 0.6, "p10": 0.1},
                "part_metrics": {"left_cheek": {"a": 8, "b": 20}, "eyes": {"detail": 7}},
            }
            for i, (person, y) in enumerate(people.items())
        ],
    }


def _run(*slots):
    run = {
        "devices": ["A", "B", "C"],
        "scenes": [{"id": "s1", "family": "窗前", "slots": slots}],
    }
    analyze(run)
    return run


def test_paired_signed_delta_per_person_and_device_independent_of_order():
    run = _run(
        _slot("B", 0.35, P2=0.4, P1=0.25),
        _slot("C", 0.1, P1=0.1, P3=0.7),
        _slot("A", 0.3, P1=0.3, P2=0.4),
    )
    result = run["scenes"][0]["analysis"]
    comparison = result["comparisons"]
    assert [(c["right"], c["person"]) for c in comparison] == [
        ("B", "P1"),
        ("B", "P2"),
        ("C", "P1"),
    ]
    assert [c["delta_y"] for c in comparison] == pytest.approx([-0.05, 0, -0.2])
    assert "方向相反" in result["tradeoff"]
    assert len(run["summary"]["counterexamples"]) == 1
    assert "s1" in run["summary"]["counterexamples"][0]
    dimensions = result["dimensions"]
    assert [d["id"] for d in dimensions] == [f"d{i:02}" for i in range(1, 11)]
    assert all(d["action"] and d["finding"] and d["evidence"] for d in dimensions)
    assert "P1" in dimensions[0]["evidence"] and "P2" in dimensions[0]["evidence"]
    assert dimensions[5]["state"] == "review"
    assert dimensions[6]["state"] == dimensions[9]["state"] == "review"
    assert "votes" not in run and "reviews" not in run


def test_same_family_conflicts_are_not_voted_away_and_analysis_is_idempotent():
    first = _run(_slot("A", 0.3, P1=0.2), _slot("B", 0.2, P1=0.05))
    second = _run(_slot("A", 0.3, P1=0.2), _slot("B", 0.4, P1=0.25))
    first["scenes"].append(dict(second["scenes"][0], id="s2"))
    analyze(first)
    assert first["summary"]["families"][0]["scenes"] == ["s1", "s2"]
    assert any("方向不一致" in s for s in first["summary"]["counterexamples"])
    previous = deepcopy(first)
    first["reviews"] = [{"decision": "corrected"}]
    analyze(first)
    assert first.pop("reviews") == [{"decision": "corrected"}]
    assert first == previous


@pytest.mark.parametrize(
    "other",
    [
        {"device": "B", "kind": "missing"},
        dict(_slot("B", 0.4, P1=0.25), kind="dng_preview"),
        dict(_slot("B", 0.4, P1=0.25), origin="detected"),
        _slot("B", 0.4, U1=0.25),
        _slot("B", 0.4, P2=0.25),
        _slot("B", 0.4),
    ],
)
def test_no_substitution_when_primary_device_is_missing_or_unmatched(other):
    run = _run(_slot("A", 0.3, P1=0.2, U1=0.9), other, _slot("C", 0.1, P1=0.15))
    result = run["scenes"][0]["analysis"]
    assert result["dimensions"][0]["state"] == "insufficient"
    if other["kind"] in {"missing", "dng_preview"}:
        assert all(d["state"] == "insufficient" for d in result["dimensions"])
    assert [c["right"] for c in result["comparisons"]] == ["C"]
    assert "0/1" in run["summary"]["headline"]
    assert not run["summary"]["counterexamples"]


def test_changed_geometry_does_not_fabricate_parts_or_background():
    left = _slot("A", 0.3, P1=0.2)
    left["background"] = {}
    left["faces"][0]["part_metrics"] = {}
    run = _run(left, _slot("B", 0.3, P1=0.2))
    result = run["scenes"][0]["analysis"]
    dims = result["dimensions"]
    assert "无同侧脸颊框" in dims[1]["evidence"]
    assert dims[3]["state"] == "insufficient"
    assert dims[5]["state"] == "not_applicable"
    assert result["comparisons"][0]["delta_y"] == 0
    assert not run["summary"]["counterexamples"]


def test_unattended_detection_has_useful_per_photo_diagnostics_without_identity():
    run = _run(
        dict(_slot("A", 0.3, U1=0.15), origin="detected"),
        dict(_slot("B", 0.4, U1=0.2), origin="detected"),
    )
    result = run["scenes"][0]["analysis"]
    assert not result["comparisons"]
    assert "0.3000" in result["summary"]
    assert [d["id"] for d in result["dimensions"] if d["state"] == "measured"] == ["d02", "d03"]
    assert len(run["summary"]["findings"]) == 2
    assert not run["summary"]["counterexamples"]


def test_landscape_portrait_composition_is_not_a_scale_verdict():
    left, right = _slot("A", 0.3, P1=0.2), _slot("B", 0.4, P1=0.3)
    right.update(width=400, height=300)
    result = _run(left, right)["scenes"][0]["analysis"]
    assert result["dimensions"][7]["state"] == "review"
    assert "画幅方向不一致" in result["comparability"]
    assert result["comparisons"][0]["delta_y"] == pytest.approx(0.1)
