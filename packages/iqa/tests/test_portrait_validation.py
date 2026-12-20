from qwen_tmqa.portrait_validation import validate_direction


def test_direction_only_independent_on_matched_and_current_faces():
    pair = {"left": "ref", "right": "target", "person": "P1", "delta_y": -0.06}
    scene = {"id": "S01", "revision": "1", "analysis": {"comparisons": [pair]}}
    run = {"devices": ["ref", "target"], "scenes": [scene], "reviews": [], "votes": []}
    assert validate_direction(run)["agreement"] is None
    first = {
        "scene": "S01",
        "revision": "1",
        "dimension": "d01",
        "left": "target",
        "right": "ref",
        "person": "P1",
        "reviewer": "R0",
        "vote": "right",
    }
    run["votes"] = [
        first,
        first,
        {**first, "reviewer": "R1", "vote": "left"},
        {**first, "reviewer": "R2", "revision": "0"},
        {**first, "reviewer": "R3", "person": "U1"},
        {**first, "reviewer": "R4", "dimension": "d10"},
        {**first, "reviewer": "R5", "vote": "tradeoff"},
    ]
    validation = validate_direction(run)
    assert validation["eligible"] == 2
    assert validation["agreement"] == 0.5
    assert validation["excluded"] == {
        "other_task_or_abstention": 2,
        "stale": 1,
        "repeat": 1,
        "unmatched": 1,
    }
    run["votes"] = [{**first, "vote": "tie"}]
    pair["delta_y"] = 0.009
    assert validate_direction(run)["agreement"] == 1
