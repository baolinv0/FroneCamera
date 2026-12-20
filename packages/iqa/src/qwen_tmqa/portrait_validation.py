"""Independent brightness-direction validation using frozen shared IQA results.

This descriptive agreement is neither a preference label nor a training gate.
"""

from __future__ import annotations

from collections import Counter


def validate_direction(run: dict) -> dict:
    """Compare one anonymous brightness response per reviewer/person to mean Y."""
    epsilon = 0.01
    scenes = {s["id"]: s for s in run["scenes"]}
    seen: set[tuple] = set()
    excluded: Counter[str] = Counter()
    outcomes = []
    for vote in run["votes"]:
        scene = scenes.get(vote["scene"])
        if not scene or vote["revision"] != scene["revision"]:
            excluded["stale"] += 1
            continue
        if vote["dimension"] != "d01" or vote["vote"] not in ("left", "right", "tie"):
            excluded["other_task_or_abstention"] += 1
            continue
        person = vote["person"]
        key = (vote["reviewer"], scene["id"], person)
        if key in seen:
            excluded["repeat"] += 1
            continue
        left, right = vote["left"], vote["right"]
        if {left, right} != set(run["devices"][:2]):
            excluded["different_pair"] += 1
            continue
        measured = next(
            (
                c
                for c in scene["analysis"]["comparisons"]
                if c["person"] == person and {c["left"], c["right"]} == {left, right}
            ),
            None,
        )
        if not measured:
            excluded["unmatched"] += 1
            continue
        seen.add(key)
        delta = measured["delta_y"] * (1 if left == measured["left"] else -1)
        prediction = "right" if delta > epsilon else "left" if delta < -epsilon else "tie"
        outcomes.append(
            {
                **{
                    k: vote[k]
                    for k in ("scene", "person", "reviewer", "left", "right", "vote", "revision")
                },
                "delta_y": delta,
                "prediction": prediction,
                "match": prediction == vote["vote"],
            }
        )
    n = len(outcomes)
    return {
        "votes": len(run["votes"]),
        "reviews": len(run["reviews"]),
        "eligible": n,
        "agreement": sum(r["match"] for r in outcomes) / n if n else None,
        "status": "observed" if n else "not_measured",
        "epsilon": epsilon,
        "excluded": dict(excluded),
        "outcomes": outcomes,
    }
