"""Verify a saved V1 run against its source assets and independently replay decisions."""

from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from pathlib import Path

from PIL import Image
from qwen_tmqa.portrait_validation import validate_direction

from .v1_decision import analyze
from .v1_report import render_report


def _check(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def verify_run(out: Path, raw_root: Path | None = None) -> dict:
    run = json.loads((out / "run.json").read_text(encoding="utf-8"))
    config = json.loads((out / "sources.json").read_text(encoding="utf-8"))
    root = (raw_root or (out / config["root"])).resolve()
    seen: set[str] = set()
    scenes = set()
    faces = parts = missing = previews = pairs = 0
    for scene in run["scenes"]:
        sid = scene["id"]
        _check(sid not in scenes, "duplicate scene")
        scenes.add(sid)
        _check([s["device"] for s in scene["slots"]] == run["devices"], "device order")
        dims = scene["analysis"]["dimensions"]
        _check(
            [d["id"] for d in dims] == [f"d{i:02}" for i in range(1, 11)], "incomplete checklist"
        )
        for slot in scene["slots"]:
            aid = slot["asset_id"]
            if slot["kind"] == "missing":
                _check(not slot["faces"] and "whole" not in slot, "phantom evidence")
                missing += 1
                continue
            _check(aid not in seen, "duplicate asset")
            seen.add(aid)
            source = (root / config["paths"][aid]).resolve()
            _check(
                source.is_relative_to(root)
                and hashlib.sha256(source.read_bytes()).hexdigest() == slot["sha256"],
                "changed input " + aid,
            )
            previews += int(slot["kind"] == "dng_preview")
            _check(slot["whole"]["pixel_count"] == slot["width"] * slot["height"], "whole coverage")
            with Image.open(out / slot["preview"]) as img:
                img.verify()
            _check(len({f["id"] for f in slot["faces"]}) == len(slot["faces"]), "duplicate face")
            for face in slot["faces"]:
                x, y, w, h = face["bbox"]
                _check(
                    0 <= x < x + w <= slot["width"] and 0 <= y < y + h <= slot["height"],
                    "face bounds",
                )
                with Image.open(out / face["crop"]) as img:
                    _check(img.size == (w, h) and img.format == "PNG", "native face")
                    img.verify()
                _check(w * h == face["metrics"]["pixel_count"], "face coverage")
                faces += 1
                for name, box in face["parts"].items():
                    _check(
                        box[2] * box[3] == face["part_metrics"][name]["pixel_count"],
                        "part coverage",
                    )
                    parts += 1
        pairs += len(scene["analysis"]["comparisons"])
    _check(seen == set(config["paths"]), "source coverage")
    revisions = {s["id"]: s["revision"] for s in run["scenes"]}
    for entry in run["votes"] + run["reviews"]:
        _check(revisions.get(entry["scene"]) == entry["revision"], "stale feedback")
    regenerated = deepcopy(run)
    analyze(regenerated)
    _check(run == regenerated, "decision replay failed")
    result = validate_direction(run)
    _check(result == run["validation"], "validation mismatch")
    _check(
        (out / "report.html").read_text(encoding="utf-8") == render_report(run, out), "stale report"
    )
    return {
        "run": run["id"],
        "version": run["version"],
        "FrontCamera": {
            "scenes": len(scenes),
            "checklist": 10 * len(scenes),
            "face_pairs": pairs,
            "missing": missing,
            "embedded_previews": previews,
            "report": "matched",
        },
        "IQA": {"source_hashes": len(seen), "native_faces": faces, "part_regions": parts},
        "validation": {
            key: result[key] for key in ("votes", "reviews", "eligible", "status", "agreement")
        },
    }
