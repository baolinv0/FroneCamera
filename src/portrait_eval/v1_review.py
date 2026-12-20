"""Local, anonymous presentation and revision-bound human feedback."""

from __future__ import annotations

import hashlib
import hmac
import secrets
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from .v1_workflow import measure


class Patch(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    scene: str
    revision: str


class Person(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    id: str = Field(pattern=r"^[PU][1-9][0-9]{0,6}$")
    bbox: list[int] = Field(min_length=4, max_length=4)


class Boxes(Patch):
    asset_id: str = Field(min_length=1)
    faces: list[Person] = Field(max_length=50)


class Swap(Patch):
    device: str
    other: str
    other_revision: str


class Reveal(Patch):
    reviewer: str = Field(min_length=1, max_length=80)


class Feedback(Patch):
    reviewer: str = Field(min_length=1, max_length=80)
    left: str
    right: str
    person: str
    dimension: str = Field(pattern=r"^d(0[1-9]|10)$")
    note: str = Field(default="", max_length=4000)


class Review(Feedback):
    decision: Literal["accepted", "corrected", "rejected", "insufficient"]


class Vote(Feedback):
    vote: Literal["left", "right", "tie", "tradeoff", "insufficient"]


def _key(seed: str, label: str) -> str:
    return hmac.new(seed.encode(), label.encode(), hashlib.sha256).hexdigest()


def _ordered(scene: dict, seed: str) -> list[dict]:
    pair = scene["slots"][:2]
    return pair[::-1] if int(_key(seed, scene["revision"])[0], 16) % 2 else pair


def blinded(run: dict, seed: str) -> tuple[dict, dict]:
    """Strip all measurements and source names, including filenames in media paths."""
    anonymous: dict = {"id": run["id"], "title": "独立看图", "scenes": []}
    media = {}

    def url(name: str) -> str:
        link = "blindmedia/" + _key(seed, name) + Path(name).suffix
        media[link] = name
        return link

    for scene in run["scenes"]:
        slots = []
        for label, slot in zip(("A", "B"), _ordered(scene, seed), strict=True):
            item: dict = {"device": label, "faces": []}
            if slot["kind"] == "missing":
                item["kind"] = "missing"
            else:
                item.update(
                    width=slot["width"], height=slot["height"], preview=url(slot["preview"])
                )
                item["faces"] = [
                    {"id": f["id"], "bbox": f["bbox"], "crop": url(f["crop"])}
                    for f in slot["faces"]
                ]
            slots.append(item)
        anonymous["scenes"].append(
            {
                "eligible": all(
                    s["kind"] not in ("missing", "dng_preview") for s in scene["slots"][:2]
                ),
                "id": scene["id"],
                "revision": scene["revision"],
                "slots": slots,
            }
        )
    return anonymous, media


def locate(run: dict, scene_id: str, revision: str) -> dict:
    scene = next((s for s in run["scenes"] if s["id"] == scene_id), None)
    if scene is None:
        raise ValueError("场景不存在")
    if scene["revision"] != revision:
        raise RuntimeError("场景已修改，请刷新后核对")
    return scene


def mark_exposure(run: dict, patch: Reveal | Review) -> None:
    locate(run, patch.scene, patch.revision)
    if isinstance(patch, Reveal) and not any(
        r["scene"] == patch.scene and r["reviewer"] == patch.reviewer for r in run["votes"]
    ):
        raise ValueError("请先保存该场景的独立判断")
    people = run.setdefault("exposures", {}).setdefault(patch.scene, {})
    people.setdefault(patch.reviewer, datetime.now(UTC).isoformat())


def record(run: dict, patch: Review | Vote, seed: str) -> None:
    scene = locate(run, patch.scene, patch.revision)
    row = patch.model_dump()
    row["at"] = datetime.now(UTC).isoformat()
    primary = scene["slots"][:2]
    if isinstance(patch, Vote):
        if patch.reviewer in run.get("exposures", {}).get(patch.scene, {}):
            raise ValueError("该评审者已揭晓此场景，只能进行复核")
        if (patch.left, patch.right) != ("A", "B"):
            raise ValueError("请使用匿名顺序")
        if any(s["kind"] in ("missing", "dng_preview") for s in primary):
            raise ValueError("缺图或仅有 DNG 预览，不能参与盲评")
        row["left"], row["right"] = [s["device"] for s in _ordered(scene, seed)]
        if any(
            r["scene"] == patch.scene and r["reviewer"] == patch.reviewer for r in run["reviews"]
        ):
            raise ValueError("该评审者已终裁该场景，不能回填盲评")
    else:
        if [patch.left, patch.right] != run["devices"][:2]:
            raise ValueError("终裁仅适用于当前主对照")
        if patch.decision in ("corrected", "rejected") and not patch.note:
            raise ValueError("修改或驳回时请写明理由")
        dim = next(d for d in scene["analysis"]["dimensions"] if d["id"] == patch.dimension)
        if dim["state"] in ("not_applicable", "insufficient") and patch.decision == "accepted":
            raise ValueError("不适用或证据不足时不可确认")
    if patch.person != "scene" and not all(
        any(f["id"] == patch.person and f["id"].startswith("P") for f in s["faces"])
        for s in primary
    ):
        raise ValueError("请选择已对应的同一人物，或选择整图")
    key = "votes" if isinstance(patch, Vote) else "reviews"
    previous = next(
        (
            r
            for r in run[key]
            if all(r[k] == row[k] for k in ("reviewer", "scene", "dimension", "person"))
        ),
        None,
    )
    if previous:
        if key == "votes":
            raise ValueError("同一评审者的独立盲评已保存，不能覆盖")
        run["history"].append({"event": "superseded", "review": previous})
        run[key].remove(previous)
    if isinstance(patch, Review):
        mark_exposure(run, patch)
    run[key].append(row)


def _revise(run: dict, scene: dict, event: str) -> None:
    """Keep superseded votes and reviews out of the active report."""
    history: dict = {
        "event": event,
        "scene": scene["id"],
        "revision": scene["revision"],
        "at": datetime.now(UTC).isoformat(),
        "slots": scene["slots"],
        "analysis": scene["analysis"],
    }
    for key in ["votes", "reviews"]:
        history[key] = [r for r in run[key] if r["scene"] == scene["id"]]
        run[key] = [r for r in run[key] if r["scene"] != scene["id"]]
    run["history"].append(history)
    scene["revision"] = secrets.token_hex(12)
    scene["slots"] = scene["slots"].copy()


def edit(run: dict, patch: Boxes | Swap, sources: dict, out: Path) -> None:
    scene = locate(run, patch.scene, patch.revision)
    if isinstance(patch, Swap):
        other = locate(run, patch.other, patch.other_revision)
        if scene is other or patch.device not in run["devices"]:
            raise ValueError("请选择另一组和现有设备")
        index = run["devices"].index(patch.device)
        for current in (scene, other):
            _revise(run, current, "swap")
        a, b = scene["slots"], other["slots"]
        a[index], b[index] = b[index], a[index]
        # A P number refers to one scene. Never carry that identity into another scene.
        for slots in (a, b):
            if slots[index]["kind"] != "missing":
                slot = slots[index]
                slots[index] = {
                    **slot,
                    "origin": "detected",
                    "faces": [
                        {**f, "id": f"U{i}", "origin": "detected"}
                        for i, f in enumerate(slot["faces"], 1)
                    ],
                }
    else:
        slot = next((s for s in scene["slots"] if s["asset_id"] == patch.asset_id), None)
        if not slot:
            raise ValueError("当前场景没有该样张")
        faces = []
        for face in patch.faces:
            previous = next((f for f in slot["faces"] if f["bbox"] == face.bbox), None)
            faces.append({**face.model_dump(), "parts": previous["parts"] if previous else {}})
        request = {k: slot[k] for k in ("device", "asset_id", "kind", "sha256")}
        request.update(
            faces=faces,
            path=sources["paths"][patch.asset_id],
            origin="manual",
            native_size=[slot["width"], slot["height"]],
        )
        measured = measure(request, Path(sources["root"]), out)
        _revise(run, scene, "boxes")
        scene["slots"][run["devices"].index(slot["device"])] = measured
