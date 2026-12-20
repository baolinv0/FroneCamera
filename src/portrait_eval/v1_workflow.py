"""FrontCamera V1 local project. Inputs are immutable, changes create new revisions."""

from __future__ import annotations

import hashlib
import json
import os
import secrets
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from qwen_tmqa.portrait import measure_photo


def digest(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def save(path: Path, text: str) -> None:
    """Single-file replace. No partial JSON or half-written report on interruption."""
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False
    ) as f:
        f.write(text)
    os.replace(f.name, path)


def encode(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)


def measure(slot: dict, source: Path, out: Path) -> dict:
    if slot["kind"] == "missing":
        return slot.copy()
    path = (source / slot["path"]).resolve()
    if not path.is_relative_to(source.resolve()) or not path.is_file():
        raise ValueError(f"原片不可用 {slot['asset_id']}")
    folder = Path(tempfile.mkdtemp(dir=out / "media", prefix="asset-"))
    original = hashlib.sha256(path.read_bytes()).hexdigest()
    if slot.get("sha256") and slot["sha256"] != original:
        raise ValueError(f"原片校验失败 {slot['asset_id']}")
    if slot["kind"] == "dng_preview":
        from .v1_input import extract_preview

        with tempfile.TemporaryDirectory() as tmp:
            jpg = Path(tmp) / "embedded.jpg"
            extract_preview(path, jpg)
            result = measure_photo(jpg, slot["faces"], folder, detect=slot["origin"] == "detected")
        result["preview_sha256"] = result["sha256"]
        result["sha256"] = original
        result["warnings"].append("embedded_jpeg_only")
    else:
        result = measure_photo(path, slot["faces"], folder, detect=slot["origin"] == "detected")
        if result["sha256"] != original:
            raise ValueError("评测中原片发生变化")
    size = [result["width"], result["height"]]
    if slot.get("native_size", size) != size:
        raise ValueError(
            f"{slot['asset_id']} 原片定向后尺寸 {size} 与标注 {slot['native_size']} 不一致"
        )
    result["preview"] = (folder / result["preview"]).relative_to(out.resolve()).as_posix()
    for face in result["faces"]:
        face["crop"] = (folder / face["crop"]).relative_to(out.resolve()).as_posix()
    return {**{k: v for k, v in slot.items() if k != "path"}, **result}


def collect(manifest: dict, source: Path, out: Path, workers: int = 2) -> dict:
    if len(manifest["devices"]) < 2 or not manifest["scenes"]:
        raise ValueError("需要至少两台设备和一组照片")
    if out.exists() and any(out.iterdir()):
        raise ValueError("请指定新目录，避免覆盖既有评测或人工记录")
    (out / "media").mkdir(parents=True, exist_ok=True)
    run = {
        **manifest,
        "version": "1.0.0",
        "id": digest(manifest)[:16],
        "votes": [],
        "reviews": [],
        "history": [],
    }
    paths = {}
    cells = [slot for s in run["scenes"] for slot in s["slots"]]

    def process(slot: dict) -> dict:
        item = measure(slot, source, out)
        print(item["device"], item["asset_id"], item["kind"], len(item["faces"]), flush=True)
        return item

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for cell, item in zip(cells, pool.map(process, cells), strict=True):
            if "path" in cell:
                paths[cell["asset_id"]] = cell.pop("path")
            cell.update(item)
    save(
        out / "sources.json",
        encode({"root": str(source.resolve()), "paths": paths, "seed": secrets.token_hex(32)}),
    )
    return run


def publish(run: dict, out: Path, *, initial: bool = False) -> None:
    """Maintain one authoritative JSON and a reproducible, read-only projection."""
    from qwen_tmqa.portrait_validation import validate_direction

    from .v1_decision import analyze
    from .v1_report import render_report

    if initial:
        for scene in run["scenes"]:
            scene["revision"] = secrets.token_hex(12)
    analyze(run)
    run["validation"] = validate_direction(run)
    report = render_report(run, out)
    save(out / "run.json", encode(run))
    save(out / "report.html", report)
