"""V1 input adapters. Import correspondence and geometry, never past judgments."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from zipfile import ZipFile

_DEVICES = ("iP16", "S25", "Oppfind9", "S26", "ViVo300ultra", "iP17")
_PARTS = ("eyes", "left_cheek", "right_cheek", "forehead", "chin_neck")
# Capture families, not independent environments or quality labels.
_FAMILIES = (
    (3, "青绿室内舱", "明亮灯面与人脸曝光"),
    (5, "白帘", "亮背景与肤色"),
    (7, "粉色柜台", "环境色与肤色"),
    (10, "室内双人", "前后排人脸曝光与清晰度"),
    (13, "室内走廊", "暖光与暗部层次"),
    (14, "葡萄架", "树荫下人脸与背景"),
    (15, "户外楼宇", "天空与人脸亮度"),
    (16, "彩色灯箱", "低照度混合光"),
    (18, "黄棚夜景", "暖色照明与肤色"),
    (19, "夜间商场", "人脸与商场灯光"),
    (20, "夜间楼宇", "近景人物与入口灯光"),
    (23, "夜间庭院", "暗背景中的人脸层次"),
    (24, "绿墙", "夜间侧光与色彩"),
)


def _missing(device: str) -> dict:
    return {"device": device, "asset_id": "", "kind": "missing", "faces": []}


def _name(value: str) -> str:
    if not value or value in {".", ".."} or any(c in value for c in "/\\:\0"):
        raise ValueError("Invalid folder or filename")
    return value


def _kind(filename: str) -> str:
    suffix = Path(filename).suffix.lower()
    return {".dng": "dng_preview", ".jpg": "jpeg", ".jpeg": "jpeg"}.get(suffix, suffix[1:])


def _faces(source: dict) -> list[dict]:
    """Apply the October oriented-pixel bounds check to imported xyxy regions."""
    width, height = source["native_size"]

    def xywh(key: str) -> list[int] | None:
        region = source["regions"][key]
        if region["status"] != "valid":
            return None
        x, y, x1, y1 = region["bbox"]
        if not (0 <= x < x1 <= width and 0 <= y < y1 <= height):
            raise ValueError(f"Region {key} outside oriented pixels")
        return [x, y, x1 - x, y1 - y]

    faces = []
    ids: set[str] = set()
    for face in source["faces"]:
        pid = face["face_id"]
        regions = face["region_ids"]
        bbox = xywh(regions["face"])
        if not bbox or not re.fullmatch(r"P[1-9]\d*", pid) or pid in ids:
            raise ValueError(f"Invalid or duplicate target in {source['asset_id']}")
        ids.add(pid)
        parts = {p: box for p in _PARTS if p in regions and (box := xywh(regions[p]))}
        faces.append({"id": pid, "bbox": bbox, "parts": parts})
    return faces


def _record_slot(row: dict, source: dict) -> dict:
    if any(row[k] != source["source"][k] for k in ("folder", "filename", "sha256")):
        raise ValueError(f"Source differs from asset lookup for {row['asset_id']}")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", row["asset_id"]) or not re.fullmatch(
        r"[0-9a-f]{64}", row["sha256"]
    ):
        raise ValueError("Missing or invalid asset id or digest")
    device, name = _name(row["folder"]), _name(row["filename"])
    return {
        "device": device,
        "asset_id": row["asset_id"],
        "path": f"{device}/{name}",
        "sha256": row["sha256"],
        "kind": _kind(name),
        "faces": _faces(source),
        "origin": "imported",
        "native_size": source["native_size"],
    }


def from_records(archive: Path, scenes: list[str] | None = None) -> dict:
    """Read Camera0717 records in place. The selected subset retains missing slots."""
    with ZipFile(archive) as z:
        rows = json.loads(z.read("records/scene_asset_lookup.json"))
        index: dict[str, dict] = {}
        devices = {row["folder"] for row in rows}
        order = sorted(devices, key=_device_key)
        for row in rows:
            sid, aid = row["scene_id"], row["asset_id"]
            if not re.fullmatch(r"S\d{2,}", sid) or aid in index:
                raise ValueError("Invalid scene or duplicate asset in lookup")
            index[aid] = row
        selected = sorted({r["scene_id"] for r in rows}) if scenes is None else scenes
        if not selected or len(set(selected)) != len(selected):
            raise ValueError("Select at least one distinct scene")
        result = []
        for sid in selected:
            expected = {aid for aid, row in index.items() if row["scene_id"] == sid}
            if not expected:
                raise ValueError(f"Unknown scene {sid}")
            rec = json.loads(z.read(f"records/{sid}.json"))
            slots: dict[str, dict] = {}
            for src in rec["sources"]:
                aid = src["asset_id"]
                if aid not in expected:
                    raise ValueError(f"Unexpected asset in {sid}")
                expected.remove(aid)
                slot = _record_slot(index[aid], src)
                slots[slot["device"]] = slot
            if expected or len(slots) != len(rec["sources"]) or rec["scene_id"] != sid:
                raise ValueError(f"Inconsistent scene correspondence for {sid}")
            family, challenge = next(
                ((f, c) for end, f, c in _FAMILIES if int(sid[1:]) <= end), (sid, "未分类")
            )
            result.append(
                {
                    "id": sid,
                    "title": family,
                    "family": family,
                    "challenge": challenge,
                    "slots": [slots.get(device, _missing(device)) for device in order],
                }
            )
    return {"title": "Camera0717 · 前置摄像头同场景评测", "devices": order, "scenes": result}


def _device_key(device: str) -> tuple[int, str]:
    return (_DEVICES.index(device) if device in _DEVICES else len(_DEVICES), device)


def _file_slot(root: Path, path: Path, serial: int) -> dict:
    if not path.resolve().is_relative_to(root):
        raise ValueError("Capture resolves outside input folder")
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    return {
        "device": path.parent.name,
        "asset_id": f"F{serial:04d}",
        "path": path.relative_to(root).as_posix(),
        "sha256": digest,
        "kind": _kind(path.name),
        "origin": "detected",
        "faces": [],
    }


def from_folders(root: Path) -> dict:
    """Create provisional comparisons. Sequence or filename agreement is not identity."""
    from portrait_eval.dataset import natural_key

    root = root.resolve()
    groups = {}
    for folder in root.iterdir():
        if folder.name.startswith(".") or not folder.is_dir():
            continue
        files = sorted(
            (
                p
                for p in folder.iterdir()
                if not p.name.startswith(".")
                and p.is_file()
                and _kind(p.name) in {"jpeg", "png", "heic", "heif", "dng_preview"}
            ),
            key=lambda path: (natural_key(path), path.name),
        )
        if files:
            groups[folder.name] = files
    if not groups:
        raise ValueError("No supported images under device folders")
    order = sorted(groups, key=_device_key)
    longest = max((groups[d] for d in order), key=len)
    by_stem = {device: {p.stem.casefold(): p for p in files} for device, files in groups.items()}
    keys = [p.stem.casefold() for p in longest]
    union = {key for mapping in by_stem.values() for key in mapping}
    exact = len(union) < sum(map(len, by_stem.values())) and all(
        len(mapping) == len(groups[device]) for device, mapping in by_stem.items()
    )
    if exact:
        keys = sorted(union, key=lambda name: (natural_key(name), name))
    result = []
    serial = 0
    for i, key in enumerate(keys):
        slots = []
        for device in order:
            paths = groups[device]
            path = by_stem[device].get(key) if exact else paths[i] if i < len(paths) else None
            if path is None:
                slots.append(_missing(device))
            else:
                serial += 1
                slots.append(_file_slot(root, path, serial))
        sid = f"S{i + 1:02d}"
        result.append(
            {
                "id": sid,
                "title": f"场景 {i + 1:02d}",
                "family": sid,
                "challenge": ("按同名文件" if exact else "按文件自然顺序")
                + "暂配，场景与人物待核对",
                "slots": slots,
            }
        )
    return {"title": "前置摄像头评测 · 暂配", "devices": order, "scenes": result}


def _jpeg_end(data: bytes, start: int) -> int | None:
    """Follow JPEG marker lengths so an EXIF thumbnail's EOI does not truncate the preview."""
    pos = start + 2
    while pos < len(data):
        marker = data.find(b"\xff", pos)
        if marker < 0 or marker + 1 >= len(data):
            return None
        code = data[marker + 1]
        pos = marker + 2
        if code == 0xD9:
            return pos
        if code == 0xD8:
            return None
        if code == 0xFF:
            pos -= 1
        elif code not in (0, 1) and not 0xD0 <= code <= 0xD7:
            size = int.from_bytes(data[pos : pos + 2], "big")
            if size < 2:
                return None
            pos += size
    return None


def extract_preview(path: Path, output: Path) -> None:
    """Copy the largest decodable RGB JPEG in a DNG, never render the raw sensor data."""
    import io

    from PIL import Image

    data = path.read_bytes()
    best = b""
    area = 0
    for match in re.finditer(b"\xff\xd8\xff", data):
        start = match.start()
        end = _jpeg_end(data, start)
        if end is None:
            continue
        jpeg = data[start:end]
        try:
            with Image.open(io.BytesIO(jpeg), formats=["JPEG"]) as img:
                if img.mode != "RGB" or img.width * img.height <= area:
                    continue
                img.load()
                area = img.width * img.height
                best = jpeg
        except (OSError, ValueError, Image.DecompressionBombError):
            continue
    if not best:
        raise ValueError("No usable embedded color JPEG found in DNG")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(best)
