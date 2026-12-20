from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import pytest
from PIL import Image

from portrait_eval.v1_input import extract_preview, from_folders, from_records


def records(tmp_path: Path, *, filename: str = "one.jpg", right: int = 15) -> Path:
    path = tmp_path / "records.zip"
    metadata = {"folder": "S25", "filename": filename, "sha256": "a" * 64}
    lookup = [
        {"scene_id": "S01", "asset_id": "F001", **metadata},
        {"scene_id": "S02", "asset_id": "F002", **metadata, "folder": "iP16"},
    ]
    scene = {
        "scene_id": "S01",
        "human_review": "do-not-copy",
        "sources": [
            {
                "source": metadata,
                "asset_id": "F001",
                "native_size": [20, 30],
                "dimensions": "do-not-copy",
                "faces": [
                    {
                        "face_id": "P1",
                        "region_ids": {"face": "abc", "eyes": "eye", "right_cheek": "rc"},
                    }
                ],
                "regions": {
                    "abc": {"bbox": [2, 5, right, 20], "status": "valid"},
                    "eye": {"bbox": [4, 6, 12, 8], "status": "valid"},
                    "rc": {"bbox": None, "status": "outside_frame"},
                },
            }
        ],
    }
    with ZipFile(path, "w") as z:
        z.writestr("records/scene_asset_lookup.json", json.dumps(lookup))
        z.writestr("records/S01.json", json.dumps(scene))
    return path


def test_record_subset_keeps_empty_slot_and_only_visible_geometry(tmp_path: Path) -> None:
    manifest = from_records(records(tmp_path), ["S01"])
    assert "do-not-copy" not in json.dumps(manifest)
    assert manifest["devices"] == ["iP16", "S25"]
    missing, slot = manifest["scenes"][0]["slots"]
    assert missing["kind"] == "missing"
    assert slot["path"] == "S25/one.jpg"
    assert slot["faces"] == [{"id": "P1", "bbox": [2, 5, 13, 15], "parts": {"eyes": [4, 6, 8, 2]}}]
    assert slot["origin"] == "imported"


@pytest.mark.parametrize("kwargs", [{"filename": "../escape.jpg"}, {"right": 21}])
def test_reject_bad_record(tmp_path: Path, kwargs: dict) -> None:
    with pytest.raises(ValueError):
        from_records(records(tmp_path, **kwargs), ["S01"])


def test_missing_middle_file_does_not_shift_named_pairs(tmp_path: Path) -> None:
    for name in ["a/1.jpg", "a/2.jpg", "a/10.jpg", "b/1.png", "b/10.png"]:
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(name.encode())
    result = from_folders(tmp_path)
    first, middle, last = result["scenes"]
    assert middle["slots"][1]["kind"] == "missing"
    assert last["slots"][1]["path"] == "b/10.png"
    slot = first["slots"][0]
    assert slot["origin"] == "detected"
    assert slot["faces"] == []
    assert slot["sha256"] == hashlib.sha256(b"a/1.jpg").hexdigest()
    assert "暂配" in first["challenge"]


def test_unmatched_filenames_make_provisional_pairs(tmp_path: Path) -> None:
    for name in ["a/2.jpg", "a/11.jpg", "b/img_0001.dng"]:
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True)
        path.touch()
    first, second = from_folders(tmp_path)["scenes"]
    assert "自然顺序" in first["challenge"]
    assert first["slots"][0]["path"] == "a/2.jpg"
    assert first["slots"][1]["kind"] == "dng_preview"
    assert second["slots"][1]["kind"] == "missing"


def test_embedded_preview_largest_intact_stream(tmp_path: Path) -> None:
    def jpeg(size: int) -> bytes:
        buffer = io.BytesIO()
        Image.new("RGB", (size, size), "green").save(buffer, "JPEG")
        return buffer.getvalue()

    thumb = jpeg(8)
    big = jpeg(32)
    # Thumbnail EOI inside APP2 must not truncate the outer JPEG stream.
    nested = big[:2] + b"\xff\xe2" + (len(thumb) + 2).to_bytes(2, "big") + thumb + big[2:]
    path = tmp_path / "test.dng"
    output = tmp_path / "out" / "image.jpg"
    path.write_bytes(b"head" + thumb + b"offset" + nested + thumb)
    extract_preview(path, output)
    assert output.read_bytes() == nested
    path.write_bytes(big[:-2])
    with pytest.raises(ValueError, match="embedded"):
        extract_preview(path, output)


def test_complementary_gaps_use_shared_names_not_ordinal_pairs(tmp_path):
    for name in ("A/01.jpg", "A/02.jpg", "B/02.jpg", "B/03.jpg"):
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True)
        path.touch()
    a, b, c = from_folders(tmp_path)["scenes"]
    assert a["slots"][1]["kind"] == c["slots"][0]["kind"] == "missing"
    assert [s["path"] for s in b["slots"]] == ["A/02.jpg", "B/02.jpg"]
