"""The independent CLI reuses the same measurements, with no human review required."""

import json

import pytest
from PIL import Image

from qwen_tmqa.portrait import measure_photo
from qwen_tmqa.portrait_cli import main


def test_whole_frame_without_faces_matches_engine(tmp_path, capsys):
    src = tmp_path / "source.png"
    Image.new("RGB", (32, 40), "red").save(src)
    out = tmp_path / "results"
    out.mkdir()
    assert main(["--image", str(src), "--out", str(out)]) == 0
    result = json.loads((out / "result.json").read_text())
    assert result == {"baseline": measure_photo(src, [], tmp_path / "ref"), "deltas": {}}
    assert (out / "baseline" / result["baseline"]["preview"]).is_file()
    assert "faces=0" in capsys.readouterr().out


def test_registered_pair_signed_deltas_include_parts(tmp_path, capsys):
    a = tmp_path / "a.png"
    b = tmp_path / "b.png"
    Image.new("RGB", (32, 40), "white").save(a)
    Image.new("RGB", (32, 40), "black").save(b)
    boxes = tmp_path / "faces.json"
    faces = [{"id": "P1", "bbox": [10, 10, 10, 15], "parts": {"eyes": [11, 13, 7, 2]}}]
    boxes.write_text(json.dumps(faces))
    out = tmp_path / "results"
    assert (
        main(["--image", str(a), "--candidate", str(b), "--faces", str(boxes), "--out", str(out)])
        == 0
    )
    result = json.loads((out / "result.json").read_text())
    for name in ("baseline", "candidate"):
        assert (out / name / result[name]["faces"][0]["crop"]).is_file()
    delta = result["deltas"]
    face = delta["faces"][0]
    assert face["id"] == "P1"
    for d in (
        delta["whole"],
        delta["background"],
        face["metrics"],
        face["ring"],
        face["part_metrics"]["eyes"],
    ):
        assert d["y"] == pytest.approx(-1)
        assert d["clip"] == pytest.approx(-1)
        assert d["shadow"] == pytest.approx(1)
        assert "sample_stride" not in d and "pixel_count" not in d
    assert "candidate - baseline" in capsys.readouterr().out


def test_error_paths_leave_no_misleading_result(tmp_path, capsys):
    a = tmp_path / "a.png"
    b = tmp_path / "b.png"
    boxes = tmp_path / "faces.json"
    Image.new("RGB", (32, 40)).save(a)
    Image.new("RGB", (30, 40)).save(b)
    boxes.write_text('{"bbox":[1,1,3,3]}')
    out = tmp_path / "results"
    for flag, value, message in (
        ("--candidate", b, "oriented dimensions"),
        ("--faces", boxes, "JSON list"),
    ):
        with pytest.raises(SystemExit) as error:
            main(["--image", str(a), flag, str(value), "--out", str(out)])
        assert error.value.code == 2
        assert message in capsys.readouterr().err
        assert not out.exists()
    out.mkdir()
    marker = out / "result.json"
    marker.write_text("existing")
    with pytest.raises(SystemExit):
        main(["--image", str(a), "--out", str(out)])
    assert marker.read_text() == "existing"
