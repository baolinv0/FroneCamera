"""FrontCamera shared measurements, checked against the December reference path."""

import hashlib
import json

import cv2
import numpy as np
import pillow_heif
import pytest
from PIL import Image, ImageCms

from qwen_tmqa.asset_io import load_comparison_asset
from qwen_tmqa.comparison import _linear, _luma
from qwen_tmqa.comparison_models import ComparisonAsset
from qwen_tmqa.portrait import measure_photo


@pytest.mark.parametrize("fmt", ["JPEG", "PNG", "HEIF"])
def test_native_metrics_and_lossless_crop_match_reference(tmp_path, fmt):
    rgb = np.random.default_rng(25).integers(0, 256, (120, 80, 3), dtype=np.uint8)
    exif = Image.Exif()
    exif[274] = 6
    path = tmp_path / f"test.{fmt}"
    output = tmp_path / "evidence"
    if fmt == "HEIF":
        pillow_heif.register_heif_opener()
        Image.fromarray(rgb).save(path, format=fmt, exif=exif)
    else:
        profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
        Image.fromarray(rgb).save(path, format=fmt, icc_profile=profile, exif=exif)
    ref = load_comparison_asset(ComparisonAsset(id="x", path=path, color_policy="embedded_to_srgb"))
    parts = {"eyes": [10, 12, 22, 9], "chin_neck": [23, 50, 12, 18]}
    result = measure_photo(path, [{"id": "P1", "bbox": [5, 7, 45, 50], "parts": parts}], output)
    json.dumps(result, allow_nan=False)
    assert result["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert result["warnings"] == ref.trace["warnings"]
    assert ref.pixels.shape[:2] == (result["height"], result["width"])
    face = result["faces"][0]
    assert face["parts"] == parts
    assert face["origin"] == "provided"
    crop = ref.pixels[7:57, 5:50]
    with Image.open(output / face["crop"]) as image:
        assert not image.getexif()
        np.testing.assert_array_equal(np.asarray(image) / 255, crop)
    for stats, data in (
        (result["whole"], ref.pixels),
        (face["metrics"], crop),
        (face["part_metrics"]["eyes"], ref.pixels[12:21, 10:32]),
        (face["part_metrics"]["chin_neck"], ref.pixels[50:68, 23:35]),
    ):
        yp = _luma(data)
        assert stats["y"] == pytest.approx(_luma(_linear(data, "srgb")).mean(), abs=1e-14)
        assert stats["yp"] == pytest.approx(yp.mean(), abs=1e-14)
        assert stats["clip"] == pytest.approx((yp >= 0.98).mean())
        assert stats["shadow"] == pytest.approx((yp <= 0.02).mean())
        assert [stats[k] for k in ("p10", "p50", "p90")] == pytest.approx(
            np.percentile(yp, [10, 50, 90]), abs=1e-12
        )


def test_large_image_linear_mean_and_thresholds_use_every_pixel(tmp_path):
    rgb = np.zeros((800, 1200, 3), np.uint8)
    rgb[1::2] = 255
    path = tmp_path / "stripes.png"
    Image.fromarray(rgb).save(path)
    output = tmp_path / "evidence"
    result = measure_photo(path, [], output)
    assert result["faces"] == []
    assert result["background"] == result["whole"]
    with Image.open(output / result["preview"]) as preview:
        assert max(preview.size) == 1000
    whole = result["whole"]
    assert whole["sample_stride"] > 1
    for key in ("y", "yp", "clip", "shadow"):
        assert whole[key] == pytest.approx(0.5)


def test_ring_excludes_other_faces_background_excludes_rings(tmp_path):
    rgb = np.zeros((60, 60, 3), np.uint8)
    rgb[10:20, 10:20] = 255
    rgb[10:20, 20:30] = [255, 0, 0]
    path = tmp_path / "twins.png"
    Image.fromarray(rgb).save(path)
    faces = [{"id": "P1", "bbox": [10, 10, 10, 10]}, {"id": "P2", "bbox": [20, 10, 10, 10]}]
    result = measure_photo(path, faces, tmp_path / "evidence")
    assert result["background"]["pixel_count"] == 3600 - 26 * 16
    assert result["background"]["y"] == 0
    for face in result["faces"]:
        assert face["ring"]["pixel_count"] == 16 * 16 - 10 * 13
        assert face["ring"]["y"] == 0
    red = result["faces"][1]["metrics"]
    assert red["y"] == pytest.approx(0.2126)
    assert [red[k] for k in ("L", "a", "b")] == pytest.approx([53.24, 80.09, 67.20], abs=0.1)
    assert red["sat"] == pytest.approx(1)
    assert red["detail"] == red["noise"] == 0


def test_auto_candidates_are_unverified_clamped_and_sorted(tmp_path, monkeypatch):
    path = tmp_path / "test.png"
    Image.new("RGB", (1440, 960)).save(path)

    class Detector:
        def detectMultiScale(self, gray, **kwargs):
            assert gray.shape == (480, 720)
            return [(0, 0, 32, 32), (-10, 12, 60, 55), (760, 0, 32, 32)]

    monkeypatch.setattr(cv2, "CascadeClassifier", lambda _: Detector())
    result = measure_photo(path, [], tmp_path / "evidence", detect=True)
    assert "automatic_faces_unverified" in result["warnings"]
    assert [(f["id"], f["bbox"], f["origin"]) for f in result["faces"]] == [
        ("U1", [0, 24, 100, 110], "detected"),
        ("U2", [0, 0, 64, 64], "detected"),
    ]


def test_blank_or_fully_covered_frame(tmp_path):
    path = tmp_path / "test.png"
    Image.new("RGB", (90, 90)).save(path)
    result = measure_photo(path, [], tmp_path / "auto", detect=True)
    assert result["faces"] == []
    assert "no_face_detected" in result["warnings"]
    face = {"id": "P1", "bbox": [0, 0, 90, 90], "parts": {"eyes": [2, 2, 1, 1]}}
    result = measure_photo(path, [face], tmp_path / "provided", detect=True)
    assert result["background"] == result["faces"][0]["ring"] == {}
    assert result["faces"][0]["part_metrics"]["eyes"]["shadow"] == 1


@pytest.mark.parametrize(
    "faces",
    [
        [{"id": "../P1", "bbox": [1, 1, 3, 3]}],
        [{"id": "P1", "bbox": [1, 1, 3, 3]}, {"id": "p1", "bbox": [5, 5, 2, 2]}],
        [{"id": "P1", "bbox": [-1, 1, 2, 2]}],
        [{"id": "P1", "bbox": [0, 0, 11, 10]}],
        [{"id": "P1", "bbox": [0, 0, 10, 10], "parts": {"eyes": [0, 1, 1, 0]}}],
    ],
)
def test_invalid_roi_rejected_before_writing(tmp_path, faces):
    path = tmp_path / "test.png"
    Image.new("RGB", (10, 10)).save(path)
    with pytest.raises(ValueError):
        measure_photo(path, faces, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_reject_precision_loss_transparency_and_source_overwrite(tmp_path):
    path = tmp_path / "preview.jpg"
    Image.new("RGB", (10, 10)).save(path)
    original = path.read_bytes()
    with pytest.raises(ValueError, match="unsafe_output_path"):
        measure_photo(path, [], tmp_path)
    assert path.read_bytes() == original
    path = tmp_path / "other.png"
    Image.new("RGBA", (10, 10)).save(path)
    with pytest.raises(ValueError, match="nonopaque"):
        measure_photo(path, [], tmp_path)
    Image.new("I;16", (10, 10)).save(path)
    with pytest.raises(ValueError, match="8bit"):
        measure_photo(path, [], tmp_path)


def test_orientation_zero_is_unrotated_and_flagged(tmp_path):
    path = tmp_path / "zero.jpg"
    exif = Image.Exif()
    exif[274] = 0
    Image.new("RGB", (31, 47), "gray").save(path, exif=exif)
    photo = measure_photo(path, [], tmp_path / "proof")
    assert (photo["width"], photo["height"]) == (31, 47)
    assert "unspecified_orientation_zero_preserve_raster" in photo["warnings"]
