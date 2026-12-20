"""Shared, display-referred portrait measurements for FrontCamera.

All coordinates are integer xywh in the oriented image. Y is linear sRGB
luminance. Y' (yp, percentiles, clip and shadow) uses the same weights on
encoded RGB. Both means and threshold fractions use every pixel. Percentiles,
HSV saturation and mean CIE L*a*b* (D65) use a uniform native pixel grid at
the reported sample_stride. Detail and noise are the October evaluator's
native-resolution Laplacian variance and high-pass standard deviation in
8-bit gray levels. Both can respond to texture and are diagnostic proxies.
"""

from __future__ import annotations

import hashlib
import io
import re
from pathlib import Path

import cv2
import numpy as np
import pillow_heif
from PIL import Image

from .asset_io import _normalize_embedded_icc, _orient
from .comparison import _linear, _luma

_CODES = np.arange(256, dtype=np.float64) / 255
_LINEAR = _linear(_CODES, "srgb")
# Integer coefficients are exactly representable in float32, even at white.
_YP = np.array([[2126, 7152, 722]], dtype=np.float32)
_WHITE = 255 * 10000


def _rgb(data: bytes, warnings: list[str]) -> np.ndarray:
    """Follow asset_io orientation and ICC policy without full-frame float64."""
    if pillow_heif.is_supported(io.BytesIO(data)):
        heif = pillow_heif.open_heif(io.BytesIO(data), convert_hdr_to_8bit=False)
        raw = np.asarray(heif)
        info = heif.info
        warnings.append("heif_container_orientation_applied_by_native_decoder_exif_not_reapplied")
        orientation = 1
    else:
        with Image.open(io.BytesIO(data)) as image:
            if image.format not in {"JPEG", "PNG", "MPO"}:
                raise ValueError("expected_jpeg_png_or_heif")
            orientation = int(image.getexif().get(274, 1))
            if orientation == 0:
                # Some handset JPEGs use 0 for an unspecified, already upright raster.
                warnings.append("unspecified_orientation_zero_preserve_raster")
                orientation = 1
            if orientation not in range(1, 9):
                raise ValueError("unsupported_exif_orientation")
            info = image.info
        raw = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
        if raw is None:
            raise ValueError("image_decode_failed")
        if raw.ndim == 3:
            raw = cv2.cvtColor(raw, cv2.COLOR_BGRA2RGBA if raw.shape[2] == 4 else cv2.COLOR_BGR2RGB)

    if raw.dtype != np.uint8:
        raise ValueError("portrait_requires_8bit_display_image")
    profile = info.get("icc_profile")
    nclx = info.get("nclx_profile")
    if "icc_profile" in info and not profile:
        raise ValueError("embedded_icc_normalization_failed")
    if profile and nclx:
        raise ValueError("embedded_heif_multiple_color_profiles_unsupported")
    if profile:
        raw = _normalize_embedded_icc(raw, profile, warnings)
    elif nclx:
        if not (
            nclx.get("color_primaries") == 1
            and nclx.get("transfer_characteristics") == 13
            and nclx.get("matrix_coefficients") in (0, 1, 6)
            and nclx.get("full_range_flag") in (0, 1)
        ):
            raise ValueError("embedded_heif_color_normalization_unsupported")
        warnings.append("embedded_heif_srgb_native_rgb")
    else:
        warnings.append("unprofiled_color_assumed_srgb")
    if raw.ndim == 2:
        raw = cv2.cvtColor(raw, cv2.COLOR_GRAY2RGB)
    if raw.shape[2] == 4:
        if not np.all(raw[..., 3] == 255):
            raise ValueError("nonopaque_alpha_requires_explicit_compositing")
        raw = raw[..., :3]
        warnings.append("opaque_alpha_removed")
    return np.ascontiguousarray(_orient(raw, orientation))


def _preview(rgb: np.ndarray, limit: int) -> np.ndarray:
    h, w = rgb.shape[:2]
    scale = min(limit / max(h, w), 1.0)
    if scale == 1.0:
        return rgb
    return cv2.resize(
        rgb, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA
    )


def _detect(rgb: np.ndarray) -> list[dict]:
    """Haar only proposes local boxes. U indices never imply identity."""
    height, width = rgb.shape[:2]
    gray = cv2.cvtColor(_preview(rgb, 720), cv2.COLOR_RGB2GRAY)
    sy, sx = height / gray.shape[0], width / gray.shape[1]
    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    candidates = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(32, 32))
    boxes = []
    for x, y, w, h in candidates:
        x0, y0 = max(0, round(x * sx)), max(0, round(y * sy))
        x1, y1 = min(width, round((x + w) * sx)), min(height, round((y + h) * sy))
        if x1 > x0 and y1 > y0:
            boxes.append([x0, y0, x1 - x0, y1 - y0])
    boxes.sort(key=lambda b: (-b[2] * b[3], b[0], b[1]))
    return [{"id": f"U{i}", "bbox": box} for i, box in enumerate(boxes, 1)]


def _roi(box: list[int], width: int, height: int, pad: float = 0) -> tuple[slice, slice]:
    if not isinstance(box, (tuple, list)) or len(box) != 4 or any(type(n) is not int for n in box):
        raise ValueError("expected_integer_xywh")
    x, y, w, h = box
    if min(x, y) < 0 or min(w, h) < 1 or x + w > width or y + h > height:
        raise ValueError("roi_out_of_bounds")
    dx, dy = int(w * pad), int(h * pad)
    return slice(max(y - dy, 0), min(y + h + dy, height)), slice(
        max(x - dx, 0), min(x + w + dx, width)
    )


def _encoded_luma(rgb: np.ndarray) -> np.ndarray:
    # Bound the temporary RGB float buffer even for high-resolution phones.
    yp = np.empty(rgb.shape[:2], np.float32)
    for row in range(0, len(rgb), 256):
        cv2.transform(rgb[row : row + 256].astype(np.float32), _YP, dst=yp[row : row + 256])
    return yp


def _metrics(rgb: np.ndarray, yp: np.ndarray, mask: np.ndarray | None = None) -> dict:
    count = yp.size if mask is None else cv2.countNonZero(mask)
    if not count:
        return {}
    # Linearity permits computing each channel's exact mean independently.
    # OpenCV returns float32 counts. Bound each tile below 2**24 pixels.
    hist = np.zeros((3, 256), np.float64)
    rows = max(1, 16_000_000 // rgb.shape[1])
    for start in range(0, len(rgb), rows):
        tile = rgb[start : start + rows]
        selected = None if mask is None else mask[start : start + rows]
        for c in range(3):
            hist[c] += cv2.calcHist([tile], [c], selected, [256], [0, 256]).ravel()
    stride = max(1, int(np.ceil(np.sqrt(yp.size / 300_000))))
    if mask is not None and not mask[::stride, ::stride].any():
        stride = 1
    grid = np.ascontiguousarray(rgb[::stride, ::stride])
    codes = yp[::stride, ::stride]
    if mask is not None:
        keep = mask[::stride, ::stride] != 0
        grid = grid[keep].reshape(-1, 1, 3)
        codes = codes[keep]
    p10, p50, p90 = np.percentile(codes, [10, 50, 90]) / _WHITE
    L, a, b, _ = cv2.mean(cv2.cvtColor(grid.astype(np.float32) / 255, cv2.COLOR_RGB2Lab))
    sat = cv2.mean(cv2.cvtColor(grid, cv2.COLOR_RGB2HSV))[1] / 255
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    detail = cv2.meanStdDev(cv2.Laplacian(gray, cv2.CV_16S), mask=mask)[1][0, 0]
    residual = cv2.subtract(gray, cv2.GaussianBlur(gray, (5, 5), 0), dtype=cv2.CV_16S)
    noise = cv2.meanStdDev(residual, mask=mask)[1][0, 0]
    return {
        "pixel_count": count,
        "sample_stride": stride,
        "y": float(_luma(hist @ _LINEAR / count)),
        "yp": float(_luma(hist @ _CODES / count)),
        "p10": float(p10),
        "p50": float(p50),
        "p90": float(p90),
        "clip": cv2.mean(cv2.inRange(yp, _WHITE * 0.98, _WHITE), mask)[0] / 255,
        "shadow": cv2.mean(cv2.inRange(yp, 0, _WHITE * 0.02), mask)[0] / 255,
        "sat": sat,
        "L": L,
        "a": a,
        "b": b,
        "detail": float(detail**2),
        "noise": float(noise),
    }


def _write(path: Path, rgb: np.ndarray) -> None:
    params = (
        [cv2.IMWRITE_PNG_COMPRESSION, 1]
        if path.suffix == ".png"
        else [cv2.IMWRITE_JPEG_QUALITY, 90]
    )
    ok, encoded = cv2.imencode(path.suffix, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), params)
    if not ok:
        raise OSError(f"Unable to encode {path}")
    path.write_bytes(encoded.tobytes())


def measure_photo(path: Path, faces: list[dict], output: Path, *, detect: bool = False) -> dict:
    """Measure one photo, saving metadata-free previews and lossless sRGB crops.

    Supply one dedicated output directory per photo. Parts are absolute image
    coordinates. Each ring is the 35%-expanded box minus *all* face boxes.
    Background excludes all expanded boxes. Empty regions return {}.
    """
    warnings: list[str] = []
    data = path.read_bytes()
    rgb = _rgb(data, warnings)
    height, width = rgb.shape[:2]
    automatic = detect and not faces
    if automatic:
        faces = _detect(rgb)
        warnings.append("automatic_faces_unverified" if faces else "no_face_detected")

    seen = set()
    outside = np.ones((height, width), np.uint8)
    background = np.ones_like(outside)
    for face in faces:
        person = face["id"]
        if not isinstance(person, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", person):
            raise ValueError("invalid_face_id")
        if person.casefold() in seen:
            raise ValueError("duplicate_face_id")
        seen.add(person.casefold())
        outside[_roi(face["bbox"], width, height)] = 0
        background[_roi(face["bbox"], width, height, 0.35)] = 0
        for part in face.get("parts", {}).values():
            _roi(part, width, height)

    for name in ["preview.jpg", *(f"{face['id']}.png" for face in faces)]:
        target = output / name
        if target.is_symlink() or (target.exists() and path.samefile(target)):
            raise ValueError("unsafe_output_path")
    output.mkdir(parents=True, exist_ok=True)
    _write(output / "preview.jpg", _preview(rgb, 1000))
    yp = _encoded_luma(rgb)
    whole = _metrics(rgb, yp)
    measured = []
    for face in faces:
        box = _roi(face["bbox"], width, height)
        ring = _roi(face["bbox"], width, height, 0.35)
        crop = f"{face['id']}.png"
        _write(output / crop, rgb[box])
        parts = face.get("parts", {})
        part_metrics = {}
        for name, coords in parts.items():
            area = _roi(coords, width, height)
            part_metrics[name] = _metrics(rgb[area], yp[area])
        measured.append(
            {
                "id": face["id"],
                "origin": "detected" if automatic else "provided",
                "bbox": list(face["bbox"]),
                "parts": parts,
                "metrics": _metrics(rgb[box], yp[box]),
                "ring": _metrics(rgb[ring], yp[ring], outside[ring]),
                "part_metrics": part_metrics,
                "crop": crop,
            }
        )
    return {
        "width": width,
        "height": height,
        "sha256": hashlib.sha256(data).hexdigest(),
        "warnings": warnings,
        "whole": whole,
        "background": _metrics(rgb, yp, background) if faces else whole.copy(),
        "faces": measured,
        "preview": "preview.jpg",
    }
