"""Independent portrait measurements for one frame or a registered A/B pair.

Example: python -m qwen_tmqa.portrait_cli --image before.jpg --candidate after.jpg
--faces boxes.json --out measurements

The optional JSON file is a list of {"id":"P1","bbox":[x,y,w,h],"parts":{...}}.
Every box uses absolute pixels after orientation. Both images must already be
registered on that grid. Equal dimensions are checked, alignment is caller
supplied. For different phones, use the scene evaluator with per-photo boxes.
"""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import cv2
from PIL import Image

from .portrait import measure_photo


def _read_faces(path: Path | None) -> list[dict]:
    if path is None:
        return []
    faces = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(faces, list) or any(
        not isinstance(face, dict)
        or not {"id", "bbox"}.issubset(face)
        or not isinstance(face.get("parts", {}), dict)
        for face in faces
    ):
        raise ValueError("--faces requires a JSON list of objects with id, bbox and optional parts")
    return faces


def _delta(before: dict, after: dict) -> dict:
    return {
        key: after[key] - value
        for key, value in before.items()
        if key not in {"pixel_count", "sample_stride"} and key in after
    }


def _compare(before: dict, after: dict) -> dict:
    if (before["width"], before["height"]) != (after["width"], after["height"]):
        raise ValueError("--candidate must have the same oriented dimensions as --image")
    return {
        "whole": _delta(before["whole"], after["whole"]),
        "background": _delta(before["background"], after["background"]),
        "faces": [
            {
                "id": face["id"],
                "metrics": _delta(face["metrics"], other["metrics"]),
                "ring": _delta(face["ring"], other["ring"]),
                "part_metrics": {
                    key: _delta(metrics, other["part_metrics"][key])
                    for key, metrics in face["part_metrics"].items()
                },
            }
            for face, other in zip(before["faces"], after["faces"], strict=True)
        ],
    }


def _run(image: Path, candidate: Path | None, faces: list[dict], out: Path) -> dict:
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ValueError("--out must be a new or empty directory")
    out.parent.mkdir(parents=True, exist_ok=True)
    # Publish only a complete result. A failed second image must leave no
    # baseline-only result that could be mistaken for a successful comparison.
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        stage = Path(temp) / "measurements"
        result = {"baseline": measure_photo(image, faces, stage / "baseline"), "deltas": {}}
        if candidate is not None:
            result["candidate"] = measure_photo(candidate, faces, stage / "candidate")
            result["deltas"] = _compare(result["baseline"], result["candidate"])
        (stage / "result.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        stage.replace(out)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--image", required=True, type=Path, help="Reference JPEG, PNG or HEIF")
    parser.add_argument(
        "--faces", type=Path, help="Optional ROI list, omitted for whole-frame only"
    )
    parser.add_argument("--out", required=True, type=Path, help="New or empty result directory")
    parser.add_argument(
        "--candidate", type=Path, help="Registered output on the reference pixel grid"
    )
    args = parser.parse_args(argv)
    try:
        result = _run(args.image, args.candidate, _read_faces(args.faces), args.out)
    except (
        ValueError,
        OSError,
        RuntimeError,
        EOFError,
        cv2.error,
        Image.DecompressionBombError,
    ) as exc:
        parser.error(str(exc))
    for name in ("baseline", "candidate"):
        if name in result:
            photo = result[name]
            print(
                f"{name} {photo['width']}x{photo['height']} faces={len(photo['faces'])} "
                f"Y={photo['whole']['y']:.8f} Y'={photo['whole']['yp']:.8f} "
                f"clip={photo['whole']['clip']:.2%} shadow={photo['whole']['shadow']:.2%}"
            )
    if result["deltas"]:
        print(f"candidate - baseline  Y={result['deltas']['whole']['y']:+.8f}")
    print(args.out / "result.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
